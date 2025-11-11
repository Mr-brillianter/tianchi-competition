# # %%
# !pip install "modelscope[nlp]" -f https://modelscope.oss-cn-beijing.aliyuncs.com/releases/repo.html

# # %%
# !pip install torch==2.3.1 transformers==4.48.3 modelscope==1.29.1

# # %%
# !pip install pytorch-crf

from typing import Any, Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn
from modelscope.models import Model
from modelscope.utils.constant import Tasks
from modelscope.preprocessors.nlp import Tokenize
# Prefer linear-crf-torch; fallback to torchcrf
# https://pytorch-crf.readthedocs.io/en/stable/
from torchcrf import CRF as LinearCRF

def to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device) if isinstance(v, torch.Tensor) else v
    return out


def get_hf_tokenizer(ms_tok) -> Any:
    # Tokenize.from_pretrained may already be a HF tokenizer or wrap one.
    if hasattr(ms_tok, "tokenizer"):
        return ms_tok.tokenizer
    if hasattr(ms_tok, "nlp_tokenizer") and hasattr(ms_tok.nlp_tokenizer, "tokenizer"):
        return ms_tok.nlp_tokenizer.tokenizer
    return ms_tok  # already HF tokenizer


class AddressTaggerLinearCRF(nn.Module):
    """
    Freeze ModelScope backbone (e.g., 'iic/mgeo_backbone_chinese_base'),
    train Linear + CRF head on top. Uses the HuggingFace tokenizer
    obtained from Tokenize.from_pretrained(model_id).
    """

    def __init__(
        self,
        model_id: str,
        id2label: List[str],
        dropout: float = 0.1,
        lr: float = 5e-4,
        weight_decay: float = 1e-2,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.id2label = id2label
        self.label2id = {l: i for i, l in enumerate(id2label)}
        self.num_labels = len(id2label)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Backbone: freeze and keep eval
        self.backbone = Model.from_pretrained(model_id, task=Tasks.backbone)
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

        # Tokenizer from ModelScope, normalized to a HuggingFace tokenizer
        self.ms_tokenizer = Tokenize.from_pretrained(model_id)
        self.tokenizer = get_hf_tokenizer(self.ms_tokenizer)

        # Infer hidden size via single-string tokenize path
        with torch.no_grad():
            demo = self.tokenizer("示例", return_tensors="pt")
            if "token_type_ids" not in demo:
                demo["token_type_ids"] = torch.zeros_like(demo["input_ids"])
            enc = self.backbone(**demo)
            hidden_size = enc.last_hidden_state.size(-1)

        # Head: Linear + CRF
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, self.num_labels)

        # Create CRF with batch_first=True when supported (fixes torchcrf shape expectation)
        self.crf = self._build_crf(self.num_labels)

        # Optimizer: only head
        params = list(self.classifier.parameters())
        if hasattr(self.crf, "parameters"):
            params += list(self.crf.parameters())
        self.optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

        # Move to device
        self.to(self.device)
    
    def _build_crf(self, num_labels: int):
        # Try common ctor signatures; prefer batch_first=True for torchcrf
        for kwargs in (
            dict(num_tags=num_labels, batch_first=True),
            dict(num_labels=num_labels, batch_first=True),
            dict(num_tags=num_labels),
            dict(num_labels=num_labels),
        ):
            try:
                return LinearCRF(**kwargs)
            except TypeError:
                continue
        # Last resort positional
        return LinearCRF(num_labels)

    # ----------------- Tokenize / Encode -----------------

    def encode(self, texts: Union[str, List[str]]) -> Dict[str, torch.Tensor]:
        """
        Uses the HF tokenizer obtained from ModelScope.
        - Accepts str or List[str] (HF tokenizer supports both).
        - Ensures token_type_ids exists (zeros if absent).
        - Moves tensors to the same device as the model.
        """
        if isinstance(texts, str):
            batch = self.tokenizer(texts, return_tensors="pt")
        else:
            batch = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True)

        # if "token_type_ids" not in batch:
        #     batch["token_type_ids"] = torch.zeros_like(batch["input_ids"])

        batch = to_device(batch, self.device)

        with torch.no_grad():
            enc = self.backbone(**batch)  # on device
            h = enc.last_hidden_state

        return {
            "hidden": h,
            "attention_mask": batch["attention_mask"],
            "input_ids": batch["input_ids"],
            # "token_type_ids":batch["token_type_ids"]
        }

    def _compute_emissions(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.dropout(hidden))

    # ----------------- CRF helpers (API-compatible) -----------------

    def _prepare_crf_inputs(
        self,
        emissions: torch.Tensor,
        tags: Optional[torch.Tensor],
        mask: torch.Tensor,
    ):
        # If CRF has batch_first attribute and it's False, transpose to [T, B, L]
        batch_first_attr = getattr(self.crf, "batch_first", True)
        if batch_first_attr:
            return emissions, tags, mask
        emissions_t = emissions.transpose(0, 1)              # [T, B, L]
        tags_t = tags.transpose(0, 1) if tags is not None else None  # [T, B]
        mask_t = mask.transpose(0, 1)                        # [T, B]
        return emissions_t, tags_t, mask_t

    def _crf_loss(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        emissions, tags, mask = self._prepare_crf_inputs(emissions, tags, mask)
        assert emissions.device == mask.device == tags.device
    
        # Prefer CRF.loss / neg_log_likelihood if available
        for fn in ("loss", "neg_log_likelihood"):
            if hasattr(self.crf, fn):
                m = getattr(self.crf, fn)
                try:
                    return m(emissions, tags, mask)
                except TypeError:
                    return m(emissions, tags, mask=mask)
        # Fallback to forward
        try:
            out = self.crf(emissions, tags, mask)
        except TypeError:
            out = self.crf(emissions, tags, mask=mask)
        if torch.is_tensor(out):
            # torchcrf returns log-likelihood (<= 0) -> take negative for loss
            return -out if out.mean().item() < 0 else out
        raise RuntimeError("CRF loss invocation failed; please check CRF API.")

    def _crf_decode(self, emissions: torch.Tensor, mask: torch.Tensor) -> List[List[int]]:
        emissions, _, mask = self._prepare_crf_inputs(emissions, None, mask)
        assert emissions.device == mask.device
        for fn in ("decode", "viterbi_decode"):
            if hasattr(self.crf, fn):
                m = getattr(self.crf, fn)
                try:
                    return m(emissions, mask)
                except TypeError:
                    return m(emissions, mask=mask)
        # Fallback
        if emissions.dim() == 3 and emissions.size(0) != mask.size(0):
            # likely [T, B, L]; take argmax and transpose back
            paths = emissions.argmax(dim=-1).transpose(0, 1).tolist()
        else:
            paths = emissions.argmax(dim=-1).tolist()
        return paths

    # ----------------- Train / Predict API -----------------

  
    def fit(
        self,
        texts: List[str],
        labels_ids: List[List[int]],
        epochs: int = 3,
        batch_size: int = 8,
        grad_clip: float = 1.0,
        verbose: int = 1,
    ):
        assert len(texts) == len(labels_ids)
        N = len(texts)
        steps = 0
        for ep in range(1, epochs + 1):
            total_loss, n_batches = 0.0, 0
            for i in range(0, N, batch_size):
                bt_texts = texts[i : i + batch_size]
                bt_labels = labels_ids[i : i + batch_size]
                loss = self.train_step(bt_texts, bt_labels, grad_clip=grad_clip)
                total_loss += loss
                n_batches += 1
                steps += 1
            if verbose:
                print(f"[Epoch {ep}/{epochs}] loss={total_loss / max(n_batches,1):.4f}  steps={steps}")
                
                
    def get_label_mask_and_offset_mapping_BertTokenizer(self, text: str):
        """
        返回:
          - label_mask: List[bool]，与 tokenizer.tokenize(text) 对齐，开始子词为 True，'##' 子词为 False
          - offset_mapping: List[(start, end)]，只包含“开始子词”的合并后 span（'##' 已合并）
        """
        # 1) 优先走 fast tokenizer 的 offset_mapping
        try:
            if getattr(self.tokenizer, "is_fast", False):
                enc = self.tokenizer(
                    text,
                    return_offsets_mapping=True,
                    add_special_tokens=False,   # 不要 CLS/SEP
                    return_attention_mask=False
                )
                offsets = enc["offset_mapping"]                   # List[(s,e)]
                input_ids = enc["input_ids"]
                tokens = self.tokenizer.convert_ids_to_tokens(input_ids)

                # 开始子词判断：是否以 '##' 开头
                label_mask = [not tok.startswith("##") for tok in tokens]

                # 合并 '##' 子词到上一个开始子词，得到仅开始子词的 span
                merged = []
                for is_start, (s, e) in zip(label_mask, offsets):
                    # 某些 tokenizer 可能给出 (0,0) 的空跨度，跳过对 span 的影响
                    if is_start or not merged:
                        merged.append([s, e])
                    else:
                        merged[-1][1] = e
                return label_mask, [tuple(p) for p in merged]
        except Exception:
            pass  # 回退到 slow 实现

        # 2) 回退：基于 tokenize + 顺序扫描，健壮处理 [UNK]/找不到子串等
        tokens = self.tokenizer.tokenize(text)  # 无 CLS/SEP
        norm_text = text.lower() if getattr(self.ms_tokenizer, "do_lower_case", False) else text

        label_mask: List[bool] = []
        merged: List[List[int]] = []
        offset = 0

        for tok in tokens:
            is_start = not tok.startswith("##")
            pure = tok if is_start else tok[2:]
            label_mask.append(is_start)

            # 默认匹配长度=1 的兜底策略（[UNK] 或找不到子串）
            start = offset
            end = min(offset + 1, len(norm_text))

            # 正常匹配：从当前位置向后找 pure
            if pure != "[UNK]":
                pos = norm_text.find(pure, offset)
                if pos >= 0:
                    start = pos
                    end = start + len(pure)

            # 合并到开始子词 span
            if is_start or not merged:
                merged.append([start, end])
            else:
                merged[-1][1] = end

            offset = end  # 推进扫描指针

        return label_mask, [tuple(p) for p in merged]
    
    def _build_crf_mask_and_offsets(
        self,
        texts: List[str],
        attention_mask: torch.Tensor,   # [B, T]
    ) -> Tuple[torch.Tensor, List[List[Tuple[int, int]]]]:
        """
        返回:
          - crf_mask: BoolTensor [B, T]，True 表示该位置参与 CRF（仅开始子词；忽略 CLS/SEP）
          - batch_offsets: List[List[(s, e)]], 每条样本只包含“开始子词”的 span（与 decode 序列对齐）
        """
        B, T = attention_mask.shape
        crf_mask = torch.zeros_like(attention_mask, dtype=torch.bool)
        batch_offsets: List[List[Tuple[int, int]]] = []

        for i, text in enumerate(texts):
            seq_len = int(attention_mask[i].sum().item())  # 含 CLS/SEP 的有效长度
            if seq_len == 0:
                batch_offsets.append([])
                continue

            # 去掉 CLS/SEP 后的有效 token 数
            n_mid = max(seq_len - 2, 0)

            label_mask, offset_mapping = self.get_label_mask_and_offset_mapping_BertTokenizer(text)
            # 只取 encode 实际使用的长度（被截断的场景）
            label_mask_used = label_mask[:n_mid]

            # 仅“开始子词”参与 CRF（位置从 1 开始，因为 0 是 CLS）
            if n_mid > 0:
                lm_tensor = torch.zeros(n_mid, dtype=torch.bool, device=attention_mask.device)
                if len(label_mask_used) > 0:
                    lm_tensor[:len(label_mask_used)] = torch.tensor(label_mask_used, dtype=torch.bool, device=attention_mask.device)
                crf_mask[i, 1 : 1 + n_mid] = lm_tensor

            # 显式忽略 CLS/SEP
            if seq_len >= 1:
                crf_mask[i, 0] = False
                crf_mask[i, seq_len - 1] = False

            # 对齐 offsets：只保留 label_mask=True 的前 true_count 个 span
            true_count = int(torch.count_nonzero(crf_mask[i, 1 : 1 + n_mid]).item())
            offsets_used = offset_mapping[:true_count]
            batch_offsets.append(offsets_used)

        return crf_mask, batch_offsets

    # 小工具：把一个 token 级别标签（字符串）按 BIOE 规则展开成 L 个字符级标签
    def _expand_token_label_to_chars(self, tag_str: str, L: int) -> List[str]:
        # print("debugging:",tag_str, L)
        if L <= 0:
            return []
        if tag_str == "O" or tag_str is None or "-" not in tag_str:
            return ["O"] * L
        prefix, ent = tag_str.split("-", 1)
        if ent is None or ent == "":
            return ["O"] * L
        if L == 1:
            # 无 S 标签时，使用原始预测
             return [tag_str]
        elif L == 2:
            return [f"B-{ent}", f"E-{ent}"]
        else: # L >= 3
            return [f"B-{ent}"] + [f"I-{ent}"] * (L - 2) + [f"E-{ent}"]
    
    def train_step(
        self,
        texts: List[str],
        labels_ids: List[List[int]],
        grad_clip: float = 1.0,
    ) -> float:
        super().train()
        self.backbone.eval()

        batch_enc = self.encode(texts)
        hidden = batch_enc["hidden"]                # [B, T, H]
        attn_mask = batch_enc["attention_mask"]     # [B, T]
        B, T, _ = hidden.shape

        # 中间 mask（不含 CLS/SEP），且仅“开始子词”为 True
        mid_mask, _ = self._build_mid_mask_and_offsets(texts, attn_mask)  # [B, T-2]

        # 构造完整标签（含 CLS/SEP），随后裁成中间部分
        mask_attn = attn_mask.bool()
        labels = torch.full(
            (B, T), fill_value=self.label2id.get("O", 0), dtype=torch.long, device=self.device
        )
        for i in range(B):
            seq_len = int(mask_attn[i].sum().item())
            seq_labels = labels_ids[i]
            if len(seq_labels) < seq_len:
                seq_labels = seq_labels + [self.label2id.get("O", 0)] * (seq_len - len(seq_labels))
            else:
                seq_labels = seq_labels[:seq_len]
            labels[i, :seq_len] = torch.tensor(seq_labels, dtype=torch.long, device=self.device)

        emissions = self._compute_emissions(hidden)         # [B, T, L]
        emissions_mid = emissions[:, 1:-1, :]               # [B, T-2, L]
        labels_mid = labels[:, 1:-1]                        # [B, T-2]

        # 过滤掉“中间长度为 0”的样本，避免 torchcrf 的首步全 True 约束报错
        if emissions_mid.size(1) == 0:
            return 0.0  # 这一批全是空文本（极少见），直接跳过

        valid = mid_mask[:, 0]  # 第一个中间步必须为 True
        if not valid.any():
            return 0.0

        loss = self._crf_loss(emissions_mid[valid], labels_mid[valid], mid_mask[valid])

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip is not None:
            head_params = list(self.classifier.parameters()) + (
                list(self.crf.parameters()) if hasattr(self.crf, "parameters") else []
            )
            nn.utils.clip_grad_norm_(head_params, grad_clip)
        self.optimizer.step()

        return float(loss.detach().cpu().item())
    
    def _build_mid_mask_and_offsets(
        self,
        texts: List[str],
        attention_mask: torch.Tensor,   # [B, T]
    ) -> Tuple[torch.Tensor, List[List[Tuple[int, int]]]]:
        """
        返回:
          - mid_mask: BoolTensor [B, T-2]，只对应原序列去掉 CLS/SEP 的中间部分；
                      其中仅“开始子词”位置为 True，其余（包括 '##' 子词、padding）为 False。
          - batch_offsets: List[List[(s, e)]], 每条样本只包含“开始子词”的 span（与 mid_mask 中 True 的数量一致）。
        """
        B, T = attention_mask.shape
        device = attention_mask.device
        T_mid = max(T - 2, 0)
        mid_mask = torch.zeros((B, T_mid), dtype=torch.bool, device=device)
        batch_offsets: List[List[Tuple[int, int]]] = []

        for i, text in enumerate(texts):
            seq_len = int(attention_mask[i].sum().item())  # 含 CLS/SEP 的真实长度
            if seq_len <= 2:
                batch_offsets.append([])
                continue

            n_mid = seq_len - 2  # 真实中间长度（不含 padding）
            label_mask, offset_mapping = self.get_label_mask_and_offset_mapping_BertTokenizer(text)
            # 截断到真实中间长度（encode 可能截断）
            label_mask_used = label_mask[:n_mid]

            if len(label_mask_used) > 0:
                lm = torch.tensor(label_mask_used, dtype=torch.bool, device=device)
                mid_mask[i, :len(label_mask_used)] = lm  # 仅“开始子词”为 True

            # 只保留“开始子词”的 offsets，数量与 mid_mask 中 True 的个数一致
            true_count = int(mid_mask[i, :n_mid].sum().item())
            batch_offsets.append(offset_mapping[:true_count])

        return mid_mask, batch_offsets

    @torch.no_grad()
    def predict(
        self,
        texts: Union[str, List[str]],
        return_label_str: bool = True,
    ) -> Union[List[str], List[List[str]]]:
        self.eval()
        self.backbone.eval()

        single = isinstance(texts, str)
        texts_list = [texts] if single else texts

        batch_enc = self.encode(texts_list)
        hidden = batch_enc["hidden"]                # [B, T, H]
        attn_mask = batch_enc["attention_mask"]     # [B, T]

        # 中间 mask 与 offsets（仅“开始子词”）
        mid_mask, batch_offsets = self._build_mid_mask_and_offsets(texts_list, attn_mask)  # [B, T-2], List[List[(s,e)]]

        emissions = self._compute_emissions(hidden)   # [B, T, L]
        emissions_mid = emissions[:, 1:-1, :]         # [B, T-2, L]

        B = emissions_mid.size(0)
        outputs: List[List[Union[str, int]]] = [[] for _ in range(B)]

        if emissions_mid.size(1) > 0:
            valid = mid_mask[:, 0]
            if valid.any():
                # 仅对有效样本调用 CRF.decode，满足 mask 首步全 True
                paths_ids_valid: List[List[int]] = self._crf_decode(emissions_mid[valid], mid_mask[valid])
                # 回填到对应样本
                idx_valid = [i for i, v in enumerate(valid.tolist()) if v]
                for i_local, i_global in enumerate(idx_valid):
                    token_tags = [self.id2label[t] for t in paths_ids_valid[i_local]]
                    offsets = batch_offsets[i_global]

                    char_tags: List[str] = []
                    for tag, (s, e) in zip(token_tags, offsets):
                        L = max(e - s, 0)
                        char_tags.extend(self._expand_token_label_to_chars(tag, L))

                    text_len = len(texts_list[i_global])
                    if len(char_tags) < text_len:
                        char_tags += ["O"] * (text_len - len(char_tags))
                    elif len(char_tags) > text_len:
                        char_tags = char_tags[:text_len]

                    outputs[i_global] = (
                        char_tags if return_label_str
                        else [self.label2id.get(t, self.label2id.get("O", 0)) for t in char_tags]
                    )

        # 处理无效样本（例如空文本）：直接输出长度对齐的 O
        for i in range(B):
            if not outputs[i]:
                text_len = len(texts_list[i])
                outs = ["O"] * text_len
                outputs[i] = outs if return_label_str else [self.label2id.get("O", 0)] * text_len

        return outputs[0] if single else outputs

# ================= Example =================
if __name__ == "__main__":
    id2label = [
        "B-assist",
        "B-cellno",
        "B-city",
        "B-community",
        "B-devzone",
        "B-distance",
        "B-district",
        "B-floorno",
        "B-houseno",
        "B-intersection",
        "B-poi",
        "B-prov",
        "B-road",
        "B-roadno",
        "B-subpoi",
        "B-town",
        "B-village_group",
        "E-assist",
        "E-cellno",
        "E-city",
        "E-community",
        "E-devzone",
        "E-distance",
        "E-district",
        "E-floorno",
        "E-houseno",
        "E-intersection",
        "E-poi",
        "E-prov",
        "E-road",
        "E-roadno",
        "E-subpoi",
        "E-town",
        "E-village_group",
        "I-assist",
        "I-cellno",
        "I-city",
        "I-community",
        "I-devzone",
        "I-distance",
        "I-district",
        "I-floorno",
        "I-houseno",
        "I-intersection",
        "I-poi",
        "I-prov",
        "I-road",
        "I-roadno",
        "I-subpoi",
        "I-town",
        "I-village_group",
        "O",
        "S-assist",
        "S-community",
        "S-district",
        "S-intersection",
        "S-poi",]

    model_id = "iic/mgeo_backbone_chinese_base"
    model = AddressTaggerLinearCRF(model_id=model_id, id2label=id2label, lr=5e-4, weight_decay=1e-2)

#     # Toy training data (build labels aligned to tokenizer)
#     texts = ["文一西路", "广东省深圳市南山区科苑北路12号B栋3层301室"]
#     labels_batch: List[List[int]] = []
#     for txt in texts:
#         b = model.tokenizer(txt, return_tensors="pt")
#         attn = b["attention_mask"]
#         seq_len = int(attn.sum().item())  # includes special tokens
#         y = [model.label2id["O"]] * seq_len
#         if seq_len >= 3:
#             y[1] = model.label2id["B-road"]
#             for t in range(2, seq_len - 2):
#                 y[t] = model.label2id["I-road"]
#             y[seq_len - 2] = model.label2id["E-road"]
#         labels_batch.append(y)

#     model.fit(texts, labels_batch, epochs=2, batch_size=2)

#     # Predict single string
#     text = "文一西路"
#     pred_labels = model.predict(text, return_label_str=True)
#     print("TEXT:", text)
#     print("PRED:", pred_labels[: min(60, len(pred_labels))])

#     # Predict batch
#     preds = model.predict(texts, return_label_str=True)
#     for t, p in zip(texts, preds):
#         print("TEXT:", t)
#         print("PRED(head):", p[: min(60, len(p))])

#     # Pretty token-label pairs
#     pairs = model.predict_pairs_pretty("广东省深圳市南山区科苑北路12号B栋3层301室")
#     print("PAIR HEAD:", pairs[:40])

# %%
# transform conll format data to features using template
class DataProcesor:
    def __init__(self,_id2label):
        self.label2id = {j:i for i,j in enumerate(_id2label)}
    def load_conll(self, file_path):
        features = []
        c_line_list = []
        label_line_list = []
        labels = []
        for line in open(file_path, encoding='utf8'):
            line = line.rstrip()
            if len(line) == 0:
                features.append(''.join(c_line_list))
                labels.append(self.labels2id(label_line_list))
                c_line_list = []
                label_line_list = []
            else:
                c, t = line.split(' ')
                c_line_list.append(c)
                label_line_list.append(t)
        return features, labels

    def labels2id(self, sent):
        return [self.label2id.get(x) for x in sent]

train_features, train_labels = DataProcesor(id2label).load_conll('./data/train.txt')

# %%
texts:List[str] = train_features
labels_batch: List[List[int]] = train_labels

# model.fit(texts, labels_batch, epochs=100, batch_size=64)

# %%
print(model.predict(texts[1]))
raise KeyError
# %%
save_path = './demo/mgeo-crf'
torch.save({
    'model_state_dict': model.state_dict(),
    'model_id': model.backbone.model_dir,  # 保存backbone的model_id
    'id2label': model.id2label,
    'num_labels': model.num_labels,
    'dropout': model.dropout.p,
    'optimizer_state_dict': model.optimizer.state_dict(),
}, save_path)

def load_model(model_path, device=None):
    """从保存的文件中加载模型"""
    checkpoint = torch.load(model_path, map_location='cpu')
    
    # 重新创建模型
    model = AddressTaggerLinearCRF(
        model_id=checkpoint['model_id'],
        id2label=checkpoint['id2label'],
        dropout=checkpoint['dropout'],
        device=device
    )
    
    # 加载状态
    model.load_state_dict(checkpoint['model_state_dict'])
    model.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return model

# %% [markdown]
# # 预测训练集、验证集和测试集

# %%
import sys
sys.path.append('../code')
from eval import eval,result_to_df


train_input = '../data/train_raw.txt'
train_predict = '../outputs/mego-crf.train_raw.txt'
train_ground_truth = '../outputs/gt.train.txt'

dev_input = '../data/dev_raw.txt'
dev_predict = '../outputs/mego-crf.dev_raw.txt'
dev_ground_truth = '../outputs/gt.dev.txt'

test_input = '../data/final_test.txt'
test_predict =  '../outputs/mego-crf.test_raw.txt'
# test has no gt


# 预测并都转换成比赛要求的最终提交结果的输出格式
# 训练集
with open(train_input, 'r', encoding='utf8') as fin, \
     open(train_predict, 'w', encoding='utf8') as fout:
    for line in fin:
        guid, sentence = line.strip().split('\u0001')
        labels =model.predict(sentence,True)
        print(guid, sentence,' '.join(labels),  sep='\u0001', file=fout)
# # 验证集
# with open(dev_input, 'r', encoding='utf8') as fin, \
#      open(dev_predict, 'w', encoding='utf8') as fout:
#     for line in fin:
#         guid, sentence = line.strip().split('\u0001')
#         characters,labels = model.predict(sentence,True)
#         print(guid, sentence,' '.join(labels),  sep='\u0001', file=fout)

# # 测试集
# with open(test_input, 'r', encoding='utf8') as fin, \
#      open(test_predict, 'w', encoding='utf8') as fout:
#     for line in fin:
#         guid, sentence = line.strip().split('\u0001')
#         characters,labels = model.predict(sentence,True)
#         print(guid, sentence,' '.join(labels),  sep='\u0001', file=fout)

# %%
from eval import valid_counts_gt
valid_counts_gt(train_ground_truth, train_predict)

# %%
def line_diff(f1,f2):
    """
    有ground_truth的情况
    f1:path str
    f2:path str
    """
    y_true, y_pred = [], []
    with open(f1, 'r', encoding='utf8') as fgt, open(f2, 'r', encoding='utf8') as fp:
        for gt_line, pred_line in zip(fgt, fp):
            _, _, gt_labels = gt_line.strip().split('\u0001')
            _, _, pred_labels = pred_line.strip().split('\u0001')
            y_true.append(gt_labels.split())
            y_pred.append(pred_labels.split())
    
    for lineno,(res1,res2) in enumerate(zip(y_true,y_pred)):
       print(f"{len(res1)-len(res2)}")

line_diff(train_ground_truth, train_predict)


# %%
report_train = eval(train_ground_truth, train_predict)
# report_dev = eval(dev_ground_truth, dev_predict)

# %% [markdown]
# # 输出校验：
# 提交遇到格式问题请先自查：
# 
# 1.,分隔符不对， 正确分隔符为\u0001
# 
# 2,提交句子数量不对, 正确句子数为50000
# 
# 3,提交的预测tags序列长度与原句长度不对应
# 
# 4.出现非法tag， 如START, SEP等
# 

# %%
# 行数验证
lines_cnt1 = 0
lines_cnt2 = 0

with open(train_ground_truth,'r') as f:
    for line in f:  # 文件对象本身就是可迭代的
        lines_cnt1+=1
with open(train_predict,'r') as f:
    for line in f:  # 文件对象本身就是可迭代的
        lines_cnt2+=1
lines_cnt1,lines_cnt2

# %%
valid_labels ={'prov', 'town', 'poi', 'devzone', 'cellno', 'village_group', 'road', 'community', 'assist', 'intersection', 'city', 'distance', 'O', 'subpoi', 'floorno', 'roadno', 'houseno', 'district'}

# %% [markdown]
# # token label统计
# 

# %%
# token label统计
token_labels = set()
with open('../data/train.txt','r') as f:
    for line in f:  # 文件对象本身就是可迭代的
        line = line.strip('\n')
        if line=='':
            continue
        label_with_be = line.split(' ')[1]
        if label_with_be=='O':
            token_labels.add(label_with_be)
        else:
            la = label_with_be.split('-')[1]
            assert la !='poi\n' and la !='E-houseno',f"line:{line},label_with_be:{label_with_be}"
            token_labels.add(la)

print(token_labels)

# %%
# token label统计
token_labels2 = set()
with open('../outputs/mego.train_raw.txt','r') as f:
    for line in f:  # 文件对象本身就是可迭代的
        line = line.strip('\n')
        if line=='':
            continue
        labels_with_be = line.split('\u0001')[2].split(' ')
        for text in labels_with_be:
            if text=='\n':
                continue
            elif text=='O':
                token_labels2.add(text)
            else:
                try:
                    token_labels2.add(text.split('-')[1])
                except:
                    print(text)
print(token_labels2)

# %%
token_labels2-token_labels,token_labels-token_labels2


