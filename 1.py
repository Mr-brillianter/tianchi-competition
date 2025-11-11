import torch
import torch.nn as nn
import torch.optim as optim
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import sklearn_crfsuite
from modelscope.models import Model
from modelscope.utils.constant import Tasks
from modelscope.preprocessors.nlp import Tokenize
import torch
import numpy as np

# GPU设备检测和设置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")
if torch.cuda.is_available():
    print(f"GPU型号: {torch.cuda.get_device_name(0)}")
    print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

# =================================================================================
# 1. 数据准备 (使用模拟数据)
def load_conll_file(filename):
    # return sentences and labels
    with open(filename, 'r', encoding='utf8') as f:
        tokens = []
        labels = []
        for line in f:
            if line == '' or line == '\n':
                if tokens:
                    yield (
                        ''.join(tokens),
                         labels
                    )
                    tokens = []
                    labels = []
            else:
                splits = line.rsplit(' ', 1)
                tokens.append(splits[0])
                labels.append(splits[-1].rstrip())
        if tokens:
            yield (
                 ''.join(tokens),
                 labels
            )

train_file = '../data/train.txt'
training_data = list(load_conll_file(train_file))
# =================================================================================

# 标签集，遵循 BIO 标注体系
# B-LOC: 地点开始, I-LOC: 地点中间, B-PER: 人名开始, I-PER: 人名中间, O: 其他
tag_to_ix = {
    "B-assist": 0, "B-cellno": 1, "B-city": 2, "B-community": 3, "B-devzone": 4,
    "B-distance": 5, "B-district": 6, "B-floorno": 7, "B-houseno": 8, "B-intersection": 9,
    "B-poi": 10, "B-prov": 11, "B-road": 12, "B-roadno": 13, "B-subpoi": 14,
    "B-town": 15, "B-village_group": 16, "E-assist": 17, "E-cellno": 18, "E-city": 19,
    "E-community": 20, "E-devzone": 21, "E-distance": 22, "E-district": 23,
    "E-floorno": 24, "E-houseno": 25, "E-intersection": 26, "E-poi": 27, "E-prov": 28,
    "E-road": 29, "E-roadno": 30, "E-subpoi": 31, "E-town": 32, "E-village_group": 33,
    "I-assist": 34, "I-cellno": 35, "I-city": 36, "I-community": 37, "I-devzone": 38,
    "I-distance": 39, "I-district": 40, "I-floorno": 41, "I-houseno": 42,
    "I-intersection": 43, "I-poi": 44, "I-prov": 45, "I-road": 46, "I-roadno": 47,
    "I-subpoi": 48, "I-town": 49, "I-village_group": 50, "O": 51, "S-assist": 52,
    "S-community": 53, "S-district": 54, "S-intersection": 55, "S-poi": 56
}
# CRF 层需要特殊的 START 和 STOP 标签
START_TAG = "<START>"
STOP_TAG = "<STOP>"
tag_to_ix[START_TAG] = len(tag_to_ix)
tag_to_ix[STOP_TAG] = len(tag_to_ix)
ix_to_tag = {ix: tag for tag, ix in tag_to_ix.items()}

# # 模拟的训练数据 [(句子, 标签列表), ...]

# 将文本标签转换为索引
def prepare_sequence(seq, to_ix):
    idxs = [to_ix[w] for w in seq]
    return torch.tensor(idxs, dtype=torch.long, device=device)

# =================================================================================
# 2. CRF 层 (您提供的代码)
# =================================================================================

# Helper functions for log-sum-exp
def log_sum_exp(vec):
    max_score = vec[0, torch.argmax(vec)]
    max_score_broadcast = max_score.view(1, -1).expand(1, vec.size()[1])
    return max_score + \
        torch.log(torch.sum(torch.exp(vec - max_score_broadcast)))

class CRF(nn.Module):
    def __init__(self, tagset_size, start_tag_ix, stop_tag_ix):
        super(CRF, self).__init__()
        self.tagset_size = tagset_size
        self.start_tag_ix = start_tag_ix
        self.stop_tag_ix = stop_tag_ix

        self.transitions = nn.Parameter(
            torch.randn(self.tagset_size, self.tagset_size)
        )

        self.transitions.data[self.start_tag_ix, :] = -10000.
        self.transitions.data[:, self.stop_tag_ix] = -10000.

    def _forward_alg(self, feats):
        init_alphas = torch.full((1, self.tagset_size), -10000., device=device)
        init_alphas[0][self.start_tag_ix] = 0.
        forward_var = init_alphas

        for feat in feats:
            alphas_t = []
            for next_tag in range(self.tagset_size):
                emit_score = feat[next_tag].view(1, -1).expand(1, self.tagset_size)
                trans_score = self.transitions[next_tag].view(1, -1)
                next_tag_var = forward_var + trans_score + emit_score
                alphas_t.append(log_sum_exp(next_tag_var).view(1))
            forward_var = torch.cat(alphas_t).view(1, -1)
        
        terminal_var = forward_var + self.transitions[self.stop_tag_ix]
        alpha = log_sum_exp(terminal_var)
        return alpha

    def _score_sentence(self, feats, tags):
        score = torch.zeros(1, device=device)
        tags = torch.cat([torch.tensor([self.start_tag_ix], dtype=torch.long, device=device), tags])
        for i, feat in enumerate(feats):
            if i+1<len(tags):
                score = score + self.transitions[tags[i + 1], tags[i]] + feat[tags[i + 1]]
            # else:
            #     score = score + self.transitions[tags[i + 1], tags[i]] + feat[tags[i + 1]]
            
        score = score + self.transitions[self.stop_tag_ix, tags[-1]]
        return score

    def _viterbi_decode(self, feats):
        backpointers = []
        init_vvars = torch.full((1, self.tagset_size), -10000., device=device)
        init_vvars[0][self.start_tag_ix] = 0.
        forward_var = init_vvars
        for feat in feats:
            bptrs_t = []
            viterbivars_t = []
            for next_tag in range(self.tagset_size):
                next_tag_var = forward_var + self.transitions[next_tag]
                best_tag_id = torch.argmax(next_tag_var)
                bptrs_t.append(best_tag_id)
                viterbivars_t.append(next_tag_var[0][best_tag_id].view(1))
            forward_var = (torch.cat(viterbivars_t) + feat).view(1, -1)
            backpointers.append(bptrs_t)

        terminal_var = forward_var + self.transitions[self.stop_tag_ix]
        best_tag_id = torch.argmax(terminal_var)
        path_score = terminal_var[0][best_tag_id]

        best_path = [best_tag_id]
        for bptrs_t in reversed(backpointers):
            best_tag_id = bptrs_t[best_tag_id]
            best_path.append(best_tag_id)
        
        start = best_path.pop()
        assert start == self.start_tag_ix
        best_path.reverse()
        return path_score, best_path

    def neg_log_likelihood(self, feats, tags):
        forward_score = self._forward_alg(feats)
        gold_score = self._score_sentence(feats, tags)
        return forward_score - gold_score

    def forward(self, feats): 
        score, tag_seq = self._viterbi_decode(feats)
        return score, tag_seq

# =================================================================================
# 3. 完整的 BERT-CRF 模型定义
# =================================================================================

class BERT_CRF(nn.Module):
    def __init__(self, tag_to_ix):
        super(BERT_CRF, self).__init__()
        self.tag_to_ix = tag_to_ix
        self.tagset_size = len(tag_to_ix)
        model_id = 'iic/mgeo_backbone_chinese_base'
        self.tokenizer = Tokenize.from_pretrained(model_id)
        self.bert = Model.from_pretrained('iic/mgeo_backbone_chinese_base', task=Tasks.backbone) # 实例化 MGeo 模型，只作为特征提取器
        self.bert.eval()
        self.bert_hidden_size = 768
        
        # 从 BERT 的输出到标签空间的线性映射层
        self.hidden2tag = nn.Linear(self.bert_hidden_size, self.tagset_size)

        # CRF 层
        self.crf = CRF(self.tagset_size, tag_to_ix[START_TAG], tag_to_ix[STOP_TAG])

    def _get_bert_features(self, sentence):
        """
        从 BERT 模型获取发射分数 (emission scores)
        """
        # 1. 分词并获取嵌入
        # 这是您代码片段的核心部分
        # 注意：这里的实现是一次处理一个句子，没有做 padding 和 batching，为了简化和演示
        # output = self.tokenizer(sentence, return_tensors='pt', is_split_into_words=True, truncation=True)
        # assert sentence!='' and sentence is not None,"error---------------------"
        output = self.tokenizer(''.join(sentence), return_tensors='pt')
        bert_encoded = self.bert(**output).last_hidden_state
        
        # 2. [CLS] 和 [SEP] token
        # BERT tokenizer 会在句首和句尾添加 [CLS] 和 [SEP] token，我们需要忽略它们
        # bert_encoded shape: (1, seq_len_with_special_tokens, hidden_size)
        # 我们去掉第一个 [CLS] 和最后一个 [SEP]
        bert_encoded = bert_encoded.squeeze(0)[1:-1]
        # 3. 将 BERT 输出通过线性层，得到发射分数
        # shape: (seq_len, tagset_size)
        feats = self.hidden2tag(bert_encoded)
        return feats

    def neg_log_likelihood(self, sentence, tags):
        """
        计算负对数似然损失，用于训练
        """
        feats = self._get_bert_features(sentence)
        return self.crf.neg_log_likelihood(feats, tags)

    def forward(self, sentence):
        """
        前向传播，用于推理（解码）
        """
        feats = self._get_bert_features(sentence)
        return self.crf(feats)


# =================================================================================
# 4. 训练设置和主循环
# =================================================================================

# 模型实例化
# 请确保将 'bert-base-chinese' 替换为您的 MGEO 模型标识符
model = BERT_CRF(tag_to_ix)

# 将模型移动到GPU
model = model.to(device)
print(f"模型已移动到设备: {device}")

# 优化器
# AdamW 是训练 Transformer 模型的常用选择
optimizer = optim.AdamW(model.parameters(), lr=0.0001)

print("\n开始训练...")
# 训练循环
epochs = 10 # 实际任务需要更多轮次
for epoch in range(epochs):
    epoch_loss = 0
    
    # 使用 tqdm 创建进度条
    # 注意：这里的 enumerate(training_data) 对应你代码中的 enumerate(all_sentences)
    # 我们假设 all_sentences 是一个元组列表，每个元组包含 (句子, 标签)
    progress_bar = tqdm(training_data, desc=f"Epoch {epoch+1}/{epochs}")
    
    for sentence, tags in progress_bar:
        # 1. 清空梯度
        model.zero_grad()

        # 2. 准备数据
        # 将句子转为 token 列表
        sentence_tokens = list(sentence.replace(" ", ""))
        # 将标签转为 tensor
        targets = prepare_sequence(tags, tag_to_ix)

        # 3. 计算损失
        loss = model.neg_log_likelihood(sentence_tokens, targets)
        epoch_loss += loss.item()

        # 4. 反向传播和参数更新
        loss.backward()
        optimizer.step()
        
        progress_bar.set_postfix(loss=f"{loss.item():.4f}")
        
    print(f"Epoch {epoch+1} 完成, 平均损失: {epoch_loss / len(training_data):.4f}")


# =================================================================================
# 5. 推理/测试
# =================================================================================
print("\n训练完成，进行推理测试...")
with torch.no_grad():
    for sentence, tags in training_data:
        sentence_tokens = list(sentence.replace(" ", ""))
        score, path = model(sentence_tokens)
        
        predicted_tags = [ix_to_tag[i] for i in path]
        
        print("句子:", sentence)
        print("真实标签:", tags)
        print("预测标签:", predicted_tags)
        print("-" * 30)
