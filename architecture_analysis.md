# Pipeline架构分析：全局变量 vs 类封装

## 当前代码分析

你当前使用的是全局变量方式：

```python
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

# 全局变量
task = Tasks.token_classification
model = 'iic/mgeo_geographic_elements_tagging_chinese_base'
pipeline_ins = pipeline(task=task, model=model, model_revision='master')

def predict(inputs: str):
    out = pipeline_ins(input=inputs)['output']
    # 处理输出...
```

## 方案对比

### 1. 全局变量方式

**优点：**
- 代码简单直接
- 模型只加载一次，内存效率高
- 函数调用简单，无需实例化

**缺点：**
- 全局状态难以管理
- 测试困难（难以mock）
- 多线程环境下可能有问题
- 不利于模块化和重用
- 如果需要多个不同模型，代码会变得混乱

### 2. 类封装方式

**优点：**
- 面向对象，封装性好
- 易于测试和mock
- 支持多个模型实例
- 配置管理更清晰
- 线程安全性更好
- 便于扩展和维护

**缺点：**
- 代码稍微复杂一些
- 需要实例化类

## 推荐方案

**建议使用类封装方式**，特别是在以下场景：

1. **生产环境**：需要更好的可维护性和扩展性
2. **多模型场景**：需要同时使用多个不同的模型
3. **团队开发**：需要更好的代码组织和测试
4. **长期项目**：需要考虑后续的功能扩展

## 实现建议

### 基础类封装版本
```python
class GeoTaggingPipeline:
    def __init__(self, model_name=None, model_revision='master'):
        self.task = Tasks.token_classification
        self.model_name = model_name or 'iic/mgeo_geographic_elements_tagging_chinese_base'
        self.model_revision = model_revision
        self.pipeline_ins = None
        self._initialize_pipeline()
    
    def _initialize_pipeline(self):
        self.pipeline_ins = pipeline(
            task=self.task, 
            model=self.model_name, 
            model_revision=self.model_revision
        )
    
    def predict(self, inputs: str):
        out = self.pipeline_ins(input=inputs)['output']
        return self._format_output(out)
    
    def _format_output(self, output):
        results = []
        for item in output:
            type_ = item['type']
            span = item['span']
            formatted = []
            
            if len(span) > 0:
                formatted.append((span[0], f"B-{type_}"))
                for ch in span[1:-1]:
                    formatted.append((ch, f"I-{type_}"))
                if len(span) > 1:
                    formatted.append((span[-1], f"E-{type_}"))
            
            results.extend(formatted)
        return results
```

### 高级版本（支持配置和多模型）
```python
from dataclasses import dataclass
from typing import Optional, List, Tuple

@dataclass
class ModelConfig:
    model_name: str
    model_revision: str = 'master'
    task: str = Tasks.token_classification

class GeoTaggingPipelineManager:
    def __init__(self):
        self.pipelines = {}
    
    def add_pipeline(self, name: str, config: ModelConfig):
        pipeline_ins = pipeline(
            task=config.task,
            model=config.model_name,
            model_revision=config.model_revision
        )
        self.pipelines[name] = pipeline_ins
    
    def predict(self, inputs: str, pipeline_name: str = 'default') -> List[Tuple[str, str]]:
        if pipeline_name not in self.pipelines:
            raise ValueError(f"Pipeline '{pipeline_name}' not found")
        
        pipeline_ins = self.pipelines[pipeline_name]
        out = pipeline_ins(input=inputs)['output']
        return self._format_output(out)
    
    def _format_output(self, output) -> List[Tuple[str, str]]:
        results = []
        for item in output:
            type_ = item['type']
            span = item['span']
            
            if len(span) > 0:
                results.append((span[0], f"B-{type_}"))
                for ch in span[1:-1]:
                    results.append((ch, f"I-{type_}"))
                if len(span) > 1:
                    results.append((span[-1], f"E-{type_}"))
        
        return results
```

## 使用示例

### 简单类版本使用
```python
# 初始化
geo_tagger = GeoTaggingPipeline()

# 使用
text = "我在北京市朝阳区工作"
results = geo_tagger.predict(text)
for char, tag in results:
    print(char, tag)
```

### 管理器版本使用
```python
# 初始化管理器
manager = GeoTaggingPipelineManager()

# 添加默认模型
default_config = ModelConfig(
    model_name='iic/mgeo_geographic_elements_tagging_chinese_base'
)
manager.add_pipeline('default', default_config)

# 可以添加更多模型
# other_config = ModelConfig(model_name='other_model')
# manager.add_pipeline('other', other_config)

# 使用
text = "我在北京市朝阳区工作"
results = manager.predict(text, 'default')
for char, tag in results:
    print(char, tag)
```

## 总结

1. **小型项目或快速原型**：可以使用全局变量方式
2. **正式项目或生产环境**：强烈建议使用类封装
3. **需要多模型支持**：使用管理器模式

类封装方式虽然代码稍微复杂，但在可维护性、可测试性和扩展性方面有明显优势，是更好的长期选择。
