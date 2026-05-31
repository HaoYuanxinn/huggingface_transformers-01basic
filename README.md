# Hugging Face Transformers 基础入门

本项目是一个面向初学者的 Hugging Face Transformers 入门示例项目，使用 PyTorch 框架，围绕文本分类任务，演示 Transformers 常用组件的基本用法。

项目内容包括：

* 使用 `pipeline` 快速完成模型推理
* 使用 `AutoTokenizer` 将文本转换为模型输入
* 使用 `AutoModelForSequenceClassification` 加载文本分类模型
* 查看和理解模型 `Config`
* 使用 `datasets` 加载和处理数据集
* 使用 `evaluate` 计算 accuracy、precision、recall 和 F1
* 使用 `Trainer` 完成模型微调
* 保存模型并重新加载进行推理

## 项目结构

```text
.
├── data/
│   └── sentiment.csv
├── outputs/
├── check_env.py
├── config_demo.py
├── datasets_demo.py
├── evaluate_demo.py
├── model_demo.py
├── pipeline_demo.py
├── predict_demo.py
├── tokenizer_demo.py
├── trainer_demo.py
├── requirements.txt
└── README.md
```


* `check_env.py`：检查 PyTorch、CUDA 和 Transformers 环境
* `pipeline_demo.py`：演示 Transformers 的高级推理接口 `pipeline`
* `tokenizer_demo.py`：演示文本分词、编码、padding、truncation 和 tensor 转换
* `model_demo.py`：演示手动加载 tokenizer 和 model 进行推理
* `config_demo.py`：查看模型配置文件和标签映射关系
* `datasets_demo.py`：演示使用 `datasets` 加载和预处理 CSV 数据
* `evaluate_demo.py`：演示分类指标的计算方法
* `trainer_demo.py`：使用 `Trainer` 微调文本分类模型
* `predict_demo.py`：加载训练后的本地模型进行预测
* `requirements.txt`：项目依赖库

## 环境要求

建议使用 Python 3.10。

创建虚拟环境：

```bash
conda create -n hf python=3.10 -y
conda activate hf
```

安装 PyTorch：

```bash
pip install torch==2.2.1 torchvision==0.17.1 torchaudio==2.2.1 --index-url https://download.pytorch.org/whl/cu118
```

安装项目依赖：

```bash
pip install -r requirements.txt
```

## 依赖库

`requirements.txt` 内容示例：

```text
transformers==4.38.2
datasets==2.18.0
evaluate==0.4.1
accelerate==0.27.2
scikit-learn
pandas
numpy==1.26.4
sentencepiece
protobuf
```
