# 中文四元组抽取系统（基于 RoBERTa）

本项目基于 `plm/hfl_chinese-roberta-wwm-ext-large` 构建，支持中文仇恨文本中的四元组抽取（Target, Argument, Stance, Group）。

## 📦 项目结构

- `config.py`: 配置文件，包含模型路径、数据路径等
- `data_utils.py`: 数据加载与BIO标签处理
- `model.py`: 多任务模型结构
- `train.py`: 训练主流程
- `inference.py`: 推理脚本，输出四元组
- `evaluate.py`: 四元组级评估脚本
- `run.sh`: 一键运行训练-推理-评估流程

## 🚀 使用方式

```bash
# 安装依赖
pip install transformers scikit-learn tqdm torch

# 运行全流程
bash run.sh
