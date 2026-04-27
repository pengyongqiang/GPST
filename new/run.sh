#!/bin/bash

echo "Step 1: 训练模型"
python train.py

echo "Step 2: 执行推理"
python inference.py

echo "Step 3: 评估四元组结果"
python evaluate.py
