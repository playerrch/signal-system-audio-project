# Project1: 智能音频降噪系统

## 快速开始

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe project1_denoising\train\make_dataset.py --output data\processed\denoise --n-train 800 --n-val 100 --n-test 100
.\.venv\Scripts\python.exe project1_denoising\evaluate.py
.\.venv\Scripts\python.exe -m streamlit run project1_denoising\gui\app.py
```

## 训练命令（当前可按需手动执行）

```powershell
.\.venv\Scripts\python.exe project1_denoising\train\train_unet1d.py --epochs 30 --gpu-fraction 0.7
.\.venv\Scripts\python.exe project1_denoising\train\train_classifier.py --epochs 15 --gpu-fraction 0.7
```

## 目录说明

- `algorithms/`: 时域、频域、深度学习、修复算法
- `train/`: 数据集构建与训练脚本
- `tests/`: 单元与集成测试
- `results/`: 指标表、图片、MOS 评分
- `gui/`: Streamlit 可视化系统
- `report/`: 报告与 PDF 构建脚本
