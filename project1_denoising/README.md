# Project1: 智能音频降噪系统

## 快速开始

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe project1_denoising\train\make_dataset.py --output data\processed\denoise --n-train 800 --n-val 100 --n-test 100
.\.venv\Scripts\python.exe project1_denoising\evaluate.py
.\.venv\Scripts\python.exe -m streamlit run project1_denoising\gui\app.py
```

`make_dataset.py` 默认生成 30 秒音频样本，覆盖 gaussian、impulse、environment、speech_babble、appliance 五类噪声。快速调试可加 `--duration-s 1.0`，正式验收建议使用默认 30 秒。

## 训练命令（当前可按需手动执行）

```powershell
.\.venv\Scripts\python.exe project1_denoising\train\train_unet1d.py --epochs 30 --gpu-fraction 0.7
.\.venv\Scripts\python.exe project1_denoising\train\train_classifier.py --epochs 15 --gpu-fraction 0.7
```

新增或重新生成五类噪声数据后，应重新运行分类器训练命令，使 GUI 的噪声类型预测与 `appliance` 标签一致。若旧四类 checkpoint 仍存在，GUI 会自动降级为频段诊断，不影响降噪和修复演示。

## 与题目1要求的对应关系

1. 数据采集与模拟：`train/make_dataset.py` 生成 30 秒 clean/noisy 配对数据，meta 记录采样率、时长、噪声类型和 SNR。
2. 算法设计：`algorithms/time_domain.py` 实现滑动平均和维纳滤波，`algorithms/freq_domain.py` 实现 FFT 阈值、频谱减法和小波去噪，`algorithms/dl_unet1d.py` 实现 CNN/U-Net 端到端降噪。
3. 音频修复：`algorithms/inpainting.py` 实现线性插值、LP 风格平滑和神经网络修复。
4. 分析评估：`evaluate.py` 输出 SNR、SegSNR、SI-SDR、STOI、LSD 和可选 PESQ，并保存波形、STFT、Mel 对比图。
5. 交互演示：`gui/app.py` 支持上传音频、选择算法、展示结果、MOS 打分、批量评估和噪声诊断。

PESQ 在 Windows 上可能需要额外 C++ 编译环境；本项目保留可选支持，未安装时以 N/A 显示，并继续使用其他客观指标完成评估。

## 目录说明

- `algorithms/`: 时域、频域、深度学习、修复算法
- `train/`: 数据集构建与训练脚本
- `tests/`: 单元与集成测试
- `results/`: 指标表、图片、MOS 评分
- `gui/`: Streamlit 可视化系统
- `report/`: 报告与 PDF 构建脚本
