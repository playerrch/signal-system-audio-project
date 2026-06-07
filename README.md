# 信号与系统课程项目

本仓库用于实现上海大学通信学院《信号与系统》课程项目，包含两个题目：

- 题目1：智能音频降噪系统（主目录：`project1_denoising`）
- 题目2：音频超分辨率系统（规划目录：`project2_super_resolution`）

## 1. 环境配置

在项目根目录执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

说明：

- `pesq` 在部分 Windows 环境可能编译失败，当前已按可选依赖处理。
- 若后续需启用 PESQ，请安装 Visual C++ Build Tools 后再单独安装。

## 2. 项目结构

```text
f:\cursor_project\信号\
├─ shared\
├─ data\
│  ├─ raw\
│  ├─ clean\
│  ├─ noise\
│  └─ processed\
├─ models_pretrained\
├─ project1_denoising\
│  ├─ algorithms\
│  ├─ train\
│  ├─ checkpoints\
│  ├─ gui\
│  ├─ tests\
│  ├─ results\
│  └─ report\
└─ .plans\
```

## 3. 题目1（音频降噪）最小运行流程

### 3.1 数据下载

```powershell
.\.venv\Scripts\python.exe shared\data_download.py
```

### 3.2 数据集构建

```powershell
.\.venv\Scripts\python.exe project1_denoising\train\make_dataset.py --output data\processed\denoise --n-train 800 --n-val 100 --n-test 100
```

默认每条样本时长为 30 秒，对应题目 1 “音频文件时长不少于 30 秒”的验收要求。若只做快速调试，可临时加 `--duration-s 1.0` 生成短样本。

噪声类型覆盖 `gaussian`、`impulse`、`environment`、`speech_babble`、`appliance`，分别对应高斯噪声、脉冲噪声、环境噪声、背景人声和电器噪声。

### 3.3 训练（当前对话按要求先不执行）

```powershell
.\.venv\Scripts\python.exe project1_denoising\train\train_unet1d.py --epochs 30 --gpu-fraction 0.7
.\.venv\Scripts\python.exe project1_denoising\train\train_classifier.py
```

若重新生成了包含 `appliance` 的五类数据，需要重新训练噪声分类器，旧四类 checkpoint 会在 GUI 中自动降级为仅展示频段诊断。

### 3.4 评估

```powershell
.\.venv\Scripts\python.exe project1_denoising\evaluate.py
```

### 3.5 启动 GUI

```powershell
.\.venv\Scripts\python.exe -m streamlit run project1_denoising\gui\app.py
```

## 4. 测试

```powershell
.\.venv\Scripts\python.exe -m pytest project1_denoising\tests
```

## 5. 报告构建

题目1报告目录为 `project1_denoising\report\`，后续通过 `build_pdf.ps1` 统一构建 PDF。
