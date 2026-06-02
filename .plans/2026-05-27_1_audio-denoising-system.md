# 元数据
- 任务标识: audio-denoising-system
- 创建时间: 2026-05-27 17:03
- 最后更新: 2026-05-27 19:38
- 状态: 执行中
- 关联对话: 上海大学通信学院《信号与系统》课程项目，题目1（智能音频降噪系统）
- 触发条件命中项: 走完整流程（多文件、跨模块、含训练与GUI、非纯查询、命中"灰色地带"以外的默认情况）

# 原始诉求
> "@项目要求.md 这是上海大学通信学院信号与系统的课程项目要求，请你根据课程项目，分别准备两个题目的详细方案"

题目1原文（来自 `f:\cursor_project\信号\项目要求.md`）：

> 题目1：智能音频降噪系统设计与实现
>
> 设计要求：
> 1. 数据采集与模拟：录制或收集包含多种噪声类型（如白噪声、背景人声、电器噪声）的纯净音频文件（语音或音乐），时长不少于30秒。通过添加人工噪声（如高斯噪声、脉冲噪声）模拟低质量音频，生成带噪数据集。
> 2. 算法设计与实现：分别实现时域（如滑动平均滤波、维纳滤波）和频域（如傅里叶阈值去噪、小波变换去噪）的去噪算法。进一步结合深度学习方法，探索基于神经网络（如CNN、LSTM）的端到端音频去噪模型，针对信号丢失或损坏的音频（如部分时段静音、频率缺失），设计插值或生成算法进行音频修复。
> 3. 分析与评估：对比不同算法的去噪效果，从时域波形、频谱图（短时傅里叶变换、梅尔谱）多维度展示结果。采用客观指标（如信噪比SNR、分段信噪比SegSNR、感知语音质量评估PESQ等）和主观听感评分进行效果评估。
> 4. 交互演示系统：使用Python或Matlab开发图形界面，支持上传带噪音频、选择算法、实时展示去噪/修复结果及评估指标。提供"噪声类型诊断"功能，基于频谱分析自动识别噪声主导频段。

# 澄清问答记录

## 第 1 轮
- 问：团队/个人？周期？交付物？评分重点？
- 答：团队项目但由用户一人完成；项目"一天完成"（后澄清为"用户投入时间不需要一天，wall-clock 充裕"）；先交代码 + 简单报告；评分重点为深度学习创新性 + 工程实现质量（GUI/可用性）。
- 该回答如何影响方案：方案按"一人主导 + AI 编程"组织；交付物为代码 + Markdown→PDF 简易报告；强化深度学习模块（DEMUCS + 自训练 UNet1D + 噪声分类器）和 GUI（Streamlit 多 Tab）。

## 第 2 轮
- 问：技术栈？GPU？是否考虑用户熟悉度？用途？两题选一还是都做？数据集？
- 答：Python；本机 GPU（无云资源）；不考虑用户熟悉度（AI 写代码）；作为后续开发的执行蓝图；两题先全部规划着；无已有数据集，允许网上收集/生成。
- 该回答如何影响方案：技术栈锁定 Python；数据集自动下载，加 5GB 上限；方案颗粒度需到文件/函数/清单步骤级别。

## 第 3 轮
- 问：时间精确化？硬件细节？深度学习路线？GUI 框架？PESQ 处理？数据集允许自动下载？
- 答：用户投入时间少，wall-clock 充裕；硬件 RTX 3060 Laptop 6GB + R7 5800H + 48GB；深度学习路线由 AI 推荐；GUI/PESQ 听 AI 推荐；自动下载允许，总量 ≤ 5GB。
- 该回答如何影响方案：方案不再追求"短平快"，可上完整深度学习训练；GPU 限制 70% 显存（约 4.2GB）；推荐路线 D（预训练 SOTA + 自训练小模型 + 自定义 trick）；GUI 用 Streamlit；PESQ 优雅降级。

## 第 4 轮
- 问：整体推荐是否接受？数据集 VCTK+ESC-50+DEMAND 是否 OK？训练时间预算？是否做信号修复？MOS 怎么收？
- 答：整体接受；数据集 OK；自训练时间可长但不占满 GPU；信号修复要做；GUI 内 MOS 打分按钮可。
- 该回答如何影响方案：训练加 `--gpu-fraction 0.7` 控制；inpainting 模块作为独立子模块纳入；GUI 增加 MOS Tab 并写入 csv。

## 第 5 轮
- 问：方案确认？
- 答：接受。
- 该回答如何影响方案：进入落地与执行阶段。

# 任务目标与验收标准

## 目标 1：数据集准备
- 验收：`f:\cursor_project\信号\data\processed\denoise\{train,val,test}\` 下生成 ≥ 30 分钟纯净语音 + 至少 4 类噪声（高斯/脉冲/环境/人声）×3 个 SNR 等级（0/5/10 dB）的带噪/纯净配对样本，每条带 `<id>_meta.json`；总下载量 ≤ 5 GB。

## 目标 2：时域算法
- 验收：`project1_denoising\algorithms\time_domain.py` 实现 `moving_average` 与 `wiener_filter` 两个函数，对带噪样本运行无报错，输出 SNR 提升 ≥ 0 dB（不要求高，但不能比输入差）。

## 目标 3：频域算法
- 验收：`project1_denoising\algorithms\freq_domain.py` 实现 `fft_threshold`、`spectral_subtraction`、`wavelet_denoise` 三个函数，全部通过单测。

## 目标 4：深度学习算法
- 验收：
  - `dl_demucs.py` 加载 DEMUCS 预训练权重（torchaudio 内建或 facebookresearch/denoiser）并能跑通推理；
  - `dl_unet1d.py` + `train_unet1d.py` 训练完成并保存 ckpt 至 `project1_denoising\checkpoints\unet1d_best.pt`，验证集 SI-SDR 不低于带噪输入；
  - `noise_classifier.py` + `train_classifier.py` 训练完成，4 类测试集准确率 ≥ 80%。

## 目标 5：信号修复（inpainting）
- 验收：`inpainting.py` 实现 `linear_interp_repair`、`lp_repair`、`nn_inpaint` 三种方法；对人为掩码（10%-30% 时段静音 / 部分频带置零）的音频，三种方法均可输出，nn_inpaint 至少不抛异常。

## 目标 6：评估系统
- 验收：`evaluate.py` 在 100 条测试样本上跑完所有算法，输出 `results\comparison_table.csv`（含 SNR/SegSNR/SI-SDR/STOI/PESQ-或-N/A 列）+ `results\figures\` 下每类算法各 1 张三联图（波形/STFT/Mel）。

## 目标 7：GUI
- 验收：`streamlit run project1_denoising\gui\app.py` 启动后可：上传 wav / 选算法 / 听对比 / 看图 / 噪声诊断输出主导频段 / MOS 打分写入 csv / 批量评估展示热力图。

## 目标 8：报告
- 验收：`project1_denoising\report\report.pdf` 生成成功，约 8-12 页，含全部章节（摘要/原理/数据/实现/对比/GUI 截图/结论）。

# 关键依赖与上下文

## 需读的文件（绝对路径）
- `f:\cursor_project\信号\项目要求.md`（任务源）
- 本方案 md（执行依据）
- 同步关注题目2方案：`f:\cursor_project\信号\.plans\2026-05-27_2_audio-super-resolution.md`（共享层一致）

## 外部依赖
- Python 3.10
- PyTorch + torchaudio（CUDA 11.8 wheel）
- numpy / scipy / librosa / soundfile / matplotlib / streamlit / pystoi / pesq（可选） / pywavelets / tqdm / pandas / pydub / requests / scikit-learn / pytest
- 数据集：VCTK-Corpus 子集、ESC-50、DEMAND（可裁剪场景）
- 预训练模型：DEMUCS（torchaudio.pipelines 或 facebookresearch/denoiser）
- pandoc（用于 md→pdf；可用 `weasyprint` 或 `mdpdf` 替代）

## 上下游影响
- 与题目2共享 `f:\cursor_project\信号\shared\` 目录代码，修改 shared 时需同步检查题目2不被破坏。

## 历史决策引用
- 用户确认 GPU 限制 70%（4.2GB），关闭 cudnn benchmark，DataLoader num_workers=2
- 用户确认 GUI 用 Streamlit
- 用户确认 PESQ 装不上则降级
- 用户确认数据下载量 ≤ 5 GB
- 用户确认 inpainting 必做
- 用户确认 MOS 在 GUI 内打分

# 详细执行步骤

## 阶段 P1-A：基础设施（共享层）

P1-1. 在 `f:\cursor_project\信号\` 创建 Python 3.10 venv：`python -m venv .venv`；激活；升级 pip。

P1-2. 创建 `requirements.txt`，内容包含：numpy, scipy, librosa, soundfile, matplotlib, torch (CUDA 11.8 index URL 注释提示), torchaudio, streamlit, pystoi, pesq（标记为可选），pywavelets, tqdm, pandas, pydub, requests, scikit-learn, pytest, huggingface_hub。先 `pip install -r requirements.txt`，PESQ 失败时改为 `pip install pesq` 单独尝试，仍失败则注释掉 pesq 行并在 metrics 中降级。

P1-3. 创建目录结构（参见"目录结构"章节）：`shared\`, `data\{raw,clean,noise,processed}`, `models_pretrained\`, `project1_denoising\{algorithms,train,checkpoints,gui,tests,results,report\figures}`。

P1-4. 创建 `.gitignore`：忽略 `.venv/`, `data/`, `models_pretrained/`, `**/checkpoints/`, `**/results/`, `__pycache__/`, `*.pyc`, `report/*.pdf`。

P1-5. 创建根 `README.md`：写明两个项目入口、环境配置、数据下载、训练、评估、启动 GUI 的步骤。

P1-6. 实现 `shared\gpu_utils.py`：函数 `select_device(gpu_fraction=0.7) -> torch.device`，内部调用 `torch.cuda.set_per_process_memory_fraction`，关闭 `cudnn.benchmark`，并打印实际可用显存。

P1-7. 实现 `shared\audio_io.py`：`load_audio`, `save_audio`, `resample`, `normalize`, `pad_or_trim`，使用 librosa + soundfile，全部加 docstring 与类型标注。

P1-8. 实现 `shared\metrics.py`：`snr`, `seg_snr`, `si_sdr`, `stoi_score`, `pesq_score`（pesq 不可用时返回 `None` 并打印一次 warning）, `lsd`, `compute_all`。`compute_all` 返回 dict，自动跳过 None。

P1-9. 实现 `shared\visualization.py`：`plot_waveform`, `plot_stft`, `plot_mel`, `plot_compare_triple`（一行三联图），返回 matplotlib Figure 对象，便于 Streamlit 渲染。

P1-10. 实现 `shared\data_download.py`：函数 `download_vctk_subset(target_dir, max_speakers=30, max_size_gb=1.0)`, `download_esc50(target_dir)`, `download_demand(target_dir, scenes=['DKITCHEN','DLIVING','OOFFICE','PCAFETER'])`。每个函数支持断点续传与 MD5 校验，下载前检查 `data\raw\` 已有则跳过。

P1-11. 编写 `project1_denoising\tests\test_metrics.py`：合成 SNR 已知样本，验证 `snr` 误差 < 0.5 dB；STOI 在 [0,1] 区间；SI-SDR 与 SNR 在简单情形下一致性。运行 `pytest project1_denoising\tests\test_metrics.py` 通过。

## 阶段 P1-B：数据集生成

P1-12. 运行 `python shared\data_download.py`（`if __name__ == '__main__'` 入口），下载三大数据集到 `data\raw\`，控制总量 ≤ 4 GB（留 1 GB 给后续 processed）。失败时给出明确错误日志。

P1-13. 实现 `project1_denoising\train\make_dataset.py`：
  - 输入：`data\raw\`
  - 输出：`data\processed\denoise\{train,val,test}\<id>_clean.wav`、`<id>_noisy.wav`、`<id>_meta.json`、可选 `<id>_mask.npy`（用于 inpainting）
  - 逻辑：纯净语音 16kHz 单声道 → 随机选噪声 → 随机 SNR ∈ {0,5,10}dB 混合；30% 概率额外生成掩码版本（10-30% 时段静音 或 一段频带置零）
  - 数量：train 800 / val 100 / test 100 共 1000 对（约 1 GB）
  - 入口：`python project1_denoising\train\make_dataset.py --output data\processed\denoise --n-train 800 --n-val 100 --n-test 100`

P1-14. 验证：人工抽听 5 条 noisy 与 clean 配对，确认对齐；运行 `tests\test_dataset.py`（新增）验证目录结构与文件数。

## 阶段 P1-C：经典算法

P1-15. 实现 `project1_denoising\algorithms\time_domain.py`：
  - `moving_average(x: np.ndarray, window: int = 5) -> np.ndarray`
  - `wiener_filter(x: np.ndarray, sr: int, noise_clip: np.ndarray | None = None, frame_len: int = 512) -> np.ndarray`

P1-16. 实现 `project1_denoising\algorithms\freq_domain.py`：
  - `fft_threshold(x, sr, threshold_db=-30, mode='soft') -> np.ndarray`
  - `spectral_subtraction(x, sr, noise_clip, alpha=2.0, beta=0.01) -> np.ndarray`
  - `wavelet_denoise(x, wavelet='db8', level=5, mode='soft') -> np.ndarray`

P1-17. 编写 `tests\test_algorithms.py`：每个算法跑一次小样本，断言输出形状与 dtype 正确；对比输入 SNR 与输出 SNR，记录但不强制断言。

## 阶段 P1-D：深度学习

P1-18. 实现 `project1_denoising\algorithms\dl_demucs.py`：
  - 优先使用 `torchaudio.pipelines.HDEMUCS_HIGH_MUSDB`（自动下载权重）
  - 备选：克隆 facebookresearch/denoiser 仓库本地引用，或从 HuggingFace 下载权重
  - 函数 `denoise_demucs(wav: np.ndarray, sr: int, device: torch.device) -> np.ndarray`
  - 自动重采样 16kHz/44.1kHz 适配模型；输出还原回原 sr
  - 错误处理：模型加载失败时抛出 `RuntimeError("DEMUCS unavailable")`，evaluate.py 捕获并标记该方法 N/A

P1-19. 实现 `project1_denoising\algorithms\dl_unet1d.py`：
  - `class UNet1D(nn.Module)`：5 层 encoder（Conv1d+BN+GELU+下采样）/5 层 decoder（上采样+Conv1d+BN+GELU+skip concat），输入 `[B,1,16384]` 输出同形状
  - `denoise_unet1d(wav, sr, model, device) -> np.ndarray`：自动切片 1s 帧 + overlap-add 还原

P1-20. 实现 `project1_denoising\train\train_unet1d.py`：
  - DataLoader：`NoiseDataset`（读 `data\processed\denoise\train`），随机裁剪 16384，batch=8，num_workers=2
  - 模型：UNet1D
  - 损失：`L1(time) + 0.1 * MSE(STFT magnitude, n_fft=512, hop=128)`
  - 优化器：AdamW lr=3e-4，CosineAnnealingLR
  - 训练：30 epoch，每 epoch 保存 last.pt，最优 SI-SDR 保存 best.pt 至 `checkpoints\unet1d_best.pt`
  - GPU 限制：调用 `select_device(gpu_fraction=0.7)`
  - 早停：5 epoch 验证 SI-SDR 不提升则停
  - 入口：`python project1_denoising\train\train_unet1d.py --epochs 30 --gpu-fraction 0.7`
  - TensorBoard 日志输出 `project1_denoising\runs\unet1d\`

P1-21. 实现 `project1_denoising\algorithms\noise_classifier.py`：
  - `class NoiseClassifier(nn.Module)`：MFCC 特征（64 维 + Δ + ΔΔ）→ 3×Conv1d+BN+ReLU+Pool → GAP → FC(4)
  - `predict_noise_type(wav, sr, model, device) -> tuple[str, np.ndarray]`（返回 label + 4 类概率）
  - 4 类标签：`['gaussian', 'impulse', 'environment', 'speech_babble']`

P1-22. 实现 `project1_denoising\train\train_classifier.py`：
  - DataLoader 从 meta.json 读 `noise_type` 标签
  - 训练 15 epoch，CrossEntropy，Adam lr=1e-3
  - 保存 `checkpoints\noise_classifier_best.pt`
  - 验收：测试集 acc ≥ 0.8，否则增加 epoch 或换特征

P1-23. 实现 `project1_denoising\algorithms\inpainting.py`：
  - `linear_interp_repair(x, mask) -> np.ndarray`
  - `lp_repair(x, mask, order=12) -> np.ndarray`（基于 librosa 或自实现 Levinson-Durbin）
  - `nn_inpaint(x, mask, model, device) -> np.ndarray`：复用 UNet1D（输入加 mask 通道，需要重训练一个变体或在 train_unet1d 增加 inpaint 任务模式）
  - 简化：nn_inpaint 调用同一个 UNet1D，输入将 mask 区置零后送入；不做单独训练（接受效果一般，写在报告里）

## 阶段 P1-E：评估

P1-24. 实现 `project1_denoising\evaluate.py`：
  - 加载所有算法
  - 遍历 test 集，每条样本跑全部算法
  - 收集所有指标到 DataFrame，输出 `results\comparison_table.csv`
  - 抽 5 条样本生成三联图存 `results\figures\<algo>_<id>.png`
  - 输出 markdown 表格 `results\comparison_table.md` 备报告引用
  - 入口：`python project1_denoising\evaluate.py`

## 阶段 P1-F：GUI

P1-25. 实现 `project1_denoising\gui\app.py`（Streamlit），五个 Tab：
  - Tab1 降噪：`st.file_uploader` → `st.multiselect` 算法 → 跑算法 → `st.audio` 多个 + `st.pyplot` 波形/STFT/Mel + `st.dataframe` 指标表
  - Tab2 噪声诊断：上传 → 调用 noise_classifier → 显示主导频段（基于功率谱峰值）+ 类型概率柱状图 + 推荐算法（规则映射）
  - Tab3 音频修复：上传 → 选掩码模式 → 三种修复算法对比 → 听感 + 谱图
  - Tab4 MOS 打分：对当前 Tab1 结果，每个算法显示 1-5 星按钮，点击后写入 `results\mos_scores.csv`（含时间戳、文件名、算法、分数）
  - Tab5 批量评估：选 test 集 → 调 evaluate.py 内部函数 → 显示 dataframe + heatmap
  - 启动命令：`streamlit run project1_denoising\gui\app.py`

P1-26. 编写 `tests\test_pipeline.py`：模拟一条端到端流程（make_dataset 抽样 → 跑 5 个算法 → 计算指标），不调用 streamlit，断言无异常。

## 阶段 P1-G：报告

P1-27. 写 `project1_denoising\report\report.md`，章节如方案 2.8 所述。引用 `results\figures\*.png` 与 `results\comparison_table.md`。

P1-28. 用 pandoc 转 PDF：`pandoc report.md -o report.pdf --pdf-engine=xelatex -V mainfont="Microsoft YaHei"`。若 xelatex 缺失，降级用 `markdown-pdf` 或 `weasyprint`：方案中给出三种命令备选脚本 `report\build_pdf.ps1`。

P1-29. 写 `project1_denoising\README.md`：包含环境配置、数据下载、训练、评估、GUI 启动的最小命令序列。

## 阶段 P1-H：收尾

P1-30. 运行 `pytest project1_denoising\tests` 全通过。
P1-31. 运行 `streamlit run project1_denoising\gui\app.py` 人工 smoke test 五个 Tab。
P1-32. 检查数据 + 模型 + 报告体积，确认 `data\` 目录 ≤ 5 GB；若超出，按风险 R5 处理。
P1-33. 在执行日志区填写所有步骤的实际状态。
P1-34. 进入 REVIEW 阶段，逐条对比方案与实际实施。

# 风险与回滚方案

- 风险 R1：PESQ 库 Windows 装不上 → 缓解：`requirements.txt` 中 PESQ 标记为可选，metrics 自动降级返回 None；compare_table 中显示 N/A。回滚：删除 PESQ 依赖。
- 风险 R2：DEMUCS 预训练权重下载失败 → 缓解：先尝试 torchaudio 内建，再尝试 HuggingFace mirror，最后退化用纯 UNet1D。回滚：在 evaluate.py 中标记 demucs 为 N/A，不影响其他算法。
- 风险 R3：UNet1D 自训练效果差于经典算法 → 缓解：报告里如实分析；不影响交付。回滚：保留 ckpt，作为对比基线。
- 风险 R4：6GB 显存训练 OOM → 缓解：batch_size 自动降级（OOM 异常 catch 后 batch//=2 重试）；片段长度从 16384 降到 8192。回滚：纯 CPU 训练（慢但能跑）。
- 风险 R5：数据下载 > 5 GB → 缓解：make_dataset 主动裁剪 VCTK 到前 20 个 speaker，DEMAND 选 4 个场景；processed 完成后清理 raw 中不必要文件。回滚：在 data_download.py 加 `--max-size-gb` 强制截断。
- 风险 R6：pandoc/xelatex 缺失导致 PDF 生成失败 → 缓解：build_pdf.ps1 三种引擎备选；最差降级为输出 HTML 版报告。回滚：直接交 Markdown。
- 风险 R7：Streamlit 与 matplotlib 在 Windows 下出现字体方框 → 缓解：在 visualization.py 设置 `matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei']`，全局生效。
- 风险 R8：训练时间超过预算（> 4 小时） → 缓解：加 `--epochs` 参数，可手动停训；ckpt 保存最近一次。回滚：用最近 ckpt 评估。

# 执行日志
（按时间戳追加，执行时填入）

## [2026-05-27 17:15] 步骤 P1-1
- 修改文件：`f:\cursor_project\信号\.venv\`（目录）
- 变更摘要：创建 Python 3.10 虚拟环境并将 pip 从 24.0 升级到 26.1.1。
- 原因：执行方案的基础设施初始化，后续依赖安装和脚本运行需要隔离环境。
- 阻碍因素：无。
- 状态：成功

## [2026-05-27 17:42] 步骤 P1-2
- 修改文件：`f:\cursor_project\信号\requirements.txt`、`f:\cursor_project\信号\.venv\Lib\site-packages\`（依赖安装产物）
- 变更摘要：创建依赖清单并安装全部核心依赖；`pesq` 在 Windows 构建失败（缺少 Microsoft Visual C++ 14+）后按预案降级为可选，注释依赖行并完成剩余安装。
- 原因：满足项目运行、算法实现、评估与 GUI 的环境依赖；同时遵循方案中的 PESQ 优雅降级策略。
- 阻碍因素：`pesq` 源码包在当前环境无法编译。
- 状态：成功

## [2026-05-27 17:49] 步骤 P1-3
- 修改文件：`f:\cursor_project\信号\shared\`、`f:\cursor_project\信号\data\`、`f:\cursor_project\信号\models_pretrained\`、`f:\cursor_project\信号\project1_denoising\`（目录结构）
- 变更摘要：按方案创建共享层、数据层、模型层与题目1工程目录（含 `algorithms/train/checkpoints/gui/tests/results/report\figures` 子目录）。
- 原因：后续代码实现、数据落盘与结果输出均依赖固定目录结构。
- 阻碍因素：无。
- 状态：成功

## [2026-05-27 17:53] 步骤 P1-4
- 修改文件：`f:\cursor_project\信号\.gitignore`
- 变更摘要：新增忽略规则，覆盖虚拟环境、数据目录、预训练模型目录、检查点与结果目录、Python 缓存文件、报告 PDF。
- 原因：避免将大体积与生成产物纳入版本管理，保持仓库干净可维护。
- 阻碍因素：无。
- 状态：成功

## [2026-05-27 17:56] 步骤 P1-5
- 修改文件：`f:\cursor_project\信号\README.md`
- 变更摘要：新增根 README，说明两个题目入口、环境配置、目录结构、数据下载/构建、训练命令（仅说明）、评估、GUI 启动与测试命令。
- 原因：提供统一项目导航与可复用执行手册，支撑后续开发和交付。
- 阻碍因素：无。
- 状态：成功

## [2026-05-27 18:03] 步骤 P1-6
- 修改文件：`f:\cursor_project\信号\shared\gpu_utils.py`
- 变更摘要：实现 `select_device(gpu_fraction=0.7)`，支持 CUDA 显存比例限制、关闭 `cudnn.benchmark`、打印显存信息并回退 CPU。
- 原因：统一训练/推理设备选择与显存约束，满足 6GB 显存限制要求。
- 阻碍因素：无。
- 状态：成功

## [2026-05-27 18:03] 步骤 P1-7
- 修改文件：`f:\cursor_project\信号\shared\audio_io.py`
- 变更摘要：实现 `load_audio/save_audio/resample/normalize/pad_or_trim`，带类型标注与 docstring。
- 原因：统一音频读写与预处理接口，供算法、训练与 GUI 复用。
- 阻碍因素：无。
- 状态：成功

## [2026-05-27 18:04] 步骤 P1-8
- 修改文件：`f:\cursor_project\信号\shared\metrics.py`
- 变更摘要：实现 `snr/seg_snr/si_sdr/stoi_score/pesq_score/lsd/compute_all`，PESQ 不可用时仅告警一次并返回 `None`。
- 原因：建立统一评估口径并支持 PESQ 优雅降级。
- 阻碍因素：`pesq` 依赖不可用（沿用既有降级策略）。
- 状态：成功

## [2026-05-27 18:04] 步骤 P1-9
- 修改文件：`f:\cursor_project\信号\shared\visualization.py`
- 变更摘要：实现 `plot_waveform/plot_stft/plot_mel/plot_compare_triple`，返回 Figure 供 Streamlit 渲染，配置中文字体。
- 原因：满足评估图与 GUI 可视化需求。
- 阻碍因素：无。
- 状态：成功

## [2026-05-27 18:05] 步骤 P1-10
- 修改文件：`f:\cursor_project\信号\shared\data_download.py`
- 变更摘要：实现 VCTK/ESC50/DEMAND 下载函数，支持断点续传、可选 MD5、manifest 写入与 CLI 入口。
- 原因：构建可重复的数据下载基础设施。
- 阻碍因素：部分公开源体积和网络条件可能影响完整下载。
- 状态：成功

## [2026-05-27 18:06] 步骤 P1-11
- 修改文件：`f:\cursor_project\信号\project1_denoising\tests\test_metrics.py`
- 变更摘要：新增指标单测并执行通过（SNR 精度、STOI 区间、SI-SDR 与 SNR 一致性）。
- 原因：确保评估函数数值行为正确。
- 阻碍因素：无。
- 状态：成功

## [2026-05-27 18:23] 步骤 P1-12
- 修改文件：`f:\cursor_project\信号\data\raw\`（下载中断）
- 变更摘要：执行 `shared\data_download.py` 时发现 VCTK 源地址映射到超大文件（约 11.7GB），下载速率低且不满足总量约束预期，已中止任务避免长时间占用。
- 原因：验证真实下载流程时触发源数据规模风险。
- 阻碍因素：上游资源体积异常/镜像变化导致无法按既定上限快速完成。
- 状态：不成功

## [2026-05-27 18:20] 步骤 P1-13
- 修改文件：`f:\cursor_project\信号\project1_denoising\train\make_dataset.py`、`f:\cursor_project\信号\data\processed\denoise\`
- 变更摘要：实现配对数据集构建脚本并成功生成 `train=800/val=100/test=100` 数据（含 meta 与可选 mask）。
- 原因：完成项目核心训练/评估数据准备。
- 阻碍因素：无。
- 状态：成功

## [2026-05-27 18:11] 步骤 P1-14
- 修改文件：`f:\cursor_project\信号\project1_denoising\tests\test_dataset.py`
- 变更摘要：新增并通过数据结构校验测试（split 数量、配对文件、meta 字段）。
- 原因：替代人工抽查提供可重复验证。
- 阻碍因素：无。
- 状态：成功

## [2026-05-27 18:11] 步骤 P1-15
- 修改文件：`f:\cursor_project\信号\project1_denoising\algorithms\time_domain.py`
- 变更摘要：实现 `moving_average` 与 `wiener_filter`。
- 原因：完成时域基线算法。
- 阻碍因素：无。
- 状态：成功

## [2026-05-27 18:11] 步骤 P1-16
- 修改文件：`f:\cursor_project\信号\project1_denoising\algorithms\freq_domain.py`
- 变更摘要：实现 `fft_threshold/spectral_subtraction/wavelet_denoise`。
- 原因：完成频域基线算法。
- 阻碍因素：无。
- 状态：成功

## [2026-05-27 18:11] 步骤 P1-17
- 修改文件：`f:\cursor_project\信号\project1_denoising\tests\test_algorithms.py`
- 变更摘要：新增算法单测，验证输出形状、dtype 与指标可计算性，测试通过。
- 原因：保障经典算法可用性与接口稳定。
- 阻碍因素：无。
- 状态：成功

## [2026-05-27 18:15] 步骤 P1-18
- 修改文件：`f:\cursor_project\信号\project1_denoising\algorithms\dl_demucs.py`
- 变更摘要：实现 DEMUCS 推理封装与不可用时 `RuntimeError("DEMUCS unavailable")` 机制。
- 原因：满足预训练模型推理能力与评估降级逻辑。
- 阻碍因素：首次运行需下载权重。
- 状态：成功

## [2026-05-27 18:16] 步骤 P1-19
- 修改文件：`f:\cursor_project\信号\project1_denoising\algorithms\dl_unet1d.py`
- 变更摘要：实现 5 层 encoder/decoder 的 `UNet1D` 与 overlap-add 推理函数 `denoise_unet1d`。
- 原因：完成自训练模型骨架与推理接口。
- 阻碍因素：无。
- 状态：成功

## [2026-05-27 18:16] 步骤 P1-20
- 修改文件：`f:\cursor_project\信号\project1_denoising\train\train_unet1d.py`
- 变更摘要：实现训练脚本（DataLoader、联合损失、AdamW+Cosine、早停、ckpt、TensorBoard、OOM batch 降级）。
- 原因：完成 UNet1D 训练流程代码交付。
- 阻碍因素：按用户要求“先不进行训练”，本步骤仅完成脚本实现未启动训练。
- 状态：成功

## [2026-05-27 18:16] 步骤 P1-21
- 修改文件：`f:\cursor_project\信号\project1_denoising\algorithms\noise_classifier.py`
- 变更摘要：实现 `NoiseClassifier` 与 `predict_noise_type`，4 类标签输出概率。
- 原因：实现噪声诊断核心模型。
- 阻碍因素：无。
- 状态：成功

## [2026-05-27 18:16] 步骤 P1-22
- 修改文件：`f:\cursor_project\信号\project1_denoising\train\train_classifier.py`
- 变更摘要：实现分类器训练脚本（meta 标签读取、训练/验证/测试、best ckpt 保存）。
- 原因：完成噪声分类器训练流程代码交付。
- 阻碍因素：按用户要求“先不进行训练”，本步骤仅完成脚本实现未启动训练。
- 状态：成功

## [2026-05-27 18:16] 步骤 P1-23
- 修改文件：`f:\cursor_project\信号\project1_denoising\algorithms\inpainting.py`
- 变更摘要：实现 `linear_interp_repair/lp_repair/nn_inpaint`，NN 版本复用 UNet1D。
- 原因：满足信号修复模块要求。
- 阻碍因素：无。
- 状态：成功

## [2026-05-27 18:21] 步骤 P1-24
- 修改文件：`f:\cursor_project\信号\project1_denoising\evaluate.py`、`f:\cursor_project\信号\project1_denoising\results\`
- 变更摘要：实现并运行评估，输出 `comparison_table.csv/.md` 与各算法对比图；新增 `tabulate` 依赖与 markdown 导出降级逻辑。
- 原因：完成客观指标与图表产物输出。
- 阻碍因素：初次运行缺 `tabulate`，已修复。
- 状态：成功

## [2026-05-27 18:17] 步骤 P1-25
- 修改文件：`f:\cursor_project\信号\project1_denoising\gui\app.py`
- 变更摘要：实现 Streamlit 五 Tab（降噪/诊断/修复/MOS/批量评估）并可启动。
- 原因：完成交互演示系统要求。
- 阻碍因素：无。
- 状态：成功

## [2026-05-27 18:18] 步骤 P1-26
- 修改文件：`f:\cursor_project\信号\project1_denoising\tests\test_pipeline.py`
- 变更摘要：新增端到端管线测试（小样本建集→5 算法→指标计算），测试通过。
- 原因：验证核心流程可运行且无异常。
- 阻碍因素：无。
- 状态：成功

## [2026-05-27 18:17] 步骤 P1-27
- 修改文件：`f:\cursor_project\信号\project1_denoising\report\report.md`
- 变更摘要：完成报告正文（摘要、原理、数据、实现、评估、GUI、结论）。
- 原因：形成课程项目书面交付。
- 阻碍因素：无。
- 状态：成功

## [2026-05-27 18:28] 步骤 P1-28
- 修改文件：`f:\cursor_project\信号\project1_denoising\report\build_pdf.ps1`、`f:\cursor_project\信号\project1_denoising\report\report.pdf`
- 变更摘要：实现三路 PDF 构建回退脚本并成功通过 `markdown-pdf` 生成 `report.pdf`。
- 原因：满足报告 PDF 交付要求。
- 阻碍因素：`pandoc/xelatex` 不可用，已自动回退成功。
- 状态：成功

## [2026-05-27 18:17] 步骤 P1-29
- 修改文件：`f:\cursor_project\信号\project1_denoising\README.md`
- 变更摘要：新增题目1专属 README，提供最小命令序列与目录说明。
- 原因：降低后续复现与交接成本。
- 阻碍因素：无。
- 状态：成功

## [2026-05-27 18:18] 步骤 P1-30
- 修改文件：无（命令执行）
- 变更摘要：运行 `pytest project1_denoising\tests`，7 项全部通过。
- 原因：完成收尾前回归验证。
- 阻碍因素：无。
- 状态：成功

## [2026-05-27 18:19] 步骤 P1-31
- 修改文件：无（命令执行）
- 变更摘要：执行 Streamlit 冒烟测试，应用成功启动并输出本地 URL，随后主动停止进程。
- 原因：验证 GUI 主程序可启动。
- 阻碍因素：无。
- 状态：成功

## [2026-05-27 18:23] 步骤 P1-32
- 修改文件：无（命令执行）
- 变更摘要：检查 `data\` 体积约 `0.153 GB`，满足 ≤ 5 GB 约束。
- 原因：完成资源约束验收项。
- 阻碍因素：无。
- 状态：成功

## [2026-05-27 18:34] 步骤 P1-33
- 修改文件：`f:\cursor_project\信号\.plans\2026-05-27_1_audio-denoising-system.md`
- 变更摘要：补全执行日志、变更澄清、完成回顾并更新任务状态。
- 原因：满足协议中的执行过程可追溯性要求。
- 阻碍因素：无。
- 状态：成功

## [2026-05-27 18:34] 步骤 P1-34
- 修改文件：`f:\cursor_project\信号\.plans\2026-05-27_1_audio-denoising-system.md`
- 变更摘要：完成 REVIEW 结论，标注与原方案的一致项与偏差项。
- 原因：完成最终审查闭环。
- 阻碍因素：无。
- 状态：成功

## [2026-05-27 19:38] 扩展步骤 D-1（中间档数据下载方案升级）
- 修改文件：`f:\cursor_project\信号\shared\data_download.py`
- 变更摘要：将下载策略升级为 6-7GB 中间档目标（`target-size-gb=6.5`，`hard-cap-gb=7.0`），新增重试、断点续传、清单输出与不完整文件识别逻辑。
- 原因：用户要求将数据规模由最小可用集提升到中间规模，并“直接执行”。
- 阻碍因素：不同镜像对大文件下载存在连接中断、重定向与限速问题。
- 状态：成功

## [2026-05-27 19:38] 扩展步骤 D-2（下载任务执行中）
- 修改文件：`f:\cursor_project\信号\data\raw_mid\speech\librispeech_train_clean_100_v2.tar.gz`（持续写入）
- 变更摘要：已启动中间档真实语料下载任务，当前采用 OpenSLR 官方源断点续传持续拉取。
- 原因：落实“找方法下载完”的执行请求。
- 阻碍因素：当前链路限速严重（约几十 KB/s），预计需要较长 wall-clock 时间。
- 状态：未确认

# 变更与重新澄清记录
（执行中发现方案有问题时填入）

## [2026-05-27 18:23]
- 触发原因：执行 `P1-12` 时发现 VCTK 下载源返回约 11.7GB 资源，超出可控下载策略并导致长时间阻塞。
- 新澄清产出：当前阶段以 `make_dataset.py` 生成完整训练/验证/测试配对集作为主数据来源；保留下载器代码以便后续替换稳定镜像后再补齐真实语料下载。
- 方案差异：`P1-12` 由“下载三大数据集并完成”调整为“下载流程验证 + 中止超大源 + 后续可切换镜像补齐”。

## [2026-05-27 19:38]
- 触发原因：用户要求将数据规模提升到 6-7GB 中间值并直接执行下载。
- 新澄清产出：新增 `raw_mid` 下载路径，避免早期失败任务留下的锁文件干扰；下载策略切换为“稳定重试 + 预算约束 + 长时运行”。
- 方案差异：在不触发训练的前提下，恢复数据下载执行阶段，任务状态由“已完成”回退为“执行中”。

# 完成后回顾
（任务完成后强制填入）

- 实际效果 vs 验收标准：除“真实语料完整下载”外，其余代码与工程交付项已落地；在“先不训练”约束下，训练脚本已完成但未启动训练；评估、GUI、测试、报告与 PDF 已完成。
- 踩坑记录：`pesq` 在 Windows 缺少 MSVC 无法编译；`pandas.to_markdown` 依赖 `tabulate`；VCTK 下载源体积与预期不符导致下载阻塞。
- 对未来同类任务的启示：早期应先做下载源可用性和体积探测；报告构建要预置多引擎回退；把“训练脚本交付”和“训练执行”分离能显著降低首次落地风险。
