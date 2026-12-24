# 在苹果神经引擎（ANE）上跑 MOSS-Transcribe-Diarize

把 **[MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)**（0.9B，一个模型同时写出谁在什么时候说了什么）
放到 iPhone 和 Mac 的 **ANE** 上：最多 8 个人的实时转写，全部 8 位，在 iPhone 17 Pro Max 上占约 1.6 GB 内存。
另带一个 GPU（MLX）版本，实时逻辑相同，用来对比。

> 螺壳实验室的研究发布：这是一次实验，没有用在我们的产品里，不承诺支持和更新。

完整文章和数据：[在 Mac 和 iPhone 的 ANE 上运行 MOSS-Transcribe-Diarize](https://luoke.ai/zh/blog/moss-transcribe-diarize-ane-mac-iphone?utm_source=github&utm_medium=referral)

[English](README.md) · 全部数据和测法：[docs/results.md](docs/results.md) · [工程笔记](docs/engineering_notes.md)（英文）

| iPhone 17 Pro Max 实时转写，3 段录音，每段 8 人 | ANE | GPU（MLX Swift） |
|---|---|---|
| 模型文件 | 1.40 GB | **1.32 GB** |
| App 内存峰值 | **1.6 GB** | 2.6–2.9 GB |
| 一般更新（中位数） | 0.85–1.05 秒 | 1.0–1.1 秒 |
| 最慢一次更新 | **3.9–4.7 秒** | 6.3–8.2 秒 |
| 认对人：首次 / 再次发言 | 22/24、38/40 | 22/24、38/40 |
| 错词率 | 5.2 / 4.2 / 8.8% | **3.9 / 1.6 / 7.8%** |
| 连续 10 分钟、用电池：平均功率 | **6.3 W** | 6.7 W |
| … 一般更新，开头 → 结尾 | **1.0 → 1.05 秒** | 1.0 → 2.45 秒（手机发热降速） |
| … 超过 5 秒的更新 / 最慢 | **428 次中 5 次 / 15 秒** | 282 次中 25 次 / 19 秒 |

一句话：ANE 省内存，连续跑 10 分钟速度不掉；GPU 的文字更准，但手机会发热降速。

## 里面有什么

- `swift/`：iPhone 和 Mac 的实时运行时（`MossKit`）和命令行测试（`mossbench`）。编码器和解码器可选 ANE 或 GPU，含草稿校验、滑动窗口、声纹。
- `export/`：编码器转 Core ML，解码器转 Core AI，编码器和词表压到 8 位，声纹模型转 Core ML，以及 MLX 权重。
- `train/`：原编码器只认 30 秒输入，这里把它蒸馏成能跑短窗口。
- `moss_ane.py`、`gpu_mlx.py`：Mac 上的 Python 运行时（ANE、GPU）。`ref/`：原模型，作对照。
- `eval/`：短录音、多人对话、说话人评分。`tools/`：耗时分析和量化诊断。
- `scripts/`：安装、下载、构建、内存保护。

转换好的模型在 Hugging Face：**[luokelabs/MOSS-Transcribe-Diarize-CoreAI-ANE](https://huggingface.co/luokelabs/MOSS-Transcribe-Diarize-CoreAI-ANE)**（`ane/` 1.4 GB，`gpu/` 1.3 GB）。

## 要求

- macOS 27 / iOS 27（Core AI）、Xcode 27、Python 3.13。实测机器：iPhone 17 Pro Max、Mac mini M6（32 GB）、MacBook Pro M3 Pro。
- 磁盘留 15 GB 以上。空间不够时 macOS 会清掉编译好的程序，加载报 `nilError`（用 `fix_cache.py` 修）。
- iPhone App 需要 `com.apple.developer.kernel.increased-memory-limit` 权限。

## 运行和构建

下载模型后直接运行，命令见[英文 README](README.md#quick-start)。只有想改模型时才需要[自己构建](README.md#build-the-models-yourself)，短窗口编码器要先训练约 3 小时。构建脚本由实际构建时用的脚本整理而来，还没有从空目录完整跑过一遍。

## 怎么做到的

- **草稿校验**：每次更新都重听整个窗口，但上一次的答案会成批核对，一次最多 63 个词元，不用逐个重写。
- **短窗口编码器**：除了原来的 30 秒，还有 8 秒和 20 秒。在 M6 上，8 秒窗口只要 33 毫秒，30 秒要 143 毫秒。
- **滑动窗口**：满 75 秒就把前面定稿、重新开窗，所以录音长度不受限。切换时会把"谁是谁"一起交接过去。
- **声纹**：MOSS 常给回来说话的人换编号，用一个 13 MB 的声纹模型纠正。

## 局限

- 最多 8 个人；文字比 GPU 版错得多一些，多语言时更明显。
- 一开场就几个人抢着说，第一次发言可能认错人。
- 上面的耗电测试里，428 次更新有 5 次要 5–15 秒，主要在切窗口时。修复后同一段录音最慢一次是 3.5–4.7 秒。
- 一段录音里有多种语言时，MOSS 有时会接着用错的语言写，甚至直接翻译。现在每句话都会单独再听一遍来纠正，但个别词仍会写错。最新的几条规则在 iPhone 15 Plus 和 Mac 上测过，还没在 iPhone 17 Pro Max 上测，见[测试结果](docs/results.md)。
- iPhone 15 Plus 偏慢，不适合当实时字幕：文字最多晚约 9 秒，录 10 分钟后停止，最后一次更新要等 6–17 秒。
- iOS 不许 App 在后台用 GPU；ANE 版应该能继续，但没测过。
- 数据来自合成录音，多数只跑一次；没测过长会议。

## 许可

代码 Apache-2.0。原模型由 OpenMOSS 团队以 Apache-2.0 发布；声纹模型是 WeSpeaker ResNet34-LM（CC BY 4.0）。见 [NOTICE](NOTICE)。
