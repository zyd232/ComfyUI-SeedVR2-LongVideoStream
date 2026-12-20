<div align="center">

# SeedVR2 Long Video Stream

[![English](https://img.shields.io/badge/English-README-blue)](README.md)

**在 ComfyUI 里用 SeedVR2 放大长视频：分窗落盘、支持断点续跑，不用把整条片子塞进内存。**

</div>

## 这是什么？

这是一个 ComfyUI 自定义节点。它把视频分成互相重叠的几段，用 SeedVR2 逐段放大并写到磁盘，再把重叠部分融合成一条完整的 MP4。已完成的窗口会保存为检查点，任务中断或失败后支持断点续跑。

输入端支持 ComfyUI 原生 **VIDEO**（长视频推荐），也支持 VHS 处理后的 **IMAGE** 帧批次。模型和 VAE 用 ComfyUI 自带的加载器提供，本插件不包含模型权重。

## 安装

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/zyd232/ComfyUI-SeedVR2-LongVideoStream.git
```

重启 ComfyUI，在节点菜单里搜索 **SeedVR2 Long Video Stream**，分类是 `SeedVR2 / Long Video`。

**需要什么**

- 带原生 SeedVR2 节点的 ComfyUI（开发时使用 0.48.0）。
- 已下载的 SeedVR2 模型和配套 VAE，用 `UNETLoader` 和 `VAELoader` 加载。
- 默认编码器需要支持 `libx264` 的 FFmpeg。节点按 `SEEDVR2_FFMPEG` 环境变量 → `PATH` → `imageio-ffmpeg` 自带版本的顺序查找。
- 只有使用 IMAGE 输入路线时才需要 Video Helper Suite（VHS）。

## 快速上手

### 路线 A：原生 VIDEO（长视频推荐）

1. 添加 `Load Video`、`UNETLoader`（选 SeedVR2 模型）、`VAELoader`（选配套 SeedVR2 VAE）和 `SeedVR2 Long Video Stream`。
2. 这样连线：

| 从哪个输出 | 接到节点的哪个输入 |
|---|---|
| `Load Video` → `VIDEO` | `video` |
| `UNETLoader` → `MODEL` | `model` |
| `VAELoader` → `VAE` | `vae` |

3. `multiplier` 保持 `2.0` 就是 2 倍放大，其他参数先用默认值，点 **Queue**。
4. 成片保存在 `ComfyUI/output/video/SeedVR2LongVideo_00001.mp4`（每次运行编号递增）。

这条路线会按窗口从文件里读视频，不需要 VHS，原视频的声音会自动带到最终 MP4。

### 路线 B：VHS 的 IMAGE 帧

把 VHS Load Video 节点的 `IMAGE` 接到本节点的 `images`；需要保留声音就把 VHS 的 `AUDIO` 接到本节点的 `audio`，并在本节点设置 `fps`（IMAGE 批次本身不带帧率信息）。

VHS 已经处理过的帧也可以直接接入。但请注意：在到达本节点之前，VHS 已经把整批帧放进了内存，所以特别长的视频还是优先走 VIDEO 路线。

## 示例工作流

[打开原生 VIDEO 示例 JSON](workflows/SeedVR2_LongVideo_Stream_VIDEO.json)，直接拖到 ComfyUI 画布上（也可以从 Workflows 菜单加载）。它展示了推荐的长视频路线：节点带编号，画布上有说明备注，参数是实测默认值，还接了一个 `PreviewAny` 显示运行报告。`images` 和 `audio` 输出故意保持不连接。

示例里保存的是作者测试时的文件名（`man_in_the_rain.mp4`、`SeedVR\seedvr2_7b_sharp_int8_convrot.safetensors`、`seedvr2_ema_vae_fp16.safetensors`）。如果您的文件名不同，加载后在对应节点下拉框里选择自己的视频和配套 SeedVR2 模型／VAE 即可。

## 输出端

| 输出 | 类型 | 内容 |
|---|---|---|
| `video` | `VIDEO` | 最终 MP4，以原生文件视频对象输出，始终可用，可接兼容的下游节点。 |
| `images` | `IMAGE` | 最终的全部帧，RGB float32 张量。只有把该输出连到下游时才会读取成张量。 |
| `audio` | `AUDIO` | 从最终 MP4 解码出的音频。只有连接时才解码；没有音轨时为空。 |
| `video_path` | `STRING` | 最终 MP4 的完整路径。 |
| `report` | `STRING` | 帧数、尺寸、窗口数（含复用窗口数）、分段数、本次尝试耗时和编码器。 |

没连接 `images` 或 `audio` 时，它们保持为空，不会额外占内存。连接 `images` 前请先看下面的长视频说明。

## 常用参数

| 参数 | 默认值 | 怎么理解 |
|---|---:|---|
| `multiplier` | 2.0 | 放大倍数，2.0 表示宽高各乘 2。 |
| `window_frames` | 49 | 每一大段处理多少帧，24fps 下约 2 秒。爆内存就调小。必须是 4n+1，如 17、25、33、41、49。 |
| `overlap_frames` | 8 | 相邻两段共享并融合多少帧，越大越平滑但越耗时；`0` 表示不融合。须为 4 的倍数，且不超过 `window_frames` 的一半。 |
| `seed` | 959948902156062 | 随机种子，固定时同条件可复现。 |
| `color_correction_method` | `wavelet` | 可选 `wavelet`、`lab`、`adain`、`none`。觉得偏色可以换一种试试。 |
| `inner_overlap` | 3 | SeedVR2 内部小块之间的重叠。加大可能改善时域稳定但更慢；显存紧张就调小。 |
| `encoder` | `libx264` | 兼容性好的 CPU 编码；`h264_nvenc` 使用 NVIDIA 硬件编码。 |
| `crf` | 16 | 成片画质，越小越清晰、文件越大。 |
| `fps` | 24.0 | 只用于 IMAGE 输入；VIDEO 输入会自动读取自己的帧率。 |
| `resume` | true | 任务被中断或失败后，重试时复用已完成的窗口；关闭会丢弃对应检查点并从头开始。 |
| `filename_prefix` | `video/SeedVR2LongVideo` | 输出文件名前缀，相对于 ComfyUI 的 `output` 文件夹。 |
| `tile_size`、`tile_overlap`、`temporal_size`、`temporal_overlap` | 512、128、64、8 | VAE 分块参数，通常不用动；VAE 爆内存时调小。 |

## 长视频与内存：最重要的是这一点

**只读取和保存成片时，内存看的是“一个窗口有多大”，不是“整条视频有多长”。** SeedVR2 处理当前窗口时，节点只保留这个窗口需要的数据；处理完就编码到临时文件并释放，再处理下一窗。最后直接拼接这些已编码的片段，不再重新压缩成片。显存仍取决于模型、输出分辨率和分块大小；显存不够时优先调小 `window_frames`、`inner_overlap` 和 VAE 分块参数。

**但连接 `images` 就不一样了。** 标准 ComfyUI 图像节点要求一次拿到全部帧，所以连上 `images` 后，本插件必须把整条成片重新解码成一个 float32 大张量；下游节点还可能再复制几份。仅仅这一份原始张量的大小就很大：

| 输出分辨率 | 每帧约占 | 24fps 一分钟约占 |
|---|---:|---:|
| 1920×1080 | 23.7 MiB | 33 GiB |
| 2560×1440 | 42.2 MiB | 59 GiB |
| 3840×2160 | 94.9 MiB | 133 GiB |

**给您的建议**

- **长视频优先用 `video` 输出，或者直接用已经保存好的成片文件。** 只保存、播放、转码或封装时，不要连接 `images`、`audio`，也不要再接 `GetVideoComponents` 之类会把整片重新读出来的节点。
- **只有短片，或者内存很宽裕时才连 `images`。** 要按整份张量再给下游副本留足余量。比如 1440p 一分钟单份就约 59 GiB，普通 64GB 机器整段接 `images` 很容易不够用。
- **长视频要逐帧修图或加滤镜，应另外用小窗口读取器分段处理。** 每次只把一小段成片读成 `IMAGE`，处理完就写盘释放，再读下一段。这里的 `images` 是整批输出，不是逐窗流。
- **音频输出也按需连接。** 连上 `audio` 会把整段音频解码成 float32 PCM；虽然比图像小得多（立体声 44.1kHz 约 1.2 GiB/小时），超长视频用不到时仍建议保持不连。

一句话：**想保住流式省内存的好处，就让数据走 `video` 或成片文件；把 `images` 接到普通下游节点，就等于选择把整条成片放进内存。**

## 任务中断或失败后继续

`resume` 默认开启。检查点保存的是未完成的工作，并不要求 ComfyUI 报过 error。节点每完成一个窗口，会先把已编码的分段和跨窗口融合仍需要的尾部预测原子提交到检查点，再进入下一个窗口。无论遇到推理、分段编码或最终封装失败，还是主动取消或中断任务、关闭 ComfyUI 窗口、服务进程在完成前退出，都可以用同样的输入和设置直接重新 Queue：

- 已提交的窗口不会重算，从第一个未提交的窗口继续；运行停止时正在计算的那个窗口会重做，最多损失约一个窗口的推理。如果连第一个窗口都还没提交，就还没有可复用的进度。
- 取消任务、关闭 ComfyUI 窗口或结束服务进程都不会删除磁盘上已提交的窗口。只关闭或刷新浏览器页面不算中断：服务端任务会继续运行，成功后照常删除检查点。
- 如果全部窗口都已完成、只在最终封装时被中断，重试只重新封装，不重跑推理。
- 重试沿用首次自动分块选出的 `frames_per_chunk`，不会因为当时剩余显存不同而换一套内部分块。
- 报告会标出复用的窗口数，例如 `5 windows (2 resumed)`。报告里的耗时只统计本次尝试，不是多次重试的累计值。

检查点保存在 `output/_seedvr2_longvideo_work/checkpoint-.../`，里面有 `manifest.json`、`segment_*.mp4`，以及保存重叠尾部的 `pending_*.npy`。尾部张量是原始 float32，约占 `overlap_frames × 输出高 × 输出宽 × 3 × 4` 字节：4K、默认重叠 8 帧时约 0.8 GB（759 MiB）。成功后自动删除，未完成的运行会保留。

正常成功跑完后不会留下可续的检查点：再次 Queue 同一个流程会从第一个窗口重新开始，并写出新的编号输出。检查点只在任务尚未成功完成时保留。

以下情况不会复用旧进度，而是从头开始：

- 输入变了：VIDEO 文件的路径、大小或修改时间不同；需要临时导出的 VIDEO 内容 SHA-256 不同；或 IMAGE 批次的内容不同。IMAGE 每次启动会对整批帧计算一次 SHA-256，特别长的批次会增加一些启动等待。
- 模型变了：MODEL/VAE 的来源文件、量化 dtype 或类不同。当前 ComfyUI 版本能从加载器拿到模型文件路径、大小和修改时间；较早的版本拿不到来源时只能按进程内对象身份识别，重启 ComfyUI 后不会复用。
- 设置变了：`multiplier`、`window_frames`、`overlap_frames`、`seed`、`color_correction_method`、`fps`、`inner_overlap`、`encoder`、`crf` 或 VAE 分块参数不同。同一份输入、模型和 VAE 只保留一个检查点槽位，设置变化会替换旧检查点。VIDEO 路线实际不读取 `fps` 控件，但指纹仍保守地包含它，所以改它也会让检查点失效。
- 关闭了 `resume`：会丢弃这份输入和模型对应的检查点，本次使用普通临时目录从头跑。

有两项设置被有意排除在指纹之外：只改 `filename_prefix` 仍可续跑，结果会写到新的前缀下；IMAGE 路线只改可选的 `audio` 时，视频分段仍会复用，最终封装改用新的音频。改输入或 MODEL/VAE 则进入另一个检查点槽位：新任务不会读取旧槽位的进度，旧检查点仍留给原来的输入和模型。

不同输入或模型各有自己的检查点目录。旧任务确认不再续跑后，可以在没有任务运行时删除整个 `output/_seedvr2_longvideo_work/` 回收磁盘。检查点只保存窗口边界：窗口内部已经算完的原生小块不会单独恢复。

## 使用小贴士与限制

- 成片是 H.264 MP4，保持输入帧率。VIDEO 输入的原音轨在不兼容时会自动转成 MP4 里的 AAC；IMAGE 输入只有接了可选 `audio` 输入才会带声音。
- 相邻窗口的重叠部分会做平滑融合，颜色和运动通常能更顺，但不能保证每个接缝都完全看不出来。快速运动镜头请留意接缝附近有没有轻微重影；有的话可以试着调小 `overlap_frames`，或换一组 `window_frames`／`seed`。
- 所有窗口使用固定种子。成功时 `output/_seedvr2_longvideo_work/` 下的本次检查点和临时文件会自动清理；如果任务在完成前失败或被中断，检查点会保留供下次续跑，详见「任务中断或失败后继续」。

## 许可证

本项目基于 [GNU 通用公共许可证 v3.0](LICENSE) 发布。
