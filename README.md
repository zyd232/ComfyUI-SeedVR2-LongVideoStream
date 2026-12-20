<div align="center">

# SeedVR2 Long Video Stream

[![简体中文](https://img.shields.io/badge/简体中文-README-blue)](README.zh-CN.md)

**Upscale long videos with SeedVR2 in ComfyUI — disk-backed windows with resumable checkpoints, without keeping the whole video in memory.**

</div>

## What is this?

A single ComfyUI custom node for upscaling videos with SeedVR2. It processes the video in overlapping windows, saves each finished window to disk, then blends the overlaps into one smooth final MP4. Finished windows are checkpointed, so an unfinished run can resume after an interruption or failure.

You can feed it either a native ComfyUI **VIDEO** (recommended for long clips) or a VHS-processed **IMAGE** frame batch. The node uses the SeedVR2 model and VAE you load with ComfyUI's normal loaders; it does not bundle model weights.

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/zyd232/ComfyUI-SeedVR2-LongVideoStream.git
```

Restart ComfyUI. Search for **SeedVR2 Long Video Stream** in the node menu; it lives under `SeedVR2 / Long Video`.

**Requirements**

- A ComfyUI version that includes the native SeedVR2 nodes (developed and tested on 0.48.0).
- SeedVR2 model and VAE weights, loaded through `UNETLoader` and `VAELoader`.
- FFmpeg with `libx264` for the default encoder. The node looks for `SEEDVR2_FFMPEG`, then `PATH`, then the FFmpeg bundled with `imageio-ffmpeg`.
- Video Helper Suite (VHS) only if you want to use the IMAGE input route.

## Quick start

### Option A — native VIDEO (recommended for long videos)

1. Add `Load Video`, `UNETLoader` (choose a SeedVR2 model), `VAELoader` (choose the matching SeedVR2 VAE), and `SeedVR2 Long Video Stream`.
2. Connect them:

| From | To the node's input |
|---|---|
| `Load Video` → `VIDEO` | `video` |
| `UNETLoader` → `MODEL` | `model` |
| `VAELoader` → `VAE` | `vae` |

3. Keep `multiplier` at `2.0` for a 2× upscale and the other defaults, then press **Queue**.
4. The finished file is written to `ComfyUI/output/video/SeedVR2LongVideo_00001.mp4` (the number increases with each run).

The video is read from its file one window at a time. You do not need VHS for this route, and the original audio is carried over to the final MP4.

### Option B — VHS IMAGE frames

Connect a VHS Load Video node's `IMAGE` output to this node's `images` input. Optionally connect its `AUDIO` output to `audio`, and set `fps` on this node (IMAGE batches carry no frame-rate metadata).

This route accepts VHS frames, including frames already processed by VHS. Keep in mind that VHS has already loaded the whole batch into RAM before this node starts, so the VIDEO route is better for very long clips.

## Example workflow

[Open the native VIDEO example JSON](workflows/SeedVR2_LongVideo_Stream_VIDEO.json) and drag it onto the ComfyUI canvas (or load it from the Workflows menu). It shows the recommended long-video route with numbered nodes, notes, tested default settings, and a `PreviewAny` node that displays the result report. `images` and `audio` outputs are intentionally left unconnected.

The example stores the tested filenames (`man_in_the_rain.mp4`, `SeedVR\seedvr2_7b_sharp_int8_convrot.safetensors`, `seedvr2_ema_vae_fp16.safetensors`). If your files have different names, simply choose your video and matching SeedVR2 model/VAE from the dropdowns after loading.

## Outputs

| Output | Type | What you get |
|---|---|---|
| `video` | `VIDEO` | The finished MP4 as a native file-backed video. Always available; can go straight into compatible downstream nodes. |
| `images` | `IMAGE` | All finished frames as an RGB float32 tensor. Decoded only when you connect this output to a downstream node. |
| `audio` | `AUDIO` | Audio decoded from the final MP4. Decoded only when connected. Empty if there is no audio. |
| `video_path` | `STRING` | Full path of the final MP4. |
| `report` | `STRING` | Frame count, size, window count (including reused windows), segment count, elapsed time for this attempt, encoder. |

If `images` or `audio` is not connected, it is left empty and costs no extra memory. See the long-video notes below before connecting `images`.

## Settings

| Setting | Default | What it means |
|---|---:|---|
| `multiplier` | 2.0 | Output scale: 2.0 doubles width and height. |
| `window_frames` | 49 | How many frames each outer pass handles (about 2 seconds at 24fps). Lower it if you run out of memory. Must be 4n+1, such as 17, 25, 33, 41 or 49. |
| `overlap_frames` | 8 | Neighboring passes share this many frames, which are blended for a smoother transition. Larger values cost more time; `0` turns blending off. Use a multiple of 4 and at most half of `window_frames`. |
| `seed` | 959948902156062 | Random seed. Keep it fixed to reproduce the same run. |
| `color_correction_method` | `wavelet` | Choose `wavelet`, `lab`, `adain`, or `none`. Try another if colors shift. |
| `inner_overlap` | 3 | Overlap between SeedVR2's own internal chunks. Higher values can improve temporal consistency but take longer; lower it if VRAM is tight. |
| `encoder` | `libx264` | `libx264` is the compatible CPU encoder; `h264_nvenc` uses NVIDIA hardware encoding. |
| `crf` | 16 | Quality setting for the encoded final video. Lower is higher quality and larger. |
| `fps` | 24.0 | Output frame rate for IMAGE input only. VIDEO input uses its own detected frame rate. |
| `resume` | true | Reuse completed windows after an interrupted or failed run. Turn off to discard the matching checkpoint and start over. |
| `filename_prefix` | `video/SeedVR2LongVideo` | Output name, relative to ComfyUI's `output` folder. |
| `tile_size`, `tile_overlap`, `temporal_size`, `temporal_overlap` | 512, 128, 64, 8 | VAE tiling controls. Normally leave these alone; lower them if VAE memory runs out. |

## Long videos and memory

**Reading the video is bounded by the window, not the clip length.** The node holds roughly the current window while SeedVR2 works on it, writes finished frames to temporary files, and frees the window before moving on. The final MP4 is assembled from those files without re-encoding the finished video. GPU memory still depends on the model, output resolution, and chunk sizes; `window_frames`, `inner_overlap`, and the VAE tile settings are the knobs to lower if VRAM runs out.

**Connecting `images` is different.** Standard ComfyUI IMAGE nodes expect the entire batch at once, so connecting `images` makes the plugin decode the whole finished video into RAM as float32. Downstream nodes may then make more copies. Raw size before those copies:

| Output size | One frame | 1 minute at 24fps |
|---|---:|---:|
| 1920×1080 | about 23.7 MiB | about 33 GiB |
| 2560×1440 | about 42.2 MiB | about 59 GiB |
| 3840×2160 | about 94.9 MiB | about 133 GiB |

**Suggestions**

- For long videos, save, play, mux, or transcode from the finished file or the `video` output. Leave `images`, `audio`, and nodes such as `GetVideoComponents` disconnected; otherwise they load the whole video or audio back into memory.
- Only connect `images` for short clips, or when you have plenty of RAM for the full tensor plus downstream copies.
- For per-frame effects on a long video, process it in smaller windows with a separate window reader, writing each processed window to disk. The `images` output is an all-at-once convenience output, not a streaming frame feed.
- The connected `audio` output is decoded as stereo 44.1kHz float32 PCM (about 1.2 GiB per hour). Leave it disconnected unless a downstream node needs audio samples.

## Resume after an interruption or failure

`resume` is on by default. Checkpoints belong to unfinished work, not only to runs that reported an error. After each completed window, the node atomically commits its encoded segments and the tail prediction still needed for cross-window blending to a checkpoint before moving to the next window. If inference, segment encoding, or final muxing fails, or you cancel or interrupt the task, close the ComfyUI window, or the server process exits before completion, queue the same graph again with the same input and settings:

- Committed windows are not recomputed; work continues from the first uncommitted window. The window that was in flight when the run stopped is recomputed, so at most roughly one window of inference is lost. If the run stops before its first window is committed, there is no progress to reuse yet.
- Cancelling a task, closing the ComfyUI window, or ending the server process leaves committed windows on disk. Closing or refreshing only the browser page does not interrupt the server-side task: it keeps running and deletes its checkpoint when it succeeds.
- If every window finished and only final muxing was interrupted, retrying only muxes again and does not rerun inference.
- Retries reuse the `frames_per_chunk` chosen by the first automatic chunking pass instead of selecting different internal chunks based on then-current free VRAM.
- The report notes reused work, for example `5 windows (2 resumed)`. Its elapsed time covers only the current attempt, not the sum of all retries.

Checkpoints live in `output/_seedvr2_longvideo_work/checkpoint-.../` and contain `manifest.json`, `segment_*.mp4`, and `pending_*.npy` holding the overlap tail. The tail is raw float32 and takes about `overlap_frames × output height × output width × 3 × 4` bytes: roughly 0.8 GB (759 MiB) at 4K with the default overlap of 8 frames. Successful runs delete their checkpoint automatically; unfinished runs keep it.

A successful run leaves nothing to resume: queuing the same graph again after it completed starts over from the first window and writes a new output. Checkpoints are only kept while a run has not completed successfully.

Old progress is not reused, and the run starts over, when any of these change:

- **Input:** a VIDEO file's path, size or modification time; the SHA-256 of a VIDEO that had to be exported to a temporary file; or the contents of an IMAGE batch. IMAGE input hashes the whole batch once per attempt, which adds some startup time for very large batches.
- **Models:** a MODEL/VAE's source file, quantization dtype or class. Current ComfyUI builds expose the loader's model file path, size and modification time. Older builds without that metadata fall back to in-process object identity, so checkpoints cannot be resumed after restarting ComfyUI there.
- **Settings:** `multiplier`, `window_frames`, `overlap_frames`, `seed`, `color_correction_method`, `fps`, `inner_overlap`, `encoder`, `crf`, or the VAE tiling settings. There is one checkpoint slot per input, model and VAE; changing settings replaces its old checkpoint. The fingerprint includes the `fps` widget even for VIDEO input, where it is otherwise ignored, so changing it conservatively invalidates the checkpoint.
- **`resume` turned off:** discards the checkpoint for that input and model and runs this attempt in an ordinary temporary directory from the start.

Two settings are deliberately outside the fingerprint. Changing only `filename_prefix` still resumes and writes the result under the new prefix. For IMAGE input, changing only the optional `audio` still reuses the video segments and uses the new audio for the final mux. Changing the input or the MODEL/VAE selects a different checkpoint slot instead; the new job does not read the old slot's progress, and the old checkpoint remains for the original input and models.

Different inputs or models get separate checkpoint directories. Once an old unfinished job no longer needs to be resumed, you can delete `output/_seedvr2_longvideo_work/` while nothing is running to reclaim the disk space. Checkpoints are saved only at window boundaries; native internal chunks that finished inside an uncommitted window are not recovered separately.

## Good to know

- Output is H.264 MP4 with the input frame rate. VIDEO input keeps its original audio when compatible, otherwise the audio is converted to AAC in the MP4. IMAGE input adds audio only when you connect the optional `audio` input.
- Adjacent windows are blended with raised-cosine weights. This smooths transitions but cannot guarantee an invisible seam; check fast-motion shots. If you see ghosting around a transition, try a smaller `overlap_frames`, or a different `window_frames`/`seed`.
- Fixed seed is used for every window. On success, the run's checkpoint and temporary files under `output/_seedvr2_longvideo_work/` are cleaned automatically. If the run fails or is interrupted before completion, the checkpoint is kept for the next retry; see "Resume after an interruption or failure" above.

## License

Released under the [GNU General Public License v3.0](LICENSE).
