"""Disk-backed long-video driver for ComfyUI's native SeedVR2 nodes.

Outer windows are read lazily, upscaled through the native SeedVR2 helpers, and
encoded to disposable on-disk segments. Adjacent windows overlap; the previous
window's tail prediction and the next window's head prediction are blended with
a raised-cosine crossfade before being written once.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from collections import deque
from fractions import Fraction
import gc
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import uuid
import wave

import numpy as np
import torch

import comfy.model_management as mm
import comfy.utils
import folder_paths
from comfy_extras.nodes_post_processing import ResizeImageMaskNode
from comfy_extras.nodes_seedvr import (
    SeedVR2Conditioning,
    SeedVR2PostProcessing,
    SeedVR2Preprocess,
    SeedVR2TemporalChunk,
    SeedVR2TemporalMerge,
)

from .checkpoint import (
    CHECKPOINT_VERSION,
    CheckpointStore,
    artifact_signature,
    file_signature,
    sha256_file,
    stable_digest,
    tensor_digest,
)

LOG = logging.getLogger("SeedVR2LongVideoStream")
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".ts"}


def _fps_fraction(value: float) -> Fraction:
    for fps in (Fraction(24000, 1001), Fraction(30000, 1001), Fraction(60000, 1001),
                Fraction(24, 1), Fraction(25, 1), Fraction(30, 1), Fraction(48, 1),
                Fraction(50, 1), Fraction(60, 1)):
        if abs(float(fps) - value) < 0.015:
            return fps
    return Fraction(str(value)).limit_denominator(100000)


def _raised_cosine_weights(overlap: int, dtype: torch.dtype) -> torch.Tensor:
    if overlap <= 1:
        return torch.ones(overlap, dtype=dtype)
    k = torch.linspace(0.0, 1.0, steps=overlap, dtype=dtype)
    return 0.5 + 0.5 * torch.cos(torch.pi * k)


def blend_predictions(prev_tail: torch.Tensor, cur_head: torch.Tensor, overlap: int) -> torch.Tensor:
    """Blend matching global frames; returned weights always sum to one."""
    if overlap <= 0:
        return cur_head
    if overlap == 1:
        return prev_tail
    if prev_tail.shape != cur_head.shape:
        raise ValueError(f"Overlap tensor shape mismatch: {tuple(prev_tail.shape)} vs {tuple(cur_head.shape)}")
    w_prev = _raised_cosine_weights(overlap, torch.float32).view(overlap, 1, 1, 1)
    return prev_tail.float().mul(w_prev).add_(cur_head.float().mul(1.0 - w_prev))


def _find_ffmpeg(encoder: str) -> str:
    candidates = [os.environ.get("SEEDVR2_FFMPEG", "").strip().strip('"'), shutil.which("ffmpeg") or ""]
    try:
        import imageio_ffmpeg
        candidates.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass
    for candidate in dict.fromkeys(filter(None, candidates)):
        if not Path(candidate).is_file():
            continue
        result = subprocess.run([candidate, "-hide_banner", "-encoders"], capture_output=True, text=True,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode == 0 and encoder in result.stdout:
            return candidate
    raise RuntimeError(f"No FFmpeg with encoder '{encoder}' was found. Set SEEDVR2_FFMPEG or choose libx264.")


def _encoder_args(encoder: str, crf: int) -> list[str]:
    if encoder == "h264_nvenc":
        return ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", str(crf), "-b:v", "0", "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p"]


def _encode_segment(path: Path, frames, width: int, height: int, fps: Fraction, encoder: str, crf: int,
                    ffmpeg_exe: str, log_path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial.mp4")
    partial.unlink(missing_ok=True)
    args = [ffmpeg_exe, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-video_size", f"{width}x{height}",
            "-framerate", f"{fps.numerator}/{fps.denominator}", "-i", "pipe:0", "-an",
            *_encoder_args(encoder, crf), "-r", f"{fps.numerator}/{fps.denominator}",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
            "-movflags", "+faststart", "-f", "mp4", str(partial)]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    written = 0
    with open(log_path, "wb") as ffmpeg_log:
        proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=ffmpeg_log,
                                creationflags=flags)
        try:
            assert proc.stdin is not None
            try:
                for data in frames:
                    if len(data) != width * height * 3:
                        raise ValueError("SeedVR2 produced an incorrectly sized RGB frame.")
                    proc.stdin.write(data)
                    written += 1
                proc.stdin.close()
            except (OSError, ValueError) as exc:
                if proc.stdin and not proc.stdin.closed:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
                if proc.poll() is None:
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                ffmpeg_log.flush()
                details = log_path.read_text(encoding="utf-8", errors="replace")[-2500:].strip()
                raise RuntimeError(f"FFmpeg stopped accepting frames for {encoder}: {details or exc}") from exc
            status = proc.wait()
            if status:
                details = log_path.read_text(encoding="utf-8", errors="replace")[-2500:].strip()
                raise RuntimeError(f"Segment encoding failed ({encoder}, {width}x{height}): {details}")
            if written == 0 or not partial.is_file() or partial.stat().st_size <= 0:
                raise RuntimeError("FFmpeg produced an empty segment.")
            os.replace(partial, path)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            if proc.stdin and not proc.stdin.closed:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            partial.unlink(missing_ok=True)
    return written


def _write_wav(audio: dict, path: Path) -> int:
    waveform = audio.get("waveform")
    if waveform is None:
        raise ValueError("Connected AUDIO has no waveform.")
    sample_rate = int(audio.get("sample_rate", 44100))
    wav = waveform.detach().cpu().float()
    if wav.ndim == 3:
        wav = wav[0]
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    samples = wav.clamp(-1.0, 1.0).transpose(0, 1).mul(32767.0).round().to(torch.int16).numpy()
    with wave.open(str(path), "wb") as out:
        out.setnchannels(int(samples.shape[1]))
        out.setsampwidth(2)
        out.setframerate(sample_rate)
        out.writeframes(samples.tobytes())
    return sample_rate


def _original_video_file(video) -> Path | None:
    if type(video).__name__ != "VideoFromFile":
        return None
    getter = getattr(video, "get_stream_source", None)
    if not callable(getter):
        return None
    source = getter()
    if not isinstance(source, (str, Path)):
        return None
    path = Path(source).expanduser().resolve(strict=True)
    if not path.is_file() or path.suffix.lower() not in VIDEO_SUFFIXES:
        return None
    trim = getattr(video, "get_active_trim_window", None)
    if callable(trim):
        start, duration = trim()
        if float(start) > 0 or float(duration) > 0:
            return None
    dims = getattr(video, "get_dimensions", None)
    if callable(dims):
        try:
            import imageio_ffmpeg
            reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
            try:
                meta = next(reader)
                encoded = tuple(int(v) for v in meta["size"])
            finally:
                reader.close()
            if tuple(dims()) != encoded:
                return None
        except Exception:
            return None
    return path


@contextmanager
def _video_source(video, work_parent: Path):
    direct = _original_video_file(video)
    if direct is not None:
        yield direct, {"kind": "video_file", **file_signature(direct)}
        return
    save_to = getattr(video, "save_to", None)
    if not callable(save_to):
        raise ValueError("VIDEO input is neither a file-backed VideoFromFile nor exportable via save_to().")
    work_parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"source_{uuid.uuid4().hex[:10]}_", dir=work_parent) as staged_dir:
        staged = Path(staged_dir) / "connected.mp4"
        save_to(str(staged))
        if not staged.is_file() or staged.stat().st_size <= 0:
            raise RuntimeError("Connected VIDEO could not be staged to disk.")
        yield staged, {"kind": "staged_video", "size": int(staged.stat().st_size), "sha256": sha256_file(staged)}


def _frames_to_bytes(frames: torch.Tensor):
    for index in range(int(frames.shape[0])):
        image = frames[index].detach().clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).cpu().contiguous()
        yield image.numpy().tobytes()


def _output_requested(prompt, unique_id, output_index: int) -> bool:
    """True only when a downstream node consumes this output socket."""
    if not isinstance(prompt, dict) or unique_id is None:
        return False
    for node_id, node in prompt.items():
        if str(node_id) == str(unique_id) or not isinstance(node, dict):
            continue
        for value in (node.get("inputs") or {}).values():
            links = value if isinstance(value, list) and value and isinstance(value[0], list) else [value]
            for link in links:
                if isinstance(link, list) and len(link) >= 2 and str(link[0]) == str(unique_id) and link[1] == output_index:
                    return True
    return False


def _video_from_path(path: Path):
    from importlib import import_module
    for module_name in ("comfy_api.latest._input_impl.video_types", "comfy_api.latest.input_impl.video_types"):
        try:
            video_type = getattr(import_module(module_name), "VideoFromFile")
            return video_type(str(path.resolve(strict=True)))
        except (ImportError, AttributeError, TypeError, ValueError):
            continue
    raise RuntimeError("This ComfyUI build does not expose the native file-backed VideoFromFile type.")


def _decode_video_frames(path: Path, expected: int, width: int, height: int) -> torch.Tensor:
    import imageio_ffmpeg
    LOG.warning("SeedVR2 Long Video: IMAGE output is connected; materializing all %d output frames as float32 RAM tensor. Use the VIDEO output to stay disk-backed.", expected)
    frames = torch.empty((expected, height, width, 3), dtype=torch.float32)
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        next(reader)
        count = 0
        for raw in reader:
            if count >= expected:
                raise RuntimeError("Final video has more frames than the plugin wrote.")
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
            frames[count].copy_(torch.from_numpy(arr).to(dtype=torch.float32).div_(255.0))
            count += 1
        if count != expected:
            raise RuntimeError(f"IMAGE output decode expected {expected} frames, got {count}.")
    finally:
        reader.close()
    return frames


def _decode_audio_payload(path: Path, ffmpeg_exe: str):
    result = subprocess.run(
        [ffmpeg_exe, "-v", "error", "-i", str(path), "-vn", "-ac", "2", "-ar", "44100", "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"],
        capture_output=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode != 0 or not result.stdout:
        return None
    samples = len(result.stdout) // 8
    waveform = torch.frombuffer(bytearray(result.stdout[: samples * 8]), dtype=torch.float32).reshape(1, 2, samples)
    return {"waveform": waveform, "sample_rate": 44100}


class SeedVR2LongVideoStream:
    CATEGORY = "SeedVR2/Long Video"
    FUNCTION = "upscale"
    RETURN_TYPES = ("VIDEO", "IMAGE", "AUDIO", "STRING", "STRING")
    RETURN_NAMES = ("video", "images", "audio", "video_path", "report")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Connect the MODEL output of UNETLoader with a SeedVR2 DiT weight."}),
                "vae": ("VAE", {"tooltip": "Connect VAELoader with seedvr2_ema_vae_fp16.safetensors."}),
                "multiplier": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 8.0, "step": 0.05,
                                          "tooltip": "Output scale relative to input frames."}),
                "window_frames": ("INT", {"default": 49, "min": 5, "max": 1025, "step": 4,
                                           "tooltip": "Outer window length in pixel frames; must be 4n+1. 49 is ~2.0s at 24fps."}),
                "overlap_frames": ("INT", {"default": 8, "min": 0, "max": 256, "step": 4,
                                            "tooltip": "Frames shared by adjacent outer windows. Multiple of 4; blended with a raised-cosine crossfade."}),
                "seed": ("INT", {"default": 959948902156062, "min": 0, "max": 0xffffffffffffffff}),
                "color_correction_method": (["wavelet", "lab", "adain", "none"], {"default": "wavelet"}),
                "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0,
                                   "tooltip": "Used for IMAGE/VHS frame batches. Native VIDEO uses its probed FPS."}),
                "inner_overlap": ("INT", {"default": 3, "min": 0, "max": 64,
                                           "tooltip": "Native SeedVR2 latent frames blended between internal VRAM chunks."}),
                "encoder": (["libx264", "h264_nvenc"], {"default": "libx264"}),
                "crf": ("INT", {"default": 16, "min": 0, "max": 51}),
                "filename_prefix": ("STRING", {"default": "video/SeedVR2LongVideo"}),
            },
            "optional": {
                "resume": ("BOOLEAN", {"default": True,
                                        "tooltip": "Resume from the last interrupted or failed run when input, models and settings still match. Turn off to discard that checkpoint and start over."}),
                "video": ("VIDEO", {"tooltip": "Native ComfyUI VIDEO, e.g. from Load Video. Preferred: read lazily from disk."}),
                "images": ("IMAGE", {"tooltip": "VHS-processed IMAGE frames, e.g. from VHS Load Video. Already resident in RAM."}),
                "audio": ("AUDIO", {"tooltip": "Optional audio for IMAGE input; VIDEO sources copy their original audio automatically."}),
                "tile_size": ("INT", {"default": 512, "min": 64, "max": 4096, "step": 64}),
                "tile_overlap": ("INT", {"default": 128, "min": 0, "max": 4096, "step": 32}),
                "temporal_size": ("INT", {"default": 64, "min": 8, "max": 4096, "step": 4}),
                "temporal_overlap": ("INT", {"default": 8, "min": 4, "max": 4096, "step": 4}),
            },
            "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"},
        }

    def upscale(self, model, vae, multiplier, window_frames, overlap_frames, seed, color_correction_method,
                fps, inner_overlap, encoder, crf, filename_prefix, resume=True, video=None, images=None, audio=None,
                tile_size=512, tile_overlap=128, temporal_size=64, temporal_overlap=8, prompt=None, unique_id=None):
        if video is None and images is None:
            raise ValueError("Connect either a native VIDEO or VHS-processed IMAGE frames.")
        if window_frames < 5 or (window_frames - 1) % 4 != 0:
            raise ValueError(f"window_frames={window_frames} must be 4n+1 (5, 9, 13, ..., 49, ...).")
        if overlap_frames < 0 or overlap_frames % 4 != 0:
            raise ValueError("overlap_frames must be a non-negative multiple of 4 for 4n+1 alignment.")
        if overlap_frames != 0 and overlap_frames * 2 > window_frames:
            raise ValueError("overlap_frames must be zero or at most half of window_frames, so a non-final window keeps new frames.")
        if tile_overlap >= tile_size:
            raise ValueError("tile_overlap must be smaller than tile_size.")
        if temporal_overlap >= temporal_size:
            raise ValueError("temporal_overlap must be smaller than temporal_size.")
        if not (1.0 <= float(multiplier) <= 8.0):
            raise ValueError("multiplier must be between 1 and 8.")
        if audio is not None and images is None and video is not None:
            LOG.info("SeedVR2 Long Video: using the original audio of the connected VIDEO; AUDIO input ignored.")

        output_root = Path(folder_paths.get_output_directory()).resolve()
        full_folder, stem, counter, subfolder, _ = folder_paths.get_save_image_path(filename_prefix, str(output_root))
        out_dir = Path(full_folder)
        out_dir.mkdir(parents=True, exist_ok=True)
        destination = out_dir / f"{stem}_{counter:05}.mp4"
        work_parent = output_root / "_seedvr2_longvideo_work"
        work_parent.mkdir(parents=True, exist_ok=True)
        ffmpeg_exe = _find_ffmpeg(encoder)
        started = time.monotonic()
        segment_paths: list[Path] = []
        written = 0
        windows_processed = 0
        resumed_windows = 0
        pbar = None
        width = height = None
        out_width = out_height = None
        source_for_audio = None
        audio_encode_from_wav = False
        inner_chunk_frames = None
        checkpoint = None

        from nodes import KSampler, VAEDecodeTiled, VAEEncodeTiled
        sampler = KSampler()
        decoder = VAEDecodeTiled()
        encoder_node = VAEEncodeTiled()

        def emit(frames: torch.Tensor):
            nonlocal written
            if frames.shape[0] == 0:
                return
            segment = work / f"segment_{len(segment_paths):07d}.mp4"
            n = _encode_segment(segment, _frames_to_bytes(frames), out_width, out_height, output_fps, encoder,
                                int(crf), ffmpeg_exe, work / "ffmpeg_encode.log")
            segment_paths.append(segment)
            written += n
            if pbar is not None:
                pbar.update_absolute(written, total_estimate)
            LOG.info("SeedVR2 Long Video: wrote segment %d (%d frames) -> %s", len(segment_paths), n, segment.name)

        def infer_window(frames: torch.Tensor) -> tuple[torch.Tensor, int]:
            nonlocal windows_processed, inner_chunk_frames
            t0 = time.monotonic()
            resized = ResizeImageMaskNode.execute(
                input=frames, scale_method="lanczos",
                resize_type={"resize_type": "scale by multiplier", "multiplier": float(multiplier)},
            )[0]
            prepared = SeedVR2Preprocess.execute(resized)[0]
            encoded = encoder_node.encode(vae, prepared, int(tile_size), int(tile_overlap), int(temporal_size),
                                          int(temporal_overlap))[0]
            if inner_chunk_frames is None:
                chunks, effective_overlap = SeedVR2TemporalChunk.execute(
                    encoded, int(inner_overlap), {"chunking_mode": "auto"}
                ).args
                max_latent_frames = max(int(chunk["samples"].shape[2]) for chunk in chunks)
                inner_chunk_frames = max(1, 4 * (max_latent_frames - 1) + 1)
                LOG.info("SeedVR2 Long Video: native auto budget selected frames_per_chunk=%d; reusing it for later windows",
                         inner_chunk_frames)
            else:
                chunks, effective_overlap = SeedVR2TemporalChunk.execute(
                    encoded, int(inner_overlap),
                    {"chunking_mode": "manual", "frames_per_chunk": int(inner_chunk_frames)},
                ).args
            n_chunks = len(chunks)
            sampled = []
            for chunk in chunks:
                positive, negative = SeedVR2Conditioning.execute(model, chunk).args
                sampled.append(sampler.sample(model, int(seed), 1, 1.0, "euler", "simple", positive, negative, chunk, 1.0)[0])
            merged = SeedVR2TemporalMerge.execute(sampled, [effective_overlap])[0] if len(sampled) > 1 else sampled[0]
            decoded = decoder.decode(vae, merged, int(tile_size), int(tile_overlap), int(temporal_size), int(temporal_overlap))[0]
            post = SeedVR2PostProcessing.execute(decoded, resized, color_correction_method)[0]
            result = post.detach().to(device="cpu", dtype=torch.float32).contiguous()
            windows_processed += 1
            LOG.info("SeedVR2 Long Video: window %d frames=%d -> %s, native chunks=%d (overlap=%d), %.2fs",
                     windows_processed, int(frames.shape[0]), tuple(result.shape), n_chunks, effective_overlap, time.monotonic() - t0)
            del resized, prepared, encoded, chunks, sampled, merged, decoded, post
            gc.collect()
            mm.soft_empty_cache()
            return result, n_chunks

        try:
            with ExitStack() as stack:
                if video is not None:
                    video_source, input_signature = stack.enter_context(_video_source(video, work_parent))
                else:
                    video_source = None
                    frames_all = images
                    if frames_all.ndim == 3:
                        frames_all = frames_all.unsqueeze(0)
                    input_signature = {
                        "kind": "image_batch",
                        "shape": [int(v) for v in frames_all.shape],
                        "dtype": str(frames_all.dtype),
                        "sha256": tensor_digest(frames_all),
                    }
                model_signature = artifact_signature(model, "model")
                vae_signature = artifact_signature(vae, "vae")
                config = {
                    "version": CHECKPOINT_VERSION,
                    "mode": "video" if video is not None else "image",
                    "input": input_signature,
                    "model": model_signature,
                    "vae": vae_signature,
                    "params": {
                        "multiplier": float(multiplier),
                        "window_frames": int(window_frames),
                        "overlap_frames": int(overlap_frames),
                        "seed": int(seed),
                        "color_correction_method": str(color_correction_method),
                        "fps_widget": str(_fps_fraction(float(fps))),
                        "inner_overlap": int(inner_overlap),
                        "encoder": str(encoder),
                        "crf": int(crf),
                        "tile_size": int(tile_size),
                        "tile_overlap": int(tile_overlap),
                        "temporal_size": int(temporal_size),
                        "temporal_overlap": int(temporal_overlap),
                    },
                }
                checkpoint_key = stable_digest(config)
                slot_key = stable_digest({
                    "version": CHECKPOINT_VERSION,
                    "mode": config["mode"],
                    "input": input_signature,
                    "model": model_signature,
                    "vae": vae_signature,
                })
                checkpoint_dir = work_parent / f"checkpoint-{slot_key[:32]}"
                if resume:
                    checkpoint = CheckpointStore(checkpoint_dir, checkpoint_key, config)
                    work = checkpoint.directory
                    if checkpoint.loaded:
                        segment_paths = [work / name for name in checkpoint.segments]
                        written = checkpoint.written
                        windows_processed = checkpoint.windows_processed
                        inner_chunk_frames = checkpoint.inner_chunk_frames
                        pending = checkpoint.pending
                        resumed_windows = windows_processed
                        LOG.info("SeedVR2 Long Video: checkpoint has %d completed windows, %d encoded frames, "
                                 "input_finished=%s; elapsed timer restarts for this attempt",
                                 windows_processed, written, checkpoint.input_finished)
                    else:
                        pending = None
                else:
                    pending = None
                    if checkpoint_dir.exists():
                        try:
                            shutil.rmtree(checkpoint_dir)
                            LOG.info("SeedVR2 Long Video: resume disabled; discarded checkpoint %s", checkpoint_dir.name)
                        except OSError as exc:
                            LOG.warning("SeedVR2 Long Video: could not discard checkpoint %s: %s", checkpoint_dir, exc)
                    work = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=f"{uuid.uuid4().hex[:12]}_", dir=work_parent)))
                if video is not None:
                    import imageio_ffmpeg
                    reader = imageio_ffmpeg.read_frames(str(video_source), pix_fmt="rgb24")
                    try:
                        meta = next(reader)
                        width, height = map(int, meta["size"])
                        output_fps = _fps_fraction(float(meta["fps"]))
                        pix_frames = _fps_fraction(float(meta["fps"]))
                        out_width, out_height = (int(round(width * float(multiplier))), int(round(height * float(multiplier))))
                        total_estimate = max(1, int(round(float(meta.get("duration", 0.0)) * float(pix_frames))))
                        if comfy.utils.PROGRESS_BAR_ENABLED:
                            pbar = comfy.utils.ProgressBar(total_estimate)
                        if pbar is not None and written:
                            pbar.update_absolute(written, total_estimate)
                        source_for_audio = video_source
                        LOG.info("SeedVR2 Long Video: VIDEO=%s %dx%d @ %s fps, estimated %d frames; window=%d overlap=%d encoder=%s",
                                 video_source, width, height, output_fps, total_estimate, window_frames, overlap_frames, encoder)
                        if not (checkpoint is not None and checkpoint.loaded and checkpoint.input_finished):
                            buf: deque[bytes] = deque()
                            carry = 0
                            if checkpoint is not None and checkpoint.loaded and windows_processed:
                                next_start = windows_processed * (window_frames - overlap_frames)
                                for _ in range(next_start):
                                    try:
                                        next(reader)
                                    except StopIteration as exc:
                                        raise RuntimeError(
                                            f"Checkpoint expects input frame {next_start}, but the video ended during resume."
                                        ) from exc
                                if overlap_frames > 0:
                                    for _ in range(overlap_frames):
                                        try:
                                            buf.append(next(reader))
                                        except StopIteration as exc:
                                            raise RuntimeError("Checkpoint overlap is longer than the remaining video during resume.") from exc
                                    carry = len(buf)
                                if pending is None and overlap_frames > 0:
                                    raise RuntimeError("Checkpoint is missing its pending overlap tensor.")
                                LOG.info("SeedVR2 Long Video: resuming at input frame %d with %d carried overlap frames; reusing %d windows",
                                         next_start, carry, resumed_windows)
                            while True:
                                mm.throw_exception_if_processing_interrupted()
                                while len(buf) < window_frames:
                                    try:
                                        buf.append(next(reader))
                                    except StopIteration:
                                        break
                                new_frames = len(buf) - carry
                                if new_frames <= 0:
                                    if pending is not None:
                                        emit(pending)
                                        pending = None
                                    if checkpoint is not None and windows_processed > 0 and not checkpoint.input_finished:
                                        checkpoint.commit(windows_processed=windows_processed, written=written,
                                                          segment_paths=segment_paths, pending=pending,
                                                          inner_chunk_frames=inner_chunk_frames, input_finished=True)
                                    break
                                valid = len(buf)
                                frames = torch.stack([
                                    torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)).to(torch.float32).div_(255.0)
                                    for raw in buf
                                ], dim=0)
                                result, _ = infer_window(frames)
                                del frames
                                if result.shape[0] != valid:
                                    raise RuntimeError(f"Native SeedVR2 returned {result.shape[0]} frames for a {valid}-frame window.")
                                full = valid == window_frames
                                if overlap_frames == 0:
                                    emit(result)
                                elif pending is None:
                                    if full:
                                        emit(result[:window_frames - overlap_frames])
                                        pending = result[-overlap_frames:].clone()
                                    else:
                                        emit(result)
                                else:
                                    blended = blend_predictions(pending, result[:overlap_frames], overlap_frames)
                                    emit(blended)
                                    del blended
                                    if full:
                                        emit(result[overlap_frames:window_frames - overlap_frames])
                                        pending = result[-overlap_frames:].clone()
                                    else:
                                        if valid > overlap_frames:
                                            emit(result[overlap_frames:valid])
                                        pending = None
                                del result
                                if checkpoint is not None:
                                    checkpoint.commit(windows_processed=windows_processed, written=written,
                                                      segment_paths=segment_paths, pending=pending,
                                                      inner_chunk_frames=inner_chunk_frames, input_finished=not full)
                                if full and overlap_frames > 0:
                                    carry = overlap_frames
                                    for _ in range(window_frames - overlap_frames):
                                        try:
                                            buf.popleft()
                                        except IndexError:
                                            break
                                else:
                                    buf.clear()
                                    carry = 0
                                if not full:
                                    break
                            if pending is not None:
                                emit(pending)
                                pending = None
                                if checkpoint is not None:
                                    checkpoint.commit(windows_processed=windows_processed, written=written,
                                                      segment_paths=segment_paths, pending=pending,
                                                      inner_chunk_frames=inner_chunk_frames, input_finished=True)
                    finally:
                        reader.close()
                else:
                    total_estimate = int(frames_all.shape[0])
                    height, width = int(frames_all.shape[1]), int(frames_all.shape[2])
                    output_fps = _fps_fraction(float(fps))
                    out_width, out_height = (int(round(width * float(multiplier))), int(round(height * float(multiplier))))
                    if comfy.utils.PROGRESS_BAR_ENABLED:
                        pbar = comfy.utils.ProgressBar(total_estimate)
                    if pbar is not None and written:
                        pbar.update_absolute(written, total_estimate)
                    if audio is not None:
                        wav_path = work / "connected_audio.wav"
                        _write_wav(audio, wav_path)
                        source_for_audio = wav_path
                        audio_encode_from_wav = True
                    LOG.info("SeedVR2 Long Video: IMAGE batch=%s %dx%d, widget fps=%s; window=%d overlap=%d encoder=%s",
                             tuple(frames_all.shape), width, height, output_fps, window_frames, overlap_frames, encoder)
                    step = window_frames - overlap_frames
                    starts = []
                    start = 0
                    while start < total_estimate:
                        starts.append(start)
                        if start + window_frames >= total_estimate:
                            break
                        start += step
                    if windows_processed > len(starts):
                        raise RuntimeError("Checkpoint reports more windows than the connected IMAGE batch contains.")
                    for index, start in enumerate(starts[windows_processed:], start=windows_processed):
                        mm.throw_exception_if_processing_interrupted()
                        end = min(start + window_frames, total_estimate)
                        valid = end - start
                        if valid <= 0:
                            break
                        frames = frames_all[start:end].detach().to(device="cpu", dtype=torch.float32)
                        result, _ = infer_window(frames)
                        del frames
                        if result.shape[0] != valid:
                            raise RuntimeError(f"Native SeedVR2 returned {result.shape[0]} frames for a {valid}-frame slice.")
                        final_window = end >= total_estimate
                        if overlap_frames == 0:
                            emit(result)
                        elif pending is None:
                            if final_window:
                                emit(result)
                            else:
                                emit(result[:valid - overlap_frames])
                                pending = result[-overlap_frames:].clone()
                        else:
                            blended = blend_predictions(pending, result[:overlap_frames], overlap_frames)
                            emit(blended)
                            del blended
                            if final_window:
                                if valid > overlap_frames:
                                    emit(result[overlap_frames:valid])
                                pending = None
                            else:
                                emit(result[overlap_frames:window_frames - overlap_frames])
                                pending = result[-overlap_frames:].clone()
                        del result
                        if pending is None and not final_window:
                            raise RuntimeError("Overlap state was lost before the end of the IMAGE stream.")
                        if checkpoint is not None:
                            checkpoint.commit(windows_processed=windows_processed, written=written,
                                              segment_paths=segment_paths, pending=pending,
                                              inner_chunk_frames=inner_chunk_frames, input_finished=final_window)
                    if pending is not None:
                        emit(pending)
                        pending = None

                if not segment_paths or written == 0:
                    raise RuntimeError("No frames were produced.")
                if written != total_estimate and video is None:
                    raise RuntimeError(f"Frame accounting mismatch: wrote {written}, input IMAGE batch has {total_estimate}.")
                if video is not None and abs(written - total_estimate) > 0:
                    LOG.warning("SeedVR2 Long Video: decoded %d frames, metadata estimate was %d; output follows actual decoded frames.", written, total_estimate)

                partial_final = work / "final.partial.mp4"
                playlist = work / "concat.txt"
                playlist.write_text("\n".join(f"file '{p.resolve().as_posix()}'" for p in segment_paths) + "\n", encoding="utf-8")
                common = [ffmpeg_exe, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                          "-i", str(playlist)]
                if source_for_audio is not None:
                    common += ["-i", str(source_for_audio), "-map", "0:v:0", "-map", "1:a:0"]
                    if audio_encode_from_wav:
                        audio_args = ["-c:a", "aac", "-b:a", "192k"]
                    else:
                        audio_args = ["-c:a", "copy"]
                else:
                    common += ["-map", "0:v:0"]
                    audio_args = ["-an"]
                mux_base = [*common, "-c:v", "copy", *audio_args, "-movflags", "+faststart", str(partial_final)]
                mux_log = work / "ffmpeg_mux.log"
                result = subprocess.run(mux_base, capture_output=True, text=True,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                if result.returncode != 0 and source_for_audio is not None and not audio_encode_from_wav:
                    LOG.warning("SeedVR2 Long Video: audio stream-copy rejected; retrying AAC 192k for MP4 compatibility.")
                    mux_base = [*common, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(partial_final)]
                    result = subprocess.run(mux_base, capture_output=True, text=True,
                                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                if result.returncode != 0 or not partial_final.is_file() or partial_final.stat().st_size <= 0:
                    raise RuntimeError(f"Final mux failed: {result.stderr[-2500:]}")
                os.replace(partial_final, destination)
                if checkpoint is not None:
                    checkpoint.discard()
                    checkpoint = None
        finally:
            try:
                if work_parent.is_dir() and not any(work_parent.iterdir()):
                    work_parent.rmdir()
            except OSError:
                pass
        elapsed = time.monotonic() - started
        resumed_note = f" ({resumed_windows} resumed)" if resumed_windows else ""
        summary = (f"{written} frames, {out_width}x{out_height}, {windows_processed} windows{resumed_note}, "
                   f"{len(segment_paths)} segments, {elapsed:.1f}s, encoder={encoder}, crf={crf}")
        LOG.info("SeedVR2 Long Video complete: %s -> %s", summary, destination)
        video_output = _video_from_path(destination)
        images_output = _decode_video_frames(destination, written, out_width, out_height) if _output_requested(prompt, unique_id, 1) else None
        audio_output = _decode_audio_payload(destination, ffmpeg_exe) if _output_requested(prompt, unique_id, 2) else None
        return (video_output, images_output, audio_output, str(destination), summary)
