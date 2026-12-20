"""Persistent per-window checkpoints for SeedVR2 Long Video Stream."""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any

import numpy as np
import torch

LOG = logging.getLogger("SeedVR2LongVideoStream")
CHECKPOINT_VERSION = 1
_MANIFEST_NAME = "manifest.json"
_SEGMENT_RE = re.compile(r"^segment_\d{7}\.mp4$")
_PENDING_RE = re.compile(r"^pending_\d{7}\.npy$")


def file_signature(path: Path) -> dict[str, Any]:
    resolved = Path(path).resolve(strict=True)
    stat = resolved.stat()
    return {"path": str(resolved), "size": int(stat.st_size), "mtime_ns": int(stat.st_mtime_ns)}


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_digest(tensor: torch.Tensor, chunk_frames: int = 8) -> str:
    """Hash a frame batch without copying the whole tensor to host memory."""
    digest = hashlib.sha256()
    shape = tuple(int(v) for v in tensor.shape)
    digest.update(f"{shape}:{tensor.dtype}".encode("ascii"))
    if tensor.ndim == 0:
        return digest.hexdigest()
    for start in range(0, int(tensor.shape[0]), chunk_frames):
        chunk = tensor[start:start + chunk_frames].detach().to(device="cpu").contiguous()
        try:
            array = chunk.numpy()
        except TypeError:
            array = chunk.view(torch.uint8).numpy()
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _dtype_name(target: Any) -> str | None:
    for attr in ("model_dtype", "vae_dtype", "model_load_dtype"):
        value = getattr(target, attr, None)
        if callable(value):
            try:
                value = value()
            except Exception:
                continue
        if isinstance(value, torch.dtype):
            return str(value)
        if isinstance(value, str) and value.startswith("torch."):
            return value
    return None


def artifact_signature(obj: Any, role: str) -> dict[str, Any]:
    """Identify a loaded MODEL/VAE, using the loader's source file when exposed."""
    for target in (obj, getattr(obj, "patcher", None)):
        if target is None:
            continue
        initializer = getattr(target, "cached_patcher_init", None)
        if not isinstance(initializer, tuple) or len(initializer) < 2:
            continue
        args = initializer[1] if isinstance(initializer[1], (tuple, list)) else ()
        for arg in args:
            if not isinstance(arg, (str, os.PathLike)):
                continue
            try:
                path = Path(arg)
                if not path.is_file():
                    continue
                signature: dict[str, Any] = {"role": role, "kind": "file", **file_signature(path)}
            except (OSError, TypeError, ValueError):
                continue
            factory = initializer[0]
            signature["loader"] = getattr(factory, "__name__", type(factory).__name__)
            dtype = _dtype_name(obj)
            if dtype is not None:
                signature["dtype"] = dtype
            signature["class"] = f"{type(obj).__module__}.{type(obj).__qualname__}"
            return signature
    return {
        "role": role,
        "kind": "runtime",
        "id": id(obj),
        "class": f"{type(obj).__module__}.{type(obj).__qualname__}",
    }


def stable_digest(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("ascii")).hexdigest()


def _atomic_write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    payload = json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=True).encode("ascii")
    temporary = path.with_name(path.name + ".tmp")
    try:
        with open(temporary, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_save_array(path: Path, pending: torch.Tensor) -> None:
    temporary = path.with_name(path.name + ".tmp")
    array = pending.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    try:
        with open(temporary, "wb") as handle:
            np.save(handle, array, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class CheckpointStore:
    """A checkpoint directory whose manifest is committed after each full window."""

    def __init__(self, directory: Path, key: str, config: dict[str, Any]):
        self.directory = Path(directory)
        self.key = key
        self.config = config
        self.loaded = False
        self.windows_processed = 0
        self.written = 0
        self.segments: list[str] = []
        self.pending: torch.Tensor | None = None
        self.inner_chunk_frames: int | None = None
        self.input_finished = False
        self.directory.mkdir(parents=True, exist_ok=True)
        if not self._load():
            self._reset_storage()
            _atomic_write_manifest(self.directory / _MANIFEST_NAME, self._manifest())

    def _manifest(self, *, pending_meta: dict[str, Any] | None = None) -> dict[str, Any]:
        now = time.time()
        return {
            "version": CHECKPOINT_VERSION,
            "key": self.key,
            "config": self.config,
            "windows_processed": self.windows_processed,
            "written": self.written,
            "segments": list(self.segments),
            "pending": pending_meta,
            "inner_chunk_frames": self.inner_chunk_frames,
            "input_finished": self.input_finished,
            "created_at": getattr(self, "_created_at", now),
            "updated_at": now,
        }

    def _reset_storage(self) -> None:
        if self.directory.exists():
            shutil.rmtree(self.directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.loaded = False
        self.windows_processed = 0
        self.written = 0
        self.segments = []
        self.pending = None
        self.inner_chunk_frames = None
        self.input_finished = False
        self._created_at = time.time()

    def _load(self) -> bool:
        manifest_path = self.directory / _MANIFEST_NAME
        if not manifest_path.is_file():
            if any(self.directory.iterdir()):
                LOG.warning("SeedVR2 Long Video: checkpoint has no manifest; discarding uncommitted files in %s", self.directory)
            return False
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            LOG.warning("SeedVR2 Long Video: unreadable checkpoint manifest (%s); starting over.", exc)
            return False
        try:
            if not isinstance(manifest, dict) or manifest.get("version") != CHECKPOINT_VERSION:
                LOG.warning("SeedVR2 Long Video: checkpoint version is incompatible; starting over.")
                return False
            if manifest.get("key") != self.key:
                LOG.warning("SeedVR2 Long Video: saved checkpoint does not match this input, model or settings; starting over.")
                return False
            windows = manifest.get("windows_processed")
            written = manifest.get("written")
            segments = manifest.get("segments")
            finished = manifest.get("input_finished")
            inner = manifest.get("inner_chunk_frames")
            pending_meta = manifest.get("pending")
            overlap = int(self.config["params"]["overlap_frames"])
            if type(windows) is not int or windows < 0 or type(written) is not int or written < 0:
                raise ValueError("invalid progress counters")
            if type(finished) is not bool or not isinstance(segments, list):
                raise ValueError("invalid completion state")
            if len(set(segments)) != len(segments) or any(not isinstance(name, str) or not _SEGMENT_RE.fullmatch(name) for name in segments):
                raise ValueError("invalid segment names")
            for name in segments:
                segment_path = self.directory / name
                if not segment_path.is_file() or segment_path.stat().st_size <= 0:
                    raise ValueError(f"missing or empty segment {name}")
            if windows == 0 and (written != 0 or segments or finished or inner is not None):
                raise ValueError("inconsistent empty checkpoint")
            if windows > 0:
                if not segments or written <= 0 or type(inner) is not int or inner <= 0:
                    raise ValueError("incomplete progress metadata")
            elif inner is not None:
                raise ValueError("unexpected chunk size")
            needs_pending = windows > 0 and overlap > 0 and not finished
            if needs_pending:
                if not isinstance(pending_meta, dict):
                    raise ValueError("missing pending overlap state")
                name = pending_meta.get("name")
                shape = pending_meta.get("shape")
                if not isinstance(name, str) or not _PENDING_RE.fullmatch(name) or name != f"pending_{windows:07d}.npy":
                    raise ValueError("invalid pending filename")
                array = np.load(self.directory / name, allow_pickle=False)
                if array.dtype != np.float32 or array.ndim != 4 or array.shape != tuple(shape) or array.shape[0] != overlap or array.shape[-1] != 3:
                    raise ValueError("pending tensor shape or dtype mismatch")
                pending = torch.from_numpy(array)
            else:
                if pending_meta is not None:
                    raise ValueError("unexpected pending overlap state")
                pending = None
        except Exception as exc:
            LOG.warning("SeedVR2 Long Video: checkpoint is incomplete or corrupt (%s); starting over.", exc)
            return False
        self.loaded = True
        self.windows_processed = windows
        self.written = written
        self.segments = list(segments)
        self.pending = pending
        self.inner_chunk_frames = inner
        self.input_finished = finished
        self._created_at = manifest.get("created_at", time.time())
        self._remove_unreferenced()
        return True

    def _remove_unreferenced(self) -> None:
        keep = set(self.segments)
        if self.pending is not None:
            keep.add(f"pending_{self.windows_processed:07d}.npy")
        for entry in self.directory.iterdir():
            if entry.name in keep or entry.name == _MANIFEST_NAME:
                continue
            try:
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry)
                else:
                    entry.unlink(missing_ok=True)
            except OSError as exc:
                LOG.warning("SeedVR2 Long Video: could not remove uncommitted checkpoint file %s: %s", entry, exc)

    def commit(self, *, windows_processed: int, written: int, segment_paths: list[Path],
               pending: torch.Tensor | None, inner_chunk_frames: int | None, input_finished: bool) -> None:
        pending_meta = None
        if pending is not None:
            name = f"pending_{windows_processed:07d}.npy"
            _atomic_save_array(self.directory / name, pending)
            pending_meta = {"name": name, "shape": [int(v) for v in pending.shape], "dtype": "float32"}
        manifest = {
            "version": CHECKPOINT_VERSION,
            "key": self.key,
            "config": self.config,
            "windows_processed": windows_processed,
            "written": written,
            "segments": [Path(path).name for path in segment_paths],
            "pending": pending_meta,
            "inner_chunk_frames": inner_chunk_frames,
            "input_finished": bool(input_finished),
            "created_at": getattr(self, "_created_at", time.time()),
            "updated_at": time.time(),
        }
        _atomic_write_manifest(self.directory / _MANIFEST_NAME, manifest)
        self.loaded = True
        self.windows_processed = windows_processed
        self.written = written
        self.segments = list(manifest["segments"])
        self.pending = pending
        self.inner_chunk_frames = inner_chunk_frames
        self.input_finished = bool(input_finished)
        self._remove_unreferenced()

    def discard(self) -> None:
        try:
            if self.directory.exists():
                shutil.rmtree(self.directory)
            self.loaded = False
        except OSError as exc:
            LOG.warning("SeedVR2 Long Video: could not delete completed checkpoint %s: %s", self.directory, exc)
