"""Small MLX memory helpers used by staged local inference pipelines."""

from __future__ import annotations

import gc
import math
from dataclasses import dataclass

import mlx.core as mx

IN_MEMORY_OVOXEL_MIN_MEMORY_BYTES = 64 * 1024**3


@dataclass(frozen=True)
class MlxMemorySnapshot:
    """Point-in-time MLX allocator counters."""

    active_bytes: int | None
    peak_bytes: int | None
    cache_bytes: int | None = None

    def as_dict(self, *, include_cache: bool = False) -> dict[str, int | None]:
        result: dict[str, int | None] = {
            "active_bytes": self.active_bytes,
            "peak_bytes": self.peak_bytes,
        }
        if include_cache:
            result["cache_bytes"] = self.cache_bytes
        return result


def mlx_memory_snapshot() -> MlxMemorySnapshot:
    """Return MLX active/peak/cache memory counters when the runtime exposes them."""

    return MlxMemorySnapshot(
        active_bytes=_optional_memory_counter("get_active_memory"),
        peak_bytes=_optional_memory_counter("get_peak_memory"),
        cache_bytes=_optional_memory_counter("get_cache_memory"),
    )


def mlx_total_memory_bytes() -> int | None:
    """Return total unified or device memory reported by MLX in bytes."""

    info_fn = getattr(mx, "device_info", None)
    if info_fn is None:
        metal = getattr(mx, "metal", None)
        info_fn = getattr(metal, "device_info", None) if metal is not None else None
    if info_fn is None:
        return None
    info = _query_device_info(info_fn)
    if info is not None and "memory_size" in info:
        return _parse_memory_size_bytes(info.get("memory_size"))

    gpu = getattr(mx, "gpu", None)
    if gpu is not None:
        gpu_info = _query_device_info(info_fn, gpu)
        if gpu_info is not None and "memory_size" in gpu_info:
            return _parse_memory_size_bytes(gpu_info.get("memory_size"))
    return None


def should_persist_decoded_ovoxel_artifacts(
    save_decoded: bool | None = None,
    *,
    min_in_memory_bytes: int = IN_MEMORY_OVOXEL_MIN_MEMORY_BYTES,
) -> bool:
    """Decide whether staged O-Voxel pipelines should persist intermediate NPZ files.

    Explicit boolean overrides always win. In automatic mode (`save_decoded=None`),
    machines with more than 64 GiB of unified memory keep decoded O-Voxel buffers in
    RAM to avoid SSD write amplification, while machines at or below 64 GiB (or with
    unknown memory capacity) spill to disk before handing off to SpatialKit.
    """

    if min_in_memory_bytes < 0:
        raise ValueError(f"min_in_memory_bytes must be non-negative, got {min_in_memory_bytes}")
    if save_decoded is not None:
        return bool(save_decoded)
    total_bytes = mlx_total_memory_bytes()
    if total_bytes is None:
        return True
    return total_bytes <= min_in_memory_bytes


def reset_mlx_peak_memory() -> None:
    """Reset MLX peak-memory accounting when supported."""

    reset = getattr(mx, "reset_peak_memory", None)
    if reset is not None:
        reset()


def clear_mlx_cache() -> None:
    """Collect dead Python references, synchronize MLX work, and release unused Metal cache."""

    gc.collect()
    synchronize = getattr(mx, "synchronize", None)
    if synchronize is not None:
        synchronize()
    clear = getattr(mx, "clear_cache", None)
    if clear is not None:
        clear()


def _optional_memory_counter(name: str) -> int | None:
    counter = getattr(mx, name, None)
    if counter is None:
        return None
    return int(counter())


def _query_device_info(info_fn: object, *args: object) -> dict[str, object] | None:
    if not callable(info_fn):
        return None
    try:
        info = info_fn(*args)
    except Exception:
        return None
    return info if isinstance(info, dict) else None


def _parse_memory_size_bytes(raw_memory: object) -> int | None:
    if isinstance(raw_memory, bool) or not isinstance(raw_memory, (int, float)):
        return None
    if isinstance(raw_memory, float) and not math.isfinite(raw_memory):
        return None
    memory_bytes = int(raw_memory)
    return memory_bytes if memory_bytes > 0 else None


__all__ = [
    "IN_MEMORY_OVOXEL_MIN_MEMORY_BYTES",
    "MlxMemorySnapshot",
    "clear_mlx_cache",
    "mlx_memory_snapshot",
    "mlx_total_memory_bytes",
    "reset_mlx_peak_memory",
    "should_persist_decoded_ovoxel_artifacts",
]
