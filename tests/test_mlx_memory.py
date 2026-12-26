import mlx.core as mx
import pytest

import mlx_spatial.mlx_memory as mlx_memory
from mlx_spatial.mlx_memory import (
    IN_MEMORY_OVOXEL_MIN_MEMORY_BYTES,
    clear_mlx_cache,
    mlx_memory_snapshot,
    mlx_total_memory_bytes,
    reset_mlx_peak_memory,
    set_mlx_cache_limit,
    should_persist_decoded_ovoxel_artifacts,
)


def test_mlx_memory_helpers_are_safe_to_call():
    reset_mlx_peak_memory()
    clear_mlx_cache()

    snapshot = mlx_memory_snapshot()

    assert snapshot.active_bytes is None or snapshot.active_bytes >= 0
    assert snapshot.peak_bytes is None or snapshot.peak_bytes >= 0
    assert snapshot.cache_bytes is None or snapshot.cache_bytes >= 0
    assert snapshot.as_dict() == {
        "active_bytes": snapshot.active_bytes,
        "peak_bytes": snapshot.peak_bytes,
    }
    assert snapshot.as_dict(include_cache=True) == {
        "active_bytes": snapshot.active_bytes,
        "peak_bytes": snapshot.peak_bytes,
        "cache_bytes": snapshot.cache_bytes,
    }


def test_clear_mlx_cache_collects_gc_before_sync_and_clear(monkeypatch):
    events: list[str] = []

    monkeypatch.setattr(mlx_memory.gc, "collect", lambda: events.append("gc.collect") or 0)
    monkeypatch.setattr(mx, "synchronize", lambda: events.append("mx.synchronize"))
    monkeypatch.setattr(mx, "clear_cache", lambda: events.append("mx.clear_cache"))

    clear_mlx_cache()

    assert events == ["gc.collect", "mx.synchronize", "mx.clear_cache"]


def test_mlx_total_memory_bytes_reads_device_info(monkeypatch):
    monkeypatch.setattr(mx, "device_info", lambda: {"memory_size": 128 * 1024**3})
    assert mlx_total_memory_bytes() == 128 * 1024**3

    monkeypatch.setattr(mx, "device_info", lambda: {"memory_size": 0})
    assert mlx_total_memory_bytes() is None

    monkeypatch.setattr(mx, "device_info", lambda: {"memory_size": True})
    assert mlx_total_memory_bytes() is None

    monkeypatch.setattr(mx, "device_info", lambda: {"memory_size": float("nan")})
    assert mlx_total_memory_bytes() is None

    monkeypatch.setattr(mx, "device_info", lambda: {"memory_size": float("inf")})
    assert mlx_total_memory_bytes() is None


def test_mlx_total_memory_bytes_falls_back_to_gpu_when_default_device_omits_memory(monkeypatch):
    seen = []

    def fake_device_info(*args):
        seen.append(args)
        if not args:
            return {"architecture": "arm64", "device_name": "Apple M5 Max"}
        if args == (mx.gpu,):
            return {"architecture": "applegpu_g17s", "memory_size": 128 * 1024**3}
        return {}

    monkeypatch.setattr(mx, "device_info", fake_device_info)
    assert mlx_total_memory_bytes() == 128 * 1024**3
    assert seen == [(), (mx.gpu,)]


def test_mlx_total_memory_bytes_reports_memory_under_cpu_default_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        total = mlx_total_memory_bytes()
    finally:
        mx.set_default_device(previous)

    if mx.metal.is_available():
        assert total is not None and total > 0


def test_should_persist_decoded_ovoxel_artifacts_disabled_by_default_across_ram_tiers(monkeypatch):
    gib = 1024**3
    assert IN_MEMORY_OVOXEL_MIN_MEMORY_BYTES == 64 * gib

    for total_ram in (128 * gib, 64 * gib + 1, 64 * gib, 32 * gib, 16 * gib, None):
        monkeypatch.setattr(mlx_memory, "mlx_total_memory_bytes", lambda value=total_ram: value)
        assert should_persist_decoded_ovoxel_artifacts() is False
        assert should_persist_decoded_ovoxel_artifacts(None) is False
        assert should_persist_decoded_ovoxel_artifacts(False) is False
        assert should_persist_decoded_ovoxel_artifacts(True) is True

    with pytest.raises(ValueError, match="min_in_memory_bytes must be non-negative"):
        should_persist_decoded_ovoxel_artifacts(min_in_memory_bytes=-1)


def test_set_mlx_cache_limit_delegates_and_validates(monkeypatch):
    seen: list[int] = []

    def fake_set_cache_limit(limit: int) -> int:
        seen.append(limit)
        return 4096

    monkeypatch.setattr(mx, "set_cache_limit", fake_set_cache_limit, raising=False)
    assert set_mlx_cache_limit(1024) == 4096
    assert seen == [1024]

    with pytest.raises(ValueError, match="limit_bytes must be a non-negative integer"):
        set_mlx_cache_limit(-1)
    with pytest.raises(ValueError, match="limit_bytes must be a non-negative integer"):
        set_mlx_cache_limit(True)
