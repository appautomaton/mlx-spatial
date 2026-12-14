import pickle
import sys
import types
import zipfile
from collections import OrderedDict
from io import BytesIO

import numpy as np
import pytest

from mlx_spatial.torch_checkpoint import (
    inspect_torch_zip_checkpoint,
    iter_torch_zip_tensors,
    load_torch_zip_state_dict,
)
from tests.safetensors_test_utils import write_torch_zip_checkpoint


def test_restricted_torch_zip_reader_preserves_names_shapes_dtypes_and_values(tmp_path):
    path = tmp_path / "model.ckpt"
    expected = {
        "half.weight": np.array([[1.0, 2.0]], dtype=np.float16),
        "float.bias": np.array([3.0], dtype=np.float32),
        "empty.buffer": np.empty((0, 2), dtype=np.float32),
    }
    write_torch_zip_checkpoint(path, expected)

    infos = inspect_torch_zip_checkpoint(path)
    arrays = load_torch_zip_state_dict(path)

    assert [(info.name, info.shape, info.dtype) for info in infos] == [
        ("empty.buffer", (0, 2), "float32"),
        ("float.bias", (1,), "float32"),
        ("half.weight", (1, 2), "float16"),
    ]
    for name, value in expected.items():
        np.testing.assert_array_equal(arrays[name], value)
        assert arrays[name].flags.writeable


def test_restricted_torch_zip_reader_enforces_archive_and_tensor_limits(tmp_path):
    path = tmp_path / "model.ckpt"
    write_torch_zip_checkpoint(path, {"weight": np.ones((8,), dtype=np.float32)})

    with pytest.raises(ValueError, match="archive is"):
        inspect_torch_zip_checkpoint(path, max_archive_bytes=1)
    with pytest.raises(ValueError, match="tensor storage"):
        inspect_torch_zip_checkpoint(path, max_tensor_bytes=1)


def test_iter_torch_zip_tensors_streams_with_filters_and_copy_modes(tmp_path):
    path = tmp_path / "stream.pt"
    expected = {
        "agg.w": np.arange(12, dtype=np.float32).reshape(3, 4),
        "agg.b": np.array([1.0, 2.0, 3.0], dtype=np.float32),
        "head.w": np.arange(6, dtype=np.float32).reshape(2, 3),
        "scalar": np.array(42.0, dtype=np.float32),
    }
    write_torch_zip_checkpoint(path, expected)

    by_prefix = dict(iter_torch_zip_tensors(path, prefixes=("agg.",)))
    assert set(by_prefix) == {"agg.w", "agg.b"}
    np.testing.assert_array_equal(by_prefix["agg.w"], expected["agg.w"])
    assert not by_prefix["agg.w"].flags.writeable

    by_names = dict(iter_torch_zip_tensors(path, names={"head.w", "scalar"}, copy=True))
    assert set(by_names) == {"head.w", "scalar"}
    np.testing.assert_array_equal(by_names["head.w"], expected["head.w"])
    np.testing.assert_array_equal(by_names["scalar"], expected["scalar"])
    assert by_names["head.w"].flags.writeable

    assert list(iter_torch_zip_tensors(path, prefixes=("missing.",))) == []

    with pytest.raises(ValueError, match="at most one"):
        list(iter_torch_zip_tensors(path, names={"agg.w"}, prefixes=("agg.",)))


def test_torch_zip_shared_storage_strided_views_and_corrupt_archive_validation(tmp_path):
    # Build a synthetic archive where two tensors share one storage with offset + transposed strides,
    # plus decoy files ("bad_data.pkl" and a deeper "archive/sub/data.pkl").
    class _StorageProxy:
        def __init__(self, stype, key: str, size: int):
            self.stype = stype
            self.key = key
            self.size = size

    class _TensorProxy:
        def __init__(self, rebuild, storage, offset: int, shape: tuple[int, ...], stride: tuple[int, ...]):
            self.rebuild = rebuild
            self.storage = storage
            self.offset = offset
            self.shape = shape
            self.stride = stride

        def __reduce__(self):
            return self.rebuild, (self.storage, self.offset, self.shape, self.stride, False, OrderedDict())

    class _Pickler(pickle.Pickler):
        def persistent_id(self, value):
            if isinstance(value, _StorageProxy):
                return ("storage", value.stype, value.key, "cpu", value.size)
            return None

    torch_mod = types.ModuleType("torch")
    torch_utils = types.ModuleType("torch._utils")

    def rebuild_tensor_v2(*_):
        raise AssertionError("must not run during pickling")

    rebuild_tensor_v2.__name__ = "_rebuild_tensor_v2"
    rebuild_tensor_v2.__qualname__ = "_rebuild_tensor_v2"
    rebuild_tensor_v2.__module__ = "torch._utils"
    torch_utils._rebuild_tensor_v2 = rebuild_tensor_v2
    float_storage = type("FloatStorage", (), {"__module__": "torch"})
    torch_mod.FloatStorage = float_storage

    backing = np.arange(10, dtype="<f4")
    shared = _StorageProxy(float_storage, "0", 10)
    state = OrderedDict(
        [
            ("full", _TensorProxy(rebuild_tensor_v2, shared, 0, (10,), (1,))),
            ("slice_t", _TensorProxy(rebuild_tensor_v2, shared, 2, (2, 3), (1, 2))),
        ]
    )

    prev_torch = sys.modules.get("torch")
    prev_utils = sys.modules.get("torch._utils")
    sys.modules["torch"] = torch_mod
    sys.modules["torch._utils"] = torch_utils
    try:
        buf = BytesIO()
        _Pickler(buf, protocol=2).dump({"state_dict": state})
    finally:
        if prev_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = prev_torch
        if prev_utils is None:
            sys.modules.pop("torch._utils", None)
        else:
            sys.modules["torch._utils"] = prev_utils

    path = tmp_path / "shared.pt"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("bad_data.pkl", b"not a pickle")
        archive.writestr("archive/a_nested/data.pkl", b"not a pickle")
        archive.writestr("archive/data.pkl", buf.getvalue())
        archive.writestr("archive/data/0", backing.tobytes())

    infos = inspect_torch_zip_checkpoint(path)
    assert [(i.name, i.shape) for i in infos] == [("full", (10,)), ("slice_t", (2, 3))]

    streamed = dict(iter_torch_zip_tensors(path, copy=False))
    np.testing.assert_array_equal(streamed["full"], backing)
    expected_slice_t = np.array([[2.0, 4.0, 6.0], [3.0, 5.0, 7.0]], dtype=np.float32)
    np.testing.assert_array_equal(streamed["slice_t"], expected_slice_t)

    # Corrupt archive missing storage member "archive/data/0" must fail cleanly with ValueError.
    corrupt = tmp_path / "missing_member.pt"
    with zipfile.ZipFile(corrupt, "w", compression=zipfile.ZIP_STORED) as archive:
        archive.writestr("archive/data.pkl", buf.getvalue())

    with pytest.raises(ValueError, match="missing tensor storage member"):
        inspect_torch_zip_checkpoint(corrupt)
    with pytest.raises(ValueError, match="missing tensor storage member"):
        list(iter_torch_zip_tensors(corrupt))
