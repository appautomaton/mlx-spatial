"""Restricted reader for tensor-only PyTorch ZIP checkpoints."""

from __future__ import annotations

from collections import Counter, OrderedDict
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass
from io import BytesIO
import math
import os
from pathlib import Path
import pickle
import struct
import zipfile

import numpy as np

_MAX_DATA_PICKLE_BYTES = 64 * 1024 * 1024
_LOCAL_FILE_HEADER_SIG = b"PK\x03\x04"
_LOCAL_FILE_HEADER_LEN = 30
_MAX_PREAD_CHUNK_BYTES = 1 << 30
_DEFAULT_MAX_TENSOR_BYTES = 16 * 1024**3
_UNSET = object()


class _TorchStorageType:
    def __init__(self, name: str):
        self.name = name


@dataclass(frozen=True)
class _TorchStorageRef:
    storage_type: _TorchStorageType
    key: str
    location: str
    size: int


@dataclass(frozen=True)
class _TorchTensorRef:
    storage: _TorchStorageRef
    storage_offset: int
    size: tuple[int, ...]
    stride: tuple[int, ...]


def _rebuild_tensor_v2(
    storage: _TorchStorageRef,
    storage_offset: int,
    size: Sequence[int],
    stride: Sequence[int],
    requires_grad: bool,
    backward_hooks: object,
) -> _TorchTensorRef:
    del requires_grad, backward_hooks
    return _TorchTensorRef(
        storage=storage,
        storage_offset=int(storage_offset),
        size=tuple(int(value) for value in size),
        stride=tuple(int(value) for value in stride),
    )


class _RestrictedTorchZipUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> object:
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "torch" and name.endswith("Storage"):
            return _TorchStorageType(name)
        raise pickle.UnpicklingError(f"unsupported PyTorch checkpoint global: {module}.{name}")

    def persistent_load(self, persistent_id: object) -> _TorchStorageRef:
        if not isinstance(persistent_id, tuple) or len(persistent_id) < 5:
            raise pickle.UnpicklingError(f"unsupported persistent id: {persistent_id!r}")
        tag, storage_type, key, location, size = persistent_id[:5]
        if tag != "storage" or not isinstance(storage_type, _TorchStorageType):
            raise pickle.UnpicklingError(f"unsupported storage persistent id: {persistent_id!r}")
        return _TorchStorageRef(
            storage_type=storage_type,
            key=str(key),
            location=str(location),
            size=int(size),
        )


_TORCH_STORAGE_DTYPES = {
    "FloatStorage": np.dtype("<f4"),
    "DoubleStorage": np.dtype("<f8"),
    "HalfStorage": np.dtype("<f2"),
    "BFloat16Storage": np.dtype("<u2"),
    "LongStorage": np.dtype("<i8"),
    "IntStorage": np.dtype("<i4"),
    "ShortStorage": np.dtype("<i2"),
    "CharStorage": np.dtype("<i1"),
    "ByteStorage": np.dtype("<u1"),
    "BoolStorage": np.dtype("?"),
}

_TORCH_STORAGE_DTYPE_NAMES = {
    "BFloat16Storage": "bfloat16",
}


@dataclass(frozen=True)
class TorchCheckpointTensorInfo:
    """Tensor metadata available from a PyTorch ZIP without loading storage."""

    name: str
    shape: tuple[int, ...]
    dtype: str


class TorchZipCheckpoint:
    """Reusable single-open handle for inspecting and streaming a PyTorch ZIP archive.

    Parses `data.pkl` once and reads uncompressed (`ZIP_STORED`) tensor storages via
    `os.pread` to bypass `ZipExtFile` / `zlib.crc32` overhead without holding `mmap`
    export pointers.
    """

    def __init__(
        self,
        source: str | Path,
        *,
        max_archive_bytes: int | None = 16 * 1024**3,
        max_tensor_bytes: int | None = 16 * 1024**3,
    ) -> None:
        self.path = _validate_checkpoint(source, max_archive_bytes=max_archive_bytes)
        self.max_archive_bytes = max_archive_bytes
        self.max_tensor_bytes = max_tensor_bytes
        self._file_size = int(self.path.stat().st_size)
        self._archive: zipfile.ZipFile | None = None
        self._fd: int | None = None
        self._prefix: str = ""
        self._all_tensors: list[tuple[str, _TorchTensorRef]] = []
        self._infos: tuple[TorchCheckpointTensorInfo, ...] | None = None

        try:
            self._archive = zipfile.ZipFile(self.path)
            self._fd = os.open(self.path, os.O_RDONLY)
            data_pickle = _torch_zip_data_pickle_name(self._archive)
            self._prefix = (
                data_pickle[: -len("/data.pkl")] if data_pickle.endswith("/data.pkl") else ""
            )
            state_dict = _load_pickled_state_dict(self._archive, data_pickle=data_pickle)
            self._all_tensors = [
                (str(key), tensor)
                for key, tensor in state_dict.items()
                if isinstance(tensor, _TorchTensorRef)
            ]
            if not self._all_tensors:
                raise ValueError(
                    "restricted PyTorch checkpoint reader found no tensor state_dict entries"
                )
        except BaseException:
            self.close()
            raise

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> TorchZipCheckpoint:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        archive = getattr(self, "_archive", None)
        fd = getattr(self, "_fd", None)
        self._archive = None
        self._fd = None
        try:
            if archive is not None:
                archive.close()
        finally:
            if fd is not None:
                os.close(fd)

    def inspect(
        self,
        *,
        max_tensor_bytes: int | None | object = _UNSET,
    ) -> tuple[TorchCheckpointTensorInfo, ...]:
        """Validate central-directory storage metadata and return sorted tensor infos."""

        archive = self._require_open()
        limit: int | None = (
            self.max_tensor_bytes
            if max_tensor_bytes is _UNSET
            else max_tensor_bytes  # type: ignore[assignment]
        )
        if self._infos is not None and limit == self.max_tensor_bytes:
            return self._infos
        infos: list[TorchCheckpointTensorInfo] = []
        for name, tensor in self._all_tensors:
            storage_name = tensor.storage.storage_type.name
            dtype = _TORCH_STORAGE_DTYPES.get(storage_name)
            if dtype is None:
                raise ValueError(f"unsupported PyTorch storage type: {storage_name}")
            _validate_tensor_layout(tensor)
            storage_bytes = tensor.storage.size * dtype.itemsize
            if limit is not None and storage_bytes > limit:
                raise ValueError(
                    f"tensor storage {tensor.storage.key!r} is {storage_bytes} bytes, "
                    f"limit is {limit}"
                )
            _validate_storage_member(
                archive,
                self._prefix,
                tensor,
                expected_bytes=storage_bytes,
                max_tensor_bytes=limit,
            )
            dtype_label = _TORCH_STORAGE_DTYPE_NAMES.get(storage_name, dtype.name)
            infos.append(
                TorchCheckpointTensorInfo(
                    name=name,
                    shape=tensor.size,
                    dtype=dtype_label,
                )
            )
        result = tuple(sorted(infos, key=lambda info: info.name))
        if limit == self.max_tensor_bytes:
            self._infos = result
        return result

    def iter_tensors(
        self,
        *,
        names: Collection[str] | None = None,
        prefixes: Sequence[str] | None = None,
        copy: bool = False,
        max_tensor_bytes: int | None | object = _UNSET,
    ) -> Iterator[tuple[str, np.ndarray]]:
        """Stream selected tensors one by one without retaining full storage caches."""

        if names is not None and prefixes is not None:
            raise ValueError("pass at most one of names or prefixes")

        archive = self._require_open()
        limit: int | None = (
            self.max_tensor_bytes
            if max_tensor_bytes is _UNSET
            else max_tensor_bytes  # type: ignore[assignment]
        )
        name_filter = set(names) if names is not None else None
        prefix_filter = tuple(prefixes) if prefixes is not None else None

        selected: list[tuple[str, _TorchTensorRef]] = []
        for name, tensor in self._all_tensors:
            if name_filter is not None and name not in name_filter:
                continue
            if prefix_filter is not None and not name.startswith(prefix_filter):
                continue
            selected.append((name, tensor))

        remaining_refs: Counter[tuple[str, str]] = Counter(
            (tensor.storage.storage_type.name, tensor.storage.key)
            for _, tensor in selected
        )
        storage_cache: dict[tuple[str, str], np.ndarray] = {}

        for name, tensor in selected:
            cache_key = (tensor.storage.storage_type.name, tensor.storage.key)
            remaining = remaining_refs[cache_key]
            remaining_refs[cache_key] = remaining - 1
            release_after = remaining <= 1
            array = _tensor_ref_to_numpy(
                archive,
                self._prefix,
                tensor,
                storage_cache,
                max_tensor_bytes=limit,
                copy=copy,
                release_after=release_after,
                raw_fd=self._fd,
                file_size=self._file_size,
            )
            yield name, array

    def _require_open(self) -> zipfile.ZipFile:
        if self._archive is None:
            raise ValueError(f"TorchZipCheckpoint is closed: {self.path}")
        return self._archive


def open_torch_zip_checkpoint(
    source: str | Path,
    *,
    max_archive_bytes: int | None = 16 * 1024**3,
    max_tensor_bytes: int | None = 16 * 1024**3,
) -> TorchZipCheckpoint:
    """Open a PyTorch ZIP checkpoint once for repeated inspection and streaming."""

    return TorchZipCheckpoint(
        source,
        max_archive_bytes=max_archive_bytes,
        max_tensor_bytes=max_tensor_bytes,
    )


def inspect_torch_zip_checkpoint(
    source: str | Path | TorchZipCheckpoint,
    *,
    max_archive_bytes: int | None = 16 * 1024**3,
    max_tensor_bytes: int | None | object = _UNSET,
) -> tuple[TorchCheckpointTensorInfo, ...]:
    """Inspect tensor names, shapes, and dtypes without reading tensor payloads."""

    if isinstance(source, TorchZipCheckpoint):
        return source.inspect(max_tensor_bytes=max_tensor_bytes)
    resolved_tensor_limit: int | None = (
        _DEFAULT_MAX_TENSOR_BYTES
        if max_tensor_bytes is _UNSET
        else max_tensor_bytes  # type: ignore[assignment]
    )
    with open_torch_zip_checkpoint(
        source,
        max_archive_bytes=max_archive_bytes,
        max_tensor_bytes=resolved_tensor_limit,
    ) as ckpt:
        return ckpt.inspect()


def iter_torch_zip_tensors(
    source: str | Path | TorchZipCheckpoint,
    *,
    names: Collection[str] | None = None,
    prefixes: Sequence[str] | None = None,
    copy: bool = False,
    max_archive_bytes: int | None = 16 * 1024**3,
    max_tensor_bytes: int | None | object = _UNSET,
) -> Iterator[tuple[str, np.ndarray]]:
    """Stream tensors one by one from a PyTorch ZIP without retaining full storage caches.

    Single-reference contiguous full-storage tensors are yielded as read-only NumPy views
    when ``copy=False`` to avoid doubling peak memory during weight streaming.
    `BFloat16Storage` tensors are decoded to `float32` without importing Torch.
    """

    if isinstance(source, TorchZipCheckpoint):
        yield from source.iter_tensors(
            names=names,
            prefixes=prefixes,
            copy=copy,
            max_tensor_bytes=max_tensor_bytes,
        )
        return

    resolved_tensor_limit: int | None = (
        _DEFAULT_MAX_TENSOR_BYTES
        if max_tensor_bytes is _UNSET
        else max_tensor_bytes  # type: ignore[assignment]
    )
    with open_torch_zip_checkpoint(
        source,
        max_archive_bytes=max_archive_bytes,
        max_tensor_bytes=resolved_tensor_limit,
    ) as ckpt:
        yield from ckpt.iter_tensors(
            names=names,
            prefixes=prefixes,
            copy=copy,
        )


def load_torch_zip_state_dict(
    source: str | Path | TorchZipCheckpoint,
    *,
    max_archive_bytes: int | None = 16 * 1024**3,
    max_tensor_bytes: int | None | object = _UNSET,
) -> dict[str, np.ndarray]:
    """Load tensor values without importing Torch or executing checkpoint code."""

    return dict(
        iter_torch_zip_tensors(
            source,
            copy=True,
            max_archive_bytes=max_archive_bytes,
            max_tensor_bytes=max_tensor_bytes,
        )
    )


def _validate_checkpoint(source: str | Path, *, max_archive_bytes: int | None) -> Path:
    checkpoint = Path(source)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"PyTorch checkpoint not found: {checkpoint}")
    if max_archive_bytes is not None and checkpoint.stat().st_size > max_archive_bytes:
        raise ValueError(
            f"archive is {checkpoint.stat().st_size} bytes, limit is {max_archive_bytes}"
        )
    return checkpoint


def _load_pickled_state_dict(
    archive: zipfile.ZipFile,
    *,
    data_pickle: str | None = None,
) -> OrderedDict[str, object] | dict[str, object]:
    member = _torch_zip_data_pickle_name(archive) if data_pickle is None else data_pickle
    info = archive.getinfo(member)
    if info.file_size > _MAX_DATA_PICKLE_BYTES:
        raise ValueError(
            f"PyTorch checkpoint metadata {member!r} is {info.file_size} bytes, "
            f"limit is {_MAX_DATA_PICKLE_BYTES}"
        )
    with archive.open(member) as handle:
        raw_pickle = handle.read(_MAX_DATA_PICKLE_BYTES + 1)
    if len(raw_pickle) > _MAX_DATA_PICKLE_BYTES:
        raise ValueError(
            f"PyTorch checkpoint metadata {member!r} exceeded limit {_MAX_DATA_PICKLE_BYTES} bytes"
        )
    root = _RestrictedTorchZipUnpickler(BytesIO(raw_pickle)).load()
    return _extract_state_dict(root)


def _torch_zip_data_pickle_name(archive: zipfile.ZipFile) -> str:
    candidates = sorted(
        (name for name in archive.namelist() if name == "data.pkl" or name.endswith("/data.pkl")),
        key=lambda name: (name.count("/"), name),
    )
    if not candidates:
        raise ValueError("PyTorch zip checkpoint does not contain data.pkl")
    return candidates[0]


def _validate_storage_member(
    archive: zipfile.ZipFile,
    prefix: str,
    tensor: _TorchTensorRef,
    *,
    expected_bytes: int,
    max_tensor_bytes: int | None,
) -> zipfile.ZipInfo:
    member = f"{prefix}/data/{tensor.storage.key}" if prefix else f"data/{tensor.storage.key}"
    try:
        info = archive.getinfo(member)
    except KeyError as error:
        raise ValueError(
            f"missing tensor storage member {member!r} for storage {tensor.storage.key!r}"
        ) from error
    if info.file_size != expected_bytes:
        raise ValueError(
            f"tensor storage {tensor.storage.key!r} contains {info.file_size} bytes, "
            f"expected {expected_bytes}"
        )
    if max_tensor_bytes is not None and info.file_size > max_tensor_bytes:
        raise ValueError(
            f"tensor storage {tensor.storage.key!r} is {info.file_size} bytes, "
            f"limit is {max_tensor_bytes}"
        )
    return info


def _extract_state_dict(root: object) -> OrderedDict[str, object] | dict[str, object]:
    if isinstance(root, (OrderedDict, dict)):
        for key in ("state_dict", "model"):
            value = root.get(key)
            if isinstance(value, (OrderedDict, dict)) and any(
                isinstance(entry, _TorchTensorRef) for entry in value.values()
            ):
                return value
        if any(isinstance(value, _TorchTensorRef) for value in root.values()):
            return root
        if isinstance(root, OrderedDict):
            return root
    raise ValueError(f"unsupported PyTorch checkpoint root object: {type(root).__name__}")


def _pread_exact(fd: int, offset: int, size: int) -> bytes:
    if size == 0:
        return b""
    chunks: list[bytes] = []
    remaining = size
    pos = offset
    while remaining > 0:
        chunk = os.pread(fd, min(remaining, _MAX_PREAD_CHUNK_BYTES), pos)
        if not chunk:
            break
        chunks.append(chunk)
        n = len(chunk)
        pos += n
        remaining -= n
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _read_storage_bytes(
    archive: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    expected_bytes: int,
    storage_key: str,
    raw_fd: int | None,
    file_size: int | None,
) -> bytes:
    if (
        raw_fd is not None
        and file_size is not None
        and info.header_offset >= 0
        and info.compress_type == zipfile.ZIP_STORED
        and info.compress_size == expected_bytes
        and (info.flag_bits & 0x61) == 0
    ):
        hdr = _pread_exact(raw_fd, info.header_offset, _LOCAL_FILE_HEADER_LEN)
        if len(hdr) == _LOCAL_FILE_HEADER_LEN and hdr[:4] == _LOCAL_FILE_HEADER_SIG:
            local_flags, local_compress = struct.unpack_from("<HH", hdr, 6)
            fname_len, extra_len = struct.unpack_from("<HH", hdr, 26)
            data_offset = info.header_offset + _LOCAL_FILE_HEADER_LEN + fname_len + extra_len
            end_limit = getattr(info, "_end_offset", None)
            if not isinstance(end_limit, int) or end_limit <= 0:
                end_limit = getattr(archive, "start_dir", file_size)
            end_bound = min(file_size, int(end_limit))
            if (
                local_compress == zipfile.ZIP_STORED
                and (local_flags & 0x61) == 0
                and data_offset + expected_bytes <= end_bound
            ):
                raw_bytes = _pread_exact(raw_fd, data_offset, expected_bytes)
                if len(raw_bytes) != expected_bytes:
                    raise ValueError(
                        f"tensor storage {storage_key!r} read {len(raw_bytes)} bytes, "
                        f"expected {expected_bytes}"
                    )
                return raw_bytes

    with archive.open(info) as handle:
        raw_bytes = handle.read(expected_bytes + 1)
    if len(raw_bytes) != expected_bytes:
        raise ValueError(
            f"tensor storage {storage_key!r} decoded {len(raw_bytes)} bytes, "
            f"expected {expected_bytes}"
        )
    return raw_bytes


def _decode_bfloat16_u16_to_float32(u16: np.ndarray) -> np.ndarray:
    bits = u16.astype(np.uint32)
    bits <<= np.uint32(16)
    return bits.view(np.float32)


def _tensor_ref_to_numpy(
    archive: zipfile.ZipFile,
    prefix: str,
    tensor: _TorchTensorRef,
    storage_cache: dict[tuple[str, str], np.ndarray],
    *,
    max_tensor_bytes: int | None,
    copy: bool = True,
    release_after: bool = False,
    raw_fd: int | None = None,
    file_size: int | None = None,
) -> np.ndarray:
    storage_name = tensor.storage.storage_type.name
    dtype = _TORCH_STORAGE_DTYPES.get(storage_name)
    if dtype is None:
        raise ValueError(f"unsupported PyTorch storage type: {storage_name}")
    is_bf16 = storage_name == "BFloat16Storage"
    _validate_tensor_layout(tensor)

    cache_key = (storage_name, tensor.storage.key)
    if cache_key in storage_cache:
        storage = storage_cache.pop(cache_key) if release_after else storage_cache[cache_key]
    else:
        expected_bytes = tensor.storage.size * dtype.itemsize
        info = _validate_storage_member(
            archive,
            prefix,
            tensor,
            expected_bytes=expected_bytes,
            max_tensor_bytes=max_tensor_bytes,
        )
        raw_bytes = _read_storage_bytes(
            archive,
            info,
            expected_bytes=expected_bytes,
            storage_key=tensor.storage.key,
            raw_fd=raw_fd,
            file_size=file_size,
        )
        storage = np.frombuffer(raw_bytes, dtype=dtype)
        if not release_after:
            storage_cache[cache_key] = storage

    offset = tensor.storage_offset
    if any(dimension == 0 for dimension in tensor.size):
        return np.empty(tensor.size, dtype=np.float32 if is_bf16 else dtype)
    if not tensor.size:
        scalar = np.array(storage[offset], dtype=dtype)
        return _decode_bfloat16_u16_to_float32(scalar) if is_bf16 else scalar

    numel = math.prod(tensor.size)
    if (
        not copy
        and offset == 0
        and numel == tensor.storage.size
        and _is_c_contiguous_strides(tensor.size, tensor.stride)
    ):
        arr = storage.reshape(tensor.size)
        return _decode_bfloat16_u16_to_float32(arr) if is_bf16 else arr

    byte_strides = tuple(stride * dtype.itemsize for stride in tensor.stride)
    view = np.lib.stride_tricks.as_strided(
        storage[offset:],
        shape=tensor.size,
        strides=byte_strides,
        writeable=False,
    )
    if is_bf16:
        return _decode_bfloat16_u16_to_float32(view)
    return np.array(view, copy=True)


def _is_c_contiguous_strides(shape: tuple[int, ...], strides: tuple[int, ...]) -> bool:
    expected = 1
    for dim, stride in zip(reversed(shape), reversed(strides), strict=True):
        if dim != 1 and stride != expected:
            return False
        expected *= dim
    return True


def _validate_tensor_layout(tensor: _TorchTensorRef) -> None:
    """Reject malformed views before NumPy is allowed to construct them."""

    if tensor.storage.size < 0:
        raise ValueError(f"invalid storage size for tensor: {tensor.storage.size}")
    if len(tensor.size) != len(tensor.stride):
        raise ValueError("tensor shape and stride ranks do not match")
    if any(dimension < 0 for dimension in tensor.size):
        raise ValueError(f"invalid tensor shape: {tensor.size}")
    if any(stride < 0 for stride in tensor.stride):
        raise ValueError(f"negative tensor strides are unsupported: {tensor.stride}")

    offset = tensor.storage_offset
    if any(dimension == 0 for dimension in tensor.size):
        if offset < 0 or offset > tensor.storage.size:
            raise ValueError(f"invalid storage offset for empty tensor: {offset}")
        return
    if offset < 0 or offset >= tensor.storage.size:
        raise ValueError(f"invalid storage offset for tensor: {offset}")
    final_index = offset + sum(
        (dimension - 1) * stride
        for dimension, stride in zip(tensor.size, tensor.stride, strict=True)
    )
    if final_index >= tensor.storage.size:
        raise ValueError(
            f"tensor view exceeds storage: final index {final_index}, "
            f"storage size {tensor.storage.size}"
        )
