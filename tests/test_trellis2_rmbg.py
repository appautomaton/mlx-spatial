import mlx.core as mx
from tests.safetensors_test_utils import save_file

import mlx_spatial
from mlx_spatial.trellis2_rmbg import (
    Rmbg2KeyInventory,
    Rmbg2PortAssessment,
    Rmbg2PortBlocker,
    Rmbg2TensorProbe,
    assess_rmbg2_mlx_port,
    inspect_rmbg2_checkpoint,
    inspect_rmbg2_key_inventory,
    load_rmbg2_tensors,
)
from mlx_spatial.trellis2_rmbg_forward import (
    Rmbg2MlxForwardResult,
    Rmbg2MlxRuntimeError,
    _conv2d_nchw,
    _deform_conv2d_nchw,
    remove_background_rmbg2_mlx,
    run_rmbg2_mlx,
)


def _write_rmbg_root(root):
    root.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            "backbone.stem.weight": mx.array([[1.0, 2.0]], dtype=mx.float32),
            "backbone.block.0.bias": mx.array([3.0], dtype=mx.float32),
            "decoder.head.weight": mx.array([4.0, 5.0], dtype=mx.float32),
        },
        root / "model.safetensors",
    )
    (root / "config.json").write_text("{}")
    (root / "BiRefNet_config.py").write_text("config = {}\n")
    (root / "birefnet.py").write_text("class BiRefNet: pass\n")


def _write_rmbg_root_with_deform_conv(root):
    _write_rmbg_root(root)
    (root / "birefnet.py").write_text("from torchvision.ops import deform_conv2d\n")


def test_inspect_rmbg2_checkpoint_returns_deterministic_metadata(tmp_path):
    _write_rmbg_root(tmp_path)

    infos = inspect_rmbg2_checkpoint(tmp_path)

    assert [info.name for info in infos] == [
        "backbone.block.0.bias",
        "backbone.stem.weight",
        "decoder.head.weight",
    ]
    assert infos[0].shape == (1,)
    assert infos[0].dtype == "F32"


def test_load_rmbg2_tensors_loads_selected_mlx_arrays(tmp_path):
    _write_rmbg_root(tmp_path)

    tensors = load_rmbg2_tensors(tmp_path, prefixes=["decoder."])

    assert [tensor.name for tensor in tensors] == ["decoder.head.weight"]
    assert tensors[0].checkpoint_path == "model.safetensors"
    assert tensors[0].shape == (2,)
    assert tensors[0].dtype == "float32"
    assert tensors[0].array.tolist() == [4.0, 5.0]


def test_inspect_rmbg2_key_inventory_summarizes_prefixes_and_samples(tmp_path):
    _write_rmbg_root(tmp_path)

    inventory = inspect_rmbg2_key_inventory(tmp_path)

    assert inventory.tensor_count == 3
    assert inventory.top_level_prefixes == ("backbone", "decoder")
    assert inventory.sample_keys == (
        "backbone.block.0.bias",
        "backbone.stem.weight",
        "decoder.head.weight",
    )


def test_rmbg2_helpers_reject_invalid_inputs(tmp_path):
    invalid_cases = (
        lambda: inspect_rmbg2_checkpoint(tmp_path / "missing"),
        lambda: load_rmbg2_tensors(tmp_path / "missing", names=["x"]),
    )

    for call in invalid_cases:
        try:
            call()
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("missing RMBG checkpoint should be rejected")


def test_assess_rmbg2_mlx_port_requires_real_forward_keys_not_deform_conv_support(tmp_path):
    _write_rmbg_root_with_deform_conv(tmp_path)

    assessment = assess_rmbg2_mlx_port(tmp_path)

    assert not assessment.ready
    assert assessment.tensor_count == 3
    assert assessment.top_level_prefixes == ("backbone", "decoder")
    assert assessment.blocker is not None
    assert assessment.blocker.stage == "image-preprocessing-background"
    assert assessment.blocker.operation == "MLX BiRefNet checkpoint key mapping"
    assert "deform" not in assessment.blocker.operation.lower()


def test_assess_rmbg2_mlx_port_reports_missing_key_prefixes(tmp_path):
    _write_rmbg_root(tmp_path)

    assessment = assess_rmbg2_mlx_port(tmp_path)

    assert not assessment.ready
    assert assessment.blocker is not None
    assert assessment.blocker.operation == "MLX BiRefNet checkpoint key mapping"
    assert "squeeze_module" in assessment.blocker.reason


def test_deform_conv_matches_regular_conv_for_zero_offsets_and_unit_masks():
    values = mx.arange(1 * 2 * 4 * 4, dtype=mx.float32).reshape(1, 2, 4, 4)
    weight = mx.arange(3 * 2 * 3 * 3, dtype=mx.float32).reshape(3, 2, 3, 3) / 10
    offset = mx.zeros((1, 18, 4, 4), dtype=mx.float32)
    mask = mx.ones((1, 9, 4, 4), dtype=mx.float32)

    regular = _conv2d_nchw(values, weight, None, padding=1)
    deform = _deform_conv2d_nchw(values, weight, None, offset, mask, padding=1)

    assert mx.allclose(regular, deform, rtol=1e-3, atol=1e-3).item()


def test_deform_conv_per_tap_eval_matches_batched_eval(monkeypatch):
    import mlx_spatial.trellis2_rmbg_forward as rmbg_forward

    values = mx.arange(1 * 2 * 4 * 4, dtype=mx.float32).reshape(1, 2, 4, 4) / 16.0
    weight = mx.arange(3 * 2 * 3 * 3, dtype=mx.float32).reshape(3, 2, 3, 3) / 20.0
    bias = mx.array([0.25, -0.5, 0.75], dtype=mx.float32)
    offset = mx.sin(mx.arange(1 * 18 * 4 * 4, dtype=mx.float32).reshape(1, 18, 4, 4)) * 0.35
    mask = mx.sigmoid(mx.cos(mx.arange(1 * 9 * 4 * 4, dtype=mx.float32).reshape(1, 9, 4, 4)))

    eval_calls = 0
    real_eval = rmbg_forward.mx.eval

    def counting_eval(*args, **kwargs):
        nonlocal eval_calls
        eval_calls += 1
        return real_eval(*args, **kwargs)

    monkeypatch.setattr(rmbg_forward.mx, "eval", counting_eval)

    batched = _deform_conv2d_nchw(values, weight, bias, offset, mask, padding=1)
    batched_evals = eval_calls

    eval_calls = 0
    monkeypatch.setattr(rmbg_forward, "_DEFORM_CONV_PER_TAP_EVAL_ELEMENTS", 1)
    per_tap = _deform_conv2d_nchw(values, weight, bias, offset, mask, padding=1)
    per_tap_evals = eval_calls

    assert batched_evals == 1
    assert per_tap_evals == 9
    assert mx.allclose(batched, per_tap, rtol=1e-6, atol=1e-6).item()


def test_rmbg2_helpers_are_public_exports():
    assert mlx_spatial.Rmbg2KeyInventory is Rmbg2KeyInventory
    assert mlx_spatial.Rmbg2MlxForwardResult is Rmbg2MlxForwardResult
    assert mlx_spatial.Rmbg2MlxRuntimeError is Rmbg2MlxRuntimeError
    assert mlx_spatial.Rmbg2PortAssessment is Rmbg2PortAssessment
    assert mlx_spatial.Rmbg2PortBlocker is Rmbg2PortBlocker
    assert mlx_spatial.Rmbg2TensorProbe is Rmbg2TensorProbe
    assert mlx_spatial.assess_rmbg2_mlx_port is assess_rmbg2_mlx_port
    assert mlx_spatial.inspect_rmbg2_checkpoint is inspect_rmbg2_checkpoint
    assert mlx_spatial.inspect_rmbg2_key_inventory is inspect_rmbg2_key_inventory
    assert mlx_spatial.load_rmbg2_tensors is load_rmbg2_tensors
    assert mlx_spatial.remove_background_rmbg2_mlx is remove_background_rmbg2_mlx
    assert mlx_spatial.run_rmbg2_mlx is run_rmbg2_mlx


def test_rmbg2_forward_does_not_pin_lru_cache_and_clears_mlx_cache(tmp_path, monkeypatch):
    from PIL import Image
    import mlx_spatial.trellis2_rmbg_forward as rmbg_forward

    assert not hasattr(rmbg_forward._load_rmbg2_forward_tensors, "cache_info")

    load_calls: list[str] = []
    clear_calls = 0

    def fake_load(root):
        load_calls.append(str(root))
        return {"dummy": mx.ones((1,), dtype=mx.float32)}

    class FakeBiRefNet:
        def __init__(self, tensors):
            self.tensors = tensors

        def __call__(self, x):
            return mx.zeros((1, 1, 4, 4), dtype=mx.float32)

    def fake_clear():
        nonlocal clear_calls
        clear_calls += 1

    monkeypatch.setattr(rmbg_forward, "_load_rmbg2_forward_tensors", fake_load)
    monkeypatch.setattr(rmbg_forward, "_BiRefNetMlx", FakeBiRefNet)
    monkeypatch.setattr(rmbg_forward, "clear_mlx_cache", fake_clear)

    image = Image.new("RGB", (8, 8), (64, 128, 192))
    out1 = remove_background_rmbg2_mlx(image, root=tmp_path)
    out2 = remove_background_rmbg2_mlx(image, root=tmp_path)

    assert out1.mode == "RGBA" and out1.size == (8, 8)
    assert out2.mode == "RGBA" and out2.size == (8, 8)
    assert len(load_calls) == 2
    assert clear_calls == 2
