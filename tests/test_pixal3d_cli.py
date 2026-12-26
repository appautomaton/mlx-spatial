import json

from mlx_spatial.pixal3d import main as pixal3d_main
from tests.pixal3d_fixtures import write_fake_pixal3d_root


def test_pixal3d_cli_download_command(capsys):
    result = pixal3d_main(["download-command", "weights/pixal3d"])

    assert result == 0
    assert capsys.readouterr().out.strip() == "uv run hf download TencentARC/Pixal3D --local-dir weights/pixal3d"


def test_pixal3d_cli_validate_reports_ready_json(tmp_path, capsys):
    write_fake_pixal3d_root(tmp_path)

    result = pixal3d_main(["validate", str(tmp_path), "--json"])

    assert result == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ready"] is True
    assert payload["pipeline"]["default_pipeline_type"] == "1536_cascade"
    assert len(payload["pipeline"]["models"]) == 7


def test_pixal3d_cli_validate_reports_missing(tmp_path, capsys):
    result = pixal3d_main(["validate", str(tmp_path)])

    assert result == 1
    output = capsys.readouterr().out
    assert "ready=False" in output
    assert "missing pipeline.json" in output


def test_pixal3d_cli_generate_writes_trace_for_skeleton_boundary(tmp_path, capsys):
    root = write_fake_pixal3d_root(tmp_path / "weights")
    image = tmp_path / "input.png"
    image.write_bytes(b"not decoded yet")
    trace = tmp_path / "trace.json"

    result = pixal3d_main(
        [
            "generate",
            str(image),
            "--root",
            str(root),
            "--manual-fov",
            "0.2",
            "--output-dir",
            str(tmp_path / "out"),
            "--trace-output",
            str(trace),
        ]
    )

    assert result == 2
    output = capsys.readouterr().out
    assert "blocker_stage=input-preprocessing" in output
    payload = json.loads(trace.read_text(encoding="utf-8"))
    assert payload["completed_stages"] == ["input-image", "asset-validation", "pipeline-config"]
    assert payload["blocker"]["stage"] == "input-preprocessing"
    assert payload["metadata"]["stage_plan"]["actual_hr_resolution"] == 1024


def test_pixal3d_cli_generate_forwards_save_decoded_flags(tmp_path, monkeypatch, capsys):
    import mlx_spatial.pixal3d as pixal3d_cli

    seen = []

    class FakePipeline:
        def __init__(self, root):
            self.root = root

        def generate(self, image, **kwargs):
            seen.append((kwargs["save_decoded"], kwargs["save_intermediates"]))
            from types import SimpleNamespace

            return SimpleNamespace(
                ready=True,
                artifacts=(),
                trace=SimpleNamespace(
                    root=self.root,
                    image_path=image,
                    completed_stages=("mesh-export",),
                    pipeline_type="1024_cascade",
                    manual_fov=0.2,
                    seed=42,
                    max_num_tokens=49152,
                    output_path=tmp_path / "out" / "model.glb",
                    blocker=None,
                    metadata={},
                ),
            )

    monkeypatch.setattr(pixal3d_cli, "Pixal3DInferencePipeline", FakePipeline)

    base = [
        "generate",
        str(tmp_path / "input.png"),
        "--output-dir",
        str(tmp_path / "out"),
        "--trace-output",
        str(tmp_path / "trace.json"),
    ]
    assert pixal3d_main(base) == 0
    assert pixal3d_main([*base, "--save-decoded"]) == 0
    assert pixal3d_main([*base, "--no-save-decoded"]) == 0
    assert pixal3d_main([*base, "--save-intermediates"]) == 0
    assert pixal3d_main([*base, "--save-decoded", "--no-save-intermediates"]) == 0
    capsys.readouterr()
    assert seen == [
        (None, False),
        (True, False),
        (False, False),
        (None, True),
        (True, False),
    ]


def test_pixal3d_generate_script_forwards_save_decoded_flags(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "pixal3d" / "generate.py"
    spec = importlib.util.spec_from_file_location("pixal3d_generate_script", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    captured = []
    monkeypatch.setattr(module, "pixal3d_main", lambda cli_args: captured.append(list(cli_args)) or 0)

    base = [str(tmp_path / "input.png"), "--output-dir", str(tmp_path / "out")]
    assert module.main(base) == 0
    assert module.main([*base, "--save-decoded"]) == 0
    assert module.main([*base, "--no-save-decoded"]) == 0
    assert module.main([*base, "--save-intermediates"]) == 0
    assert module.main([*base, "--no-save-intermediates"]) == 0
    assert "--save-decoded" not in captured[0] and "--no-save-decoded" not in captured[0]
    assert "--save-intermediates" not in captured[0] and "--no-save-intermediates" not in captured[0]
    assert "--save-decoded" in captured[1]
    assert "--no-save-decoded" in captured[2]
    assert "--save-intermediates" in captured[3]
    assert "--no-save-intermediates" in captured[4]
