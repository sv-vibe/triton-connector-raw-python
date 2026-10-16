"""Tests for YOLO model export to ONNX and TensorRT with Triton repository building."""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from triton_deploy_tools.export.exporter import (
    TENSORRT_NAME_SUFFIX,
    _export_onnx,
    _export_tensorrt,
    export_model,
)
from triton_deploy_tools.export.tensorrt_build import TensorRTBuildOptions
from triton_deploy_tools.models import (
    EXPORT_FORMAT_TO_FILENAME,
    ExportFormat,
    TritonDataType,
    TritonTensorSpec,
    YoloModelVariant,
)


@pytest.fixture(autouse=True)
def _mock_engine_inspection() -> object:
    def inspect(
        path: Path, *, max_batch_size: int, image_shape: tuple[int, int, int]
    ) -> tuple[bytes, list[TritonTensorSpec], list[TritonTensorSpec]]:
        batch = -1 if max_batch_size else 1
        return (
            path.read_bytes(),
            [TritonTensorSpec(name="images", data_type=TritonDataType.TYPE_FP32, dims=[batch, *image_shape])],
            [TritonTensorSpec(name="output0", data_type=TritonDataType.TYPE_FP32, dims=[batch, -1, -1])],
        )

    with (
        patch("triton_deploy_tools.export.exporter.inspect_tensorrt_model", side_effect=inspect),
        patch("triton_deploy_tools.export.exporter.tensorrt_major_version", return_value=10),
    ):
        yield


def _make_variant(
    name: str = "yolo11s",
    imgsz: int | tuple[int, int] = 640,
    *,
    end2end_export: bool = False,
) -> YoloModelVariant:
    return YoloModelVariant(
        name=name,
        ultralytics_model=f"{name}.pt",
        imgsz=imgsz,
        end2end_export=end2end_export,
    )


def _make_mock_yolo(export_dir: Path, suffix: str) -> MagicMock:
    mock_yolo_cls = MagicMock()
    mock_yolo_instance = MagicMock()
    mock_yolo_cls.return_value = mock_yolo_instance

    exported_file = export_dir / f"model{suffix}"
    exported_file.parent.mkdir(parents=True, exist_ok=True)
    exported_file.write_bytes(b"\x00" * 64)

    mock_yolo_instance.export.return_value = str(exported_file)
    return mock_yolo_cls


class TestExportOnnx:
    def test_passes_half_to_yolo_export(self, tmp_path: Path) -> None:
        variant = _make_variant()
        repo_root = tmp_path / "repo"
        repo_root.mkdir()
        export_dir = tmp_path / "exports"
        mock_yolo_cls = _make_mock_yolo(export_dir, ".onnx")

        with (
            patch("triton_deploy_tools.export.exporter.YOLO", mock_yolo_cls),
            patch("triton_deploy_tools.export.exporter.inspect_onnx_model") as mock_inspect,
        ):
            from triton_deploy_tools.models import TritonDataType, TritonTensorSpec  # noqa: PLC0415 - lazy command/SDK loading preserves optional integrations

            mock_inspect.return_value = (
                [TritonTensorSpec(name="images", data_type=TritonDataType.TYPE_FP16, dims=[-1, 3, 640, 640])],
                [TritonTensorSpec(name="output0", data_type=TritonDataType.TYPE_FP16, dims=[-1, 300, 6])],
            )
            _export_onnx(variant, repo_root, half=True)

        mock_instance = mock_yolo_cls.return_value
        export_call_kwargs: dict[str, Any] = mock_instance.export.call_args.kwargs
        assert export_call_kwargs["half"] is True

    def test_cleans_up_intermediate_onnx(self, tmp_path: Path) -> None:
        variant = _make_variant()
        repo_root = tmp_path / "repo"
        repo_root.mkdir()
        export_dir = tmp_path / "exports"
        mock_yolo_cls = _make_mock_yolo(export_dir, ".onnx")
        exported_file = export_dir / "model.onnx"

        with (
            patch("triton_deploy_tools.export.exporter.YOLO", mock_yolo_cls),
            patch("triton_deploy_tools.export.exporter.inspect_onnx_model") as mock_inspect,
        ):
            from triton_deploy_tools.models import TritonDataType, TritonTensorSpec  # noqa: PLC0415 - lazy command/SDK loading preserves optional integrations

            mock_inspect.return_value = (
                [TritonTensorSpec(name="images", data_type=TritonDataType.TYPE_FP32, dims=[-1, 3, 640, 640])],
                [TritonTensorSpec(name="output0", data_type=TritonDataType.TYPE_FP32, dims=[-1, 300, 6])],
            )
            _export_onnx(variant, repo_root)

        assert not exported_file.exists()


class TestExportTensorrt:
    def test_creates_model_directory_with_trt_suffix(self, tmp_path: Path) -> None:
        variant = _make_variant()
        repo_root = tmp_path / "repo"
        repo_root.mkdir()
        export_dir = tmp_path / "exports"
        mock_yolo_cls = _make_mock_yolo(export_dir, ".engine")

        with patch("triton_deploy_tools.export.exporter.YOLO", mock_yolo_cls):
            model_dir = _export_tensorrt(variant, repo_root)

        expected_name = f"yolo11s{TENSORRT_NAME_SUFFIX}"
        assert model_dir == repo_root / expected_name
        assert model_dir.is_dir()

    def test_model_file_is_plan(self, tmp_path: Path) -> None:
        variant = _make_variant()
        repo_root = tmp_path / "repo"
        repo_root.mkdir()
        export_dir = tmp_path / "exports"
        mock_yolo_cls = _make_mock_yolo(export_dir, ".engine")

        with patch("triton_deploy_tools.export.exporter.YOLO", mock_yolo_cls):
            model_dir = _export_tensorrt(variant, repo_root)

        plan_file = model_dir / "1" / EXPORT_FORMAT_TO_FILENAME[ExportFormat.TENSORRT]
        assert plan_file.exists()

    def test_export_calls_yolo_with_engine_format_and_half(self, tmp_path: Path) -> None:
        variant = _make_variant()
        repo_root = tmp_path / "repo"
        repo_root.mkdir()
        export_dir = tmp_path / "exports"
        mock_yolo_cls = _make_mock_yolo(export_dir, ".engine")

        with patch("triton_deploy_tools.export.exporter.YOLO", mock_yolo_cls):
            _export_tensorrt(variant, repo_root)

        mock_instance = mock_yolo_cls.return_value
        export_call_kwargs: dict[str, Any] = mock_instance.export.call_args.kwargs
        assert export_call_kwargs["format"] == "engine"
        assert export_call_kwargs["half"] is True
        assert export_call_kwargs["imgsz"] == [640, 640]

    def test_half_false_uses_fp32_types(self, tmp_path: Path) -> None:
        variant = _make_variant()
        repo_root = tmp_path / "repo"
        repo_root.mkdir()
        export_dir = tmp_path / "exports"
        mock_yolo_cls = _make_mock_yolo(export_dir, ".engine")

        with patch("triton_deploy_tools.export.exporter.YOLO", mock_yolo_cls):
            model_dir = _export_tensorrt(variant, repo_root, half=False)

        config_text = (model_dir / "config.pbtxt").read_text()
        assert "TYPE_FP32" in config_text
        assert "TYPE_FP16" not in config_text

        mock_instance = mock_yolo_cls.return_value
        export_call_kwargs: dict[str, Any] = mock_instance.export.call_args.kwargs
        assert export_call_kwargs["half"] is False

    def test_end2end_variant_has_correct_output_dims(self, tmp_path: Path) -> None:
        variant = _make_variant(end2end_export=True)
        repo_root = tmp_path / "repo"
        repo_root.mkdir()
        export_dir = tmp_path / "exports"
        mock_yolo_cls = _make_mock_yolo(export_dir, ".engine")

        with (
            patch("triton_deploy_tools.export.exporter.YOLO", mock_yolo_cls),
            patch(
                "triton_deploy_tools.export.exporter.inspect_tensorrt_model",
                return_value=(
                    b"engine",
                    [TritonTensorSpec(name="images", data_type=TritonDataType.TYPE_FP32, dims=[-1, 3, 640, 640])],
                    [TritonTensorSpec(name="output0", data_type=TritonDataType.TYPE_FP32, dims=[-1, 300, 6])],
                ),
            ),
        ):
            model_dir = _export_tensorrt(variant, repo_root)

        config_text = (model_dir / "config.pbtxt").read_text()
        assert "300, 6" in config_text
        assert "max_batch_size: 8" in config_text

    def test_non_end2end_variant_has_default_output_dims(self, tmp_path: Path) -> None:
        variant = _make_variant(end2end_export=False)
        repo_root = tmp_path / "repo"
        repo_root.mkdir()
        export_dir = tmp_path / "exports"
        mock_yolo_cls = _make_mock_yolo(export_dir, ".engine")

        with patch("triton_deploy_tools.export.exporter.YOLO", mock_yolo_cls):
            model_dir = _export_tensorrt(variant, repo_root)

        config_text = (model_dir / "config.pbtxt").read_text()
        assert "-1, -1" in config_text

    def test_cleans_up_intermediate_engine_file(self, tmp_path: Path) -> None:
        variant = _make_variant()
        repo_root = tmp_path / "repo"
        repo_root.mkdir()
        export_dir = tmp_path / "exports"
        mock_yolo_cls = _make_mock_yolo(export_dir, ".engine")
        engine_file = export_dir / "model.engine"

        with patch("triton_deploy_tools.export.exporter.YOLO", mock_yolo_cls):
            _export_tensorrt(variant, repo_root)

        assert not engine_file.exists()


class TestExportModel:
    def _run_export_model(
        self,
        tmp_path: Path,
        fmt: str,
    ) -> list[Path]:
        variant = _make_variant()
        repo_root = tmp_path / "repo"
        repo_root.mkdir()
        export_dir = tmp_path / "exports"

        mock_yolo_cls_onnx = _make_mock_yolo(export_dir / "onnx", ".onnx")
        mock_yolo_cls_trt = _make_mock_yolo(export_dir / "trt", ".engine")

        call_count = 0

        def yolo_side_effect(_model_path: str) -> Any:  # noqa: ANN401 - opaque optional vendor SDK boundary
            nonlocal call_count
            call_count += 1
            if call_count == 1 and fmt in ("onnx", "all"):
                return mock_yolo_cls_onnx.return_value
            return mock_yolo_cls_trt.return_value

        mock_yolo = MagicMock(side_effect=yolo_side_effect)

        with (
            patch("triton_deploy_tools.export.exporter.YOLO", mock_yolo),
            patch("triton_deploy_tools.export.exporter.inspect_onnx_model") as mock_inspect,
        ):
            from triton_deploy_tools.models import TritonDataType, TritonTensorSpec  # noqa: PLC0415 - lazy command/SDK loading preserves optional integrations

            mock_inspect.return_value = (
                [TritonTensorSpec(name="images", data_type=TritonDataType.TYPE_FP32, dims=[-1, 3, 640, 640])],
                [TritonTensorSpec(name="output0", data_type=TritonDataType.TYPE_FP32, dims=[-1, 300, 6])],
            )
            return export_model(variant, repo_root, fmt=fmt)  # type: ignore[arg-type]

    def test_fmt_onnx_returns_single_path(self, tmp_path: Path) -> None:
        results = self._run_export_model(tmp_path, "onnx")
        assert len(results) == 1
        assert results[0].name == "yolo11s"

    def test_fmt_tensorrt_returns_single_path(self, tmp_path: Path) -> None:
        results = self._run_export_model(tmp_path, "tensorrt")
        assert len(results) == 1
        assert results[0].name == f"yolo11s{TENSORRT_NAME_SUFFIX}"

    def test_fmt_all_returns_two_paths(self, tmp_path: Path) -> None:
        results = self._run_export_model(tmp_path, "all")
        assert len(results) == 2
        names = {r.name for r in results}
        assert "yolo11s" in names
        assert f"yolo11s{TENSORRT_NAME_SUFFIX}" in names


@pytest.mark.parametrize("format_name", ["onnx", "tensorrt"])
def test_export_preserves_artifact_already_at_final_destination(tmp_path: Path, format_name: str) -> None:
    model_name = "detector" if format_name == "onnx" else "detector_trt"
    version = tmp_path / "repo" / model_name / "1"
    version.mkdir(parents=True)
    weights = version / "model.pt"
    weights.write_bytes(b"checkpoint")
    artifact = version / ("model.onnx" if format_name == "onnx" else "model.plan")
    artifact.write_bytes(b"exported-model")
    variant = YoloModelVariant(name="detector", ultralytics_model=str(weights))
    with (
        patch("triton_deploy_tools.export.exporter.YOLO") as sdk_model,
        patch("triton_deploy_tools.export.exporter.inspect_onnx_model", return_value=([], [])),
    ):
        sdk_model.return_value.export.return_value = str(artifact)
        exporter = _export_onnx if format_name == "onnx" else _export_tensorrt
        exporter(variant, tmp_path / "repo")
    assert artifact.read_bytes() == b"exported-model"
    assert weights.read_bytes() == b"checkpoint"


def test_unbatched_standard_tensorrt_preserves_physical_output_batch_axis(tmp_path: Path) -> None:
    variant = _make_variant()
    mock_yolo = _make_mock_yolo(tmp_path / "export", ".engine")
    with patch("triton_deploy_tools.export.exporter.YOLO", mock_yolo):
        model_dir = _export_tensorrt(variant, tmp_path / "repo", enable_dynamic_batching=False)
    assert "dims: [ 1, -1, -1 ]" in (model_dir / "config.pbtxt").read_text()


def test_tensorrt11_exports_fp32_onnx_before_native_build(tmp_path: Path) -> None:
    variant = _make_variant()
    source = tmp_path / "source.onnx"
    source.write_bytes(b"fp32")
    with (
        patch("triton_deploy_tools.export.exporter.tensorrt_major_version", return_value=11),
        patch("triton_deploy_tools.export.exporter.YOLO") as yolo,
        patch("triton_deploy_tools.export.exporter.build_tensorrt_from_onnx") as build,
    ):
        yolo.return_value.export.return_value = str(source)
        build.return_value.input_spec = TritonTensorSpec(
            name="images", data_type=TritonDataType.TYPE_FP32, dims=[-1, 3, 640, 640]
        )
        build.return_value.output_spec = TritonTensorSpec(
            name="output0", data_type=TritonDataType.TYPE_FP32, dims=[-1, 84, 8400]
        )

        def write_plan(_source: Path, model_dir: Path, **_kwargs: object) -> object:
            (model_dir / "1").mkdir(parents=True)
            (model_dir / "1/model.plan").write_bytes(b"native")
            return build.return_value

        build.side_effect = write_plan
        model_dir = _export_tensorrt(variant, tmp_path / "repo", half=True)
    assert yolo.return_value.export.call_args.kwargs["format"] == "onnx"
    assert yolo.return_value.export.call_args.kwargs["half"] is False
    assert build.call_args.kwargs["half"] is True
    assert (model_dir / "1/model.plan").read_bytes() == b"native"
    assert "TYPE_FP32" in (model_dir / "config.pbtxt").read_text()


@pytest.mark.parametrize(("fmt", "half"), [("onnx", True), ("tensorrt", False)])
def test_tensorrt_options_cannot_be_silently_ignored(tmp_path: Path, fmt: str, *, half: bool) -> None:
    with (
        patch("triton_deploy_tools.export.exporter._export_onnx"),
        patch("triton_deploy_tools.export.exporter._export_tensorrt"),
        pytest.raises(ValueError, match="TensorRT mixed precision options"),
    ):
        export_model(
            _make_variant(), tmp_path, fmt=fmt, half=half, tensorrt_options=TensorRTBuildOptions(fp32_nodes=("head.*",))
        )
