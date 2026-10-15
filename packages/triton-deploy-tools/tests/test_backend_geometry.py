"""Numerical regressions for the standalone server postprocessing scripts."""

import json
import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from triton_deploy_tools._algorithms.detection.postprocessing import YoloPostprocessor
from triton_deploy_tools.export import nms, rescale


def test_standard_yolo_layout_matches_local_postprocessing() -> None:
    predictions = np.zeros((1, 84, 8400), dtype=np.float32)
    predictions[0, :4, 0] = [320, 320, 100, 50]
    predictions[0, 7, 0] = 0.9
    with patch.dict("sys.modules", {"triton_python_backend_utils": MagicMock()}):
        backend = runpy.run_path(str(Path(nms.__file__).parent / "scripts" / "nms_postprocess.py"))
    output = backend["_apply_nms"](predictions, 0.25, 0.45, 300)
    reference = YoloPostprocessor().postprocess({"output0": predictions}, 1.0, (0, 0))
    assert output.shape == (1, 6)
    np.testing.assert_allclose(output[0], [270, 295, 370, 345, 0.9, 3])
    assert reference[0].class_id == int(output[0, 5])
    assert reference[0].x1 == float(output[0, 0])


def test_rescale_outputs_original_pixels_without_batch_axis() -> None:
    utility = MagicMock()
    utility.Tensor.side_effect = lambda _name, value: value
    utility.InferenceResponse.side_effect = lambda output_tensors: output_tensors
    tensors = {
        "DETECTIONS": np.array([[[20, 30, 100, 110, 0.9, 2]]], dtype=np.float32),
        "SCALE": np.array([0.5], dtype=np.float32),
        "PAD_LEFT": np.array([10], dtype=np.float32),
        "PAD_TOP": np.array([20], dtype=np.float32),
    }
    utility.get_input_tensor_by_name.side_effect = lambda request, name: SimpleNamespace(as_numpy=lambda: request[name])
    with patch.dict("sys.modules", {"triton_python_backend_utils": utility}):
        backend = runpy.run_path(str(Path(rescale.__file__).parent / "scripts" / "rescale_postprocess.py"))
    model = backend["TritonPythonModel"]()
    config = {"parameters": {"squeeze_batch": {"string_value": "true"}}}
    model.initialize({"model_config": json.dumps(config)})
    output = model.execute([tensors])[0][0]
    assert output.shape == (1, 6)
    np.testing.assert_allclose(output[0], [20, 20, 180, 180, 0.9, 2])


def test_zero_area_boxes_follow_strict_greater_than_suppression() -> None:
    from triton_deploy_tools._algorithms.nms import nms as suppress  # noqa: PLC0415 - numeric boundary regression.

    boxes = np.array([[0, 0, 0, 0], [1, 1, 1, 1]], dtype=np.float32)
    scores = np.array([0.9, 0.8], dtype=np.float32)
    assert suppress(boxes, scores, 0.5) == [0, 1]
