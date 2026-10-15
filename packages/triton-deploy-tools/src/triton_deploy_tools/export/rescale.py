"""Rescale postprocessing model generation for Triton Python backend."""

import shutil
from pathlib import Path

from loguru import logger

from triton_deploy_tools.models import (
    TritonDataType,
    TritonInstanceKind,
    TritonModelConfig,
    TritonTensorSpec,
)

RESCALE_MODEL_NAME = "rescale_postprocess"
_RESCALE_SCRIPT_PATH = Path(__file__).parent / "scripts" / "rescale_postprocess.py"


def build_rescale_model_config(
    *,
    model_name: str = RESCALE_MODEL_NAME,
    input_data_type: TritonDataType = TritonDataType.TYPE_FP32,
    instance_count: int = 1,
) -> TritonModelConfig:
    """Build a TritonModelConfig for the rescale postprocessing model.

    The rescale model transforms detection coordinates from letterbox space
    back to original image coordinates using: (coord - pad) / scale.

    Returns:
        TritonModelConfig with Python backend settings for rescale.

    """
    return TritonModelConfig(
        name=model_name,
        backend="python",
        max_batch_size=0,
        inputs=[
            TritonTensorSpec(
                name="DETECTIONS",
                data_type=input_data_type,
                dims=[1, -1, 6],
            ),
            TritonTensorSpec(
                name="SCALE",
                data_type=TritonDataType.TYPE_FP32,
                dims=[1],
            ),
            TritonTensorSpec(
                name="PAD_LEFT",
                data_type=TritonDataType.TYPE_FP32,
                dims=[1],
            ),
            TritonTensorSpec(
                name="PAD_TOP",
                data_type=TritonDataType.TYPE_FP32,
                dims=[1],
            ),
        ],
        outputs=[
            TritonTensorSpec(
                name="RESCALED_DETECTIONS",
                data_type=TritonDataType.TYPE_FP32,
                dims=[1, -1, 6],
            ),
        ],
        instance_kind=TritonInstanceKind.KIND_CPU,
        instance_count=instance_count,
    )


def build_rescale_model_directory(
    repository_root: Path,
    *,
    model_name: str = RESCALE_MODEL_NAME,
    input_data_type: TritonDataType = TritonDataType.TYPE_FP32,
    instance_count: int = 1,
) -> Path:
    """Create the Triton model repository directory for rescale postprocessing.

    Creates the directory structure:
        rescale_postprocess/1/model.py
        rescale_postprocess/config.pbtxt

    Args:
        repository_root: Root of the Triton model repository.
        model_name: Auxiliary model name; separate mixed-precision exports use unique names.
        input_data_type: Detection tensor dtype before FP32 rescaling.
        instance_count: Number of rescale backend instances.

    Returns:
        Path to the created rescale model directory.

    """
    model_dir = repository_root / model_name
    version_dir = model_dir / "1"
    version_dir.mkdir(parents=True, exist_ok=True)

    model_path = version_dir / "model.py"
    shutil.copy2(_RESCALE_SCRIPT_PATH, model_path)
    logger.info("Copied rescale model script to {}", model_path)

    model_config = build_rescale_model_config(
        model_name=model_name, input_data_type=input_data_type, instance_count=instance_count
    )
    config_path = model_dir / "config.pbtxt"
    config_path.write_text(model_config.to_pbtxt())
    logger.info("Wrote rescale config to {}", config_path)

    return model_dir
