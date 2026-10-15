"""Read the single-input/output tensor contract emitted by our repository writer."""

import re
from pathlib import Path

from pydantic import BaseModel

from triton_deploy_tools.models import TritonDataType, TritonTensorSpec


class ModelIO(BaseModel):
    """Physical per-image tensor shapes, including any implicit Triton batch axis."""

    input_tensor: TritonTensorSpec
    output_tensor: TritonTensorSpec


def _tensor(text: str, direction: str, *, batched: bool) -> TritonTensorSpec:
    blocks = re.findall(rf"\b{direction}\s*\[\s*\{{([^{{}}]*)\}}\s*\]", text, re.DOTALL)
    if len(blocks) != 1:
        raise ValueError(f"Expected one generated {direction} tensor")
    block = blocks[0]
    name = re.search(r'\bname:\s*"([^"\\]+)"', block)
    dtype = re.search(r"\bdata_type:\s*(TYPE_\w+)", block)
    dimensions = re.search(r"\bdims:\s*\[([\d,\s-]+)\]", block)
    if name is None or dtype is None or dimensions is None:
        raise ValueError(f"Invalid generated {direction} tensor contract")
    dims = [int(value.strip()) for value in dimensions[1].split(",")]
    return TritonTensorSpec(
        name=name[1],
        data_type=TritonDataType(dtype[1]),
        dims=[1, *dims] if batched else dims,
    )


def read_model_io(config_path: Path, target_size: tuple[int, int], *, end2end: bool = False) -> ModelIO:
    """Read generated config IO; retain explicit generic placeholders before export.

    This intentionally reads our single-tensor writer's format, not arbitrary
    protobuf syntax. Ambiguous or unsupported configurations fail explicitly.
    """
    if not config_path.exists():
        return ModelIO(
            input_tensor=TritonTensorSpec(name="images", data_type=TritonDataType.TYPE_FP32, dims=[1, 3, *target_size]),
            output_tensor=TritonTensorSpec(
                name="output0", data_type=TritonDataType.TYPE_FP32, dims=[1, -1, 6] if end2end else [1, -1, -1]
            ),
        )
    text = config_path.read_text()
    batch = re.search(r"\bmax_batch_size:\s*(\d+)", text)
    batched = batch is not None and int(batch[1]) > 0
    return ModelIO(
        input_tensor=_tensor(text, "input", batched=batched), output_tensor=_tensor(text, "output", batched=batched)
    )
