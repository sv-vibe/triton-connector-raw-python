"""Bridge ClassificationPostprocessor into the pipeline as a callable processor."""

from triton_deploy_tools._algorithms.classification.postprocessing import (
    ClassificationPostprocessor,
    DetailedClassificationPostprocessor,
)
from triton_deploy_tools.models.bridge import ClassificationResult, InferenceOutput


class ClassificationPostProcessorBridge:
    """Bridges ClassificationPostprocessor output into a pipeline ClassificationResult.

    Takes raw InferenceOutput from Triton, runs classification postprocessing
    (softmax + top-K), and produces a ClassificationResult with typed predictions.

    Config-friendly: accepts simple params and constructs ClassificationPostprocessor
    internally. For programmatic use, pass a pre-built ``postprocessor``.
    """

    def __init__(
        self,
        *,
        postprocessor: ClassificationPostprocessor | None = None,
        top_k: int = 5,
        apply_softmax: bool = True,
        class_names: dict[int, str] | None = None,
    ) -> None:
        """Initialize bridge with classification postprocessor and top-K config."""
        self._postprocessor = postprocessor or ClassificationPostprocessor(top_k=top_k, apply_softmax=apply_softmax)
        self._class_names = class_names

    def __call__(self, output: InferenceOutput) -> ClassificationResult:
        """Run classification postprocessing and return a ClassificationResult."""
        predictions = self._postprocessor.postprocess(
            outputs=output.outputs,
            class_names=self._class_names,
        )
        return ClassificationResult(
            predictions=tuple(predictions),
            model_name=output.model_name,
            inference_time_ms=output.inference_time_ms,
        )


class DetailedClassificationPostProcessorBridge:
    """Bridges DetailedClassificationPostprocessor with full probability vectors.

    Returns ClassificationResult where each prediction carries
    ``all_probabilities`` — the complete probability distribution over all classes.
    """

    def __init__(
        self,
        *,
        postprocessor: DetailedClassificationPostprocessor | None = None,
        top_k: int = 5,
        apply_softmax: bool = True,
        class_names: dict[int, str] | None = None,
    ) -> None:
        """Initialize bridge with detailed postprocessor and top-K config."""
        self._postprocessor = postprocessor or DetailedClassificationPostprocessor(
            top_k=top_k,
            apply_softmax=apply_softmax,
        )
        self._class_names = class_names

    def __call__(self, output: InferenceOutput) -> ClassificationResult:
        """Run detailed classification postprocessing with all probabilities."""
        predictions = self._postprocessor.postprocess(
            outputs=output.outputs,
            class_names=self._class_names,
        )
        return ClassificationResult(
            predictions=tuple(predictions),
            model_name=output.model_name,
            inference_time_ms=output.inference_time_ms,
        )
