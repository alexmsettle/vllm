# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Record which nn.Module produced each kernel node of captured CUDA graphs."""

import json
import os
from contextlib import AbstractContextManager, nullcontext

from vllm.logger import init_logger

logger = init_logger(__name__)


def cuda_graph_annotations_path() -> str:
    """Output path for the per-kernel module-FQN annotations, or "" if disabled.

    Set VLLM_CUDA_GRAPH_ANNOTATIONS_PATH to record which nn.Module produced
    each kernel node of the captured CUDA graphs. Needs a PyTorch with
    torch.cuda.graph(enable_annotations=...) and, to get names for compiled
    kernels, triton.cudagraph_kernel_annotations (set in wrapper.py).
    """
    return os.environ.get("VLLM_CUDA_GRAPH_ANNOTATIONS_PATH", "")


def dump_cuda_graph_annotations(path: str) -> None:
    """Write every kernel annotation recorded so far to `path` as JSON.

    The registry accumulates across captures, so the file grows as each
    piecewise graph is captured and the last write is complete.
    """
    from torch.cuda import graph_annotations

    annotations = {
        str(tools_id): value
        for tools_id, value in graph_annotations.get_kernel_annotations().items()
    }
    names = {
        a["module_name"]
        for value in annotations.values()
        for a in value
        if isinstance(a, dict) and a.get("module_name")
    }
    if not annotations:
        logger.warning(
            "VLLM_CUDA_GRAPH_ANNOTATIONS_PATH is set but no kernel annotations "
            "were recorded; this needs a PyTorch with CUDA graph kernel "
            "annotations, cuda-bindings and CUDA driver/compat >= 13.1."
        )
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(annotations, f)
    logger.info(
        "Wrote %d kernel annotations (%d distinct modules) to %s",
        len(annotations),
        len(names),
        path,
    )


def annotate_layer(layer_name: str) -> AbstractContextManager[None]:
    """Scope that names kernels launched eagerly by a layer's custom op.

    Layers behind splitting ops (attention, KV-cache update) run outside the
    Inductor-compiled code, so nothing else names their kernels.
    """
    if not cuda_graph_annotations_path():
        return nullcontext()
    from torch.cuda import graph_annotations

    return graph_annotations.mark_kernels({"module_name": f"L.{layer_name}"})
