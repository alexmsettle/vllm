# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Record which nn.Module launched each kernel node of captured CUDA graphs.

Enabled by setting VLLM_CUDA_GRAPH_ANNOTATIONS_PATH. The annotations map a
kernel's graph node id, as reported by CUPTI-based profilers, to the module
FQN, so a profile of a graph replay can be joined to the model's layers.
"""

import json
import os
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)


def cuda_graph_annotations_path() -> str:
    """Output path for the annotations, or "" if recording is disabled."""
    return envs.VLLM_CUDA_GRAPH_ANNOTATIONS_PATH


def capture_kwargs() -> dict[str, Any]:
    """Extra `torch.cuda.graph` arguments that enable annotation recording."""
    return {"enable_annotations": True} if cuda_graph_annotations_path() else {}


def annotate_layer(layer_name: str) -> AbstractContextManager[None]:
    """Name the kernels a layer launches outside compiled code.

    Inductor names the kernels it generates; layers behind splitting ops
    (attention, KV-cache update) run eagerly and need a scope of their own.
    """
    if not cuda_graph_annotations_path():
        return nullcontext()
    from torch.cuda import graph_annotations

    # TEST ONLY: a separate key, so Inductor's own "module_name" for the same
    # kernels (if any) is not overwritten by this inner scope.
    return graph_annotations.mark_kernels({"vllm_layer": f"L.{layer_name}"})


def _per_rank_path(path: str) -> str:
    """Give each rank its own file when there are several (`x.json` -> `x.rank1.json`).

    Graph node ids are only unique within a process, so ranks must not share a file.
    """
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return path
    if dist.get_world_size() == 1:
        return path
    root, ext = os.path.splitext(path)
    return f"{root}.rank{dist.get_rank()}{ext}"


def dump_cuda_graph_annotations(path: str) -> None:
    """Write every annotation recorded so far to `path` as JSON.

    The registry accumulates across captures, so the last write is complete.
    With more than one rank, each rank writes its own file (see _per_rank_path).
    """
    from torch.cuda import graph_annotations

    path = _per_rank_path(path)

    annotations = {
        str(tools_id): value
        for tools_id, value in graph_annotations.get_kernel_annotations().items()
    }
    if not annotations:
        logger.warning(
            "VLLM_CUDA_GRAPH_ANNOTATIONS_PATH is set but no kernel annotations "
            "were recorded. This needs a PyTorch with CUDA graph kernel "
            "annotations, cuda-bindings and a CUDA driver >= 13.1."
        )
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(annotations, f)
    logger.info("Wrote %d kernel annotations to %s", len(annotations), path)
