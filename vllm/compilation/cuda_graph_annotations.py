# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Record which nn.Module launched each kernel node of captured CUDA graphs.

Enabled by setting VLLM_CUDA_GRAPH_ANNOTATIONS_PATH. The annotations map a
kernel's graph node id, as reported by CUPTI-based profilers, to the module
FQN, so a profile of a graph replay can be joined to the model's layers. They
are saved as a pickle, the format `torch.profiler` reads back
(`export_chrome_trace(..., cuda_graph_annotations=...)`).
"""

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

    TEMPORARY WORKAROUND, to be removed once PyTorch names these kernels itself.
    Inductor names the kernels it generates, but the splitting ops (attention,
    KV-cache update) are cut out of the graph before Inductor sees it and run
    from an uncompiled FX graph, which PyTorch does not annotate yet. Gated by
    VLLM_CUDA_GRAPH_ANNOTATIONS_ATTN_WORKAROUND (on by default).
    """
    if not (
        cuda_graph_annotations_path()
        and envs.VLLM_CUDA_GRAPH_ANNOTATIONS_ATTN_WORKAROUND
    ):
        return nullcontext()
    from torch.cuda import graph_annotations

    return graph_annotations.mark_kernels({"module_name": f"L.{layer_name}"})


def _per_rank_path(path: str) -> str:
    """Give each rank its own file when there are several (`x.pkl` -> `x.rank1.pkl`).

    Graph node ids are only unique within a process, so ranks must not share a file.
    """
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return path
    if dist.get_world_size() == 1:
        return path
    root, ext = os.path.splitext(path)
    return f"{root}.rank{dist.get_rank()}{ext}"


def save_cuda_graph_annotations(path: str) -> None:
    """Save the annotations of every captured CUDA graph to `path` (a pickle).

    Call once, after all graphs are captured. With more than one rank, each rank
    writes its own file (see _per_rank_path).
    """
    from torch.cuda import graph_annotations
    from torch.cuda._graph_annotations import save_kernel_annotations

    path = _per_rank_path(path)
    num_annotations = len(graph_annotations.get_kernel_annotations())
    if not num_annotations:
        logger.warning(
            "VLLM_CUDA_GRAPH_ANNOTATIONS_PATH is set but no kernel annotations "
            "were recorded. This needs a PyTorch with CUDA graph kernel "
            "annotations, cuda-bindings and a CUDA driver >= 13.1."
        )
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    save_kernel_annotations(path)
    logger.info("Saved %d kernel annotations to %s", num_annotations, path)
