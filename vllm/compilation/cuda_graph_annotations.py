# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Record which nn.Module launched each kernel node of captured CUDA graphs.

Enabled by `ProfilerConfig.cuda_graph_annotations_path`. The annotations map a
kernel's graph node id, as reported by CUPTI-based profilers, to the module
FQN, so a profile of a graph replay can be joined to the model's layers.
"""

import os
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import TYPE_CHECKING, Any

import torch

from vllm.config.compilation import CompilationMode
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


def capture_kwargs(vllm_config: "VllmConfig") -> dict[str, Any]:
    """Extra `torch.cuda.graph` arguments that enable annotation recording."""
    if vllm_config.profiler_config.cuda_graph_annotations_path:
        return {"enable_annotations": True}
    return {}


@contextmanager
def annotate_eager_modules(
    model: torch.nn.Module, vllm_config: "VllmConfig"
) -> Iterator[None]:
    """Name the kernels of an uncompiled model (compilation mode NONE) by module.

    Compiled code is named by Inductor (`triton.cudagraph_kernel_annotations`),
    so it needs no hooks.
    """
    if not (
        vllm_config.profiler_config.cuda_graph_annotations_path
        and vllm_config.compilation_config.mode == CompilationMode.NONE
    ):
        yield
        return
    from torch.cuda._graph_annotations import register_fqn_annotation_hooks

    handles = register_fqn_annotation_hooks(model)
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def annotate_layer(layer: torch.nn.Module) -> AbstractContextManager[None]:
    """Name the kernels an attention layer launches outside compiled code.

    TEMPORARY WORKAROUND, to be removed once PyTorch names these kernels itself.
    Inductor names the kernels it generates, but the splitting ops (attention,
    KV-cache update) are cut out of the graph before Inductor sees it and run
    from an uncompiled FX graph, which PyTorch does not annotate yet. Controlled
    by VLLM_CUDA_GRAPH_ANNOTATIONS_ATTN_WORKAROUND (on by default; see `Attention`).
    """
    if not getattr(layer, "annotate_cuda_graph_kernels", False):
        return nullcontext()
    from torch.cuda import graph_annotations

    return graph_annotations.mark_kernels({"module_name": f"L.{layer.layer_name}"})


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
            "cuda_graph_annotations_path is set but no kernel annotations were "
            "recorded. This needs a PyTorch with CUDA graph kernel annotations, "
            "cuda-bindings and a CUDA driver >= 13.1."
        )
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    save_kernel_annotations(path)
    logger.info("Saved %d kernel annotations to %s", num_annotations, path)
