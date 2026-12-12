# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernels of captured CUDA graphs are named after their nn.Module."""

import pickle
import re
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from vllm.compilation.cuda_graph_annotations import (
    _per_rank_path,
    annotate_layer,
    capture_kwargs,
    save_cuda_graph_annotations,
)
from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode, VllmConfig
from vllm.config.profiler import ProfilerConfig

MODEL = "facebook/opt-125m"
NUM_LAYERS = 12
INDUCTOR_FLAG = "triton.cudagraph_kernel_annotations"


def _has_fqn_annotations() -> bool:
    """A PyTorch that names kernels after their modules (2.15 only has mark_kernels)."""
    try:
        from torch.cuda import _graph_annotations
    except ImportError:
        return False
    return hasattr(_graph_annotations, "save_kernel_annotations")


def _has_graph_annotations() -> bool:
    if not _has_fqn_annotations() or not torch.cuda.is_available():
        return False
    from torch.cuda import graph_annotations

    return graph_annotations.is_available()


requires_graph_annotations = pytest.mark.skipif(
    not _has_graph_annotations(),
    reason="needs a GPU and a PyTorch with CUDA graph module-FQN annotations",
)


def _record(monkeypatch, tmp_path, compilation_config, workaround=True) -> set[str]:
    """Start an engine with annotations on; return the module names it recorded."""
    from tests.utils import wait_for_gpu_memory_to_clear
    from vllm import LLM

    path = tmp_path / "annotations.pkl"
    monkeypatch.setenv(
        "VLLM_CUDA_GRAPH_ANNOTATIONS_ATTN_WORKAROUND", "1" if workaround else "0"
    )
    # The availability check above initializes the CUDA driver in this process,
    # so a forked engine process could not.
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    llm = LLM(
        model=MODEL,
        gpu_memory_utilization=0.3,
        max_model_len=256,
        max_num_seqs=4,
        compilation_config=compilation_config,
        profiler_config={"cuda_graph_annotations_path": str(path)},
    )
    del llm
    wait_for_gpu_memory_to_clear(devices=[0], threshold_ratio=0.1)
    with open(path, "rb") as f:
        recorded = pickle.load(f)
    return {a["module_name"] for value in recorded.values() for a in value}


def _attention_names(names: set[str]) -> set[str]:
    return {n for n in names if re.fullmatch(r"L\..*layers\.\d+\.self_attn\.attn", n)}


@requires_graph_annotations
def test_eager_mode(monkeypatch, tmp_path):
    """Without torch.compile, forward hooks name every module's kernels."""
    names = _record(
        monkeypatch,
        tmp_path,
        CompilationConfig(
            mode=CompilationMode.NONE,
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            max_cudagraph_capture_size=4,
        ),
    )
    for i in range(NUM_LAYERS):
        assert any(f"layers.{i}." in n for n in names), f"layer {i} unnamed"
    assert len(_attention_names(names)) == NUM_LAYERS


@requires_graph_annotations
@pytest.mark.parametrize(
    "use_inductor_graph_partition, workaround",
    [(False, True), (False, False), (True, True)],
    ids=["piecewise", "piecewise-no-workaround", "graph-partition"],
)
def test_compiled_modes(
    monkeypatch, tmp_path, use_inductor_graph_partition, workaround
):
    """Inductor names the kernels it generates; attention needs the workaround
    unless Inductor sees it too (graph partition)."""
    names = _record(
        monkeypatch,
        tmp_path,
        CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            use_inductor_graph_partition=use_inductor_graph_partition,
            max_cudagraph_capture_size=4,
        ),
        workaround=workaround,
    )
    for i in range(NUM_LAYERS):
        assert any(f"layers.{i}." in n for n in names), f"layer {i} unnamed"
    expected = NUM_LAYERS if workaround else 0
    assert len(_attention_names(names)) == expected


def test_disabled_by_default():
    config = VllmConfig()
    assert capture_kwargs(config) == {}
    assert INDUCTOR_FLAG not in config.compilation_config.inductor_compile_config
    assert isinstance(annotate_layer(torch.nn.Module()), nullcontext)


def test_config_enables_annotations(tmp_path):
    config = VllmConfig(
        profiler_config=ProfilerConfig(
            cuda_graph_annotations_path=str(tmp_path / "a.pkl")
        )
    )
    assert capture_kwargs(config) == {"enable_annotations": True}
    assert config.compilation_config.inductor_compile_config[INDUCTOR_FLAG] is True


@pytest.mark.parametrize("enabled", [True, False])
def test_annotate_layer_workaround(enabled):
    if enabled and not _has_graph_annotations():
        pytest.skip("needs a PyTorch with CUDA graph kernel annotations")
    layer = SimpleNamespace(
        layer_name="model.layers.0.self_attn.attn",
        annotate_cuda_graph_kernels=enabled,
    )
    assert isinstance(annotate_layer(layer), nullcontext) is not enabled


@pytest.mark.parametrize(
    "world_size, rank, expected",
    [(None, None, "/out/a.pkl"), (1, 0, "/out/a.pkl"), (4, 2, "/out/a.rank2.pkl")],
)
def test_per_rank_path(monkeypatch, world_size, rank, expected):
    import torch.distributed as dist

    monkeypatch.setattr(dist, "is_initialized", lambda: world_size is not None)
    monkeypatch.setattr(dist, "get_world_size", lambda: world_size)
    monkeypatch.setattr(dist, "get_rank", lambda: rank)
    assert _per_rank_path("/out/a.pkl") == expected


@pytest.mark.skipif(
    not _has_fqn_annotations(),
    reason="needs a PyTorch with CUDA graph module-FQN annotations",
)
def test_save_skips_when_nothing_recorded(monkeypatch, tmp_path):
    from torch.cuda import graph_annotations

    monkeypatch.setattr(graph_annotations, "get_kernel_annotations", lambda: {})
    path = tmp_path / "annotations.pkl"
    save_cuda_graph_annotations(str(path))
    assert not path.exists()
