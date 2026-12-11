# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernels of captured CUDA graphs are named after their nn.Module."""

import pickle
from contextlib import nullcontext

import pytest
import torch

from vllm.compilation.cuda_graph_annotations import (
    _per_rank_path,
    annotate_layer,
    capture_kwargs,
    save_cuda_graph_annotations,
)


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


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.up = torch.nn.Linear(64, 64, device="cuda")
        self.down = torch.nn.Linear(64, 64, device="cuda")

    def forward(self, x):
        return self.down(torch.relu(self.up(x))) + x


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([Block(), Block()])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


@requires_graph_annotations
def test_capture_names_kernels_by_module(monkeypatch, tmp_path):
    from torch.cuda._graph_annotations import register_fqn_annotation_hooks

    path = tmp_path / "annotations.pkl"
    monkeypatch.setenv("VLLM_CUDA_GRAPH_ANNOTATIONS_PATH", str(path))
    assert capture_kwargs() == {"enable_annotations": True}

    model, x = Model(), torch.randn(8, 64, device="cuda")
    model(x)  # warm up outside the capture
    graph = torch.cuda.CUDAGraph()
    handles = register_fqn_annotation_hooks(model)
    with torch.cuda.graph(graph, **capture_kwargs()):
        model(x)
    for handle in handles:
        handle.remove()

    save_cuda_graph_annotations(str(path))
    with open(path, "rb") as f:
        recorded = pickle.load(f)
    names = {a["module_name"] for value in recorded.values() for a in value}
    assert {
        f"L.layers.{i}.{proj}" for i in range(2) for proj in ("up", "down")
    } <= names


def test_disabled_by_default(monkeypatch):
    monkeypatch.delenv("VLLM_CUDA_GRAPH_ANNOTATIONS_PATH", raising=False)
    assert capture_kwargs() == {}
    assert isinstance(annotate_layer("model.layers.0.self_attn.attn"), nullcontext)


@pytest.mark.parametrize("workaround, expect_scope", [("1", True), ("0", False)])
def test_annotate_layer_workaround_flag(monkeypatch, workaround, expect_scope):
    monkeypatch.setenv("VLLM_CUDA_GRAPH_ANNOTATIONS_PATH", "/tmp/annotations.pkl")
    monkeypatch.setenv("VLLM_CUDA_GRAPH_ANNOTATIONS_ATTN_WORKAROUND", workaround)
    if expect_scope and not _has_graph_annotations():
        pytest.skip("needs a PyTorch with CUDA graph kernel annotations")
    scope = annotate_layer("model.layers.0.self_attn.attn")
    assert isinstance(scope, nullcontext) is not expect_scope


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
