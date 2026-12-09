# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernels of an eagerly captured CUDA graph are named after their nn.Module."""

import json

import pytest
import torch

from vllm.compilation.cuda_graph_annotations import (
    capture_kwargs,
    dump_cuda_graph_annotations,
)

graph_annotations = pytest.importorskip("torch.cuda.graph_annotations")
graph_annotations_impl = pytest.importorskip("torch.cuda._graph_annotations")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not graph_annotations.is_available(),
    reason="needs a GPU and a PyTorch with CUDA graph kernel annotations",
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


def test_capture_names_kernels_by_module(monkeypatch, tmp_path):
    path = tmp_path / "annotations.json"
    monkeypatch.setenv("VLLM_CUDA_GRAPH_ANNOTATIONS_PATH", str(path))
    assert capture_kwargs() == {"enable_annotations": True}

    model, x = Model(), torch.randn(8, 64, device="cuda")
    model(x)  # warm up outside the capture
    graph_annotations.clear_kernel_annotations()
    graph = torch.cuda.CUDAGraph()
    handles = graph_annotations_impl.register_fqn_annotation_hooks(model)
    with torch.cuda.graph(graph, **capture_kwargs()):
        model(x)
    for handle in handles:
        handle.remove()

    dump_cuda_graph_annotations(str(path))
    recorded = json.loads(path.read_text()).values()
    names = {a["module_name"] for value in recorded for a in value}
    assert {
        f"L.layers.{i}.{proj}" for i in range(2) for proj in ("up", "down")
    } <= names


def test_disabled_by_default(monkeypatch):
    monkeypatch.delenv("VLLM_CUDA_GRAPH_ANNOTATIONS_PATH", raising=False)
    assert capture_kwargs() == {}
