# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import argparse

import pytest
import torch
from tensordict import (
    lazy_stack,
    LazyStackedTensorDict,
    tensorclass,
    TensorDict,
    TypedTensorDict,
)
from torch.utils._pytree import tree_map


@tensorclass
class MyTensorClass:
    a: torch.Tensor
    b: torch.Tensor
    c: torch.Tensor
    d: torch.Tensor
    e: torch.Tensor
    f: torch.Tensor


# Functions
def add_one(td):
    return td + 1


def add_one_pytree(td):
    return tree_map(lambda x: x + 1, td)


def add_self(td):
    return td + td


def add_self_pytree(td):
    return tree_map(lambda x: x + x, td)


def copy(td):
    return td.copy()


def copy_pytree(td):
    return tree_map(lambda x: x, td)


def assign_and_add(td, k):
    for i in range(k, k + 100):
        td[str(i)] = i
    return td + 1


def assign_and_add_pytree(td, k, device):
    for i in range(k, k + 100):
        td[str(i)] = torch.tensor(i, device=device)
    return tree_map(lambda x: x + 1, td)


def assign_and_add_stack(td, k):
    for i in range(k, k + 100):
        td[str(i)] = torch.full((2,), i, device=td.device)
    return td + 1


def index(td, idx):
    return td[idx]


def index_pytree(td, idx):
    return tree_map(lambda x: x[idx], td)


def get_nested_td():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    d = {}
    _d = d
    for i in range(10):
        _d["a"] = torch.ones((), device=device)
        _d[str(i)] = {}
        _d = _d[str(i)]
    _d["a"] = torch.ones((), device=device)
    return TensorDict(d, device=device)


def get_flat_td():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return TensorDict(
        {str(i): torch.full((), i, device=device) for i in range(50)}, device=device
    )


def get_flat_tc():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return MyTensorClass(
        a=torch.ones((15,), device=device),
        b=torch.ones((15,), device=device),
        c=torch.ones((15,), device=device),
        d=torch.ones((15,), device=device),
        e=torch.ones((15,), device=device),
        f=torch.ones((15,), device=device),
        device=device,
    )


# Tests runtime of a simple arithmetic op over a highly nested tensordict
@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["compile", "eager"])
@pytest.mark.parametrize("dict_type", ["tensordict", "pytree"])
def test_compile_add_one_nested(mode, dict_type, benchmark):
    if dict_type == "tensordict":
        if mode == "compile":
            func = torch.compile(add_one, fullgraph=True, mode="reduce-overhead")
        else:
            func = add_one
        td = get_nested_td()
    else:
        if mode == "compile":
            func = torch.compile(add_one_pytree, fullgraph=True, mode="reduce-overhead")
        else:
            func = add_one_pytree
        td = get_nested_td().to_dict()
    func(td)
    func(td)
    benchmark(func, td)


# Tests the speed of copying a nested tensordict
@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["compile", "eager"])
@pytest.mark.parametrize("dict_type", ["tensordict", "pytree"])
def test_compile_copy_nested(mode, dict_type, benchmark):
    if dict_type == "tensordict":
        if mode == "compile":
            func = torch.compile(copy, fullgraph=True, mode="reduce-overhead")
        else:
            func = copy
        td = get_nested_td()
    else:
        if mode == "compile":
            func = torch.compile(copy_pytree, fullgraph=True, mode="reduce-overhead")
        else:
            func = copy_pytree
        td = get_nested_td().to_dict()
    func(td)
    func(td)
    benchmark(func, td)


# Tests runtime of a simple arithmetic op over a flat tensordict
@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["compile", "eager"])
@pytest.mark.parametrize("dict_type", ["tensordict", "tensorclass", "pytree"])
def test_compile_add_one_flat(mode, dict_type, benchmark):
    if dict_type == "tensordict":
        if mode == "compile":
            func = torch.compile(add_one, fullgraph=True, mode="reduce-overhead")
        else:
            func = add_one
        td = get_flat_td()
    elif dict_type == "tensorclass":
        if mode == "compile":
            func = torch.compile(add_one, fullgraph=True, mode="reduce-overhead")
        else:
            func = add_one
        td = get_flat_tc()
    else:
        if mode == "compile":
            func = torch.compile(add_one_pytree, fullgraph=True, mode="reduce-overhead")
        else:
            func = add_one_pytree
        td = get_flat_td().to_dict()
    func(td)
    func(td)
    benchmark(func, td)


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["eager", "compile"])
@pytest.mark.parametrize("dict_type", ["tensordict", "tensorclass", "pytree"])
def test_compile_add_self_flat(mode, dict_type, benchmark):
    if dict_type == "tensordict":
        if mode == "compile":
            func = torch.compile(add_self, fullgraph=True, mode="reduce-overhead")
        else:
            func = add_self
        td = get_flat_td()
    elif dict_type == "tensorclass":
        if mode == "compile":
            func = torch.compile(add_self, fullgraph=True, mode="reduce-overhead")
        else:
            func = add_self
        td = get_flat_tc()
    else:
        if mode == "compile":
            func = torch.compile(
                add_self_pytree, fullgraph=True, mode="reduce-overhead"
            )
        else:
            func = add_self_pytree
        td = get_flat_td().to_dict()
    func(td)
    func(td)
    benchmark(func, td)


# Tests the speed of copying a flat tensordict
@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["compile", "eager"])
@pytest.mark.parametrize("dict_type", ["tensordict", "pytree"])
def test_compile_copy_flat(mode, dict_type, benchmark):
    if dict_type == "tensordict":
        if mode == "compile":
            func = torch.compile(copy, fullgraph=True, mode="reduce-overhead")
        else:
            func = copy
        td = get_flat_td()
    elif dict_type == "tensorclass":
        if mode == "compile":
            func = torch.compile(copy, fullgraph=True, mode="reduce-overhead")
        else:
            func = copy
        td = get_flat_tc()
    else:
        if mode == "compile":
            func = torch.compile(copy_pytree, fullgraph=True, mode="reduce-overhead")
        else:
            func = copy_pytree
        td = get_flat_td().to_dict()
    func(td)
    func(td)
    benchmark(func, td)


# Tests the speed of assigning entries to an empty tensordict
@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["compile", "eager"])
@pytest.mark.parametrize("dict_type", ["tensordict", "pytree"])
def test_compile_assign_and_add(mode, dict_type, benchmark):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    td = TensorDict(device=device)
    if dict_type == "tensordict":
        if mode == "compile":
            func = torch.compile(assign_and_add, fullgraph=True, mode="reduce-overhead")
        else:
            func = assign_and_add
        kwargs = {}
    else:
        if mode == "compile":
            func = torch.compile(
                assign_and_add_pytree, fullgraph=True, mode="reduce-overhead"
            )
        else:
            func = assign_and_add_pytree
        td = td.to_dict()
        kwargs = {"device": device}
    func(td, 5, **kwargs)
    func(td, 5, **kwargs)
    benchmark(func, td, 5, **kwargs)


# Tests the speed of assigning entries to a lazy stacked tensordict


@pytest.mark.skipif(
    torch.cuda.is_available(), reason="max recursion depth error with cuda"
)
@pytest.mark.parametrize("mode", ["compile", "eager"])
def test_compile_assign_and_add_stack(mode, benchmark):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    td = LazyStackedTensorDict(TensorDict(device=device), TensorDict(device=device))
    if mode == "compile":
        func = torch.compile(
            assign_and_add_stack, fullgraph=True, mode="reduce-overhead"
        )
    else:
        func = assign_and_add_stack
    kwargs = {}
    func(td, 5, **kwargs)
    func(td, 5, **kwargs)
    benchmark(func, td, 5, **kwargs)


# Tests indexing speed
@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["compile", "eager"])
@pytest.mark.parametrize("dict_type", ["tensordict", "tensorclass", "pytree"])
@pytest.mark.parametrize("index_type", ["tensor", "slice", "int"])
def test_compile_indexing(mode, dict_type, index_type, benchmark):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    td = TensorDict(
        {
            "a": torch.arange(100, device=device),
            "b": {"c": torch.arange(100, device=device)},
        },
        batch_size=[100],
        device=device,
    )
    if dict_type == "tensordict":
        if mode == "compile":
            func = torch.compile(index, fullgraph=True, mode="reduce-overhead")
        else:
            func = index
    else:
        if mode == "compile":
            func = torch.compile(index_pytree, fullgraph=True, mode="reduce-overhead")
        else:
            func = index_pytree
        td = td.to_dict()
    if index_type is int:
        idx = 5
    else:
        idx = slice(None, None, 2)
    if index_type == "tensor":
        idx = torch.tensor(range(*idx.indices(10)), device=device)

    func(td, idx)
    func(td, idx)
    benchmark(func, td, idx)


@tensorclass
class ReplaceState:
    x: torch.Tensor
    y: torch.Tensor
    z: torch.Tensor
    w: torch.Tensor
    v: torch.Tensor


def replace_single(s):
    return s.replace(x=s.x + 1)


def replace_multi(s):
    s = s.replace(x=s.x + 1)
    s = s.replace(y=s.y + 2)
    s = s.replace(z=s.z + 3)
    s = s.replace(x=s.x * 0.9, y=s.y * 0.9)
    s = s.replace(w=s.w + s.x)
    s = s.replace(v=s.v - 1, w=s.w + 1)
    s = s.replace(x=s.x + s.v, y=s.y + s.w, z=s.z + 0.1)
    s = s.replace(v=torch.zeros_like(s.v))
    s = s.replace(w=torch.ones_like(s.w))
    s = s.replace(x=s.x + s.y + s.z)
    return s


def _get_replace_state():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return ReplaceState(
        x=torch.randn(4, device=device),
        y=torch.randn(4, device=device),
        z=torch.randn(4, device=device),
        w=torch.randn(4, device=device),
        v=torch.randn(4, device=device),
        batch_size=[4],
        device=device,
    )


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["eager", "compile"])
@pytest.mark.parametrize("variant", ["single", "multi"])
def test_compile_replace(mode, variant, benchmark):
    func = replace_single if variant == "single" else replace_multi
    if mode == "compile":
        func = torch.compile(func, fullgraph=True, mode="reduce-overhead")
    s = _get_replace_state()
    func(s)
    func(s)
    benchmark(func, s)


# ── Attribute-access benchmarks ──────────────────────────────────────────


@tensorclass(tensor_only=True)
class BigTC20:
    f0: torch.Tensor
    f1: torch.Tensor
    f2: torch.Tensor
    f3: torch.Tensor
    f4: torch.Tensor
    f5: torch.Tensor
    f6: torch.Tensor
    f7: torch.Tensor
    f8: torch.Tensor
    f9: torch.Tensor
    f10: torch.Tensor
    f11: torch.Tensor
    f12: torch.Tensor
    f13: torch.Tensor
    f14: torch.Tensor
    f15: torch.Tensor
    f16: torch.Tensor
    f17: torch.Tensor
    f18: torch.Tensor
    f19: torch.Tensor


class BigTTD20(TypedTensorDict):
    f0: torch.Tensor
    f1: torch.Tensor
    f2: torch.Tensor
    f3: torch.Tensor
    f4: torch.Tensor
    f5: torch.Tensor
    f6: torch.Tensor
    f7: torch.Tensor
    f8: torch.Tensor
    f9: torch.Tensor
    f10: torch.Tensor
    f11: torch.Tensor
    f12: torch.Tensor
    f13: torch.Tensor
    f14: torch.Tensor
    f15: torch.Tensor
    f16: torch.Tensor
    f17: torch.Tensor
    f18: torch.Tensor
    f19: torch.Tensor


def _get_big_tc20():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    kwargs = {f"f{i}": torch.randn(4, device=device) for i in range(20)}
    return BigTC20(**kwargs, batch_size=[4], device=device)


def _get_big_ttd20():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    kwargs = {f"f{i}": torch.randn(4, device=device) for i in range(20)}
    return BigTTD20(**kwargs, batch_size=[4], device=device)


def tc_getattr_sum(tc):
    total = tc.f0
    for i in range(1, 20):
        total = total + getattr(tc, f"f{i}")
    return total


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["eager", "compile"])
def test_compile_tc_getattr_20(mode, benchmark):
    func = tc_getattr_sum
    if mode == "compile":
        func = torch.compile(func, fullgraph=True, mode="reduce-overhead")
    tc = _get_big_tc20()
    func(tc)
    func(tc)
    benchmark(func, tc)


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["eager", "compile"])
def test_compile_ttd_getattr_20(mode, benchmark):
    func = tc_getattr_sum
    if mode == "compile":
        func = torch.compile(func, fullgraph=True, mode="reduce-overhead")
    ttd = _get_big_ttd20()
    func(ttd)
    func(ttd)
    benchmark(func, ttd)


# ── Shallow clone benchmarks ────────────────────────────────────────────


def clone_shallow(td):
    return td.clone(recurse=False)


def _get_flat_td_n(n):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return TensorDict(
        {f"k{i}": torch.randn(4, device=device) for i in range(n)},
        batch_size=[4],
        device=device,
    )


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["eager", "compile"])
@pytest.mark.parametrize("n_fields", [20, 40, 80])
def test_compile_clone_shallow(mode, n_fields, benchmark):
    td = _get_flat_td_n(n_fields)
    func = clone_shallow
    if mode == "compile":
        func = torch.compile(func, fullgraph=True, mode="reduce-overhead")
    func(td)
    func(td)
    benchmark(func, td)


# ── update_ benchmarks ──────────────────────────────────────────────────


def update_inplace(td, src):
    td.update_(src)
    return td


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["eager", "compile"])
def test_compile_update_inplace(mode, benchmark):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    td = TensorDict(
        {f"k{i}": torch.randn(4, device=device) for i in range(20)},
        batch_size=[4],
        device=device,
    )
    src = TensorDict(
        {f"k{i}": torch.ones(4, device=device) for i in range(20)},
        batch_size=[4],
        device=device,
    )
    func = update_inplace
    if mode == "compile":
        func = torch.compile(func, fullgraph=True, mode="reduce-overhead")
    func(td, src)
    func(td, src)
    benchmark(func, td, src)


# ── Cold compile of tensordict and tensorclass writes ───────────────────


@tensorclass(tensor_only=True)
class _Fields:
    a: torch.Tensor
    b: torch.Tensor
    td: TensorDict


def build_and_set(x):
    batch_size = x.shape[:1]
    td = TensorDict(
        {"a": x, "nested": TensorDict({"b": x + 1}, batch_size)}, batch_size
    )
    td["c"] = x * 2
    td["nested", "d"] = x - 1
    data = _Fields(a=x, b=x, td=td, batch_size=batch_size)
    data.a = x + 3
    data.b = x + 4
    return data


def test_compile_build_and_set_cold(benchmark):
    # Dynamo's tracing time: reset before each compile
    x = torch.randn(4, 3)

    def setup():
        torch._dynamo.reset()
        return (torch.compile(build_and_set, backend="eager", fullgraph=True), x), {}

    benchmark.pedantic(lambda func, x: func(x), setup=setup, rounds=10)


def update_rows(stack, other):
    return stack.update_at_(other[1:], slice(1, None))


def test_compile_update_rows_cold(benchmark):
    # as above, for the search of rows that the write would read after changing
    # them (#4043): n^2 / 2 pairs of rows
    def stack():
        return lazy_stack([TensorDict(a=torch.zeros(3)) for _ in range(100)])

    def setup():
        torch._dynamo.reset()
        func = torch.compile(update_rows, backend="eager", fullgraph=True)
        return (func, stack(), stack()), {}

    benchmark.pedantic(lambda func, *stacks: func(*stacks), setup=setup, rounds=3)


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
