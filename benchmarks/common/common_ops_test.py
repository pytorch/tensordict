# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import argparse
import collections
import itertools
import pickle

import pytest
import tensordict.base as td_base
import torch
from tensordict import (
    is_non_tensor,
    is_tensor_collection,
    LazyStackedTensorDict,
    NonTensorStack,
    Packed,
    pad,
    pad_sequence,
    TensorClass,
    TensorDict,
)
from tensordict.utils import _unravel_key_to_tuple, unravel_key, unravel_key_list


@pytest.fixture
def a():
    return torch.zeros(3, 4, 5)


@pytest.fixture
def b():
    return torch.zeros(3, 4, 5)


@pytest.fixture
def c():
    return torch.zeros(3, 4, 5)


@pytest.fixture
def td(a, b):
    return TensorDict({"a": a, "b": {"b1": b}}, [3, 4])


@pytest.mark.parametrize("num_fields", [4, 16, 64, 256])
@pytest.mark.parametrize("batch_size", [(), (32,)])
@pytest.mark.parametrize("device", [None, "cpu"])
def test_construct_tensor_leaves(benchmark, num_fields, batch_size, device):
    source = {f"f{i}": torch.empty(32, 8) for i in range(num_fields)}
    benchmark(TensorDict, source, batch_size=batch_size, device=device)


@pytest.mark.parametrize("num_fields", [16, 256])
@pytest.mark.parametrize("source_type", ["dict", "tuple_keys", "ready_children"])
@pytest.mark.parametrize("method", ["constructor", "set", "update"])
def test_build_nested_tensor_leaves(benchmark, num_fields, source_type, method):
    leaves = {f"f{i}": torch.empty(32, 8) for i in range(num_fields)}
    if source_type == "tuple_keys":
        source = {
            (f"g{i // 4}", key): value for i, (key, value) in enumerate(leaves.items())
        }
    else:
        items = list(leaves.items())
        source = {f"g{i // 4}": dict(items[i : i + 4]) for i in range(0, num_fields, 4)}
        if source_type == "ready_children":
            source = {
                key: TensorDict(value, [32], device="cpu")
                for key, value in source.items()
            }

    if method == "constructor":
        result = benchmark(TensorDict, source, batch_size=[32], device="cpu")
    else:

        def build():
            # Construct an empty destination each time so warmup cannot turn
            # this into a benchmark of updating an already populated tree.
            result = TensorDict({}, [32], device="cpu")
            if method == "set":
                for key, value in source.items():
                    result.set(key, value)
            else:
                result.update(source)
            return result

        result = benchmark(build)
    assert result["g0", "f0"] is leaves["f0"]


def big_td():
    return (
        (TensorDict({str(i): torch.zeros(3, 4) + i for i in range(100)}, [3, 4]),),
        {},
    )


def big_nested_td(size=(3, 4)):
    return (
        (
            TensorDict(
                {
                    ".".join([str(j) for j in range(i)] + ["t"]): torch.zeros(size) + i
                    for i in range(1, 20)
                },
                size,
            ).unflatten_keys("."),
        ),
        {},
    )


def big_nested_td_locked():
    return ((big_nested_td()[0][0].lock_(),), {})


def big_nested_stacked_td():
    return (
        (
            torch.stack(
                TensorDict(
                    {
                        ".".join([str(j) for j in range(i)] + ["t"]): torch.zeros(3, 10)
                        + i
                        for i in range(1, 20)
                    },
                    batch_size=[3, 10],
                )
                .unflatten_keys(".")
                .unbind(1),
                1,
            ),
        ),
        {},
    )


def big_nested_stacked_td_locked():
    return ((big_nested_stacked_td()[0][0].lock_(),), {})


def big_nested_lazy_stacked_td():
    # big_nested_stacked_td is a TensorDict (torch.stack stacks densely)
    return (
        (LazyStackedTensorDict.lazy_stack(big_nested_td((3, 10))[0][0].unbind(1), 1),),
        {},
    )


def test_plain_set_nested(benchmark):
    td = big_nested_td()[0][0]
    key = tuple(str(j) for j in range(20, 0, -1))
    tensor = torch.zeros(3, 4)
    benchmark(lambda: td.set(key, tensor))


def test_plain_set_scalar(benchmark):
    # a Python scalar: the class of the value is checked against the accepted classes
    td = TensorDict(a=torch.zeros(3))
    benchmark(lambda: td.set("x", 1.0))


def test_plain_set_stack_nested(benchmark):
    td = big_nested_stacked_td()[0][0]
    key = tuple(str(j) for j in range(20, 0, -1))
    tensor = torch.zeros(td.shape)
    benchmark(lambda: td.set(key, tensor))


def test_plain_set_nested_inplace(benchmark):
    td = big_nested_td()[0][0]
    key = tuple(str(j) for j in range(20, 0, -1))
    tensor = torch.zeros(3, 4)
    td.set(key, tensor)
    benchmark(lambda: td.set(key, tensor, inplace=True))


def test_plain_set_stack_nested_inplace(benchmark):
    td = big_nested_stacked_td()[0][0]
    key = tuple(str(j) for j in range(20, 0, -1))
    tensor = torch.zeros(td.shape)
    td.set(key, tensor)
    benchmark(lambda: td.set(key, tensor, inplace=True))


def test_plain_set_td_batchfree(benchmark):
    # the storage of a tensorclass: no batch dims and no device
    td = TensorDict()
    sub = TensorDict({"x": torch.zeros(1000)}, [1000])
    benchmark(lambda: td.set("sub", sub))


def test_items(benchmark):
    td = big_td()[0][0]
    benchmark(lambda: list(td.items()))


def test_items_nested(benchmark):
    td = big_nested_td()[0][0]
    benchmark(lambda: list(td.items(True)))


def test_items_nested_locked(benchmark):
    td = big_nested_td_locked()[0][0]
    list(td.items(True))
    benchmark(lambda: list(td.items(True)))


def test_items_nested_leaf(benchmark):
    td = big_nested_td()[0][0]
    benchmark(lambda: list(td.items(True, True)))


def test_items_stack_nested(benchmark):
    td = big_nested_stacked_td()[0][0]
    benchmark(lambda: list(td.items(True)))


def test_items_stack_nested_leaf(benchmark):
    td = big_nested_stacked_td()[0][0]
    benchmark(lambda: list(td.items(True, True)))


def test_items_stack_nested_locked(benchmark):
    td = big_nested_stacked_td_locked()[0][0]
    list(td.items(True))
    benchmark(lambda: list(td.items(True)))


def test_keys(benchmark):
    td = big_td()[0][0]
    benchmark(lambda: list(td.keys()))


def test_keys_nested(benchmark):
    td = big_nested_td()[0][0]
    benchmark(lambda: list(td.keys(True)))


def test_keys_nested_locked(benchmark):
    td = big_nested_td_locked()[0][0]
    list(td.keys(True))
    benchmark(lambda: list(td.keys(True)))


def test_keys_nested_leaf(benchmark):
    td = big_nested_td()[0][0]
    benchmark(lambda: list(td.keys(True, True)))


def test_keys_nested_leaf_loop(benchmark):
    td = big_nested_td()[0][0]
    benchmark(lambda: [key for key in td.keys(True, True)])  # noqa: C416


def _small_nested_td():
    # A few leaves on three levels, as in the data of a mesh
    return TensorDict(
        {
            "a": torch.zeros(3),
            "b": torch.zeros(3),
            "nested": {"c": torch.zeros(3), "d": {"e": torch.zeros(3)}},
        },
        batch_size=[3],
    )


def test_keys_nested_leaf_small(benchmark):
    td = _small_nested_td()
    benchmark(lambda: list(td.keys(True, True)))


def test_keys_nested_leaf_small_len(benchmark):
    td = _small_nested_td()
    benchmark(lambda: len(td.keys(True, True)))


def test_keys_stack_nested(benchmark):
    td = big_nested_stacked_td()[0][0]
    benchmark(lambda: list(td.keys(True)))


def test_keys_stack_nested_leaf(benchmark):
    td = big_nested_stacked_td()[0][0]
    benchmark(lambda: list(td.keys(True, True)))


def test_keys_stack_nested_locked(benchmark):
    td = big_nested_stacked_td_locked()[0][0]
    list(td.keys(True))
    benchmark(lambda: list(td.keys(True)))


def test_keys_lazy_stack_nested(benchmark):
    td = big_nested_lazy_stacked_td()[0][0]
    benchmark(lambda: list(td.keys(True)))


def test_keys_lazy_stack_nested_leaf(benchmark):
    td = big_nested_lazy_stacked_td()[0][0]
    benchmark(lambda: list(td.keys(True, True)))


def test_keys_lazy_stack_nested_leaf_loop(benchmark):
    td = big_nested_lazy_stacked_td()[0][0]
    benchmark(lambda: [key for key in td.keys(True, True)])  # noqa: C416


def test_values(benchmark):
    td = big_td()[0][0]
    benchmark(lambda: list(td.values()))


def test_values_nested(benchmark):
    td = big_nested_td()[0][0]
    benchmark(lambda: list(td.values(True)))


def test_values_nested_locked(benchmark):
    td = big_nested_td_locked()[0][0]
    list(td.values(True))
    benchmark(lambda: list(td.values(True)))


def test_values_nested_leaf(benchmark):
    td = big_nested_td()[0][0]
    benchmark(lambda: list(td.values(True, True)))


def test_values_stack_nested(benchmark):
    td = big_nested_stacked_td()[0][0]
    benchmark(lambda: list(td.values(True)))


def test_values_stack_nested_leaf(benchmark):
    td = big_nested_stacked_td()[0][0]
    benchmark(lambda: list(td.values(True, True)))


def test_values_stack_nested_locked(benchmark):
    td = big_nested_stacked_td_locked()[0][0]
    list(td.values(True))
    benchmark(lambda: list(td.values(True)))


def test_membership(benchmark):
    td = big_td()[0][0]
    benchmark(lambda: "a" in td.keys())


def test_membership_nested(benchmark):
    td = big_nested_td()[0][0]
    benchmark(lambda: ("a",) in td.keys(True))


def test_membership_nested_leaf(benchmark):
    td = big_nested_td()[0][0]
    benchmark(lambda: ("a",) in td.keys(True, True))


def test_membership_stacked_nested(benchmark):
    td = big_nested_stacked_td()[0][0]
    benchmark(lambda: ("a",) in td.keys(True))


def test_membership_stacked_nested_leaf(benchmark):
    td = big_nested_stacked_td()[0][0]
    benchmark(lambda: ("a",) in td.keys(True, True))


def test_membership_nested_last(benchmark):
    td = big_nested_td()[0][0]
    subtd = td
    key = []
    while True:
        for _key, value in subtd.items():
            key += [_key]
            if is_tensor_collection(value):
                subtd = value
                break
            else:
                subtd = None
                break
        if subtd is None:
            break
    key = tuple(key)
    benchmark(lambda: key in td.keys(True))


def test_membership_nested_leaf_last(benchmark):
    td = big_nested_td()[0][0]
    subtd = td
    key = []
    while True:
        for _key, value in subtd.items():
            key += [_key]
            if is_tensor_collection(value):
                subtd = value
                break
            else:
                subtd = None
                break
        if subtd is None:
            break
    key = tuple(key)
    benchmark(lambda: key in td.keys(True, True))


def test_membership_stacked_nested_last(benchmark):
    td = big_nested_stacked_td()[0][0]
    subtd = td
    key = []
    while True:
        for _key, value in subtd.items():
            key += [_key]
            if is_tensor_collection(value):
                subtd = value
                break
            else:
                subtd = None
                break
        if subtd is None:
            break
    key = tuple(key)
    benchmark(lambda: key in td.keys(True))


def test_membership_stacked_nested_leaf_last(benchmark):
    td = big_nested_stacked_td()[0][0]
    subtd = td
    key = []
    while True:
        for _key, value in subtd.items():
            key += [_key]
            if is_tensor_collection(value):
                subtd = value
                break
            else:
                subtd = None
                break
        if subtd is None:
            break
    key = tuple(key)
    benchmark(lambda: key in td.keys(True, True))


def test_nested_getleaf(benchmark):
    td = big_nested_td()[0][0]
    key = tuple(str(i) for i in range(19)) + ("t",)
    benchmark(lambda: td.get(key))


def test_nested_get(benchmark):
    td = big_nested_td()[0][0]
    key = tuple(str(i) for i in range(19))
    benchmark(lambda: td.get(key))


def test_stacked_getleaf(benchmark):
    td = big_nested_stacked_td()[0][0]
    key = tuple(str(i) for i in range(19)) + ("t",)
    benchmark(lambda: td.get(key))


def test_stacked_get(benchmark):
    td = big_nested_stacked_td()[0][0]
    key = tuple(str(i) for i in range(19))
    benchmark(lambda: td.get(key))


def test_nested_getitemleaf(benchmark):
    td = big_nested_td()[0][0]
    key = tuple(str(i) for i in range(19)) + ("t",)
    benchmark(lambda: td[key])


def test_nested_getitem(benchmark):
    td = big_nested_td()[0][0]
    key = tuple(str(i) for i in range(19))
    benchmark(lambda: td[key])


def test_stacked_getitemleaf(benchmark):
    td = big_nested_stacked_td()[0][0]
    key = tuple(str(i) for i in range(19)) + ("t",)
    benchmark(lambda: td[key])


def test_stacked_getitem(benchmark):
    td = big_nested_stacked_td()[0][0]
    key = tuple(str(i) for i in range(19))
    benchmark(lambda: td[key])


def test_shallow_nested_getitemleaf(benchmark):
    # td["next", "obs"]: each tensor leaf read checks for non-tensor data.
    td = TensorDict({"next": {"obs": torch.zeros(3)}})
    benchmark(lambda: td["next", "obs"])


@pytest.mark.parametrize("value", ["tensor", "parameter", "tensordict"])
def test_is_non_tensor(benchmark, value):
    data = {
        "tensor": torch.zeros(3),
        "parameter": torch.nn.Parameter(torch.zeros(3)),
        "tensordict": TensorDict(),
    }[value]
    benchmark(is_non_tensor, data)


def test_lock_nested(benchmark):
    benchmark.pedantic(
        lambda td: list(td.lock_()),
        setup=big_nested_td,
        warmup_rounds=10,
        rounds=1000,
        iterations=1,
    )


def test_lock_stack_nested(benchmark):
    benchmark.pedantic(
        lambda td: list(td.lock_()),
        setup=big_nested_stacked_td,
        warmup_rounds=10,
        rounds=1000,
        iterations=1,
    )


def test_unlock_nested(benchmark):
    benchmark.pedantic(
        lambda td: list(td.unlock_()),
        setup=big_nested_td_locked,
        warmup_rounds=10,
        rounds=1000,
        iterations=1,
    )


def test_unlock_stack_nested(benchmark):
    benchmark.pedantic(
        lambda td: list(td.unlock_()),
        setup=big_nested_stacked_td_locked,
        warmup_rounds=10,
        rounds=1000,
        iterations=1,
    )


def test_data_nested_locked(benchmark):
    td = big_nested_td_locked()[0][0]
    benchmark(lambda: td.data)


def test_flatten_speed(benchmark):
    td = big_nested_td()[0][0]
    benchmark(lambda: td.flatten_keys())


def test_unflatten_speed(benchmark):
    td = big_nested_td()[0][0].flatten_keys()
    benchmark(lambda: td.unflatten_keys())


def test_unflatten_wide_speed(benchmark):
    # 20 dotted keys in 4 groups, as in a flat result that is nested afterwards
    td = TensorDict(
        {f"g{i // 5}.f{i}": torch.zeros(1000) for i in range(20)}, batch_size=[1000]
    )
    benchmark(lambda: td.unflatten_keys())


def test_common_ops(benchmark):
    benchmark(main)


def test_creation(benchmark):
    benchmark(TensorDict, {}, [3, 4])


@pytest.mark.parametrize("device", ["cpu", torch.device("cpu")])
def test_creation_device(benchmark, device):
    benchmark(TensorDict, {}, [3, 4], device=device)


def test_creation_empty(benchmark, a, b):
    benchmark(TensorDict, {"a": a, "b": b}, [3, 4])


def test_creation_nested_1(benchmark, a, b):
    benchmark(TensorDict, {"a": a, ("b", "b1"): b}, [3, 4])


def test_creation_nested_2(benchmark, a, b):
    benchmark(TensorDict, {"a": a, "b": {"b1": b}}, [3, 4])


@pytest.mark.parametrize("num_keys", [10, 50, 100])
def test_creation_many_keys(benchmark, num_keys):
    tensors = {str(i): torch.zeros(3, 4, 5) for i in range(num_keys)}
    benchmark(TensorDict, tensors, [3, 4])


@pytest.mark.parametrize("num_keys", [10, 50])
def test_creation_nested_many_keys(benchmark, num_keys):
    tensors = {str(i): torch.zeros(3, 4, 5) for i in range(num_keys)}
    tensors["nested"] = {str(i): torch.zeros(3, 4, 5) for i in range(num_keys)}
    benchmark(TensorDict, tensors, [3, 4])


@pytest.mark.parametrize("kind", ["namedtuple", "structseq"])
def test_from_namedtuple(benchmark, kind):
    result = torch.randn(4, 3).max(0)  # a structseq, torch.return_types.max
    if kind == "namedtuple":
        result = collections.namedtuple("MaxResult", ["values", "indices"])(*result)
    benchmark(TensorDict.from_namedtuple, result)


def test_lazy_stack_flags(benchmark):
    td = LazyStackedTensorDict.lazy_stack(
        [TensorDict(a=torch.zeros(3)) for _ in range(4)], 0
    )
    benchmark(lambda: (td.is_shared(), td.is_memmap()))


def _rl_step_td(batch, features):
    # 20 leaves: 9 at the top, 6 under "next", 5 under "stats" (1 deeper)
    td = TensorDict(
        {f"x{i}": torch.randn(batch, features) for i in range(8)},
        batch_size=[batch],
    )
    td["obs"] = torch.randn(batch, features)
    td["next"] = {f"y{i}": torch.randn(batch, features) for i in range(5)}
    td["next", "obs"] = torch.randn(batch, features)
    td["stats"] = {f"z{i}": torch.randn(batch, 1) for i in range(4)}
    td["stats", "deep", "w"] = torch.randn(batch, features)
    return td


@pytest.mark.parametrize(
    "batch,features", [(32, 4), (4096, 64)], ids=["rl_step", "large"]
)
def test_lazy_stack_to_tensordict(benchmark, batch, features):
    td = LazyStackedTensorDict.lazy_stack(
        [_rl_step_td(batch, features) for _ in range(8)], 0
    )
    benchmark(td.to_tensordict)


@pytest.mark.parametrize(
    "batch,features", [(32, 4), (4096, 64)], ids=["rl_step", "large"]
)
def test_update__dense_from_lazy_stack(benchmark, batch, features):
    td = LazyStackedTensorDict.lazy_stack(
        [_rl_step_td(batch, features) for _ in range(8)], 0
    )
    dense = td.to_tensordict()
    benchmark(dense.update_, td)


def test_clone(benchmark, td):
    benchmark(td.clone)


@pytest.mark.parametrize("kind", ["rl_step", "flat100"])
def test_shallow_copy(benchmark, kind):
    # copy() is clone(False): a new tensordict that holds the same leaves
    if kind == "rl_step":
        td = _rl_step_td(32, 4)
    else:
        td = TensorDict({f"x{i}": torch.zeros(3) for i in range(100)}, batch_size=[3])
    benchmark(td.copy)


def test_clone_device(benchmark, td):
    benchmark(td.to("cpu").clone)


@pytest.mark.parametrize("source", ["padding", "offset"])
def test_consolidate(benchmark, source):
    # 20 float32 leaves, about 2 MiB: each has an odd number of elements and
    # needs padding to a multiple of 8 bytes, or has a storage offset (td[1:])
    if source == "padding":
        td = _rl_step_td(4097, 9)
    else:
        td = _rl_step_td(4097, 8)[1:]
    benchmark(td.consolidate)


@pytest.mark.parametrize(
    "index",
    [
        "int",
        "slice",
        "slice_int",
        "range",
        "tuple",
        "list",
        "tensor",
        "mask",
        "ellipsis",
        "none",
        "separated_tensors",
    ],
)
def test_getitem(benchmark, td, c, index):
    if index == "int":
        index = 1
    elif index == "slice":
        index = slice(1, 3)
    elif index == "slice_int":
        index = (slice(None), 1)
    elif index == "range":
        index = range(2)
    elif index == "tuple":
        index = (2, 1)
    elif index == "list":
        index = [0, 1]
    elif index == "tensor":
        index = torch.tensor([0, 2])
    elif index == "mask":
        index = torch.tensor([True, False, True])
    elif index == "ellipsis":
        index = (..., 1)
    elif index == "none":
        index = (None, slice(None), 1)
    elif index == "separated_tensors":
        index = (torch.tensor([0, 2]), None, torch.tensor([1, 0]))
    else:
        raise NotImplementedError

    def exec_getitem():
        _ = td[index]

    benchmark(exec_getitem)


@pytest.mark.parametrize("size", ["small", "large"])
@pytest.mark.parametrize("index", ["int", "slice", "tensor"])
def test_getitem_rl_step(benchmark, index, size):
    # 20 leaves in 4 nested nodes, as an RL step: per-env access, minibatches
    # and replay-buffer samples
    batch, features = (32, 4) if size == "small" else (4096, 64)
    r = torch.randn
    td = TensorDict(
        {
            **{f"x{i}": r(batch, features) for i in range(9)},
            "next": {f"y{i}": r(batch, features) for i in range(6)},
            "stats": {
                **{f"z{i}": r(batch, 1) for i in range(4)},
                "deep": {"w": r(batch, features)},
            },
        },
        batch_size=[batch],
    )
    index = {
        "int": 3,
        "slice": slice(2, 10),
        "tensor": torch.randint(0, batch, (batch // 2,)),
    }[index]
    benchmark(td.__getitem__, index)


@pytest.mark.parametrize("index", ["int", "slice"])
def test_getitem_memmap_on_disk(benchmark, tmp_path, index):
    # rows of a replay buffer saved to disk (about 50 kB): 10 leaves, 5 of them
    # nested, each returned as a view of its file
    def step():
        return {
            "observation": torch.zeros(1000, 4),
            "reward": torch.zeros(1000, 1),
            "done": torch.zeros(1000, 1, dtype=torch.bool),
            "terminated": torch.zeros(1000, 1, dtype=torch.bool),
            "truncated": torch.zeros(1000, 1, dtype=torch.bool),
        }

    td = TensorDict({**step(), "next": step()}, batch_size=[1000])
    td = td.memmap_like(tmp_path)
    index = {"int": 5, "slice": slice(10, 42)}[index]
    benchmark(td.__getitem__, index)


@pytest.mark.parametrize("indices", [256, 1024])
def test_getitem_int_list(benchmark, indices):
    # a batch of DataLoader(td, collate_fn=lambda x: x): 5 leaves, 2 of them
    # nested, read with a list of ints
    rows = 4096
    td = TensorDict(
        {
            "a": torch.randn(rows, 3),
            "b": torch.randn(rows, 4),
            "c": torch.randn(rows, 5),
            "meta": {"id": torch.arange(rows), "weight": torch.rand(rows)},
        },
        batch_size=[rows],
    )
    index = torch.randint(0, rows, (indices,)).tolist()
    benchmark(td.__getitem__, index)


@pytest.mark.parametrize(
    "device", [None, "cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
def test_getitem_mask_many_leaves(benchmark, device):
    # the cells of a mesh: several leaves, some nested, filtered by a mask
    leaf_device = "cpu" if device is None else device
    td = TensorDict(
        {
            "a": torch.randn(1000, 3, device=leaf_device),
            "b": torch.randn(1000, device=leaf_device),
            "nest": {
                "c": torch.randn(1000, 4, device=leaf_device),
                "d": {"e": torch.randn(1000, device=leaf_device)},
            },
        },
        [1000],
        device=device,
    )
    mask = torch.rand(1000, device=leaf_device) > 0.5
    benchmark(td.__getitem__, mask)


@pytest.mark.parametrize("index", ["int", "slice_int", "range", "tuple"])
def test_setitem_dim(benchmark, td, c, index):
    if index == "int":
        index = 1
    elif index == "slice_int":
        index = (slice(None), 1)
    elif index == "range":
        index = range(2)
    elif index == "tuple":
        index = (2, 1)
    else:
        raise NotImplementedError

    def setup():
        td_index = td[index].clone().zero_()
        return ((td, td_index), {})

    def exec_setitem(td, td_index):
        td[index] = td_index

    benchmark.pedantic(exec_setitem, setup=setup, warmup_rounds=10, rounds=1000)


@pytest.fixture(scope="module")
def big_non_tensor_td():
    n = 100_000
    return TensorDict(
        obs=torch.zeros(n, 3),
        text=NonTensorStack.from_list([f"x{i}" for i in range(n)]),
        batch_size=[n],
    )


def test_setitem_non_tensor_rows(benchmark, big_non_tensor_td):
    # 4-row writes into a 100k-row tensordict with a string entry, as in a
    # replay buffer extend; each write brings new strings to new rows
    td = big_non_tensor_td
    counter = itertools.count()

    def setup():
        i = next(counter)
        chunk = TensorDict(
            obs=torch.ones(4, 3),
            text=NonTensorStack(*[f"v{i}_{j}" for j in range(4)]),
            batch_size=[4],
        )
        return ((td, chunk, torch.arange(4) + 4 * i), {})

    def exec_setitem(td, chunk, index):
        td[index] = chunk

    benchmark.pedantic(exec_setitem, setup=setup, warmup_rounds=2, rounds=20)


@pytest.mark.parametrize("value_device", [None, "cpu"])
@pytest.mark.parametrize(
    "store_device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA not available"
            ),
        ),
    ],
)
def test_setitem_rows_store_with_device(benchmark, value_device, store_device):
    # a batch of CPU leaves written into a storage with a device, as a replay
    # buffer extend does: a batch without a device is not copied first
    store = TensorDict(
        obs=torch.zeros(10_000, 17),
        next={"obs": torch.zeros(10_000, 17), "reward": torch.zeros(10_000, 1)},
        batch_size=[10_000],
        device=store_device,
    )
    data = TensorDict(
        obs=torch.randn(256, 17),
        next={"obs": torch.randn(256, 17), "reward": torch.randn(256, 1)},
        batch_size=[256],
        device=value_device,
    )
    index = torch.arange(256, device=store_device) + 100
    benchmark(store.__setitem__, index, data)


@pytest.mark.parametrize("index", ["tensor", "mask"])
def test_getitem_non_tensor_rows(benchmark, index):
    # 32 rows of a 256-row string entry, as verl selects a mini-batch
    stack = NonTensorStack.from_list([f"x{i}" for i in range(256)])
    rows = torch.randperm(256, generator=torch.Generator().manual_seed(0))[:32]
    if index == "mask":
        mask = torch.zeros(256, dtype=torch.bool)
        mask[rows] = True
        rows = mask
    benchmark(stack.__getitem__, rows)


@pytest.mark.parametrize("n", [1024, 16384])
@pytest.mark.parametrize("op", ["build", "index", "cat", "tolist", "pickle"])
def test_flat_non_tensor_stack(benchmark, op, n):
    # a string per row, as prompts or ids in a data pipeline
    strs = [f"prompt {i}" for i in range(n)]
    td = TensorDict(x=torch.zeros(n, 4), s=NonTensorStack(*strs), batch_size=[n])
    if op == "build":
        benchmark(NonTensorStack, *strs)
    elif op == "index":
        rows = torch.randperm(n, generator=torch.Generator().manual_seed(0))
        benchmark(td.__getitem__, rows[: n // 2])
    elif op == "cat":
        benchmark(torch.cat, [td, td])
    elif op == "tolist":
        benchmark(td.get("s").tolist)
    else:
        benchmark(lambda: pickle.loads(pickle.dumps(td)))


@pytest.mark.parametrize("index", ["int", "mask"])
def test_setitem_number(benchmark, index):
    """``td[index] = 0`` on 10 small entries, which resets rows."""
    td = TensorDict({f"x{i}": torch.ones(16, 4) for i in range(10)}, batch_size=[16])
    idx = 3 if index == "int" else torch.arange(16) % 4 == 0
    benchmark(td.__setitem__, idx, 0)


@pytest.mark.parametrize("value", ["number", "tensor"])
@pytest.mark.parametrize("members", [8, 256])
def test_setitem_lazy_stack_strings(benchmark, members, value):
    """``lazy[0] = value`` on a lazy stack whose members hold one string each."""
    td = LazyStackedTensorDict.lazy_stack(
        [TensorDict(x=torch.ones(4), s=f"row {i}") for i in range(members)], 0
    )
    benchmark(td.__setitem__, 0, 0 if value == "number" else torch.tensor(0.0))


def test_masked_fill__strings(benchmark):
    """``td.masked_fill_(mask, 0)`` next to an entry with one string per row."""
    td = TensorDict(
        x=torch.ones(256, 4),
        s=NonTensorStack(*[f"row {i}" for i in range(256)]),
        batch_size=[256],
    )
    benchmark(td.masked_fill_, torch.arange(256) % 4 == 0, 0)


def test_setitem(benchmark, td, c):
    def exec_setitem():
        tdc = td.clone()
        tdc["c"] = c

    benchmark(exec_setitem)


def test_set(benchmark, td, c):
    def exec_set():
        tdc = td.clone()
        tdc.set("c", c)

    benchmark(exec_set)


def test_set_shared(benchmark, td):
    def exec_set_shared():
        tdc = td.clone()
        tdc.share_memory_()

    benchmark(exec_set_shared)


def test_update(benchmark, a, b):
    td = TensorDict({"a": a, "b": b}, [3, 4])
    td2 = td.clone()

    def exec_update():
        tdc = td.clone()
        tdc.update(td2)

    benchmark(exec_update)


def test_update_nested(benchmark, td):
    td2 = td.clone()

    def exec_update_nested():
        tdc = td.clone()
        tdc.update(td2)

    benchmark(exec_update_nested)


def test_update__nested(benchmark, td):
    td2 = td.clone()

    def exec_update__nested():
        tdc = td.clone()
        tdc.update_(td2)

    benchmark(exec_update__nested)


@pytest.mark.parametrize("n", [16, 256, 1024])
@pytest.mark.parametrize("as_dict", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_update_many_leaves(benchmark, n, as_dict, nested):
    source = TensorDict({str(i): torch.ones(32, 8) for i in range(n)}, [32])
    if nested:
        source = TensorDict({"nested": source}, [32])
    dest = source.clone()
    benchmark(dest.update_, source.to_dict() if as_dict else source)


@pytest.mark.parametrize("selected", ["tensors", "nested", "non-tensor"])
def test_update__keys_to_update(benchmark, selected):
    # the step write of TorchRL's SerialEnv and ParallelEnv
    source = TensorDict(
        {f"obs{i}": torch.ones(4, 8) for i in range(6)},
        batch_size=[4],
    )
    source["nested"] = TensorDict(x=torch.ones(4, 2), y=torch.ones(4))
    source.set_non_tensor("info", "text")
    dest = source.clone()
    keys = [f"obs{i}" for i in range(6)]
    if selected == "nested":
        keys += [("nested", "x"), "nested"]
    elif selected == "non-tensor":
        keys.append("info")
    benchmark(dest.update_, source, keys_to_update=keys)


def test_update__keys_to_update_mixed_depth(benchmark):
    # keys of several depths, none under another: the narrowed-keys check
    # scans such a list once (#3333)
    source = TensorDict(
        {f"obs{i}": torch.ones(4, 8) for i in range(2)},
        batch_size=[4],
    )
    source["nested"] = TensorDict(x=torch.ones(4, 2), y=torch.ones(4))
    dest = source.clone()
    keys = ["obs0", "obs1", ("nested", "x"), ("nested", "y")]
    benchmark(dest.update_, source, keys_to_update=keys)


@pytest.mark.parametrize("n", [64, 4096])
def test_copy__row_flat(benchmark, n):
    # rsl_rl's rollout storage write: storage[step].copy_(obs) (#2859)
    obs = TensorDict(
        {"policy": torch.randn(n, 48), "critic": torch.randn(n, 60)}, [n], device="cpu"
    )
    storage = TensorDict(
        {key: torch.zeros(24, *val.shape) for key, val in obs.items()},
        [24, n],
        device="cpu",
    )
    benchmark(lambda: storage[3].copy_(obs))


@pytest.mark.parametrize("n", [16, 256])
@pytest.mark.parametrize("source_type", ["dict", "td", "kwargs"])
@pytest.mark.parametrize("nested", [False, True])
def test_update_tensor_leaves(benchmark, n, source_type, nested):
    source = {f"f{i}": torch.ones(32, 8) for i in range(n)}
    if nested:
        items = list(source.items())
        source = {f"g{i}": dict(items[i : i + 4]) for i in range(0, n, 4)}
    td = TensorDict(source, [32], device="cpu").clone()
    if source_type == "kwargs":
        benchmark(td.update, **source)
    else:
        if source_type == "td":
            source = TensorDict(source, [32], device="cpu")
        benchmark(td.update, source)


@pytest.mark.parametrize("batch_size", [(), (32,)])
@pytest.mark.parametrize("device", [None, "cpu"])
@pytest.mark.parametrize("nested", [False, True])
def test_set_tensor_leaf(benchmark, batch_size, device, nested):
    value = torch.ones(32, 8)
    td = TensorDict({}, batch_size=batch_size, device=device)
    key = ("child", "x") if nested else "x"
    td.set(key, value)
    benchmark(td.set, key, value)


@pytest.mark.parametrize("batch_size", [(), (32,)])
@pytest.mark.parametrize("device", [None, "cpu"])
@pytest.mark.parametrize("nested", [False, True])
def test_set_tensor_leaf_inplace(benchmark, batch_size, device, nested):
    value = torch.ones(32, 8)
    key = ("child", "x") if nested else "x"
    td = TensorDict(
        {key: torch.zeros_like(value)}, batch_size=batch_size, device=device
    )
    storage = td[key].data_ptr()
    benchmark(td.set_, key, value)
    assert td[key].data_ptr() == storage != value.data_ptr()
    torch.testing.assert_close(td[key], value)


def test_set_nested(benchmark, td, b):
    def exec_set_nested():
        tdc = td.clone()
        tdc["b", "b1"] = b

    benchmark(exec_set_nested)


def test_set_nested_new(benchmark, td, c):
    def exec_set_nested_new():
        tdc = td.clone()
        tdc["c", "c", "c"] = c

    benchmark(exec_set_nested_new)


_KEYS = {
    "str": "x",
    "tuple": ("a", "b", "c"),
    "nested_tuple": ("next", ("agents", "reward")),
}


@pytest.mark.parametrize("kind", list(_KEYS))
def test_unravel_key(benchmark, kind):
    benchmark(unravel_key, _KEYS[kind])


@pytest.mark.parametrize("kind", ["str", "tuple", "mixed"])
def test_unravel_key_list(benchmark, kind):
    keys = {
        "str": ["a", "b", "c"],
        "tuple": [("a", "b"), ("a", "c"), ("next", "reward")],
        "mixed": list(_KEYS.values()),
    }[kind]
    benchmark(unravel_key_list, keys)


@pytest.mark.parametrize("kind", list(_KEYS))
def test_unravel_key_to_tuple(benchmark, kind):
    benchmark(_unravel_key_to_tuple, _KEYS[kind])


@pytest.mark.parametrize("kind", list(_KEYS))
def test_get_by_key(benchmark, kind):
    value = torch.zeros(3)
    td = TensorDict(
        {
            "x": value,
            ("a", "b", "c"): value,
            ("next", "agents", "reward"): value,
        },
        batch_size=[3],
    )
    benchmark(td.get, _KEYS[kind])


@pytest.mark.parametrize("key", ["x", "sub", "text", ("sub", "y")])
def test_getitem_by_key(benchmark, key):
    td = TensorDict(
        x=torch.zeros(3),
        sub=TensorDict(y=torch.zeros(3), batch_size=[3]),
        batch_size=[3],
    )
    td.set_non_tensor("text", "value")
    benchmark(td.__getitem__, key)


@pytest.mark.parametrize("key", [("nest", "c"), ("nest", "zz")], ids=["hit", "miss"])
def test_get_nested_with_default(benchmark, key):
    # reading an optional nested entry, such as a cached value
    td = TensorDict({"a": torch.zeros(3), "nest": {"c": torch.zeros(3)}}, [3])
    benchmark(td.get, key, None)


def _rl_step_td(batch, features):
    # 20 leaves: 9 at the top, 6 under "next", 4 under "stats", 1 deeper
    entries = {f"x{i}": torch.zeros(batch, features) for i in range(8)}
    entries["obs"] = torch.zeros(batch, features)
    entries["next"] = {f"y{i}": torch.zeros(batch, features) for i in range(5)}
    entries["next"]["obs"] = torch.zeros(batch, features)
    entries["stats"] = {f"z{i}": torch.zeros(batch, 1) for i in range(4)}
    entries["stats"]["deep"] = {"w": torch.zeros(batch, features)}
    return TensorDict(entries, batch_size=[batch])


@pytest.mark.parametrize("size", ["rl_step", "large"])
@pytest.mark.parametrize(
    "key",
    [("next", "obs"), ("stats", "deep", "w"), ("stats", "deep")],
    ids=["nested", "deep", "sub_td"],
)
def test_lazy_stack_get_nested(benchmark, size, key):
    # a nested read from a lazy stack of 8 tensordicts
    batch, features = {"rl_step": (32, 4), "large": (4096, 64)}[size]
    td = LazyStackedTensorDict.lazy_stack(
        [_rl_step_td(batch, features) for _ in range(8)], 0
    )
    benchmark(td.get, key)


@pytest.mark.parametrize("members", [4, 32])
def test_lazy_stack_get_leaf(benchmark, members):
    # a top-level leaf read from a lazy stack
    td = LazyStackedTensorDict.lazy_stack(
        [_rl_step_td(32, 4) for _ in range(members)], 0
    )
    benchmark(td.get, "obs")


@pytest.mark.parametrize("op", ["update", "add", "lerp_"])
def test_lazy_stack_with_lazy_stack(benchmark, op):
    # a call with another lazy stack, small enough that its checks count
    td, other = (
        LazyStackedTensorDict.lazy_stack(
            [TensorDict(a=torch.randn(32, 4), batch_size=[32]) for _ in range(2)]
        )
        for _ in range(2)
    )
    args = (0.5,) if op == "lerp_" else ()
    benchmark(getattr(td, op), other, *args)


@pytest.mark.parametrize("members", [8, 256])
@pytest.mark.parametrize("op", ["build", "slice"])
def test_lazy_stack_build_slice(benchmark, op, members):
    # building a lazy stack of tensordicts, and slicing one
    tds = [_rl_step_td(32, 4) for _ in range(members)]
    if op == "build":
        benchmark(LazyStackedTensorDict.lazy_stack, tds, 0)
    else:
        benchmark(LazyStackedTensorDict.lazy_stack(tds, 0).__getitem__, slice(1, None))


def test_select(benchmark, td, c):
    def exec_select():
        tdc = td.clone()
        tdc["c", "c", "c"] = c
        tdc.select("a", "z", ("c", "c", "c"), strict=False)

    benchmark(exec_select)


def test_select_nested(benchmark):
    td = big_nested_td()[0][0]
    key = list(td.keys(True, True))[-1]

    def func():
        td.select(key)

    benchmark(func)


def test_exclude_nested(benchmark):
    td = big_nested_td()[0][0]
    key = list(td.keys(True, True))[-1]

    def func():
        td.exclude(key)

    benchmark(func)


@pytest.mark.parametrize("op", ["exclude", "select", "step"])
def test_exclude_select_update_step(benchmark, op):
    # One env step of a nested (multi-agent style) env turned into the next
    # root, as TorchRL's step_mdp does (#2558).
    def leaf(dtype=torch.float32):
        return torch.zeros(3, 1, dtype=dtype)

    td = TensorDict(
        data=TensorDict(
            states=leaf(torch.int32),
            action=leaf(),
            done=leaf(torch.bool),
            terminated=leaf(torch.bool),
            batch_size=[3],
        ),
        next=TensorDict(
            data=TensorDict(
                states=leaf(torch.int32),
                done=leaf(torch.bool),
                terminated=leaf(torch.bool),
                reward=leaf(),
                batch_size=[3],
            )
        ),
    )
    excl = [
        ("next",),
        ("data", "done"),
        ("data", "terminated"),
        ("data", "_reset"),
        ("data", "reward"),
    ]
    keep = [("data", "states"), ("data", "done"), ("data", "terminated")]
    nxt = td.get("next")
    func = {
        "exclude": lambda: td.exclude(*excl),
        "select": lambda: nxt.select(*keep, strict=False),
        "step": lambda: td.exclude(*excl).update(nxt.select(*keep, strict=False)),
    }[op]
    benchmark(func)


@pytest.mark.parametrize("recurse", [True, False])
def test_empty(benchmark, recurse):
    td = big_nested_td()[0][0]

    def func(recurse=recurse):
        td.empty(recurse=recurse)

    benchmark(func)


def test_to_same_device(benchmark):
    # A device-less env step whose leaves are already on the CPU
    td = TensorDict(
        observation=torch.randn(4),
        action=torch.randn(2),
        done=torch.zeros(1, dtype=torch.bool),
        next=TensorDict(
            observation=torch.randn(4),
            reward=torch.randn(1),
            done=torch.zeros(1, dtype=torch.bool),
            terminated=torch.zeros(1, dtype=torch.bool),
        ),
        collector=TensorDict(traj_ids=torch.zeros((), dtype=torch.long)),
    )
    benchmark(td.to, "cpu")


def test_to_dtype_nested(benchmark):
    # A device-less mesh-like tree cast to double, as PhysicsNeMo's Mesh.to
    td = TensorDict(
        points=torch.randn(64, 3),
        cells=torch.randn(32, 3),
        point_data=TensorDict(t=torch.randn(64)),
        cell_data=TensorDict(p=torch.randn(32)),
    )
    benchmark(td.to, torch.float64)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.device_count(), reason="No cuda device")
def test_to(benchmark, td):
    benchmark(td.to, "cuda:0")


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.device_count(), reason="No cuda device")
def test_to_nonblocking(benchmark, td):
    benchmark(td.to, "cuda:0", non_blocking=True)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.device_count(), reason="No cuda device")
def test_to_non_blocking_pin(benchmark, td):
    benchmark(td.to, "cuda:0", non_blocking_pin=True)


def main():
    # creation
    td = TensorDict({}, [3, 4])

    # creation empty
    a = torch.zeros(3, 4, 5)
    b = torch.zeros(3, 4, 5)
    td = TensorDict({"a": a, "b": b}, [3, 4])

    # creation nested 1
    a = torch.zeros(3, 4, 5)
    b = torch.zeros(3, 4, 5)
    td = TensorDict({"a": a, ("b", "b1"): b}, [3, 4])

    # creation nested 2
    a = torch.zeros(3, 4, 5)
    b = torch.zeros(3, 4, 5)
    td = TensorDict({"a": a, "b": {"b1": b}}, [3, 4])

    # clone
    a = torch.zeros(3, 4, 5)
    b = torch.zeros(3, 4, 5)
    td = TensorDict({"a": a, "b": {"b1": b}}, [3, 4])
    tdc = td.clone()

    # __setitem__
    a = torch.zeros(3, 4, 5)
    b = torch.zeros(3, 4, 5)
    c = torch.zeros(3, 4, 5)
    td = TensorDict({"a": a, "b": {"b1": b}}, [3, 4])
    tdc = td.clone()
    tdc["c"] = c

    # set
    c = torch.zeros(3, 4, 5)
    td = TensorDict({"a": a, "b": {"b1": b}}, [3, 4])
    tdc = td.clone()
    tdc.set("c", c)

    # set shared
    a = torch.zeros(3, 4, 5)
    b = torch.zeros(3, 4, 5)
    td = TensorDict({"a": a, "b": {"b1": b}}, [3, 4])
    tdc = td.clone()
    tdc.share_memory_()

    # update
    a = torch.zeros(3, 4, 5)
    b = torch.zeros(3, 4, 5)
    td = TensorDict({"a": a, "b": b}, [3, 4])
    td2 = td.clone()
    tdc = td.clone()
    tdc.update(td2)

    # update nested
    a = torch.zeros(3, 4, 5)
    b = torch.zeros(3, 4, 5)
    td = TensorDict({"a": a, "b": {"b1": b}}, [3, 4])
    td2 = td.clone()
    tdc = td.clone()
    tdc.update(td2)

    # set nested
    a = torch.zeros(3, 4, 5)
    b = torch.zeros(3, 4, 5)
    td = TensorDict({"a": a, "b": {"b1": b}}, [3, 4])
    tdc = td.clone()
    tdc["b", "b1"] = b

    # set nested new
    a = torch.zeros(3, 4, 5)
    b = torch.zeros(3, 4, 5)
    c = torch.zeros(3, 4, 5)
    td = TensorDict({"a": a, "b": {"b1": b}}, [3, 4])
    tdc = td.clone()
    tdc["c", "c", "c"] = c

    # select
    a = torch.zeros(3, 4, 5)
    b = torch.zeros(3, 4, 5)
    c = torch.zeros(3, 4, 5)
    td = TensorDict({"a": a, "b": {"b1": b}}, [3, 4])
    tdc = td.clone()
    tdc["c", "c", "c"] = c


def test_unbind_speed(benchmark):
    (td,), _ = big_nested_td()
    benchmark(lambda td: td.unbind(0), td)


def test_unbind_speed_stack0(benchmark):
    (td,), _ = big_nested_stacked_td()
    benchmark(lambda td: td.unbind(0), td)


def test_unbind_speed_stack1(benchmark):
    (td,), _ = big_nested_stacked_td()
    benchmark(lambda td: td.unbind(1), td)


@pytest.mark.parametrize("rows,features", [(32, 4), (4096, 64)], ids=["step", "large"])
def test_unbind_nested(benchmark, rows, features):
    # a batch of RL steps split into rows: 20 leaves in 4 nested nodes
    def r(*shape):
        return torch.randn(rows, *shape)

    td = TensorDict(
        {
            **{f"x{i}": r(features) for i in range(9)},
            "next": {f"y{i}": r(features) for i in range(6)},
            "stats": {**{f"z{i}": r(1) for i in range(4)}, "deep": {"w": r(features)}},
        },
        batch_size=[rows],
    )
    benchmark(lambda td: td.unbind(0), td)


def test_stack_nested(benchmark):
    td = big_nested_td()[0][0]
    benchmark(torch.stack, [td] * 4, 0)


def test_stack_rollout_steps(benchmark):
    # a rollout stacks one flat tensordict per step
    n = 64
    tds = [
        TensorDict(
            obs=torch.randn(n, 48),
            done=torch.zeros(n, dtype=torch.bool),
            value=torch.randn(n),
            action=torch.randn(n, 12),
            logprob=torch.randn(n),
            reward=torch.randn(n),
            batch_size=[n],
        )
        for _ in range(24)
    ]
    benchmark(torch.stack, tds, 0)


@pytest.mark.parametrize("return_mask", [False, True])
def test_pad_sequence(benchmark, return_mask):
    # many samples of a few rows, such as the atoms of molecules
    tds = [
        TensorDict(pos=torch.randn(n, 3), mass=torch.randn(n), species=torch.arange(n))
        for n in (8 + i * 7 % 33 for i in range(1024))
    ]
    benchmark(pad_sequence, tds, return_mask=return_mask)


class _Atoms(TensorClass):
    pos: torch.Tensor
    mass: torch.Tensor


class _Crystal(TensorClass):
    atoms: Packed[_Atoms]
    cell: torch.Tensor


@pytest.mark.parametrize(
    "op", ["stack", "index", "unbind", "per_row", "segment_reduce"]
)
def test_packed(benchmark, op, monkeypatch):
    # The first entry of a process turns on the checks for Packed entries in every
    # tensordict: the benchmarks after this one run without them, as on main
    monkeypatch.setattr(td_base, "_PACKED", td_base._PACKED)
    samples = [
        _Crystal(
            Packed(_Atoms(torch.randn(n, 3), torch.rand(n), batch_size=[n])),
            torch.eye(3),
            batch_size=[],
        )
        for n in (8 + i * 7 % 33 for i in range(1024))
    ]
    batch, index = torch.stack(samples), torch.arange(0, 1024, 2)
    ops = {
        "stack": lambda: torch.stack(samples),
        "index": lambda: batch[index],
        "unbind": lambda: batch.unbind(0),
        "per_row": lambda: batch.atoms.per_row(batch.cell),
        "segment_reduce": lambda: batch.atoms.segment_reduce(batch.atoms.rows.pos),
    }
    benchmark(ops[op])


def test_cat_nested(benchmark):
    td = big_nested_td()[0][0]
    benchmark(torch.cat, [td] * 4, 0)


@pytest.mark.parametrize("op", ["pack", "unpack"])
def test_pack_nested(benchmark, op):
    td = TensorDict(
        {
            "a": torch.randn(64, 3),
            "b": torch.randn(64),
            "n": {"c": torch.randn(64, 3, 3)},
        },
        [64],
    )
    flat, layout = td.pack()
    if op == "pack":
        benchmark(td.pack)
    else:
        benchmark(layout.unpack, flat)


def test_apply_nested(benchmark):
    td = big_nested_td()[0][0]
    benchmark(td.apply, lambda x: x)


@pytest.mark.parametrize("batch,features", [(32, 4), (4096, 64)])
def test_apply_rl_step(benchmark, batch, features):
    # a TorchRL step: 20 leaves in 4 nested nodes (#3460)
    td = TensorDict(
        {
            **{f"x{i}": torch.randn(batch, features) for i in range(9)},
            "next": {f"y{i}": torch.randn(batch, features) for i in range(6)},
            "stats": {
                **{f"z{i}": torch.randn(batch, 1) for i in range(4)},
                "deep": {"w": torch.randn(batch, features)},
            },
        },
        batch_size=[batch],
    )
    benchmark(td.apply, lambda x: x * 2)


def test_apply_filter_none(benchmark):
    # fn returns None for most leaves, which apply leaves out (#3460)
    td = TensorDict(
        {f"x{i}": torch.randn(32, 4 if i % 4 else 1) for i in range(20)},
        batch_size=[32],
    )
    benchmark(td.apply, lambda x: x if x.shape[-1] == 1 else None)


@pytest.mark.parametrize("safe", [True, False])
def test_pad_nested(benchmark, safe):
    # a TorchRL transition, padded to a common length as split_trajectories does
    td = TensorDict(
        {
            "observation": torch.randn(48, 17),
            "action": torch.randn(48, 6),
            "done": torch.zeros(48, 1, dtype=torch.bool),
            "collector": {"traj_ids": torch.zeros(48, dtype=torch.long)},
            "next": {
                "observation": torch.randn(48, 17),
                "reward": torch.randn(48, 1),
                "done": torch.zeros(48, 1, dtype=torch.bool),
            },
        },
        [48],
    )
    benchmark(pad, td, [0, 16], safe=safe)


@pytest.mark.parametrize("op", ["neg", "mul_scalar", "add"])
def test_pointwise_nested(benchmark, op):
    td = TensorDict(
        {"a": torch.randn(8, 3), "b": torch.randn(8), "n": {"c": torch.randn(8, 4)}},
        [8],
    )
    fn = {
        "neg": lambda td: -td,
        "mul_scalar": lambda td: td * 2.0,
        "add": lambda td: td + td,
    }[op]
    benchmark(fn, td)


def test_where_nested(benchmark):
    # two RL steps merged by a mask over the rows, as in a partial reset: 20
    # leaves of two shapes in two levels
    def level():
        obs = {f"obs{i}": torch.randn(32, 4) for i in range(8)}
        return {**obs, "reward": torch.randn(32, 1), "value": torch.randn(32, 1)}

    td, other = (
        TensorDict({**level(), "next": level()}, batch_size=[32]) for _ in range(2)
    )
    mask = torch.rand(32) < 0.5
    benchmark(td.where, mask, other)


@pytest.mark.parametrize(
    "op", ["reshape", "view_flatten", "unsqueeze", "unbind", "clone", "eq_all"]
)
def test_shape_ops_nested(benchmark, op):
    td = TensorDict(
        {"a": torch.randn(8, 3), "b": torch.randn(8), "n": {"c": torch.randn(8, 4)}},
        [8],
    )
    fn = {
        "reshape": lambda td: td.reshape(2, 4),
        "view_flatten": lambda td: td.view(2, 4).flatten(0, 1),
        "unsqueeze": lambda td: td.unsqueeze(0),
        "unbind": lambda td: td.unbind(0),
        "clone": lambda td: td.clone(),
        "eq_all": lambda td: (td == td).all(),
    }[op]
    benchmark(fn, td)


def test_split(benchmark):
    (td,), _ = big_nested_td(size=(3, 20))
    benchmark(lambda td: td.split(2, dim=1), td)


def test_chunk(benchmark):
    (td,), _ = big_nested_td(size=(3, 20))
    benchmark(lambda td: td.chunk(10, dim=1), td)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda device required")
@pytest.mark.parametrize("op", ["add", "sub"])
def test_add_cuda_scalar_tensor(benchmark, op):
    td = TensorDict(
        {f"k{i}": torch.ones(64, 3, device="cuda") for i in range(10)},
        batch_size=[64],
    )
    t = torch.tensor(0.5, device="cuda")
    benchmark(getattr(td, op), t)


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
