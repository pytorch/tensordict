# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import argparse
import collections
import contextlib
import ctypes
import dataclasses
import faulthandler
import io
import itertools
import json
import math
import operator
import os
import pickle
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import copy as shallow_copy, deepcopy
from dataclasses import dataclass
from multiprocessing.managers import BaseProxy, RemoteError, SyncManager
from multiprocessing.reduction import ForkingPickler
from multiprocessing.sharedctypes import SynchronizedBase
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from tensordict import (
    capture_non_tensor_stack,
    is_leaf_nontensor,
    lazy_stack,
    LazyStackedTensorDict,
    MemoryMappedTensor,
    merge_tensordicts,
    set_capture_non_tensor_stack,
    TensorClass,
    tensorclass,
    TensorDict,
    TensorDictParams,
    UnbatchedTensor,
)
from tensordict.tensorclass import (
    _finish_cut_request,
    _update_shared_nontensor,
    MetaData,
    NonTensorData,
    NonTensorDataBase,
    NonTensorStack,
)
from tensordict.utils import (
    _check_recursive_properties,
    _is_non_tensor,
    _pass_through,
    _pass_through_cls,
    is_non_tensor,
    LinkedList,
    set_list_to_stack,
)
from torch import multiprocessing as mp

if os.getenv("PYTORCH_TEST_FBCODE"):
    IS_FB = True
    from pytorch.tensordict.test._utils_internal import (
        DummyPicklableClass,
        get_available_devices,
        is_npu_available,
        LockContention,
    )
else:
    IS_FB = False
    from _utils_internal import (
        DummyPicklableClass,
        get_available_devices,
        is_npu_available,
        LockContention,
    )


PYTORCH_TEST_FBCODE = os.getenv("PYTORCH_TEST_FBCODE")

_PICKLE_LOAD_EXECUTED = False


def _record_pickle_load():
    global _PICKLE_LOAD_EXECUTED
    _PICKLE_LOAD_EXECUTED = True
    return "loaded"


class _PickleLoadMarker:
    def __reduce__(self):
        return _record_pickle_load, ()


# Capture all warnings
pytestmark = [
    pytest.mark.filterwarnings("error"),
    pytest.mark.filterwarnings(
        "ignore:There is a performance drop because we have not yet implemented the batching rule"
    ),
    pytest.mark.filterwarnings(
        "ignore:A destination should be provided when cloning a PersistentTensorDict"
    ),
    pytest.mark.filterwarnings(
        "ignore:Replacing an array with another one is inefficient"
    ),
    pytest.mark.filterwarnings(
        "ignore:Indexing an h5py.Dataset object with a boolean mask that needs broadcasting does not work directly"
    ),
    pytest.mark.filterwarnings(
        "ignore:The PyTorch API of nested tensors is in prototype"
    ),
    pytest.mark.filterwarnings(
        "ignore:Lazy modules are a new feature under heavy development so changes to the API or functionality"
    ),
    pytest.mark.filterwarnings(
        "ignore:No PYTORCH_KERNEL_CACHE_PATH or HOME environment variable set"
    ),
    pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning"),
]

mp_ctx = "spawn"


class _Data(TensorClass):
    data: Any


class _Rows(TensorClass):
    x: torch.Tensor
    s: Any


class _Named(TensorClass):
    x: torch.Tensor
    name: Any


class _NeedsExtra(NonTensorData["skip_post_init_on_rebuild"]):
    extra: Any = None

    def __post_init__(self):
        super().__post_init__()
        if self.extra is None:
            raise ValueError("extra is missing")
        object.__setattr__(self, "not_a_field", 1)


@tensorclass
class _NonTensorDataWithExtra(NonTensorData):
    extra: Any = None


class TestNonTensorData:
    @tensorclass
    class SomeTensorClass:
        a: str
        b: torch.Tensor

    @pytest.fixture
    def non_tensor_data(self):
        return TensorDict(
            {
                "1": 1,
                "nested": {
                    "int": NonTensorData(3, batch_size=[]),
                    "str": NonTensorData("a string!", batch_size=[]),
                    "bool": NonTensorData(True, batch_size=[]),
                },
            },
            batch_size=[],
        )

    @set_capture_non_tensor_stack(False)
    def test_consolidate_nested(self):
        import pickle

        td = TensorDict(
            a=TensorDict(b=self.SomeTensorClass(a="a string!", b=torch.randn(10))),
            c=TensorDict(d=NonTensorData("another string!")),
        )
        td = lazy_stack([td.clone(), td.clone()])
        td = lazy_stack([td.clone(), td.clone()], -1)

        tdc = td.consolidate()

        assert (tdc == td).all()

        tdr = pickle.loads(pickle.dumps(td))
        assert (tdr == td).all()

        tdcr = pickle.loads(pickle.dumps(tdc))
        assert (tdcr == td).all()

    @pytest.mark.parametrize("canonical", [False, True])
    def test_contiguous_preserves_nontensor_stack(self, canonical):
        # Regression test: contiguous() used to materialize NonTensorStack
        # entries into empty TensorDicts, silently dropping the data.
        tds = [
            TensorDict(query=NonTensorData(f"abc{i}"), x=torch.zeros(()))
            for i in range(3)
        ]
        ls = lazy_stack(tds)
        assert isinstance(ls.get("query"), NonTensorStack)

        c = ls.contiguous(canonical=canonical)
        assert not isinstance(c, LazyStackedTensorDict)
        query = c.get("query")
        assert isinstance(query, NonTensorStack)
        assert query.tolist() == ["abc0", "abc1", "abc2"]
        # indexing round-trip
        for i in range(3):
            assert c[i]["query"] == f"abc{i}"

        # a NonTensorStack is its own contiguous form
        stack = NonTensorStack("a", "b")
        assert stack.contiguous(canonical=canonical) is stack

        # nested case
        ls_nested = lazy_stack(
            [
                TensorDict(sub=TensorDict(q=NonTensorData(f"s{i}"), y=torch.ones(2)))
                for i in range(2)
            ]
        )
        c_nested = ls_nested.contiguous(canonical=canonical)
        assert c_nested["sub", "q"] == ["s0", "s1"]

    @pytest.mark.parametrize(
        "container",
        ["stack", "stack_dim1", "dense", "dense_dim1", "lazy", "lazy_dim1"],
    )
    @pytest.mark.parametrize(
        "op",
        [
            lambda x: x.flip(1),
            lambda x: torch.flip(x, [0, 1]),
            lambda x: x.roll(1, 1),
            lambda x: torch.rot90(x, 1, [0, 1]),
            lambda x: x.narrow(1, 1, 2),
            lambda x: torch.tile(x, (2, 1)),
            lambda x: x.broadcast_to((2, 2, 3)),
            lambda x: x.reshape(3, 2),
            lambda x: torch.reshape(x, (3, 2)),
        ],
        ids=[
            "flip",
            "torch.flip",
            "roll",
            "rot90",
            "narrow",
            "tile",
            "broadcast_to",
            "reshape",
            "torch.reshape",
        ],
    )
    def test_shape_ops_preserve_non_tensor_values(self, op, container):
        values = [[0, 1, 2], [3, 4, 5]]
        # stacking the columns along dim=1 yields the same values but a stack
        # whose stack_dim is not the first dimension
        columns = [list(col) for col in zip(*values)]
        expected = op(torch.tensor(values))
        if container == "stack":
            result = op(NonTensorStack.from_list(values))
            assert isinstance(result, NonTensorStack)
            assert result.tolist() == expected.tolist()
            return
        if container == "stack_dim1":
            stack = torch.stack(
                [NonTensorStack.from_list(col) for col in columns], dim=1
            )
            assert stack.stack_dim == 1
            result = op(stack)
            assert isinstance(result, NonTensorStack)
            assert result.tolist() == expected.tolist()
            return
        if container == "lazy":
            td = lazy_stack(
                [
                    TensorDict(
                        query=NonTensorStack.from_list(row),
                        x=torch.tensor(row),
                        batch_size=[3],
                    )
                    for row in values
                ]
            )
        elif container in ("dense_dim1", "lazy_dim1"):
            stack_fn = lazy_stack if container == "lazy_dim1" else torch.stack
            td = stack_fn(
                [
                    TensorDict(
                        query=NonTensorStack.from_list(col),
                        x=torch.tensor(col),
                        batch_size=[2],
                    )
                    for col in columns
                ],
                dim=1,
            )
            assert td.get("query").stack_dim == 1
        else:
            td = TensorDict(
                query=NonTensorStack.from_list(values),
                x=torch.tensor(values),
                batch_size=[2, 3],
            )
        result = op(td)
        assert isinstance(result.get("query"), NonTensorStack)
        assert result.get("query").tolist() == expected.tolist()
        assert (result.get("x") == expected).all()

    def test_shape_ops_non_tensor_stack_semantics(self):
        stack = NonTensorStack("walk", "jump", "stand")
        # flip copies the entries, as it copies tensors
        flipped = stack.flip(0)
        flipped[0] = "hop"
        assert flipped.tolist() == ["hop", "jump", "walk"]
        assert stack.tolist() == ["walk", "jump", "stand"]
        # narrow is a slice, so the entries are shared like a view
        narrowed = stack.narrow(0, -2, 2)
        narrowed[0] = "hop"
        assert stack.tolist() == ["walk", "hop", "stand"]
        with pytest.raises(RuntimeError, match="exceeds dimension size"):
            stack.narrow(0, 2, 2)

        # an in-place roll moves the non-tensor entries along with the tensors
        td = TensorDict(
            query=NonTensorStack("a", "b", "c"), x=torch.arange(3), batch_size=[3]
        )
        assert td.roll(1, 0, inplace=True) is td
        assert td.get("query").tolist() == ["c", "a", "b"]
        assert td.get("x").tolist() == [2, 0, 1]
        # the same when the stack dim of the entries is not the first one
        td = torch.stack(
            [
                TensorDict(
                    query=NonTensorStack("a", "b"),
                    x=torch.tensor([0, 1]),
                    batch_size=[2],
                ),
                TensorDict(
                    query=NonTensorStack("c", "d"),
                    x=torch.tensor([2, 3]),
                    batch_size=[2],
                ),
            ],
            dim=1,
        )
        assert td.get("query").stack_dim == 1
        assert td.roll(1, 0, inplace=True) is td
        assert td.get("query").tolist() == [["b", "d"], ["a", "c"]]
        assert td.get("x").tolist() == [[1, 3], [0, 2]]
        # and in a nested td with an extra batch dim, when the flattened batch
        # is rolled
        td = TensorDict(
            nested=TensorDict(
                query=NonTensorStack.from_list([["a", "b"], ["c", "d"], ["e", "f"]]),
                x=torch.arange(6).view(3, 2),
                batch_size=[3, 2],
            ),
            batch_size=[3],
        )
        assert td.roll(1, inplace=True) is td
        assert td.get(("nested", "query")).tolist() == [
            ["e", "f"],
            ["a", "b"],
            ["c", "d"],
        ]
        assert td.get(("nested", "x")).tolist() == [[4, 5], [0, 1], [2, 3]]

        grid = NonTensorStack.from_list([["a", "b", "c"], ["d", "e", "f"]])
        assert grid.reshape(2, 3) is grid
        assert grid.reshape(6, 1).tolist() == [["a"], ["b"], ["c"], ["d"], ["e"], ["f"]]
        with pytest.raises(
            RuntimeError, match=r"invalid shape \[4, 2\] for a batch of 6"
        ):
            grid.reshape(4, 2)

    def test_non_tensor_stack_shape_op_types(self):
        values = [["a", "b", "c"], ["d", "e", "f"]]
        ref = np.array(values, dtype=object)
        calls = {
            "flip": (lambda x: x.flip(1), lambda a: np.flip(a, 1)),
            "roll": (lambda x: x.roll(1, 1), lambda a: np.roll(a, 1, 1)),
            "roll()": (lambda x: x.roll(1), lambda a: np.roll(a, 1)),
            "rot90": (lambda x: x.rot90(1, (0, 1)), lambda a: np.rot90(a, 1, (0, 1))),
            "tile": (lambda x: x.tile((2, 1)), lambda a: np.tile(a, (2, 1))),
            "narrow": (lambda x: x.narrow(1, 1, 2), lambda a: a[:, 1:3]),
            "broadcast_to": (
                lambda x: x.broadcast_to((2, 2, 3)),
                lambda a: np.broadcast_to(a, (2, 2, 3)),
            ),
            "expand": (
                lambda x: x.expand(2, 2, 3),
                lambda a: np.broadcast_to(a, (2, 2, 3)),
            ),
            "reshape(3, 2)": (lambda x: x.reshape(3, 2), lambda a: a.reshape(3, 2)),
            "reshape(6)": (lambda x: x.reshape(6), lambda a: a.reshape(6)),
            "reshape(2, 3, 1)": (
                lambda x: x.reshape(2, 3, 1),
                lambda a: a.reshape(2, 3, 1),
            ),
        }
        for name, (call, ref_call) in calls.items():
            stack = NonTensorStack.from_list(values)
            out = call(stack)
            assert isinstance(out, NonTensorStack), name
            assert out.tolist() == ref_call(ref).tolist(), name
            assert stack.tolist() == values, name

        # narrow and a reshape that regroups the stack share the entries;
        # the other ops make new ones, which hold the same data
        def leaves(x):
            if isinstance(x, LazyStackedTensorDict):
                return [leaf for m in x.tensordicts for leaf in leaves(m)]
            return [x]

        stack = NonTensorStack.from_list(values)
        ids = {id(leaf) for leaf in leaves(stack)}
        data_ids = {id(leaf.data) for leaf in leaves(stack)}
        for name, (call, _) in calls.items():
            out = leaves(call(stack))
            shared = sum(id(leaf) in ids for leaf in out)
            regroups = ("narrow", "reshape(6)", "reshape(2, 3, 1)")
            assert shared == (len(out) if name in regroups else 0), name
            assert all(id(leaf.data) in data_ids for leaf in out), name

        # broadcast_to expands the members, as expand does: a locked stack
        # broadcast to its own shape gives a locked stack
        stack = NonTensorStack.from_list(values).lock_()
        assert stack.broadcast_to((-1, -1)).is_locked

    def test_non_tensor_stack_reshape_inplace_raises(self):
        stack = NonTensorStack.from_list([["a", "b", "c"], ["d", "e", "f"]])
        with pytest.raises(
            NotImplementedError,
            match="reshape.inplace=True. is not supported on NonTensorStack",
        ):
            stack.reshape(6, inplace=True)
        assert stack.batch_size == (2, 3)

    def test_non_tensor_stack_lazy_stack_types(self):
        out = NonTensorStack.lazy_stack([NonTensorData("a"), NonTensorData("b")])
        assert type(out) is NonTensorStack
        assert out.tolist() == ["a", "b"]
        out = NonTensorStack.lazy_stack(
            [NonTensorStack("a", "b"), NonTensorStack("c", "d")], 1
        )
        assert type(out) is NonTensorStack
        assert out.tolist() == [["a", "c"], ["b", "d"]]
        out = LazyStackedTensorDict.lazy_stack([NonTensorData("a"), NonTensorData("b")])
        assert type(out) is NonTensorStack
        # tensordicts give a lazy stack, as LazyStackedTensorDict.lazy_stack
        out = NonTensorStack.lazy_stack([TensorDict(), TensorDict()])
        assert type(out) is LazyStackedTensorDict

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize(
        "shape",
        [(1, -1), (1, 0), (2, 0), (0, 1), (3, 0, 1), (2, 3, 0), (1, 0, 3), (-1,)],
    )
    def test_reshape_non_tensor_stack_zero_size(self, shape, stack_dim):
        # A stack with no entries takes the shape torch gives, and tolist()
        # nests like torch's tolist()
        stack = NonTensorStack(
            *[NonTensorData("a", batch_size=[0]) for _ in range(3)],
            stack_dim=stack_dim,
        )
        expected = torch.zeros(stack.batch_size).reshape(shape)
        result = stack.reshape(shape)
        assert isinstance(result, NonTensorStack)
        assert result.batch_size == expected.shape
        assert result.tolist() == expected.tolist()
        assert result.device == stack.device
        assert not result.is_locked
        assert stack.lock_().reshape(shape).is_locked

    @pytest.mark.parametrize(
        "call,shape",
        [
            (lambda x: x.flatten(), (0,)),
            (lambda x: x.unflatten(1, (3, 1)), (0, 3, 1, 0)),
            (lambda x: x.unflatten(0, (2, 0)), (2, 0, 3, 0)),
        ],
        ids=["flatten", "unflatten_3_1", "unflatten_2_0"],
    )
    def test_flatten_unflatten_non_tensor_stack_zero_size(self, call, shape):
        # flatten and unflatten give the stack that reshape gives, locked
        # like the input, which they leave as it is
        def make():
            return NonTensorStack(*[NonTensorStack(batch_size=[0])] * 3, stack_dim=1)

        stack = make()
        assert stack.batch_size == (0, 3, 0)
        out = call(stack)
        expected = make().reshape(shape)
        assert isinstance(out, NonTensorStack)
        assert out.batch_size == expected.batch_size
        assert out.tolist() == expected.tolist()
        assert not out.is_locked
        assert not stack.is_locked
        assert call(make().lock_()).is_locked

    @pytest.mark.parametrize(
        "shape", [(3, 0), (0, 3), (0, 3, 1), (1, 0), (0, 0, 3), (-1, 3)]
    )
    @pytest.mark.parametrize("member", ["stack", "data"])
    def test_view_non_tensor_stack_zero_size(self, shape, member):
        # view gives torch's shape, and the input and result stay unlocked
        def make():
            if member == "stack":
                members = [NonTensorStack(batch_size=[0])] * 3
            else:
                members = [NonTensorData("a", batch_size=[0])] * 3
            return NonTensorStack(*members, stack_dim=1)

        stack = make()
        out = stack.view(shape)
        expected = torch.zeros(stack.batch_size).view(shape)
        assert isinstance(out, NonTensorStack)
        assert out.batch_size == expected.shape
        assert out.tolist() == expected.tolist()
        assert not out.is_locked
        assert not stack.is_locked
        assert make().lock_().view(shape).is_locked

    def test_comparison(self, non_tensor_data):
        non_tensor_data = non_tensor_data.exclude(("nested", "str"))
        assert (non_tensor_data | non_tensor_data).get_non_tensor(("nested", "bool"))
        assert not (non_tensor_data ^ non_tensor_data).get_non_tensor(
            ("nested", "bool")
        )
        assert (non_tensor_data == non_tensor_data).get_non_tensor(("nested", "bool"))
        assert not (non_tensor_data != non_tensor_data).get_non_tensor(
            ("nested", "bool")
        )

    @pytest.mark.parametrize("data_first", [True, False])
    def test_comparison_data_and_stack(self, data_first):
        # A NonTensorData and a NonTensorStack of the same batch size are
        # compared element by element, as two stacks are
        def ordered(data, stack):
            return (data, stack) if data_first else (stack, data)

        data = NonTensorData("a", batch_size=[2])
        lhs, rhs = ordered(data, NonTensorStack("a", "b"))
        assert (lhs == rhs).tolist() == [True, False]
        assert (lhs != rhs).tolist() == [False, True]
        data = NonTensorData("a", batch_size=[2, 2])
        lhs, rhs = ordered(data, NonTensorStack.from_list([["a", "b"], ["a", "a"]]))
        assert (lhs == rhs).tolist() == [[True, False], [True, True]]
        assert (lhs != rhs).tolist() == [[False, True], [False, False]]
        # values that cannot be compared keep the empty result
        data = NonTensorData({"k": np.zeros(2)}, batch_size=[2])
        lhs, rhs = ordered(data, NonTensorStack({"k": np.zeros(2)}, {"k": np.zeros(2)}))
        assert (lhs == rhs).is_empty()
        assert (lhs != rhs).is_empty()

        # so tensordict comparisons see the non-tensor values in either form
        td_data = TensorDict(s=NonTensorData("a", batch_size=[2]), batch_size=[2])
        td_diff = TensorDict(s=NonTensorStack("a", "b"), batch_size=[2])
        td_same = TensorDict(s=NonTensorStack("a", "a"), batch_size=[2])
        lhs, rhs = ordered(td_data, td_diff)
        assert not (lhs == rhs).all()
        assert (lhs != rhs).any()
        lhs, rhs = ordered(td_data, td_same)
        assert (lhs == rhs).all()
        assert not (lhs != rhs).any()
        # with no elements, they stay equal
        lhs, rhs = ordered(td_data[:0], td_diff[:0])
        assert (lhs == rhs).all()
        assert not (lhs != rhs).any()

    @pytest.mark.parametrize("batch_size", [(0,), (0, 3), (2, 0), (2, 0, 3)])
    @pytest.mark.parametrize("op", ["eq", "ne", "lt", "le", "gt", "ge"])
    def test_comparison_stack_no_rows(self, op, batch_size):
        # #4464: raised "items cannot be empty". Without rows, the result has
        # the types that it has with rows
        op = getattr(operator, op)
        rows = torch.zeros([size or 2 for size in batch_size])
        names = np.full(rows.shape, "a", dtype=object).tolist()
        td = TensorDict(
            x=rows,
            name=NonTensorStack.from_list(names),
            batch_size=rows.shape,
            device="cpu",
        )
        none = tuple(slice(size) for size in batch_size)
        empty = td[none].lock_()
        assert empty.batch_size == batch_size
        for other in (None, 1, torch.ones(())):
            result = op(empty, empty if other is None else other)
            expected = op(td, td if other is None else other)[none]
            entry, expected_entry = result.get("name"), expected.get("name")
            assert is_non_tensor(entry) == is_non_tensor(expected_entry)
            assert isinstance(entry, torch.Tensor) == isinstance(
                expected_entry, torch.Tensor
            )
            if isinstance(entry, torch.Tensor):
                assert entry.dtype == torch.bool
            assert entry.shape == result.batch_size == batch_size
            assert entry.device == result.device == torch.device("cpu")
            assert result["x"].shape == batch_size
            assert not result.is_locked
            assert result.all()
            # the result can be compared too
            assert (result == result).all()
        # a stack alone against a number gives a tensordict without keys
        assert op(empty.get("name"), 1).device == torch.device("cpu")

    def test_comparison_stack_no_rows_operands(self):
        # #4464: an operand that broadcasts, and the errors that rows give
        one, empty = NonTensorStack("a"), NonTensorStack()
        for lhs, rhs in ((one, empty), (empty, one)):
            assert (lhs == rhs).shape == (0,)
            assert (lhs != rhs).dtype == torch.bool
        two = NonTensorStack(NonTensorStack(), NonTensorStack())
        assert (empty == two).tolist() == (two == empty).tolist() == [[], []]
        td = TensorDict(s=empty, batch_size=[0])
        other = TensorDict(s=TensorDict(batch_size=[0]), batch_size=[0])
        assert (td == other).get("s").is_empty()
        other["s", "a"] = torch.zeros(0)
        for op in (operator.eq, operator.lt):
            with pytest.raises(KeyError, match="mismatch"):
                op(td, other)

    @pytest.mark.parametrize("dest", ["data", "stack"])
    def test_gather_non_tensor_data_out(self, dest):
        td = TensorDict(x=torch.zeros(2, 3), batch_size=[2, 3])
        td["query"] = NonTensorData("new", batch_size=[2, 3])
        out = TensorDict(x=torch.zeros(2, 3), batch_size=[2, 3])
        if dest == "data":
            out["query"] = NonTensorData("old", batch_size=[2, 3])
        else:
            out["query"] = NonTensorStack.from_list([["old"] * 3] * 2)
        td.gather(1, torch.tensor([[1, 0, 1], [0, 0, 1]]), out=out)
        assert out.get("query").tolist() == [["new"] * 3] * 2

    @pytest.mark.parametrize("dim", [0, 1, -1])
    @pytest.mark.parametrize("layout", ["dense", "lazy", "stack_dim1"])
    @pytest.mark.parametrize("with_out", [False, True])
    def test_gather_preserves_non_tensor_values(self, dim, layout, with_out):
        values = [[0, 1, 2], [3, 4, 5]]
        if dim == 0:
            index = torch.tensor([[1, 0, 1], [0, 0, 1]])
        else:
            index = torch.tensor([[2, 0, 1], [1, 1, 0]])
        expected = torch.gather(torch.tensor(values), dim, index)
        if layout == "lazy":
            td = lazy_stack(
                [
                    TensorDict(
                        query=NonTensorStack.from_list(row),
                        x=torch.tensor(row),
                        batch_size=[3],
                    )
                    for row in values
                ]
            )
        elif layout == "stack_dim1":
            # stacking the columns along dim=1 gives a non-tensor stack
            # whose stack_dim is not the first dimension
            td = torch.stack(
                [
                    TensorDict(
                        query=NonTensorStack.from_list(list(col)),
                        x=torch.tensor(col),
                        batch_size=[2],
                    )
                    for col in zip(*values)
                ],
                dim=1,
            )
            assert td.get("query").stack_dim == 1
        else:
            td = TensorDict(
                query=NonTensorStack.from_list(values),
                x=torch.tensor(values),
                batch_size=[2, 3],
            )
        out = None
        if with_out:
            out = TensorDict(
                query=NonTensorStack.from_list(torch.full_like(expected, -1).tolist()),
                x=torch.full_like(expected, -1),
                batch_size=expected.shape,
            )
            out_query = out.get("query")
        result = td.gather(dim, index, out=out)
        if with_out:
            assert result is out
            # the entries are written into the destination stack, as the
            # tensors are written into the destination storage
            assert result.get("query") is out_query
        assert isinstance(result.get("query"), NonTensorStack)
        assert result.get("query").tolist() == expected.tolist()
        assert (result.get("x") == expected).all()

    @pytest.mark.parametrize("with_out", [False, True])
    def test_gather_non_tensor_stack_copies(self, with_out):
        stack = NonTensorStack("walk", "jump", "stand")
        out = NonTensorStack("", "", "") if with_out else None
        gathered = torch.gather(stack, 0, torch.tensor([1, 0, 0]), out=out)
        if with_out:
            assert gathered is out
        assert gathered.tolist() == ["jump", "walk", "walk"]
        # the gathered entries are copies, as with advanced indexing
        gathered[1] = "hop"
        assert gathered.tolist() == ["jump", "hop", "walk"]
        assert stack.tolist() == ["walk", "jump", "stand"]

    @pytest.mark.parametrize("invalid", [-1, 3])
    def test_gather_non_tensor_stack_invalid_index(self, invalid):
        # torch.gather rejects negative and out-of-range indices
        stack = NonTensorStack.from_list([[0, 1, 2], [3, 4, 5]])
        index = torch.tensor([[invalid, 0, 1], [0, 0, 0]])
        with pytest.raises(RuntimeError, match="out of bounds"):
            torch.gather(stack, 1, index)

    def test_gather_non_tensor_stack_smaller_index(self):
        # as with torch.gather, the index may be smaller than the input on the
        # dims that are not gathered
        values = [[0, 1, 2], [3, 4, 5]]
        stack = NonTensorStack.from_list(values)
        for dim, index in ((1, torch.tensor([[2, 0]])), (0, torch.tensor([[1, 0]]))):
            expected = torch.gather(torch.tensor(values), dim, index)
            gathered = torch.gather(stack, dim, index)
            assert gathered.batch_size == expected.shape
            assert gathered.tolist() == expected.tolist()

    @pytest.mark.parametrize("dim", [0, 1, -1])
    @pytest.mark.parametrize("stacked", [(False, False), (False, True), (True, False)])
    @pytest.mark.parametrize("with_out", [False, True])
    def test_cat_preserves_non_tensor_values(self, dim, stacked, with_out):
        items = [
            (
                NonTensorStack.from_list([[value, value + 1], [value + 2, value + 3]])
                if as_stack
                else NonTensorData(value, batch_size=[2, 2])
            )
            for value, as_stack in zip((0, 4), stacked)
        ]
        expected = torch.cat([torch.tensor(item.tolist()) for item in items], dim)
        out = NonTensorStack.from_list(torch.full_like(expected, -1).tolist())
        result = torch.cat(items, dim=dim, out=out if with_out else None)
        if with_out:
            assert result is out
        assert result.batch_size == expected.shape
        assert result.tolist() == expected.tolist()

    def test_cat_non_tensor_data_out(self):
        items = [NonTensorData("value", batch_size=[2])] * 2
        out = NonTensorData("old", batch_size=[4])
        assert torch.cat(items, out=out) is out
        assert out.tolist() == ["value"] * 4

    def test_cat_non_tensor_data_of_equal_tensorclasses(self):
        # A tensorclass defined after tensordict is imported compares like any
        # other accepted class, so equal data stays one NonTensorData.
        @tensorclass
        class Data:
            x: torch.Tensor

        data = Data(x=torch.zeros(3), batch_size=[3])
        items = [
            NonTensorData(data, batch_size=[2]),
            NonTensorData(data.clone(), batch_size=[2]),
        ]
        result = torch.cat(items)
        assert isinstance(result, NonTensorData)
        assert result.batch_size == (4,)
        assert (result.data == data).all()

    def test_cat_pads_nested_non_tensor_values(self):
        batch = lazy_stack(
            [
                TensorDict(
                    observation=torch.tensor([float(index)]),
                    metadata=TensorDict(index=NonTensorData(index)),
                )
                for index in range(2)
            ]
        ).contiguous()
        result = torch.cat([batch, batch[-1:].expand(2)])
        assert result.batch_size == (4,)
        assert result.get(("metadata", "index")).tolist() == [0, 1, 1, 1]
        torch.testing.assert_close(
            result["observation"], torch.tensor([[0.0], [1.0], [1.0], [1.0]])
        )
        assert batch.get(("metadata", "index")).tolist() == [0, 1]

    @pytest.mark.parametrize("cls", [NonTensorData, MetaData])
    @pytest.mark.parametrize("old_names", [None, ["m"]])
    def test_empty_names(self, cls, old_names):
        # empty() applies the names it is given, as TensorDict.empty() does
        x = cls(data="x", batch_size=[2], names=old_names)
        assert x.empty().names == (old_names or [None])
        assert x.empty(batch_size=[2]).names == [None]
        for out in (
            x.empty(names=["n"]),
            x.empty(batch_size=[2], names=["n"]),
            TensorDict(batch_size=[2]).empty(names=["n"]),
        ):
            assert out.names == ["n"]
        out = x.empty(batch_size=[2, 3], names=["n", "o"])
        assert type(out) is cls
        assert out.batch_size == (2, 3)
        assert out.names == ["n", "o"]
        assert out.data == "x"

    def test_expand(self):
        d = NonTensorData(0, batch_size=(3,))
        d_expand = d.expand((2, 3))
        assert d_expand.shape == (2, 3)
        assert d_expand.tolist() == [[0 for _ in range(3)] for _ in range(2)]
        assert isinstance(d_expand, NonTensorStack)
        d = NonTensorData(0, batch_size=(1,))
        d_expand = d.expand((2, 3))
        assert d_expand.shape == (2, 3)
        assert d_expand.tolist() == [[0 for _ in range(3)] for _ in range(2)]
        assert isinstance(d_expand, NonTensorStack)

    def test_expand_nested(self):
        d = TensorDict(foo=NonTensorData(0, batch_size=(3,)), batch_size=(3,))
        d_expand = d.expand((2, 3)).get("foo")
        assert d_expand.shape == (2, 3)
        assert d_expand.tolist() == [[0 for _ in range(3)] for _ in range(2)]
        d = TensorDict(foo=NonTensorData(0, batch_size=(1,)), batch_size=(1,))
        d_expand = d.expand((2, 3)).get("foo")
        assert d_expand.shape == (2, 3)
        assert d_expand.tolist() == [[0 for _ in range(3)] for _ in range(2)]

    def test_expand_minus_one(self):
        # A -1 keeps the size of its dim, as in torch.Tensor.expand
        d = NonTensorData(0, batch_size=(1, 3))
        for shape in [(2, -1, 3), (2, -1, -1), (-1, -1)]:
            assert d.expand(*shape).shape == torch.zeros(1, 3).expand(shape).shape
        assert d.expand(2, -1, 3).tolist() == [[[0, 0, 0]], [[0, 0, 0]]]
        stack = NonTensorStack(
            NonTensorData(0, batch_size=(3,)), NonTensorData(1, batch_size=(3,))
        )
        assert stack.expand(4, -1, -1).tolist() == [[[0] * 3, [1] * 3]] * 4
        assert stack.broadcast_to((4, -1, 3)).shape == (4, 2, 3)

    def test_expand_empty_shape(self):
        # #3551: expanding to a shape with a 0 raised on an empty list in
        # torch.cat or torch.stack
        for batch_size, shape in [
            ((1,), (0,)),
            ((1,), (2, 0)),
            ((1,), (0, 3)),
            ((), (0,)),
            ((), (0, 2)),
            ((2,), (0, 2)),
            ((1, 3), (0, -1)),
            ((0,), (0, 0)),
        ]:
            expected = torch.empty(batch_size).expand(shape)
            d = NonTensorData("v", batch_size=batch_size)
            td = TensorDict(s=d, batch_size=batch_size)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                results = [d.expand(*shape), td.expand(*shape).get("s")]
            for result in results:
                assert isinstance(result, NonTensorData)
                assert result.batch_size == expected.shape
                assert result.tolist() == expected.tolist()
        stack = NonTensorStack(NonTensorData("v"), NonTensorData("v"))
        assert isinstance(stack.expand(0, 2), NonTensorStack)
        assert stack.expand(0, 2).batch_size == (0, 2)
        assert stack.expand(0, 2).tolist() == []

    def test_expand_empty_shape_unchanged(self):
        # #3551: a -1 in a new leading dim still raises, and an empty entry
        # expanded to new dims is still a NonTensorStack
        with pytest.raises(ValueError):
            NonTensorData("v", batch_size=[1]).expand(-1, 0)
        result = NonTensorData("v", batch_size=[0]).expand(2, 0)
        assert isinstance(result, NonTensorStack)
        assert result.batch_size == (2, 0)
        assert result.tolist() == [[], []]

    @pytest.mark.parametrize(
        "batch_size,shape",
        [
            ((0,), (0,)),
            ((0,), (2, 0)),
            ((0, 3), (2, -1, -1)),
            ((2, 0), (3, 2, 0)),
            ((1,), (0,)),
            ((1,), (2, 0)),
            ((1, 3), (0, 3)),
            ((3, 1), (2, 3, 0)),
        ],
    )
    def test_expand_stack_to_no_rows(self, batch_size, shape):
        # #4464: raised "list_of_tensordicts cannot be empty" if the stack has
        # no rows, or if its only row is dropped
        rows = torch.zeros([size or 2 for size in batch_size])
        names = np.full(rows.shape, "a", dtype=object).tolist()
        td = TensorDict(
            x=rows,
            name=NonTensorStack.from_list(names),
            batch_size=rows.shape,
            names=["d0", "d1"][: rows.ndim],
            device="cpu",
        )[tuple(slice(size) for size in batch_size)]
        assert td.batch_size == batch_size
        expected = td.exclude("name").expand(shape)
        result = td.expand(shape)
        assert result.batch_size == expected.batch_size
        assert result.names == expected.names
        entry = result.get("name")
        assert isinstance(entry, NonTensorStack)
        assert entry.batch_size == expected.batch_size
        assert entry.tolist() == expected["x"].tolist()
        assert entry.device == torch.device("cpu")
        assert td.lock_().expand(shape).get("name").is_locked

    def test_expand_stack_no_rows_names(self):
        # #4464: the names stay, as those of a tensordict do
        stack = NonTensorStack(stack_dim=0, batch_size=[2], names=["n"])
        assert stack.expand(3, 0, 2).names == [None, None, "n"]
        # -1 has no meaning for a new dim, as in torch
        for bad in (NonTensorStack("a"), NonTensorStack()):
            with pytest.raises(RuntimeError):
                bad.expand(-1, 0)

    def test_stack_no_rows_vmap_raises(self):
        # #4464: torch.vmap over the rows hides the stack dim. These calls keep
        # their error there, as their results would have a wrong batch size
        rows = NonTensorStack(NonTensorStack("a", "b"), NonTensorStack("c", "d"))
        for stack, fn in (
            (rows[0], lambda u: u.expand(0)),
            (rows[:0, :0], lambda u: u < 1),
            (rows[:0, :0], lambda u: u < u),
        ):
            with pytest.raises(RuntimeError, match="cannot be empty"):
                torch.vmap(fn)(stack)

    def test_expand_rejected_shape_raises(self):
        # The shapes that torch.Tensor.expand rejects raise a RuntimeError, as
        # TensorDict.expand does, since TensorDict 0.17 (#2175)
        d = NonTensorData(0, batch_size=(1, 3))
        for shape in [(2, 4), (3,)]:
            with pytest.raises(RuntimeError, match="Cannot expand a NonTensorData"):
                d.expand(*shape)
        for shape in [(5, 3), (2, 1, 3), (-1, 3), (1, 3), (2, 4, 3)]:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                result = d.expand(*shape)
            assert result.batch_size == torch.zeros(1, 3).expand(shape).shape
            assert result.data == 0
        stack = NonTensorStack(
            *[NonTensorStack(*[NonTensorData(0) for _ in range(5)]) for _ in range(3)]
        )
        with pytest.raises(RuntimeError):
            stack[1] = NonTensorData(1, batch_size=(3,))
        assert stack.tolist() == [[0] * 5, [0] * 5, [0] * 5]

    @pytest.mark.parametrize(
        "in_out", [(None, None), (0, -1), (None, 0), (0, None), (0, 0)]
    )
    def test_flatten_empty(self, in_out):
        ntd = NonTensorData(0, batch_size=())
        assert ntd.shape == ()
        ntdflat = ntd.flatten(in_out[0], in_out[1])
        assert ntdflat.shape == (1,)
        assert ntdflat.tolist() == [0]

    def test_from_list(self):
        nd = NonTensorStack.from_list(
            [[True, "b", torch.randn(())], ["another", 0, NonTensorData("final")]]
        )
        assert isinstance(nd, NonTensorStack)
        assert nd.shape == (2, 3)
        assert nd[0, 0].data
        assert nd[0, 1].data == "b"
        assert isinstance(nd[0, 2].data, torch.Tensor)
        assert nd[1, 0].data == "another"
        assert nd[1, 1].data == 0
        assert nd[1, 2].data == "final"

    @pytest.mark.parametrize("cls", [NonTensorData, MetaData])
    def test_init(self, cls):
        # NonTensorData and MetaData fill _non_tensordict without going
        # through set(): the result must be the one set() gives.
        x = cls(data="x", batch_size=[3], device="cpu", names=["n"], lock=True)
        assert x.data == "x"
        assert x.batch_size == (3,)
        assert x.device == torch.device("cpu")
        assert x.names == ["n"]
        assert x.is_locked
        assert x._non_tensordict == {
            "data": "x",
            "_metadata": None,
            "_is_non_tensor": True,
        }
        assert x._tensordict.is_empty()
        # A NonTensorData value is unwrapped, as set() does.
        assert cls(cls(NonTensorData("y"))).data == "y"
        assert cls("z", {"k": 1})._metadata == {"k": 1}
        assert cls("z", _metadata={"k": 1})._metadata == {"k": 1}
        with pytest.raises(TypeError, match="missing 1 required positional argument"):
            cls()
        with pytest.raises(AttributeError, match="Cannot set the attribute 'foo'"):
            cls(data=1, foo=2)

    def test_is_non_tensor(self):
        from tensordict.tensorclass import is_non_tensor as tc_is_non_tensor

        non_tensors = [
            NonTensorData("a"),
            MetaData("a"),
            NonTensorStack(NonTensorData("a"), NonTensorData("b")),
        ]
        others = [
            torch.zeros(()),
            TensorDict(),
            self.SomeTensorClass(a="a", b=torch.zeros(())),
            "a",
            None,
        ]
        for obj in non_tensors:
            assert tc_is_non_tensor(obj)
            assert is_non_tensor(obj)
        for obj in others:
            assert not tc_is_non_tensor(obj)
            assert not is_non_tensor(obj)

    @pytest.mark.parametrize("memo", ["cold", "warm"])
    def test_is_non_tensor_exact_tensor(self, memo, monkeypatch):
        # An exact torch.Tensor is answered before is_compiling() and the memo;
        # tensor subclasses and other values take the general path.
        class FlaggedTensor(torch.Tensor):
            _is_non_tensor = True

        # value -> (is_non_tensor, _pass_through)
        cases = [
            (torch.zeros(()), False, False),
            (torch.nn.Parameter(torch.zeros(())), False, False),
            (MemoryMappedTensor.from_tensor(torch.zeros(())), False, False),
            (torch.zeros(()).as_subclass(FlaggedTensor), True, True),
            (UnbatchedTensor(torch.zeros(())), False, True),
            (NonTensorData("a"), True, True),
            (TensorDict(), False, False),
            (self.SomeTensorClass(a="a", b=torch.zeros(())), False, False),
            ("a", False, False),
        ]
        if memo == "cold":
            monkeypatch.setattr("tensordict.utils._NON_TENSOR_MEMO", {})
            monkeypatch.setattr("tensordict.utils._PASSTHROUGH_MEMO", {})
        for _ in range(2):
            for value, non_tensor, pass_through in cases:
                assert is_non_tensor(value) is non_tensor
                assert _is_non_tensor(type(value)) is non_tensor
                assert _pass_through(value) is pass_through
                assert _pass_through_cls(type(value)) is pass_through

        def is_compiling():
            raise AssertionError("called is_compiling() for an exact Tensor")

        monkeypatch.setattr("tensordict.utils.is_compiling", is_compiling)
        assert is_non_tensor(torch.zeros(())) is False
        assert _pass_through(torch.zeros(())) is False
        with pytest.raises(AssertionError, match="is_compiling"):
            is_non_tensor(torch.nn.Parameter(torch.zeros(())))

    @set_list_to_stack(True)
    def test_linked_list(self):
        td = TensorDict(a=["foo", "bar"], batch_size=(2,))
        assert isinstance(td["a"], LinkedList)
        td["a"][0] = "baz"
        assert td["a"] == ["baz", "bar"]
        td["a"][:2] = ["baz", "qux"]
        assert td["a"] == ["baz", "qux"]

        result = td["a"]
        assert result._td() is td.get("a")
        result.extend(["baz", "qux"])
        assert result._td() is None

    @set_list_to_stack(True)
    def test_linked_list_from_iterable(self):
        # gh-3162: code that rebuilds a sequence as type(seq)(items), such as
        # Lightning's apply_to_collection, gets a list that is not linked.
        td = TensorDict(a=["foo", "bar"], batch_size=(2,))
        values = td["a"]
        rebuilt = type(values)(item.upper() for item in values)
        assert isinstance(rebuilt, LinkedList)
        assert rebuilt == ["FOO", "BAR"]
        assert rebuilt._td() is None
        rebuilt[0] = "baz"
        assert rebuilt == ["baz", "BAR"]
        assert td["a"] == ["foo", "bar"]
        assert LinkedList() == []

    @set_list_to_stack(True)
    @pytest.mark.parametrize("copy_fn", ["pickle", "deepcopy", "copy"])
    def test_linked_list_copy(self, copy_fn):
        # gh-3182: pickling raised AttributeError on Python 3.10. A copy is an
        # unlinked LinkedList with the same items.
        td = TensorDict(a=["foo", "bar"], batch_size=(2,))
        values = td["a"]
        if copy_fn == "pickle":
            copied = pickle.loads(pickle.dumps(values))
        else:
            copied = {"copy": shallow_copy, "deepcopy": deepcopy}[copy_fn](values)
        assert type(copied) is LinkedList
        assert copied == ["foo", "bar"]
        assert copied._td() is None
        copied[0] = "baz"
        assert copied == ["baz", "bar"]
        assert td["a"] == ["foo", "bar"]

    # #3255
    @pytest.mark.parametrize("cls", [list, LinkedList])
    def test_linked_list_treespec_serialization(self, cls):
        # LinkedList had the serialized name of list, so a saved list spec
        # loaded back as a LinkedList spec.
        pytree = torch.utils._pytree
        spec = pytree.tree_structure(cls([1, 2]))
        loaded = pytree.treespec_loads(pytree.treespec_dumps(spec))
        assert loaded.type is cls
        assert loaded == spec

    # #3255
    def test_export_load_list_input(self):
        class Module(torch.nn.Module):
            def forward(self, xs):
                return xs[0] + xs[1]

        inputs = [torch.ones(2), torch.full((2,), 2.0)]
        program = torch.export.export(Module(), (inputs,))
        buffer = io.BytesIO()
        torch.export.save(program, buffer)
        buffer.seek(0)
        loaded = torch.export.load(buffer).module()
        torch.testing.assert_close(loaded(inputs), Module()(inputs))

    @pytest.mark.parametrize("value", ["b", NonTensorData("b")])
    def test_linked_list_nontensordata_write_raises(self, value):
        # Regression test for #2978: a NonTensorData holds one value, so the
        # write raises with a message that says why, and the list does not
        # change before the write fails.
        data = NonTensorData("a", batch_size=[2])
        values = data.tolist(as_linked_list=True)
        assert isinstance(values, LinkedList)
        with pytest.raises(ValueError, match="holds one value"):
            values[0] = value
        assert values == ["a", "a"]
        assert data.tolist() == ["a", "a"]

    @pytest.mark.parametrize(
        "key,value,error",
        [
            # the list write fails, so the tensordict must not be written
            (slice(0, 2), 5, TypeError),
            # the list write works, the tensordict write fails
            (slice(1, 2), ["x", "y", "z"], RuntimeError),
        ],
    )
    def test_linked_list_failed_write_unchanged(self, key, value, error):
        stack = NonTensorStack("a", "b", "c")
        values = stack.tolist(as_linked_list=True)
        with pytest.raises(error):
            values[key] = value
        assert values == ["a", "b", "c"]
        assert stack.tolist() == ["a", "b", "c"]

    # #4442: each row got all the rows, without an error
    @pytest.mark.parametrize(
        "old,key,rows",
        [
            ([["a", "b"], ["c", "d"]], slice(None), [["A", "B"], ["C", "D"]]),
            # one row, and a batch whose last dim is not its number of rows
            ([["a", "b", "c"], ["d", "e", "f"]], slice(1), [["A", "B", "C"]]),
            ([["a", "b", "c"], ["d", "e", "f"]], slice(None), [["A"] * 3, ["B"] * 3]),
            # a value can be a list
            ([["a", "b"], ["c", "d"]], slice(None), [[["A"], ["B"]], [["C"], 1]]),
            ([["a", "b"], ["c", "d"]], slice(None), [[["A"], ["B"]], [["C"], ["D"]]]),
            ([[["a", "b"]] * 2] * 2, 0, [["A", "B"], ["C", "D"]]),
            ([[["a", "b"]] * 2] * 2, slice(None), [[["A", "B"]] * 2, [["C", "D"]] * 2]),
        ],
    )
    def test_linked_list_nested_rows(self, old, key, rows):
        stack = NonTensorStack.from_list(old)
        td = TensorDict(s=stack, batch_size=stack.batch_size)
        values = td["s"]
        values[key] = rows
        expected = list(old)
        expected[key] = rows
        assert values.tolist() == td["s"].tolist() == expected
        assert td.get("s").batch_size == td.batch_size
        # five rows do not fit: the write raises, and changes nothing
        with pytest.raises(RuntimeError):
            values[key] = [["x"] * 5] * 5
        assert values.tolist() == td["s"].tolist() == expected
        if td.batch_dims == 3:
            # a list with itself as a row is not written
            with pytest.raises(RuntimeError, match="batch size"):
                values[-1] = values
            assert values.tolist() == td["s"].tolist() == expected
        # a tuple is one value for each element, as before
        values[:] = ("v", "w")
        assert td[(-1,) * td.batch_dims]["s"] == ("v", "w")

    @pytest.mark.parametrize(
        "rows",
        [
            ["a", "b", "c"],
            [["a", "b"], ["c", "d"]],
            [["a", "b"], ["c", "d"], ["e", "f"]],
        ],
    )
    def test_linked_list_written_into_itself(self, rows):
        # #4442: the tensordict kept its order, and the list did not
        stack = NonTensorStack.from_list(rows)
        td = TensorDict(s=stack, batch_size=stack.batch_size)
        values = td["s"]
        values[::-1] = values
        assert values.tolist() == td["s"].tolist() == rows[::-1]
        # the list would get longer: the write raises, and changes nothing
        with pytest.raises(RuntimeError):
            values[:1] = values
        assert values.tolist() == td["s"].tolist() == rows[::-1]

    def test_linked_list_rows_without_elements(self):
        # #4442: nothing to write, and the last dim is not known from the rows
        stack = NonTensorStack.from_list([[["a", "b"]], [["c", "d"]]])[:, :0]
        td = TensorDict(s=stack, batch_size=[2, 0, 2])
        values = td["s"]
        values[:] = [[], []]
        assert values.tolist() == [[], []]
        assert td.get("s").batch_size == td.batch_size

    @set_list_to_stack(True)
    @pytest.mark.parametrize(
        "rows,batch_size",
        [
            ([["a"], ["b"]], (2, 1)),
            ([["a"], ["b", "c"]], (2,)),
            ([[{"role": "user"}], [{"role": "user"}, {"role": "bot"}]], (2,)),
        ],
    )
    @pytest.mark.parametrize("batch_dims", [None, 1])
    def test_from_dict_auto_batch_size_list_of_lists(
        self, rows, batch_size, batch_dims
    ):
        # Regression test for #2542: the nested NonTensorStack is not resized,
        # and a ragged dim (-1) does not enter the batch size
        if batch_dims is not None:
            batch_size = batch_size[:batch_dims]
        td = TensorDict.from_dict(
            {"q": rows}, auto_batch_size=True, batch_dims=batch_dims
        )
        assert type(td) is TensorDict
        assert td.batch_size == batch_size
        assert isinstance(td.get("q"), NonTensorStack)
        assert td["q"] == rows
        td = TensorDict(q=rows).auto_batch_size_(batch_dims=batch_dims)
        assert td.batch_size == batch_size

    def test_tensordict_stacks_a_list_of_equal_shaped_tensors(self):
        # One shared shape is a stacked tensor, not a NonTensorStack.
        td = TensorDict({"a": [torch.ones(2), torch.ones(2)]}, batch_size=[2])
        value = td.get("a")
        assert isinstance(value, torch.Tensor)
        assert not isinstance(value, NonTensorStack)
        assert value.shape == (2, 2)
        assert (value == 1).all()

    def test_tensordict_ragged_tensor_list_is_non_tensor_stack(self):
        # Differently shaped tensors cannot be stacked. Each tensor stays the value
        # of one batch element, as NonTensorStack(t0, t1) does, without a copy.
        tensors = [torch.ones(2), torch.ones(3)]
        td = TensorDict({"a": tensors}, batch_size=[2])
        value = td.get("a")
        assert isinstance(value, NonTensorStack)
        assert value.batch_size == torch.Size([2])
        assert value.tolist()[0] is tensors[0]
        assert value.tolist()[1] is tensors[1]
        assert (td[0]["a"] == tensors[0]).all()
        assert (td[1]["a"] == tensors[1]).all()

    @pytest.mark.parametrize("device", [None, "cpu"])
    def test_lazy_stack_ragged_tensor_list_sets_tensors(self, device):
        # A lazy stack writes each tensor of the list into its own member.
        td = lazy_stack(
            [
                TensorDict(x0=torch.zeros(1), device=device),
                TensorDict(x1=torch.zeros(2), device=device),
            ]
        )
        tensors = [torch.ones(2), torch.ones(3)]
        td.set("a", tensors)
        assert td.tensordicts[0]._get_str("a", None) is tensors[0]
        assert td.tensordicts[1]._get_str("a", None) is tensors[1]

    def test_lazy_stack_non_tensor_list_keeps_non_tensor_data(self):
        # A list of NonTensorData is not unwrapped into plain tensors.
        td = lazy_stack([TensorDict(x0=torch.zeros(1)), TensorDict(x1=torch.zeros(2))])
        tensors = [torch.ones(2), torch.ones(3)]
        td.set("a", [NonTensorData(tensors[0]), NonTensorData(tensors[1])])
        for member, tensor in zip(td.tensordicts, tensors):
            value = member._get_str("a", None)
            assert isinstance(value, NonTensorData)
            assert value.data is tensor

    def test_new_empty_nontensorstack(self):
        td = TensorDict(a=NonTensorStack("a", "b").unsqueeze(-1), batch_size=(2,))
        assert isinstance(td.new_empty((4,), empty_lazy=True).get("a"), NonTensorStack)
        assert isinstance(td.new_empty((1,), empty_lazy=True).get("a"), NonTensorStack)

    def test_new_empty_setitem(self):
        td = TensorDict(
            a=TensorDict(
                b=NonTensorStack("a", "b", "c").unsqueeze(-1), batch_size=(3,)
            ),
            batch_size=(3,),
        ).to_lazystack()
        tdz = td.new_zeros((4,), empty_lazy=True)
        tdz[torch.tensor([True, True, False, True])] = td
        assert tdz.get(("a", "b")).tolist() == [["a"], ["b"], ["a"], ["c"]]

    def test_new_empty_setitem_2(self):
        td = TensorDict(
            a=TensorDict(b=NonTensorStack("a"), batch_size=(1,)), batch_size=(1,)
        ).to_lazystack()
        tdz = td.new_zeros((4,), empty_lazy=True)
        td["a", "b"] = "new"
        tdz[torch.tensor([False, False, False, True])] = td
        assert tdz["a", "b"][-1] == "new"

    def test_non_tensor_call(self):
        td0 = TensorDict({"a": 0, "b": 0})
        td1 = TensorDict({"a": 1, "b": 1})
        td_func = TensorDict({"a": lambda x, y: x - y, "b": lambda x, y: x + y})
        td = td0.apply(lambda x, y, func: func(x, y), td1, td_func)
        assert td["a"] == -1
        assert td["b"] == 1

    def test_non_tensor_from_list(self):
        class X(TensorClass):
            non_tensor: str = None

        x = X(batch_size=3)
        x.non_tensor = NonTensorStack.from_list(["a", "b", "c"])
        assert x[0].non_tensor == "a"
        assert x[1].non_tensor == "b"

        x = X(non_tensor=NonTensorStack("a", "b", "c"), batch_size=3)
        assert x[0].non_tensor == "a"
        assert x[1].non_tensor == "b"

    @pytest.mark.parametrize("lazy", [False, True])
    def test_non_tensor_items(self, lazy):
        td = TensorDict(
            a=torch.zeros(3),
            nested=TensorDict(
                b=torch.zeros(3), s=NonTensorData("y", batch_size=[3]), batch_size=[3]
            ),
            s=NonTensorData("x", batch_size=[3]),
            batch_size=[3],
        )
        expected = [["y"] * 3, ["x"] * 3]
        if lazy:
            td = lazy_stack([td, td.clone()])
            expected = [[value] * 2 for value in expected]
        assert [key for key, _ in td.non_tensor_items()] == ["s"]
        # include_nested=True used to raise AttributeError on the tensor leaves
        items = td.non_tensor_items(include_nested=True)
        assert [key for key, _ in items] == [("nested", "s"), "s"]
        assert [val.tolist() for _, val in items] == expected

    def test_nontensor_dict(self, non_tensor_data):
        assert (
            TensorDict.from_dict(non_tensor_data.to_dict(), auto_batch_size=True)
            == non_tensor_data
        ).all()

    def test_nontensor_tensor(self):
        t1 = torch.tensor([1, 2, 3], dtype=torch.float)
        t2 = torch.tensor([1, 2, 3, 4], dtype=torch.float)
        stack = NonTensorStack(NonTensorData(t1), NonTensorData(t2))  # this works fine
        assert all(isinstance(t, torch.Tensor) for t in stack.tolist())
        stack = torch.stack(
            [NonTensorData(t1), NonTensorData(t2)]
        )  # this triggers an exception
        assert all(isinstance(t, torch.Tensor) for t in stack.tolist())

    def test_repeat(self):
        stack = NonTensorStack(
            NonTensorData("a", batch_size=(3,)),
            NonTensorData("b", batch_size=(3,)),
            stack_dim=1,
        )
        assert stack.shape == (3, 2)
        r = stack.repeat(1, 2)
        assert r.shape == (3, 4)
        assert r[0].tolist() == ["a", "b", "a", "b"]
        assert r[:, 0].tolist() == ["a", "a", "a"]
        assert r[:, -1].tolist() == ["b", "b", "b"]

    def test_repeat_interleave(self):
        stack = NonTensorStack(
            NonTensorData("a", batch_size=(3,)),
            NonTensorData("b", batch_size=(3,)),
            stack_dim=1,
        )
        assert stack.shape == (3, 2)
        r = stack.repeat_interleave(3, dim=1)
        assert isinstance(r, NonTensorStack)
        assert r[0].tolist() == ["a", "a", "a", "b", "b", "b"]

    def test_set(self, non_tensor_data):
        non_tensor_data.set(("nested", "another_string"), "another string!")
        assert (
            non_tensor_data.get(("nested", "another_string")).data == "another string!"
        )
        assert (
            non_tensor_data.get_non_tensor(("nested", "another_string"))
            == "another string!"
        )

    @pytest.mark.parametrize(
        "write,key,expected",
        [
            (lambda td: td.__setitem__("a", td["a"]), "a", True),
            (lambda td: td.set("a", 1), "a", 1),
            (lambda td: td.update({"a": 1.5}), "a", 1.5),
            (lambda td: td.set(("nested", "a"), False), ("nested", "a"), False),
            (lambda td: td.set("a", np.bool_(False)), "a", False),
            (lambda td: td.set("a", np.int64(1)), "a", 1),
            (lambda td: td.set("a", np.float32(1.5)), "a", 1.5),
            (lambda td: td.set("a", np.float64(1.5)), "a", 1.5),
        ],
        ids=[
            "setitem",
            "set",
            "update",
            "nested",
            "np-bool",
            "np-int64",
            "np-float32",
            "np-float64",
        ],
    )
    def test_set_scalar_over_non_tensor(self, write, key, expected):
        # A Python or NumPy scalar written over a NonTensorData entry stays
        # NonTensorData (gh-1199)
        td = TensorDict(a=NonTensorData(True), nested=TensorDict(a=NonTensorData(True)))
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            write(td)
        value = td.get(key)
        assert type(value) is NonTensorData
        assert value.data == expected

    @pytest.mark.parametrize(
        "write",
        [
            lambda td: td.set("a", "text"),
            lambda td: td.set("a", torch.tensor(1)),
            lambda td: td.set("a", NonTensorData(1)),
            lambda td: td.set("b", 1),
            lambda td: td.set("c", 1),
            lambda td: td.set("s", 1),
            lambda td: td.update(TensorDict(a=1)),
        ],
        ids=["str", "tensor", "non-tensor", "tensor-entry", "new", "stack", "td"],
    )
    def test_set_over_non_tensor_no_warning(self, write):
        td = TensorDict(
            a=NonTensorData(True), b=torch.zeros(()), s=NonTensorStack("x", "y")
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            write(td)

    @pytest.mark.parametrize(
        "write,batch_size",
        [
            (lambda td: td.set("a", 1), [2]),
            (lambda td: td.set_("a", 1), []),
            (lambda td: td.update_({"a": 1}), []),
            (lambda td: td.lock_().set("a", 1), []),
        ],
        ids=["batched", "set_", "update_", "locked"],
    )
    def test_set_scalar_over_non_tensor_raises_no_warning(self, write, batch_size):
        # These writes raise today: they do not warn
        td = TensorDict(
            a=NonTensorData(True, batch_size=batch_size), batch_size=batch_size
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises((RuntimeError, ValueError)):
                write(td)

    @pytest.mark.parametrize("lazy", [False, True], ids=["dense", "lazy"])
    @pytest.mark.parametrize("index", [(), 1, slice(0, 2)], ids=str)
    @pytest.mark.parametrize(
        "value",
        [[1, 2], 1, True, 1.5, np.bool_(True), np.int64(1), np.float32(1.5)],
        ids=lambda value: type(value).__name__,
    )
    def test_set_at_cast_over_non_tensor(self, value, index, lazy):
        # set_at_ stores a list or a scalar written into a non-tensor entry
        # as non-tensor data (gh-2522)
        td = TensorDict(a=NonTensorData("s", batch_size=[3]), batch_size=[3])
        if lazy:
            td = lazy_stack(td.unbind(0))
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            td.set_at_("a", value, index)
        assert td[1]["a"] == value and type(td[1]["a"]) is type(value)

    @pytest.mark.parametrize("lazy", [False, True], ids=["dense", "lazy"])
    @pytest.mark.parametrize(
        "value", [[1, 2], 0, np.float32(1.5)], ids=lambda value: type(value).__name__
    )
    def test_setitem_cast_over_non_tensor(self, value, lazy):
        # td[index] = value leaves the non-tensor entries unchanged, as a
        # TensorDictStore does (gh-2522)
        td = TensorDict(
            a=NonTensorData("s", batch_size=[3]),
            b=torch.zeros(3),
            nested=TensorDict(c=NonTensorData("t", batch_size=[3]), batch_size=[3]),
            batch_size=[3],
        )
        if lazy:
            td = lazy_stack(td.unbind(0))
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            td[:2] = value
        assert td[1]["a"] == "s"
        assert td[1]["nested", "c"] == "t"
        assert td[2]["a"] == "s"
        assert (td["b"][:2] == torch.as_tensor(value)).all()

    @pytest.mark.parametrize("lazy", [False, True], ids=["dense", "lazy"])
    @pytest.mark.parametrize("nested", ["tensorclass", "tensordict"])
    @pytest.mark.parametrize(
        "value", [3, np.bool_(True), [1, 2]], ids=lambda value: type(value).__name__
    )
    def test_set_at_cast_into_nested_non_tensor(self, value, nested, lazy):
        # set_at_ of a list or a scalar on a nested tensordict writes it into
        # each tensor entry, as td[index] = value does (gh-2522)
        @tensorclass
        class Named:
            x: torch.Tensor
            s: str

        if nested == "tensorclass":
            inner = Named(x=torch.zeros(3), s="v", batch_size=[3])
        else:
            inner = TensorDict(
                x=torch.zeros(3), s=NonTensorData("v", batch_size=[3]), batch_size=[3]
            )
        td = TensorDict(n=inner, batch_size=[3])
        if lazy:
            td = lazy_stack(td.unbind(0))
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            td.set_at_("n", value, slice(0, 2))
        assert td[0]["n", "s"] == "v"
        assert td[2]["n", "s"] == "v"
        assert (td.get(("n", "x"))[:2] == torch.as_tensor(value)).all()

    @pytest.mark.parametrize("nested", ["tensorclass", "tensordict", "lazy"])
    @pytest.mark.parametrize(
        "index",
        [0, slice(0, 2), torch.tensor([True, False, True]), (None, 1), ...],
        ids=["int", "slice", "mask", "none", "ellipsis"],
    )
    def test_setitem_number_into_nested_non_tensor(self, index, nested):
        # #4277: td[index] = number writes into the nested collections of a
        # TensorDict directly, with the result of nested[index] = number
        @tensorclass
        class Named:
            x: torch.Tensor
            s: str

        if nested == "tensorclass":
            inner = Named(x=torch.zeros(3, 2), s="v", batch_size=[3])
        elif nested == "lazy":
            inner = lazy_stack(
                [TensorDict(x=torch.zeros(2), s=NonTensorData("v")) for _ in range(3)]
            )
        else:
            inner = TensorDict(
                x=torch.zeros(3, 2),
                s=NonTensorData("v", batch_size=[3]),
                t=NonTensorStack("a", "b", "c"),
                batch_size=[3],
            )
        td = TensorDict(a=torch.zeros(3), n=inner, batch_size=[3])
        expected = torch.zeros(3, 2)
        expected[index] = 1.5
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            td[index] = 1.5
        assert (td.get(("n", "x")) == expected).all()
        assert (td["a"] == expected[:, 0]).all()
        assert td[0]["n", "s"] == "v"
        if nested == "tensordict":
            assert td.get(("n", "t")).tolist() == ["a", "b", "c"]

    @pytest.mark.parametrize(
        "kind",
        [
            "dense",
            "locked",
            "shared",
            "memmap",
            "load_memmap",
            "sub",
            "sub_memmap",
            "lazy",
            "lazy_memmap",
            "tensorclass",
            "tensorclass_memmap",
            "params",
            "consolidated",
        ],
    )
    @pytest.mark.parametrize("text", ["row", "batch"])
    @pytest.mark.parametrize(
        "value",
        [0, [0], np.bool_(False), torch.tensor(0), torch.zeros(1), np.array(0), (0.0,)],
        ids=["int", "list", "np-bool", "0-d", "1-d", "array", "tuple"],
    )
    def test_setitem_number_keeps_strings(self, value, text, kind, tmp_path):
        # #4368: td[td["done"]] = 0 wrote tensor(0) over the strings of a
        # memory-mapped tensordict, and a 0-d tensor over those of any other
        @tensorclass
        class Rows:
            obs: torch.Tensor
            done: torch.Tensor
            text: str

        if kind.startswith("tensorclass") and isinstance(
            value, (list, tuple, np.bool_, np.ndarray)
        ):
            pytest.skip("a tensorclass takes numbers and tensors only")
        if kind == "shared" and text == "row":
            pytest.skip("shares one string in memory without a manager process")
        if kind == "params" and text == "row":
            pytest.skip("TensorDictParams takes no lazy stack")
        strings = ["a", "b", "c", "d"] if text == "row" else ["a"] * 4

        def entries():
            return {
                "obs": torch.ones(4, 2),
                "done": torch.tensor([True, False, True, False]),
                "text": NonTensorStack(*strings)
                if text == "row"
                else NonTensorData("a", batch_size=[4]),
            }

        def make(path):
            td = source = TensorDict(entries(), batch_size=[4])
            if kind.startswith("tensorclass"):
                td = source = Rows(**entries(), batch_size=[4])
            elif kind.startswith("lazy"):
                td = source = lazy_stack([row.clone() for row in td.unbind(0)])
            elif kind == "locked":
                td.lock_()
            elif kind == "shared":
                td.share_memory_()
            elif kind == "params":
                td = TensorDictParams(td, no_convert=True)
            elif kind == "consolidated":
                td = source = td.consolidate()
            if kind.endswith("memmap"):
                source.memmap_(path)
            if kind == "load_memmap":
                td = source = TensorDict.load_memmap(path)
            elif kind.startswith("sub"):
                td = source._get_sub_tensordict(slice(0, 3))
            return td, source

        for name in ("entry", "mask", "slice"):
            path = tmp_path / name
            td, source = make(path)
            done = td.get("done")
            index = {"entry": done, "mask": done.clone(), "slice": slice(0, 3, 2)}[name]
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                td[index] = value
            results = [source]
            if kind.endswith("memmap"):
                # the strings in the files are not touched either
                results.append(type(source).load_memmap(path))
            for result in results:
                assert result.get("obs")[:, 0].tolist() == [0.0, 1.0, 0.0, 1.0]
                assert not result.get("done").any()
                assert result.to_tensordict().get("text").tolist() == strings

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("rows", [[1, 2, 3], [None, 2, None], ["a", 2, 3]])
    def test_setitem_tensor_locked_lazy_stack_reads_new_rows(self, rows, nested):
        # the look for strings must not fill the cache of a locked lazy stack
        # with the rows from before the write
        def make():
            td = lazy_stack(
                [TensorDict(s=NonTensorData(row), x=torch.ones(())) for row in rows]
            )
            if nested:
                td = TensorDict(n=td, batch_size=[3])
            return td

        td = make().lock_()
        td[0] = torch.tensor(0)
        stack = td["n"] if nested else td
        expected = rows if "a" in rows else [torch.tensor(0), *rows[1:]]
        assert dict(stack.items())["s"].tolist() == expected
        assert stack.to_tensordict().get("s").tolist() == expected
        assert stack.get("s").tolist() == expected
        assert stack["x"].tolist() == [0.0, 1.0, 1.0]

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("value", [0, [0], torch.tensor(0)], ids=str)
    def test_setitem_lazy_stack_of_lazy_stacks_of_tensors_and_strings(
        self, value, nested
    ):
        # the stack of a string and a tensor cannot be built, and the write does
        # not need it
        def make():
            return lazy_stack(
                [
                    TensorDict(x=torch.ones(3), s=NonTensorStack("a", "b", "c")),
                    TensorDict(x=torch.ones(3), s=torch.ones(3)),
                ]
            )

        td = stack = lazy_stack([make(), make()])
        if nested:
            td = TensorDict(n=stack, y=torch.ones(2), batch_size=[2])
        td[0] = value
        assert stack["x"].tolist() == [[[0.0] * 3] * 2, [[1.0] * 3] * 2]
        written, kept = (inner.tensordicts for inner in stack.tensordicts)
        assert written[1]["s"].tolist() == [0.0] * 3
        assert kept[0].get("s").tolist() == ["a", "b", "c"]
        assert kept[1]["s"].tolist() == [1.0] * 3

    @pytest.mark.parametrize("wrap", [False, True])
    def test_setitem_tensor_locked_lazy_stack_of_lazy_stacks_reads_new_rows(self, wrap):
        # nor the cache of the stacks inside, also where a tensorclass holds them
        def make():
            stack = lazy_stack(
                [
                    TensorDict(x=torch.ones(3), s=NonTensorStack(1, 2, 3)),
                    TensorDict(x=torch.ones(3), s=NonTensorStack(4, 5, 6)),
                ]
            )
            return _Rows._from_tensordict(stack) if wrap else stack

        td = lazy_stack([make(), make()]).lock_()
        td[0] = torch.tensor(0)
        assert td[0].get("s").tolist() == [[torch.tensor(0)] * 3] * 2
        assert td.unbind(0)[0].get("s").tolist() == [[torch.tensor(0)] * 3] * 2
        assert td[1].get("s").tolist() == [[1, 2, 3], [4, 5, 6]]

    @pytest.mark.parametrize("members", ["tensorclass", "params", "mixed"])
    @pytest.mark.parametrize("value", [0, [0], torch.tensor(0)], ids=str)
    def test_setitem_lazy_stack_of_wrappers_no_warning(self, value, members):
        # the write asks the members themselves for their entries
        def make(i):
            row = _Rows(x=torch.ones(()), s=f"row {i}")
            if members == "params":
                return TensorDictParams(row, no_convert=True)
            if members == "mixed" and i % 2:
                return TensorDict(x=torch.ones(()), s=f"row {i}")
            return row

        # lazy_stack() would wrap a stack of tensorclasses in one
        td = LazyStackedTensorDict(*[make(i) for i in range(3)], stack_dim=0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            td[0] = value
        assert td["x"].tolist() == [0.0, 1.0, 1.0]
        assert td.get("s").tolist() == ["row 0", "row 1", "row 2"]

    @pytest.mark.parametrize("nested", [False, True])
    def test_setitem_complex_keeps_strings(self, nested):
        td = source = TensorDict(
            x=torch.ones(3, dtype=torch.complex64),
            s=NonTensorStack("a", "b", "c"),
            i=NonTensorStack(1, 2, 3),
            batch_size=[3],
        )
        if nested:
            td = TensorDict(n=source, batch_size=[3])
        # a complex number is written into the rows of numbers, as a tensor is
        td[torch.tensor([True, False, True])] = 2j
        assert source["x"].tolist() == [2j, 1, 2j]
        assert source.get("s").tolist() == ["a", "b", "c"]
        assert source.get("i").tolist() == [2j, 2, 2j]

    def test_setitem_string_replaces_strings(self):
        td = TensorDict(s=NonTensorStack("a", "b", "c"), batch_size=[3])
        td[0] = "z"
        assert td.get("s").tolist() == ["z", "b", "c"]

    @pytest.mark.parametrize("value", [0, torch.tensor(0)], ids=["int", "0-d"])
    def test_setitem_own_mask_after_non_tensor(self, value):
        # the mask is an entry that comes after non-tensor data
        done = torch.tensor([True, False, True])
        td = TensorDict(
            s=NonTensorStack("a", "b", "c"),
            n=TensorDict(done=done, y=torch.ones(3), batch_size=[3]),
            batch_size=[3],
        )
        td[td["n", "done"]] = value
        assert not td["n", "done"].any()
        assert td["n", "y"].tolist() == [0.0, 1.0, 0.0]
        assert td.get("s").tolist() == ["a", "b", "c"]

    @pytest.mark.parametrize("value", [300, 2**40])
    def test_setitem_large_number_into_view_with_nested(self, value):
        # a view casts the number to a tensor before it reaches the nested
        # entries, which wraps around as in torch
        td = TensorDict(
            n=TensorDict(
                x=torch.ones(3), u=torch.zeros(3, dtype=torch.uint8), batch_size=[3]
            ),
            batch_size=[3],
        )
        td._get_sub_tensordict(slice(0, 2))[0] = value
        assert td["n", "x"].tolist() == [value, 1, 1]
        assert td["n", "u"].tolist() == [value % 256, 0, 0]

    @pytest.mark.parametrize("value", [2, 2.0, True, np.float32(2), np.float16(2)])
    def test_setitem_number_into_view_with_nested_strings(self, value):
        # a view hands the number itself to a nested tensordict that holds
        # non-tensor data, and torch casts no NumPy float to an int dtype
        td = TensorDict(
            n=TensorDict(
                x=torch.zeros(3),
                i=torch.zeros(3, dtype=torch.int64),
                b=torch.zeros(3, dtype=torch.bool),
                s=NonTensorStack("a", "b", "c"),
                j=NonTensorStack(5, 6, 7),
                batch_size=[3],
            ),
            batch_size=[3],
        )
        td._get_sub_tensordict(slice(0, 2))[0] = value
        assert td["n", "x"].tolist() == [float(value), 0, 0]
        assert td["n", "i"].tolist() == [int(value), 0, 0]
        assert td["n", "b"].tolist() == [True, False, False]
        assert td.get(("n", "s")).tolist() == ["a", "b", "c"]
        assert td.get(("n", "j")).tolist() == [5, 6, 7]

    @pytest.mark.parametrize("kind", ["memmap", "views"])
    def test_setitem_number_lazy_stack_members_keep_strings(self, kind, tmp_path):
        # members that are each memory-mapped, or views of one tensordict
        source = TensorDict(
            x=torch.ones(3), s=NonTensorStack("a", "b", "c"), batch_size=[3]
        )
        members = [source._get_sub_tensordict(i) for i in range(3)]
        if kind == "memmap":
            members = [
                TensorDict(x=torch.ones(()), s=text).memmap_(tmp_path / text)
                for text in "abc"
            ]
        for value in (0, torch.tensor(0)):
            td = lazy_stack(members)
            td[torch.tensor([True, False, True])] = value
            assert td["x"].tolist() == [0.0, 1.0, 0.0]
            assert td.get("s").tolist() == ["a", "b", "c"]
        if kind == "memmap":
            assert [TensorDict.load_memmap(tmp_path / text)["s"] for text in "abc"] == [
                "a",
                "b",
                "c",
            ]

    @pytest.mark.parametrize("kind", ["dense", "memmap", "sub", "lazy", "lazy_memmap"])
    @pytest.mark.parametrize("value", [0, [0]], ids=["int", "list"])
    def test_setitem_number_keeps_nested_non_tensor(self, value, kind, tmp_path):
        # #4368: a number or a list of numbers is written into the tensors
        # only, at any depth, also where the rows hold numbers
        td = TensorDict(
            n=TensorDict(
                x=torch.ones(3), s=NonTensorStack("a", "b", "c"), batch_size=[3]
            ),
            m=TensorDict(i=NonTensorStack(1, 2, 3), y=torch.ones(3), batch_size=[3]),
            batch_size=[3],
        )
        if kind.startswith("lazy"):
            td = lazy_stack(list(td.unbind(0)))
        if kind.endswith("memmap"):
            td.memmap_(tmp_path)
        view = td._get_sub_tensordict(slice(0, 3)) if kind == "sub" else td
        view[torch.tensor([True, False, True])] = value
        results = [td]
        if kind.endswith("memmap"):
            results.append(type(td).load_memmap(tmp_path))
        for td in results:
            assert td["n", "x"].tolist() == td["m", "y"].tolist() == [0.0, 1.0, 0.0]
            assert td.get(("n", "s")).tolist() == ["a", "b", "c"]
            assert td.get(("m", "i")).tolist() == [1, 2, 3]

    @pytest.mark.parametrize("kind", ["dense", "sub", "lazy"])
    @pytest.mark.parametrize(
        "rows,written",
        [
            ([1, 2, 3], True),
            ([torch.ones(1), torch.ones(2), torch.ones(3)], True),
            ([None, {"k": 1}, 2.5], True),
            (["a", "b", "c"], False),
            ([None, 2, "c"], False),
            ([b"a", b"b", b"c"], False),
        ],
        ids=["int", "tensor", "object", "str", "mixed", "bytes"],
    )
    def test_setitem_tensor_over_non_tensor(self, rows, written, kind):
        # #4368: a tensor replaces the numbers, tensors and objects of the
        # selected rows, and leaves an entry that holds a string as it is
        td = TensorDict(x=torch.ones(3), s=NonTensorStack(*rows), batch_size=[3])
        if kind == "lazy":
            td = lazy_stack(list(td.unbind(0)))
        view = td._get_sub_tensordict(slice(0, 3)) if kind == "sub" else td
        view[0] = torch.tensor(0.0)
        assert td["x"].tolist() == [0.0, 1.0, 1.0]
        first, *rest = td.get("s").tolist()
        assert all(a is b or a == b for a, b in zip(rest, rows[1:]))
        if written:
            assert isinstance(first, torch.Tensor) and first.shape == () and first == 0
        else:
            assert first == rows[0]

    @pytest.mark.parametrize("last", [4, "d"], ids=["numbers", "string"])
    def test_setitem_tensor_over_nested_stack(self, last):
        # #4368: a string anywhere in a stack of stacks keeps the entry
        stack = torch.stack([NonTensorStack(1, 2), NonTensorStack(3, last)])
        td = TensorDict(x=torch.ones(2, 2), s=stack, batch_size=[2, 2])
        td[0] = torch.tensor(0.0)
        assert td["x"].tolist() == [[0.0, 0.0], [1.0, 1.0]]
        first = 1 if last == "d" else 0
        assert td.get("s")[0].tolist() == [first, 2 * first]
        assert td.get("s")[1].tolist() == [3, last]

    @pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
    @pytest.mark.parametrize("lazy", [False, True], ids=["dense", "lazy"])
    @pytest.mark.parametrize(
        "index", [0, torch.tensor([True, False])], ids=["int", "mask"]
    )
    def test_setitem_number_skips_nested_setitem_override(self, index, lazy, compiled):
        # #4277: td[index] = number writes the fields of a nested tensorclass
        # directly, as 0.16 did, also compiled and in the members of a lazy
        # stack: the tensorclass's own __setitem__ is not called
        calls = []

        class Scaled(TensorClass):
            x: torch.Tensor

            def __setitem__(self, index, value):
                calls.append(value)
                super().__setitem__(index, value * 10)

        def make():
            def member():
                return TensorDict(
                    a=torch.zeros(2),
                    t=Scaled(x=torch.zeros(2), batch_size=[2]),
                    batch_size=[2],
                )

            return lazy_stack([member(), member()]) if lazy else member()

        def write(td, value):
            td[index] = value
            return td

        if compiled:
            torch.compiler.reset()
            write = torch.compile(write, fullgraph=True, backend="eager")
        for _ in range(2):
            td = write(make(), 7)
            expected = torch.zeros(td.batch_size)
            expected[index] = 7
            assert (td["a"] == expected).all()
            assert (td["t"].x == expected).all()
        assert calls == []

    def test_setitem_number_lazy_stack_of_views(self):
        # #4277: the members of a lazy stack that write through their own
        # _set_at_str, such as views, get td[index] = number as before
        td = TensorDict(x=torch.zeros(2, 3), batch_size=[2, 3])
        stack = lazy_stack([td._get_sub_tensordict(0), td._get_sub_tensordict(1)])
        stack[0] = 3
        assert td["x"].tolist() == [[3.0, 3.0, 3.0], [0.0, 0.0, 0.0]]

    def test_set_at_non_tensor_stack_data(self):
        # The members of a NonTensorStack are NonTensorData: set_at_ writes
        # the value into the first one, which holds it as it is
        stack = NonTensorStack("a", "b", "c")
        stack.set_at_("data", 3, 0)
        assert stack.tolist() == [3, "b", "c"]
        td = TensorDict(s=NonTensorStack("a", "b", "c"), batch_size=[3])
        td.set_at_(("s", "data"), 3, 0)
        assert td.get("s").tolist() == [3, "b", "c"]

    @pytest.mark.parametrize("lazy", [False, True], ids=["dense", "lazy"])
    @pytest.mark.parametrize(
        "key,value",
        [
            ("a", torch.tensor(1)),
            ("a", "text"),
            ("a", NonTensorData(1)),
            ("b", 1),
            ("b", [1.0, 2.0]),
            ("b", torch.ones(2)),
        ],
        ids=[
            "tensor",
            "str",
            "non-tensor",
            "tensor-entry-scalar",
            "tensor-entry-list",
            "tensor-entry",
        ],
    )
    def test_set_at_without_cast_no_warning(self, key, value, lazy):
        td = TensorDict(
            a=NonTensorData("s", batch_size=[3]), b=torch.zeros(3, 2), batch_size=[3]
        )
        if lazy:
            td = lazy_stack(td.unbind(0))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            td.set_at_(key, value, 1)

    @pytest.mark.parametrize("lazy", [False, True], ids=["dense", "lazy"])
    @pytest.mark.parametrize("kind", ["shared", "memmap"])
    @pytest.mark.parametrize("value", [[1, 2], 1], ids=type)
    def test_set_at_cast_raises_no_warning(self, value, kind, lazy):
        # Shared and memmap containers refuse the write: it does not warn
        td = TensorDict(a=NonTensorData("s", batch_size=[3]), batch_size=[3])
        if lazy:
            td = lazy_stack(td.unbind(0))
        td = td.share_memory_() if kind == "shared" else td.memmap_()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(RuntimeError):
                td.set_at_("a", value, slice(0, 2))

    @pytest.mark.parametrize("stacked", [False, True])
    @pytest.mark.parametrize("array", [np.array, torch.tensor], ids=["numpy", "torch"])
    def test_set_at_array_data(self, array, stacked):
        # Arrays and tensors compare elementwise, so comparing the old and new
        # contents does not give a bool. Writing them used to raise.
        if stacked:
            data = NonTensorStack(*[NonTensorData(array([0, 0])) for _ in range(3)])
        else:
            data = NonTensorData(array([0, 0]), batch_size=[3])
        td = TensorDict(a=data, b=torch.zeros(3), batch_size=[3])
        td.set_at_("a", NonTensorData(array([0, 0])), 0)
        td.set_at_("a", NonTensorData(array([1, 2, 3])), 1)
        td[2] = TensorDict(a=NonTensorData(array([4, 5])), b=torch.ones(()))
        assert [x.tolist() for x in td.get("a").tolist()] == [[0, 0], [1, 2, 3], [4, 5]]
        td[:2] = TensorDict(
            a=NonTensorData(array([6, 7]), batch_size=[2]),
            b=torch.ones(2),
            batch_size=[2],
        )
        assert [x.tolist() for x in td.get("a").tolist()] == [[6, 7], [6, 7], [4, 5]]
        assert td["b"].tolist() == [1.0, 1.0, 1.0]

    @pytest.mark.parametrize("batch_size", [(), (3,), (3, 2)])
    def test_set_at_empty_index(self, batch_size):
        # The index () selects the whole entry, as for a tensor entry. A
        # NonTensorData cannot be indexed with it, which used to raise.
        expected = TensorDict(a="s1", batch_size=batch_size).get("a").tolist()
        td = TensorDict(a="s0", batch_size=batch_size)
        assert td.set_at_("a", "s1", ()) is td
        assert td.get("a").tolist() == expected
        td = TensorDict(a="s0", batch_size=batch_size)
        td[()] = TensorDict(a="s1", batch_size=batch_size)
        assert td.get("a").tolist() == expected

    @pytest.mark.parametrize(
        "value", [3, [1, 2], "z", NonTensorData(3)], ids=["int", "list", "str", "ntd"]
    )
    @pytest.mark.parametrize("stacked", [False, True], ids=["data", "stack"])
    def test_set_at_non_tensor_returns_self(self, value, stacked):
        # #2522: set_at_ into a non-tensor entry returns self, as its docstring says
        td = TensorDict(
            box=NonTensorStack("x", "y") if stacked else "x", batch_size=[2]
        )
        assert td.set_at_("box", value, 0) is td

    @pytest.mark.parametrize(
        "value", [3, 2.5, True, np.int64(3), np.float32(2.5)], ids=type
    )
    @pytest.mark.parametrize(
        "index", [1, slice(0, 2), torch.tensor([0, 2])], ids=["int", "slice", "tensor"]
    )
    @pytest.mark.parametrize("device", [None, "cpu"])
    def test_lazy_set_at_scalar(self, value, index, device):
        # A scalar written into a non-tensor entry of a lazy stack gives what a
        # dense tensordict gives. Each member writes it at the index (), which
        # used to raise AttributeError: stack_dim.
        def make():
            return TensorDict(
                a=NonTensorData("s0", batch_size=[3]),
                b=torch.zeros(3),
                batch_size=[3],
                device=device,
            )

        dense = make()
        lazy = lazy_stack(list(make().unbind(0)))
        # the scalar is stored as non-tensor data (gh-2522)
        dense.set_at_("a", value, index)
        lazy.set_at_("a", value, index)
        expected = dense.get("a").tolist()
        result = lazy.get("a").tolist()
        assert [type(x) for x in result] == [type(x) for x in expected]
        assert result == expected
        assert any(type(x) is type(value) for x in result)
        assert lazy["b"].tolist() == [0.0, 0.0, 0.0]
        # each member keeps the device of its entries
        for member in lazy.tensordicts:
            assert member.get("a").device == member.device
        assert lazy.to_tensordict().get("a").tolist() == result

    def test_set_at_scalar_no_batch_dims(self):
        # A member of a lazy stack writes a scalar into its non-tensor entry
        # at (), which selects the whole entry
        td = TensorDict(a=NonTensorData("s0"))
        # the scalar is stored as non-tensor data (gh-2522)
        td.set_at_("a", 3, ())
        assert type(td.get("a")) is NonTensorData
        assert td.get("a").data == 3

    @pytest.mark.parametrize("cls", [NonTensorData, MetaData])
    @pytest.mark.parametrize("locked", [False, True])
    @pytest.mark.parametrize("index", [..., (...,)], ids=["ellipsis", "tuple"])
    @pytest.mark.parametrize("key", ["a", ("nested", "a")], ids=["flat", "nested"])
    def test_set_at_ellipsis_no_batch_dims(self, cls, locked, index, key):
        # The Ellipsis selects the whole entry of a tensordict without batch
        # dims. set_at_ used to leave a non-tensor entry unchanged.
        td = TensorDict()
        td.set(key, cls("s0"))
        if locked:
            td.lock_()
        td.set_at_(key, "s1", index)
        assert type(td.get(key)) is cls
        assert td.get(key).data == "s1"
        if locked and isinstance(key, tuple):
            # update_at_ writes a nested tensordict with td[()] = other, which
            # raises on a locked tensordict, as set_ does
            return
        td = TensorDict()
        td.set(key, cls("s0"))
        if locked:
            td.lock_()
        other = TensorDict()
        other.set(key, "s1")
        td.update_at_(other, index)
        assert type(td.get(key)) is cls
        assert td.get(key).data == "s1"

    @pytest.mark.parametrize(
        "index", [torch.tensor(True), True, None], ids=["tensor", "bool", "none"]
    )
    def test_set_at_true_no_batch_dims(self, index):
        # A 0-dim True, True or None index on a non-tensor entry with no batch
        # dims used to raise IndexError: squeeze(0) rejects dim 0 on shape [].
        td = TensorDict({"a": NonTensorData("hello")}, [])
        td.set_at_("a", NonTensorData("y"), index)
        assert type(td.get("a")) is NonTensorData
        assert td.get("a").data == "y"
        assert td.get("a").batch_size == ()
        assert td.batch_size == ()

    @pytest.mark.parametrize(
        "index", [torch.tensor(True), True, None], ids=["tensor", "bool", "none"]
    )
    def test_setitem_true_no_batch_dims(self, index):
        # Same index on a batchless NonTensorData. The value has no batch dim,
        # so it is written as it is.
        data = NonTensorData("hello")
        data[index] = NonTensorData("y")
        assert type(data) is NonTensorData
        assert data.data == "y"
        assert data.batch_size == ()

    def test_setitem_true_squeezes_batched_value(self):
        # A 0-dim True index on a batchless tensorclass still squeezes a value
        # that has a leading batch dim. The result is x == tensor(1.) and the
        # batch size stays [].
        @tensorclass
        class M:
            x: torch.Tensor

        data = M(x=torch.zeros(()), batch_size=[])
        data[torch.tensor(True)] = M(x=torch.ones(1), batch_size=[1])
        assert type(data) is M
        assert data.batch_size == ()
        assert torch.equal(data.x, torch.tensor(1.0))

    @pytest.mark.parametrize(
        "index", [torch.tensor(True), True, None], ids=["tensor", "bool", "none"]
    )
    def test_setitem_true_no_batch_dims_tensorclass(self, index):
        # On a batchless tensorclass, a value with no batch dims is written as
        # by [...]: a compatible value writes its fields, and a value of
        # another class raises instead of adding fields to the tensorclass.
        @tensorclass
        class M:
            x: torch.Tensor

        @tensorclass
        class S:
            s: str

        data = M(x=torch.zeros(()), batch_size=[])
        data[index] = M(x=torch.ones(()), batch_size=[])
        assert torch.equal(data.x, torch.tensor(1.0))

        for dest, value in [
            (M(x=torch.zeros(()), batch_size=[]), NonTensorData("y")),
            (S(s="hello", batch_size=[]), M(x=torch.ones(()), batch_size=[])),
        ]:
            with pytest.raises(ValueError, match="compatible class"):
                dest[...] = value
            with pytest.raises(ValueError, match="compatible class"):
                dest[index] = value
            assert set(dest.to_dict()) == set(type(dest).__expected_keys__)
            dest.clone()

        # [...] adds the keys of a TensorDict value that are not fields.
        dest = S(s="hello", batch_size=[])
        with pytest.raises(ValueError, match="not fields"):
            dest[index] = TensorDict(x=torch.ones(()))
        assert set(dest.to_dict()) == {"s"}

    @pytest.mark.parametrize(
        "index",
        [np.array([1, 0]), np.array(1), [1, 0], torch.tensor([1, 0])],
        ids=["ndarray", "ndarray_0d", "list", "tensor"],
    )
    def test_update_at_partial_index(self, index):
        # Only () and slice(None) replace the whole value. Any other index,
        # including an ndarray, is a partial update and raises RuntimeError.
        data = NonTensorData("h", batch_size=[4])
        with pytest.raises(
            RuntimeError, match=r"Cannot update a part of a NonTensorDataBase\."
        ):
            data.update_at_(NonTensorData("x"), index)
        assert data.data == "h"

    @pytest.mark.parametrize(
        "index", [(), slice(None)], ids=["empty_tuple", "slice_none"]
    )
    def test_update_at_whole_index(self, index):
        # () and slice(None) select every element, so update_at_ replaces the
        # whole value through update_.
        data = NonTensorData("h", batch_size=[4])
        assert data.data == "h"
        assert data.update_at_(NonTensorData("x"), index) is data
        assert data.data == "x"

    @pytest.mark.parametrize("array", [np.array, torch.tensor], ids=["numpy", "torch"])
    def test_subtd_set_at_array_data(self, array):
        # Arrays and tensors compare elementwise, so comparing the old and new
        # contents does not give a bool. Writing them through a
        # _SubTensorDict used to raise.
        td = TensorDict(a=NonTensorData(array([0, 0]), batch_size=[4]), batch_size=[4])
        sub = td._get_sub_tensordict(slice(0, 2))
        sub.set_at_("a", NonTensorData(array([1, 2])), 0)
        sub.set_at_("a", NonTensorData(array([3, 4, 5])), 1)
        assert [x.tolist() for x in td.get("a").tolist()] == [
            [1, 2],
            [3, 4, 5],
            [0, 0],
            [0, 0],
        ]

    @pytest.mark.parametrize(
        "holder", ["memmap", "memmap_", "shared", "sub", "nested", "tensorclass"]
    )
    @pytest.mark.parametrize("batch_size", [[3], [3, 2]])
    @pytest.mark.parametrize(
        "index",
        [0, -1, slice(0, 2), torch.tensor([2, 0]), torch.tensor([True, False, True])],
        ids=["int", "last", "slice", "tensor", "mask"],
    )
    def test_set_at_plain_value_into_rows(self, index, batch_size, holder, tmpdir):
        # since #4271, set_at_ gave a plain value the batch size of the whole
        # tensordict, which then did not fit the index, in shared and
        # memory-mapped tensordicts and in views
        n = math.prod(batch_size)
        rows = np.array([f"p{i}" for i in range(n)], dtype=object).reshape(batch_size)
        entry = NonTensorStack.from_list(rows.tolist())
        td = TensorDict(s=entry, x=torch.zeros(batch_size), batch_size=batch_size)
        key = "s"
        if holder == "nested":
            td, key = TensorDict(n=td, batch_size=batch_size), ("n", "s")
        elif holder == "tensorclass":
            td, key = _Data(data=entry, batch_size=batch_size), "data"
        if holder == "sub":
            source = torch.stack([td, td])
            td = source._get_sub_tensordict(1)
        elif holder == "shared":
            td.share_memory_()
        elif holder == "memmap":
            td = td.memmap(tmpdir)
        else:
            td.memmap_(tmpdir)
        for value in ("new", "a longer string"):
            rows[index.numpy() if isinstance(index, torch.Tensor) else index] = value
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                assert td.set_at_(key, value, index) is td
            assert td.get(key).tolist() == rows.tolist()
        if holder == "sub":
            assert source.get(key).tolist() == [entry.tolist(), rows.tolist()]
        elif holder != "shared":
            loaded = type(td).load_memmap(tmpdir)
            assert loaded.get(key).tolist() == rows.tolist()

    @pytest.mark.parametrize("value", [None, b"b", ("x", "y"), {1}], ids=type)
    @pytest.mark.parametrize("holder", ["memmap", "sub"])
    def test_set_at_plain_object_into_rows(self, value, holder):
        # since #4271, as test_set_at_plain_value_into_rows
        td = TensorDict(s=NonTensorStack("a", "b", "c"), batch_size=[3])
        if holder == "sub":
            td = torch.stack([td, td])._get_sub_tensordict(0)
        else:
            td.memmap_()
        td.set_at_("s", value, slice(0, 2))
        first, second, last = td.get("s").tolist()
        assert np.array_equal(first, value) and np.array_equal(second, value)
        assert last == "c"

    @pytest.mark.parametrize("index", [0, slice(0, 2), ()], ids=["int", "slice", "all"])
    @pytest.mark.parametrize("holder", ["memmap", "sub"])
    def test_set_at_plain_value_into_batched_members(self, index, holder):
        # since #4271: the members of the stack are NonTensorData with a batch
        # size, which take one value and no stack of values
        stack = NonTensorStack(*[NonTensorData(c, batch_size=[2]) for c in "abc"])
        td = TensorDict(s=stack, batch_size=[3, 2])
        if holder == "sub":
            td = torch.stack([td, td])._get_sub_tensordict(0)
        else:
            td.memmap_()
        td.set_at_("s", "z", index)
        expected = np.array([["a"] * 2, ["b"] * 2, ["c"] * 2], dtype=object)
        expected[index] = "z"
        assert td.get("s").tolist() == expected.tolist()

    @pytest.mark.parametrize("holder", ["memmap", "sub"])
    @pytest.mark.parametrize("in_dict", [False, True])
    def test_set_at_non_tensor_data_that_does_not_fit_raises(self, holder, in_dict):
        # #4271: only a plain value gets the batch size of the index
        td = TensorDict(s=NonTensorStack("a", "b", "c"), batch_size=[3])
        td = TensorDict(n=td, batch_size=[3])
        if holder == "sub":
            td = torch.stack([td, td])._get_sub_tensordict(0)
        else:
            td.memmap_()
        value = NonTensorData("new", batch_size=[3])
        with pytest.raises(RuntimeError, match="differs from the source batch size"):
            if in_dict:
                td.set_at_("n", {"s": value}, 0)
            else:
                td.set_at_(("n", "s"), value, 0)
        assert td.get(("n", "s")).tolist() == ["a", "b", "c"]

    @pytest.mark.parametrize("holder", ["dense", "memmap", "shared", "sub"])
    def test_set_at_dict_that_fits_the_index(self, holder):
        # #4271: only a plain value gets the batch size of the index. A dict
        # keeps that of the tensordict, which fits entries with more batch dims
        k = lazy_stack(
            [
                lazy_stack([TensorDict(y=torch.zeros(())) for _ in range(3)])
                for _ in range(3)
            ]
        )
        s = torch.stack([NonTensorData(c, batch_size=[3]) for c in "abc"])
        td = TensorDict(n=TensorDict(k=k, s=s, batch_size=[3]), batch_size=[3])
        if holder == "sub":
            td = torch.stack([td, td])._get_sub_tensordict(0)
        elif holder == "memmap":
            td.memmap_()
        elif holder == "shared":
            td.share_memory_()
        td.set_at_("n", {"k": {"y": torch.ones(3)}}, 0)
        assert td["n", "k", "y"].tolist() == [[1.0] * 3, [0.0] * 3, [0.0] * 3]
        td.set_at_("n", {"s": "new"}, 0)
        assert td.get(("n", "s")).tolist() == [["new"] * 3, ["b"] * 3, ["c"] * 3]

    def test_set_at_dict_with_new_keys(self):
        # as test_set_at_dict_that_fits_the_index: a new entry keeps its batch
        # size and its dim names
        n = TensorDict(x=torch.zeros(3, 2), batch_size=[3])
        td = TensorDict(n=n, batch_size=[3], names=["time"])
        td.set_at_("n", {"k": {"y": torch.ones(3)}, "name": "nk"}, 0)
        assert td["n", "k"].batch_size == (3, 3)
        assert td["n", "k"].names == ["time", None]
        assert td["n", "k", "y"][0].tolist() == [1.0] * 3
        assert td["n"].get("name").tolist() == [["nk"] * 3] * 3

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("memmap", [False, True])
    def test_set_at_plain_value_into_ragged_rows(self, memmap, nested):
        # since #4271: a ragged stack gave the value a batch size that did not
        # fit the rows of its members
        stack = lazy_stack(
            [
                TensorDict(s=NonTensorStack(*"abc"[:n]), batch_size=[n])
                for n in (1, 2, 3)
            ]
        )
        td, key = (TensorDict(n=stack, batch_size=[3]), ("n", "s"))
        if not nested:
            td, key = stack, "s"
        if memmap:
            td.memmap_()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            td.set_at_(key, "new", 1)
            assert td.get(key).tolist() == [["a"], ["new"] * 2, ["a", "b", "c"]]
            td.set_at_(key, "y", torch.tensor([True, False, True]))
            assert td.get(key).tolist() == [["y"], ["new"] * 2, ["y"] * 3]
        if nested and not memmap:
            view = td._get_sub_tensordict(slice(None))
            view.set_at_(key, "z", ...)
            assert td.get(key).tolist() == [["z"], ["z"] * 2, ["z"] * 3]

    @pytest.mark.parametrize("cls", [NonTensorData, MetaData])
    def test_set_at_failed_keeps_data(self, cls):
        # The data is not an entry of the wrapped TensorDict, so set_at_ raises.
        # It used to delete the data first, after which reading it raised.
        data = cls("a", batch_size=[3])
        with pytest.raises(KeyError):
            data.set_at_("data", "b", 0)
        assert data.data == "a"
        assert data.tolist() == ["a", "a", "a"]

    @tensorclass
    class _TensorHolder:
        a: torch.Tensor
        s: torch.Tensor
        z: torch.Tensor

    @pytest.mark.parametrize("holder", ["tensordict", "tensorclass", "nested"])
    @pytest.mark.parametrize(
        "call", ["setitem_slice", "setitem_int", "update_at_", "set_at_"]
    )
    def test_write_string_at_index_over_tensor_names_key(self, call, holder):
        # #3843: writing a string at an index over a tensor entry raised
        # AttributeError about maybe_to_stack, which named no key. It now
        # raises the error that set_ raises.
        td = TensorDict(
            a=torch.zeros(3), s=torch.zeros(3), z=torch.zeros(3), batch_size=[3]
        )
        value = TensorDict(
            a=torch.ones(3),
            s=NonTensorData("w", batch_size=[3]),
            z=torch.ones(3),
            batch_size=[3],
        )
        key = "s"
        if holder == "tensorclass":
            obj = self._TensorHolder(a=td["a"], s=td["s"], z=td["z"], batch_size=[3])
        elif holder == "nested":
            obj = TensorDict(n=td, batch_size=[3])
            value = TensorDict(n=value, batch_size=[3])
            key = ("n", "s")
        else:
            obj = td
        with pytest.raises(ValueError, match="Failed to update 's'"):
            if call == "setitem_slice":
                obj[:] = value
            elif call == "setitem_int":
                obj[0] = value[0]
            elif call == "update_at_":
                obj.update_at_(value[0], 0)
            else:
                obj.set_at_(key, "w", 0)
        # The entries before s are written and the ones after it are not.
        if call == "setitem_slice":
            expected_a = torch.ones(3)
        elif call == "set_at_":
            expected_a = torch.zeros(3)
        else:
            expected_a = torch.tensor([1.0, 0.0, 0.0])
        if holder == "nested":
            obj = obj["n"]
        assert (obj.get("a") == expected_a).all()
        assert isinstance(obj.get("s"), torch.Tensor)
        assert (obj.get("s") == 0).all()
        assert (obj.get("z") == 0).all()

    @tensorclass
    class _Row:
        x: torch.Tensor

    @pytest.mark.parametrize("entry", ["tensordict", "tensorclass", "lazy_stack"])
    @pytest.mark.parametrize("call", ["setitem", "update_at_", "set_at_"])
    def test_write_string_at_index_over_nested_entry_names_key(self, call, entry):
        # #3843: writing a string at an index over a nested tensordict,
        # tensorclass or lazy-stack entry raised AttributeError about
        # maybe_to_stack, which named no key.
        if entry == "tensordict":
            s = TensorDict(x=torch.zeros(3), batch_size=[3])
        elif entry == "tensorclass":
            s = self._Row(x=torch.zeros(3), batch_size=[3])
        else:
            s = lazy_stack([TensorDict(x=torch.zeros(())) for _ in range(3)])
        td = TensorDict(a=torch.zeros(3), s=s, z=torch.zeros(3), batch_size=[3])
        value = TensorDict(
            a=torch.ones(()), s=NonTensorData("w"), z=torch.ones(()), batch_size=[]
        )
        with pytest.raises(ValueError, match="Failed to update 's'"):
            if call == "setitem":
                td[0] = value
            elif call == "update_at_":
                td.update_at_(value, 0)
            else:
                td.set_at_("s", "w", 0)
        # The entries before s are written and the ones after it are not.
        if call == "set_at_":
            assert (td.get("a") == 0).all()
        else:
            assert (td.get("a") == torch.tensor([1.0, 0.0, 0.0])).all()
        assert td.get("s") is s
        assert (s.get("x") == 0).all()
        assert (td.get("z") == 0).all()

    @tensorclass
    class _Tags:
        x: torch.Tensor

        def maybe_to_stack(self):
            return NonTensorStack(*[str(int(v)) for v in self.x])

    def test_write_string_at_index_over_user_maybe_to_stack(self):
        # #3843: a tensorclass entry with its own maybe_to_stack keeps working:
        # the stack it returns replaces the entry.
        td = TensorDict(s=self._Tags(x=torch.zeros(3), batch_size=[3]), batch_size=[3])
        td[0] = TensorDict(s=NonTensorData("w"))
        assert isinstance(td.get("s"), NonTensorStack)
        assert td.get("s").tolist() == ["w", "0", "0"]

    @pytest.mark.parametrize(
        "index",
        [torch.tensor([1, 3]), slice(1, 3), [0, 2], torch.tensor([1, 0, 1, 0]) == 1],
        ids=["tensor", "slice", "list", "mask"],
    )
    @pytest.mark.parametrize("ndim", [1, 2])
    def test_set_at_writes_into_stack(self, index, ndim):
        # A write into a NonTensorStack entry writes into the stack. It used to
        # rebuild the whole stack first, which cost O(size) per write.
        def make(prefix):
            if ndim == 1:
                return NonTensorStack.from_list([f"{prefix}{i}" for i in range(4)])
            return NonTensorStack.from_list(
                [[f"{prefix}{i}{j}" for j in range(2)] for i in range(4)]
            )

        td = TensorDict(a=make("s"), batch_size=[4, 2][:ndim])
        stack = td.get("a")
        value = make("v")[index]
        expected = make("s")
        expected[index] = value
        td[index] = TensorDict(a=value, batch_size=value.batch_size)
        assert td.get("a") is stack
        assert stack.tolist() == expected.tolist()
        value = make("w")[index]
        expected[index] = value
        td.set_at_("a", value, index)
        assert td.get("a") is stack
        assert stack.tolist() == expected.tolist()

    def test_set_at_into_stack_of_batched_members(self):
        # The NonTensorData members of this stack have batch dims: a write
        # into one element of a member still turns that member into a stack
        stack = NonTensorStack(*[NonTensorData(c, batch_size=[2]) for c in "abc"])
        td = TensorDict(a=stack, batch_size=[3, 2])
        td.set_at_("a", "z", 1)
        assert td.get("a").tolist() == [["a", "a"], ["z", "z"], ["c", "c"]]
        td.set_at_("a", NonTensorStack("x", "y"), 0)
        assert td.get("a").tolist() == [["x", "y"], ["z", "z"], ["c", "c"]]
        td.lock_()
        td.set_at_("a", "q", (2, 1))
        assert td.get("a").tolist() == [["x", "y"], ["z", "z"], ["c", "q"]]

    def test_setitem_edge_case(self):
        s = NonTensorStack("a string")
        t = NonTensorStack("another string")
        s[0][True] = t
        assert s[0].data == "another string"
        for i in (None, True):
            s = NonTensorStack("0", "1")
            t = NonTensorStack(NonTensorStack("2", "3"), stack_dim=1)
            assert t.batch_size == (2, 1)
            s[:, i] = t
            assert s.tolist() == ["2", "3"]

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_setitem_into_members(self, stack_dim, tmpdir):
        # A write that changes part of a NonTensorData member, along a dim
        # other than the stack dim, turns the member into a stack.
        def make(value="s0"):
            n = 2 if stack_dim == 0 else 3
            return NonTensorStack(
                *[NonTensorData(value, batch_size=[5 - n]) for _ in range(n)],
                stack_dim=stack_dim,
            )

        s = make()
        assert s.batch_size == (2, 3)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            s[1] = NonTensorData("x", batch_size=[3])
        assert s.tolist() == [["s0"] * 3, ["x"] * 3]
        s = make()
        s[1, 0] = NonTensorData("x")
        assert s.tolist() == [["s0"] * 3, ["x", "s0", "s0"]]
        s = make()
        s[0, 1:] = NonTensorStack("a", "b")
        assert s.tolist() == [["s0", "a", "b"], ["s0"] * 3]
        # an equal value leaves the members as they are
        s = make()
        s[1, 0] = NonTensorData("s0")
        assert all(type(td) is NonTensorData for td in s.tensordicts)
        assert s.tolist() == [["s0"] * 3] * 2
        s = make().lock_()
        with pytest.raises(RuntimeError, match="Cannot modify locked"):
            s[1, 0] = NonTensorData("x")
        assert s.tolist() == [["s0"] * 3] * 2
        # a memmap stack writes the value and saves it
        s = make().memmap_(tmpdir)
        s[1, 0] = NonTensorData("x")
        assert s.tolist() == [["s0"] * 3, ["x", "s0", "s0"]]
        assert TensorDict.load_memmap(tmpdir).tolist() == s.tolist()
        # a locked stack takes a value it cannot compare, as before
        s = make(np.zeros(2)).lock_()
        with pytest.warns(UserWarning, match="may or may not be equal"):
            s[1, 0] = NonTensorData(np.zeros(2))

    def test_setitem_other_value_raises(self):
        # One NonTensorData holds one value: it cannot take another value at
        # an index
        data = NonTensorData("s0", batch_size=[3])
        with pytest.raises(ValueError, match="one value for all its elements"):
            data[1] = NonTensorData("x")
        with pytest.raises(ValueError, match="one value for all its elements"):
            data[1:] = NonTensorStack("s0", "x")
        assert data.tolist() == ["s0"] * 3
        data[1] = NonTensorData("s0")
        data[1:] = NonTensorStack("s0", "s0")
        assert data.tolist() == ["s0"] * 3

    def test_nts_setitem_scalar_and_oob(self):
        # a NonTensorStack takes a value, or a list of values, at an index
        stack = NonTensorStack("s0", "s1", "s2")
        stack[0] = "x"
        assert stack.tolist() == ["x", "s1", "s2"]
        with pytest.raises(IndexError, match="index 99 is out of bounds"):
            stack[99] = "y"
        assert stack.tolist() == ["x", "s1", "s2"]
        stack[1:3] = ["p", "q"]
        stack[-1] = 5
        assert stack.tolist() == ["x", "p", 5]
        stack[..., 0] = "e"
        stack[torch.tensor([False, True, True])] = "m"
        assert stack.tolist() == ["e", "m", "m"]

    def test_nts_empty_batch_size_keeps_stack(self):
        # the members of a NonTensorStack stay non-tensors: a batch size
        # with other dims from the stack dim on is not given to them
        stack = NonTensorStack(
            *[NonTensorStack(*[f"s{i}{j}" for j in range(3)]) for i in range(4)]
        )
        for batch_size in ([4], [], [5, 3]):
            empty = stack.empty(batch_size=batch_size, names=None)
            assert type(empty) is NonTensorStack
            assert empty.batch_size == torch.Size([4, 3])
            assert empty.tolist() == stack.tolist()
        # along dim 1, a list is read as a torch.Size: the same leading dims
        # give a NonTensorStack, other leading dims a TensorDict
        stack = lazy_stack(
            [NonTensorStack("a", "b", "c"), NonTensorStack("d", "e", "f")], 1
        )
        assert type(stack) is NonTensorStack and stack.stack_dim == 1
        for batch_size in ([3, 2], torch.Size([3, 2]), [3, 5]):
            empty = stack.empty(batch_size=batch_size)
            assert type(empty) is NonTensorStack
            assert empty.batch_size == torch.Size([3, 2])
            assert empty.tolist() == stack.tolist()
        empty = stack.empty(batch_size=[4, 2])
        assert type(empty) is TensorDict
        assert empty.batch_size == torch.Size([4, 2])

    def test_nontensorstack_repr_and_to_tensordict(self):
        stack = NonTensorStack.from_list(["a", "b"])
        assert repr(stack) == (
            "NonTensorStack(\n"
            "    ['a', 'b'],\n"
            "    batch_size=torch.Size([2]),\n"
            "    device=None)"
        )
        # the data is cut after 50 characters
        long = NonTensorStack.from_list(["x" * 30, "y" * 30])
        assert repr(long).splitlines()[1] == (
            "    ['" + "x" * 30 + "', '" + "y" * 14 + "...,"
        )
        # a NonTensorStack is already the dense form of its data
        assert stack.to_tensordict() is stack
        assert stack.to_tensordict(retain_none=True) is stack

    @pytest.mark.parametrize("write_to", ["source", "copy"])
    @pytest.mark.parametrize("rows", [False, True], ids=["one_string", "rows"])
    @pytest.mark.parametrize(
        "kind", ["plain", "nested", "locked", "memmap", "lazy", "tensorclass"]
    )
    def test_to_tensordict_then_update_strings(self, kind, rows, write_to):
        # #4414: the result of to_tensordict() held the entry of the source, so
        # that update_() on one of them changed the string of the other too
        def make(x, *names):
            name = NonTensorStack(*names) if rows else names[0]
            td = TensorDict(x=torch.full((2,), x), name=name, batch_size=[2])
            if kind == "nested":
                return TensorDict(nested=td, batch_size=[2])
            if kind == "lazy":
                return lazy_stack([td, td.clone()])
            if kind == "tensorclass":
                return _Named.from_tensordict(td)
            return td

        source, new = make(0.0, "old", "older"), make(1.0, "new", "newer")
        expected, expected_new = source.to_dict(), new.to_dict()
        if kind == "locked":
            source.lock_()
        elif kind == "memmap":
            source.memmap_()
        copy = source.to_tensordict()
        written, other = (source, copy) if write_to == "source" else (copy, source)
        written.update_(new)

        def strings(tree):
            tree = tree.get("nested", tree)
            return tree["name"]

        assert strings(written.to_dict()) == strings(expected_new)
        assert strings(other.to_dict()) == strings(expected)

    def test_to_tensordict_keeps_value_and_subclass(self):
        # #4414: to_tensordict() makes a new entry. It does not copy the value,
        # which clone() cannot do here, and it does not build the subclass
        # again, which would raise without the extra field
        value = [threading.Lock()]
        entry = _NeedsExtra(value, extra="extra", batch_size=[2])
        td = TensorDict(a=entry, b=NonTensorStack(value, entry[0]), batch_size=[2])
        copy = td.to_tensordict()
        for new, old in [
            (copy.get("a"), entry),
            *zip(copy.get("b").tensordicts, td.get("b").tensordicts, strict=True),
        ]:
            assert new is not old
            assert type(new) is type(old)
            assert new.data is old.data
        assert copy.get("a").extra == "extra"
        assert copy.get("a").not_a_field == 1

    def test_to_tensordict_subclass_with_constructor(self):
        # #4414: to_tensordict() does not call the constructor of a subclass,
        # which can need other arguments
        class Entry(NonTensorData):
            def __new__(cls, data, tag, **kwargs):
                return super().__new__(cls)

            def __init__(self, data, tag, **kwargs):
                super().__init__(data, **kwargs)
                object.__setattr__(self, "tag", tag)

        class Slots(NonTensorData):
            __slots__ = ("slot",)

        class SlotsChild(Slots):
            __slots__ = ()

        class Stack(NonTensorStack):
            def __init__(self, rows, tag):
                super().__init__(*rows, stack_dim=0)
                self.tag = tag

        slots = SlotsChild("a", batch_size=[2])
        object.__setattr__(slots, "slot", "slot")
        td = TensorDict(
            slots=slots,
            entry=Entry("a", "tag", batch_size=[2]),
            stack=Stack([NonTensorData("a"), NonTensorData("b")], "tag"),
            batch_size=[2],
        )
        copy = td.to_tensordict()
        for key, cls in (("entry", Entry), ("stack", Stack)):
            assert type(copy.get(key)) is cls
            assert copy.get(key).tag == "tag"
        assert copy.get("slots").slot == "slot"
        td.update_({"entry": "new"})
        assert copy["entry"] == "a"
        assert copy.get("stack").tolist() == ["a", "b"]

    @pytest.mark.parametrize("locked", [False, True])
    def test_to_tensordict_in_vmap(self, locked):
        # #4414: the new entry of to_tensordict() keeps the dim that vmap hides
        names = [["a", "b", "c"], ["d", "e", "f"]]
        stack = NonTensorStack(*[NonTensorStack(*row) for row in names])
        td = TensorDict(x=torch.zeros(2, 3), name=stack, batch_size=[2, 3])
        if locked:
            td.lock_()

        def copy(td):
            result = td.to_tensordict()
            assert result.get("name").batch_size == td.batch_size
            return result

        for source, expected in [(td, names), (td[0], names[0])]:
            result = torch.vmap(copy)(source)
            assert result.get("name").batch_size == source.batch_size
            assert result.get("name").tolist() == expected

    def test_to_tensordict_shared_dict_of_ended_process(self):
        # #4414: to_tensordict() does not read a value in shared memory. It still
        # copies the tensors if the process that holds a dict or list has ended
        entry = NonTensorData({"b": 1}, batch_size=[2])
        td = TensorDict(x=torch.zeros(2), a=entry, batch_size=[2]).share_memory_()
        with SyncManager() as manager:
            td.get("a")._non_tensordict["data"] = manager.dict(b=1)
            assert td.to_tensordict()["a"] == {"b": 1}
        with pytest.raises((EOFError, OSError)):
            td["a"]
        assert (td.to_tensordict()["x"] == td["x"]).all()

    @pytest.mark.parametrize("rows", [False, True], ids=["one_value", "rows"])
    @pytest.mark.parametrize("value", ["abc", 3], ids=["str", "int"])
    def test_to_tensordict_shared_value_lock_held(self, value, rows):
        # #4414: to_tensordict() does not wait for the lock of a shared value,
        # which a process that was killed can hold forever
        entry = NonTensorData(value, batch_size=[2])
        if rows:
            entry = NonTensorStack(*entry.unbind(0))
        td = TensorDict(v=entry, batch_size=[2]).share_memory_()
        entry = td.get("v")
        entry = entry.tensordicts[0] if rows else entry
        results = []

        def copy():
            results.append(td.to_tensordict())

        with entry._non_tensordict["data"].get_lock():
            thread = threading.Thread(target=copy, daemon=True)
            thread.start()
            thread.join(60)
            assert len(results) == 1
        assert results[0].get("v").tolist() == [value, value]

    def test_to_tensordict_shared_rows_of_several_types(self):
        # #4414: the rows of a stack are all new, or all the old ones
        rows = ["a", 1, {"b": 1}, b"c", None]
        stack = NonTensorStack(*map(NonTensorData, rows))
        td = TensorDict(v=stack, batch_size=[5]).share_memory_()
        entry = td.to_tensordict().get("v")
        assert entry.is_shared()
        assert entry.tolist() == rows

    @pytest.mark.parametrize("share", ["share_memory_", "memmap_"])
    def test_to_tensordict_shared_object_of_user(self, share):
        # #4414: to_tensordict() does not read an object of the user, which can
        # be the value of a MetaData[T], or hold bytes that are not a string
        number, not_utf8 = mp.Value("i", 3), mp.Array("c", b"\xff\xfe")
        td = TensorDict(
            x=torch.zeros(4),
            number=MetaData[type(number)](number, batch_size=[4]),
            not_utf8=NonTensorData(not_utf8, batch_size=[4]),
            batch_size=[4],
        )
        getattr(td, share)()
        copy = td.to_tensordict()
        for key, value in (("number", number), ("not_utf8", not_utf8)):
            assert copy.get(key)._non_tensordict["data"] is value

    @pytest.mark.parametrize("device", ["cpu", "meta"])
    @pytest.mark.parametrize("rows_first", [False, True])
    def test_lazy_stack_strings_after_to_inplace(self, rows_first, device):
        # #4425: to(device, inplace=True) gives the new device to one string for
        # a whole batch, and not to one string per row. A lazy stack that holds
        # both raised when the strings were read.
        one = TensorDict(x=torch.zeros(2), s="a", batch_size=[2])
        rows = TensorDict(x=torch.zeros(2), s=["b", "c"], batch_size=[2])
        members, expected = [one, rows], [["a", "a"], ["b", "c"]]
        if rows_first:
            members, expected = members[::-1], expected[::-1]
        stack = lazy_stack(members)
        assert stack.to(device, inplace=True) is stack
        assert stack["x"].device.type == device
        assert stack["s"] == expected
        assert stack.to_dict()["s"] == expected
        for copy in (
            stack.to_tensordict(),
            stack.clone(),
            stack.consolidate(),
            pickle.loads(pickle.dumps(stack)),
            stack.to("meta", inplace=True),
        ):
            assert copy["s"] == expected
        stack.set_at_("s", "new", (0, 0))
        expected[0][0] = "new"
        assert stack["s"] == expected

    @pytest.mark.parametrize("stack", [torch.stack, lazy_stack])
    def test_stack_strings_after_to_inplace(self, stack):
        # #4425: torch.stack of a tensordict that was moved in place and one that
        # was built on the device raised. The batch holds the entries of its
        # samples, which the move does not change.
        samples = [TensorDict(x=torch.zeros(()), s=s) for s in "abc"]
        batch = torch.stack(samples[:2])
        batch.to("cpu", inplace=True)
        built = TensorDict(x=torch.zeros(2), s=["d", "e"], batch_size=[2], device="cpu")
        for tds in ([batch, built], [built, batch]):
            result = stack(tds)
            assert result.device == torch.device("cpu")
            assert result["s"] == [td["s"] for td in tds]
            assert result.get("s").device is None
        assert torch.stack(samples[1:])["s"] == ["b", "c"]

    def test_nontensorstack_device_of_entries(self):
        # #4425: the device of a string says nothing about where its data is, so
        # the entries of a stack can have different ones. If one of them holds a
        # tensor, at any place, they are checked as the members of any lazy stack.
        stack = NonTensorStack(
            NonTensorStack("a", "b"),
            NonTensorData({"c": 1}, batch_size=[2], device="cpu"),
            MetaData("d", batch_size=[2], device="meta"),
        )
        assert stack.device is None
        assert stack.tolist() == [["a", "b"], [{"c": 1}] * 2, ["d", "d"]]
        for entry in (
            NonTensorData(torch.zeros(3), batch_size=[2], device="cpu"),
            NonTensorStack("b", NonTensorData(torch.zeros(3))),
            NonTensorData(TensorDict(a=torch.zeros(3)), batch_size=[2]),
            _NonTensorDataWithExtra("a", extra=torch.zeros(2), batch_size=[2]),
            _NonTensorDataWithExtra.from_tensordict(
                TensorDict(extra=torch.zeros(2), batch_size=[2]), {"data": "a"}
            ),
            TensorDict(batch_size=[2]),
        ):
            other = NonTensorData("a", batch_size=[2], device="meta")
            # has the device of entry
            same = NonTensorData("b", batch_size=[2], device=entry.device)
            for entries in (
                [entry, other],
                *itertools.permutations([entry, other, same]),
            ):
                with pytest.raises(RuntimeError, match="devices differ"):
                    NonTensorStack(*entries)

    def test_nontensorstack_tolist_convert_nodes(self):
        stack = NonTensorStack.from_list(["a", "b"])
        assert stack.tolist(convert_nodes=True) == ["a", "b"]
        assert stack.tolist(convert_nodes=False) == ["a", "b"]

    @pytest.mark.parametrize(
        "index,rows",
        [
            (torch.tensor([0, 2]), [0, 2]),
            (torch.tensor([True, False, True, False]), [0, 2]),
            (slice(0, 2), [0, 1]),
        ],
    )
    @pytest.mark.parametrize("source", ["stack", "data", "nested"])
    def test_setitem_new_key(self, index, rows, source):
        # A non-tensor stack that the destination lacks gets the full batch
        # size, with None in the rows not written, as a tensor key gets zeros
        if source == "data":
            # A NonTensorData keeps its one value for all rows
            text, values, rows = NonTensorData("a", batch_size=[2]), ["a"] * 4, range(4)
        else:
            text, values = NonTensorStack("a", "b"), ["a", "b"]
        src = TensorDict(obs=torch.ones(2), text=text, batch_size=[2])
        key = "text"
        if source == "nested":
            src = TensorDict(nested=src, batch_size=[2])
            key = ("nested", "text")
        out = TensorDict(obs=torch.zeros(4), batch_size=[4])
        out[index] = src
        expected = [None] * 4
        for row, value in zip(rows, values):
            expected[row] = value
        assert out.get(key).batch_size == out.batch_size
        assert out.get(key).tolist() == expected

    def test_stack(self, non_tensor_data):
        assert (
            LazyStackedTensorDict.lazy_stack([non_tensor_data, non_tensor_data], 0).get(
                ("nested", "int")
            )
            == NonTensorData(3, batch_size=[2])
        ).all()
        assert torch.stack([non_tensor_data, non_tensor_data], 0).get_non_tensor(
            ("nested", "int")
        ) == [3, 3]
        with set_capture_non_tensor_stack(False):
            assert not capture_non_tensor_stack()
            assert torch.stack([non_tensor_data, non_tensor_data], 0).get_non_tensor(
                ("nested", "int")
            ) == [3, 3]

        assert isinstance(
            torch.stack([non_tensor_data, non_tensor_data], 0).get(("nested", "int")),
            NonTensorStack,
        )
        with set_capture_non_tensor_stack(False):
            assert isinstance(
                torch.stack([non_tensor_data, non_tensor_data], 0).get(
                    ("nested", "int")
                ),
                NonTensorStack,
            )

        non_tensor_copy = non_tensor_data.clone()
        non_tensor_copy.get(("nested", "int")).data = 4
        assert isinstance(
            torch.stack([non_tensor_data, non_tensor_copy], 0).get(("nested", "int")),
            LazyStackedTensorDict,
        )

    @pytest.mark.parametrize("key", ["a", ("nested", "a")])
    def test_stack_consolidate(self, key):
        td = torch.stack(
            [
                TensorDict({key: "a string", "b": "b string"}),
                TensorDict({key: "another string", "b": "bnother string"}),
            ]
        )
        tdc = td.consolidate()
        assert (tdc == td).all()
        assert tdc[key] == ["a string", "another string"]
        replacement = torch.stack(
            [TensorDict({key: "reset", "b": "reset"}) for _ in range(2)]
        )
        td.where(torch.tensor([True, False]), replacement, out=td)
        assert td[key] == ["a string", "reset"]
        assert tdc[key] == ["a string", "another string"]
        assert tdc.is_locked and tdc.is_consolidated()

    @staticmethod
    def _stack_out_items(strings, data_cls):
        return [
            TensorDict(
                obs=torch.full((4,), float(i)),
                text=string,
                nested={"text": string},
                data=data_cls(x=torch.full((4,), float(i)), batch_size=[4]),
                batch_size=[4],
            )
            for i, string in enumerate(strings)
        ]

    @pytest.mark.parametrize("same", [True, False])
    @pytest.mark.parametrize("dim", [0, 1, -1])
    def test_stack_out_locked(self, same, dim):
        # #3429: torch.stack(tds, dim, out=locked) raised when the tensordicts
        # held non-tensor or tensorclass entries, after writing the tensors.
        # It now gives the result of unlocking out around the call.
        @tensorclass
        class Data:
            x: torch.Tensor

        strings = ["x"] * 3 if same else [f"s{i}" for i in range(3)]
        items = self._stack_out_items(strings, Data)
        out = torch.stack(self._stack_out_items(["o"] * 3, Data), dim).clone()
        expected = out.clone().lock_()
        with expected.unlock_():
            torch.stack(self._stack_out_items(strings, Data), dim, out=expected)
        out.lock_()
        obs = out["obs"]
        assert torch.stack(items, dim, out=out) is out
        assert out["obs"] is obs
        assert (out["obs"] == expected["obs"]).all()
        assert (out["data"].x == expected["data"].x).all()
        for key in ("text", ("nested", "text")):
            assert out[key] == expected[key]
        for key in ("text", ("nested", "text"), "nested", "data"):
            assert type(out.get(key)) is type(expected.get(key))
            assert out.get(key).is_locked and expected.get(key).is_locked
        assert out.is_locked
        # the new entries unlock and relock with out
        out.unlock_()
        assert not out.get("text").is_locked
        out.lock_()
        assert out.get("text").is_locked

    @pytest.mark.parametrize("kind", ["shared", "memmap"])
    def test_stack_out_locked_shared_or_memmap_raises(self, kind, tmp_path):
        # #3429: a shared or memory-mapped out cannot hold a new non-tensor
        # entry, so stacking new strings into it keeps raising
        @tensorclass
        class Data:
            x: torch.Tensor

        items = self._stack_out_items([f"s{i}" for i in range(3)], Data)
        out = torch.stack(self._stack_out_items(["o"] * 3, Data), 0).clone()
        if kind == "shared":
            out.share_memory_()
        else:
            out.memmap_(tmp_path)
        with pytest.raises(RuntimeError):
            torch.stack(items, 0, out=out)

    @pytest.mark.parametrize("dest", ["tensor", "td"])
    def test_stack_out_locked_tensor_entry_raises(self, dest):
        # #3429: a locked out does not replace a tensor or a tensordict
        # entry with stacked non-tensor values, it keeps raising
        value = (
            torch.zeros(2)
            if dest == "tensor"
            else TensorDict(y=torch.zeros(2), batch_size=[2])
        )
        out = torch.stack(
            [TensorDict(x=value.clone(), batch_size=[2]) for _ in range(3)]
        ).lock_()
        old = out.get("x")
        items = [TensorDict(x=f"s{i}", batch_size=[2]) for i in range(3)]
        with pytest.raises(RuntimeError, match="locked"):
            torch.stack(items, 0, out=out)
        assert out.get("x") is old

    def test_stack_out_locked_tensorclass_entry_other_type_raises(self):
        # #3429: a locked out replaces a tensorclass entry only with a stack
        # of the same class, not with a non-tensor stack
        @tensorclass
        class Data:
            x: torch.Tensor

        out = torch.stack(
            [
                TensorDict(a=Data(x=torch.zeros(2), batch_size=[2]), batch_size=[2])
                for _ in range(3)
            ]
        ).lock_()
        old = out.get("a")
        items = [
            TensorDict(
                a=NonTensorStack(NonTensorData("p"), NonTensorData("q")),
                batch_size=[2],
            )
            for _ in range(3)
        ]
        with pytest.raises(RuntimeError, match="locked"):
            torch.stack(items, 0, out=out)
        assert type(out.get("a")) is type(old)

    def test_stack_out_locked_sub_tensordict(self):
        # #3429: an unlocked out with a sub-tensordict locked on its own gives
        # the result of unlocking that sub-tensordict around the call
        out = torch.stack(
            [TensorDict(sub={"x": "o"}, batch_size=[2]) for _ in range(3)]
        ).clone()
        out.get("sub").lock_()
        items = [TensorDict(sub={"x": f"s{i}"}, batch_size=[2]) for i in range(3)]
        assert torch.stack(items, 0, out=out) is out
        assert out["sub", "x"] == [[f"s{i}"] * 2 for i in range(3)]
        assert out.get("sub").is_locked and out.get(("sub", "x")).is_locked
        assert not out.is_locked

    def test_assign_non_tensor(self):
        data = TensorDict({}, [1, 10])

        data[0, 0] = TensorDict({"a": 0, "b": "a string!"}, [])

        assert data["b"] == "a string!"
        assert data.get("b").tolist() == [["a string!"] * 10]
        data[0, 1] = TensorDict({"a": 0, "b": "another string!"}, [])
        assert data.get("b").tolist() == [
            ["a string!"] + ["another string!"] + ["a string!"] * 8
        ]

        data = TensorDict({}, [1, 10])

        data[0, 0] = TensorDict({"a": 0, "b": "a string!"}, [])

        data[0, 5:] = TensorDict({"a": torch.zeros(5), "b": "another string!"}, [5])
        assert data.get("b").tolist() == [["a string!"] * 5 + ["another string!"] * 5]

        data = TensorDict({}, [1, 10])

        data[0, 0] = TensorDict({"a": 0, "b": "a string!"}, [])

        data[0, 0::2] = TensorDict(
            {"a": torch.zeros(5, dtype=torch.long), "b": "another string!"}, [5]
        )
        assert data.get("b").tolist() == [["another string!", "a string!"] * 5]

        data = TensorDict({}, [1, 10])

        data[0, 0] = TensorDict({"a": 0, "b": "a string!"}, [])

        data[0] = TensorDict(
            {"a": torch.zeros(10, dtype=torch.long), "b": "another string!"}, [10]
        )
        assert data.get("b").tolist() == [["another string!"] * 10]

    @pytest.mark.parametrize("consolidated", [False, True])
    @pytest.mark.parametrize(
        "write", ["set_", "update_", "update_keys", "copy_", "copy_select"]
    )
    def test_locked_inplace_write(self, consolidated, write):
        # In-place writes of non-tensor entries work on a locked tensordict, as
        # for tensor entries, and a pickle of a consolidated one sees them (#2288)
        td = TensorDict(
            x=torch.zeros(2),
            s=NonTensorData("hello"),
            sub=TensorDict(t=NonTensorStack("a", "b"), batch_size=[2]),
            batch_size=[2],
        ).lock_()
        if consolidated:
            td = td.consolidate(metadata=True)
        source = TensorDict(
            x=torch.ones(2),
            s=NonTensorData("world"),
            sub=TensorDict(t=NonTensorStack("c", "d"), batch_size=[2]),
            batch_size=[2],
        )
        if write == "set_":
            td.set_("s", "world")
            td.set_(("sub", "t"), NonTensorStack("c", "d"))
        elif write == "update_":
            td.update_(source)
        elif write == "update_keys":
            td.update_(source, keys_to_update=["s", ("sub", "t")])
        elif write == "copy_":
            td.copy_(source)
        else:
            td.copy_(source.select("s", ("sub", "t")))
        assert td.is_locked
        assert td["s"] == "world"
        assert td["sub", "t"] == ["c", "d"]
        td_rt = pickle.loads(pickle.dumps(td))
        assert td_rt["s"] == "world"
        assert td_rt["sub", "t"] == ["c", "d"]
        # The consolidated metadata holds the old values
        assert not td.is_consolidated()

    @pytest.mark.parametrize("nested", ["tensordict", "tensorclass"])
    @pytest.mark.parametrize(
        "write",
        ["nested_setitem", "setitem", "set_at_", "update_at_", "load_state_dict"],
    )
    def test_consolidated_nested_rows(self, nested, write):
        # #4375: one string per row, written into a nested entry that held one
        # string for the whole batch, was lost by pickle and torch.save
        def make(x, s):
            cls = _Rows if nested == "tensorclass" else TensorDict
            n = cls(x=x, s=s, batch_size=[2])
            return TensorDict(m=TensorDict(n=n, batch_size=[2]), batch_size=[2])

        old = NonTensorData("old", batch_size=[2])
        td = make(torch.zeros(2), old).consolidate()
        rows = make(torch.ones(2), NonTensorStack("a", "b"))
        td.set_at_(("m", "n", "x"), 2.0, 0)  # a write of tensors keeps it
        assert td.is_consolidated()
        if write == "nested_setitem":
            td["m", "n"][:] = rows["m", "n"]
        elif write == "setitem":
            td[:] = rows
        elif write == "set_at_":
            td.set_at_(("m", "n", "s"), rows["m", "n", "s"], slice(None))
        elif write == "update_at_":
            td.update_at_(rows, slice(None))
        else:
            td.load_state_dict(rows.state_dict())
        expected = rows["m", "n", "s"].tolist()
        assert td["m", "n", "s"].tolist() == expected
        assert not td.is_consolidated()
        buffer = io.BytesIO()
        torch.save(td, buffer)
        buffer.seek(0)
        for loaded in (
            pickle.loads(pickle.dumps(td)),
            torch.load(buffer, weights_only=False),
            td.consolidate(),
        ):
            assert loaded["m", "n", "s"].tolist() == expected
            assert (loaded["m", "n", "x"] == td["m", "n", "x"]).all()

    def test_consolidated_nested_tensor_in_row(self):
        # #4375: a tensor written into one row also replaces the entry
        n = TensorDict(s=NonTensorData("old", batch_size=[2]), batch_size=[2])
        td = TensorDict(n=n, batch_size=[2]).consolidate()
        td.set_at_(("n", "s"), torch.tensor(1.0), 0)
        assert not td.is_consolidated()
        loaded = pickle.loads(pickle.dumps(td))
        assert loaded["n", "s"].tolist() == td["n", "s"].tolist() == [1.0, "old"]

    class _SavesItself:
        """An argument of a process that pickles its tensordict by torch.save."""

        def __init__(self, td):
            self.td = td

        def __getstate__(self):
            buffer = io.BytesIO()
            torch.save(self.td, buffer)
            return buffer.getvalue()

        def __setstate__(self, state):
            self.td = torch.load(io.BytesIO(state), weights_only=False)

    @staticmethod
    def _read_and_fill(td, saved, queue):
        queue.put((td["n", "s"].tolist(), saved.td["n", "s"].tolist()))
        td["n", "x"].fill_(2)

    @pytest.mark.slow
    @pytest.mark.parametrize("value", ["old", "new"])
    def test_consolidated_nested_rows_spawn(self, value):
        # #4375: the record made for the pickle was closed before the process
        # that gets td as an argument opened it, and the process crashed
        n = TensorDict(
            x=torch.zeros(2), s=NonTensorData("old", batch_size=[2]), batch_size=[2]
        )
        td = TensorDict(n=n, batch_size=[2]).consolidate()
        td.set_at_(("n", "s"), value, 0)
        assert not td.is_consolidated()
        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        saved = self._SavesItself(td)
        process = ctx.Process(target=self._read_and_fill, args=(td, saved, queue))
        process.start()
        try:
            assert queue.get(timeout=60) == ([value, "old"], [value, "old"])
            process.join(60)
            assert process.exitcode == 0
        finally:
            process.kill()
            process.join()
        assert (td["n", "x"] == 2).all()

    @staticmethod
    def _consolidated_nested():
        n = TensorDict(
            x=torch.zeros(2), s=NonTensorData("old", batch_size=[2]), batch_size=[2]
        )
        td = TensorDict(a=torch.zeros(2), n=n, batch_size=[2])
        return td.consolidate()

    @staticmethod
    def _write_nested_rows(td, write, value, last="old"):
        if write == "set_at_":
            td.set_at_(("n", "s"), value, 0)
        elif write == "setitem":
            rows = NonTensorStack(value, "old")
            td["n"][:] = TensorDict(s=rows, batch_size=[2])
        else:
            source = td.to_tensordict()
            source["n", "s"] = NonTensorStack(value, "old")
            td.load_state_dict(source.state_dict())
        assert td["n"].get("s").tolist() == [value, last]

    @pytest.mark.parametrize(
        "write, value",
        [
            ("set_at_", "old"),
            ("set_at_", "new"),
            ("setitem", "new"),
            ("load_state_dict", "old"),
            ("load_state_dict", "new"),
        ],
    )
    def test_consolidated_nested_rows_inplace(self, write, value, tmp_path):
        # #4411: consolidate(inplace=True) and to(device, inplace=True) raised
        # after a write per row
        td = self._consolidated_nested()
        pointer = td["a"].data_ptr()
        self._write_nested_rows(td, write, value)
        assert td.consolidate(inplace=True) is td
        assert td["a"].data_ptr() == pointer
        # the strings in the record are still old
        assert not td.is_consolidated()
        assert pickle.loads(pickle.dumps(td))["n", "s"].tolist() == [value, "old"]
        with pytest.raises(RuntimeError, match="Cannot modify locked"):
            td.consolidate(tmp_path / "td.bin", inplace=True)
        assert td.to("cpu", inplace=True) is td
        assert (td["a"] == 0).all()
        copy = pickle.loads(pickle.dumps(td))
        assert copy["n", "s"].tolist() == [value, "old"]
        # memmap_ moves the tensors, so the whole record is stale
        td.memmap_()
        with pytest.raises(RuntimeError, match="Cannot modify locked"):
            td.consolidate(inplace=True)

    def test_consolidated_nested_rows_after_set_(self):
        # a write per row does not undo the mark of set_
        td = self._consolidated_nested()
        td.set_(("n", "s"), "new")
        self._write_nested_rows(td, "set_at_", "newer", last="new")
        for call in (
            lambda: td.consolidate(inplace=True),
            lambda: td.to("cpu", inplace=True),
        ):
            with pytest.raises(RuntimeError, match="Cannot modify locked"):
                call()

    @staticmethod
    def _add_one(td, queue):
        td["a"].add_(1)
        queue.put(td["n"].get("s").tolist())

    @pytest.mark.slow
    @pytest.mark.parametrize("write", ["set_", "set_at_"])
    def test_consolidated_write_spawn_file_system(self, write):
        # #4411: with the file_system sharing strategy, a process that got td
        # after td.set_ began to share the tensors of its parent. It shares
        # them after a write per row.
        td = self._consolidated_nested()
        if write == "set_":
            td.set_(("n", "s"), "new")
        else:
            td.set_at_(("n", "s"), "new", 0)
        expected = td["n"].get("s").tolist()
        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        process = ctx.Process(target=self._add_one, args=(td, queue))
        strategy = mp.get_sharing_strategy()
        mp.set_sharing_strategy("file_system")
        try:
            process.start()
        finally:
            mp.set_sharing_strategy(strategy)
        try:
            assert queue.get(timeout=60) == expected
            process.join(60)
            assert process.exitcode == 0
        finally:
            process.kill()
            process.join()
        assert (td["a"] == (write == "set_at_")).all()

    def test_consolidated_stack_out_same_string(self):
        # #4375: torch.stack(out=) with the strings that td holds keeps the
        # consolidated record, so a pickled copy shares memory as before
        n = TensorDict(
            x=torch.zeros(2), s=NonTensorData("a", batch_size=[2]), batch_size=[2]
        )
        td = TensorDict(n=n, batch_size=[2]).consolidate()
        torch.stack([row.clone() for row in td.unbind(0)], 0, out=td)
        assert td.is_consolidated()
        assert pickle.loads(pickle.dumps(td))["n", "s"] == "a"

    @staticmethod
    def _strings(td, key):
        value = td.get(key)  # a str if each of the 2 rows holds the same one
        return [value] * 2 if isinstance(value, str) else value.tolist()

    def _check_consolidated_copies(self, td, key, expected, consolidated):
        # the pickled and saved copies hold the strings of td. One that is sent
        # to another process shares the tensors if the record is kept
        assert td.is_consolidated() is consolidated
        buffer = io.BytesIO()
        torch.save(td, buffer)
        buffer.seek(0)
        for loaded in (
            pickle.loads(pickle.dumps(td)),
            torch.load(buffer, weights_only=False),
        ):
            assert self._strings(loaded, key + ("s",)) == expected
            assert (loaded[key + ("x",)] == td[key + ("x",)]).all()
        sent = pickle.loads(ForkingPickler.dumps(td))
        td[key + ("x",)].fill_(7)
        assert (sent[key + ("x",)] == 7).all().item() is consolidated
        # the storage still holds the tensors, also if the strings are new
        assert td.consolidate(inplace=True) is td

    @pytest.mark.parametrize("nested", ["tensordict", "tensorclass"])
    @pytest.mark.parametrize("old", [("a", "a"), ("a", "b")])
    @pytest.mark.parametrize("new", [("c", "c"), ("a", "c")])
    def test_consolidated_stack_out(self, nested, old, new):
        # #4410: new strings that torch.stack(out=) put in a nested entry were
        # lost by pickle and torch.save. Equal ones keep the consolidated record
        def make(x, rows):
            cls = _Rows if nested == "tensorclass" else TensorDict
            n = cls(x=torch.full((2,), x), s=NonTensorStack(*rows), batch_size=[2])
            return TensorDict(m=TensorDict(n=n, batch_size=[2]), batch_size=[2])

        td = make(0.0, old).consolidate()
        for x, rows in ((1.0, old), (2.0, new)):
            torch.stack(list(make(x, rows).unbind(0)), 0, out=td)
            assert self._strings(td, ("m", "n", "s")) == list(rows)
            assert (td["m", "n", "x"] == x).all()
            self._check_consolidated_copies(td, ("m", "n"), list(rows), rows is old)
        # one string for the whole batch, held as one value
        n = TensorDict(s=NonTensorData("a", batch_size=[2]), batch_size=[2])
        td = TensorDict(n=n, batch_size=[2]).consolidate()
        for value in ("a", "c"):
            rows = TensorDict(n=TensorDict(s=value, batch_size=[2]), batch_size=[2])
            torch.stack(list(rows.unbind(0)), 0, out=td)
            assert td.is_consolidated() is (value == "a")
            loaded = pickle.loads(pickle.dumps(td))
            assert self._strings(loaded, ("n", "s")) == [value] * 2

    @pytest.mark.parametrize(
        "value, keeps",
        [
            (lambda: float("nan"), True),
            (lambda: {"v": np.array([1.0, np.nan])}, True),
            (lambda: {"v": torch.eye(2).to_sparse()}, False),
            (lambda: [torch.zeros(2, device="meta")], False),
        ],
        ids=["nan", "arrays", "sparse", "meta"],
    )
    def test_consolidated_stack_out_values(self, value, keeps):
        # #4410: equal NaN and arrays keep the consolidated record. A tensor that
        # torch.equal can't compare drops it, and doesn't stop the write halfway
        def make(x, a, b):
            s = NonTensorStack(NonTensorData(a), NonTensorData(b))
            n = TensorDict(s=s, x=torch.full((2,), x), batch_size=[2])
            return TensorDict(n=n, batch_size=[2])

        td = make(0.0, value(), value()).consolidate()
        torch.stack(list(make(1.0, value(), value()).unbind(0)), 0, out=td)
        assert (td["n", "x"] == 1).all()
        assert td.is_consolidated() is keeps
        td = make(0.0, value(), value()).consolidate()
        torch.stack(list(make(2.0, "a", "b").unbind(0)), 0, out=td)
        assert (td["n", "x"] == 2).all()
        assert pickle.loads(pickle.dumps(td))["n", "s"].tolist() == ["a", "b"]

    @pytest.mark.parametrize("shared", ["out", "rows", "one_row"])
    @pytest.mark.parametrize(
        "old, new",
        [("a", "b"), (1, 2), ({"v": 1}, {"v": 2})],
        ids=["str", "int", "dict"],
    )
    def test_consolidated_stack_out_shared(self, shared, old, new):
        # #4410: the comparison of old and new values in shared memory doesn't wait
        # for a lock that a killed process holds. Equal values keep the record
        def make(value):
            s = NonTensorStack(NonTensorData(value), NonTensorData(value))
            n = TensorDict(s=s, x=torch.zeros(2), batch_size=[2])
            return TensorDict(n=n, batch_size=[2])

        for value in (old, new):
            td, rows = make(old), list(make(value).unbind(0))
            if shared == "out":
                td.get("n").get("s").share_memory_()
            for row in {"out": [], "rows": rows, "one_row": rows[1:]}[shared]:
                row.share_memory_()
            td = td.consolidate()
            holder = (
                td.get("n").get("s")[0] if shared == "out" else rows[1]["n"].get("s")
            )
            data = holder._non_tensordict["data"]
            assert isinstance(data, (SynchronizedBase, BaseProxy))
            lock = data.get_lock() if isinstance(data, SynchronizedBase) else None
            writer = threading.Thread(
                target=torch.stack, args=(rows, 0), kwargs={"out": td}, daemon=True
            )
            with lock or nullcontext():
                writer.start()
                writer.join(60)
                assert not writer.is_alive()
            assert td.is_consolidated() is (value is old)
            assert td["n", "s"].tolist() == [value, value]

    @pytest.mark.slow
    def test_consolidated_stack_out_spawn(self):
        # #4410: a process that got td as an argument read the old strings
        def make(s):
            n = TensorDict(x=torch.zeros(2), s=s, batch_size=[2])
            return TensorDict(n=n, batch_size=[2])

        td = make("old").consolidate()
        torch.stack(list(make(NonTensorStack("a", "b")).unbind(0)), 0, out=td)
        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        saved = self._SavesItself(td)
        process = ctx.Process(target=self._read_and_fill, args=(td, saved, queue))
        process.start()
        try:
            assert queue.get(timeout=60) == (["a", "b"], ["a", "b"])
            process.join(60)
            assert process.exitcode == 0
        finally:
            process.kill()
            process.join()
        assert (td["n", "x"] == 2).all()

    @pytest.mark.filterwarnings("error:The method:UserWarning")
    @pytest.mark.parametrize("write", ["set_at_", "update_at_"])
    def test_consolidated_params_nested_rows(self, write):
        # #4410: a string that these writes put in a tensordict nested in a
        # tensorclass was lost by pickle, and torch.save raised
        def make(x, s):
            n = TensorDict(x=torch.full((2,), x), s=s, batch_size=[2])
            return _Rows(x=torch.zeros(2), s=n, batch_size=[2])

        old = NonTensorData("old", batch_size=[2])
        params = TensorDictParams(make(0.0, old).consolidate(), no_convert=True)
        td = params._param_td
        params.set_at_(("s", "x"), 3.0, 0)  # a write of tensors keeps the record
        assert td.is_consolidated()
        for strings in (("old", "old"), ("a", "b")):
            rows = make(1.0, NonTensorStack(*strings))
            if write == "set_at_":
                params.set_at_(("s", "s"), NonTensorStack(*strings), slice(None))
            else:
                params.update_at_(rows, slice(None))
            assert self._strings(td, ("s", "s")) == list(strings)
            assert td.is_consolidated() is (strings == ("old", "old"))
            loaded = pickle.loads(pickle.dumps(params))
            assert self._strings(loaded, ("s", "s")) == list(strings)
        buffer = io.BytesIO()
        torch.save(params, buffer)
        buffer.seek(0)
        loaded = torch.load(buffer, weights_only=False)
        assert self._strings(loaded, ("s", "s")) == ["a", "b"]
        # any write rebuilds the strings of a lazy stack: equal ones keep the record
        n = lazy_stack([make(0.0, old).s, make(0.0, old).s], 1)
        params = _Rows(x=torch.zeros(2), s=n, batch_size=[2]).consolidate()
        params = TensorDictParams(params, no_convert=True)
        params.set_at_(("s", "x"), 3.0, 0)
        assert params._param_td.is_consolidated()
        # a string of a tensorclass in a tensorclass: only a new one drops the record
        params = _Rows(x=torch.zeros(2), s=make(0.0, old).s, batch_size=[2])
        params.s = _Rows(x=torch.zeros(2), s=old, batch_size=[2])
        params = TensorDictParams(params.consolidate(), no_convert=True)
        params.set_at_(("s", "x"), 3.0, 0)
        assert params._param_td.is_consolidated()
        for strings in (("old", "old"), ("a", "b")):
            params.set_at_(("s", "s"), NonTensorStack(*strings), slice(None))
            assert params._param_td.is_consolidated() is (strings == ("old", "old"))
        # no warning about the methods of a tensorclass that holds the string
        params = _Rows(x=torch.zeros(2), s=old, batch_size=[2])
        params = TensorDictParams(params, no_convert=True)
        rows = _Rows(x=torch.zeros(2), s=NonTensorStack("a", "b"), batch_size=[2])
        if write == "set_at_":
            params.set_at_("s", NonTensorStack("a", "b"), slice(None))
        else:
            params.update_at_(rows, slice(None))
        assert self._strings(params, "s") == ["a", "b"]

    @pytest.mark.parametrize("layout", ["1d", "nd_members", "stack_dim1", "nested"])
    @pytest.mark.parametrize("mode", ["plain", "locked", "memmap", "memmap_shared"])
    @pytest.mark.parametrize("write", ["update_", "copy_"])
    def test_update__data_into_stack(self, layout, mode, write, tmpdir):
        # A NonTensorData written into a NonTensorStack goes to every member,
        # also when the members are NonTensorData with batch dims (#2263)
        if layout == "1d":
            s = NonTensorStack("a", "b", "c")
        elif layout == "nd_members":
            s = torch.stack([NonTensorData(f"m{i}", batch_size=[3]) for i in range(4)])
        elif layout == "stack_dim1":
            s = NonTensorStack(
                *[NonTensorData(f"m{i}", batch_size=[4]) for i in range(3)],
                stack_dim=1,
            )
        else:
            s = NonTensorStack(
                *[NonTensorStack(*[f"m{i}{j}" for j in range(3)]) for i in range(4)]
            )
        assert isinstance(s, NonTensorStack)
        td = TensorDict(s=s, batch_size=s.batch_size)
        if mode == "locked":
            td.lock_()
        elif mode != "plain":
            td.memmap_(tmpdir, share_non_tensor=mode == "memmap_shared")
        source = TensorDict(
            x=torch.ones(s.batch_size),
            s=NonTensorData("w", batch_size=s.batch_size),
            batch_size=s.batch_size,
        )
        getattr(td, write)(source.select("s"))
        expected = NonTensorData("w", batch_size=s.batch_size).tolist()
        assert td.get("s").tolist() == expected
        if mode.startswith("memmap"):
            assert TensorDict.load_memmap(tmpdir).get("s").tolist() == expected

    @pytest.mark.parametrize("layout", ["1d", "nd_members", "stack_dim1", "nested"])
    @pytest.mark.parametrize("locked", [False, True])
    @pytest.mark.parametrize("write", ["update_", "copy_"])
    def test_update__data_into_stack_with_tensor(self, layout, locked, write):
        # With a tensor entry in the source, update_ takes its fast route,
        # which writes the NonTensorData into every member of the stack (#2263)
        if layout == "1d":
            s = NonTensorStack("a", "b", "c")
        elif layout == "nd_members":
            s = torch.stack([NonTensorData(f"m{i}", batch_size=[3]) for i in range(4)])
        elif layout == "stack_dim1":
            s = NonTensorStack(
                *[NonTensorData(f"m{i}", batch_size=[4]) for i in range(3)],
                stack_dim=1,
            )
        else:
            s = NonTensorStack(
                *[NonTensorStack(*[f"m{i}{j}" for j in range(3)]) for i in range(4)]
            )
        assert isinstance(s, NonTensorStack)
        td = TensorDict(x=torch.zeros(s.batch_size), s=s, batch_size=s.batch_size)
        if locked:
            td.lock_()
        source = TensorDict(
            x=torch.ones(s.batch_size),
            s=NonTensorData("w", batch_size=s.batch_size),
            batch_size=s.batch_size,
        )
        getattr(td, write)(source)
        assert (td["x"] == 1).all()
        assert isinstance(td.get("s"), NonTensorStack)
        assert (
            td.get("s").tolist() == NonTensorData("w", batch_size=s.batch_size).tolist()
        )

    def test_update__stack_into_data_still_skipped(self):
        # A NonTensorStack in the source stays skipped where the destination
        # holds a NonTensorData, with a warning (#3501)
        td = TensorDict(x=torch.zeros(2), s=NonTensorData("hello"), batch_size=[2])
        source = TensorDict(x=torch.ones(2), s=NonTensorStack("a", "b"), batch_size=[2])
        with pytest.warns(UserWarning, match=r"update_\(\) skipped .*'s'"):
            td.update_(source)
        assert (td["x"] == 1).all()
        assert td["s"] == "hello"

    @pytest.mark.parametrize("locked", [False, True])
    @pytest.mark.parametrize("write", ["update_", "copy_", "update_at_"])
    def test_update__stack_into_data_keeps_value(self, write, locked):
        # #3501: update_, copy_ and update_at_(value, ()) keep a NonTensorData
        # entry where the source has one value per row, with a warning, while
        # td[:] = value writes the rows
        def make():
            td = TensorDict(a=torch.zeros(3), batch_size=[3])
            td.set_non_tensor("s", "x")
            if locked:
                td.lock_()
            return td

        value = TensorDict(a=torch.ones(3), s=NonTensorStack(*"yzw"), batch_size=[3])
        td = make()
        entry = td.get("s")
        with pytest.warns(UserWarning, match=r"update_\(\) skipped .*'s'"):
            if write == "update_at_":
                td.update_at_(value, ())
            else:
                getattr(td, write)(value)
        assert (td["a"] == 1).all()
        assert td.get("s") is entry
        assert entry.tolist() == ["x", "x", "x"]
        td[:] = value
        assert td.get("s").tolist() == ["y", "z", "w"]
        # equal rows leave the entry as it is
        td = make()
        entry = td.get("s")
        td.update_(
            TensorDict(a=torch.ones(3), s=NonTensorStack(*"xxx"), batch_size=[3])
        )
        assert td.get("s") is entry

    def test_update__stack_into_data_not_written(self, monkeypatch):
        # perf: the rows for a NonTensorData do not take the write of
        # td[:] = value, which compares every row
        written = []
        set_at_str = TensorDict._set_at_str

        def spy(self, key, *args, **kwargs):
            written.append(key)
            return set_at_str(self, key, *args, **kwargs)

        monkeypatch.setattr(TensorDict, "_set_at_str", spy)
        td = TensorDict(a=torch.zeros(3), batch_size=[3])
        td.set_non_tensor("s", "x")
        entry = td.get("s")
        td.update_(
            TensorDict(a=torch.ones(3), s=NonTensorStack(*"xxx"), batch_size=[3])
        )
        assert "s" not in written
        assert td.get("s") is entry
        with pytest.warns(UserWarning, match=r"update_\(\) skipped .*'s'"):
            td.update_(
                TensorDict(a=torch.ones(3), s=NonTensorStack(*"xxy"), batch_size=[3])
            )
        assert "s" not in written
        assert td.get("s") is entry

    @pytest.mark.parametrize("layout", ["nested", "tensorclass", "tensorclass_nested"])
    def test_update__stack_into_nested_data_keeps_value(self, layout):
        # #3501: a NonTensorData of a nested tensordict or of a tensorclass also
        # keeps its value, and the warning names its key
        old = NonTensorData("x", batch_size=[3])
        if layout == "nested":
            key = ("k", "s")
            td = TensorDict(x=torch.zeros(3), k={"s": old}, batch_size=[3])
        elif layout == "tensorclass":
            key = ("k", "data")
            td = TensorDict(
                x=torch.zeros(3), k=_Data(data=old, batch_size=[3]), batch_size=[3]
            )
        else:
            key = ("k", "data", "s")
            inner = TensorDict(s=old, batch_size=[3])
            td = TensorDict(
                x=torch.zeros(3), k=_Data(data=inner, batch_size=[3]), batch_size=[3]
            )
        source = TensorDict(x=torch.ones(3), batch_size=[3])
        source.set(key, NonTensorStack(*"yzw"))
        with pytest.warns(UserWarning, match=re.escape(f"[{key}]")):
            td.update_(source)
        assert (td["x"] == 1).all()
        assert td.get(key).tolist() == ["x", "x", "x"]

    @pytest.mark.parametrize("cls", [NonTensorData, MetaData])
    @pytest.mark.parametrize("write", ["update_", "copy_", "update_at_"])
    def test_update__stack_into_data_then_other_ops(self, write, cls):
        # #4374: update_ put a NonTensorStack in place of a NonTensorData where
        # the source had one value per row. td.mean(), td.sum(0) and a later
        # update(inplace=True) then raised.
        def make():
            entry = cls("x", batch_size=[3])
            return TensorDict(a=torch.zeros(3), s=entry, batch_size=[3])

        rows = NonTensorStack("p", "q", "r")
        source = TensorDict(a=torch.arange(3.0), s=rows, batch_size=[3])
        td = make()
        entry = td.get("s")
        with pytest.warns(UserWarning, match=r"update_\(\) skipped .*'s'.*td\.set\("):
            if write == "update_at_":
                td.update_at_(source, ())
            else:
                getattr(td, write)(source)
        assert td.get("s") is entry
        assert entry.data == "x"
        assert td.mean()["a"] == 1
        assert td.sum(0)["a"] == 3
        assert make().update(td, inplace=True)["a"].tolist() == [0, 1, 2]
        # what the warning says to do
        assert td.clone().set("s", rows)["s"] == ["p", "q", "r"]
        td[:] = source
        assert td["s"] == ["p", "q", "r"]

    @pytest.mark.parametrize("batch_size", [[3], [3, 2]])
    @pytest.mark.parametrize("write", ["update_", "copy_"])
    def test_update__stack_into_data_vmap(self, write, batch_size):
        # #4374: this raised after the tensors were written
        td = TensorDict(a=torch.zeros(3, 2), batch_size=batch_size)
        td.set_non_tensor("s", "x")
        source = TensorDict(a=torch.ones(3, 2), batch_size=batch_size)
        texts = NonTensorStack("p", "q", "r")
        if len(batch_size) == 2:
            texts = torch.stack([texts, texts], 1)
        source.set("s", texts)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = torch.vmap(lambda x, y: getattr(x, write)(y))(td, source)
        assert (result["a"] == 1).all()
        assert (td["a"] == 1).all()
        assert td["s"] == result["s"] == "x"

    def test_update__stack_into_pickled_shared_data(self):
        # #4374: a shared tensordict that was pickled, as a queue does, holds an
        # entry that is not shared. The write raised after the tensors were written.
        td = TensorDict(a=torch.zeros(3), z=torch.zeros(3), batch_size=[3])
        td.set_non_tensor("s", "x")
        td = pickle.loads(pickle.dumps(td.share_memory_()))
        source = TensorDict(a=torch.ones(3), z=torch.ones(3), batch_size=[3])
        source["s"] = NonTensorStack("p", "q", "r")
        with pytest.warns(UserWarning, match=r"update_\(\) skipped .*'s'"):
            td.update_(source)
        assert (td["a"] == 1).all() and (td["z"] == 1).all()
        assert td["s"] == "x"

    @pytest.mark.parametrize("nested", [False, True])
    def test_update__stack_into_lazy_stack_data_warns_once(self, nested):
        # the warning names an entry of a lazy stack once, not once per member
        def make(value, x):
            td = TensorDict(x=torch.full((3,), x), batch_size=[3])
            td.set("s", value)
            stack = lazy_stack([td, td.clone()])
            return TensorDict(k=stack, batch_size=[2, 3]) if nested else stack

        key = ("k", "s") if nested else "s"
        td = make(NonTensorData("x", batch_size=[3]), 0.0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            td.update_(make(NonTensorStack("p", "q", "r"), 1.0))
        (warning,) = [w for w in caught if "skipped" in str(w.message)]
        assert f"entries [{key!r}] of" in str(warning.message)
        assert td.get(key).tolist() == [["x"] * 3] * 2

    @pytest.mark.parametrize("cls", [NonTensorData, MetaData])
    def test_update__lazy_stack_strings_next_to_nested_string(self, cls):
        # #3671: a list of strings goes to the members of a lazy stack, one each.
        # If the dict also has a nested dict that holds only a string, the members
        # keep their value, with a warning: td.mean() raised after the write.
        def make():
            return lazy_stack(
                [TensorDict(x=torch.zeros(1), s=cls("x")) for _ in range(2)], 0
            )

        td = make()
        value = {"x": torch.ones(2, 1), "s": ["p", "q"]}
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            td.update_(value)
        assert td["s"] == ["p", "q"]
        td = make()
        with pytest.warns(UserWarning, match=r"entries \['s'\] of") as caught:
            td.update_({**value, "next": {"other": "y"}})
        assert len(caught) == 1
        assert (td["x"] == 1).all()
        assert td[0]["s"] == td[1]["s"] == "x"
        if cls is MetaData:
            assert (td.mean()["x"] == 1).all()

    def test_update__lazy_stack_of_lazy_stacks_keeps_strings(self):
        # the same for a lazy stack of lazy stacks: a stack that is built from the
        # one value of each member is not an entry with one value per row
        def make():
            return lazy_stack([TensorDict(x=torch.zeros(()), s="x") for _ in range(3)])

        td = lazy_stack([make(), make()])
        text = NonTensorStack(*[NonTensorData("p", batch_size=[3])] * 2)
        value = {"x": torch.ones(2, 3), "s": text, "next": {"other": "y"}}
        with pytest.warns(UserWarning, match=r"update_\(\) skipped .*'s'"):
            td.update_(value)
        assert td.get("s").tolist() == [["x"] * 3] * 2

    @pytest.mark.parametrize("write", ["update_", "copy_", "update_at_"])
    def test_update__one_row_stack_broadcasts(self, write):
        # #3506: a NonTensorStack of one row goes to every row, as the tensors
        # broadcast, instead of writing one row and raising
        td = TensorDict(x=torch.zeros(2), s=NonTensorStack("a", "b"), batch_size=[2])
        source = TensorDict(x=torch.ones(1), s=NonTensorStack("p"), batch_size=[1])
        if write == "update_at_":
            td.update_at_(source, ())
        else:
            getattr(td, write)(source)
        assert td["x"].tolist() == [1.0, 1.0]
        assert td.get("s").tolist() == ["p", "p"]

    @pytest.mark.parametrize("entry", ["stack", "data"])
    @pytest.mark.parametrize("n", [2, 3])
    @pytest.mark.parametrize("write", ["update_", "copy_", "update_at_"])
    def test_update__stack_never_writes_rows_as_columns(self, write, n, entry):
        # #3506: one string per row, into an entry with two strings per row. A
        # stack takes each string in its own row, also where the number of rows
        # is 2. A NonTensorData keeps its value, with the warning.
        td = TensorDict(x=torch.zeros(n), batch_size=[n])
        old = NonTensorData("old", batch_size=[n, 2])
        td.set("s", old.maybe_to_stack() if entry == "stack" else old)
        texts = [f"row {i}" for i in range(n)]
        source = TensorDict(x=torch.ones(n), s=NonTensorStack(*texts), batch_size=[n])
        expected = [[text if entry == "stack" else "old"] * 2 for text in texts]
        for _ in range(2):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                if write == "update_at_":
                    td.update_at_(source, ())
                else:
                    getattr(td, write)(source)
            skipped = [w for w in caught if "skipped" in str(w.message)]
            assert len(skipped) == (entry == "data")
            assert (td["x"] == 1).all()
            assert td.get("s").tolist() == expected

    @pytest.mark.parametrize("entry", ["stack", "data"])
    def test_update__lazy_stack_never_writes_rows_as_columns(self, entry):
        # the same along dim 1 of a lazy stack, for a source that it cannot split
        old = NonTensorData("old", batch_size=[2])
        td = lazy_stack(
            [
                TensorDict(
                    x=torch.zeros(2),
                    s=old.maybe_to_stack() if entry == "stack" else old.clone(),
                    batch_size=[2],
                )
                for _ in range(2)
            ],
            1,
        )
        source = TensorDict(x=torch.ones(2, 2), s=NonTensorStack("row 0", "row 1"))
        for _ in range(2):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                td.update_(source)
            skipped = [w for w in caught if "skipped" in str(w.message)]
            assert len(skipped) == (entry == "data")
            assert (td["x"] == 1).all()
            texts = ["row 0", "row 1"] if entry == "stack" else ["old", "old"]
            assert td.get("s").tolist() == [[text] * 2 for text in texts]

    def test_update__lazy_stack_one_row_stack_broadcasts(self):
        # #3530: a lazy stack writes the tensors and the rows of a one-row
        # source, instead of writing the tensors and raising
        dest = LazyStackedTensorDict(
            *[
                TensorDict(
                    x=torch.zeros(3), s=NonTensorStack("a", "b", "c"), batch_size=[3]
                )
                for _ in range(2)
            ],
            stack_dim=0,
        )
        source = TensorDict(
            x=torch.ones(1, 3),
            s=NonTensorStack(NonTensorStack("p", "q", "r")),
            batch_size=[1, 3],
        )
        dest.update_(source)
        assert (dest["x"] == 1).all()
        assert dest.get("s").tolist() == [["p", "q", "r"], ["p", "q", "r"]]

    @pytest.mark.parametrize("rows", [2, 3])
    def test_update__lazy_stack_of_lazy_stacks_takes_rows(self, rows):
        # members that hold one string per row take the rows, also next to a
        # nested dict that holds only a string
        def make(prefix):
            return [
                [[f"{prefix}{i}{j}{k}" for k in range(rows)] for j in range(2)]
                for i in range(2)
            ]

        dest = lazy_stack(
            [
                lazy_stack(
                    [
                        TensorDict(
                            x=torch.zeros(rows),
                            s=NonTensorStack(*values),
                            batch_size=[rows],
                        )
                        for values in inner
                    ]
                )
                for inner in make("old")
            ]
        )
        new = make("new")
        dest.update_({"x": torch.ones(2, 2, rows), "s": new, "next": {"other": "y"}})
        assert (dest["x"] == 1).all()
        assert dest.get("s").tolist() == new

    @pytest.mark.parametrize("last", [False, True])
    @pytest.mark.parametrize("method", ["update_", "copy_", "update_at_"])
    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("other", [None, "tensor"])
    def test_update__lazy_stack_of_lazy_stacks_of_other_members(
        self, other, nested, method, last
    ):
        # an inner stack whose first or last member has no "s", or a tensor
        def member(**entries):
            td = TensorDict(x=torch.zeros(2), batch_size=[2], **entries)
            return TensorDict(n=td, batch_size=[2]) if nested else td

        def make():
            entries = {} if other is None else {"s": torch.zeros(2)}
            members = [member(**entries), member(s=NonTensorStack("a", "b"))]
            return lazy_stack(members[::-1] if last else members)

        dest = lazy_stack([make(), make()])
        source = TensorDict(x=torch.ones(2, 2, 2), s=NonTensorStack("p", "q"))
        if nested:
            source = TensorDict(n=source)
        args = ((),) if method == "update_at_" else ()
        getattr(dest, method)(source, *args)
        for inner in dest.tensordicts:
            for td in inner.tensordicts:
                assert (td["n", "x"] == 1).all() if nested else (td["x"] == 1).all()
            td = inner.tensordicts[0 if last else 1]
            assert td.get(("n", "s") if nested else "s").tolist() == ["p", "q"]

    @pytest.mark.parametrize("key", ["0", "n"])
    def test_update__stack_into_data_warning_names_the_key(self, key):
        # also next to a lazy stack, and where a key is a digit
        def make(**entries):
            nested = TensorDict(x=torch.zeros(2), batch_size=[2], **entries)
            stack = lazy_stack([nested.clone(), nested.clone()], 1)
            return TensorDict({key: nested, "lazy": stack}, batch_size=[2])

        dest = make(s=NonTensorData("old", batch_size=[2]))
        source = make(s=NonTensorStack("a", "b"))
        with pytest.warns(UserWarning, match=r"update_\(\) skipped") as record:
            dest.update_(source)
        (message,) = [str(w.message) for w in record if "skipped" in str(w.message)]
        assert repr((key, "s")) in message
        assert repr(("lazy", "s")) in message

    def test_update__lazy_stack_dict_with_nested_string(self):
        # #3671: a lazy stack whose members hold one string each keeps them
        # where a nested dict of the input holds only a string, with a warning
        dest = lazy_stack(
            [TensorDict(reward=torch.zeros(1), text=f"D{i}") for i in range(2)], 0
        )
        value = {"reward": torch.ones(2, 1), "next": {"other": "x"}}
        with pytest.warns(UserWarning, match=r"update_\(\) skipped .*'text'"):
            dest.update_({**value, "text": ["T0", "T1"]})
        assert dest["text"] == ["D0", "D1"]
        assert dest["reward"].flatten().tolist() == [1.0, 1.0]
        # an entry with rows of its own in each member takes the whole list,
        # as a tensor of that shape would
        dest = lazy_stack(
            [
                TensorDict(text=NonTensorStack("a", "b"), batch_size=[2])
                for _ in range(2)
            ],
            0,
        )
        dest.update_(TensorDict(text=NonTensorStack("p", "q"), batch_size=[]))
        assert dest["text"].tolist() == [["p", "q"], ["p", "q"]]
        # a list of strings for a tensor entry leaves it as it is, as before
        dest = lazy_stack(
            [TensorDict(reward=torch.zeros(1), text=torch.zeros(1)) for _ in range(2)],
            0,
        )
        dest.update_({"reward": torch.ones(1), "text": ["p", "q"]})
        assert dest["reward"].flatten().tolist() == [1.0, 1.0]
        assert dest["text"].flatten().tolist() == [0.0, 0.0]

    @pytest.mark.parametrize(
        "old,rows",
        [
            (np.array([1, 2]), [np.array([3, 4]), np.array([5, 6]), np.array([7, 8])]),
            ({"k": 0}, [{"k": 1}, {"k": 2}, {"k": 3}]),
            ([0], [[1], [2], [3]]),
        ],
    )
    def test_update__stack_into_data_other_rows(self, old, rows):
        # #3508: rows of other kinds are skipped with the warning too
        td = TensorDict(x=torch.zeros(3), batch_size=[3])
        td.set_non_tensor("s", old)
        source = TensorDict(x=torch.ones(3), s=NonTensorStack(*rows), batch_size=[3])
        with pytest.warns(UserWarning, match=r"update_\(\) skipped .*'s'"):
            td.update_(source)
        assert (td["x"] == 1).all()
        assert td["s"] is old

    @pytest.mark.parametrize(
        "dest", ["meta", "shared", "memmap", "size", "in_lazy", "in_lazy_nested"]
    )
    def test_update__stack_into_data_skipped_warns(self, dest, tmpdir):
        # #3508: where the entry cannot take the rows in place, update_ skips
        # it with a warning that names it, and keeps its value and class
        td = TensorDict(x=torch.zeros(3), batch_size=[3])
        if dest == "meta":
            td.set("s", MetaData("old", batch_size=[3]))
        else:
            td.set_non_tensor("s", "old")
        if dest == "shared":
            td.share_memory_()
        elif dest == "memmap":
            td.memmap_(tmpdir)
        rows = NonTensorStack("a", "b", "c")
        if dest == "size":
            # rows of another shape
            rows = NonTensorStack(*[NonTensorStack("a", "b")] * 3)
        source = TensorDict(x=torch.ones(3), s=rows, batch_size=[3])
        key, expected = "s", ["old"] * 3
        if dest.startswith("in_lazy"):
            # an entry of the members of a lazy stack in a tensordict
            if dest == "in_lazy_nested":
                td = TensorDict(n=td, batch_size=[3])
                source = TensorDict(n=source, batch_size=[3])
            td = TensorDict(
                k=lazy_stack([td, td.clone()]), x=torch.zeros(2, 3), batch_size=[2, 3]
            )
            source = TensorDict(
                k=lazy_stack([source, source.clone()]), batch_size=[2, 3]
            )
            key = ("k", "n", "s") if dest == "in_lazy_nested" else ("k", "s")
            expected = [["old"] * 3] * 2
        cls = type(td.get(key))
        with pytest.warns(UserWarning, match=r"update_\(\) skipped .*'s'"):
            td.update_(source)
        assert type(td.get(key)) is cls
        assert td.get(key).tolist() == expected

    @pytest.mark.parametrize("shape", [(3,), (1,), (3, 2)])
    @pytest.mark.parametrize("dest", ["data", "meta", "shared", "memmap"])
    def test_update__equal_rows_into_data_silent(self, dest, shape, tmpdir):
        # rows that all hold the value of the entry leave it as it is without
        # the "skipped" warning, also where the entry cannot take rows, where
        # one row broadcasts, and where the rows have another shape
        td = TensorDict(x=torch.zeros(3), batch_size=[3])
        if dest == "meta":
            td.set("s", MetaData("old", batch_size=[3]))
        else:
            td.set_non_tensor("s", "old")
        if dest == "shared":
            td.share_memory_()
        elif dest == "memmap":
            td.memmap_(tmpdir)
        cls = type(td.get("s"))
        rows = NonTensorData("old", batch_size=shape).maybe_to_stack()
        source = TensorDict(x=torch.ones(shape[0]), s=rows, batch_size=shape[:1])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            td.update_(source)
        assert not [w for w in caught if "skipped" in str(w.message)]
        assert (td["x"] == 1).all()
        assert type(td.get("s")) is cls
        assert td.get("s").tolist() == ["old"] * 3

    @pytest.mark.parametrize("cls", [NonTensorData, MetaData])
    @pytest.mark.parametrize("batch_size", [[], [3]])
    @pytest.mark.parametrize("tags", [["p"], ["p", "q", "r"], [["p", "q"], ["r", "s"]]])
    def test_update__equal_list_into_data_silent(self, tags, batch_size, cls):
        # a dict's list of strings becomes a NonTensorStack, also where the
        # entry holds the list as one value
        td = TensorDict(x=torch.zeros(3), batch_size=batch_size)
        entry = cls(tags, batch_size=td.batch_size)
        td.set("tags", entry)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            td.update_({"x": torch.ones(3), "tags": [tag[:] for tag in tags]})
        assert (td["x"] == 1).all()
        assert td.get("tags") is entry
        assert td["tags"] == tags

    @pytest.mark.parametrize("cls", [NonTensorData, MetaData])
    def test_update__other_list_into_data_warns(self, cls):
        td = TensorDict(x=torch.zeros(3), tags=cls(["p", "q"]))
        with pytest.warns(UserWarning, match=r"update_\(\) skipped .*'tags'"):
            td.update_({"x": torch.ones(3), "tags": ["r", "s"]})
        assert td["tags"] == ["p", "q"]

    @pytest.mark.parametrize("rows", [1, 0])
    def test_update__rows_into_empty_data_silent(self, rows):
        # an empty selection has nothing to write
        td = TensorDict(x=torch.zeros(3), s=NonTensorData("x", batch_size=[3]))
        td.batch_size = [3]
        source = TensorDict(x=torch.ones(1), s=NonTensorStack("y"), batch_size=[1])
        empty = td[torch.zeros(3, dtype=torch.bool)]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            empty.update_(source[:rows])
        assert empty.get("s").tolist() == []
        assert empty.batch_size == torch.Size([0])

    @pytest.mark.parametrize("dest", ["data", "data_2d", "meta", "lazy"])
    @pytest.mark.parametrize(
        "make",
        [
            lambda: np.arange(4),
            lambda: torch.arange(4),
            lambda: float("nan"),
            lambda: {"k": np.arange(2), "v": [torch.arange(2), float("nan")]},
        ],
        ids=["array", "tensor", "nan", "dict"],
    )
    def test_update__equal_rows_without_one_truth_value(self, make, dest):
        # rows equal to a value that == compares by element, or finds
        # different from itself, leave the entry and its value as they are
        cls = MetaData if dest == "meta" else NonTensorData
        shape = [3, 2] if dest == "data_2d" else [3]
        td = TensorDict(
            x=torch.zeros(3), s=cls(make(), batch_size=shape), batch_size=[3]
        )
        entry = td.get("s")
        value = entry.data
        rows = NonTensorStack(*[NonTensorData(make()) for _ in range(3)])
        if dest == "data_2d":
            rows = torch.stack([rows, rows], 1)
        source = TensorDict(x=torch.ones(3), s=rows, batch_size=[3])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if dest == "lazy":
                lazy_stack([td, td.clone()]).update_(lazy_stack([source, source]))
            else:
                td.update_(source)
        assert not [w for w in caught if "skipped" in str(w.message)]
        assert (td["x"] == 1).all()
        assert td.get("s") is entry
        assert td.get("s").data is value

    def test_update__rows_that_cannot_be_compared_warn(self):
        # torch.equal raises for meta tensors: update_ warns, and does not raise
        td = TensorDict(x=torch.zeros(3), batch_size=[3])
        td.set("s", NonTensorData(torch.zeros(2, device="meta"), batch_size=[3]))
        entry = td.get("s")
        rows = [NonTensorData(torch.zeros(2, device="meta")) for _ in range(3)]
        source = TensorDict(x=torch.ones(3), s=NonTensorStack(*rows), batch_size=[3])
        with pytest.warns(UserWarning, match=r"update_\(\) skipped .*'s'"):
            td.update_(source)
        assert (td["x"] == 1).all()
        assert td.get("s") is entry

    @pytest.mark.parametrize("locked", [False, True])
    @pytest.mark.parametrize("kind", ["str", "int", "rows"])
    @pytest.mark.parametrize("nested_first", [True, False])
    @pytest.mark.parametrize("write", ["update_", "update_clone", "copy_"])
    def test_update__missing_node_keeps_same_name_entry(
        self, write, nested_first, kind, locked
    ):
        # #3605: a sub-tensordict of the source that the destination lacks is
        # skipped. Its non-tensor entries are not written into the entries of
        # the same name one level up, in the destination or in the source.
        if kind == "str":
            old, top, nested = "old", "obs text", "next text"
        elif kind == "int":
            old, top, nested = NonTensorData(0), NonTensorData(3), NonTensorData(7)
        else:
            old = NonTensorStack("r0", "r1")
            top = NonTensorStack("o0", "o1")
            nested = NonTensorStack("n0", "n1")
        td = TensorDict(reward=torch.zeros(2), text=old, batch_size=[2])
        if locked:
            td.lock_()
        entries = {"reward": torch.ones(2), "next": {"text": nested}, "text": top}
        if not nested_first:
            entries["next"] = entries.pop("next")
        source = TensorDict(entries, batch_size=[2])
        assert (list(source.keys())[1] == "next") is nested_first
        expected = source.clone()
        if write == "update_":
            td.update_(source)
        elif write == "update_clone":
            td.update_(source, clone=True)
        else:
            td.copy_(source)
        assert (td["reward"] == 1).all()
        assert list(td.keys()) == ["reward", "text"]
        assert td.get("text").tolist() == expected.get("text").tolist()
        assert list(source.keys()) == list(expected.keys())
        assert source.get("text").tolist() == expected.get("text").tolist()
        assert (
            source.get(("next", "text")).tolist()
            == expected.get(("next", "text")).tolist()
        )

    @pytest.mark.parametrize("write", ["update_", "copy_"])
    def test_update__missing_node_keeps_same_name_sub_tensordict(self, write):
        # #3605: the same one level down. The sub-tensordict that the
        # destination lacks holds a sub-tensordict, whose name is also the
        # name of a sub-tensordict of the source one level up.
        td = TensorDict(
            reward=torch.zeros(2),
            sub=TensorDict(text="old", batch_size=[2]),
            batch_size=[2],
        )
        source = TensorDict(
            reward=torch.ones(2),
            sub=TensorDict(text="top sub", batch_size=[2]),
            next=TensorDict(
                sub=TensorDict(text="next sub", batch_size=[2]), batch_size=[2]
            ),
            batch_size=[2],
        )
        getattr(td, write)(source)
        assert (td["reward"] == 1).all()
        assert list(td.keys()) == ["reward", "sub"]
        assert td["sub", "text"] == "top sub"
        assert source["sub", "text"] == "top sub"
        assert source["next", "sub", "text"] == "next sub"

    def test_update__missing_node_unchanged_cases(self):
        # #3605: the neighbours of the fixed case behave as before
        def make():
            td = TensorDict(reward=torch.zeros(2), text="old", batch_size=[2])
            source = TensorDict(
                reward=torch.ones(2),
                next=TensorDict(text="next text", obs=torch.ones(2), batch_size=[2]),
                text="obs text",
                batch_size=[2],
            )
            return td, source

        # a nested tensor that the destination lacks is skipped, and the
        # top-level non-tensor entry is written
        td, source = make()
        del source["next", "text"]
        td.update_(source)
        assert (td["reward"] == 1).all()
        assert td["text"] == "obs text"
        assert list(td.keys()) == ["reward", "text"]
        td, source = make()
        td.update_(source, keys_to_update=["reward", "text"])
        assert td["text"] == "obs text" and source["text"] == "obs text"
        assert list(td.keys()) == ["reward", "text"]
        td, source = make()
        td.update(source, inplace=True)
        assert td["text"] == "obs text" and source["text"] == "obs text"
        assert td["next", "text"] == "next text"

    def test_apply_own_batch_size_with_rows_then_use(self):
        # #4298: kept as one string per row, the entry made these raise
        td = TensorDict(
            a=torch.ones(3, 4), s=NonTensorStack("x", "y", "z"), batch_size=[3]
        )
        for out in (
            td.apply(lambda x: x[:, -1], batch_size=td.batch_size),
            td.named_apply(lambda name, x: x[:, -1], batch_size=td.batch_size),
        ):
            assert out.mean()["a"] == 1
            assert (out.sum(0)["a"] == 3).all()
            other = TensorDict(a=torch.zeros(3), batch_size=[3])
            assert torch.cat([out, other])["a"].shape == (6,)
            assert torch.stack([out, other])["a"].shape == (2, 3)

    def test_apply_default_missing_node_operands(self):
        # #3605: under a sub-tensordict that the other tensordict lacks, a
        # leaf whose name the parent does not hold is paired with the default,
        # not with itself, and the leaves of the tensordict are not changed
        td = TensorDict(
            reward=torch.ones(2),
            next=TensorDict(other="x", obs=torch.full((2,), 2.0), batch_size=[2]),
            text="obs text",
            batch_size=[2],
        )
        other = TensorDict(reward=torch.zeros(2), text="old", batch_size=[2])
        seen = {}

        def fn(x, y):
            seen[x[0].item() if isinstance(x, torch.Tensor) else x.data] = y
            return x

        td.apply(
            fn,
            other,
            default=None,
            is_leaf=lambda cls: issubclass(
                cls, (torch.Tensor, NonTensorData, NonTensorStack)
            ),
        )
        # keyed by the value of the leaf of td
        assert set(seen) == {1.0, 2.0, "x", "obs text"}
        assert seen["x"] is None
        assert seen[2.0] is None
        assert (seen[1.0] == 0).all()
        assert seen["obs text"].data == "old"
        assert td["text"] == "obs text" and td["next", "other"] == "x"

    @pytest.mark.parametrize("label", [False, True])
    @pytest.mark.parametrize("write", ["update_", "copy_"])
    def test_update__missing_node_same_name_tensorclass(self, write, label):
        # #3605: the entry of the same name one level up is a tensorclass
        # whose __post_init__ reads a field. It is not built again, and with
        # a non-tensor field, that field is not written into the source.
        if label:

            @tensorclass
            class Obs:
                pixels: torch.Tensor
                label: str

                def __post_init__(self):
                    self.pixels = self.pixels.float()

        else:

            @tensorclass
            class Obs:
                pixels: torch.Tensor

                def __post_init__(self):
                    self.pixels = self.pixels.float()

        def obs(value):
            kwargs = {"label": f"label {value}"} if label else {}
            return Obs(pixels=torch.full((2,), value), batch_size=[2], **kwargs)

        td = TensorDict(reward=torch.zeros(2), obs=obs(0), task="old", batch_size=[2])
        source = TensorDict(
            reward=torch.ones(2),
            next=TensorDict(obs=obs(2), done=torch.zeros(2), batch_size=[2]),
            obs=obs(1),
            task="pick",
            batch_size=[2],
        )
        getattr(td, write)(source)
        assert (td["reward"] == 1).all()
        assert list(td.keys()) == ["reward", "obs", "task"]
        assert td["task"] == "pick"
        assert (td["obs"].pixels == 1).all()
        assert (source["obs"].pixels == 1).all()
        assert (source["next", "obs"].pixels == 2).all()
        if label:
            assert td["obs"].label == "label 1"
            assert source["obs"].label == "label 1"
            assert source["next", "obs"].label == "label 2"

    @pytest.mark.parametrize("keys_to_update", [["obs"], ["reward", "obs"]])
    def test_update__missing_node_keys_to_update_tensorclass(self, keys_to_update):
        # #3605: keys_to_update names a tensorclass that both sides hold. The
        # source's holds a nested tensordict that the destination's lacks,
        # with an entry named like a non-tensor field of the tensorclass.
        @tensorclass
        class Obs:
            pixels: torch.Tensor
            text: str
            inner: TensorDict = None

        td = TensorDict(
            reward=torch.zeros(2),
            obs=Obs(pixels=torch.zeros(2), text="old", batch_size=[2]),
            batch_size=[2],
        )
        source = TensorDict(
            reward=torch.ones(2),
            obs=Obs(
                pixels=torch.ones(2),
                text="obs text",
                inner=TensorDict(text="inner text", batch_size=[2]),
                batch_size=[2],
            ),
            batch_size=[2],
        )
        td.update_(source, keys_to_update=keys_to_update)
        assert (td["reward"] == ("reward" in keys_to_update)).all()
        assert (td["obs"].pixels == 1).all()
        assert td["obs"].text == "obs text"
        assert td["obs"].inner is None
        assert source["obs"].text == "obs text"
        assert source["obs"].inner["text"] == "inner text"

    @pytest.mark.parametrize("write", ["update_", "copy_"])
    def test_update__missing_node_cyclic_value(self, write):
        # #3605: a value that contains itself, under the same name in the
        # sub-tensordict that the destination lacks and one level up, is not
        # copied
        value = {"a": 1}
        value["self"] = value
        td = TensorDict(reward=torch.zeros(2), text="old", batch_size=[2])
        source = TensorDict(
            reward=torch.ones(2),
            next=TensorDict(text=NonTensorData(value, batch_size=[2]), batch_size=[2]),
            text=NonTensorData(value, batch_size=[2]),
            batch_size=[2],
        )
        getattr(td, write)(source)
        assert (td["reward"] == 1).all()
        assert list(td.keys()) == ["reward", "text"]
        assert td["text"]["self"]["a"] == 1
        assert source["text"] is value
        assert source["next", "text"] is value

    @pytest.mark.parametrize("write", ["update_", "copy_"])
    def test_update__missing_node_shared_source(self, write):
        # #3605: the same with a source in shared memory
        td = TensorDict(reward=torch.zeros(2), text="old", batch_size=[2])
        source = TensorDict(
            reward=torch.ones(2),
            next=TensorDict(text="next text", batch_size=[2]),
            text="obs text",
            batch_size=[2],
        ).share_memory_()
        getattr(td, write)(source)
        assert (td["reward"] == 1).all()
        assert td["text"] == "obs text"
        assert source["text"] == "obs text"
        assert source["next", "text"] == "next text"

    @pytest.mark.parametrize("write", ["update_", "copy_"])
    def test_update__missing_node_shared_source_no_warning(self, write):
        # #3605: a source in shared memory with an int in the sub-tensordict
        # that the destination lacks, under the name of a string one level
        # up. The shared buffer of that string cannot store an int, so the
        # write into it was skipped with the warning "update_() skipped the
        # non-tensor entries [('next', 'text')]", for a destination that is
        # not shared and does not hold that key.
        td = TensorDict(reward=torch.zeros(2), text="old", batch_size=[2])
        source = TensorDict(
            reward=torch.ones(2),
            next=TensorDict(text=NonTensorData(5), batch_size=[2]),
            text="obs text",
            batch_size=[2],
        ).share_memory_()
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            getattr(td, write)(source)
        assert not [w for w in record if "skipped" in str(w.message)]
        assert (td["reward"] == 1).all()
        assert td["text"] == "obs text"
        assert source["text"] == "obs text"
        assert source["next", "text"] == 5

    @pytest.mark.parametrize("write", ["update_", "copy_"])
    def test_update__missing_node_rows_under_same_name(self, write):
        # #3605: per-row strings in the sub-tensordict that the destination
        # lacks, under the name of a single value one level up. Where no
        # tensor of the source matches a tensor of the destination, the write
        # into that value raised "Cannot update a NonTensorDataBase with a
        # NonTensorStack object".
        td = TensorDict(text="old", batch_size=[2])
        source = TensorDict(
            next=TensorDict(text=NonTensorStack("a", "b"), batch_size=[2]),
            text="top",
            batch_size=[2],
        )
        getattr(td, write)(source)
        assert list(td.keys()) == ["text"]
        assert td["text"] == "top"
        assert source["text"] == "top"
        assert source.get(("next", "text")).tolist() == ["a", "b"]

    def test_named_apply_is_leaf_nontensor_missing_node(self):
        # #3605: only update_ and copy_ skip entries. With is_leaf_nontensor,
        # named_apply calls its function for every leaf of the tensordict,
        # also under a sub-tensordict that the other tensordict lacks.
        td = TensorDict(
            reward=torch.ones(2),
            next=TensorDict(text="next text", obs=torch.ones(2), batch_size=[2]),
            text="obs text",
            batch_size=[2],
        )
        other = TensorDict(reward=torch.zeros(2), text="old", batch_size=[2])
        seen = []
        td.named_apply(
            lambda name, x, y: seen.append(name),
            other,
            default=None,
            nested_keys=True,
            is_leaf=is_leaf_nontensor,
        )
        assert seen == ["reward", ("next", "text"), ("next", "obs"), "text"]
        assert td["text"] == "obs text" and td["next", "text"] == "next text"

    @pytest.mark.parametrize("default", [None, 0])
    def test_apply_is_leaf_nontensor_missing_node_gets_default(self, default):
        # #3630: under a sub-tensordict that the other tensordict lacks, a
        # non-tensor leaf is paired with the default, not with the entry of
        # the same name one level up
        td = TensorDict(
            text="root",
            next=TensorDict(text="nested", obs=torch.ones(2), batch_size=[2]),
            batch_size=[2],
        )
        other = TensorDict(text="other root", batch_size=[2])
        pairs = {}

        def record(x, y):
            if not isinstance(x, torch.Tensor):
                pairs[x.data] = y if y is default else y.data

        td.apply(record, other, default=default, is_leaf=is_leaf_nontensor)
        assert pairs == {"root": "other root", "nested": default}

    @pytest.mark.parametrize("compiled", [False, True])
    @pytest.mark.parametrize("kind", ["tensor", "str", "tensorclass"])
    def test_merge_tensordicts_missing_node(self, kind, compiled):
        # #3605: merge_tensordicts does not write into its operands, and is
        # as before where the second tensordict lacks a sub-tensordict of
        # the first that holds an entry of the same name as its parent
        @tensorclass
        class Obs:
            pixels: torch.Tensor

            def __post_init__(self):
                self.pixels = self.pixels.float()

        def obs(value):
            if kind == "tensor":
                return torch.full((2,), value)
            if kind == "str":
                return f"obs {value}"
            return Obs(pixels=torch.full((2,), value), batch_size=[2])

        def value(entry):
            if kind == "tensor":
                return entry.tolist()
            if kind == "str":
                return entry
            return entry.pixels.tolist()

        td = TensorDict(
            reward=torch.ones(2),
            obs=obs(1),
            next=TensorDict(obs=obs(2), done=torch.zeros(2), batch_size=[2]),
            batch_size=[2],
        )
        other = TensorDict(reward=torch.zeros(2), obs=obs(0), batch_size=[2])
        merge = merge_tensordicts
        if compiled:
            merge = torch.compile(merge_tensordicts, backend="eager")
        result = merge(td, other)
        assert set(result.keys(True, True, is_leaf=is_leaf_nontensor)) == set(
            td.keys(True, True, is_leaf=is_leaf_nontensor)
        )
        assert (result["reward"] == 1).all()
        assert (result["next", "done"] == 0).all()
        for td_ in (result, td):
            assert value(td_["obs"]) == value(obs(1))
            assert value(td_["next", "obs"]) == value(obs(2))
        assert value(other["obs"]) == value(obs(0))

    @pytest.mark.parametrize(
        "source",
        [
            ["p", "q", "r"],
            ["p"],
            [["p", "q"], ["p", "q"], ["p", "q"]],
            [["p", "q", "r"], ["p", "q", "r"]],
        ],
    )
    @pytest.mark.parametrize(
        "write", ["update_", "copy_", "update", "update_inplace", "update_locked"]
    )
    def test_update__stack_row_count_mismatch_writes_nothing(self, source, write):
        # #3531: a NonTensorStack updated from a NonTensorStack with another
        # number of rows raises before it writes any row
        nested = isinstance(source[0], list)
        if nested:
            s = NonTensorStack(NonTensorStack("a", "b"), NonTensorStack("c", "d"))
            other = NonTensorStack(*[NonTensorStack(*row) for row in source])
        else:
            s = NonTensorStack("a", "b")
            other = NonTensorStack(*source)
        expected = s.tolist()
        if write == "update_locked":
            s.lock_()
            write = "update_"
        with pytest.raises(ValueError, match="Cannot update a NonTensorStack with 2"):
            if write == "update_inplace":
                s.update(other, inplace=True)
            else:
                getattr(s, write)(other)
        assert s.tolist() == expected

    def test_update__stack_row_count_mismatch_memmap_keeps_folder(self, tmp_path):
        # #3531: the row-count check runs before the memmap folder is removed
        td = TensorDict(s=NonTensorStack("a", "b"), batch_size=[2]).memmap_(tmp_path)
        s = td.get("s")
        with pytest.raises(ValueError, match="Cannot update a NonTensorStack with 2"):
            s.update_(NonTensorStack("p", "q", "r"))
        assert s.tolist() == ["a", "b"]
        assert TensorDict.load_memmap(tmp_path).get("s").tolist() == ["a", "b"]

    @pytest.mark.parametrize(
        "write,fail",
        [
            ("update_", "unpicklable"),
            ("update_", "rows_with_batch_dim"),
            ("update_inplace", "unpicklable"),
            ("update_inplace", "rows_with_batch_dim"),
            ("set_", "unpicklable"),
            ("set_", "rows_with_batch_dim"),
            ("load_state_dict", "unpicklable"),
        ],
    )
    def test_memmap_stack_failed_write_keeps_files(self, tmp_path, write, fail):
        # #4398: a write that raised deleted the saved rows from the folder
        def make(*rows):
            return TensorDict(s=NonTensorStack(*rows), batch_size=[3])

        def files():
            return {file.name: file.read_bytes() for file in (tmp_path / "s").iterdir()}

        td = make("a", "b", "c").memmap_(tmp_path)
        (tmp_path / "s" / "stale.txt").write_bytes(b"not part of the entry")
        before = files()
        if fail == "unpicklable":
            source = make("d", threading.Lock(), "f")
        else:
            source = make(*[NonTensorStack("d", "e")] * 3)
        with pytest.raises((TypeError, ValueError)):
            if write == "update_":
                td.get("s").update_(source.get("s"))
            elif write == "update_inplace":
                td.update(source, inplace=True)
            elif write == "set_":
                td.set_("s", source.get("s"))
            else:
                td.load_state_dict(source.state_dict())
        assert files() == before
        assert TensorDict.load_memmap(tmp_path).get("s").tolist() == ["a", "b", "c"]
        # a write that works still replaces the whole folder
        td.get("s").update_(NonTensorStack("g", "h", "i"))
        assert files().keys() == {"meta.json"}
        assert TensorDict.load_memmap(tmp_path).get("s").tolist() == ["g", "h", "i"]

    @pytest.mark.parametrize(
        "rows",
        [
            ("new", "text"),
            (1, 0.5),
            ({"id": 0}, {"id": [1]}),
            ([1, 2], ["a"]),
            ("new", {1: 2}),
            (["a", "b"], {3}),
        ],
        ids=["str", "number", "dict", "list", "str_and_dict", "list_and_set"],
    )
    @pytest.mark.parametrize("kind", ["rows", "nested_stack", "rows_with_batch_dim"])
    @pytest.mark.parametrize("method", ["memmap", "memmap_"])
    def test_memmap_stack_shared_unlocked(self, tmp_path, rows, kind, method):
        # #4422: after unlock_(), the save raised for a string or a number per row,
        # and wrote a dict or a list as the address of the process that holds it
        def make(*rows):
            batch_size = [3] if kind == "rows_with_batch_dim" else []
            rows = [NonTensorData(row, batch_size=batch_size) for row in rows]
            if kind == "nested_stack":
                rows = [NonTensorStack(*rows), NonTensorStack(*rows[::-1])]
            return TensorDict(s=NonTensorStack(*rows), batch_size=[2])

        make("old", "older").memmap(tmp_path)
        expected = make(*rows).get("s").tolist()
        td = make(*rows).share_memory_()
        td.unlock_()
        getattr(td, method)(tmp_path)
        loaded = TensorDict.load_memmap(tmp_path, allow_pickle=True)
        # a shared dict or list does not equal its value
        assert loaded.get("s").tolist() == expected

    def test_memmap_stack_shared_unlocked_lock_held(self, tmp_path):
        # #4422: a process that was killed can hold the lock of a row forever. The
        # save waits at most a second in all, and raises, because the value can be
        # half written
        row = TensorDict(s="a").share_memory_()
        row.unlock_()
        td = TensorDict(s=NonTensorStack(*[row.get("s")] * 100), batch_size=[100])
        errors = []

        def save():
            try:
                td.memmap(tmp_path)
            except RuntimeError as err:
                errors.append(str(err))

        with row.get("s")._non_tensordict["data"].get_lock():
            writer = threading.Thread(target=save, daemon=True)
            writer.start()
            writer.join(60)
            assert not writer.is_alive()
        assert len(errors) == 1
        assert "should only be shared between processes" in errors[0]
        td.memmap(tmp_path)
        assert TensorDict.load_memmap(tmp_path).get("s").tolist() == ["a"] * 100

    @pytest.mark.parametrize("error", [TimeoutError, RuntimeError])
    def test_shared_value_read_interrupted(self, tmp_path, monkeypatch, error):
        # #4422: an exception that a signal handler raises while the process with
        # the values answers ends the save, and is not taken for an unreadable value
        def read(nontensor):
            raise error("from a signal handler")

        td = TensorDict(s=NonTensorStack({"a": 1}, {"a": 2}), batch_size=[2])
        td.share_memory_()
        one = TensorDict(s=NonTensorData({"a": 1})).share_memory_()
        state_dict = one.state_dict()
        td.unlock_()
        tc = sys.modules["tensordict.tensorclass"]
        monkeypatch.setattr(tc, "_from_shared_nontensor", read)
        with pytest.raises(error, match="from a signal handler"):
            td.memmap(tmp_path)
        with pytest.raises(error, match="from a signal handler"):
            torch.save(state_dict, io.BytesIO())

    def test_memmap_stack_shared_unlocked_beside_proxies(self, tmp_path, monkeypatch):
        # #4422: the save leaves alone the dicts that the user shares, and those
        # whose process has ended or dropped them. It still raises for a string
        # next to such a dict
        def make(*rows):
            string = NonTensorData("a").share_memory_()
            string.unlock_()
            td = TensorDict(s=NonTensorStack(string, string), batch_size=[2])
            td["proxies"] = NonTensorStack(*map(NonTensorData, rows))
            td["both"] = NonTensorStack(string, NonTensorData(rows[0]))
            return td

        def check(td, path):
            with pytest.raises(RuntimeError, match="SynchronizedString"):
                td.memmap(path)
            del td["both"]
            td.memmap(path)
            loaded = TensorDict.load_memmap(path / "s")
            assert loaded.tolist() == ["a", "a"]

        with mp.Manager() as manager:
            rows = [manager.dict(k=1), manager.list([1])]
            check(make(*rows), tmp_path / "user")
            loaded = TensorDict.load_memmap(tmp_path / "user", allow_pickle=True)
            saved = loaded.get("proxies").tolist()
            assert list(map(type, saved)) == list(map(type, rows))
            rows[0]["k"] = 2
            assert saved[0]["k"] == 2

        tc = sys.modules["tensordict.tensorclass"]
        with mp.Manager() as manager:
            monkeypatch.setattr(tc, "_MP_MANAGER", manager)
            ended = NonTensorData({"k": 1}).share_memory_()
            ended.unlock_()
            dropped = NonTensorData({"k": 1}).share_memory_()
            dropped.unlock_()
            # what a worker holds once the process that shared the dict drops it
            dropped.data._close()
            with pytest.raises(RemoteError):
                dropped.data.copy()
            check(make(dropped.data, dropped.data), tmp_path / "dropped")
        check(make(ended.data, ended.data), tmp_path / "ended")

    @pytest.mark.skipif(os.name == "nt", reason="needs links and POSIX permissions")
    @pytest.mark.parametrize("folder", ["symlink", 0o500, 0o300, 0o600])
    def test_memmap_stack_update__folder_not_deletable(self, tmp_path, folder):
        # #4398: a folder that can't be replaced raises before the rows change
        s = NonTensorStack("a", "b").memmap_(tmp_path / "s")
        if folder == "symlink":
            (tmp_path / "s").rename(tmp_path / "target")
            (tmp_path / "s").symlink_to(tmp_path / "target")
        else:
            (tmp_path / "s").chmod(folder)
        try:
            access = os.access(tmp_path / "s", os.R_OK | os.W_OK | os.X_OK)
            if access and folder != "symlink":
                pytest.skip("root can write to any folder")
            with pytest.raises(OSError):
                s.update_(NonTensorStack("c", "d"))
        finally:
            (tmp_path / "s").chmod(0o700)
        assert s.tolist() == ["a", "b"]
        assert TensorDict.load_memmap(tmp_path / "s").tolist() == ["a", "b"]

    def test_memmap_stack_update__read_only_parent(self, tmp_path):
        # #4398: the write emptied a folder that its parent can't remove, then raised
        path = tmp_path / "parent" / "s"
        s = NonTensorStack("a", "b").memmap_(path)
        (path / "stale.txt").write_bytes(b"not part of the entry")
        path.parent.chmod(0o500)
        try:
            s.update_(NonTensorStack("c", "d"))
        finally:
            path.parent.chmod(0o700)
        assert s.tolist() == ["c", "d"]
        assert [file.name for file in path.iterdir()] == ["meta.json"]
        assert TensorDict.load_memmap(path).tolist() == ["c", "d"]

    def test_memmap_stack_update__failed_move(self, tmp_path, monkeypatch):
        # #4398: a write that can't put its file in place keeps the saved rows
        s = NonTensorStack("a", "b").memmap_(tmp_path)

        def refuse(src, dst):
            raise PermissionError(dst)

        with monkeypatch.context() as patch:
            patch.setattr(os, "replace", refuse)
            with pytest.raises(PermissionError):
                s.update_(NonTensorStack("c", "d"))
        assert os.listdir(tmp_path) == ["meta.json"]
        assert NonTensorStack.load_memmap(tmp_path).tolist() == ["a", "b"]

    @pytest.mark.parametrize("finishes_first", [0, 1])
    @pytest.mark.parametrize("rows", ["long", "pickled"])
    def test_memmap_stack_update__lockstep(
        self, tmp_path, monkeypatch, rows, finishes_first
    ):
        # #4398: two writes at the same moment returned, but left a file with
        # the bytes of both, or a meta.json that names a deleted pickle.pkl
        sources = [
            NonTensorStack("c", "d"),
            NonTensorStack("e" * 9, "f") if rows == "long" else NonTensorStack({1}, 2),
        ]
        stacks = [NonTensorStack("a", "b").memmap_(tmp_path) for _ in sources]
        both, done = threading.Barrier(2, timeout=30), threading.Event()
        seen, returned = set(), []

        def paused_open(file, mode="r", *args, **kwargs):
            # both writes wait for each other before and after they open their
            # first file, and then one of them runs to its end
            ident = threading.current_thread().name
            if mode != "wb" or ident in seen:
                return open(file, mode, *args, **kwargs)
            seen.add(ident)
            both.wait()
            result = open(file, mode, *args, **kwargs)
            both.wait()
            if ident != str(finishes_first):
                assert done.wait(timeout=30)
            return result

        def write(i):
            try:
                stacks[i].update_(sources[i])
                returned.append(sources[i].tolist())
            finally:
                if i == finishes_first:
                    done.set()

        module = sys.modules[NonTensorStack.__module__]
        monkeypatch.setattr(module, "open", paused_open, raising=False)
        threads = [
            threading.Thread(target=write, args=(i,), name=str(i)) for i in (0, 1)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=60)
        monkeypatch.undo()
        assert len(seen) == len(returned) == 2
        loaded = NonTensorStack.load_memmap(tmp_path, allow_pickle=True)
        assert loaded.tolist() in returned

    @pytest.mark.parametrize("before", ["json", "pickled"])
    @pytest.mark.parametrize("outer", ["json", "pickled"])
    @pytest.mark.parametrize("inner", ["json", "pickled"])
    def test_memmap_stack_update__write_inside_write(
        self, tmp_path, monkeypatch, before, outer, inner
    ):
        # #4398: a write that runs between any two steps of another one. The
        # folder also loads at each step, where a process can be killed.
        rows = {"json": ["c", "d"], "pickled": [{1}, 2]}
        old = ["a", "b"] if before == "json" else [{0}, "b"]
        new_outer, new_inner = rows[outer], [rows[inner][0], "inner"]
        module = sys.modules[NonTensorStack.__module__]

        def load(path):
            return NonTensorStack.load_memmap(path, allow_pickle=True).tolist()

        def run(step):
            # Returns whether the outer write had a step with this number
            path = tmp_path / str(step)
            first, second = (NonTensorStack(*old).memmap_(path) for _ in range(2))
            calls, returned = itertools.count(), []

            def hooked(fn):
                def call(*args, **kwargs):
                    result = fn(*args, **kwargs)
                    if next(calls) == step:
                        assert load(path) in (old, new_outer)
                        second.update_(NonTensorStack(*new_inner))
                        returned.append(new_inner)
                    return result

                return call

            with monkeypatch.context() as patch:
                patch.setattr(module, "open", hooked(open), raising=False)
                for name in ("replace", "listdir", "unlink"):
                    patch.setattr(os, name, hooked(getattr(os, name)))
                first.update_(NonTensorStack(*new_outer))
                returned.append(new_outer)
            assert load(path) in returned
            return new_inner in returned

        step = 0
        while run(step):
            step += 1
        assert step >= 3

    def test_update__stack_row_count_unchanged_cases(self):
        # #3531: the cases next to the row-count check keep their behaviour
        s = NonTensorStack("a", "b")
        s.update_(NonTensorStack("p", "q"))
        assert s.tolist() == ["p", "q"]
        s.update_(NonTensorData("z"))
        assert s.tolist() == ["z", "z"]
        # a 1-d source broadcasts over the rows of a 2-d stack
        s = NonTensorStack(NonTensorStack("a", "b"), NonTensorStack("c", "d"))
        s.update_(NonTensorStack("p", "q"))
        assert s.tolist() == [["p", "p"], ["q", "q"]]
        # a locked non-inplace update keeps its lock error
        s = NonTensorStack("a", "b").lock_()
        with pytest.raises(RuntimeError, match="Cannot modify locked TensorDict"):
            s.update(NonTensorStack("p", "q", "r"))
        assert s.tolist() == ["a", "b"]

    @pytest.mark.parametrize("mode", ["shared", "memmap", "memmap_shared"])
    @pytest.mark.parametrize("stack", [False, True])
    @pytest.mark.parametrize("write", ["update_", "copy_"])
    def test_shared_inplace_write_skips_non_tensor(self, mode, stack, write):
        # update_ and copy_ write the tensor leaves of a shared or memmapped
        # tensordict, and skip with a warning the non-tensor values that its
        # shared buffers cannot store, such as None
        def make(x):
            s = NonTensorStack(None, None) if stack else NonTensorData(None)
            return TensorDict(x=torch.full((2,), x), s=s, batch_size=[2])

        td = make(0.0)
        if mode == "shared":
            td.share_memory_()
        else:
            td.memmap_(share_non_tensor=mode == "memmap_shared")
        if mode == "memmap":
            # without shared buffers, the memmapped values are rewritten
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                getattr(td, write)(make(1.0))
        else:
            with pytest.warns(
                UserWarning, match=r"skipped the non-tensor entries \['s'\]"
            ) as record:
                getattr(td, write)(make(1.0))
            assert record[0].filename == __file__
        assert (td["x"] == 1).all()
        assert td.get("s").tolist() == [None, None]

    @pytest.mark.parametrize("mode", ["shared", "memmap", "memmap_shared"])
    @pytest.mark.parametrize("with_tensor", [False, True])
    @pytest.mark.parametrize("keys_to_update", [False, True])
    def test_shared_update__non_tensor(self, mode, with_tensor, keys_to_update):
        # update_ on a shared or memmapped tensordict writes the non-tensor
        # values that its storage can store, and skips the others with a
        # warning, whether or not the source also holds a tensor (#2487)
        td = TensorDict(a=torch.zeros(3), batch_size=[3])
        td.set_non_tensor("s", "hello")
        td.set_non_tensor("i", 3)
        td.set_non_tensor("f", 1.5)
        td.set_non_tensor("by", b"xx")
        td.set_non_tensor("n", None)
        td.set_non_tensor("j", 4)
        td.set_non_tensor("l", [1])
        td.set_non_tensor("d", {"x": 1})
        if mode == "shared":
            td.share_memory_()
        else:
            td.memmap_(share_non_tensor=mode == "memmap_shared")

        def update_(entries):
            source = TensorDict(batch_size=[3])
            for key, value in entries.items():
                source.set_non_tensor(key, value)
            if with_tensor:
                source["a"] = torch.ones(3)
            kwargs = {"keys_to_update": list(source.keys())} if keys_to_update else {}
            return td.update_(source, **kwargs)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            # a shared list takes any iterable and a shared dict any pairs,
            # as their extend and update do
            update_({"s": "bye", "i": 7, "f": 2, "l": "ab", "d": [("k", 2)]})
        assert td["s"] == "bye" and td["i"] == 7 and td["f"] == 2
        if mode == "memmap":
            assert td["l"] == "ab" and td["d"] == [("k", 2)]
        else:
            assert td["l"] == ["a", "b"] and td["d"] == {"k": 2}
        assert (td["a"] == float(with_tensor)).all()
        entries = {"s": 5, "i": "x", "f": "y", "by": b"yy", "n": "z", "l": 5, "d": "ab"}
        # an array converts to a scalar only if it has one element
        array = np.array([1, 2])
        if mode == "memmap":
            # without shared buffers, any value is stored
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                update_({**entries, "j": array})
            assert {key: td[key] for key in entries} == entries
            assert td["j"] is array
        else:
            with pytest.warns(
                UserWarning, match="skipped the non-tensor entries"
            ) as record:
                update_({**entries, "j": array})
            assert len(record) == 1
            assert record[0].filename == __file__
            assert f"entries {[*entries, 'j']} of" in str(record[0].message)
            assert td["s"] == "bye" and td["i"] == 7 and td["f"] == 2
            assert td["by"] == b"xx" and td["n"] is None and td["j"] == 4
            assert td["l"] == ["a", "b"] and td["d"] == {"k": 2}
        if mode == "shared":
            # a shallow copy shares the values
            td.copy().update_({"s": "copied", "a": torch.full((3,), 2.0)})
            assert td["s"] == "copied" and (td["a"] == 2).all()

    @pytest.mark.parametrize("mode", ["shared", "memmap_shared"])
    @pytest.mark.parametrize("with_tensor", [False, True])
    def test_shared_update__iterator(self, mode, with_tensor):
        # The manager of a shared list or dict cannot pickle a generator: it is
        # skipped with a warning and not read. Other iterators are read once.
        td = TensorDict(a=torch.zeros(3), batch_size=[3])
        td.set_non_tensor("l", [1])
        td.set_non_tensor("d", {"k": 1})
        if mode == "shared":
            td.share_memory_()
        else:
            td.memmap_(share_non_tensor=True)

        def update_(entries):
            source = TensorDict(batch_size=[3])
            for key, value in entries.items():
                source.set_non_tensor(key, value)
            if with_tensor:
                source["a"] = torch.ones(3)
            td.update_(source)

        generators = [(x for x in [1]), (x for x in [("k", 2)])]
        with pytest.warns(
            UserWarning, match=r"skipped the non-tensor entries \['l', 'd'\]"
        ) as record:
            update_({"l": generators[0], "d": generators[1]})
        assert record[0].filename == __file__
        assert [list(gen) for gen in generators] == [[1], [("k", 2)]]
        assert td["l"] == [1] and td["d"] == {"k": 1}
        assert (td["a"] == float(with_tensor)).all()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            update_({"l": ["ab", "cd"], "d": iter([("k", 2)])})
        assert td["l"] == ["ab", "cd"] and td["d"] == {"k": 2}

    @pytest.mark.parametrize("share_non_tensor", [False, True])
    @pytest.mark.parametrize("index", [1, slice(1, 3)])
    @pytest.mark.parametrize("write", ["update_", "copy_"])
    def test_memmap_stack_view_update__non_tensor(
        self, share_non_tensor, index, write, tmp_path
    ):
        # The members of a memmapped NonTensorStack are written only through
        # the stack: a view at an index skips them with a warning, and still
        # writes the tensors
        td = TensorDict(a=torch.zeros(4), batch_size=[4])
        td["s"] = NonTensorStack("a", "b", "c", "d")
        td.memmap_(tmp_path, share_non_tensor=share_non_tensor)
        view = td[index]
        source = TensorDict(a=torch.ones(view.shape), batch_size=view.shape)
        source.set_non_tensor("s", "z")
        with pytest.warns(
            UserWarning, match=r"skipped the non-tensor entries \['s'\]"
        ) as record:
            getattr(view, write)(source)
        assert record[0].filename == __file__
        expected = torch.zeros(4)
        expected[index] = 1
        assert (td["a"] == expected).all()
        assert td.get("s").tolist() == ["a", "b", "c", "d"]
        loaded = TensorDict.load_memmap(tmp_path)
        assert loaded.get("s").tolist() == ["a", "b", "c", "d"]

    @pytest.mark.parametrize(
        "route", ["update_", "update_no_tensor", "copy_", "keys_to_update"]
    )
    @pytest.mark.parametrize("unpicklable", ["lock", "ctypes_pointer"])
    def test_memmap_update__unpicklable(self, route, unpicklable, tmp_path):
        # A value that cannot be pickled is one that a memmapped tensordict
        # cannot store: update_ skips it with a warning and writes the others.
        # Pickling a lock raises a TypeError, a ctypes pointer a ValueError.
        td = TensorDict(a=torch.zeros(3), batch_size=[3])
        td.set_non_tensor("o", 1)
        td.set_non_tensor("s", "old")
        td.memmap_(tmp_path)
        source = TensorDict(batch_size=[3])
        if unpicklable == "lock":
            source.set_non_tensor("o", threading.Lock())
        else:
            source.set_non_tensor("o", ctypes.pointer(ctypes.c_int(1)))
        source.set_non_tensor("s", "new")
        if route != "update_no_tensor":
            source["a"] = torch.ones(3)
        with pytest.warns(
            UserWarning, match=r"skipped the non-tensor entries \['o'\]"
        ) as record:
            if route == "copy_":
                td.copy_(source)
            elif route == "keys_to_update":
                td.update_(source, keys_to_update=list(source.keys()))
            else:
                td.update_(source)
        assert record[0].filename == __file__
        expected_a = 0.0 if route == "update_no_tensor" else 1.0
        assert (td["a"] == expected_a).all() and td["s"] == "new"
        assert td["o"] == 1 and td.get("o").is_memmap()
        loaded = TensorDict.load_memmap(tmp_path, allow_pickle=True)
        assert loaded["o"] == 1 and loaded["s"] == "new"
        assert (loaded["a"] == expected_a).all()

    def test_ignore_lock(self):
        td = TensorDict({"a": {"b": "1"}}, batch_size=[10])
        td.lock_()
        td[0] = TensorDict({"a": {"b": "0"}}, [])
        assert td.is_locked
        assert td["a"].is_locked
        assert td[0]["a", "b"] == "0"
        assert td[1]["a", "b"] == "1"

    PAIRS = [
        ("something", "something else"),
        (0, 1),
        (0.0, 1.0),
        ([0, "something", 2], [9, "something else", 11]),
        ({"key1": 1, 2: 3}, {"key1": 4, 5: 6}),
    ]

    @pytest.mark.parametrize("pair", PAIRS)
    @pytest.mark.parametrize("strategy", ["shared", "memmap"])
    @pytest.mark.parametrize("update", ["update_", "update-inplace", "update"])
    def test_shared_memmap_single(self, pair, strategy, update, tmpdir):
        val0, val1 = pair
        td = TensorDict({"val": NonTensorData(data=val0, batch_size=[])}, [])
        if strategy == "shared":
            td.share_memory_()
        elif strategy == "memmap":
            td.memmap_(tmpdir)
        else:
            raise RuntimeError

        # Test that the Value is unpacked
        assert "data" not in td.get("val").__dict__
        assert td.get("val").data == val0
        assert td["val"] == val0

        # Check shared status
        if strategy == "shared":
            assert td._is_shared
            assert td.get("val")._is_shared
            assert td.get("val")._tensordict._is_shared
        elif strategy == "memmap":
            assert td._is_memmap
            assert td.get("val")._is_memmap
            assert td.get("val")._tensordict._is_memmap

            # check that the json has been updated
            td_load = TensorDict.load_memmap(tmpdir, allow_pickle=True)
            assert td["val"] == td_load["val"]
            # with open(Path(tmpdir) / "val" / "meta.json") as file:
            #     print(json.load(file))

        # Update in place
        if update == "setitem":
            td["val"] = val1
        elif update == "update_":
            td.get("val").update_(
                NonTensorData(data=val1, batch_size=[]), non_blocking=False
            )
        elif update == "update-inplace":
            td.get("val").update(
                NonTensorData(data=val1, batch_size=[]),
                inplace=True,
                non_blocking=False,
            )
        elif update == "update":
            with pytest.raises(RuntimeError, match="lock"):
                td.get("val").update(
                    NonTensorData(data="something else", batch_size=[])
                )
            return

        # Test that the Value is unpacked
        assert td.get("val").data == val1
        assert td["val"] == val1

        # Check shared status
        if strategy == "shared":
            assert td._is_shared
            assert td.get("val")._is_shared
            assert td.get("val")._tensordict._is_shared
        elif strategy == "memmap":
            assert td._is_memmap
            assert td.get("val")._is_memmap
            assert td.get("val")._tensordict._is_memmap

            # check that the json has been updated
            td_load = TensorDict.load_memmap(tmpdir, allow_pickle=True)
            assert td["val"] == td_load["val"]
            # with open(Path(tmpdir) / "val" / "meta.json") as file:
            #     print(json.load(file))

    @staticmethod
    def _run_worker(td, val1, update):
        # print the child's Python stack if it dies on a signal (#2669)
        faulthandler.enable()
        set_list_to_stack(True).set()
        # Update in place
        if update == "setitem":
            td["val"] = NonTensorData(val1)
        elif update == "update_":
            td.get("val").update_(NonTensorData(data=val1), non_blocking=False)
        elif update == "update-inplace":
            td.get("val").update(
                NonTensorData(data=val1),
                inplace=True,
                non_blocking=False,
            )
        else:
            raise NotImplementedError
        # Test that the Value is unpacked
        assert td.get("val").data == val1
        assert td["val"] == val1

    @pytest.mark.slow
    @set_list_to_stack(True)
    @pytest.mark.parametrize("pair", PAIRS)
    @pytest.mark.parametrize("strategy", ["shared", "memmap"])
    @pytest.mark.parametrize("update", ["update_", "update-inplace"])
    def test_shared_memmap_mult(self, pair, strategy, update, tmpdir):
        from tensordict.tensorclass import _from_shared_nontensor

        val0, val1 = pair
        td = TensorDict({"val": NonTensorData(data=val0, batch_size=[])}, [])
        if strategy == "shared":
            td.share_memory_()
        elif strategy == "memmap":
            td.memmap_(tmpdir, share_non_tensor=True)
        else:
            raise RuntimeError

        # Test that the Value is unpacked
        assert td.get("val").data == val0
        assert td["val"] == val0

        # Check shared status
        if strategy == "shared":
            assert td._is_shared
            assert td.get("val")._is_shared
            assert td.get("val")._tensordict._is_shared
        elif strategy == "memmap":
            assert td._is_memmap
            assert td.get("val")._is_memmap
            assert td.get("val")._tensordict._is_memmap

            # check that the json has been updated
            td_load = TensorDict.load_memmap(tmpdir, allow_pickle=True)
            assert td["val"] == td_load["val"]
            # with open(Path(tmpdir) / "val" / "meta.json") as file:
            #     print(json.load(file))

        proc = mp.get_context(mp_ctx).Process(
            target=self._run_worker, args=(td, val1, update)
        )
        proc.start()
        proc.join()
        # a crashed child must show as a crash, not as a missing write (#2669)
        assert proc.exitcode == 0

        # Test that the Value is unpacked
        assert _from_shared_nontensor(td.get("val")._non_tensordict["data"]) == val1
        assert td.get("val").data == val1
        assert td["val"] == val1

        # Check shared status
        if strategy == "shared":
            assert td._is_shared
            assert td.get("val")._is_shared
            assert td.get("val")._tensordict._is_shared
        elif strategy == "memmap":
            assert td._is_memmap
            assert td.get("val")._is_memmap
            assert td.get("val")._tensordict._is_memmap

            # check that the json has been updated
            td_load = TensorDict.load_memmap(tmpdir, allow_pickle=True)
            assert td["val"] == td_load["val"]
            # with open(Path(tmpdir) / "val" / "meta.json") as file:
            #     print(json.load(file))

    @pytest.mark.parametrize("json_serializable", [True, False])
    @pytest.mark.parametrize("device", [None, *get_available_devices()])
    def test_memmap_stack(self, tmpdir, json_serializable, device):
        if json_serializable:
            data = torch.stack(
                [
                    NonTensorData(data=0, device=device),
                    NonTensorData(data=1, device=device),
                ]
            )

        else:
            data = torch.stack(
                [
                    NonTensorData(data=DummyPicklableClass(0), device=device),
                    NonTensorData(data=DummyPicklableClass(1), device=device),
                ]
            )
        data = torch.stack([data] * 3)
        data_memmap = data.memmap(tmpdir)
        device_str = "null" if device is None else f'"{device}"'
        with open(f"{tmpdir}/meta.json") as f:
            if json_serializable:
                assert (
                    f.read()
                    == f'{{"_type":"<class \'tensordict.tensorclass.NonTensorStack\'>","_format_version":1,"_class":"tensordict:NonTensorStack","stack_dim":0,"device":{device_str},"data":[[0,1],[0,1],[0,1]]}}'
                )
            else:
                assert (
                    f.read()
                    == f'{{"_type":"<class \'tensordict.tensorclass.NonTensorStack\'>","_format_version":1,"_class":"tensordict:NonTensorStack","stack_dim":0,"device":{device_str},"data":"pickle.pkl"}}'
                )
        if not json_serializable:
            with pytest.raises(RuntimeError, match="allow_pickle=True"):
                TensorDict.load_memmap(tmpdir, allow_pickle=False)
        data_recon = TensorDict.load_memmap(tmpdir, allow_pickle=not json_serializable)
        assert data_recon.batch_size == data.batch_size
        assert data_recon.device == data.device
        assert data_recon.tolist() == data.tolist()
        assert data_memmap[0].is_memmap()
        assert data_memmap.is_memmap()
        assert data_memmap._is_memmap

    def test_memmap_stack_no_rows(self, tmp_path):
        # memmap() saves a stack without rows, as memmap_() does
        td = TensorDict(
            text=NonTensorStack("a", "b"), x=torch.zeros(2), batch_size=[2]
        )[:0]
        saved = td.memmap(tmp_path / "td")
        assert isinstance(saved.get("text"), NonTensorStack)
        assert saved.get("text").batch_size == (0,)
        # locked, as the other saved entries
        assert saved.get("text").is_locked
        loaded = TensorDict.load_memmap(tmp_path / "td")
        assert isinstance(loaded.get("text"), NonTensorStack)
        assert loaded.get("text").batch_size == (0,)
        assert loaded.get("text").tolist() == []
        stack = NonTensorStack("a", "b")[:0].memmap(tmp_path / "stack")
        assert isinstance(stack, NonTensorStack) and stack.batch_size == (0,)
        stack = NonTensorStack("a", "b")[:0].memmap(tmp_path / "t", num_threads=2)
        assert stack.batch_size == (0,) and stack.is_locked

    @pytest.mark.parametrize(
        "value",
        [
            [[[1], [2]], [[3], [4, 5]]],
            [[["a", "b"], ["c"]], [["d"], ["e"]]],
            [[[[1], [2]], [[3], [4]]], [[[5], [6]], [[7], [8, 9]]]],
        ],
        ids=str,
    )
    def test_memmap_stack_ragged_third_level(self, tmp_path, value):
        # #3840: such a list was saved without an error, and load_memmap raised
        TensorDict(s=NonTensorStack.from_list(value), batch_size=[2]).memmap(tmp_path)
        loaded = TensorDict.load_memmap(tmp_path)
        assert loaded["s"] == value
        assert loaded[1]["s"] == value[1]

    def test_memmap_stack_overwrite_removes_stale_pickle(self, tmp_path):
        pickled = torch.stack(
            [
                NonTensorData(data=1 + 2j, batch_size=[]),
                NonTensorData(data=3 + 4j, batch_size=[]),
            ]
        )
        pickled.memmap(tmp_path)
        pickle_path = tmp_path / "pickle.pkl"
        assert pickle_path.exists()

        json_data = torch.stack(
            [
                NonTensorData(data="a", batch_size=[]),
                NonTensorData(data="b", batch_size=[]),
            ]
        )
        json_data.memmap(tmp_path)

        assert not pickle_path.exists()
        loaded = TensorDict.load_memmap(tmp_path, allow_pickle=False)
        assert loaded.tolist() == ["a", "b"]

    @pytest.mark.parametrize("old", ["tensor", "string", "stack"])
    @pytest.mark.parametrize("batch_size", [2, 3])
    @pytest.mark.parametrize("cls", [NonTensorData, MetaData])
    def test_memmap_over_tensorclass(self, tmp_path, old, batch_size, cls):
        # #4205: the folder of the older tensorclass was loaded into the value
        # that replaced it, which raised, or gave its tensor instead of None
        if old == "stack":
            rows = [_Data(data=torch.ones(()), batch_size=[]) for _ in range(2)]
            old = lazy_stack(rows)
        else:
            data = torch.ones(2) if old == "tensor" else "old"
            old = _Data(data=data, batch_size=[2])
        for i, value in enumerate(("text", None, {1})):
            path = tmp_path / str(i)
            TensorDict(a=old, b=torch.ones(2), batch_size=[2]).memmap(path)
            td = TensorDict(b=torch.zeros(batch_size), batch_size=[batch_size])
            td["a"] = cls(value, batch_size=[batch_size])
            td.memmap(path)
            loaded = TensorDict.load_memmap(path, allow_pickle=True)
            assert type(loaded.get("a")) is cls
            assert loaded["a"] == value
            assert loaded.get("a").batch_size == td.batch_size
            assert (loaded["b"] == 0).all()

    @pytest.mark.parametrize("nested", [False, True])
    def test_memmap_over_rows_without_common_fields(self, tmp_path, nested):
        # The folder of these rows holds no field, only their batch size. The
        # loaded value takes it, as it does not save its own.
        old = lazy_stack([_Data(data=None), _Data(data=None)])
        new = _NonTensorDataWithExtra("text", extra="extra", batch_size=[2])
        for td in (old, new):
            if nested:
                td = TensorDict(batch_size=[2]).set("a", td)
            td.memmap(tmp_path)
        loaded = TensorDict.load_memmap(tmp_path)
        loaded = loaded.get("a") if nested else loaded
        assert type(loaded) is _NonTensorDataWithExtra
        assert loaded.batch_size == torch.Size([2])
        assert (loaded.data, loaded.extra) == ("text", "extra")

    @pytest.mark.parametrize("lazy", [False, True])
    @pytest.mark.parametrize("nested", [False, True])
    def test_load_memmap_non_tensor_saved_before_0_5(self, tmp_path, nested, lazy):
        # tensordict < 0.5 saved the batch size and the fields that are tensors in
        # this folder, and the others in meta.json
        path = tmp_path / "a" if nested else tmp_path
        value = torch.arange(2.0)
        for cls, metadata, fields in (
            (NonTensorData, {"data": "text"}, {}),
            (NonTensorData, {}, {"data": value}),
            (_NonTensorDataWithExtra, {"data": "text"}, {"extra": value}),
        ):
            if nested:
                td = TensorDict(b=torch.zeros(2), batch_size=[2])
                td.set_non_tensor("a", "text").memmap(tmp_path)
            else:
                path.mkdir(exist_ok=True)
            metadata = {"_type": str(cls), "_metadata": None, **metadata}
            (path / "meta.json").write_text(json.dumps(metadata))
            td = TensorDict(fields, batch_size=[2])
            if lazy:
                td = lazy_stack(list(td.unbind(0)))
            td.memmap(path / "_tensordict")
            loaded = TensorDict.load_memmap(tmp_path)
            loaded = loaded.get("a") if nested else loaded
            assert type(loaded) is cls
            assert loaded.batch_size == torch.Size([2])
            if "data" in fields:
                assert (loaded.data == value).all()
            else:
                assert loaded.data == "text"
            if "extra" in fields:
                assert (loaded.extra == value).all()

    @pytest.mark.parametrize("stack", [False, True])
    @pytest.mark.parametrize("old", [1, {1, 2}])
    def test_memmap_unpicklable_keeps_files(self, tmp_path, stack, old):
        # memmap_ over an existing memmap with a value that cannot be pickled
        # raises and leaves the files that are already there as they were
        def make(value):
            if stack:
                return NonTensorStack(value, value)
            return NonTensorData(value)

        def files():
            return {
                path: path.read_bytes()
                for path in tmp_path.rglob("*")
                if path.is_file()
            }

        make(old).memmap_(tmp_path)
        before = files()
        with pytest.raises(TypeError, match="pickle"):
            make(threading.Lock()).memmap_(tmp_path)
        assert files() == before
        loaded = TensorDict.load_memmap(tmp_path, allow_pickle=True)
        assert loaded.tolist() == make(old).tolist()

    @pytest.mark.parametrize("route", ["save", "memmap", "memmap_", "consolidate"])
    def test_save_non_finite_floats(self, tmp_path, route):
        # gh-2913: NaN and infinite floats in non-tensor data load back as they were
        td = TensorDict(
            best_loss=NonTensorData(float("inf")),
            low=NonTensorData(float("-inf")),
            lr=NonTensorData(float("nan")),
            config=NonTensorData({"lr": 1e-3, "best": float("inf")}),
        )
        if route == "save":
            td.save(tmp_path)
            loaded = TensorDict.load(tmp_path)
        elif route == "memmap":
            td.memmap(tmp_path)
            loaded = TensorDict.load_memmap(tmp_path)
        elif route == "memmap_":
            td.memmap_(tmp_path)
            loaded = TensorDict.load_memmap(tmp_path)
        else:
            td.consolidate(filename=tmp_path / "file.mmap")
            loaded = TensorDict.from_consolidated(tmp_path / "file.mmap")
        assert loaded["best_loss"] == float("inf")
        assert loaded["low"] == float("-inf")
        assert math.isnan(loaded["lr"])
        assert loaded["config"] == {"lr": 1e-3, "best": float("inf")}

    @pytest.mark.parametrize("value", [{1, 2}, {"a": {1, 2}}, [{1, 2}]])
    def test_memmap_set_is_pickled(self, tmp_path, value):
        td = TensorDict(x=torch.zeros(3), batch_size=[3])
        td.set_non_tensor("v", value)
        td.memmap(tmp_path)
        with pytest.raises(RuntimeError, match="allow_pickle=True"):
            TensorDict.load_memmap(tmp_path, allow_pickle=False)
        loaded = TensorDict.load_memmap(tmp_path, allow_pickle=True)
        assert loaded["v"] == value

    def test_memmap_stack_of_sets_is_pickled(self, tmp_path):
        data = NonTensorStack({1, 2}, {3})
        data.memmap(tmp_path)
        assert (tmp_path / "pickle.pkl").exists()
        loaded = TensorDict.load_memmap(tmp_path, allow_pickle=True)
        assert loaded.tolist() == [{1, 2}, {3}]

    def test_memmap_stack_of_sets_default_raises(self, tmp_path):
        # #2223: a NonTensorStack saved as pickle.pkl raises by default
        NonTensorStack({1, 2}, {3}).memmap(tmp_path)
        assert (tmp_path / "pickle.pkl").exists()
        with pytest.raises(RuntimeError, match="allow_pickle=True"):
            TensorDict.load_memmap(tmp_path)

    @pytest.mark.parametrize("route", ["pickle", "torch.save"])
    def test_memmap_pickled_field_round_trip_default(self, tmp_path, route):
        # #2223: pickling a memory-mapped tensordict does not reload it from disk
        td = TensorDict(x=torch.arange(3), batch_size=[3])
        td.set_non_tensor("v", {1, 2})
        td = td.memmap(tmp_path / "td")
        if route == "pickle":
            loaded = pickle.loads(pickle.dumps(td))
        else:
            torch.save(td, tmp_path / "td.pt")
            loaded = torch.load(tmp_path / "td.pt", weights_only=False)
        assert loaded["v"] == {1, 2}
        assert (loaded["x"] == torch.arange(3)).all()

    def test_memmap_int_outside_64_bit(self, tmp_path):
        td = TensorDict(n=NonTensorData(2**64), m=NonTensorData(-(2**63) - 1))
        td.memmap_(tmp_path / "td")
        loaded = TensorDict.load_memmap(tmp_path / "td", allow_pickle=False)
        assert loaded["n"] == 2**64
        assert loaded["m"] == -(2**63) - 1
        NonTensorStack(2**64, 1).memmap(tmp_path / "stack")
        loaded = TensorDict.load_memmap(tmp_path / "stack", allow_pickle=False)
        assert loaded.tolist() == [2**64, 1]

    def test_load_memmap_refreshes_non_tensor(self, tmp_path):
        def make(version):
            return TensorDict(
                {
                    "a": torch.full((2,), float(version)),
                    "data": NonTensorData(f"v{version}", batch_size=[2]),
                    "stack": NonTensorStack(f"s{version}", f"t{version}"),
                    "nested": {"data": NonTensorData(f"w{version}", batch_size=[2])},
                },
                batch_size=[2],
            )

        make(2).memmap(tmp_path / "src")
        dest = make(1).memmap(tmp_path / "dest")
        dest.load_memmap_(tmp_path / "src", allow_pickle=False)
        assert (dest["a"] == 2).all()
        assert dest["data"] == "v2"
        assert list(dest["stack"]) == ["s2", "t2"]
        assert dest["nested", "data"] == "w2"
        assert dest.is_memmap()

    def test_memmap_update_writes_json_only(self, tmp_path):
        td = TensorDict(
            x=torch.zeros(3), s=NonTensorData("hello"), batch_size=[3]
        ).memmap(tmp_path / "src")
        td.update_(TensorDict(s=NonTensorData("world"), batch_size=[3]))
        assert sorted(os.listdir(tmp_path / "src" / "s")) == ["meta.json"]
        loaded = TensorDict.load_memmap(tmp_path / "src", allow_pickle=False)
        assert loaded["s"] == "world"

        td.memmap(tmp_path / "dest", copy_existing=True)
        assert sorted(os.listdir(tmp_path / "dest" / "s")) == ["meta.json"]
        loaded = TensorDict.load_memmap(tmp_path / "dest", allow_pickle=False)
        assert loaded["s"] == "world"

    @pytest.mark.parametrize("allow_pickle", [0, 1, np.bool_(False), np.bool_(True)])
    def test_memmap_pickle_policy_requires_bool(self, tmp_path, allow_pickle):
        td = TensorDict(
            {"value": NonTensorData(data=1 + 2j, batch_size=[])},
            batch_size=[],
        )
        td.memmap(tmp_path)

        with pytest.raises(TypeError, match="allow_pickle must be a bool or None"):
            TensorDict.load_memmap(tmp_path, allow_pickle=allow_pickle)

    def test_memmap_pickle_rejected_before_execution(self, tmp_path):
        global _PICKLE_LOAD_EXECUTED

        td = TensorDict(
            {
                "tensor": torch.zeros(1),
                "value": NonTensorData(data=_PickleLoadMarker(), batch_size=[]),
            },
            batch_size=[],
        )
        td.memmap_(tmp_path)
        _PICKLE_LOAD_EXECUTED = False

        with pytest.raises(RuntimeError, match="allow_pickle=True"):
            TensorDict.load_memmap(tmp_path, allow_pickle=False)
        assert not _PICKLE_LOAD_EXECUTED

        with pytest.raises(RuntimeError, match="allow_pickle=True"):
            td.memmap_refresh_(allow_pickle=False)
        assert not _PICKLE_LOAD_EXECUTED

        td = TensorDict.load_memmap(tmp_path, allow_pickle=True)
        assert _PICKLE_LOAD_EXECUTED
        assert td["value"] == "loaded"

    def test_nts_update_kwargs_typeerror(self):
        # A NonTensorStack is a value: update and update_ take no entries as
        # keyword arguments
        stack = NonTensorStack("a", "b")
        with pytest.raises(TypeError, match="keyword-argument"):
            stack.update(x=NonTensorData("c"))
        with pytest.raises(TypeError, match="keyword-argument"):
            stack.update_(x=NonTensorData("c"))
        assert stack.update(None) is stack and stack.update_(None) is stack
        for ignore_lock in (False, True):
            with pytest.raises(TypeError, match="keyword-argument"):
                stack.update(NonTensorStack("c", "d"), ignore_lock=ignore_lock)
        with pytest.raises(TypeError, match="index"):
            stack.update_at_(NonTensorData("e"), index=1)
        assert stack.tolist() == ["a", "b"]

    def test_update_at_idx_keyword(self):
        # NonTensorData.update_at_ names the index idx, as
        # TensorDict.update_at_ does
        data = NonTensorData("a")
        assert data.update_at_(NonTensorData("b"), ()) is data
        assert data.data == "b"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert data.update_at_(NonTensorData("c"), idx=()) is data
        assert data.data == "c"
        with pytest.raises(TypeError, match="index"):
            data.update_at_(NonTensorData("d"), index=())
        assert data.data == "c"

    def test_stack_data_reads_threads(self):
        # #3622: NonTensorStack.data turned the capture mode on for the whole
        # process while it ran: another thread's read of equal values raised
        # AttributeError, and the mode and CAPTURE_NONTENSOR_STACK stayed on.
        class Slow:
            # a value whose comparison waits, so that two reads overlap
            def __init__(self, inside, release):
                self.inside, self.release = inside, release

            def __eq__(self, other):
                self.inside.set()
                assert self.release.wait(timeout=30)
                return True

        def read(inside, release, out):
            values = [NonTensorData(Slow(inside, release)) for _ in range(2)]
            try:
                out.append(type(NonTensorStack(*values).data).__name__)
            except Exception as err:
                out.append(f"{type(err).__name__}: {err}")

        def state():
            stack = torch.stack([NonTensorData("y"), NonTensorData("y")])
            env = os.environ.get("CAPTURE_NONTENSOR_STACK")
            return env, type(stack).__name__

        before = state()
        in_1, out_1, in_2, out_2 = (threading.Event() for _ in range(4))
        results = [[], []]
        threads = [
            threading.Thread(target=read, args=(in_1, out_1, results[0])),
            threading.Thread(target=read, args=(in_2, out_2, results[1])),
        ]
        try:
            threads[0].start()
            assert in_1.wait(timeout=30)
            # the first read is in progress
            during = state()
            threads[1].start()
            assert in_2.wait(timeout=30)
            out_1.set()
            threads[0].join(timeout=30)
            out_2.set()
            threads[1].join(timeout=30)
        finally:
            out_1.set()
            out_2.set()
            for thread in threads:
                if thread.is_alive():
                    thread.join(timeout=30)
            after = state()
        assert not any(thread.is_alive() for thread in threads)
        assert during == before
        assert results == [["Slow"], ["Slow"]]
        assert after == before

    def test_cat_out_non_tensor_data_threads(self):
        # #3622: torch.cat(..., out=NonTensorData) turned the capture mode on
        # for the whole process while it ran: torch.stack of equal values in
        # another thread returned one value instead of a stack.
        inside, release = threading.Event(), threading.Event()

        class Slow:
            # a value whose comparison waits, so that the cat pauses in the
            # stack that it makes with the capture mode on
            def __eq__(self, other):
                inside.set()
                assert release.wait(timeout=30)
                return True

        value = Slow()
        out = NonTensorData("z", batch_size=[4])
        errors = []

        def cat():
            try:
                stacks = [NonTensorStack(value, Slow()) for _ in range(2)]
                torch.cat(stacks, 0, out=out)
            except Exception as err:
                errors.append(err)

        thread = threading.Thread(target=cat)
        thread.start()
        try:
            assert inside.wait(timeout=30)
            # the cat is in progress
            stack = torch.stack([NonTensorData("y"), NonTensorData("y")])
        finally:
            release.set()
            thread.join(timeout=30)
        assert not thread.is_alive()
        assert errors == []
        assert isinstance(stack, NonTensorStack)
        assert stack.tolist() == ["y", "y"]
        assert out.data is value

    def test_stack_data_non_unique_dim1_rows(self):
        # #3622: .data of a stack whose member is a stack_dim=1 stack checks
        # every row of that member, and raises if a later row differs.
        inner = NonTensorStack(
            NonTensorStack("a", "a"), NonTensorStack("a", "b"), stack_dim=1
        )
        with pytest.raises(AttributeError, match="non-unique data"):
            NonTensorStack(inner).data
        with pytest.raises(AttributeError, match="non-unique data"):
            NonTensorStack(inner, inner.clone()).data
        # the same stack, from TensorDict rows with a string
        rows = torch.stack(
            [
                torch.stack([TensorDict(s="a"), TensorDict(s="a")]),
                torch.stack([TensorDict(s="a"), TensorDict(s="b")]),
            ],
            1,
        )
        stack = torch.stack([rows, rows.clone()]).get("s")
        with pytest.raises(AttributeError, match="non-unique data"):
            stack.data

    @pytest.mark.parametrize("cls", [NonTensorData, MetaData])
    @pytest.mark.parametrize(
        "values",
        [
            [["a", "a"], ["b", "b"]],
            [["a"], ["b", "c"]],
            [["a", "a"], ["a", "b"]],
            [[["a"], ["a"]], [["a"], ["b"]]],
            [[(1, 2)], [(1, 3)]],
        ],
        ids=str,
    )
    def test_stack_data_nested(self, cls, values):
        # #3840: .data of a nested stack compared only its first inner stack
        def stack(values):
            if isinstance(values, list):
                return NonTensorStack(*[stack(value) for value in values])
            return cls(values)

        td = TensorDict(s=stack(values), batch_size=[2])
        with pytest.raises(AttributeError, match="non-unique data"):
            td.get("s").data
        assert td.get_non_tensor("s") == values
        first = values[0][0]
        while isinstance(first, list):
            first = first[0]
        # equal values are still one value, whatever the shape
        assert stack([[first] * 2, [first]]).data == first

    @pytest.mark.skipif(IS_FB, reason="deactivating on fbcode")
    def test_memmap_stack_setitem_threads(self, tmpdir, monkeypatch):
        # #3622: a write into a memory-mapped stack let the members of every
        # other stack be written while it ran, and the end of a write into
        # another stack made a write in progress in another thread raise.
        first = NonTensorStack("a", "b").memmap_(os.path.join(tmpdir, "first"))
        second = NonTensorStack("a", "b").memmap_(os.path.join(tmpdir, "second"))
        inside, release = threading.Event(), threading.Event()
        update = NonTensorDataBase._update
        calls = []

        def paused_update(self, *args, **kwargs):
            calls.append(None)
            if len(calls) == 1:
                # the member write of the thread waits for the other writes
                inside.set()
                assert release.wait(timeout=30)
            return update(self, *args, **kwargs)

        monkeypatch.setattr(NonTensorDataBase, "_update", paused_update)
        errors = []

        def write():
            try:
                first[0] = "z"
            except Exception as err:
                errors.append(err)

        thread = threading.Thread(target=write)
        thread.start()
        try:
            assert inside.wait(timeout=30)
            # a member of another stack still refuses a write of its own
            with pytest.raises(RuntimeError, match="Cannot update a leaf"):
                second[0].update(NonTensorData("q"), inplace=True)
            # a write through the other stack works
            second[1] = "w"
        finally:
            release.set()
            thread.join(timeout=30)
        assert not thread.is_alive()
        assert errors == []
        assert first.tolist() == ["z", "b"]
        assert second.tolist() == ["a", "w"]
        assert TensorDict.load_memmap(os.path.join(tmpdir, "first")).tolist() == [
            "z",
            "b",
        ]
        assert TensorDict.load_memmap(os.path.join(tmpdir, "second")).tolist() == [
            "a",
            "w",
        ]
        # once the writes are done, a member refuses a write of its own
        with pytest.raises(RuntimeError, match="Cannot update a leaf"):
            first[1].update(NonTensorData("q"), inplace=True)

    @pytest.mark.skipif(IS_FB, reason="deactivating on fbcode")
    def test_memmap_stack_updates(self, tmpdir):
        data = torch.stack([NonTensorData(data=0), NonTensorData(data=1)], 0)
        assert is_non_tensor(data)
        data = torch.stack([data] * 3)
        assert is_non_tensor(data), data
        data = data.clone()
        assert is_non_tensor(data)
        data.memmap_(tmpdir)
        data_recon = TensorDict.load_memmap(tmpdir)
        assert data.tolist() == data_recon.tolist()
        assert data.is_memmap()
        assert data._is_memmap
        assert data[0, 0]._is_memmaped_from_above()

        data_other = torch.stack([NonTensorData(data=2), NonTensorData(data=3)], 0)
        data_other = torch.stack([data_other] * 3)
        with pytest.raises(RuntimeError, match="locked"):
            data.update(data_other)
        data.update(data_other, inplace=True, non_blocking=False)
        assert data[0, 0]._is_memmaped_from_above()
        assert data.is_memmap()
        assert data._is_memmap
        assert data.tolist() == [[2, 3]] * 3
        assert data.tolist() == TensorDict.load_memmap(tmpdir).tolist()

        data_other = torch.stack([NonTensorData(data=4), NonTensorData(data=5)], 0)
        data_other = torch.stack([data_other] * 3)
        data.update_(data_other)
        assert data[0, 0]._is_memmaped_from_above()
        assert data.is_memmap()
        assert data._is_memmap
        assert data.tolist() == [[4, 5]] * 3
        assert data.tolist() == TensorDict.load_memmap(tmpdir).tolist()

        data.update(NonTensorData(data=6), inplace=True, non_blocking=False)
        assert data.is_memmap()
        assert data._is_memmap
        assert data.tolist() == [[6] * 2] * 3
        assert data.tolist() == TensorDict.load_memmap(tmpdir).tolist()

        data.update_(NonTensorData(data=7))
        assert data.is_memmap()
        assert data._is_memmap
        assert data.tolist() == [[7] * 2] * 3
        assert data.tolist() == TensorDict.load_memmap(tmpdir).tolist()

        assert data[0, 0]._is_memmaped_from_above()
        # Should raise an exception
        assert isinstance(data[0, 0], NonTensorData)
        with pytest.raises(
            RuntimeError,
            match="Cannot update a leaf NonTensorDataBase from a memmaped parent NonTensorStack",
        ):
            data[0, 0].update(NonTensorData(data=1), inplace=True, non_blocking=False)

        # Should raise an exception
        with pytest.raises(
            RuntimeError,
            match="Cannot update a leaf NonTensorDataBase from a memmaped parent NonTensorStack",
        ):
            data[0].update(NonTensorData(data=1), inplace=True, non_blocking=False)

        # should raise an exception
        with pytest.raises(
            ValueError,
            match="Cannot update a NonTensorDataBase object with a NonTensorStack",
        ):
            out = NonTensorData(data=1).update(data, inplace=True, non_blocking=False)
        # as suggested by the error message this works
        out = (
            NonTensorData(data=1, batch_size=data.batch_size)
            .maybe_to_stack()
            .update(data, inplace=True, non_blocking=False)
        )
        assert out.tolist() == data.tolist()

        data[0, 0] = NonTensorData(data=99)
        assert data.tolist() == [[99, 7], [7, 7], [7, 7]]
        assert data.tolist() == TensorDict.load_memmap(tmpdir).tolist(), (
            TensorDict.load_memmap(tmpdir).tolist()
        )

        data.update_at_(NonTensorData(data=99), (0, 1))
        assert data.tolist() == [[99, 99], [7, 7], [7, 7]], data.tolist()
        assert data.tolist() == TensorDict.load_memmap(tmpdir).tolist(), (
            TensorDict.load_memmap(tmpdir).tolist()
        )

    def test_from_nontensordata(self):
        assert not hasattr(NonTensorStack, "from_nontensordata")
        data = NonTensorData(data={"x": 1}, batch_size=[2, 3])
        stack = NonTensorStack._from_nontensordata(data)
        assert isinstance(stack, NonTensorStack)
        assert stack.batch_size == torch.Size([2, 3])
        assert stack.tolist() == data.maybe_to_stack().tolist()
        # every element holds its own copy of the data
        assert stack[0, 0].data is not stack[0, 1].data

    def test_shared_limitations(self):
        # Sharing a special type works but it's locked for writing
        @dataclass
        class MyClass:
            string: str

        val0 = MyClass(string="a string!")

        td = TensorDict({"val": NonTensorData(data=val0, batch_size=[])}, [])
        td.share_memory_()

        # with pytest.raises(RuntimeError)
        val1 = MyClass(string="another string!")
        with pytest.raises(ValueError, match="Failed to update 'val' in tensordict"):
            td.update(
                TensorDict({"val": NonTensorData(data=val1, batch_size=[])}, []),
                inplace=True,
                non_blocking=False,
            )
        # update_ skips what the shared value cannot store (#2487)
        with pytest.warns(
            UserWarning, match=r"skipped the non-tensor entries \['val'\]"
        ):
            td.update_(TensorDict({"val": NonTensorData(data=val1, batch_size=[])}, []))
        assert td["val"] == val0

        # We can update a batched NonTensorData to a NonTensorStack if it's not already shared
        td = TensorDict({"val": NonTensorData(data=0, batch_size=[10])}, [10])
        td[1::2] = TensorDict({"val": NonTensorData(data=1, batch_size=[5])}, [5])
        assert td.get("val").tolist() == [0, 1] * 5
        td = TensorDict({"val": NonTensorData(data=0, batch_size=[10])}, [10])
        td.share_memory_()
        with pytest.raises(
            RuntimeError,
            match="You're attempting to update a leaf in-place with a shared",
        ):
            td[1::2] = TensorDict({"val": NonTensorData(data=1, batch_size=[5])}, [5])

        # A shared bool only takes what a shared int takes
        td = TensorDict({"val": NonTensorData(data=True, batch_size=[])}, [])
        td.share_memory_()
        with pytest.warns(
            UserWarning, match=r"skipped the non-tensor entries \['val'\]"
        ):
            td.update_(TensorDict({"val": NonTensorData(data=None, batch_size=[])}, []))
        assert td["val"] is True
        with pytest.raises(TypeError, match="cannot be interpreted as an integer"):
            td.get("val").copy_(NonTensorData(data=None, batch_size=[]))

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("value", ["a string", 3, [1, 2]])
    def test_share_memory_locked(self, nested, value):
        # #3505: share_memory_() on a locked tensordict that holds a non-tensor value
        td = TensorDict(x=torch.zeros(3), n=TensorDict(batch_size=[3]), batch_size=[3])
        key = ("n", "s") if nested else "s"
        td.set_non_tensor(key, value)
        td.lock_()
        assert td.share_memory_() is td
        assert td.is_shared()
        assert td.is_locked
        assert td[key] == value
        assert td.get(key)._tensordict._is_shared

    @pytest.mark.parametrize(
        "values",
        [
            ("row 0", "row 1", "row 2"),
            ("a" * 200, "b" * 200),
            (0.5, 1.5),
            ("same", "same", "other"),
        ],
        ids=["str", "long_str", "float", "last_differs"],
    )
    def test_share_memory_stack_different_values(self, values):
        # #4017: the elements were compared by the id() of what a read returns.
        # Shared memory returns a new object at each read, and two of them can
        # get the same id, so that the stack read as its first value
        td = TensorDict(s=NonTensorStack(*values), batch_size=[len(values)])
        td.share_memory_()
        metadata = [TensorDict(s=MetaData(value)).share_memory_() for value in values]
        for _ in range(20):
            with pytest.raises(AttributeError, match="non-unique"):
                td.get("s").data
            stack = torch.stack(metadata).get("s")
            assert type(stack) is NonTensorStack
            assert stack.tolist() == list(values)

    @pytest.mark.parametrize("value", ["text", 0.5, float("nan"), 1000, True, (1, 2)])
    def test_share_memory_stack_equal_values(self, value):
        # #4017: equal values from shared memory are still one value
        td = TensorDict(s=NonTensorStack(*[value] * 3), batch_size=[3]).share_memory_()
        assert repr(td.get("s").data) == repr(value)
        metadata = [TensorDict(s=MetaData(value)).share_memory_() for _ in range(3)]
        stack = torch.stack(metadata).get("s")
        assert type(stack) is MetaData
        assert repr(stack.data) == repr(value)
        assert stack.batch_size == (3,)

    @pytest.mark.parametrize(
        "values", [(0, False), (1, 1.0), ({"k": 1}, {"k": True})], ids=str
    )
    def test_share_memory_stack_metadata_types(self, values):
        # #4017: a stack of MetaData keeps values that are equal but differ in type
        metadata = [TensorDict(s=MetaData(value)).share_memory_() for value in values]
        stack = torch.stack(metadata).get("s")
        assert type(stack) is NonTensorStack
        assert repr(stack.tolist()) == repr(list(values))

    def test_share_memory_consolidated(self):
        # #3505: consolidate() returns a locked tensordict, so sharing it raised too
        td = TensorDict(x=torch.arange(3.0), batch_size=[3])
        td.set_non_tensor("s", "abc")
        c = td.consolidate()
        assert c.is_locked
        assert c.share_memory_() is c
        assert c.is_shared()
        assert c.is_locked
        assert c["s"] == "abc"

    def test_share_memory_unlocked_and_memmap(self, tmp_path):
        # #3505: the calls that do not hit a locked parent keep their behaviour
        td = TensorDict(x=torch.zeros(3), batch_size=[3])
        td.set_non_tensor("s", "a")
        assert td.share_memory_() is td
        assert td.is_shared()
        assert td.is_locked
        assert td["s"] == "a"

        nt = NonTensorData("q", batch_size=[2]).memmap_(tmp_path / "nt")
        assert nt.share_memory_() is nt
        assert nt.is_shared()

        m = NonTensorData("mm", batch_size=[3]).memmap_(tmp_path / "m")
        parent = TensorDict(x=torch.zeros(3), batch_size=[3])
        parent.set("s", m)
        parent.lock_()
        with pytest.raises(RuntimeError, match="Cannot unlock"):
            parent.share_memory_()

    @staticmethod
    def _non_tensor_td(strategy=None, tmpdir=None):
        class WithField(TensorClass):
            x: torch.Tensor
            name: str

        def entries():
            return {
                "x": torch.arange(4.0),
                "name": "abc",
                "num": NonTensorData(0.5, batch_size=[4]),
                "flag": NonTensorData(True, batch_size=[4]),
                "stack": NonTensorStack("a", "b", "c", "d"),
                "meta": MetaData("abc", batch_size=[4]),
                "typed": MetaData[int](3, batch_size=[4]),
                "tc": WithField(x=torch.arange(4.0), name="abc", batch_size=[4]),
            }

        td = TensorDict(
            {**entries(), "nested": TensorDict(entries(), batch_size=[4])},
            batch_size=[4],
        )
        if strategy == "shared":
            td.share_memory_()
        elif strategy == "memmap":
            td.memmap_(tmpdir, share_non_tensor=True)
        return td

    @pytest.mark.parametrize("strategy", ["shared", "memmap"])
    @pytest.mark.parametrize(
        "op",
        [
            lambda td: td[torch.tensor([1, 0])],
            lambda td: td[[1, 0]],
            lambda td: td[torch.tensor([True, False, True, False])],
            lambda td: td[1],
            lambda td: td[0:2],
            lambda td: td[2:],
            lambda td: td.reshape(2, 2),
            lambda td: td.view(2, 2),
            lambda td: td.contiguous(),
            lambda td: td.gather(0, torch.tensor([1, 0])),
            lambda td: td.masked_select(torch.tensor([True, False, True, False])),
            lambda td: td.repeat(2),
            lambda td: td.expand(2, 4),
            lambda td: td[None].flatten(0, 1),
            lambda td: torch.cat([td, td]),
            lambda td: td.copy(),
            lambda td: td.clone(),
            deepcopy,
            lambda td: td.exclude("x"),
            lambda td: torch.utils._pytree.tree_map(lambda x: x, td),
            lambda td: pickle.loads(pickle.dumps(td.select("name", "num")[2:])),
        ],
        ids=[
            "tensor_index",
            "list_index",
            "mask_index",
            "int_index",
            "slice_index",
            "offset_slice_index",
            "reshape",
            "view",
            "contiguous",
            "gather",
            "masked_select",
            "repeat",
            "expand",
            "flatten",
            "cat",
            "copy",
            "clone",
            "deepcopy",
            "exclude",
            "tree_map",
            "pickle",
        ],
    )
    def test_shared_values_in_results(self, op, strategy, tmpdir):
        # #4039: the result held the multiprocessing object that stores the value
        td = self._non_tensor_td(strategy, tmpdir)
        result = op(td).to_dict(convert_tensors=True)
        assert result == op(self._non_tensor_td()).to_dict(convert_tensors=True)

    @pytest.mark.parametrize("strategy", ["shared", "memmap"])
    def test_shared_values_results_that_share(self, strategy, tmpdir):
        # #4039: a copy has a value of its own. The results that read right
        # before still see the updates of the shared value
        td = self._non_tensor_td(strategy, tmpdir)
        view = td[:2]
        copies = [td[torch.tensor([1, 0])], td.contiguous(), td.clone()]
        td.get("name").update_(NonTensorData("new", batch_size=[4]))
        td.get("num").update_(NonTensorData(1.5, batch_size=[4]))
        assert view["name"] == "new"
        assert view["num"] == 1.5
        assert [copy["name"] for copy in copies] == ["abc"] * 3
        assert [copy["num"] for copy in copies] == [0.5] * 3
        # sharing a copy does not tie it to the source again
        copies[0].share_memory_()
        copies[0].get("name").update_(NonTensorData("other", batch_size=[2]))
        assert copies[0]["name"] == "other"
        assert td["name"] == "new"

    @pytest.mark.parametrize(
        "entry",
        [
            NonTensorData("abc", batch_size=[2]),
            NonTensorData("abc", batch_size=[2], _metadata={"k": 1}),
            MetaData("abc", batch_size=[2]),
            MetaData[str]("abc", batch_size=[2]),
        ],
        ids=["non_tensor", "with_metadata", "metadata", "typed_metadata"],
    )
    def test_shared_values_shallow_copy(self, entry):
        # #4039: a shallow copy reads and writes the shared value. That of a
        # MetaData[T] raised a TypeError
        td = TensorDict(s=entry.clone(), batch_size=[2]).share_memory_()
        copy = td.copy()
        assert type(copy.get("s")) is type(entry)
        assert copy["s"] == "abc"
        copy.get("s").update_(NonTensorData("new", batch_size=[2]))
        assert td["s"] == copy["s"] == "new"

    def test_shared_value_of_user(self):
        # #4039, #3529: a multiprocessing object that the user stored in an entry
        # that is not shared is the value: the results hold that object
        value = mp.Value("i", 3)
        td = TensorDict(v=NonTensorData(value, batch_size=[4]), batch_size=[4])
        assert td[torch.tensor([1, 0])]["v"] is value
        assert td[2:]["v"] is value
        assert td.reshape(2, 2)["v"] is value
        assert td.copy()["v"] is value

    def test_shared_array_of_user(self):
        # #4039: an array of numbers is no string. To read it raised a TypeError
        value = mp.Array("i", [1, 2])
        td = TensorDict(v=NonTensorData(value, batch_size=[4]), batch_size=[4])
        td.share_memory_()
        assert td["v"] is value
        assert td[torch.tensor([1, 0])]["v"] is value

    def test_shared_load_own_state_dict(self):
        # #4039: the state dict still holds the shared objects, which load into
        # the entries of a shared tensordict
        td = TensorDict(x=torch.zeros(2), s="abc").share_memory_()
        td.load_state_dict(td.state_dict())
        assert td["s"] == "abc"
        td.update_({"s": "new"})
        assert td["s"] == "new"

    @pytest.mark.parametrize(
        "value", ["abc", 3, 1.5, True, [1, "a"], {"k": 1}], ids=lambda v: str(type(v))
    )
    @pytest.mark.parametrize("strategy", ["shared", "memmap"])
    def test_shared_state_dict_saved(self, value, strategy):
        # #4421: torch.save of the state dict raised for a string or a number. With
        # a list or dict, the file held a proxy, which ends with its process
        def make(value):
            entry = NonTensorData(value, batch_size=[2])
            nested = TensorDict(v=entry.clone(), batch_size=[2])
            return TensorDict(x=torch.ones(2), v=entry, n=nested, batch_size=[2])

        td = make(value)
        if strategy == "shared":
            td.share_memory_()
        else:
            td.memmap_(share_non_tensor=True)
        sd = td.state_dict()
        td.update_(make(type(value)()))
        td.update_(make(value))
        file = io.BytesIO()
        torch.save(sd, file)
        file.seek(0)
        for copy in (
            torch.load(file, weights_only=True),
            pickle.loads(pickle.dumps(sd)),
            deepcopy(sd),
        ):
            loaded = make(type(value)()).load_state_dict(copy)
            for key in ("v", ("n", "v")):
                assert loaded[key] == value
                assert type(loaded[key]) is type(value)
        # as before, a deep copy has a dict, and a shallow one the shared object
        state = sd._metadata["v"]["_non_tensor"]
        assert type(deepcopy(state)) is type(shallow_copy(state)) is dict
        assert shallow_copy(state)["data"] is state["data"]

    def test_shared_state_dict_saved_proxies(self):
        # #4421: a proxy that is the value of a MetaData[T], or whose process has
        # ended, stays as it is
        manager = mp.Manager()
        ended, own = manager.dict(k=1), mp.Manager().list([1])
        td = TensorDict(s="abc", own=MetaData[type(own)](own)).share_memory_()
        loaded = pickle.loads(pickle.dumps(td.state_dict()))._metadata
        assert loaded["s"]["_non_tensor"]["data"] == "abc"
        assert type(loaded["own"]["_non_tensor"]["data"]) is type(own)
        td = TensorDict(s="abc", d=NonTensorData({})).share_memory_()
        td.get("d")._non_tensordict["data"] = ended
        manager.shutdown()
        assert b"DictProxy" in pickle.dumps(td.state_dict())

    @staticmethod
    def _load_and_write(sd, queue):
        td = TensorDict(s="", d=NonTensorData({})).share_memory_()
        td.load_state_dict(sd)
        td.update_({"s": td["s"] + "b", "d": NonTensorData({**td["d"], "b": 2})})
        td = TensorDict(d=NonTensorData({})).share_memory_()
        td.load_state_dict(queue.get(timeout=60))
        td.update_({"d": NonTensorData({**td["d"], "c": 3})})

    def test_shared_state_dict_in_other_process(self):
        # #4421: the state dict that another process gets holds the shared
        # objects, as before
        td = TensorDict(s="a", d=NonTensorData({"a": 1})).share_memory_()
        queue = mp.Queue()
        queue.put(td.exclude("s").state_dict())
        process = mp.Process(target=self._load_and_write, args=(td.state_dict(), queue))
        process.start()
        process.join()
        assert process.exitcode == 0
        assert td["s"] == "ab" and td["d"] == {"a": 1, "b": 2, "c": 3}

    @staticmethod
    def _write_until_killed(td, size):
        while True:
            for char in "ab":
                td.update_({"s": char * size})

    @pytest.mark.parametrize("size", [20, 1000])
    def test_shared_state_dict_saved_during_write(self, size):
        # #4421: the file holds the old or the new string, and no mix of them
        td = TensorDict(s="a" * size).share_memory_()
        sd = td.state_dict()
        process = mp.Process(target=self._write_until_killed, args=(td, size))
        process.start()
        try:
            values = set()
            end = time.monotonic() + 60
            while len(values) < 2 and time.monotonic() < end:
                for _ in range(200):
                    loaded = pickle.loads(pickle.dumps(sd))
                    values.add(loaded._metadata["s"]["_non_tensor"]["data"])
        finally:
            process.kill()
            process.join()
        assert values == {"a" * size, "b" * size}

    @staticmethod
    def _hold_lock(td, ready):
        with td.get("s")._non_tensordict["data"].get_lock():
            ready.set()
            time.sleep(600)

    def test_shared_state_dict_saved_lock_held(self):
        # #4421: a process that was killed can hold the lock of a string for ever.
        # The string can't be read then, and torch.save raises
        td = TensorDict(s="abc").share_memory_()
        sd = td.state_dict()
        assert deepcopy(sd)._metadata["s"]["_non_tensor"]["data"] == "abc"
        ready = mp.Event()
        process = mp.Process(target=self._hold_lock, args=(td, ready))
        process.start()
        try:
            assert ready.wait(60)
        finally:
            process.kill()
            process.join()
        with pytest.raises(RuntimeError, match="objects should only be shared"):
            torch.save(sd, io.BytesIO())

    @pytest.mark.parametrize("legacy", [False, True])
    @pytest.mark.parametrize("share_dest", [False, True])
    @pytest.mark.parametrize("source_kind", ["memmap", "memmap_shared", "shared"])
    @pytest.mark.parametrize(
        "source, dest",
        [("source", "dest"), (["source"], ["dest"]), ({"a": 1}, {"b": 2}), (7, 3)],
        ids=["str", "list", "dict", "int"],
    )
    def test_load_state_dict_keeps_own_folder(
        self, tmp_path, source, dest, source_kind, share_dest, legacy
    ):
        # #4384: the entry took the folder and the shared object of the source,
        # and the next write overwrote the files of the source
        def make(value):
            entry = NonTensorData(value, batch_size=[2])
            return TensorDict(
                x=torch.zeros(2), s=entry, n={"t": entry.clone()}, batch_size=[2]
            )

        def read(name):
            saved = TensorDict.load_memmap(tmp_path / name)
            return saved["s"], saved["n", "t"]

        src, dst = make(source), make(dest)
        if source_kind == "shared":
            src.share_memory_()
        else:
            src.memmap_(
                tmp_path / "src", share_non_tensor=source_kind == "memmap_shared"
            )
        dst.memmap_(tmp_path / "dst", share_non_tensor=share_dest)
        sd = src.state_dict()
        if legacy:
            # the format before 0.12
            entry = {
                "_tensordict": {"__batch_size": src.batch_size, "__device": None},
                "_non_tensordict": dict(src.get("s")._non_tensordict),
            }
            meta = {"__batch_size": src.batch_size, "__device": None}
            sd = {"x": src["x"], "s": entry, "n": {"t": entry, **meta}, **meta}
        dst.load_state_dict(sd)
        assert dst["s"] == dst["n", "t"] == source
        assert read("dst") == (source, source)

        dst.update_(make(dest))
        assert dst["s"] == dst["n", "t"] == dest
        assert read("dst") == (dest, dest)
        assert src["s"] == src["n", "t"] == source
        if source_kind != "shared":
            assert read("src") == (source, source)

    @pytest.mark.parametrize("share", [False, True])
    def test_load_state_dict_dense_into_memmap(self, tmp_path, share):
        # #4384: this raised after the tensors were written
        dst = TensorDict(x=torch.zeros(2), s="old")
        dst.memmap_(tmp_path, share_non_tensor=share)
        dst.load_state_dict(TensorDict(x=torch.ones(2), s="new").state_dict())
        saved = TensorDict.load_memmap(tmp_path)
        assert dst["s"] == saved["s"] == "new"
        assert (saved["x"] == 1).all()

    def test_load_state_dict_memmap_other_type(self, tmp_path):
        # #4384: the source doesn't share its value, so the entry stops sharing
        # its own, which can't hold another type
        src = TensorDict(s=NonTensorData(7)).memmap_(tmp_path / "src")
        dst = TensorDict(s="dest").memmap_(tmp_path / "dst", share_non_tensor=True)
        dst.load_state_dict(src.state_dict())
        assert dst["s"] == TensorDict.load_memmap(tmp_path / "dst")["s"] == 7
        dst.update_(TensorDict(s="later"))
        assert dst["s"] == TensorDict.load_memmap(tmp_path / "dst")["s"] == "later"
        assert src["s"] == TensorDict.load_memmap(tmp_path / "src")["s"] == 7

    @pytest.mark.parametrize("value", ["long" * 50, "a\0b", 2**70, True, 7], ids=repr)
    def test_load_state_dict_value_that_shared_memory_cuts(self, tmp_path, value):
        # #4384: no value is cut or converted without an error
        dst = TensorDict(s=NonTensorData(3 if value in (2**70, True) else "dest"))
        old = dst["s"]
        dst.memmap_(tmp_path, share_non_tensor=True)
        sd = TensorDict(s=NonTensorData(value)).state_dict()
        with pytest.raises(RuntimeError, match="Failed to update 's'"):
            dst.load_state_dict(sd)
        assert TensorDict.load_memmap(tmp_path)["s"] == old

    def test_load_state_dict_plain_into_shared_entry(self):
        # #4384: the entry takes a value that was never shared as it is, so that
        # it can be pickled
        td = TensorDict(s=MetaData[str]("old")).share_memory_()
        td.get("s").load_state_dict(MetaData("new").state_dict())
        assert pickle.loads(pickle.dumps(td))["s"] == "new"

    @pytest.mark.parametrize("kind", ["shared", "memmap_shared"])
    def test_load_state_dict_shared_into_rows(self, tmp_path, kind):
        # #4384: the rows hold the shared object of the whole entry, so a load
        # into one must not write into it
        td = TensorDict(s=NonTensorData("old", batch_size=[2]), batch_size=[2])
        if kind == "shared":
            td.share_memory_()
        else:
            td.memmap_(tmp_path, share_non_tensor=True)
        rows = [td[0], td[1]]
        for row, value in zip(rows, "ab"):
            row.load_state_dict(TensorDict(s=value).share_memory_().state_dict())
        assert [row["s"] for row in rows] == ["a", "b"]

    @pytest.mark.parametrize(
        "value", [None, b"n", (1, 2), np.float32(1)], ids=lambda v: type(v).__name__
    )
    @pytest.mark.parametrize(
        "rows, src_rows", [("lazy", "stack"), ("lazy", "one"), ("stack", "stack")]
    )
    def test_load_state_dict_same_value_into_shared(self, value, rows, src_rows):
        # since #4277 and #4306, a load into rows in shared memory writes them, and
        # raised for the value that they had: shared memory can't store it
        def make(fill, value, rows):
            entry = NonTensorData(value, batch_size=[3])
            if rows == "stack":
                entry = NonTensorStack(*[NonTensorData(value) for _ in range(3)])
            td = TensorDict(a=torch.full((3,), fill), s=entry, batch_size=[3])
            return lazy_stack(list(td.unbind(0))) if rows == "lazy" else td

        dst = make(0.0, value, rows).share_memory_()
        dst.load_state_dict(make(1.0, value, src_rows).state_dict())
        assert (dst["a"] == 1).all()
        assert [row["s"] for row in dst.unbind(0)] == [value] * 3
        with pytest.raises((NotImplementedError, RuntimeError)):
            dst.load_state_dict(make(1.0, (3, 4), src_rows).state_dict())

    @staticmethod
    @contextlib.contextmanager
    def _next_request_interrupted(td, error):
        # as if a signal handler raises while the thread waits for the answer
        class Interrupted:
            def __init__(self, connection):
                self.connection, self.cut = connection, False

            def __getattr__(self, name):
                return getattr(self.connection, name)

            def recv(self):
                if not self.cut:
                    self.cut = True
                    raise error("interrupted")
                return self.connection.recv()

        td["a"]  # opens the connection of this thread
        local = td.get("a")._non_tensordict["data"]._tls.__dict__
        local["connection"] = Interrupted(local["connection"])
        try:
            yield
        finally:
            # a failed test leaves no answer for the next one
            if isinstance(local.get("connection"), Interrupted):
                local.pop("connection").close()

    @pytest.mark.parametrize("call", ["read", "update_", "share_memory_", "memmap"])
    @pytest.mark.parametrize("value", [{"k": 1}, [1]], ids=["dict", "list"])
    @pytest.mark.parametrize("error", [KeyboardInterrupt, TimeoutError])
    def test_shared_dict_after_interrupted_request(self, tmp_path, call, value, error):
        # #4432: an exception, such as one of Ctrl-C, that came while a shared dict or
        # list was read or written left the answer unread. Each later read in the
        # thread then returned the value of the one before it
        entries = {"a": value, "b": {"k": 2}, "c": [3]}
        td = TensorDict({k: NonTensorData(v) for k, v in entries.items()})
        td.share_memory_()
        with self._next_request_interrupted(td, error):
            with pytest.raises(error, match="interrupted"):
                if call == "read":
                    td["a"]
                elif call == "update_":
                    td.update_({"a": NonTensorData(type(value)())})
                elif call == "share_memory_":
                    TensorDict(a=NonTensorData(value)).share_memory_()
                else:
                    td.memmap(tmp_path)
            assert td["b"] == entries["b"]
            assert td["c"] == entries["c"]
            if call != "update_":
                assert td["a"] == value
            td.update_({"b": NonTensorData({"k": 4})})
            assert td["b"] == {"k": 4}
            assert td["c"] == entries["c"]

    @pytest.mark.skipif(
        os.name == "nt", reason="a Windows pipe can't be closed in one direction only"
    )
    @pytest.mark.parametrize("meanwhile", ["nothing", "default timeout", "handler"])
    def test_shared_list_after_interrupted_slow_write(self, meanwhile):
        # #4432: the process with the values still carries out a write that was cut
        # short: it must not replace the value of a later write
        class Slow:
            def __reduce__(self):
                return time.sleep, (1,)

        td = TensorDict(a=NonTensorData([0]), b=NonTensorData({"k": 2}))
        td.share_memory_()
        shared = td.get("a")._non_tensordict["data"]
        read = []

        def handler(*args):
            # the second alarm ends a wait that would have no end
            if read:
                raise TimeoutError("the write still waits")
            read.append(td["b"])

        default_timeout = socket.getdefaulttimeout()
        with self._next_request_interrupted(td, KeyboardInterrupt):
            with pytest.raises(KeyboardInterrupt, match="interrupted"):
                _update_shared_nontensor(shared, [Slow()])
            if meanwhile == "default timeout":
                socket.setdefaulttimeout(30)
            elif meanwhile == "handler":
                old_handler = signal.signal(signal.SIGALRM, handler)
                signal.setitimer(signal.ITIMER_REAL, 0.3, 20)
            try:
                _update_shared_nontensor(shared, [1])
            finally:
                if meanwhile == "default timeout":
                    socket.setdefaulttimeout(default_timeout)
                elif meanwhile == "handler":
                    signal.setitimer(signal.ITIMER_REAL, 0)
                    signal.signal(signal.SIGALRM, old_handler)
            time.sleep(1.5)
            assert td["a"] == [1]
            assert td["b"] == {"k": 2}
            assert read == ([{"k": 2}] if meanwhile == "handler" else [])

    @pytest.mark.skipif(
        os.name == "nt", reason="a Windows pipe can't be closed in one direction only"
    )
    def test_shared_list_after_interrupted_wait(self):
        # follow-up of #4432: the wait for a write that was cut short is cut short
        # too. On macOS, the next wait ended at once, and the first write came last
        class Slow:
            def __reduce__(self):
                return time.sleep, (1,)

        def handler(*args):
            raise TimeoutError("the wait is interrupted")

        td = TensorDict(a=NonTensorData([0]), b=NonTensorData({"k": 2}))
        td.share_memory_()
        shared = td.get("a")._non_tensordict["data"]
        old_handler = signal.signal(signal.SIGALRM, handler)
        try:
            with self._next_request_interrupted(td, KeyboardInterrupt):
                with pytest.raises(KeyboardInterrupt, match="interrupted"):
                    _update_shared_nontensor(shared, [Slow()])
                signal.setitimer(signal.ITIMER_REAL, 0.3)
                with pytest.raises(TimeoutError, match="the wait is interrupted"):
                    td["b"]
                _update_shared_nontensor(shared, [1])
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)
        time.sleep(1.5)
        assert td["a"] == [1]
        assert td["b"] == {"k": 2}

    @pytest.mark.skipif(
        os.name == "nt", reason="a Windows pipe can't be closed in one direction only"
    )
    def test_finish_cut_request_without_end(self):
        # follow-up of #4432: after the answer, it also waited for the other process
        # to close the connection. On macOS, this sometimes never came
        ours, theirs = mp.Pipe()
        theirs.send("an answer")
        _finish_cut_request(ours)
        assert ours.closed
        theirs.close()

    def test_shared_list_and_dict_read_in_one_request(self, monkeypatch):
        # #4384: one request for each item took 2 ms for 100 items, and another
        # process could write in between
        td = TensorDict(l=NonTensorData([1, 2]), d=NonTensorData({"a": 1}))
        td.share_memory_()
        calls = []
        call = BaseProxy._callmethod

        def count(self, name, *args):
            calls.append(name)
            return call(self, name, *args)

        monkeypatch.setattr(BaseProxy, "_callmethod", count)
        assert (td["l"], td["d"]) == ([1, 2], {"a": 1})
        assert calls == ["__getitem__", "copy"]

    def test_memmap_shared_list_set_itself(self, tmp_path):
        # #4384: the write emptied the list before it read it
        for value in (["a", "b"], {"a": 1}):
            td = TensorDict(s=NonTensorData(value))
            td.memmap_(tmp_path, share_non_tensor=True)
            td.set_("s", td.get("s"))
            assert td["s"] == value
            assert TensorDict.load_memmap(tmp_path)["s"] == value

    @pytest.mark.parametrize("value", ["abc", 3, float("nan")], ids=str)
    def test_shared_metadata_setitem_warning(self, value):
        # #4039: the value of a result is compared with the shared one
        td = TensorDict(
            x=torch.arange(4), m=MetaData(value, batch_size=[4]), batch_size=[4]
        ).share_memory_()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            td[:2] = td[2:]
            td[torch.tensor([2, 3])] = td[torch.tensor([1, 0])]
        assert td["x"].tolist() == [2, 3, 3, 2]
        other = TensorDict(x=torch.zeros(2, dtype=torch.long), m=MetaData("b"))
        other.batch_size = [2]
        with pytest.warns(UserWarning, match="may or may not be equal"):
            td[:2] = other

    def test_shared_string_read_ends(self, monkeypatch):
        # #4039: next to a process that writes a long string without a pause, two
        # reads may never agree
        td = TensorDict(x=torch.arange(2), s="abc", batch_size=[2]).share_memory_()
        reads = itertools.count()
        monkeypatch.setattr(
            td.get("s")._non_tensordict["data"],
            "get_obj",
            lambda: SimpleNamespace(value=str(next(reads)).encode()),
        )
        assert td[torch.tensor([1, 0])]["s"].isdigit()

    @pytest.mark.parametrize("value", [{"a": 1}, [1, 2]], ids=["dict", "list"])
    def test_shared_dict_or_list_index(self, value, monkeypatch):
        # #4039: a dict or a list is in the manager process: an operation that
        # does not read it makes no round trip there
        td = TensorDict(x=torch.arange(4), v=NonTensorData(value, batch_size=[4]))
        td.batch_size = [4]
        td.share_memory_()

        def no_call(*args, **kwargs):
            raise AssertionError("a call to the manager process")

        monkeypatch.setattr(BaseProxy, "_callmethod", no_call)
        assert td[torch.tensor([1, 0])]["x"].tolist() == [1, 0]
        assert td[2:]["x"].tolist() == [2, 3]
        assert td.reshape(2, 2)["x"].tolist() == [[0, 1], [2, 3]]

    def test_shared_string_writes(self):
        # #4039: a shared string reads as it was written, up to the first NUL
        values = ["a" * 100, "", "\u00e9" * 50, "ab\0c", "a" + "\u20ac" * 33, "b"]
        td = TensorDict(s="").share_memory_()
        for value in values:
            td.update_({"s": value})
            assert td["s"] == value.partition("\0")[0]

    @pytest.mark.parametrize("value", ["abc", 3, 1.5, True], ids=str)
    @pytest.mark.parametrize("strategy", ["shared", "memmap"])
    def test_shared_values_pickle(self, value, strategy, tmpdir):
        # #3623: a pickle of a shared value holds the value, so that the
        # tensordict goes through a queue. Pickling raised a RuntimeError
        td = TensorDict(
            x=torch.arange(4.0),
            v=NonTensorData(value, batch_size=[4]),
            p=_Data(data="pp", batch_size=[4]),
            batch_size=[4],
        )
        if strategy == "shared":
            td.share_memory_()
        else:
            td.memmap_(tmpdir, share_non_tensor=True)
        queue = mp.Queue()
        queue.put(td)
        for copy in (pickle.loads(pickle.dumps(td)), queue.get(timeout=60)):
            assert type(copy.get("v").data) is type(value)
            assert copy["v"] == value
            assert copy["p"].data == "pp"
            assert copy["x"].tolist() == [0.0, 1.0, 2.0, 3.0]
            assert copy.get("v").is_locked
            copy.update({"v": NonTensorData("new", batch_size=[4])}, inplace=True)
            assert copy["v"] == "new"
            assert td["v"] == value

    def test_shared_array_of_user_plain_lock(self):
        # #4039: a write takes the lock of the entry once, as another take of a
        # plain Lock never returns
        value = mp.Array("c", b"abc" + bytes(5), lock=mp.Lock())
        td = TensorDict(v=NonTensorData(value, batch_size=[4]), batch_size=[4])
        td.share_memory_()
        writer = threading.Thread(target=td.update_, args=({"v": "new"},), daemon=True)
        writer.start()
        writer.join(60)
        assert not writer.is_alive()
        assert td["v"] == "new"
        assert td[torch.tensor([1, 0])]["v"] == "new"

    @pytest.mark.parametrize("value", ["abc", 3], ids=["str", "int"])
    def test_shared_values_in_results_lock_held(self, value):
        # #4039: a process that was killed can hold the lock of an entry forever.
        # An operation that copies the entry does not wait for it
        td = TensorDict(x=torch.arange(4), v=NonTensorData(value, batch_size=[4]))
        td.batch_size = [4]
        td.share_memory_()
        lock = td.get("v")._non_tensordict["data"].get_lock()
        results = []

        def read():
            results.append(td[torch.tensor([1, 0])]["v"])
            results.append(td.reshape(2, 2)["v"])

        with lock:
            reader = threading.Thread(target=read, daemon=True)
            reader.start()
            reader.join(60)
        assert results == [value, value]

    def test_shared_object_of_user_kept_in_results(self):
        # #4039: an object of the user stays in the results if it is the value of
        # a MetaData[T], or if its bytes are not a string
        number, not_utf8 = mp.Value("i", 3), mp.Array("c", b"\xff\xfe")
        td = TensorDict(
            number=MetaData[type(number)](number, batch_size=[4]),
            not_utf8=NonTensorData(not_utf8, batch_size=[4]),
            batch_size=[4],
        ).share_memory_()
        for result in (td[torch.tensor([1, 0])], td[2:], td.reshape(2, 2)):
            assert result["number"] is number
            assert result["not_utf8"] is not_utf8
        assert td.copy()["number"] == 3

    def test_shared_string_read_during_write(self):
        # #4039: a read between two bytes of a write gave a mix of the two strings,
        # or a UnicodeDecodeError
        values = ["\u00e9" * 40, "a" + "\u00e9" * 40]
        td = TensorDict(s=values[0], batch_size=[4]).share_memory_()
        index = torch.tensor([1, 0])

        def write():
            for i in range(200):
                td.get("s").update_(NonTensorData(values[i % 2], batch_size=[4]))

        interval = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)
        try:
            with ThreadPoolExecutor(1) as executor:
                future = executor.submit(write)
                while not future.done():
                    assert td["s"] in values
                    assert td[index]["s"] in values
                future.result()
        finally:
            sys.setswitchinterval(interval)

    @pytest.mark.parametrize("strategy", ["shared", "memmap"])
    @pytest.mark.parametrize(
        "val0,val1",
        [
            (2**40, 2**41),
            (True, False),
            ("x" * 150, "y" * 150),
            # Kept unshared, like the unsupported types: no in-place update
            (b"abc", None),
        ],
        ids=["int64", "bool", "long_str", "bytes"],
    )
    def test_shared_values(self, val0, val1, strategy, tmpdir):
        # Sharing keeps the type and the whole value
        td = TensorDict({"val": NonTensorData(data=val0, batch_size=[])}, [])
        if strategy == "shared":
            td.share_memory_()
        else:
            td.memmap_(tmpdir, share_non_tensor=True)
        assert type(td["val"]) is type(val0)
        assert td["val"] == val0
        if val1 is not None:
            td.update_(TensorDict({"val": NonTensorData(data=val1, batch_size=[])}, []))
            assert type(td["val"]) is type(val1)
            assert td["val"] == val1

    @pytest.mark.parametrize(
        "data",
        [
            "a string",
            3,
            None,
            [1, 2],
            {"a": [1]},
            [torch.zeros(1), np.zeros(1)],
            {"t": torch.zeros(1), "a": (np.zeros(1),)},
        ],
    )
    def test_copy(self, data, monkeypatch):
        nt = NonTensorData(data, batch_size=[2], names=["n"], device="cpu")
        is_leaf = not isinstance(data, (list, dict))

        # A shallow copy skips the pytree pass over the non-tensor fields: of
        # a value that is not a container (#2554), and of dicts and lists
        # (#2862)
        def tree_map(*args, **kwargs):
            raise AssertionError("tree_map was called")

        monkeypatch.setattr(sys.modules[NonTensorData.__module__], "tree_map", tree_map)
        for copy in (nt.copy(), nt._clone(recurse=False)):
            assert type(copy) is NonTensorData
            assert copy._tensordict is not nt._tensordict
            assert copy.batch_size == nt.batch_size
            assert copy.names == nt.names
            assert copy.device == nt.device
            assert copy.data == data
            # containers are copied, other values are not
            assert (copy.data is nt.data) is is_leaf

    @pytest.mark.parametrize(
        "data",
        [
            "s",
            None,
            b"b",
            [{"role": "user", "content": "q"}],
            {"a": 1, "b": [1.5, {"c": (True, "d")}], "o": object()},
            (1, "x", [2]),
            collections.OrderedDict(a=[1]),
            collections.namedtuple("NT", "a b")(1, [2]),
            torch.arange(3),
            np.arange(3),
            TensorDict(a=torch.zeros(2)),
            {"td": TensorDict(a=torch.zeros(2)), "l": [torch.ones(1)]},
        ],
        ids=lambda data: type(data).__name__,
    )
    @pytest.mark.parametrize("cls", ["NonTensorData", "MetaData", "subclass"])
    @pytest.mark.parametrize("locked", [False, True])
    def test_copy_matches_general_path(self, data, cls, locked):
        # The fast shallow copy of a NonTensorData gives what
        # TensorClass._clone gives: new dicts, lists and tuples, the same
        # leaves, and the same attributes
        if cls == "subclass":

            class NonTensorDataSubclass(NonTensorData):
                pass

            cls = NonTensorDataSubclass
        else:
            cls = {"NonTensorData": NonTensorData, "MetaData": MetaData}[cls]
        nt = cls(data, batch_size=[2], names=["n"], device="cpu", _metadata={"k": [1]})
        if locked:
            nt.lock_()

        def structure(src, value):
            # the type of each container and whether it is the source's
            result = [type(value), value is src]
            if type(value) in (dict, collections.OrderedDict):
                result += [(k, structure(src[k], v)) for k, v in value.items()]
            elif isinstance(value, (list, tuple)):
                result += [structure(s, v) for s, v in zip(src, value)]
            return result

        expected = TensorClass._clone(nt, recurse=False)
        for copy in (nt.copy(), nt._clone(recurse=False)):
            assert type(copy) is type(expected)
            assert list(copy.__dict__) == list(expected.__dict__)
            assert type(copy._tensordict) is type(expected._tensordict)
            assert copy._tensordict is not nt._tensordict
            assert copy.batch_size == expected.batch_size
            assert copy.names == expected.names
            assert copy.device == expected.device
            assert copy.is_locked == expected.is_locked
            assert list(copy._non_tensordict) == list(expected._non_tensordict)
            for key, value in copy._non_tensordict.items():
                assert structure(nt._non_tensordict[key], value) == structure(
                    nt._non_tensordict[key], expected._non_tensordict[key]
                )

    def test_shared_copy_non_tensor_data(self):
        # copy() of a shared NonTensorData reads the value, not the shared
        # wrapper, as clone(recurse=False) does
        nt = NonTensorData("hello").share_memory_()
        for copy in (nt.copy(), nt.clone(recurse=False)):
            assert copy.data == "hello"

    def test_shared_copy(self):
        # A shallow copy of a shared tensordict reads the values, not the
        # shared wrappers, and keeps sharing them like the tensors
        td = TensorDict(
            a=torch.zeros(3),
            s="hello",
            n=NonTensorData(3.5, batch_size=[3]),
            sub=TensorDict(s="x", batch_size=[3]),
            batch_size=[3],
        ).share_memory_()
        for copy in (td.copy(), td.clone(recurse=False)):
            assert copy["s"] == "hello"
            assert copy["n"] == 3.5
            assert copy["sub", "s"] == "x"
            assert copy.get("s").is_shared()
        copy = td.copy()
        # update_ with tensor entries in the source skips the non-tensor
        # leaves of a shared tensordict (#2487), so the str and the tensor are
        # written in two calls
        copy.update_({"s": "bye"})
        copy.update_({"a": torch.ones(3)})
        assert td["s"] == "bye"
        assert (td["a"] == 1).all()

    def test_memmap_share_non_tensor_copy(self, tmpdir):
        # A shallow copy of a tensordict memory-mapped with share_non_tensor
        # reads the values, not the shared wrappers
        td = TensorDict(
            a=torch.zeros(3),
            s="hello",
            n=NonTensorData(3.5, batch_size=[3]),
            sub=TensorDict(s="x", batch_size=[3]),
            batch_size=[3],
        ).memmap_(tmpdir, share_non_tensor=True)
        for copy in (td.copy(), td.clone(recurse=False)):
            assert copy["s"] == "hello"
            assert copy["n"] == 3.5
            assert copy["sub", "s"] == "x"

    @staticmethod
    def _start(process):
        with warnings.catch_warnings():
            # the other threads of the test run: the child needs none of them
            warnings.filterwarnings("ignore", ".*multi-threaded, use of fork")
            process.start()

    @staticmethod
    def _write_and_read_in_turns(td, keys, pipe):
        while True:
            key, value = pipe.recv()
            if key is not None:
                td.set_(key, NonTensorData(value))
            pipe.send([td[key] for key in keys])

    @pytest.mark.parametrize(
        "start_method", ["fork", pytest.param("spawn", marks=pytest.mark.slow)]
    )
    def test_memmap_shared_value_in_other_process(self, start_method, tmp_path):
        # #4392: a write put a new shared object in the entry, so another
        # process read an old value, or the value of another entry. The two
        # processes take turns here: no read runs next to a write.
        if start_method == "fork" and sys.platform != "linux":
            pytest.skip("fork() is only safe on Linux")
        make = {
            "s": lambda i: f"s{i}",
            "other": lambda i: "other" * i,
            ("nested", "s"): lambda i: f"nested{i}",
            "i": lambda i: i,
            "f": lambda i: i + 0.5,
            "d": lambda i: {f"k{i}": i},
            "l": lambda i: [i] * i,
        }
        td = TensorDict(x=torch.zeros(2))
        for key, value in make.items():
            td.set_non_tensor(key, value(1))
        td.memmap_(tmp_path, share_non_tensor=True)
        pipe, end = mp.get_context(start_method).Pipe()
        process = mp.get_context(start_method).Process(
            target=self._write_and_read_in_turns, args=(td, list(make), end)
        )
        self._start(process)
        end.close()
        expected = [td[key] for key in make]
        try:
            for i in range(2, 8):
                for n, (key, value) in enumerate(make.items()):
                    if i % 3:
                        td.set_(key, NonTensorData(value(i)))
                        pipe.send((None, None))
                    else:
                        pipe.send((key, value(i)))
                    expected[n] = value(i)
                    assert pipe.poll(60)
                    assert pipe.recv() == expected
                    assert [td[key] for key in make] == expected
                    loaded = TensorDict.load_memmap(tmp_path)
                    assert [loaded[key] for key in make] == expected
        finally:
            process.kill()
            process.join()

    @pytest.mark.skipif(sys.platform != "linux", reason="fork() is only safe on Linux")
    @pytest.mark.parametrize("start_method", ["fork"])
    @pytest.mark.parametrize("source", ["memmap", "shared"])
    def test_load_state_dict_shared_value_in_other_process(
        self, start_method, source, tmp_path
    ):
        # #4392: the state dict of a shared tensordict put a new shared object in
        # the entries, and another process read the value of another entry
        td = TensorDict(s="s1", other="o1", i=NonTensorData(1), d=NonTensorData({1: 1}))
        td.memmap_(tmp_path / "td", share_non_tensor=True)
        keys = ["s", "other", "i", "d"]
        ctx = mp.get_context(start_method)
        pipe, end = ctx.Pipe()
        process = ctx.Process(
            target=self._write_and_read_in_turns, args=(td, keys, end)
        )
        self._start(process)
        end.close()
        try:
            for i in range(2, 8):
                expected = [f"s{i}", f"o{i}", i, {i: i}]
                src = TensorDict(
                    {key: NonTensorData(v) for key, v in zip(keys, expected)}
                )
                if i == 5:
                    td.update_(src)
                elif source == "memmap":
                    src.memmap_(tmp_path / str(i), share_non_tensor=True)
                    td.load_state_dict(src.state_dict())
                else:
                    td.load_state_dict(src.share_memory_().state_dict())
                pipe.send((None, None))
                assert pipe.poll(60)
                assert pipe.recv() == expected
                assert [td[key] for key in keys] == expected
                loaded = TensorDict.load_memmap(tmp_path / "td", allow_pickle=True)
                assert [loaded[key] for key in keys] == expected
        finally:
            process.kill()
            process.join()

    def test_load_state_dict_shared_into_written_row(self, tmp_path):
        # #4392: a write through a row does not make it the owner of the shared
        # object, so a later load changes this row only
        td = TensorDict(s=NonTensorData("old", batch_size=[2]), batch_size=[2])
        td.memmap_(tmp_path, share_non_tensor=True)
        row = td[0]
        row.update_({"s": "written"})
        row.load_state_dict(TensorDict(s="loaded").share_memory_().state_dict())
        assert (row["s"], td["s"], td[1]["s"]) == ("loaded", "written", "written")

    @pytest.mark.parametrize(
        "old,new",
        [
            ({"a": 1, "b": 1}, {"a": 2, "b": 2}),
            ({"a": 1}, {"a": 2, "b": 2}),
            ({"a": 1, "b": 1, "c": 1}, {"a": 2, "c": 2}),
            ({"a": 1, "b": 1}, {"c": 2}),
        ],
        ids=["same", "more", "fewer", "other"],
    )
    def test_shared_dict_read_during_write(self, old, new, tmp_path, monkeypatch):
        # #4392: a write cleared the shared dict and then filled it, so another
        # process could read an empty dict. This one reads after every request.
        td = TensorDict(d=NonTensorData(old))
        td.memmap_(tmp_path, share_non_tensor=True)
        request, reads = BaseProxy._callmethod, []

        def request_and_read(self, *args, **kwargs):
            result = request(self, *args, **kwargs)
            reads.append(request(self, "copy"))
            return result

        with monkeypatch.context() as m:
            m.setattr(BaseProxy, "_callmethod", request_and_read)
            td.update_({"d": NonTensorData(new)})
        assert reads
        for read in reads:
            assert read.items() >= new.items()
        assert td["d"] == new

    @pytest.mark.parametrize("how", ["memmap", "share_memory"])
    @pytest.mark.parametrize("new", [{}, {float("nan"): 2}], ids=["empty", "nan"])
    def test_shared_dict_write_replaces_keys(self, how, new, tmp_path):
        # #4392: no key of an earlier write stays, nor one that is not equal to itself
        td = TensorDict(d=NonTensorData({"a": 1, "b": 1}))
        if how == "memmap":
            td.memmap_(tmp_path, share_non_tensor=True)
        else:
            td.share_memory_()
        for _ in range(2):
            td.update_({"d": NonTensorData(new)})
            assert str(td["d"]) == str(new)

    @pytest.mark.parametrize("share", [True, False])
    def test_memmap_row_saved_path_after_write(self, share, tmp_path):
        # #4392: only a row that shares its value keeps no folder after a write
        td = TensorDict(s=NonTensorData("a", batch_size=[2]), batch_size=[2])
        row = td.memmap_(tmp_path, share_non_tensor=share)[0]
        row.update_({"s": "b"})
        path = None if share else tmp_path / "s" / "_tensordict"
        assert row.get("s").saved_path == path

    @pytest.mark.parametrize("share", [True, False])
    def test_memmap_failed_write(self, share, tmp_path):
        # #4392: after a write of the file that failed, a shared entry read as the
        # shared object. It stays memory-mapped, so the next write saves again.
        td = TensorDict(s="a").memmap_(tmp_path, share_non_tensor=share)
        entry, meta = td.get("s"), tmp_path / "s" / "meta.json"
        meta.unlink()
        meta.mkdir()
        with pytest.raises(OSError):
            entry.update_(NonTensorData("b"))
        assert td["s"] == "b"
        assert entry.is_memmap() is share
        meta.rmdir()
        entry.update_(NonTensorData("c"))
        assert td["s"] == "c"
        assert meta.exists() is share

    @pytest.mark.parametrize("share", [True, False])
    def test_memmap_write_keeps_file_metadata(self, share, tmp_path):
        # the description of the memmap itself is not saved, nor by a write
        td = TensorDict(s="a").memmap_(tmp_path, share_non_tensor=share)
        path = tmp_path / "s" / "meta.json"
        saved = json.loads(path.read_text())
        assert saved["_metadata"] is None
        td.update_({"s": "b"})
        assert json.loads(path.read_text()) == {**saved, "data": "b"}

    def test_memmap_shared_value_read_during_write(self, tmp_path, monkeypatch):
        # #4392: while the file was written, a read in another thread returned
        # the shared object instead of its value
        td = TensorDict(s="old").memmap_(tmp_path, share_non_tensor=True)
        tc = sys.modules["tensordict.tensorclass"]
        dumps, read = json.dumps, []

        def read_and_dump(*args, **kwargs):
            read.append(td["s"])
            return dumps(*args, **kwargs)

        monkeypatch.setattr(tc, "json", SimpleNamespace(dumps=read_and_dump))
        td.update_({"s": "new"})
        assert read == ["new"]

    def test_memmap_shared_row_sees_all_writes(self, tmp_path):
        # #4392: a row saw the first write, and none after it
        td = TensorDict(x=torch.zeros(2), s="a", batch_size=[2])
        td.memmap_(tmp_path, share_non_tensor=True)
        row = td[0]
        for value in "bcd":
            td.update_({"x": torch.ones(2), "s": value})
            assert row["s"] == value

    def test_memmap_shared_str_keeps_its_size(self, tmp_path):
        # #4392: a short value made the shared object smaller, and the next
        # long one was cut
        td = TensorDict(s="a" * 300).memmap_(tmp_path, share_non_tensor=True)
        td.update_({"s": "b"})
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            td.update_({"s": "c" * 200})
        assert td["s"] == TensorDict.load_memmap(tmp_path)["s"] == "c" * 200

    @pytest.mark.parametrize("strategy", ["shared", "memmap"])
    @pytest.mark.parametrize(
        "val1,expected",
        [
            ("y" * 99 + "\u00e9", "y" * 99),
            ("y" * 98 + "\u20ac", "y" * 98),
            ("y" * 97 + "\U0001f600", "y" * 97),
        ],
        ids=["2-byte", "3-byte", "4-byte"],
    )
    def test_shared_str_cut_on_char(self, val1, expected, strategy, tmpdir):
        # A shared str has a fixed size: a longer new value is cut on a
        # character boundary, so it can still be read back
        td = TensorDict({"val": NonTensorData(data="abc", batch_size=[])}, [])
        if strategy == "shared":
            td.share_memory_()
        else:
            td.memmap_(tmpdir, share_non_tensor=True)
        with pytest.warns(UserWarning, match="holds at most 100 bytes"):
            td.update_(TensorDict({"val": NonTensorData(data=val1, batch_size=[])}, []))
        assert td["val"] == expected

    @pytest.mark.parametrize("strategy", ["shared", "memmap"])
    def test_shared_value_lost_warns(self, strategy, tmpdir):
        # Writes that do not fit the shared value warn instead of losing data
        # silently (#2163); writes that fit do not warn.
        td = TensorDict(s=NonTensorData("abc"), i=NonTensorData(3))
        if strategy == "shared":
            td.share_memory_()
        else:
            td.memmap_(tmpdir, share_non_tensor=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            td.update_(
                TensorDict(s=NonTensorData("y" * 100), i=NonTensorData(2**63 - 1))
            )
            td.update_(TensorDict(i=NonTensorData(-(2**63))))
        with pytest.warns(UserWarning, match="the new 120-byte value was cut"):
            td.update_(TensorDict(s=NonTensorData("y" * 120)))
        assert td["s"] == "y" * 100
        with pytest.warns(UserWarning, match="it is stored as 0"):
            td.update_(TensorDict(i=NonTensorData(2**64)))
        assert td["i"] == 0
        with pytest.warns(UserWarning, match="stored as 9223372036854775807"):
            td.set_("i", NonTensorData(-(2**63) - 1))
        assert td["i"] == 2**63 - 1
        if strategy == "shared":
            td = TensorDict(i=NonTensorData(2**64))
            with pytest.warns(UserWarning, match="it is stored as 0"):
                td.share_memory_()
            assert td["i"] == 0

    @pytest.mark.slow
    @pytest.mark.skipif(sys.platform == "win32", reason="Windows has no fork context")
    @pytest.mark.parametrize("method", ["spawn", "forkserver"])
    def test_shared_value_of_fork_context_in_spawned_process(self, method, tmp_path):
        # #4415: if the default start method is fork, a spawned process got a lock
        # that it cannot use, and crashed on Python 3.10 when it read a value. The
        # tests run with the default spawn, so a program of its own sets fork
        program = tmp_path / "program.py"
        program.write_text(
            f"""
import torch
from tensordict import NonTensorData, TensorDict
from torch import multiprocessing as mp


def child(td):
    assert td["s"] == td["nested", "s"] == "a"
    assert [td[key] for key in "ifb"] == [1, 0.5, True]
    td["x"].fill_(1)


if __name__ == "__main__":
    mp.set_start_method("fork")
    td = TensorDict(x=torch.zeros(2), s="a", nested=TensorDict(s="a"))
    for key, value in dict(i=1, f=0.5, b=True).items():
        td[key] = NonTensorData(value)
    td.share_memory_()
    process = mp.get_context({method!r}).Process(target=child, args=(td,))
    process.start()
    process.join()
    assert process.exitcode == 0, process.exitcode
    assert (td["x"] == 1).all()
"""
        )
        subprocess.run(
            [sys.executable, program],
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
            check=True,
        )

    def _update_stack(self, td):
        # print the child's Python stack if it dies on a signal (#2669)
        faulthandler.enable()
        td[1::2] = TensorDict({"val": NonTensorData(data=3, batch_size=[5])}, [5])

    @pytest.mark.slow
    @pytest.mark.parametrize("update", ["update_at_", "slice"])
    @pytest.mark.parametrize(
        "strategy,share_non_tensor",
        [["shared", None], ["memmap", True], ["memmap", False]],
    )
    def test_shared_stack(self, strategy, update, share_non_tensor, tmpdir):
        td = TensorDict({"val": NonTensorData(data=0, batch_size=[10])}, [10])
        newdata = TensorDict({"val": NonTensorData(data=1, batch_size=[5])}, [5])
        if update == "slice":
            td[1::2] = newdata
        elif update == "update_at_":
            td.update_at_(newdata, slice(1, None, 2))
        else:
            raise NotImplementedError
        if strategy == "shared":
            td.share_memory_()
        elif strategy == "memmap":
            td.memmap_(tmpdir, share_non_tensor=share_non_tensor)
        else:
            raise NotImplementedError
        assert td.get("val").tolist() == [0, 1] * 5

        newdata = TensorDict({"val": NonTensorData(data=2, batch_size=[5])}, [5])
        if update == "slice":
            td[1::2] = newdata
        elif update == "update_at_":
            td.update_at_(newdata, slice(1, None, 2))
        else:
            raise NotImplementedError

        assert td.get("val").tolist() == [0, 2] * 5
        if strategy == "memmap":
            assert TensorDict.load_memmap(tmpdir).get("val").tolist() == [0, 2] * 5

        proc = mp.get_context(mp_ctx).Process(target=self._update_stack, args=(td,))
        proc.start()
        proc.join()
        # a crashed child must show as a crash, not as a missing write (#2669)
        assert proc.exitcode == 0
        if share_non_tensor in (True, None):
            assert td.get("val").tolist() == [0, 3] * 5
        else:
            assert td.get("val").tolist() == [0, 2] * 5

        if strategy == "memmap":
            assert TensorDict.load_memmap(tmpdir).get("val").tolist() == [0, 3] * 5

    def test_squeeze_unsqueeze(self):
        td = TensorDict(foo=NonTensorData(3))
        tdu = td.unsqueeze(0)
        assert isinstance(tdu.get("foo"), NonTensorStack)
        assert tdu["foo"] == [3]
        assert isinstance(tdu.squeeze()["foo"], int)
        assert isinstance(tdu.squeeze().get("foo"), NonTensorData)
        assert isinstance(tdu.squeeze(0)["foo"], int)
        assert isinstance(tdu.squeeze(0).get("foo"), NonTensorData)

    def test_to_dict_numpy_namedtuple_non_unique_stack(self):
        # retain_none=False drops a stack of None values and keeps a stack of
        # different values, whose .data raises AttributeError
        td = TensorDict(
            a=torch.zeros(2),
            s=NonTensorStack("x", "y"),
            n=NonTensorStack(None, None),
            batch_size=[2],
        )
        as_dict = td.to_dict(retain_none=False)
        assert list(as_dict) == ["a", "s"]
        assert as_dict["s"] == ["x", "y"]
        as_numpy = td.numpy()
        assert list(as_numpy) == ["a", "s"]
        assert isinstance(as_numpy["a"], np.ndarray)
        assert as_numpy["s"] == ["x", "y"]
        as_namedtuple = td.to_namedtuple()
        assert as_namedtuple._fields == ("a", "s")
        assert as_namedtuple.s == ["x", "y"]

        # from_pytree stores a list of tensors in a namedtuple as a
        # NonTensorStack, and to_pytree rebuilds the namedtuple with
        # to_namedtuple
        NT = collections.namedtuple("NT", ["a", "b"])
        nt = NT(a=torch.zeros(3), b=[torch.zeros(2), torch.ones(3)])
        nt_recon = TensorDict.from_pytree(nt).to_pytree()
        assert type(nt_recon) is NT
        assert (nt_recon.a == nt.a).all()
        assert len(nt_recon.b) == 2
        assert all((x == y).all() for x, y in zip(nt_recon.b, nt.b))

    def test_view(self):
        td = NonTensorStack(*[str(i) for i in range(60)])
        tdv = td.view(3, 4, 5)
        assert isinstance(tdv, NonTensorStack)
        assert isinstance(tdv[0], NonTensorStack)
        assert isinstance(tdv[0, 0], NonTensorStack)
        assert tdv.shape == (3, 4, 5)
        assert tdv.view(60).shape == (60,)
        assert tdv.view(60).tolist() == [str(i) for i in range(60)]
        assert tdv.flatten().tolist() == [str(i) for i in range(60)]

    def test_view_drop_size_one_dim(self):
        strings = [["00", "01", "02"], ["10", "11", "12"]]
        stack = NonTensorStack.from_list(strings).unsqueeze(1)
        assert stack.shape == (2, 1, 3)
        for out in (stack.view(2, 3), stack.reshape(2, 3)):
            assert isinstance(out, NonTensorStack)
            assert out.shape == (2, 3)
            assert out.tolist() == strings
        td = TensorDict(
            {"i": torch.arange(6).view(2, 3), "s": NonTensorStack.from_list(strings)},
            [2, 3],
        )
        out = td.unsqueeze(1).squeeze()
        assert out.get("s").shape == (2, 3)
        assert out["s"] == strings

    def test_where_copies_entries(self):
        # The result has its own entries, which hold the input data as they are
        class NoDeepCopy:
            def __deepcopy__(self, memo):
                raise TypeError("cannot deep-copy")

        condition = torch.tensor([True, False])
        tensor = NonTensorStack("a", "b")
        other = NonTensorStack("x", "y")
        result = tensor.where(condition, other)
        assert result.tolist() == ["a", "y"]
        result[0] = "z"
        result[1] = "z"
        assert tensor.tolist() == ["a", "b"]
        assert other.tolist() == ["x", "y"]
        data = [NoDeepCopy() for _ in range(4)]
        result = NonTensorStack(*data[:2]).where(condition, NonTensorStack(*data[2:]))
        assert result.tolist() == [data[0], data[3]]

    def test_where(self):
        condition = torch.tensor([True, False])
        tensor = NonTensorStack(
            *[NonTensorData(["a"]), NonTensorData(["a"])], batch_size=(2,)
        )
        other = NonTensorStack(
            *[NonTensorData(["b"]), NonTensorData(["b"])], batch_size=(2,)
        )
        out = NonTensorStack(
            *[NonTensorData(["none"]), NonTensorData(["none"])], batch_size=(2,)
        )
        result = tensor.where(condition=condition, other=other, out=out, pad=0)
        assert result.tolist() == [["a"], ["b"]]
        condition = torch.tensor([True, False])
        tensor = NonTensorStack(
            *[NonTensorData(["a"]), NonTensorData(["a"])], batch_size=(2,)
        )
        other = NonTensorStack(
            *[NonTensorData(["a"]), NonTensorData(["a"])], batch_size=(2,)
        )
        out = NonTensorStack(
            *[NonTensorData(["a"]), NonTensorData(["a"])], batch_size=(2,)
        )
        result = tensor.where(condition=condition, other=other, out=out, pad=0)
        assert result.tolist() == [["a"], ["a"]]

    def test_torch_where_non_tensor_data(self):
        # torch.where is not passed through to NonTensorData.where
        condition = torch.tensor([True, False])
        with pytest.raises(TypeError, match="Multiple dispatch failed"):
            torch.where(
                condition,
                NonTensorData("a", batch_size=(2,)),
                NonTensorData("b", batch_size=(2,)),
            )

    def test_where_non_tensor_data(self):
        # The condition picks the value of each element (#2071)
        condition = torch.tensor([True, False, True, False])
        a = NonTensorData("a", batch_size=(4,))
        b = NonTensorData("b", batch_size=(4,))
        result = a.where(condition, b)
        assert isinstance(result, NonTensorStack)
        assert result.tolist() == ["a", "b", "a", "b"]
        assert a.where(~condition, b).tolist() == ["b", "a", "b", "a"]
        result = a.where(condition, NonTensorStack("w", "x", "y", "z"))
        assert result.tolist() == ["a", "x", "a", "z"]
        assert a.where(condition, NonTensorData("b")).tolist() == ["a", "b"] * 2
        result = NonTensorData("a", batch_size=(4, 2)).where(
            condition, NonTensorData("b", batch_size=(4, 2))
        )
        assert result.tolist() == [["a"] * 2, ["b"] * 2] * 2
        # A uniform result stays a NonTensorData
        for cond, other, value in [
            (torch.ones(4, dtype=torch.bool), b, "a"),
            (torch.zeros(4, dtype=torch.bool), b, "b"),
            (condition, a.clone(), "a"),
            (condition, NonTensorStack("x", "a", "y", "a"), "a"),
        ]:
            result = a.where(cond, other)
            assert isinstance(result, NonTensorData)
            assert result.batch_size == (4,)
            assert result.data == value
        assert NonTensorData("a").where(torch.tensor(False), b[0]).data == "b"
        # out receives the result if it can hold it
        out = NonTensorData("c", batch_size=(4,))
        assert a.where(torch.zeros(4, dtype=torch.bool), b, out=out) is out
        assert out.data == "b"
        out = NonTensorStack("1", "2", "3", "4")
        assert a.where(condition, b, out=out) is out
        assert out.tolist() == ["a", "b", "a", "b"]
        # through TensorDict.where, also with out=, as TorchRL's partial reset
        td = TensorDict(x=torch.zeros(4), s=a, batch_size=(4,))
        other = TensorDict(x=torch.ones(4), s=b, batch_size=(4,))
        assert td.where(condition, other).get("s").tolist() == ["a", "b"] * 2
        td.where(condition, other, out=td, pad=0, update_batch_size=True)
        assert td["x"].tolist() == [0.0, 1.0, 0.0, 1.0]
        assert td.get("s").tolist() == ["a", "b", "a", "b"]
        # an other that does not expand to the batch size raises
        with pytest.raises(ValueError):
            a.where(condition, NonTensorData("b", batch_size=(3, 4)))

    def test_linked_list_str(self):
        td = TensorDict(a=NonTensorStack("foo", "bar"), batch_size=(2,))
        # str must not double-wrap: list has no __str__ of its own, so a
        # naive super().__str__() would bounce back to LinkedList.__repr__.
        assert str(td["a"]) == "LinkedList(['foo', 'bar'])"
        assert repr(td["a"]) == "LinkedList(['foo', 'bar'])"

    @pytest.mark.parametrize(
        "batch_size,data",
        [((2,), ["foo", "bar"]), ((2, 2), [["a", "b"], ["c", "d"]])],
    )
    def test_linked_list_tolist(self, batch_size, data):
        # Regression test for #3077: td[key].tolist() gives the plain list
        # that td.get(key).tolist() gives, and the copy is not linked.
        td = TensorDict(batch_size=batch_size)
        td["a"] = data
        values = td["a"]
        result = values.tolist()
        assert result == td.get("a").tolist() == data

        def check_plain(x):
            assert type(x) is list
            for item in x:
                if isinstance(item, list):
                    check_plain(item)

        check_plain(result)
        result[0] = "z"
        assert td["a"] == data
        assert values._td() is td.get("a")

    @pytest.mark.parametrize("batch_size", [(3,), (2, 3), (0,), (2, 0), (0, 2)])
    @pytest.mark.parametrize(
        "kind", ["data", "meta", "list", "dict", "array", "none", "shared", "memmap"]
    )
    def test_tolist_reads_each_row(self, kind, batch_size, tmpdir):
        # tolist() gives the list that reading each row gives: the same items,
        # the same object where the rows hold it, and a new inner list per row
        value = {"list": [1], "dict": {"k": 0}, "array": np.arange(2), "none": None}
        if kind == "meta":
            entry = MetaData("a", batch_size=batch_size)
        else:
            entry = NonTensorData(value.get(kind, "a"), batch_size=batch_size)
        if kind == "shared":
            entry = TensorDict(s=entry, batch_size=batch_size).share_memory_().get("s")
        elif kind == "memmap":
            entry = TensorDict(s=entry, batch_size=batch_size).memmap_(tmpdir).get("s")

        def rows(x):
            return x.data if not x.batch_size else [rows(row) for row in x.unbind(0)]

        def check(got, want, depth):
            if depth:
                assert type(got) is list and len(got) == len(want)
                for g, w in zip(got, want):
                    check(g, w, depth - 1)
            elif kind in ("shared", "memmap"):
                assert type(got) is type(want) and got == want
            else:
                assert got is want

        result = entry.tolist()
        check(result, rows(entry), len(batch_size))
        if len(batch_size) == 2 and batch_size[0]:
            assert result[0] is not result[1]
        assert type(entry.tolist(as_linked_list=True)).__name__ == "LinkedList"

    def test_nontensorstack_boolean_mask(self):
        td = TensorDict(
            {
                "x": torch.arange(3),
                "instr": NonTensorStack("a", "b", "c"),
            },
            batch_size=[3],
        )
        mask = torch.tensor([True, False, True])
        masked = td[mask]
        assert isinstance(masked.get("instr"), NonTensorStack)
        assert masked.get("instr").batch_size == torch.Size([2])
        assert masked.get("instr").tolist() == ["a", "c"]
        assert masked["instr"] == ["a", "c"]
        # all-False mask
        empty = td[torch.zeros(3, dtype=torch.bool)]
        assert empty.batch_size == torch.Size([0])
        assert empty.get("instr").batch_size == torch.Size([0])
        assert empty.get("instr").tolist() == []

    def test_nontensorstack_boolean_mask_2d(self):
        instr = torch.stack(
            [NonTensorStack(*[f"{i}{j}" for j in range(2)]) for i in range(3)]
        )
        td = TensorDict(
            {"instr": instr, "x": torch.arange(6).view(3, 2)}, batch_size=[3, 2]
        )
        # mask along dim 0 of a 2D NonTensorStack used to raise an IndexError
        mask = torch.tensor([True, False, True])
        masked = td[mask]
        assert masked.get("instr").tolist() == [["00", "01"], ["20", "21"]]
        assert masked["x"].tolist() == [[0, 1], [4, 5]]
        # full-shape mask flattens
        full_mask = torch.tensor([[True, False], [False, True], [True, True]])
        assert td[full_mask].get("instr").tolist() == ["00", "11", "20", "21"]
        # boolean setitem with nested stacks
        value = TensorDict(
            {
                "instr": torch.stack(
                    [NonTensorStack("p", "q"), NonTensorStack("r", "s")]
                ),
                "x": torch.zeros(2, 2, dtype=torch.long),
            },
            batch_size=[2, 2],
        )
        td[mask] = value
        assert td.get("instr").tolist() == [["p", "q"], ["10", "11"], ["r", "s"]]

    def test_nontensorstack_scalar_bool_index(self):
        stack = NonTensorStack("a", "b")
        assert stack[torch.tensor(True)].tolist() == [["a", "b"]]
        assert stack[torch.tensor(False)].batch_size == torch.Size([0, 2])
        indexed = stack[(torch.tensor(True),)]
        assert isinstance(indexed, NonTensorStack)
        assert indexed.batch_size == torch.Size([1, 2])
        assert indexed.tolist() == [["a", "b"]]
        # masking to empty keeps the NonTensorStack type
        empty = stack[torch.zeros(2, dtype=torch.bool)]
        assert isinstance(empty, NonTensorStack)
        assert empty.batch_size == torch.Size([0])
        assert empty.tolist() == []

    def test_nontensorstack_advanced_index_copies(self):
        stack = NonTensorStack("walk", "jump", "stand")
        # advanced indexing returns independent entries, as it does for
        # tensors: neither the source nor the repeated entries alias each other
        gathered = stack[torch.tensor([1, 0, 0, 1, 1])]
        assert gathered.tolist() == ["jump", "walk", "walk", "jump", "jump"]
        gathered[torch.tensor([True, False, False, False, True])] = NonTensorStack(
            "walk", "stand"
        )
        assert gathered.tolist() == ["walk", "walk", "walk", "jump", "stand"]
        assert stack.tolist() == ["walk", "jump", "stand"]
        masked = stack[torch.tensor([True, False, True])]
        masked[0] = "hop"
        assert masked.tolist() == ["hop", "stand"]
        assert stack.tolist() == ["walk", "jump", "stand"]
        listed = stack[[2, 2]]
        listed[1] = "hop"
        assert listed.tolist() == ["stand", "hop"]
        assert stack.tolist() == ["walk", "jump", "stand"]
        # basic indexing keeps view semantics
        view = stack[1:]
        view[0] = "hop"
        assert stack.tolist() == ["walk", "hop", "stand"]

    @staticmethod
    def _advanced_index_stack(kind):
        if kind == "str":
            return NonTensorStack("a", "b", "c", "d")
        if kind == "dict":
            return NonTensorStack.from_list([NonTensorData({"i": i}) for i in range(4)])
        if kind == "nested":
            return NonTensorStack.from_list(
                [[f"{i}{j}" for j in range(2)] for i in range(4)]
            )
        if kind == "locked":
            return NonTensorStack("a", "b", "c", "d").lock_()
        if kind == "named":
            stack = NonTensorStack("a", "b", "c", "d")
            stack.names = ["n"]
            return stack
        if kind == "metadata":
            return NonTensorStack(*[MetaData(f"m{i}") for i in range(4)])
        if kind == "mixed":
            return NonTensorStack("a", MetaData("b"), "c", MetaData("d"))
        if kind == "stack_dim_1":
            return NonTensorStack(
                *[NonTensorStack(*[f"{i}{j}" for j in range(4)]) for i in range(2)],
                stack_dim=1,
            )
        if kind == "shared":
            return NonTensorStack("a", "b", "c", "d").share_memory_()
        raise ValueError(kind)

    @staticmethod
    def _describe_index_result(result, source):
        if not isinstance(result, NonTensorStack):
            return type(result), result
        members = [
            (type(td), td.batch_size, td.is_locked, td._is_shared, td.names)
            for td in result.tensordicts
        ]
        source_members = {id(td) for td in source.tensordicts}
        return (
            type(result),
            result.tolist(),
            result.batch_size,
            result.names,
            result.is_locked,
            result._is_shared,
            result.stack_dim,
            members,
            # the members are copies, distinct from each other
            [id(td) in source_members for td in result.tensordicts],
            len({id(td) for td in result.tensordicts}),
        )

    @pytest.mark.parametrize(
        "kind",
        [
            "str",
            "dict",
            "nested",
            "locked",
            "named",
            "metadata",
            "mixed",
            "stack_dim_1",
            "shared",
        ],
    )
    @pytest.mark.parametrize(
        "index",
        [
            torch.tensor([2, 0, 0, -1]),
            (torch.tensor([1, 3]),),
            [3, 1, 1],
            np.array([0, 2]),
            torch.tensor([True, False, True, True]),
            torch.zeros(4, dtype=torch.bool),
            torch.tensor([], dtype=torch.long),
            torch.tensor([0, 4]),
            torch.tensor([True, False]),
            torch.tensor([[0, 1], [2, 3]]),
            torch.tensor([0.0, 1.0]),
        ],
        ids=[
            "tensor",
            "tuple",
            "list",
            "ndarray",
            "mask",
            "empty_mask",
            "empty_tensor",
            "out_of_range",
            "short_mask",
            "2d",
            "float",
        ],
    )
    def test_nontensorstack_advanced_index_fast_path(self, kind, index, monkeypatch):
        # the fast path of an advanced index gives what the general path gives
        def get(stack):
            try:
                result = stack[index]
            except Exception as err:
                return type(err), str(err)
            return self._describe_index_result(result, stack)

        fast_stack = self._advanced_index_stack(kind)
        fast = get(fast_stack)
        locked = fast_stack.is_locked
        monkeypatch.setattr(NonTensorStack, "_getitem_copies", lambda self, index: None)
        general_stack = self._advanced_index_stack(kind)
        assert get(general_stack) == fast
        assert general_stack.is_locked == locked

    @pytest.mark.parametrize("kind", ["str", "dict", "nested", "locked", "named"])
    def test_nontensorstack_advanced_index_fast_path_taken(self, kind):
        stack = self._advanced_index_stack(kind)
        for index in (torch.tensor([2, 0, 0]), [1, 2], torch.tensor([True] * 4)):
            result = stack._getitem_copies(index)
            assert result is not None
            assert type(result) is NonTensorStack
            assert result.tolist() == stack[index].tolist()
        # members of another type take the general path
        assert self._advanced_index_stack("metadata")._getitem_copies([0]) is None

    # The fast paths of flat stacks build the objects that the general paths
    # build, with the same shared objects and the same pickles.
    _FLAT_VALUES = {
        "str": ["a", "b", "c", "a"],
        "bytes": [b"a", b"b", b"c", b"a"],
        "int": [1, 2, 3, 1],
        "float": [1.0, 2.5, -0.5, 1.0],
        "bool": [True, False, True, True],
        "none": [None, None, None, None],
        "mixed": ["a", 1, None, b"x"],
        # values of other types take the general paths
        "object": [[1], {"a": 1}, (2,), "s"],
        "last_object": ["a", "b", "c", (1,)],
    }

    @classmethod
    def _flat_structure(cls, obj, seen=None):
        # the types and the instance attributes, recursively, with each
        # object that appears again marked by its first position
        if seen is None:
            seen = {}
        if type(obj) in (str, bytes, int, float, bool, type(None), torch.device):
            return obj
        if id(obj) in seen:
            return ("seen", seen[id(obj)])
        seen[id(obj)] = len(seen)
        if isinstance(obj, torch.Tensor):
            return (type(obj), obj.dtype, obj.tolist())
        if isinstance(obj, torch.Size):
            return (torch.Size, tuple(obj))
        if isinstance(obj, weakref.ref):
            return weakref.ref
        if isinstance(obj, SynchronizedBase):
            return (type(obj), obj.value)
        if isinstance(obj, BaseProxy):
            return (type(obj), obj._getvalue())
        if isinstance(obj, dict):
            items = obj.items()
        elif isinstance(obj, (list, tuple)):
            items = enumerate(obj)
        elif hasattr(obj, "__dict__"):
            items = vars(obj).items()
        else:
            return (type(obj), re.sub(" at 0x[0-9a-f]+", "", repr(obj)))
        return (type(obj), [(k, cls._flat_structure(v, seen)) for k, v in items])

    class _Pickler(pickle.Pickler):
        # tensors and shared values pickle differently each time: write their
        # values instead
        def persistent_id(self, obj):
            if isinstance(obj, torch.Tensor):
                return type(obj).__name__, str(obj.dtype), obj.tolist()
            if isinstance(obj, BaseProxy):
                return type(obj).__name__, obj._getvalue()
            return None

    @classmethod
    def _pickle_bytes(cls, obj):
        def dumps(obj):
            buffer = io.BytesIO()
            cls._Pickler(buffer).dump(obj)
            return buffer.getvalue()

        try:
            # the pickle, and the pickle after a round trip
            return dumps(obj), dumps(pickle.loads(pickle.dumps(obj)))
        except Exception as err:
            return type(err), str(err)

    def _check_general_path(self, fn, monkeypatch, round_trip=True):
        def call():
            try:
                return fn()
            except Exception as err:
                return type(err), str(err)

        fast = call()
        fast_structure = self._flat_structure(fast)
        fast_pickle = self._pickle_bytes(fast)
        tc = sys.modules["tensordict.tensorclass"]
        with monkeypatch.context() as m:
            for name in ("_flat_members", "_flat_copies", "_flat_values"):
                m.setattr(tc, name, lambda *args: [])
            m.setattr(tc, "_FLAT_SCALAR_TYPES", frozenset())
            general = call()
            assert self._flat_structure(general) == fast_structure
            assert self._pickle_bytes(general) == fast_pickle
        if round_trip and type(fast_pickle[0]) is bytes:
            # unpickling rebuilds the objects that were pickled
            assert fast_pickle[1] == fast_pickle[0]

    @pytest.mark.parametrize("values", list(_FLAT_VALUES))
    @pytest.mark.parametrize(
        "build",
        [
            "init",
            "init_data",
            "init_device",
            "init_kwargs",
            "from_list",
            "from_list_data",
            "from_list_nested",
            "_from_list",
            "_from_list_device",
            "list_to_stack",
            "setitem",
        ],
    )
    def test_flat_stack_build_fast_path(self, values, build, monkeypatch):
        values = self._FLAT_VALUES[values]

        def fn():
            if build == "init":
                return NonTensorStack(*values)
            if build == "init_data":
                return NonTensorStack(*[NonTensorData(v) for v in values])
            if build == "init_device":
                return NonTensorStack(*[NonTensorData(v, device="cpu") for v in values])
            if build == "init_kwargs":
                return NonTensorStack(*values, stack_dim=0, stack_dim_name="n")
            if build == "from_list":
                return NonTensorStack.from_list(values)
            if build == "from_list_data":
                return NonTensorStack.from_list([NonTensorData(v) for v in values])
            if build == "from_list_nested":
                return NonTensorStack.from_list([values, values[::-1]])
            if build == "_from_list":
                return NonTensorStack._from_list(values, device=None)
            if build == "_from_list_device":
                return NonTensorStack._from_list(values, device=torch.device("cpu"))
            with set_list_to_stack(True):
                if build == "list_to_stack":
                    return TensorDict({"s": values}, batch_size=[4])
                td = TensorDict(batch_size=[4])
                td["s"] = values
                return td

        self._check_general_path(fn, monkeypatch)

    @pytest.mark.parametrize("values", ["str", "mixed", "object", "last_object"])
    @pytest.mark.parametrize(
        "source",
        ["plain", "device", "locked", "shared", "memmap", "named", "nested"],
    )
    @pytest.mark.parametrize(
        "op",
        [
            "index",
            "index_list",
            "td_index",
            "slice",
            "cat",
            "td_cat",
            "repeat_interleave",
            "td_repeat_interleave",
            "tolist",
            "td_key",
        ],
    )
    def test_flat_stack_op_fast_path(self, values, source, op, monkeypatch, tmp_path):
        values = self._FLAT_VALUES[values]

        def fn():
            if source == "device":
                stack = NonTensorStack(
                    *[NonTensorData(v, device="cpu") for v in values]
                )
            elif source == "nested":
                stack = NonTensorStack.from_list([values, values[::-1]])
            else:
                stack = NonTensorStack(*values)
            td = TensorDict({"s": stack}, batch_size=stack.batch_size[:1])
            if source == "locked":
                td.lock_()
            elif source == "shared":
                td.share_memory_()
            elif source == "memmap":
                td.memmap_(tmp_path)
            elif source == "named":
                td.names = ["n"]
            stack = td.get("s")
            if op == "index":
                return stack[torch.tensor([1, 0, 0])]
            if op == "index_list":
                return stack[[1, 0]]
            if op == "td_index":
                return td[torch.tensor([1, 0, 0])]
            if op == "slice":
                return stack[1:]
            if op == "cat":
                return torch.cat([stack, stack])
            if op == "td_cat":
                return torch.cat([td, td])
            if op == "repeat_interleave":
                return stack.repeat_interleave(2, dim=0)
            if op == "td_repeat_interleave":
                return td.repeat_interleave(torch.tensor([1, 0, 2, 1][: td.shape[0]]))
            if op == "tolist":
                return stack.tolist()
            return type(td["s"]), list(td["s"])

        # (the memory-mapped and shared members do not pickle back to the same
        # bytes)
        self._check_general_path(
            fn, monkeypatch, round_trip=source not in ("memmap", "shared")
        )

    def test_flat_stack_fast_path_taken(self):
        tc = sys.modules["tensordict.tensorclass"]
        values = self._FLAT_VALUES["mixed"]
        stack = NonTensorStack(*values)
        assert len(tc._flat_members(values)) == 4
        assert tc._flat_members(stack.tensordicts) == stack.tensordicts
        assert len(tc._flat_copies(stack.tensordicts)) == 4
        assert tc._flat_values(stack) == values
        # they stop at a subclass, another value or another device, and the
        # general path takes the rest
        assert len(tc._flat_members(["a", MetaData("b"), "c"])) == 1
        assert len(tc._flat_members(["a", np.str_("b")])) == 1
        assert len(tc._flat_members(["a", NonTensorData("b", device="cpu")])) == 1
        assert len(tc._flat_copies(NonTensorStack("a", [1], "b").tensordicts)) == 1
        assert tc._flat_values(NonTensorStack(MetaData("a"), MetaData("b"))) == []
        stack = NonTensorStack("a", MetaData("b"), "c")
        assert stack.tolist() == ["a", "b", "c"]
        assert stack[[2, 0]].tolist() == ["c", "a"]

        class Stack(NonTensorStack):
            pass

        assert tc._flat_values(Stack("a", "b")) == []
        assert type(Stack("a", "b").tensordicts[0]) is NonTensorData

    def test_flat_stack_fast_path_shares_entries(self):
        # cat, slices and repeat_interleave share the entries of the source,
        # an advanced index copies them
        stack = NonTensorStack("a", "b", "c")
        cat = torch.cat([stack, stack])
        cat[0] = "x"
        assert stack.tolist() == ["x", "b", "c"]
        assert cat.tolist() == ["x", "b", "c", "x", "b", "c"]
        stack[1:][0] = "y"
        assert stack.tolist() == ["x", "y", "c"]
        repeated = stack.repeat_interleave(2)
        assert (
            repeated.tensordicts[0] is repeated.tensordicts[1] is stack.tensordicts[0]
        )
        copy = stack[torch.tensor([2, 2])]
        copy[0] = "z"
        assert copy.tolist() == ["z", "c"]
        assert stack.tolist() == ["x", "y", "c"]

    def test_tensorclass_nontensor_field_gather_then_assign(self):
        @tensorclass
        class Task:
            weight: torch.Tensor
            instruction: str

        library = torch.stack(
            [
                Task(torch.tensor([0.0]), "walk", batch_size=[]),
                Task(torch.tensor([1.0]), "jump", batch_size=[]),
                Task(torch.tensor([2.0]), "stand", batch_size=[]),
            ]
        )
        per_env = library[torch.tensor([1, 0, 0, 1, 1])]
        per_env[torch.tensor([True, False, False, False, True])] = library[
            torch.tensor([0, 2])
        ]
        assert per_env.weight.squeeze(-1).tolist() == [0.0, 0.0, 0.0, 1.0, 2.0]
        assert list(per_env.instruction) == ["walk", "walk", "walk", "jump", "stand"]
        assert list(library.instruction) == ["walk", "jump", "stand"]

    def test_mp_manager_once_threads(self, monkeypatch):
        # Two threads that share non-tensor data for the first time use one
        # manager. The first pauses while it starts the manager, until the
        # second reaches the lock, or starts a manager of its own.
        tc = sys.modules["tensordict.tensorclass"]
        monkeypatch.setattr(tc, "_MP_MANAGER", None)
        race = LockContention(monkeypatch, tc, "_MP_MANAGER_LOCK")
        started = []

        def start_manager():
            manager = object()
            started.append(manager)
            race.pause()
            return manager

        monkeypatch.setattr(tc, "Manager", start_manager)
        first, second = race.run(tc._mp_manager, tc._mp_manager)
        assert first is second is tc._MP_MANAGER
        assert len(started) == 1

    @pytest.mark.skipif(
        sys.platform != "linux", reason="forks a process that runs other threads"
    )
    def test_mp_manager_after_fork_with_lock_held_by_thread(self, monkeypatch):
        # After a fork while another thread holds the manager lock, the
        # child's first share of non-tensor data must not wait for that
        # thread, which does not exist in the child.
        tc = sys.modules["tensordict.tensorclass"]
        monkeypatch.setattr(tc, "_MP_MANAGER", None)
        held, release = threading.Event(), threading.Event()

        def hold():
            with tc._MP_MANAGER_LOCK:
                held.set()
                release.wait(30)

        thread = threading.Thread(target=hold)
        thread.start()
        try:
            assert held.wait(30)
            with warnings.catch_warnings():
                # Python 3.12+ warns that fork() in a process with threads may
                # deadlock in the child: the case this test checks
                warnings.simplefilter("ignore", DeprecationWarning)
                pid = os.fork()
            if pid == 0:
                code = 1
                try:
                    # the child is killed, instead of hanging, if it waits
                    signal.alarm(10)
                    manager = tc._mp_manager()
                    manager.shutdown()
                    code = 0
                finally:
                    os._exit(code)
        finally:
            release.set()
            thread.join(30)
        assert not thread.is_alive()
        _, status = os.waitpid(pid, 0)
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, status

    @pytest.mark.skipif(sys.platform != "linux", reason="forks a process")
    @pytest.mark.parametrize("method", ["fork", "spawn", "forkserver"])
    def test_mp_manager_ends_with_killed_program(self, method):
        # #4005: the manager process of a killed program waited forever, and
        # kept the memory of the program if it was forked. It holds the output
        # of the program open: run() returns once no process is left.
        program = f"""
import os, signal
import torch
from tensordict import TensorDict
from torch import multiprocessing as mp

mp.set_start_method({method!r})
td = TensorDict(a=torch.zeros(2), name="text").share_memory_()
print(mp.active_children()[0].pid, flush=True)
os.kill(os.getpid(), signal.SIGKILL)
"""
        try:
            result = subprocess.run(
                [sys.executable, "-c", program], stdout=subprocess.PIPE, timeout=60
            )
        except subprocess.TimeoutExpired as err:
            if err.stdout:
                os.kill(int(err.stdout), signal.SIGKILL)
            pytest.fail("the manager process outlives the killed program")
        assert result.returncode == -signal.SIGKILL
        assert result.stdout

    @staticmethod
    def _share_dict_and_wait(queue):
        td = TensorDict(a=torch.zeros(2)).set_non_tensor("info", {"k": 1})
        td.share_memory_()
        queue.put((mp.active_children()[0].pid, td))
        time.sleep(60)

    @pytest.mark.skipif(sys.platform == "win32", reason="Windows has no SIGKILL")
    def test_shared_dict_of_killed_worker(self):
        # #4005: a manager that holds a dict or a list doesn't end with its
        # parent, since the process that got it may still read it
        queue = mp.Queue()
        worker = mp.Process(target=self._share_dict_and_wait, args=(queue,))
        worker.start()
        manager_pid, td = queue.get(timeout=60)
        try:
            worker.kill()
            worker.join()
            time.sleep(1)
            assert td["info"] == {"k": 1}
        finally:
            os.kill(manager_pid, signal.SIGKILL)

    @pytest.mark.parametrize("cls", [NonTensorData, MetaData])
    @pytest.mark.parametrize("locked", [False, True])
    @pytest.mark.parametrize("value", ["a", torch.arange(2.0)], ids=["str", "tensor"])
    def test_from_tensordict_keeps_entry(self, cls, locked, value):
        # #4192: the entry was deleted from the tensordict of the caller
        td = TensorDict({"data": value}, batch_size=[2], names=["t"])
        if locked:
            td.lock_()
        for _ in range(2):
            result = cls.from_tensordict(td)
            assert type(result) is cls
            assert result.batch_size == td.batch_size
            assert result.names == ["t"]
            assert not result._tensordict.keys()
            for data in (result.data, td["data"]):
                if isinstance(value, str):
                    assert data == value
                else:
                    assert (data == value).all()

    @pytest.mark.parametrize("cls", [NonTensorData, MetaData])
    @pytest.mark.parametrize("nested", [False, True])
    def test_from_tensordict_lazy_stack(self, cls, nested):
        # #4192: the members lost their values, and the result held None
        stack = lazy_stack([TensorDict(data="a"), TensorDict(data="b")])
        expected = ["a", "b"]
        if nested:
            stack = lazy_stack([stack, stack.clone()])
            expected = [expected, expected]
        result = cls.from_tensordict(stack)
        assert result.data == expected
        assert result.data == cls.from_tensordict(stack.to_tensordict()).data
        assert result.batch_size == stack.batch_size
        assert stack["data"] == expected

        tensors = lazy_stack([TensorDict(data=torch.ones(1) * i) for i in range(2)])
        assert cls.from_tensordict(tensors).data.tolist() == [[0.0], [1.0]]
        assert tensors["data"].tolist() == [[0.0], [1.0]]

    @pytest.mark.parametrize(
        "values",
        [
            (torch.ones(1), torch.ones(2)),
            ("a", torch.ones(2)),
            (torch.ones(1), "b"),
        ],
        ids=["ragged", "str-tensor", "tensor-str"],
    )
    def test_from_tensordict_values_do_not_stack(self, values):
        # #4192: the members lost their values, and the result held None. The
        # result is the list of the values, also in a batch, where an error
        # would stop the read of the other entries.
        def check(data):
            assert isinstance(data, list)
            assert [str(value) for value in data] == [str(value) for value in values]

        stack = lazy_stack([TensorDict(data=value) for value in values])
        nested = lazy_stack([stack, stack.clone()])
        for _ in range(2):
            check(NonTensorData.from_tensordict(stack).data)
            for data in NonTensorData.from_tensordict(nested).data:
                check(data)

        @tensorclass
        class Sample:
            data: object

        text = NonTensorData("a", batch_size=[2])
        sample = lazy_stack([Sample(data=value) for value in values])
        with pytest.warns(UserWarning, match="loses data here"):
            batch = torch.utils.data.default_collate(
                [
                    TensorDict(n=text, obs=torch.zeros(2), batch_size=[2]),
                    TensorDict(n=sample, obs=torch.ones(2), batch_size=[2]),
                ]
            )
        for row in (batch[1], list(batch)[1]):
            assert (row["obs"] == 1).all()
            check(row["n"])
        for rows in (batch[1:], batch.split(1)[1]):
            assert (rows["obs"] == 1).all()
            check(rows["n"][0])

    @pytest.mark.parametrize("lazy", [False, True])
    def test_from_tensordict_subclass_fields(self, lazy):
        # #4192: the other fields of a subclass go to the result, and the
        # tensordict of the caller keeps them too
        class WithField(NonTensorData):
            x: torch.Tensor = None

        td = TensorDict(data="a", x=torch.ones(2), batch_size=[2])
        if lazy:
            td = lazy_stack([td, td.clone()])
        result = WithField.from_tensordict(td)
        assert result.data == "a"
        assert (result.x == td["x"]).all()
        if not lazy:
            assert result.x is td["x"]
        assert set(td.keys()) == {"data", "x"}

    @pytest.mark.parametrize(
        "stack,inplace", [(False, True), (True, True), (True, False)]
    )
    def test_masked_fill_subclass_fields(self, stack, inplace):
        # masked_fill_ skips the strings, but not the tensor fields next to
        # them. Not masked_fill() without a stack: clone() drops the field there
        class WithField(NonTensorData):
            x: torch.Tensor = None

        def make(batch_size):
            source = TensorDict(
                data="a", x=torch.ones(*batch_size, 2), batch_size=batch_size
            )
            return WithField.from_tensordict(source)

        entry = NonTensorStack(*[make([]) for _ in range(3)]) if stack else make([3])
        td = TensorDict(
            a=torch.ones(3), s=entry, t=NonTensorStack("a", "b", "c"), batch_size=[3]
        )
        mask = torch.tensor([True, False, True])
        result = td.masked_fill_(mask, 0) if inplace else td.masked_fill(mask, 0)
        assert (result is td) == inplace
        filled = [0.0, 1.0, 0.0]
        assert result["a"].tolist() == filled
        assert result.get("t").tolist() == ["a", "b", "c"]
        rows = result.get("s").unbind(0)
        assert [row.x.tolist() for row in rows] == [[value] * 2 for value in filled]
        assert [row.data for row in rows] == ["a"] * 3

    def test_from_tensordict_subclass_ragged_field(self):
        # #4192: a field of uneven shape doesn't stop the read of the value
        class WithField(NonTensorData):
            x: torch.Tensor = None

        stack = lazy_stack([TensorDict(data="a", x=torch.ones(i)) for i in (1, 2)])
        result = WithField.from_tensordict(stack)
        assert result.data == "a"
        for td in (result._tensordict, stack):
            assert [len(x) for x in td.get("x", as_list=True)] == [1, 2]
        assert set(stack.keys()) == {"data", "x"}

    def test_from_tensordict_exclusive_key(self):
        # #4192: a key that only some members have isn't in the stack, and
        # stopped the read of the rows of the result
        stack = lazy_stack([TensorDict(data="a", other=1), TensorDict(data="b")])
        result = NonTensorData.from_tensordict(stack)
        assert result.tolist() == [["a", "b"], ["a", "b"]]
        assert "other" in stack.tensordicts[0].keys()

    def test_from_tensordict_vmap_lazy_stack(self):
        # #4192: the result has its own tensordict, which must hide the stack
        # dim as the one of the caller does
        class WithField(NonTensorData):
            x: torch.Tensor = None

        def func(td):
            result = WithField.from_tensordict(td)
            assert result.batch_size == td.batch_size
            assert result.data == ["a", "b"]
            return result.x + 1

        stack = lazy_stack([TensorDict(data=s, x=torch.ones(3)) for s in "ab"])
        assert (torch.vmap(func)(stack) == 2).all()

    @pytest.mark.parametrize("batch_size", [[0], [2, 0]])
    @pytest.mark.parametrize("rows_first", [False, True])
    def test_maybe_dense_stack_without_rows(self, batch_size, rows_first):
        # a NonTensorStack without rows has no first row to read, and no data
        rows = NonTensorStack()
        if len(batch_size) == 2:
            rows = NonTensorStack(rows, NonTensorStack())
        assert list(rows.batch_size) == batch_size
        items = [
            TensorDict(s=TensorDict(batch_size=batch_size), batch_size=batch_size),
            TensorDict(s=rows, batch_size=batch_size),
        ]
        if rows_first:
            items.reverse()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            stack = LazyStackedTensorDict.maybe_dense_stack(items)
        assert list(stack.batch_size) == [2, *batch_size]
        assert "s" in stack.keys()

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize(
        "read",
        [
            lambda batch: batch[1],
            lambda batch: batch.unbind(0)[1],
            lambda batch: list(batch)[1],
        ],
        ids=["index", "unbind", "iter"],
    )
    def test_read_mixed_batch_keeps_samples(self, nested, read):
        # #4192: reading the row of a tensorclass whose only field is "data"
        # took the value out of the sample
        @tensorclass
        class Text:
            data: str

        samples = [NonTensorData("a"), Text(data="b")]
        if nested:
            samples = [TensorDict(n=sample) for sample in samples]
        collate = (
            torch.utils.data.default_collate if nested else TensorDict.maybe_dense_stack
        )
        for _ in range(2):
            # the row is a str, not a Text
            with pytest.warns(UserWarning, match="loses data here"):
                batch = collate(samples)
            for _ in range(2):
                row = read(batch)
                assert (row["n"] if nested else row.data) == "b"
        sample = samples[1].get("n") if nested else samples[1]
        assert sample.data == "b"


class _SourceData(NonTensorData):
    source: Any = "unknown"
    scores: torch.Tensor = None


class _SourceMeta(MetaData):
    source: Any = "unknown"
    scores: torch.Tensor = None


@pytest.mark.parametrize("cls", [_SourceData, _SourceMeta])
class TestSubclassFields:
    # #4211: an entry of a subclass keeps the fields that the subclass adds
    # wherever it keeps its value

    def test_cat_calls_own_empty(self, cls):
        # torch.cat of equal values calls the empty() of a class, as before
        class OwnEmpty(cls):
            def empty(self, *args, **kwargs):
                out = super().empty(*args, **kwargs)
                out.source = self.source
                return out

        tds = [
            TensorDict(
                label=OwnEmpty("cat", source="A", batch_size=[n]), batch_size=[n]
            )
            for n in (2, 3)
        ]
        assert torch.cat(tds).get("label").source == "A"
        assert torch.cat([td.get("label") for td in tds]).source == "A"

    def test_clone_field_holds_own_tensordict(self, cls):
        # a copy of a field that holds the tensordict of the entry ends
        td = TensorDict(x=torch.zeros(2), batch_size=[2])
        td["label"] = cls("cat", source=td, batch_size=[2])
        for copied in (td.clone(), deepcopy(td)):
            assert copied.get("label").data == "cat"
            assert type(copied.get("label").source) is TensorDict

    @staticmethod
    def make(cls, source="A", data="cat"):
        entry = cls(data, source=source, scores=torch.ones(3), batch_size=[2])
        return TensorDict(x=torch.zeros(2, 3), label=entry, batch_size=[2])

    @pytest.mark.parametrize("source", ["A", None, ["A", {"b": 1}]], ids=str)
    @pytest.mark.parametrize(
        "op",
        [
            lambda td: td.clone(),
            lambda td: deepcopy(td),
            lambda td: td.to("cpu"),
            lambda td: td.to(torch.float64),
            lambda td: td.detach(),
            lambda td: td.apply(lambda x: x + 1),
            lambda td: td.apply(lambda x: x.sum(), batch_size=[]),
            lambda td: td + 1,
            lambda td: td.consolidate(),
            lambda td: td.empty(recurse=True),
            lambda td: lazy_stack([td, td.clone()])[1],
            lambda td: TensorDict(batch_size=[2, 3]).set("label", td.get("label")),
        ],
        ids=[
            "clone",
            "deepcopy",
            "to_device",
            "to_dtype",
            "detach",
            "apply",
            "apply_batch_size",
            "add",
            "consolidate",
            "empty",
            "lazy_stack",
            "store",
        ],
    )
    def test_kept(self, cls, op, source):
        result = op(self.make(cls, source)).get("label")
        assert type(result) is cls
        assert result.data == "cat"
        assert result.source == source
        assert (result.scores == torch.ones(3)).all()

    def test_store_shares_and_clone_copies(self, cls):
        source, weight = ["A"], torch.ones(3, requires_grad=True)
        entry = cls("cat", source=source, scores=weight * 2)
        td = TensorDict(label=entry, batch_size=[2])
        assert td.get("label").source is source
        clone = td.clone().get("label")
        assert clone.source == source and clone.source is not source
        # not a leaf of the graph: deepcopy() refuses it
        clone.scores.sum().backward()
        assert (weight.grad == 2).all()
        assert entry.batch_size == ()

    @pytest.mark.parametrize("old_file", [False, True])
    def test_load_memmap(self, cls, tmp_path, old_file):
        self.make(cls).select("label").memmap(tmp_path)
        if old_file:
            # a file from before the class had the field
            meta = tmp_path / "label" / "meta.json"
            saved = json.loads(meta.read_text())
            del saved["source"]
            meta.write_text(json.dumps(saved))
        loaded = TensorDict.load_memmap(tmp_path, allow_pickle=True).get("label")
        assert type(loaded) is cls
        assert loaded.source == ("unknown" if old_file else "A")
        assert (loaded.scores == torch.ones(3)).all()

    def test_join(self, cls):
        # as before, samples with the same value join into one entry, and the
        # fields get their defaults: they can differ between the samples
        tds = [self.make(cls, "A"), self.make(cls, "B")]
        join = torch.cat if cls is _SourceData else torch.stack
        label = join(tds).get("label")
        assert type(label) is cls
        assert (label.data, label.source) == ("cat", "unknown")
        # a NonTensorStack and the rows of a lazy stack keep them
        stack = NonTensorStack(*(td.get("label") for td in tds))
        assert [entry.source for entry in stack.tensordicts] == ["A", "B"]
        rows = lazy_stack(tds).unbind(0)
        assert [row.get("label").source for row in rows] == ["A", "B"]

    def test_cat_and_where_out(self, cls):
        if cls is _SourceMeta:
            pytest.skip("MetaData takes the tensorclass path")
        entry = self.make(cls).get("label")
        out = cls("old", source="old", batch_size=[4])
        torch.cat([entry, entry], out=out)
        assert (out.data, out.source) == ("cat", "old")
        out = cls("old", source="old", batch_size=[2])
        other = cls("dog", source="B", batch_size=[2])
        entry.where(torch.zeros(2, dtype=torch.bool), other, out=out)
        assert (out.data, out.source) == ("dog", "old")

    def test_post_init_computes_field(self, cls):
        class Sized(cls):
            n: int = 0

            def __post_init__(self):
                super().__post_init__()
                self.n = self.batch_size.numel()

        td = TensorDict(x=torch.zeros(2), label=Sized("cat", source="A", batch_size=2))
        td.batch_size = [2]
        for op, n in (
            (lambda td: td.clone(), 2),
            (lambda td: td.apply(lambda x: x.sum(), batch_size=[]), 1),
            (lambda td: torch.cat([td, td]), 4),
        ):
            assert op(td).get("label").n == n

    def test_skip_post_init_on_rebuild(self, cls):
        # as before: the constructor would run __post_init__ on its own result
        @tensorclass(skip_post_init_on_rebuild=True)
        class Parsed(cls):
            def __post_init__(self):
                super().__post_init__()
                if self.source != "unknown":
                    self.source = [self.source]

        td = TensorDict(label=Parsed("cat", source="A"), x=1)
        assert td.copy().get("label").source == ["A"]
        assert td.clone().get("label").source == "unknown"

    def test_field_that_init_does_not_take(self, cls):
        # init=False: the constructor does not list the field
        with pytest.warns(UserWarning, match="ignore the field option init=False"):

            class NoInit(cls):
                size: int = dataclasses.field(default=0, init=False)

        class OwnInit(cls):
            def __init__(self, data, *, batch_size=None, device=None, names=None):
                super().__init__(
                    data=data, batch_size=batch_size, device=device, names=names
                )

        for entry in (NoInit("cat", source="A"), OwnInit("cat")):
            td = TensorDict(label=entry, x=1)
            for result in (td.clone(), td + 1, td.to("cpu")):
                result = result.get("label")
                assert type(result) is type(entry)
                assert (result.data, result.source) == ("cat", entry.source)

    def test_post_init_runs_once(self, cls):
        calls = []

        class Counted(cls):
            def __post_init__(self):
                super().__post_init__()
                calls.append(self.data)

        td = TensorDict(label=Counted("cat", source="A", batch_size=[2]), batch_size=2)
        for op in (TensorDict.clone, lambda td: td + 1, lambda td: td.to("cpu")):
            calls.clear()
            assert op(td).get("label").source == "A"
            assert calls == ["cat"]

    @pytest.mark.parametrize("method", ["update_", "copy_"])
    def test_update_writes_the_value_only(self, cls, method):
        # as before: to replace the fields too, store the entry
        td, other = self.make(cls), self.make(cls, "B", "dog")
        getattr(td, method)(other)
        assert (td.get("label").data, td.get("label").source) == ("dog", "A")
        td["label"] = other.get("label")
        assert (td.get("label").data, td.get("label").source) == ("dog", "B")

    @pytest.mark.parametrize("kind", ["lock", "generator", "graph", "object"])
    def test_clone_field_without_deepcopy(self, cls, kind):
        # the clone shares a field that can't be copied
        class NoCopy:
            def __deepcopy__(self, memo):
                raise ValueError("no copy")

        source = {
            "lock": threading.Lock,
            "generator": lambda: (i for i in range(3)),
            "graph": lambda: [torch.ones(2, requires_grad=True) * 2],
            "object": NoCopy,
        }[kind]()
        td = self.make(cls, source)
        for copy in (td.clone(), deepcopy(td)):
            assert copy.get("label").source is source


class _ClampedMetaData(MetaData[int]):
    # A user subclass of MetaData[T] that overrides set()
    def set(self, key, value, *args, **kwargs):
        if key == "data" and isinstance(value, int):
            value = min(value, 5)
        return super().set(key, value, *args, **kwargs)


class TestMetaData:
    def test_typed_metadata_cache_miss(self, monkeypatch):
        race = LockContention(
            monkeypatch, sys.modules["tensordict.base"], "_REGISTRATION_LOCK"
        )

        class Payload:
            pass

        misses = []

        class Cache(dict):
            # Pause the first lookup where it reads the cache a second time,
            # inside the lock, or where a lookup without a lock reads it.
            def __contains__(self, key):
                found = super().__contains__(key)
                if not found:
                    race.pause()
                return found

            def get(self, key, default=None):
                value = super().get(key, default)
                if value is None:
                    misses.append(key)
                    if len(misses) == 2:
                        race.pause()
                return value

        monkeypatch.setattr(MetaData, "_typed_class_cache", Cache())
        first, second = race.run(lambda: MetaData[Payload], lambda: MetaData[Payload])
        assert first is second is MetaData[Payload]

    @pytest.mark.skipif(
        sys.platform != "linux", reason="forks a process that runs other threads"
    )
    def test_typed_metadata_after_fork(self):
        # After a fork while another thread holds the registration lock, the
        # child's next MetaData[T], cached or new, must not wait for that
        # thread, which does not exist in the child.
        base = sys.modules["tensordict.base"]

        class Payload:
            pass

        MetaData[int](0)  # caches MetaData[int] before the fork
        held, release = threading.Event(), threading.Event()

        def hold():
            with base._REGISTRATION_LOCK:
                held.set()
                release.wait(30)

        thread = threading.Thread(target=hold)
        thread.start()
        try:
            assert held.wait(30)
            with warnings.catch_warnings():
                # Python 3.12+ warns that fork() in a process with threads may
                # deadlock in the child: the case this test checks
                warnings.simplefilter("ignore", DeprecationWarning)
                pid = os.fork()
            if pid == 0:
                code = 1
                try:
                    # the child is killed, instead of hanging, if it waits
                    signal.alarm(10)
                    MetaData[int](0)
                    MetaData[Payload](Payload())
                    code = 0
                finally:
                    os._exit(code)
        finally:
            release.set()
            thread.join()
        _, status = os.waitpid(pid, 0)
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, status

    def test_concurrent_typed_metadata(self):
        class Payload:
            pass

        start = threading.Barrier(8, timeout=10)

        def create(_):
            start.wait()
            return MetaData[Payload](Payload())

        with ThreadPoolExecutor(max_workers=8) as pool:
            instances = list(pool.map(create, range(8)))
        assert all(type(obj) is MetaData[Payload] for obj in instances)

    def test_typed_metadata(self):
        d = MetaData[int](0, batch_size=(3,))
        assert d.data == 0
        assert isinstance(d, MetaData[int])
        with pytest.raises(TypeError, match="Expected data of type int, got str"):
            MetaData[int]("a string")
        cls = MetaData[int]
        assert issubclass(cls, MetaData)
        d = cls(0, batch_size=(3,))
        assert isinstance(d, MetaData)
        # Test caching
        assert isinstance(d, MetaData[int])

    @pytest.mark.parametrize(
        "write",
        [
            lambda td: td.set_("s", "bad"),
            lambda td: td.set("s", "bad", inplace=True),
            lambda td: td.update_({"s": "bad"}),
            lambda td: td.update_({"s": NonTensorData("bad")}),
            lambda td: td.get("s").update_(NonTensorData("bad")),
            lambda td: td.get("s").copy_(NonTensorData("bad")),
            lambda td: td.get("s").update(NonTensorData("bad")),
            lambda td: setattr(td.get("s"), "data", "bad"),
            lambda td: td.get("s").set("data", "bad"),
        ],
        ids=[
            "set_",
            "set-inplace",
            "update_",
            "update_-nontensor",
            "entry-update_",
            "entry-copy_",
            "entry-update",
            "entry-data",
            "entry-set",
        ],
    )
    @pytest.mark.parametrize("locked", [False, True])
    def test_typed_metadata_write_wrong_type(self, write, locked):
        # #3968: a write raises the TypeError of the constructor and keeps the
        # old value, instead of storing a value that clone() then rejects
        td = TensorDict(s=MetaData[bytes](b"old", batch_size=[4]), batch_size=[4])
        if locked:
            td.lock_()
        entry = td.get("s")
        with pytest.raises((TypeError, RuntimeError)) as err:
            write(td)
        if locked and isinstance(err.value, RuntimeError):
            # a locked entry refuses entry.data = ... before any type check
            assert "locked" in str(err.value)
        else:
            assert not isinstance(err.value, RuntimeError)
            assert str(err.value) == "Expected data of type bytes, got str"
        assert td.get("s") is entry
        assert type(entry) is MetaData[bytes]
        assert entry.data == b"old"
        assert td.clone()["s"] == b"old"

    def test_typed_metadata_write_right_type(self):
        # #3968: a value of the right type is still written
        td = TensorDict(s=MetaData[bytes](b"old"))
        td.set_("s", b"new")
        assert td["s"] == b"new"
        td.update_({"s": b"new2"})
        assert td["s"] == b"new2"
        td.get("s").data = b"new3"
        assert type(td.get("s")) is MetaData[bytes]
        assert td.clone()["s"] == b"new3"

    @pytest.mark.parametrize("write", ["set_", "entry_update_"])
    def test_typed_metadata_write_right_type_locked(self, write):
        # #3968: a right-typed write into a locked, consolidated tensordict
        td = TensorDict(
            s=MetaData[bytes](b"old", batch_size=[2]),
            a=torch.zeros(2),
            batch_size=[2],
        ).consolidate()
        td.lock_()
        if write == "set_":
            td.set_("s", b"new")
        else:
            td.get("s").update_(NonTensorData(b"new", batch_size=[2]))
        assert type(td.get("s")) is MetaData[bytes]
        assert td.is_locked
        assert td["s"] == b"new"
        assert td.clone()["s"] == b"new"
        assert td[0]["s"] == b"new"
        assert td.consolidate()["s"] == b"new"
        # The write marks the consolidated record stale, so pickle sees it
        assert pickle.loads(pickle.dumps(td))["s"] == b"new"

    @pytest.mark.parametrize("write", ["set_", "update_"])
    def test_typed_metadata_write_tensorclass(self, write):
        # #3968: the routes of the issue, through a tensorclass field
        @tensorclass
        class Sample:
            x: torch.Tensor
            s: Any = None

        obj = Sample(
            x=torch.zeros(4), s=MetaData[bytes](b"abcd", batch_size=[4]), batch_size=[4]
        )
        with pytest.raises(TypeError, match="Expected data of type bytes, got str"):
            if write == "set_":
                obj.set_("s", "wxyz")
            else:
                obj.update_({"s": "wxyz"})
        assert obj.s == b"abcd"
        assert obj.clone().s == b"abcd"
        assert torch.stack([obj, obj]).s == b"abcd"

    def test_typed_metadata_write_memmap(self, tmpdir):
        # #3968: a rejected write leaves the value on disk as it was
        td = TensorDict(s=MetaData[bytes](b"old", batch_size=[4]), batch_size=[4])
        td.memmap_(tmpdir)
        with pytest.raises(TypeError, match="Expected data of type bytes, got str"):
            td.set_("s", "bad")
        assert TensorDict.load_memmap(tmpdir, allow_pickle=True)["s"] == b"old"
        td.set_("s", b"new")
        assert TensorDict.load_memmap(tmpdir, allow_pickle=True)["s"] == b"new"

    @pytest.mark.parametrize("right_type", [True, False])
    def test_typed_metadata_write_memmap_stack(self, right_type, tmpdir):
        # #3968: an index write into a memory-mapped stack of MetaData[T]
        # writes a value of the type, and rejects another one
        td = TensorDict(
            s=torch.stack([MetaData[bytes](b"a"), MetaData[bytes](b"b")]),
            batch_size=[2],
        ).memmap_(tmpdir)
        stack = td.get("s")
        if right_type:
            stack[0] = b"x"
            expected = [b"x", b"b"]
        else:
            with pytest.raises(TypeError, match="Expected data of type bytes, got str"):
                stack[0] = "bad"
            expected = [b"a", b"b"]
        assert type(stack[0]) is MetaData[bytes]
        assert stack[0].data == expected[0]
        assert td["s"] == expected
        assert td.clone()["s"] == expected
        assert TensorDict.load_memmap(tmpdir, allow_pickle=True)["s"] == expected

    @staticmethod
    def _nested_source(source, value):
        # A NonTensorData whose data is itself a non-tensor wrapper
        if source == "from_dict":
            return NonTensorData.from_dict({"data": MetaData(value)})
        return NonTensorData.from_tensordict(
            TensorDict(), non_tensordict={"data": NonTensorData(value)}
        )

    @pytest.mark.parametrize("source", ["from_dict", "from_tensordict"])
    @pytest.mark.parametrize("mode", ["plain", "locked", "memmap"])
    @pytest.mark.parametrize(
        "write",
        [
            lambda td, x: td.set_("s", x),
            lambda td, x: td.update_({"s": x}),
            lambda td, x: td.get("s").update_(x),
            lambda td, x: td.get("s").copy_(x),
        ],
        ids=["set_", "update_", "entry-update_", "entry-copy_"],
    )
    def test_typed_metadata_write_nested_source(self, source, mode, write, tmpdir):
        # #3968: a source whose data is a non-tensor wrapper of a value of the
        # type is written as before
        td = TensorDict(s=MetaData[bytes](b"old"))
        if mode == "locked":
            td.lock_()
        elif mode == "memmap":
            td.memmap_(tmpdir)
        entry = td.get("s")
        write(td, self._nested_source(source, b"y"))
        # The value reads back as b"y". Whether the entry keeps the wrapper,
        # as a locked or memory-mapped entry does, is not pinned here
        stored = entry._non_tensordict["data"]
        while isinstance(stored, NonTensorDataBase):
            stored = stored.data
        assert stored == b"y"
        assert td.get("s") is entry
        assert type(entry) is MetaData[bytes]
        assert td.clone()["s"] == b"y"

    @pytest.mark.parametrize("source", ["from_dict", "from_tensordict"])
    @pytest.mark.parametrize("mode", ["plain", "locked", "memmap"])
    def test_typed_metadata_write_nested_source_wrong_type(self, source, mode, tmpdir):
        # #3968: a value of another type inside a wrapper is rejected
        td = TensorDict(s=MetaData[bytes](b"old"))
        if mode == "locked":
            td.lock_()
        elif mode == "memmap":
            td.memmap_(tmpdir)
        with pytest.raises(TypeError, match="Expected data of type bytes, got str"):
            td.set_("s", self._nested_source(source, "bad"))
        assert td.get("s")._non_tensordict["data"] == b"old"
        assert td.clone()["s"] == b"old"

    @pytest.mark.parametrize("shared", ["share_memory", "memmap"])
    def test_typed_metadata_write_shared_converts(self, shared, tmpdir):
        # #3968: a shared slot converts the value to its own type, as before:
        # MetaData[float] given 2 holds 2.0
        td = TensorDict(s=MetaData[float](1.0))
        if shared == "share_memory":
            td.share_memory_()
        else:
            td.memmap_(tmpdir, share_non_tensor=True)
        td.get("s").copy_(NonTensorData(2))
        assert td["s"] == 2.0
        assert type(td["s"]) is float
        assert td.clone()["s"] == 2.0
        if shared == "memmap":
            assert TensorDict.load_memmap(tmpdir)["s"] == 2.0

    @pytest.mark.parametrize("write", ["set_", "update_"])
    def test_typed_metadata_write_lazy_stack(self, write):
        # #3968: no member of the stack takes the value
        tds = [TensorDict(s=MetaData[bytes](b"old")) for _ in range(2)]
        stack = lazy_stack(tds)
        with pytest.raises(TypeError, match="Expected data of type bytes, got str"):
            if write == "set_":
                stack.set_("s", "bad")
            else:
                stack.update_({"s": "bad"})
        assert [td["s"] for td in tds] == [b"old", b"old"]
        assert stack["s"] == b"old"

    @pytest.mark.parametrize("legacy", [False, True])
    def test_typed_metadata_load_state_dict(self, legacy):
        # #3968: loading a state dict checks the value as the constructor does
        entry = MetaData[bytes](b"old")
        if legacy:
            bad = {"_tensordict": {}, "_non_tensordict": {"data": "bad"}}
            good = {"_tensordict": {}, "_non_tensordict": {"data": b"new"}}
        else:
            bad = MetaData("bad").state_dict()
            good = MetaData(b"new").state_dict()
        with pytest.raises(TypeError, match="Expected data of type bytes, got str"):
            entry.load_state_dict(bad)
        assert entry.data == b"old"
        entry.load_state_dict(good)
        assert entry.data == b"new"

    def test_typed_metadata_load_state_dict_shared(self):
        # #3968: a shared entry is not checked, and raises as before
        td = TensorDict(s=MetaData[float](1.0, batch_size=[2]), batch_size=[2])
        td.share_memory_()
        sd = TensorDict(s=MetaData("bad", batch_size=[2]), batch_size=[2]).state_dict()
        with pytest.raises(RuntimeError, match="Failed to update 's'") as err:
            td.load_state_dict(sd)
        assert not isinstance(err.value, TypeError)

    @pytest.mark.parametrize("holder", ["tensorclass", "stack", "lazy_stack"])
    @pytest.mark.parametrize("keys_to_update", [None, ["s"]])
    def test_typed_metadata_update_inplace_none(self, holder, keys_to_update):
        # #3968: update(inplace=True) still clears a field set to None
        @tensorclass
        class Sample:
            x: torch.Tensor
            s: Any = None

        def make():
            return Sample(
                x=torch.zeros(2),
                s=MetaData[bytes](b"old", batch_size=[2]),
                batch_size=[2],
            )

        obj = make()
        if holder == "stack":
            obj = torch.stack([obj, make()])
        elif holder == "lazy_stack":
            obj = lazy_stack([obj, make()])
        obj.update({"s": None}, inplace=True, keys_to_update=keys_to_update)
        assert obj.s is None
        assert obj.clone().s is None
        assert obj[0].s is None

    @pytest.mark.parametrize(
        "write",
        [
            lambda td: td.get("s").update_(NonTensorData(9, batch_size=[2])),
            lambda td: td.get("s").copy_(NonTensorData(9, batch_size=[2])),
            lambda td: td.get("s").update(
                NonTensorData(9, batch_size=[2]), inplace=True
            ),
            lambda td: td.set_("s", NonTensorData(9, batch_size=[2])),
            lambda td: td.update_(
                TensorDict(s=NonTensorData(9, batch_size=[2]), batch_size=[2])
            ),
        ],
        ids=["entry-update_", "entry-copy_", "entry-update", "set_", "update_"],
    )
    def test_typed_metadata_subclass_set(self, write):
        # #3968: an in-place write into a subclass of MetaData[T] still goes
        # through the subclass's set()
        td = TensorDict(s=_ClampedMetaData(1, batch_size=[2]), batch_size=[2])
        write(td)
        assert td["s"] == 5

    def test_expand(self):
        d = MetaData(0, batch_size=(3,))
        d_expand = d.expand((2, 3))
        assert d_expand.shape == (2, 3)
        assert d_expand.data == 0
        assert d_expand.tolist() == [[0 for _ in range(3)] for _ in range(2)]
        assert isinstance(d_expand, MetaData)
        d = MetaData(0, batch_size=(1,))
        d_expand = d.expand((2, 3))
        assert d_expand.shape == (2, 3)
        assert d_expand.data == 0
        assert d_expand.tolist() == [[0 for _ in range(3)] for _ in range(2)]
        assert isinstance(d_expand, MetaData)

    def test_expand_nested(self):
        d = TensorDict(foo=MetaData(0, batch_size=(3,)), batch_size=(3,))
        d_expand = d.expand((2, 3)).get("foo")
        assert d_expand.shape == (2, 3)
        assert d_expand.data == 0
        assert d_expand.tolist() == [[0 for _ in range(3)] for _ in range(2)]
        assert isinstance(d_expand, MetaData)
        d = TensorDict(foo=MetaData(0, batch_size=(1,)), batch_size=(1,))
        d_expand = d.expand((2, 3)).get("foo")
        assert d_expand.shape == (2, 3)
        assert d_expand.data == 0
        assert d_expand.tolist() == [[0 for _ in range(3)] for _ in range(2)]
        assert isinstance(d_expand, MetaData)

    def test_metadata(self):
        foo = MetaData(3)
        assert is_non_tensor(foo)
        assert _pass_through(foo)

    def test_squeeze_unsqueeze(self):
        td = TensorDict(foo=MetaData(3))
        tdu = td.unsqueeze(0)
        assert isinstance(tdu.get("foo"), MetaData)
        assert tdu["foo"] == 3
        assert isinstance(tdu.squeeze()["foo"], int)
        assert isinstance(tdu.squeeze().get("foo"), MetaData)
        assert isinstance(tdu.squeeze(0)["foo"], int)
        assert isinstance(tdu.squeeze(0).get("foo"), MetaData)

    def test_stack(self):
        data = "a string"
        td0 = TensorDict(foo=MetaData(data))
        td1 = TensorDict(foo=MetaData(data))
        assert isinstance(td0.get("foo"), MetaData)
        assert isinstance(td1.get("foo"), MetaData)
        tds = torch.stack([td0, td1])
        foo = tds.get("foo")
        assert isinstance(foo, MetaData)
        assert foo.batch_size == (2,)
        another_data = "another string"
        td1 = TensorDict(foo=MetaData(another_data))
        tds = torch.stack([td0, td1])
        foo = tds.get("foo")
        assert isinstance(foo, NonTensorStack)
        assert foo.batch_size == (2,)

    @pytest.mark.parametrize(
        "index",
        [0, slice(0, 2), torch.tensor([True, False, True, False])],
        ids=["int", "slice", "mask"],
    )
    def test_setitem_number_leaves_metadata(self, index):
        # A number written at an index goes into the tensors, and a MetaData,
        # which has no value per element, stays as it is (#2794)
        td = TensorDict(a=torch.zeros(4), batch_size=[4])
        td["meta"] = MetaData("cfg")
        expected = torch.zeros(4)
        expected[index] = 1
        with warnings.catch_warnings():
            # the warning of the cast into the non-tensor entries
            warnings.simplefilter("ignore", FutureWarning)
            td[index] = 1
        assert (td["a"] == expected).all()
        assert isinstance(td.get("meta"), MetaData)
        assert td["meta"] == "cfg"

    def test_auto_batch_size_scalar_metadata(self):
        # Regression test for #1696: a scalar MetaData entry must not
        # constrain auto_batch_size_ to an empty batch size.
        td = TensorDict(data=torch.zeros(16, 10), meta=MetaData(slice(-1)))
        td.auto_batch_size_(2)
        assert td.batch_size == torch.Size([16, 10])
        td = TensorDict(data=torch.zeros(16, 10), meta=MetaData(slice(-1)))
        td.auto_batch_size_()
        assert td.batch_size == torch.Size([16, 10])
        # scalar NonTensorData behaves the same way
        td = TensorDict(data=torch.zeros(16, 10), meta=NonTensorData("hi"))
        td.auto_batch_size_(2)
        assert td.batch_size == torch.Size([16, 10])


class TestUnbatchedTensor:
    @staticmethod
    def _result_or_exception(fun, arg):
        try:
            return False, fun(arg)
        except Exception as err:
            return True, (type(err), str(err))

    @classmethod
    def _assert_same_conversion(cls, fun, tensor):
        expected_is_exc, expected = cls._result_or_exception(fun, tensor)
        actual_is_exc, actual = cls._result_or_exception(fun, UnbatchedTensor(tensor))

        assert actual_is_exc is expected_is_exc
        if expected_is_exc:
            assert actual[0] is expected[0]
            assert actual[1] == expected[1]
        else:
            assert actual == expected
            assert not isinstance(actual, UnbatchedTensor)

    def test_auto_batch_size(self):
        td = TensorDict(a=UnbatchedTensor(0), b=torch.randn(2, 3)).auto_batch_size_(
            batch_dims=2
        )
        assert td.shape == (2, 3)
        assert td["a"] == 0

    def test_unbatched(self):
        assert UnbatchedTensor._pass_through
        td = TensorDict(
            a=UnbatchedTensor(torch.randn(10)),
            b=torch.randn(3),
            batch_size=(3,),
        )
        assert _pass_through(td.get("a"))
        assert isinstance(td["a"], torch.Tensor)
        assert isinstance(td.get("a"), UnbatchedTensor)

    def test_unbatched_shape_ops(self):
        td = TensorDict(
            a=UnbatchedTensor(torch.randn(10)),
            b=torch.randn(3),
            batch_size=(3,),
        )

        def assert_unbatched_metadata(result):
            assert result["a"].data_ptr() == td["a"].data_ptr()
            assert result["a"].batch_size == result.batch_size
            _check_recursive_properties(result)

        # get item
        assert_unbatched_metadata(td[0])
        assert_unbatched_metadata(td[:])

        unbind = td.unbind(0)[0]
        assert unbind.batch_size == ()
        assert_unbatched_metadata(unbind)

        split = td.split(1)[0]
        assert split.batch_size == (1,)
        assert_unbatched_metadata(split)
        assert_unbatched_metadata(td.split((2, 1))[0])

        reshape = td.reshape((1, 3))
        assert reshape.batch_size == (1, 3)
        assert_unbatched_metadata(reshape)
        transpose = reshape.transpose(0, 1)
        assert transpose.batch_size == (3, 1)
        assert_unbatched_metadata(transpose)
        permute = reshape.permute(1, 0)
        assert permute.batch_size == (3, 1)
        assert_unbatched_metadata(permute)
        squeeze = reshape.squeeze()
        assert squeeze.batch_size == (3,)
        assert_unbatched_metadata(squeeze)

        view = td.view((1, 3))
        assert view.batch_size == (1, 3)
        assert_unbatched_metadata(view)
        unsqueeze = td.unsqueeze(0)
        assert unsqueeze.batch_size == (1, 3)
        assert_unbatched_metadata(unsqueeze)
        gather = td.gather(0, torch.tensor((0,)))
        assert gather.batch_size == (1,)
        assert_unbatched_metadata(gather)

        unflatten = td.unflatten(0, (1, 3))
        assert unflatten.batch_size == (1, 3)
        assert_unbatched_metadata(unflatten)

        flatten = unflatten.flatten(0, 1)
        assert flatten.batch_size == (3,)
        assert_unbatched_metadata(flatten)

    def test_unbatched_torch_func(self):
        td = TensorDict(
            a=UnbatchedTensor(torch.randn(10)),
            b=torch.randn(3),
            batch_size=(3,),
        )
        unbound = torch.unbind(td, 0)[0]
        assert unbound["a"].data_ptr() == td["a"].data_ptr()
        assert unbound["a"].batch_size == unbound.batch_size
        _check_recursive_properties(unbound)
        stacked = torch.stack([td, td], 0)
        assert stacked[0]["a"].data_ptr() == td["a"].data_ptr()
        assert stacked["a"].batch_size == torch.Size([2, 3])
        _check_recursive_properties(stacked)
        catted = torch.cat([td, td], 0)
        assert catted[0]["a"].data_ptr() == td["a"].data_ptr()
        assert catted["a"].batch_size == torch.Size([6])
        _check_recursive_properties(catted)
        assert (torch.ones_like(td)["a"] == 1).all()
        unsqueezed = torch.unsqueeze(td, 0)
        assert unsqueezed["a"].data_ptr() == td["a"].data_ptr()
        assert unsqueezed["a"].batch_size == unsqueezed.batch_size
        _check_recursive_properties(unsqueezed)
        squeezed = torch.squeeze(td)
        assert squeezed["a"].data_ptr() == td["a"].data_ptr()
        assert squeezed["a"].batch_size == squeezed.batch_size
        _check_recursive_properties(squeezed)
        unflatten = torch.unflatten(td, 0, (1, 3))
        assert unflatten["a"].data_ptr() == td["a"].data_ptr()
        assert unflatten["a"].batch_size == unflatten.batch_size
        _check_recursive_properties(unflatten)
        flatten = torch.flatten(unflatten, 0, 1)
        assert flatten["a"].data_ptr() == td["a"].data_ptr()
        assert flatten["a"].batch_size == flatten.batch_size
        _check_recursive_properties(flatten)
        permute = torch.permute(unflatten, (1, 0))
        assert permute["a"].data_ptr() == td["a"].data_ptr()
        assert permute["a"].batch_size == permute.batch_size
        _check_recursive_properties(permute)
        transpose = torch.transpose(unflatten, 1, 0)
        assert transpose["a"].data_ptr() == td["a"].data_ptr()
        assert transpose["a"].batch_size == transpose.batch_size
        _check_recursive_properties(transpose)

    def test_unbatched_other_ops(self):
        td = TensorDict(
            a=UnbatchedTensor(torch.randn(10)),
            b=torch.randn(3),
            c_d=UnbatchedTensor(torch.randn(10)),
            batch_size=(3,),
        )
        if torch.cuda.is_available():
            device = torch.device("cuda:0")
        elif is_npu_available():
            device = torch.device("npu:0")
        else:
            device = torch.device("cpu")
        assert td.copy()["a"] is td["a"]
        assert td.int()["a"].dtype == torch.int
        assert td.to(device)["a"].device == device
        assert td.select("a")["a"] is td["a"]
        assert td.exclude("b")["a"] is td["a"]
        assert td.unflatten_keys(separator="_")["c", "d"] is td["c_d"]
        assert td.unflatten_keys(separator="_").flatten_keys()["c.d"] is td["c_d"]

    @pytest.mark.parametrize(
        "op",
        [
            lambda td: td.exp(),
            lambda td: td.abs(),
            lambda td: td.sqrt(),
            lambda td: td.sigmoid(),
            lambda td: td.reciprocal(),
            lambda td: td.floor(),
            lambda td: td - td,
            lambda td: 1 - td,
            lambda td: td / 2,
            lambda td: td**2,
            lambda td: td.lerp(td, 0.5),
            lambda td: td.addcmul(td, td),
            lambda td: td.addcdiv(td, td),
        ],
    )
    def test_unbatched_pointwise_keeps_batched_leaves(self, op):
        # Regression test for #2352: the _foreach ops wrapped every leaf in an
        # UnbatchedTensor and gave each unbatched leaf the same batch size.
        td = TensorDict(
            a=torch.ones(3, 2),
            u=UnbatchedTensor(torch.ones(5)),
            n=TensorDict(v=UnbatchedTensor(torch.ones(7)), batch_size=[3, 2]),
            batch_size=[3],
        )
        out = op(td)
        assert type(out.get("a")) is torch.Tensor
        assert out[0]["a"].shape == (2,)
        assert isinstance(out.get("u"), UnbatchedTensor)
        assert out.get("u").batch_size == (3,)
        assert isinstance(out.get(("n", "v")), UnbatchedTensor)
        assert out.get(("n", "v")).batch_size == (3, 2)

    def test_unbatched_pointwise_norm(self):
        td = TensorDict(
            a=torch.ones(3, 2), u=UnbatchedTensor(torch.ones(5)), batch_size=[3]
        )
        out = td.norm()
        assert type(out.get("a")) is torch.Tensor
        assert out["a"].shape == ()

    def test_unbatched_to_batch_size(self):
        # https://github.com/pytorch/tensordict/issues/2499
        td = TensorDict(
            a=torch.ones(3, 2),
            u=UnbatchedTensor(torch.ones(5)),
            n=TensorDict(v=UnbatchedTensor(torch.ones(7)), batch_size=[3, 2]),
            batch_size=[3, 2],
        )
        out = td.to(torch.float64, batch_size=[3])
        for key in ("u", ("n", "v")):
            assert isinstance(out.get(key), UnbatchedTensor)
            assert out.get(key).dtype == torch.float64
        assert out.get("u").batch_size == (3,)
        # Since 0.17, "n" keeps its batch size, which its leaf takes
        assert out.get(("n", "v")).batch_size == out.get("n").batch_size
        out = td.to(torch.float64, batch_size=[3, 2])
        assert out.get("u").dtype == torch.float64

        # Shape ops still leave the payload unchanged
        out = td.reshape(6)
        assert out["u"].shape == (5,)
        assert out.get("u").batch_size == (6,)

    def test_unbatched_to_batch_size_nested(self):
        # #2374: to(dtype, batch_size=...) gives each UnbatchedTensor leaf the
        # batch size of the tensordict that holds it, and keeps the nested
        # batch sizes and lazy stacks
        td = TensorDict(
            a=torch.ones(3, 2),
            u=UnbatchedTensor(torch.ones(5)),
            n=TensorDict(v=UnbatchedTensor(torch.ones(7)), batch_size=[3, 2]),
            s=LazyStackedTensorDict(
                *[TensorDict(w=torch.ones(2), batch_size=[2]) for _ in range(3)]
            ),
            batch_size=[3, 2],
        )
        out = td.to(torch.float64, batch_size=[3])
        assert out.batch_size == (3,)
        for key in ("u", ("n", "v")):
            assert isinstance(out.get(key), UnbatchedTensor)
            assert out.get(key).dtype == torch.float64
        assert out.get("u").batch_size == (3,)
        assert out.get("n").batch_size == (3, 2)
        assert out.get(("n", "v")).batch_size == (3, 2)
        assert isinstance(out.get("s"), LazyStackedTensorDict)
        assert out.get("s").batch_size == (3, 2)
        assert out.get(("s", "w")).dtype == torch.float64
        # the input is left as it is
        assert td.get("u").batch_size == (3, 2)
        assert td.get(("n", "v")).batch_size == (3, 2)
        out = td.lock_().to("cpu", batch_size=[3])
        assert out.get("u").batch_size == (3,)
        assert out.get(("n", "v")).batch_size == (3, 2)

    @pytest.mark.parametrize("fullgraph", [True, False])
    def test_unbatched_to_batch_size_nested_compile(self, fullgraph):
        # #2374: the constructor gives s the root's batch size [2] and leaves
        # its UnbatchedTensor at (). to(dtype, batch_size=<current>) keeps the
        # batch size of s and gives it to the leaf, compiled or not
        def fn(td):
            return td.to(torch.float64, batch_size=[2])

        for f in (fn, torch.compile(fn, backend="eager", fullgraph=fullgraph)):
            td = TensorDict(
                u=UnbatchedTensor(torch.ones(5)),
                s=TensorDict(v=UnbatchedTensor(torch.ones(7)), batch_size=[]),
                batch_size=[2],
            )
            out = f(td)
            assert out.get("u").batch_size == (2,)
            assert out.get("s").batch_size == (2,)
            assert isinstance(out.get(("s", "v")), UnbatchedTensor)
            assert out.get(("s", "v")).dtype == torch.float64
            assert out.get(("s", "v")).batch_size == (2,)

    @pytest.mark.parametrize("to_arg", [torch.float64, "cpu"])
    def test_unbatched_to_batch_size_nested_shadow(self, to_arg):
        # #2374: to(..., batch_size=<current>) reads the batch size of a nested
        # shadow tensorclass from its tensordict, not from its batch_size field
        @tensorclass(shadow=True)
        class WithIntField:
            batch_size: int
            a: torch.Tensor

        @tensorclass(shadow=True)
        class WithTensorField:
            batch_size: torch.Tensor
            u: torch.Tensor

        def nested(cls, field, **fields):
            fields["batch_size"] = torch.zeros(3)
            tc = cls._from_tensordict(TensorDict(fields, batch_size=[3]))
            with warnings.catch_warnings():
                # storing tc writes [3] into its field: set the field after
                warnings.simplefilter("ignore", UserWarning)
                td = TensorDict(t=tc, batch_size=[3])
            td.get("t").batch_size = field
            return td

        out = nested(WithIntField, 7, a=torch.zeros(3)).to(to_arg, batch_size=[3])
        assert out.get("t")._tensordict.batch_size == (3,)
        assert out.get("t").batch_size == 7

        td = nested(WithTensorField, torch.ones(3), u=UnbatchedTensor(torch.ones(4)))
        out = td.to(to_arg, batch_size=[3])
        assert out.get("t")._tensordict.batch_size == (3,)
        assert (out.get("t").batch_size == 1).all()
        u = out.get("t")._tensordict.get("u")
        assert isinstance(u, UnbatchedTensor)
        assert u.batch_size == (3,)

    @pytest.mark.parametrize("to_arg", [torch.float64, "cpu"])
    def test_to_batch_size_extend_nested_shadow(self, to_arg):
        # #2374: to(..., batch_size=...) with more dims neither reads nor
        # writes the batch_size field of a nested shadow tensorclass
        @tensorclass(shadow=True)
        class WithIntField:
            batch_size: int
            a: torch.Tensor

        @tensorclass(shadow=True)
        class WithAnyField:
            batch_size: Any
            u: torch.Tensor

        def nested(cls, field, **fields):
            fields["batch_size"] = torch.zeros(3, 2)
            tc = cls._from_tensordict(TensorDict(fields, batch_size=[3, 2]))
            with warnings.catch_warnings():
                # storing tc writes [3, 2] into its field: set the field after
                warnings.simplefilter("ignore", UserWarning)
                td = TensorDict(t=tc, batch_size=[3])
            td.get("t").batch_size = field
            return td

        td = nested(WithIntField, 7, a=torch.zeros(3, 2))
        out = td.to(to_arg, batch_size=[3, 2])
        assert out.batch_size == (3, 2)
        assert out.get("t")._tensordict.batch_size == (3, 2)
        assert out.get("t").batch_size == 7

        td = nested(WithAnyField, torch.Size([5]), u=UnbatchedTensor(torch.ones(4)))
        out = td.to(to_arg, batch_size=[3, 2])
        assert out.batch_size == (3, 2)
        assert out.get("t")._tensordict.batch_size == (3, 2)
        assert out.get("t").batch_size == torch.Size([5])

        # a nested shadow tensorclass with fewer batch dims gets the new size
        # on its inner tensordict, and its field stays
        tc = WithIntField._from_tensordict(
            TensorDict({"a": torch.zeros(3, 2), "batch_size": torch.zeros(3)}, [3])
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            td = TensorDict(t=tc, b=torch.zeros(3, 2), batch_size=[3])
        td.get("t").batch_size = 7
        out = td.to(to_arg, batch_size=[3, 2])
        assert out.batch_size == (3, 2)
        assert out.get("t")._tensordict.batch_size == (3, 2)
        assert out.get("t").batch_size == 7

    def test_unbatched_apply_batch_size(self):
        # https://github.com/pytorch/tensordict/issues/2499
        # apply with a batch_size is a shape op: fn is not called on the
        # UnbatchedTensor, which only takes the new batch size.
        td = TensorDict(
            a=torch.ones(3, 2), u=UnbatchedTensor(torch.ones(5)), batch_size=[3, 2]
        )
        out = td.apply(lambda x: x * 2, batch_size=[3])
        assert (out["a"] == 2).all()
        assert isinstance(out.get("u"), UnbatchedTensor)
        assert (out["u"] == 1).all()
        assert out.get("u").batch_size == (3,)
        out = td.named_apply(lambda name, x: x * 2, batch_size=[3])
        assert (out["u"] == 1).all()
        out = TensorDict(
            a=torch.zeros(3, 2), u=UnbatchedTensor(torch.zeros(5)), batch_size=[3]
        )
        assert td.apply(lambda x: x * 2, batch_size=[3], out=out) is out
        assert (out["a"] == 2).all()
        assert (out["u"] == 1).all()
        # A shape function works because it is not called on the entry
        out = td.apply(lambda x: x.reshape(6, *x.shape[2:]), batch_size=[6])
        assert out["u"].shape == (5,)
        assert out.get("u").batch_size == (6,)

        # Without a batch_size, fn is called on the entry
        out = td.apply(lambda x: x * 2)
        assert isinstance(out.get("u"), UnbatchedTensor)
        assert (out["u"] == 2).all()
        assert out.get("u").batch_size == (3, 2)

    @pytest.mark.parametrize("op", [operator.add, operator.sub, operator.mul])
    def test_unbatched_pointwise_other_unbatched(self, op):
        td = TensorDict(a=torch.ones(3, 2), u=torch.ones(3), batch_size=[3])
        other = TensorDict(
            a=torch.ones(3, 2), u=UnbatchedTensor(torch.ones(3)), batch_size=[3]
        )
        out = op(td, other)
        assert type(out.get("a")) is torch.Tensor
        assert out[0]["a"].shape == (2,)

    def test_unbatched_view_base(self):
        view = UnbatchedTensor(torch.arange(6.0)).clone().reshape(2, 3)
        base = view._base
        assert base is not None
        assert view._base is base
        assert base._base is None
        base.zero_()
        assert not view.any()

    def test_unbatched_getitem_returns_unbatched(self):
        data = torch.randn(7, 11)
        td = TensorDict(
            a=UnbatchedTensor(data),
            b=torch.randn(3, 4),
            batch_size=(3, 4),
        )
        result = td["a"]
        assert isinstance(result, torch.Tensor)
        assert isinstance(result, UnbatchedTensor)
        assert result.data_ptr() == data.data_ptr()

    @pytest.mark.parametrize("value_type", ["tensordict", "dict"])
    @pytest.mark.parametrize("index", [None, True, torch.tensor(True)])
    def test_unbatched_setitem_new_dim(self, index, value_type):
        # None and True add a dim of size 1: the value is written to all of td,
        # as with td[:] = value
        data = torch.arange(5.0)
        td = TensorDict(a=torch.zeros(4, 3), u=UnbatchedTensor(data), batch_size=[4, 3])
        value = {"a": torch.ones(1, 4, 3), "u": UnbatchedTensor(torch.full((5,), 7.0))}
        if value_type == "tensordict":
            value = TensorDict(value, batch_size=[1, 4, 3])
        td[index] = value
        assert (td["a"] == 1).all()
        u = td.get("u")
        assert isinstance(u, UnbatchedTensor)
        assert u.data_ptr() == data.data_ptr()
        assert (u == 7).all()

    @pytest.mark.parametrize(
        "index,same_as",
        [
            ((0, Ellipsis), 0),
            (Ellipsis, slice(None)),
            ((Ellipsis,), slice(None)),
            ((None, Ellipsis), None),
        ],
    )
    @pytest.mark.parametrize("value", ["scalar", "tensordict"])
    def test_unbatched_setitem_ellipsis(self, index, same_as, value):
        # the Ellipsis covers the batch dims and the trailing ':' are dropped,
        # so these indices write as the index without the Ellipsis does, also
        # into an UnbatchedTensor of fewer dims than the batch dims
        def make():
            return TensorDict(
                a=torch.zeros(4, 3),
                u=UnbatchedTensor(torch.zeros(5)),
                batch_size=[4, 3],
            )

        td, expected = make(), make()
        if value == "scalar":
            td[index] = 2.0
            expected[same_as] = 2.0
        else:
            source = make()[same_as] + 2
            td[index] = source
            expected[same_as] = source
        assert (td == expected).all()
        assert (td.get("u") == expected.get("u")).all()

    @pytest.mark.parametrize(
        "index",
        [
            0,
            slice(0, 2),
            (slice(None), slice(0, 2)),
            ...,
            torch.tensor([0, 2]),
            torch.tensor([True, False, True, False]),
        ],
    )
    def test_unbatched_setitem_partial_index(self, index):
        # #2251: the whole batch shares the payload, so td[index] = value
        # writes it whole, as td[:] = value does
        data = torch.zeros(5)
        td = TensorDict(
            a=torch.zeros(4, 3),
            u=UnbatchedTensor(data),
            nested=TensorDict(u=UnbatchedTensor(torch.zeros(2)), batch_size=[4, 3]),
            batch_size=[4, 3],
        )
        value = td[index].clone()
        value["a"] += 1
        value["u"] += 7
        value["nested", "u"] += 3
        td[index] = value
        assert (td["a"][index] == 1).all()
        u = td.get("u")
        assert isinstance(u, UnbatchedTensor)
        assert u.data_ptr() == data.data_ptr()
        assert (u == 7).all()
        assert (td["nested", "u"] == 3).all()

    def test_unbatched_setitem_other_shape(self):
        # A payload of another shape is indexed by the batch index, as before
        td = TensorDict(
            a=torch.zeros(3, 4), u=UnbatchedTensor(torch.zeros(3, 5)), batch_size=[3, 4]
        )
        td[0:2] = TensorDict(
            a=torch.ones(2, 4), u=UnbatchedTensor(torch.ones(2, 5)), batch_size=[2, 4]
        )
        assert (td.get("u")[:2] == 1).all()
        assert (td.get("u")[2] == 0).all()
        td[2] = TensorDict(
            a=torch.ones(4), u=UnbatchedTensor(torch.full((5,), 2.0)), batch_size=[4]
        )
        assert (td.get("u")[:2] == 1).all()
        assert (td.get("u")[2] == 2).all()

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize(
        "method", ["memmap", "memmap_", "memmap_threads", "save", "consolidate"]
    )
    def test_unbatched_memmap_consolidate_raise(self, method, nested, tmpdir):
        # Not supported yet: these used to write the entry as a plain tensor
        # that no longer matches the batch size.
        td = TensorDict(
            a=torch.randn(2, 3),
            config=UnbatchedTensor(torch.arange(3.0)),
            batch_size=(2, 3),
        )
        if nested:
            td = TensorDict(nested=td, b=torch.randn(2), batch_size=(2,))
        match = "memory-mapped" if method != "consolidate" else "consolidated"
        with pytest.raises(NotImplementedError, match=f"cannot be {match} yet"):
            if method == "memmap":
                td.memmap(tmpdir)
            elif method == "memmap_":
                td.memmap_(tmpdir)
            elif method == "memmap_threads":
                td.memmap(tmpdir, num_threads=2)
            elif method == "save":
                td.save(tmpdir)
            else:
                td.consolidate()
        if method == "memmap_" and not nested:
            assert not td.is_memmap()
            assert isinstance(td.get("config"), UnbatchedTensor)

    def test_unbatched_stack_same_data_no_warning(self):
        data = torch.randn(5)
        td1 = TensorDict(a=torch.ones(3), ub=UnbatchedTensor(data), batch_size=[3])
        td2 = TensorDict(a=torch.ones(3), ub=UnbatchedTensor(data), batch_size=[3])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            stacked = torch.stack([td1, td2])
        assert stacked["ub"].data_ptr() == data.data_ptr()
        _check_recursive_properties(stacked)

    def test_unbatched_stack_different_data_warns(self):
        td1 = TensorDict(
            a=torch.ones(3), ub=UnbatchedTensor(torch.zeros(5)), batch_size=[3]
        )
        td2 = TensorDict(
            a=torch.ones(3), ub=UnbatchedTensor(torch.ones(5)), batch_size=[3]
        )
        with pytest.warns(UserWarning, match="different data storage"):
            torch.stack([td1, td2])

    @pytest.mark.parametrize(
        "batch_size, dim, expected_batch_size",
        [
            ([], 0, [3]),
            ([2], 0, [3, 2]),
            ([2], 1, [2, 3]),
            ([2, 1], -1, [2, 1, 3]),
        ],
    )
    def test_unbatched_stack_updates_batch_size_metadata(
        self, batch_size, dim, expected_batch_size
    ):
        data = torch.tensor(1)
        items = [
            TensorDict(
                x=torch.zeros(batch_size),
                ub=UnbatchedTensor(data),
                batch_size=batch_size,
            )
            for _ in range(3)
        ]
        result = torch.stack(items, dim)
        assert result.batch_size == torch.Size(expected_batch_size)
        assert result["ub"].batch_size == result.batch_size
        assert result["ub"].shape == torch.Size([])
        assert result["ub"].data_ptr() == data.data_ptr()
        assert all(item["ub"].batch_size == torch.Size(batch_size) for item in items)
        _check_recursive_properties(result)

    def test_unbatched_stack_out_updates_batch_size_metadata(self):
        data = torch.tensor(1)
        items = [
            TensorDict(
                x=torch.zeros(2),
                ub=UnbatchedTensor(data),
                batch_size=[2],
            )
            for _ in range(3)
        ]
        out = TensorDict(
            x=torch.empty(3, 2),
            ub=UnbatchedTensor(data),
            batch_size=[3, 2],
        )
        result = torch.stack(items, 0, out=out)
        assert result is out
        assert result["ub"].batch_size == torch.Size([3, 2])
        assert result["ub"].shape == torch.Size([])
        assert result["ub"].data_ptr() == data.data_ptr()
        _check_recursive_properties(result)

    @pytest.mark.parametrize("with_out", [False, True])
    def test_unbatched_cat_updates_batch_size_metadata(self, with_out):
        data = torch.tensor(1)
        items = [
            TensorDict(
                x=torch.zeros(2),
                ub=UnbatchedTensor(data),
                batch_size=[2],
            )
            for _ in range(3)
        ]
        out = None
        if with_out:
            out = TensorDict(
                x=torch.empty(6),
                ub=UnbatchedTensor(data),
                batch_size=[6],
            )
        result = torch.cat(items, 0, out=out)
        if with_out:
            assert result is out
        assert result.batch_size == torch.Size([6])
        assert result["ub"].batch_size == result.batch_size
        assert result["ub"].shape == torch.Size([])
        assert result["ub"].data_ptr() == data.data_ptr()
        _check_recursive_properties(result)

    def test_lazy_stack_unbatched_updates_batch_size_metadata(self):
        data = torch.tensor(1)
        items = [
            TensorDict(
                x=torch.zeros(2),
                ub=UnbatchedTensor(data),
                batch_size=[2],
            )
            for _ in range(3)
        ]
        result = lazy_stack(items, 0)
        assert result.batch_size == torch.Size([3, 2])
        assert result["ub"].batch_size == result.batch_size
        assert result["ub"].shape == torch.Size([])
        assert result["ub"].data_ptr() == data.data_ptr()
        _check_recursive_properties(result)

    @pytest.mark.parametrize(
        "op",
        [
            "index",
            "slice",
            "gather",
            "split",
            "chunk",
            "masked_select",
        ],
    )
    def test_unbatched_indexing_updates_batch_size_metadata(self, op):
        data = torch.tensor(1)
        td = TensorDict(
            x=torch.zeros(2, 3),
            ub=UnbatchedTensor(data),
            batch_size=[2, 3],
        )

        if op == "index":
            results = (td[0],)
        elif op == "slice":
            results = (td[:, :2],)
        elif op == "gather":
            results = (td.gather(0, torch.zeros(1, 3, dtype=torch.long)),)
        elif op == "split":
            results = td.split(1, dim=0)
        elif op == "chunk":
            results = td.chunk(2, dim=0)
        elif op == "masked_select":
            mask = torch.tensor([[True, False, True], [False, True, False]])
            results = (td.masked_select(mask),)
        else:
            raise AssertionError(op)

        for result in results:
            assert result["ub"].batch_size == result.batch_size
            assert result["ub"].shape == torch.Size([])
            assert result["ub"].data_ptr() == data.data_ptr()
            _check_recursive_properties(result)

    @pytest.mark.skipif(PYTORCH_TEST_FBCODE, reason="vmap now working in fbcode")
    def test_unbatched_vmap(self):
        from torch import vmap

        data = torch.randn(7, 11)
        td = TensorDict(
            a=torch.randn(4, 3, 5),
            unbatched=UnbatchedTensor(data),
            batch_size=[4, 3],
        )
        result = vmap(lambda x: x)(td)
        assert result.batch_size == torch.Size([4, 3])
        assert isinstance(result.get("unbatched"), UnbatchedTensor)
        assert result.get("unbatched").data_ptr() == data.data_ptr()
        assert result.get("unbatched").batch_size == torch.Size([4, 3])
        assert result["a"].shape == (4, 3, 5)

    @pytest.mark.skipif(PYTORCH_TEST_FBCODE, reason="vmap now working in fbcode")
    def test_unbatched_vmap_return_unbatched_tensor(self):
        from torch import vmap

        data = torch.randn(7, 11)
        td = TensorDict(
            a=torch.randn(4, 3, 5),
            unbatched=UnbatchedTensor(data),
            batch_size=[4, 3],
        )
        result = vmap(lambda x: x["unbatched"])(td)
        assert isinstance(result, UnbatchedTensor)
        assert result.data_ptr() == data.data_ptr()
        assert result.batch_size == torch.Size([4, 3])

    @pytest.mark.skipif(PYTORCH_TEST_FBCODE, reason="vmap now working in fbcode")
    def test_unbatched_vmap_direct_input(self):
        from torch import vmap

        data = torch.randn(7, 11)
        unbatched = UnbatchedTensor(data, batch_size=[4])
        result = vmap(lambda x: x)(unbatched)
        assert isinstance(result, UnbatchedTensor)
        assert result.data_ptr() == data.data_ptr()
        assert result.batch_size == torch.Size([4])

    def test_unbatched_tensorclass_attr_returns_unbatched(self):
        @tensorclass
        class MyClass:
            config: torch.Tensor
            value: torch.Tensor

        data = torch.tensor([1.0, 2.0])
        tc = MyClass(
            config=UnbatchedTensor(data),
            value=torch.randn(3),
            batch_size=[3],
        )
        assert isinstance(tc.config, torch.Tensor)
        assert isinstance(tc.config, UnbatchedTensor)
        assert tc.config.data_ptr() == data.data_ptr()

        result = tc.get("config")
        assert isinstance(result, torch.Tensor)
        assert isinstance(result, UnbatchedTensor)
        assert result.data_ptr() == data.data_ptr()

    def test_unbatched_tensor_is_tensor(self):
        data = torch.randn(5, 3)
        ut = UnbatchedTensor(data)
        assert isinstance(ut, torch.Tensor)
        assert isinstance(ut, UnbatchedTensor)
        assert ut.shape == data.shape
        assert ut.data_ptr() == data.data_ptr()

    def test_unbatched_tolist(self):
        data = torch.tensor([1, 2, 3])
        ut = UnbatchedTensor(data)
        assert ut.tolist() == [1, 2, 3]

    @pytest.mark.parametrize(
        "data",
        [
            torch.tensor(3),
            torch.tensor([3]),
            torch.tensor([[3]]),
            torch.tensor(True),
            torch.tensor(1.25),
            torch.tensor(1 + 2j),
            torch.tensor([1, 2]),
            torch.empty(0),
        ],
    )
    def test_unbatched_python_conversions_match_tensor(self, data):
        conversion_funs = [
            str,
            format,
            lambda x: format(x, ".2f"),
            bool,
            int,
            float,
            complex,
            operator.index,
            round,
            lambda x: round(x, 1),
            math.trunc,
            math.floor,
            math.ceil,
            lambda x: x.item(),
        ]
        for fun in conversion_funs:
            self._assert_same_conversion(fun, data)

    def test_unbatched_index_protocol(self):
        data = torch.tensor(1)
        ut = UnbatchedTensor(data)
        assert [10, 20, 30][ut] == [10, 20, 30][data]
        assert hex(ut) == hex(data)

    def test_unbatched_numpy_array_conversion(self):
        data = torch.tensor([[1, 2], [3, 4]])
        ut = UnbatchedTensor(data)
        np.testing.assert_array_equal(np.asarray(ut), np.asarray(data))
        np.testing.assert_array_equal(
            np.asarray(ut, dtype=np.float64), np.asarray(data, dtype=np.float64)
        )

    def test_unbatched_string_representation(self):
        data = torch.tensor([1.0, 2.0])
        ut = UnbatchedTensor(data)
        assert str(ut) == str(data)
        assert repr(ut) == f"UnbatchedTensor({data!r})"

    def test_auto_batch_size_nontensor_not_excluded(self):
        td = TensorDict.from_dict(
            {"query": ["str1", "str2", "str3", "str4"]},
            auto_batch_size=True,
            batch_dims=1,
        )
        assert td.batch_size == torch.Size([4])
        assert "query" in td.keys()


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
