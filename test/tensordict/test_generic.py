# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import abc
import argparse
import asyncio
import contextlib
import dis
import enum
import functools
import gc
import importlib.util
import inspect
import io
import json
import os
import pickle
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import warnings
import weakref
from collections import defaultdict, namedtuple, OrderedDict, UserDict
from copy import deepcopy
from dataclasses import dataclass, field
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from types import MappingProxyType
from typing import Any, get_type_hints
from unittest import mock

import numpy as np
import pytest
import tensordict
import tensordict.base as tensordict_base
import torch
from tensordict import (
    from_any,
    from_tuple,
    is_leaf_nontensor,
    lazy_stack,
    LazyStackedTensorDict,
    PackLayout,
    PersistentTensorDict,
    set_capture_non_tensor_stack,
    set_printoptions,
    TensorClass,
    tensorclass,
    TensorDict,
    TypedTensorDict,
)
from tensordict._indexing import convert_ellipsis_to_idx
from tensordict._lazy import _CustomOpTensorDict
from tensordict._td import _SubTensorDict, _TensorDictKeysView, is_tensor_collection
from tensordict._torch_func import _stack as stack_td, TD_HANDLED_FUNCTIONS
from tensordict.base import _NESTED_TENSORS_AS_LISTS, NO_DEFAULT, TensorDictBase
from tensordict.functional import (
    _pad_preflight,
    collate,
    dense_stack_tds,
    group_by,
    merge_tensordicts,
    pad,
    pad_sequence,
    unpad_sequence,
)
from tensordict.memmap import MemoryMappedTensor
from tensordict.nn import TensorDictParams
from tensordict.tensorclass import MetaData, NonTensorData, NonTensorStack
from tensordict.utils import (
    _cast_scalar,
    _getitem_batch_size,
    _LOCK_ERROR,
    _NUMPY_TO_TORCH_DTYPE_DICT,
    _unravel_key_to_tuple,
    assert_allclose_td,
    expand_as_right,
    is_non_tensor,
    is_tensorclass,
    set_lazy_legacy,
    set_list_to_stack,
    TensorDictFuture,
)
from torch import nn
from torch._subclasses import FakeTensor, FakeTensorMode
from torch.autograd import forward_ad
from torch.fx.experimental.proxy_tensor import make_fx
from torch.multiprocessing.reductions import StorageWeakRef
from torch.nn.parameter import UninitializedTensorMixin
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

if os.getenv("PYTORCH_TEST_FBCODE"):
    from pytorch.tensordict.test._utils_internal import (
        _TypedTD,
        decompose,
        DummyPicklableClass,
        get_available_devices,
        is_npu_available,
        legacy_lazy_mode,
        streaming_dataset,
        TestTensorDictsBase,
    )
else:
    from _utils_internal import (
        _TypedTD,
        decompose,
        DummyPicklableClass,
        get_available_devices,
        is_npu_available,
        legacy_lazy_mode,
        streaming_dataset,
        TestTensorDictsBase,
    )


_has_streaming = importlib.util.find_spec("streaming", None) is not None

try:
    import h5py

    _has_h5py = True
except ImportError:
    _has_h5py = False

_has_safetensors = importlib.util.find_spec("safetensors", None) is not None

PYTORCH_TEST_FBCODE = os.getenv("PYTORCH_TEST_FBCODE")

_IS_OSX = platform.system() == "Darwin"
_IS_WINDOWS = sys.platform == "win32"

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
    # On free-threaded Python, urllib3 imports brotli inside the streaming tests,
    # and brotli enables the GIL. Other modules that enable it still fail.
    pytest.mark.filterwarnings(
        r"ignore:The global interpreter lock \(GIL\) has been enabled to load module '_brotli':RuntimeWarning"
    ),
    pytest.mark.filterwarnings("ignore::pytest.PytestUnraisableExceptionWarning"),
]

cur_device = "cpu"
npu_device_count = 0
if torch.cuda.is_available():
    cur_device = "cuda"
elif is_npu_available():
    cur_device = "npu"
    npu_device_count = torch.npu.device_count()


@pytest.fixture
def device_fixture():
    device = torch.get_default_device()
    if torch.cuda.is_available():
        torch.set_default_device(torch.device("cuda:0"))
    elif is_npu_available():
        torch.set_default_device(torch.device("npu:0"))
    # elif torch.backends.mps.is_available():
    #     torch.set_default_device(torch.device("mps:0"))
    yield
    # With no default device set, get_default_device() returns cpu, and
    # set_default_device(cpu) would leave a device mode on for later tests.
    torch.set_default_device(None if device.type == "cpu" else device)


# a namedtuple of numbers nested in a tuple (test_set_tuple_of_numbers_dtype)
_Pair = namedtuple("_Pair", ["x", "y"])


def _leaf_storage(td, key):
    # The storage behind a leaf. A lazy stack stacks its members' leaves into
    # a new tensor at every read, so the data_ptr() of what it returns says
    # nothing about whether a write kept the storage (it depends on the
    # allocator reusing an address): compare the members' leaves instead.
    if isinstance(td, LazyStackedTensorDict):
        return tuple(_leaf_storage(member, key) for member in td.tensordicts)
    key = (key,) if isinstance(key, str) else key
    value = td.get(key[0])
    if len(key) == 1:
        return value.data_ptr()
    return _leaf_storage(value, key[1:])


@tensorclass
class _AppendMemmapRows:
    x: torch.Tensor
    label: str


class _ReportsOtherDevice(torch.Tensor):
    # A CPU tensor that stands in for a leaf on a GPU

    @property
    def device(self):
        return torch.device("cuda", 0)


@tensorclass
class _LazyStackPoint:
    x: torch.Tensor


@tensorclass
class _LazyStackHolder:
    held: TensorDictBase


def _save_and_load(data, save):
    # A copy of data made with pickle, with torch.save, or with the pickler of
    # the multiprocessing queues and pipes (test_pickle_in_*_block)
    if save == "pickle":
        return pickle.loads(pickle.dumps(data))
    if save == "ForkingPickler":
        return pickle.loads(ForkingPickler.dumps(data))
    buffer = io.BytesIO()
    torch.save(data, buffer)
    buffer.seek(0)
    return torch.load(buffer, weights_only=False)


class TestGeneric:
    # Generic, type-insensitive teests

    def test_batchsize_reset(self):
        td = TensorDict(
            {"a": torch.randn(3, 4, 5, 6), "b": torch.randn(3, 4, 5)}, batch_size=[3, 4]
        )
        # a generator, read once
        td.batch_size = (size for size in [3])
        assert td.batch_size == torch.Size([3])
        td.batch_size = [3, 4]

        # smoke-test
        td.batch_size = torch.Size([3])

        # test with list
        td.batch_size = [3]

        # test with tuple
        td.batch_size = (3,)

        # incompatible size
        with pytest.raises(
            RuntimeError,
            match=re.escape(
                "the Tensor a has shape torch.Size([3, 4, 5, 6]) which is incompatible with the batch-size torch.Size([3, 5])."
            ),
        ):
            td.batch_size = [3, 5]

        # test set
        td.set("c", torch.randn(3))

        # test index
        td[torch.tensor([1, 2])]
        td[:]
        td[[1, 2]]
        with pytest.raises(
            IndexError,
            match=re.escape("too many indices for tensor of dimension 1"),
        ):
            td[:, 0]

        # test a greater batch_size
        td = TensorDict(
            {"a": torch.randn(3, 4, 5, 6), "b": torch.randn(3, 4, 5)}, batch_size=[3, 4]
        )
        td.batch_size = torch.Size([3, 4, 5])

        td.set("c", torch.randn(3, 4, 5, 6))
        with pytest.raises(
            RuntimeError,
            match=re.escape(
                "batch dimension mismatch, got self.batch_size=torch.Size([3, 4, 5]) and value.shape=torch.Size([3, 4, 2])"
            ),
        ):
            td.set("d", torch.randn(3, 4, 2))

        # test that lazy tds return an exception
        td_stack = LazyStackedTensorDict.lazy_stack(
            [TensorDict({"a": torch.randn(3)}, [3]) for _ in range(2)]
        )
        with pytest.raises(
            RuntimeError,
            match=re.escape(
                "Modifying the batch size of a lazy representation of a tensordict is not permitted. Consider instantiating the tensordict first by calling `td = td.to_tensordict()` before resetting the batch size."
            ),
        ):
            td_stack.batch_size = [2]
        td_stack.to_tensordict(retain_none=True).batch_size = [2]

        td = TensorDict({"a": torch.randn(3, 4)}, [3, 4])
        subtd = td._get_sub_tensordict((slice(None), torch.tensor([1, 2])))
        with pytest.raises(
            RuntimeError,
            match=re.escape(
                "Modifying the batch size of a lazy representation of a tensordict is not permitted. Consider instantiating the tensordict first by calling `td = td.to_tensordict()` before resetting the batch size."
            ),
        ):
            subtd.batch_size = [3]
        # an unchanged batch size returns, also as a list
        subtd.batch_size = [3, 2]
        subtd.to_tensordict(retain_none=True).batch_size = [3]

        td = TensorDict({"a": torch.randn(3, 4)}, [3, 4])
        with legacy_lazy_mode():
            td_u = td.unsqueeze(0)
            with pytest.raises(
                RuntimeError,
                match=re.escape(
                    "Modifying the batch size of a lazy representation of a tensordict is not permitted. Consider instantiating the tensordict first by calling `td = td.to_tensordict()` before resetting the batch size."
                ),
            ):
                td_u.batch_size = [1]
            td_u.to_tensordict(retain_none=True).batch_size = [1]

    @pytest.mark.parametrize("count_duplicates", [False, True])
    def test_bytes(self, count_duplicates, device_fixture):
        tensor = torch.zeros(3)
        tensor_with_grad = torch.ones(3, requires_grad=True)
        (tensor_with_grad + 1).sum().backward()
        v = torch.ones(3) * 2  # 12 bytes
        offsets = torch.tensor([0, 1, 3])  # 24 bytes
        lengths = torch.tensor([1, 2])  # 16 bytes
        njt = torch.nested.nested_tensor_from_jagged(
            v, offsets, lengths=lengths
        )  # 52 bytes
        tricky = torch.nested.nested_tensor_from_jagged(
            tensor, offsets, lengths=lengths
        )  # 52 bytes or 0
        td = TensorDict(
            tensor=tensor,  # 3 * 4 = 12 bytes
            tensor_with_grad=tensor_with_grad,  # 3 * 4 * 2 = 24 bytes
            njt=njt,  # 32
            tricky=tricky,  # 32 or 0
        )
        if count_duplicates:
            assert td.bytes(count_duplicates=count_duplicates) == 12 + 24 + 52 + 52
        else:
            assert td.bytes(count_duplicates=count_duplicates) == 12 + 24 + 52 + 0

    @pytest.mark.parametrize("count_duplicates", [False, True])
    def test_bytes_frees_leaves_without_gc(self, count_duplicates):
        # #3644: bytes() left a reference cycle that kept every leaf alive
        # until the garbage collector ran.
        def leaf_of_dropped_td():
            td = TensorDict(
                a=torch.zeros(3),
                nested=TensorDict(b=torch.ones(2, 3), batch_size=[2]),
            )
            assert td.bytes(count_duplicates=count_duplicates) == 36
            return weakref.ref(td["a"]), weakref.ref(td["nested", "b"])

        was_enabled = gc.isenabled()
        gc.disable()
        try:
            refs = leaf_of_dropped_td()
            assert all(ref() is None for ref in refs)
        finally:
            if was_enabled:
                gc.enable()

    def test_depth(self):
        td = TensorDict({"a": {"b": {"c": {"d": 0}, "e": 0}, "f": 0}, "g": 0}).lock_()
        assert td.depth == 3
        with td.unlock_():
            del td["a", "b", "c", "d"]
        assert td.depth == 2
        with td.unlock_():
            del td["a", "b", "c"]
            del td["a", "b", "e"]
        assert td.depth == 1
        with td.unlock_():
            del td["a", "b"]
            del td["a", "f"]
        assert td.depth == 0

    @pytest.mark.parametrize("device", get_available_devices())
    def test_cat_td(self, device):
        torch.manual_seed(1)
        d = {
            "key1": torch.randn(4, 5, 6, device=device),
            "key2": torch.randn(4, 5, 10, device=device),
            "key3": {"key4": torch.randn(4, 5, 10, device=device)},
        }
        td1 = TensorDict(batch_size=(4, 5), source=d, device=device)
        d = {
            "key1": torch.randn(4, 10, 6, device=device),
            "key2": torch.randn(4, 10, 10, device=device),
            "key3": {"key4": torch.randn(4, 10, 10, device=device)},
        }
        td2 = TensorDict(batch_size=(4, 10), source=d, device=device)

        td_cat = torch.cat([td1, td2], 1)
        assert td_cat.batch_size == torch.Size([4, 15])
        d = {
            "key1": torch.zeros(4, 15, 6, device=device),
            "key2": torch.zeros(4, 15, 10, device=device),
            "key3": {"key4": torch.zeros(4, 15, 10, device=device)},
        }
        td_out = TensorDict(batch_size=(4, 15), source=d, device=device)
        data_ptr_set_before = {val.data_ptr() for val in decompose(td_out)}
        torch.cat([td1, td2], 1, out=td_out)
        data_ptr_set_after = {val.data_ptr() for val in decompose(td_out)}
        assert data_ptr_set_before == data_ptr_set_after
        assert td_out.batch_size == torch.Size([4, 15])
        assert (td_out["key1"] != 0).all()
        assert (td_out["key2"] != 0).all()
        assert (td_out["key3", "key4"] != 0).all()

    @pytest.mark.parametrize("n", [1, 2, 5])
    def test_cat_reads_exact_tensordicts_directly(self, n, monkeypatch):
        # #3636: torch.cat made a method call per entry and input
        def make(i):
            entries = {
                "a": torch.full((i + 1, 2, 3), i),
                "n": TensorDict(b=torch.rand(i + 1, 2), batch_size=[i + 1, 2]),
                "c": torch.rand(i + 1, 2),
            }
            # the result has the keys in the order of the first input
            order = list(entries) if i == 0 else sorted(entries, reverse=True)
            return TensorDict(
                {key: entries[key] for key in order},
                batch_size=[i + 1, 2],
                names=["time", None],
            )

        tds = [make(i) for i in range(n)]
        reads = []
        get_str = TensorDict._get_str

        def counting_get_str(self, key, *args, **kwargs):
            reads.append(key)
            return get_str(self, key, *args, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(TensorDict, "_get_str", counting_get_str)
            result = torch.cat(tds, 0)
        assert not reads
        assert type(result) is TensorDict
        assert list(result.keys()) == ["a", "n", "c"]
        assert result.batch_size == (n * (n + 1) // 2, 2)
        assert result.names == ["time", None]
        for key in ("a", "c", ("n", "b")):
            assert (result[key] == torch.cat([td[key] for td in tds], 0)).all()

    def test_cat_subclass_reads_through_get_str(self):
        # #3636: only exact TensorDicts are read from their dicts
        class Doubled(TensorDict):
            def _get_str(self, key, default, **kwargs):
                return 2 * super()._get_str(key, default, **kwargs)

        td = TensorDict(a=torch.ones(2), batch_size=[2])
        doubled = Doubled(a=torch.ones(2), batch_size=[2])
        result = torch.cat([td, td, doubled], 0)
        assert result["a"].tolist() == [1, 1, 1, 1, 2, 2]

    def test_cat_from_tensordict(self):
        td = TensorDict(
            {"a": torch.zeros(3, 4), "b": {"c": torch.ones(3, 4)}}, batch_size=[3, 4]
        )
        tensor = td.cat_from_tensordict(dim=1)
        assert tensor.shape == (3, 8)
        assert (tensor[:, :4] == 0).all()
        assert (tensor[:, 4:] == 1).all()

    def test_pack(self):
        td = TensorDict(
            {
                "v": torch.randn(5, 3),
                "p": torch.randn(5),
                "nested": TensorDict(stress=torch.randn(5, 2, 3, 3), batch_size=[5, 2]),
            },
            batch_size=[5],
        )
        flat, layout = td.pack()
        assert flat.shape == (5, 22)
        assert layout.keys == (("nested", "stress"), "p", "v")
        assert layout.keys == tuple(td.keys(True, True, sort=True))
        assert layout.shapes == ((2, 3, 3), (), (3,))
        assert layout.offsets == (0, 18, 19)
        assert layout.numel == 22
        assert (flat[:, :18] == td["nested", "stress"].flatten(1)).all()
        assert (flat[:, 18] == td["p"]).all()
        assert (flat[:, 19:] == td["v"]).all()

        out = layout.unpack(flat)
        assert type(out) is TensorDict
        assert out["nested"].batch_size == (5, 2)
        assert out.device is None
        assert (out == td).all()
        # the leaves are views of flat
        for key in layout.keys:
            assert out[key]._base is flat

        # the batch size comes from flat
        sub = layout.unpack(flat.index_select(0, torch.tensor([0, 3])))
        assert sub.batch_size == (2,)
        assert (sub == td[torch.tensor([0, 3])]).all()

        # writing into a leaf writes into flat
        out["p"].fill_(0)
        assert (flat[:, 18] == 0).all()

        # gradients flow back to flat
        flat = flat.detach().requires_grad_()
        layout.unpack(flat)["v"].sum().backward()
        assert (flat.grad[:, 19:] == 1).all()
        assert (flat.grad[:, :19] == 0).all()

    @pytest.mark.parametrize("dim", [0, 1, 2, 3, -1, -2, -3, -4])
    def test_pack_dim(self, dim):
        td = TensorDict(
            a=torch.randn(2, 4, 4), b=torch.randn(2, 4, 4, 2), batch_size=[2, 4, 4]
        )
        flat, layout = td.pack(dim=dim)
        pos = dim % 4
        assert flat.shape == (2, 4, 4)[:pos] + (3,) + (2, 4, 4)[pos:]
        assert flat.is_contiguous()
        assert (layout.unpack(flat) == td).all()
        # the dim is stored counted from the end, so both spellings agree
        assert layout.dim == pos - 4
        assert layout == td.pack(dim=pos - 4)[1] == td.pack(dim=pos)[1]
        with pytest.raises(IndexError, match="out of range"):
            layout.unpack(torch.zeros(()))

    @pytest.mark.parametrize("dim", [-4, 3])
    def test_pack_dim_out_of_range(self, dim):
        td = TensorDict(a=torch.randn(2, 4), batch_size=[2, 4])
        with pytest.raises(IndexError, match="out of range"):
            td.pack(dim=dim)

    def test_pack_layout(self):
        td = TensorDict(a=torch.zeros(4, 2), b=torch.ones(4), batch_size=[4])
        # same fields, other insertion order
        other = TensorDict(b=torch.ones(4) * 2, a=torch.zeros(4, 2), batch_size=[4])
        flat, layout = td.pack()
        flat_other, layout_other = other.pack()
        assert layout_other == layout
        assert hash(layout_other) == hash(layout)
        assert (flat_other[:, 2] == 2).all()

        # a layout in another column order
        reverse = PackLayout(keys=("b", "a"), shapes=(torch.Size([]), torch.Size([2])))
        flat_reverse, layout_reverse = td.pack(layout=reverse)
        assert layout_reverse == reverse
        assert (flat_reverse[:, 0] == 1).all()
        assert (reverse.unpack(flat_reverse) == td).all()
        # shapes given as lists or tuples are converted to torch.Size
        by_hand = PackLayout(keys=("b", "a"), shapes=([], (2,)))
        assert by_hand == reverse
        assert hash(by_hand) == hash(reverse)
        assert (td.pack(layout=by_hand)[0] == flat_reverse).all()
        nested = TensorDict(n=TensorDict(x=torch.zeros(4, 2), batch_size=[4, 2]))
        nested.batch_size = [4]
        _, layout_nested = nested.pack()
        by_hand = PackLayout(
            keys=(("n", "x"),), shapes=([2],), nested=(("n", [2], None),)
        )
        assert by_hand == layout_nested
        assert hash(by_hand) == hash(layout_nested)
        assert by_hand.unpack(torch.ones(3, 2))["n"].batch_size == (3, 2)

        with pytest.raises(KeyError, match="differ from the keys of the layout"):
            td.exclude("a").pack(layout=layout)
        with pytest.raises(KeyError, match="differ from the keys of the layout"):
            td.set("c", torch.zeros(4)).pack(layout=layout)
        td = td.exclude("c")
        with pytest.raises(ValueError, match="feature shapes"):
            td.set("a", torch.zeros(4, 3)).pack(layout=layout)
        td = TensorDict(a=torch.zeros(4, 2), b=torch.ones(4), batch_size=[4])
        with pytest.raises(ValueError, match="along dim 0"):
            td.pack(dim=0, layout=layout)
        # -1 and 1 are the same position for one batch dim
        assert (td.pack(dim=1, layout=layout)[0] == flat).all()
        with pytest.raises(ValueError, match="Expected 3 entries"):
            layout.unpack(torch.zeros(4, 2))

    def test_pack_empty(self):
        td = TensorDict(batch_size=[3, 2], device="cpu")
        flat, layout = td.pack(dim=1)
        assert flat.shape == (3, 0, 2)
        assert flat.device == torch.device("cpu")
        assert layout.numel == 0
        out = layout.unpack(torch.zeros(5, 0, 2))
        assert out.is_empty()
        assert out.batch_size == (5, 2)
        assert out.device == torch.device("cpu")
        # empty nested tensordicts are kept
        td = TensorDict(
            a=torch.zeros(3), b=TensorDict(batch_size=[3, 4]), batch_size=[3]
        )
        flat, layout = td.pack()
        out = layout.unpack(flat)
        assert out["b"].batch_size == (3, 4)
        assert (out == td).all()

    def test_pack_lazy_stack(self):
        tds = [TensorDict(a=torch.randn(2), n={"b": torch.randn(())}) for _ in range(3)]
        td = lazy_stack(tds)
        flat, layout = td.pack()
        dense_flat, dense_layout = td.to_tensordict().pack()
        assert layout == dense_layout
        assert (flat == dense_flat).all()
        out = layout.unpack(flat)
        assert type(out) is TensorDict
        assert (out == td).all()

        tds[0]["c"] = torch.zeros(())
        with pytest.raises(RuntimeError, match="different keys"):
            lazy_stack(tds).pack()
        # a lazy stack below a tensordict
        with pytest.raises(RuntimeError, match="different keys"):
            TensorDict(s=lazy_stack(tds), batch_size=[3]).pack()
        tds[0] = tds[0].exclude("c")
        tds[0]["a"] = torch.zeros(3)
        with pytest.raises(RuntimeError, match="Failed to stack"):
            lazy_stack(tds).pack()

    def test_pack_raises(self):
        td = TensorDict(a=torch.zeros(3), b="a string", batch_size=[3])
        with pytest.raises(TypeError, match="non-tensor entry 'b'"):
            td.pack()
        flat, layout = td.filter_non_tensor_data().pack()
        assert layout.keys == ("a",)
        td = TensorDict(a=torch.zeros(3), b=torch.zeros(3, dtype=torch.long))
        with pytest.raises(TypeError, match="different dtypes"):
            td.pack()
        td = TensorDict(a=torch.zeros(3), b=torch.zeros(3, device="meta"))
        with pytest.raises(RuntimeError, match="different devices"):
            td.pack()

    def test_chunk_nested_tensor(self):
        # Create two sequences of different lengths with known values
        a_seq = torch.tensor([1, 2, 3])  # shorter sequence
        b_seq = torch.tensor([4, 5, 6, 7])  # longer sequence

        # Create a nested tensor from these sequences
        rmpad_seq = torch.nested.as_nested_tensor([a_seq, b_seq], layout=torch.jagged)

        # Verify that chunking the nested tensor directly works
        chunks = rmpad_seq.chunk(2)  # works fine
        assert len(chunks) == 2

        # Create a TensorDict with the nested tensor
        rmpad_batch = TensorDict({"input_ids": rmpad_seq}, batch_size=[2])

        # Verify that chunking the TensorDict works
        td_chunks = rmpad_batch.chunk(2)  # should work now
        assert len(td_chunks) == 2

    @staticmethod
    def _jagged(kind):
        # 6 rows of lengths 3, 5, 2, 4, 1, 6
        lengths = (3, 5, 2, 4, 1, 6)
        if kind == "ragged_dim_1":
            return torch.nested.nested_tensor(
                [torch.randn(n, 2) for n in lengths], layout=torch.jagged
            )
        if kind == "ragged_dim_2":
            # (B, 3, j, 2): the ragged dim is not next to the batch dim
            return torch.nested.nested_tensor(
                [torch.randn(3, n, 2) for n in lengths], layout=torch.jagged
            )
        # with holes: the rows do not cover the values
        return torch.nested.nested_tensor_from_jagged(
            torch.randn(40, 2),
            offsets=torch.tensor([0, 5, 12, 15, 22, 30, 33]),
            lengths=torch.tensor(lengths),
        )

    @staticmethod
    def _check_jagged(result, rows):
        assert result.layout is torch.jagged
        got = result.unbind()
        assert len(got) == len(rows)
        for g, r in zip(got, rows):
            assert torch.equal(g, r)
        if rows:
            seqlens = [r.shape[result._ragged_idx - 1] for r in rows]
            assert result._maybe_max_seqlen == max(seqlens)
            assert result._maybe_min_seqlen == min(seqlens)

    @pytest.mark.parametrize("kind", ["ragged_dim_1", "ragged_dim_2", "holes"])
    @pytest.mark.parametrize(
        "index",
        [
            slice(1, 4),
            slice(-3, None),
            slice(4, 1),
            slice(None, None, 2),
            slice(1, 6, 3),
            torch.tensor([5, 0, 0]),
            torch.tensor([], dtype=torch.long),
            [1, 3],
            torch.tensor([True, False, True, False, False, True]),
            torch.tensor(3),
            -1,
        ],
    )
    def test_index_jagged(self, kind, index):
        nt = self._jagged(kind)
        rows = nt.unbind()
        td = TensorDict(
            ids=nt,
            x=torch.arange(6),
            sub=TensorDict(ids=nt, batch_size=[6]),
            batch_size=[6],
        )
        result = td[index]
        selected = torch.arange(6)[index]
        assert result.batch_size == selected.shape
        assert (result["x"] == selected).all()
        if not selected.ndim:
            assert torch.equal(result["ids"], rows[selected])
            return
        selected = selected.tolist()
        self._check_jagged(result["ids"], [rows[i] for i in selected])
        self._check_jagged(result["sub", "ids"], [rows[i] for i in selected])

    @pytest.mark.parametrize("kind", ["ragged_dim_1", "ragged_dim_2", "holes"])
    def test_split_cat_jagged(self, kind):
        nt = self._jagged(kind)
        rows = nt.unbind()
        td = TensorDict(ids=nt, sub=TensorDict(ids=nt, batch_size=[6]), batch_size=[6])
        for pieces in (
            td.split(4),
            td.split([1, 0, 5]),
            torch.split(td, 2),
            td.chunk(4),
            td.tensor_split([1, 3]),
            td.unbind(0),
        ):
            start = 0
            for piece in pieces:
                if not piece.batch_dims:
                    assert torch.equal(piece["ids"], rows[start])
                    start += 1
                    continue
                end = start + piece.batch_size[0]
                self._check_jagged(piece["ids"], rows[start:end])
                self._check_jagged(piece["sub", "ids"], rows[start:end])
                start = end
            assert start == 6

        # A slice of step 1 and a split share the values of the tensordict
        def storage(nt):
            return nt.values().untyped_storage().data_ptr()

        assert storage(td[1:3]["ids"]) == storage(nt)
        assert storage(td.split(2)[1]["ids"]) == storage(nt)
        assert storage(td[::2]["ids"]) != storage(nt)

        result = torch.cat([td, td[:2], td[torch.tensor([3, 1])]])
        expected = [*rows, *rows[:2], rows[3], rows[1]]
        assert result.batch_size == (10,)
        self._check_jagged(result["ids"], expected)
        self._check_jagged(result["sub", "ids"], expected)

    @pytest.mark.parametrize("holes", [False, True])
    @pytest.mark.parametrize("dtype", [torch.int64, torch.int32])
    def test_jagged_shared_offsets(self, holes, dtype):
        # Leaves that share offsets, as token ids and their attention mask do,
        # share them after the op too: pointwise ops between them still work.
        offsets = torch.tensor([0, 3, 8, 10, 14], dtype=dtype)
        lengths = torch.tensor([3, 4, 2, 4], dtype=dtype) if holes else None

        def jagged():
            return torch.nested.nested_tensor_from_jagged(
                torch.randn(14), offsets, lengths
            )

        td = TensorDict(
            a=jagged(),
            b=jagged(),
            sub=TensorDict(c=jagged(), batch_size=[4]),
            batch_size=[4],
        )
        for result in (
            td[1:3],
            td[::2],
            td[torch.tensor([2, 0])],
            td[torch.tensor([True, False, True, True])],
            td.split(3)[1],
            td.chunk(2)[0],
            torch.cat([td, td[1:3]]),
        ):
            total = result["a"] + result["b"] + result["sub", "c"]
            assert total.shape[0] == result.batch_size[0]
            assert result["a"].offsets() is result["b"].offsets()
            assert result["a"].offsets() is result["sub", "c"].offsets()
            assert result["a"].offsets().dtype == dtype

    @pytest.mark.parametrize("offsets", [[0, 3, 5], [2, 5, 7]])
    def test_cat_jagged_offsets_not_spanning_values(self, offsets):
        # offsets that do not span the values leave holes, as lengths do
        nt = torch.nested.nested_tensor_from_jagged(
            torch.arange(10.0), offsets=torch.tensor(offsets)
        )
        td = TensorDict(a=nt, batch_size=[2])
        rows = [
            nt.values()[offsets[0] : offsets[1]],
            nt.values()[offsets[1] : offsets[2]],
        ]
        self._check_jagged(torch.cat([td, td])["a"], rows * 2)

    def test_jagged_grad(self):
        values = torch.randn(14, 2, requires_grad=True)
        nt = torch.nested.nested_tensor_from_jagged(
            values, offsets=torch.tensor([0, 3, 8, 10, 14])
        )
        td = TensorDict(ids=nt, batch_size=[4])
        loss = (
            td[torch.tensor([3, 0])]["ids"].values().sum() * 2
            + td[1:3]["ids"].values().sum()
            + torch.cat([td, td])["ids"].values().sum()
            + td.split(3)[1]["ids"].values().sum()
        )
        loss.backward()
        # rows 0 and 3 are indexed (2) and concatenated twice (2), row 3 is split (1);
        # rows 1 and 2 are sliced (1) and concatenated twice (2)
        expected = torch.tensor([4.0] * 3 + [3.0] * 7 + [5.0] * 4)
        assert (values.grad == expected[:, None]).all()

    def test_stack_jagged_raises(self):
        td = TensorDict(ids=self._jagged("ragged_dim_1"), batch_size=[6])
        with pytest.raises(RuntimeError, match="second ragged dim"):
            torch.stack([td, td])
        # a lazy stack keeps the tensordicts apart
        stacked = lazy_stack([td, td])
        assert stacked[:, 1:3].batch_size == (2, 2)
        assert stacked[1, torch.tensor([0, 2])]["ids"].offsets().tolist() == [0, 3, 5]

    def test_index_past_batch_dims_jagged_raises(self):
        # #3232: an index past the batch dims that reaches the ragged dim of a
        # jagged leaf raised an AttributeError from the nested int, and raises
        # an IndexError again, as before #3206
        for kind in ("ragged_dim_1", "ragged_dim_2"):
            td = TensorDict(ids=self._jagged(kind), batch_size=[6])
            for index in [(0, 0), (slice(1, 3), 0), (0, 0, 0)]:
                if kind == "ragged_dim_2" and len(index) == 2:
                    # the dim after the batch dim is not ragged here
                    continue
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    with pytest.raises(IndexError):
                        td[index]
        # a tensor or list index on the ragged dim still indexes the leaves
        leaf = self._jagged("ragged_dim_1")
        td = TensorDict(ids=leaf, batch_size=[6])
        for idx in (torch.tensor([2, 0]), [0, 2]):
            with pytest.warns(FutureWarning, match="past the batch dims"):
                result = td[1, idx]
            torch.testing.assert_close(result["ids"], leaf[1][idx])

    @pytest.mark.parametrize("recurse", [True, False])
    def test_clone_empty(self, recurse):
        td = TensorDict()
        assert td.clone(recurse=recurse) is not None
        td = TensorDict(device="cpu")
        assert td.clone(recurse=recurse) is not None
        td = TensorDict(batch_size=[2])
        assert td.clone(recurse=recurse) is not None
        td = TensorDict(device="cpu", batch_size=[2])
        assert td.clone(recurse=recurse) is not None

    @pytest.mark.parametrize(
        "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
    )
    @pytest.mark.parametrize("device", get_available_devices())
    def test_clone_device_keeps_negative_zero(self, dtype, device):
        # #3581: the clone of a tensordict that has a device turned -0.0 into 0.0
        x = torch.tensor([-0.0, 0.0, 1.0], dtype=dtype, device=device)

        @tensorclass
        class Data:
            x: torch.Tensor

        batch_size = [x.shape[0]]
        td = TensorDict({"x": x}, batch_size=batch_size, device=device)
        nested = TensorDict(
            {"n": {"m": {"x": x}}}, batch_size=batch_size, device=device
        )
        tc = Data(x=x, batch_size=batch_size, device=device)
        # bool leaves are cloned one by one, next to floating leaves of any dtype
        floats = TensorDict(
            {"x": x, "f64": x.double(), "bool": x > 0},
            batch_size=batch_size,
            device=device,
        )
        for clone in (
            td.clone()["x"],
            floats.clone()["x"],
            deepcopy(td)["x"],
            torch.clone(td)["x"],
            td.to(device).clone()["x"],
            nested.clone()["n", "m", "x"],
            tc.clone().x,
        ):
            assert clone is not x
            assert clone.dtype == dtype
            assert torch.signbit(clone).tolist() == [True, False, False]
            assert (clone == x).all()

    @pytest.mark.parametrize("device", get_available_devices())
    def test_clone_device_mixed_dtypes(self, device):
        # #3581: next to floating leaves, integer, complex and bool leaves are
        # cloned as before
        source = {
            "f32": torch.tensor([-0.0, 0.0, 1.0]),
            "f64": torch.tensor([0.0, -0.0, 2.0], dtype=torch.float64),
            "c64": torch.tensor([1 + 2j, 0j, -3 - 4j]),
            "bool": torch.tensor([True, False, True]),
            "n": {"f32": torch.tensor([[-0.0], [0.0], [3.0]])},
        }
        for dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            info = torch.iinfo(dtype)
            source[str(dtype)] = torch.tensor([info.min, 0, info.max], dtype=dtype)
        td = TensorDict(source, batch_size=[3], device=device, names=["time"])
        clone = td.clone()
        assert type(clone) is TensorDict
        assert clone.device == td.device
        assert clone.batch_size == td.batch_size
        assert clone.names == ["time"]
        assert not clone.is_locked
        assert list(clone.keys(True, True)) == list(td.keys(True, True))
        for key, value in td.items(True, True):
            cloned = clone[key]
            assert type(cloned) is torch.Tensor
            assert cloned is not value
            assert cloned.dtype == value.dtype
            assert cloned.device == value.device
            assert cloned.shape == value.shape
            assert (cloned == value).all()
        # the clone does not share memory with its source
        clone["f32"].fill_(7)
        clone["torch.int64"].fill_(7)
        clone["n", "f32"].fill_(7)
        assert td["f32"].tolist() == [-0.0, 0.0, 1.0]
        assert td["torch.int64"][1] == 0
        assert td["n", "f32"][2] == 3

    @pytest.mark.parametrize("device", get_available_devices())
    def test_clone_device_requires_grad(self, device):
        # #3581: a leaf that requires grad is cloned as before, with .clone()
        leaf = torch.tensor([-0.0, 0.0, 1.0], device=device, requires_grad=True)
        td = TensorDict(
            {"leaf": leaf, "plain": torch.arange(3.0)}, batch_size=[3], device=device
        )
        clone = td.clone()
        assert clone["leaf"].requires_grad
        assert type(clone["leaf"].grad_fn).__name__ == "CloneBackward0"
        assert torch.signbit(clone["leaf"]).tolist() == [True, False, False]
        assert not clone["plain"].requires_grad
        (grad,) = torch.autograd.grad(clone["leaf"].sum(), leaf)
        assert (grad == 1).all()

    @pytest.mark.parametrize(
        "dtype",
        [
            torch.uint16,
            torch.uint32,
            torch.uint64,
            torch.float8_e4m3fn,
            torch.float8_e4m3fnuz,
            torch.float8_e5m2,
            torch.float8_e5m2fnuz,
            torch.float8_e8m0fnu,
            torch.float4_e2m1fn_x2,
            torch.bits1x8,
            torch.bits2x4,
            torch.bits4x2,
            torch.bits8,
            torch.bits16,
        ],
    )
    @pytest.mark.parametrize("device", get_available_devices())
    def test_clone_device_dtypes_without_add(self, dtype, device):
        # #3818: the clone of a tensordict that has a device raised
        # NotImplementedError for a leaf of a dtype that torch cannot add to
        int_dtype = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[
            dtype.itemsize
        ]
        bits = torch.arange(6, dtype=int_dtype, device=device)
        x = bits.view(dtype)
        f32 = torch.tensor([-0.0, 0.0, 1.0, 2.0, 3.0, 4.0], device=device)

        @tensorclass
        class Data:
            x: torch.Tensor

        def make():
            return TensorDict(x=x, f32=f32, batch_size=[6], device=device)

        nested = TensorDict(n=make(), batch_size=[6], device=device)
        stack = lazy_stack([make(), make()])
        tc = Data(x=x, batch_size=[6], device=device)
        for clone in (
            make().clone(),
            deepcopy(make()),
            torch.clone(make()),
            nested.clone()["n"],
            stack.clone()[1],
        ):
            assert clone.device == torch.device(device)
            assert clone["x"] is not x
            assert clone["x"].dtype == dtype
            assert clone["x"].data_ptr() != x.data_ptr()
            assert torch.equal(clone["x"].view(int_dtype), bits)
            # the floating leaf is cloned as without the other leaf (#3581)
            assert torch.signbit(clone["f32"]).tolist()[:2] == [True, False]
        tc_clone = tc.clone()
        assert tc_clone.x.dtype == dtype
        assert torch.equal(tc_clone.x.view(int_dtype), bits)

    @pytest.mark.parametrize("others", [False, True])
    @pytest.mark.parametrize(
        "kind",
        ["nested", "coo", "csr", "csc", "bsr", "bsc", "qtensor", "qchannel", "mkldnn"],
    )
    def test_clone_device_layouts_without_add(self, kind, others):
        # #4149: the clone of a tensordict that has a device raised for a nested,
        # sparse, quantized, or MKL-DNN leaf
        eye = torch.eye(4)
        with warnings.catch_warnings():
            # torch warns that these kinds are in beta, unchecked, or deprecated
            warnings.filterwarnings("ignore", category=UserWarning)
            if kind == "nested":
                x = torch.nested.nested_tensor([torch.ones(2), torch.ones(3)])
            elif kind == "coo":
                # not coalesced: the index 0 is there twice
                x = torch.sparse_coo_tensor([[0, 0, 2]], [1.0, 2.0, 3.0], (4,))
            elif kind == "mkldnn":
                if not torch.backends.mkldnn.is_available():
                    pytest.skip("this torch has no MKL-DNN")
                x = eye.to_mkldnn()
            elif kind in ("qtensor", "qchannel"):
                if set(torch.backends.quantized.supported_engines) <= {"none"}:
                    pytest.skip("this torch has no quantization")
                if kind == "qtensor":
                    x = torch.quantize_per_tensor(eye, 0.1, 3, torch.qint8)
                else:
                    scales = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float64)
                    zeros = torch.zeros(4, dtype=torch.long)
                    x = torch.quantize_per_channel(eye, scales, zeros, 0, torch.qint8)
            else:
                blocks = {"blocksize": (2, 2)} if kind.startswith("b") else {}
                x = getattr(eye, f"to_sparse_{kind}")(**blocks)

        def parts(value):
            # the plain tensors that hold the data of value
            if kind == "nested":
                return value.unbind()
            if kind == "coo":
                return value._indices(), value._values()
            if kind in ("csr", "bsr"):
                return value.crow_indices(), value.col_indices(), value.values()
            if kind in ("csc", "bsc"):
                return value.ccol_indices(), value.row_indices(), value.values()
            if kind == "mkldnn":
                return (value.to_dense(),)
            return (value.int_repr(),)

        @tensorclass
        class Data:
            x: torch.Tensor

        def make():
            td = TensorDict(x=x, device="cpu")
            if others:
                td["f32"] = torch.tensor([-0.0, 1.0])
                td["i64"] = torch.arange(3)
            return td

        for clone in (
            make().clone(),
            make().lock_().clone(),
            deepcopy(make()),
            TensorDict(n=make(), device="cpu").clone()["n"],
            lazy_stack([make(), make()]).clone()[1],
            Data(x=x, device="cpu").clone(),
        ):
            assert clone.device == torch.device("cpu")
            assert not clone.is_locked
            value = clone.get("x")
            assert value is not x
            assert value.dtype == x.dtype
            assert value.layout == x.layout
            assert value.is_nested == x.is_nested
            for part, source in zip(parts(value), parts(x)):
                assert torch.equal(part, source)
                # the clone does not share memory with its source
                assert part.data_ptr() != source.data_ptr()
            if kind == "coo":
                assert not value.is_coalesced()
            elif kind == "qtensor":
                assert (value.q_scale(), value.q_zero_point()) == (0.1, 3)
            elif kind == "qchannel":
                assert torch.equal(value.q_per_channel_scales(), scales)
            if kind in ("qtensor", "qchannel"):
                # int_repr() returns a copy
                assert value.data_ptr() != x.data_ptr()
            if others and not is_tensorclass(clone):
                assert torch.signbit(clone["f32"]).tolist() == [True, False]
                assert clone["i64"].tolist() == [0, 1, 2]

    def test_clone_device_out_of_memory(self):
        # #4149: if torch runs out of memory, clone() does not try again
        td = TensorDict(x=torch.ones(3), device="cpu")
        error = torch.OutOfMemoryError("simulated")
        with (
            mock.patch.object(torch, "_foreach_add", side_effect=error),
            mock.patch.object(torch.Tensor, "clone") as clone,
            pytest.raises(torch.OutOfMemoryError, match="simulated"),
        ):
            td.clone()
        clone.assert_not_called()

    def test_clone_device_jit_trace(self, monkeypatch):
        # #4149: under torch.jit.trace the clone still raises: the failed add
        # drops the state of the trace, so a trace that goes on crashes Python.
        # The newest torch has no torch.jit.trace: patch the test for it.
        td = TensorDict(x=torch.eye(3).to_sparse(), device="cpu")
        assert td.clone()["x"].is_sparse
        monkeypatch.setattr(tensordict_base, "_is_jit_tracing", lambda: True)
        with pytest.raises(RuntimeError, match="sparse"):
            td.clone()
        # a clone that needs no second try works
        td = TensorDict(x=torch.ones(3), device="cpu")
        assert torch.equal(td.clone()["x"], td["x"])

    @pytest.mark.skipif(
        is_npu_available(), reason="torch.nested_tensor is not adapted on NPU currently"
    )
    @pytest.mark.filterwarnings("error")
    @pytest.mark.parametrize("device", [None, *get_available_devices()])
    @pytest.mark.parametrize("num_threads", [0, 1, 2, 8])
    @pytest.mark.parametrize("use_file", [False, True])
    @pytest.mark.parametrize(
        "nested,hetdtype",
        [[False, False], [False, True], ["NJT", True]],
    )
    def test_consolidate(self, device, use_file, tmpdir, num_threads, nested, hetdtype):
        if not nested:
            a = torch.zeros((2,))
            c = torch.ones((2,), dtype=torch.float16 if hetdtype else torch.float32)
            g = torch.full(
                (2, 3), 2, dtype=torch.float64 if hetdtype else torch.float32
            )
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                layout = torch.jagged
                a = torch.nested.nested_tensor(
                    [
                        torch.zeros((1,), device=device),
                        torch.zeros((2,), device=device),
                    ],
                    layout=layout,
                )
                c = torch.nested.nested_tensor(
                    [
                        torch.ones(
                            (1,),
                            device=device,
                            dtype=torch.float16 if hetdtype else torch.float32,
                        ),
                        torch.ones(
                            (2,),
                            device=device,
                            dtype=torch.float16 if hetdtype else torch.float32,
                        ),
                    ],
                    layout=layout,
                )
                g0 = torch.full(
                    (1, 3), 2, dtype=torch.float64 if hetdtype else torch.float32
                )
                g1 = torch.full(
                    (2, 3), 2, dtype=torch.float64 if hetdtype else torch.float32
                )
                g = torch.nested.nested_tensor([g0, g1], layout=layout)

        td = TensorDict(
            {
                "a": a,
                "b": {"c": c},
                "d": "a string!",
                ("e", "f", "g"): g,
            },
            device=device,
            batch_size=[2],
        )
        if not use_file:
            td_c = td.consolidate(num_threads=num_threads, metadata=bool(nested))
            assert td_c.device == device
        else:
            filename = Path(tmpdir) / "file.mmap"
            td_c = td.consolidate(filename=filename, num_threads=num_threads)
            assert td_c.device == torch.device("cpu")
            if not nested:
                assert (TensorDict.from_consolidated(filename) == td_c).all()
            else:
                assert all(
                    (_td0 == _td1).all()
                    for (_td0, _td1) in zip(
                        TensorDict.from_consolidated(filename).unbind(0), td_c.unbind(0)
                    )
                )

        # TODO: This does NOT work because of the float16 which screws up the offsets.
        #  to replicate this issue, comment out the try/except within consolidate
        # values = td_c.values(True, True, is_leaf=_NESTED_TENSORS_AS_LISTS)
        # data_ptr = torch.tensor([t.untyped_storage().data_ptr() for t in values])
        # assert data_ptr.unique().numel() == 1
        assert hasattr(td_c, "_consolidated")
        if not nested:
            assert (td.to(td_c.device) == td_c).all(), td_c.to_dict()
        else:
            assert all(
                (_td == _td_c).all()
                for (_td, _td_c) in zip(td.to(td_c.device).unbind(0), td_c.unbind(0))
            ), td_c.to_dict()

        assert td_c["d"] == "a string!"
        storage = td_c._consolidated["storage"]
        storage *= 0
        if not nested:
            assert (td.to(td_c.device) != td_c).any(), td_c.to_dict()
        elif nested == "NJT":
            assert (td_c["e", "f", "g"].offsets() == 0).all()
            assert (td_c["e", "f", "g"].values() == 0).all()
        else:
            assert (td_c["a"].values() == 0).all()
            assert (td_c["e", "f", "g"].values() == 0).all()

        filename = Path(tmpdir) / "file.pkl"
        if not nested:
            torch.save(td, filename)
            assert (td == torch.load(filename, weights_only=False)).all(), (
                td_c.to_dict()
            )
        else:
            pass
            # wait for https://github.com/pytorch/pytorch/issues/129366 to be resolved
            # assert all(
            #     (_td == _td_c).all()
            #     for (_td, _td_c) in zip(td.unbind(0), torch.load(filename).unbind(0))
            # ), td_c.to_dict()

        td_c = td.consolidate()
        torch.save(td_c, filename)
        if not nested:
            assert (td == torch.load(filename, weights_only=False)).all(), (
                td_c.to_dict()
            )
        else:
            assert all(
                (_td == _td_c).all()
                for (_td, _td_c) in zip(
                    td.unbind(0), torch.load(filename, weights_only=False).unbind(0)
                )
            ), td_c.to_dict()

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("num_threads", [0, 2])
    def test_consolidate_non_contiguous(self, device, num_threads):
        transposed = (
            torch.arange(24, dtype=torch.float32, device=device)
            .reshape(2, 3, 4)
            .transpose(0, 1)
        )
        strided = torch.arange(48, dtype=torch.int64, device=device).reshape(3, 4, 4)[
            ..., ::2
        ]
        with pytest.raises(RuntimeError):
            transposed.view(-1)
        assert strided.stride(-1) == 2

        td = TensorDict(
            {"transposed": transposed, "strided": strided},
            batch_size=[],
            device=device,
        )
        td_c = td.consolidate(num_threads=num_threads)

        for key, expected in td.items():
            actual = td_c[key]
            assert torch.equal(actual, expected)
            assert actual.shape == expected.shape
            assert actual.dtype == expected.dtype

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("num_threads", [0, 2])
    @pytest.mark.parametrize("view_kind", ["conjugate", "negative", "strided"])
    def test_consolidate_view_bits(self, device, num_threads, view_kind):
        # #3434: consolidate raised on contiguous conjugate and negative views,
        # which cannot be viewed as bytes; a strided conjugate view worked.
        # A CPU source with a CUDA device and threads takes the per-leaf copy
        # path.
        if view_kind == "conjugate":
            tensor = torch.tensor([1 + 2j, 3 - 1j]).conj()
        elif view_kind == "negative":
            tensor = torch._neg_view(torch.arange(3.0))
        else:
            tensor = torch.tensor([[1 + 2j, 3 - 1j], [2j, 4]]).t().conj()
        td = TensorDict(x=tensor, y=torch.arange(2))
        td_c = td.consolidate(device=device, num_threads=num_threads)
        td_p = pickle.loads(pickle.dumps(td_c))
        for out in (td_c, td_p):
            assert out["x"].tolist() == tensor.tolist()
            assert not out["x"].is_conj()
            assert not out["x"].is_neg()
            assert torch.equal(out["y"].cpu(), td["y"])

    @pytest.mark.parametrize("num_threads", [0, 2])
    def test_consolidate_column_slice(self, num_threads):
        # x[:, :1] has strides (4, 1) and reshape(-1) returns a stride-4
        # view of it, which cannot be viewed as bytes
        x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        td = TensorDict(
            {
                "column": x[:, :1],
                "strided": x[:, ::2],
                "transposed": x.t()[:3],
                "expanded": torch.ones(()).expand(3, 1),
            },
            batch_size=[3],
        )
        td_c = td.consolidate(num_threads=num_threads)
        td_p = pickle.loads(pickle.dumps(td_c))

        for key, expected in td.items():
            assert torch.equal(td_c[key], expected)
            assert torch.equal(td_p[key], expected)

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("num_threads", [0, 2])
    def test_consolidate_one_element_strided(self, device, num_threads):
        # x[:, 0] of a (1, 5) tensor counts as contiguous, but view(-1) keeps
        # its stride of 5, which cannot be viewed as bytes. A CPU source with
        # a CUDA device and threads takes the per-leaf copy path.
        x = torch.arange(5, dtype=torch.float32).reshape(1, 5)
        td = TensorDict(column=x[:, 0], other=torch.randn(2), batch_size=[])
        td_c = td.consolidate(device=device, num_threads=num_threads)
        for key, expected in td.items():
            assert torch.equal(td_c[key].cpu(), expected)

    @pytest.mark.parametrize("device", get_available_devices())
    def test_consolidate_non_contiguous_requires_grad(self, device):
        base = torch.arange(24, dtype=torch.float32, device=device, requires_grad=True)
        transposed = base.reshape(2, 3, 4).transpose(0, 1)

        td = TensorDict({"value": transposed}, batch_size=[], device=device)
        actual = td.consolidate()["value"]

        assert torch.equal(actual, transposed)
        assert not actual.requires_grad
        transposed.sum().backward()
        assert torch.equal(base.grad, torch.ones_like(base))

    @pytest.mark.parametrize("num_threads", [0, 2, 4])
    @pytest.mark.parametrize(
        "dtype",
        [
            torch.float32,
            torch.float16,
            torch.int32,
            torch.int16,
            torch.uint8,
            torch.bool,
            torch.float64,
            torch.complex64,
        ],
    )
    def test_consolidate_padding(self, dtype, num_threads, tmp_path):
        # #3571: each leaf takes a multiple of 8 bytes of the storage: its
        # bytes, then zeros. Leaves of 0 to 8 elements need every pad length
        # that the dtype can need.
        td = TensorDict(
            {f"key{n}": torch.arange(1, n + 1).to(dtype) for n in range(9)},
            batch_size=[],
        )
        td["nested", "leaf"] = torch.arange(1, 4).to(dtype)
        leaves = list(td.values(True, True))
        expected = torch.cat(
            [
                piece
                for leaf in leaves
                for piece in (
                    leaf.view(torch.uint8),
                    torch.zeros(-leaf.nbytes % 8, dtype=torch.uint8),
                )
            ]
        )
        td_c = td.consolidate(num_threads=num_threads)
        assert torch.equal(td_c._consolidated["storage"], expected)
        td_f = td.consolidate(filename=tmp_path / "td.bin", num_threads=num_threads)
        assert torch.equal(td_f._consolidated["storage"], expected)
        for out in (
            td_c,
            td_f,
            pickle.loads(pickle.dumps(td_c)),
            TensorDict.from_consolidated(tmp_path / "td.bin"),
        ):
            assert list(out.keys(True, True)) == list(td.keys(True, True))
            for actual, leaf in zip(out.values(True, True), leaves, strict=True):
                assert actual.dtype == leaf.dtype
                assert torch.equal(actual, leaf)

    @pytest.mark.parametrize("num_threads", [0, 2])
    @pytest.mark.parametrize("use_buffer", [False, True])
    def test_consolidate_complex128(self, num_threads, use_buffer, tmp_path):
        # #3946: the byte view of a complex128 leaf must start at a multiple
        # of 16, even when the leaves before it take 24 bytes.
        a = torch.arange(3)
        c = torch.tensor([1 + 2j, 3 + 4j], dtype=torch.complex128)
        td = TensorDict(a=a, nested={"c": c}, d=c + 1)
        expected = torch.cat(
            [
                a.view(torch.uint8),
                torch.zeros(8, dtype=torch.uint8),
                c.view(torch.uint8),
                (c + 1).view(torch.uint8),
            ]
        )
        path = tmp_path / "td.bin"
        saved = td.consolidate(
            filename=path, num_threads=num_threads, use_buffer=use_buffer
        )
        shared = td.consolidate(
            share_memory=True, inplace=True, num_threads=num_threads
        )
        assert shared is td
        for out in (shared, saved, TensorDict.from_consolidated(path)):
            assert torch.equal(out._consolidated["storage"], expected)
            assert torch.equal(out["a"], a)
            assert torch.equal(out["nested", "c"], c)
            assert torch.equal(out["d"], c + 1)

    def test_consolidate_complex128_lazy_stack(self):
        c = torch.tensor([1 + 2j], dtype=torch.complex128)
        points = lazy_stack([_LazyStackPoint(x=c), _LazyStackPoint(x=c + 1)])
        td = TensorDict(a=torch.ones(1, dtype=torch.uint8), points=points)
        out = td.consolidate()
        assert torch.equal(out["points"][0].x, c)
        assert torch.equal(out["points"][1].x, c + 1)

    @pytest.mark.parametrize("num_threads", [0, 2])
    def test_consolidate_complex128_njt(self, num_threads):
        values = torch.tensor([1 + 2j, 3 + 4j, 5 + 6j], dtype=torch.complex128)
        njt = torch.nested.nested_tensor_from_jagged(
            values, offsets=torch.tensor([0, 1, 3])
        )
        td = TensorDict(a=torch.arange(3), njt=njt)
        out = td.consolidate(num_threads=num_threads)
        assert torch.equal(out["njt"].values(), values)
        assert torch.equal(out["njt"].offsets(), njt.offsets())

    @pytest.mark.parametrize("num_threads", [0, 2, 4])
    @pytest.mark.parametrize("batch", [32, 33])
    def test_consolidate_padding_single_copy(self, batch, num_threads):
        # #3571: a leaf whose size in bytes is not a multiple of 8 was
        # concatenated with its padding into a new tensor, then copied into
        # the storage: two copies of the leaf. Every byte must go through
        # torch.cat once.
        td = TensorDict(
            {
                "obs": torch.randn(batch, 3),
                "reward": torch.randn(batch, 1),
                "done": torch.zeros(batch, 1, dtype=torch.bool),
                "nested": {"action": torch.randn(batch, dtype=torch.float16)},
            },
            batch_size=[batch],
        )
        cat = torch.cat
        cat_bytes = []

        def counting_cat(tensors, *args, **kwargs):
            cat_bytes.append(sum(tensor.nbytes for tensor in tensors))
            return cat(tensors, *args, **kwargs)

        with mock.patch.object(torch, "cat", counting_cat):
            td_c = td.consolidate(num_threads=num_threads)
        assert sum(cat_bytes) == td_c._consolidated["storage"].numel()
        assert (td_c == td).all()

    @pytest.mark.parametrize("num_threads", [0, 2])
    @pytest.mark.parametrize(
        "view,clones",
        [
            ("slice", 0),
            ("row", 0),
            ("unbind", 0),
            ("split", 0),
            ("row of rows", 0),
            ("step", 3),
            ("column", 1),
        ],
    )
    def test_consolidate_offset_view_single_copy(self, view, clones, num_threads):
        # #3592: a contiguous leaf that does not start at the beginning of
        # its storage, such as a leaf of td[1:] or of a row of a batch, was
        # cloned before it was copied into the storage: two copies of the
        # leaf. It can be viewed as bytes as it is. A leaf that is not
        # contiguous, or whose last stride is not 1, is still cloned.
        td = TensorDict(
            {
                "obs": torch.randn(6, 3),
                "done": torch.zeros(6, 1, dtype=torch.bool),
                "nested": {"action": torch.arange(6)},
            },
            batch_size=[6],
        )
        if view == "slice":
            source = td[1:]
        elif view == "row":
            source = td[3]
        elif view == "unbind":
            source = td.unbind(0)[2]
        elif view == "split":
            source = td.split(2)[1]
        elif view == "row of rows":
            source = td.unflatten(0, (3, 2))[1][1]
        elif view == "step":
            source = td[1::2]
        else:
            source = TensorDict(column=td["obs"][:, 1:2], batch_size=[6])
        expected = source.clone()
        assert all(leaf.storage_offset() for leaf in source.values(True, True))
        clone = torch.Tensor.clone
        calls = []

        def counting_clone(tensor, *args, **kwargs):
            calls.append(tensor.shape)
            return clone(tensor, *args, **kwargs)

        with mock.patch.object(torch.Tensor, "clone", counting_clone):
            td_c = source.consolidate(num_threads=num_threads)
        assert len(calls) == clones
        assert (td_c == expected).all()
        assert td_c.batch_size == expected.batch_size
        # the result does not share memory with the source
        td_c._consolidated["storage"].zero_()
        assert (source == expected).all()

    @pytest.mark.parametrize("num_threads", [2, 4])
    @pytest.mark.parametrize("share_memory", [False, True])
    @pytest.mark.parametrize("view", ["padding", "slice", "row"])
    def test_consolidate_return_early_source_reuse(
        self, view, share_memory, num_threads
    ):
        # #3571, #3592: with return_early=True the workers copy after
        # consolidate has returned, so a leaf that needs padding or that has
        # a storage offset keeps its copy on the calling thread: a caller
        # that reuses its buffers before it calls result() gets the values
        # of the call. The workers are held busy until the buffers are
        # rewritten, so that no copy can start before.
        if view == "padding":
            buffers = [torch.ones(3), torch.ones(5, dtype=torch.int32)]
            source = TensorDict(a=buffers[0], nested={"b": buffers[1]})
        else:
            buffers = [torch.ones(8, 2), torch.ones(8, 2, dtype=torch.int64)]
            td = TensorDict(a=buffers[0], nested={"b": buffers[1]}, batch_size=[8])
            source = td[4:] if view == "slice" else td.unbind(0)[2]
        expected = source.clone()
        executor = tensordict.utils._get_shared_executor(num_threads)
        release = threading.Event()
        started = [threading.Event() for _ in range(num_threads)]

        def hold(event):
            event.set()
            release.wait()

        for event in started:
            executor.submit(hold, event)
        try:
            for event in started:
                assert event.wait(60)
            future = source.consolidate(
                num_threads=num_threads, return_early=True, share_memory=share_memory
            )
            for buffer in buffers:
                buffer.fill_(-1)
        finally:
            release.set()
        td_c = future.result()
        assert (td_c == expected).all()
        assert (source == -1).all()

    @pytest.mark.parametrize("use_file", [False, True])
    def test_consolidate_many_leaves_num_threads(self, use_file, tmpdir):
        # Exercises the chunked multithreaded copy path with enough leaves
        # to get several leaves per chunk, mixed dtypes (padding) and a
        # nested tensordict structure.
        dtypes = [torch.float32, torch.float16, torch.uint8, torch.float64]
        td = TensorDict(
            {
                f"key{i}": torch.full((i % 7 + 1,), i, dtype=dtypes[i % len(dtypes)])
                for i in range(50)
            },
            batch_size=[],
        )
        td["nested"] = TensorDict(
            {"a": torch.randn(3), "b": torch.arange(11, dtype=torch.int32)},
            batch_size=[],
        )
        if use_file:
            td_ref = td.consolidate(filename=Path(tmpdir) / "ref.td", num_threads=0)
            td_c = td.consolidate(filename=Path(tmpdir) / "threaded.td", num_threads=4)
        else:
            td_ref = td.consolidate(num_threads=0)
            td_c = td.consolidate(num_threads=4)
        assert (td_c == td).all()
        assert (td_ref._consolidated["storage"] == td_c._consolidated["storage"]).all()
        for key, val in td.items(True, True):
            assert td_c[key].dtype == val.dtype

    @pytest.mark.parametrize("use_file", [False, True])
    def test_consolidate_return_early(self, use_file, tmpdir):
        td = TensorDict(
            {
                f"key{i}": torch.full((i % 5 + 1,), i, dtype=torch.float32)
                for i in range(20)
            },
            batch_size=[],
        )
        td["nested"] = TensorDict({"a": torch.randn(3)}, batch_size=[])
        td["string"] = "a string!"
        kwargs = {"filename": Path(tmpdir) / "file.td"} if use_file else {}
        future = td.consolidate(num_threads=4, return_early=True, **kwargs)
        assert isinstance(future, TensorDictFuture)
        td_c = future.result()
        assert td_c.is_consolidated()
        assert (td_c == td).all()
        assert td_c["string"] == "a string!"

        with pytest.raises(NotImplementedError, match="use_buffer"):
            td.consolidate(
                filename=Path(tmpdir) / "file2.td",
                num_threads=4,
                return_early=True,
                use_buffer=True,
            )
        with pytest.raises(NotImplementedError, match="non_blocking"):
            td.consolidate(num_threads=4, return_early=True, non_blocking=True)

    @pytest.mark.parametrize("return_early", [False, True])
    @pytest.mark.parametrize("lazy", [False, True])
    def test_consolidate_return_early_raise_waits(self, return_early, lazy):
        # #3863: an inplace consolidate with return_early=True that raised on
        # the calling thread left its copies running, so the entries it had
        # replaced still read wrong values after the error
        seven = torch.full((10**6,), 7.0)
        for _ in range(5):
            if lazy:
                a = TensorDict(a=seven.clone())
                td = lazy_stack([a, TensorDict(a=seven.clone()).lock_()])
            else:
                a = td = TensorDict(
                    a=seven.clone(),
                    nested=TensorDict(b=torch.ones(3)).lock_(),
                    z=torch.zeros(3),
                )
            with pytest.raises(RuntimeError, match="locked"):
                td.consolidate(inplace=True, num_threads=2, return_early=return_early)
            assert torch.equal(a["a"], seven)

    @pytest.mark.parametrize(
        "call", ["consolidate", "to", "pickle", "from_consolidated"]
    )
    def test_consolidate_frees_buffer_without_gc(self, call, tmp_path):
        # #3563: a reference cycle kept the buffer of a consolidated tensordict
        # alive until the garbage collector ran
        td = TensorDict(a=torch.zeros(3), b={"c": torch.ones(2, dtype=torch.int64)})
        consolidated = td.consolidate(metadata=True)
        data = pickle.dumps(consolidated)
        path = tmp_path / "td.bin"
        td.consolidate(filename=path)
        # drop the cycles that the calls above leave without the fix
        gc.collect()
        gc.disable()
        try:
            if call == "consolidate":
                result = td.consolidate()
            elif call == "to":
                result = consolidated.to("cpu")
                # the result shares the storage of its source
                del consolidated
            elif call == "pickle":
                result = pickle.loads(data)
            else:
                result = TensorDict.from_consolidated(path)
            assert (result == td).all()
            ref = StorageWeakRef(result._consolidated["storage"].untyped_storage())
            assert not ref.expired()
            del result
            assert ref.expired()
        finally:
            gc.enable()

    @pytest.mark.parametrize("kind", ["njt", "tensorclass", "lazy_stack"])
    def test_consolidate_recursive_entries(self, kind, tmp_path):
        # #3563: consolidate(), to(device), unpickling and from_consolidated()
        # each drop a function that calls itself on nested tensors and nested
        # tensordicts once they are done with it
        if kind == "njt":
            njt = torch.nested.nested_tensor(
                [torch.arange(3.0), torch.arange(5.0)], layout=torch.jagged
            )
            source = TensorDict(
                njt=njt, x=torch.arange(4.0), n={"y": torch.ones(2, dtype=torch.int64)}
            )
        elif kind == "tensorclass":
            source = TensorDict(
                a=torch.arange(2.0),
                tc=_AppendMemmapRows(x=torch.arange(6.0).view(2, 3), label="a label"),
            )
        else:
            source = lazy_stack(
                [
                    TensorDict(a=torch.zeros(3), n={"b": torch.ones(1)}),
                    TensorDict(a=torch.ones(3), n={"b": torch.zeros(1)}),
                ]
            )

        def check(result):
            assert type(result) is type(source)
            assert result.is_consolidated()
            assert result.bytes() == source.bytes()
            expected = source
            if kind == "njt":
                assert [t.tolist() for t in result["njt"].unbind()] == [
                    [0.0, 1.0, 2.0],
                    [0.0, 1.0, 2.0, 3.0, 4.0],
                ]
                result, expected = result.exclude("njt"), source.exclude("njt")
            elif kind == "tensorclass":
                assert type(result["tc"]) is _AppendMemmapRows
                assert result["tc"].label == "a label"
            assert (result == expected).all()

        for kwargs in ({}, {"metadata": True}, {"num_threads": 2}):
            consolidated = source.consolidate(**kwargs)
            check(consolidated)
            check(consolidated.to("cpu"))
            if kind != "tensorclass":
                # with threads, a nested tensorclass comes back as a TensorDict
                check(consolidated.to("cpu", num_threads=2))
            check(pickle.loads(pickle.dumps(consolidated)))
        path = tmp_path / "td.bin"
        check(source.consolidate(filename=path))
        check(TensorDict.from_consolidated(path))

    @pytest.mark.parametrize(
        "value",
        [
            lambda: TensorDict(h=torch.arange(2), w=torch.ones(2), batch_size=[2]),
            lambda: _LazyStackPoint(x=torch.arange(2.0), batch_size=[2]),
            lambda: lazy_stack([TensorDict(h=torch.full((2,), n)) for n in (1, 2)]),
            lambda: NonTensorStack("small", "large"),
        ],
        ids=["tensordict", "tensorclass", "lazy_stack", "strings"],
    )
    def test_consolidate_entry_named_size(self, value, tmp_path):
        # #3616: each way back dropped the entry, without an error
        td = TensorDict(a=torch.ones(2), size=value(), batch_size=[2])
        td = TensorDict(nested=td, size=value(), batch_size=[2])
        path = tmp_path / "td.bin"
        td.consolidate(filename=path)
        torch.save(td.consolidate(), tmp_path / "td.pt")
        for result in (
            pickle.loads(pickle.dumps(td.consolidate())),
            torch.load(tmp_path / "td.pt", weights_only=False),
            TensorDict.from_consolidated(path),
        ):
            for key in ("size", ("nested", "size")):
                assert type(result.get(key)) is type(td.get(key))
            assert (result == td).all()

    @staticmethod
    def _quantized_tensor():
        with warnings.catch_warnings():
            # recent torch releases warn that quantized tensors are deprecated
            warnings.filterwarnings(
                "ignore",
                "torch.quantize_per_tensor, torch.quantize_per_channel",
                UserWarning,
            )
            return torch.quantize_per_tensor(torch.arange(4.0), 0.1, 0, torch.quint8)

    @staticmethod
    def _quantized_holder(holder, q):
        # a tensordict that holds q, and the key of q in the error message
        if holder == "top":
            return TensorDict(x=q), "'x'"
        if holder == "after_plain":
            return TensorDict(a=torch.zeros(3), x=q), "'x'"
        if holder == "nested":
            return TensorDict(n={"x": q}), "('n', 'x')"
        if holder == "lazy_stack":
            return lazy_stack([TensorDict(x=q), TensorDict(x=q)]), "('0', 'x')"
        if holder == "tensorclass":
            return TensorDict(tc=_LazyStackPoint(x=q)), "('tc', 'x')"
        njt = torch.nested.nested_tensor([q, q], layout=torch.jagged)
        return TensorDict(x=njt), "'x'"

    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {"metadata": True},
            {"num_threads": 2},
            {"num_threads": 2, "return_early": True},
            {"inplace": True},
            {"filename": True},
            {"filename": True, "num_threads": 2},
            {"filename": True, "use_buffer": True},
        ],
        ids=[
            "default",
            "metadata",
            "threads",
            "return_early",
            "inplace",
            "filename",
            "filename_threads",
            "filename_buffer",
        ],
    )
    @pytest.mark.parametrize(
        "holder",
        ["top", "after_plain", "nested", "lazy_stack", "tensorclass", "nested_tensor"],
    )
    def test_consolidate_quantized_raises(self, holder, kwargs, tmp_path):
        # #3716: consolidate() ended the process with a segmentation fault
        # when a leaf was a quantized tensor, because torch crashes when the
        # bytes of such a tensor are copied. It raises instead, before it
        # copies a leaf or touches the file. With a plain leaf copied first
        # (after_plain), some of the calls raised a NotImplementedError of
        # torch's instead.
        q = self._quantized_tensor()
        td, key = self._quantized_holder(holder, q)
        kwargs = dict(kwargs)
        path = tmp_path / "td.bin"
        TensorDict(a=torch.arange(3.0)).consolidate(filename=path)
        saved = path.read_bytes()
        if kwargs.pop("filename", False):
            kwargs["filename"] = path
        message = (
            f"Quantized tensors cannot be consolidated yet, but {key} is one. "
            "Store its int_repr() or dequantize() instead."
        )
        with pytest.raises(NotImplementedError, match=f"^{re.escape(message)}$"):
            td.consolidate(**kwargs)
        assert path.read_bytes() == saved
        assert not td.is_consolidated()
        assert not td.is_locked
        if holder == "top":
            assert td["x"] is q
        assert q.is_quantized
        assert q.int_repr().tolist() == [0, 10, 20, 30]

    @pytest.mark.parametrize("return_early", [False, True])
    @pytest.mark.parametrize(
        "holder",
        ["top", "after_plain", "nested", "lazy_stack", "tensorclass", "nested_tensor"],
    )
    def test_consolidate_quantized_meta(self, holder, return_early):
        # #3716: no bytes are copied into a meta storage, so with
        # device="meta" a quantized leaf keeps the result it had: with worker
        # threads, a meta leaf of dtype quint8; without them (one leaf and
        # return_early=False), torch's NotImplementedError
        q = self._quantized_tensor()
        td, _ = self._quantized_holder(holder, q)
        kwargs = {"device": "meta", "num_threads": 2, "return_early": return_early}
        if holder in ("top", "nested", "tensorclass") and not return_early:
            with pytest.raises(NotImplementedError) as excinfo:
                td.consolidate(**kwargs)
            assert "Quantized tensors cannot be consolidated" not in str(excinfo.value)
            return
        result = td.consolidate(**kwargs)
        if return_early:
            result = result.result()
        assert result.is_consolidated()
        if holder == "lazy_stack":
            result = result.tensordicts[0]
        key = {"nested": ("n", "x"), "tensorclass": ("tc", "x")}.get(holder, "x")
        leaf = result.get(key)
        assert leaf.dtype == torch.quint8
        assert leaf.device.type == "meta"
        if holder == "nested_tensor":
            assert leaf.is_nested
        else:
            assert leaf.shape == q.shape

    @pytest.mark.parametrize(
        "case",
        [
            "device",
            "num_threads",
            "device_filename",
            "unbatched",
            "buffer_early",
            "metadata",
        ],
    )
    def test_consolidate_quantized_other_error(self, case, tmp_path):
        # #3716: a call that raises for another reason before the file is
        # touched keeps that exception when a leaf is quantized too
        q = self._quantized_tensor()
        td = TensorDict(x=q)
        path = tmp_path / "td.bin"
        TensorDict(a=torch.arange(3.0)).consolidate(filename=path)
        saved = path.read_bytes()
        if case == "device":
            # the text is torch's: only the type is pinned
            kwargs, error, message = {"device": "nonsense"}, RuntimeError, ""
        elif case == "num_threads":
            # the text is Python's: only the type is pinned
            kwargs, error, message = {"num_threads": "2"}, TypeError, ""
        elif case == "device_filename":
            kwargs, error = {"filename": path, "device": "meta"}, RuntimeError
            message = "device and filename are mutually exclusive arguments."
        elif case == "unbatched":
            td["u"] = tensordict.UnbatchedTensor(torch.zeros(5))
            kwargs, error = {"filename": path}, NotImplementedError
            message = "UnbatchedTensor entries cannot be consolidated yet, but 'u'"
        elif case == "buffer_early":
            kwargs = {
                "filename": path,
                "use_buffer": True,
                "num_threads": 2,
                "return_early": True,
            }
            error = NotImplementedError
            message = "return_early=True is not supported with use_buffer=True"
        else:
            td["o"] = NonTensorData(object())
            kwargs, error = {"filename": path}, RuntimeError
            message = "Failed to convert the metadata to json"
        with pytest.raises(error, match=f"^{re.escape(message)}") as excinfo:
            td.consolidate(**kwargs)
        assert type(excinfo.value) is error
        assert path.read_bytes() == saved
        assert not td.is_consolidated()
        assert not td.is_locked

    @pytest.mark.parametrize("num_threads", [0, 2])
    def test_consolidate_quantized_values(self, num_threads, tmp_path):
        # #3716: the integer and the float values of a quantized tensor, which
        # the error names, consolidate as any other leaf
        q = self._quantized_tensor()
        td = TensorDict(i=q.int_repr(), f=q.dequantize(), a=torch.zeros(3))
        path = tmp_path / "td.bin"
        for td_c in (
            td.consolidate(num_threads=num_threads),
            td.consolidate(filename=path, num_threads=num_threads),
            TensorDict.from_consolidated(path),
        ):
            assert td_c.is_consolidated()
            assert td_c["i"].dtype == torch.uint8
            assert td_c["i"].tolist() == [0, 10, 20, 30]
            assert td_c["f"].dtype == torch.float32
            assert_allclose_td(td_c, td)

    def test_consolidate_threads_after_closure_drop(self):
        # #3563: the worker threads are done with the functions that
        # consolidate() and to(device) drop before these return
        td = TensorDict(
            {f"key{i}": torch.full((i % 5 + 1,), float(i)) for i in range(20)}
        )
        td["nested"] = TensorDict(a=torch.arange(3), s="a string!")
        for _ in range(3):
            consolidated = td.consolidate(num_threads=2)
            assert (consolidated == td).all()
            future = td.consolidate(num_threads=2, return_early=True)
            assert isinstance(future, TensorDictFuture)
            assert (future.result() == td).all()
            moved = consolidated.to("cpu", num_threads=2)
            assert moved.is_consolidated()
            assert (moved == td).all()
            assert moved["nested", "s"] == "a string!"

    def test_consolidate_pin_memory_consolidated(self, monkeypatch, tmpdir):
        # consolidate(pin_memory=True) copies a consolidated tensordict whose
        # storage is not pinned into a pinned buffer (#3116)
        td = TensorDict(a=torch.zeros(3), b={"c": torch.ones(3)}).consolidate()
        if not torch.accelerator.is_available():
            # Without an accelerator there is no pinned memory: self is
            # returned, as before
            assert td.consolidate(pin_memory=True) is td
        pin_memory_args = []
        empty = torch.empty

        def recording_empty(*args, pin_memory=False, **kwargs):
            pin_memory_args.append(pin_memory)
            return empty(*args, **kwargs)

        monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
        monkeypatch.setattr(torch, "empty", recording_empty)
        out = td.consolidate(pin_memory=True)
        assert out is not td
        assert pin_memory_args == [True]
        assert out.is_consolidated()
        assert (out == td).all()
        # Without pin_memory, with inplace=True, return_early=True, an
        # accelerator device or a filename, self is still returned
        assert td.consolidate() is td
        assert td.consolidate(pin_memory=True, inplace=True) is td
        assert td.consolidate(pin_memory=True, num_threads=2, return_early=True) is td
        with pytest.warns(FutureWarning, match="ignores device='cuda'"):
            assert td.consolidate(pin_memory=True, device="cuda") is td
        filename = Path(tmpdir) / "file.td"
        td_file = td.contiguous().consolidate(filename=filename)
        assert td_file.consolidate(filename=filename, pin_memory=True) is td_file
        # A pinned storage is returned as is
        monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
        assert td.consolidate(pin_memory=True) is td

    def test_consolidate_consolidated_ignored_args_warn(self, tmpdir):
        # An already consolidated tensordict returns self and ignores device,
        # share_memory and another filename: it warns about them, and announces
        # that device and share_memory are honoured from TensorDict 0.17 (#3116)
        td = TensorDict(a=torch.zeros(3), b={"c": torch.ones(3)}).consolidate()
        with pytest.warns(
            FutureWarning, match="ignores device='meta'.*TensorDict 0.17"
        ):
            assert td.consolidate(device="meta") is td
        with pytest.warns(FutureWarning, match="ignores share_memory=True"):
            assert td.consolidate(share_memory=True) is td
        filename = Path(tmpdir) / "file.td"
        td_file = td.contiguous().consolidate(filename=filename)
        other = Path(tmpdir) / "other.td"
        with pytest.warns(UserWarning, match="writes nothing.*consolidated into"):
            assert td_file.consolidate(filename=other) is td_file
        assert not other.exists()
        # A loaded tensordict has no file of its own
        loaded = TensorDict.from_consolidated(filename)
        with pytest.warns(UserWarning, match="writes nothing.*no file of its own"):
            assert loaded.consolidate(filename=filename) is loaded
        # The arguments that match the storage do not warn (warnings raise in
        # this module), and an invalid device is ignored as before
        shared = td.contiguous().consolidate(share_memory=True)
        assert td.consolidate(device="cpu") is td
        assert td.consolidate(device="cpu:0") is td
        assert td.consolidate(device="not-a-device") is td
        assert shared.consolidate(share_memory=True) is shared
        assert td_file.consolidate(filename=filename, share_memory=True) is td_file
        assert td_file.consolidate(share_memory=True) is td_file

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_consolidate_pin_memory_consolidated_cuda(self):
        td = TensorDict(a=torch.zeros(3), b={"c": torch.ones(3)}).consolidate()
        assert not td._consolidated["storage"].is_pinned()
        out = td.consolidate(pin_memory=True)
        assert out is not td
        assert out._consolidated["storage"].is_pinned()
        assert out["b", "c"].is_pinned()
        assert (out == td).all()
        assert out.consolidate(pin_memory=True) is out

    @pytest.mark.skipif(
        not torch.cuda.is_available() and not is_npu_available(),
        reason="no cuda or npu device detected",
    )
    def test_consolidate_to_device(self):
        td = TensorDict(
            {
                "a": torch.arange(3).expand(1, 3).clone(),
                "b": {"c": torch.arange(3, dtype=torch.double).expand(1, 3).clone()},
                "d": "a string!",
            },
            device="cpu",
            batch_size=[1, 3],
        )
        td_c = td.consolidate()
        assert td_c.device == torch.device("cpu")
        td_c_device = td_c.to(f"{cur_device}:0")
        assert td_c_device.device == torch.device(f"{cur_device}:0")
        assert td_c_device.is_consolidated()
        dataptrs = set()
        for tensor in td_c_device.values(True, True, is_leaf=_NESTED_TENSORS_AS_LISTS):
            assert tensor.device == torch.device(f"{cur_device}:0")
            dataptrs.add(tensor.untyped_storage().data_ptr())
        assert (td_c_device.cpu() == td).all()
        assert td_c_device["d"] == "a string!"
        assert len(dataptrs) == 1

    @pytest.mark.parametrize("non_blocking", [None, False, True])
    @pytest.mark.parametrize("storage_device", [None, "meta"])
    def test_consolidate_to_meta(self, storage_device, non_blocking):
        # Meta tensors hold no data, so a meta target or storage needs no sync.
        td = TensorDict(
            {"a": torch.zeros(3), "b": {"c": torch.ones(3, 2)}}, batch_size=[3]
        )
        td_c = td.consolidate(device=storage_device)
        td_meta = td_c.to("meta", non_blocking=non_blocking)
        assert td_meta.device == torch.device("meta")
        assert td_meta.is_consolidated()
        assert td_meta.is_locked
        assert td_meta["a"].device.type == "meta"
        assert td_meta["b", "c"].device.type == "meta"
        assert td_meta["b", "c"].shape == (3, 2)

    @pytest.mark.parametrize("lazy", [False, True])
    @pytest.mark.parametrize("device", ["meta", f"{cur_device}:0"])
    def test_consolidate_to_inplace(self, device, lazy):
        # to(device, inplace=True) moves a consolidated tensordict, which is
        # locked, and keeps it consolidated and locked (#2325)
        if device.startswith("cpu"):
            pytest.skip("no cuda or npu device detected")
        td = TensorDict(
            {"a": torch.zeros(3), "b": {"c": torch.ones(3, 2)}, "d": "a string!"},
            batch_size=[3],
        )
        if lazy:
            td = LazyStackedTensorDict(*td.unbind(0))
        td = td.consolidate(metadata=True)
        result = td.to(device, inplace=True)
        assert result is td
        assert td.device == torch.device(device)
        assert td.is_consolidated()
        assert td.is_locked
        assert td["b"].is_locked
        storage = td._consolidated["storage"]
        assert storage.device == torch.device(device)
        # A lazy stack's values are stacked copies: check the leaves of the
        # stacked tensordicts, which are views of the storage
        for sub_td in td.tensordicts if lazy else [td]:
            for value in sub_td.values(True, True):
                assert value.device == torch.device(device)
                assert value.untyped_storage().data_ptr() == storage.data_ptr()
        assert td["b", "c"].shape == (3, 2)
        assert td[0]["d"] == "a string!"
        if device != "meta":
            assert (td["b", "c"] == 1).all()

    @pytest.mark.parametrize("num_threads", [1, 4])
    @pytest.mark.parametrize("lazy", [False, True])
    @pytest.mark.parametrize("device", ["cpu", "meta"])
    def test_consolidate_to_inplace_num_threads(self, device, lazy, num_threads):
        # #3645: with num_threads, to(device, inplace=True) of a consolidated
        # tensordict raised and left it unlocked. It gives the result of the
        # call without threads. The tensordict has no device, so "cpu" is a
        # change of device too.
        def make():
            td = TensorDict(
                {
                    "a": torch.arange(3.0),
                    "b": {"c": torch.ones(3, 2)},
                    "d": "a string!",
                },
                batch_size=[3],
            )
            if lazy:
                td = LazyStackedTensorDict(*td.unbind(0))
            return td.consolidate(metadata=True)

        ref = make().to(device, inplace=True)
        td = make()
        result = td.to(device, inplace=True, num_threads=num_threads)
        assert result is td
        assert td.device == ref.device == torch.device(device)
        assert td["b"].device == torch.device(device)
        assert td.is_consolidated()
        assert td.is_locked
        assert td["b"].is_locked
        storage = td._consolidated["storage"]
        assert storage.device == torch.device(device)
        assert list(td.keys(True, True)) == list(ref.keys(True, True))
        for sub_td in td.tensordicts if lazy else [td]:
            for value in sub_td.values(True, True):
                assert value.device == torch.device(device)
                assert value.untyped_storage().data_ptr() == storage.data_ptr()
        assert td[0]["d"] == "a string!"
        if device != "meta":
            assert (td == ref).all()

    @pytest.mark.parametrize("num_threads", [1, 4])
    def test_consolidate_to_inplace_num_threads_all_or_nothing(self, num_threads):
        # #3645: a consolidated tensordict that the call cannot move (it holds
        # a lazy stack of tensorclasses) is not left with a device that its
        # leaves are not on
        @tensorclass
        class Point:
            x: torch.Tensor

        td = TensorDict(
            {
                "a": torch.arange(2.0),
                "l": lazy_stack([Point(x=torch.zeros(3)), Point(x=torch.ones(3))]),
            },
            batch_size=[2],
        ).consolidate()
        try:
            td.to("meta", inplace=True, num_threads=num_threads)
        except (RuntimeError, ValueError):
            pass
        devices = {
            leaf.device
            for member in (td.select("a"), *td["l"].tensordicts)
            for leaf in member.values(True, True)
        }
        assert len(devices) == 1
        assert td.device is None or td.device == devices.pop()

    @staticmethod
    def _td_with_lazy_stack_of_tensorclasses():
        points = lazy_stack(
            [_LazyStackPoint(x=torch.zeros(3)), _LazyStackPoint(x=torch.ones(3))]
        )
        return TensorDict(
            a=torch.arange(2.0), points=points, z=torch.ones(2), batch_size=[2]
        )

    @pytest.mark.parametrize("num_threads", [None, 1, 4])
    @pytest.mark.parametrize("target", ["meta", torch.float64])
    def test_to_inplace_lazy_stack_of_tensorclasses(self, target, num_threads):
        # #3684: to(device or dtype, inplace=True) raised when an entry was a
        # lazy stack of tensorclasses, after it had cast the entries before
        # the stack. It gives the result of the call without inplace.
        td = self._td_with_lazy_stack_of_tensorclasses()
        ref = self._td_with_lazy_stack_of_tensorclasses().to(
            target, num_threads=num_threads
        )
        result = td.to(target, inplace=True, num_threads=num_threads)
        assert result is td
        assert td.device == ref.device
        assert not td.is_locked
        points = td["points"]
        assert type(points) is _LazyStackPoint
        assert type(points._tensordict) is LazyStackedTensorDict
        assert points.device == ref["points"].device
        leaves = [td["a"], points[0].x, points[1].x, td["z"]]
        ref_leaves = [ref["a"], ref["points"][0].x, ref["points"][1].x, ref["z"]]
        for leaf, ref_leaf in zip(leaves, ref_leaves, strict=True):
            assert leaf.device == ref_leaf.device
            assert leaf.dtype == ref_leaf.dtype
            assert leaf.shape == ref_leaf.shape
            if target != "meta":
                assert (leaf == ref_leaf).all()

    @pytest.mark.parametrize("device", ["cpu", "meta"])
    def test_consolidate_to_inplace_lazy_stack_of_tensorclasses(self, device):
        # #3684: the consolidated tensordict was also left unlocked and no
        # longer consolidated. The tensordict has no device, so "cpu" is a
        # change of device too.
        td = self._td_with_lazy_stack_of_tensorclasses().consolidate()
        result = td.to(device, inplace=True)
        assert result is td
        assert td.device == torch.device(device)
        assert td.is_consolidated()
        assert td.is_locked
        points = td["points"]
        assert type(points) is _LazyStackPoint
        assert points.is_locked
        storage = td._consolidated["storage"]
        assert storage.device == torch.device(device)
        leaves = (td["a"], points[0].x, points[1].x, td["z"])
        for leaf, value in zip(leaves, (torch.arange(2.0), 0, 1, 1), strict=True):
            assert leaf.device == torch.device(device)
            assert leaf.untyped_storage().data_ptr() == storage.data_ptr()
            if device != "meta":
                assert (leaf == value).all()
        assert points[1].x.shape == (3,)

    def test_consolidate_inplace_lazy_stack_of_tensorclasses(self):
        # #3684: consolidate(inplace=True) raised for the same tensordict
        td = self._td_with_lazy_stack_of_tensorclasses()
        result = td.consolidate(inplace=True)
        assert result is td
        assert td.is_consolidated()
        assert td.is_locked
        points = td["points"]
        assert type(points) is _LazyStackPoint
        storage = td._consolidated["storage"]
        leaves = (td["a"], points[0].x, points[1].x, td["z"])
        for leaf, value in zip(leaves, (torch.arange(2.0), 0, 1, 1), strict=True):
            assert leaf.untyped_storage().data_ptr() == storage.data_ptr()
            assert (leaf == value).all()

    @pytest.mark.parametrize("call", ["apply", "named_apply", "_fast_apply"])
    def test_apply_out_self_lazy_stack_of_tensorclasses(self, call):
        # #3684: apply(fn, out=td), the walk that the in-place to runs, raised
        # for the same tensordict after it had written the entries before the
        # stack. It gives the result of the call on a lazy stack of
        # TensorDicts with the same data.
        def run(td):
            if call == "named_apply":
                return td.named_apply(lambda name, x: x + 1, out=td)
            return getattr(td, call)(lambda x: x + 1, out=td)

        td = self._td_with_lazy_stack_of_tensorclasses()
        twin = td.clone()
        twin["points"] = lazy_stack(
            [TensorDict(x=torch.zeros(3)), TensorDict(x=torch.ones(3))]
        )
        assert run(td) is td
        assert run(twin) is twin
        points = td["points"]
        assert type(points) is _LazyStackPoint
        assert type(points._tensordict) is LazyStackedTensorDict
        assert (td["a"] == twin["a"]).all()
        assert (td["a"] == torch.tensor([1.0, 2.0])).all()
        assert (td["z"] == 2).all()
        for i in range(2):
            assert (points[i].x == twin["points"][i]["x"]).all()
            assert (points[i].x == i + 1).all()

    def test_apply_out_lazy_stack_of_tensorclasses_still_raises(self):
        # #3684: the calls that keep raising as they did, with the lazy stack
        # of tensorclasses in out left as it was
        def fn(x):
            return x + 1

        match = "out must be a LazyStackedTensorDict"
        td = self._td_with_lazy_stack_of_tensorclasses()
        points = td["points"]
        # a tensorclass that is not over a lazy stack
        dense = torch.stack([points[0], points[1]])
        with pytest.raises(ValueError, match=match):
            points.apply(fn, out=dense)
        assert (dense.x == torch.tensor([[0.0], [1.0]])).all()
        # a tensorclass class, which has no _tensordict
        with pytest.raises(ValueError, match=match):
            points.apply(fn, out=_LazyStackPoint)
        # another tensordict as out, a copy included
        for call in ("apply", "_fast_apply"):
            out = td.clone()
            with pytest.raises(ValueError, match=match):
                getattr(td, call)(fn, out=out)
            assert type(out["points"]) is _LazyStackPoint
            assert (out["points"][0].x == 0).all()
            assert (out["points"][1].x == 1).all()
        # a lazy stack of tensorclasses with fewer members
        short = lazy_stack([_LazyStackPoint(x=torch.zeros(3))])
        with pytest.raises(ValueError, match=match):
            points.apply(fn, out=short)
        assert (short[0].x == 0).all()
        # the walk with threads, which returns a tensorclass without its class
        out = td.clone()
        with pytest.raises(ValueError, match=match):
            td._fast_apply(fn, out=out, num_threads=2)
        assert type(out["points"]) is _LazyStackPoint
        assert (out["points"][1].x == 1).all()

    def test_apply_out_lazy_stack_of_tensorclasses_locked(self):
        # #3684: a locked out raises as it does for a lazy stack of TensorDicts
        points = self._td_with_lazy_stack_of_tensorclasses().consolidate()["points"]
        with pytest.raises(RuntimeError, match="Cannot modify locked TensorDict"):
            points.apply(lambda x: x + 1, out=points)
        assert (points[1].x == 1).all()

    @pytest.mark.parametrize("num_threads", [1, 4])
    def test_consolidate_to_inplace_num_threads_keeps_tensorclass(self, num_threads):
        # #3684: with num_threads, a consolidated tensordict that holds a lazy
        # stack of tensorclasses is not moved, and the stack keeps its class
        td = self._td_with_lazy_stack_of_tensorclasses().consolidate()
        try:
            td.to("meta", inplace=True, num_threads=num_threads)
        except (RuntimeError, ValueError):
            pass
        assert type(td["points"]) is _LazyStackPoint
        assert type(td["points"][0]) is _LazyStackPoint

    @pytest.mark.parametrize("device", ["cpu", "meta"])
    @pytest.mark.parametrize(
        "layout",
        [
            "entry",
            "nested",
            "tensorclass",
            "tensorclass_members",
            "nested_members",
            "consolidated",
        ],
    )
    def test_to_inplace_ragged_lazy_stack(self, layout, device):
        # #3701: to(device, inplace=True) raised "Failed to stack tensors"
        # when the tensordict held a lazy stack whose members differ in
        # shape, and left td.device on the new device with no leaf moved. The
        # tensordict has no device, so "cpu" is a change of device too.
        if layout == "tensorclass_members":
            members = [
                _LazyStackPoint(x=torch.zeros(3)),
                _LazyStackPoint(x=torch.ones(4)),
            ]
        elif layout == "nested_members":
            members = [
                TensorDict(x=torch.zeros(3), n=TensorDict(y=torch.zeros(5)), t="a"),
                TensorDict(x=torch.ones(4), n=TensorDict(y=torch.ones(6)), t="b"),
            ]
        else:
            members = [TensorDict(x=torch.zeros(3)), TensorDict(x=torch.ones(4))]
        stack = lazy_stack(members)
        if layout == "nested":
            stack = TensorDict(held=stack, batch_size=[2])
        elif layout == "tensorclass":
            stack = _LazyStackHolder(held=stack, batch_size=[2])
        td = TensorDict(a=torch.arange(2.0), s=stack, batch_size=[2])
        if layout == "consolidated":
            td = td.consolidate()
        result = td.to(device, inplace=True)
        device = torch.device(device)
        assert result is td
        assert td.device == device
        assert td["a"].device == device
        assert td.is_locked == (layout == "consolidated")
        assert td.is_consolidated() == (layout == "consolidated")
        stack = td["s"]
        assert stack.device == device
        if layout == "nested":
            stack = stack["held"]
        elif layout == "tensorclass":
            assert type(stack) is _LazyStackHolder
            stack = stack.held
        elif layout == "tensorclass_members":
            assert type(stack) is _LazyStackPoint
            stack = stack._tensordict
        assert type(stack) is LazyStackedTensorDict
        for i, member in enumerate(stack.tensordicts):
            assert member.device == device
            leaves = [member["x"]]
            if layout == "nested_members":
                assert member["n"].device == device
                assert member["t"] == "ab"[i]
                leaves.append(member["n", "y"])
            for leaf, length in zip(leaves, (3 + i, 5 + i), strict=False):
                assert leaf.device == device
                assert leaf.shape == (length,)
                if device.type != "meta":
                    assert (leaf == i).all()

    @pytest.mark.parametrize("device", ["cpu", "meta"])
    def test_to_inplace_lazy_stack_unbatched_does_not_warn(self, device):
        # #3701: this call returned, with a UserWarning that the walk over
        # the nested tensordicts raised when it read the stacked entry:
        # "Stacking UnbatchedTensors with different data storage. Only the
        # first element's data will be kept". The call stacks nothing, and
        # each member keeps its own data.
        members = [
            TensorDict(
                u=tensordict.UnbatchedTensor(torch.full((5,), float(i))),
                x=torch.zeros(3),
            )
            for i in range(2)
        ]
        td = TensorDict(a=torch.zeros(2), s=lazy_stack(members), batch_size=[2])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = td.to(device, inplace=True)
        device = torch.device(device)
        assert result is td
        assert td.device == device
        assert td["a"].device == device
        for i, member in enumerate(td["s"].tensordicts):
            assert member.device == device
            assert member["x"].device == device
            unbatched = member.get("u")
            assert type(unbatched) is tensordict.UnbatchedTensor
            assert unbatched.device == device
            assert unbatched.data.device == device
            if device.type != "meta":
                assert (unbatched.data == i).all()

    def test_to_inplace_non_tensor_stack_and_params_keep_device(self):
        # #3701: the entries whose device the in-place to does not set are
        # left as they were
        td = TensorDict(
            a=torch.zeros(2),
            nt=NonTensorStack("a", "b"),
            p=TensorDictParams(TensorDict(b=torch.zeros(2), batch_size=[2])),
            batch_size=[2],
        )
        params = td["p"]
        assert td.to("meta", inplace=True) is td
        assert td.device == torch.device("meta")
        assert td["a"].device == torch.device("meta")
        assert type(td.get("nt")) is NonTensorStack
        assert td.get("nt").device is None
        assert td["nt"] == ["a", "b"]
        assert td["p"] is params
        assert params.device is None

    def test_to_inplace_ragged_lazy_stack_typed_root(self):
        # #3701: a TypedTensorDict keeps its entries in a TensorDict, so the
        # in-place move of one that holds a lazy stack of different shapes
        # raised "Failed to stack tensors" too
        class Typed(TypedTensorDict):
            a: torch.Tensor
            s: TensorDictBase

        members = [TensorDict(x=torch.zeros(3)), TensorDict(x=torch.ones(4))]
        td = Typed(a=torch.zeros(2), s=lazy_stack(members), batch_size=[2])
        device = torch.device("meta")
        assert td.to(device, inplace=True) is td
        assert type(td) is Typed
        assert td.device == device
        assert td["a"].device == device
        stack = td["s"]
        assert type(stack) is LazyStackedTensorDict
        assert stack.device == device
        for member, length in zip(stack.tensordicts, (3, 4), strict=True):
            assert member.device == device
            assert member["x"].device == device
            assert member["x"].shape == (length,)

    @pytest.mark.parametrize("lengths", [(3, 4), (3, 3)])
    def test_to_inplace_locked_lazy_stack_raises_lock_error(self, lengths):
        # #3701: a locked lazy stack inside an unlocked tensordict cannot be
        # moved in place. With members of different shapes the call raised
        # "Failed to stack tensors"; it raises the error of the lock, as it
        # does for members of one shape, and leaves the locked stack alone.
        stack = lazy_stack([TensorDict(x=torch.full((n,), 1.0)) for n in lengths])
        td = TensorDict(a=torch.zeros(2), s=stack.lock_(), batch_size=[2])
        with pytest.raises(RuntimeError, match="Cannot modify locked TensorDict"):
            td.to("meta", inplace=True)
        assert td["s"] is stack
        assert stack.is_locked
        for member, length in zip(stack.tensordicts, lengths, strict=True):
            assert member["x"].device == torch.device("cpu")
            assert member["x"].shape == (length,)
            assert (member["x"] == 1).all()

    def test_consolidate_to_inplace_locked_raises(self):
        # A tensordict that the user locked keeps raising
        td = TensorDict(a=torch.zeros(3), batch_size=[3]).lock_()
        with pytest.raises(RuntimeError, match="Cannot modify locked TensorDict"):
            td.to("meta", inplace=True)

    def test_consolidate_to_no_device(self):
        # Without a device or dtype, to() returns the consolidated tensordict
        # itself, as for other tensordicts, and changes its batch size in place
        td = TensorDict(
            {"a": torch.zeros(3, 2), "b": {"c": torch.ones(3, 2, 4)}}, batch_size=[3]
        ).consolidate()
        assert td.to() is td
        assert td.to(non_blocking=True) is td
        with pytest.raises(RuntimeError, match="incompatible with the batch-size"):
            td.to(batch_size=[5])
        assert td.to(batch_size=[3, 2]) is td
        assert td.batch_size == (3, 2)
        assert td["b"].batch_size == (3, 2)
        assert td.is_consolidated()

    @pytest.mark.parametrize("consolidated", [False, True])
    def test_to_batch_size_same_device(self, consolidated):
        td = TensorDict(
            {"a": torch.zeros(2, 3), "b": {"c": torch.ones(2, 3, 4)}},
            batch_size=[2],
            device="cpu",
            names=["rows"],
        )
        if consolidated:
            td = td.consolidate()
        leaves = dict(td.items(True, True))
        with pytest.raises(RuntimeError, match="incompatible with the batch-size"):
            td.to("cpu", batch_size=[5])
        assert td.to("cpu", batch_size=[2, 3]) is td
        assert td.batch_size == (2, 3)
        assert td["b"].batch_size == (2, 3)
        assert td.names == ["rows", None]
        assert td.is_consolidated() == consolidated
        assert td.is_locked == consolidated
        for key, leaf in leaves.items():
            assert td[key] is leaf

    @pytest.mark.parametrize("batch_size", [[2], [2, 3], []])
    def test_consolidate_to_batch_size(self, batch_size):
        td = TensorDict(
            {"a": torch.zeros(2, 3), "b": {"c": torch.ones(2, 3, 4)}},
            batch_size=[2],
            device="cpu",
        ).consolidate()
        result = td.to("meta", batch_size=batch_size)
        assert result.batch_size == torch.Size(batch_size)
        assert result["b"].batch_size == torch.Size(
            [2, 3] if len(batch_size) > 1 else [2]
        )
        assert result.device == torch.device("meta")
        assert result["a"].shape == (2, 3)
        assert result["b", "c"].shape == (2, 3, 4)
        assert result.is_consolidated()
        assert result.is_locked
        assert result is not td
        assert td.batch_size == (2,)
        assert td["b"].batch_size == (2,)
        assert td.device == torch.device("cpu")

    def test_consolidate_to_batch_size_invalid(self):
        td = TensorDict(a=torch.zeros(2, 3), batch_size=[2]).consolidate()
        with pytest.raises(RuntimeError, match="incompatible with the batch-size"):
            td.to("meta", batch_size=[5])
        assert td.batch_size == (2,)

    @pytest.mark.parametrize("how", ["setter", "to", "to_cpu", "to_meta"])
    def test_consolidated_batch_size_names_serialized(self, how):
        # pickle and torch.save rebuild a consolidated tensordict from the
        # metadata of consolidate(), so the setters must update it
        td = TensorDict(
            a=torch.zeros(2, 3),
            b={"c": torch.ones(2, 3, 4)},
            d="a string",
            batch_size=[2],
            device="cpu",
        ).consolidate()
        if how == "setter":
            td.batch_size = [2, 3]
        elif how == "to":
            td = td.to(batch_size=[2, 3])
        elif how == "to_cpu":
            td = td.to("cpu", batch_size=[2, 3])
        else:
            td = td.to("meta", batch_size=[2, 3])
            metadata = td._consolidated["metadata"]
            assert metadata["cls_metadata"]["batch_size"] == [2, 3]
            assert metadata["b"]["cls_metadata"]["batch_size"] == [2, 3]
            assert metadata["non_tensors"]["d"][1] == [2, 3]
            return
        td.names = ["x", "y"]
        assert td.is_consolidated()
        buffer = io.BytesIO()
        torch.save(td, buffer)
        buffer.seek(0)
        for result in (
            pickle.loads(pickle.dumps(td)),
            torch.load(buffer, weights_only=False),
        ):
            assert result.batch_size == (2, 3)
            assert result["b"].batch_size == (2, 3)
            assert result.get("d").batch_size == (2, 3)
            assert result.names == ["x", "y"]
            assert result["b"].names == ["x", "y"]
            assert result.is_consolidated()

    @pytest.mark.parametrize(
        "kind",
        [
            "dense",
            "dense_inplace",
            pytest.param(
                "lazy",
                marks=pytest.mark.xfail(
                    strict=True,
                    raises=AssertionError,
                    reason="#3860: lazy stacks keep the old names in their copies",
                ),
            ),
            "tensorclass",
        ],
    )
    @pytest.mark.parametrize("op", ["rename_", "refine_names"])
    def test_consolidated_names_serialized(self, kind, op):
        # #3860: rename_ and refine_names left the names in the metadata of
        # consolidate() as they were, so pickle and torch.save gave back the
        # old names
        if kind == "lazy":
            td = LazyStackedTensorDict(
                *[
                    TensorDict(
                        a=torch.zeros(3),
                        b={"c": torch.zeros(3, 4)},
                        batch_size=[3],
                        device="cpu",
                    )
                    for _ in range(2)
                ],
                stack_dim=0,
            )
        elif kind == "tensorclass":
            td = _LazyStackPoint(x=torch.zeros(2, 3), batch_size=[2], device="cpu")
        else:
            td = TensorDict(
                a=torch.zeros(2, 3),
                b={"c": torch.zeros(2, 3, 4)},
                d="a string",
                batch_size=[2],
                device="cpu",
            )
        td = td.consolidate(inplace=kind == "dense_inplace")
        names = ["x", "y"][: td.batch_dims]
        getattr(td, op)(*names)
        assert td.names == names
        buffer = io.BytesIO()
        torch.save(td, buffer)
        buffer.seek(0)
        for result in (
            pickle.loads(pickle.dumps(td)),
            torch.load(buffer, weights_only=False),
        ):
            assert type(result) is type(td)
            assert result.names == names
            assert result.device == td.device
            if kind != "tensorclass":
                assert result["b"].names == td["b"].names

    @pytest.mark.parametrize("op", ["rename_", "refine_names"])
    def test_consolidated_names_record_mismatch(self, op):
        # #3860: after a member is popped by hand from the tensordicts of an
        # unpickled consolidated lazy stack, the record lists a member that is
        # gone: rename_ and refine_names leave it as it is and return
        td = LazyStackedTensorDict(
            *[
                TensorDict(
                    x=torch.zeros(2),
                    sub=TensorDict(y=torch.zeros(2), batch_size=[2]),
                    batch_size=[2],
                    device="cpu",
                )
                for _ in range(2)
            ],
            stack_dim=0,
        )
        td = pickle.loads(pickle.dumps(td.consolidate()))
        td.tensordicts.pop()
        assert getattr(td, op)("b", "c") is td
        assert td.names == ["b", "c"]

    @pytest.mark.parametrize("op", ["rename_", "refine_names"])
    def test_consolidated_names_dense_root_with_lazy_stack(self, op):
        # #3860: a raw edit of a lazy stack's tensordicts does not mark the
        # record stale, so rename_ and refine_names leave a record that holds
        # a lazy stack as it is: the copies stay as consistent as on main
        td = TensorDict(
            a=torch.zeros(2, 3),
            ls=LazyStackedTensorDict(
                *[TensorDict(x=torch.zeros(2), batch_size=[2]) for _ in range(3)],
                stack_dim=1,
            ),
            batch_size=[2],
            device="cpu",
        ).consolidate()
        assert getattr(td, op)("b") is td
        assert td.names == ["b"]
        for result in (pickle.loads(pickle.dumps(td)),):
            assert result.batch_size == td.batch_size
            assert result["ls"].batch_size == td["ls"].batch_size
            assert len(result["ls"].tensordicts) == 3
            result.apply(lambda x: x + 1)

    def test_consolidated_nested_batch_size_consolidate_again(self):
        td = TensorDict(
            a=torch.zeros(2, 3), b={"c": torch.ones(2, 3, 4)}, batch_size=[2]
        ).consolidate()
        td["b"].batch_size = [2, 3, 4]
        # consolidate() on a consolidated tensordict refreshes its metadata
        assert td.consolidate() is td
        assert pickle.loads(pickle.dumps(td))["b"].batch_size == (2, 3, 4)

    @pytest.mark.parametrize("use_buffer", [False, True])
    def test_consolidated_file_batch_size_names_consolidate_again(
        self, tmp_path, use_buffer
    ):
        # the file keeps the batch sizes and names of consolidate(filename=...):
        # calling it again with the same file writes the current ones
        filename = tmp_path / "td.bin"
        td = TensorDict(
            a=torch.zeros(2, 3), b={"c": torch.ones(2, 3, 4)}, batch_size=[2]
        ).consolidate(filename=filename, use_buffer=use_buffer)
        td.batch_size = [2, 3]
        td.names = ["x" * 100, "y"]
        td["b"].batch_size = [2, 3, 4]
        assert td.consolidate(filename=filename) is td
        loaded = TensorDict.from_consolidated(filename)
        assert loaded.batch_size == (2, 3)
        assert loaded.names == ["x" * 100, "y"]
        assert loaded["b"].batch_size == (2, 3, 4)
        assert (loaded == td).all()
        # a shorter metadata
        td.names = None
        td.batch_size = [2]
        assert td.consolidate(filename=str(filename)) is td
        loaded = TensorDict.from_consolidated(filename)
        assert loaded.batch_size == (2,)
        assert loaded.names == [None]
        assert (loaded == td).all()
        # another file name writes nothing
        with pytest.warns(UserWarning, match="writes nothing"):
            assert td.consolidate(filename=tmp_path / "other.bin") is td
        assert not (tmp_path / "other.bin").exists()
        # nor does a file that was replaced, or deleted
        os.remove(filename)
        td2 = TensorDict(z=torch.ones(2), batch_size=[2]).consolidate(filename=filename)
        td.batch_size = []
        with pytest.warns(UserWarning, match="writes nothing"):
            assert td.consolidate(filename=filename) is td
        loaded = TensorDict.from_consolidated(filename)
        assert loaded.batch_size == (2,)
        assert (loaded == td2).all()
        del td2, loaded
        os.remove(filename)
        with pytest.warns(UserWarning, match="writes nothing"):
            assert td.consolidate(filename=filename) is td
        assert not filename.exists()

    @pytest.mark.parametrize("use_buffer", [False, True])
    @pytest.mark.parametrize("num_threads,return_early", [(0, False), (4, True)])
    @pytest.mark.parametrize(
        "old_count,new_count", [(None, 2), (2, 100), (100, 100), (100, 2)]
    )
    def test_consolidated_file_overwrite(
        self, tmp_path, use_buffer, num_threads, return_early, old_count, new_count
    ):
        # Overwriting a file reloads the new data, whatever the size of the
        # file it replaces (#3135)
        if use_buffer and return_early:
            pytest.skip("return_early=True is not supported with use_buffer=True")
        filename = tmp_path / "td.bin"
        previous = None
        if old_count is not None:
            previous = TensorDict(
                a=torch.arange(old_count), batch_size=[old_count]
            ).consolidate(filename=filename)
            if use_buffer or _IS_WINDOWS:
                # use_buffer=True truncates the file that previous maps, and
                # Windows cannot replace a file while previous maps it
                del previous
                previous = None
        expected = TensorDict(a=torch.arange(new_count) + 500, batch_size=[new_count])
        saved = expected.consolidate(
            filename=filename,
            use_buffer=use_buffer,
            num_threads=num_threads,
            return_early=return_early,
        )
        if return_early:
            saved = saved.result()
        loaded = TensorDict.from_consolidated(filename)
        assert loaded.batch_size == (new_count,)
        assert_allclose_td(loaded, expected)
        assert_allclose_td(saved, expected)
        # the file has the size of a fresh write, and no stale rows
        expected.consolidate(filename=tmp_path / "fresh.bin")
        assert filename.stat().st_size == (tmp_path / "fresh.bin").stat().st_size
        if not use_buffer:
            # a result of use_buffer=True maps a buffer that does not pickle
            assert_allclose_td(pickle.loads(pickle.dumps(saved)), expected)
        assert_allclose_td(pickle.loads(pickle.dumps(loaded)), expected)
        assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []
        if previous is not None:
            # the file was replaced: previous keeps its own data (#3197)
            assert (previous["a"] == torch.arange(old_count)).all()
            with pytest.warns(UserWarning, match="writes nothing"):
                previous.consolidate(filename=filename)
            assert_allclose_td(TensorDict.from_consolidated(filename), expected)

    def test_consolidated_file_overwrite_schema(self, tmp_path):
        filename = tmp_path / "td.bin"
        TensorDict(old=torch.arange(100), batch_size=[100]).consolidate(
            filename=filename
        )
        expected = TensorDict(
            new={"x": torch.tensor([3.0, 4.0])}, batch_size=[2], names=["rows"]
        )
        expected.consolidate(filename=filename)
        loaded = TensorDict.from_consolidated(filename)
        assert set(loaded.keys(True, True)) == {("new", "x")}
        assert loaded.batch_size == (2,)
        assert loaded.names == ["rows"]
        assert_allclose_td(loaded, expected)

    @pytest.mark.skipif(
        _IS_WINDOWS, reason="Windows cannot replace a file while the source maps it"
    )
    @pytest.mark.parametrize("num_threads,return_early", [(0, False), (4, True)])
    def test_consolidated_file_overwrite_source_view(
        self, tmp_path, num_threads, return_early
    ):
        # a source made of views into the larger file it overwrites
        filename = tmp_path / "td.bin"
        original = TensorDict(a=torch.arange(100), batch_size=[100]).consolidate(
            filename=filename
        )
        key = "renamed_" * 40
        source = TensorDict({key: original["a"][-2:]}, batch_size=[2])
        saved = source.consolidate(
            filename=filename, num_threads=num_threads, return_early=return_early
        )
        if return_early:
            saved = saved.result()
        loaded = TensorDict.from_consolidated(filename)
        torch.testing.assert_close(saved[key], torch.tensor([98, 99]))
        torch.testing.assert_close(loaded[key], torch.tensor([98, 99]))
        assert loaded.batch_size == (2,)

    @pytest.mark.skipif(
        _IS_WINDOWS, reason="Windows cannot replace a file while the source maps it"
    )
    def test_consolidated_file_overwrite_same_size_source_view(self, tmp_path):
        # load a checkpoint, swap two leaves and save it back under the same name
        filename = tmp_path / "td.bin"
        TensorDict(a=torch.zeros(4), b=torch.ones(4), batch_size=[4]).consolidate(
            filename=filename
        )
        original = TensorDict.from_consolidated(filename)
        saved = TensorDict(
            a=original["b"], b=original["a"], batch_size=[4]
        ).consolidate(filename=filename)
        loaded = TensorDict.from_consolidated(filename)
        for td in (saved, loaded):
            torch.testing.assert_close(td["a"], torch.ones(4))
            torch.testing.assert_close(td["b"], torch.zeros(4))

    @pytest.mark.skipif(
        _IS_WINDOWS, reason="Windows cannot replace a file while a result maps it"
    )
    def test_consolidated_file_stale_refresh_same_size(self, tmp_path):
        # refresh an older checkpoint's metadata after a newer one was saved
        filename = tmp_path / "td.bin"
        previous = TensorDict(a=torch.zeros(4), batch_size=[4]).consolidate(
            filename=filename
        )
        TensorDict(c=torch.ones(4), batch_size=[4]).consolidate(filename=filename)
        with pytest.warns(UserWarning, match="writes nothing"):
            previous.consolidate(filename=filename)
        loaded = TensorDict.from_consolidated(filename)
        assert list(loaded.keys()) == ["c"]
        torch.testing.assert_close(loaded["c"], torch.ones(4))

    @pytest.mark.skipif(
        _IS_WINDOWS, reason="Windows cannot replace a file while the source maps it"
    )
    @pytest.mark.parametrize("num_threads,return_early", [(0, False), (4, True)])
    @pytest.mark.parametrize("extra", [0, 100])
    def test_consolidated_file_overwrite_source_view_not_larger(
        self, tmp_path, num_threads, return_early, extra
    ):
        # a source made of views into a file of equal or smaller size that it
        # overwrites reads them intact (#3197)
        filename = tmp_path / "td.bin"
        TensorDict(a=torch.zeros(4), b=torch.ones(4), batch_size=[4]).consolidate(
            filename=filename
        )
        original = TensorDict.from_consolidated(filename)
        source = TensorDict(a=original["b"], b=original["a"], batch_size=[4])
        if extra:
            source["c"] = torch.full((4, extra), 2.0)
        saved = source.consolidate(
            filename=filename, num_threads=num_threads, return_early=return_early
        )
        if return_early:
            saved = saved.result()
        loaded = TensorDict.from_consolidated(filename)
        for td in (saved, loaded):
            torch.testing.assert_close(td["a"], torch.ones(4))
            torch.testing.assert_close(td["b"], torch.zeros(4))
        torch.testing.assert_close(original["a"], torch.zeros(4))

    @pytest.mark.parametrize("existing", [False, True])
    def test_consolidated_file_overwrite_empty(self, tmp_path, existing):
        filename = tmp_path / "td.bin"
        if existing:
            TensorDict(a=torch.arange(100), batch_size=[100]).consolidate(
                filename=filename
            )
        saved = TensorDict({}, batch_size=[]).consolidate(filename=filename)
        assert saved.is_empty()
        loaded = TensorDict.from_consolidated(filename)
        assert loaded.batch_size == ()
        assert loaded.is_empty()

    @pytest.mark.skipif(_IS_WINDOWS, reason="symlinks need privileges on Windows")
    def test_consolidated_file_overwrite_links(self, tmp_path):
        # a larger file is replaced by a new one: a symlink follows it, a
        # hardlink keeps the old file, and the mode is kept
        filename = tmp_path / "td.bin"
        TensorDict(a=torch.arange(100), batch_size=[100]).consolidate(filename=filename)
        filename.chmod(0o640)
        os.link(filename, tmp_path / "hard.bin")
        (tmp_path / "sym.bin").symlink_to(filename)
        expected = TensorDict(a=torch.tensor([500, 501]), batch_size=[2])
        saved = expected.consolidate(filename=tmp_path / "sym.bin")
        assert (tmp_path / "sym.bin").is_symlink()
        assert saved._consolidated["filename"] == filename.resolve()
        assert (filename.stat().st_mode & 0o777) == 0o640
        assert_allclose_td(TensorDict.from_consolidated(filename), expected)
        assert_allclose_td(TensorDict.from_consolidated(tmp_path / "sym.bin"), expected)
        old = TensorDict.from_consolidated(tmp_path / "hard.bin")
        assert (old["a"] == torch.arange(100)).all()
        # the result rewrites the metadata of its own file
        saved.names = ["x"]
        assert saved.consolidate(filename=filename) is saved
        assert TensorDict.from_consolidated(filename).names == ["x"]

    @pytest.mark.skipif(
        _IS_WINDOWS, reason="Windows cannot replace a file while a tensordict maps it"
    )
    def test_consolidated_file_use_buffer_keeps_older_maps(self, tmp_path):
        # #3699: consolidate(filename=f, use_buffer=True) truncated f and wrote
        # it again. A tensordict that mapped f, the source of the save
        # included, then read past the end of a smaller file: a bus error,
        # which kills the process, so a child process does the reads. A
        # smaller save replaces the file, as with use_buffer=False, and they
        # keep their data; after a save at least as large, which writes the
        # file again as before, they can be read without a fault, and what
        # they read depends on the platform, as before (on Linux, the new
        # bytes).
        code = """
import os, sys, torch
from tensordict import TensorDict
for i, count in enumerate((2, 100000, 200000, None)):
    f = sys.argv[1] + str(i)
    result = TensorDict(a=torch.arange(100000.0), c=torch.arange(4.0)).consolidate(
        filename=f
    )
    loaded = TensorDict.from_consolidated(f)
    if count is None:
        # a source made of views of the file it overwrites
        source = TensorDict(a=loaded["a"][-2:], c=loaded["c"])
    else:
        source = TensorDict(a=torch.arange(float(count)) + 500, c=torch.ones(4))
    expected = source.clone()
    inode = os.stat(f).st_ino
    saved = source.consolidate(filename=f, use_buffer=True)
    for td in (saved, TensorDict.from_consolidated(f), source):
        assert (td == expected).all()
    for td in (result, loaded):
        if count in (100000, 200000):
            td["a"].sum()
        else:
            assert (td["a"] == torch.arange(100000.0)).all()
            assert (td["c"] == torch.arange(4.0)).all()
    # a smaller save replaces the file, any other writes it again
    assert (os.stat(f).st_ino == inode) == (count in (100000, 200000))
print("done")
"""
        result = subprocess.run(
            [sys.executable, "-c", code, str(tmp_path / "td.bin")],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "done"

    @pytest.mark.skipif(
        _IS_WINDOWS, reason="Windows cannot replace a file while a process maps it"
    )
    def test_consolidated_file_use_buffer_reader_during_save(self, tmp_path):
        # #3699: the file was empty from its truncation to the end of the
        # write, so another process that mapped it and read it meanwhile got
        # a bus error. A smaller save replaces the file: a child process maps
        # it, and reads its last element, the old value, once the save has
        # opened the file for writing.
        filename = tmp_path / "td.bin"
        TensorDict(a=torch.arange(100000.0), batch_size=[100000]).consolidate(
            filename=filename
        )
        code = (
            "import sys\n"
            "from tensordict import TensorDict\n"
            "td = TensorDict.from_consolidated(sys.argv[1])\n"
            "print('ready', flush=True)\n"
            "sys.stdin.readline()\n"
            "print(td['a'][-1].item(), flush=True)\n"
        )
        real_open = open
        seen = []

        def open_then_read(file, mode="r", *args, **kwargs):
            opened = real_open(file, mode, *args, **kwargs)
            if "w" in mode and file == filename:
                reader.stdin.write("read\n")
                reader.stdin.flush()
                seen.append(reader.stdout.readline().strip())
            return opened

        with subprocess.Popen(
            [sys.executable, "-c", code, str(filename)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as reader:
            assert reader.stdout.readline().strip() == "ready"
            expected = TensorDict(a=torch.arange(2.0) + 500, batch_size=[2])
            with mock.patch("builtins.open", open_then_read):
                expected.consolidate(filename=filename, use_buffer=True)
            _, stderr = reader.communicate(timeout=120)
        assert reader.returncode == 0, stderr
        assert seen == ["99999.0"]
        assert_allclose_td(TensorDict.from_consolidated(filename), expected)

    @pytest.mark.skipif(
        _IS_WINDOWS, reason="Windows cannot replace a file while a result maps it"
    )
    def test_consolidated_file_use_buffer_overwrite_same_size(self, tmp_path):
        # #3699: with use_buffer=True, a save of the same size writes the
        # file again, as before: the file keeps its inode, the tensordicts
        # that map it can be read (what they read depends on the platform,
        # as before), and an older result writes its metadata into it
        filename = tmp_path / "td.bin"
        previous = TensorDict(a=torch.zeros(4), batch_size=[4]).consolidate(
            filename=filename
        )
        loaded = TensorDict.from_consolidated(filename)
        inode = filename.stat().st_ino
        expected = TensorDict(a=torch.ones(4), batch_size=[4])
        saved = expected.consolidate(filename=filename, use_buffer=True)
        assert filename.stat().st_ino == inode
        for td in (saved, TensorDict.from_consolidated(filename)):
            torch.testing.assert_close(td["a"], torch.ones(4))
        for td in (previous, loaded):
            td["a"].sum()
        previous.batch_size = []
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            previous.consolidate(filename=filename)
        assert not caught, [str(w.message) for w in caught]
        assert TensorDict.from_consolidated(filename).batch_size == ()
        assert [p.name for p in tmp_path.iterdir()] == ["td.bin"]

    @pytest.mark.skipif(_IS_WINDOWS, reason="symlinks need privileges on Windows")
    def test_consolidated_file_use_buffer_overwrite_links(self, tmp_path):
        # #3699: with use_buffer=True too, a file is replaced by a new one: a
        # symlink follows it, a hardlink keeps the old file, and the mode is
        # kept
        filename = tmp_path / "td.bin"
        TensorDict(a=torch.arange(100), batch_size=[100]).consolidate(filename=filename)
        filename.chmod(0o640)
        os.link(filename, tmp_path / "hard.bin")
        (tmp_path / "sym.bin").symlink_to(filename)
        expected = TensorDict(a=torch.tensor([500, 501]), batch_size=[2])
        saved = expected.consolidate(filename=tmp_path / "sym.bin", use_buffer=True)
        assert (tmp_path / "sym.bin").is_symlink()
        assert saved._consolidated["filename"] == filename.resolve()
        assert (filename.stat().st_mode & 0o777) == 0o640
        assert_allclose_td(saved, expected)
        assert_allclose_td(TensorDict.from_consolidated(filename), expected)
        assert_allclose_td(TensorDict.from_consolidated(tmp_path / "sym.bin"), expected)
        old = TensorDict.from_consolidated(tmp_path / "hard.bin")
        assert (old["a"] == torch.arange(100)).all()
        assert sorted(p.name for p in tmp_path.iterdir()) == [
            "hard.bin",
            "sym.bin",
            "td.bin",
        ]

    @pytest.mark.skipif(
        _IS_WINDOWS or os.geteuid() == 0, reason="needs POSIX file permissions"
    )
    def test_consolidated_file_use_buffer_overwrite_read_only(self, tmp_path):
        # with use_buffer=True, a file the caller cannot write is not
        # replaced: the write fails as before #3699, and the file keeps its
        # data
        filename = tmp_path / "td.bin"
        TensorDict(a=torch.arange(100), batch_size=[100]).consolidate(filename=filename)
        filename.chmod(0o444)
        with pytest.raises(PermissionError):
            TensorDict(a=torch.tensor([500, 501]), batch_size=[2]).consolidate(
                filename=filename, use_buffer=True
            )
        loaded = TensorDict.from_consolidated(filename)
        assert (loaded["a"] == torch.arange(100)).all()
        assert [p.name for p in tmp_path.iterdir()] == ["td.bin"]

    @pytest.mark.skipif(
        _IS_WINDOWS or os.geteuid() == 0, reason="needs POSIX file permissions"
    )
    @pytest.mark.parametrize("mode", [0o200, 0o466], ids=oct)
    def test_consolidated_file_use_buffer_overwrite_owner_bits(self, tmp_path, mode):
        # #3699: with use_buffer=True, a file whose owner bits lack read or
        # write is not replaced, since the caller could not open the
        # replacement, which has the same mode: the write fails as before and
        # the file keeps its bytes. os.access says the file is writable, as
        # for another user's file whose group or other bits allow it.
        filename = tmp_path / "td.bin"
        TensorDict(a=torch.arange(100), batch_size=[100]).consolidate(filename=filename)
        data = filename.read_bytes()
        filename.chmod(mode)
        with mock.patch("os.access", return_value=True):
            with pytest.raises(PermissionError):
                TensorDict(a=torch.tensor([500, 501]), batch_size=[2]).consolidate(
                    filename=filename, use_buffer=True
                )
        filename.chmod(0o600)
        assert filename.read_bytes() == data
        assert [p.name for p in tmp_path.iterdir()] == ["td.bin"]

    @pytest.mark.parametrize("new_count", [2, 100, 1000])
    def test_consolidated_file_use_buffer_replace_fails(self, tmp_path, new_count):
        # with use_buffer=True, a file that cannot be replaced (as on Windows
        # while it is mapped) is written in place, as before #3699: it is
        # the same file, with the size of a fresh write
        filename = tmp_path / "td.bin"
        TensorDict(a=torch.arange(100), batch_size=[100]).consolidate(filename=filename)
        inode = filename.stat().st_ino
        expected = TensorDict(a=torch.arange(new_count) + 500, batch_size=[new_count])
        with mock.patch("os.replace", side_effect=PermissionError):
            saved = expected.consolidate(filename=filename, use_buffer=True)
        assert_allclose_td(saved, expected)
        assert_allclose_td(TensorDict.from_consolidated(filename), expected)
        assert filename.stat().st_ino == inode
        assert [p.name for p in tmp_path.iterdir()] == ["td.bin"]
        expected.consolidate(filename=tmp_path / "fresh.bin")
        assert filename.stat().st_size == (tmp_path / "fresh.bin").stat().st_size

    @pytest.mark.skipif(
        _IS_WINDOWS or os.geteuid() == 0, reason="needs POSIX file permissions"
    )
    def test_consolidated_file_use_buffer_read_only_directory(self, tmp_path):
        # with use_buffer=True, a file in a directory the caller cannot write
        # cannot be replaced: it is written in place, as before #3699
        directory = tmp_path / "dir"
        directory.mkdir()
        filename = directory / "td.bin"
        TensorDict(a=torch.arange(100), batch_size=[100]).consolidate(filename=filename)
        inode = filename.stat().st_ino
        expected = TensorDict(a=torch.tensor([500, 501]), batch_size=[2])
        directory.chmod(0o555)
        try:
            saved = expected.consolidate(filename=filename, use_buffer=True)
        finally:
            directory.chmod(0o755)
        assert_allclose_td(saved, expected)
        assert_allclose_td(TensorDict.from_consolidated(filename), expected)
        assert filename.stat().st_ino == inode
        assert [p.name for p in directory.iterdir()] == ["td.bin"]

    @pytest.mark.skipif(
        _IS_WINDOWS or os.geteuid() == 0, reason="needs POSIX file permissions"
    )
    def test_consolidated_file_overwrite_read_only(self, tmp_path):
        # a larger file the caller cannot write is not replaced: the write
        # fails as before and the file keeps its data
        filename = tmp_path / "td.bin"
        TensorDict(a=torch.arange(100), batch_size=[100]).consolidate(filename=filename)
        filename.chmod(0o444)
        size = filename.stat().st_size
        with pytest.raises(RuntimeError):
            TensorDict(a=torch.tensor([500, 501]), batch_size=[2]).consolidate(
                filename=filename
            )
        assert filename.stat().st_size == size
        loaded = TensorDict.from_consolidated(filename)
        assert (loaded["a"] == torch.arange(100)).all()
        assert [p.name for p in tmp_path.iterdir()] == ["td.bin"]

    def test_consolidated_file_overwrite_replace_fails(self, tmp_path):
        # if the larger file cannot be replaced (as on Windows while it is
        # mapped), it is written in place, as before
        filename = tmp_path / "td.bin"
        TensorDict(a=torch.arange(100), batch_size=[100]).consolidate(filename=filename)
        size = filename.stat().st_size
        expected = TensorDict(a=torch.tensor([500, 501]), batch_size=[2])
        with mock.patch("os.replace", side_effect=PermissionError):
            saved = expected.consolidate(filename=filename)
        assert_allclose_td(saved, expected)
        assert filename.stat().st_size == size
        assert [p.name for p in tmp_path.iterdir()] == ["td.bin"]

    @pytest.mark.parametrize(
        "num_threads,return_early", [(0, False), (2, False), (2, True)]
    )
    @pytest.mark.parametrize(
        # how much larger the old file is than the new one: "footer" is the
        # length of the new metadata and its 8-byte length. -8 and 0 pin a
        # smaller file and a file of the same size
        "tail",
        [-8, 0, 1, 8, "footer", 1000, 1_000_000],
    )
    def test_consolidated_file_overwrite_replace_fails_reads_back(
        self, tmp_path, tmp_path_factory, tail, num_threads, return_early
    ):
        # #3672: a larger file that cannot be replaced is written in place and
        # keeps its size. The metadata is written at the end of the file,
        # where from_consolidated reads it: the file reads back what was saved
        filename = tmp_path / "td.bin"
        expected = TensorDict(z=torch.tensor([500, 501]), batch_size=[2])
        # a new file, in a folder of its own: Windows cannot remove a file
        # while it is mapped
        fresh = tmp_path_factory.mktemp("fresh") / "fresh.bin"
        expected.consolidate(filename=fresh)
        fresh = fresh.read_bytes()
        footer = len(fresh) - 16
        size = len(fresh) + (footer if tail == "footer" else tail)
        filename.write_bytes(b"\xff" * size)
        with mock.patch("os.replace", side_effect=PermissionError):
            saved = expected.consolidate(
                filename=filename, num_threads=num_threads, return_early=return_early
            )
            if return_early:
                saved = saved.result()
        size = max(size, len(fresh))
        written = filename.read_bytes()
        assert len(written) == size
        assert [p.name for p in tmp_path.iterdir()] == ["td.bin"]
        # the leaves at the start, the metadata at the end, and the bytes of
        # the old file in between
        assert written[:16] == fresh[:16]
        assert written[-footer:] == fresh[-footer:]
        assert written[16:-footer] == b"\xff" * (size - len(fresh))
        loaded = TensorDict.from_consolidated(filename)
        assert list(loaded.keys()) == ["z"]
        assert loaded.batch_size == (2,)
        assert_allclose_td(loaded, expected)
        assert_allclose_td(saved, expected)
        assert_allclose_td(pickle.loads(pickle.dumps(saved)), expected)
        # the storage of the result is the leaves
        assert saved._consolidated["storage"].numel() == 16
        # the result rewrites the metadata of its file
        saved.names = ["x"]
        assert saved.consolidate(filename=filename) is saved
        assert filename.stat().st_size == size
        loaded = TensorDict.from_consolidated(filename)
        assert loaded.names == ["x"]
        assert_allclose_td(loaded, expected)

    @pytest.mark.skipif(
        _IS_WINDOWS, reason="simulates the in-place write of Windows with a mock"
    )
    @pytest.mark.parametrize(
        "num_threads,return_early", [(0, False), (2, False), (2, True)]
    )
    def test_consolidated_file_overwrite_replace_fails_own_rows(
        self, tmp_path, num_threads, return_early
    ):
        # #3672: rows of a tensordict that was read from a file are saved over
        # this file, which cannot be replaced. The last row of b lies where
        # the metadata used to be written before the leaves were read
        filename = tmp_path / "td.bin"
        td = TensorDict(a=torch.arange(6.0), b=torch.ones(6, 2), batch_size=[6])
        td.consolidate(filename=filename)
        size = filename.stat().st_size
        source = TensorDict.from_consolidated(filename)
        with mock.patch("os.replace", side_effect=PermissionError):
            saved = source[1:].consolidate(
                filename=filename, num_threads=num_threads, return_early=return_early
            )
            if return_early:
                saved = saved.result()
        assert filename.stat().st_size == size
        assert saved.batch_size == (5,)
        assert_allclose_td(saved, td[1:])
        loaded = TensorDict.from_consolidated(filename)
        assert set(loaded.keys()) == {"a", "b"}
        assert loaded.batch_size == (5,)
        assert_allclose_td(loaded, td[1:])

    @pytest.mark.skipif(
        _IS_WINDOWS, reason="simulates the in-place write of Windows with a mock"
    )
    @pytest.mark.parametrize(
        "num_threads,return_early", [(0, False), (2, False), (2, True)]
    )
    @pytest.mark.parametrize("source_kind", ["last_leaves", "new"])
    def test_consolidated_file_overwrite_replace_fails_old_leaves(
        self, tmp_path, source_kind, num_threads, return_early
    ):
        # #3672: the leaves of the old file that lie between the new content
        # and the metadata at the end of the file keep their values, for the
        # source and for a tensor that was read from the file before
        filename = tmp_path / "td.bin"
        TensorDict(
            a=torch.arange(300.0), b=torch.arange(8.0) + 100, c=torch.arange(4.0) + 200
        ).consolidate(filename=filename)
        size = filename.stat().st_size
        original = TensorDict.from_consolidated(filename)
        held = original["c"]
        if source_kind == "last_leaves":
            source = original.select("b")
        else:
            source = TensorDict(z=torch.tensor([500, 501]), batch_size=[2])
        expected = source.clone()
        with mock.patch("os.replace", side_effect=PermissionError):
            saved = source.consolidate(
                filename=filename, num_threads=num_threads, return_early=return_early
            )
            if return_early:
                saved = saved.result()
        assert filename.stat().st_size == size
        assert_allclose_td(saved, expected)
        assert_allclose_td(source, expected)
        assert (original["b"] == torch.arange(8.0) + 100).all()
        assert (held == torch.arange(4.0) + 200).all()
        loaded = TensorDict.from_consolidated(filename)
        assert set(loaded.keys()) == set(expected.keys())
        assert loaded.batch_size == expected.batch_size
        assert_allclose_td(loaded, expected)

    @pytest.mark.parametrize(
        "num_threads,return_early", [(0, False), (2, False), (2, True)]
    )
    @pytest.mark.parametrize("kind", ["nested_names", "tensorclass", "non_tensor"])
    def test_consolidated_file_overwrite_replace_fails_kinds(
        self, tmp_path, kind, num_threads, return_early
    ):
        # #3672: a larger file that is written in place reads back as a new
        # file does, for nested keys, names, a tensorclass and non-tensor data
        if kind == "nested_names":
            source = TensorDict(
                z=torch.arange(6).reshape(2, 3),
                n={"m": torch.ones(2, 3, 4), "k": {"j": torch.zeros(2, 3)}},
                batch_size=[2, 3],
                names=["t", "u"],
            )
        elif kind == "tensorclass":
            source = _AppendMemmapRows(x=torch.arange(2.0), label="row", batch_size=[2])
        else:
            source = TensorDict(z=torch.arange(2), s="hello", batch_size=[2])
        filenames = [tmp_path / "td.bin", tmp_path / "fresh.bin"]
        TensorDict(a=torch.arange(1000)).consolidate(filename=filenames[0])
        size = filenames[0].stat().st_size
        results = []
        with mock.patch("os.replace", side_effect=PermissionError):
            for filename in filenames:
                saved = source.consolidate(
                    filename=filename,
                    num_threads=num_threads,
                    return_early=return_early,
                )
                if return_early:
                    saved = saved.result()
                results.append((saved, TensorDict.from_consolidated(filename)))
        assert filenames[0].stat().st_size == size > filenames[1].stat().st_size
        (saved, loaded), (fresh_saved, fresh_loaded) = results
        assert type(saved) is type(fresh_saved)
        assert (saved == source).all()
        assert type(loaded) is type(fresh_loaded)
        assert loaded.batch_size == source.batch_size
        assert loaded.names == source.names
        assert set(loaded.keys(True, True)) == set(fresh_loaded.keys(True, True))
        assert (loaded == fresh_loaded).all()
        assert (loaded.to_tensordict() == source.to_tensordict()).all()
        if kind == "tensorclass":
            assert loaded["label"] == "row"
        elif kind == "non_tensor":
            assert loaded["s"] == "hello"

    @pytest.mark.skipif(
        _IS_WINDOWS or os.geteuid() == 0, reason="needs POSIX file permissions"
    )
    @pytest.mark.parametrize("source_kind", ["new", "own_rows"])
    def test_consolidated_file_overwrite_read_only_directory(
        self, tmp_path, source_kind
    ):
        # #3672: a file in a directory the caller cannot write is not
        # replaced either: it is written in place, and reads back what was
        # saved
        directory = tmp_path / "data"
        directory.mkdir()
        filename = directory / "td.bin"
        TensorDict(
            a=torch.arange(100), b=torch.ones(100, 2), batch_size=[100]
        ).consolidate(filename=filename)
        size = filename.stat().st_size
        if source_kind == "new":
            source = TensorDict(z=torch.tensor([500, 501]), batch_size=[2])
        else:
            source = TensorDict.from_consolidated(filename)[90:]
        expected = source.clone()
        directory.chmod(0o555)
        try:
            saved = source.consolidate(filename=filename)
        finally:
            directory.chmod(0o755)
        assert filename.stat().st_size == size
        assert [p.name for p in directory.iterdir()] == ["td.bin"]
        loaded = TensorDict.from_consolidated(filename)
        assert set(loaded.keys()) == set(expected.keys())
        assert loaded.batch_size == expected.batch_size
        assert_allclose_td(saved, expected)
        assert_allclose_td(loaded, expected)

    @pytest.mark.skipif(
        _IS_WINDOWS, reason="simulates the in-place write of Windows with a mock"
    )
    @pytest.mark.parametrize(
        "num_threads,return_early", [(0, False), (2, False), (2, True)]
    )
    @pytest.mark.parametrize(
        "source_kind",
        ["same_size", "larger", "select", "grows", "earlier_result", "before_growth"],
    )
    def test_consolidated_file_overwrite_replace_fails_reordered(
        self, tmp_path, source_kind, num_threads, return_early
    ):
        # #3672: the leaves of a tensordict that was read from a file are
        # saved over this file in another order, and the file cannot be
        # replaced. The leaf at the start of the file is read before another
        # leaf is written there
        filename = tmp_path / "td.bin"
        a, b = torch.arange(6.0), torch.arange(6.0) + 100
        td = TensorDict(a=a, b=b)
        if source_kind in ("larger", "select", "earlier_result"):
            td["c"] = torch.arange(300.0)
        td.consolidate(filename=filename)
        original = TensorDict.from_consolidated(filename)
        expected = TensorDict(b=b, a=a)
        with mock.patch("os.replace", side_effect=PermissionError):
            if source_kind == "earlier_result":
                # the result of an in-place write maps the start of a larger file
                original = TensorDict(a=a, b=b).consolidate(filename=filename)
            elif source_kind == "before_growth":
                # the file grows in place: original maps its start
                TensorDict(
                    a=original["a"], b=original["b"], c=torch.zeros(50)
                ).consolidate(filename=filename)
            if source_kind == "select":
                source = original.select("b", "a")
            else:
                source = TensorDict(b=original["b"], a=original["a"])
            if source_kind == "grows":
                source["c"] = expected["c"] = torch.arange(1000.0)
            assert list(source.keys())[:2] == ["b", "a"]
            saved = source.consolidate(
                filename=filename, num_threads=num_threads, return_early=return_early
            )
            if return_early:
                saved = saved.result()
        assert_allclose_td(saved, expected)
        loaded = TensorDict.from_consolidated(filename)
        assert set(loaded.keys()) == set(expected.keys())
        assert_allclose_td(loaded, expected)

    @pytest.mark.skipif(
        _IS_WINDOWS, reason="simulates the in-place write of Windows with a mock"
    )
    @pytest.mark.parametrize(
        "num_threads,return_early", [(0, False), (2, False), (2, True)]
    )
    @pytest.mark.parametrize("source_kind", ["long_key", "grows", "numpy_tail"])
    def test_consolidated_file_overwrite_replace_fails_leaf_under_metadata(
        self, tmp_path, source_kind, num_threads, return_early
    ):
        # #3672: a leaf of the source lies where the metadata of a file that
        # is written in place goes. The metadata is written after the leaf is
        # read
        filename = tmp_path / "td.bin"
        TensorDict(
            a=torch.arange(300.0), b=torch.arange(8.0) + 100, c=torch.arange(4.0) + 200
        ).consolidate(filename=filename)
        size = filename.stat().st_size
        if source_kind == "numpy_tail":
            # the last bytes of the file, as a leaf with no storage offset
            leaf = torch.from_numpy(
                np.memmap(filename, dtype=np.float32, mode="r+", offset=size - 16)
            )
            leaf.copy_(torch.arange(4.0) + 200)
        else:
            leaf = TensorDict.from_consolidated(filename)["c"]
        if source_kind == "grows":
            # the new file is larger: c lies where its metadata ends
            source = TensorDict(c=leaf)
            source.update({f"key_{i:03d}": torch.tensor([float(i)]) for i in range(60)})
        else:
            # the new file is smaller, with longer metadata at the end of the file
            source = TensorDict({"k" * 400: leaf})
        expected = source.clone()
        with mock.patch("os.replace", side_effect=PermissionError):
            saved = source.consolidate(
                filename=filename, num_threads=num_threads, return_early=return_early
            )
            if return_early:
                saved = saved.result()
        assert (filename.stat().st_size > size) == (source_kind == "grows")
        assert_allclose_td(saved, expected)
        loaded = TensorDict.from_consolidated(filename)
        assert set(loaded.keys()) == set(expected.keys())
        assert_allclose_td(loaded, expected)

    @pytest.mark.skipif(
        _IS_WINDOWS, reason="simulates the in-place write of Windows with a mock"
    )
    @pytest.mark.parametrize("return_early", [False, True])
    @pytest.mark.parametrize(
        "other_device",
        [
            "subclass",
            pytest.param(
                "cuda",
                marks=pytest.mark.skipif(
                    not torch.cuda.is_available(), reason="CUDA not available"
                ),
            ),
        ],
    )
    def test_consolidated_file_overwrite_replace_fails_several_devices(
        self, tmp_path, other_device, return_early
    ):
        # #3672: with leaves on several devices, the workers read the leaves
        # of the source while the file is written, and with return_early
        # while its metadata is. The CPU leaves that map a file that is
        # written in place are read before: c lies where the new metadata
        # goes, and a where the leaves before it are written
        filename = tmp_path / "td.bin"
        TensorDict(
            a=torch.arange(300.0), b=torch.arange(8.0) + 100, c=torch.arange(4.0) + 200
        ).consolidate(filename=filename)
        size = filename.stat().st_size
        original = TensorDict.from_consolidated(filename)
        released = threading.Event()

        class OtherDevice(torch.Tensor):
            # stands in for a leaf on a GPU: its copy to the file waits until
            # consolidate has returned

            @property
            def device(self):
                return torch.device("cuda", 0)

            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                if func is torch.Tensor.contiguous:
                    released.wait(30)
                with torch._C.DisableTorchFunctionSubclass():
                    return func(*args, **(kwargs or {}))

        if other_device == "cuda":
            first = torch.tensor([1.0, 2.0], device="cuda")
        else:
            first = torch.tensor([1.0, 2.0]).as_subclass(OtherDevice)
        tensor = torch.arange(3.0)
        leaves = {"k" * 400: original["c"], "a": original["a"][:4]}
        source = TensorDict({"first": first, **leaves, "tensor": tensor})
        expected = TensorDict(
            {
                "first": torch.tensor([1.0, 2.0]),
                "k" * 400: torch.arange(4.0) + 200,
                "a": torch.arange(4.0),
                "tensor": torch.arange(3.0),
            }
        )
        clones = []
        tensor_clone = torch.Tensor.clone

        def clone(tensor, *args, **kwargs):
            clones.append(tensor)
            return tensor_clone(tensor, *args, **kwargs)

        if not return_early:
            released.set()
        with (
            mock.patch("os.replace", side_effect=PermissionError),
            mock.patch.object(torch.Tensor, "clone", clone),
        ):
            saved = source.consolidate(
                filename=filename, num_threads=2, return_early=return_early
            )
            if return_early:
                released.set()
                saved = saved.result()
        assert filename.stat().st_size == size
        # the leaf under the new metadata, then every leaf
        assert (saved["k" * 400] == expected["k" * 400]).all()
        assert_allclose_td(saved, expected)
        loaded = TensorDict.from_consolidated(filename)
        assert set(loaded.keys()) == set(expected.keys())
        assert_allclose_td(loaded, expected)
        # only the leaves of the file are copied first
        assert len(clones) == 2
        assert all(clone is leaf for clone, leaf in zip(clones, leaves.values()))

    @pytest.mark.skipif(
        _IS_WINDOWS, reason="simulates the in-place write of Windows with a mock"
    )
    @pytest.mark.parametrize("old_file", ["none", "same_size", "smaller", "larger"])
    def test_consolidated_file_overwrite_raises_after_copies(self, tmp_path, old_file):
        # #3672: a call that raises once the leaves are written leaves a file
        # that reads back the source, also when the file is written in place
        filename = tmp_path / "td.bin"
        source = TensorDict(a=torch.arange(6.0) + 7, b=torch.ones(6, 2), batch_size=[6])
        if old_file == "same_size":
            # locked, as the source is: the metadata has the same length
            (source * 0).lock_().consolidate(filename=filename)
        elif old_file != "none":
            numel = 2 if old_file == "smaller" else 300
            TensorDict(a=torch.arange(numel)).consolidate(filename=filename)
        old_size = filename.stat().st_size if old_file != "none" else 0
        source.lock_()
        written = []
        for path in (filename, tmp_path / "fresh.bin"):
            with (
                mock.patch("os.replace", side_effect=PermissionError),
                pytest.raises(RuntimeError, match="lock"),
            ):
                source.consolidate(filename=path, inplace=True)
            written.append(path.read_bytes())
        written, fresh = written
        if old_file == "larger":
            # the leaves at the start and the metadata at the end
            assert len(written) == old_size > len(fresh)
            assert written[:72] == fresh[:72]
            # without the spaces that round the size of a new file
            metadata = fresh[72:-8].rstrip(b" ")
            footer = metadata + len(metadata).to_bytes(8, sys.byteorder)
            assert written[-len(footer) :] == footer
        else:
            assert (len(fresh) == old_size) == (old_file == "same_size")
            assert written == fresh
        loaded = TensorDict.from_consolidated(filename)
        assert set(loaded.keys()) == {"a", "b"}
        assert loaded.batch_size == (6,)
        assert_allclose_td(loaded, source)

    @pytest.mark.parametrize("num_threads", [0, 2])
    def test_consolidated_file_new_raises_during_copies(self, tmp_path, num_threads):
        # #3672: only a file that is written in place gets its metadata after
        # the leaves are read. A new file gets it first, as before: after a
        # call that raises while it copies the leaves, the file has its
        # metadata
        filename = tmp_path / "td.bin"
        source = TensorDict(a=torch.empty(3, device="meta"), b=torch.arange(2.0) + 1)
        with pytest.raises(NotImplementedError, match="meta tensor"):
            source.consolidate(filename=filename, num_threads=num_threads)
        loaded = TensorDict.from_consolidated(filename)
        assert set(loaded.keys()) == {"a", "b"}
        assert loaded["b"].shape == (2,)

    @pytest.mark.skipif(
        _IS_WINDOWS, reason="simulates the in-place write of Windows with a mock"
    )
    @pytest.mark.parametrize(
        "num_threads,return_early", [(0, False), (2, False), (2, True)]
    )
    @pytest.mark.parametrize(
        "leaf_kind,copied",
        [
            ("tensor", False),
            ("larger_numpy", False),
            ("memmap_other_file", False),
            ("numpy", True),
            ("memmap_same_file", True),
        ],
    )
    def test_consolidated_file_overwrite_replace_fails_copied_leaves(
        self, tmp_path, leaf_kind, copied, num_threads, return_early
    ):
        # #3672: before a file is written in place, the leaves that may map
        # it are copied, and only those: a tensor in ordinary memory and a
        # MemoryMappedTensor of another file are read where they are
        filename = tmp_path / "td.bin"
        a = torch.arange(6.0)
        TensorDict(a=a, b=a + 100).consolidate(filename=filename)
        if leaf_kind == "tensor":
            leaf = a.clone()
        elif leaf_kind == "numpy":
            leaf = torch.from_numpy(a.numpy().copy())
        elif leaf_kind == "larger_numpy":
            # more bytes than the file has
            leaf = a = torch.from_numpy(np.arange(1000.0))
        elif leaf_kind == "memmap_other_file":
            leaf = MemoryMappedTensor.from_tensor(a, filename=tmp_path / "a.memmap")
        else:
            leaf = MemoryMappedTensor.from_filename(filename, torch.float32, (6,))
        source = TensorDict(b=torch.arange(6.0) + 300, a=leaf)
        clones = []
        tensor_clone = torch.Tensor.clone

        def clone(tensor, *args, **kwargs):
            clones.append(tensor)
            return tensor_clone(tensor, *args, **kwargs)

        with (
            mock.patch("os.replace", side_effect=PermissionError),
            mock.patch.object(torch.Tensor, "clone", clone),
        ):
            saved = source.consolidate(
                filename=filename, num_threads=num_threads, return_early=return_early
            )
            if return_early:
                saved = saved.result()
        assert len(clones) == copied
        if copied:
            assert clones[0] is leaf
        expected = TensorDict(b=torch.arange(6.0) + 300, a=a)
        assert_allclose_td(saved, expected)
        assert_allclose_td(TensorDict.from_consolidated(filename), expected)

    @pytest.mark.skipif(
        _IS_WINDOWS, reason="simulates the in-place write of Windows with a mock"
    )
    @pytest.mark.parametrize(
        "num_threads,return_early", [(0, False), (2, False), (2, True)]
    )
    @pytest.mark.parametrize(
        "first",
        [[7, 8, 9], [True, True, True], [0.1, 0.2, 0.3]],
        ids=["int64", "bool", "float32"],
    )
    @pytest.mark.parametrize("source_kind", ["loaded", "in_memory"])
    def test_consolidated_file_overwrite_replace_fails_grows(
        self, tmp_path, source_kind, first, num_threads, return_early
    ):
        # #3697: a file that cannot be replaced is written in place, and here
        # it gets larger. torch.from_file writes a zero at the first byte of
        # a file that it grows, which is the first byte of a leaf that was
        # read from that file: the file is grown before it is mapped. The
        # "in_memory" source pins the file that such a call wrote before
        filename = tmp_path / "td.bin"
        TensorDict(a=torch.tensor(first)).consolidate(filename=filename)
        a = TensorDict.from_consolidated(filename)["a"]
        if source_kind == "in_memory":
            a = a.clone()
        source = TensorDict(a=a, b=torch.arange(100))
        expected = source.clone()
        expected.consolidate(filename=tmp_path / "fresh.bin")
        fresh = (tmp_path / "fresh.bin").read_bytes()
        os.remove(tmp_path / "fresh.bin")
        assert len(fresh) > filename.stat().st_size
        with mock.patch("os.replace", side_effect=PermissionError):
            saved = source.consolidate(
                filename=filename, num_threads=num_threads, return_early=return_early
            )
            if return_early:
                saved = saved.result()
        assert [p.name for p in tmp_path.iterdir()] == ["td.bin"]
        loaded = TensorDict.from_consolidated(filename)
        for key in ("a", "b"):
            assert saved[key].tolist() == expected[key].tolist()
            assert loaded[key].tolist() == expected[key].tolist()
        # the same bytes as a new file
        assert filename.read_bytes() == fresh

    @pytest.mark.skipif(
        _IS_WINDOWS, reason="simulates the in-place write of Windows with a mock"
    )
    def test_consolidated_file_overwrite_replace_fails_grows_bad_name(self, tmp_path):
        # #3697: the file is grown under the name that torch.from_file gets.
        # torch cannot use a name that is not valid UTF-8: the call raises,
        # and the file is left as it was
        TensorDict(a=torch.tensor([7, 8, 9])).consolidate(filename=tmp_path / "td.bin")
        old = (tmp_path / "td.bin").read_bytes()
        os.remove(tmp_path / "td.bin")
        filename = os.path.join(tmp_path, os.fsdecode(b"td\xff.bin"))
        try:
            with open(filename, "wb") as file:
                file.write(old)
        except OSError:
            pytest.skip("the file system refuses a name that is not valid UTF-8")
        source = TensorDict(a=torch.tensor([7, 8, 9]), b=torch.arange(100))
        with (
            mock.patch("os.replace", side_effect=PermissionError),
            pytest.raises(RuntimeError),
        ):
            source.consolidate(filename=filename)
        assert len(os.listdir(tmp_path)) == 1
        with open(filename, "rb") as file:
            assert file.read() == old

    @pytest.mark.skipif(
        _IS_WINDOWS, reason="simulates the in-place write of Windows with a mock"
    )
    @pytest.mark.parametrize("grown", ["before", "during"])
    def test_consolidated_file_overwrite_replace_fails_never_shortens(
        self, tmp_path, grown
    ):
        # #3697: a file is only made larger before it is mapped. A file that
        # is larger than what is written keeps its size, also when another
        # writer makes it larger during the call, after its size was read
        filename = tmp_path / "td.bin"
        TensorDict(a=torch.tensor([7, 8, 9])).consolidate(filename=filename)
        source = TensorDict(a=torch.tensor([7, 8, 9]), b=torch.arange(100))

        def grow():
            with open(filename, "ab") as file:
                file.write(bytes(5000))
            return filename.stat().st_size

        def replace(*args):
            if grown == "during":
                sizes.append(grow())
            raise PermissionError

        sizes = [grow()] if grown == "before" else []
        with mock.patch("os.replace", side_effect=replace):
            saved = source.consolidate(filename=filename)
        assert_allclose_td(saved, source)
        assert [filename.stat().st_size] == sizes

    @pytest.mark.skipif(
        _IS_WINDOWS, reason="simulates the in-place write of Windows with a mock"
    )
    @pytest.mark.parametrize("linux", [True, False])
    def test_consolidated_file_overwrite_replace_fails_grows_only_on_linux(
        self, tmp_path, linux
    ):
        # #3697: the file is grown before it is mapped only on Linux, where
        # torch.from_file writes a zero when it grows a file. Elsewhere torch
        # maps the file at its old size and grows it, and the result is the
        # same
        filename = tmp_path / "td.bin"
        TensorDict(a=torch.tensor([7, 8, 9])).consolidate(filename=filename)
        old_size = filename.stat().st_size
        source = TensorDict(a=torch.tensor([7, 8, 9]), b=torch.arange(100))
        source.consolidate(filename=tmp_path / "fresh.bin")
        fresh = (tmp_path / "fresh.bin").read_bytes()
        mapped_sizes = []
        from_file = torch.from_file

        def spy(name, *args, **kwargs):
            mapped_sizes.append(os.path.getsize(name))
            return from_file(name, *args, **kwargs)

        with (
            mock.patch("os.replace", side_effect=PermissionError),
            mock.patch("tensordict._base.serialization._IS_LINUX", linux),
            mock.patch("torch.from_file", spy),
        ):
            saved = source.consolidate(filename=filename)
        assert mapped_sizes == [len(fresh) if linux else old_size]
        assert_allclose_td(saved, source)
        assert_allclose_td(TensorDict.from_consolidated(filename), source)
        assert filename.read_bytes() == fresh

    @pytest.mark.skipif(
        _IS_WINDOWS, reason="simulates the in-place write of Windows with a mock"
    )
    @pytest.mark.parametrize("num_threads,return_early", [(0, False), (2, True)])
    def test_consolidated_file_overwrite_replace_fails_func_transform(
        self, tmp_path, num_threads, return_early
    ):
        # #3672: inside a torch.func transform a leaf is a wrapper with no
        # storage to look at. When the file is written in place, it is read
        # where it is, as before
        filename = tmp_path / "td.bin"
        TensorDict(q=torch.zeros(3), x=torch.zeros(4)).consolidate(filename=filename)
        size = filename.stat().st_size

        def loss(x):
            source = TensorDict(q=torch.arange(3.0), x=x * 2)
            with mock.patch("os.replace", side_effect=PermissionError):
                saved = source.consolidate(
                    filename=filename,
                    num_threads=num_threads,
                    return_early=return_early,
                )
                if return_early:
                    saved.result()
            return (x**2).sum()

        x = torch.arange(4.0)
        assert (torch.func.grad(loss)(x) == 2 * x).all()
        assert filename.stat().st_size == size
        assert_allclose_td(
            TensorDict.from_consolidated(filename),
            TensorDict(q=torch.arange(3.0), x=x * 2),
        )

    @pytest.mark.skipif(
        _IS_WINDOWS, reason="simulates the in-place write of Windows with a mock"
    )
    @pytest.mark.parametrize("return_early", [False, True])
    def test_consolidated_file_overwrite_replace_fails_sparse_several_devices(
        self, tmp_path, return_early
    ):
        # #3672: a sparse leaf has no storage to look at, so it is not copied
        # before the workers start. Beside a leaf on another device, the
        # worker that reads it raises as before, with return_early from
        # result()
        filename = tmp_path / "td.bin"
        TensorDict(a=torch.arange(300.0)).consolidate(filename=filename)
        source = TensorDict(
            q=torch.arange(3.0),
            sparse=torch.eye(3).to_sparse(),
            other=torch.tensor([1.0, 2.0]).as_subclass(_ReportsOtherDevice),
        )
        with mock.patch("os.replace", side_effect=PermissionError):
            if return_early:
                future = source.consolidate(
                    filename=filename, num_threads=2, return_early=True
                )
                with pytest.raises(RuntimeError) as excinfo:
                    future.result()
            else:
                with pytest.raises(RuntimeError) as excinfo:
                    source.consolidate(filename=filename, num_threads=2)
        # not the NotImplementedError of a tensor without a storage
        assert type(excinfo.value) is RuntimeError

    @pytest.mark.skipif(
        _IS_WINDOWS, reason="simulates the in-place write of Windows with a mock"
    )
    @pytest.mark.parametrize("old_file", ["same_size", "smaller"])
    def test_consolidated_file_overwrite_replace_fails_compiled(
        self, tmp_path, old_file
    ):
        # #3672: a compiled call over a file that cannot be replaced ends
        # as the same compiled call on a new file does: both return the
        # source and a file that reads it back, or both raise the same
        # exception
        filename = tmp_path / "td.bin"
        source = TensorDict(a=torch.arange(6.0), b=torch.ones(6, 2), batch_size=[6])
        if old_file == "same_size":
            (source * 0).consolidate(filename=filename)
        else:
            TensorDict(a=torch.zeros(1)).consolidate(filename=filename)
        outcomes = []
        for path in (filename, tmp_path / "fresh.bin"):

            def save(td, path=path):
                return td.consolidate(filename=path)

            torch._dynamo.reset()
            try:
                with (
                    warnings.catch_warnings(),
                    mock.patch("os.replace", side_effect=PermissionError),
                ):
                    warnings.simplefilter("ignore")
                    saved = torch.compile(save, backend="aot_eager")(source)
            except Exception as err:
                outcomes.append(type(err))
                continue
            finally:
                torch._dynamo.reset()
            assert_allclose_td(saved, source)
            assert_allclose_td(TensorDict.from_consolidated(path), source)
            outcomes.append(None)
        assert outcomes[0] is outcomes[1]

    @pytest.mark.skipif(
        _IS_WINDOWS, reason="simulates the in-place write of Windows with a mock"
    )
    def test_consolidated_file_overwrite_replace_fails_no_recompile(self, tmp_path):
        # #3672: a second compiled in-place write, over a file of another
        # size, compiles nothing more
        filename = tmp_path / "td.bin"
        source = TensorDict(a=torch.arange(6.0), b=torch.ones(6, 2), batch_size=[6])

        def save(td):
            return td.consolidate(filename=filename)

        torch._dynamo.reset()
        try:
            compiled = torch.compile(save, backend="eager")
            frames = torch._dynamo.utils.counters["frames"]
            outcomes = []
            compiled_frames = []
            for old_size in (1, 600):
                TensorDict(a=torch.zeros(old_size)).consolidate(filename=filename)
                try:
                    with (
                        warnings.catch_warnings(),
                        mock.patch("os.replace", side_effect=PermissionError),
                    ):
                        warnings.simplefilter("ignore")
                        saved = compiled(source)
                except Exception as err:
                    outcomes.append(type(err))
                else:
                    assert_allclose_td(saved, source)
                    outcomes.append(None)
                compiled_frames.append(frames["total"])
        finally:
            torch._dynamo.reset()
        assert outcomes[0] is outcomes[1]
        if outcomes[0] is None:
            assert compiled_frames[1] == compiled_frames[0]

    @pytest.mark.skipif(
        _IS_WINDOWS, reason="simulates the in-place write of Windows with a mock"
    )
    @pytest.mark.parametrize(
        "num_threads,return_early", [(0, False), (2, False), (2, True)]
    )
    @pytest.mark.parametrize("moved", ["padded", "offset"])
    def test_consolidated_file_in_place_source_view(
        self, tmp_path, moved, num_threads, return_early
    ):
        # #3571: a source made of views into the file it overwrites, when the
        # file cannot be replaced and is written in place. The leaves that
        # need padding, and those that do not start at the beginning of the
        # file, are copied before the file changes: writing to a file keeps
        # the copies that consolidate() no longer makes in memory.
        filename = tmp_path / "td.bin"
        if moved == "padded":
            # the first leaf of the file needs padding and moves
            TensorDict(a=torch.zeros(3), b=torch.ones(3), batch_size=[3]).consolidate(
                filename=filename
            )
            original = TensorDict.from_consolidated(filename)
            source = TensorDict(a=original["b"], b=original["a"], batch_size=[3])
        else:
            # two leaves that do not start at the beginning of the file swap
            TensorDict(
                a=torch.zeros(4), b=torch.ones(4), c=torch.full((4,), 2.0)
            ).consolidate(filename=filename)
            original = TensorDict.from_consolidated(filename)
            source = TensorDict(a=original["a"], b=original["c"], c=original["b"])
        expected = source.clone()
        with mock.patch("os.replace", side_effect=PermissionError):
            saved = source.consolidate(
                filename=filename, num_threads=num_threads, return_early=return_early
            )
            if return_early:
                saved = saved.result()
        loaded = TensorDict.from_consolidated(filename)
        assert_allclose_td(saved, expected)
        assert_allclose_td(loaded, expected)

    @pytest.mark.parametrize("num_threads", [0, 2])
    @pytest.mark.parametrize("use_buffer", [False, True])
    @pytest.mark.parametrize("device", [None, "cpu"])
    @pytest.mark.parametrize("kind", ["tensordict", "nested", "tensorclass"])
    def test_consolidated_file_inplace_device(
        self, tmp_path, kind, device, use_buffer, num_threads
    ):
        # #3698: consolidate(filename=..., inplace=True) raised a TypeError,
        # after it wrote the file, on a tensordict with the device "cpu". It
        # returns the tensordict with its device, as it does without a device.
        a, b = torch.tensor([7, 8, 9]), torch.arange(3.0)
        if kind == "tensordict":
            td = TensorDict(a=a, b=b, batch_size=[3], device=device)
        elif kind == "nested":
            td = TensorDict(
                a=a, nested=TensorDict(b=b, deep=TensorDict(c=b + 1)), device=device
            )
        else:
            td = _AppendMemmapRows(x=a, label="a label", batch_size=[3], device=device)
        expected = td.clone()
        filename = tmp_path / "td.bin"
        result = td.consolidate(
            filename=filename,
            inplace=True,
            use_buffer=use_buffer,
            num_threads=num_threads,
        )
        assert result is td
        assert td.is_consolidated()
        if device is not None:
            device = torch.device(device)
        levels = [td]
        if kind == "nested":
            levels += [td["nested"], td["nested", "deep"]]
        for level in levels:
            assert level.is_locked
            assert level.device == device
        assert (td == expected).all()
        loaded = TensorDict.from_consolidated(filename)
        assert loaded.device == device
        assert (loaded == expected).all()

    @pytest.mark.parametrize("source", ["consolidate", "from_consolidated", "old_file"])
    def test_consolidated_file_unlocked_save_load(self, tmp_path, source):
        # #3920: once unlocked, a tensordict that maps a consolidated file was
        # saved leaf by leaf with the size of the file, which torch.load
        # rejected when it is not a whole number of leaf elements.
        expected = TensorDict(ab=torch.tensor([1.0, 2.0, 3.0]))
        filename = tmp_path / "td.bin"
        td = expected.consolidate(filename=filename)
        if source == "from_consolidated":
            td = TensorDict.from_consolidated(filename)
        elif source == "old_file":
            # the layout of older versions: the json is not padded
            data = filename.read_bytes()
            metadata_size = int.from_bytes(data[-8:], sys.byteorder)
            metadata = data[-8 - metadata_size : -8].rstrip(b" ")
            old_file = tmp_path / "old.bin"
            old_file.write_bytes(
                data[: -8 - metadata_size]
                + metadata
                + len(metadata).to_bytes(8, sys.byteorder)
            )
            assert old_file.stat().st_size % 4
            td = TensorDict.from_consolidated(old_file)
        td.unlock_()
        torch.save(td, tmp_path / "td.pt")
        assert_allclose_td(torch.load(tmp_path / "td.pt", weights_only=False), expected)

    @pytest.mark.skipif(
        _IS_WINDOWS, reason="simulates the in-place write of Windows with a mock"
    )
    @pytest.mark.parametrize("extra", range(1, 17))
    def test_consolidated_file_inplace_unlocked_save_load(self, tmp_path, extra):
        # #4003: a file that was written in place over a larger one has a gap
        # of any size after its leaves. Read back and unlocked, the tensordict
        # was saved with the size of this gap, which torch.load rejected.
        expected = TensorDict(ab=torch.tensor([1.0, 2.0, 3.0]))
        filename = tmp_path / "td.bin"
        expected.consolidate(filename=filename)
        size = filename.stat().st_size + extra
        filename.write_bytes(b"\xff" * size)
        with mock.patch("os.replace", side_effect=PermissionError):
            expected.consolidate(filename=filename)
        assert filename.stat().st_size == size
        td = TensorDict.from_consolidated(filename).unlock_()
        torch.save(td, tmp_path / "td.pt")
        assert_allclose_td(torch.load(tmp_path / "td.pt", weights_only=False), expected)

    @pytest.mark.skipif(
        _IS_WINDOWS, reason="simulates the in-place write of Windows with a mock"
    )
    @pytest.mark.parametrize("new", ["row", "copy", "longer_key"])
    def test_consolidated_file_inplace_keeps_source(self, tmp_path, new):
        # #4003: the first row of a tensordict, a copy of it, or the row with a
        # longer key is saved over the file that the tensordict maps, which
        # cannot be replaced. The padding of the new metadata lay over the last
        # rows if that file has no padding, as in older versions
        filename = tmp_path / "td.bin"
        for key in ("k" * n for n in range(1, 17)):
            # 17 bytes, saved as 24. The row is saved as 8 zeros
            x = (torch.arange(17) - 7).clamp(min=0).to(torch.uint8)
            expected = TensorDict({key: x}, batch_size=[17])
            expected.consolidate(filename=filename)
            data = filename.read_bytes()
            metadata_size = int.from_bytes(data[-8:], sys.byteorder)
            metadata = data[-8 - metadata_size : -8].rstrip(b" ")
            filename.unlink()
            filename.write_bytes(
                data[: -8 - metadata_size]
                + metadata
                + len(metadata).to_bytes(8, sys.byteorder)
            )
            source = TensorDict.from_consolidated(filename)
            row = source[:1]
            if new == "copy":
                row = row.clone()
            elif new == "longer_key":
                row = TensorDict({key + 8 * "k": row[key]}, batch_size=[1])
            expected_row = row.clone()
            with mock.patch("os.replace", side_effect=PermissionError):
                saved = row.consolidate(filename=filename)
            assert_allclose_td(source, expected)
            for result in (saved, TensorDict.from_consolidated(filename)):
                assert_allclose_td(result, expected_row)
                torch.save(result.unlock_(), tmp_path / "td.pt")
                loaded = torch.load(tmp_path / "td.pt", weights_only=False)
                assert_allclose_td(loaded, expected_row)
            filename.unlink()

    def test_consolidated_old_file_zero_numel_device(self, tmp_path):
        # #3920: from_consolidated of an older file without tensor bytes keeps
        # its leaves on the cpu under another default device.
        filename = tmp_path / "td.bin"
        TensorDict(a=torch.zeros(2, 0)).consolidate(filename=filename)
        data = filename.read_bytes()
        metadata_size = int.from_bytes(data[-8:], sys.byteorder)
        metadata = data[-8 - metadata_size : -8].rstrip(b" ")
        old_file = tmp_path / "old.bin"
        old_file.write_bytes(
            data[: -8 - metadata_size]
            + metadata
            + len(metadata).to_bytes(8, sys.byteorder)
        )
        assert old_file.stat().st_size % 16
        with torch.device("meta"):
            td = TensorDict.from_consolidated(old_file)
        assert td["a"].device == torch.device("cpu")
        assert td["a"].shape == (2, 0)
        # its storage is shared, as a map of the file is
        assert td["a"].is_shared()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert td.consolidate(share_memory=True) is td

    def test_consolidated_lazy_stack_names_serialized(self):
        td = lazy_stack(
            [
                TensorDict(a=torch.zeros(3), b={"c": torch.zeros(3, 2)}, batch_size=[3])
                for _ in range(2)
            ]
        ).consolidate()
        td.names = ["x", "y"]
        result = pickle.loads(pickle.dumps(td))
        assert result.names == ["x", "y"]
        assert result[0]["b"].names == ["y"]

    @pytest.mark.parametrize("save", ["pickle", "torch.save", "ForkingPickler"])
    @pytest.mark.parametrize(
        "kind",
        [
            "td",
            "tensorclass",
            "lazy_stack",
            pytest.param(
                "h5",
                marks=pytest.mark.skipif(not _has_h5py, reason="h5py not installed"),
            ),
        ],
    )
    def test_pickle_in_lock_block(self, kind, save, tmp_path):
        # #3578: a tensor collection can be pickled inside its own
        # `with data.unlock_():` or `with data.lock_():` block. The copy is in
        # no block, and the block of the original still ends as it should.
        x = torch.arange(3.0)
        if kind == "td":
            data = TensorDict(x=x, batch_size=[3])
        elif kind == "tensorclass":
            data = _AppendMemmapRows(x=x, label="a", batch_size=[3])
        elif kind == "lazy_stack":
            data = lazy_stack([TensorDict(x=x), TensorDict(x=x + 1)])
            x = torch.stack([x, x + 1])
        else:
            data = PersistentTensorDict.from_dict(
                {"x": x}, filename=tmp_path / "td.h5", batch_size=[3]
            )
        copies = []
        try:
            data.lock_()
            with data.unlock_():
                copy = _save_and_load(data, save)
                copies.append(copy)
                assert type(copy) is type(data)
                assert not copy.is_locked
                torch.testing.assert_close(copy.get("x"), x)
                with copy.lock_():
                    assert copy.is_locked
                assert not copy.is_locked
            assert data.is_locked
            data.unlock_()
            with data.lock_():
                copy = _save_and_load(data, save)
                copies.append(copy)
                assert copy.is_locked
                torch.testing.assert_close(copy.get("x"), x)
                with copy.unlock_():
                    assert not copy.is_locked
                assert copy.is_locked
            assert not data.is_locked
            # outside a block, as before
            copy = _save_and_load(data, save)
            copies.append(copy)
            assert not copy.is_locked
            torch.testing.assert_close(copy.get("x"), x)
        finally:
            if kind == "h5":
                for td in (data, *copies):
                    td.close()

    @pytest.mark.parametrize("save", ["pickle", "torch.save", "ForkingPickler"])
    @pytest.mark.parametrize(
        "op",
        [
            lambda td: td.flatten_keys(),
            lambda td: td.view(-1),
            lambda td: td.to(torch.float64),
        ],
        ids=["flatten_keys", "view", "to"],
    )
    def test_pickle_in_write_back_block(self, op, save):
        # #3578: the result of an operation can be pickled inside the block
        # that writes it back, and the block still writes it back.
        td = TensorDict(
            a=torch.zeros(3, 4),
            n=TensorDict(b=torch.zeros(3, 4), batch_size=[3, 4]),
            batch_size=[3, 4],
        )
        with op(td) as other:
            copy = _save_and_load(other, save)
            assert copy.batch_size == other.batch_size
            assert_allclose_td(copy, other)
            for key in list(other.keys(True, True)):
                other[key] = other[key] + 1
            with copy.lock_():
                assert copy.is_locked
            assert not copy.is_locked
        assert (td == 1).all()
        assert (copy == 0).all()

    @pytest.mark.parametrize("save", ["pickle", "torch.save", "ForkingPickler"])
    def test_pickle_in_to_module_block(self, save):
        # #3578: `with params.to_module(module) as swapped:` is a block of the
        # tensordict that to_module returns, which holds the parameters that
        # the module had. It can be pickled inside the block.
        module = nn.Linear(2, 2)
        weight = module.weight.detach().clone()
        params = TensorDict.from_module(module).data.clone().zero_()
        with params.to_module(module) as swapped:
            assert (module.weight == 0).all()
            copy = _save_and_load(swapped, save)
            torch.testing.assert_close(copy["weight"].data, weight)
            torch.testing.assert_close(
                _save_and_load(params, save)["weight"], params["weight"]
            )
        torch.testing.assert_close(module.weight.data, weight)

    def test_to_device_batch_size_nested_only(self):
        # When the device changes and the root holds only nested tensordicts,
        # their leaves are checked against the new batch size too (#2324)
        td = TensorDict(
            nested=TensorDict(a=torch.zeros(2, 3), batch_size=[2]), batch_size=[2]
        )
        with pytest.raises(RuntimeError, match="incompatible with the batch-size"):
            td.to("meta", batch_size=[5])
        result = td.to("meta", batch_size=[2, 3])
        assert result.batch_size == (2, 3)
        assert result["nested"].batch_size == (2, 3)
        assert result["nested", "a"].device == torch.device("meta")
        td = TensorDict(
            nested=lazy_stack(
                [TensorDict(a=torch.zeros(3)), TensorDict(a=torch.zeros(3))]
            ),
            batch_size=[2],
        )
        with pytest.warns(FutureWarning, match="Starting with TensorDict 0.17"):
            result = td.to("meta", batch_size=[2, 3])
        assert result.batch_size == (2, 3)
        assert result["nested"].batch_size == (2, 3)

    @pytest.mark.parametrize("dest", ["meta", torch.float64])
    def test_to_device_batch_size_inplace(self, dest):
        # to(device, inplace=True, batch_size=...) moves the tensordict and
        # sets its batch size as the setter does (#2374)
        td = TensorDict(
            a=torch.zeros(2, 3),
            nested=TensorDict(b=torch.zeros(2, 3, 4), batch_size=[2, 3, 4]),
            batch_size=[2],
            names=["r"],
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert td.to(dest, inplace=True, batch_size=[2, 3]) is td
        assert td.batch_size == (2, 3)
        assert td.names == ["r", None]
        assert td["nested"].batch_size == (2, 3, 4)
        for leaf in (td["a"], td["nested", "b"]):
            if dest == "meta":
                assert leaf.device == torch.device("meta")
            else:
                assert leaf.dtype == torch.float64
        with pytest.raises(RuntimeError, match="incompatible with the batch-size"):
            td.to(dest, inplace=True, batch_size=[5])

    @pytest.mark.parametrize(
        "names,nested_batch_size,batch_size,result_nested_batch_size,warns",
        [
            # nested batch sizes that the setter would keep and names warn
            (None, [2, 3, 4], [2, 3], [2, 3], True),
            (["r"], [2], [2, 3], [2, 3], True),
            (["r"], [2], [2], [2], True),
            (None, [2, 3], [2], [2], True),
            # the result stays the same in 0.17
            (None, [2], [2, 3], [2, 3], False),
            (None, [2, 3], [2, 3], [2, 3], False),
            (None, [2], [2], [2], False),
        ],
    )
    @pytest.mark.parametrize("dest", ["meta", torch.float64])
    def test_to_device_batch_size_future_warning(
        self,
        names,
        nested_batch_size,
        batch_size,
        result_nested_batch_size,
        warns,
        dest,
    ):
        # When the device or dtype changes, to(batch_size=...) will keep the
        # nested batch sizes and the names in 0.17 (#2374)
        td = TensorDict(
            a=torch.zeros(2, 3, 4),
            nested=TensorDict(b=torch.zeros(2, 3, 4), batch_size=nested_batch_size),
            batch_size=[2],
            names=names,
        )
        if warns:
            with pytest.warns(FutureWarning, match="Starting with TensorDict 0.17"):
                result = td.to(dest, batch_size=batch_size)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                result = td.to(dest, batch_size=batch_size)
        assert result.batch_size == torch.Size(batch_size)
        assert result["nested"].batch_size == torch.Size(result_nested_batch_size)
        assert result.names == [None] * len(batch_size)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            td.to(dest)
            td.to(dest, inplace=True, batch_size=batch_size)

    @pytest.mark.parametrize("consolidated", [False, True])
    def test_to_batch_size_unchanged(self, consolidated, monkeypatch):
        td = TensorDict(a=torch.zeros(2, 3), batch_size=[2], device="cpu")
        if consolidated:
            td = td.consolidate()

        def check_new_batch_size(*args):
            raise AssertionError("unchanged batch sizes should not check every leaf")

        monkeypatch.setattr(type(td), "_check_new_batch_size", check_new_batch_size)
        assert td.to("cpu", batch_size=[2]) is td
        assert td.to("cpu", batch_size=torch.Size([2])) is td

    @pytest.mark.parametrize("locked", [False, True])
    def test_to_device_walks_once(self, monkeypatch, locked):
        # to() walks an unlocked tree once. A locked tree caches its leaves,
        # so it keeps the cheap first walk through _items_list.
        td = TensorDict(
            a=torch.zeros(2, device="meta"),
            b=torch.zeros(2),
            nested=TensorDict(c=torch.zeros(2, 3), batch_size=[2]),
            batch_size=[2],
            names=["x"],
        )
        if locked:
            td.lock_()
        else:

            def items_list(*args, **kwargs):
                raise AssertionError("to() should walk an unlocked tree once")

            monkeypatch.setattr(type(td), "_items_list", items_list)
        result = td.to("meta")
        assert result.device == torch.device("meta")
        assert result["nested"].device == torch.device("meta")
        assert result.is_locked is locked
        assert result["nested"].is_locked is locked
        assert result.names == ["x"]
        assert result["b"].device == torch.device("meta")
        assert result["nested", "c"].device == torch.device("meta")

    def test_to_cpu_skips_leaves_already_there(self, monkeypatch):
        # A device-less tree whose leaves are on the CPU already: to("cpu")
        # returns them as they are, without calling Tensor.to
        td = TensorDict(
            a=torch.zeros(2),
            nested=TensorDict(c=torch.zeros(2, 3), batch_size=[2]),
            batch_size=[2],
        )
        assert td.device is None
        moved = []
        tensor_to = torch.Tensor.to

        def counting_to(tensor, *args, **kwargs):
            moved.append(tensor.device.type)
            return tensor_to(tensor, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "to", counting_to)
        result = td.to("cpu")
        assert moved == []
        assert result.device == torch.device("cpu")
        assert result["nested"].device == torch.device("cpu")
        assert result["a"] is td["a"]
        assert result["nested", "c"] is td["nested", "c"]

    @pytest.mark.parametrize(
        "args,kwargs,leaf_non_blocking,synced",
        [
            (("meta", torch.float64, False), {}, False, False),
            ((torch.float64, False), {}, False, False),
            ((torch.zeros((), dtype=torch.float64), False), {}, False, False),
            (("meta", torch.float64), {"non_blocking": False}, False, False),
            (("meta", torch.float64), {}, True, True),
            (("meta", torch.float64), {"non_blocking": True}, True, False),
            # A positional True is ignored (the 0.17 FutureWarning)
            (("meta", torch.float64, True), {}, True, True),
        ],
    )
    @pytest.mark.parametrize("kind", ["td", "sub", "view"])
    def test_to_positional_non_blocking(
        self, monkeypatch, args, kwargs, leaf_non_blocking, synced, kind
    ):
        # td.to("meta", torch.float64, False) copies the leaves as
        # non_blocking=False does (#2958)
        td = TensorDict(
            a=torch.zeros(2),
            nested=TensorDict(c=torch.zeros(2, 3), batch_size=[2]),
            batch_size=[2],
        )
        if kind == "sub":
            td = td._get_sub_tensordict(slice(None))
        elif kind == "view":
            with legacy_lazy_mode():
                td = td.unsqueeze(0)
            assert isinstance(td, _CustomOpTensorDict)
        calls = []
        tensor_to = torch.Tensor.to

        def spy_to(tensor, *args, **kwargs):
            calls.append(kwargs.get("non_blocking"))
            return tensor_to(tensor, *args, **kwargs)

        syncs = []
        monkeypatch.setattr(torch.Tensor, "to", spy_to)
        monkeypatch.setattr(
            TensorDictBase, "_sync_all", lambda self: syncs.append(True)
        )
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = td.to(*args, **kwargs)
        future = [x for x in w if issubclass(x.category, FutureWarning)]
        if args[-1] is True:
            assert len(future) == 1
            assert "positional non_blocking=True" in str(future[0].message)
            assert future[0].filename == __file__
        else:
            assert future == []
        assert calls and set(calls) == {leaf_non_blocking}
        assert bool(syncs) is synced
        assert result["a"].dtype == torch.float64
        assert result["nested", "c"].dtype == torch.float64

    @pytest.mark.parametrize(
        "kind",
        [
            "flat",
            "nested",
            "nested_device",
            "locked",
            "empty",
            "names",
            "nested_names",
            "lazy",
            "non_tensor",
            "unbatched",
            "params",
            "tensorclass",
        ],
    )
    @pytest.mark.parametrize(
        "args,kwargs",
        [
            (("cpu",), {}),
            ((torch.device("cpu"),), {"non_blocking": True}),
            ((torch.float64,), {}),
            (("cpu", torch.float64), {}),
            (("meta",), {}),
        ],
    )
    def test_to_dense_tree_matches_general_path(self, kind, args, kwargs, monkeypatch):
        # to() on a tree of exact TensorDicts without dim names rebuilds it
        # in one pass, with the target device on every node, and hands the
        # other entries to _apply_nest: the result is the one of the generic
        # walk.
        def make():
            leaves = {"a": torch.zeros(2, 3), "b": torch.ones(2)}
            if kind == "flat":
                return TensorDict(leaves, batch_size=[2])
            if kind == "empty":
                return TensorDict(batch_size=[2])
            if kind == "params":
                return TensorDictParams(TensorDict(leaves, batch_size=[2]))
            sub = {"c": torch.zeros(2, 4), "d": {"e": torch.ones(2, 1)}}
            td = TensorDict({**leaves, "nested": sub}, batch_size=[2])
            if kind == "nested_device":
                td["other"] = TensorDict(f=torch.zeros(2), batch_size=[2], device="cpu")
            elif kind == "locked":
                td.lock_()
            elif kind == "names":
                td.names = ["x"]
            elif kind == "nested_names":
                td["nested"].names = ["x"]
            elif kind == "lazy":
                td["lazy"] = lazy_stack(
                    [TensorDict(f=torch.zeros(3)), TensorDict(f=torch.ones(3))]
                )
            elif kind == "non_tensor":
                td["nested", "s"] = NonTensorData("s", batch_size=[2])
            elif kind == "unbatched":
                td["nested", "u"] = tensordict.UnbatchedTensor(torch.zeros(5))
            elif kind == "tensorclass":

                @tensorclass
                class Holder:
                    x: torch.Tensor
                    td: TensorDict

                return Holder(x=torch.zeros(2), td=td, batch_size=[2])
            return td

        td = make()
        with monkeypatch.context() as m:
            m.setattr(TensorDict, "_is_dense_node", lambda self: False)
            expected = td.to(*args, **kwargs)
        walked = []
        apply_nest = TensorDictBase._apply_nest

        def record_apply_nest(self, *a, **kw):
            walked.append(type(self))
            return apply_nest(self, *a, **kw)

        monkeypatch.setattr(TensorDictBase, "_apply_nest", record_apply_nest)
        result = td.to(*args, **kwargs)
        if kind in ("flat", "nested", "nested_device", "locked", "empty"):
            assert walked == []
        assert type(result) is type(expected)
        if is_tensorclass(td):
            td, result, expected = (
                td._tensordict,
                result._tensordict,
                expected._tensordict,
            )
        assert list(result.keys(True)) == list(expected.keys(True))
        nodes = [k for k in result.keys(True) if is_tensor_collection(result[k])]
        for key in [()] + nodes:
            r = result[key] if key else result
            e = expected[key] if key else expected
            assert type(r) is type(e)
            assert r.batch_size == e.batch_size
            assert r.device == e.device
            assert r.names == e.names
            assert r.is_locked == e.is_locked
        for key in result.keys(True, True):
            r, e = result.get(key), expected.get(key)
            assert type(r) is type(e)
            if isinstance(r, torch.Tensor):
                assert (r.dtype, r.device, r.shape) == (e.dtype, e.device, e.shape)
                assert (r is td.get(key)) == (e is td.get(key))

    def test_sub_to_batch_size_same_device(self):
        source = TensorDict(a=torch.zeros(4, 2, 3), batch_size=[4, 2], device="cpu")
        td = source._get_sub_tensordict(0)
        assert td.to("cpu") is td
        assert td.to("cpu", batch_size=[2]) is td
        result = td.to("cpu", batch_size=[2, 3])
        assert type(result) is TensorDict
        assert result.batch_size == (2, 3)
        assert source.batch_size == (4, 2)
        assert td.batch_size == (2,)
        torch.testing.assert_close(result["a"], td["a"])
        with pytest.raises(RuntimeError, match="incompatible with the batch-size"):
            td.to("cpu", batch_size=[5])

    def test_to_batch_size_nested_lazy(self):
        nested = lazy_stack(
            [TensorDict(a=torch.zeros(3), batch_size=[]) for _ in range(2)]
        )
        td = TensorDict(nested=nested, batch_size=[2], device="cpu")
        with pytest.raises(RuntimeError, match="Modifying the batch size of a lazy"):
            td.to("cpu", batch_size=[2, 3])

    @pytest.mark.parametrize("locked", [False, True])
    @pytest.mark.parametrize("batch_size", [[2], [2, 3]])
    @pytest.mark.parametrize("dest", ["meta", torch.float64])
    def test_to_device_batch_size_nested_lazy(self, locked, batch_size, dest):
        # to(device_or_dtype, batch_size=...) moves the leaves of a nested
        # lazy stack, locked or not (#2374)
        td = TensorDict(
            lazy=lazy_stack(
                [
                    TensorDict(
                        x=torch.zeros(3),
                        n=TensorDict(w=torch.zeros(3, 1), batch_size=[3]),
                    )
                    for _ in range(2)
                ]
            ),
            y=torch.zeros(2, 3),
            batch_size=[2],
        )
        if locked:
            td.lock_()
        with pytest.warns(FutureWarning, match="turns nested lazy stacks into"):
            result = td.to(dest, batch_size=batch_size)
        assert result.batch_size == torch.Size(batch_size)
        assert result.is_locked is locked
        leaves = list(result.values(True, True))
        assert len(leaves) == 3
        for leaf in leaves:
            if dest == "meta":
                assert leaf.device == torch.device("meta")
            else:
                assert leaf.dtype == torch.float64

    @pytest.mark.skipif(not _has_h5py, reason="h5py needed for persistent tensordicts")
    def test_persistent_to_batch_size_same_device(self, tmp_path):
        td = PersistentTensorDict.from_dict(
            {"a": torch.zeros(2, 3)},
            filename=tmp_path / "td.h5",
            batch_size=[2],
            device="cpu",
        )
        try:
            assert td.to("cpu", batch_size=[2]) is td
            assert td.to("cpu", batch_size=[2, 3]) is td
            assert td.batch_size == (2, 3)
            torch.testing.assert_close(td["a"], torch.zeros(2, 3))
            with pytest.raises(RuntimeError, match="mismatch"):
                td.to("cpu", batch_size=[5])
            assert td.batch_size == (2, 3)
        finally:
            td.close()

    @pytest.mark.parametrize("lazy", [False, True])
    @pytest.mark.parametrize("in_parent", [False, True])
    @pytest.mark.parametrize("use_prefix", [False, True])
    def test_consolidated_memmap_pickle(self, tmpdir, lazy, in_parent, use_prefix):
        # memmap_ moves the leaves out of the consolidated storage: pickles
        # must see later writes and stay self-contained (#2317)
        if lazy:
            td = LazyStackedTensorDict(
                *[
                    TensorDict(a=torch.zeros(3), b={"c": torch.ones(3)})
                    for _ in range(2)
                ]
            )
        else:
            td = TensorDict(
                a=torch.zeros(2, 3), b={"c": torch.ones(2, 3)}, batch_size=[2]
            )
        td = td.consolidate(metadata=True)
        prefix = Path(tmpdir) / "memmap" if use_prefix else None
        if in_parent:
            parent = TensorDict(td=td, batch_size=[2]).lock_()
            parent.memmap_(prefix)
        else:
            td.memmap_(prefix)
        td.apply_(lambda x: x.fill_(5))
        data = pickle.dumps(parent if in_parent else td)
        if use_prefix:
            shutil.rmtree(prefix)
        td_rt = pickle.loads(data)
        if in_parent:
            td_rt = td_rt["td"]
        assert (td_rt == 5).all()
        assert td.is_locked
        assert not td.is_consolidated()

    def test_consolidated_inplace_write_stays_consolidated(self):
        td = TensorDict(a=torch.zeros(3), b={"c": torch.ones(3)}).consolidate()
        td["a"].add_(1)
        td.set_(("b", "c"), torch.full((3,), 2.0))
        assert td.is_consolidated()
        td_rt = pickle.loads(pickle.dumps(td))
        assert (td_rt["a"] == 1).all()
        assert (td_rt["b", "c"] == 2).all()

    @pytest.mark.parametrize(
        "write",
        [
            "set",
            "set_new",
            "set_non_tensor",
            "set_non_tensor_inplace",
            "set_nested",
            "del",
            "update",
            "select",
            "select_nested",
            "exclude",
            "exclude_nested",
            "popitem",
        ],
    )
    def test_consolidated_unpickled_write_pickle(self, write):
        # https://github.com/pytorch/tensordict/issues/2503
        td = TensorDict(
            x=torch.zeros(3), s="hello", n={"z": torch.zeros(3)}, batch_size=[3]
        ).consolidate()
        td_rt = pickle.loads(pickle.dumps(td))
        assert not td_rt.is_locked
        assert td_rt.is_consolidated()
        expected = td_rt.to_tensordict()
        if write == "set":
            td_rt["x"] = expected["x"] = torch.ones(3)
        elif write == "set_new":
            td_rt["y"] = expected["y"] = torch.ones(3)
        elif write == "set_non_tensor":
            td_rt["s"] = expected["s"] = "bye"
        elif write == "set_non_tensor_inplace":
            td_rt.set_("s", "bye")
            expected["s"] = "bye"
        elif write == "set_nested":
            td_rt["n", "z"] = expected["n", "z"] = torch.ones(3)
        elif write == "del":
            del td_rt["x"]
            del expected["x"]
        elif write == "update":
            td_rt.update({"x": torch.ones(3)})
            expected["x"] = torch.ones(3)
        elif write == "select":
            td_rt.select("x", "s", inplace=True)
            expected = expected.select("x", "s")
        elif write == "select_nested":
            td_rt.select("s", ("n", "z"), inplace=True)
            expected = expected.select("s", ("n", "z"))
        elif write == "exclude":
            td_rt.exclude("x", inplace=True)
            expected = expected.exclude("x")
        elif write == "exclude_nested":
            td_rt.exclude(("n", "z"), inplace=True)
            expected = expected.exclude(("n", "z"))
        elif write == "popitem":
            key, _ = td_rt.popitem()
            del expected[key]
        assert not td_rt.is_consolidated()
        td_rt2 = pickle.loads(pickle.dumps(td_rt))
        assert set(td_rt2.keys(True, True)) == set(expected.keys(True, True))
        assert_allclose_td(td_rt2.exclude("s"), expected.exclude("s"))
        assert td_rt2["s"] == expected["s"]
        # A copy that is not written to stays consolidated
        assert pickle.loads(pickle.dumps(td)).is_consolidated()

    @pytest.mark.parametrize("load", ["pickle", "mmap"])
    @pytest.mark.parametrize(
        "write",
        [
            "data",
            "data_int",
            "update_",
            "nested",
            "stack_row",
            "set_at_",
            "td_update_",
            "lazy_member",
        ],
    )
    def test_consolidated_unpickled_non_tensor_entry_write(self, write, load, tmp_path):
        # #3892: a write through a non-tensor entry of an unpickled
        # consolidated copy left is_consolidated() True, and the next pickle
        # gave back the old value
        if write == "lazy_member":
            td = lazy_stack(
                [TensorDict(a=torch.zeros(()), s="old") for _ in range(2)]
            ).consolidate()
        else:
            td = TensorDict(
                a=torch.zeros(2),
                s="old",
                n=NonTensorData(3),
                sub=TensorDict(s="old", batch_size=[2]),
                st=NonTensorStack("old", "old"),
                batch_size=[2],
            ).consolidate()
        if load == "pickle":
            copy = pickle.loads(pickle.dumps(td))
        else:
            torch.save(td, tmp_path / "td.pt")
            copy = torch.load(tmp_path / "td.pt", mmap=True, weights_only=False)
        assert copy.is_consolidated()
        expected = copy.exclude("a").to_dict()
        if write == "data":
            copy.get("s").data = expected["s"] = "new"
        elif write == "data_int":
            copy.get("n").data = expected["n"] = 4
        elif write == "update_":
            copy.get("s").update_(NonTensorData("new"))
            expected["s"] = "new"
        elif write == "nested":
            copy.get(("sub", "s")).data = expected["sub"]["s"] = "new"
        elif write == "stack_row":
            copy.get("st")[0].data = "new"
            expected["st"] = ["new", "old"]
        elif write == "set_at_":
            copy.set_at_("st", "new", 0)
            expected["st"] = ["new", "old"]
        elif write == "td_update_":
            copy.update_(TensorDict(s="new", batch_size=[2]))
            expected["s"] = "new"
        elif write == "lazy_member":
            copy.tensordicts[0].get("s").data = "new"
            expected["s"] = ["new", "old"]
        assert copy.exclude("a").to_dict() == expected
        assert not copy.is_consolidated()
        again = pickle.loads(pickle.dumps(copy))
        assert again.exclude("a").to_dict() == expected
        buffer = io.BytesIO()
        torch.save(copy, buffer)
        buffer.seek(0)
        again = torch.load(buffer, weights_only=False)
        assert again.exclude("a").to_dict() == expected

    def test_consolidated_unpickled_non_tensor_entry_link(self):
        # #3892: the link from a non-tensor entry of an unpickled consolidated
        # copy to the copy is weak, and no copy of the entry carries it
        td = TensorDict(a=torch.zeros(2), s="old", batch_size=[2]).consolidate()
        copy = pickle.loads(pickle.dumps(td))
        entry = copy.get("s")
        for other in (
            pickle.loads(pickle.dumps(entry)),
            entry.clone(),
            deepcopy(entry),
            entry.copy(),
        ):
            assert "_consolidated_holder" not in other.__dict__
            other.data = "new"
        assert copy.is_consolidated()
        assert pickle.loads(pickle.dumps(copy))["s"] == "old"
        # The entry does not keep the copy alive, and a write after the copy is
        # gone does not raise
        copy_ref = weakref.ref(copy)
        del copy
        gc.collect()
        assert copy_ref() is None
        entry.data = "new"
        assert entry.data == "new"

    def test_consolidated_locking_behavior(self):
        """Test that consolidated TensorDicts are automatically locked and unlock properly."""
        td = TensorDict(
            {
                "a": torch.zeros(1, 1),
                "b": {"c": torch.zeros(1, 1)},
                "d": "a string!",
            },
            device="cpu",
            batch_size=[1],
        )

        # Test that consolidation automatically locks the TensorDict
        td_consolidated = td.consolidate()
        assert td_consolidated.is_consolidated()
        assert td_consolidated.is_locked

        # Test that modifications are blocked when locked
        with pytest.raises(RuntimeError, match=re.escape(_LOCK_ERROR)):
            td_consolidated["new_key"] = torch.ones(1, 1)

        with pytest.raises(RuntimeError, match=re.escape(_LOCK_ERROR)):
            td_consolidated.set("new_key", torch.ones(1, 1))

        with pytest.raises(RuntimeError, match=re.escape(_LOCK_ERROR)):
            td_consolidated.update({"new_key": torch.ones(1, 1)})

        # Test that in-place modifications are still allowed
        td_consolidated.set("a", torch.ones(1, 1), inplace=True)
        assert (td_consolidated["a"] == 1).all()

        # Test that unlocking removes consolidated metadata
        td_consolidated.unlock_()
        assert not td_consolidated.is_locked
        assert not td_consolidated.is_consolidated()

        # Test that modifications are now allowed
        td_consolidated["new_key"] = torch.ones(1, 1)
        assert "new_key" in td_consolidated

        # Test that device transfer maintains locking
        td_consolidated = td.consolidate()
        td_consolidated_device = td_consolidated.to("cpu")  # Should stay on CPU
        assert td_consolidated_device.is_consolidated()
        assert td_consolidated_device.is_locked

        # Test that unlocking after device transfer removes consolidated metadata
        td_consolidated_device.unlock_()
        assert not td_consolidated_device.is_consolidated()
        assert not td_consolidated_device.is_locked

    def test_consolidated_locking_with_context_manager(self):
        """Test consolidated TensorDict locking behavior with context managers."""
        td = TensorDict(
            {
                "a": torch.zeros(1, 1),
                "b": {"c": torch.zeros(1, 1)},
            },
            device="cpu",
            batch_size=[1],
        )

        td_consolidated = td.consolidate()

        # Test that we can temporarily unlock for modifications
        with td_consolidated.unlock_():
            assert not td_consolidated.is_locked
            assert not td_consolidated.is_consolidated()
            td_consolidated["new_key"] = torch.ones(1, 1)

        # After context manager, should be locked again but not consolidated
        assert td_consolidated.is_locked
        assert not td_consolidated.is_consolidated()

        # Test that we can't modify after context manager
        with pytest.raises(RuntimeError, match=re.escape(_LOCK_ERROR)):
            td_consolidated["another_key"] = torch.ones(1, 1)

    def test_consolidated_locking_nested(self):
        """Test that nested TensorDicts in consolidated structures are properly locked."""
        td = TensorDict(
            {
                "a": torch.zeros(1, 1),
                "b": TensorDict({"c": torch.zeros(1, 1)}, batch_size=[1]),
            },
            device="cpu",
            batch_size=[1],
        )

        td_consolidated = td.consolidate()
        assert td_consolidated.is_consolidated()
        assert td_consolidated.is_locked
        assert td_consolidated["b"].is_locked

        # Test that nested modifications are blocked
        with pytest.raises(RuntimeError, match=re.escape(_LOCK_ERROR)):
            td_consolidated["b"]["new_key"] = torch.ones(1, 1)

        # Test that unlocking propagates to nested structures
        td_consolidated.unlock_()
        assert not td_consolidated.is_consolidated()
        assert not td_consolidated.is_locked
        assert not td_consolidated["b"].is_locked

        # Test that nested modifications are now allowed
        td_consolidated["b"]["new_key"] = torch.ones(1, 1)
        assert "new_key" in td_consolidated["b"]

    def test_consolidated_locking_device_transfer(self):
        """Test that device transfers maintain consolidated locking behavior."""
        td = TensorDict(
            {
                "a": torch.zeros(1, 1),
                "b": {"c": torch.zeros(1, 1)},
            },
            device="cpu",
            batch_size=[1],
        )

        td_consolidated = td.consolidate()

        # Test device transfer maintains consolidated state and locking
        td_transferred = td_consolidated.to("cpu")  # Should stay on CPU
        assert td_transferred.is_consolidated()
        assert td_transferred.is_locked

        # Test that modifications are blocked
        with pytest.raises(RuntimeError, match=re.escape(_LOCK_ERROR)):
            td_transferred["new_key"] = torch.ones(1, 1)

        # Test that unlocking removes consolidated metadata
        td_transferred.unlock_()
        assert not td_transferred.is_consolidated()
        assert not td_transferred.is_locked

        # Test that modifications are now allowed
        td_transferred["new_key"] = torch.ones(1, 1)
        assert "new_key" in td_transferred

    def test_consolidated_locking_issue_1406_reproduction(self):
        """Test reproduction of the issue described in #1406."""
        # This test reproduces the scenario from the GitHub issue
        a = TensorDict({"a": torch.zeros(1, 1)}, device="cpu", batch_size=[1])
        a_consolidated = a.consolidate()

        # Add a new key to the original (non-consolidated) TensorDict
        a["b"] = torch.ones(1, 1)

        # Try to add the same key to the consolidated TensorDict - should fail
        with pytest.raises(RuntimeError, match=re.escape(_LOCK_ERROR)):
            a_consolidated["b"] = torch.ones(1, 1)

        # Unlock the consolidated TensorDict to allow modifications
        a_consolidated.unlock_()
        a_consolidated["b"] = torch.ones(1, 1)

        # Now both should have the same content
        assert (a["a"] == a_consolidated["a"]).all()
        assert (a["b"] == a_consolidated["b"]).all()

        # The consolidated TensorDict should no longer be consolidated
        assert not a_consolidated.is_consolidated()

    _CONTEXT_MANAGER_OPS = (
        "unlock_",
        "lock_",
        "to_module",
        "flatten_keys",
        "view",
        "to",
        "unsqueeze",
        "tensorclass_unlock_",
        "tensorclass_view",
    )

    @staticmethod
    def _context_manager_writes_back(op, exc_type):
        # Runs ``with <op> as result:`` with a body that writes to ``result``
        # and then raises ``exc_type``, unless it is None. Checks that
        # ``exc_type`` leaves the block and that to_module, lock_ and unlock_
        # are undone. Returns whether the write shows in the source.
        class Sample(TensorClass):
            a: torch.Tensor

        td = TensorDict(
            a=torch.zeros(3, 1), b={"c": torch.zeros(3, 1)}, batch_size=[3, 1]
        )
        if op.startswith("tensorclass"):
            td = Sample(a=torch.zeros(3, 1), batch_size=[3, 1])
        module = torch.nn.Linear(2, 2)
        weight, bias = module.weight, module.bias
        zeros = TensorDict.from_module(module).data.clone().zero_()
        if op.endswith("unlock_"):
            block = td.lock_().unlock_()
        elif op == "lock_":
            block = td.lock_()
        elif op == "to_module":
            block = zeros.to_module(module)
        elif op == "flatten_keys":
            block = td.flatten_keys()
        elif op.endswith("view"):
            block = td.view(-1)
        elif op == "to":
            block = td.to(torch.float64)
        elif op == "unsqueeze":
            block = td.unsqueeze(0)
        was_locked = op.endswith("unlock_")
        with contextlib.nullcontext() if exc_type is None else pytest.raises(exc_type):
            with block as result:
                if op == "to_module":
                    assert (module.weight == 0).all()
                elif op.endswith("lock_"):
                    assert td.is_locked is not was_locked
                else:
                    result.set("a", result.get("a") + 1)
                if exc_type is not None:
                    raise exc_type
        assert td.is_locked is was_locked
        assert module.weight is weight
        assert module.bias is bias
        queue = block._tensordict if op.startswith("tensorclass") else block
        assert not queue._last_op_queue
        assert td.batch_size == torch.Size([3, 1])
        assert td.get("a").dtype == torch.float32
        return bool((td.get("a") == 1).all())

    @pytest.mark.parametrize(
        "exc_type",
        [KeyboardInterrupt, SystemExit, GeneratorExit, asyncio.CancelledError],
    )
    @pytest.mark.parametrize("op", _CONTEXT_MANAGER_OPS)
    def test_context_manager_base_exception(self, op, exc_type):
        # #3577: Ctrl-C, sys.exit() and the other exceptions that are not an
        # Exception leave a with block as they are, not as a RuntimeError, and
        # the block ends as it does for an Exception: to_module, lock_ and
        # unlock_ are undone, and the other ops do not write back
        assert not self._context_manager_writes_back(op, exc_type)

    @pytest.mark.parametrize("op", _CONTEXT_MANAGER_OPS)
    def test_context_manager_exception_and_normal_exit(self, op):
        # #3577: the with blocks that already work keep their behaviour. No op
        # writes back after an Exception, and the ops that write back do so
        # when the block ends normally
        assert not self._context_manager_writes_back(op, ValueError)
        writes_back = op in (
            "flatten_keys",
            "view",
            "to",
            "unsqueeze",
            "tensorclass_view",
        )
        assert self._context_manager_writes_back(op, None) is writes_back

    def test_context_manager_generator_close(self):
        # #3577: a generator that is suspended in a with block can be closed,
        # and the block is undone
        td = TensorDict(a=torch.zeros(3), batch_size=[3]).lock_()

        def rows():
            with td.unlock_():
                yield

        generator = rows()
        next(generator)
        assert not td.is_locked
        generator.close()
        assert td.is_locked
        assert not td._last_op_queue

    def test_context_manager_sys_exit_code(self):
        # #3577: sys.exit() in a with block exits with its own code, not with
        # the code 1 of an uncaught RuntimeError
        code = (
            "import sys, torch, tensordict\n"
            "td = tensordict.TensorDict(a=torch.zeros(3), batch_size=[3]).lock_()\n"
            "with td.unlock_():\n"
            "    sys.exit(3)\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
        )
        assert result.returncode == 3, result.stderr

    _EXIT_STACK_OPS = (
        "unlock_",
        "lock_",
        "to_module",
        "view",
        "flatten_keys",
        "tensorclass_unlock_",
    )

    @staticmethod
    def _exit_stack_block(op):
        # Returns the source, the block that op makes of it, a module with
        # its weight, and whether the source is locked before the block
        class Sample(TensorClass):
            a: torch.Tensor

        td = TensorDict(a={"b": torch.zeros(3, 1)}, batch_size=[3, 1])
        if op == "tensorclass_unlock_":
            td = Sample(a=torch.zeros(3, 1), batch_size=[3, 1])
        module = torch.nn.Linear(2, 2)
        weight = module.weight
        if op.endswith("unlock_"):
            block = td.lock_().unlock_()
        elif op == "lock_":
            block = td.lock_()
        elif op == "to_module":
            block = TensorDict.from_module(module).data.clone().zero_()
            block = block.to_module(module)
        elif op == "view":
            block = td.view(-1)
        elif op == "flatten_keys":
            block = td.flatten_keys()
        return td, block, module, weight, op.endswith("unlock_")

    @pytest.mark.parametrize("exc_type", [None, ValueError, KeyboardInterrupt])
    @pytest.mark.parametrize("op", _EXIT_STACK_OPS)
    def test_context_manager_exit_stack(self, op, exc_type):
        # #3646: contextlib.ExitStack closes the block as a with statement
        # does, and does not raise "Converting a tensordict to boolean"
        td, block, module, weight, was_locked = self._exit_stack_block(op)
        with contextlib.nullcontext() if exc_type is None else pytest.raises(exc_type):
            with contextlib.ExitStack() as stack:
                result = stack.enter_context(block)
                if op == "to_module":
                    assert (module.weight == 0).all()
                elif op.endswith("lock_"):
                    assert td.is_locked is not was_locked
                elif op == "view":
                    result["a", "b"] = result["a", "b"] + 1
                else:
                    result["a.b"] = result["a.b"] + 1
                if exc_type is not None:
                    raise exc_type
        assert td.is_locked is was_locked
        assert module.weight is weight
        if op in ("view", "flatten_keys"):
            assert (td["a", "b"] == int(exc_type is None)).all()
        queue = block._tensordict if op.startswith("tensorclass") else block
        assert not queue._last_op_queue

    def test_context_manager_async_exit_stack(self):
        # #3646: contextlib.AsyncExitStack closes the block too
        td = TensorDict(a={"b": torch.zeros(3)}, batch_size=[3]).lock_()

        async def run():
            async with contextlib.AsyncExitStack() as stack:
                stack.enter_context(td.unlock_())
                assert not td.is_locked
                td["c"] = torch.ones(3)

        asyncio.run(run())
        assert td.is_locked
        assert (td["c"] == 1).all()

    @pytest.mark.parametrize("op", _EXIT_STACK_OPS)
    def test_context_manager_exit_returns_false(self, op):
        # #3646: __exit__ returns False, which does not suppress an exception,
        # and not a tensordict, which cannot be tested for truth
        td, block, module, weight, was_locked = self._exit_stack_block(op)
        block.__enter__()
        assert block.__exit__(None, None, None) is False
        assert td.is_locked is was_locked
        assert module.weight is weight

    def test_construct_from_kwargs(self):
        with pytest.raises(ValueError, match="not both"):
            TensorDict(a=1, source={"b": 2})
        td = TensorDict(a=1, b=1, batch_size=[])
        assert td.batch_size == ()

    def test_construct_from_mapping(self):
        # Any Mapping is read like a dict (#2680).
        x = torch.zeros(3, 2)
        source = MappingProxyType({"x": x, ("child", "y"): torch.ones(3)})
        for batch_size in (None, [3]):
            td = TensorDict(source, batch_size=batch_size)
            assert type(td) is TensorDict
            assert td.batch_size == (() if batch_size is None else (3,))
            assert td["x"] is x
            assert (td["child", "y"] == 1).all()
        with pytest.raises(ValueError, match="Mapping"):
            TensorDict([("x", x)])

    @pytest.mark.parametrize("device", [None, "cpu", "meta"])
    def test_construct_mixed_tensor_validation(self, device):
        x = torch.randn(3, 4, requires_grad=True)
        parameter = nn.Parameter(torch.randn(3, 4))
        source = {"x": x, "parameter": parameter, ("child", "y"): x.detach()}
        td = TensorDict(source, [3], device=device, names=["batch"], lock=True)
        assert td.is_locked and td["child"].names == ["batch"]
        assert ("child", "y") in source and "child" not in source
        if device != "meta":
            assert td["x"] is x and td["parameter"] is parameter
            (td["x"] + td["parameter"]).sum().backward()
            torch.testing.assert_close(x.grad, torch.ones_like(x))
            torch.testing.assert_close(parameter.grad, torch.ones_like(parameter))
        else:
            assert all(value.device.type == "meta" for value in td.values(True, True))
            assert x.device.type == "cpu" and parameter.device.type == "cpu"
        with td.unlock_():
            td.set("extra", td["x"])
        assert "extra" not in source
        with pytest.raises(RuntimeError, match="batch dimension mismatch"):
            TensorDict({"x": x, "bad": torch.zeros(2, 4)}, [3], device=device)

    @pytest.mark.parametrize("source", [None, {}])
    @pytest.mark.parametrize("device", [None, "cpu", torch.device("cpu"), "meta"])
    @pytest.mark.parametrize(
        "names, lock", [(None, False), (["b"], False), (None, True)]
    )
    def test_construct_empty_source(self, source, device, names, lock, monkeypatch):
        # An empty source has nothing to validate or transfer (#2623).
        recorder = tensordict_base._device_recorder
        calls = []
        mark = recorder.mark
        monkeypatch.setattr(recorder, "mark", lambda: (calls.append("mark"), mark())[1])
        validate_value = TensorDictBase._validate_value
        monkeypatch.setattr(
            TensorDict,
            "_validate_value",
            property(lambda td: (calls.append("validate"), validate_value.fget(td))[1]),
        )
        td = TensorDict(source, [3], device=device, names=names, lock=lock)
        assert calls == []
        assert type(td) is TensorDict and td.is_empty()
        assert td.batch_size == (3,)
        assert td.device == (None if device is None else torch.device(device))
        assert td.names == (names or [None])
        assert td.is_locked is lock
        td = TensorDict({"a": torch.zeros(3)}, [3], device=device)
        assert calls.count("mark") == (device is not None)
        assert td["a"].device == torch.device(device or "cpu")

    def test_construct_cuda_device_follows_current_device(self, monkeypatch):
        # A device without index is not remembered from one call to the next.
        for index in (1, 0):
            monkeypatch.setattr(torch.cuda, "current_device", lambda index=index: index)
            for device in ("cuda", torch.device("cuda")):
                for names in (None, []):
                    td = TensorDict(device=device, names=names)
                    assert td.device == torch.device("cuda", index)

    def test_new_unsafe_keeps_device(self, monkeypatch):
        # A torch.device is reused, and MPS availability is read once (#2623).
        calls = []
        is_available = torch.backends.mps.is_available
        monkeypatch.setattr(
            torch.backends.mps,
            "is_available",
            lambda: (calls.append(None), is_available())[1],
        )
        td = TensorDict(
            a=torch.zeros(3), nested={"b": torch.zeros(3)}, batch_size=[3], device="cpu"
        )
        for _ in range(3):
            clone = td.clone()
            assert clone.device is td.device
            assert clone["nested"].device is td["nested"].device
        assert len(calls) <= 1

    @pytest.mark.parametrize(
        "ellipsis_index, expectation",
        [
            ((..., 0, ...), pytest.raises(RuntimeError)),
            ((0, ..., 0, ...), pytest.raises(RuntimeError)),
        ],
    )
    def test_convert_ellipsis_to_idx_invalid(self, ellipsis_index, expectation):
        torch.manual_seed(1)
        batch_size = [3, 4, 5, 6, 7]

        with expectation:
            _ = convert_ellipsis_to_idx(ellipsis_index, batch_size)

    @pytest.mark.parametrize(
        "ellipsis_index, expected_index",
        [
            (..., (slice(None), slice(None), slice(None), slice(None), slice(None))),
            ((0, ..., 0), (0, slice(None), slice(None), slice(None), 0)),
            ((..., 0), (slice(None), slice(None), slice(None), slice(None), 0)),
            ((0, ...), (0, slice(None), slice(None), slice(None), slice(None))),
            (
                (slice(1, 2), ...),
                (slice(1, 2), slice(None), slice(None), slice(None), slice(None)),
            ),
        ],
    )
    def test_convert_ellipsis_to_idx_valid(self, ellipsis_index, expected_index):
        torch.manual_seed(1)
        batch_size = [3, 4, 5, 6, 7]

        assert convert_ellipsis_to_idx(ellipsis_index, batch_size) == expected_index

    @pytest.mark.parametrize(
        "entry",
        ["td", "tensor", "non_tensor", "tensorclass", "locked", "memmap"],
    )
    def test_create_nested_path(self, entry, tmpdir):
        # A tensordict on the path keeps its entries. Any other entry, or a
        # locked tensordict, is replaced by an empty tensordict.
        sub = TensorDict(x=torch.zeros(3), batch_size=[3])
        if entry == "tensor":
            value = torch.zeros(3)
        elif entry == "non_tensor":
            value = NonTensorData("s", batch_size=[3])
        elif entry == "tensorclass":
            value = self._KeysUpdateTC(
                x=torch.zeros(3), y=torch.zeros(3), batch_size=[3]
            )
        elif entry == "locked":
            value = sub.lock_()
        elif entry == "memmap":
            value = sub.memmap_(tmpdir)
        else:
            value = sub
        td = TensorDict(a=value, batch_size=[3])
        assert td.create_nested(("a", "b", "c")) is td
        a = td.get("a")
        assert type(a) is TensorDict
        assert not a.is_locked
        expected = {"b", ("b", "c")} | ({"x"} if entry == "td" else set())
        assert set(a.keys(True)) == expected

    def test_create_nested_tensorclass(self):
        @tensorclass
        class TC:
            x: torch.Tensor
            td: TensorDict = None

        tc = TC(
            x=torch.zeros(3),
            td=TensorDict(y=torch.ones(3), batch_size=[3]),
            batch_size=[3],
        )
        assert tc.create_nested(("td", "b")) is tc
        assert set(tc.td.keys()) == {"y", "b"}
        assert (tc.td["y"] == 1).all()

    def test_create_nested_lazy_stack(self):
        # A key that every member holds keeps its entries.
        td = lazy_stack([TensorDict(a={"x": torch.zeros(())}) for _ in range(2)])
        td.create_nested(("a", "b"))
        assert set(td.keys(True)) == {"a", ("a", "x"), ("a", "b")}
        # A key that only some members hold keeps its entries in those members.
        td = lazy_stack([TensorDict(a={"x": torch.zeros(())}), TensorDict()])
        td.create_nested(("a", "b"))
        assert set(td[0].keys(True)) == {"a", ("a", "x"), ("a", "b")}
        assert set(td[1].keys(True)) == {"a", ("a", "b")}
        # A tensor in one member and a tensordict in the other.
        td = lazy_stack(
            [TensorDict(a={"x": torch.zeros(())}), TensorDict(a=torch.zeros(()))]
        )
        td.create_nested(("a", "b"))
        assert set(td[0].keys(True)) == {"a", ("a", "x"), ("a", "b")}
        assert set(td[1].keys(True)) == {"a", ("a", "b")}
        # A locked tensordict in one member is replaced in that member only.
        locked = TensorDict(x=torch.zeros(())).lock_()
        td = lazy_stack([TensorDict(a=locked), TensorDict(a={"x": torch.zeros(())})])
        td.create_nested(("a", "b"))
        assert set(td[0].keys(True)) == {"a", ("a", "b")}
        assert set(td[1].keys(True)) == {"a", ("a", "x"), ("a", "b")}
        # A stack along another dim keeps its batch size.
        td = lazy_stack(
            [TensorDict(a={"x": torch.zeros(3)}, batch_size=[3]) for _ in range(2)], 1
        )
        td.create_nested(("a", "b", "c"))
        assert td["a", "b", "c"].batch_size == (3, 2)
        assert set(td.keys(True)) == {
            "a",
            ("a", "x"),
            ("a", "b"),
            ("a", "b", "c"),
        }
        # A stack of stacks of plain TensorDicts hands the key on to each
        # member of its members.
        td = lazy_stack(
            [
                lazy_stack([TensorDict(a={"x": torch.zeros(())}) for _ in range(2)]),
                lazy_stack([TensorDict(a={"x": torch.zeros(())}), TensorDict()]),
            ]
        )
        td.create_nested(("a", "b"))
        assert set(td[0].keys(True)) == {"a", ("a", "x"), ("a", "b")}
        assert set(td[1, 0].keys(True)) == {"a", ("a", "x"), ("a", "b")}
        assert set(td[1, 1].keys(True)) == {"a", ("a", "b")}

    @pytest.mark.parametrize("entry", [True, False])
    def test_create_nested_lazy_stack_of_params(self, entry):
        # #4123: a lazy stack of TensorDictParams created only the first level
        # of the key
        def make():
            td = TensorDict(x=torch.zeros(3), batch_size=[3])
            if entry:
                td["a", "y"] = torch.ones(3)
            return TensorDictParams(td)

        members = [make() for _ in range(4)]
        td = lazy_stack([lazy_stack(members[:2]), lazy_stack(members[2:])])
        assert td.create_nested(("a", "b", "c")) is td
        expected = {"x", "a", ("a", "b"), ("a", "b", "c")}
        if entry:
            expected.add(("a", "y"))
        for member in members:
            assert set(member.keys(True)) == expected
            if entry:
                assert isinstance(member["a", "y"], nn.Parameter)

    @pytest.mark.parametrize("idx", [0, (slice(None), 1)])
    def test_create_nested_sub_tensordict(self, idx):
        # A view keeps the entries of a plain TensorDict on the path, in every
        # row of its source (#3008).
        x = torch.arange(6.0).reshape(3, 2)
        td = TensorDict(a={"x": x.clone()}, batch_size=[3, 2])
        sub = td._get_sub_tensordict(idx)
        assert sub.create_nested(("a", "b")) is sub
        assert set(sub.keys(True)) == {"a", ("a", "x"), ("a", "b")}
        assert set(td.keys(True)) == {"a", ("a", "x"), ("a", "b")}
        assert (td["a", "x"] == x).all()
        assert td["a", "b"].batch_size == (3, 2)

    def test_create_nested_typed(self):
        # A typed tensordict keeps a plain TensorDict on the path (#3008).
        class Typed(TypedTensorDict):
            a: TensorDictBase

        td = Typed(a=TensorDict(x=torch.ones(3), batch_size=[3]), batch_size=[3])
        assert td.create_nested(("a", "b")) is td
        assert type(td.get("a")) is TensorDict
        assert set(td.keys(True)) == {"a", ("a", "x"), ("a", "b")}
        assert (td["a", "x"] == 1).all()

    @pytest.mark.parametrize("member", ["tensor", "locked"])
    @pytest.mark.parametrize("view", ["sub", "sub_slice", "typed"])
    def test_create_nested_view_of_lazy_stack(self, member, view):
        # A view over a lazy stack replaces each level of the path.
        class Typed(TypedTensorDict):
            a: TensorDictBase

        other = torch.zeros(2)
        if member == "locked":
            other = TensorDict(x=torch.zeros(2), batch_size=[2]).lock_()
        td = lazy_stack(
            [
                TensorDict(
                    a=TensorDict(x=torch.zeros(2), batch_size=[2]), batch_size=[2]
                ),
                TensorDict(a=other, batch_size=[2]),
            ]
        )
        if view == "sub":
            td = td._get_sub_tensordict(0)
        elif view == "sub_slice":
            td = td._get_sub_tensordict((slice(None), 0))
        else:
            td = Typed.from_tensordict(td)
        assert td.create_nested(("a", "b")) is td
        assert set(td.keys(True)) == {"a", ("a", "b")}

    def test_create_nested_partly_locked_lazy_parent(self):
        # A lazy stack on the path is replaced, even when some members are
        # unlocked.
        def parent():
            return lazy_stack(
                [TensorDict(x=torch.zeros(())).lock_(), TensorDict(y=torch.zeros(()))]
            )

        td = TensorDict(a=parent(), batch_size=[2])
        td.create_nested(("a", "b"))
        assert type(td.get("a")) is TensorDict
        assert set(td.keys(True)) == {"a", ("a", "b")}
        td = lazy_stack([TensorDict(a=parent()) for _ in range(2)])
        td.create_nested(("a", "b"))
        for member in td.tensordicts:
            assert type(member.get("a")) is TensorDict
            assert set(member.keys(True)) == {"a", ("a", "b")}

    def test_create_nested_non_tensor_stack(self):
        td = NonTensorStack(NonTensorData("a"), NonTensorData("b"))
        with pytest.raises(KeyError, match="only 'data' keys"):
            td.create_nested(("a", "b"))

    @pytest.mark.skipif(
        not torch.cuda.device_count() and not npu_device_count, reason="no cuda or npu"
    )
    def test_create_on_device(self):
        device = torch.device(0)

        # TensorDict
        td = TensorDict({}, [5])
        assert td.device is None

        td.set("a", torch.randn(5, device=device))
        assert td.device is None

        td = TensorDict({}, [5], device=f"{cur_device}:0")
        td.set("a", torch.randn(5, 1))
        assert td.get("a").device == device

        # stacked TensorDict
        td1 = TensorDict({}, [5])
        td2 = TensorDict({}, [5])
        stackedtd = stack_td([td1, td2], 0)
        assert stackedtd.device is None

        stackedtd.set("a", torch.randn(2, 5, device=device))
        assert stackedtd.device is None

        stackedtd = stackedtd.to(device)
        assert stackedtd.device == device

        td1 = TensorDict({}, [5], device=f"{cur_device}:0")
        td2 = TensorDict({}, [5], device=f"{cur_device}:0")
        stackedtd = LazyStackedTensorDict.lazy_stack([td1, td2], 0)
        stackedtd.set("a", torch.randn(2, 5, 1))
        assert stackedtd.get("a").device == device
        assert td1.get("a").device == device
        assert td2.get("a").device == device

        # TensorDict, indexed
        td = TensorDict({}, [5])
        subtd = td[1]
        assert subtd.device is None

        subtd.set("a", torch.randn(1, device=device))
        # setting element of subtensordict doesn't set top-level device
        assert subtd.device is None

        subtd = subtd.to(device)
        assert subtd.device == device
        assert subtd["a"].device == device

        td = TensorDict({}, [5], device=f"{cur_device}:0")
        subtd = td[1]
        subtd.set("a", torch.randn(1))
        assert subtd.get("a").device == device

        td = TensorDict({}, [5], device=f"{cur_device}:0")
        subtd = td[1:3]
        subtd.set("a", torch.randn(2))
        assert subtd.get("a").device == device

        # ViewedTensorDict
        td = TensorDict({}, [6])
        viewedtd = td.view(2, 3)
        assert viewedtd.device is None

        viewedtd = viewedtd.to(device)
        assert viewedtd.device == device

        td = TensorDict({}, [6], device=f"{cur_device}:0")
        viewedtd = td.view(2, 3)
        a = torch.randn(2, 3)
        viewedtd.set("a", a)
        assert viewedtd.get("a").device == device
        assert (a.to(device) == viewedtd.get("a")).all()

    @pytest.mark.parametrize("as_tensorclass", [False, True])
    @pytest.mark.parametrize(
        "device,expected",
        [
            (None, torch.device("cuda")),
            (1, torch.device("cuda", 1)),
            (torch.tensor(1), torch.device("cuda", 1)),
            ("1", torch.device("cuda", 1)),
            ("cuda", torch.device("cuda")),
            ("cuda:1", torch.device("cuda", 1)),
            (torch.device("cuda", 1), torch.device("cuda", 1)),
        ],
    )
    def test_cuda_device_and_kwargs(self, as_tensorclass, device, expected):
        # `to` is mocked so that the test runs without a GPU.
        td = TensorDict(a=torch.zeros(3), batch_size=[3])
        if as_tensorclass:

            @tensorclass
            class MyClass:
                a: torch.Tensor

            td = MyClass.from_tensordict(td)
        with mock.patch.object(TensorDict, "to", autospec=True) as to:
            if device is None:
                td.cuda(non_blocking=True)
            else:
                td.cuda(device, non_blocking=True)
        to.assert_called_once()
        (target,) = to.call_args.args[1:]
        assert torch.device(target) == expected
        assert to.call_args.kwargs == {"non_blocking": True}

    @pytest.mark.parametrize("device", ["cpu", torch.device("cpu"), "meta"])
    def test_cuda_rejects_non_cuda_device(self, device):
        td = TensorDict(a=torch.zeros(3), batch_size=[3])
        with mock.patch.object(TensorDict, "to", autospec=True) as to:
            with pytest.raises(RuntimeError, match="must be a cuda device"):
                td.cuda(device)
        to.assert_not_called()

    def test_data_grad(self):
        td = TensorDict(
            {
                "a": torch.randn(3, 4, requires_grad=True),
                "b": {"c": torch.randn(3, 4, 5, requires_grad=True)},
            },
            [3, 4],
        )
        td1 = td + 1
        td1.apply(lambda x: x.sum().backward(retain_graph=True), filter_empty=True)
        assert not td.grad.is_locked
        assert td.grad is not td.grad
        assert not td.data.is_locked
        assert td.data is not td.grad
        td.lock_()
        assert td.grad.is_locked
        assert td.data.is_locked

    def test_data_setter(self):
        td = TensorDict(
            {
                "a": torch.tensor([1.0, 2.0]),
                "b": {"c": torch.tensor([[3.0, 4.0], [5.0, 6.0]])},
            },
            batch_size=[2],
        )
        other = TensorDict(
            {
                "a": torch.tensor([7.0, 8.0]),
                "b": {"c": torch.tensor([[9.0, 10.0], [11.0, 12.0]])},
            },
            batch_size=[2],
        )
        leaf_a = td.get("a")
        leaf_c = td.get(("b", "c"))
        batch_size = td.batch_size

        td.data = other

        assert td.get("a").tolist() == [7.0, 8.0]
        assert td.get(("b", "c")).tolist() == [[9.0, 10.0], [11.0, 12.0]]
        assert td.get("a") is leaf_a
        assert td.get(("b", "c")) is leaf_c
        assert other.get("a").tolist() == [7.0, 8.0]
        assert other.get(("b", "c")).tolist() == [[9.0, 10.0], [11.0, 12.0]]
        assert td.batch_size == batch_size

        missing = TensorDict({"a": torch.ones(2)}, batch_size=[2])
        with pytest.raises(KeyError):
            missing.data = TensorDict({"z": torch.zeros(2)}, batch_size=[2])
        assert missing.get("a").tolist() == [1.0, 1.0]

    def test_data_setter_mismatch_writes_nothing(self):
        td = TensorDict({"a": torch.zeros(2), "b": torch.zeros(2)}, batch_size=[2])

        with pytest.raises(RuntimeError, match="batch size"):
            td.data = TensorDict({"a": torch.ones(3)}, batch_size=[3])
        assert td.get("a").tolist() == [0.0, 0.0]
        td._check_batch_size(raise_exception=True)

        with pytest.raises(KeyError, match="'z'"):
            td.data = TensorDict(
                {"a": torch.ones(2), "z": torch.ones(2)}, batch_size=[2]
            )
        assert td.get("a").tolist() == [0.0, 0.0]
        assert td.get("b").tolist() == [0.0, 0.0]

        nested = TensorDict(
            {
                "a": torch.zeros(2),
                "b": TensorDict(c=torch.zeros(2, 3), batch_size=[2, 3]),
            },
            batch_size=[2],
        )
        with pytest.raises(RuntimeError, match="at key 'b'"):
            nested.data = TensorDict(
                {
                    "a": torch.ones(2),
                    "b": TensorDict(c=torch.ones(2, 4), batch_size=[2]),
                },
                batch_size=[2],
            )
        assert nested.get("a").tolist() == [0.0, 0.0]
        assert nested.get(("b", "c")).shape == (2, 3)
        nested._check_batch_size(raise_exception=True)

        def stack(shape, bs):
            return LazyStackedTensorDict(
                *[
                    TensorDict(x=TensorDict(y=torch.zeros(shape), batch_size=bs))
                    for _ in range(2)
                ]
            )

        lazy = stack((3, 1), [3])
        with pytest.raises(RuntimeError, match=r"at key \('0', 'x'\)"):
            lazy.data = stack((3, 2), [])
        assert all(
            member.get(("x", "y")).shape == (3, 1) for member in lazy.tensordicts
        )

    @pytest.mark.parametrize(
        "stack_dim",
        [0, 1, 2, 3],
    )
    @pytest.mark.parametrize(
        "nested_stack_dim",
        [0, 1, 2],
    )
    def test_dense_stack_tds(self, stack_dim, nested_stack_dim):
        batch_size = (5, 6)
        td0 = TensorDict(
            {"a": torch.zeros(*batch_size, 3)},
            batch_size,
        )
        td1 = TensorDict(
            {"a": torch.zeros(*batch_size, 4), "b": torch.zeros(*batch_size, 2)},
            batch_size,
        )
        td_lazy = LazyStackedTensorDict.lazy_stack([td0, td1], dim=nested_stack_dim)
        td_container = TensorDict({"lazy": td_lazy}, td_lazy.batch_size)
        td_container_clone = td_container.clone()
        td_container_clone.apply_(lambda x: x + 1)

        assert td_lazy.stack_dim == nested_stack_dim
        td_stack = LazyStackedTensorDict.lazy_stack(
            [td_container, td_container_clone], dim=stack_dim
        )
        assert td_stack.stack_dim == stack_dim

        assert isinstance(td_stack, LazyStackedTensorDict)
        dense_td_stack = dense_stack_tds(td_stack)
        assert isinstance(dense_td_stack, TensorDict)  # check outer layer is non-lazy
        assert isinstance(
            dense_td_stack["lazy"], LazyStackedTensorDict
        )  # while inner layer is still lazy
        assert "b" not in dense_td_stack["lazy"].tensordicts[0].keys()
        assert "b" in dense_td_stack["lazy"].tensordicts[1].keys()

        assert assert_allclose_td(
            dense_td_stack,
            dense_stack_tds([td_container, td_container_clone], dim=stack_dim),
        )  # This shows it is the same to pass a list or a LazyStackedTensorDict

        for i in range(2):
            index = (slice(None),) * stack_dim + (i,)
            assert (dense_td_stack[index] == i).all()

        if stack_dim > nested_stack_dim:
            assert dense_td_stack["lazy"].stack_dim == nested_stack_dim
        else:
            assert dense_td_stack["lazy"].stack_dim == nested_stack_dim + 1

    def test_deepcopy(self):
        td = TensorDict(a=TensorDict(b=0))
        tdc = deepcopy(td)
        assert (td == tdc).all()
        assert (td.data_ptr(storage=True) != tdc.data_ptr(storage=True)).all()

    def test_dtype(self):
        td = TensorDict(
            {("an", "integer"): 1, ("a", "string"): "a", ("the", "float"): 1.0}
        )
        assert td.dtype is None
        td = td.float()
        assert td.dtype == torch.float
        td = td.int()
        assert td.dtype == torch.int

    def test_empty(self):
        td = TensorDict(
            {
                "a": torch.zeros(()),
                ("b", "c"): torch.zeros(()),
                ("b", "d", "e"): torch.zeros(()),
            },
            [],
        )
        td_empty = td.empty(recurse=False)
        assert len(list(td_empty.keys())) == 0
        td_empty = td.empty(recurse=True)
        assert len(list(td_empty.keys())) == 1
        assert len(list(td_empty.get("b").keys())) == 1

    @pytest.mark.parametrize(
        "batch_size,names",
        [([3], ["x"]), ([3, 2, 4], ["x", "y", None]), ([5, 6], ["x", "y"])],
    )
    def test_empty_batch_size_names(self, batch_size, names):
        # A new batch size keeps the leading names, as the batch_size setter does
        td = TensorDict(a=torch.zeros(3, 2), batch_size=[3, 2], names=["x", "y"])
        td_empty = td.empty(batch_size=batch_size)
        assert td_empty.batch_size == torch.Size(batch_size)
        assert td_empty.names == names
        assert td_empty.unsqueeze(0).names == [None, *names]
        td = TensorDict(a=torch.zeros(3, 2), batch_size=[3, 2], names=[None, "y"])
        assert not td.empty(batch_size=[3])._has_names()

    def test_empty_names_misfit_warns(self, monkeypatch):
        # empty() keeps names that the names setter would reject or drop, with
        # a FutureWarning: from 0.17 it applies them as the setter does (#2711)
        # Those names do not fit the batch size, which TD_CHECK_INVARIANTS rejects.
        monkeypatch.setattr(tensordict._td, "_CHECK_INVARIANTS", False)

        @tensorclass
        class Data:
            a: torch.Tensor

        class Typed(TypedTensorDict):
            a: torch.Tensor

        td = TensorDict(a=torch.zeros(3), batch_size=[3])
        lazy = lazy_stack([td, td])
        for obj, kwargs, batch_size, names, future in (
            (td, {"batch_size": [], "names": ["a"]}, [], ["a"], "drops"),
            (td, {"batch_size": [5, 3], "names": ["a"]}, [5, 3], ["a"], "raises"),
            (td, {"names": ["a", "b"]}, [3], ["a", "b"], "raises"),
            (
                TensorDict(batch_size=[2, 3]),
                {"names": ["x", "x"]},
                [2, 3],
                ["x", "x"],
                "raises",
            ),
            (
                Data(a=torch.zeros(3), batch_size=[3]),
                {"names": ["a", "b"]},
                [3],
                ["a", "b"],
                "raises",
            ),
            # a stack of two 0-d members, whose members get the names ["b"]
            (
                lazy_stack([TensorDict(), TensorDict()]),
                {"names": ["a", "b"]},
                [2],
                ["a", "b"],
                "raises",
            ),
            # the empty stack of the members, kept for names of another length
            (lazy, {"batch_size": [], "names": ["a"]}, [2], ["a"], "drops"),
            (
                lazy,
                {"recurse": True, "batch_size": [4], "names": ["x", "y"]},
                [2],
                ["x"],
                "raises",
            ),
        ):
            # the members of a stack may also warn of their names, as before
            with warnings.catch_warnings(record=True) as record:
                warnings.simplefilter("always")
                empty = obj.empty(**kwargs)
            ours = [w for w in record if str(w.message).startswith("empty(")]
            assert len(ours) == 1
            assert ours[0].category is FutureWarning
            assert re.search(
                r"empty\(batch_size=.*\) returns a tensordict with the "
                r"(batch size .* and the )?names .*Starting with TensorDict 0\.17, "
                r"the default will change to (returning the batch size .* and )?"
                rf"applying the names as the names setter does, which {future}",
                str(ours[0].message),
            )
            assert ours[0].filename == __file__
            assert empty.batch_size == torch.Size(batch_size)
            assert empty.names == names
        # names that fit do not warn
        params = TensorDictParams(TensorDict(a=torch.zeros(3), batch_size=[3]))
        typed = Typed(a=torch.zeros(3), batch_size=[3])
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            for obj in (td, params, typed, lazy):
                for recurse in (False, True):
                    names = [f"d{i}" for i in range(obj.ndim)]
                    assert obj.empty(recurse, names=names).names == names
                    empty = obj.empty(recurse, batch_size=[5, 4], names=["p", None])
                    assert empty.names == ["p", None]
                    assert obj.empty(recurse, batch_size=[], names=[]).names == []
            # where empty() applies the names setter already, it raises as
            # before, without the warning
            for obj, recurse in ((td, True), (params, False), (typed, False)):
                with pytest.raises(ValueError, match="length of the dimension"):
                    obj.empty(recurse, names=["a", "b"])
        # and on a 0-d batch, it drops the names as before, with the warning of
        # the names setter only
        for obj, recurse in ((td, True), (params, False), (typed, False)):
            with pytest.warns(FutureWarning, match="Got the dimension names") as record:
                empty = obj.empty(recurse, batch_size=[], names=["a"])
            assert empty.names == []
            assert not any(str(w.message).startswith("empty(") for w in record)

    @pytest.mark.parametrize("lock", [False, True])
    def test_empty_recurse_without_tensors_is_new(self, lock):
        # #4096: the result held the nested tensordicts of td that have no
        # tensors, so a write into the result changed td
        info = TensorDict(n=TensorDict(batch_size=[2]), s="s", batch_size=[2])
        td = TensorDict(a=torch.ones(2), info=info, batch_size=[2], names=["t"])
        info = td.get("info")
        if lock:
            td.lock_()
        keys = list(td.keys(True))
        td_empty = td.empty(recurse=True)
        new = td_empty.get("info")
        for key in ("info", ("info", "n")):
            assert td_empty.get(key) is not td.get(key)
            assert type(td_empty.get(key)) is TensorDict
            assert td_empty.get(key).batch_size == (2,)
            assert td_empty.get(key).names == ["t"]
            assert not td_empty.get(key).is_locked
        assert list(new.keys(True)) == list(info.keys(True))
        assert new["s"] == "s"
        assert info.is_locked is lock
        td_empty["info", "x"] = torch.zeros(2)
        td_empty["info", "n", "y"] = torch.zeros(2)
        assert list(td.keys(True)) == keys

    @pytest.mark.parametrize("nested", [False, True])
    def test_empty_recurse_params_without_tensors(self, nested):
        # #4096: a nested TensorDictParams without tensors is not copied, as a
        # copy would not turn the tensors that are written into it into parameters
        key = ("k", "p") if nested else ("p",)
        td = TensorDict(a=torch.ones(2), batch_size=[2])
        td[key] = TensorDictParams(TensorDict(batch_size=[2]))
        other = TensorDict({(*key, "x"): torch.ones(2)}, batch_size=[2])
        out = merge_tensordicts(td, other)
        assert type(out.get(key)) is TensorDictParams
        assert isinstance(out[(*key, "x")], nn.Parameter)
        assert len(list(out.get(key).parameters())) == 1
        out[(*key, "x")].sum().backward()

    @pytest.mark.parametrize("shared", [None, "memory", "memmap"])
    def test_empty_recurse_kwargs(self, shared, tmpdir):
        # empty(recurse=True) keeps the entries without tensors ("b", "c", "d").
        # The new batch size, names and device must not reach those of td.
        td = TensorDict(
            a=torch.zeros(3, 2),
            b=TensorDict(batch_size=[3, 2]),
            c=NonTensorData("c", batch_size=[3, 2]),
            d=TensorDict(e=torch.zeros(3, 2, 5), batch_size=[3, 2]),
            batch_size=[3, 2],
            names=["x", "y"],
            device="cpu",
        )
        if shared == "memory":
            td.share_memory_()
        elif shared == "memmap":
            td.memmap_(tmpdir, share_non_tensor=True)
        td_empty = td.empty(
            recurse=True, batch_size=[3, 2, 4], names=["p", "q", "r"], device=None
        )
        assert td_empty.batch_size == torch.Size([3, 2, 4])
        assert td_empty.names == ["p", "q", "r"]
        assert td_empty.device is None
        assert set(td_empty.keys(True)) == {"b", "c", "d"}
        assert td_empty["c"] == "c"
        for key in ("b", "c", "d"):
            assert td_empty.get(key).batch_size == torch.Size([3, 2, 4])
            assert td_empty.get(key).names == ["p", "q", "r"]
            assert td_empty.get(key).device is None
            assert td.get(key).batch_size == torch.Size([3, 2])
            assert td.get(key).names == ["x", "y"]
            assert td.get(key).device == torch.device("cpu")
        td_empty = td.empty(recurse=True, batch_size=[3])
        assert td_empty.batch_size == torch.Size([3])
        assert td_empty["d"].batch_size == torch.Size([3, 2])

    @pytest.mark.parametrize(
        "batch_size,key",
        [([10, 4], "'sub'"), ([10], "'sub'"), ([4, 5], r"\('sub', 'nested'\)")],
    )
    def test_empty_recurse_batch_size_mismatch(self, batch_size, key):
        # A sub-tensordict whose batch size does not start with the new one raises
        td = TensorDict(
            a=torch.zeros(4),
            sub=TensorDict(
                nested=TensorDict(b=torch.zeros(4, 3), batch_size=[4, 3]),
                batch_size=[4],
            ),
            batch_size=[4],
        )
        with pytest.raises(RuntimeError, match=f"to the entry {key}"):
            td.empty(recurse=True, batch_size=batch_size)
        # the source is unchanged
        assert td["sub"].batch_size == torch.Size([4])

    @pytest.mark.parametrize("inplace", [True, False])
    def test_exclude_nested(self, inplace):
        tensor_1 = torch.rand(4, 5, 6, 7)
        tensor_2 = torch.rand(4, 5, 6, 7)
        sub_sub_tensordict = TensorDict(
            {"t1": tensor_1, "t2": tensor_2}, batch_size=[4, 5, 6]
        )
        sub_tensordict = TensorDict(
            {"double_nested": sub_sub_tensordict}, batch_size=[4, 5]
        )
        tensordict = TensorDict(
            {
                "a": torch.rand(4, 3),
                "b": torch.rand(4, 2),
                "c": torch.rand(4, 1),
                "nested": sub_tensordict,
            },
            batch_size=[4],
        )
        # making a copy for inplace tests
        tensordict2 = tensordict.clone()

        excluded = tensordict.exclude(
            "b", ("nested", "double_nested", "t2"), inplace=inplace
        )

        assert set(excluded.keys(include_nested=True)) == {
            "a",
            "c",
            "nested",
            ("nested", "double_nested"),
            ("nested", "double_nested", "t1"),
        }

        if inplace:
            assert excluded is tensordict
            assert set(tensordict.keys(include_nested=True)) == {
                "a",
                "c",
                "nested",
                ("nested", "double_nested"),
                ("nested", "double_nested", "t1"),
            }
        else:
            assert excluded is not tensordict
            assert set(tensordict.keys(include_nested=True)) == {
                "a",
                "b",
                "c",
                "nested",
                ("nested", "double_nested"),
                ("nested", "double_nested", "t1"),
                ("nested", "double_nested", "t2"),
            }

        # excluding "nested" should exclude all subkeys also
        excluded2 = tensordict2.exclude("nested", inplace=inplace)
        assert set(excluded2.keys(include_nested=True)) == {"a", "b", "c"}

    @pytest.mark.parametrize("inplace", [True, False])
    def test_exclude_nested_unravels_keys_once(self, inplace, monkeypatch):
        # exclude unravels the keys once; the sub-tensordicts get sub-keys
        # that are already unravelled (#2558).
        def leaf():
            return torch.zeros(3, 1)

        td = TensorDict(
            a=leaf(),
            data=TensorDict(
                done=leaf(),
                states=leaf(),
                deep=TensorDict(x=leaf(), y=leaf(), batch_size=[3]),
                batch_size=[3],
            ),
            stack=lazy_stack([TensorDict(u=leaf(), v=leaf()) for _ in range(3)]),
            next=TensorDict(b=leaf()),
            batch_size=[3],
        )

        def unravel_key(key):
            raise AssertionError(f"exclude unravelled {key} again")

        monkeypatch.setattr(tensordict._td, "unravel_key", unravel_key)
        monkeypatch.setattr(tensordict_base, "unravel_key", unravel_key)
        excluded = td.exclude(
            ("next",),
            ("data", ("done",)),
            ("data", "deep", "x"),
            ("data", "missing"),
            ("stack", "u"),
            inplace=inplace,
        )
        assert (excluded is td) is inplace
        assert set(excluded.keys(True, True)) == {
            "a",
            ("data", "states"),
            ("data", "deep", "y"),
            ("stack", "v"),
        }

    @pytest.mark.parametrize("device", get_available_devices())
    def test_expand(self, device):
        torch.manual_seed(1)
        d = {
            "key1": torch.randn(4, 5, 6, device=device),
            "key2": torch.randn(4, 5, 10, device=device),
        }
        td1 = TensorDict(batch_size=(4, 5), source=d)
        td2 = td1.expand(3, 7, 4, 5)
        assert td2.batch_size == torch.Size([3, 7, 4, 5])
        assert td2.get("key1").shape == torch.Size([3, 7, 4, 5, 6])
        assert td2.get("key2").shape == torch.Size([3, 7, 4, 5, 10])

    def test_expand_as(self):
        td0 = TensorDict(
            {"a": torch.ones(3, 1, 4), "b": {"c": torch.ones(3, 2, 1, 4)}},
            batch_size=[3],
        )
        td1 = TensorDict(
            {"a": torch.zeros(2, 3, 5, 4), "b": {"c": torch.zeros(2, 3, 2, 6, 4)}},
            batch_size=[2, 3],
        )
        expanded = td0.expand_as(td1)
        assert (expanded == 1).all()
        assert expanded["b", "c"].shape == torch.Size([2, 3, 2, 6, 4])

    @pytest.mark.parametrize("device", get_available_devices())
    def test_expand_with_singleton(self, device):
        torch.manual_seed(1)
        d = {
            "key1": torch.randn(1, 5, 6, device=device),
            "key2": torch.randn(1, 5, 10, device=device),
        }
        td1 = TensorDict(batch_size=(1, 5), source=d)
        td2 = td1.expand(3, 7, 4, 5)
        assert td2.batch_size == torch.Size([3, 7, 4, 5])
        assert td2.get("key1").shape == torch.Size([3, 7, 4, 5, 6])
        assert td2.get("key2").shape == torch.Size([3, 7, 4, 5, 10])

    def test_expand_minus_one(self):
        # A -1 keeps the size of its dim, as in torch.Tensor.expand
        td = TensorDict(
            {"a": torch.zeros(1, 3, 4), "b": {"c": torch.zeros(1, 3)}}, [1, 3]
        )
        parent = TensorDict({"a": torch.zeros(2, 1, 3, 4)}, [2, 1, 3])
        sub_td = parent._get_sub_tensordict(0)
        for shape in [(2, -1, 3), (5, -1, -1), (-1, -1)]:
            expected = torch.zeros(1, 3).expand(shape).shape
            for out in (
                td.expand(*shape),
                td.broadcast_to(shape),
                sub_td.expand(*shape),
                sub_td.broadcast_to(shape),
            ):
                assert out.batch_size == expected
                assert out["a"].shape == (*expected, 4)
            assert td.expand(*shape)["b"].batch_size == expected
        with pytest.raises(RuntimeError, match="leading, non-existing dimension"):
            td.expand(-1, 1, 3)

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize(
        "td_type", ["tensordict", "view", "unsqueeze", "squeeze", "stack"]
    )
    @pytest.mark.parametrize("update", [True, False])
    # getting values from lazy tensordicts in non-lazy contexts messes things up
    # so we set it to True. When we'll deprecate lazy tensordicts, we will just
    # remove this decorator
    @legacy_lazy_mode()
    def test_filling_empty_tensordict(self, device, td_type, update):
        if td_type == "tensordict":
            td = TensorDict(batch_size=[16], device=device)
        elif td_type == "view":
            td = TensorDict(batch_size=[4, 4], device=device).view(-1)
        elif td_type == "unsqueeze":
            td = TensorDict(batch_size=[16], device=device).unsqueeze(-1)
        elif td_type == "squeeze":
            td = TensorDict(batch_size=[16, 1], device=device).squeeze(-1)
        elif td_type == "stack":
            td = LazyStackedTensorDict.lazy_stack(
                [TensorDict({}, [], device=device) for _ in range(16)], 0
            )
        else:
            raise NotImplementedError

        for i in range(16):
            other_td = TensorDict({"a": torch.randn(10), "b": torch.ones(1)}, [])
            if td_type == "unsqueeze":
                other_td = other_td.unsqueeze(-1).to_tensordict(retain_none=True)
            if update:
                subtd = td._get_sub_tensordict(i)
                subtd.update(other_td, inplace=True, non_blocking=False)
            else:
                td[i] = other_td

        assert td.device == device
        assert td.get("a").device == device
        assert (td.get("b") == 1).all()
        if td_type == "view":
            assert td._source["a"].shape == torch.Size([4, 4, 10])
        elif td_type == "unsqueeze":
            assert td._source["a"].shape == torch.Size([16, 10])
        elif td_type == "squeeze":
            assert td._source["a"].shape == torch.Size([16, 1, 10])
        elif td_type == "stack":
            assert (td[-1] == other_td.to(device)).all()

    def test_unflatten_keys_builds_groups_once(self, monkeypatch):
        # unflatten_keys builds each new sub-tensordict once, without a
        # rename_key_ per key, and gives the result the rename loop gave (#2614)
        calls = []
        rename_key_ = TensorDict.rename_key_

        def counting_rename_key_(self, *args, **kwargs):
            calls.append(args)
            return rename_key_(self, *args, **kwargs)

        monkeypatch.setattr(TensorDict, "rename_key_", counting_rename_key_)
        sub = TensorDict({"z": torch.ones(3, 4)}, [3, 4])
        td = TensorDict(
            {
                "a.b": torch.zeros(3),
                "c": torch.ones(3),
                "a.d.e": torch.ones(3, 2),
                "x.y": sub,
                "n": {"q.r": torch.ones(3)},
            },
            [3],
            device="cpu",
        )
        out = td.unflatten_keys(".")
        assert calls == []
        assert list(out.keys()) == ["c", "n", "a", "x"]
        assert list(out.keys(True, True)) == [
            "c",
            ("n", "q.r"),
            ("a", "b"),
            ("a", "d", "e"),
            ("x", "y", "z"),
        ]
        for key in ("a", ("a", "d"), "x"):
            assert type(out.get(key)) is TensorDict
            assert out.get(key).batch_size == (3,)
            assert out.get(key).device == torch.device("cpu")
        assert out.get(("x", "y")).batch_size == (3, 4)
        assert out.get(("a", "b")) is td.get("a.b")
        # a sub-tensordict is moved as a shallow copy, as by the rename loop
        assert out.get(("x", "y")) is not sub
        assert out.get(("x", "y", "z")) is sub.get("z")
        out["x", "y", "w"] = torch.zeros(3, 4)
        assert "w" not in sub.keys()
        assert list(td.keys()) == ["a.b", "c", "a.d.e", "x.y", "n"]
        # a key that meets another key still goes through rename_key_ and raises
        with pytest.raises(KeyError, match="will override an existing"):
            TensorDict(
                {"a.b": torch.zeros(3), "a.b.c": torch.zeros(3)}
            ).unflatten_keys()
        assert calls

    @pytest.mark.parametrize("inplace", [True, False])
    @pytest.mark.parametrize("separator", [",", "-"])
    def test_flatten_unflatten_key_collision(self, inplace, separator):
        td1 = TensorDict(
            {
                f"a{separator}b{separator}c": torch.zeros(3),
                "a": {"b": {"c": torch.zeros(3)}},
            },
            [],
        )
        td2 = TensorDict(
            {
                f"a{separator}b": torch.zeros(3),
                "a": {"b": torch.zeros(3)},
                "g": {"d": torch.zeros(3)},
            },
            [],
        )
        td3 = TensorDict(
            {
                f"a{separator}b{separator}c": torch.zeros(3),
                "a": {"b": {"c": torch.zeros(3), "d": torch.zeros(3)}},
            },
            [],
        )

        td4 = TensorDict(
            {
                f"a{separator}b{separator}c{separator}d": torch.zeros(3),
                "a": {"b": {"c": torch.zeros(3)}},
            },
            [],
        )

        td5 = TensorDict(
            {f"a{separator}b": torch.zeros(3), "a": {"b": {"c": torch.zeros(3)}}}, []
        )

        with pytest.raises(KeyError, match="Flattening keys in tensordict causes keys"):
            _ = td1.flatten_keys(separator)

        with pytest.raises(KeyError, match="Flattening keys in tensordict causes keys"):
            _ = td2.flatten_keys(separator)

        with pytest.raises(KeyError, match="Flattening keys in tensordict causes keys"):
            _ = td3.flatten_keys(separator)

        with pytest.raises(
            KeyError,
            match=re.escape(
                "Unflattening key(s) in tensordict will override an existing for unflattened key"
            ),
        ):
            _ = td1.unflatten_keys(separator)

        with pytest.raises(
            KeyError,
            match=re.escape(
                "Unflattening key(s) in tensordict will override an existing for unflattened key"
            ),
        ):
            _ = td2.unflatten_keys(separator)

        with pytest.raises(
            KeyError,
            match=re.escape(
                "Unflattening key(s) in tensordict will override an existing for unflattened key"
            ),
        ):
            _ = td3.unflatten_keys(separator)

        with pytest.raises(
            KeyError,
            match=re.escape(
                "Unflattening key(s) in tensordict will override an existing for unflattened key"
            ),
        ):
            _ = td4.unflatten_keys(separator)

        with pytest.raises(
            KeyError,
            match=re.escape(
                "Unflattening key(s) in tensordict will override an existing for unflattened key"
            ),
        ):
            _ = td5.unflatten_keys(separator)

        td4_flat = td4.flatten_keys(separator)
        assert (f"a{separator}b{separator}c{separator}d") in td4_flat.keys()
        assert (f"a{separator}b{separator}c") in td4_flat.keys()

        td5_flat = td5.flatten_keys(separator)
        assert (f"a{separator}b") in td5_flat.keys()
        assert (f"a{separator}b{separator}c") in td5_flat.keys()

    @pytest.mark.parametrize(
        "in_out", [(None, None), (0, -1), (None, 0), (0, None), (0, 0)]
    )
    def test_flatten_empty(self, in_out):
        td = TensorDict(a=torch.zeros((2,)))
        td_flat = td.flatten(in_out[0], in_out[1])
        assert td_flat.shape == (1,)
        assert td_flat["a"].shape == (
            1,
            2,
        )

    def test_flatten_00(self):
        td = TensorDict(a=torch.zeros((2,)), batch_size=(2,))
        td_flat = td.flatten(0, 0)
        assert td_flat.shape == (2,)
        assert td_flat["a"].shape == (2,)

    def test_flatten_0d_context_manager_restores_batch(self):
        # flatten on a 0-dim tensordict unsqueezes to 1-d. Exit must restore
        # batch [] and the values written inside the block.
        td = TensorDict({"a": torch.tensor([1.0, 2.0])}, batch_size=[])
        with td.flatten() as flat:
            assert flat.batch_size == torch.Size([1])
            flat["a"] = torch.tensor([[3.0, 4.0]])
        assert td.batch_size == torch.Size([])
        assert td["a"].shape == torch.Size([2])
        assert torch.equal(td["a"], torch.tensor([3.0, 4.0]))

    def test_flatten_context_manager_writes_back(self):
        td = TensorDict({"a": torch.arange(6).reshape(2, 3)}, batch_size=[2, 3])
        with td.flatten(0, 1) as flat:
            assert flat.batch_size == torch.Size([6])
            flat["a"] = torch.arange(6) + 1
        assert td.batch_size == torch.Size([2, 3])
        assert torch.equal(td["a"], (torch.arange(6) + 1).reshape(2, 3))

    def test_fromkeys(self):
        td = TensorDict.fromkeys({"a", "b", "c"})
        assert td["a"] == 0
        td = TensorDict.fromkeys({"a", "b", "c"}, 1)
        assert td["a"] == 1

    def test_from_any(self):
        from dataclasses import dataclass

        @dataclass
        class MyClass:
            a: int

        pytree = (
            [[-1, 0, 1], [2, 3, 4]],
            {
                "tensor": torch.randn(
                    2,
                ),
                "td": TensorDict({"one": 1}),
                "tuple": (1, 2, 3),
            },
            {"named_tuple": TensorDict({"two": torch.ones(1) * 2}).to_namedtuple()},
            {"dataclass": MyClass(a=0)},
        )
        if _has_h5py:
            pytree = pytree + ({"h5py": TestTensorDictsBase.td_h5(device="cpu").file},)
        td = TensorDict.from_any(pytree)
        assert td["1", "tensor"] is pytree[1]["tensor"]
        expected = {
            "0",
            ("1", "td", "one"),
            ("1", "tensor"),
            ("1", "tuple", "0"),
            ("1", "tuple", "1"),
            ("1", "tuple", "2"),
            ("2", "named_tuple", "two"),
            ("3", "dataclass", "a"),
        }
        if _has_h5py:
            expected = expected.union(
                {
                    ("4", "h5py", "a"),
                    ("4", "h5py", "b"),
                    ("4", "h5py", "c"),
                    ("4", "h5py", "my_nested_td", "inner"),
                }
            )
        assert set(td.keys(True, True)) == expected, set(
            td.keys(True, True)
        ).symmetric_difference(expected)

    def test_from_any_list(self):
        t = torch.randn(3, 4, 5)
        t = t.tolist()
        assert isinstance(TensorDict.from_any(t), torch.Tensor)
        t[0][1].extend([0, 2])
        assert isinstance(TensorDict.from_any(t), NonTensorStack)

    def test_from_any_structseq_warns(self):
        # from_any converts a torch.return_types result like a tuple, with the
        # keys "0", "1", and warns that 0.17 gives its field names instead
        t = torch.arange(12.0).reshape(3, 4)
        NT = namedtuple("NT", ["a", "b"])
        calls = [
            (lambda: TensorDict.from_any(t.sort(1)), ()),
            (lambda: from_any(t.sort(1)), ()),
            (lambda: TensorDict.from_any(t.sort(1), auto_batch_size=True), ()),
            (lambda: TensorDict.from_namedtuple(NT(a=t, b=t.sort(1))), ("b",)),
            (lambda: TensorDict.from_any({"x": t.sort(1)}), ("x",)),
            (lambda: TensorDict.from_dict({"x": t.sort(1)}), ("x",)),
        ]
        for call, key in calls:
            with pytest.warns(
                FutureWarning, match="Starting with TensorDict 0.17"
            ) as record:
                td = call()
            assert [w.filename for w in record] == [__file__]
            sub = td[key] if key else td
            assert set(sub.keys()) == {"0", "1"}
            assert (sub["0"] == t.sort(1).values).all()
            assert (sub["1"] == t.sort(1).indices).all()
        # other tuples, and the explicit from_namedtuple and from_tuple, do not warn
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert set(TensorDict.from_any((t, t)).keys()) == {"0", "1"}
            assert set(TensorDict.from_any(NT(a=t, b=t)).keys()) == {"a", "b"}
            assert set(TensorDict.from_any(tuple(t.sort(1))).keys()) == {"0", "1"}
            td = TensorDict.from_namedtuple(t.sort(1))
            assert set(td.keys()) == {"values", "indices"}
            assert set(TensorDict.from_tuple(t.sort(1)).keys()) == {"0", "1"}

    def test_from_any_userdict(self):
        class D(UserDict): ...

        d = D(a=0)
        assert TensorDict.from_any(d)["a"] == 0
        assert isinstance(TensorDict.from_any(d)["a"], torch.Tensor)

    def test_module_level_from_any_from_tuple(self):
        # tensordict.from_any and tensordict.from_tuple match the classmethods,
        # also for dicts and for containers that hold a dict
        @dataclass
        class MyClass:
            d: dict

        NT = namedtuple("NT", ["a", "d"])
        objs = [
            {"a": torch.zeros(3), "b": {"c": torch.ones(3, 2)}},
            UserDict(a=torch.zeros(3)),
            (torch.zeros(3), {"x": torch.ones(3)}),
            NT(a=torch.zeros(3), d={"x": torch.ones(3)}),
            MyClass(d={"x": torch.ones(3)}),
        ]
        for obj in objs:
            td = from_any(obj, auto_batch_size=True)
            expected = TensorDict.from_any(obj, auto_batch_size=True)
            assert isinstance(td, TensorDict)
            assert td.batch_size == expected.batch_size == (3,)
            assert (td == expected).all()
        obj = (torch.zeros(3), {"x": torch.ones(3)})
        td = from_tuple(obj, batch_size=[3])
        assert isinstance(td, TensorDict)
        assert td.batch_size == (3,)
        assert (td == TensorDict.from_tuple(obj, batch_size=[3])).all()

    @pytest.mark.parametrize(
        "name,args,kwargs",
        [
            ["from_dict", ({"a": torch.zeros(3), "b": {"c": torch.ones(3, 2)}},), {}],
            [
                "from_dict",
                ({"a": torch.zeros(3, 2)},),
                {"auto_batch_size": True, "batch_dims": 1},
            ],
            # https://github.com/pytorch/tensordict/issues/1954
            ["from_dict", ({"a": torch.zeros(3, 2)},), {"batch_dims": 1}],
            [
                "from_namedtuple",
                (namedtuple("NT", ["a", "b"])(torch.zeros(3), torch.ones(3, 2)),),
                {"auto_batch_size": True},
            ],
            [
                "from_struct_array",
                (
                    np.array(
                        [(9, 81.0), (3, 27.0)], dtype=[("age", "i4"), ("weight", "f4")]
                    ),
                ),
                {},
            ],
            [
                "from_pytree",
                ({"a": torch.zeros(3), "b": (torch.ones(3, 2),)},),
                {"batch_size": [3]},
            ],
            ["fromkeys", (["a", "b"], 1), {}],
            ["from_module", (nn.Linear(2, 3),), {"lock": True}],
            ["from_modules", (nn.Linear(2, 3), nn.Linear(2, 3)), {}],
        ],
    )
    def test_module_level_constructor(self, name, args, kwargs):
        # The functions documented in td.rst match the classmethods they forward
        # to. The default of from_module(lock) differs between the two, so
        # that case passes it explicitly.
        out = getattr(tensordict, name)(*args, **kwargs)
        expected = getattr(TensorDict, name)(*args, **kwargs)
        assert type(out) is type(expected)
        assert out.batch_size == expected.batch_size
        assert out.is_locked == expected.is_locked
        assert set(out.keys(True, True)) == set(expected.keys(True, True))
        assert (out == expected).all()

    def test_module_level_stack(self):
        td0 = TensorDict(a=torch.zeros(3), b={"c": torch.ones(3, 2)}, batch_size=[3])
        td1 = td0 + 1
        out = tensordict.stack([td0, td1], dim=1)
        assert type(out) is TensorDict
        assert out.batch_size == (3, 2)
        assert (out == torch.stack([td0, td1], dim=1)).all()

        out = tensordict.maybe_dense_stack([td0, td1])
        assert type(out) is TensorDict
        assert (out == torch.stack([td0, td1])).all()
        # Different keys cannot be stacked densely, so the result is a lazy stack
        td2 = TensorDict(a=torch.zeros(3), d=torch.ones(3), batch_size=[3])
        out = tensordict.maybe_dense_stack([td0, td2])
        assert isinstance(out, LazyStackedTensorDict)
        assert out.batch_size == (2, 3)
        assert out[0] is td0
        assert out[1] is td2

    def test_module_level_save_load_memmap(self, tmp_path):
        td = TensorDict(a=torch.zeros(3), b={"c": torch.ones(3, 2)}, batch_size=[3])
        tensordict.save(td, tmp_path / "saved")
        assert not td.is_memmap()
        loaded = tensordict.load(tmp_path / "saved")
        assert type(loaded) is TensorDict
        assert loaded.batch_size == td.batch_size
        assert (loaded == td).all()

        out = tensordict.memmap(td, tmp_path / "memmap")
        assert type(out) is TensorDict
        assert out.is_memmap()
        assert (out == td).all()
        assert (TensorDict.load_memmap(tmp_path / "memmap") == td).all()

    def test_module_level_from_consolidated(self, tmp_path):
        td = TensorDict(a=torch.zeros(3), b={"c": torch.ones(3, 2)}, batch_size=[3])
        td.consolidate(filename=tmp_path / "td.consolidated")
        out = tensordict.from_consolidated(tmp_path / "td.consolidated")
        assert type(out) is TensorDict
        assert out.batch_size == td.batch_size
        assert (out == td).all()

    @pytest.mark.parametrize(
        "name",
        [
            "float8_e4m3fn",
            "float8_e4m3fnuz",
            "float8_e5m2",
            "float8_e5m2fnuz",
            "float8_e8m0fnu",
            "float4_e2m1fn_x2",
            "bits8",
            "bits16",
            "bits1x8",
            "bits2x4",
            "bits4x2",
            "bcomplex32",
        ],
    )
    def test_save_consolidate_low_precision_dtypes(self, name, tmp_path):
        # #3432: these leaves were written by memmap but raised a KeyError
        # on load_memmap and consolidate
        dtype = getattr(torch, name, None)
        if not isinstance(dtype, torch.dtype):
            pytest.skip(f"torch.{name} is not available")
        raw = torch.randint(0, 256, (3, 8), dtype=torch.uint8)
        td = TensorDict(w=raw.view(dtype), nested={"b": torch.ones(3)}, batch_size=[3])

        def check(out):
            assert out["w"].dtype == dtype
            assert out["w"].shape == td["w"].shape
            assert torch.equal(out["w"].contiguous().view(torch.uint8), raw)
            assert (out["nested", "b"] == 1).all()

        with warnings.catch_warnings():
            # torch warns that bcomplex32 is experimental
            warnings.filterwarnings("ignore", "BComplex32 support is experimental")
            td.memmap(tmp_path / "memmap")
            check(TensorDict.load_memmap(tmp_path / "memmap"))
            tensordict.save(td, tmp_path / "saved.tdz", archive=True)
            check(tensordict.load(tmp_path / "saved.tdz"))
            check(pickle.loads(pickle.dumps(td.consolidate())))
            check(pickle.loads(pickle.dumps(td.consolidate(metadata=True))))
            td.consolidate(filename=tmp_path / "td.consolidated")
            check(tensordict.from_consolidated(tmp_path / "td.consolidated"))

    def test_numpy_dtype_table_unchanged(self):
        # #3432: the dtypes that only memmap and consolidate know by name do
        # not enter the NumPy table
        assert set(_NUMPY_TO_TORCH_DTYPE_DICT.values()) == {
            torch.bool,
            torch.complex128,
            torch.complex64,
            torch.float16,
            torch.float32,
            torch.float64,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.int8,
            torch.uint16,
            torch.uint32,
            torch.uint64,
            torch.uint8,
        }

    @pytest.mark.skipif(not _has_h5py, reason="h5py not installed")
    def test_module_level_from_h5(self, tmp_path):
        # https://github.com/pytorch/tensordict/issues/1942
        path = tmp_path / "data.h5"
        with h5py.File(path, "w") as file:
            file["a"] = np.arange(3)
        out = tensordict.from_h5(path)
        assert (out["a"] == torch.arange(3)).all()
        out.close()
        out = tensordict.from_h5(path, mode="r+", batch_size=[3])
        assert out.batch_size == (3,)
        out["a"] = torch.zeros(3, dtype=torch.long)
        out.close()
        out = tensordict.from_h5(path)
        assert (out["a"] == 0).all()
        out.close()

    @pytest.mark.skipif(not _has_safetensors, reason="safetensors not installed")
    def test_safetensors_round_trip(self, tmp_path):
        # https://github.com/pytorch/tensordict/issues/3087
        from safetensors.torch import load_file

        @tensorclass
        class Labeled:
            x: torch.Tensor
            label: str

        td = TensorDict(
            {
                "a": torch.arange(3),
                "config": NonTensorData({"lr": [0.1, None]}),
                "labeled": Labeled(x=torch.zeros(3, 2), label="hi", batch_size=[3]),
                "nested": {"b.c": torch.ones(3, 4, dtype=torch.bfloat16)},
            },
            batch_size=[3],
            names=["time"],
        )
        tensordict.to_safetensors(td, tmp_path / "td.safetensors")
        assert sorted(load_file(tmp_path / "td.safetensors")) == [
            "a",
            "labeled.x",
            "nested.b.c",
        ]
        out = tensordict.from_safetensors(tmp_path / "td.safetensors")
        assert type(out) is TensorDict
        assert out.names == ["time"]
        assert out["nested"].batch_size == (3,)
        assert list(out.keys(True, True)) == list(td.keys(True, True))
        assert type(out["labeled"]) is Labeled
        assert out["labeled"].label == "hi"
        assert out["config"] == {"lr": [0.1, None]}
        assert out["nested", "b.c"].dtype == torch.bfloat16
        assert (out == td).all()
        out = tensordict.from_safetensors(tmp_path / "td.safetensors", device="cpu")
        assert out.device == torch.device("cpu")

        tensordict.to_safetensors(td["labeled"], tmp_path / "tc.safetensors")
        out = tensordict.from_safetensors(tmp_path / "tc.safetensors")
        assert type(out) is Labeled
        assert (out == td["labeled"]).all()

    @pytest.mark.skipif(not _has_safetensors, reason="safetensors not installed")
    @pytest.mark.parametrize("view_kind", ["conjugate", "negative", "strided"])
    def test_safetensors_view_bits(self, tmp_path, view_kind):
        # #3434: the safetensors writer wrote a conjugate view's storage, which
        # holds the values before conjugation
        if view_kind == "conjugate":
            tensor = torch.tensor([1 + 2j, 3 - 1j]).conj()
        elif view_kind == "negative":
            tensor = torch._neg_view(torch.tensor([1.0, 2.0]))
        else:
            tensor = torch.tensor([[1 + 2j, 3 - 1j], [2j, 4]]).t().conj()
        td = TensorDict(x=tensor, y=torch.arange(2))
        tensordict.to_safetensors(td, tmp_path / "td.safetensors")
        out = tensordict.from_safetensors(tmp_path / "td.safetensors")
        assert out["x"].tolist() == tensor.tolist()
        assert torch.equal(out["y"], td["y"])

    @pytest.mark.skipif(not _has_safetensors, reason="safetensors not installed")
    def test_safetensors_module(self, tmp_path):
        # https://github.com/pytorch/tensordict/issues/3087
        from safetensors.torch import save_file

        def make_model():
            return nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))

        model = make_model()
        tensordict.to_safetensors(
            TensorDict.from_module(model), tmp_path / "td.safetensors"
        )
        # A file without tensordict metadata, as on the Hugging Face Hub.
        save_file(model.state_dict(), tmp_path / "hf.safetensors")
        for name in ("td.safetensors", "hf.safetensors"):
            params = tensordict.from_safetensors(tmp_path / name)
            assert params["0"].batch_size == ()
            new_model = make_model()
            params.to_module(new_model, inplace=True)
            new_state_dict = new_model.state_dict()
            for key, value in model.state_dict().items():
                assert torch.equal(new_state_dict[key], value), key

    @pytest.mark.skipif(not _has_safetensors, reason="safetensors not installed")
    def test_safetensors_shared_storage(self, tmp_path):
        # https://github.com/pytorch/tensordict/issues/3087
        weight = torch.randn(4, 4)
        tied = TensorDict(a=weight, b=weight, c=weight[1:], d=weight.t())
        consolidated = TensorDict(
            a=torch.zeros(3), b={"c": torch.ones(3, 2)}, batch_size=[3]
        ).consolidate()
        for td in (tied, consolidated):
            tensordict.to_safetensors(td, tmp_path / "td.safetensors")
            assert (
                tensordict.from_safetensors(tmp_path / "td.safetensors") == td
            ).all()

    @pytest.mark.skipif(not _has_safetensors, reason="safetensors not installed")
    def test_safetensors_unbatched(self, tmp_path):
        # #3235
        from tensordict import UnbatchedTensor

        u = UnbatchedTensor(torch.arange(12.0).view(3, 4))
        td = TensorDict(
            x=torch.zeros(3),
            u=u,
            sub=TensorDict(v=UnbatchedTensor(torch.ones(5)), batch_size=[3, 2]),
            batch_size=[3],
        )
        stack = LazyStackedTensorDict(
            *[TensorDict(x=torch.zeros(2), u=u, batch_size=[2]) for _ in range(3)]
        )
        for data in (td, stack):
            tensordict.to_safetensors(data, tmp_path / "td.safetensors")
            out = tensordict.from_safetensors(tmp_path / "td.safetensors")
            assert out.batch_size == data.batch_size
            for key in data.keys(True, True):
                assert (type(out.get(key)) is UnbatchedTensor) == (key != "x")
                assert (out.get(key) == data.get(key)).all()
            assert out.get("u").batch_size == data.batch_size
            assert out[0].get("u").shape == (3, 4)

    @pytest.mark.skipif(not _has_safetensors, reason="safetensors not installed")
    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_safetensors_lazy_stack(self, tmp_path, stack_dim):
        # #3267
        stack = lazy_stack(
            [
                TensorDict(
                    a=torch.full((3,), float(i)),
                    sub=TensorDict(b=torch.zeros(3, 2), batch_size=[3]),
                    batch_size=[3],
                    names=["time"],
                )
                for i in range(2)
            ],
            stack_dim,
        )
        tensordict.to_safetensors(stack, tmp_path / "td.safetensors")
        out = tensordict.from_safetensors(tmp_path / "td.safetensors")
        assert type(out) is LazyStackedTensorDict
        assert out.stack_dim == stack_dim
        assert out.batch_size == stack.batch_size
        assert out.names == stack.names
        assert len(out.tensordicts) == 2
        assert all(type(entry) is TensorDict for entry in out.tensordicts)
        assert type(out["sub"]) is LazyStackedTensorDict
        assert out["sub"].stack_dim == stack_dim
        assert (out == stack).all()
        # A write into an entry shows in the stack.
        out.tensordicts[1]["a"][0] = 5.0
        assert out["a"].unbind(stack_dim)[1][0] == 5.0

    @pytest.mark.skipif(not _has_safetensors, reason="safetensors not installed")
    def test_safetensors_nested_lazy_stack(self, tmp_path):
        # #3267
        @tensorclass
        class Point:
            x: torch.Tensor

        entries = [
            TensorDict(a=torch.full((3,), float(i)), batch_size=[3]) for i in range(2)
        ]
        points = [Point(x=torch.full((3,), float(i)), batch_size=[3]) for i in range(2)]
        td = TensorDict(
            obs=lazy_stack(entries, 1),
            points=lazy_stack(points, 1),
            batch_size=[3],
        )
        tensordict.to_safetensors(td, tmp_path / "td.safetensors")
        out = tensordict.from_safetensors(tmp_path / "td.safetensors")
        assert type(out) is TensorDict
        assert type(out["obs"]) is LazyStackedTensorDict
        assert out["obs"].stack_dim == 1
        assert type(out["points"]) is Point
        assert type(out["points"]._tensordict) is LazyStackedTensorDict
        assert out["points"]._tensordict.stack_dim == 1
        assert (out == td).all()

    @pytest.mark.skipif(not _has_safetensors, reason="safetensors not installed")
    def test_safetensors_lazy_stack_without_stack_dim(self, tmp_path):
        # #3267: a file written without the stack dim loads as a dense TensorDict.
        from safetensors import safe_open
        from safetensors.torch import save_file

        stack = lazy_stack(
            [
                TensorDict(a=torch.full((3,), float(i)), batch_size=[3])
                for i in range(2)
            ],
            1,
        )
        tensordict.to_safetensors(stack, tmp_path / "td.safetensors")
        with safe_open(tmp_path / "td.safetensors", framework="pt") as file:
            metadata = json.loads(file.metadata()["tensordict"])
        assert metadata["root"].pop("stack_dim") == 1
        save_file(
            {"a": stack["a"].contiguous()},
            tmp_path / "td.safetensors",
            metadata={"tensordict": json.dumps(metadata)},
        )
        out = tensordict.from_safetensors(tmp_path / "td.safetensors")
        assert type(out) is TensorDict
        assert out.batch_size == (3, 2)
        assert (out == stack).all()

    @pytest.mark.skipif(not _has_safetensors, reason="safetensors not installed")
    @pytest.mark.parametrize(
        "case",
        [
            "object",
            "tuple",
            "jagged",
            "non_tensor_stack",
            "exclusive_keys",
            "nested_exclusive_keys",
            "bare_non_tensor",
            "same_name",
        ],
    )
    def test_safetensors_errors(self, tmp_path, case):
        # https://github.com/pytorch/tensordict/issues/3087
        error, match = TypeError, "not a JSON value"
        if case == "object":
            td = TensorDict(a=NonTensorData(object()))
        elif case == "tuple":
            td = TensorDict(a=NonTensorData((1, 2)))
        elif case == "jagged":
            jagged = torch.nested.nested_tensor(
                [torch.zeros(2), torch.zeros(3)], layout=torch.jagged
            )
            td = TensorDict(a=jagged)
            match = "only dense tensors"
        elif case == "non_tensor_stack":
            td = TensorDict(a=NonTensorStack.from_list(["a", "b"]))
            match = "non-tensor stack"
        elif case == "exclusive_keys":
            # Only the first entry has "b": items() would silently drop it.
            stack = LazyStackedTensorDict(
                TensorDict(a=torch.zeros(()), b=torch.zeros(())),
                TensorDict(a=torch.zeros(())),
            )
            td = TensorDict(obs=stack)
            match = "entries have different keys"
        elif case == "nested_exclusive_keys":
            # A stack of stacks: the inner stacks list only their shared keys.
            inner = LazyStackedTensorDict(
                TensorDict(a=torch.zeros(3), b=torch.zeros(3), batch_size=[3]),
                TensorDict(a=torch.zeros(3), batch_size=[3]),
            )
            td = TensorDict(obs=lazy_stack([inner, inner], dim=1))
            match = "entries have different keys"
        elif case == "bare_non_tensor":
            td = NonTensorData("hi")
            match = "put it in a tensordict first"
        else:
            # ("a", "b.c") and ("a.b", "c") have the same name in the file.
            td = TensorDict({"a": {"b.c": torch.zeros(())}, "a.b": {"c": 0}})
            error, match = ValueError, "have the safetensors name 'a.b.c'"
        with pytest.raises(error, match=match):
            tensordict.to_safetensors(td, tmp_path / "td.safetensors")

    @pytest.mark.skipif(not _has_safetensors, reason="safetensors not installed")
    def test_safetensors_unknown_class(self, tmp_path):
        # https://github.com/pytorch/tensordict/issues/3087
        from safetensors import safe_open
        from safetensors.torch import save_file

        tensordict.to_safetensors(
            TensorDict(a=torch.zeros(2)), tmp_path / "td.safetensors"
        )
        with safe_open(tmp_path / "td.safetensors", framework="pt") as file:
            metadata = json.loads(file.metadata()["tensordict"])
        metadata["root"]["class"] = "<class 'not_imported.Labeled'>"
        save_file(
            {"a": torch.zeros(2)},
            tmp_path / "td.safetensors",
            metadata={"tensordict": json.dumps(metadata)},
        )
        with pytest.raises(RuntimeError, match="Could not find the tensorclass"):
            tensordict.from_safetensors(tmp_path / "td.safetensors")

    # Module-level function -> (the TensorDict method it forwards to, the
    # parameters whose default may differ). from_module locks its result by
    # default, as documented, and TensorDict.from_module does not.
    _MODULE_FUNCTION_TARGETS = {
        "from_any": ("from_any", ()),
        "from_consolidated": ("from_consolidated", ()),
        "from_csv": ("from_csv", ()),
        "from_dict": ("from_dict", ()),
        "from_h5": ("from_h5", ()),
        "from_json": ("from_json", ()),
        "from_module": ("from_module", ("lock",)),
        "from_modules": ("from_modules", ()),
        "from_namedtuple": ("from_namedtuple", ()),
        "from_pandas": ("from_pandas", ()),
        "from_parquet": ("from_parquet", ()),
        "from_pytree": ("from_pytree", ()),
        "from_struct_array": ("from_struct_array", ()),
        "from_tuple": ("from_tuple", ()),
        "from_zarr": ("from_zarr", ()),
        "fromkeys": ("fromkeys", ()),
        "lazy_stack": ("lazy_stack", ()),
        # TensorDict.load takes (prefix, *args, **kwargs) and calls load_memmap.
        "load": ("load_memmap", ()),
        "load_memmap": ("load_memmap", ()),
        "maybe_dense_stack": ("maybe_dense_stack", ()),
        "memmap": ("memmap", ()),
        "save": ("save", ()),
    }

    @pytest.mark.parametrize("name", sorted(_MODULE_FUNCTION_TARGETS))
    def test_module_level_signature(self, name):
        # https://github.com/pytorch/tensordict/issues/1954
        target_name, defaults_may_differ = self._MODULE_FUNCTION_TARGETS[name]
        # The first parameter is the input (``data`` where the method has
        # ``self``), and some functions name it differently.
        function_params = list(
            inspect.signature(getattr(tensordict, name)).parameters.values()
        )[1:]
        target_params = list(
            inspect.signature(getattr(TensorDict, target_name)).parameters.values()
        )[1:]
        function_params = {p.name: p for p in function_params}
        target_params = {p.name: p for p in target_params}
        function_var_kw = any(p.kind is p.VAR_KEYWORD for p in function_params.values())
        target_var_kw = any(p.kind is p.VAR_KEYWORD for p in target_params.values())
        assert function_var_kw or not target_var_kw
        for param_name, param in target_params.items():
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                continue
            if param_name not in function_params:
                assert function_var_kw, param_name
                continue
            assert function_params[param_name].kind == param.kind, param_name
            if param_name not in defaults_may_differ:
                assert function_params[param_name].default == param.default, param_name
        for param_name, param in function_params.items():
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                continue
            assert param_name in target_params or target_var_kw, param_name

    def test_module_level_forwards_arguments(self, tmp_path):
        # https://github.com/pytorch/tensordict/issues/1954
        td = TensorDict(a=torch.arange(3), nested={"b": torch.ones(3)}, batch_size=[3])
        stacked = tensordict.lazy_stack([td, td], stack_dim_name="time")
        assert stacked.names[0] == "time"

        saved = tensordict.save(td, tmp_path / "saved.tdz", archive=True)
        assert (saved == td).all()
        nested = tensordict.load_memmap(
            tmp_path / "saved.tdz", subpath="nested", num_threads=2
        )
        assert (nested["b"] == 1).all()
        nested = tensordict.load(tmp_path / "saved.tdz", subpath=("nested",))
        assert (nested["b"] == 1).all()

        tensordict.memmap(td, tmp_path / "memmap")
        with pytest.raises(RuntimeError, match="already exists"):
            tensordict.memmap(td, tmp_path / "memmap", existsok=False)

        module = nn.Sequential(nn.Linear(2, 3), nn.ReLU())
        assert "1" not in tensordict.from_module(module).keys()
        assert "1" in tensordict.from_module(module, filter_empty=False).keys()
        out = tensordict.from_dict(
            {"a": torch.zeros(3)}, batch_size=[3], names=["time"]
        )
        assert out.names == ["time"]

    def test_from_dataclass(self):
        @dataclass
        class MyClass:
            a: int
            b: Any

        obj = MyClass(a=0, b=1)
        obj_td = TensorDict.from_dataclass(obj)
        with pytest.warns(FutureWarning, match="keeping the Python value"):
            obj_tc = TensorDict.from_dataclass(obj, as_tensorclass=True)
        assert is_tensorclass(obj_tc)
        assert not is_tensorclass(obj_td)

    def test_from_dataclass_type(self):
        # https://github.com/pytorch/tensordict/issues/2960
        @dataclass
        class Data:
            x: torch.Tensor

        @dataclass
        class Factory:
            x: list = field(default_factory=list)

        @dataclass
        class Defaults:
            n: int = 3

        class TCDefaults(TensorClass):
            n: int = 3

        with pytest.raises(TypeError, match="cannot all be read from the class"):
            TensorDict.from_dataclass(TCDefaults)
        for cls in (Data, Factory):
            with pytest.raises(TypeError, match="Pass an instance"):
                TensorDict.from_dataclass(cls)
            with pytest.raises(TypeError, match="Pass an instance"):
                TensorDict.from_any(cls)
            with pytest.raises(TypeError, match="Pass an instance"):
                TensorDict.from_dict({"c": cls})
            assert is_tensorclass(TensorDict.from_dataclass(cls, as_tensorclass=True))

    def test_from_dataclass_type_defaults_warns(self):
        # https://github.com/pytorch/tensordict/issues/2960
        @dataclass
        class Defaults:
            n: int = 3

        @dataclass
        class Holder:
            cfg: type = Defaults

        # A type whose fields all have defaults gives a tensordict of them,
        # with a warning: from 0.17 from_dataclass raises and the others keep
        # the type.
        with pytest.warns(FutureWarning, match="Starting with TensorDict 0.17"):
            assert TensorDict.from_dataclass(Defaults)["n"] == 3
        with pytest.warns(FutureWarning, match="Starting with TensorDict 0.17"):
            assert TensorDict.from_any(Defaults)["n"] == 3
        with pytest.warns(FutureWarning, match="Starting with TensorDict 0.17"):
            assert TensorDict.from_dict({"c": Defaults})["c", "n"] == 3
        with pytest.warns(FutureWarning, match="Starting with TensorDict 0.17"):
            assert TensorDict.from_dataclass(Holder())["cfg", "n"] == 3
        # Instances, as_tensorclass=True and the constructor stay silent.
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            assert TensorDict.from_dataclass(Defaults())["n"] == 3
            assert TensorDict.from_any(Defaults())["n"] == 3
            assert TensorDict.from_dict({"c": Defaults()})["c", "n"] == 3
            assert is_tensorclass(
                TensorDict.from_dataclass(Defaults, as_tensorclass=True)
            )
            assert TensorDict(c=Defaults)["c"] is Defaults
        assert not [w for w in record if issubclass(w.category, FutureWarning)]

    @pytest.mark.parametrize("batch_dims", [None, 1, 2])
    def test_from_any_dataclass_batch_dims(self, batch_dims):
        @dataclass
        class MyClass:
            a: torch.Tensor
            b: Any

        obj = MyClass(
            a=torch.zeros(3, 4, 5),
            b=MyClass(a=torch.zeros(3, 4, 5, 6), b=torch.zeros(3, 4, 5)),
        )
        td = TensorDict.from_any(obj, auto_batch_size=True, batch_dims=batch_dims)
        expected = torch.Size([3, 4, 5][:batch_dims])
        assert td.batch_size == expected
        assert td["b"].batch_size == expected
        td_dataclass = TensorDict.from_dataclass(
            obj, auto_batch_size=True, batch_dims=batch_dims
        )
        assert td_dataclass.batch_size == expected

    def test_from_any_dataclass_batch_dims_non_tensor_stack(self):
        @dataclass
        class MyClass:
            a: torch.Tensor
            b: Any

        obj = MyClass(a=torch.zeros(3, 4, 5), b=[["x", "y"], ["z", "w"], ["u", "v"]])
        td = TensorDict.from_any(obj, auto_batch_size=True, batch_dims=1)
        assert td.batch_size == (3,)
        assert td.get("b").batch_size == (3, 2)

    @pytest.mark.parametrize("batch_size", [None, [3, 4]])
    @pytest.mark.parametrize("batch_dims", [None, 1, 2])
    @pytest.mark.parametrize("device", get_available_devices())
    def test_from_dict(self, batch_size, batch_dims, device):
        data = {
            "a": torch.zeros(3, 4, 5),
            "b": {"c": torch.zeros(3, 4, 5, 6)},
            ("d", "e"): torch.ones(3, 4, 5),
            ("b", "f"): torch.zeros(3, 4, 5, 5),
            ("d", "g", "h"): torch.ones(3, 4, 5),
        }
        if batch_dims and batch_size:
            with pytest.raises(ValueError, match="both"):
                TensorDict.from_dict(
                    data, batch_size=batch_size, batch_dims=batch_dims, device=device
                )
            return
        data = TensorDict.from_dict(
            data,
            batch_size=batch_size,
            batch_dims=batch_dims,
            device=device,
            auto_batch_size=True,
        )
        assert data.device == device
        assert "a" in data.keys()
        assert ("b", "c") in data.keys(True)
        assert ("b", "f") in data.keys(True)
        assert ("d", "e") in data.keys(True)
        assert data.device == device
        if batch_dims:
            assert data.ndim == batch_dims
            assert data["b"].ndim == batch_dims
            assert data["d"].ndim == batch_dims
            assert data["d", "g"].ndim == batch_dims
        elif batch_size:
            assert data.batch_size == torch.Size(batch_size)
            assert data["b"].batch_size == torch.Size(batch_size)
            assert data["d"].batch_size == torch.Size(batch_size)
            assert data["d", "g"].batch_size == torch.Size(batch_size)

    @pytest.mark.parametrize("value", [7, 1.5, True])
    def test_from_dict_to_dict_non_tensor_scalar(self, value):
        # https://github.com/pytorch/tensordict/issues/3266: to_dict writes
        # non-tensor data as its Python value, and from_dict read a scalar as a
        # 0-dim tensor that does not fit the batch size.
        td = TensorDict(a=torch.zeros(3), batch_size=[3])
        td.set_non_tensor("n", value)
        td.set_non_tensor(("nested", "n"), value)
        out = TensorDict.from_dict(td.to_dict(), batch_size=[3])
        for key in ("n", ("nested", "n")):
            assert isinstance(out.get(key), NonTensorData)
            assert out.get(key).batch_size == (3,)
            assert type(out[key]) is type(value)
            assert out[key] == value
        assert out["nested"].batch_size == (3,)
        # Without a batch size, a scalar is still read as a 0-dim tensor.
        assert isinstance(TensorDict.from_dict({"n": value})["n"], torch.Tensor)

    @pytest.mark.parametrize(
        "value",
        [np.int64(7), np.float32(1.5), np.bool_(True), np.float64(1.5)],
        ids=lambda v: type(v).__name__,
    )
    def test_from_dict_to_dict_numpy_scalar(self, value):
        # #3335: from_dict read NumPy scalars other than np.float64 as 0-dim
        # tensors, which do not fit the batch size.
        td = TensorDict(a=torch.zeros(3), batch_size=[3])
        td.set_non_tensor("n", value)
        td.set_non_tensor(("nested", "n"), value)
        out = TensorDict.from_dict(td.to_dict(), batch_size=[3])
        for key in ("n", ("nested", "n")):
            assert isinstance(out.get(key), NonTensorData)
            assert out.get(key).batch_size == (3,)
            assert type(out[key]) is type(value)
            assert out[key] == value
        # Without a batch size, a NumPy scalar is still read as a 0-dim tensor.
        assert isinstance(TensorDict.from_dict({"n": value})["n"], torch.Tensor)

    @pytest.mark.parametrize(
        "value", [2**80, -(2**70), np.uint64(5)], ids=["2**80", "-2**70", "uint64"]
    )
    def test_from_dict_to_dict_scalar_not_a_tensor(self, value):
        # #3335: an int beyond int64 or a np.uint64 cannot become a tensor at
        # all. With a batch size, from_dict reads it back as non-tensor data,
        # as other scalars.
        td = TensorDict(a=torch.zeros(3), batch_size=[3])
        td.set_non_tensor(("nested", "n"), value)
        td.set_non_tensor("n", value)
        out = TensorDict.from_dict(td.to_dict(), batch_size=[3])
        for key in ("n", ("nested", "n")):
            assert isinstance(out.get(key), NonTensorData)
            assert out[key] == value
        # a wrong-shaped tensor next to it raises as before
        with pytest.raises(RuntimeError, match="batch dimension mismatch"):
            TensorDict.from_dict({"n": value, "b": torch.zeros(2)}, batch_size=[3])

    @pytest.mark.parametrize(
        "op",
        [
            "lazy_eq",
            "lazy_eq_nested",
            "lazy_update",
            "lazy_update_new_key",
            "lazy_update_at_",
            "dense_setitem_slice",
            "dense_setitem_mask",
        ],
    )
    def test_dict_scalar_operand_still_raises(self, op):
        # https://github.com/pytorch/tensordict/issues/3266: from_dict reads a
        # Python scalar as non-tensor data, but the dicts that comparisons,
        # updates and indexed writes convert still read it as a 0-dim tensor,
        # which does not fit the batch size. Reading it as non-tensor data
        # would compare zeros with 1 as True, or replace a tensor with
        # non-tensor data.
        lazy = LazyStackedTensorDict(
            *[
                TensorDict(a=torch.zeros(()), n=TensorDict(a=torch.zeros(())))
                for _ in range(3)
            ]
        )
        dense = TensorDict(a=torch.zeros(3), batch_size=[3])
        ops = {
            "lazy_eq": lambda: lazy == {"a": 1},
            "lazy_eq_nested": lambda: lazy == {"n": {"a": 1}},
            "lazy_update": lambda: lazy.update({"a": 7}),
            "lazy_update_new_key": lambda: lazy.update({"x": 7}),
            "lazy_update_at_": lambda: lazy.update_at_({"a": 1}, slice(0, 2)),
            "dense_setitem_slice": lambda: dense.__setitem__(slice(0, 2), {"a": 1}),
            "dense_setitem_mask": lambda: dense.__setitem__(
                torch.tensor([True, False, True]), {"a": 1}
            ),
        }
        with pytest.raises(RuntimeError, match="batch dimension mismatch"):
            ops[op]()
        assert isinstance(lazy.get("a"), torch.Tensor)
        assert "x" not in lazy.keys()
        assert (dense["a"] == 0).all()

    def test_from_dict_scalar_through_from_list_from_any_tensorclass(self):
        # https://github.com/pytorch/tensordict/issues/3266: from_list,
        # from_any and a tensorclass's from_dict convert dicts with from_dict,
        # so they read a scalar as non-tensor data too; the update methods of
        # a tensorclass still raise for it.
        class TC(TensorClass):
            a: torch.Tensor
            n: Any = None

        out = TensorDict.from_list(
            [{"a": torch.zeros(3), "n": 7}] * 2, batch_size=[2, 3]
        )
        assert isinstance(out.get("n"), NonTensorStack)
        assert out.get("n").batch_size == (2, 3)
        out = TensorDict.from_any({"a": torch.zeros(3), "n": 7}, batch_size=[3])
        assert isinstance(out.get("n"), NonTensorData)
        tc = TC.from_dict({"a": torch.zeros(3), "n": 7}, batch_size=[3])
        assert isinstance(tc._tensordict.get("n"), NonTensorData)
        assert tc.n == 7
        for update in (
            lambda: tc.update_({"a": 1.0}),
            lambda: tc.update_at_({"a": 1.0}, slice(0, 2)),
            lambda: tc.update({"a": 1.0}, inplace=True),
        ):
            with pytest.raises(RuntimeError, match="batch dimension mismatch"):
                update()
        assert (tc.a == 0).all()

    def test_is_accepted_class_matches_issubclass(self, monkeypatch):
        # #3569: _is_accepted_class memoizes issubclass(cls, _ACCEPTED_CLASSES).
        # It returns what that call returns for every class, also after the
        # accepted classes change.
        is_accepted = tensordict_base._is_accepted_class

        def check(*classes):
            for cls in classes:
                expected = issubclass(cls, tensordict_base._ACCEPTED_CLASSES)
                # a first check, then a memoized one
                assert is_accepted(cls) is expected, cls
                assert is_accepted(cls) is expected, cls

        @dataclass
        class Data:
            x: int

        class SubTensor(torch.Tensor):
            pass

        class SubTensorDict(TensorDict):
            pass

        @tensorclass
        class EarlyTensorClass:
            x: torch.Tensor

        zoo = [
            torch.Tensor,
            nn.Parameter,
            nn.Buffer,
            MemoryMappedTensor,
            tensordict.UnbatchedTensor,
            tensordict_base.ftdim.Tensor,
            SubTensor,
            TensorDictBase,
            TensorDict,
            SubTensorDict,
            _SubTensorDict,
            LazyStackedTensorDict,
            PersistentTensorDict,
            TensorDictParams,
            TypedTensorDict,
            TensorClass,
            EarlyTensorClass,
            NonTensorData,
            NonTensorStack,
            MetaData,
            np.ndarray,
            np.float32,
            np.float64,
            np.int64,
            np.bool_,
            float,
            int,
            bool,
            complex,
            str,
            bytes,
            list,
            tuple,
            dict,
            set,
            type(None),
            object,
            Data,
            namedtuple("Point", "x y"),
        ]
        check(*zoo)
        # only the classes that is_tensor_collection has seen are memoized
        for cls in zoo:
            is_tensor_collection(cls)
        check(*zoo)
        accepted = [cls for cls in zoo if is_accepted(cls)]
        assert torch.Tensor in accepted and TensorDict in accepted
        assert EarlyTensorClass in accepted and float not in accepted

        # classes that are defined, and registered, after the first checks
        @tensorclass
        class LateTensorClass:
            x: torch.Tensor

        class LateTensorClassSub(TensorClass):
            x: torch.Tensor

        class LateTyped(TypedTensorDict):
            x: torch.Tensor

        late = [LateTensorClass, LateTensorClassSub, LateTyped]
        check(*late, *zoo)
        assert all(is_accepted(cls) for cls in late)

        # a class that becomes accepted, and is not any more
        class Late:
            pass

        is_tensor_collection(Late)
        check(Late)
        assert not is_accepted(Late)
        with monkeypatch.context() as m:
            m.setattr(
                tensordict_base,
                "_ACCEPTED_CLASSES",
                (*tensordict_base._ACCEPTED_CLASSES, Late),
            )
            check(Late, *zoo)
            assert is_accepted(Late)
        check(Late, *zoo)
        assert not is_accepted(Late)

        # a class that is registered as a virtual subclass after its first check
        class Virtual:
            pass

        LocalABC = abc.ABCMeta("LocalABC", (), {})
        is_tensor_collection(Virtual)
        with monkeypatch.context() as m:
            m.setattr(
                tensordict_base,
                "_ACCEPTED_CLASSES",
                (*tensordict_base._ACCEPTED_CLASSES, LocalABC),
            )
            check(Virtual)
            assert not is_accepted(Virtual)
            LocalABC.register(Virtual)
            check(Virtual, *zoo)
            assert is_accepted(Virtual)

        # a class with a metaclass is checked without the memo: issubclass
        # accepts a Tensor subclass that cannot be hashed when Tensor comes
        # before every ABC in the tuple, and raises when an ABC, which hashes
        # the class, comes first
        class UnhashableMeta(type(torch.Tensor)):
            def __eq__(cls, other):
                return cls is other

        class UnhashableTensor(torch.Tensor, metaclass=UnhashableMeta):
            pass

        class RaisingHashMeta(type(torch.Tensor)):
            def __eq__(cls, other):
                return cls is other

            def __hash__(cls):
                raise ValueError("no hash")

        class RaisingHashTensor(torch.Tensor, metaclass=RaisingHashMeta):
            pass

        # issubclass reads no attribute of the metaclass
        class NoReadMetaMeta(type):
            def __getattribute__(cls, name):
                if name == "__hash__":
                    raise RuntimeError("no attribute read")
                return super().__getattribute__(name)

        class NoReadMeta(type(torch.Tensor), metaclass=NoReadMetaMeta):
            pass

        class NoReadTensor(torch.Tensor, metaclass=NoReadMeta):
            pass

        def outcome(func, *args):
            try:
                return func(*args)
            except (TypeError, ValueError) as err:
                return str(err)

        others = [
            cls for cls in tensordict_base._ACCEPTED_CLASSES if cls is not torch.Tensor
        ]
        for classes in ((torch.Tensor, *others), (*others, torch.Tensor)):
            with monkeypatch.context() as m:
                m.setattr(tensordict_base, "_ACCEPTED_CLASSES", classes)
                for cls in (UnhashableTensor, RaisingHashTensor, NoReadTensor):
                    expected = outcome(issubclass, cls, classes)
                    assert classes[0] is not torch.Tensor or expected is True
                    for _ in range(2):
                        assert outcome(is_accepted, cls) == expected

        # two classes that hash and compare equal through their metaclasses
        # do not share a result, whichever is checked first, also when the
        # __hash__ attribute of the metaclasses reads as the one of type
        class EqualMeta:
            def __eq__(cls, other):
                return isinstance(other, EqualMeta)

            def __hash__(cls):
                return 0

        class LyingMetaMeta(type):
            def __getattribute__(cls, name):
                if name == "__hash__":
                    return type.__hash__
                return super().__getattribute__(name)

        for metameta in (type, LyingMetaMeta):

            class EqualTensorMeta(EqualMeta, type(torch.Tensor), metaclass=metameta):
                pass

            class EqualPlainMeta(EqualMeta, type, metaclass=metameta):
                pass

            for tensor_first in (True, False):

                class EqualTensor(torch.Tensor, metaclass=EqualTensorMeta):
                    pass

                class EqualPlain(metaclass=EqualPlainMeta):
                    pass

                assert EqualTensor == EqualPlain
                assert hash(EqualTensor) == hash(EqualPlain)
                pair = [EqualTensor, EqualPlain]
                if not tensor_first:
                    pair.reverse()
                # as a write of a value of each class does before the check
                for cls in pair:
                    is_tensor_collection(cls)
                check(*pair, *pair)
                assert is_accepted(EqualTensor) and not is_accepted(EqualPlain)

    def test_is_accepted_class_follows_bases_and_metaclasses(self, monkeypatch):
        # #3569: _is_accepted_class gives what issubclass gives after the
        # __bases__ of a checked class, or of one of its ancestors, are
        # reassigned, and while an accepted class has a metaclass whose
        # __subclasscheck__ answers from state of its own, in both directions.
        is_accepted = tensordict_base._is_accepted_class

        def check(*classes):
            out = []
            for cls in classes:
                # as a write of a value of the class does before the check
                is_tensor_collection(cls)
                expected = issubclass(cls, tensordict_base._ACCEPTED_CLASSES)
                assert is_accepted(cls) is expected, cls
                assert is_accepted(cls) is expected, cls
                out.append(expected)
            return out

        @tensorclass
        class Base:
            x: torch.Tensor

        class Plain:
            pass

        class ToTensorClass(Plain):
            pass

        class FromTensorClass(Base):
            pass

        class Ancestor(Plain):
            pass

        class Descendant(Ancestor):
            pass

        classes = (ToTensorClass, FromTensorClass, Descendant)
        assert check(*classes) == [False, True, False]
        ToTensorClass.__bases__ = (Base,)
        FromTensorClass.__bases__ = (Plain,)
        Ancestor.__bases__ = (Base,)
        assert check(*classes) == [True, False, True]
        ToTensorClass.__bases__ = (Plain,)
        FromTensorClass.__bases__ = (Base,)
        Ancestor.__bases__ = (Plain,)
        assert check(*classes) == [False, True, False]

        class RegistryMeta(type):
            registry = set()

            def __subclasscheck__(cls, subclass):
                return subclass in RegistryMeta.registry or type.__subclasscheck__(
                    cls, subclass
                )

        Registered = RegistryMeta("Registered", (), {})

        class Joins:
            pass

        class Leaves:
            pass

        RegistryMeta.registry.add(Leaves)
        with monkeypatch.context() as m:
            m.setattr(
                tensordict_base,
                "_ACCEPTED_CLASSES",
                (*tensordict_base._ACCEPTED_CLASSES, Registered),
            )
            assert check(Joins, Leaves) == [False, True]
            RegistryMeta.registry.add(Joins)
            RegistryMeta.registry.discard(Leaves)
            assert check(Joins, Leaves) == [True, False]

    def test_is_accepted_class_keeps_no_class_alive(self):
        # #3569: the memo of _is_accepted_class does not keep alive a class
        # that is created at run time.
        class Local:
            pass

        ref = weakref.ref(Local)
        assert not tensordict_base._is_accepted_class(Local)
        assert not tensordict_base._is_accepted_class(Local)
        del Local
        gc.collect()
        assert ref() is None

    def test_write_value_class_checked_once(self, monkeypatch):
        # #3569: a write of a float, an int, a bool, an array or a string
        # tested the class of the value against each of the accepted classes
        # (22 or more, most of them ABCs) at every call. The result is
        # memoized.
        td = TensorDict(a=torch.zeros(3))
        array = np.zeros(3, dtype=np.float32)
        writes = [
            lambda: td.set("x", 1.0),
            lambda: td.set("n", array),
            lambda: td.set("s", "a string"),
            lambda: td.update({"x": 2.0, "s": "another"}),
            lambda: TensorDict({"a": 1.0, "b": 2, "c": True}),
            lambda: tensordict_base._is_accepted_class(float),
        ]
        for write in writes:
            write()
        value_classes = (float, int, bool, np.ndarray, str)
        accepted_classes = tensordict_base._ACCEPTED_CLASSES
        calls = []
        subclasscheck = abc.ABCMeta.__subclasscheck__

        def recorded_subclasscheck(cls, subclass):
            if subclass in value_classes and cls in accepted_classes:
                calls.append((cls, subclass))
            return subclasscheck(cls, subclass)

        monkeypatch.setattr(abc.ABCMeta, "__subclasscheck__", recorded_subclasscheck)
        for write in writes:
            write()
        monkeypatch.undo()
        assert not calls

    @pytest.mark.parametrize("kind", ["tensordict", "tensorclass"])
    @pytest.mark.parametrize(
        "call",
        [
            pytest.param(lambda x, y: x.__setitem__(0, y[0]), id="x[0] = y"),
            pytest.param(lambda x, y: x.__setitem__([0, 1], y[:2]), id="x[[0, 1]] = y"),
            pytest.param(lambda x, y: torch.stack([x, y]), id="stack"),
            pytest.param(lambda x, y: torch.cat([x, y]), id="cat"),
            pytest.param(
                lambda x, y: torch.gather(x, 0, torch.tensor([0, 1])), id="gather"
            ),
            pytest.param(lambda x, y: x[0], id="x[0]"),
            pytest.param(lambda x, y: x.unbind(0), id="unbind"),
            pytest.param(lambda x, y: x.unsqueeze(0), id="unsqueeze"),
            pytest.param(lambda x, y: x.reshape(2, 2), id="reshape"),
            pytest.param(lambda x, y: x.view(-1), id="view"),
            pytest.param(lambda x, y: x.expand(3, 4), id="expand"),
            pytest.param(lambda x, y: x.clone(), id="clone"),
            pytest.param(lambda x, y: x + 1, id="x + 1"),
        ],
    )
    def test_common_calls_check_no_abstract_class(self, call, kind, monkeypatch):
        # isinstance(x, TensorDictBase) asks ABCMeta, which looks in a cache that
        # all threads share: without the GIL, threads that make such calls wait
        # for each other there. If this fails, ask type(x) is TensorDict before
        # the isinstance().
        def make():
            td = TensorDict(
                a=torch.zeros(4),
                n=TensorDict(b=torch.zeros(4), batch_size=[4]),
                batch_size=[4],
            )
            if kind == "tensorclass":
                return _LazyStackHolder(held=td, batch_size=[4])
            return td

        checks = []

        def record(name):
            check = getattr(abc.ABCMeta, name)

            def recorded(cls, obj):
                # numbers.Number is an abstract class too
                if cls.__module__.startswith(("tensordict", "numbers")):
                    checks.append((name, cls, obj))
                return check(cls, obj)

            monkeypatch.setattr(abc.ABCMeta, name, recorded)

        x, y = make(), make()
        call(x, y)
        record("__instancecheck__")
        record("__subclasscheck__")
        call(x, y)
        monkeypatch.undo()
        assert not checks

    def test_write_scalar_array_and_row_values(self):
        # #3569: the values that these writes store, which the memo of
        # _is_accepted_class must not change.
        for _ in range(2):
            td = TensorDict(a=torch.zeros(3))
            td.set("x", 1.0)
            td.set("i", 2)
            td.set("n", np.arange(3, dtype=np.float64))
            td.set("s", "a string")
            assert type(td.get("x")) is torch.Tensor
            assert td["x"].dtype == torch.float32 and td["x"].shape == ()
            assert td["x"] == 1.0
            assert td["i"].dtype == torch.int64 and td["i"] == 2
            assert td["n"].dtype == torch.float64
            assert td["n"].tolist() == [0.0, 1.0, 2.0]
            assert isinstance(td.get("s"), NonTensorData) and td["s"] == "a string"
            td = TensorDict({"a": 1.0, "b": 2, "c": True})
            assert list(td.keys()) == ["a", "b", "c"]
            assert td.batch_size == ()
            assert [td[key].dtype for key in "abc"] == [
                torch.float32,
                torch.int64,
                torch.bool,
            ]
            assert [td[key].item() for key in "abc"] == [1.0, 2, True]

            td = TensorDict(
                obs=torch.zeros(4, 3),
                done=torch.zeros(4, 1, dtype=torch.bool),
                param=torch.zeros(4, 2),
                next=TensorDict(reward=torch.zeros(4, 1), batch_size=[4]),
                batch_size=[4],
            )
            row = TensorDict(
                obs=torch.ones(3),
                done=torch.ones(1, dtype=torch.bool),
                param=nn.Parameter(torch.ones(2)),
                next=TensorDict(reward=torch.full((1,), 2.0)),
            )
            obs = td["obs"]
            assert td.update_at_(row, 0) is td
            assert td["obs"] is obs
            assert td["obs"].tolist() == [[1.0] * 3, [0.0] * 3, [0.0] * 3, [0.0] * 3]
            assert td["done"].dtype == torch.bool
            assert td["done"].squeeze(-1).tolist() == [True, False, False, False]
            assert type(td.get("param")) is torch.Tensor
            assert td["param"].sum(-1).tolist() == [2.0, 0.0, 0.0, 0.0]
            assert td["next", "reward"].squeeze(-1).tolist() == [2.0, 0.0, 0.0, 0.0]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"batch_size": [2, 3]},
            {"auto_batch_size": True},
            {"batch_dims": 2},
            {"batch_size": [2, 3], "lazy": True},
            {"auto_batch_size": True, "lazy": True},
            {"batch_size": [2, 3], "lazy": False},
        ],
    )
    def test_from_list_names(self, kwargs):
        # https://github.com/pytorch/tensordict/issues/2370
        data = [{"a": torch.zeros(3)}, {"a": torch.zeros(3)}]
        td = TensorDict.from_list(data, names=["x", "y"], **kwargs)
        assert td.batch_size == (2, 3)
        assert td.names == ["x", "y"]

    def test_from_list_names_mismatch(self):
        data = [{"a": torch.zeros(3)}, {"a": torch.zeros(3)}]
        with pytest.warns(FutureWarning, match="Starting with TensorDict 0.17"):
            td = TensorDict.from_list(data, batch_dims=1, names=["x", "y"])
        assert td.names == [None]
        with pytest.raises(ValueError):
            TensorDict.from_list(data, batch_size=[2, 3], names=["x"])

    def test_from_list_tensor_collections_warn(self):
        # https://github.com/pytorch/tensordict/issues/2979
        td = TensorDict(a=torch.zeros(3))
        td3 = TensorDict(a=torch.zeros(3), batch_size=[3])
        with pytest.warns(FutureWarning, match="batch_size.* for the tensor"):
            assert TensorDict.from_list([td, td], batch_size=[2, 3]).batch_size == (2,)
        with pytest.warns(FutureWarning, match="Starting with TensorDict 0.17"):
            out = TensorDict.from_list([td3, td3], batch_size=[2])
        assert out.batch_size == (2, 3)
        with pytest.warns(FutureWarning, match="device.* for the tensor"):
            assert TensorDict.from_list([td, td], device="meta").device is None
        # silent when the result has the batch size and device asked for
        data = [{"a": torch.zeros(3)}, {"a": torch.zeros(3)}]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = TensorDict.from_list([td3, td3], batch_size=[2, 3])
            assert out.batch_size == (2, 3)
            assert TensorDict.from_list([td, td], batch_size=2).batch_size == (2,)
            out = TensorDict.from_list([td3.to("cpu"), td3.to("cpu")], device="cpu")
            assert out.device == torch.device("cpu")
            out = TensorDict.from_list(data, batch_size=[2, 3], device="meta")
            assert out.batch_size == (2, 3) and out.device == torch.device("meta")
            assert TensorDict.from_list([td, td], batch_dims=2).batch_size == (2,)

    def test_from_batch_dims_without_auto_batch_size_warns(self):
        # https://github.com/pytorch/tensordict/issues/2979
        @dataclass
        class Data:
            a: torch.Tensor

        NT = namedtuple("NT", ["a"])
        x = torch.zeros(3, 4)
        calls = [
            lambda **kw: TensorDict.from_any({"a": x}, **kw),
            lambda **kw: TensorDict.from_any({"a": {"b": x}}, **kw),
            lambda **kw: TensorDict.from_any(Data(x), **kw),
            lambda **kw: TensorDict.from_any(NT(x), **kw),
            lambda **kw: TensorDict.from_tuple((x,), **kw),
            lambda **kw: TensorDict.from_namedtuple(NT(x), **kw),
            lambda **kw: TensorDict.from_dataclass(Data(x), **kw),
            lambda **kw: TensorDict.from_dataclass(Data(x), as_tensorclass=True, **kw),
            lambda **kw: TensorDict.from_pytree({"a": x}, **kw),
            lambda **kw: TensorDict.from_struct_array(
                np.zeros((3, 4), dtype=[("a", "f4")]), **kw
            ),
        ]
        for call in calls:
            expected = call(auto_batch_size=True, batch_dims=1)
            with pytest.warns(FutureWarning, match="Starting with TensorDict 0.17"):
                td = call(batch_dims=1)
            # the result is the one without batch_dims, until 0.17
            assert td.batch_size == call().batch_size != expected.batch_size
        with pytest.warns(FutureWarning, match="from_tuple ignores batch_dims=1") as w:
            td = TensorDict.from_tuple((x,), batch_dims=1, batch_size=[3])
        assert td.batch_size == (3,)
        # auto_batch_size=True with batch_size raises: the message does not advise it
        assert not any("Pass auto_batch_size=True" in str(m.message) for m in w)
        # silent where turning auto_batch_size on gives the same result
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert TensorDict.from_tuple((1, 2), batch_dims=1).batch_size == ()
            assert TensorDict.from_any(x, batch_dims=1) is x
            assert TensorDict.from_any(["a", "b"], batch_dims=1).batch_size == (2,)
            td = TensorDict.from_struct_array(
                np.zeros(3, dtype=[("a", "f4")]), batch_dims=1
            )
            assert td.batch_size == (3,)
            td = TensorDict.from_pytree({"a": x}, batch_size=[3], batch_dims=1)
            assert td.batch_size == (3,)
            td = TensorDict.from_dict({"a": x}, auto_batch_size=False, batch_dims=1)
            assert td.batch_size == ()

    def test_from_dict_instance(self):
        @tensorclass(autocast=True)
        class MyClass:
            x: torch.Tensor = None  # type: ignore
            y: int = None  # type: ignore
            z: "MyClass" = None  # type: ignore

        td = TensorDict(
            {"a": torch.randn(()), "b": MyClass(x=torch.zeros(()), y=1, z=MyClass(y=2))}
        )
        td_dict = td.to_dict()
        assert isinstance(td_dict["b"], dict)
        assert isinstance(td_dict["b"]["y"], int)
        assert isinstance(td_dict["b"]["z"], dict)
        assert isinstance(td_dict["b"]["z"]["y"], int)
        td_recon = td.from_dict_instance(td_dict, auto_batch_size=True)
        assert isinstance(td_recon["a"], torch.Tensor)
        assert isinstance(td_recon["b"], MyClass)
        assert isinstance(td_recon["b"].x, torch.Tensor)
        assert isinstance(td_recon["b"].y, int)
        assert isinstance(td_recon["b"].z, MyClass)
        assert isinstance(td_recon["b"].z.y, int)

    @pytest.mark.parametrize("memmap", [True, False])
    @pytest.mark.parametrize("params", [False, True])
    def test_from_module(self, memmap, params):
        net = nn.Transformer(
            d_model=16,
            nhead=2,
            num_encoder_layers=3,
            dim_feedforward=12,
            batch_first=True,
        )
        td = TensorDict.from_module(net, as_module=params, filter_empty=False)
        # check that we have empty tensordicts, reflecting modules without params
        for subtd in td.values(True):
            if isinstance(subtd, TensorDictBase) and subtd.is_empty():
                break
        else:
            raise RuntimeError
        if memmap:
            td = td.detach().memmap_()
        net.load_state_dict(td.flatten_keys("."))

        if not memmap and params:
            assert set(td.parameters()) == set(net.parameters())

    @pytest.mark.parametrize("cls", [LazyStackedTensorDict, PersistentTensorDict])
    def test_from_module_other_classes(self, cls):
        net = nn.Linear(2, 3)
        td = cls.from_module(net)
        assert type(td) is TensorDict
        assert (td == TensorDict.from_module(net)).all()

    def test_from_module_state_dict(self):
        net = nn.Transformer(
            d_model=16,
            nhead=2,
            num_encoder_layers=3,
            dim_feedforward=12,
            batch_first=True,
        )

        def adder(module, *args, **kwargs):
            for p in module.parameters(recurse=False):
                p.data += 1

        def remover(module, *args, **kwargs):
            for p in module.parameters(recurse=False):
                p.data = p.data - 1

        for module in net.modules():
            module.register_state_dict_pre_hook(adder)
            module._register_state_dict_hook(remover)
        params_reg = TensorDict.from_module(net)
        params_reg = params_reg.select(*params_reg.keys(True, True))

        params_sd = TensorDict.from_module(net, use_state_dict=True)
        params_sd = params_sd.select(*params_sd.keys(True, True))
        assert_allclose_td(params_sd, params_reg.apply(lambda x: x + 1))

        sd = net.state_dict()
        assert_allclose_td(params_sd.flatten_keys("."), TensorDict(sd, []))

    @pytest.mark.skipif(PYTORCH_TEST_FBCODE, reason="vmap now working in fbcode")
    @pytest.mark.parametrize("as_module", [False, True])
    @pytest.mark.parametrize("lazy_stack", [False, True])
    @pytest.mark.parametrize("preserve_module_state", [False, True])
    def test_from_modules(self, as_module, lazy_stack, preserve_module_state):
        empty_module = nn.Linear(3, 4, device="meta")
        modules = [nn.Linear(3, 4) for _ in range(3)]
        if as_module and lazy_stack:
            with pytest.raises(RuntimeError, match="within a TensorDictParams"):
                params = TensorDict.from_modules(
                    *modules, as_module=as_module, lazy_stack=lazy_stack
                )
            return

        params = TensorDict.from_modules(
            *modules, as_module=as_module, lazy_stack=lazy_stack
        )

        def exec_module(params, x):
            with params.to_module(
                empty_module, preserve_module_state=preserve_module_state
            ):
                return empty_module(x)

        x = torch.zeros(3)
        y = torch.vmap(exec_module, (0, None))(params, x)
        y.sum().backward()
        if lazy_stack:
            leaves = []

            def get_leaf(leaf):
                leaves.append(leaf)

            params.apply(get_leaf, filter_empty=True)
            assert all(param.grad is not None for param in leaves)
            with (
                pytest.warns(
                    UserWarning,
                    match="The .grad attribute of a Tensor that is not a leaf Tensor is being accessed.",
                )
                if lazy_stack
                else contextlib.nullcontext()
            ):
                assert all(param.grad is None for param in params.values(True, True))
        else:
            for p in modules[0].parameters():
                assert p.grad is None
            assert all(param.grad is not None for param in params.values(True, True))

    @pytest.mark.skipif(PYTORCH_TEST_FBCODE, reason="vmap now working in fbcode")
    @pytest.mark.parametrize("as_module", [False, True])
    def test_from_modules_expand(self, as_module):
        empty_module = nn.Sequential(
            nn.Linear(3, 3, device="meta"), nn.Linear(3, 4, device="meta")
        )
        module0 = nn.Linear(3, 3)
        modules = [nn.Sequential(module0, nn.Linear(3, 4)) for _ in range(3)]
        params = TensorDict.from_modules(
            *modules, as_module=as_module, expand_identical=True
        )
        assert not isinstance(params["0", "weight"], nn.Parameter)
        assert params["0", "weight"].data.data_ptr() == module0.weight.data.data_ptr()
        assert isinstance(params["1", "weight"], nn.Parameter)
        assert (
            params["1", "weight"].data.data_ptr()
            != modules[0][1].weight.data.data_ptr()
        )

        def exec_module(params, x):
            with params.to_module(empty_module, preserve_module_state=False):
                return empty_module(x)

        x = torch.zeros(3)
        y = torch.vmap(exec_module, (0, None))(params, x)
        y.sum().backward()
        for k, p in modules[0].named_parameters():
            assert p.grad is None if k.startswith("1") else p.grad is not None, k
        assert all(
            param.grad is not None
            for param in params.values(True, True)
            if isinstance(param, nn.Parameter)
        )

    @pytest.mark.skipif(PYTORCH_TEST_FBCODE, reason="vmap now working in fbcode")
    @pytest.mark.parametrize("as_module", [False, True])
    @pytest.mark.parametrize("lazy_stack", [False, True])
    @pytest.mark.parametrize("device", get_available_devices())
    def test_from_modules_lazy(self, as_module, lazy_stack, device):
        empty_module = nn.LazyLinear(4, device="meta")
        modules = [nn.LazyLinear(4, device=device) for _ in range(3)]
        if lazy_stack:
            with pytest.raises(
                RuntimeError,
                match="lasy_stack=True is not compatible with lazy modules.",
            ):
                params = TensorDict.from_modules(
                    *modules, as_module=as_module, lazy_stack=lazy_stack
                )
            return

        params = TensorDict.from_modules(
            *modules, as_module=as_module, lazy_stack=lazy_stack
        )
        optim = torch.optim.Adam(list(params.values(True, True)))

        def exec_module(params, x):
            with params.to_module(empty_module, preserve_module_state=False):
                return empty_module(x)

        x = torch.zeros(3, device=device)
        assert isinstance(params["weight"], UninitializedTensorMixin)
        y = torch.vmap(exec_module, (0, None), randomness="same")(params, x)
        assert params["weight"].shape == torch.Size((3, 4, 3))

        y.sum().backward()
        optim.step()

        if lazy_stack:
            leaves = []

            def get_leaf(leaf):
                leaves.append(leaf)

            params.apply(get_leaf)
            assert all(param.grad is not None for param in leaves)
            assert all(param.grad is None for param in params.values(True, True))
        else:
            for p in modules[0].parameters():
                assert p.grad is None
            assert all(param.grad is not None for param in params.values(True, True))

    def test_from_pytree_non_str_keys(self, tmpdir):
        # Dict keys that are not NestedKeys come back unchanged, not as tensors
        def key_types(pytree):
            return {repr(key): type(key) for key in pytree}

        keys = [0, 1.5, True, None, (0, 1), ("a", 0), "a"]
        pytree = {key: torch.full((3,), float(i)) for i, key in enumerate(keys)}
        td = TensorDict.from_pytree(pytree)
        pytree_recon = td.to_pytree()
        assert key_types(pytree_recon) == key_types(pytree)
        for key, value in pytree.items():
            assert (pytree_recon[key] == value).all()
        # also when the keys have batch dims, and after memmap and load_memmap
        td.memmap(tmpdir)
        for td_other in (
            torch.stack([td, td.clone()]),
            td.unsqueeze(0),
            TensorDict.load_memmap(tmpdir, allow_pickle=False),
        ):
            assert key_types(td_other.to_pytree()) == key_types(pytree)
        # The keys take no part in the batch size
        assert TensorDict.from_pytree(pytree, batch_size=[3]).batch_size == (3,)
        assert TensorDict.from_pytree(pytree, auto_batch_size=True).batch_size == (3,)

    def test_from_pytree_non_str_keys_nested_values(self):
        # Lists, tuples, dicts and namedtuples under non-str keys are rebuilt
        NT = namedtuple("NT", ["a"])
        t = torch.zeros(3)
        value = [t, (t, {"x": t}), {0: t}, NT(a=t)]
        for key in ("s", 1, (1, 2)):
            pytree = {key: value}
            pytree_recon = TensorDict.from_pytree(pytree).to_pytree()
            assert torch.utils._pytree.tree_structure(
                pytree_recon
            ) == torch.utils._pytree.tree_structure(pytree)

    @pytest.mark.parametrize(
        "method,args,fields",
        [
            ("max", (), {"values", "indices"}),
            ("sort", (), {"values", "indices"}),
            ("topk", (2,), {"values", "indices"}),
            ("aminmax", (), {"min", "max"}),
        ],
        ids=["max", "sort", "topk", "aminmax"],
    )
    def test_from_namedtuple_return_types(self, method, args, fields):
        # torch.return_types are structseqs: named fields, but no _fields
        t = torch.randn(3, 4)
        result = getattr(t, method)(*args, dim=1)
        td = TensorDict.from_namedtuple(result, batch_size=[3])
        assert set(td.keys()) == fields
        for name in fields:
            assert (td[name] == getattr(result, name)).all()

    def test_to_namedtuple_dest_cls(self):
        # https://github.com/pytorch/tensordict/issues/2372
        Outer = namedtuple("Outer", ["a", "nested"])
        td = TensorDict(a=torch.zeros(2), nested=TensorDict(p=torch.ones(2)))
        nt = td.to_namedtuple(dest_cls=Outer)
        assert type(nt) is Outer
        assert type(nt.nested).__name__ == "GenericDict"
        assert nt.nested._fields == ("p",)
        assert (nt.nested.p == 1).all()
        # a nested level that dest_cls takes keeps dest_cls
        Same = namedtuple("Same", ["a", "b"], defaults=[None])
        td = TensorDict(a=torch.zeros(2), b=TensorDict(a=torch.ones(2)))
        nt = td.to_namedtuple(dest_cls=Same)
        assert type(nt) is Same
        assert type(nt.b) is Same
        assert nt.b.b is None

    def test_from_pytree(self):
        class WeirdLookingClass:
            pass

        weird_key = WeirdLookingClass()

        pytree = (
            [torch.randint(10, (3,)), torch.zeros(2)],
            {
                "tensor": torch.randn(
                    2,
                ),
                "td": TensorDict({"one": 1}),
                weird_key: torch.randint(10, (2,)),
                "list": [1, 2, 3],
            },
            {"named_tuple": TensorDict({"two": torch.ones(1) * 2}).to_namedtuple()},
        )
        td = TensorDict.from_pytree(pytree)
        pytree_recon = td.to_pytree()

        def check(v1, v2):
            assert (v1 == v2).all()

        torch.utils._pytree.tree_map(check, pytree, pytree_recon)
        assert weird_key in pytree_recon[1]

    def test_from_pytree_namedtuple_batch_dims(self):
        # batch_dims without batch_size used to raise for namedtuples
        NT = namedtuple("NT", ["a", "b"])
        nt = NT(a=torch.zeros(3, 2), b=torch.ones(3))
        td = TensorDict.from_pytree(nt, auto_batch_size=True, batch_dims=1)
        assert td.batch_size == (3,)
        pytree_recon = td.to_pytree()
        assert type(pytree_recon) is NT
        assert (pytree_recon.a == nt.a).all()
        assert (pytree_recon.b == nt.b).all()
        # without auto_batch_size, batch_dims is ignored until TensorDict 0.17
        with pytest.warns(FutureWarning, match="from_pytree ignores batch_dims"):
            assert TensorDict.from_pytree(nt, batch_dims=1).batch_size == ()
        # an int batch_size with batch_dims gives the same batch size as for lists
        td = TensorDict.from_pytree(nt, batch_size=3, batch_dims=1)
        assert td.batch_size == (3,)
        assert (
            td.batch_size
            == TensorDict.from_pytree(list(nt), batch_size=3, batch_dims=1).batch_size
        )
        # batch_size applies without batch_dims too, as for lists and dicts
        for batch_size in ([3], 3):
            td = TensorDict.from_pytree(nt, batch_size=batch_size)
            assert td.batch_size == (3,)
            assert type(td.to_pytree()) is NT
        # and a batch size that does not fit the leaves raises, as for lists
        with pytest.raises(RuntimeError):
            TensorDict.from_pytree(list(nt), batch_size=[4])
        with pytest.raises(RuntimeError):
            TensorDict.from_pytree(nt, batch_size=[4])

    def test_from_pytree_namedtuple_nested(self):
        # dict and namedtuple fields come back with their own type
        Outer = namedtuple("Outer", ["a", "nested"])
        Same = namedtuple("Same", ["a", "nested"])
        Inner = namedtuple("Inner", ["p", "name"])
        a = torch.zeros(3)

        def check(v1, v2):
            assert (v1 == v2).all() if torch.is_tensor(v1) else v1 == v2

        for nested in (
            {"x": torch.ones(3), "y": {"z": torch.ones(3)}},
            Inner(p=torch.ones(3), name="n"),
            Same(a=torch.ones(3), nested="n"),
            Outer(a=torch.ones(3), nested=None),
        ):
            pytree = Outer(a=a, nested=nested)
            for kwargs in ({}, {"batch_size": [3]}):
                recon = TensorDict.from_pytree(pytree, **kwargs).to_pytree()
                assert type(recon) is Outer
                assert type(recon.nested) is type(nested)
                torch.utils._pytree.tree_map(check, pytree, recon)
        # a dict field that from_pytree does not take (here, it holds a str)
        # goes through from_any, as before, and comes back as on main: as the
        # outer class if it takes the keys, and as a GenericDict otherwise
        recon = TensorDict.from_pytree(
            Outer(a=a, nested={"a": torch.ones(3), "nested": "n"})
        ).to_pytree()
        assert type(recon) is Outer
        assert type(recon.nested) is Outer
        assert recon.nested.nested == "n"
        for kwargs in ({}, {"batch_size": [3]}):
            recon = TensorDict.from_pytree(
                Outer(a=a, nested={"s": "x", "t": torch.ones(3)}), **kwargs
            ).to_pytree()
            assert type(recon.nested).__name__ == "GenericDict"
            assert recon.nested.s == "x"
            assert (recon.nested.t == 1).all()
        # so does a dict field that holds a list: the list stays a tensor, as
        # on main, rather than a nested TensorDict as from_pytree would make it
        pytree = Outer(a=a, nested={"l": [1, 2, 3]})
        td = TensorDict.from_pytree(pytree)
        assert isinstance(td["nested", "l"], torch.Tensor)
        assert (td["nested", "l"] == torch.tensor([1, 2, 3])).all()
        assert TensorDict.from_pytree(pytree, auto_batch_size=True).batch_size == (3,)
        assert TensorDict.from_pytree(pytree, batch_size=[3]).batch_size == (3,)
        recon = td.to_pytree().nested
        assert type(recon).__name__ == "GenericDict"
        assert (recon.l == torch.tensor([1, 2, 3])).all()
        # so does a field that holds an empty dict or namedtuple: as on main,
        # it does not stop auto_batch_size from finding the batch dims
        Empty = namedtuple("Empty", [])
        for nested in ({}, Empty(), {"x": torch.ones(3), "y": {}}, Inner(a, {})):
            pytree = Outer(a=a, nested=nested)
            td = TensorDict.from_pytree(pytree, auto_batch_size=True)
            assert td.batch_size == (3,)
            assert type(td.to_pytree().nested).__name__ == "GenericDict"

    def test_from_pytree_namedtuple_tuple(self):
        # https://github.com/pytorch/tensordict/issues/2160
        # a tuple field comes back as a tuple
        Outer = namedtuple("Outer", ["a", "nested"])
        Inner = namedtuple("Inner", ["p", "name"])
        a = torch.zeros(3)

        def check(v1, v2):
            assert (v1 == v2).all() if torch.is_tensor(v1) else v1 == v2

        for nested in (
            (torch.ones(3), torch.ones(3)),
            (torch.ones(3), 1, 2.0),
            (torch.ones(3), {"x": torch.ones(3)}, Inner(p=torch.ones(3), name="n")),
        ):
            pytree = Outer(a=a, nested=nested)
            for kwargs in ({}, {"auto_batch_size": True}):
                td = TensorDict.from_pytree(pytree, **kwargs)
                assert td["nested", "_pytree_type"] is tuple
                recon = td.to_pytree()
                assert type(recon) is Outer
                assert type(recon.nested) is tuple
                torch.utils._pytree.tree_map(check, pytree, recon)
        pytree = Outer(a=a, nested=(torch.ones(3), {"x": torch.ones(3)}))
        recon = TensorDict.from_pytree(pytree, batch_size=[3]).to_pytree()
        torch.utils._pytree.tree_map(check, pytree, recon)
        # a tuple that holds a str or a list, and an empty tuple, go through
        # from_any, as on main
        for nested in (("a", "b"), ([1, 2],), ()):
            td = TensorDict.from_pytree(Outer(a=a, nested=nested))
            assert "_pytree_type" not in td["nested"].keys()
        assert isinstance(
            TensorDict.from_pytree(Outer(a=a, nested=([1, 2],)))["nested", "0"],
            torch.Tensor,
        )

    def test_from_pytree_subclasses(self):
        # https://github.com/pytorch/tensordict/issues/2371
        pytree = OrderedDict(
            b=torch.zeros(3, 2).max(1),
            a=defaultdict(list, c=torch.ones(3)),
        )
        pytree_recon = TensorDict.from_pytree(pytree).to_pytree()
        assert type(pytree_recon) is OrderedDict
        assert list(pytree_recon) == ["b", "a"]
        assert type(pytree_recon["b"]) is torch.return_types.max
        assert type(pytree_recon["a"]) is defaultdict
        assert pytree_recon["a"].default_factory is None

        def check(v1, v2):
            assert (v1 == v2).all()

        torch.utils._pytree.tree_map(check, pytree, pytree_recon)

    def test_from_pytree_memmap_without_pickle(self, tmpdir):
        # https://github.com/pytorch/tensordict/issues/2550
        # dict, OrderedDict, list and tuple are pickled for older versions,
        # and saved by name for load_memmap
        pytree = {
            "model": nn.Linear(2, 3).state_dict(),
            "seq": [torch.zeros(2), (torch.ones(1), {"x": torch.ones(2)})],
        }
        td = TensorDict.from_pytree(pytree)
        assert td["model", "_pytree_type"] is OrderedDict
        td.memmap(tmpdir)
        prefix = Path(tmpdir) / "model" / "_pytree_type"
        # meta.json and other.pickle are those that older versions write
        assert set(json.loads((prefix / "meta.json").read_text())) == {
            "_type",
            "_metadata",
            "_is_non_tensor",
        }
        assert pickle.loads((prefix / "other.pickle").read_bytes()) == {
            "data": OrderedDict
        }
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            loaded = TensorDict.load_memmap(tmpdir, allow_pickle=False)
        assert loaded["_pytree_type"] is dict
        assert loaded["model", "_pytree_type"] is OrderedDict
        assert loaded["seq", "_pytree_type"] is list
        assert loaded["seq", "1", "_pytree_type"] is tuple
        pytree_recon = loaded.to_pytree()
        assert torch.utils._pytree.tree_structure(
            pytree_recon
        ) == torch.utils._pytree.tree_structure(pytree)
        torch.utils._pytree.tree_map(
            lambda v1, v2: torch.testing.assert_close(v1, v2), pytree, pytree_recon
        )
        # an unknown name raises
        types_file = prefix / "json_types.json"
        saved = json.loads(types_file.read_text())
        types_file.write_text(json.dumps({**saved, "types": {"data": "set"}}))
        with pytest.raises(ValueError, match="Unknown type name 'set'.*json_types"):
            TensorDict.load_memmap(tmpdir, allow_pickle=False)
        # without the names (as older versions write), or with names of
        # another other.pickle, the pickle is loaded
        types_file.write_text(json.dumps({**saved, "pickle_sha256": "0"}))
        with pytest.raises(RuntimeError, match="Refusing to load pickled"):
            TensorDict.load_memmap(tmpdir, allow_pickle=False)
        types_file.unlink()
        with pytest.raises(RuntimeError, match="Refusing to load pickled"):
            TensorDict.load_memmap(tmpdir, allow_pickle=False)
        assert (
            TensorDict.load_memmap(tmpdir, allow_pickle=True)["model"]["_pytree_type"]
            is OrderedDict
        )
        # other classes are still pickled only
        pytree = defaultdict(list, a=torch.zeros(2))
        TensorDict.from_pytree(pytree).memmap(tmpdir / "other")
        with pytest.raises(RuntimeError, match="Refusing to load pickled"):
            TensorDict.load_memmap(tmpdir / "other", allow_pickle=False)
        loaded = TensorDict.load_memmap(tmpdir / "other", allow_pickle=True)
        assert loaded["_pytree_type"] is defaultdict
        assert not (
            Path(tmpdir) / "other" / "_pytree_type" / "json_types.json"
        ).exists()

    def test_from_struct_array(self):
        x = np.array(
            [("Rex", 9, 81.0), ("Fido", 3, 27.0)],
            dtype=[("name", "U10"), ("age", "i4"), ("weight", "f4")],
        )
        td = TensorDict.from_struct_array(x)
        x_recon = td.to_struct_array()
        assert (x_recon == x).all()
        assert x_recon.shape == x.shape
        # Try modifying x age field and check effect on td
        x["age"] += 1
        assert (td["age"] == np.array([10, 4])).all()

        # no shape
        x = np.array(
            ("Rex", 9, 81.0), dtype=[("name", "U10"), ("age", "i4"), ("weight", "f4")]
        )
        td = TensorDict.from_struct_array(x)
        assert td.shape == ()
        x_recon = td.to_struct_array()
        assert (x_recon == x).all()
        assert x_recon.shape == x.shape
        x["age"] += 1
        assert td["age"] == np.array(10)

        # nested
        dtype = [
            ("Name", "U10"),
            ("Age", "i4"),
            ("Grades", [("Math", "f4"), ("Science", "f4")]),
        ]
        # Create data for the array
        data = [
            ("Alice", 25, (88.5, 92.0)),
            ("Bob", 30, (85.0, 88.0)),
            ("Cathy", 22, (95.0, 97.0)),
        ]
        # Create the structured array
        students = np.array(data, dtype=dtype)
        td = TensorDict.from_struct_array(students)
        assert (td["Grades", "Math"] == torch.Tensor([88.5, 85.0, 95.0])).all()
        assert (td.to_struct_array() == students).all()

    def test_from_struct_array_packed(self):
        # 12 bytes per record: torch cannot view the "i8" field, which is
        # copied, while the "f4" field still shares the array's memory
        x = np.array([(1, 4.0), (2, 5.0), (3, 6.0)], dtype=[("a", "i8"), ("b", "f4")])
        td = TensorDict.from_struct_array(x)
        assert td.batch_size == (3,)
        assert td["a"].dtype == torch.int64
        assert (td["a"] == torch.tensor([1, 2, 3])).all()
        assert (td["b"] == torch.tensor([4.0, 5.0, 6.0])).all()
        x["b"] += 1
        assert (td["b"] == torch.tensor([5.0, 6.0, 7.0])).all()
        # to_struct_array writes packed records of int64 and float32 leaves
        td = TensorDict(
            a=torch.tensor([1, 2, 3]), b=torch.tensor([4.0, 5.0, 6.0]), batch_size=[3]
        )
        assert (TensorDict.from_struct_array(td.to_struct_array()) == td).all()

    def test_from_struct_array_big_endian(self):
        # torch cannot view big-endian fields, which are copied
        x = np.array([(1.5, 2), (3.5, 4)], dtype=[("x", ">f8"), ("y", ">i4")])
        td = TensorDict.from_struct_array(x)
        assert td.batch_size == (2,)
        assert td["x"].dtype == torch.float64
        assert td["y"].dtype == torch.int32
        assert (td["x"] == torch.tensor([1.5, 3.5], dtype=torch.float64)).all()
        assert (td["y"] == torch.tensor([2, 4], dtype=torch.int32)).all()

    @pytest.mark.parametrize(
        "array",
        [
            np.arange(6)[::-1],
            np.arange(12.0).reshape(6, 2)[::-1, ::-1],
            np.zeros(6, dtype=[("a", "f4"), ("b", "i8")])["b"],
            # NumPy calls these slices contiguous, but torch cannot view them
            np.zeros(3, dtype=[("a", "i8"), ("b", "i4")])["a"][:1],
            np.zeros(3, dtype=[("a", "i8"), ("b", "i4")])["a"][:0],
            np.arange(6, dtype=">i4"),
            np.arange(12.0, dtype=">f8").reshape(6, 2),
            np.array(3, dtype=">i8"),
        ],
        ids=[
            "negative_stride",
            "negative_strides_2d",
            "packed_field",
            "packed_field_size_1",
            "packed_field_size_0",
            "big_endian",
            "big_endian_2d",
            "big_endian_0d",
        ],
    )
    def test_numpy_array_unviewable(self, array):
        # torch cannot share the memory of these arrays, so they are copied
        expected = torch.from_numpy(array.astype(array.dtype.newbyteorder("=")))
        td = TensorDict(a=array, batch_size=array.shape[:1])
        assert td["a"].dtype == expected.dtype
        assert (td["a"] == expected).all()
        td.set("b", array)
        assert (td["b"] == expected).all()
        td["c"] = array
        assert (td["c"] == expected).all()

    @pytest.mark.parametrize(
        "array",
        [
            np.arange(6),
            np.arange(12.0).reshape(6, 2).T,
            np.arange(12, dtype="<i4")[::2],
            np.zeros(6, dtype=[("a", "f4"), ("b", "i4")])["b"],
            np.zeros(6, dtype=bool),
        ],
        ids=["1d", "transposed", "step", "struct_field", "bool"],
    )
    def test_numpy_array_shares_memory(self, array):
        # torch can view these arrays, so the tensordict shares their memory
        td = TensorDict(a=array, batch_size=array.shape[:1])
        td.set("b", array)
        td["c"] = array
        for key in ("a", "b", "c"):
            assert np.shares_memory(td[key].numpy(), array)

    @pytest.mark.parametrize(
        "idx",
        [
            (slice(None),),
            slice(None),
            (3, 4),
            (3, slice(None), slice(2, 2, 2)),
            (torch.tensor([1, 2, 3]),),
            ([1, 2, 3]),
            (
                torch.tensor([1, 2, 3]),
                torch.tensor([2, 3, 4]),
                torch.tensor([0, 10, 2]),
                torch.tensor([2, 4, 1]),
            ),
            torch.zeros(10, 7, 11, 5, dtype=torch.bool).bernoulli_(),
            torch.zeros(10, 7, 11, dtype=torch.bool).bernoulli_(),
            (0, torch.zeros(7, dtype=torch.bool).bernoulli_()),
            (),
            (-1, 0),
            (9, 6, 10, 4),
            (-10, -7, -11, -5),
            (True, 3),
            (3, True),
            (np.int64(3), 4),
            (3, None, 4),
            (3, slice(1, 3)),
            (3, slice(None), 4),
        ],
    )
    def test_getitem_batch_size(self, idx):
        shape = [10, 7, 11, 5]
        shape = torch.Size(shape)
        mocking_tensor = torch.zeros(*shape)
        expected_shape = mocking_tensor[idx].shape
        resulting_shape = _getitem_batch_size(shape, idx)
        assert expected_shape == resulting_shape, (idx, expected_shape, resulting_shape)
        assert type(resulting_shape) is torch.Size

    @pytest.mark.parametrize("shape", [[10], [10, 7], [0], [0, 3]], ids=str)
    @pytest.mark.parametrize(
        "idx",
        [
            slice(None),
            slice(2, 8),
            slice(-3, None),
            slice(None, -20),
            slice(None, None, 3),
            slice(8, 2),
            slice(20, None),
            slice(None, None, -1),
            slice(None, None, 0),
        ],
        ids=str,
    )
    def test_getitem_batch_size_one_slice(self, shape, idx):
        # The index (slice,) of td[a:b] takes a shortcut: the first dim has
        # the length of range(size)[slice], as in the general path, which
        # raises the same ValueError for a step of 0
        shape = torch.Size(shape)

        def outcome(fun):
            try:
                return fun()
            except Exception as err:
                return type(err), str(err)

        expected = outcome(lambda: torch.Size([len(range(shape[0])[idx]), *shape[1:]]))
        result = outcome(lambda: _getitem_batch_size(shape, (idx,)))
        assert result == expected
        assert outcome(lambda: _getitem_batch_size(shape, (idx, Ellipsis))) == expected
        if idx.step is None or idx.step > 0:
            assert result == torch.zeros(shape)[idx].shape
            assert type(result) is torch.Size

    @pytest.mark.parametrize(
        "owner,name",
        [
            (TensorDictBase, "_apply_nest"),
            (TensorDictBase, "_index_tensordict"),
            (TensorDictBase, "__torch_function__"),
            (TensorDictBase, "_convert_to_tensordict"),
            (TensorDictBase, "_compare"),
            (TensorDictBase, "all"),
            (TensorDictBase, "any"),
            (TensorDictBase, "_cast_reduction"),
            (tensordict._td, "_clone_value"),
        ],
        ids=lambda x: getattr(x, "__name__", x),
    )
    def test_hot_path_has_no_function_level_import(self, owner, name):
        # These run on every call, or for every node of a tree: they read the
        # tensordict classes and tables from module globals, since a
        # function-level import costs about 100 ns each time it runs
        imported = [
            instruction.argval
            for instruction in dis.get_instructions(getattr(owner, name))
            if instruction.opname == "IMPORT_NAME"
        ]
        assert not [module for module in imported if module.startswith("tensordict")]

    def test_torch_function_table(self):
        # TensorDictBase.__torch_function__ reads the table that _torch_func
        # fills
        assert tensordict_base._TD_HANDLED_FUNCTIONS is TD_HANDLED_FUNCTIONS
        assert torch.stack in TD_HANDLED_FUNCTIONS

    @pytest.mark.parametrize("idx", [(10, 0), (0, -8), (0, 7), (0, 0, 0, 0, 0)])
    def test_getitem_batch_size_int_tuple_error(self, idx):
        # an int out of range, or too many ints, raise the IndexError of torch
        shape = torch.Size([10, 7, 11, 5])
        with pytest.raises(IndexError) as expected:
            torch.zeros(shape)[idx]
        with pytest.raises(IndexError, match=re.escape(str(expected.value))):
            _getitem_batch_size(shape, idx)

    def test_getitem_bool_list(self):
        # A list of bools is a boolean mask, as in torch
        td = TensorDict(
            {"a": torch.arange(12).view(3, 4), "n": {"b": torch.arange(3)}}, [3]
        )
        sub = td[[True, False, True]]
        assert sub.batch_size == torch.Size([2])
        assert sub["n"].batch_size == torch.Size([2])
        assert (sub["a"] == torch.tensor([[0, 1, 2, 3], [8, 9, 10, 11]])).all()
        assert (sub["n", "b"] == torch.tensor([0, 2])).all()

        td = TensorDict({"a": torch.arange(12).view(3, 4)}, [3, 4])
        sub = td[:, [True, False, True, False]]
        assert sub.batch_size == torch.Size([3, 2])
        assert (sub["a"] == torch.tensor([[0, 2], [4, 6], [8, 10]])).all()

    @pytest.mark.parametrize("index", [[True, False, True], [0, 2]])
    @pytest.mark.parametrize("batch_size", [[3], [3, 4]])
    def test_setitem_list_index_new_key(self, index, batch_size):
        # "new" is missing from td, so it is written through a sub-tensordict
        td = TensorDict({"a": torch.zeros(batch_size)}, batch_size)
        value_shape = [2, *batch_size[1:]]
        td[index] = TensorDict(
            {"a": torch.ones(value_shape), "new": torch.ones(value_shape)},
            value_shape,
        )
        expected = torch.zeros(batch_size)
        expected[[0, 2]] = 1
        assert (td["a"] == expected).all()
        assert td["new"].shape == torch.Size(batch_size)
        assert (td["new"] == expected).all()

    @pytest.mark.parametrize("index", [None, True, torch.tensor(True), (None,)])
    @pytest.mark.parametrize("container", ["sub", "lazy"])
    def test_setitem_new_dim_index(self, index, container):
        # None and True add a dim of size 1, so the value is written to every
        # element, as td.unsqueeze(0)[:] = value would
        if container == "sub":
            td = TensorDict({"a": torch.zeros(2, 3, 4)}, [2, 3, 4])
            td = td._get_sub_tensordict(1)
        else:
            td = lazy_stack([TensorDict({"a": torch.zeros(4)}, [4]) for _ in range(3)])
        td[index] = TensorDict(
            {"a": torch.ones(1, 3, 4), "new": torch.ones(1, 3, 4)}, [1, 3, 4]
        )
        assert (td["a"] == 1).all()
        assert (td["new"] == 1).all()
        td[index] = {"a": torch.full((1, 3, 4), 2.0)}
        assert (td["a"] == 2).all()
        # the value is broadcast to the batch size with the new dim
        td[index] = TensorDict({"a": torch.full((3, 4), 3.0)}, [3, 4])
        assert (td["a"] == 3).all()

    @pytest.mark.parametrize(
        "index",
        [
            [np.True_, np.False_, np.True_],
            np.array([True, False, True]),
            [[0, 1], [1, 2]],
            (slice(None), [[0, 1], [1, 2]]),
            [[True, False, True, False], [False, True, False, True], [True] * 4],
            True,
            False,
            (slice(None), False),
            (True, [0, 2]),
            (torch.ones(3, 4, dtype=torch.bool), ...),
            (..., torch.ones(4, 5, dtype=torch.bool)),
            (slice(None), [2], None, torch.tensor([2])),
        ],
    )
    def test_index_types_follow_torch(self, index):
        # a bare nested list is a single index, as for (index,) in torch
        torch_index = index if isinstance(index, tuple) else (index,)
        tensor = torch.arange(60.0).view(3, 4, 5)
        expected = tensor[torch_index]
        td = TensorDict({"a": tensor, "n": {"b": tensor}}, [3, 4, 5])
        sub = td[index]
        assert sub.batch_size == expected.shape
        assert (sub["a"] == expected).all()
        assert (sub["n", "b"] == expected).all()

        # write a tensordict with an existing and a new key, and a scalar
        written = tensor.clone()
        written[torch_index] = -1
        new = torch.zeros(3, 4, 5)
        new[torch_index] = -1
        td = TensorDict({"a": tensor.clone()}, [3, 4, 5])
        value = -torch.ones(expected.shape)
        td[index] = TensorDict({"a": value, "new": value}, expected.shape)
        assert (td["a"] == written).all()
        assert (td["new"] == new).all()
        td = TensorDict({"a": tensor.clone()}, [3, 4, 5])
        td[index] = -1.0
        assert (td["a"] == written).all()

    def test_index_uint8_mask(self):
        mask = torch.tensor([1, 0, 2], dtype=torch.uint8)
        tensor = torch.arange(60.0).view(3, 4, 5)
        td = TensorDict({"a": tensor, "n": {"b": tensor}}, [3, 4, 5])
        with warnings.catch_warnings():
            # torch reads a uint8 tensor as a mask, and warns that it is deprecated
            warnings.filterwarnings("ignore", "indexing with dtype torch.uint8")
            expected = tensor[mask]
            sub = td[mask]
            value = -torch.ones(expected.shape)
            written = tensor.clone()
            written[mask] = value
            td_written = TensorDict({"a": tensor.clone()}, [3, 4, 5])
            td_written[mask] = TensorDict({"a": value}, expected.shape)
        assert sub.batch_size == expected.shape
        assert (sub["a"] == expected).all()
        assert (sub["n", "b"] == expected).all()
        assert (td_written["a"] == written).all()

    @pytest.mark.parametrize("mask_shape", [(3,), (3, 4)])
    def test_index_mask_reads_mask_once(self, mask_shape):
        # td[mask] reads the mask once, not once per leaf: on CUDA each read
        # is a device sync. A CPU mask is read once when the tensordict is on
        # the CPU.
        class MaskOps(TorchDispatchMode):
            def __init__(self, mask):
                super().__init__()
                self.mask = mask
                self.ops = []

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                if any(arg is self.mask for arg in tree_leaves((args, kwargs))):
                    self.ops.append(func)
                return func(*args, **kwargs)

        tensor = torch.arange(60.0).view(3, 4, 5)
        td = TensorDict(
            {"a": tensor, "b": tensor[..., 0], "n": {"c": tensor}},
            [3, 4],
            names=["x", "y"],
            device="cpu",
        )
        mask = torch.zeros(mask_shape, dtype=torch.bool)
        mask[0] = True
        mask[-1] = True
        with MaskOps(mask) as mode:
            sub = td[mask]
        assert len(mode.ops) == 1, mode.ops
        expected = tensor[mask]
        assert sub.batch_size == expected.shape[: len(sub.batch_size)]
        assert (sub["a"] == expected).all()
        assert (sub["b"] == expected[..., 0]).all()
        assert (sub["n", "c"] == expected).all()
        assert sub.names == (["x", "y"] if len(mask_shape) == 1 else [None])

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("mask_device", ["cuda", "cpu"])
    def test_index_mask_cuda_syncs_once(self, mask_device):
        # a CPU mask on a tensordict without a device is kept as it is: CPU
        # indices would make CUDA leaves sync once each
        x = torch.randn(10, device="cuda")
        mask = (x > 0).to(mask_device)
        td = TensorDict({"a": x, "b": x, "n": {"c": x, "d": {"e": x}}}, [10])
        torch.cuda.synchronize()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            torch.cuda.set_sync_debug_mode("warn")
            try:
                sub = td[mask]
            finally:
                torch.cuda.set_sync_debug_mode(0)
        syncs = [w for w in caught if "called a synchronizing" in str(w.message)]
        # nonzero syncs on a CUDA mask; CUDA leaves read a CPU mask without one
        assert len(syncs) == (1 if mask_device == "cuda" else 0)
        assert (sub["n", "d", "e"] == x[mask]).all()

    @pytest.mark.parametrize(
        "index",
        [
            (0, 0, 0),
            (slice(None),) * 3,
            5,
            (slice(None), -5),
            torch.ones(5, dtype=torch.bool),
            torch.ones(3, 5, dtype=torch.bool),
            (slice(None), torch.ones(2, dtype=torch.bool)),
            (-1, torch.ones(2, dtype=torch.bool)),
            (None, 5),
            ([0, 1], [0, 1, 2]),
        ],
    )
    def test_getitem_invalid_index_without_entries(self, index):
        # torch finds an invalid index when it indexes the entries, so a
        # tensordict checks the index against its batch size when it has none,
        # and raises the error that torch raises
        with pytest.raises(IndexError) as torch_error:
            torch.zeros(3, 4)[index]
        # (0, 0, 0) runs past the batch dims and indexes a leaf that has a dim
        # past them, with a FutureWarning (#3202)
        tds = [
            TensorDict(batch_size=[3, 4]),
            TensorDict({"a": torch.zeros(3, 4)}, [3, 4]),
        ]
        if not (type(index) is tuple and index == (0, 0, 0)):
            tds.append(TensorDict({"a": torch.zeros(3, 4, 2)}, [3, 4]))
        for td in tds:
            with pytest.raises(IndexError) as error:
                td[index]
            assert str(error.value) == str(torch_error.value)
            with pytest.raises(IndexError):
                td[index] = TensorDict()

    def test_getitem_past_batch_dims_deprecated(self):
        # TensorDict 0.14 indexed the leaves with an index that runs past the
        # batch dims, 0.15 raised an IndexError without a warning first: the
        # result of 0.14 comes back with a FutureWarning, until 0.17 (#3202)
        @tensorclass
        class _Leaves:
            a: torch.Tensor
            s: str

        leaf = torch.arange(8.0).reshape(4, 2)
        ids = torch.tensor([0, 1])
        td = TensorDict(
            a=leaf,
            n=TensorDict(b=torch.arange(24.0).reshape(4, 2, 3), batch_size=[4]),
            s=NonTensorData("x", batch_size=[4]),
            batch_size=[4],
        )
        tc = _Leaves(a=leaf, s="x", batch_size=[4])
        for index, batch_size in [
            ((slice(None), [0, 1]), (4, 2)),
            ((slice(None), ids), (4, 2)),
            ((slice(None), 1), (4,)),
            ((slice(None), -1), (4,)),
            ((slice(None), torch.tensor([True, False])), (4, 1)),
            ((0, [1, 0]), (2,)),
            ((None, slice(None), 1), (1, 4)),
        ]:
            for data in (tc, td):
                with warnings.catch_warnings(record=True) as record:
                    warnings.simplefilter("always")
                    result = data[index]
                messages = [
                    w for w in record if "runs past the batch dims" in str(w.message)
                ]
                assert len(messages) == 1
                assert messages[0].category is FutureWarning
                assert messages[0].filename == __file__
                assert "td.apply(lambda x: x[:, idx])" in str(messages[0].message)
                assert type(result) is type(data)
                assert result.batch_size == batch_size
                assert (result.get("a") == leaf[index]).all()
                entries = result.to_tensordict(retain_none=True)
                assert entries.get("s").batch_size == batch_size
                assert entries["s"] == "x"
            # the tensordict comes last
            assert (result["n", "b"] == td["n", "b"][index]).all()
            assert result["n"].batch_size == batch_size
        # an int keeps the views of a shared tensordict, which stays locked
        shared = td.exclude("s").clone().share_memory_()
        with pytest.warns(FutureWarning, match="runs past the batch dims"):
            result = shared[:, 1]
        assert result._is_shared and result.is_locked
        assert result["n"]._is_shared
        # 0.14 gave nothing to keep for a tensordict without entries, a slice
        # past the batch dims, a leaf too short for the index, and a lazy stack
        lazy = LazyStackedTensorDict.lazy_stack(
            [TensorDict(a=torch.zeros(2)) for _ in range(4)]
        )
        for data, index in [
            (TensorDict(batch_size=[4]), (slice(None), 1)),
            (td, (slice(None), slice(0, 1))),
            (td, (slice(None), 1, 1)),
            (td, (slice(None), 2)),
            (lazy, (slice(None), 1)),
        ]:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                with pytest.raises(IndexError):
                    data[index]

    @pytest.mark.parametrize("as_tensor", [False, True])
    def test_getitem_past_batch_dims_joint_axis(self, as_tensor):
        # #3202: indexing the joint axis of a proprioception TensorDict, as
        # EmbodiChain does with get_proprioception()[:, active_joint_ids],
        # worked on 0.14 and raised an IndexError on 0.15.0: it returns the
        # 0.14 result, with a FutureWarning, until 0.17
        num_envs, dof = 4, 3
        qpos = torch.arange(num_envs * dof, dtype=torch.float).reshape(num_envs, dof)
        proprio = TensorDict(
            qpos=qpos, qvel=qpos + 100, qf=qpos + 200, batch_size=[num_envs]
        )
        ids = torch.tensor([0, 2]) if as_tensor else [0, 2]
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            robot = proprio[:, ids]
        messages = [w for w in record if "runs past the batch dims" in str(w.message)]
        assert len(messages) == 1
        assert messages[0].category is FutureWarning
        assert robot.batch_size == (num_envs, 2)
        for key in ("qpos", "qvel", "qf"):
            assert torch.equal(robot[key], proprio[key][:, ids])
        obs = TensorDict({"robot": robot}, batch_size=[num_envs])
        assert obs.batch_size == (num_envs,)
        assert obs["robot"].batch_size == (num_envs, 2)
        assert torch.equal(obs["robot", "qpos"], qpos[:, ids])

    @pytest.mark.parametrize("as_tensor", [False, True])
    def test_getitem_past_batch_dims_apply_spelling(self, as_tensor):
        # #3202: the spelling that the FutureWarning names works on 0.14, 0.15
        # and later, keeps the batch size, and does not warn
        num_envs, dof = 4, 3
        qpos = torch.arange(num_envs * dof, dtype=torch.float).reshape(num_envs, dof)
        proprio = TensorDict(
            qpos=qpos, qvel=qpos + 100, qf=qpos + 200, batch_size=[num_envs]
        )
        ids = torch.tensor([0, 2]) if as_tensor else [0, 2]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            robot = proprio.apply(lambda x: x[:, ids])
        assert robot.batch_size == (num_envs,)
        for key in ("qpos", "qvel", "qf"):
            assert torch.equal(robot[key], proprio[key][:, ids])

    @pytest.mark.parametrize("as_tensor", [False, True])
    @pytest.mark.parametrize("scalar", [False, True])
    def test_setitem_past_batch_dims_deprecated(self, as_tensor, scalar):
        # #3202: writing the joint axis of a proprioception TensorDict, as in
        # td[:, active_joint_ids] = value, writes into the leaves, and warns
        # that it raises from 0.17, like the read
        @tensorclass
        class _Robot:
            qpos: torch.Tensor
            qvel: torch.Tensor

        num_envs, dof = 4, 3
        qpos = torch.arange(num_envs * dof, dtype=torch.float).reshape(num_envs, dof)
        ids = torch.tensor([0, 2]) if as_tensor else [0, 2]
        value = 7.0 if scalar else torch.tensor([-1.0, -2.0])
        expected = qpos.clone()
        expected[:, ids] = value
        expected_qvel = qpos + 100
        expected_qvel[:, ids] = value

        def make():
            return {
                "td": TensorDict(qpos=qpos.clone(), qvel=qpos + 100, batch_size=[4]),
                "nested": TensorDict(
                    robot=TensorDict(
                        qpos=qpos.clone(), qvel=qpos + 100, batch_size=[4]
                    ),
                    batch_size=[4],
                ),
                "tc": _Robot(qpos=qpos.clone(), qvel=qpos + 100, batch_size=[4]),
            }

        for name, data in make().items():
            with warnings.catch_warnings(record=True) as record:
                warnings.simplefilter("always")
                data[:, ids] = value
            messages = [
                w for w in record if "runs past the batch dims" in str(w.message)
            ]
            assert len(messages) == 1, name
            assert messages[0].category is FutureWarning
            assert messages[0].filename == __file__
            assert "leaf[:, idx] = value" in str(messages[0].message)
            robot = data["robot"] if name == "nested" else data
            assert torch.equal(robot.get("qpos"), expected)
            assert torch.equal(robot.get("qvel"), expected_qvel)
        # the spelling that the warning names writes the same leaves, without
        # a warning
        for name, data in make().items():
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                for leaf in data.values(True, True):
                    leaf[:, ids] = value
            robot = data["robot"] if name == "nested" else data
            assert torch.equal(robot.get("qpos"), expected)
            assert torch.equal(robot.get("qvel"), expected_qvel)
        # the writes within the batch dims do not warn, nor do the writes that
        # raise
        data = make()["td"]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            data[0] = 1.0
            data[ids] = value if scalar else 1.0
            data[:2] = data[2:].clone()
            data[torch.tensor([True, False, True, False])] = 0
            data[..., 1] = 0
            with pytest.raises(IndexError):
                data[:, ids] = TensorDict(
                    qpos=torch.zeros(4, 2), qvel=torch.zeros(4, 2), batch_size=[4, 2]
                )
            with pytest.raises(IndexError):
                data[:, :, 0] = 1.0

    def test_setitem_past_batch_dims_no_batch_dims(self):
        # #3202: on a tensordict without batch dims, a write with an index
        # runs past them, as the reads that raise a RuntimeError do. It still
        # writes into the leaves, and warns once that it raises from 0.17.
        def make():
            return TensorDict(a=torch.zeros(3), b=TensorDict(c=torch.zeros(3, 2)))

        for index, value, expected in [
            (0, 1.0, [1.0, 0.0, 0.0]),
            (slice(None), 1.0, [1.0, 1.0, 1.0]),
            ([0, 2], 2.0, [2.0, 0.0, 2.0]),
            (torch.tensor([0, 2]), 2.0, [2.0, 0.0, 2.0]),
            (torch.tensor([True, False, True]), 2.0, [2.0, 0.0, 2.0]),
            (slice(1, 3), 3.0, [0.0, 3.0, 3.0]),
        ]:
            td = make()
            with warnings.catch_warnings(record=True) as record:
                warnings.simplefilter("always")
                td[index] = value
            messages = [
                w for w in record if "runs past the batch dims" in str(w.message)
            ]
            assert len(messages) == 1, index
            assert messages[0].category is FutureWarning
            assert messages[0].filename == __file__
            assert "TensorDict 0.17" in str(messages[0].message)
            assert "leaf[idx] = value" in str(messages[0].message)
            assert "td[...] = value" in str(messages[0].message)
            expected = torch.tensor(expected)
            assert (td["a"] == expected).all(), index
            assert (td["b", "c"] == expected[:, None]).all(), index
        # a tensordict value, as in td[:] = other
        td = make()
        with pytest.warns(FutureWarning, match="runs past the batch dims"):
            td[:] = make().apply(lambda x: x + 1)
        assert (td["a"] == 1).all() and (td["b", "c"] == 1).all()
        # the spellings that the warning names write the same leaves, without
        # a warning
        td = make()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for leaf in td.values(True, True):
                leaf[[0, 2]] = 2.0
            assert (td["a"] == torch.tensor([2.0, 0.0, 2.0])).all()
            td[...] = make().apply(lambda x: x + 1)
            assert (td["a"] == 1).all() and (td["b", "c"] == 1).all()
            # the writes within the batch dims and the key writes do not warn
            td[...] = 4.0
            td[()] = 5.0
            td[None] = 6.0
            td["a"] = torch.zeros(3)
            td["b", "c"] = torch.zeros(3, 2)
            assert (td["a"] == 0).all() and (td["b", "c"] == 0).all()
        # a write that raises does not warn: a 0-dim leaf has no dim to index
        td = TensorDict(s=torch.zeros(()), a=torch.zeros(3))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(IndexError):
                td[0] = 1.0

    def test_past_batch_dims_warning_once_per_call_site(self, monkeypatch):
        # #3232: the FutureWarning of an index past the batch dims held the
        # index, so that it formatted every mask, even when filtered out, and
        # warned once per distinct mask. Its text is fixed: it warns once per
        # call site, and never formats the index.
        formatted = []
        tensor_repr = torch.Tensor.__repr__

        def counting_repr(self, *args, **kwargs):
            formatted.append(1)
            return tensor_repr(self, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "__repr__", counting_repr)
        # 50 distinct masks: the bits of 1 to 50
        masks = [(i >> torch.arange(16)) % 2 == 1 for i in range(1, 51)]
        td = TensorDict(a=torch.zeros(8, 16), b=torch.zeros(8, 16), batch_size=[8])
        no_batch_dims = TensorDict(a=torch.zeros(16), b=torch.zeros(16))
        for action in ("default", "ignore"):
            with warnings.catch_warnings(record=True) as record:
                warnings.simplefilter(action)
                for mask in masks:
                    td[:, mask]
                for mask in masks:
                    td[:, mask] = 0.0
                for mask in masks:
                    no_batch_dims[mask] = 0.0
            messages = [str(w.message) for w in record]
            if action == "default":
                assert len(messages) == 3, messages
                assert all("runs past the batch dims" in m for m in messages)
                assert "td.apply(lambda x: x[:, idx])" in messages[0]
                assert "leaf[:, idx] = value" in messages[1]
                assert "td[...] = value" in messages[2]
            else:
                assert not messages
        assert not formatted

    def test_getitem_slice_no_batch_dims_raises(self):
        # #3202: td[:] on a tensordict without batch dims returned td on 0.14,
        # and raises since 0.15.0 (#1995), as the other indices do
        td = TensorDict(a=torch.zeros(3))
        with pytest.raises(RuntimeError, match="td.batch_dims==0 is not permitted"):
            td[:]
        with pytest.raises(RuntimeError, match="td.batch_dims==0 is not permitted"):
            td[0]
        assert td[...] is not None and td[...].batch_size == torch.Size([])

    @pytest.mark.parametrize(
        "index",
        [
            [0, 2],
            torch.tensor([0, 2]),
            (slice(None), [0, 1]),
            torch.tensor([True, False, True]),
            1,
        ],
    )
    def test_setitem_python_scalar_cast(self, index):
        # torch writes a Python scalar in the dtype of the entry, with every
        # kind of index
        td = TensorDict(
            {
                "c": torch.zeros(3, 2, dtype=torch.long),
                "n": {"b": torch.zeros(3, 2, dtype=torch.bool)},
            },
            [3, 2],
        )
        expected_c, expected_b = td["c"].clone(), td["n", "b"].clone()
        expected_c[index] = -3.5
        expected_b[index] = -3.5
        td[index] = -3.5
        assert (td["c"] == expected_c).all()
        assert (td["n", "b"] == expected_b).all()
        td.set_at_("c", 7.5, index)
        expected_c[index] = 7.5
        assert (td["c"] == expected_c).all()

    @pytest.mark.parametrize("value", [2, 1.5, True])
    @pytest.mark.parametrize("tracing", [False, True])
    def test_python_scalar_cast_cuda_leaf_no_copy(self, value, tracing, monkeypatch):
        # #3637: a number for a CUDA entry is cast on the CPU and filled on the
        # device: a copy to the device waits for the GPU. The entry is a fake
        # tensor, so that this runs without a GPU. torch.jit.trace records the
        # same graph as before (the newest torch has none: patch the test for it)
        monkeypatch.setattr(tensordict._indexing, "_is_jit_tracing", lambda: tracing)
        ops = []

        class RecordOps(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                ops.append(str(func))
                return func(*args, **(kwargs or {}))

        with FakeTensorMode():
            leaf = torch.empty(3, 2, dtype=torch.long, device="cuda")
            with RecordOps():
                cast = _cast_scalar(value, leaf)
        assert cast.device.type == "cuda"
        assert cast.dtype == torch.long
        assert cast.shape == ()
        assert ("aten.full.default" in ops) is not tracing
        # with a GPU, the copy that torch.tensor makes is not recorded
        assert tracing or not any("copy" in op for op in ops)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("write", ["setitem", "set_at_"])
    @pytest.mark.parametrize("index", [1, slice(0, 2), torch.tensor([0, 2])])
    def test_setitem_python_scalar_cuda_no_sync(self, index, write):
        # #3637: the number was copied to the device once per entry, and each
        # copy waited for the GPU
        if isinstance(index, torch.Tensor):
            index = index.cuda()
        td = TensorDict(
            a=torch.ones(3, 2),
            b=torch.ones(3, dtype=torch.long),
            n={"c": torch.ones(3, 1, dtype=torch.bool)},
            batch_size=[3],
            device="cuda",
        )
        torch.cuda.synchronize()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            torch.cuda.set_sync_debug_mode("warn")
            try:
                if write == "setitem":
                    td[index] = 0
                else:
                    for key in ("a", "b", ("n", "c")):
                        td.set_at_(key, 0, index)
            finally:
                torch.cuda.set_sync_debug_mode(0)
        assert not [w for w in caught if "called a synchronizing" in str(w.message)]
        for leaf in td.values(True, True):
            expected = torch.ones_like(leaf, device="cpu")
            expected[index.cpu() if isinstance(index, torch.Tensor) else index] = 0
            assert torch.equal(leaf.cpu(), expected)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize(
        "dtype",
        [
            torch.bool,
            torch.uint8,
            torch.int64,
            torch.uint64,
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
            torch.complex64,
            torch.float8_e4m3fn,
        ],
    )
    def test_python_scalar_cast_cuda_matches_torch(self, dtype):
        # #3637: the same bits, or the same error, as torch.tensor on the device
        def cast(fn, value):
            try:
                result = fn(value)
            except (RuntimeError, ValueError, OverflowError, TypeError) as err:
                return type(err), str(err)
            assert result.device == leaf.device
            assert result.dtype == dtype
            return bytes(result.cpu()[None].view(torch.uint8).tolist())

        leaf = torch.zeros(3, 2, dtype=dtype, device="cuda")
        values = [0, -1, 300, 2**63 - 1, 2**64 - 1, 2**70, True, 1 + 2j]
        values += [-0.0, 0.1, 1.5, 65520.0, 1e39, float("nan"), -float("inf")]
        for value in values:
            assert cast(lambda v: _cast_scalar(v, leaf), value) == cast(
                lambda v: torch.tensor(v, dtype=dtype, device="cuda"), value
            ), value

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_setitem_python_scalar_cuda_expanded_entry(self):
        # #3637: the write stays the write of a 0-dim tensor, which torch
        # refuses where the elements of the entry share memory
        td = TensorDict(a=torch.ones(3, 1, device="cuda").expand(3, 2), batch_size=[3])
        with pytest.raises(RuntimeError, match="more than one element"):
            td[1] = 0
        assert (td["a"] == 1).all()

    @pytest.mark.parametrize("write", ["setitem", "sub_setitem", "mask"])
    def test_setitem_tensorclass_value(self, write):
        # a tensorclass value is written key by key, as a tensordict value is
        @tensorclass
        class Data:
            x: torch.Tensor
            s: str

        value = Data(x=torch.ones(2, 3), s="new", batch_size=[2])
        td = TensorDict(x=torch.zeros(4, 3), s="old", batch_size=[4])
        if write == "setitem":
            td[1:3] = value
        elif write == "sub_setitem":
            td._get_sub_tensordict(slice(None))[1:3] = value
        else:
            td[torch.tensor([False, True, True, False])] = value
        assert (td["x"] == torch.tensor([0.0, 1.0, 1.0, 0.0])[:, None]).all()
        assert td.get("s").tolist() == ["old", "new", "new", "old"]

    def test_setitem_tensorclass_value_tensorclass_entries(self):
        # the fields of the value are matched to the keys, as for
        # td[idx] = value.to_tensordict(): the value is not written into
        # each tensorclass entry
        @tensorclass
        class Data:
            x: torch.Tensor

        td = TensorDict(a=Data(x=torch.zeros(4, 3), batch_size=[4]), batch_size=[4])
        td[1:3] = Data(x=torch.ones(2, 3), batch_size=[2])
        assert set(td.keys()) == {"a", "x"}
        assert (td["a"].x == 0).all()
        assert (td["x"] == torch.tensor([0.0, 1.0, 1.0, 0.0])[:, None]).all()

    @pytest.mark.parametrize(
        "index,expected",
        [
            (slice(None), [5.0, 5.0]),
            (slice(0, 1), [5.0, 0.0]),
            (slice(0, 0), [0.0, 0.0]),
        ],
    )
    def test_setitem_value_no_batch_dims(self, index, expected):
        # #3820: td[index] = <TensorDict of batch []> raised RuntimeError
        td = TensorDict(a=torch.zeros(2, 5), batch_size=[2])
        td[index] = TensorDict(a=torch.ones(5), batch_size=[])
        assert td["a"].sum(-1).tolist() == expected

        # new keys: the rows that the index leaves out get zeros, and a
        # NonTensorData stays a NonTensorData that fills every row
        td = TensorDict(a=torch.zeros(2, 5), batch_size=[2])
        td[index] = TensorDict(
            a=torch.ones(5),
            s=NonTensorData("x"),
            n=TensorDict(b=torch.ones(3), t=NonTensorData("y")),
            batch_size=[],
        )
        assert td["a"].sum(-1).tolist() == expected
        assert (td["n", "b"] == td["a"][:, :3]).all()
        assert type(td.get("s")) is NonTensorData
        assert td.get("s").tolist() == ["x", "x"]
        assert type(td.get(("n", "t"))) is NonTensorData
        assert td.get(("n", "t")).tolist() == ["y", "y"]

    def test_setitem_value_no_batch_dims_copy_step(self):
        # a value of batch [] whose leaves start with the size of the index
        # result takes that batch size and is written row by row, as before
        # #3820's fix
        td = TensorDict(a=torch.zeros(2), batch_size=[2])
        td[:] = TensorDict(a=torch.arange(2.0), batch_size=[])
        assert td["a"].tolist() == [0.0, 1.0]
        td = TensorDict(a=torch.zeros(2, 5), batch_size=[2])
        with pytest.raises(RuntimeError, match="The expanded size of the tensor"):
            td[:] = TensorDict(a=torch.arange(2.0), batch_size=[])
        td = TensorDict(a=torch.zeros(2), batch_size=[2])
        td[0:1] = TensorDict(a=torch.ones(1), s=NonTensorData("x"), batch_size=[])
        assert td["a"].tolist() == [1.0, 0.0]
        assert type(td.get("s")) is NonTensorData
        assert td.get("s").tolist() == ["x", "x"]
        # a value with batch dims still raises
        td = TensorDict(a=torch.zeros(2, 5), batch_size=[2])
        with pytest.raises(RuntimeError, match="indexed destination TensorDict"):
            td[:] = TensorDict(a=torch.ones(3, 5), batch_size=[3])

    @pytest.mark.parametrize(
        "case",
        [
            "dense",
            "new_key",
            "non_tensor",
            "nested_lazy",
            "into_lazy",
            "nested_tc",
            "subclass",
            "batch_size",
            "locked_new_key",
            "other_device_leaf",
        ],
    )
    @pytest.mark.parametrize("index", ["tensor", "slice"])
    @pytest.mark.parametrize(
        "device",
        [
            "cpu",
            "meta",
            pytest.param(
                "cuda",
                marks=pytest.mark.skipif(
                    not torch.cuda.is_available(), reason="CUDA not available"
                ),
            ),
        ],
    )
    def test_setitem_value_without_device(self, case, index, device):
        # td[idx] = value, for a value without a device, moves the entries of
        # value that are on another device as it writes them, rather than a
        # moved copy of value: the result is the one of value.to(td.device)
        @tensorclass
        class Data:
            x: torch.Tensor
            s: str

        def make_store():
            store = TensorDict(
                a=torch.zeros(6, 3),
                n=TensorDict(b=torch.zeros(6, dtype=torch.long), batch_size=[6]),
                s=NonTensorData("old", batch_size=[6]),
                lz=lazy_stack([TensorDict(c=torch.zeros(2)) for _ in range(6)]),
                tc=Data(x=torch.zeros(6, 2), s="old", batch_size=[6]),
                batch_size=[6],
                device=device,
            )
            return store.lock_() if case == "locked_new_key" else store

        value = TensorDict(
            a=torch.arange(12.0).view(4, 3),
            n=TensorDict(b=torch.arange(4), batch_size=[4]),
            batch_size=[4],
        )
        if case in ("new_key", "locked_new_key"):
            value["new"] = torch.ones(4, 2)
            value["new_n"] = TensorDict(d=torch.ones(4), batch_size=[4])
            value["new_s"] = NonTensorData("new", batch_size=[4])
        elif case == "non_tensor":
            value["s"] = NonTensorData("new", batch_size=[4])
        elif case == "nested_lazy":
            value["lz"] = lazy_stack(
                [TensorDict(c=torch.full((2,), float(i))) for i in range(4)]
            )
        elif case == "into_lazy":
            # a dense value written into the lazy stack of store
            value["lz"] = TensorDict(c=torch.ones(4, 2), batch_size=[4])
        elif case == "nested_tc":
            value["tc"] = Data(x=torch.ones(4, 2), s="new", batch_size=[4])
        elif case == "subclass":
            value["a"] = nn.Parameter(torch.ones(4, 3))
            value["n", "b"] = MemoryMappedTensor.from_tensor(torch.arange(4))
        elif case == "batch_size":
            # the batch size of value is set to the one of the index
            value.batch_size = []
        elif case == "other_device_leaf":
            if device != "cuda" and torch.cuda.is_available():
                other = "cuda"
            else:
                # a leaf on the meta device cannot be copied to another one
                other = "meta" if device != "meta" else "cpu"
            value["n", "b"] = value["n", "b"].to(other)
        idx = torch.arange(1, 5) if index == "tensor" else slice(1, 5)

        def write(store, value):
            try:
                with torch.no_grad():
                    store[idx] = value
            except Exception as err:
                return type(err), str(err)
            return None

        def describe(store):
            out = [(store.device, store.is_locked)]
            for key in store.keys(True, is_leaf=is_leaf_nontensor):
                entry = store.get(key)
                if isinstance(entry, torch.Tensor):
                    out.append(
                        (key, type(entry), entry.dtype, entry.device, entry.shape)
                    )
                    if entry.device.type != "meta":
                        out.append(entry.cpu().tolist())
                elif is_non_tensor(entry):
                    out.append((key, type(entry), entry.device, entry.tolist()))
                else:
                    out.append((key, type(entry), entry.device))
            return out

        store, expected = make_store(), make_store()
        try:
            moved = value.to(expected.device)
        except Exception as err:
            expected_err = type(err), str(err)
        else:
            expected_err = write(expected, moved)
        assert write(store, value) == expected_err
        # a leaf that cannot be moved raises before anything is written
        assert describe(store) == describe(expected)
        if expected_err is not None:
            assert case in ("locked_new_key", "other_device_leaf")
            return

        if case in ("dense", "other_device_leaf") and device == "cpu":
            # the leaves are on the device of store: no copy of value is made.
            # A leaf on another device is moved with a copy of value, which
            # syncs once for all the leaves
            with mock.patch.object(
                TensorDict, "_to", autospec=True, side_effect=TensorDict._to
            ) as to:
                store[idx] = value
            assert to.called == (case == "other_device_leaf")

    @pytest.mark.parametrize("write", ["update_at_", "sub_update_at_", "sub_set_at_"])
    def test_update_at_tensorclass_value(self, write):
        @tensorclass
        class Data:
            x: torch.Tensor
            s: str

        value = Data(x=torch.ones(2, 3), s="new", batch_size=[2])
        td = TensorDict(
            tc=Data(x=torch.zeros(4, 3), s="old", batch_size=[4]), batch_size=[4]
        )
        if write == "update_at_":
            td.update_at_({"tc": value}, slice(1, 3))
        elif write == "sub_update_at_":
            td._get_sub_tensordict(slice(None)).update_at_({"tc": value}, slice(1, 3))
        else:
            td._get_sub_tensordict(slice(None)).set_at_("tc", value, slice(1, 3))
        written = td["tc"]._tensordict
        assert (written["x"] == torch.tensor([0.0, 1.0, 1.0, 0.0])[:, None]).all()
        assert written.get("s").tolist() == ["old", "new", "new", "old"]

    def test_getitem_scalar_bool_0d(self):
        td = TensorDict({"a": torch.tensor(1.0)}, [])
        assert td[True].batch_size == torch.Size([1])
        assert td[False].batch_size == torch.Size([0])
        # None and scalar bools use no dim, as in torch
        for index in ((True, True), (None, True), (torch.tensor(True), None)):
            assert td[index].batch_size == torch.zeros(())[index].shape

    @pytest.mark.parametrize(
        "index", [np.True_, np.False_, (slice(None), np.True_), (np.False_, ...)]
    )
    def test_index_numpy_bool_scalar(self, index):
        # torch rejects a NumPy bool scalar from NumPy 2.3 on (and reads it as
        # an int before); tensordict rejects it with any NumPy
        td = TensorDict({"a": torch.zeros(3, 4)}, [3, 4], names=["x", "y"])
        with pytest.raises(IndexError, match="NumPy bool"):
            td[index]
        with pytest.raises(IndexError, match="NumPy bool"):
            td[index] = 1.0
        with pytest.raises(IndexError, match="NumPy bool"):
            td[index] = TensorDict({"a": torch.ones(4)}, [4])
        with pytest.raises(IndexError, match="NumPy bool"):
            td.get_at("a", index)
        with pytest.raises(IndexError, match="NumPy bool"):
            td.set_at_("a", 1.0, index)
        with pytest.raises(IndexError, match="NumPy bool"):
            td.copy_at_(TensorDict({"a": torch.ones(4)}, [4]), index)
        assert (td["a"] == 0).all()
        # a list of NumPy bools is a mask, as in torch
        assert td[[np.True_, np.False_, np.True_]].batch_size == torch.Size([2, 4])

    def test_getitem_nested(self):
        tensor = torch.randn(4, 5, 6, 7)
        sub_sub_tensordict = TensorDict({"c": tensor}, [4, 5, 6])
        sub_tensordict = TensorDict({}, [4, 5])
        tensordict = TensorDict({}, [4])

        sub_tensordict["b"] = sub_sub_tensordict
        tensordict["a"] = sub_tensordict

        # check that content match
        assert (tensordict["a"] == sub_tensordict).all()
        assert (tensordict["a", "b"] == sub_sub_tensordict).all()
        assert (tensordict["a", "b", "c"] == tensor).all()

        # check that get method returns same contents
        assert (tensordict.get("a") == sub_tensordict).all()
        assert (tensordict.get(("a", "b")) == sub_sub_tensordict).all()
        assert (tensordict.get(("a", "b", "c")) == tensor).all()

        # check that shapes are kept
        assert tensordict.shape == torch.Size([4])
        assert sub_tensordict.shape == torch.Size([4, 5])
        assert sub_sub_tensordict.shape == torch.Size([4, 5, 6])

    @staticmethod
    def _getitem_str_key_td(cls=TensorDict):
        @tensorclass
        class TC:
            x: torch.Tensor

        td = cls(
            a=torch.zeros(3),
            sub=TensorDict(b=torch.zeros(3), batch_size=[3]),
            s=NonTensorData("text", batch_size=[3]),
            ns=NonTensorStack(*[NonTensorData(i) for i in range(3)]),
            lazy_ns=lazy_stack(
                [NonTensorData("x"), NonTensorData("y"), NonTensorData("z")]
            ),
            tc=TC(x=torch.zeros(3), batch_size=[3]),
            lazy=lazy_stack([TensorDict(c=torch.zeros(())) for _ in range(3)]),
            p=nn.Parameter(torch.zeros(3)),
            u=tensordict.UnbatchedTensor(torch.zeros(2)),
            batch_size=[3],
        )
        td["a.b"] = torch.ones(3)
        return td

    def test_getitem_str_key(self):
        # td["k"] on an exact TensorDict reads the entry from its dict, without
        # the generic path; subclasses and nested keys keep the generic path
        class SubTD(TensorDict):
            pass

        class Key(str):
            pass

        generic = TensorDictBase._get_tuple_maybe_non_tensor
        read = []

        def spy(self, key, default, **kwargs):
            read.append(key)
            return generic(self, key, default, **kwargs)

        td = self._getitem_str_key_td()
        subtd = self._getitem_str_key_td(SubTD)
        with mock.patch.object(TensorDictBase, "_get_tuple_maybe_non_tensor", spy):
            for key in ("a", "sub", "a.b", "p", "u", Key("a")):
                assert td[key] is td._tensordict[key]
            assert type(td["a"]) is torch.Tensor
            assert type(td["sub"]) is TensorDict
            assert td["s"] == "text"
            assert td["ns"] == [0, 1, 2]
            with pytest.raises(KeyError, match='key "missing" not found in TensorDict'):
                td["missing"]
            assert read == []
            assert td["sub", "b"] is td["sub"]["b"]
            assert read == [("sub", "b")]
            read.clear()
            assert subtd["a"] is subtd._tensordict["a"]
            assert read == [("a",)]

    @pytest.mark.parametrize(
        "key",
        ["a", "sub", "a.b", "s", "ns", "lazy_ns", "tc", "lazy", "p", "u", "missing"],
    )
    def test_getitem_str_key_as_get_tuple(self, key):
        # __getitem__ repeats the tail of _get_tuple_maybe_non_tensor for a str
        # key of a TensorDict: both must return the same
        td = self._getitem_str_key_td()
        if key == "missing":
            with pytest.raises(KeyError) as generic:
                td._get_tuple_maybe_non_tensor((key,), tensordict_base.NO_DEFAULT)
            with pytest.raises(KeyError) as fast:
                td[key]
            assert str(fast.value) == str(generic.value)
            assert type(fast.value.__context__) is type(generic.value.__context__)
            return
        generic = td._get_tuple_maybe_non_tensor((key,), tensordict_base.NO_DEFAULT)
        fast = td[key]
        assert type(fast) is type(generic)
        if isinstance(generic, (torch.Tensor, TensorDictBase)) or is_tensorclass(
            generic
        ):
            assert fast is generic
        else:
            assert fast == generic

    @pytest.mark.parametrize("container", ["td", "lazy", "tensorclass"])
    @pytest.mark.parametrize("key", ["zz", ("n", "zz")], ids=str)
    def test_get_item_shape_missing_key(self, container, key):
        # A missing key raises a KeyError, not an AttributeError from reading
        # the shape of None (#2955)
        @tensorclass
        class Entries:
            a: torch.Tensor
            n: TensorDict

        td = TensorDict(
            a=torch.zeros(2, 3),
            n=TensorDict(b=torch.zeros(2, 3), batch_size=[2]),
            batch_size=[2],
        )
        if container == "lazy":
            td = lazy_stack(list(td.unbind(0)))
        elif container == "tensorclass":
            td = Entries(a=td["a"], n=td["n"], batch_size=[2])
        with pytest.raises(KeyError, match="zz"):
            td.get_item_shape(key)

    def test_get_item_shape_key_of_some_lazy_members(self):
        # A key held by only some members of a lazy stack raises a KeyError
        # (#2955)
        td = lazy_stack(
            [
                TensorDict(a=torch.zeros(3), b=torch.zeros(3)),
                TensorDict(a=torch.zeros(4), c=torch.zeros(4)),
            ]
        )
        assert td.get_item_shape("a") == torch.Size([2, -1])
        with pytest.raises(KeyError, match='key "c" not found'):
            td.get_item_shape("c")

    def test_get_nested_reads_dicts(self, monkeypatch):
        # A nested get through TensorDicts reads their dicts, without a
        # _get_str call per level, and keeps the results and errors of the
        # generic walk.
        leaf = torch.zeros(3)
        td = TensorDict({"a": {"b": {"c": leaf}}, "t": leaf}, [3])
        td["l"] = lazy_stack([TensorDict({"q": torch.ones(())})] * 3)

        @tensorclass
        class TC:
            x: torch.Tensor

        td["tc"] = TC(x=leaf, batch_size=[3])
        calls = []
        get_str = TensorDict._get_str

        def counting_get_str(self, key, default, **kwargs):
            calls.append(key)
            return get_str(self, key, default, **kwargs)

        monkeypatch.setattr(TensorDict, "_get_str", counting_get_str)
        assert td.get(("a", "b", "c")) is leaf
        assert td["a", "b", "c"] is leaf
        assert td.get(("a", "b", "z"), "default") == "default"
        assert td.get(("a", "z", "c"), None) is None
        assert td.get("a") is td._tensordict["a"]
        # a tensorclass on the path reads the rest itself
        assert td.get(("tc", "x")) is leaf
        assert td["tc", "x"] is leaf
        assert not calls

        calls.clear()

        # Subclasses keep the generic walk: they make the same _get_str and
        # _default_get calls, with the same results, as with the generic walk
        # for every class (main's behaviour).
        def logged_get_str(self, key, default, **kwargs):
            calls.append(("_get_str", type(self).__name__, key))
            return get_str(self, key, default, **kwargs)

        def logged_default_get(self, key, default=NO_DEFAULT):
            calls.append(("_default_get", type(self).__name__, key))
            if key == "auto":
                return type(self)()
            return TensorDictBase._default_get(self, key, default)

        class Plain(TensorDict):
            pass

        class OwnGetStr(TensorDict):
            _get_str = logged_get_str

        class OwnDefaultGet(TensorDict):
            _default_get = logged_default_get

        class OwnGetTuple(TensorDict):
            _get_str = logged_get_str

            def _get_tuple(self, key, default, **kwargs):
                calls.append(("_get_tuple", type(self).__name__, key))
                return super()._get_tuple(key, default, **kwargs)

        class Late(TensorDict):
            pass

        Late._get_str = logged_get_str
        Late._default_get = logged_default_get

        def read(cls):
            calls.clear()
            sub = cls({"a": cls({"b": leaf}, [3])}, [3])
            results = [
                sub.get(("a", "b")),
                sub["a", "b"],
                sub.get(("a", "z"), None),
                sub.get(("auto", "y"), None),
            ]
            with pytest.raises(KeyError) as err:
                sub["auto", "y"]
            return results, str(err.value), list(calls)

        for cls in (Plain, OwnGetStr, OwnDefaultGet, OwnGetTuple, Late):
            results, error, cls_calls = read(cls)
            with monkeypatch.context() as m:
                m.setattr(TensorDict, "_get_tuple", TensorDictBase._get_tuple)
                expected, expected_error, expected_calls = read(cls)
            assert cls_calls == expected_calls, cls
            assert error == expected_error, cls
            assert len(results) == len(expected)
            for result, value in zip(results, expected):
                assert result is value or (result == value).all(), cls
        calls.clear()
        # a default that is the value on the path is returned, as before
        sub = td["a", "b"]
        assert td.get(("a", "b", "c"), sub) is sub
        # a lazy stack on the path reads the rest itself
        assert (td.get(("l", "q")) == 1).all()
        assert td.get(("l", "z"), None) is None
        with pytest.raises(
            KeyError, match=r'key "z" not found in TensorDict with keys \[\W*c\W*\]'
        ):
            td["a", "b", "z"]
        # with a default, a key that runs through a leaf is missing (#2678)
        assert td.get(("a", "b", "c", "z"), None) is None
        with pytest.raises(
            ValueError,
            match="'c' is a Tensor, not a tensordict, so it has no entry 'z'",
        ):
            td.get(("a", "b", "c", "z"))
        with pytest.raises(
            ValueError,
            match=r"'t' is a Tensor, not a tensordict, so it has no entry \('y', 'z'\)",
        ):
            td.get(("t", "y", "z"))

    @legacy_lazy_mode()
    def test_inferred_view_size(self):
        td = TensorDict({"a": torch.randn(3, 4)}, [3, 4])
        assert td.view(-1).view(-1, 4) is td

        assert td.view(-1, 4) is td
        assert td.view(3, -1) is td
        assert td.view(3, 4) is td
        assert td.view(-1, 12).shape == torch.Size([1, 12])

    @legacy_lazy_mode()
    def test_inferred_view_size_zero_size_dim(self):
        td = TensorDict({"a": torch.zeros(0, 3, 4)}, [0, 3])
        assert td.view(-1).batch_size == torch.Size([0])
        assert td.view(-1)["a"].shape == torch.Size([0, 4])
        assert td.view(-1).view(-1, 3) is td
        assert td.view(0, 3) is td
        assert td.view(3, 0).view(-1).batch_size == torch.Size([0])

    def test_is_empty(self):
        assert TensorDict({"a": {"b": {}}}, []).is_empty()
        assert not TensorDict(
            {"a": {"b": {}, "c": NonTensorData("a string!", batch_size=[])}}, []
        ).is_empty()
        assert not TensorDict({"a": {"b": {}, "c": 1}}, []).is_empty()

    def test_is_empty_non_tensor_only(self):
        # a non-tensor counts as a leaf on a dense tensordict; the lazy stack
        # and the sub-tensordict, which use TensorDictBase.is_empty, do not
        # count it, and the lazy stack warns that it counts it from 0.17
        td = TensorDict(x=NonTensorData("a", batch_size=[2]), batch_size=[2])
        assert not td.is_empty()
        with pytest.warns(FutureWarning, match="returning True only if every"):
            assert lazy_stack([td[0], td[1]]).is_empty()
        assert td._get_sub_tensordict(0).is_empty()

    @pytest.mark.parametrize(
        "make",
        [
            lambda s: s,
            lambda s: TensorDict(x=s, batch_size=[2]),
            lambda s: TensorDict(x=s, y=s.clone(), batch_size=[2]),
            lambda s: lazy_stack([s, s.clone()]),
            lambda s: lazy_stack([TensorDict(sub=s[0]), TensorDict(sub=s[1])]),
        ],
        ids=["stack", "nested", "siblings", "stack_of_stacks", "nested_in_members"],
    )
    def test_is_empty_lazy_members_hold_leaves(self, make):
        # gh-2807: a lazy stack lists only the leaves that its members share.
        # is_empty() keeps returning True when they share none, and warns that
        # it returns False from 0.17.
        s = lazy_stack([TensorDict(a=torch.ones(())), TensorDict(b=torch.ones(()))])
        td = make(s)
        with pytest.warns(FutureWarning, match="returning True only if every") as w:
            assert td.is_empty()
        assert len(w) == 1
        assert w[0].filename == __file__

    def test_is_empty_lazy_wrappers(self):
        @tensorclass
        class TC:
            x: TensorDict = None

        class Typed(TypedTensorDict):
            pass

        s = lazy_stack([TensorDict(a=torch.ones(())), TensorDict(b=torch.ones(()))])
        tc = lazy_stack([TC(x=s[0]), TC(x=s[1])])
        with legacy_lazy_mode():
            view = TensorDict(x=s, batch_size=[2]).unsqueeze(0)
        assert isinstance(view, _CustomOpTensorDict)
        for td in (tc, Typed.from_tensordict(s), view):
            with pytest.warns(FutureWarning, match="returning True only if every"):
                assert td.is_empty()

    @pytest.mark.parametrize(
        "make,expected",
        [
            (lambda: lazy_stack([TensorDict(), TensorDict()]), True),
            (lambda: lazy_stack([TensorDict(x=TensorDict()), TensorDict()]), True),
            (lambda: lazy_stack([TensorDict(a=torch.ones(()))] * 2), False),
            (lambda: TensorDict(x=TensorDict()), True),
            (lambda: TensorDict(a=torch.ones(())), False),
            (lambda: NonTensorStack("a", "b"), False),
            # the nested stack comes first, but the result is False today and
            # from 0.17
            (
                lambda: TensorDict(
                    x=lazy_stack([TensorDict(a=torch.ones(())), TensorDict()]),
                    y=torch.ones(2),
                    batch_size=[2],
                ),
                False,
            ),
        ],
        ids=[
            "empty",
            "empty_members",
            "shared",
            "dense_empty",
            "dense",
            "nts",
            "nested_then_leaf",
        ],
    )
    def test_is_empty_no_lazy_warning(self, make, expected):
        td = make()
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            assert td.is_empty() is expected

    def test_items_values_sort_flat(self):
        td = TensorDict(b=torch.ones(()), a=torch.zeros(()))
        assert [key for key, _ in td.items(sort=True)] == ["a", "b"]
        assert [value.item() for value in td.values(sort=True)] == [0.0, 1.0]
        assert list(TensorDict().items(sort=True)) == []
        assert TensorDict().values(sort=True) == ()

    @pytest.mark.parametrize(
        "make",
        [
            lambda td: td,
            lambda td: lazy_stack(list(td.unbind(0))),
            lambda td: td._get_sub_tensordict(0),
        ],
        ids=["dense", "lazy", "sub"],
    )
    def test_del_empty_key_and_through_tensor(self, make):
        td = make(
            TensorDict(
                a=torch.zeros(2, 3),
                n=TensorDict(x=torch.ones(2, 3), batch_size=[2, 3]),
                batch_size=[2, 3],
            )
        )
        with pytest.raises(KeyError, match="Only NestedKeys are supported"):
            td.del_(())
        with pytest.raises(ValueError, match="'a' is a Tensor, not a tensordict"):
            td.del_(("a", "x"))
        with pytest.raises(ValueError, match="'a' is a Tensor, not a tensordict"):
            td.del_(("a", "x", "y"))
        with pytest.raises(KeyError):
            td.del_(("zz", "y", "z"))
        with pytest.raises(KeyError):
            td.del_("zz")
        with pytest.raises(KeyError):
            td.del_(("n", "zz"))
        assert td.del_(("n", "x")) is td
        assert list(td.keys(True)) == ["a", "n"]

    @pytest.mark.parametrize(
        "make",
        [
            lambda td: td,
            lambda td: lazy_stack(list(td.unbind(0))),
            lambda td: td._get_sub_tensordict(0),
        ],
        ids=["dense", "lazy", "sub"],
    )
    def test_rename_key_empty_string_key(self, make):
        # "" is a valid key: only the empty tuple is not
        for old, new in (("a", ""), ("a", ("",)), ("", "b")):
            td = make(TensorDict({old: torch.zeros(2, 3)}, batch_size=[2, 3]))
            assert td.rename_key_(old, new) is td
            new_key = new if isinstance(new, str) else new[0]
            assert list(td.keys()) == [new_key]
            assert (td.get(new_key) == 0).all()
        td = make(TensorDict({"": torch.zeros(2, 3)}, batch_size=[2, 3]))
        assert td.del_("") is td
        assert list(td.keys()) == []

    @pytest.mark.parametrize(
        "make",
        [
            lambda td: td,
            lambda td: lazy_stack(list(td.unbind(0))),
            lambda td: td._get_sub_tensordict(0),
        ],
        ids=["dense", "lazy", "sub"],
    )
    def test_rename_key_empty_new_key(self, make):
        td = make(TensorDict(a=torch.zeros(2, 3), batch_size=[2, 3]))
        with pytest.raises(KeyError, match="Only NestedKeys are supported"):
            td.rename_key_("a", ())
        assert list(td.keys()) == ["a"]
        with pytest.raises(KeyError, match="Only NestedKeys are supported"):
            td.rename_key_((), "b")

    @pytest.mark.parametrize("device", [None, "cpu", "meta"])
    def test_is_meta(self, device):
        td = TensorDict({"a": torch.zeros(3), ("b", "c"): torch.zeros(3)}, [3])
        if device is not None:
            td = td.to(device)
        assert td.is_meta is (device == "meta")
        assert td["b"].is_meta is (device == "meta")
        assert lazy_stack([td, td]).is_meta is (device == "meta")

    def test_is_in(self):
        td = TensorDict.fromkeys({"a", "b", "c", ("d", "e")}, 0)
        assert "a" in td
        assert "d" in td
        assert ("d", "e") in td
        assert "f" not in td
        with pytest.raises(RuntimeError, match="NestedKey"):
            0 in td  # noqa: B015

    def test_is_in_nested(self):
        # A TensorDict answers `key in td` from its dicts (#2892), as its keys
        # view does
        class SubTD(TensorDict):
            pass

        @tensorclass
        class TC:
            a: torch.Tensor

        member = TensorDict(q=torch.zeros(()), r=TensorDict(z=torch.zeros(())))
        td = TensorDict(
            a=TensorDict(b=TensorDict(c=torch.zeros(2)), t=torch.zeros(2)),
            x=torch.zeros(2),
            ls=lazy_stack([member, member.clone()]),
            tc=TC(a=torch.zeros(2), batch_size=[2]),
            sub=SubTD(b=TensorDict(c=torch.zeros(2)), batch_size=[2]),
            batch_size=[2],
        )
        td.set_non_tensor("nt", "s")
        present = ["x", ("x",), "a", ("a", "b"), ("a", "b", "c"), ("a", ("b", "c"))]
        present += [("a", "t"), "nt", ("nt",), ("ls", "q"), ("ls", "r", "z")]
        present += [("tc", "a"), ("sub", "b"), ("sub", "b", "c")]
        missing = ["y", ("y",), ("y", "b"), ("a", "y"), ("a", "y", "c")]
        # a path through a tensor or a non-tensor is not a key
        missing += [("x", "y"), ("x", "y", "z"), ("a", "t", "u"), ("nt", "data")]
        missing += [("a", "b", "c", "d"), ("ls", "w"), ("tc", "y"), ("sub", "y")]
        keys = td.keys(True, is_leaf=is_leaf_nontensor)
        for key in present:
            assert key in td, key
            assert key in keys, key
        for key in missing:
            assert key not in td, key
            assert key not in keys, key
        with pytest.raises(ValueError, match="'t' is a Tensor, not a tensordict"):
            ("a", "t", "u", "v") in td  # noqa: B015
        for key in [(), ((),), ("a", 1), 0, None, td]:
            with pytest.raises(RuntimeError, match="NestedKey"):
                key in td  # noqa: B015

    def test_keys_view(self):
        tensor = torch.randn(4, 5, 6, 7)
        sub_sub_tensordict = TensorDict({"c": tensor}, [4, 5, 6])
        sub_tensordict = TensorDict({}, [4, 5])
        tensordict = TensorDict({}, [4])

        sub_tensordict["b"] = sub_sub_tensordict
        tensordict["a"] = sub_tensordict

        assert "a" in tensordict.keys()
        assert "random_string" not in tensordict.keys()

        assert ("a",) in tensordict.keys(include_nested=True)
        assert ("a", "b", "c") in tensordict.keys(include_nested=True)
        assert ("a", "c", "b") not in tensordict.keys(include_nested=True)

        assert ("a", "b", "c") not in tensordict.keys()
        assert ("a", "b") not in tensordict.keys(leaves_only=True)

        with pytest.raises(TypeError, match="TensorDict keys are always strings."):
            42 in tensordict.keys()  # noqa: B015

        with pytest.raises(TypeError, match="TensorDict keys are always strings."):
            ("a", 42) in tensordict.keys()  # noqa: B015

        keys = set(tensordict.keys())
        keys_nested = set(tensordict.keys(include_nested=True))

        assert keys == {"a"}
        assert keys_nested == {"a", ("a", "b"), ("a", "b", "c")}

        leaves = set(tensordict.keys(leaves_only=True))
        leaves_nested = set(tensordict.keys(include_nested=True, leaves_only=True))

        assert leaves == set()
        assert leaves_nested == {("a", "b", "c")}

    @pytest.mark.parametrize("stack", [False, True])
    @pytest.mark.parametrize("sort", [False, True])
    @pytest.mark.parametrize("include_nested", [False, True])
    @pytest.mark.parametrize("leaves_only", [False, True])
    @pytest.mark.parametrize("is_leaf", ["default", "nontensor", "custom"])
    def test_keys_view_iteration(
        self, stack, sort, include_nested, leaves_only, is_leaf
    ):
        @tensorclass
        class MyClass:
            x: torch.Tensor

        td = TensorDict(
            a=torch.zeros(3, 1),
            nested=TensorDict(
                b=torch.zeros(3),
                c=TensorDict(d=torch.zeros(3, 2), batch_size=[3]),
                batch_size=[3],
            ),
            tc=MyClass(x=torch.zeros(3, 4), batch_size=[3]),
            nt=NonTensorData("a string", batch_size=[3]),
            batch_size=[3],
        )
        if stack:
            td = lazy_stack([td[0], td[1]])
        leaves = {"a", ("nested", "b"), ("nested", "c", "d"), ("tc", "x")}
        if not leaves_only:
            expected = leaves | {"nested", ("nested", "c"), "tc", "nt"}
        elif is_leaf == "default":
            expected = leaves
        elif is_leaf == "nontensor":
            expected = leaves | {"nt"}
        else:
            # the custom is_leaf rejects tensors
            expected = {"tc"}
        if not include_nested:
            expected = {key for key in expected if isinstance(key, str)}
        is_leaf = {
            "default": None,
            "nontensor": is_leaf_nontensor,
            "custom": lambda cls: cls is MyClass,
        }[is_leaf]
        keys = td.keys(include_nested, leaves_only, is_leaf=is_leaf, sort=sort)
        # list() and tuple() ask the view for its length first: they must
        # give the same keys as a plain loop.
        listed = list(keys)
        assert listed == [key for key in keys]  # noqa: C416
        assert tuple(listed) == tuple(keys)
        assert len(listed) == len(expected)
        assert set(listed) == expected
        if sort:
            assert listed == sorted(
                expected,
                key=lambda key: ".".join(key) if isinstance(key, tuple) else key,
            )
        # len() of nested and leaves_only lazy-stack views counts only the
        # top-level keys: the lazy-keys-len branch fixes it.
        if not stack:
            assert len(keys) == len(expected)

    @pytest.mark.parametrize("leaves_only", [False, True])
    @pytest.mark.parametrize("is_leaf_name", ["default", "nontensor", "all", "tensor"])
    def test_keys_nested_tensordict_entries(
        self, leaves_only, is_leaf_name, monkeypatch
    ):
        # The nested keys view of a TensorDict does not check its TensorDict
        # entries with _is_tensor_collection (#2618). Its generator, len() and
        # sort=True list the same keys, in the same order, and call is_leaf
        # with the same classes.
        @tensorclass
        class MyClass:
            x: torch.Tensor

        td = TensorDict(
            a=torch.zeros(3),
            nested=TensorDict(
                b=torch.zeros(3),
                c=TensorDict(d=torch.zeros(3, 2), batch_size=[3]),
                empty=TensorDict(batch_size=[3]),
                batch_size=[3],
            ),
            tc=MyClass(x=torch.zeros(3, 4), batch_size=[3]),
            nt=NonTensorData("a string", batch_size=[3]),
            u=tensordict.UnbatchedTensor(torch.zeros(2)),
            stack=lazy_stack(
                [TensorDict(f=torch.zeros(()), g=TensorDict(h=torch.zeros(())))] * 3
            ),
            z=torch.zeros(3),
            batch_size=[3],
        )
        is_leaf = {
            "default": None,
            "nontensor": is_leaf_nontensor,
            "all": lambda cls: True,
            "tensor": lambda cls: cls is torch.Tensor,
        }[is_leaf_name]
        checked = []
        is_tensor_collection = tensordict._td._is_tensor_collection

        def recorded_is_tensor_collection(cls):
            checked.append(cls)
            return is_tensor_collection(cls)

        monkeypatch.setattr(
            tensordict._td, "_is_tensor_collection", recorded_is_tensor_collection
        )

        def listed(list_keys):
            calls = []

            def recorded_is_leaf(cls):
                calls.append(cls)
                return is_leaf(cls)

            return list_keys(recorded_is_leaf if is_leaf else None), calls

        # iter(): list() of the view would also call is_leaf for its len()
        keys, calls = listed(
            lambda is_leaf: list(iter(td.keys(True, leaves_only, is_leaf=is_leaf)))
        )
        # The order on main: a sub-tensordict comes after its entries
        common = ["a", ("nested", "b"), ("nested", "c", "d")]
        stack_leaves = [("stack", "f"), ("stack", "g", "h")]
        if not leaves_only or is_leaf_name == "all":
            expected = [
                *common,
                ("nested", "c"),
                ("nested", "empty"),
                "nested",
                ("tc", "x"),
                "tc",
                "nt",
                "u",
                *stack_leaves,
                ("stack", "g"),
                "stack",
                "z",
            ]
        elif is_leaf_name == "default":
            expected = [*common, ("tc", "x"), "u", *stack_leaves, "z"]
        elif is_leaf_name == "nontensor":
            expected = [*common, ("tc", "x"), "nt", "u", *stack_leaves, "z"]
        else:
            expected = [*common, ("tc", "x"), *stack_leaves, "z"]
        assert keys == expected
        assert listed(
            lambda is_leaf: len(td.keys(True, leaves_only, is_leaf=is_leaf))
        ) == (len(keys), calls)

        def keyfunc(key):
            return ".".join(key) if isinstance(key, tuple) else key

        assert listed(
            lambda is_leaf: list(
                iter(td.keys(True, leaves_only, is_leaf=is_leaf, sort=True))
            )
        ) == (sorted(keys, key=keyfunc), calls)
        assert TensorDict not in checked

    def test_keys_nested_lazy(self, monkeypatch):
        # Iterating the nested keys of a TensorDict reads each level when it
        # gets to it (#2618).
        td = TensorDict(
            a=torch.zeros(3),
            nest=TensorDict(c=torch.zeros(3), batch_size=[3]),
            other=TensorDict(d=torch.zeros(3), batch_size=[3]),
            batch_size=[3],
        )
        keys = []
        for key in td.keys(True, True):
            keys.append(key)
            if key == "a":
                td["nest"] = TensorDict(x=torch.zeros(3), batch_size=[3])
                del td["other", "d"]
                td["other", "e"] = torch.zeros(3)
        assert keys == ["a", ("nest", "x"), ("other", "e")]

        # The first key reads the levels it goes through, not the others.
        wide = TensorDict(
            {f"g{i}": TensorDict(x=torch.zeros(3), batch_size=[3]) for i in range(50)},
            batch_size=[3],
        )
        read = []
        items = _TensorDictKeysView._items

        def recorded_items(self, tensordict=None):
            read.append(tensordict)
            return items(self, tensordict)

        monkeypatch.setattr(_TensorDictKeysView, "_items", recorded_items)
        assert next(iter(wide.keys(True, True))) == ("g0", "x")
        assert len(read) == 2
        assert read[0] is wide
        assert read[1] is wide.get("g0")

    @pytest.mark.parametrize(
        "call",
        [
            lambda td: td.keys(True),
            lambda td: td.keys(True, True),
            lambda td: td.keys(leaves_only=True),
            lambda td: list(td.keys(True, True)),
            lambda td: ("next", "obs") in td.keys(True),
            lambda td: len(td.keys(True)),
            lambda td: td.depth,
        ],
        ids=[
            "keys(True)",
            "keys(True, True)",
            "keys(leaves_only=True)",
            "list(keys(True, True))",
            "key in keys(True)",
            "len(keys(True))",
            "depth",
        ],
    )
    def test_keys_nested_locked_freed(self, call):
        # #3564: a locked tensordict whose nested keys were listed is freed
        # when its last reference is dropped, without the garbage collector.
        gc.disable()
        try:
            td = TensorDict(obs=torch.zeros(3), next={"obs": torch.zeros(3)}).lock_()
            leaf = weakref.ref(td["obs"])
            call(td)
            del td
            assert leaf() is None
        finally:
            gc.enable()

    def test_keys_nested_locked_is_leaf_no_cache_entry(self):
        # #3564: listing the keys of a locked tensordict with a new is_leaf
        # callable on each call leaves no entry per call in the tensordict.
        td = TensorDict(obs=torch.zeros(3), next={"obs": torch.zeros(3)}).lock_()

        def cached():
            return sum(len(entries) for entries in (td._cache or {}).values())

        assert list(td.keys(True, True, is_leaf=lambda cls: True)) == [
            "obs",
            ("next", "obs"),
            "next",
        ]
        before = cached()
        for _ in range(1000):
            td.keys(True, True, is_leaf=lambda cls: True)
        assert cached() == before

    @pytest.mark.parametrize("container", ["tensordict", "tensorclass", "params"])
    @pytest.mark.parametrize("sort", [False, True])
    @pytest.mark.parametrize("include_nested", [False, True])
    @pytest.mark.parametrize("leaves_only", [False, True])
    @pytest.mark.parametrize("is_leaf_name", ["default", "nontensor", "all"])
    def test_keys_locked_same_as_unlocked(
        self, container, sort, include_nested, leaves_only, is_leaf_name
    ):
        # #3564: a locked tensordict lists the keys that its unlocked copy
        # lists, in the same order, on the first call and on the next ones.
        @tensorclass
        class MyClass:
            a: torch.Tensor
            nested: TensorDict
            nt: str

        td = TensorDict(
            a=torch.zeros(3),
            nested=TensorDict(
                b=torch.zeros(3),
                c=TensorDict(d=torch.zeros(3, 2), batch_size=[3]),
                empty=TensorDict(batch_size=[3]),
                batch_size=[3],
            ),
            nt=NonTensorData("a string", batch_size=[3]),
            batch_size=[3],
        )
        if container == "tensorclass":
            td = MyClass.from_tensordict(td)
        elif container == "params":
            td = TensorDictParams(td)
        unlocked = td.copy()
        td.lock_()
        assert td.is_locked and not unlocked.is_locked
        is_leaf = {
            "default": None,
            "nontensor": is_leaf_nontensor,
            "all": lambda cls: True,
        }[is_leaf_name]

        def keys(td):
            return td.keys(include_nested, leaves_only, is_leaf=is_leaf, sort=sort)

        expected = list(keys(unlocked))
        assert len(expected) > 0
        for _ in range(2):
            assert list(keys(td)) == expected
            assert len(keys(td)) == len(expected)
            if not sort:
                # sort=True returns a list for the top-level keys
                assert all(key in keys(td) for key in expected)
                assert "missing" not in keys(td)
        if include_nested and not sort:
            assert ("nested", "c", "d") in keys(td)
            assert ("nested", "missing") not in keys(td)

    def test_keys_nested_locked_view_is_live(self):
        # #3564: a nested keys view taken from a locked tensordict shows the
        # keys that are set after the tensordict is unlocked.
        td = TensorDict(obs=torch.zeros(3), next={"obs": torch.zeros(3)}).lock_()
        keys = td.keys(True, True)
        assert list(keys) == ["obs", ("next", "obs")]
        td.unlock_()
        td["next", "reward"] = torch.zeros(1)
        del td["obs"]
        assert list(keys) == [("next", "obs"), ("next", "reward")]
        td.lock_()
        assert list(keys) == list(td.keys(True, True))
        assert ("next", "reward") in keys

    @pytest.mark.parametrize("stack", [False, True])
    def test_items_nested_deep(self, stack):
        # items(True) builds each key from the keys of the level below.
        td = TensorDict(
            {
                ".".join([str(j) for j in range(i)] + ["t"]): torch.zeros(3)
                for i in range(1, 8)
            },
            batch_size=[3],
        ).unflatten_keys(".")
        if stack:
            td = lazy_stack([td[0], td[1]])
        items = list(td.items(True))
        keys = [key for key, _ in items]
        # the keys view walks the levels in another order
        assert len(set(keys)) == len(keys)
        assert set(keys) == set(td.keys(True))
        assert ("0", "1", "2", "3", "4", "5", "t") in keys
        for key, value in items:
            if type(key) is not str:
                assert type(key) is tuple
                assert all(type(part) is str for part in key)
            if not stack:
                assert td.get(key) is value

    def test_items_nested_unravels_child_keys(self):
        # items(True) gives _unravel_key_to_tuple((key, child_key)) for every
        # key that the items() of a child yields, whatever its shape.
        child_keys = ["a", ("b", "c"), ("d", ("e",)), ("f", 1), (), 7, ("g", "h")]

        class ChildTD(TensorDict):
            def items(
                self,
                include_nested=False,
                leaves_only=False,
                is_leaf=None,
                *,
                sort=False,
            ):
                if not include_nested:
                    yield from super().items(
                        include_nested, leaves_only, is_leaf, sort=sort
                    )
                    return
                for i, key in enumerate(child_keys):
                    yield key, torch.full((3,), i)

        td = TensorDict(x=torch.zeros(3), batch_size=[3])
        td._tensordict["child"] = ChildTD(batch_size=[3])
        keys = [key for key, _ in td.items(True)]
        assert keys == ["x", "child"] + [
            _unravel_key_to_tuple(("child", key)) for key in child_keys
        ]
        assert keys[2:] == [
            ("child", "a"),
            ("child", "b", "c"),
            ("child", "d", "e"),
            (),
            (),
            (),
            ("child", "g", "h"),
        ]

    @staticmethod
    def _is_leaf_nested_td():
        class MyClass(TensorClass):
            x: torch.Tensor

        return TensorDict(
            a=torch.zeros(3),
            nested=TensorDict(b=torch.zeros(3), batch_size=[3]),
            tc=MyClass(x=torch.zeros(3), batch_size=[3]),
            batch_size=[3],
        )

    @pytest.mark.parametrize("stack", [False, True])
    def test_items_is_leaf_filters(self, stack):
        # is_leaf filters the leaves; it does not stop the recursion, so
        # items, keys and values list the same entries (#2131).
        td = self._is_leaf_nested_td()
        if stack:
            td = lazy_stack([td, td.clone()])
        for is_leaf in (
            lambda cls: True,
            lambda cls: not is_tensor_collection(cls) or is_tensorclass(cls),
        ):
            keys = list(td.keys(True, True, is_leaf=is_leaf))
            items = list(td.items(True, True, is_leaf=is_leaf))
            assert sorted(map(str, keys)) == sorted(str(key) for key, _ in items)
            assert ("tc", "x") in keys
            assert len(list(td.values(True, True, is_leaf=is_leaf))) == len(keys)

    @pytest.mark.parametrize("stack", [False, True])
    @pytest.mark.parametrize("inplace", [False, True])
    def test_flatten_keys_is_leaf_keeps_value(self, stack, inplace):
        # flatten_keys keeps a value that is_leaf accepts whole, in place and
        # out of place, on dense and lazy tensordicts (#2131).
        td = self._is_leaf_nested_td()
        if stack:
            td = lazy_stack([td, td.clone()])
        out = td.flatten_keys(
            is_leaf=lambda cls: not is_tensor_collection(cls) or is_tensorclass(cls),
            inplace=inplace,
        )
        assert set(out.keys()) == {"a", "nested.b", "tc"}
        assert is_tensorclass(out.get("tc"))
        td = self._is_leaf_nested_td()
        if stack:
            td = lazy_stack([td, td.clone()])
        out = td.flatten_keys(is_leaf=lambda cls: True, inplace=inplace)
        assert set(out.keys()) == {"a", "nested", "tc"}

    def test_load_device(self, tmpdir):
        t = nn.Transformer(
            d_model=64,
            nhead=4,
            num_encoder_layers=3,
            dim_feedforward=128,
            batch_first=True,
        )

        state_dict = TensorDict.from_module(t)
        state_dict.data.zero_()

        state_dict.save(tmpdir)
        meta_state_dict = TensorDict.load(tmpdir, device="meta")

        def check_meta(tensor):
            assert tensor.device == torch.device("meta")

        meta_state_dict.apply(check_meta, filter_empty=True)

        if torch.cuda.is_available():
            device = "cuda:0"
        elif is_npu_available():
            device = "npu:0"
        # elif torch.backends.mps.is_available():
        #     device = "mps:0"
        else:
            pytest.skip("no device to test")
        device_state_dict = TensorDict.load(tmpdir, device=device)
        assert (device_state_dict == 0).all()

        def assert_device(item):
            assert item.device == torch.device(device)
            if is_tensor_collection(item):
                item.apply(assert_device, filter_empty=True, call_on_nested=True)

        device_state_dict.apply(assert_device, filter_empty=True, call_on_nested=True)

        with FakeTensorMode():
            fake_state_dict = TensorDict.load(tmpdir)

            def assert_fake(tensor):
                assert isinstance(tensor, FakeTensor)

            fake_state_dict.apply(assert_fake, filter_empty=True)

    def test_load_underscore_deprecated(self, tmpdir):
        td = TensorDict({"a": torch.arange(3), "b": {"c": torch.ones(3)}}, [3])
        td.memmap(tmpdir)
        dest = td.clone().zero_()
        with pytest.warns(
            DeprecationWarning,
            match=r"^TensorDictBase\.load_\(\) is deprecated and will be removed in "
            r"TensorDict 0\.17\. Use load_memmap_\(\) instead\.$",
        ) as record:
            out = dest.load_(tmpdir)
        assert record[0].filename == __file__
        assert out is dest
        assert (dest == td).all()

    def test_pin_memory_underscore_deprecated(self, monkeypatch):
        td = TensorDict({"a": torch.arange(3)}, [3])
        calls = []

        def pin_memory(self, num_threads=None, inplace=False):
            calls.append((num_threads, inplace))
            return self

        # pinning needs an accelerator, so check what pin_memory_ forwards
        monkeypatch.setattr(TensorDict, "pin_memory", pin_memory)
        with pytest.warns(
            DeprecationWarning,
            match=r"^TensorDictBase\.pin_memory_\(\) is deprecated and will be "
            r"removed in TensorDict 0\.17\. Use pin_memory\(inplace=True\) instead\.$",
        ) as record:
            assert td.pin_memory_() is td
        assert record[0].filename == __file__
        assert calls == [(0, True)]
        with pytest.warns(DeprecationWarning, match="pin_memory_"):
            td.pin_memory_(num_threads=2)
        assert calls[-1] == (2, True)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("num_threads", [None, 0, 2])
    def test_pin_memory_inplace(self, num_threads, monkeypatch):
        # Each leaf is replaced by its pinned copy, and the tensordict, its
        # nested tensordicts, tensorclasses and lazy stacks stay the same
        # objects. Keys that hold one tensor share its pinned copy.
        @tensorclass
        class MeshLike:
            points: torch.Tensor
            cache: TensorDict
            name: str = "mesh"

        mesh = MeshLike(
            points=torch.ones(4, 3),
            cache=TensorDict(normals=torch.ones(4, 3), batch_size=[4]),
            batch_size=[4],
        )
        stack = lazy_stack([TensorDict(c=torch.ones(2)) for _ in range(4)])
        shared = torch.ones(4)
        td = TensorDict(
            a=shared,
            same=shared,
            nested=TensorDict(b=torch.ones(4, 2), same=shared, batch_size=[4]),
            mesh=mesh,
            stack=stack,
            batch_size=[4],
            names=["n"],
        )
        # the tensordict stores its own tensorclass and lazy stack
        mesh, stack = td["mesh"], td["stack"]
        nested, cache, members = td["nested"], mesh.cache, list(stack.tensordicts)
        keys = list(td.keys(True, True))

        threads = set()
        pin_memory = torch.Tensor.pin_memory

        def spy(tensor, *args, **kwargs):
            threads.add(threading.current_thread().name)
            return pin_memory(tensor, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "pin_memory", spy)
        assert td.pin_memory(num_threads=num_threads, inplace=True) is td
        if num_threads:
            # one pool for the whole tree
            assert threading.current_thread().name not in threads
            assert len({name.rsplit("_", 1)[0] for name in threads}) == 1
        else:
            assert threads == {threading.current_thread().name}

        leaves = [td["a"], nested["b"], mesh.points, cache["normals"]]
        leaves += [member["c"] for member in members]
        assert all(leaf.is_pinned() for leaf in leaves)
        assert td["same"] is td["a"]
        assert nested["same"] is td["a"]
        assert td["nested"] is nested
        assert td["mesh"] is mesh
        assert mesh.cache is cache
        assert mesh.name == "mesh"
        assert td["stack"] is stack
        assert all(a is b for a, b in zip(stack.tensordicts, members))
        assert list(td.keys(True, True)) == keys
        assert td.batch_size == mesh.batch_size == torch.Size([4])
        assert td.names == ["n"]

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_pin_memory_inplace_tensorclass_override(self):
        # A nested tensorclass is pinned without calling its own pin_memory
        @tensorclass
        class WithPinMemory:
            x: torch.Tensor

            def pin_memory(self):
                raise RuntimeError("WithPinMemory.pin_memory was called")

        td = TensorDict(
            t=WithPinMemory(x=torch.ones(3), batch_size=[3]), batch_size=[3]
        )
        assert td.pin_memory(inplace=True) is td
        assert td["t"].x.is_pinned()

    @staticmethod
    def _check_written_back(td, num_threads):
        # pin_memory(inplace=True) on a tree that is not made only of unlocked
        # TensorDicts, lazy stacks and tensorclasses over plain leaves writes
        # the pinned copies back into every leaf, as before
        leaves = list(td.items(True, True))
        assert td.pin_memory(num_threads=num_threads, inplace=True) is td
        for key, leaf in leaves:
            # a _SubTensorDict returns a new view of the same memory
            assert td.get(key).data_ptr() == leaf.data_ptr()
            assert not td.get(key).is_pinned()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("num_threads", [None, 2])
    def test_pin_memory_inplace_locked(self, num_threads):
        td = TensorDict(a=torch.ones(3), nested=TensorDict(b=torch.ones(3)))
        td["nested"].lock_()
        self._check_written_back(td, num_threads)
        assert td["nested"].is_locked
        self._check_written_back(TensorDict(a=torch.ones(3)).lock_(), num_threads)
        # a lazy stack with a locked member falls back as a whole
        unlocked = TensorDict(a=torch.ones(3))
        locked = TensorDict(a=torch.ones(3)).lock_()
        leaves = [unlocked["a"], locked["a"]]
        stack = lazy_stack([unlocked, locked])
        assert stack.pin_memory(num_threads=num_threads, inplace=True) is stack
        for member, leaf in zip(stack.tensordicts, leaves):
            assert member["a"] is leaf
            assert not leaf.is_pinned()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("num_threads", [None, 2])
    def test_pin_memory_inplace_memmap_and_shared(self, num_threads, tmpdir):
        TensorDict(a=torch.ones(3), nested=TensorDict(b=torch.ones(3))).memmap_(tmpdir)
        td = TensorDict.load_memmap(tmpdir)
        assert not td.is_locked
        td.set("c", torch.ones(3))
        self._check_written_back(td, num_threads)
        td["a"].fill_(5)
        assert (TensorDict.load_memmap(tmpdir)["a"] == 5).all()
        td = TensorDict(a=torch.ones(3).share_memory_(), c=torch.ones(3))
        self._check_written_back(td, num_threads)
        assert td["a"].is_shared()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    @pytest.mark.parametrize("num_threads", [None, 2])
    def test_pin_memory_inplace_other_types(self, num_threads, tmpdir):
        source = TensorDict(a=torch.ones(3, 2), batch_size=[3])
        td = TensorDict(c=torch.ones(3), batch_size=[3])
        td._set_str("sub", source._get_sub_tensordict(0), validated=True, inplace=False)
        self._check_written_back(td, num_threads)
        td = TensorDict(
            c=torch.ones(3),
            p=TensorDictParams(TensorDict(w=torch.ones(3)), no_convert=True),
        )
        self._check_written_back(td, num_threads)
        # a leaf that is not strided makes the whole tree fall back
        c = torch.ones(3)
        td = TensorDict(c=c, s=torch.eye(3).to_sparse())
        assert td.pin_memory(num_threads=num_threads, inplace=True) is td
        assert td["c"] is c
        assert not c.is_pinned()
        if _has_h5py:
            persistent = PersistentTensorDict.from_dict(
                source, filename=str(tmpdir / "file.h5")
            )
            td = TensorDict(c=torch.ones(3), batch_size=[3])
            td._set_str("p", persistent, validated=True, inplace=False)
            assert td.pin_memory(num_threads=num_threads, inplace=True) is td
            assert td["p"] is persistent
            assert not td["c"].is_pinned()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_pin_memory_underscore_pins(self):
        td = TensorDict(a=torch.ones(3), nested=TensorDict(b=torch.ones(3)))
        nested = td["nested"]
        with pytest.warns(DeprecationWarning, match="pin_memory_"):
            assert td.pin_memory_() is td
        assert td["nested"] is nested
        assert td["a"].is_pinned()
        assert nested["b"].is_pinned()

    @pytest.mark.parametrize(
        "device",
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
    def test_to_non_blocking_pin_slow_leaf(self, device, monkeypatch):
        # A leaf that takes longer than the wait timeout to pin (the first read
        # of a large memory-mapped file, say) must not stop the transfer
        monkeypatch.setattr("tensordict._base.device._PIN_MEM_TIMEOUT", 0.1)
        pin_memory = torch.Tensor.pin_memory

        def slow_pin_memory(tensor, *args, **kwargs):
            time.sleep(0.3)
            if device == "cpu":
                # pinning needs an accelerator
                return tensor
            return pin_memory(tensor, *args, **kwargs)

        td = TensorDict(a=torch.arange(3), b={"c": torch.ones(3)}, batch_size=[3])
        monkeypatch.setattr(torch.Tensor, "pin_memory", slow_pin_memory)
        out = td.to(device, non_blocking_pin=True, num_threads=2)
        assert out.device.type == device
        assert (out.cpu() == td).all()

    def test_to_non_blocking_pin_dead_thread(self, monkeypatch):
        # A pin thread that exits without returning its leaf raises a clear error
        monkeypatch.setattr("tensordict._base.device._PIN_MEM_TIMEOUT", 0.1)
        monkeypatch.setattr(
            "tensordict._base.device._pin_mem", lambda q_in, q_out: None
        )
        td = TensorDict(a=torch.arange(3), b={"c": torch.ones(3)}, batch_size=[3])
        with pytest.raises(
            RuntimeError, match=r"exited without returning 2 of the 2 leaves"
        ):
            td.to("cpu", non_blocking_pin=True, num_threads=2)

    def test_to_non_blocking_pin_default_no_threads(self, monkeypatch):
        # #3210: with the default num_threads, non_blocking_pin=True pins on
        # the calling thread. Each new thread starts its own OpenMP team on
        # its first pin_memory(), which made the default up to 35x slower.
        starts = []

        class CountingThread(threading.Thread):
            def start(self):
                starts.append(self)
                super().start()

        monkeypatch.setattr("tensordict._base.device.Thread", CountingThread)
        if not torch.cuda.is_available():
            # pinning needs an accelerator
            monkeypatch.setattr(torch.Tensor, "pin_memory", lambda tensor: tensor)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        td = TensorDict(a=torch.arange(3), b={"c": torch.ones(3)}, batch_size=[3])
        out = td.to(device, non_blocking_pin=True)
        assert not starts
        assert out.device.type == device
        assert (out.cpu() == td).all()
        out = td.to(device, non_blocking_pin=True, num_threads=2)
        assert len(starts) == 2
        assert (out.cpu() == td).all()

    def test_load_state_dict_incomplete(self):
        data = TensorDict({"a": {"b": {"c": {}}}, "d": 1}, [])
        sd = TensorDict({"d": 0}, []).state_dict()
        data.load_state_dict(sd, strict=True)
        assert data["d"] == 0
        sd = TensorDict({"a": {"b": {"c": {}}}, "d": 1}, []).state_dict()
        data = TensorDict({"d": 0}, [])
        data.load_state_dict(sd, strict=True)
        assert data["d"] == 1

    @pytest.mark.parametrize("td_sd", [False, True])
    def test_load_state_dict_from_module_params(self, td_sd):
        # #3439: copying into the parameters of from_module raised
        src = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3))
        src(torch.randn(5, 4))
        m = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3))
        td = TensorDict.from_module(m)
        sd = TensorDict.from_module(src).state_dict() if td_sd else src.state_dict()
        td.load_state_dict(sd)
        for (name, p), p_src in zip(m.named_parameters(), src.parameters()):
            assert torch.equal(p, p_src)
            assert td.get(tuple(name.split("."))) is p
            assert p.requires_grad and p.is_leaf
        assert torch.equal(m[1].running_mean, src[1].running_mean)
        assert m[1].num_batches_tracked == 1

    @pytest.mark.parametrize(
        "source", ["module", "tensordict", "detached"], ids=["module", "td", "detach"]
    )
    def test_load_state_dict_from_module_self_load(self, source):
        # #3439: loading a module's own state into TensorDict.from_module
        # leaves the parameters as they are: their versions do not move, and
        # a graph built before the load still backpropagates
        module = nn.Linear(3, 3)
        params = TensorDict.from_module(module)
        x = torch.randn(2, 3, requires_grad=True)
        out = (module(x) ** 2).sum()
        versions = [p._version for p in module.parameters()]
        if source == "module":
            state_dict = module.state_dict()
        elif source == "tensordict":
            state_dict = params.state_dict()
        else:
            state_dict = params.detach().state_dict()
        params.load_state_dict(state_dict)
        assert [p._version for p in module.parameters()] == versions
        out.backward()
        assert all(p.grad is not None for p in module.parameters())

    def test_load_state_dict_non_leaf_keeps_autograd(self):
        # #3439: an entry that requires grad but is not a leaf is still copied
        # into with autograd
        x = torch.ones(3, requires_grad=True)
        td = TensorDict(a=x * 2)
        v = torch.full((3,), 5.0, requires_grad=True)
        td.load_state_dict({"a": v})
        assert type(td["a"].grad_fn).__name__ == "CopyBackwards"
        td["a"].sum().backward()
        assert (v.grad == 1).all()

    def test_load_state_dict_from_module_assign(self):
        # #3439: assign=True still replaces the parameters
        src, m = nn.Linear(4, 3), nn.Linear(4, 3)
        td = TensorDict.from_module(m)
        sd = src.state_dict()
        td.load_state_dict(sd, assign=True)
        assert td["weight"] is sd["weight"]
        assert not torch.equal(m.weight, src.weight)

    def test_load_state_dict_from_module_bad_shape(self):
        # #3439: an incompatible shape still raises
        td = TensorDict.from_module(nn.Linear(4, 3))
        with pytest.raises(RuntimeError, match="Failed to update 'weight'"):
            td.load_state_dict({"weight": torch.zeros(5, 5), "bias": torch.zeros(3)})

    @pytest.mark.parametrize("locked", [False, True])
    def test_load_state_dict_from_module_without_params(self, locked):
        # #3590: the state dict of a module has a _metadata key, but no value,
        # for a submodule without parameters or buffers (ReLU, Dropout). The
        # load adds no empty entry for it, so a locked tensordict loads too.
        def make():
            return nn.Sequential(
                nn.Linear(3, 4), nn.ReLU(), nn.Sequential(nn.Dropout(), nn.Linear(4, 2))
            )

        src, m = make(), make()
        td = TensorDict.from_module(m)
        if locked:
            td.lock_()
        keys = set(td.keys(True))
        td.load_state_dict(src.state_dict())
        assert set(td.keys(True)) == keys
        for p, p_src in zip(m.parameters(), src.parameters()):
            assert torch.equal(p, p_src)
        assert torch.stack([td, TensorDict.from_module(make())]).batch_size == (2,)

    def test_load_state_dict_empty_nested_tensordict(self):
        # #3590: an empty nested tensordict of a tensordict's state dict has a
        # batch size in _metadata, and is still loaded
        src = TensorDict({"a": 0, "e": TensorDict(batch_size=[2])}, [])
        td = TensorDict().load_state_dict(src.state_dict(), strict=False)
        assert set(td.keys(True)) == {"a", "e"}
        assert td["e"].batch_size == (2,)

    def test_state_dict_flat_roundtrip(self):
        td = TensorDict({"a": 1, "b": {"c": 2, "d": {"e": 3}}}, [])
        sd = td.state_dict()
        assert set(sd.keys()) == {"a", "b.c", "b.d.e"}
        assert hasattr(sd, "_metadata")
        assert "" in sd._metadata
        assert "b" in sd._metadata
        assert "b.d" in sd._metadata
        td_zero = td.clone().zero_()
        td_zero.load_state_dict(sd)
        assert (td_zero == td).all()

    def test_state_dict_nested_roundtrip(self):
        td = TensorDict({"a": 1, "b": {"c": 2, "d": {"e": 3}}}, [])
        sd = td.state_dict(flatten=False)
        assert set(sd.keys()) == {"a", "b"}
        assert isinstance(sd["b"], dict)
        assert set(sd["b"].keys()) == {"c", "d"}
        td_zero = td.clone().zero_()
        td_zero.load_state_dict(sd)
        assert (td_zero == td).all()

    def test_state_dict_cross_format_loading(self):
        td = TensorDict({"a": 1, "b": {"c": 2}}, [])
        # Save flat, load with auto-detection
        sd_flat = td.state_dict(flatten=True)
        td_zero = td.clone().zero_()
        td_zero.load_state_dict(sd_flat)
        assert (td_zero == td).all()
        # Save nested, load with auto-detection
        sd_nested = td.state_dict(flatten=False)
        td_zero = td.clone().zero_()
        td_zero.load_state_dict(sd_nested)
        assert (td_zero == td).all()
        # Save flat, explicitly load as flat
        td_zero = td.clone().zero_()
        td_zero.load_state_dict(sd_flat, from_flatten=True)
        assert (td_zero == td).all()
        # Save nested, explicitly load as nested
        td_zero = td.clone().zero_()
        td_zero.load_state_dict(sd_nested, from_flatten=False)
        assert (td_zero == td).all()

    def test_state_dict_legacy_format(self):
        import collections

        legacy_sd = collections.OrderedDict()
        legacy_sd["a"] = torch.tensor(1)
        legacy_sd["__batch_size"] = torch.Size([])
        legacy_sd["__device"] = None
        td = TensorDict({"a": 0}, [])
        td.load_state_dict(legacy_sd)
        assert td["a"] == 1

    def test_state_dict_metadata_content(self):
        td = TensorDict(
            {"x": torch.randn(3), "sub": TensorDict({"y": torch.randn(3)}, [3])},
            [3],
        )
        sd = td.state_dict()
        assert sd._metadata[""]["batch_size"] == torch.Size([3])
        assert sd._metadata["sub"]["batch_size"] == torch.Size([3])

    def test_state_dict_keep_vars(self):
        t = torch.randn(3, requires_grad=True)
        td = TensorDict({"a": t}, [])
        sd_detached = td.state_dict(keep_vars=False)
        assert not sd_detached["a"].requires_grad
        sd_kept = td.state_dict(keep_vars=True)
        assert sd_kept["a"].requires_grad
        assert sd_kept["a"].data_ptr() == t.data_ptr()

    @pytest.mark.parametrize("flatten", [True, False])
    @pytest.mark.parametrize("keep_vars", [True, False])
    def test_state_dict_non_tensor_stack_warns(self, flatten, keep_vars):
        # #3721: state_dict() leaves out the values of a NonTensorStack, and
        # warns at the caller's line, once for each level that holds one,
        # that 0.17 stores them
        def make(texts):
            return TensorDict(
                obs=torch.arange(3.0),
                text=NonTensorStack(*texts),
                n=TensorDict(m={"u": NonTensorStack(*texts)}, batch_size=[3]),
                batch_size=[3],
            )

        src = make("abc")
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            sd = src.state_dict(flatten=flatten, keep_vars=keep_vars)
        # one warning for the top level, one for the level of ("n", "m")
        assert [type(w.message) for w in record] == [FutureWarning, FutureWarning]
        for w in record:
            assert w.filename == __file__
            assert "Starting with TensorDict 0.17, the default will change to" in str(
                w.message
            )
        with pytest.warns(FutureWarning, match="leaves out the values"):
            src.state_dict(flatten=flatten, keep_vars=keep_vars)
        # The result is unchanged: the strings are not in the state dict
        if flatten:
            assert list(sd.keys()) == ["obs"]
            assert set(sd._metadata) == {"", "text", "n", "n.m", "n.m.u"}
            assert "_non_tensor" not in sd._metadata["text"]
        else:
            assert list(sd.keys()) == ["obs", "text", "n"]
            assert list(sd["text"].keys()) == []
        dst = make("xyz")
        dst.load_state_dict(sd)
        assert dst["obs"].tolist() == [0.0, 1.0, 2.0]
        assert dst.get("text").tolist() == ["x", "y", "z"]
        assert dst.get(("n", "m", "u")).tolist() == ["x", "y", "z"]

    @pytest.mark.parametrize(
        "make",
        [
            lambda: TensorDict(
                a=torch.zeros(3), b={"c": torch.ones(3)}, batch_size=[3]
            ),
            lambda: TensorDict(a=torch.zeros(3), text="one", batch_size=[3]),
            lambda: TensorDict(n={"text": NonTensorData("one")}, batch_size=[]),
            lambda: TensorDict(m=MetaData("x", batch_size=[3]), batch_size=[3]),
            lambda: TensorDict(text=NonTensorStack("a", "b"), batch_size=[2]).exclude(
                "text"
            ),
        ],
    )
    @pytest.mark.parametrize("flatten", [True, False])
    def test_state_dict_non_tensor_stack_no_warning(self, make, flatten):
        # #3721: a state dict without a NonTensorStack entry keeps its result
        # in 0.17, and does not warn
        td = make()
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            td.state_dict(flatten=flatten)

    def test_state_dict_non_tensor_stack_raise_does_not_warn(self):
        # #3721: a state_dict() call that raises does not warn, and the
        # next call warns again
        td = TensorDict(
            {
                "a.b": torch.zeros(3),
                "a": {"b": torch.zeros(3)},
                "text": NonTensorStack("a", "b", "c"),
            },
            batch_size=[3],
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            with pytest.raises(KeyError, match="collide"):
                td.state_dict()
        with pytest.warns(FutureWarning, match="leaves out the values"):
            td.state_dict(flatten=False)

    def test_state_dict_non_tensor_stack_017_spellings(self, tmp_path):
        # #3721: the ways that the warning names to keep the values run
        # without a warning and give the strings back
        src = TensorDict(
            obs=torch.arange(3.0), text=NonTensorStack("a", "b", "c"), batch_size=[3]
        )
        dst = TensorDict(
            obs=torch.zeros(3), text=NonTensorStack("x", "y", "z"), batch_size=[3]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            src.memmap(tmp_path / "saved")
            back = TensorDict.load_memmap(tmp_path / "saved")
            state = src.exclude("text").state_dict()
            texts = src.get("text").tolist()
            dst.load_state_dict(state, strict=False)
            dst.set("text", texts)
        assert back.get("text").tolist() == ["a", "b", "c"]
        assert dst["obs"].tolist() == [0.0, 1.0, 2.0]
        assert dst.get("text").tolist() == ["a", "b", "c"]

    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize("kind", ["leaf", "metadata", "non_tensor", "empty"])
    def test_state_dict_flat_collision(self, reverse, kind):
        # A dotted key and a nested key with the same flat key: one value,
        # metadata entry or non-tensor payload was lost (#3133)
        if kind == "leaf":
            items = [("a.b", torch.tensor(11)), ("a", {"b": torch.tensor(22)})]
        elif kind == "non_tensor":
            items = [("a.b", NonTensorData("x")), ("a", {"b": NonTensorData("y")})]
        else:
            left = {} if kind == "empty" else {"x": torch.ones(2)}
            right = {} if kind == "empty" else {"y": torch.ones(3)}
            items = [
                ("a.b", TensorDict(left, [2])),
                ("a", {"b": TensorDict(right, [3])}),
            ]
        if reverse:
            items.reverse()
        td = TensorDict(dict(items), [])
        with pytest.raises(KeyError, match="collide.*flatten=False"):
            td.state_dict()
        with pytest.raises(KeyError, match="collide.*flatten=False"):
            TensorDict({"model": td}, []).state_dict(prefix="m.")
        nested = td.state_dict(flatten=False)
        restored = td.clone()
        if kind == "leaf":
            restored.zero_()
        restored.load_state_dict(nested, from_flatten=False)
        assert (restored == td).all()
        if kind in ("metadata", "empty"):
            assert restored["a.b"].batch_size == torch.Size([2])
            assert restored["a", "b"].batch_size == torch.Size([3])

    def test_state_dict_flat_collision_empty_key(self):
        # The level "" gets the _metadata key of its parent when the prefix
        # does not end with "."
        td = TensorDict({"": TensorDict({}, [2])}, [])
        with pytest.raises(KeyError, match="collide.*flatten=False"):
            td.state_dict()
        sd = td.state_dict(prefix="model.")
        assert list(sd._metadata) == ["model", "model."]
        # A "" key that is a leaf, or under another key, collides with nothing
        sd = TensorDict({"": 1, "a": {"": {"x": 2}}}, []).state_dict()
        assert list(sd) == ["", "a..x"]
        # A "" level and a key that starts with "." have the same entries
        td = TensorDict({"": {"x": 1}, ".x": 2}, [])
        with pytest.raises(KeyError, match="collide.*flatten=False"):
            td.state_dict(prefix="model.")

    def test_state_dict_flat_collision_nested_dotted_keys(self):
        td = TensorDict({"a.b": {"c": 1}, "a.b.c": 2}, [])
        with pytest.raises(KeyError, match="collide.*flatten=False"):
            td.state_dict()

    def test_state_dict_flat_dotted_keys(self):
        # Dotted keys that collide with nothing are written as before
        td = TensorDict({"a.b": 1, "a": {"c": 2, "b": {"x": 3}}, "a.d": {}}, [])
        sd = td.state_dict()
        assert list(sd) == ["a.b", "a.c", "a.b.x"]
        assert list(sd._metadata) == ["", "a", "a.b", "a.d"]
        td = TensorDict({"layer.weight": torch.tensor(11.0, requires_grad=True)}, [])
        destination = OrderedDict({"model.layer.weight": torch.tensor(0), "other": 9})
        destination._metadata = OrderedDict({"other": {"batch_size": torch.Size([5])}})
        result = td.state_dict(destination=destination, prefix="model.", keep_vars=True)
        assert result is destination
        assert result["model.layer.weight"] is td["layer.weight"]
        assert result["other"] == 9
        assert result._metadata["other"]["batch_size"] == torch.Size([5])
        assert result._metadata["model"]["batch_size"] == torch.Size([])

    @pytest.mark.parametrize("wrap", [False, True])
    def test_state_dict_flat_collision_tensorclass(self, wrap):
        @tensorclass
        class Checkpoint:
            state: TensorDict
            label: str

        checkpoint = Checkpoint(
            state=TensorDict({"a.b": 11, "a": {"b": 22}}, []),
            label="checkpoint",
            batch_size=[],
        )
        value = TensorDict({"checkpoint": checkpoint}, []) if wrap else checkpoint
        with pytest.raises(KeyError, match="collide.*flatten=False"):
            value.state_dict()
        nested = value.state_dict(flatten=False)
        restored = value.clone()
        restored.load_state_dict(nested, from_flatten=False)
        checkpoint = restored["checkpoint"] if wrap else restored
        assert checkpoint.label == "checkpoint"
        assert checkpoint.state["a.b"] == 11
        assert checkpoint.state["a", "b"] == 22
        # A tensor field collides with a dotted key, but a non-tensor field is
        # stored in the _metadata of its tensorclass and collides with nothing
        checkpoint = Checkpoint(state=TensorDict(), label="x", batch_size=[])
        # #3331: two empty levels with the same metadata lose nothing
        td = TensorDict({"c": checkpoint, "c.state": {}}, [])
        sd = td.state_dict()
        assert list(sd) == []
        assert td.clone().load_state_dict(sd)["c"].label == "x"
        sd = TensorDict({"c.label": {}, "c": checkpoint}, []).state_dict()
        assert set(sd._metadata) == {"", "c.label", "c", "c.state"}

    @pytest.mark.parametrize("collide", [False, True])
    def test_state_dict_flat_collision_lazy_stack(self, collide):
        nested = {"b": torch.ones(3)} if collide else {"c": torch.ones(3)}
        td = TensorDict({"a.b": torch.zeros(3), "a": nested, "e": torch.ones(3)}, [3])
        td = lazy_stack([td[0], td[1]])
        if collide:
            with pytest.raises(KeyError, match="collide.*flatten=False"):
                td.state_dict()
            return
        # The check reads keys only: it stacks no leaf
        counts = []
        for flatten in (True, False):
            with mock.patch.object(torch, "stack", wraps=torch.stack) as stack:
                td.state_dict(flatten=flatten)
            counts.append(stack.call_count)
        assert counts == [3, 3]

    @pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
    @pytest.mark.parametrize("collide", [False, True])
    def test_state_dict_flat_collision_h5(self, collide, tmp_path):
        nested = {"b": torch.ones(3)} if collide else {"c": torch.ones(3)}
        td = TensorDict({"a.b": torch.zeros(3), "a": nested, "e": torch.ones(3)}, [3])
        td = PersistentTensorDict.from_dict(td, filename=tmp_path / "td.h5")
        if collide:
            with pytest.raises(KeyError, match="collide.*flatten=False"):
                td.state_dict()
            return
        # The check reads keys only: it reads no array
        backend = type(td._backend)
        counts = []
        for flatten in (True, False):
            with mock.patch.object(
                backend, "read_full", autospec=True, side_effect=backend.read_full
            ) as read_full:
                td.state_dict(flatten=flatten)
            counts.append(read_full.call_count)
        assert counts == [3, 3]

    # #3331
    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize("nested", [{}, {"c": {}}], ids=["empty", "nested_empty"])
    def test_state_dict_flat_collision_empty_levels(self, reverse, nested):
        # Two levels without values and with the same metadata write the same
        # flat state dict: no value is lost
        items = [("a.b", {}), ("a", {"b": nested})]
        if reverse:
            items.reverse()
        td = TensorDict(dict(items), [])
        sd = td.state_dict()
        assert list(sd) == []
        expected = {"", "a.b", "a"} | ({"a.b.c"} if nested else set())
        assert set(sd._metadata) == expected
        restored = td.clone().load_state_dict(sd)
        assert set(restored.keys(True)) == set(td.keys(True))
        nested_sd = td.state_dict(flatten=False)
        assert list(nested_sd) == [key for key, _ in items]
        assert list(nested_sd["a"]["b"]) == list(nested)
        restored = td.clone().load_state_dict(nested_sd, from_flatten=False)
        assert set(restored.keys(True)) == set(td.keys(True))

    # #3331
    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize("kind", ["leaf", "level_with_leaves"])
    def test_state_dict_flat_collision_with_value(self, reverse, kind):
        # A collision still raises when an entry writes a value, even an equal
        # one: loading the state dict back would restore one key only
        if kind == "leaf":
            items = [("a.b", torch.tensor(1)), ("a", {"b": torch.tensor(1)})]
        else:
            items = [("a.b", {}), ("a", {"b": {"x": torch.tensor(1)}})]
        if reverse:
            items.reverse()
        td = TensorDict(dict(items), [])
        with pytest.raises(KeyError, match="collide.*flatten=False"):
            td.state_dict()

    @staticmethod
    def _lazy_stack_of_h5(tmp_path):
        td = TensorDict(
            {"a.b": torch.zeros(3), "a": {"c": torch.ones(3)}, "e": torch.ones(3)}, [3]
        )
        return lazy_stack(
            [
                PersistentTensorDict.from_dict(td, filename=tmp_path / f"td{i}.h5")
                for i in range(2)
            ]
        )

    @pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
    def test_state_dict_flat_dotted_key_lazy_stack_h5_reads(self, tmp_path):
        # A lazy stack of HDF5 files with a dotted key: the collision check
        # read whole datasets, 11 reads for a flat state dict against 6 for a
        # nested one (#3204, reported by @akshitkhokhani on #3200)
        td = self._lazy_stack_of_h5(tmp_path)
        backend = type(td.tensordicts[0]._backend)
        counts = []
        for flatten in (True, False):
            with mock.patch.object(
                backend, "read_full", autospec=True, side_effect=backend.read_full
            ) as read_full:
                td.state_dict(flatten=flatten)
            counts.append(read_full.call_count)
        assert counts == [6, 6]

    @pytest.mark.parametrize(
        "make_td",
        [
            lambda: TensorDict(
                a=torch.randn(3, 4),
                b={"c": torch.zeros(3, dtype=torch.int64)},
                batch_size=[3],
            ),
            lambda: TensorDict(
                a=torch.randn(3), b={"c": torch.zeros(3)}, batch_size=[3]
            ).lock_(),
            lambda: TensorDict(
                a=torch.randn(3, 4), batch_size=[3, 4], names=["x", "y"]
            ),
            lambda: TensorDict(
                a=torch.randn(3), b={"c": "text"}, batch_size=[3]
            ).consolidate(),
            lambda: lazy_stack(
                [TensorDict(a=torch.randn(3)), TensorDict(a=torch.randn(4))]
            ),
            lambda: TensorDict(
                s="text",
                i=NonTensorData(1),
                l=NonTensorData([1, "a"]),
                d=NonTensorData({"k": 0.5}),
            ),
            lambda: TensorDict(
                a=torch.zeros(2), s=NonTensorStack("x", "y"), batch_size=[2]
            ),
        ],
        ids=[
            "nested",
            "locked",
            "named",
            "consolidated",
            "lazy_stack",
            "non_tensor",
            "non_tensor_stack",
        ],
    )
    def test_torch_load_weights_only(self, make_td, tmpdir):
        td = make_td()
        filename = Path(tmpdir) / "td.pt"
        torch.save(td, filename)
        td_load = torch.load(filename, weights_only=True)
        assert type(td_load) is type(td)
        assert td_load.batch_size == td.batch_size
        assert td_load.names == td.names
        assert (td_load == td).all()

    @pytest.mark.parametrize("inside", [False, True])
    def test_torch_load_weights_only_with_block(self, inside, tmpdir):
        # #3578: the save of a tensordict that is, or has been, the subject of
        # a with block does not hold the records of its blocks (a deque, which
        # weights_only=True does not load).
        td = TensorDict(a=torch.arange(3.0), batch_size=[3]).lock_()
        filename = Path(tmpdir) / "td.pt"
        with td.unlock_():
            td["b"] = torch.ones(3)
            if inside:
                torch.save(td, filename)
        if not inside:
            torch.save(td, filename)
        td_load = torch.load(filename, weights_only=True)
        assert type(td_load) is TensorDict
        assert td_load.is_locked is not inside
        assert (td_load == td).all()

    @pytest.mark.parametrize(
        "method,kwargs",
        [
            ("max", {"dim": 0}),
            ("min", {"dim": 0}),
            ("cummax", {"dim": 0}),
            ("cummin", {"dim": 0}),
            ("cummax", {"dim": 0, "reduce": True}),
        ],
    )
    @pytest.mark.parametrize("non_tensor", [False, True])
    def test_torch_load_weights_only_return_types(
        self, method, kwargs, non_tensor, tmpdir
    ):
        # tensordict allowlists the torch.return_types of these reductions
        if non_tensor:
            if kwargs.get("reduce"):
                pytest.skip("reduce=True needs tensor leaves")
            td = NonTensorData("text", batch_size=[3])
        else:
            td = TensorDict(a=torch.randn(3, 4), batch_size=[3])
        result = getattr(td, method)(**kwargs)
        filename = Path(tmpdir) / "result.pt"
        torch.save(result, filename)
        result_load = torch.load(filename, weights_only=True)
        assert type(result_load) is type(result)
        for value, value_load in zip(result, result_load):
            assert type(value_load) is type(value)
            assert (value_load == value).all()

    @pytest.mark.parametrize(
        "payload", [np.zeros(2), DummyPicklableClass(0)], ids=["numpy", "custom_class"]
    )
    def test_torch_load_weights_only_unlisted_payload(self, payload, tmpdir):
        # tensordict only allowlists its own classes: loading stops at the
        # payload's class, which the user has to allowlist.
        td = TensorDict(a=torch.zeros(3), s=NonTensorData(payload), batch_size=[3])
        filename = Path(tmpdir) / "td.pt"
        torch.save(td, filename)
        module = re.escape(type(payload).__module__)
        with pytest.raises(
            pickle.UnpicklingError, match=f"Unsupported global: GLOBAL {module}"
        ):
            torch.load(filename, weights_only=True)

    def test_make_memmap(self, tmpdir):
        td = TensorDict()
        td.memmap_(tmpdir)
        mmap = td.make_memmap("a", shape=[3, 4], dtype=torch.float32)
        mmap.fill_(1)
        assert td.is_memmap()
        mmap = td.make_memmap(("b", "c"), shape=[5, 6], dtype=torch.float32)
        mmap.fill_(1)
        assert td.is_memmap()

        assert td.is_locked
        assert td["b"].is_locked

        td_load = TensorDict.load_memmap(tmpdir).memmap_()
        assert td_load.saved_path is not None
        assert (td == td_load).all()
        assert (td_load == 1).all()

        with pytest.raises(
            RuntimeError, match="already exists within the target tensordict"
        ):
            td.make_memmap(("b", "c"), shape=[5, 6], dtype=torch.float32)

        # test update
        mmap = td.make_memmap(("e", "f"), shape=torch.tensor([[1, 2], [1, 3]]))
        td_load.memmap_refresh_()
        assert td_load["e", "f"].is_nested

    def test_make_memmap_from_storage(self, tmpdir):
        td_base = TensorDict(
            {"a": torch.zeros((3, 4)), ("b", "c"): torch.zeros((5, 6))}
        ).memmap_(tmpdir)

        td = TensorDict()
        td.memmap_(tmpdir)
        td.make_memmap_from_storage(
            "a", td_base["a"].untyped_storage(), shape=[3, 4], dtype=torch.float32
        )
        assert td.is_memmap()
        td.make_memmap_from_storage(
            ("b", "c"),
            td_base["b", "c"].untyped_storage(),
            shape=[5, 6],
            dtype=torch.float32,
        )
        assert td.is_memmap()
        assert (td == 0).all()

        assert td.is_locked
        assert td["b"].is_locked

        # the entries pickle by the files of td_base
        td_pickle = pickle.loads(pickle.dumps(td))
        assert td_pickle["b", "c"].filename == td_base["b", "c"].filename
        assert (td_pickle == td).all()

        td_load = TensorDict.load_memmap(tmpdir).memmap_()
        assert td_load.saved_path is not None
        assert (td == td_load).all()
        assert (td_load == 0).all()

        with pytest.raises(
            RuntimeError, match="Providing a storage with an associated filename"
        ):
            another_d = MemoryMappedTensor.ones(
                [5, 6], filename=Path(tmpdir) / "another_d.memmap"
            )
            td.make_memmap_from_storage(
                ("b", "d"),
                another_d.untyped_storage(),
                shape=[5, 6],
                dtype=torch.float32,
            )

    def test_make_memmap_from_storage_no_file_warns(self, tmpdir):
        # #2952: load_memmap and memmap_refresh_ drop an entry made from a
        # storage without a file in a tensordict with a directory.
        td_base = TensorDict({"a": torch.zeros(3)}).memmap_(Path(tmpdir) / "base")
        td = TensorDict().memmap_(Path(tmpdir) / "base")
        src = torch.arange(4.0)
        with pytest.warns(FutureWarning, match="TensorDict 0.17, the default"):
            entry = td.make_memmap_from_storage(
                "b", src.untyped_storage(), shape=[4], dtype=torch.float32
            )
        # The entry still shares the storage of the caller.
        src[0] = 10
        assert entry[0] == 10
        assert td["b"][0] == 10
        with pytest.warns(FutureWarning, match="make_memmap_from_tensor"):
            td.make_memmap_from_storage(
                ("n", "c"), torch.ones(2).untyped_storage(), shape=[2]
            )

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            # A storage with the file of the entry, an empty storage, and a
            # tensordict without a directory keep working in 0.17.
            td.make_memmap_from_storage(
                "a", td_base["a"].untyped_storage(), shape=[3], dtype=torch.float32
            )
            td.make_memmap_from_storage(
                "e", torch.empty(0).untyped_storage(), shape=[0]
            )
            TensorDict().memmap_().make_memmap_from_storage(
                "a", torch.ones(2).untyped_storage(), shape=[2]
            )
        assert not [w for w in record if issubclass(w.category, FutureWarning)]
        td_load = TensorDict.load_memmap(Path(tmpdir) / "base")
        assert set(td_load.keys(True, True)) == {"a", "e"}

    def test_make_memmap_from_tensor(self, tmpdir):
        td = TensorDict()
        td.memmap_(tmpdir)
        a = torch.ones((3, 4))
        td.make_memmap_from_tensor("a", a)
        assert td.is_memmap()
        c = torch.ones((5, 6))
        td.make_memmap_from_tensor(("b", "c"), c)
        assert td.is_memmap()
        assert (td == 1).all()

        assert td.is_locked
        assert td["b"].is_locked

        td_load = TensorDict.load_memmap(tmpdir).memmap_()
        assert td_load.saved_path is not None
        assert (td == td_load).all()
        assert (td_load == 1).all()

        # Should work too if the tensor is memmap
        d = MemoryMappedTensor.ones(
            1, 2, filename=tmpdir + "/some_random_tensor.memmap"
        )
        d_copy = td.make_memmap_from_tensor("d", d)
        assert d_copy.untyped_storage().data_ptr() != d.untyped_storage().data_ptr()
        assert (d_copy == 1).all()

        # test update
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            td.make_memmap_from_tensor(
                ("e", "f"),
                torch.nested.nested_tensor([torch.zeros((1, 2)), torch.zeros((1, 3))]),
            )
        td_load.memmap_refresh_()
        assert td_load["e", "f"].is_nested

    @pytest.mark.parametrize("device", get_available_devices())
    def test_mask_td(self, device):
        torch.manual_seed(1)
        d = {
            "key1": torch.randn(4, 5, 6, device=device),
            "key2": torch.randn(4, 5, 10, device=device),
        }
        mask = torch.zeros(4, 5, dtype=torch.bool, device=device).bernoulli_()
        td = TensorDict(batch_size=(4, 5), source=d)

        td_masked = torch.masked_select(td, mask)
        assert len(td_masked.get("key1")) == td_masked.shape[0]

    @pytest.mark.parametrize("device", get_available_devices())
    def test_memmap_as_tensor(self, device):
        td = TensorDict(
            {"a": torch.randn(3, 4), "b": {"c": torch.randn(3, 4)}},
            [3, 4],
            device="cpu",
        )
        td_memmap = td.clone().memmap_()
        assert (td == td_memmap).all()

        assert (td == td_memmap.apply(lambda x: x.clone())).all()
        if device.type == "cuda":
            td = td.pin_memory()
            td_memmap = td.clone().memmap_()
            td_memmap_pm = td_memmap.apply(lambda x: x.clone()).pin_memory()
            assert (td.pin_memory().to(device) == td_memmap_pm.to(device)).all()

    def test_lazy_stack_tc_weird_case(self):

        class MyClass(TensorClass["nocast"]):
            a: torch.Tensor
            b: torch.Tensor

        td = TensorDict(
            x=MyClass(a=torch.randn(2, 3), b=torch.randn(2, 3), batch_size=(2, 3)),
            batch_size=(2, 3),
        )
        td = lazy_stack(list(td.unbind(0)), 0)
        td2 = TensorDict(
            x=MyClass(a=torch.randn(2, 4), b=torch.randn(2, 4), batch_size=(2, 4)),
            batch_size=(2, 4),
        )
        td2 = lazy_stack(list(td2.unbind(1)), 1)

        assert TensorDict.maybe_dense_stack([td, td2], 0).batch_size == (2, 2, -1)
        assert TensorDict.maybe_dense_stack([td, td2], 1).batch_size == (2, 2, -1)
        assert TensorDict.maybe_dense_stack([td, td2], 2).batch_size == (2, -1, 2)

    def test_load_custom_artifact(self):
        # Build the TD using this
        # td = TensorDict(
        #     {
        #         "nested": {
        #             "int64": [[1], [2]],
        #             "string": ["a string!"],
        #             "bfloat16": torch.ones(2, 1, dtype=torch.bfloat16),
        #         }
        #     },
        #     batch_size=[2, 1],
        #     names=["batch", "time"],
        # ).memmap(f"{Path(__file__).parent.parent}/artifacts/mmap_example/")

        td = TensorDict.load(f"{Path(__file__).parent.parent}/artifacts/mmap_example/")
        assert td.shape == (2, 1)
        # assert td.names == ("batch", "time")
        assert (td["nested", "int64"] == torch.tensor([[1], [2]])).all()
        assert td["nested", "int64"].dtype == torch.int64
        assert td["nested", "string"] == ["a string!"]
        assert (
            td["nested", "bfloat16"] == torch.ones(2, 1, dtype=torch.bfloat16)
        ).all()
        assert td["nested", "bfloat16"].dtype == torch.bfloat16
        td_nested = TensorDict.load(
            f"{Path(__file__).parent.parent}/artifacts/mmap_example/nested"
        )
        assert (td_nested == td["nested"]).all()

    @pytest.mark.parametrize("method", ["share_memory", "memmap"])
    def test_memory_lock(self, method):
        torch.manual_seed(1)
        td = TensorDict({"a": torch.randn(4, 5)}, batch_size=(4, 5))

        # lock=True
        if method == "share_memory":
            td.share_memory_()
        elif method == "memmap":
            td.memmap_()
        else:
            raise NotImplementedError

        td.set("a", torch.randn(4, 5), inplace=True, non_blocking=False)
        td.set_("a", torch.randn(4, 5))  # No exception because set_ ignores the lock

        with pytest.raises(RuntimeError, match="Cannot modify locked TensorDict"):
            td.set("a", torch.randn(4, 5))

        with pytest.raises(RuntimeError, match="Cannot modify locked TensorDict"):
            td.set("b", torch.randn(4, 5))

        with pytest.raises(RuntimeError, match="Cannot modify locked TensorDict"):
            td.set("b", torch.randn(4, 5), inplace=True, non_blocking=False)

    def test_mixin_method_annotations(self):
        # The mixins under tensordict/_base/ import TensorDictBase for type
        # checking only. Annotations that name it must still resolve at run
        # time, as they did when these methods were defined in tensordict.base.
        unresolved = {}
        for mixin in tensordict_base._TENSORDICTBASE_MIXINS:
            for name, attr in vars(mixin).items():
                func = getattr(attr, "__func__", attr)
                if name.startswith("_") or not inspect.isfunction(func):
                    continue
                try:
                    get_type_hints(func)
                except NameError as err:
                    if err.name in vars(tensordict_base):
                        unresolved[name] = err.name
                except TypeError:
                    # Annotations such as "str" | None fail for other reasons.
                    pass
        assert not unresolved, unresolved

    @pytest.mark.parametrize("dist_of_callables", [False, True])
    def test_merge_tensordicts(self, dist_of_callables):
        td0 = TensorDict({"a": {"b0": 0}, "c": {"d": {"e": 0}}, "common": 0})
        td1 = TensorDict({"a": {"b1": 1}, "f": {"g": {"h": 1}}, "common": 1})
        td2 = TensorDict({"a": {"b2": 2}, "f": {"g": {"h": 2}}, "common": 2})
        caller = lambda *v: torch.stack(list(v))
        if dist_of_callables:
            caller = {"common": caller}
        td = merge_tensordicts(td0, td1, td2, callback_exist=caller)
        assert td["a", "b0"] == 0
        assert td["a", "b1"] == 1
        assert td["a", "b2"] == 2
        assert (td["common"] == torch.arange(3)).all()
        assert td["c", "d", "e"] == 0
        assert td["f", "g", "h"] == 1

    def test_merge_tensordicts_non_tensor(self):
        # The non-tensor entries of every tensordict are kept, and the first
        # one wins, as for tensors.
        td0 = TensorDict(a=torch.zeros(()), s="s0", sub=TensorDict(u="u0"))
        td1 = TensorDict(
            b=torch.ones(()),
            s="s1",
            t="t1",
            sub=TensorDict(u="u1", v="v1"),
            nested=TensorDict(w="w1"),
        )
        td2 = TensorDict(t="t2", x="x2")
        td = merge_tensordicts(td0, td1, td2)
        assert set(td.keys(True, True, is_leaf=is_leaf_nontensor)) == {
            "a",
            "b",
            "s",
            "t",
            "x",
            ("sub", "u"),
            ("sub", "v"),
            ("nested", "w"),
        }
        assert td["s"] == "s0"
        assert td["t"] == "t1"
        assert td["x"] == "x2"
        assert td["sub", "u"] == "u0"
        assert td["sub", "v"] == "v1"
        assert td["nested", "w"] == "w1"
        # td0["sub"] has no tensor: the entries merged into it stay out of td0
        assert set(td0["sub"].keys()) == {"u"}
        # A sub-tensordict of an earlier tensordict stays
        td = merge_tensordicts(
            TensorDict(k=TensorDict(x=torch.zeros(()))), TensorDict(k="k1")
        )
        assert td["k", "x"] == 0
        # Stacks of non-tensor data, also from a lazy stack
        td0 = TensorDict(a=torch.zeros(2), batch_size=[2])
        td1 = TensorDict(s=NonTensorStack("x", "y"), batch_size=[2])
        td = merge_tensordicts(td0, td1)
        assert td.get("s").tolist() == ["x", "y"]
        td = merge_tensordicts(td0, lazy_stack([TensorDict(s="x"), TensorDict(s="y")]))
        assert td.get("s").tolist() == ["x", "y"]
        # A value that out cannot take is left out, as before
        td = merge_tensordicts(
            TensorDict(a=torch.zeros(2, 3), batch_size=[2, 3]),
            TensorDict(s=NonTensorStack("x", "y"), batch_size=[2]),
        )
        assert "s" not in td.keys()

    @pytest.mark.parametrize("lock", [False, True])
    def test_merge_tensordicts_keeps_inputs(self, lock):
        # #4096: the entries of the other tensordicts were written into the
        # nested tensordicts of the first one that have no tensors
        td0 = TensorDict(
            a=torch.ones(2),
            info=TensorDict(n=TensorDict(batch_size=[2]), batch_size=[2]),
            batch_size=[2],
        )
        td1 = TensorDict(
            info=TensorDict(
                x=torch.ones(2),
                s="s",
                n=TensorDict(y=torch.zeros(2), t="t", batch_size=[2]),
                batch_size=[2],
            ),
            batch_size=[2],
        )
        if lock:
            td0.lock_()
        keys = [list(td.keys(True)) for td in (td0, td1)]
        td = merge_tensordicts(td0, td1)
        assert [list(td.keys(True)) for td in (td0, td1)] == keys
        assert set(td.keys(True, True, is_leaf=is_leaf_nontensor)) == {
            "a",
            ("info", "x"),
            ("info", "s"),
            ("info", "n", "y"),
            ("info", "n", "t"),
        }

    def test_no_batch_size(self):
        td = TensorDict({"a": torch.zeros(3, 4)})
        assert td.batch_size == torch.Size([])

    def test_non_blocking(self):
        if torch.cuda.is_available():
            device = "cuda"
        # elif torch.backends.mps.is_available():
        #     device = "mps"
        elif is_npu_available():
            device = "npu"
        else:
            pytest.skip("No device found")
        for _ in range(10):
            td = TensorDict(
                {str(i): torch.ones((10,), device=device) for i in range(5)},
                [10],
                non_blocking=False,
                device="cpu",
            )
            assert (td == 1).all()
        for _ in range(10):
            assert not tensordict_base._device_recorder.marked
            assert not tensordict_base._device_recorder.has_transfer()
            td = TensorDict(
                {str(i): torch.ones((10,), device=device) for i in range(5)},
                [10],
                device="cpu",
            )
            assert (td == 1).all()
        # This is too flaky
        # with pytest.raises(AssertionError):
        #     for _ in range(10):
        #         td = TensorDict(
        #             {str(i): torch.ones((10,), device=device) for i in range(5)},
        #             [10],
        #             non_blocking=True,
        #             device="cpu",
        #         )
        #         assert (td == 1).all()
        for _ in range(10):
            td = TensorDict(
                {str(i): torch.ones((10,), device="cpu") for i in range(5)},
                [10],
                non_blocking=False,
                device="cpu",
            )
            assert (td.to(device, non_blocking=False) == 1).all()
        for _ in range(10):
            td = TensorDict(
                {str(i): torch.ones((10,), device=device) for i in range(5)},
                [10],
                non_blocking=False,
                device=device,
            )
            assert (td.to("cpu", non_blocking=False) == 1).all()
        for _ in range(10):
            td = TensorDict(
                {str(i): torch.ones((10,), device="cpu") for i in range(5)},
                [10],
                device="cpu",
            )
            assert (td.to(device, non_blocking=False) == 1).all()
        for _ in range(10):
            td = TensorDict(
                {str(i): torch.ones((10,), device=device) for i in range(5)},
                [10],
                device=device,
            )
            assert (td.to("cpu", non_blocking=False) == 1).all()

    def test_non_blocking_single_sync(self, _path_td_sync):
        """Tests that we sync at most once in TensorDict creation."""
        global _SYNC_COUNTER
        _SYNC_COUNTER = 0
        # If everything is on cpu, there should be no sync
        td_dict = {
            "a": torch.randn((), device="cpu"),
            ("b", "c"): torch.randn((), device="cpu"),
            "d": {"e": {"f": torch.randn((), device="cpu")}},
        }
        TensorDict(td_dict, device="cpu")
        assert _SYNC_COUNTER == 0

        # if torch.backends.mps.is_available():
        #     device = "mps"
        if torch.cuda.is_available():
            device = "cuda"
        elif is_npu_available():
            device = "npu"
        else:
            device = None
        if device is not None:
            _SYNC_COUNTER = 0
            # If everything is on device, there should be no sync
            td_dict = {
                "a": torch.randn((), device=device),
                ("b", "c"): torch.randn((), device=device),
                "d": {"e": {"f": torch.randn((), device=device)}},
            }
            TensorDict(td_dict, device=device)
            assert _SYNC_COUNTER == 0

            # if sending to cuda, there should be no sync
            _SYNC_COUNTER = 0
            td_dict = {
                "a": torch.randn((), device="cpu"),
                ("b", "c"): torch.randn((), device="cpu"),
                "d": {"e": {"f": torch.randn((), device="cpu")}},
            }
            TensorDict(td_dict, device=device)
            if device == "cuda":
                assert _SYNC_COUNTER == 0
            else:
                assert _SYNC_COUNTER == 1

            # if receiving on CPU from device, there must be a sync
            _SYNC_COUNTER = 0
            td_dict = {
                "a": torch.randn((), device=device),
                ("b", "c"): torch.randn((), device=device),
                "d": {"e": {"f": torch.randn((), device=device)}},
            }
            TensorDict(td_dict, device="cpu")
            assert _SYNC_COUNTER == 1

            # if non-blocking is True, there should be no sync
            _SYNC_COUNTER = 0
            td_dict = {
                "a": torch.randn((), device="cpu"),
                ("b", "c"): torch.randn((), device="cpu"),
                "d": {"e": {"f": torch.randn((), device="cpu")}},
            }
            TensorDict(td_dict, device=device, non_blocking=True)
            assert _SYNC_COUNTER == 0
            _SYNC_COUNTER = 0
            td_dict = {
                "a": torch.randn((), device=device),
                ("b", "c"): torch.randn((), device=device),
                "d": {"e": {"f": torch.randn((), device=device)}},
            }
            TensorDict(td_dict, device="cpu", non_blocking=False)
            assert _SYNC_COUNTER == 0

            # if non-blocking is False, there should be no sync (not needed)
            _SYNC_COUNTER = 0
            td_dict = {
                "a": torch.randn((), device="cpu"),
                ("b", "c"): torch.randn((), device="cpu"),
                "d": {"e": {"f": torch.randn((), device="cpu")}},
            }
            TensorDict(td_dict, device=device, non_blocking=False)
            assert _SYNC_COUNTER == 0
            _SYNC_COUNTER = 0
            td_dict = {
                "a": torch.randn((), device=device),
                ("b", "c"): torch.randn((), device=device),
                "d": {"e": {"f": torch.randn((), device=device)}},
            }
            TensorDict(td_dict, device="cpu", non_blocking=False)
            assert _SYNC_COUNTER == 0

    def test_to_cpu_syncs_only_from_device(self, _path_td_sync):
        """to("cpu") syncs only if a leaf comes from another device (#2607)."""

        def make(nested_device="cpu"):
            return TensorDict(
                a=torch.randn(3),
                b=TensorDict(c=torch.randn(3, device=nested_device), batch_size=[3]),
                batch_size=[3],
            )

        def count_syncs(td, *args, **kwargs):
            global _SYNC_COUNTER
            _SYNC_COUNTER = 0
            td.to(*args, **kwargs)
            return _SYNC_COUNTER

        # Every leaf is on the CPU: nothing to wait for
        for td in (make(), make().lock_()):
            assert count_syncs(td, "cpu") == 0
            assert count_syncs(td, "cpu", torch.float64) == 0
        if torch.cuda.is_available():
            assert count_syncs(make(), "cpu", non_blocking_pin=True) == 0
            # One leaf comes from the GPU: the copies must be awaited, once
            for td in (make("cuda"), make("cuda").lock_()):
                assert count_syncs(td, "cpu") == 1
                assert count_syncs(td, "cpu", torch.float64) == 1
                assert count_syncs(td, "cpu", non_blocking=True) == 0
                assert count_syncs(td, "cpu", non_blocking=False) == 0

    def test_device_recorder_per_thread_state(self):
        """``_device_recorder`` must keep ``marked`` per-thread (see #1700)."""
        recorder = tensordict_base._device_recorder
        assert not recorder.marked
        recorder.mark()
        try:
            assert recorder.marked
            saw_marked = []
            barrier = threading.Barrier(2)

            def check_other_thread():
                barrier.wait()
                saw_marked.append(recorder.marked)

            t = threading.Thread(target=check_other_thread)
            t.start()
            barrier.wait()
            t.join()
            assert saw_marked == [False], (
                "Other thread observed marked=True; recorder state is shared "
                "across threads."
            )
        finally:
            recorder.unmark()
        assert not recorder.marked

    def test_non_blocking_thread_safe(self):
        """Concurrent ``TensorDict(..., device='cpu')`` must not race on
        ``_device_recorder.mark()`` (regression for #1700)."""
        source = {f"k{i}": torch.zeros(64, dtype=torch.float32) for i in range(64)}

        num_threads = 8
        iters_per_thread = 2000
        barrier = threading.Barrier(num_threads)
        errors: list[BaseException] = []
        errors_lock = threading.Lock()
        stop = threading.Event()

        def worker():
            try:
                barrier.wait()
                for _ in range(iters_per_thread):
                    if stop.is_set():
                        return
                    TensorDict(source, device="cpu")
            except BaseException as e:
                with errors_lock:
                    errors.append(e)
                stop.set()

        threads = [threading.Thread(target=worker) for _ in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"thread workers raised: {errors[0]!r}"

    def test_to_cpu_correctness_many_tensors(self):
        """Transfer many tensors from CUDA to CPU with default .to('cpu').

        Verifies that event-based sync (or full sync) completes before we read
        values; a subsample of keys/indices is checked. Multiple iterations
        help catch flaky sync issues.
        """
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        num_tensors = 10_000
        tensor_shape = (8,)
        num_iterations = 10
        for _ in range(num_iterations):
            td = TensorDict(
                {
                    str(i): torch.full(
                        tensor_shape, float(i), device="cuda", dtype=torch.float32
                    )
                    for i in range(num_tensors)
                },
                batch_size=[],
            )
            td_cpu = td.to("cpu")
            # Subsample: first, middle, last keys and a few indices
            for key in ("0", str(num_tensors // 2), str(num_tensors - 1)):
                expected = float(key)
                assert (td_cpu[key] == expected).all(), f"key={key}"
            assert td_cpu["0"][0].item() == 0.0
            assert td_cpu[str(num_tensors - 1)][-1].item() == float(num_tensors - 1)

    def test_pad(self):
        dim0_left, dim0_right, dim1_left, dim1_right = [0, 1, 0, 2]
        td = TensorDict(
            {
                "a": torch.ones(3, 4, 1),
                "b": torch.zeros(3, 4, 1, 1),
            },
            batch_size=[3, 4],
        )

        padded_td = pad(td, [dim0_left, dim0_right, dim1_left, dim1_right], value=0.0)

        expected_a = torch.cat([torch.ones(3, 4, 1), torch.zeros(1, 4, 1)], dim=0)
        expected_a = torch.cat([expected_a, torch.zeros(4, 2, 1)], dim=1)

        assert padded_td["a"].shape == (4, 6, 1)
        assert padded_td["b"].shape == (4, 6, 1, 1)
        assert torch.equal(padded_td["a"], expected_a)
        padded_td._check_batch_size()

    def test_pad_inplace_identity_and_shapes(self):
        td = TensorDict(
            {
                "a": torch.ones(3, 4, 1),
                "b": torch.zeros(3, 4, 1, 1),
                "nested": TensorDict({"c": torch.ones(3, 4, 2)}, batch_size=[3, 4]),
            },
            batch_size=[3, 4],
        )
        td_id = id(td)
        nested_id = id(td["nested"])
        out = td.pad([0, 1, 0, 2], value=0.0, inplace=True)
        assert out is td
        assert id(out) == td_id
        # Nested TD identity is preserved when inplace=True.
        assert id(out["nested"]) == nested_id
        assert out.batch_size == torch.Size([4, 6])
        assert out["a"].shape == (4, 6, 1)
        assert out["b"].shape == (4, 6, 1, 1)
        assert out["nested"].batch_size == torch.Size([4, 6])
        assert out["nested", "c"].shape == (4, 6, 2)
        out._check_batch_size()

    def test_pad_inplace_matches_functional(self):
        def _build():
            return TensorDict(
                {
                    "a": torch.arange(3 * 4).view(3, 4).float(),
                    "b": torch.arange(3 * 4 * 5).view(3, 4, 5).float(),
                    "nested": TensorDict(
                        {"c": torch.arange(3 * 4 * 2).view(3, 4, 2).float()},
                        batch_size=[3, 4],
                    ),
                },
                batch_size=[3, 4],
            )

        for pad_size in [[0, 1, 0, 2], [1, 0, 0, 2], [1, 0, 2, 1]]:
            td_f = _build()
            td_i = _build()
            ref = pad(td_f, pad_size, value=7.0)
            out = pad(td_i, pad_size, value=7.0, inplace=True)
            assert out is td_i
            assert out.batch_size == ref.batch_size
            assert set(out.keys()) == set(ref.keys())
            for key in ref.keys(include_nested=True, leaves_only=True):
                assert torch.equal(out[key], ref[key]), key

    def test_pad_inplace_releases_old_storage(self):
        td = TensorDict(
            {"a": torch.zeros(8, 16, 32), "b": torch.ones(8, 16)},
            batch_size=[8, 16],
        )
        old_a = td["a"]
        old_b = td["b"]
        ref_a = weakref.ref(old_a)
        ref_b = weakref.ref(old_b)
        del old_a, old_b
        td.pad([0, 0, 0, 1], inplace=True)
        gc.collect()
        # The original leaf tensors must no longer be referenced anywhere
        # once their padded replacements have been written back; this is
        # what gives inplace=True its 1x memory profile.
        assert ref_a() is None
        assert ref_b() is None

    def test_pad_inplace_lazy_stack_non_stack_dim(self):
        td_a = TensorDict({"x": torch.ones(4)}, batch_size=[4])
        td_b = TensorDict({"x": torch.ones(4) * 2}, batch_size=[4])
        lst = lazy_stack([td_a, td_b], dim=0)
        constituent_ids = [id(t) for t in lst.tensordicts]
        out = lst.pad([0, 0, 0, 1], value=0.0, inplace=True)
        assert out is lst
        assert out.batch_size == torch.Size([2, 5])
        # Constituents are the same objects; they were padded in place.
        assert [id(t) for t in out.tensordicts] == constituent_ids
        assert out.tensordicts[0]["x"].shape == (5,)
        assert out.tensordicts[0]["x"][-1].item() == 0.0
        assert out.tensordicts[1]["x"][-1].item() == 0.0

    def test_pad_inplace_lazy_stack_stack_dim(self):
        td_a = TensorDict({"x": torch.ones(4)}, batch_size=[4])
        td_b = TensorDict({"x": torch.ones(4) * 2}, batch_size=[4])
        lst = lazy_stack([td_a, td_b], dim=0)
        out = lst.pad([0, 1, 0, 0], value=9.0, inplace=True)
        assert out is lst
        assert out.batch_size == torch.Size([3, 4])
        assert len(out.tensordicts) == 3
        assert out.tensordicts[-1]["x"].tolist() == [9.0, 9.0, 9.0, 9.0]
        # Existing constituents preserved.
        assert torch.equal(out.tensordicts[0]["x"], torch.ones(4))
        assert torch.equal(out.tensordicts[1]["x"], torch.ones(4) * 2)

    def test_pad_inplace_lazy_stack_both_dims(self):
        td_a = TensorDict({"x": torch.ones(4)}, batch_size=[4])
        td_b = TensorDict({"x": torch.ones(4) * 2}, batch_size=[4])
        lst_inplace = lazy_stack([td_a.clone(), td_b.clone()], dim=0)
        lst_ref = lazy_stack([td_a.clone(), td_b.clone()], dim=0)
        ref = pad(lst_ref, [1, 0, 0, 2], value=3.0)
        out = pad(lst_inplace, [1, 0, 0, 2], value=3.0, inplace=True)
        assert out is lst_inplace
        assert out.batch_size == ref.batch_size
        for key in ref.keys(include_nested=True, leaves_only=True):
            assert torch.equal(out[key], ref[key]), key

    @pytest.mark.parametrize(
        "stack_dim,pad_size", [(0, [1, 1]), (0, [0, 2]), (0, [1, 0]), (1, [0, 0, 1, 1])]
    )
    @pytest.mark.parametrize("unpickled", [False, True])
    def test_pad_inplace_lazy_stack_stack_dim_consolidated(
        self, stack_dim, pad_size, unpickled
    ):
        # #3859: growing a consolidated lazy stack along its stack dim kept the
        # old consolidated storage, so a pickle or torch.save gave the stack
        # from before the pad and to("cpu") repeated an old row in the new ones
        stack = lazy_stack(
            [TensorDict(x=torch.arange(3.0) + i, batch_size=[3]) for i in range(2)],
            dim=stack_dim,
        ).consolidate()
        if unpickled:
            stack = pickle.loads(pickle.dumps(stack))
        out = pad(stack, pad_size, value=-1.0, inplace=True)
        assert out is stack
        dims = [*pad_size, 0, 0][:4]
        expected = torch.nn.functional.pad(
            torch.stack([torch.arange(3.0) + i for i in range(2)], stack_dim),
            [*dims[2:], *dims[:2]],
            value=-1.0,
        )
        assert torch.equal(stack["x"], expected)
        buffer = io.BytesIO()
        torch.save(stack, buffer)
        buffer.seek(0)
        for copy in (
            pickle.loads(pickle.dumps(stack)),
            torch.load(buffer, weights_only=False),
            stack.to("cpu"),
            pickle.loads(pickle.dumps(stack.consolidate())),
        ):
            assert copy.batch_size == stack.batch_size
            assert torch.equal(copy["x"], expected)

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize(
        "stack_pad", [[1, -1], [-1, 1], [-1, 0], [0, -1], [2, -1], [1, -2]]
    )
    @pytest.mark.parametrize("form", ["function", "method"])
    def test_pad_inplace_lazy_stack_stack_dim_crop(self, stack_dim, stack_pad, form):
        # #3862: a negative pad along the stack dim kept the members it should
        # crop, so the stack had more members than its batch size
        def make():
            return lazy_stack(
                [
                    TensorDict(
                        x=torch.arange(3.0) + 10 * i,
                        y=TensorDict(z=torch.ones(3, 2) * i, batch_size=[3]),
                        batch_size=[3],
                    )
                    for i in range(2)
                ],
                dim=stack_dim,
            )

        pad_size = [0, 0] * stack_dim + stack_pad
        ref = pad(make(), pad_size, value=-1.0)
        td = make()
        if form == "function":
            out = pad(td, pad_size, value=-1.0, inplace=True)
        else:
            out = td.pad(pad_size, value=-1.0, inplace=True)
        assert out is td
        assert td.batch_size == ref.batch_size
        assert len(td.tensordicts) == ref.batch_size[stack_dim]
        dense = td.to_tensordict()
        assert set(dense.keys(True, True)) == set(ref.keys(True, True))
        for key in ref.keys(True, True):
            assert torch.equal(dense[key], ref[key]), key

    @pytest.mark.parametrize("pad_size", [[1, -1], [-1, 0]])
    def test_pad_inplace_lazy_stack_nested_stack_dim_crop(self, pad_size):
        # #3862: a negative pad along the stack dim of a lazy stack of lazy
        # stacks must crop its members and keep the inner stacks as they are
        def make():
            return lazy_stack(
                [
                    lazy_stack(
                        [
                            TensorDict(x=torch.arange(3.0) + 10 * i + j, batch_size=[3])
                            for j in range(2)
                        ]
                    )
                    for i in range(2)
                ]
            )

        ref = pad(make(), pad_size, value=-1.0)
        stack = make()
        assert pad(stack, pad_size, value=-1.0, inplace=True) is stack
        assert stack.batch_size == ref.batch_size
        assert len(stack.tensordicts) == ref.batch_size[0]
        assert all(len(m.tensordicts) == ref.batch_size[1] for m in stack.tensordicts)
        assert torch.equal(stack.to_tensordict()["x"], ref["x"])

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize("stack_pad", [[1, -1], [-1, 0]])
    def test_pad_inplace_lazy_stack_stack_dim_crop_consolidated(
        self, stack_dim, stack_pad
    ):
        # #3862: a crop along the stack dim of an unpickled consolidated lazy
        # stack (which, unlike the consolidated stack, is not locked) must not
        # leave a pickle, torch.save or to("cpu") with the old members
        stack = lazy_stack(
            [TensorDict(x=torch.arange(3.0) + i, batch_size=[3]) for i in range(2)],
            dim=stack_dim,
        ).consolidate()
        stack = pickle.loads(pickle.dumps(stack))
        pad_size = [0, 0] * stack_dim + stack_pad
        out = pad(stack, pad_size, value=-1.0, inplace=True)
        assert out is stack
        expected = torch.nn.functional.pad(
            torch.stack([torch.arange(3.0) + i for i in range(2)], stack_dim),
            [0, 0] * (1 - stack_dim) + stack_pad,
            value=-1.0,
        )
        assert torch.equal(stack["x"], expected)
        buffer = io.BytesIO()
        torch.save(stack, buffer)
        buffer.seek(0)
        for copy in (
            pickle.loads(pickle.dumps(stack)),
            torch.load(buffer, weights_only=False),
            stack.to("cpu"),
        ):
            assert copy.batch_size == stack.batch_size
            assert torch.equal(copy["x"], expected)

    def test_pad_inplace_lazy_stack_stack_dim_crop_float_raises_first(self):
        # #3862: a float pad size must raise before the crop drops any member,
        # as it raised before any write without the crop
        stack = lazy_stack(
            [TensorDict(x=torch.arange(3.0) + 10 * i, batch_size=[3]) for i in range(3)]
        )
        expected = stack.to_tensordict()["x"].clone()
        with pytest.raises(TypeError):
            pad(stack, [-1, -1.0], inplace=True)
        assert len(stack.tensordicts) == 3
        assert stack.batch_size == torch.Size([3, 3])
        assert torch.equal(stack.to_tensordict()["x"], expected)

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize("route", ["index", "list", "cat", "repeat_interleave"])
    @pytest.mark.parametrize(
        "other_pad,stack_pad", [([0, 1], [0, 0]), ([0, -1], [0, 0]), ([1, 0], [0, 1])]
    )
    @pytest.mark.parametrize("form", ["function", "method"])
    def test_pad_inplace_lazy_stack_repeated_member(
        self, stack_dim, route, other_pad, stack_pad, form
    ):
        # #3880: a lazy stack that holds a tensordict at several places padded
        # it once per place along the other dims
        def make():
            rows = lazy_stack(
                [
                    TensorDict(
                        x=torch.arange(3.0) + 10 * i,
                        z=torch.ones(3, 2) * i,
                        batch_size=[3],
                    )
                    for i in range(2)
                ],
                dim=stack_dim,
            )
            if route == "index":
                return rows[(slice(None),) * stack_dim + ([0, 0, 1],)]
            if route == "list":
                return lazy_stack([rows.tensordicts[0]] * 3, dim=stack_dim)
            if route == "cat":
                return torch.cat([rows, rows], dim=stack_dim)
            return rows.repeat_interleave(2, dim=stack_dim)

        if stack_dim == 0:
            pad_size = stack_pad + other_pad
        else:
            pad_size = other_pad + stack_pad
        ref = pad(make(), pad_size, value=-1.0)
        td = make()
        members = list(td.tensordicts)
        if form == "function":
            out = pad(td, pad_size, value=-1.0, inplace=True)
        else:
            out = td.pad(pad_size, value=-1.0, inplace=True)
        assert out is td
        assert td.batch_size == ref.batch_size
        # The stack still holds the same objects at the repeated places
        start = stack_pad[0]
        kept = td.tensordicts[start : start + len(members)]
        assert all(a is b for a, b in zip(kept, members))
        dense = td.to_tensordict()
        assert set(dense.keys(True, True)) == set(ref.keys(True, True))
        for key in ref.keys(True, True):
            assert torch.equal(dense[key], ref[key]), key

    @pytest.mark.parametrize("form", ["function", "method"])
    def test_pad_inplace_lazy_stack_repeated_member_non_tensor(self, form):
        # #3880: a repeated tensordict with a string entry is padded once
        def make():
            rows = lazy_stack(
                [
                    TensorDict(
                        x=torch.arange(3.0) + 10 * i,
                        s=NonTensorData(f"s{i}", batch_size=[3]),
                        batch_size=[3],
                    )
                    for i in range(2)
                ]
            )
            return rows[[0, 0, 1]]

        ref = pad(make(), [0, 0, 0, 1], value=-1.0)
        td = make()
        if form == "function":
            out = pad(td, [0, 0, 0, 1], value=-1.0, inplace=True)
        else:
            out = td.pad([0, 0, 0, 1], value=-1.0, inplace=True)
        assert out is td
        assert td.tensordicts[0] is td.tensordicts[1]
        assert td.batch_size == ref.batch_size
        assert torch.equal(td.to_tensordict()["x"], ref["x"])
        assert td["s"] == ref["s"]
        assert td.tensordicts[0]["s"] == ["s0", "s0", "s0", None]

    def test_pad_inplace_lazy_stack_repeated_member_ragged(self):
        # #3880: with a tensordict padded once per place, ragged members could
        # match by accident and read as one tensor. Each member is now padded
        # once, so the read raises, as it does for the stack without repeats
        a = TensorDict(x=torch.arange(3.0), batch_size=[3])
        b = TensorDict(x=torch.arange(4.0), batch_size=[4])
        twin = lazy_stack([a.clone(), a.clone(), b.clone()])
        pad(twin, [0, 0, 0, 1], inplace=True)
        stack = lazy_stack([a, a, b])
        assert pad(stack, [0, 0, 0, 1], inplace=True) is stack
        assert stack.tensordicts[0] is stack.tensordicts[1]
        assert [m["x"].shape for m in stack.tensordicts] == [
            m["x"].shape for m in twin.tensordicts
        ]
        assert stack.tensordicts[0]["x"].tolist() == [0.0, 1.0, 2.0, 0.0]
        with pytest.raises(RuntimeError, match="Failed to stack tensors"):
            twin["x"]
        with pytest.raises(RuntimeError, match="Failed to stack tensors"):
            stack["x"]

    def test_pad_safe_catches_bad_pad_before_mutation(self):
        td = TensorDict(
            {"a": torch.ones(3, 4), "b": torch.zeros(3, 4, 2)},
            batch_size=[3, 4],
        )
        old_a = td["a"]
        old_b = td["b"]
        # Pad would crop more than the source dim — safe=True raises before
        # any leaf is rebound.
        with pytest.raises(RuntimeError, match="negative output size"):
            td.pad([-10, 0, 0, 0], inplace=True, safe=True)
        assert td["a"] is old_a
        assert td["b"] is old_b
        assert td.batch_size == torch.Size([3, 4])

    def test_pad_safe_default_is_true(self):
        td = TensorDict({"a": torch.ones(3, 4)}, batch_size=[3, 4])
        old_a = td["a"]
        with pytest.raises(RuntimeError, match="negative output size"):
            td.pad([-10, 0, 0, 0], inplace=True)
        assert td["a"] is old_a

    def test_pad_safe_false_skips_check(self):
        td = TensorDict({"a": torch.ones(3, 4)}, batch_size=[3, 4])
        # With safe=False, the pre-flight is skipped; torch's own pad call
        # raises mid-loop. The TD ends up inconsistent here, but the
        # underlying torch error is surfaced rather than ours.
        with pytest.raises(RuntimeError):
            td.pad([-10, 0, 0, 0], inplace=True, safe=False)

    def test_pad_safe_lazy_stack(self):
        td_a = TensorDict({"x": torch.ones(4)}, batch_size=[4])
        td_b = TensorDict({"x": torch.ones(4) * 2}, batch_size=[4])
        lst = lazy_stack([td_a, td_b], dim=0)
        snapshots = [t["x"] for t in lst.tensordicts]
        with pytest.raises(RuntimeError, match="negative output size"):
            lst.pad([0, 0, -10, 0], inplace=True)
        # Constituents untouched.
        for t, snap in zip(lst.tensordicts, snapshots):
            assert t["x"] is snap
        assert lst.batch_size == torch.Size([2, 4])

    @pytest.mark.parametrize(
        "case",
        [
            "dense",
            "nested",
            "names_locked",
            "lazy_dim0",
            "lazy_dim1",
            "tensorclass",
            "params",
            "non_tensor",
            "unbatched",
            "empty_nested",
            "top_lazy",
            "top_tensorclass",
        ],
    )
    @pytest.mark.parametrize(
        "pad_size",
        [[0, 2], [1, -1, 0, 1], [-3, 0], [-4, 0], [0, 0, -3, 0], [-4, 0, 0, -3]],
    )
    def test_pad_safe_matches_preflight(self, case, pad_size):
        # pad(safe=True) checks a dense tensordict while it pads it, not in a
        # walk before: it must give the result or the error of that walk
        # followed by an unchecked pad, including when a nested lazy stack
        # fails in its own pad before a later leaf fails the check. The error
        # must not chain the error that the check repeats.
        @tensorclass
        class _Sample:
            x: torch.Tensor

        def lazy(dim):
            # a lazy stack of batch size [3, 2] along dim
            size = (3, 2)[1 - dim]
            tds = [
                TensorDict(x=torch.ones(size), batch_size=[size])
                for _ in range((3, 2)[dim])
            ]
            return lazy_stack(tds, dim)

        b = torch.zeros(3, 2, dtype=torch.bool)
        inputs = {
            "dense": lambda: TensorDict(a=torch.ones(3, 2, 4), b=b, batch_size=[3, 2]),
            "nested": lambda: TensorDict(
                n=TensorDict(c=torch.ones(3, 2, 1), batch_size=[3, 2]),
                b=b,
                batch_size=[3, 2],
            ),
            "names_locked": lambda: TensorDict(
                {"a": torch.ones(3, 2), "n": {"c": torch.ones(3, 2, 5)}},
                batch_size=[3, 2],
                names=["t", "u"],
            ).lock_(),
            "lazy_dim0": lambda: TensorDict(l=lazy(0), b=b, batch_size=[3, 2]),
            "lazy_dim1": lambda: TensorDict(l=lazy(1), b=b, batch_size=[3, 2]),
            "tensorclass": lambda: TensorDict(
                t=_Sample(x=torch.ones(3, 2), batch_size=[3, 2]), b=b, batch_size=[3, 2]
            ),
            "params": lambda: TensorDict(
                p=TensorDictParams(TensorDict(w=torch.ones(3, 2), batch_size=[3, 2])),
                b=b,
                batch_size=[3, 2],
            ),
            "non_tensor": lambda: TensorDict(b=b, batch_size=[3, 2]).set_non_tensor(
                "s", "x"
            ),
            "unbatched": lambda: TensorDict(
                u=tensordict.UnbatchedTensor(torch.zeros(5)), b=b, batch_size=[3, 2]
            ),
            "empty_nested": lambda: TensorDict(
                e=TensorDict(batch_size=[3, 2]), b=b, batch_size=[3, 2]
            ),
            "top_lazy": lambda: lazy(0),
            "top_tensorclass": lambda: _Sample(x=torch.ones(3, 2), batch_size=[3, 2]),
        }
        td = inputs[case]()

        def run(fn):
            try:
                return fn(), None
            except Exception as err:
                return None, (type(err), str(err), type(err.__context__))

        def reference():
            _pad_preflight(td, pad_size)
            return pad(td, pad_size, safe=False)

        out, err = run(lambda: pad(td, pad_size))
        ref, ref_err = run(reference)
        assert err == ref_err
        if ref_err is not None:
            return
        assert type(out) is type(ref)
        assert out.batch_size == ref.batch_size
        assert out.names == ref.names
        assert out.is_locked == ref.is_locked
        keys = list(ref.keys(True, is_leaf=is_leaf_nontensor))
        assert list(out.keys(True, is_leaf=is_leaf_nontensor)) == keys
        for key in keys:
            value, expected = out.get(key), ref.get(key)
            assert type(value) is type(expected), key
            if is_non_tensor(expected):
                assert value.tolist() == expected.tolist(), key
            elif not is_tensor_collection(expected):
                assert torch.equal(value, expected), key

    def test_pad_inplace_tensorclass(self):
        @tensorclass
        class _Sample:
            a: torch.Tensor
            b: torch.Tensor

        s = _Sample(a=torch.ones(3, 4), b=torch.zeros(3, 4, 2), batch_size=[3, 4])
        inner = s._tensordict
        out = s.pad([0, 1, 0, 2], value=0.0, inplace=True)
        # The tensorclass wrap returns a fresh tensorclass instance bound
        # to the same (mutated) inner tensordict; the 1x-memory guarantee
        # lives on the inner TD which is preserved.
        assert out._tensordict is inner
        assert s._tensordict is inner
        assert s.batch_size == torch.Size([4, 6])
        assert out.batch_size == torch.Size([4, 6])
        assert out.a.shape == (4, 6)
        assert out.b.shape == (4, 6, 2)

    def test_pad_inplace_tensorclass_no_warning(self):
        # pad(..., inplace=True) sets the batch size of a tensorclass, top
        # level or nested, without the tensorclass fallback warning
        @tensorclass
        class _Sample:
            a: torch.Tensor

        s = _Sample(a=torch.ones(3, 4), batch_size=[3])
        td = TensorDict(s=_Sample(a=torch.ones(3), batch_size=[3]), batch_size=[3])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert pad(s, [0, 1], inplace=True) is s
            pad(td, [0, 1], inplace=True)
        assert s.batch_size == (4,)
        assert td["s"].batch_size == (4,)
        assert td["s"].a.shape == (4,)

    def test_pad_tensorclass(self):
        # pad without inplace=True returns a tensorclass for a tensorclass,
        # at the top level and nested, like the tensorclass method
        @tensorclass
        class _Inner:
            y: torch.Tensor

        @tensorclass
        class _Sample:
            a: torch.Tensor
            inner: _Inner
            s: str = "x"

        s = _Sample(
            a=torch.ones(3, 4),
            inner=_Inner(y=torch.ones(3), batch_size=[3]),
            batch_size=[3],
        )
        out = pad(s, [0, 1])
        assert type(out) is _Sample
        assert type(out.inner) is _Inner
        assert out.batch_size == (4,)
        assert out.a.shape == (4, 4)
        assert out.inner.y.shape == (4,)
        assert out.s == ["x", "x", "x", None]
        assert (out.a == s.pad([0, 1]).a).all()
        assert type(s.pad([0, 1]).inner) is _Inner
        td = TensorDict(s=s, batch_size=[3])
        assert type(pad(td, [0, 1])["s"]) is _Sample

        # a tensorclass may override pad with another signature
        @tensorclass
        class _CustomPad:
            x: torch.Tensor

            def pad(self, n):
                raise AssertionError

        c = _CustomPad(x=torch.ones(3), batch_size=[3])
        out = pad(c, [0, 1])
        assert type(out) is _CustomPad
        assert out.x.shape == (4,)
        out = pad(TensorDict(c=c, batch_size=[3]), [0, 1])
        assert type(out["c"]) is _CustomPad
        assert out["c"].x.shape == (4,)

    def test_pad_keeps_names(self):
        td = TensorDict(
            a=torch.ones(3, 4),
            nested=TensorDict(b=torch.ones(3, 4, 2), batch_size=[3, 4, 2]),
            batch_size=[3, 4],
            names=["t", "f"],
        )
        out = pad(td, [0, 1, 1, 0])
        assert out.names == ["t", "f"]
        assert out["nested"].names == ["t", "f", None]
        assert out.names == pad(td.clone(), [0, 1, 1, 0], inplace=True).names
        # a lazy stack of named tensordicts keeps the name of its stack dim too
        lazy = lazy_stack([td[0], td[1]]).rename_("s", "f")
        out = pad(lazy, [0, 1, 1, 0])
        assert out.names == ["s", "f"]
        assert out["nested"].names == ["s", "f", None]

        @tensorclass
        class _Sample:
            a: torch.Tensor

        s = _Sample(a=torch.ones(3, 4), batch_size=[3, 4], names=["t", "f"])
        assert pad(s, [0, 1]).names == ["t", "f"]
        # non-tensor values keep their names too, so the result can be used
        # like the input
        td = TensorDict(a=torch.ones(3, 4), batch_size=[3, 4], names=["t", "f"])
        td.set_non_tensor("s", "x")
        out = pad(td, [0, 1])
        assert out.get("s").names == ["t", "f"]
        out.apply(lambda x: x)
        out.update(out.clone())
        out.clone().set("s2", out.get("s"))
        assert pad(td.clone(), [0, 1], inplace=True).get("s").names == ["t", "f"]
        # a stack of non-tensor values with different names still pads
        x, y = (NonTensorData("v", batch_size=[2], names=[name]) for name in "xy")
        pad(NonTensorStack(x, y), [0, 1])
        # a lazy stack whose members have different names, or that has no
        # members, has no names to keep: the result is unnamed, as before
        a, b = (TensorDict(batch_size=[2], names=[name]) for name in "ab")
        assert pad(lazy_stack([a, b]), [0, 0, 0, 1]).names == [None, None]
        empty = LazyStackedTensorDict(stack_dim=0, batch_size=[2])
        assert pad(empty, [0, 0, 0, 1]).names == [None, None]

    def _build_nested_td(self, batch_size=(3, 4), feat=(5,)):
        return TensorDict(
            {
                "a": torch.arange(
                    int(torch.tensor(batch_size).prod())
                    * int(torch.tensor(feat).prod())
                )
                .view(*batch_size, *feat)
                .float(),
                "nested": TensorDict(
                    {
                        "b": torch.arange(int(torch.tensor(batch_size).prod()) * 2)
                        .view(*batch_size, 2)
                        .float()
                    },
                    batch_size=list(batch_size),
                ),
            },
            batch_size=list(batch_size),
        )

    @pytest.mark.parametrize("inplace", [True, False])
    def test_repeat_inplace(self, inplace):
        td = self._build_nested_td()
        ref = TensorDict(
            {k: v.clone() for k, v in td.items(include_nested=True, leaves_only=True)},
            batch_size=[3, 4],
        ).repeat(2, 3)
        out = td.repeat(2, 3, inplace=inplace)
        if inplace:
            assert out is td
            assert id(out["nested"]) == id(td["nested"])
        else:
            assert out is not td
        assert out.batch_size == torch.Size([6, 12])
        for key in ref.keys(include_nested=True, leaves_only=True):
            assert torch.equal(out[key], ref[key]), key

    def test_repeat_inplace_releases_storage(self):
        td = TensorDict({"a": torch.zeros(4, 5, 8)}, batch_size=[4, 5])
        ref = weakref.ref(td["a"])
        td.repeat(2, 1, inplace=True)
        gc.collect()
        assert ref() is None

    def test_repeat_inplace_lazy_stack_raises(self):
        lst = lazy_stack(
            [TensorDict({"x": torch.zeros(4)}, [4]) for _ in range(2)], dim=0
        )
        with pytest.raises(NotImplementedError, match="repeat"):
            lst.repeat(2, 1, inplace=True)

    @pytest.mark.parametrize("inplace", [True, False])
    @pytest.mark.parametrize(
        "repeats", [torch.Size([2, 3]), [2, 3], (2, 3)], ids=["size", "list", "tuple"]
    )
    def test_repeat_size_list_tuple(self, repeats, inplace):
        # repeats can be one torch.Size, list or tuple, as in torch, with or
        # without inplace
        td = self._build_nested_td()
        ref = self._build_nested_td().repeat(2, 3)
        out = td.repeat(repeats, inplace=inplace)
        assert (out is td) is inplace
        assert out.batch_size == torch.Size([6, 12])
        assert (out == ref).all()

    @pytest.mark.parametrize("inplace", [True, False])
    def test_repeat_tensor(self, inplace):
        # a tensor of counts is a sequence of integers, and inplace is kept
        td = self._build_nested_td()
        ref = self._build_nested_td().repeat(2, 1)
        leaf = td["a"]
        out = td.repeat(torch.tensor([2, 1]), inplace=inplace)
        assert (out is td) is inplace
        if inplace:
            assert td.batch_size == torch.Size([6, 4])
        else:
            assert td.batch_size == torch.Size([3, 4])
            assert td["a"] is leaf
        assert out.batch_size == torch.Size([6, 4])
        assert (out == ref).all()

    def test_repeat_zero_dim_tensor(self):
        # a 0-dim tensor is one repeat count, the same as passing that int
        td = self._build_nested_td(batch_size=(4,))
        ref = self._build_nested_td(batch_size=(4,)).repeat(2)
        out = td.repeat(torch.tensor(2))
        assert out is not td
        assert td.batch_size == torch.Size([4])
        assert out.batch_size == torch.Size([8])
        assert (out == ref).all()
        td2 = self._build_nested_td()
        with pytest.raises(ValueError, match="number of repeat elements"):
            td2.repeat(torch.tensor(2))

    @pytest.mark.parametrize("inplace", [True, False])
    def test_repeat_interleave_inplace(self, inplace):
        td = self._build_nested_td()
        ref = self._build_nested_td().repeat_interleave(2, dim=0)
        out = td.repeat_interleave(2, dim=0, inplace=inplace)
        if inplace:
            assert out is td
        assert out.batch_size == torch.Size([6, 4])
        for key in ref.keys(include_nested=True, leaves_only=True):
            assert torch.equal(out[key], ref[key]), key

    def test_repeat_interleave_inplace_lazy_stack_raises(self):
        lst = lazy_stack(
            [TensorDict({"x": torch.zeros(4)}, [4]) for _ in range(2)], dim=0
        )
        with pytest.raises(NotImplementedError, match="repeat_interleave"):
            lst.repeat_interleave(2, dim=1, inplace=True)

    @pytest.mark.parametrize("inplace", [True, False])
    @pytest.mark.parametrize("dim", [0, -1])
    @pytest.mark.parametrize(
        "repeats", [torch.tensor(2), torch.tensor([2])], ids=["0d", "one-element"]
    )
    def test_repeat_interleave_one_element_tensor(self, repeats, dim, inplace):
        # a 0-d or one-element repeats is broadcast to the size of dim, as in
        # torch
        td = self._build_nested_td()
        ref = self._build_nested_td().repeat_interleave(2, dim=dim)
        out = td.repeat_interleave(repeats, dim=dim, inplace=inplace)
        assert (out is td) is inplace
        assert (
            out.batch_size
            == torch.empty(3, 4).repeat_interleave(repeats, dim=dim).shape
        )
        assert (out == ref).all()

    @pytest.mark.parametrize("lazy", [False, True])
    @pytest.mark.parametrize(
        "integer", [np.int64, np.int32, np.intp], ids=["int64", "int32", "intp"]
    )
    @pytest.mark.parametrize(
        "call",
        [
            lambda td, i: td.repeat_interleave(i(2), 0),
            lambda td, i: td.repeat_interleave(i(2), dim=i(-1)),
            lambda td, i: td.repeat_interleave(i(2)),
            lambda td, i: torch.repeat_interleave(td, i(2), 0),
            lambda td, i: td.roll(1, i(0)),
            lambda td, i: td.roll(i(1), dims=i(-1)),
            lambda td, i: torch.roll(td, 1, i(1)),
            lambda td, i: td.flip(i(1)),
            lambda td, i: td.movedim(i(0), i(1)),
            lambda td, i: td.tile(i(2)),
            lambda td, i: td.tensor_split(i(2), i(1)),
        ],
        ids=[
            "repeat_interleave",
            "repeat_interleave-negative_dim",
            "repeat_interleave-no_dim",
            "torch.repeat_interleave",
            "roll",
            "roll-negative_dim",
            "torch.roll",
            "flip",
            "movedim",
            "tile",
            "tensor_split",
        ],
    )
    def test_numpy_integer_count_and_dim(self, call, integer, lazy):
        # #3586: a NumPy integer as a count or a dim gives what the Python int
        # gives, with the batch size that the leaves have
        def build():
            td = self._build_nested_td()
            return lazy_stack(td.unbind(0)) if lazy else td

        out, ref = call(build(), integer), call(build(), int)
        if not isinstance(out, tuple):
            out, ref = (out,), (ref,)
        assert len(out) == len(ref)
        for o, r in zip(out, ref):
            assert type(o) is type(r)
            assert o.batch_size == r.batch_size
            assert o["a"].shape[: o.batch_dims] == o.batch_size
            assert o["nested"].batch_size == o.batch_size
            assert (o == r).all()

    @pytest.mark.parametrize(
        "integer", [np.int64, np.int32, np.intp], ids=["int64", "int32", "intp"]
    )
    def test_numpy_integer_count_and_dim_inplace(self, integer):
        # #3586: as above, with inplace=True
        td = self._build_nested_td()
        ref = self._build_nested_td().repeat_interleave(2, 0)
        assert td.repeat_interleave(integer(2), 0, inplace=True) is td
        assert td.batch_size == td["nested"].batch_size == torch.Size([6, 4])
        assert (td == ref).all()
        ref = td.roll(1, 1)
        assert td.roll(1, integer(1), inplace=True) is td
        assert (td == ref).all()

    @pytest.mark.parametrize(
        "dtype",
        [torch.int64, torch.int32, torch.uint8],
        ids=["int64", "int32", "uint8"],
    )
    def test_split_zero_dim_tensor(self, dtype):
        # #3586: a 0-d integer tensor is the size of each piece, as for
        # torch.split
        td = self._build_nested_td()
        out = td.split(torch.tensor(3, dtype=dtype), 1)
        ref = td.split(3, 1)
        assert [o.batch_size for o in out] == [(3, 3), (3, 1)]
        assert all((o == r).all() for o, r in zip(out, ref, strict=True))
        assert all(
            (o == r).all()
            for o, r in zip(torch.split(td, torch.tensor(3, dtype=dtype), 1), ref)
        )

    @pytest.mark.parametrize("size", [0, -1])
    def test_split_zero_dim_tensor_not_positive(self, size):
        # #3586: a 0-d tensor that is not a positive size raises TypeError,
        # as before
        td = self._build_nested_td()
        with pytest.raises(TypeError, match="must be int or list of ints"):
            td.split(torch.tensor(size), 1)
        with pytest.raises(TypeError, match="must be int or list of ints"):
            lazy_stack(td.unbind(0)).split(torch.tensor(size), 1)

    def test_numpy_integer_count_zero(self):
        # #3586: a NumPy count of 0 gives what the int 0 gives, except along
        # the stack dim of a lazy stack, which keeps no members: there it
        # raises TypeError, as before, rather than lose the inner batch dims
        td = self._build_nested_td()
        out, ref = td.repeat_interleave(np.int64(0), 1), td.repeat_interleave(0, 1)
        assert out.batch_size == ref.batch_size == out["a"].shape[:2] == (3, 0)
        assert out["nested"].batch_size == (3, 0)
        lazy = lazy_stack(td.unbind(0))
        out = lazy.repeat_interleave(np.int64(0), 1)
        assert out.batch_size == out["a"].shape[:2] == (3, 0)
        with pytest.raises(TypeError, match="has no len"):
            lazy.repeat_interleave(np.int64(0), 0)
        parent = TensorDict(n=lazy, batch_size=lazy.batch_size)
        with pytest.raises(TypeError, match="has no len"):
            parent.repeat_interleave(np.int64(0), 0)

    def test_numpy_integer_count_negative_lazy_stack_dim(self):
        # #3586: a negative NumPy count along the stack dim of a lazy stack
        # raises what the same Python int raises
        lazy = lazy_stack(self._build_nested_td().unbind(0))
        parent = TensorDict(n=lazy, batch_size=lazy.batch_size)
        for call in (
            lambda r: lazy.repeat_interleave(r, 0),
            lambda r: torch.repeat_interleave(lazy, r, 0),
            lambda r: parent.repeat_interleave(r, 0),
        ):
            with pytest.raises(Exception) as int_error:
                call(-1)
            with pytest.raises(type(int_error.value)) as numpy_error:
                call(np.int64(-1))
            assert str(numpy_error.value) == str(int_error.value)

    def test_split_zero_dim_tensor_unreadable(self):
        # #3586: a 0-d tensor whose value cannot be read raises TypeError, as
        # before
        td = self._build_nested_td()
        lazy = lazy_stack(td.unbind(0))
        for call in (
            lambda: td.split(torch.tensor(2, device="meta"), 1),
            lambda: lazy.split(torch.tensor(2, device="meta"), 1),
            lambda: torch.vmap(lambda s: td.split(s, 1))(torch.tensor([2, 2])),
        ):
            with pytest.raises(TypeError, match="must be int or list of ints"):
                call()

    @pytest.mark.parametrize("unit", ["ns", "D"])
    def test_numpy_timedelta_unchanged(self, unit):
        # #3586: NumPy makes timedelta64 an integer, but it keeps the errors
        # it raised before
        td = self._build_nested_td()
        lazy = lazy_stack(td.unbind(0))
        t = np.timedelta64(2 if unit == "ns" else 1, unit)
        for call, match in (
            (lambda: td.roll(1, t), "has no len"),
            (lambda: td.flip(t), "is not iterable"),
            (lambda: td.movedim(t, 1), "has no len"),
            (lambda: td.movedim(0, t), "has no len"),
            (lambda: td.tile(t), "has no len"),
            (lambda: lazy.repeat_interleave(t, 0), "has no len"),
        ):
            with pytest.raises(TypeError, match=match):
                call()
        with pytest.raises(TypeError):
            td.repeat_interleave(t, 0)
        with pytest.raises(ValueError, match="indices_or_sections must be"):
            td.tensor_split(t, 1)

    def test_non_integer_count_and_dim_unchanged(self):
        # #3586: the counts and dims that are not integers keep their
        # behaviour. A bool is an int, a float raises.
        td = self._build_nested_td()
        assert (td.movedim(False, True) == td.movedim(0, 1)).all()
        assert (td.tile(True) == td.tile(1)).all()
        out, ref = td.tensor_split(True, 1), td.tensor_split(1, 1)
        assert all((o == r).all() for o, r in zip(out, ref, strict=True))
        for call in (
            lambda: td.roll(1, 0.0),
            lambda: td.flip(0.0),
            lambda: td.movedim(0.0, 1),
            lambda: td.movedim(0, 1.0),
            lambda: td.tile(2.0),
            lambda: td.split(2.0, 1),
        ):
            with pytest.raises(TypeError):
                call()
        with pytest.raises(ValueError, match="indices_or_sections must be"):
            td.tensor_split(2.0, 1)

    @pytest.mark.parametrize(
        "op",
        [
            "repeat_interleave",
            "flatten",
            "stack",
            "stack_wraps",
            "maybe_dense_stack",
            "cat",
            "cat_lazy",
            "lazy_stack",
        ],
    )
    def test_dim_past_batch_dims_warns(self, op):
        # A dim outside the batch dims is used on the dims of the leaves. It
        # warns, and will raise an IndexError in 0.17, as for a tensor (#2148).
        td = TensorDict({"a": torch.arange(24.0).view(2, 3, 4)}, [2, 3])
        x = td["a"]
        tds = list(td.unbind(0))  # batch size [3], leaves [3, 4]
        lazy = lazy_stack(tds)
        # leaves that make valid results, which TD_CHECK_INVARIANTS accepts
        y = torch.arange(12.0).view(2, 3, 2)
        tds_y = list(TensorDict({"a": y}, [2, 3]).unbind(0))  # leaves [3, 2]
        z = torch.arange(6.0).view(2, 3)
        tds_z = list(TensorDict({"a": z}, [2, 3]).unbind(0))  # leaves [3]
        # op: (call with a dim outside the batch dims, its batch size and leaf
        # today, the same op with dims inside the batch dims)
        calls = {
            "repeat_interleave": (
                lambda: td.repeat_interleave(2, dim=2),
                (2, 3),
                x.repeat_interleave(2, dim=2),
                lambda: td.repeat_interleave(2, dim=-2),
            ),
            "flatten": (
                lambda: td.flatten(0, 2),
                (6,),
                x.flatten(0, 2),
                lambda: td.flatten(-2, -1),
            ),
            "stack": (
                lambda: torch.stack(tds_y, 2),
                (3, 2),
                torch.stack([y[0], y[1]], 2),
                lambda: torch.stack(tds_y, -2),
            ),
            "stack_wraps": (
                lambda: torch.stack(tds, -5),
                (2, 3),
                x,
                lambda: torch.stack(tds, 1),
            ),
            "maybe_dense_stack": (
                lambda: LazyStackedTensorDict.maybe_dense_stack(tds, -5),
                (2, 3),
                x,
                lambda: LazyStackedTensorDict.maybe_dense_stack(tds, -1),
            ),
            "cat": (
                lambda: torch.cat(tds_z, -2),
                (6,),
                torch.cat([z[0], z[1]]),
                lambda: torch.cat(tds_z, -1),
            ),
            "cat_lazy": (
                lambda: torch.cat([lazy, lazy], -3),
                (2, 6),
                torch.cat([x, x], 1),
                lambda: torch.cat([lazy, lazy], -1),
            ),
            "lazy_stack": (
                lambda: lazy_stack(tds, -3),
                (3, 2),
                torch.stack([x[0], x[1]], 1),
                lambda: lazy_stack(tds, -2),
            ),
        }
        call, batch_size, leaf, in_range = calls[op]
        with pytest.warns(
            FutureWarning,
            match="Starting with TensorDict 0.17, the default will change to "
            "raising an IndexError",
        ) as record:
            out = call()
        assert record[0].filename == __file__
        assert out.batch_size == batch_size
        assert torch.equal(out["a"], leaf)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            in_range()

    @pytest.mark.parametrize("inplace", [True, False])
    def test_roll_inplace(self, inplace):
        td = self._build_nested_td()
        ref = self._build_nested_td().roll(1, 0)
        out = td.roll(1, 0, inplace=inplace)
        if inplace:
            assert out is td
            assert id(out["nested"]) == id(td["nested"])
        assert out.batch_size == torch.Size([3, 4])
        for key in ref.keys(include_nested=True, leaves_only=True):
            assert torch.equal(out[key], ref[key]), key

    def test_roll_inplace_releases_storage(self):
        td = TensorDict({"a": torch.zeros(4, 5)}, batch_size=[4, 5])
        ref = weakref.ref(td["a"])
        td.roll(1, 0, inplace=True)
        gc.collect()
        assert ref() is None

    @pytest.mark.parametrize("inplace", [True, False])
    def test_roll_feature_dims(self, inplace):
        # dims are batch dims: negative dims and the default (flattened batch)
        # must leave the feature dims of the leaves in place
        a = torch.arange(24).view(2, 3, 4)
        b = torch.arange(12).view(2, 3, 2)
        td = TensorDict({"a": a, "nested": TensorDict({"b": b}, [2, 3, 2])}, [2, 3])

        out = td.clone().roll(1, -1, inplace=inplace)
        assert (out["a"] == a.roll(1, 1)).all()
        assert (out["nested", "b"] == b.roll(1, 1)).all()

        out = td.clone().roll(1, inplace=inplace)
        assert (out["a"] == a.view(6, 4).roll(1, 0).view(2, 3, 4)).all()
        assert (out["nested", "b"] == b.view(6, 2).roll(1, 0).view(2, 3, 2)).all()

    @pytest.mark.parametrize("inplace", [True, False])
    @pytest.mark.parametrize("dims", [None, ()])
    def test_roll_flat_batch_edge_cases(self, dims, inplace):
        # empty dims roll the flattened batch like None, as in torch, and an
        # empty feature dim does not make the flattened batch ambiguous
        b = torch.arange(12).view(2, 3, 2)
        td = TensorDict(
            {"z": torch.zeros(2, 3, 0), "nested": TensorDict({"b": b}, [2, 3, 2])},
            [2, 3],
        )
        out = td.clone().roll(1, dims, inplace=inplace)
        assert out["z"].shape == (2, 3, 0)
        assert (out["nested", "b"] == b.view(6, 2).roll(1, 0).view(2, 3, 2)).all()

    @pytest.mark.parametrize("inplace", [True, False])
    def test_roll_flat_batch_keeps_nested_names(self, inplace):
        # rolling the flattened batch reshapes each nested tensordict, which
        # must not drop its dim names
        nested = TensorDict(
            {"b": torch.zeros(2, 3, 2)}, [2, 3, 2], names=["x", "y", "z"]
        )
        td = TensorDict({"nested": nested}, [2, 3], names=["x", "y"])
        out = td.roll(1, inplace=inplace)
        assert out.names == ["x", "y"]
        assert out["nested"].names == ["x", "y", "z"]

    def test_roll_flat_batch_inplace_rebinds_nested(self):
        # like the other in-place paths, roll(inplace=True) replaces the nested
        # leaves instead of writing into them: a tensor the caller still holds
        # is left untouched, and an expanded leaf can be rolled
        b = torch.arange(12).view(2, 3, 2)
        e = torch.arange(2).expand(2, 3, 2)
        td = TensorDict({"nested": TensorDict({"b": b, "e": e}, [2, 3, 2])}, [2, 3])
        td.roll(1, inplace=True)
        assert (b == torch.arange(12).view(2, 3, 2)).all()
        assert (td["nested", "b"] == b.view(6, 2).roll(1, 0).view(2, 3, 2)).all()
        assert (td["nested", "e"] == e).all()

    @pytest.mark.parametrize(
        "dims,batch_size,leaf_reps",
        [
            ((2,), [2, 6], (1, 2, 1)),
            ((2, 1), [4, 3], (2, 1, 1)),
            ((3, 1, 1), [3, 2, 3], (3, 1, 1, 1)),
        ],
    )
    def test_tile_feature_dims(self, dims, batch_size, leaf_reps):
        # dims are aligned with the batch dims, feature dims are not tiled
        a = torch.arange(24).view(2, 3, 4)
        td = TensorDict(
            {"a": a, "nested": TensorDict({"b": a.clone()}, [2, 3, 4])}, [2, 3]
        )
        out = td.tile(dims)
        assert out.batch_size == torch.Size(batch_size)
        assert (out["a"] == a.tile(leaf_reps)).all()
        assert (out["nested", "b"] == a.tile(leaf_reps)).all()

    @pytest.mark.parametrize("inplace", [True, False])
    def test_gather_inplace(self, inplace):
        td = self._build_nested_td(batch_size=(3, 4))
        index = torch.tensor([[0, 2], [1, 3], [2, 0]])
        ref = self._build_nested_td(batch_size=(3, 4)).gather(dim=1, index=index)
        out = td.gather(dim=1, index=index, inplace=inplace)
        if inplace:
            assert out is td
            assert id(out["nested"]) == id(td["nested"])
        assert out.batch_size == torch.Size([3, 2])
        for key in ref.keys(include_nested=True, leaves_only=True):
            assert torch.equal(out[key], ref[key]), key

    def test_gather_inplace_ndim_mismatch_raises(self):
        td = TensorDict({"a": torch.zeros(3, 4)}, batch_size=[3, 4])
        with pytest.raises(NotImplementedError, match="index.ndim"):
            td.gather(dim=0, index=torch.tensor([0, 1]), inplace=True)

    def test_gather_inplace_out_conflict(self):
        td = TensorDict({"a": torch.zeros(3, 4)}, batch_size=[3, 4])
        with pytest.raises(ValueError, match="mutually exclusive"):
            td.gather(
                dim=0,
                index=torch.zeros(3, 4, dtype=torch.long),
                out=td.clone(),
                inplace=True,
            )

    def test_gather_inplace_lazy_stack_raises(self):
        lst = lazy_stack(
            [TensorDict({"x": torch.zeros(4)}, [4]) for _ in range(3)], dim=0
        )
        with pytest.raises(NotImplementedError, match="gather"):
            lst.gather(dim=0, index=torch.zeros(3, 4, dtype=torch.long), inplace=True)

    @pytest.mark.parametrize("locked", [False, True])
    @pytest.mark.parametrize("lazy", [False, True])
    def test_detach__unbatched(self, locked, lazy):
        # A tensordict stores an UnbatchedTensor as an alias, which torch
        # cannot detach in place: detach_ replaces it with its detach(), which
        # shares the storage (#2565)
        x = torch.ones(5, requires_grad=True) * 2

        def build():
            return TensorDict(
                a=torch.zeros(3, requires_grad=True) * 1,
                u=tensordict.UnbatchedTensor(x),
                nested=TensorDict(u=tensordict.UnbatchedTensor(x), batch_size=[3]),
                batch_size=[3],
            )

        td = lazy_stack([build(), build()]) if lazy else build()
        if locked:
            td.lock_()
        members = td.tensordicts if lazy else [td]
        ptrs = [
            (m.get("u").data_ptr(), m.get(("nested", "u")).data_ptr()) for m in members
        ]
        assert td.detach_() is td
        assert td.is_locked is locked
        for member, (ptr, nested_ptr) in zip(members, ptrs):
            u, nested_u = member.get("u"), member.get(("nested", "u"))
            assert isinstance(u, tensordict.UnbatchedTensor)
            assert isinstance(nested_u, tensordict.UnbatchedTensor)
            assert not u.requires_grad and not nested_u.requires_grad
            assert not member["a"].requires_grad
            assert u.data_ptr() == ptr and nested_u.data_ptr() == nested_ptr
            assert u.shape == (5,)

    @pytest.mark.parametrize("inplace", [True, False])
    @pytest.mark.parametrize("mask_dims", [1, 2])
    def test_masked_select_inplace(self, inplace, mask_dims):
        @tensorclass
        class _Data:
            x: torch.Tensor

        def build():
            td = self._build_nested_td(batch_size=(3, 4))
            td["tc"] = _Data(x=torch.arange(12).view(3, 4), batch_size=[3, 4])
            td["u"] = tensordict.UnbatchedTensor(torch.zeros(7))
            td.set_non_tensor("s", "x")
            return td

        mask = torch.tensor([[True, False, True, False], [False] * 4, [True] * 4])
        if mask_dims == 1:
            mask = mask[:, 0]
        ref = build().masked_select(mask)
        td = build()
        nested, tc = td["nested"], td["tc"]
        out = td.masked_select(mask, inplace=inplace)
        assert (out is td) is inplace
        if inplace:
            assert out["nested"] is nested
            assert out["tc"] is tc
        assert out.batch_size == ref.batch_size
        assert out["tc"].batch_size == ref.batch_size
        assert out["u"].batch_size == ref.batch_size
        assert out["s"] == "x"
        assert (out == ref).all()

    def test_masked_select_inplace_names(self):
        td = TensorDict(a=torch.zeros(3, 4), batch_size=[3, 4], names=["t", "f"])
        td.masked_select(torch.ones(3, 4, dtype=torch.bool), inplace=True)
        assert td.batch_size == torch.Size([12])
        assert td.names == [None]

    def test_masked_select_inplace_releases_storage(self):
        td = TensorDict({"a": torch.zeros(4, 5, 8)}, batch_size=[4, 5])
        ref = weakref.ref(td["a"])
        td.masked_select(torch.ones(4, 5, dtype=torch.bool), inplace=True)
        gc.collect()
        assert ref() is None

    def test_masked_select_inplace_lazy_stack_raises(self):
        lst = lazy_stack(
            [TensorDict({"x": torch.zeros(4)}, [4]) for _ in range(3)], dim=0
        )
        with pytest.raises(NotImplementedError, match="masked_select"):
            lst.masked_select(torch.ones(3, 4, dtype=torch.bool), inplace=True)

    def test_masked_select_inplace_sub_tensordict_raises(self):
        sub = TensorDict({"x": torch.zeros(4, 3)}, [4])._get_sub_tensordict(slice(0, 2))
        with pytest.raises(
            NotImplementedError,
            match="masked_select.inplace=True. is not supported on _SubTensorDict",
        ):
            sub.masked_select(torch.ones(2, dtype=torch.bool), inplace=True)
        assert sub.batch_size == (2,)

    @pytest.mark.parametrize("op", ["flatten", "unflatten", "repeat", "gather"])
    @pytest.mark.parametrize("container", ["sub_tensordict", "h5_slice", "lazy_stack"])
    def test_inplace_shape_op_lazy_names_class(self, op, container, tmp_path):
        # #3371: these ops named LazyStackedTensorDict in their error for any
        # lazy container, such as the slice of a PersistentTensorDict.
        source = TensorDict({"a": torch.zeros(4, 2, 3)}, [4, 2])
        if container == "sub_tensordict":
            td = source._get_sub_tensordict(slice(1, 3))
        elif container == "h5_slice":
            if not _has_h5py:
                pytest.skip("h5py not found.")
            source = PersistentTensorDict.from_dict(source, filename=tmp_path / "td.h5")
            td = source[1:3]
        else:
            source = None
            td = LazyStackedTensorDict(*TensorDict({"a": torch.zeros(2, 2, 3)}, [2, 2]))
        args = {
            "flatten": (0, 1),
            "unflatten": (0, (1, 2)),
            "repeat": (2, 1),
            "gather": (0, torch.zeros(2, 2, dtype=torch.long)),
        }[op]
        with pytest.raises(
            NotImplementedError,
            match=f"{op}.inplace=True. is not supported on {type(td).__name__};",
        ):
            getattr(td, op)(*args, inplace=True)
        assert td.batch_size == (2, 2)
        assert td["a"].shape == (2, 2, 3)
        if source is not None:
            assert type(td).__name__ != "LazyStackedTensorDict"
            assert source.batch_size == (4, 2)

    @pytest.mark.parametrize("op", ["reshape", "repeat_interleave"])
    @pytest.mark.parametrize(
        "container", ["sub_tensordict", "empty", "non_tensor", "h5_slice"]
    )
    def test_inplace_reshape_repeat_interleave_sub_tensordict_raises(
        self, op, container, tmp_path
    ):
        # #3371: on an indexed view these failed on the first leaf write with
        # an unrelated RuntimeError, and on a view without tensor leaves set a
        # batch size that the index cannot hold. They now raise
        # NotImplementedError, as flatten and repeat do.
        leaves = {
            "empty": {},
            "non_tensor": {"s": NonTensorData("x", batch_size=[4, 2])},
        }.get(container, {"a": torch.zeros(4, 2, 3)})
        source = TensorDict(leaves, [4, 2])
        if container in ("sub_tensordict", "empty", "non_tensor"):
            td = source._get_sub_tensordict(slice(1, 3))
        else:
            if not _has_h5py:
                pytest.skip("h5py not found.")
            source = PersistentTensorDict.from_dict(source, filename=tmp_path / "td.h5")
            td = source[1:3]
        batch_size = td.batch_size
        leaf_shapes = {k: v.shape for k, v in source.items()}
        args = {"reshape": (-1,), "repeat_interleave": (2, 0)}[op]
        # the message names the view, and except RuntimeError still catches it
        assert issubclass(NotImplementedError, RuntimeError)
        with pytest.raises(
            NotImplementedError,
            match=f"{op}.inplace=True. is not supported on {type(td).__name__};",
        ):
            getattr(td, op)(*args, inplace=True)
        assert td.batch_size == batch_size
        assert source.batch_size == (4, 2)
        assert {k: v.shape for k, v in source.items()} == leaf_shapes
        if op == "reshape":
            # an invalid shape raises the in-place error too
            for shape in [(7,), (-1, -1), (-2,), (2.5,), ({"a": 1},), ("ab",)]:
                with pytest.raises(NotImplementedError, match="reshape.inplace=True"):
                    td.reshape(*shape, inplace=True)
        # a reshape that keeps the batch size still returns the view
        assert td.reshape(batch_size, inplace=True) is td

    @pytest.mark.parametrize(
        "container", ["lazy_stack", "non_tensor_stack", "tensorclass_lazy_stack"]
    )
    @pytest.mark.parametrize(
        "shape",
        [(7,), (-1, -1), (-2,), (2.5,), ({"a": 1},), ("ab",), (None,), ([[2, 2]],)],
    )
    def test_inplace_reshape_invalid_shape_lazy_stack_raises(self, container, shape):
        # #3371: the in-place check of reshape now follows the shape inference,
        # so that a no-op reshape returns; an invalid shape on a lazy stack
        # still raises the in-place error rather than the shape error.
        @tensorclass
        class TC:
            a: torch.Tensor

        if container == "non_tensor_stack":
            td = NonTensorStack(*[NonTensorData(i) for i in range(4)])
            name = "NonTensorStack"
        else:
            td = LazyStackedTensorDict(
                *TensorDict(a=torch.zeros(4, 2), batch_size=[4, 2])
            )
            name = "LazyStackedTensorDict"
            if container == "tensorclass_lazy_stack":
                td = TC._from_tensordict(td)
        with pytest.raises(
            NotImplementedError,
            match=f"reshape.inplace=True. is not supported on {name};",
        ):
            td.reshape(*shape, inplace=True)
        # without inplace, the same error as on a dense tensordict
        with pytest.raises(Exception) as dense_error:
            TensorDict(batch_size=td.batch_size).reshape(*shape)
        with pytest.raises(
            type(dense_error.value), match=re.escape(str(dense_error.value))
        ):
            td.reshape(*shape)
        # a reshape that keeps the batch size returns the stack; it raised before
        assert td.reshape(td.batch_size, inplace=True) is td

    @pytest.mark.parametrize(
        "op",
        [
            "reshape",
            "repeat",
            "gather",
            "gather_negative_dim",
            "gather_smaller_index_dim0",
            "gather_smaller_index_dim1",
        ],
    )
    @pytest.mark.parametrize("nested_type", ["tensordict", "tensorclass"])
    def test_inplace_shape_op_nested_extra_batch_dims(self, op, nested_type):
        # The nested entry has more batch dims than its parent and comes after
        # a tensor leaf in key order, so a failure on it would leave the
        # parent half rewritten. The gather_smaller_index cases use an index
        # smaller than the tensordict on the dim that is not gathered.
        @tensorclass
        class Sub:
            y: torch.Tensor

        def make():
            y = torch.arange(24.0).view(2, 3, 4)
            if nested_type == "tensordict":
                sub = TensorDict(y=y, batch_size=[2, 3, 4])
            else:
                sub = Sub(y=y, batch_size=[2, 3, 4])
            return TensorDict(
                x=torch.arange(6.0).view(2, 3), sub=sub, batch_size=[2, 3]
            )

        index = torch.tensor([[0, 2], [1, 0]])
        ops = {
            "reshape": lambda td, **kwargs: td.reshape(3, 2, **kwargs),
            "repeat": lambda td, **kwargs: td.repeat(2, 1, **kwargs),
            "gather": lambda td, **kwargs: td.gather(1, index, **kwargs),
            "gather_negative_dim": lambda td, **kwargs: td.gather(-1, index, **kwargs),
            "gather_smaller_index_dim0": lambda td, **kwargs: td.gather(
                1, torch.tensor([[2, 0]]), **kwargs
            ),
            "gather_smaller_index_dim1": lambda td, **kwargs: td.gather(
                0, torch.tensor([[1, 0], [0, 0]]), **kwargs
            ),
        }
        ref = ops[op](make())
        td = make()
        sub = td["sub"]
        out = ops[op](td, inplace=True)
        assert out is td
        assert td["sub"] is sub
        assert td.batch_size == ref.batch_size
        assert sub.batch_size == ref["sub"].batch_size
        for key in ref.keys(include_nested=True, leaves_only=True):
            assert torch.equal(td[key], ref[key]), key

    @pytest.mark.parametrize("lazy", [False, True])
    @pytest.mark.parametrize("with_out", [False, True])
    @pytest.mark.parametrize(
        "dim,index",
        [
            (1, [[2, 0]]),  # size 1 on dim 0
            (1, [[2, 0], [1, 3]]),  # size 2 on dim 0
            (1, [[3, 0, 1, 2, 0]]),  # also longer than the input on dim 1
            (0, [[1, 0], [2, 2]]),  # size 2 on dim 1
        ],
        ids=["size1", "size2", "longer", "dim0"],
    )
    def test_gather_smaller_index(self, dim, index, with_out, lazy):
        # as with torch.gather, the index may be smaller than the input on the
        # dims that are not gathered, and the leaves follow its shape
        index = torch.tensor(index)
        a = torch.arange(24).view(3, 4, 2)
        b = torch.arange(12).view(3, 4)
        c = torch.arange(72).view(3, 4, 6)
        td = TensorDict(
            a=a,
            nested=TensorDict(b=b, batch_size=[3, 4]),
            extra=TensorDict(c=c, batch_size=[3, 4, 6]),
            batch_size=[3, 4],
        )
        if lazy:
            td = lazy_stack(list(td.unbind(0)))
        expected = TensorDict(
            a=a.gather(dim, index.unsqueeze(-1).expand(*index.shape, 2)),
            nested=TensorDict(b=b.gather(dim, index), batch_size=index.shape),
            extra=TensorDict(
                c=c.gather(dim, index.unsqueeze(-1).expand(*index.shape, 6)),
                batch_size=[*index.shape, 6],
            ),
            batch_size=index.shape,
        )
        out = torch.full_like(expected, -1) if with_out else None
        result = td.gather(dim, index, out=out)
        if with_out:
            assert result is out
        assert result.batch_size == index.shape
        assert result["extra"].batch_size == expected["extra"].batch_size
        for key in expected.keys(include_nested=True, leaves_only=True):
            assert torch.equal(result[key], expected[key]), key

    @staticmethod
    def _gather_out_case(b, s):
        # integers, a nested tensordict, and strings that follow the integers
        return TensorDict(
            a=b.clone(),
            n=TensorDict(b=b.unsqueeze(-1).repeat(1, 1, 2), batch_size=b.shape),
            s=NonTensorStack.from_list([[f"{s}{i}" for i in r] for r in b.tolist()]),
            batch_size=b.shape,
        )

    @pytest.mark.parametrize("locked", [False, True])
    @pytest.mark.parametrize("method", ["torch.gather", "td.gather"])
    @pytest.mark.parametrize(
        "kind", ["dim0", "dim1", "stack_of_stacks", "typed", "nested", "view"]
    )
    def test_gather_out_lazy_stack(self, kind, method, locked):
        # #4155: a lazy stack reads its tensors as copies, and the result was
        # written into the copies only: out kept its old tensors
        class Typed(TypedTensorDict):
            a: torch.Tensor
            n: TensorDict
            s: Any

        def stack(td, dim=0):
            return lazy_stack([row.clone() for row in td.unbind(dim)], dim)

        td = self._gather_out_case(torch.arange(6).view(2, 3), "new")
        old = self._gather_out_case(torch.arange(6).view(2, 3) - 9, "old")
        index = torch.tensor([[2, 0, 1], [1, 1, 0]])
        if kind == "stack_of_stacks":
            stacked = lazy_stack([stack(row) for row in old.unbind(0)])
        elif kind == "view":
            stacked = stack(torch.cat([old[:1], old]))
        else:
            stacked = stack(old, 1 if kind == "dim1" else 0)
        out = stacked
        if kind == "typed":
            out = Typed.from_tensordict(stacked)
        elif kind == "nested":
            td = TensorDict(a=td["a"], m=td, batch_size=[2, 3])
            out = TensorDict(a=old["a"], m=stacked, batch_size=[2, 3])
        elif kind == "view":
            out = stacked._get_sub_tensordict(slice(1, None))
        if locked and kind != "view":
            out.lock_()
        members = stacked.tensordicts
        if kind == "stack_of_stacks":
            members = [td for member in members for td in member.tensordicts]
        pointers = [
            (member["a"].data_ptr(), member["n", "b"].data_ptr()) for member in members
        ]

        if method == "torch.gather":
            result = torch.gather(td, 1, index, out=out)
        else:
            result = td.gather(1, index, out=out)

        assert result is out
        expected = td.gather(1, index)
        for key in expected.keys(True, True, is_leaf=is_leaf_nontensor):
            assert out.get(key).tolist() == expected.get(key).tolist(), key
        # the tensors are written into the storage of the members
        assert pointers == [
            (member["a"].data_ptr(), member["n", "b"].data_ptr()) for member in members
        ]
        if kind == "view":
            assert stacked[0]["a"].tolist() == [-9, -8, -7]

    def test_gather_out_lazy_stack_shares_members(self):
        # #4155: each entry is read as a whole before it is written
        td = self._gather_out_case(torch.arange(6).view(2, 3), "new")
        index = torch.tensor([[1, 0, 1], [0, 1, 0]])
        expected = td.gather(0, index)
        source = lazy_stack([row.clone() for row in td.unbind(0)])
        rows = td.clone()
        for input, out in (
            (source.clone(), None),
            (source, lazy_stack(source.tensordicts[::-1])),
            (rows, lazy_stack(list(rows.unbind(0)))),
        ):
            out = input if out is None else out
            assert torch.gather(input, 0, index, out=out) is out
            for key in expected.keys(True, True, is_leaf=is_leaf_nontensor):
                assert out.get(key).tolist() == expected.get(key).tolist(), key

    def test_gather_out_lazy_stack_raises(self):
        # #4155: a lazy out raises as a dense one for another dtype and for a
        # missing key, and for another batch size, and keeps its values
        td = TensorDict(a=torch.arange(3.0), batch_size=[3])
        index = torch.tensor([2, 0, 1])

        def check(error, match, **entries):
            old = TensorDict(entries, batch_size=[len(next(iter(entries.values())))])
            out = lazy_stack([row.clone() for row in old.unbind(0)])
            with pytest.raises(error, match=match):
                torch.gather(td, 0, index, out=out)
            assert (out == old).all()

        check(RuntimeError, "dtype", a=torch.full((3,), -1))
        check(KeyError, '"a" not found', b=-torch.ones(3))
        with warnings.catch_warnings():
            # torch resizes the copy that the lazy stack reads, and warns
            warnings.filterwarnings("ignore", "An output with one or more elements")
            check(RuntimeError, "batch dimension mismatch", a=-torch.ones(4))

    def test_gather_out_view_of_index(self):
        # #4155: the entries of a view at an index tensor are copies too, and a
        # view of a slice still writes straight into its source
        td = TensorDict(a=torch.arange(3.0), batch_size=[3])
        source = TensorDict(a=-torch.ones(5), batch_size=[5])
        out = source._get_sub_tensordict(torch.tensor([4, 0, 2]))
        torch.gather(td, 0, torch.tensor([2, 0, 1]), out=out)
        assert source["a"].tolist() == [0.0, -1.0, 1.0, -1.0, 2.0]
        pointer = source["a"].data_ptr()
        out = source._get_sub_tensordict(slice(1, 4))
        torch.gather(td, 0, torch.tensor([2, 0, 1]), out=out)
        assert source["a"].tolist() == [0.0, 2.0, 0.0, 1.0, 2.0]
        assert source["a"].data_ptr() == pointer

    @pytest.mark.parametrize("inplace", [True, False])
    def test_reshape_inplace(self, inplace):
        td = self._build_nested_td(batch_size=(3, 4))
        ref = self._build_nested_td(batch_size=(3, 4)).reshape((12,))
        out = td.reshape((12,), inplace=inplace)
        if inplace:
            assert out is td
        assert out.batch_size == torch.Size([12])
        for key in ref.keys(include_nested=True, leaves_only=True):
            assert torch.equal(out[key], ref[key]), key

    @pytest.mark.parametrize("inplace", [True, False])
    def test_flatten_inplace(self, inplace):
        td = self._build_nested_td(batch_size=(3, 4))
        ref = self._build_nested_td(batch_size=(3, 4)).flatten(0, 1)
        out = td.flatten(0, 1, inplace=inplace)
        if inplace:
            assert out is td
        assert out.batch_size == torch.Size([12])
        for key in ref.keys(include_nested=True, leaves_only=True):
            assert torch.equal(out[key], ref[key]), key

    def test_flatten_inplace_lazy_stack_raises(self):
        lst = lazy_stack(
            [TensorDict({"x": torch.zeros(4)}, [4]) for _ in range(2)], dim=0
        )
        with pytest.raises(NotImplementedError, match="flatten"):
            lst.flatten(0, 1, inplace=True)

    @pytest.mark.parametrize("inplace", [True, False])
    def test_unflatten_inplace(self, inplace):
        td = TensorDict({"a": torch.arange(12).float()}, batch_size=[12])
        out = td.unflatten(0, (3, 4), inplace=inplace)
        if inplace:
            assert out is td
        assert out.batch_size == torch.Size([3, 4])
        assert torch.equal(out["a"], torch.arange(12).view(3, 4).float())

    def test_unflatten_inplace_lazy_stack_raises(self):
        lst = lazy_stack(
            [TensorDict({"x": torch.zeros(4)}, [4]) for _ in range(3)], dim=0
        )
        with pytest.raises(NotImplementedError, match="unflatten"):
            lst.unflatten(0, (3, 1), inplace=True)

    @pytest.mark.parametrize(
        "op",
        [
            lambda td, **kwargs: td.reshape(6, **kwargs),
            lambda td, **kwargs: td.reshape(3, 2, **kwargs),
            lambda td, **kwargs: td.flatten(0, 1, **kwargs),
            lambda td, **kwargs: td.unflatten(1, (3, 1), **kwargs),
            lambda td, **kwargs: td.unflatten(0, (1, 2), **kwargs),
        ],
        ids=["reshape", "reshape-2d", "flatten", "unflatten", "unflatten-dim0"],
    )
    @pytest.mark.parametrize("names", [["a", "b"], [None, "b"], None])
    def test_inplace_shape_op_names(self, op, names):
        # inplace=True gives the dim names that the call without it gives
        def make():
            # the nested dim beyond the batch dims of td has a name of its own
            return TensorDict(
                x=torch.zeros(2, 3, 4),
                sub=TensorDict(
                    y=torch.zeros(2, 3, 4),
                    batch_size=[2, 3, 4],
                    names=[*(names or [None, None]), "z"],
                ),
                batch_size=[2, 3],
                names=names,
            )

        ref = op(make())
        td = make()
        op(td, inplace=True)
        assert td.batch_size == ref.batch_size
        assert td.names == ref.names
        assert td["sub"].names == ref["sub"].names

    @pytest.mark.parametrize(
        "op,call",
        [
            ("reshape", lambda td: td.reshape(3, 2, inplace=True)),
            ("flatten", lambda td: td.flatten(inplace=True)),
            ("unflatten", lambda td: td.unflatten(1, (3, 1), inplace=True)),
            ("repeat", lambda td: td.repeat(2, 1, inplace=True)),
            (
                "repeat_interleave",
                lambda td: td.repeat_interleave(2, dim=0, inplace=True),
            ),
            (
                "gather",
                lambda td: td.gather(
                    1, torch.tensor([[2, 1, 0], [0, 2, 1]]), inplace=True
                ),
            ),
            (
                "masked_select",
                lambda td: td.masked_select(
                    torch.tensor([[True, False, True], [False, True, True]]),
                    inplace=True,
                ),
            ),
        ],
    )
    @pytest.mark.parametrize("stack_type", ["non_tensor_stack", "lazy_stack"])
    @pytest.mark.parametrize(
        "container", ["tensordict", "nested_tensordict", "nested_tensorclass"]
    )
    def test_inplace_shape_op_nested_lazy_stack_unchanged(
        self, op, call, stack_type, container
    ):
        # The tensor leaf "x" comes before the lazy entry "s" in key order, so
        # a check that runs only when "s" is reached would rewrite "x" first.
        # The nested containers also hold a tensor leaf "z" before "s".
        @tensorclass
        class Holder:
            z: torch.Tensor
            s: Any

        if stack_type == "non_tensor_stack":
            s = NonTensorStack.from_list([["a", "b", "c"], ["d", "e", "f"]])
        else:
            s = lazy_stack(
                [
                    TensorDict(y=torch.arange(3) + 10 * i, batch_size=[3])
                    for i in range(2)
                ]
            )
        x = torch.arange(6).view(2, 3)
        if container == "tensordict":
            td = TensorDict(x=x, s=s, batch_size=[2, 3])
            holder = td
            key = "s"
        else:
            z = torch.arange(6).view(2, 3) + 10
            cls = TensorDict if container == "nested_tensordict" else Holder
            td = TensorDict(x=x, n=cls(z=z, s=s, batch_size=[2, 3]), batch_size=[2, 3])
            holder = td.get("n")
            if container == "nested_tensorclass":
                holder = holder._tensordict
            key = ("n", "s")
        assert list(td.keys()) == ["x", "s" if container == "tensordict" else "n"]
        ref = td.clone()
        with pytest.raises(NotImplementedError, match=rf"{op}\(inplace=True\)") as err:
            call(td)
        assert td.batch_size == torch.Size([2, 3])
        assert torch.equal(td["x"], ref["x"])
        if container != "tensordict":
            assert holder.batch_size == torch.Size([2, 3])
            assert torch.equal(holder["z"], z)
        assert holder.get("s") is s
        assert s.batch_size == torch.Size([2, 3])
        if stack_type == "non_tensor_stack":
            assert s.tolist() == [["a", "b", "c"], ["d", "e", "f"]]
        else:
            assert torch.equal(s["y"], torch.tensor([[0, 1, 2], [10, 11, 12]]))
        assert f"found a {type(s).__name__} at key {key!r}" in str(err.value)
        assert "inplace=False" in str(err.value)

    @legacy_lazy_mode()
    @pytest.mark.parametrize(
        "op,call",
        [
            ("reshape", lambda td: td.reshape(3, 2, inplace=True)),
            ("flatten", lambda td: td.flatten(inplace=True)),
            ("unflatten", lambda td: td.unflatten(1, (3, 1), inplace=True)),
            ("repeat", lambda td: td.repeat(2, 1, inplace=True)),
            (
                "repeat_interleave",
                lambda td: td.repeat_interleave(2, dim=0, inplace=True),
            ),
            (
                "gather",
                lambda td: td.gather(
                    1, torch.tensor([[2, 1, 0], [0, 2, 1]]), inplace=True
                ),
            ),
            (
                "masked_select",
                lambda td: td.masked_select(
                    torch.tensor([[True, False, True], [False, True, True]]),
                    inplace=True,
                ),
            ),
        ],
    )
    @pytest.mark.parametrize("view", ["permute", "transpose"])
    def test_inplace_shape_op_nested_legacy_lazy_view(self, op, call, view):
        # The legacy lazy views refuse these ops before anything is rewritten.
        src = TensorDict(y=torch.arange(6).view(3, 2), batch_size=[3, 2])
        x = torch.arange(6).view(2, 3)
        td = TensorDict(x=x, batch_size=[2, 3])
        td["s"] = src.permute(1, 0) if view == "permute" else src.transpose(1, 0)
        ref = td.to_tensordict()
        with pytest.raises(NotImplementedError, match=rf"{op}\(inplace=True\)"):
            call(td)
        assert td.batch_size == torch.Size([2, 3])
        assert torch.equal(td["x"], x)
        assert torch.equal(td["s", "y"], ref["s", "y"])

    @pytest.mark.parametrize("op", ["reshape", "repeat_interleave"])
    @pytest.mark.parametrize("view", ["permute", "unsqueeze", "nested_permute"])
    def test_inplace_reshape_legacy_lazy_view_keeps_source(self, op, view):
        # Found while fixing #3371: the in-place call writes the reshaped leaves
        # into the view's source, whose batch size stays.
        src = TensorDict(y=torch.arange(24).view(3, 2, 4), batch_size=[3, 2])
        with legacy_lazy_mode():
            td = src.unsqueeze(0) if view == "unsqueeze" else src.permute(1, 0)
        if view == "nested_permute":
            td = TensorDict(s=td, batch_size=[2, 3])
        args = {"reshape": (-1,), "repeat_interleave": (2, 0)}[op]
        try:
            getattr(td, op)(*args, inplace=True)
        except NotImplementedError:
            pass
        assert src.batch_size == (3, 2)
        assert src["y"].shape == (3, 2, 4)
        assert src.to_tensordict()["y"].shape == (3, 2, 4)

    @pytest.mark.parametrize("op", ["reshape", "repeat_interleave"])
    @pytest.mark.parametrize(
        "view", ["permute", "transpose", "unsqueeze", "squeeze", "view"]
    )
    @pytest.mark.parametrize("container", ["view", "tensordict", "tensorclass"])
    def test_inplace_reshape_repeat_interleave_legacy_lazy_view_raises(
        self, op, view, container
    ):
        # #3406: on a legacy lazy view these wrote the reshaped leaves into the
        # view's source, whose batch size stayed. They now raise
        # NotImplementedError before any write, as flatten and repeat do, on
        # the view and on a tensordict or tensorclass that holds it.
        @tensorclass
        class Holder:
            s: Any

        if view == "squeeze":
            src = TensorDict(y=torch.arange(24).view(3, 1, 2, 4), batch_size=[3, 1, 2])
        else:
            src = TensorDict(y=torch.arange(24).view(3, 2, 4), batch_size=[3, 2])
        src_batch_size = src.batch_size
        src_y = src["y"].clone()
        with legacy_lazy_mode():
            s = {
                "permute": lambda: src.permute(1, 0),
                "transpose": lambda: src.transpose(0, 1),
                "unsqueeze": lambda: src.unsqueeze(0),
                "squeeze": lambda: src.squeeze(1),
                "view": lambda: src.view(6),
            }[view]()
        assert isinstance(s, _CustomOpTensorDict)
        if container == "view":
            td = s
            match = f"{op}.inplace=True. is not supported on {type(s).__name__};"
        else:
            cls = TensorDict if container == "tensordict" else Holder
            td = cls(s=s, batch_size=s.batch_size)
            match = (
                f"{op}.inplace=True. is not supported on a tensordict that holds "
                f"a lazy tensordict .*found a {type(s).__name__} at key 's'"
            )
        batch_size = td.batch_size
        args = {"reshape": (batch_size.numel(), 1), "repeat_interleave": (2, 0)}[op]
        with pytest.raises(NotImplementedError, match=match):
            getattr(td, op)(*args, inplace=True)
        assert td.batch_size == batch_size
        assert s.batch_size == batch_size
        assert src.batch_size == src_batch_size
        assert torch.equal(src["y"], src_y)
        assert torch.equal(src.to_tensordict()["y"], src_y)
        if container == "view" and op == "reshape":
            # an invalid shape raises the in-place error too
            for shape in [(7,), (-1, -1), (-2,), (2.5,), ({"a": 1},), ("ab",)]:
                with pytest.raises(NotImplementedError, match=match):
                    td.reshape(*shape, inplace=True)
        # a reshape that keeps the batch size still returns self
        assert td.reshape(batch_size, inplace=True) is td

    @pytest.mark.parametrize("inplace", [True, False])
    def test_unflatten_minus_one(self, inplace):
        # The -1 is inferred, as in torch.unflatten
        td = TensorDict(
            {"a": torch.zeros(2, 6, 4), "b": {"c": torch.zeros(2, 6)}}, [2, 6]
        )
        out = td.unflatten(1, (3, -1), inplace=inplace)
        assert out.batch_size == out["b"].batch_size == (2, 3, 2)
        assert out["a"].shape == (2, 3, 2, 4)
        with pytest.raises(RuntimeError, match="don't multiply up"):
            TensorDict({}, [2, 6]).unflatten(1, (4, -1))
        # the -1 of a ragged dim stays
        assert TensorDict({}, [2, -1]).unflatten(1, (1, -1)).batch_size == (2, 1, -1)

    @pytest.mark.parametrize(
        "td_type", ["empty", "nested", "non_tensor", "lazy", "non_tensor_stack"]
    )
    @pytest.mark.parametrize("inplace", [True, False])
    def test_unflatten_wrong_element_count(self, td_type, inplace):
        # Without tensor leaves, nothing used to check the element count
        if td_type == "empty":
            td = TensorDict(batch_size=[3, 12])
        elif td_type == "nested":
            td = TensorDict(n=TensorDict(batch_size=[3, 12]), batch_size=[3, 12])
        elif td_type == "non_tensor":
            td = NonTensorData("x", batch_size=[3, 12])
        elif td_type == "lazy":
            td = lazy_stack([TensorDict(batch_size=[12]) for _ in range(3)])
        else:
            td = NonTensorStack(*[NonTensorData("x", batch_size=[12])] * 3)
        if inplace and td_type in ("lazy", "non_tensor_stack"):
            pytest.skip("lazy stacks have no in-place unflatten")
        with pytest.raises(
            RuntimeError,
            match=re.escape(
                "unflatten: Provided sizes [2, 7] don't multiply up to the size "
                "of dim 1 (12)"
            ),
        ):
            td.unflatten(-1, (2, 7), inplace=inplace)
        assert td.batch_size == (3, 12)
        assert td.unflatten(1, (4, 3)).batch_size == (3, 4, 3)
        assert TensorDict(batch_size=[0]).unflatten(0, (2, 0)).batch_size == (2, 0)
        with pytest.raises(RuntimeError, match="don't multiply up"):
            TensorDict(batch_size=[0]).unflatten(0, (2, 3))

    @pytest.mark.parametrize("inplace", [True, False])
    def test_contiguous_inplace(self, inplace):
        # Build a TD whose leaf is a non-contiguous view of a larger tensor.
        big = torch.arange(20).view(4, 5).float()
        td = TensorDict({"a": big[:, ::2]}, batch_size=[4, 3])
        assert not td["a"].is_contiguous()
        old_ptr = td["a"].data_ptr()
        out = td.contiguous(inplace=inplace)
        if inplace:
            assert out is td
        assert out["a"].is_contiguous()
        assert out["a"].data_ptr() != old_ptr
        assert torch.equal(out["a"], big[:, ::2].contiguous())

    def test_contiguous_inplace_lazy_stack_raises(self):
        lst = lazy_stack(
            [TensorDict({"x": torch.zeros(4)}, [4]) for _ in range(2)], dim=0
        )
        with pytest.raises(NotImplementedError, match="contiguous"):
            lst.contiguous(inplace=True)

    def test_contiguous_inplace_locked(self):
        # A locked tensordict whose leaves are contiguous keeps them; one with a
        # leaf to rebind raises
        td = TensorDict(
            {"a": torch.zeros(4, 3), "nested": {"b": torch.zeros(4, 3)}},
            batch_size=[4, 3],
        ).lock_()
        a = td["a"]
        assert td.contiguous(inplace=True) is td
        assert td.contiguous(canonical=True, inplace=True) is td
        assert td["a"] is a
        # an inplace op that returns the same leaves writes nothing either
        assert td.flatten(0, 0, inplace=True) is td
        assert td["a"] is a
        memmap_td = TensorDict(a=torch.zeros(4, 3), batch_size=[4, 3]).memmap_()
        assert memmap_td.flatten(0, 0, inplace=True) is memmap_td
        td = TensorDict(a=torch.zeros(3, 4).T, batch_size=[4]).lock_()
        with pytest.raises(RuntimeError, match="Cannot modify locked TensorDict"):
            td.contiguous(inplace=True)

    @pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
    def test_contiguous_inplace_persistent(self, tmp_path):
        h5 = PersistentTensorDict.from_dict(
            TensorDict(a=torch.zeros(3, 2), batch_size=[3]),
            filename=tmp_path / "file.h5",
        )
        with pytest.raises(
            NotImplementedError,
            match=r"contiguous\(inplace=True\) is not supported on PersistentTensorDict",
        ):
            h5.contiguous(inplace=True)
        h5.close()

    def test_pad_sequence_nontensor(self):
        d1 = TensorDict({"a": torch.tensor([1, 1]), "b": "asd"})
        d2 = TensorDict({"a": torch.tensor([2]), "b": "efg"})
        d = pad_sequence([d1, d2])
        assert (d["a"] == torch.tensor([[1, 1], [2, 0]])).all()
        assert d["b"] == ["asd", "efg"]

    @pytest.mark.parametrize("return_mask", [False, True])
    def test_pad_sequence_nontensor_batch_dim(self, return_mask):
        # pad_dim is a batch dim: non-tensor entries are padded as pad() pads
        # them, with None in the pad slots.
        d1 = TensorDict(
            {"a": torch.ones(3, 2), "b": "asd", ("c", "d"): "x"}, batch_size=[3]
        )
        d2 = TensorDict(
            {"a": torch.ones(5, 2), "b": "efg", ("c", "d"): "y"}, batch_size=[5]
        )
        d = pad_sequence([d1, d2], return_mask=return_mask)
        assert d.batch_size == torch.Size([2, 5])
        assert d.get("b").batch_size == torch.Size([2, 5])
        assert d.get("b").tolist() == [["asd"] * 3 + [None] * 2, ["efg"] * 5]
        assert d[0].get("b").tolist() == pad(d1, [0, 2]).get("b").tolist()
        assert d.get(("c", "d")).tolist() == [["x"] * 3 + [None] * 2, ["y"] * 5]
        if return_mask:
            assert d["masks", "a"].tolist() == [[True] * 3 + [False] * 2, [True] * 5]

    def test_pad_sequence_nontensor_out(self):
        # Non-tensor entries are padded only up to the batch size of out
        d1 = TensorDict({"a": torch.ones(3, 2), "b": "asd"}, batch_size=[3])
        d2 = TensorDict({"a": torch.ones(5, 2), "b": "efg"}, batch_size=[5])
        d = pad_sequence([d1, d2], out=TensorDict(batch_size=[2, 5]))
        assert d.get("b").tolist() == [["asd"] * 3 + [None] * 2, ["efg"] * 5]
        # an out without the pad dim keeps the stack as it is
        d = pad_sequence([d1, d2], out=TensorDict(batch_size=[2]))
        assert d.get("b").tolist() == [["asd"] * 3, ["efg"] * 5]
        # no tensor entries: nothing to pad to
        d = pad_sequence(
            [d1.exclude("a")[:3], d2.exclude("a")[:3]],
            out=TensorDict(batch_size=[2, 3]),
        )
        assert d.get("b").tolist() == [["asd"] * 3, ["efg"] * 3]

    @pytest.mark.parametrize("pad_dim", [0, -1])
    def test_pad_sequence_nontensor_only(self, pad_dim):
        # https://github.com/pytorch/tensordict/issues/2490
        d1 = TensorDict({"b": "asd", ("c", "d"): "x"}, batch_size=[3])
        d2 = TensorDict({"b": "efg", ("c", "d"): "y"}, batch_size=[5])
        d = pad_sequence([d1, d2], pad_dim=pad_dim)
        assert d.batch_size == torch.Size([2, 5])
        assert d.get("b").tolist() == [["asd"] * 3 + [None] * 2, ["efg"] * 5]
        assert d.get(("c", "d")).tolist() == [["x"] * 3 + [None] * 2, ["y"] * 5]

    def test_pad_sequence_single_nontensor(self):
        d1 = TensorDict({"a": torch.tensor([1, 1]), "b": "asd"})
        d = pad_sequence([d1])
        assert (d["a"] == torch.tensor([[1, 1]])).all()
        assert d["b"] == ["asd"]
        assert isinstance(d.get("b"), NonTensorStack)

    def test_pad_sequence_tensorclass_nontensor(self):
        @tensorclass
        class Sample:
            a: torch.Tensor
            b: str

        d1 = Sample(**{"a": torch.tensor([1, 1]), "b": "asd"}, batch_size=[])
        d2 = Sample(**{"a": torch.tensor([2]), "b": "efg"}, batch_size=[])
        d = pad_sequence([d1, d2])
        assert (d.a == torch.tensor([[1, 1], [2, 0]])).all()
        assert d.b == ["asd", "efg"]

    @pytest.mark.parametrize("make_mask", [True, ("bibbidi", "bobbidi", "boo"), False])
    @pytest.mark.parametrize("pad_val", [0, -1])
    def test_pad_sequence_pad_dim0(self, make_mask, pad_val):
        pad_dim = 0
        list_td = [
            TensorDict(
                {"a": torch.ones((2, 8, 8)), ("b", "c"): torch.ones((2, 3))}, [2]
            ),
            TensorDict(
                {"a": torch.full((4, 8, 8), 2), ("b", "c"): torch.full((4, 3), 2)},
                [4],
            ),
        ]
        padded_td = pad_sequence(
            list_td, pad_dim=pad_dim, return_mask=make_mask, padding_value=pad_val
        )
        assert padded_td.shape == torch.Size(
            [2, 4]
        )  # check the shape of the padded tensordict
        assert torch.all(
            padded_td["a"][0, :2, :, :] == 1
        )  # check the values of the first tensor
        assert torch.all(
            padded_td["a"][1, :, :, :] == 2
        )  # check the values of the second tensor
        assert padded_td["a"].shape == torch.Size(
            [2, 4, 8, 8]
        )  # check the shape of the padded tensor
        assert torch.all(padded_td["a"][0, 2:, :, :] == pad_val)  # check the padding
        assert padded_td["b", "c"].shape == torch.Size(
            [2, 4, 3]
        )  # check the shape of the padded tensor
        assert torch.all(padded_td["b", "c"][0, 2:, :] == pad_val)  # check the padding
        if make_mask:
            masks_key = "masks"
            if not isinstance(make_mask, bool):
                masks_key = make_mask
            padded_td_without_masks = pad_sequence(
                list_td, pad_dim=pad_dim, return_mask=False, padding_value=pad_val
            )
            assert masks_key in padded_td.keys(True)
            assert set(
                padded_td_without_masks.keys(include_nested=True, leaves_only=True)
            ) == set(padded_td[masks_key].keys(include_nested=True, leaves_only=True))
            assert not padded_td[masks_key, "a"].all()
            assert padded_td[masks_key, "a"].ndim == pad_dim + 2
            assert (padded_td["a"][padded_td[masks_key, "a"]] != pad_val).all()
            assert (padded_td["a"][~padded_td[masks_key, "a"]] == pad_val).all()
            assert not padded_td[masks_key, "b", "c"].all()
            assert padded_td[masks_key, "b", "c"].ndim == pad_dim + 2
            assert (
                padded_td["b", "c"][padded_td[masks_key, "b", "c"]] != pad_val
            ).all()
            assert (
                padded_td["b", "c"][~padded_td[masks_key, "b", "c"]] == pad_val
            ).all()
        else:
            assert "masks" not in padded_td.keys()

    # #3313
    @pytest.mark.parametrize(
        "return_mask, entry",
        [
            (True, "masks"),
            (True, ("masks", "a")),
            ("valid", "valid"),
            (("meta", "m"), ("meta", "m")),
            (("meta", "m"), ("meta", "m", "a")),
        ],
    )
    def test_pad_sequence_masks_key_clash(self, return_mask, entry):
        # The masks of return_mask would overwrite or mix with an entry of the
        # inputs at their key: pad_sequence raises, as collate does.
        samples = [
            TensorDict(x=torch.ones(n)).set(entry, torch.ones(n, dtype=torch.bool))
            for n in (2, 3)
        ]
        with pytest.raises(ValueError, match="would write its masks under"):
            pad_sequence(samples, return_mask=return_mask)
        # another masks key works, and keeps the entry
        padded = pad_sequence(samples, return_mask="other_masks")
        assert padded[entry].shape == (2, 3)
        assert padded["other_masks", "x"].tolist() == [[True, True, False], [True] * 3]

    @pytest.mark.parametrize("return_mask", [True, False])
    def test_pad_sequence_padding_value_mapping(self, return_mask):
        list_td = [
            TensorDict(
                {
                    "ids": torch.ones(n, dtype=torch.long),
                    ("b", "labels"): torch.ones(n, 2),
                    "other": torch.ones(n),
                }
            )
            for n in (2, 3)
        ]
        padded = pad_sequence(
            list_td,
            padding_value={"ids": 7, ("b", "labels"): -100, ("other",): 0.5},
            return_mask=return_mask,
        )
        assert padded["ids"].tolist() == [[1, 1, 7], [1, 1, 1]]
        assert (padded["b", "labels"][0, 2] == -100).all()
        assert padded["other"].tolist() == [[1, 1, 0.5], [1, 1, 1]]
        if return_mask:
            assert padded["masks", "ids"].tolist() == [
                [True, True, False],
                [True, True, True],
            ]
        # keys the mapping does not name are padded with 0
        padded = pad_sequence(list_td, padding_value={"ids": 7})
        assert padded["other"].tolist() == [[1, 1, 0], [1, 1, 1]]
        assert (padded["b", "labels"][0, 2] == 0).all()
        with pytest.raises(KeyError, match="name no entry"):
            pad_sequence(list_td, padding_value={"ids": 7, "missing": 1})
        with pytest.raises(KeyError, match="name no entry"):
            pad_sequence(list_td, padding_value={"b": 1})

    @pytest.mark.parametrize("make_mask", [True, False])
    def test_pad_sequence_pad_dim1(self, make_mask):
        pad_dim = 1
        list_td = [
            TensorDict(
                {"a": torch.ones((6, 3, 8)), ("b", "c"): torch.ones((6, 3))}, [6]
            ),
            TensorDict(
                {"a": torch.full((6, 5, 8), 2), ("b", "c"): torch.full((6, 7), 2)},
                [6],
            ),
        ]
        padded_td = pad_sequence(list_td, pad_dim=pad_dim, return_mask=make_mask)
        assert padded_td.shape == torch.Size(
            [2, 6]
        )  # check the shape of the padded tensordict
        assert padded_td["a"].shape == torch.Size(
            [2, 6, 5, 8]
        )  # check the shape of the padded tensor
        assert torch.all(
            padded_td["a"][0, :, :3, :] == 1
        )  # check the values of the first tensor
        assert torch.all(padded_td["a"][0, :, 3:, :] == 0)  # check the padding
        assert torch.all(
            padded_td["a"][1, :, :, :] == 2
        )  # check the values of the second tensor
        assert padded_td["b", "c"].shape == torch.Size(
            [2, 6, 7]
        )  # check the shape of the padded tensor
        assert torch.all(padded_td["b", "c"][0, :, 3:] == 0)  # check the padding
        if isinstance(make_mask, str) or make_mask:
            masks_key = "masks"
            if isinstance(make_mask, str):
                masks_key = make_mask
            padded_td_without_masks = pad_sequence(
                list_td, pad_dim=pad_dim, return_mask=False
            )
            assert masks_key in padded_td.keys()
            assert set(
                padded_td_without_masks.keys(include_nested=True, leaves_only=True)
            ) == set(padded_td[masks_key].keys(include_nested=True, leaves_only=True))
            assert not padded_td[masks_key, "a"].all()
            assert padded_td[masks_key, "a"].ndim == pad_dim + 2
            assert (padded_td["a"][padded_td[masks_key, "a"]] != 0).all()
            assert (padded_td["a"][~padded_td[masks_key, "a"]] == 0).all()
            assert not padded_td[masks_key, "b", "c"].all()
            assert padded_td[masks_key, "b", "c"].ndim == pad_dim + 2
            assert (padded_td["b", "c"][padded_td[masks_key, "b", "c"]] != 0).all()
            assert (padded_td["b", "c"][~padded_td[masks_key, "b", "c"]] == 0).all()
        else:
            assert "masks" not in padded_td.keys()

    def test_collate_dataloader(self):
        @tensorclass
        class Sample:
            x: torch.Tensor

        def load(samples):
            dl = torch.utils.data.DataLoader(  # noqa: TOR401
                samples, batch_size=4, collate_fn=collate
            )
            return next(iter(dl))

        # tensordicts with matching shapes stack densely
        tds = [
            TensorDict(a=torch.full((3,), i), nested=TensorDict(b=torch.zeros(2)))
            for i in range(8)
        ]
        batch = load(tds)
        assert type(batch) is TensorDict
        assert batch.batch_size == (4,)
        assert batch["nested", "b"].shape == (4, 2)
        assert (batch["a"][:, 0] == torch.arange(4)).all()
        # tensorclasses keep their type
        batch = load([Sample(x=torch.randn(3)) for _ in range(8)])
        assert type(batch) is Sample
        assert batch.x.shape == (4, 3)
        batch = load([Sample(x=torch.randn(n + 1)) for n in range(8)])
        assert isinstance(batch, Sample)
        assert [x.shape for x in batch.get("x", as_list=True)] == [
            (1,),
            (2,),
            (3,),
            (4,),
        ]
        # ragged tensordicts stack lazily
        batch = load([TensorDict(points=torch.randn(n + 1, 3)) for n in range(8)])
        assert isinstance(batch, LazyStackedTensorDict)
        assert [td["points"].shape for td in batch.tensordicts] == [
            (1, 3),
            (2, 3),
            (3, 3),
            (4, 3),
        ]
        # tuples, namedtuples and dicts recurse
        td, label = load([(TensorDict(a=torch.randn(3)), i) for i in range(8)])
        assert td.batch_size == (4,)
        assert (label == torch.arange(4)).all()
        Pair = namedtuple("Pair", ["td", "label"])
        batch = load([Pair(TensorDict(a=torch.randn(3)), i) for i in range(8)])
        assert type(batch) is Pair
        assert batch.td.batch_size == (4,)
        batch = load(
            [{"td": TensorDict(a=torch.randn(3)), "x": torch.ones(2)} for _ in range(8)]
        )
        assert batch["td"].batch_size == (4,)
        assert batch["x"].shape == (4, 2)
        # anything that is not a non-empty list is returned as is
        td = TensorDict(a=torch.zeros(4), batch_size=[4])
        assert collate(td) is td
        assert collate([]) == []

    def test_collate_default(self, monkeypatch):
        # The default collate_fn of a DataLoader stacks tensordicts and
        # tensorclasses as collate does.
        class Sample(TensorClass):
            x: torch.Tensor

        @tensorclass
        class Decorated:
            x: torch.Tensor

        def load(samples):
            dl = torch.utils.data.DataLoader(samples, batch_size=4)  # noqa: TOR401
            return next(iter(dl))

        for cls in (Sample, Decorated):
            batch = load([cls(x=torch.full((3,), i)) for i in range(8)])
            assert type(batch) is cls
            assert batch.batch_size == (4,)
            assert (batch.x[:, 0] == torch.arange(4)).all()
            batch, label = load([(cls(x=torch.randn(3)), i) for i in range(8)])
            assert type(batch) is cls
            assert batch.batch_size == (4,)
            assert (label == torch.arange(4)).all()
            # a dataset whose __getitems__ returns the batch
            batch = load(cls(x=torch.randn(8, 3), batch_size=[8]))
            assert type(batch) is cls
            assert batch.batch_size == (4,)
        batch = load(
            [TensorDict(a=torch.full((3,), i), b=TensorDict(c=i)) for i in range(8)]
        )
        assert type(batch) is TensorDict
        assert batch.batch_size == (4,)
        assert (batch["b", "c"] == torch.arange(4)).all()
        batch = load([TensorDict(a=torch.randn(n + 1)) for n in range(8)])
        assert isinstance(batch, LazyStackedTensorDict)
        assert batch.batch_size == (4,)
        batch = load(TensorDict(a=torch.randn(8, 3), batch_size=[8]))
        assert type(batch) is TensorDict
        assert batch.batch_size == (4,)
        # defining tensorclasses adds no keys to torch's map
        default_collate_fn_map = torch.utils.data._utils.collate.default_collate_fn_map
        keys = list(default_collate_fn_map)
        for i in range(4):
            type(f"Sub{i}", (TensorClass,), {"__annotations__": {"x": torch.Tensor}})
            tensorclass(type(f"Dec{i}", (), {"__annotations__": {"x": torch.Tensor}}))
        assert list(default_collate_fn_map) == keys
        # a collate function registered for a tensorclass type wins
        for cls in (Sample, Decorated):
            monkeypatch.setitem(
                default_collate_fn_map, cls, lambda batch, collate_fn_map: "mine"
            )
            assert load([cls(x=torch.zeros(3)) for _ in range(4)]) == "mine"

    def test_collate_default_base_registration(self, monkeypatch):
        # #3236: a collate function registered after tensordict's entries, for
        # TensorDictBase, TensorClass or a tensorclass base, wins.
        class Base(TensorClass):
            x: torch.Tensor

        class Sub(Base):
            pass

        def mine(batch, *, collate_fn_map=None):
            return "mine"

        default_collate = torch.utils.data.default_collate
        default_collate_fn_map = torch.utils.data._utils.collate.default_collate_fn_map
        td = TensorDict(a=torch.zeros(3))
        sub = Sub(x=torch.zeros(3))
        lazy = lazy_stack([td, td])
        batched = TensorDict(a=torch.zeros(4, 3), batch_size=[4])
        for key, samples, other in (
            (TensorDictBase, [td, td], [sub, sub]),
            (TensorDictBase, [lazy, lazy], [sub, sub]),
            (TensorDictBase, batched, [sub, sub]),
            (TensorClass, [sub, sub], [td, td]),
            (TensorClass, NonTensorStack("a", "b"), [td, td]),
            (Base, [sub, sub], [td, td]),
        ):
            with monkeypatch.context() as m:
                m.setitem(default_collate_fn_map, key, mine)
                assert default_collate(samples) == "mine"
                assert default_collate(other) != "mine"
        assert type(default_collate([sub, sub])) is Sub
        # a batch that mixes tensordicts and tensorclasses raises a TypeError
        for samples in ([td, sub], [sub, td]):
            with pytest.raises(TypeError, match="mixes tensorclass"):
                default_collate(samples)
        # but a non-tensor stack and non-tensor data stack together
        stack = NonTensorStack("a", "b")
        data = NonTensorData("c", batch_size=[2])
        assert default_collate([stack, data]).tolist() == [["a", "b"], ["c", "c"]]
        assert default_collate([data, stack]).tolist() == [["c", "c"], ["a", "b"]]

    def test_collate_default_different_tensorclasses(self):
        # #3306: the default collate of a batch of different tensorclasses
        # returned an instance of the first class, with no fields if the
        # classes had different ones. It raises a TypeError, unless one class
        # is a base of the others and has their fields.
        class A(TensorClass):
            x: torch.Tensor

        class SameFields(TensorClass):
            x: torch.Tensor

        class OtherFields(TensorClass):
            y: torch.Tensor

        @tensorclass
        class Decorated:
            x: torch.Tensor

        class Sub(A):
            pass

        class SubWithField(A):
            y: torch.Tensor

        default_collate = torch.utils.data.default_collate
        x = torch.zeros(3)
        a = A(x=x)
        for other in (
            SameFields(x=x),
            OtherFields(y=x),
            Decorated(x=x),
            SubWithField(x=x, y=x),
            NonTensorData("s"),
            MetaData("s"),
        ):
            for samples in ([a, other], [other, a], [a, a, other]):
                with pytest.raises(TypeError, match="different tensorclasses"):
                    default_collate(samples)
                loader = torch.utils.data.DataLoader(samples, batch_size=3)  # noqa: TOR401
                with pytest.raises(TypeError, match="different tensorclasses"):
                    next(iter(loader))
        # a subclass with the same fields stacks with its base class
        sub = Sub(x=torch.ones(3))
        batch = default_collate([a, sub])
        assert type(batch) is A
        assert (batch.x == torch.stack([x, sub.x])).all()
        batch = default_collate([sub, a])
        assert type(batch) is Sub
        assert (batch.x == torch.stack([sub.x, x])).all()
        # non-tensor data of different classes stack together
        batch = default_collate([NonTensorData("a"), MetaData("b")])
        assert batch.tolist() == ["a", "b"]

    @pytest.mark.parametrize(
        "first,other",
        [
            ("tensordict", "tensor"),
            ("tensordict", "dict"),
            ("tensordict", "None"),
            ("tensorclass", "tensor"),
        ],
    )
    def test_collate_default_mixed_with_other_types(self, first, other):
        # #3302: a batch that mixes a tensordict or a tensorclass with
        # something that is not a tensor collection raises a TypeError, as on
        # 0.15.2, not an AttributeError.
        class Sample(TensorClass):
            x: torch.Tensor

        elem = {
            "tensordict": TensorDict(a=torch.zeros(3)),
            "tensorclass": Sample(x=torch.zeros(3)),
        }[first]
        item = {
            "tensor": torch.zeros(3),
            "dict": {"a": torch.zeros(3)},
            "None": None,
        }[other]
        with pytest.raises(TypeError, match="mixes tensordicts or tensorclasses"):
            torch.utils.data.default_collate([elem, item])

    @pytest.mark.parametrize(
        "kind,batch_sizes",
        [
            ("tensordict", ([2], [])),
            ("tensordict", ([2, 3], [2])),
            ("tensorclass", ([2], [])),
        ],
    )
    def test_collate_default_different_batch_dims(self, kind, batch_sizes):
        # #3330: a batch of tensor collections with different numbers of batch
        # dims raises a TypeError, as on 0.15.2, not a RuntimeError.
        class Sample(TensorClass):
            x: torch.Tensor

        cls = {"tensordict": TensorDict, "tensorclass": Sample}[kind]
        key = {"tensordict": "a", "tensorclass": "x"}[kind]
        batch = [
            cls(**{key: torch.zeros(2, 3)}, batch_size=batch_size)
            for batch_size in batch_sizes
        ]
        dims = sorted(len(batch_size) for batch_size in batch_sizes)
        for samples in (batch, batch[::-1]):
            with pytest.raises(
                TypeError,
                match=re.escape(f"different numbers of batch dims: got {dims}"),
            ):
                torch.utils.data.default_collate(samples)

    @pytest.mark.parametrize(
        "case",
        ["ragged lazy stack", "devices", "leaf and nested", "leaf and non-tensor"],
    )
    def test_collate_default_unstackable_raises_type_error(self, case):
        # #3330: a batch of tensordicts that do not stack raises a TypeError,
        # as on 0.15.2, not the RuntimeError or AttributeError of the stack.
        z = torch.zeros
        first = TensorDict(a=z(2), batch_size=[2])
        second = {
            "ragged lazy stack": LazyStackedTensorDict(
                TensorDict(a=z(2)), TensorDict(a=z(3))
            ),
            "devices": TensorDict(a=z(2, device="meta"), batch_size=[2]),
            "leaf and nested": TensorDict(
                a=TensorDict(b=z(2), batch_size=[2]), batch_size=[2]
            ),
            "leaf and non-tensor": TensorDict(
                a=NonTensorData("x", batch_size=[2]), batch_size=[2]
            ),
        }[case]
        if case == "ragged lazy stack":
            first = TensorDict(a=z(2, 2), batch_size=[2])
            samples = [second, first]
        else:
            samples = [first, second]
        with pytest.raises(TypeError, match="do not stack") as info:
            torch.utils.data.default_collate(samples)
        assert isinstance(info.value.__cause__, (RuntimeError, AttributeError))

    def test_collate_default_registration(self):
        # tensordict adds two keys to torch's default_collate_fn_map, and keeps
        # the collate function that another library registered first.
        code = (
            "import torch.utils.data._utils.collate as c\n"
            "def other(batch, *, collate_fn_map=None):\n"
            "    return 'other'\n"
            "class Registered(dict):\n"
            "    def setdefault(self, key, default=None):\n"
            "        dict.setdefault(self, key, other)\n"
            "        return super().setdefault(key, default)\n"
            "before = dict(c.default_collate_fn_map)\n"
            "c.default_collate_fn_map = Registered(before)\n"
            "import tensordict\n"
            "added = [k for k in c.default_collate_fn_map if k not in before]\n"
            "print([k.__name__ for k in added])\n"
            "print(all(c.default_collate_fn_map[k] is v for k, v in before.items()))\n"
            "print(all(c.default_collate_fn_map[k] is other for k in added))\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines() == [
            "['TensorCollection', '_TensorClassCollateMarker']",
            "True",
            "True",
        ]

    def test_collate_keys(self):
        @tensorclass
        class Sample:
            ids: torch.Tensor
            score: torch.Tensor
            mask: TensorDict = None

        def load(samples, **kwargs):
            dl = torch.utils.data.DataLoader(  # noqa: TOR401
                samples, batch_size=3, collate_fn=functools.partial(collate, **kwargs)
            )
            return next(iter(dl))

        lengths = (2, 4, 3)
        tds = [
            TensorDict(
                ids=torch.ones(n, dtype=torch.long),
                nested=TensorDict(labels=torch.ones(n, 2)),
                points=torch.ones(n + 1, 3),
                score=torch.tensor(float(n)),
            )
            for n in lengths
        ]
        batch = load(
            tds,
            pad_keys={"ids": 7, ("nested", "labels"): -100},
            nested_keys=["points"],
            mask_key=("valid", "mask"),
        )
        assert type(batch) is TensorDict
        assert batch.batch_size == (3,)
        assert (batch["score"] == torch.tensor([2.0, 4.0, 3.0])).all()
        assert batch["ids"].tolist() == [[1, 1, 7, 7], [1, 1, 1, 1], [1, 1, 1, 7]]
        assert batch["nested", "labels"].shape == (3, 4, 2)
        assert (batch["nested", "labels"][0, 2:] == -100).all()
        assert batch["valid", "mask", "ids"].sum(-1).tolist() == list(lengths)
        assert set(batch["valid", "mask"].keys(True, True)) == {
            "ids",
            ("nested", "labels"),
        }
        assert batch["points"].is_nested
        assert [p.shape for p in batch["points"].unbind()] == [
            (n + 1, 3) for n in lengths
        ]
        # samples in tuples, and tensorclasses, which keep their type
        samples = [
            (Sample(ids=torch.ones(n, dtype=torch.long), score=torch.tensor(n)), n)
            for n in lengths
        ]
        batch, label = load(samples, pad_keys={"ids": 5}, mask_key="mask")
        assert type(batch) is Sample
        assert batch.ids.tolist() == [[1, 1, 5, 5], [1, 1, 1, 1], [1, 1, 1, 5]]
        assert batch.mask["ids"].sum(-1).tolist() == list(lengths)
        assert (label == torch.tensor(lengths)).all()
        batch, _ = load(samples, nested_keys=["ids"])
        assert type(batch) is Sample
        assert batch.ids.is_nested
        # errors
        with pytest.raises(KeyError, match="lacks"):
            collate(tds, pad_keys={"missing": 0})
        with pytest.raises(KeyError, match="lacks"):
            collate(tds, nested_keys=["missing"])
        with pytest.raises(ValueError, match="mask_key"):
            collate(tds, mask_key="mask")
        # the mask key must not be an entry of the samples
        for mask_key in ("score", "nested", ("nested", "labels")):
            with pytest.raises(ValueError, match="entry of a sample"):
                collate(tds, pad_keys={"ids": 0}, mask_key=mask_key)
        with pytest.raises(ValueError, match=r"\['ids'\] in both"):
            collate(tds, pad_keys={"ids": 0}, nested_keys=[("ids",)])
        # padding along a batch dim of the samples
        batched = [
            TensorDict(ids=torch.ones(n), x=torch.ones(n, 2), batch_size=[n])
            for n in lengths
        ]
        with pytest.raises(ValueError, match="batch dim of these samples"):
            collate(batched, pad_keys={"ids": 0, "x": 0})
        # an unnamed entry that varies in length stacks lazily
        with pytest.raises(ValueError, match="Name the entries that vary"):
            collate(tds, nested_keys=["points"])
        batch = collate(tds, nested_keys=["points", "ids", ("nested", "labels")])
        assert batch["ids"].is_nested

    @pytest.mark.parametrize("batch_dims", [1, 2])
    @pytest.mark.parametrize("pad_dim", [2, -2])
    @pytest.mark.parametrize("padding_side", ["right", "left"])
    @pytest.mark.parametrize("masks_key", ["masks", ("valid", "masks")])
    def test_pad_sequence_feature_dim_masks(
        self, batch_dims, pad_dim, padding_side, masks_key
    ):
        batch_size = [2, 3][:batch_dims]
        samples = [
            TensorDict(
                {
                    "keys": torch.full((2, 3, length, 4), float(length)),
                    ("nested", "values"): torch.full((2, 3, length, 5), float(length)),
                },
                batch_size=batch_size,
            )
            for length in (2, 5)
        ]
        padded = pad_sequence(
            samples,
            pad_dim=pad_dim,
            return_mask=True if masks_key == "masks" else masks_key,
            padding_side=padding_side,
        )
        valid = [True] * 2 + [False] * 3
        if padding_side == "left":
            valid.reverse()
        expected = (
            torch.tensor([valid, [True] * 5])
            .reshape(2, *([1] * batch_dims), 5)
            .expand(2, *batch_size, 5)
        )
        masks = padded.get(masks_key)
        for key in samples[0].keys(True, True):
            torch.testing.assert_close(masks.get(key), expected)
        self._assert_unpadded(
            unpad_sequence(padded.exclude(masks_key), masks, pad_dim=pad_dim),
            samples,
        )

    @pytest.mark.parametrize("batch_dims", [1, 2])
    @pytest.mark.parametrize("padding_side", ["right", "left"])
    def test_pad_sequence_negative_batch_pad_dim(self, batch_dims, padding_side):
        # https://github.com/pytorch/tensordict/issues/2938
        samples = []
        for length in (2, 5):
            batch_size = [2, length][-batch_dims:]
            samples.append(
                TensorDict(
                    {
                        "x": torch.randn(*batch_size, 4),
                        ("n", "y"): torch.randn(*batch_size, 3),
                    },
                    batch_size=batch_size,
                )
            )
        padded = pad_sequence(
            samples, pad_dim=-2, return_mask=True, padding_side=padding_side
        )
        expected = pad_sequence(
            samples,
            pad_dim=batch_dims - 1,
            return_mask=True,
            padding_side=padding_side,
        )
        assert padded.batch_size == expected.batch_size == (2, *[2, 5][-batch_dims:])
        assert (padded == expected).all()
        self._assert_unpadded(unpad_sequence(padded, pad_dim=-2), samples)

    def test_pad_sequence_negative_pad_dim_mixed_ranks(self):
        # https://github.com/pytorch/tensordict/issues/2938
        # pad_dim=-1 is the batch dim of "done" and a feature dim of "x": with
        # equal batch sizes, only "x" needs padding
        samples = [
            TensorDict(
                {"done": torch.ones(3, dtype=torch.bool), "x": torch.ones(3, n)}, [3]
            )
            for n in (2, 5)
        ]
        padded = pad_sequence(samples, pad_dim=-1, return_mask=True)
        assert padded.batch_size == (2, 3)
        assert (padded["done"] == 1).all()
        assert padded["x"].shape == (2, 3, 5)
        assert padded["masks", "done"].shape == (2, 3)
        assert padded["masks", "x"][0, 0].tolist() == [True] * 2 + [False] * 3
        self._assert_unpadded(unpad_sequence(padded, pad_dim=-1), samples)
        # pad_dim=-2 is batch dim 0 of "a" and batch dim 1 of "b"
        samples = [
            TensorDict({"a": torch.randn(3, 3), "b": torch.randn(3, 3, 4)}, [3, 3])
            for _ in range(2)
        ]
        padded = pad_sequence(samples, pad_dim=-2)
        assert (padded == torch.stack(samples)).all()
        # with different batch sizes, no padding is consistent with every entry
        samples = [
            TensorDict({"done": torch.ones(n), "x": torch.ones(n, 4)}, [n])
            for n in (2, 5)
        ]
        with pytest.raises(ValueError, match="the batch cannot be padded"):
            pad_sequence(samples, pad_dim=-1)
        assert pad_sequence(samples, pad_dim=0).batch_size == (2, 5)
        with pytest.raises(IndexError, match="pad_dim=-2 is out of range"):
            pad_sequence(samples, pad_dim=-2)

    @pytest.mark.parametrize("pad_dim", [1, -1])
    @pytest.mark.parametrize("return_mask", [False, True])
    def test_pad_sequence_different_batch_dims(self, pad_dim, return_mask):
        # https://github.com/pytorch/tensordict/issues/2938
        # dim 1 of "x" is a feature dim of a and a batch dim of b: the batch
        # is not padded, and the result keeps the first sample's batch
        a = TensorDict({"x": torch.arange(12.0).view(3, 4)}, [3])
        b = TensorDict({"x": torch.arange(12.0).view(3, 4) + 100}, [3, 4])
        for samples in ([a, b], [b, a]):
            padded = pad_sequence(samples, pad_dim=pad_dim, return_mask=return_mask)
            assert padded.batch_size == (2, *samples[0].batch_size)
            assert (padded["x"] == torch.stack([td["x"] for td in samples])).all()
            if return_mask:
                assert padded["masks", "x"].all()

    def test_pad_sequence_different_batch_dims_out(self):
        # https://github.com/pytorch/tensordict/issues/2938
        # with out=, the result has out's batch, so an entry longer than the
        # first sample's batch is padded into it, as on main
        s0 = TensorDict({"a": torch.ones(2, 3)}, [2, 3])
        s1 = TensorDict({"a": torch.ones(2, 5)}, [2])
        for pad_dim in (1, -1):
            padded = pad_sequence(
                [s0, s1], pad_dim=pad_dim, out=TensorDict(batch_size=[2, 2])
            )
            assert padded.batch_size == (2, 2)
            assert padded["a"].shape == (2, 2, 5)
            assert padded["a"][0, :, :3].all() and not padded["a"][0, :, 3:].any()
            assert padded["a"][1].all()

    def test_pad_sequence_masks_padded_once(self):
        # https://github.com/pytorch/tensordict/issues/2939
        samples = [
            TensorDict({"a": torch.ones(n), ("b", "c"): torch.ones(n, 2)}, [n])
            for n in range(1, 6)
        ]
        with mock.patch(
            "torch.nn.utils.rnn.pad_sequence", wraps=torch.nn.utils.rnn.pad_sequence
        ) as padder:
            padded = pad_sequence(samples, return_mask=True)
        # one call per entry and one per mask, whatever the number of samples
        assert padder.call_count == 4
        assert padded["masks", "b", "c"].tolist() == [
            [True] * n + [False] * (5 - n) for n in range(1, 6)
        ]

    def test_pad_sequence_ops_per_sample(self):
        # A mask is a view of one value until it is padded, and only an entry
        # whose pad_dim is not its first dim is transposed
        class CountOps(TorchDispatchMode):
            def __init__(self):
                super().__init__()
                self.count = defaultdict(int)

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                self.count[func.overloadpacket.__name__] += 1
                return func(*args, **(kwargs or {}))

        def count_ops(n):
            samples = [
                TensorDict(a=torch.ones(i, 2), b=torch.ones(i)) for i in range(n)
            ]
            with CountOps() as mode:
                pad_sequence(samples, return_mask=True)
            return mode.count["ones"], mode.count["transpose"]

        assert count_ops(5) == count_ops(2)

    def test_pad_sequence_padding_side(self):
        # https://github.com/pytorch/tensordict/issues/2808
        d1 = TensorDict(
            {"a": torch.ones(2, 3), ("b", "c"): torch.ones(2), "s": "x"}, [2]
        )
        d2 = TensorDict(
            {"a": torch.full((4, 3), 2.0), ("b", "c"): torch.full((4,), 2.0)}, [4]
        )
        d2["s"] = "y"
        right = pad_sequence([d1, d2], return_mask=True)
        assert (
            pad_sequence([d1, d2], return_mask=True, padding_side="right") == right
        ).all()
        left = pad_sequence([d1, d2], return_mask=True, padding_side="left")
        assert left.batch_size == torch.Size([2, 4])
        assert left["b", "c"].tolist() == [[0, 0, 1, 1], [2, 2, 2, 2]]
        assert (left["a"][0, :2] == 0).all() and (left["a"][0, 2:] == 1).all()
        assert left["masks", "a"].tolist() == [[False, False, True, True], [True] * 4]
        assert left["masks", "b", "c"].tolist() == left["masks", "a"].tolist()
        assert left.get("s").tolist() == [[None, None, "x", "x"], ["y"] * 4]
        # pad dim after the batch dims
        left = pad_sequence(
            [TensorDict(a=torch.ones(2, n), batch_size=[2]) for n in (1, 3)],
            pad_dim=1,
            return_mask=True,
            padding_side="left",
        )
        assert left.batch_size == torch.Size([2, 2])
        assert left["a"][0].tolist() == [[0, 0, 1], [0, 0, 1]]
        assert left["masks", "a"][0].tolist() == [[False, False, True]] * 2
        with pytest.raises(ValueError, match="padding_side must be"):
            pad_sequence([d1, d2], padding_side="top")

    @staticmethod
    def _assert_unpadded(samples, tds):
        assert isinstance(samples, LazyStackedTensorDict)
        assert samples.stack_dim == 0
        assert len(samples.tensordicts) == len(tds)
        expected = lazy_stack(tds)
        assert set(samples.keys(True, True)) == set(expected.keys(True, True))
        for sample, td in zip(samples.tensordicts, tds):
            assert sample.batch_size == td.batch_size
            for key in td.keys(True, True, is_leaf=is_leaf_nontensor):
                value = td.get(key)
                if is_non_tensor(value):
                    assert sample.get(key).tolist() == value.tolist()
                else:
                    assert torch.equal(sample.get(key), value), key

    @pytest.mark.parametrize("padding_side", ["right", "left"])
    @pytest.mark.parametrize("pad_dim", [0, 1, -1])
    def test_unpad_sequence(self, padding_side, pad_dim):
        # https://github.com/pytorch/tensordict/issues/2808
        if pad_dim == 0:
            # the batch dim is padded: non-tensor entries are padded too
            tds = [
                TensorDict(
                    {"a": torch.randn(n, 3), ("b", "c"): torch.randn(n), "s": "x"},
                    [n],
                )
                for n in (2, 5, 3)
            ]
        elif pad_dim == 1:
            tds = [
                TensorDict(
                    {
                        "a": torch.randn(4, n, 3),
                        ("b", "c"): torch.randn(4, n),
                        "s": "x",
                    },
                    [4],
                )
                for n in (2, 5, 3)
            ]
        else:
            tds = [
                TensorDict(
                    {"a": torch.randn(3, n), ("b", "c"): torch.randn(2, n), "s": "x"}
                )
                for n in (2, 5, 3)
            ]
        padded = pad_sequence(
            tds, pad_dim=pad_dim, return_mask=True, padding_side=padding_side
        )
        samples = unpad_sequence(padded, pad_dim=pad_dim)
        assert "masks" not in samples.keys()
        self._assert_unpadded(samples, tds)
        # the masks can be passed: everything in padded is unpadded
        samples = unpad_sequence(
            padded.exclude("masks"), padded["masks"], pad_dim=pad_dim
        )
        self._assert_unpadded(samples, tds)

    def test_unpad_sequence_mask(self):
        # https://github.com/pytorch/tensordict/issues/2808
        tds = [
            TensorDict({"a": torch.randn(n, 3), "b": torch.randn(n)}) for n in (2, 4)
        ]
        padded = pad_sequence(tds, return_mask="valid", padding_side="left")
        with pytest.raises(ValueError, match="needs a mask"):
            unpad_sequence(padded)
        mask = padded["valid"]
        padded = padded.exclude("valid")
        self._assert_unpadded(unpad_sequence(padded, mask), tds)
        # one tensor mask for every entry
        self._assert_unpadded(unpad_sequence(padded, mask["b"]), tds)
        with pytest.raises(ValueError, match="shape"):
            unpad_sequence(padded, mask["b"][0])
        with pytest.raises(ValueError, match="shape"):
            unpad_sequence(padded, mask["b"][:1])
        # a second dim that is not the padded length
        with pytest.raises(ValueError, match="shape"):
            unpad_sequence(padded, mask["b"][:, 1:])
        with pytest.raises(ValueError, match="shape"):
            unpad_sequence(padded, torch.cat([mask["b"], mask["b"]], -1))
        # the same when the batch was padded
        batch_padded = pad_sequence(
            [TensorDict(a=torch.randn(n, 3), batch_size=[n]) for n in (2, 4)]
        )
        with pytest.raises(ValueError, match="shape"):
            unpad_sequence(batch_padded, mask["b"][:, 1:])
        with pytest.raises(ValueError, match="shape"):
            unpad_sequence(batch_padded, torch.cat([mask["b"], mask["b"]], -1))
        with pytest.raises(ValueError, match="batch dimension"):
            unpad_sequence(padded[0], mask)
        with pytest.raises(KeyError, match="'a'"):
            unpad_sequence(padded, mask.exclude("a"))
        # marked positions that are not one run per row
        holes = torch.tensor([[True, False, True, False], [True] * 4])
        with pytest.raises(ValueError, match="contiguous"):
            unpad_sequence(padded, holes)
        with pytest.raises(ValueError, match="contiguous"):
            unpad_sequence(padded, TensorDict(a=holes, b=holes, batch_size=[2]))
        # a lazy stack is not changed
        stack = lazy_stack(list(padded.unbind(0)))
        self._assert_unpadded(unpad_sequence(stack, mask), tds)
        assert stack.tensordicts[0]["a"].shape == torch.Size([4, 3])

    @pytest.mark.parametrize("batch_size", [[], [0]])
    def test_unpad_sequence_empty(self, batch_size):
        # https://github.com/pytorch/tensordict/issues/2808
        # every sample has length 0 along pad_dim
        tds = [TensorDict(a=torch.zeros(0, 3), batch_size=batch_size)] * 2
        samples = unpad_sequence(pad_sequence(tds, return_mask=True))
        self._assert_unpadded(samples, tds)

    def _assert_grouped(self, td, key, values, groups):
        assert isinstance(groups, tuple)
        assert len(groups) == len(values)
        index = torch.arange(td.shape[0])
        for value, group in zip(values, groups):
            assert type(group) is type(td)
            mask = td.get(key) == value
            if mask.ndim > 1:
                mask = mask.flatten(1).all(1)
            assert (group == td[mask]).all()
            # rows keep their original order
            assert (group["index"] == index[mask]).all()

    def test_group_by(self):
        # https://github.com/pytorch/tensordict/issues/3089
        uid = torch.tensor([2, 0, 2, 1, 0, 2])
        td = TensorDict(
            uid=uid,
            index=torch.arange(6),
            obs=torch.randn(6, 4, 3),
            nested=TensorDict(uid=uid % 2, batch_size=[6]),
            batch_size=[6],
        )
        values, groups = group_by(td, "uid")
        assert (values == torch.tensor([0, 1, 2])).all()
        assert [group.batch_size for group in groups] == [
            torch.Size([2]),
            torch.Size([1]),
            torch.Size([3]),
        ]
        self._assert_grouped(td, "uid", values, groups)
        # nested keys
        values, groups = group_by(td, ("nested", "uid"))
        assert (values == torch.tensor([0, 1])).all()
        assert (groups[0]["index"] == torch.tensor([0, 1, 2, 4, 5])).all()
        assert (groups[1]["index"] == torch.tensor([3])).all()
        # entries with trailing dims are compared row by row
        td["pair"] = torch.tensor([[1, 0], [0, 1], [1, 0], [0, 1], [0, 0], [1, 0]])
        values, groups = group_by(td, "pair")
        assert (values == torch.tensor([[0, 0], [0, 1], [1, 0]])).all()
        self._assert_grouped(td, "pair", values, groups)
        # several batch dims: rows along the first one
        td2 = TensorDict(
            uid=uid.unsqueeze(-1).expand(6, 2),
            index=torch.arange(6).unsqueeze(-1).expand(6, 2),
            batch_size=[6, 2],
        )
        values, groups = group_by(td2, "uid")
        assert (values == torch.tensor([[0, 0], [1, 1], [2, 2]])).all()
        assert [group.batch_size for group in groups] == [
            torch.Size([2, 2]),
            torch.Size([1, 2]),
            torch.Size([3, 2]),
        ]
        assert (groups[2]["index"][:, 0] == torch.tensor([0, 2, 5])).all()

    def test_group_by_lazy_stack(self):
        tds = [
            TensorDict(uid=torch.tensor(i % 3), index=torch.tensor(i), x=torch.zeros(i))
            for i in range(5)
        ]
        stack = lazy_stack(tds)
        values, groups = group_by(stack, "uid")
        assert (values == torch.tensor([0, 1, 2])).all()
        assert all(isinstance(group, LazyStackedTensorDict) for group in groups)
        assert (groups[0]["index"] == torch.tensor([0, 3])).all()
        assert [td["x"].shape for td in groups[1].tensordicts] == [
            torch.Size([1]),
            torch.Size([4]),
        ]
        assert (groups[2]["index"] == torch.tensor([2])).all()

    def test_group_by_tensorclass(self):
        @tensorclass
        class Sample:
            uid: torch.Tensor
            index: torch.Tensor
            name: str

        sample = Sample(
            uid=torch.tensor([1, 0, 1]),
            index=torch.arange(3),
            name=NonTensorStack("b", "a", "b"),
            batch_size=[3],
        )
        values, groups = group_by(sample, "uid")
        assert (values == torch.tensor([0, 1])).all()
        assert all(type(group) is Sample for group in groups)
        assert (groups[0].index == torch.tensor([1])).all()
        assert (groups[1].index == torch.tensor([0, 2])).all()
        # a non-tensor field
        values, groups = group_by(sample, "name")
        assert values == ["a", "b"]
        assert all(type(group) is Sample for group in groups)
        assert (groups[0].index == torch.tensor([1])).all()
        assert (groups[1].index == torch.tensor([0, 2])).all()

        # a field of a nested tensorclass
        @tensorclass
        class Outer:
            inner: Sample

        outer = Outer(inner=sample, batch_size=[3])
        values, groups = group_by(outer, ("inner", "name"))
        assert values == ["a", "b"]
        assert all(type(group) is Outer for group in groups)
        assert (groups[1].inner.index == torch.tensor([0, 2])).all()
        # one value for every row
        sample.name = "x"
        values, groups = group_by(sample, "name")
        assert values == ["x"]
        assert (groups[0].index == torch.arange(3)).all()

    def test_group_by_non_tensor(self):
        td = TensorDict(
            uid=NonTensorStack("b", "a", "b", "c"),
            index=torch.arange(4),
            batch_size=[4],
        )
        values, groups = group_by(td, "uid")
        assert values == ["a", "b", "c"]
        assert [group["index"].tolist() for group in groups] == [[1], [0, 2], [3]]
        assert groups[1].get("uid").tolist() == ["b", "b"]
        # a single value for every row
        td["same"] = NonTensorData("x", batch_size=[4])
        values, groups = group_by(td, "same")
        assert values == ["x"]
        assert groups[0]["index"].tolist() == [0, 1, 2, 3]
        td["dicts"] = NonTensorStack(*[{"a": 0}] * 4)
        with pytest.raises(TypeError, match="hashable and sortable"):
            group_by(td, "dicts")

    @pytest.mark.parametrize("shape", [[0], [0, 3]])
    def test_group_by_empty(self, shape):
        td = TensorDict(uid=torch.zeros(shape, dtype=torch.long), batch_size=[0])
        values, groups = group_by(td, "uid")
        assert values.shape == torch.Size([0, *shape[1:]])
        assert groups == ()

    def test_group_by_errors(self):
        td = TensorDict(
            uid=torch.zeros(3), sub=TensorDict(batch_size=[3]), batch_size=[3]
        )
        with pytest.raises(KeyError, match="no entry"):
            group_by(td, "missing")
        with pytest.raises(KeyError, match="no entry"):
            group_by(td, ("sub", "missing"))
        with pytest.raises(TypeError, match="tensor or non-tensor entry"):
            group_by(td, "sub")
        with pytest.raises(ValueError, match="batch dimension"):
            group_by(td[0], "uid")

    @pytest.mark.parametrize("count_duplicates", [False, True])
    def test_param_count(self, count_duplicates):
        td = TensorDict(a=torch.randn(3), b=torch.randn(6))
        td["c"] = td["a"]
        assert len(td._values_list(True, True)) == 3
        if count_duplicates:
            assert td.param_count(count_duplicates=count_duplicates) == 12
        else:
            assert td.param_count(count_duplicates=count_duplicates) == 9

    @pytest.mark.parametrize("device", get_available_devices())
    def test_permute(self, device):
        torch.manual_seed(1)
        d = {
            "a": torch.randn(4, 5, 6, 9, device=device),
            "b": torch.randn(4, 5, 6, 7, device=device),
            "c": torch.randn(4, 5, 6, device=device),
        }
        td1 = TensorDict(batch_size=(4, 5, 6), source=d)
        td2 = torch.permute(td1, dims=(2, 1, 0))
        assert td2.shape == torch.Size((6, 5, 4))
        assert td2["a"].shape == torch.Size((6, 5, 4, 9))

        td2 = torch.permute(td1, dims=(-1, -3, -2))
        assert td2.shape == torch.Size((6, 4, 5))
        assert td2["c"].shape == torch.Size((6, 4, 5))

        td2 = torch.permute(td1, dims=(0, 1, 2))
        assert td2["a"].shape == torch.Size((4, 5, 6, 9))

    @pytest.mark.parametrize("device", get_available_devices())
    @legacy_lazy_mode()
    def test_permute_applied_twice(self, device):
        torch.manual_seed(1)
        d = {
            "a": torch.randn(4, 5, 6, 9, device=device),
            "b": torch.randn(4, 5, 6, 7, device=device),
            "c": torch.randn(4, 5, 6, device=device),
        }
        td1 = TensorDict(batch_size=(4, 5, 6), source=d)
        td2 = torch.permute(td1, dims=(2, 1, 0))
        td3 = torch.permute(td2, dims=(2, 1, 0))
        assert td3 is td1
        td1 = TensorDict(batch_size=(4, 5, 6), source=d)
        td2 = torch.permute(td1, dims=(2, 1, 0))
        td3 = torch.permute(td2, dims=(0, 1, 2))
        assert td3 is not td1

    @pytest.mark.parametrize("device", get_available_devices())
    @legacy_lazy_mode()
    def test_permute_exceptions_legacy(self, device):
        torch.manual_seed(1)
        d = {
            "a": torch.randn(4, 5, 6, 7, device=device),
            "b": torch.randn(4, 5, 6, 8, 9, device=device),
        }
        td1 = TensorDict(batch_size=(4, 5, 6), source=d)

        with pytest.raises(RuntimeError):
            td2 = td1.permute(1, 1, 0)
            _ = td2.shape

        with pytest.raises(RuntimeError):
            td2 = td1.permute(3, 2, 1, 0)
            _ = td2.shape

        with pytest.raises(RuntimeError):
            td2 = td1.permute(2, -1, 0)
            _ = td2.shape

        with pytest.raises(IndexError):
            td2 = td1.permute(2, 3, 0)
            _ = td2.shape

        with pytest.raises(IndexError):
            td2 = td1.permute(2, -4, 0)
            _ = td2.shape

        with pytest.raises(RuntimeError):
            td2 = td1.permute(2, 1)
            _ = td2.shape

    @pytest.mark.parametrize("device", get_available_devices())
    @set_lazy_legacy(False)
    def test_permute_exceptions(self, device):
        torch.manual_seed(1)
        d = {
            "a": torch.randn(4, 5, 6, 7, device=device),
            "b": torch.randn(4, 5, 6, 8, 9, device=device),
        }
        td1 = TensorDict(batch_size=(4, 5, 6), source=d)

        with pytest.raises(ValueError):
            td1.permute(1, 1, 0)

        with pytest.raises(ValueError):
            td1.permute(3, 2, 1, 0)

        with pytest.raises(ValueError):
            td1.permute(2, -1, 0)

        with pytest.raises(ValueError):
            td1.permute(2, 3, 0)

        with pytest.raises(ValueError):
            td1.permute(2, -4, 0)

        with pytest.raises(ValueError):
            td1.permute(2, 1)

    @pytest.mark.parametrize("device", get_available_devices())
    def test_permute_with_tensordict_operations(self, device):
        torch.manual_seed(1)
        d = {
            "a": torch.randn(20, 6, 9, device=device),
            "b": torch.randn(20, 6, 7, device=device),
            "c": torch.randn(20, 6, device=device),
        }
        td1 = TensorDict(batch_size=(20, 6), source=d).view(4, 5, 6).permute(2, 1, 0)
        assert td1.shape == torch.Size((6, 5, 4))

        d = {
            "a": torch.randn(4, 5, 6, 7, 9, device=device),
            "b": torch.randn(4, 5, 6, 7, 7, device=device),
            "c": torch.randn(4, 5, 6, 7, device=device),
        }
        td1 = TensorDict(batch_size=(4, 5, 6, 7), source=d)[
            :, :, :, torch.tensor([1, 2])
        ].permute(3, 2, 1, 0)
        assert td1.shape == torch.Size((2, 6, 5, 4))

        d = {
            "a": torch.randn(4, 5, 9, device=device),
            "b": torch.randn(4, 5, 7, device=device),
            "c": torch.randn(4, 5, device=device),
        }
        td1 = stack_td(
            [TensorDict(batch_size=(4, 5), source=d).clone() for _ in range(6)],
            2,
            contiguous=False,
        ).permute(2, 1, 0)
        assert td1.shape == torch.Size((6, 5, 4))

    @pytest.mark.parametrize("device", get_available_devices())
    def test_movedim(self, device):
        torch.manual_seed(1)
        d = {
            "a": torch.randn(4, 5, 6, 9, device=device),
            "b": torch.randn(4, 5, 6, 7, device=device),
            "c": torch.randn(4, 5, 6, device=device),
        }
        td1 = TensorDict(batch_size=(4, 5, 6), source=d)

        # Test single dim move
        td2 = td1.movedim(0, 2)
        assert td2.shape == torch.Size((5, 6, 4))
        assert td2["a"].shape == torch.Size((5, 6, 4, 9))

        # Verify matches torch.movedim behavior
        assert td2["a"].shape == torch.movedim(d["a"], 0, 2).shape

        # Test with negative indices
        td3 = td1.movedim(-1, 0)
        assert td3.shape == torch.Size((6, 4, 5))
        assert td3["c"].shape == torch.Size((6, 4, 5))

        # Test torch.movedim
        td4 = torch.movedim(td1, 0, 2)
        assert td4.shape == torch.Size((5, 6, 4))

        # Test tuple dims
        td5 = td1.movedim((0, 1), (2, 0))
        assert td5.shape == torch.Size((5, 6, 4))
        t_ref = torch.movedim(d["a"], (0, 1), (2, 0))
        assert td5["a"].shape == t_ref.shape

        # Test identity
        td6 = td1.movedim(1, 1)
        assert td6 is td1

        # Test moveaxis alias
        td7 = td1.moveaxis(0, 2)
        assert td7.shape == torch.Size((5, 6, 4))

        td8 = torch.moveaxis(td1, 0, 2)
        assert td8.shape == torch.Size((5, 6, 4))

    @pytest.mark.parametrize("device", get_available_devices())
    def test_movedim_exceptions(self, device):
        torch.manual_seed(1)
        d = {
            "a": torch.randn(4, 5, 6, 7, device=device),
            "b": torch.randn(4, 5, 6, 8, 9, device=device),
        }
        td1 = TensorDict(batch_size=(4, 5, 6), source=d)

        # Test out of range
        with pytest.raises(IndexError):
            td1.movedim(0, 5)

        with pytest.raises(IndexError):
            td1.movedim(5, 0)

        # Test duplicate source
        with pytest.raises(RuntimeError, match="repeated dim in source"):
            td1.movedim((0, 0), (1, 2))

        # Test duplicate destination
        with pytest.raises(RuntimeError, match="repeated dim in destination"):
            td1.movedim((0, 1), (2, 2))

        # Test mismatched lengths
        with pytest.raises(ValueError, match="same number of elements"):
            td1.movedim((0,), (1, 2))

    @pytest.mark.parametrize("device", get_available_devices())
    def test_movedim_with_tensordict_operations(self, device):
        torch.manual_seed(1)
        d = {
            "a": torch.randn(20, 6, 9, device=device),
            "b": torch.randn(20, 6, 7, device=device),
            "c": torch.randn(20, 6, device=device),
        }
        # Test with view
        td1 = TensorDict(batch_size=(20, 6), source=d).view(4, 5, 6).movedim(0, 2)
        assert td1.shape == torch.Size((5, 6, 4))

        # Test with stacked tensordict
        d2 = {
            "a": torch.randn(4, 5, 9, device=device),
            "b": torch.randn(4, 5, 7, device=device),
            "c": torch.randn(4, 5, device=device),
        }
        td2 = stack_td(
            [TensorDict(batch_size=(4, 5), source=d2).clone() for _ in range(6)],
            2,
            contiguous=False,
        ).movedim(0, 2)
        assert td2.shape == torch.Size((5, 6, 4))

    @pytest.mark.parametrize("device", get_available_devices())
    def test_swapaxes(self, device):
        torch.manual_seed(1)
        d = {
            "a": torch.randn(4, 5, 6, 9, device=device),
            "b": torch.randn(4, 5, 6, 7, device=device),
            "c": torch.randn(4, 5, 6, device=device),
        }
        td1 = TensorDict(batch_size=(4, 5, 6), source=d)

        # Test swapaxes
        td2 = td1.swapaxes(0, 2)
        assert td2.shape == torch.Size((6, 5, 4))
        assert td2["a"].shape == torch.Size((6, 5, 4, 9))

        # Verify matches torch.swapaxes behavior
        assert td2["a"].shape == torch.swapaxes(d["a"], 0, 2).shape

        # Test torch.swapaxes
        td3 = torch.swapaxes(td1, 0, 2)
        assert td3.shape == torch.Size((6, 5, 4))

        # Test swapdims alias
        td4 = td1.swapdims(0, 2)
        assert td4.shape == torch.Size((6, 5, 4))

        td5 = torch.swapdims(td1, 0, 2)
        assert td5.shape == torch.Size((6, 5, 4))

        # Test negative indices
        td6 = td1.swapaxes(-1, -3)
        assert td6.shape == torch.Size((6, 5, 4))

    @pytest.mark.parametrize("device", get_available_devices())
    def test_flip(self, device):
        torch.manual_seed(1)
        d = {
            "a": torch.arange(24, device=device).view(2, 3, 4),
            "b": torch.arange(6, device=device).view(2, 3),
        }
        td1 = TensorDict(batch_size=(2, 3), source=d)

        # Test flip single dim
        td2 = td1.flip(0)
        assert td2.shape == torch.Size((2, 3))
        assert (td2["b"] == torch.flip(d["b"], [0])).all()

        # Test flip multiple dims
        td3 = td1.flip((0, 1))
        assert td3.shape == torch.Size((2, 3))
        assert (td3["b"] == torch.flip(d["b"], [0, 1])).all()

        # Test torch.flip
        td4 = torch.flip(td1, (0,))
        assert td4.shape == torch.Size((2, 3))
        assert (td4["b"] == torch.flip(d["b"], [0])).all()

        # Test negative indices
        td5 = td1.flip(-1)
        assert td5.shape == torch.Size((2, 3))
        assert (td5["b"] == torch.flip(d["b"], [-1])).all()

    @pytest.mark.parametrize("device", get_available_devices())
    def test_fliplr_flipud(self, device):
        torch.manual_seed(1)
        d = {
            "a": torch.arange(24, device=device).view(2, 3, 4),
            "b": torch.arange(6, device=device).view(2, 3),
        }
        td1 = TensorDict(batch_size=(2, 3), source=d)

        # Test fliplr
        td2 = td1.fliplr()
        assert td2.shape == torch.Size((2, 3))
        assert (td2["b"] == torch.fliplr(d["b"])).all()

        # Test torch.fliplr
        td3 = torch.fliplr(td1)
        assert td3.shape == torch.Size((2, 3))
        assert (td3["b"] == torch.fliplr(d["b"])).all()

        # Test flipud
        td4 = td1.flipud()
        assert td4.shape == torch.Size((2, 3))
        assert (td4["b"] == torch.flipud(d["b"])).all()

        # Test torch.flipud
        td5 = torch.flipud(td1)
        assert td5.shape == torch.Size((2, 3))
        assert (td5["b"] == torch.flipud(d["b"])).all()

        # Test fliplr requires at least 2 dims
        td_1d = TensorDict({"a": torch.randn(3)}, batch_size=[3])
        with pytest.raises(RuntimeError, match="requires at least 2"):
            td_1d.fliplr()

    @pytest.mark.parametrize("device", get_available_devices())
    def test_roll(self, device):
        torch.manual_seed(1)
        d = {
            "a": torch.arange(24, device=device).view(2, 3, 4),
            "b": torch.arange(6, device=device).view(2, 3),
        }
        td1 = TensorDict(batch_size=(2, 3), source=d)

        # Test roll single dim
        td2 = td1.roll(1, 0)
        assert td2.shape == torch.Size((2, 3))
        assert (td2["b"] == torch.roll(d["b"], 1, 0)).all()

        # Test roll multiple dims
        td3 = td1.roll((1, 2), (0, 1))
        assert td3.shape == torch.Size((2, 3))
        assert (td3["b"] == torch.roll(d["b"], (1, 2), (0, 1))).all()

        # Test torch.roll
        td4 = torch.roll(td1, 1, 0)
        assert td4.shape == torch.Size((2, 3))
        assert (td4["b"] == torch.roll(d["b"], 1, 0)).all()

        # Test negative shifts
        td5 = td1.roll(-1, 0)
        assert (td5["b"] == torch.roll(d["b"], -1, 0)).all()

    @pytest.mark.parametrize("device", get_available_devices())
    def test_rot90(self, device):
        torch.manual_seed(1)
        d = {
            "a": torch.arange(24, device=device).view(2, 3, 4),
            "b": torch.arange(6, device=device).view(2, 3),
        }
        td1 = TensorDict(batch_size=(2, 3), source=d)

        # Test rot90
        td2 = td1.rot90()
        assert td2.shape == torch.Size((3, 2))
        assert (td2["b"] == torch.rot90(d["b"])).all()

        # Test rot90 k times
        td3 = td1.rot90(2)
        assert td3.shape == torch.Size((2, 3))
        assert (td3["b"] == torch.rot90(d["b"], 2)).all()

        td4 = td1.rot90(3)
        assert td4.shape == torch.Size((3, 2))
        assert (td4["b"] == torch.rot90(d["b"], 3)).all()

        # Test torch.rot90
        td5 = torch.rot90(td1, 1, (0, 1))
        assert td5.shape == torch.Size((3, 2))
        assert (td5["b"] == torch.rot90(d["b"], 1, (0, 1))).all()

        # Test rot90 requires at least 2 dims
        td_1d = TensorDict({"a": torch.randn(3)}, batch_size=[3])
        with pytest.raises(RuntimeError, match="requires at least 2"):
            td_1d.rot90()

    @pytest.mark.parametrize("device", get_available_devices())
    def test_narrow(self, device):
        torch.manual_seed(1)
        d = {
            "a": torch.arange(24, device=device).view(2, 3, 4),
            "b": torch.arange(6, device=device).view(2, 3),
        }
        td1 = TensorDict(batch_size=(2, 3), source=d)

        # Test narrow
        td2 = td1.narrow(0, 0, 1)
        assert td2.shape == torch.Size((1, 3))
        assert (td2["b"] == torch.narrow(d["b"], 0, 0, 1)).all()

        td3 = td1.narrow(1, 1, 2)
        assert td3.shape == torch.Size((2, 2))
        assert (td3["b"] == torch.narrow(d["b"], 1, 1, 2)).all()

        # Test torch.narrow
        td4 = torch.narrow(td1, 0, 0, 1)
        assert td4.shape == torch.Size((1, 3))
        assert (td4["b"] == torch.narrow(d["b"], 0, 0, 1)).all()

        # Test negative dim
        td5 = td1.narrow(-1, 0, 2)
        assert td5.shape == torch.Size((2, 2))

    @pytest.mark.parametrize("device", get_available_devices())
    def test_tile(self, device):
        torch.manual_seed(1)
        d = {
            "a": torch.arange(24, device=device).view(2, 3, 4),
            "b": torch.arange(6, device=device).view(2, 3),
        }
        td1 = TensorDict(batch_size=(2, 3), source=d)

        # Test tile
        td2 = td1.tile((2, 1))
        assert td2.shape == torch.Size((4, 3))
        assert (td2["b"] == torch.tile(d["b"], (2, 1))).all()

        # Test tile with more dims
        td3 = td1.tile((2, 2))
        assert td3.shape == torch.Size((4, 6))
        assert (td3["b"] == torch.tile(d["b"], (2, 2))).all()

        # Test torch.tile
        td4 = torch.tile(td1, (2, 1))
        assert td4.shape == torch.Size((4, 3))
        assert (td4["b"] == torch.tile(d["b"], (2, 1))).all()

    @pytest.mark.parametrize("device", get_available_devices())
    def test_broadcast_to(self, device):
        torch.manual_seed(1)
        d = {
            "a": torch.arange(6, device=device).view(2, 3),
            "b": torch.arange(6, device=device).view(2, 3),
        }
        td1 = TensorDict(batch_size=(2, 3), source=d)

        # Test broadcast_to with same shape
        td2 = td1.broadcast_to((2, 3))
        assert td2.shape == torch.Size((2, 3))

        # Test broadcast_to with expanded shape
        td3 = td1.broadcast_to((4, 2, 3))
        assert td3.shape == torch.Size((4, 2, 3))
        assert (td3["a"] == torch.broadcast_to(d["a"], (4, 2, 3))).all()

        # Test torch.broadcast_to
        td4 = torch.broadcast_to(td1, (4, 2, 3))
        assert td4.shape == torch.Size((4, 2, 3))

    @pytest.mark.parametrize("device", get_available_devices())
    def test_atleast_nd(self, device):
        torch.manual_seed(1)

        # Test atleast_1d
        td0 = TensorDict({"a": torch.randn(3, device=device)}, batch_size=[])
        td1 = td0.atleast_1d()
        assert td1.ndim == 1
        assert td1.shape == torch.Size([1])

        td_1d = TensorDict({"a": torch.randn(3, device=device)}, batch_size=[3])
        assert td_1d.atleast_1d() is td_1d  # No change needed

        # Test atleast_2d
        td2 = td_1d.atleast_2d()
        assert td2.ndim == 2
        assert td2.shape == torch.Size([1, 3])

        td_2d = TensorDict({"a": torch.randn(2, 3, device=device)}, batch_size=[2, 3])
        assert td_2d.atleast_2d() is td_2d  # No change needed

        # Test atleast_3d
        td3 = td_1d.atleast_3d()
        assert td3.ndim == 3
        assert td3.shape == torch.Size([1, 1, 3])

        td3_from_2d = td_2d.atleast_3d()
        assert td3_from_2d.ndim == 3
        assert td3_from_2d.shape == torch.Size([1, 2, 3])

        td_3d = TensorDict(
            {"a": torch.randn(2, 3, 4, device=device)}, batch_size=[2, 3, 4]
        )
        assert td_3d.atleast_3d() is td_3d  # No change needed

        # Test torch.atleast_*d
        assert torch.atleast_1d(td0).shape == torch.Size([1])
        assert torch.atleast_2d(td_1d).shape == torch.Size([1, 3])
        assert torch.atleast_3d(td_1d).shape == torch.Size([1, 1, 3])

    def test_atleast_1d_context_manager_keeps_empty_batch(self):
        # 0-dim input: values written inside the block come back, batch stays [].
        td = TensorDict({"a": torch.tensor(3.0)}, batch_size=[])
        with td.atleast_1d() as expanded:
            assert expanded.batch_size == torch.Size([1])
            expanded["a"] = torch.tensor([5.0])
        assert td.batch_size == torch.Size([])
        assert td["a"].shape == torch.Size([])
        assert td["a"].item() == 5.0

    @pytest.mark.parametrize("nd", [2, 3])
    def test_atleast_nd_context_manager_keeps_batch(self, nd):
        # 1-dim input: exit is clean, the original batch is unchanged, and the
        # in-block mutation is visible on the original.
        td = TensorDict({"a": torch.arange(3)}, batch_size=[3])
        expanded_batch = torch.Size((1,) * (nd - 1) + (3,))
        with getattr(td, f"atleast_{nd}d")() as expanded:
            assert expanded.batch_size == expanded_batch
            expanded["a"] = (torch.arange(3) + 1).reshape(expanded_batch)
        assert td.batch_size == torch.Size([3])
        assert td["a"].shape == torch.Size([3])
        assert torch.equal(td["a"], torch.arange(3) + 1)

    @pytest.mark.parametrize("device", get_available_devices())
    def test_requires_grad(self, device):
        torch.manual_seed(1)
        # Just one of the tensors have requires_grad
        tensordicts = [
            TensorDict(
                batch_size=[11, 12],
                source={
                    "key1": torch.randn(
                        11,
                        12,
                        5,
                        device=device,
                        requires_grad=True if i == 5 else False,
                    ),
                    "key2": torch.zeros(
                        11, 12, 50, device=device, dtype=torch.bool
                    ).bernoulli_(),
                },
            )
            for i in range(10)
        ]
        stacked_td = LazyStackedTensorDict(*tensordicts, stack_dim=0)
        # First stacked tensor has requires_grad == True
        assert list(stacked_td.values())[0].requires_grad is True

    def test_refine_names_setitem_subtd(self):
        batch_size = 1
        seq_len = 2
        n_agents = 3
        td = TensorDict(
            {
                "agents": TensorDict(
                    {
                        "obs": torch.zeros((batch_size, seq_len, n_agents, 5)),
                        "dones": torch.zeros((batch_size, seq_len, n_agents, 1)),
                    },
                    batch_size=(batch_size, seq_len, n_agents),
                    names=[None, "time", "other"],
                ),
                "dones": torch.zeros((batch_size, seq_len)),
            },
            batch_size=(batch_size, seq_len),
            names=[None, "time"],
        )
        #
        td["agents"] = td["agents"].repeat_interleave(2, dim=-1)
        assert len(td["agents"].names) == 3
        assert td["agents"].names[-1] == "other"
        td["agents"] = td["agents"].repeat(1, 1, 2)
        assert td["agents"].names[-1] == "other"
        td["agents"] = torch.cat((td["agents"], td["agents"]), dim=2)
        assert td["agents"].names[-1] == "other"

    def test_batch_dims_setter_raises(self):
        td = TensorDict(batch_size=[3, 2])
        lazy = lazy_stack([td, td.clone()])
        for value in (td, lazy):
            # Python 3.10 says "can't set attribute", later versions "has no setter"
            with pytest.raises(
                AttributeError, match="has no setter|can't set attribute"
            ):
                value.batch_dims = 1
        assert td.batch_dims == 2

    def test_subtd_lock_unlock_raise(self):
        # A _SubTensorDict has the lock of its source: lock_ and unlock_ raise
        # when they would change it, and return the view otherwise.
        source = TensorDict(a=torch.zeros(3, 2), batch_size=[3, 2])
        sub = _SubTensorDict(source, (slice(0, 2),))
        with pytest.raises(
            RuntimeError,
            match="^Cannot lock a _SubTensorDict. Lock the parent tensordict instead.$",
        ):
            sub.lock_()
        assert not sub.is_locked
        assert not source.is_locked
        assert sub.unlock_() is sub
        source.lock_()
        assert sub.is_locked
        assert sub.lock_() is sub
        with pytest.raises(
            RuntimeError,
            match="^Cannot unlock a _SubTensorDict. Unlock the parent tensordict "
            "instead.$",
        ):
            sub.unlock_()
        with pytest.raises(RuntimeError, match="Unlock the parent tensordict"):
            sub.is_locked = False
        assert sub.is_locked
        assert source.is_locked
        source.unlock_()
        assert not sub.is_locked

    def test_unlock_holding_subtd(self):
        # unlock_ of a tensordict that holds a _SubTensorDict leaves the view,
        # whose lock is its source's, alone
        source = TensorDict(a=torch.zeros(4, 3), batch_size=[4, 3])
        td = TensorDict(batch_size=[2])
        td.set("s", _SubTensorDict(source, (slice(0, 2),)))
        for locked in (False, True):
            if locked:
                source.lock_()
            assert td.unlock_() is td
            assert not td.is_locked
            assert td.get("s").is_locked is locked
            with pytest.raises(RuntimeError, match="Cannot lock a _SubTensorDict"):
                td.lock_()

    def test_typed_unlock_in_locked_graph_raises(self):
        source = TensorDict(
            a=torch.zeros(3, 5),
            b=torch.zeros(3, 10),
            c=torch.zeros(3, 3, dtype=torch.long),
            batch_size=[3],
        )
        typed = _TypedTD.from_tensordict(source)
        # lock_ and unlock_ reach the source
        assert typed.lock_() is typed
        assert source.is_locked
        assert typed.unlock_() is typed
        assert not source.is_locked
        parent = TensorDict(s=source, batch_size=[3]).lock_()
        assert parent.get("s") is source
        assert typed.is_locked
        with pytest.raises(RuntimeError, match="part of a locked graph"):
            typed.unlock_()
        assert source.is_locked
        assert typed.is_locked

    @pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
    def test_view_state_mirrors_source(self, tmp_path):
        # _SubTensorDict and TypedTensorDict report the state of their source
        data = TensorDict(
            a=torch.zeros(3, 5),
            b=torch.zeros(3, 10),
            c=torch.zeros(3, 3, dtype=torch.long),
            batch_size=[3],
            device="cpu",
        )
        PersistentTensorDict.from_dict(data, filename=tmp_path / "file.h5").close()
        source = PersistentTensorDict(
            filename=tmp_path / "file.h5", mode="r", batch_size=[3], device="cpu"
        )
        source.names = ["n"]
        views = [
            _SubTensorDict(source, (slice(0, 2),)),
            _TypedTD.from_tensordict(source),
        ]
        for view in views:
            assert view.device == torch.device("cpu")
            assert view._has_names()
            assert view._storage_is_read_only()
            assert not view.is_locked
            assert not view._is_shared
            assert not view._is_memmap
            assert not view._has_non_tensor
            with pytest.raises(RuntimeError, match="device cannot be set"):
                view.device = "cpu"
        source.lock_()
        assert all(view.is_locked for view in views)
        source.unlock_()
        assert not any(view.is_locked for view in views)
        source.close()

        source = data.clone().share_memory_()
        source.unlock_()
        source._is_shared = True
        source.set_non_tensor("s", "a string")
        views = [
            _SubTensorDict(source, (slice(0, 2),)),
            _TypedTD.from_tensordict(source),
        ]
        for view in views:
            assert view._is_shared
            assert not view._is_memmap
            assert view._has_non_tensor
            assert not view._storage_is_read_only()

    @pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
    def test_persistent_names_reach_cached_nested(self, tmp_path):
        data = TensorDict(
            a=torch.zeros(3, 2),
            nested=TensorDict(x=torch.zeros(3, 2, 4), batch_size=[3, 2]),
            batch_size=[3],
        )
        h5 = PersistentTensorDict.from_dict(data, filename=tmp_path / "file.h5")
        nested = h5.get("nested")
        h5.names = ["n"]
        assert nested.names == ["n", None]
        assert h5.get("nested").names == ["n", None]
        h5.rename_(None)
        assert nested.names == [None, None]
        h5.close()

    def test_rename_key_nested(self):
        td = TensorDict(a={"b": {"c": 0}})
        td.rename_key_(("a", "b", "c"), ("a", "b"))
        assert td["a", "b"] == 0

    @staticmethod
    def _rename_keys_td():
        return TensorDict(
            a=torch.zeros(3),
            b=torch.ones(3),
            raw=TensorDict(
                p=torch.full((3,), 2.0), q=torch.full((3,), 3.0), batch_size=[3]
            ),
            s=NonTensorData("hi", batch_size=[3]),
            batch_size=[3],
            names=["n"],
        )

    def test_rename_keys_swap_and_chain(self):
        td = self._rename_keys_td()
        keys = set(td.keys(True))
        out = td.rename_keys({"a": "b", "b": "a"})
        assert type(out) is TensorDict
        assert out["a"] is td["b"]
        assert out["b"] is td["a"]
        # non-tensor data is shared, not copied
        assert out.get("s") is td.get("s")
        # a new tree of sub-tensordicts
        assert out.get("raw") is not td.get("raw")
        assert out["raw", "p"] is td["raw", "p"]
        assert out.batch_size == td.batch_size
        assert out.names == ["n"]
        assert set(td.keys(True)) == keys
        out = td.rename_keys({"a": "b", "b": "c"})
        assert out["b"] is td["a"]
        assert out["c"] is td["b"]
        assert "a" not in out.keys()
        assert set(td.keys(True)) == keys

    def test_rename_keys_nested(self):
        td = self._rename_keys_td()
        # emptied sub-tensordicts are removed
        out = td.rename_keys({("raw", "p"): "p", ("raw", "q"): "q"})
        assert set(out.keys(True)) == {"a", "b", "p", "q", "s"}
        # a leaf can move onto its parent once the parent is emptied
        out = td.rename_keys({("raw", "p"): "raw", ("raw", "q"): "q"})
        assert out["raw"] is td["raw", "p"]
        # a whole sub-tensordict
        out = td.rename_keys({"raw": ("x", "solution")})
        assert set(out.keys(True, True, is_leaf=is_leaf_nontensor)) == {
            "a",
            "b",
            "s",
            ("x", "solution", "p"),
            ("x", "solution", "q"),
        }
        # into the source's own sub-key
        out = td.rename_keys({"a": ("a", "b")})
        assert out["a", "b"] is td["a"]
        # empty sub-tensordicts that the move did not empty are kept
        td["empty"] = TensorDict(batch_size=[3])
        td["raw", "e"] = TensorDict(batch_size=[3])
        out = td.rename_keys({("raw", "p"): "p", ("raw", "q"): "q"})
        assert set(out.keys(True)) == {
            "a",
            "b",
            "p",
            "q",
            "s",
            "empty",
            "raw",
            ("raw", "e"),
        }

    @pytest.mark.parametrize(
        "mapping,error,match",
        [
            ({"a": "b"}, ValueError, "already present"),
            ({("raw", "p"): "raw"}, ValueError, "already present"),
            ({"a": ("b", "x")}, ValueError, "not a tensordict"),
            ({"a": ("s", "x")}, ValueError, "not a tensordict"),
            ({"a": "x", "b": "x"}, ValueError, "destination more than once"),
            ({"a": "x", ("a",): "y"}, ValueError, "source more than once"),
            ({"raw": "r", ("raw", "p"): "p"}, ValueError, "lie inside one another"),
            ({"a": ("x", "y"), "b": "x"}, ValueError, "lie inside one another"),
            ({"a": "a", "b": "a"}, ValueError, "destination more than once"),
            ({"zz": "y"}, KeyError, "zz"),
            ({"a": "a", "zz": "zz"}, KeyError, "zz"),
            ({"a": ()}, KeyError, "NestedKeys"),
            ({1: "x"}, TypeError, "string or a tuple"),
        ],
    )
    def test_rename_keys_errors(self, mapping, error, match):
        td = self._rename_keys_td()
        keys = set(td.keys(True))
        with pytest.raises(error, match=match):
            td.rename_keys(mapping)
        assert set(td.keys(True)) == keys

    def test_rename_keys_strict(self):
        td = self._rename_keys_td()
        out = td.rename_keys({"zz": "y", ("raw", "p"): "p"}, strict=False)
        assert "y" not in out.keys()
        assert out["p"] is td["raw", "p"]
        assert td.rename_keys({"a": "a"})["a"] is td["a"]

    def test_rename_keys_docstring(self):
        td = TensorDict(a=torch.zeros(()), b=torch.ones(()))
        out = td.rename_keys({"a": "b", "b": "a"})
        assert out["a"] == 1 and td["a"] == 0
        td = TensorDict(raw=TensorDict(p=torch.zeros(3), u=torch.ones(3)))
        out = td.rename_keys({("raw", "p"): "pressure", ("raw", "u"): "velocity"})
        assert sorted(out.keys(include_nested=True)) == ["pressure", "velocity"]
        out = td.rename_keys({"raw": "solution"})
        assert sorted(out.keys(include_nested=True, leaves_only=True)) == [
            ("solution", "p"),
            ("solution", "u"),
        ]
        out = td.rename_keys({("raw", "zz"): "z", ("raw", "p"): "p"}, strict=False)
        assert (out["p"] == 0).all()

    def test_rename_keys_locked(self):
        td = self._rename_keys_td().lock_()
        out = td.rename_keys({"a": "z"})
        assert not out.is_locked
        assert td.is_locked
        assert "a" in td.keys()
        assert out["z"] is td["a"]

    def test_rename_keys_lazy_stack(self):
        t1 = TensorDict(
            a=torch.zeros(()), x=torch.zeros(()), raw=TensorDict(p=torch.zeros(()))
        )
        t2 = TensorDict(
            a=torch.ones(()),
            y=torch.ones(()),
            raw=TensorDict(p=torch.zeros(()), q=torch.zeros(())),
        )
        ls = lazy_stack([t1, t2])
        before = [set(td.keys(True)) for td in ls.tensordicts]
        out = ls.rename_keys({"a": "b"})
        assert isinstance(out, LazyStackedTensorDict)
        assert out.tensordicts[0]["b"] is t1["a"]
        assert out.tensordicts[1]["b"] is t2["a"]
        # an exclusive key is missing in some members
        with pytest.raises(KeyError, match="x"):
            ls.rename_keys({"x": "z"})
        out = ls.rename_keys({"x": "z"}, strict=False)
        assert set(out.tensordicts[0].keys()) == {"a", "z", "raw"}
        assert set(out.tensordicts[1].keys()) == {"a", "y", "raw"}
        # raw is emptied in the first member only: it is kept
        out = ls.rename_keys({("raw", "p"): "p"})
        assert set(out.tensordicts[0].keys(True)) == {"a", "p", "x", "raw"}
        assert set(out.tensordicts[1].keys(True)) == {
            "a",
            "p",
            "y",
            "raw",
            ("raw", "q"),
        }
        # raw is emptied in every member: it is removed
        out = ls.rename_keys({("raw", "p"): "p", ("raw", "q"): "q"}, strict=False)
        assert set(out.tensordicts[0].keys(True)) == {"a", "p", "x"}
        assert set(out.tensordicts[1].keys(True)) == {"a", "p", "q", "y"}
        assert [set(td.keys(True)) for td in ls.tensordicts] == before

    def test_rename_keys_params(self):
        params = TensorDictParams(
            TensorDict(
                w=nn.Parameter(torch.zeros(2)),
                sub=TensorDict(v=nn.Parameter(torch.zeros(2))),
            )
        )
        out = params.rename_keys({"w": "w2", ("sub", "v"): "v"})
        # a TensorDict, as for select and exclude, so that it compiles
        assert type(out) is TensorDict
        assert set(out.keys(True)) == {"w2", "v"}
        assert out.get("w2") is params.get("w")
        assert isinstance(out.get("v"), nn.Parameter)
        assert set(params.keys(True)) == {"w", "sub", ("sub", "v")}

    @pytest.mark.skipif(not _has_h5py, reason="h5py needed for persistent tensordicts")
    def test_rename_keys_persistent(self, tmp_path):
        td = PersistentTensorDict.from_dict(
            TensorDict(a=torch.zeros(3), batch_size=[3]), tmp_path / "file.h5"
        )
        with pytest.raises(NotImplementedError, match="to_tensordict"):
            td.rename_keys({"a": "b"})
        assert set(td.keys()) == {"a"}
        td.close()

    @pytest.mark.parametrize("num_threads", [0, 2])
    def test_memmap_like_no_prefix_new_files(self, tmpdir, num_threads):
        # Without a prefix, memmap_like must not reuse the files of a source
        # memory-mapped under a prefix.
        td = TensorDict(
            a=torch.ones(3), nested=TensorDict(b=torch.ones(3, 2), batch_size=[3])
        ).memmap(tmpdir)
        like = td.memmap_like(num_threads=num_threads)
        assert like.is_memmap()
        assert (like == 0).all()
        like["a"].fill_(5)
        like["nested", "b"].fill_(5)
        assert (td == 1).all()
        assert (TensorDict.load_memmap(tmpdir) == 1).all()

    @pytest.mark.parametrize("num_threads", [0, 2])
    def test_memmap_like_existing_file_size(self, tmpdir, num_threads):
        # https://github.com/pytorch/tensordict/issues/2968
        # memmap_like maps an existing file as it is, and warns when its size
        # is not that of the new leaf, which raises from TensorDict 0.17.
        def memmap_like(prefix, **kwargs):
            with warnings.catch_warnings(record=True) as record:
                warnings.simplefilter("always")
                out = TensorDict(**kwargs).memmap_like(prefix, num_threads=num_threads)
            record = [w for w in record if issubclass(w.category, FutureWarning)]
            # Raised on the calling thread, so it points at this call, also
            # with num_threads > 1.
            assert all(w.filename == __file__ for w in record)
            return out, [str(w.message) for w in record]

        prefix = Path(tmpdir) / "data"
        TensorDict(a=torch.arange(1.0, 4.0), b=torch.ones(2)).memmap(prefix)
        # same dtype and shape: the old values, silently
        out, messages = memmap_like(prefix, a=torch.zeros(3), b=torch.zeros(2))
        assert out["a"].tolist() == [1.0, 2.0, 3.0]
        assert messages == []
        # same size in bytes: not seen, silent
        out, messages = memmap_like(prefix, a=torch.zeros(3, dtype=torch.int32))
        assert out["a"].tolist() == [1065353216, 1073741824, 1077936128]
        assert messages == []
        # a smaller leaf maps the start of the file, silently
        out, messages = memmap_like(prefix, a=torch.zeros(2), b=torch.zeros(1))
        assert out["a"].tolist() == [1.0, 2.0]
        assert out["b"].tolist() == [1.0]
        assert messages == []
        # a larger leaf grows the file with zeros, and warns
        out, messages = memmap_like(prefix, a=torch.zeros(5), b=torch.zeros(2))
        assert out["a"].tolist() == [1.0, 2.0, 3.0, 0.0, 0.0]
        assert out["b"].tolist() == [1.0, 1.0]
        assert len(messages) == 1
        assert "TensorDict 0.17" in messages[0]
        assert "a.memmap from 12 to 20 bytes" in messages[0]
        # new files are zero-filled, silently
        out, messages = memmap_like(Path(tmpdir) / "new", a=torch.ones(3))
        assert out["a"].tolist() == [0.0, 0.0, 0.0]
        assert messages == []
        # an archive is rebuilt, silently
        archive = Path(tmpdir) / "data.tdz"
        TensorDict(a=torch.ones(3)).memmap(archive)
        out, messages = memmap_like(archive, a=torch.ones(5))
        assert out["a"].tolist() == [0.0] * 5
        assert messages == []

    @pytest.mark.parametrize("method", ["memmap", "memmap_", "memmap_like"])
    @pytest.mark.parametrize("return_early", [False, True])
    def test_memmap_threads_raise_worker_error(
        self, tmpdir, monkeypatch, method, return_early
    ):
        # An error in a worker thread is raised, as with num_threads=0
        populate_memmap = tensordict._td._populate_memmap

        def failing_populate_memmap(*args, key, **kwargs):
            if key == "b":
                raise OSError("failed to write b")
            return populate_memmap(*args, key=key, **kwargs)

        monkeypatch.setattr(tensordict._td, "_populate_memmap", failing_populate_memmap)
        td = TensorDict(a=torch.zeros(3), b=torch.ones(3))
        with pytest.raises(OSError, match="failed to write b"):
            out = getattr(td, method)(tmpdir, num_threads=2, return_early=return_early)
            if return_early:
                out.result()

    @set_list_to_stack(True)
    @set_capture_non_tensor_stack(False)
    @pytest.mark.parametrize("like", [True, False])
    def test_save_load_memmap_stacked_td(
        self,
        like,
        tmpdir,
    ):
        a = TensorDict({"a": [1]}, [])
        b = TensorDict({"b": [1]}, [])
        c = LazyStackedTensorDict.lazy_stack([a, b])
        c = c.expand(10, 2)
        if like:
            d = c.memmap_like(prefix=tmpdir)
        else:
            d = c.memmap_(prefix=tmpdir)

        d2 = LazyStackedTensorDict.load_memmap(tmpdir)
        assert (d2 == d).all()
        assert (d2[:, 0] == d[:, 0]).all()
        if like:
            assert (d2[:, 0] == a.zero_()).all()
        else:
            assert (d2[:, 0] == a).all()

    @staticmethod
    def _append_memmap_rows(num_rows, value):
        return TensorDict(
            a=torch.full((num_rows, 2), value),
            nested=TensorDict(
                b=torch.full((num_rows, 3, 4), value, dtype=torch.int8),
                c=TensorDict(
                    d=torch.full((num_rows, 3), value, dtype=torch.bool),
                    batch_size=[num_rows, 3],
                ),
                batch_size=[num_rows],
            ),
            empty=torch.zeros(num_rows, 0),
            label="run",
            tc=_AppendMemmapRows(
                x=torch.full((num_rows,), value), label="tc", batch_size=[num_rows]
            ),
            batch_size=[num_rows],
        )

    @pytest.mark.parametrize("num_saved", [3, 0])
    def test_append_memmap(self, tmpdir, num_saved):
        # https://github.com/pytorch/tensordict/issues/3093
        parts = [
            self._append_memmap_rows(num_saved, 0),
            self._append_memmap_rows(2, 1),
            self._append_memmap_rows(4, 2),
        ]
        parts[0].memmap(tmpdir)
        before = tensordict.load_memmap(tmpdir)
        assert tensordict.append_memmap(tmpdir, parts[1]) is None
        tensordict.append_memmap(tmpdir, parts[2])
        loaded = tensordict.load_memmap(tmpdir)
        expected = torch.cat(parts)
        assert loaded.batch_size == (num_saved + 6,)
        assert loaded["nested", "c"].batch_size == (num_saved + 6, 3)
        assert (loaded == expected).all()
        assert type(loaded["tc"]) is _AppendMemmapRows
        assert loaded["label"] == "run"
        assert loaded["tc"].label == "tc"
        # A tensordict loaded before the append keeps its rows.
        assert before.batch_size == (num_saved,)
        assert (before == parts[0]).all()

    def test_append_memmap_tensorclass(self, tmpdir):
        @tensorclass
        class Sample:
            x: torch.Tensor

        Sample(x=torch.zeros(2, 3), batch_size=[2]).memmap(tmpdir)
        tensordict.append_memmap(tmpdir, Sample(x=torch.ones(1, 3), batch_size=[1]))
        loaded = Sample.load_memmap(tmpdir)
        assert loaded.x.tolist() == [[0.0] * 3, [0.0] * 3, [1.0] * 3]
        with pytest.raises(ValueError, match="Cannot append a TensorDict"):
            tensordict.append_memmap(
                tmpdir, TensorDict(x=torch.ones(1, 3), batch_size=[1])
            )

    @staticmethod
    def _read_tree(path):
        return {p: p.read_bytes() for p in sorted(Path(path).rglob("*")) if p.is_file()}

    @pytest.mark.parametrize(
        "change,match",
        [
            (lambda td: td.exclude("a"), "keys"),
            (lambda td: td.set("a", td["a"].double()), "dtype torch.float64"),
            (lambda td: td.set("a", torch.zeros(2, 3)), r"shape \(2, 3\)"),
            (lambda td: td.set(("nested", "e"), torch.zeros(2)), "keys"),
            (lambda td: td.set("label", "other"), "same value, not 'other'"),
            (lambda td: td.set("a", TensorDict(batch_size=[2])), "a tensor"),
            (
                lambda td: td.set(
                    ("nested", "c"),
                    TensorDict(
                        d=torch.zeros(2, 4, dtype=torch.bool), batch_size=[2, 4]
                    ),
                ),
                "beyond the first dimension",
            ),
            (lambda td: td[0], "first batch dimension"),
        ],
    )
    def test_append_memmap_mismatch(self, tmpdir, change, match):
        self._append_memmap_rows(3, 0).memmap(tmpdir)
        files = self._read_tree(tmpdir)
        with pytest.raises(ValueError, match=match):
            tensordict.append_memmap(tmpdir, change(self._append_memmap_rows(2, 1)))
        assert self._read_tree(tmpdir) == files

    @set_capture_non_tensor_stack(False)
    @pytest.mark.parametrize("entry", ["non_tensor_stack", "lazy_stack", "nested"])
    def test_append_memmap_unsupported(self, tmpdir, entry):
        def make(num_rows):
            if entry == "non_tensor_stack":
                value = NonTensorStack(*[str(i) for i in range(num_rows)])
            elif entry == "lazy_stack":
                value = lazy_stack(
                    [TensorDict(x=torch.zeros(i + 1)) for i in range(num_rows)]
                )
            else:
                value = torch.nested.nested_tensor(
                    [torch.zeros(i + 1) for i in range(num_rows)], layout=torch.strided
                )
            return TensorDict(
                a=torch.zeros(num_rows), entry=value, batch_size=[num_rows]
            )

        make(3).memmap(tmpdir)
        files = self._read_tree(tmpdir)
        with pytest.raises(ValueError, match="cannot grow"):
            tensordict.append_memmap(tmpdir, make(2))
        assert self._read_tree(tmpdir) == files

    @set_capture_non_tensor_stack(False)
    @pytest.mark.parametrize("stack", [torch.stack, lazy_stack])
    def test_append_memmap_stacked_rows(self, tmpdir, stack):
        TensorDict(a=torch.zeros(2), s="hi", batch_size=[2]).memmap(tmpdir)
        rows = stack([TensorDict(a=torch.ones(()), s="hi") for _ in range(3)])
        assert isinstance(rows.get("s"), NonTensorStack)
        tensordict.append_memmap(tmpdir, rows)
        loaded = tensordict.load_memmap(tmpdir)
        assert loaded["a"].tolist() == [0.0, 0.0, 1.0, 1.0, 1.0]
        assert loaded["s"] == "hi"
        rows = stack([TensorDict(a=torch.ones(()), s=s) for s in ("hi", "ho")])
        with pytest.raises(ValueError, match="same value"):
            tensordict.append_memmap(tmpdir, rows)

    def test_append_memmap_strided_row(self, tmpdir):
        # #3433: a one-row leaf sliced from a column has a stride other than 1
        TensorDict(x=torch.zeros(2), batch_size=[2]).memmap(tmpdir)
        x = torch.arange(1.0, 5.0).view(2, 2)[:1, 0]
        tensordict.append_memmap(tmpdir, TensorDict(x=x, batch_size=[1]))
        assert tensordict.load_memmap(tmpdir)["x"].tolist() == [0.0, 0.0, 1.0]

    def test_append_memmap_archive(self, tmpdir):
        archive = Path(tmpdir) / "data.tdz"
        TensorDict(a=torch.zeros(3), batch_size=[3]).save(archive)
        with pytest.raises(ValueError, match="An archive cannot grow"):
            tensordict.append_memmap(
                archive, TensorDict(a=torch.zeros(1), batch_size=[1])
            )

    def test_append_memmap_failure_restores_files(self, tmpdir, monkeypatch):
        self._append_memmap_rows(3, 0).memmap(tmpdir)
        files = self._read_tree(tmpdir)
        tensor_chunks = tensordict._td_functions._tensor_chunks
        calls = []

        def failing_tensor_chunks(tensor):
            calls.append(None)
            if len(calls) == 3:
                raise OSError("disk full")
            return tensor_chunks(tensor)

        monkeypatch.setattr(
            tensordict._td_functions, "_tensor_chunks", failing_tensor_chunks
        )
        with pytest.raises(OSError, match="disk full"):
            tensordict.append_memmap(tmpdir, self._append_memmap_rows(2, 1))
        assert self._read_tree(tmpdir) == files
        assert (tensordict.load_memmap(tmpdir) == self._append_memmap_rows(3, 0)).all()

    def test_append_memmap_interrupted_replace(self, tmpdir, monkeypatch):
        # An interrupt after the first meta.json was replaced puts it back.
        self._append_memmap_rows(3, 0).memmap(tmpdir)
        files = self._read_tree(tmpdir)
        replace = os.replace
        calls = []

        def failing_replace(src, dst):
            calls.append(None)
            if len(calls) == 2:
                raise KeyboardInterrupt
            return replace(src, dst)

        monkeypatch.setattr(os, "replace", failing_replace)
        with pytest.raises(KeyboardInterrupt):
            tensordict.append_memmap(tmpdir, self._append_memmap_rows(2, 1))
        monkeypatch.undo()
        assert len(calls) == 2
        assert self._read_tree(tmpdir) == files
        assert (tensordict.load_memmap(tmpdir) == self._append_memmap_rows(3, 0)).all()

    @pytest.mark.parametrize("replaced", [True, False])
    def test_append_memmap_killed(self, tmpdir, replaced):
        # #3249: a process killed during an append leaves .meta.json.append.tmp
        # files. The docs say to rename them over the meta.json files if the
        # directory doesn't load, and to delete them if it does.
        def rows(num_rows, value):
            return TensorDict(
                a=torch.full((num_rows,), float(value)),
                nested={"b": torch.full((num_rows,), float(value))},
                batch_size=[num_rows],
            )

        rows(3, 0).memmap(tmpdir)
        # Kill the child right after the first meta.json is replaced, or right
        # before.
        code = (
            "import os, torch\n"
            "from tensordict import TensorDict, append_memmap\n"
            "replace = os.replace\n"
            "def replace_and_die(src, dst):\n"
            f"    if {replaced}:\n"
            "        replace(src, dst)\n"
            "    os._exit(9)\n"
            "os.replace = replace_and_die\n"
            "rows = TensorDict(a=torch.ones(2), nested={'b': torch.ones(2)}, "
            "batch_size=[2])\n"
            f"append_memmap({str(tmpdir)!r}, rows)\n"
        )
        # The child imports the tensordict that this test imports.
        package_root = os.path.dirname(os.path.dirname(tensordict.__file__))
        pythonpath = os.pathsep.join(
            filter(None, [package_root, os.environ.get("PYTHONPATH")])
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONPATH": pythonpath},
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 9, result.stderr
        leftovers = list(Path(tmpdir).rglob(".meta.json.append.tmp"))
        if replaced:
            assert len(leftovers) == 1
            with pytest.raises(RuntimeError, match="incompatible with the batch-size"):
                tensordict.load_memmap(tmpdir)
            for tmp in leftovers:
                os.replace(tmp, tmp.with_name("meta.json"))
            expected = torch.cat([rows(3, 0), rows(2, 1)])
        else:
            assert len(leftovers) == 2
            assert (tensordict.load_memmap(tmpdir) == rows(3, 0)).all()
            for tmp in leftovers:
                os.remove(tmp)
            expected = rows(3, 0)
        loaded = tensordict.load_memmap(tmpdir)
        assert loaded.batch_size == expected.batch_size
        assert (loaded == expected).all()
        del loaded
        tensordict.append_memmap(tmpdir, rows(4, 2))
        loaded = tensordict.load_memmap(tmpdir)
        expected = torch.cat([expected, rows(4, 2)])
        assert loaded.batch_size == expected.batch_size
        assert (loaded == expected).all()

    @pytest.mark.parametrize("replaced", [True, False])
    def test_append_memmap_killed_empty_nested(self, tmpdir, replaced):
        # #3249: with an empty nested tensordict, the directory still loads
        # after the root meta.json is replaced. The docs decide by the root
        # .meta.json.append.tmp: rename the leftovers if it is gone, delete
        # them if it is there.
        def rows(num_rows, value):
            return TensorDict(
                a=torch.full((num_rows,), float(value)),
                sub=TensorDict(batch_size=[num_rows]),
                batch_size=[num_rows],
            )

        rows(3, 0).memmap(tmpdir)
        # Kill the child right after the first meta.json is replaced, or right
        # before.
        code = (
            "import os, torch\n"
            "from tensordict import TensorDict, append_memmap\n"
            "replace = os.replace\n"
            "def replace_and_die(src, dst):\n"
            f"    if {replaced}:\n"
            "        replace(src, dst)\n"
            "    os._exit(9)\n"
            "os.replace = replace_and_die\n"
            "rows = TensorDict(a=torch.ones(2), sub=TensorDict(batch_size=[2]), "
            "batch_size=[2])\n"
            f"append_memmap({str(tmpdir)!r}, rows)\n"
        )
        # The child imports the tensordict that this test imports.
        package_root = os.path.dirname(os.path.dirname(tensordict.__file__))
        pythonpath = os.pathsep.join(
            filter(None, [package_root, os.environ.get("PYTHONPATH")])
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONPATH": pythonpath},
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 9, result.stderr
        leftovers = list(Path(tmpdir).rglob(".meta.json.append.tmp"))
        assert len(leftovers) == (1 if replaced else 2)
        # The documented rule.
        root_replaced = not (Path(tmpdir) / ".meta.json.append.tmp").exists()
        assert root_replaced == replaced
        for tmp in leftovers:
            if root_replaced:
                os.replace(tmp, tmp.with_name("meta.json"))
            else:
                os.remove(tmp)
        expected = torch.cat([rows(3, 0), rows(2, 1)]) if replaced else rows(3, 0)
        loaded = tensordict.load_memmap(tmpdir)
        assert loaded.batch_size == expected.batch_size
        assert loaded["sub"].batch_size == expected.batch_size
        assert (loaded == expected).all()
        del loaded
        tensordict.append_memmap(tmpdir, rows(4, 2))
        loaded = tensordict.load_memmap(tmpdir)
        expected = torch.cat([expected, rows(4, 2)])
        assert loaded.batch_size == expected.batch_size
        assert loaded["sub"].batch_size == expected.batch_size
        assert (loaded == expected).all()

    @pytest.mark.parametrize(
        "tree", ["nested", "empty_nested", "entry_named_tensordict", "tensorclass"]
    )
    @pytest.mark.parametrize("replaced", [True, False])
    def test_append_memmap_killed_then_append(
        self, tmp_path, monkeypatch, tree, replaced
    ):
        # #3249: the next append_memmap finishes an append that was killed
        # after the first meta.json was replaced, and rolls back one killed
        # before, with no manual step.
        module = tmp_path / "_td_test_3249_classes.py"
        module.write_text(
            "import torch\n"
            "from tensordict import TensorDict, tensorclass\n"
            "@tensorclass\n"
            "class Pair:\n"
            "    a: torch.Tensor\n"
            "    nested: TensorDict\n"
            "def rows(tree, num_rows, value):\n"
            "    a = torch.full((num_rows,), float(value))\n"
            "    b = TensorDict(b=a.clone(), batch_size=[num_rows])\n"
            "    if tree == 'tensorclass':\n"
            "        return Pair(a=a, nested=b, batch_size=[num_rows])\n"
            "    if tree == 'empty_nested':\n"
            "        b = TensorDict(batch_size=[num_rows])\n"
            "    name = '_tensordict' if tree == 'entry_named_tensordict' else 'n'\n"
            "    return TensorDict({'a': a, name: b}, batch_size=[num_rows])\n"
        )
        monkeypatch.syspath_prepend(str(tmp_path))
        rows = importlib.import_module("_td_test_3249_classes").rows
        saved = tmp_path / "saved"
        rows(tree, 3, 0).memmap(saved)
        # Kill the child right after the first meta.json is replaced, or right
        # before.
        code = (
            "import os\n"
            "from tensordict import append_memmap\n"
            "from _td_test_3249_classes import rows\n"
            "replace = os.replace\n"
            "def replace_and_die(src, dst):\n"
            f"    if {replaced}:\n"
            "        replace(src, dst)\n"
            "    os._exit(9)\n"
            "os.replace = replace_and_die\n"
            f"append_memmap({str(saved)!r}, rows({tree!r}, 2, 1))\n"
        )
        # The child imports the tensordict that this test imports.
        package_root = os.path.dirname(os.path.dirname(tensordict.__file__))
        pythonpath = os.pathsep.join(
            filter(None, [package_root, str(tmp_path), os.environ.get("PYTHONPATH")])
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONPATH": pythonpath},
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 9, result.stderr
        assert list(saved.rglob(".meta.json.append.tmp"))
        tensordict.append_memmap(saved, rows(tree, 4, 2))
        assert not list(saved.rglob(".meta.json.append.tmp"))
        parts = [rows(tree, 3, 0), rows(tree, 2, 1), rows(tree, 4, 2)]
        expected = torch.cat(parts if replaced else [parts[0], parts[2]])
        loaded = tensordict.load_memmap(saved)
        assert type(loaded) is type(expected)
        assert loaded.batch_size == expected.batch_size
        for key in expected.keys(True, True):
            assert loaded.get(key).shape == expected.get(key).shape
        assert (loaded == expected).all()

    @pytest.mark.parametrize("failed_replace", [0, 1])
    def test_append_memmap_killed_rollback(self, tmpdir, monkeypatch, failed_replace):
        # #3249: a process killed while it rolls back a failed append has put
        # back the old meta.json files and deleted the top temporary file, but
        # not the others. The next append rolls back the rest instead of
        # renaming them over the old meta.json files.
        self._append_memmap_rows(3, 0).memmap(tmpdir)

        class Killed(BaseException):
            pass

        replace = os.replace
        num_calls = []

        def failing_replace(src, dst):
            num_calls.append(None)
            if len(num_calls) > failed_replace:
                raise OSError("disk full")
            replace(src, dst)

        remove = os.remove

        def remove_and_die(path):
            remove(path)
            raise Killed

        monkeypatch.setattr(os, "replace", failing_replace)
        monkeypatch.setattr(os, "remove", remove_and_die)
        with pytest.raises(Killed):
            tensordict.append_memmap(tmpdir, self._append_memmap_rows(2, 1))
        monkeypatch.undo()
        assert not (Path(tmpdir) / ".meta.json.append.tmp").exists()
        assert list(Path(tmpdir).rglob(".meta.json.append.tmp"))
        tensordict.append_memmap(tmpdir, self._append_memmap_rows(4, 2))
        assert not list(Path(tmpdir).rglob(".meta.json.append.tmp"))
        expected = torch.cat(
            [self._append_memmap_rows(3, 0), self._append_memmap_rows(4, 2)]
        )
        loaded = tensordict.load_memmap(tmpdir)
        assert loaded.batch_size == expected.batch_size
        assert (loaded == expected).all()

    def test_append_memmap_killed_during_repair(self, tmpdir, monkeypatch):
        # #3249: an append killed before its first replacement leaves every
        # temporary file. If the next append is killed while it deletes them,
        # the one after that still rolls back the rest.
        self._append_memmap_rows(3, 0).memmap(tmpdir)

        class Killed(BaseException):
            pass

        def replace_and_die(src, dst):
            raise Killed

        def die(path):
            raise Killed

        # Killed at the first os.replace, and again at the first os.remove of
        # the rollback, so that every temporary file stays.
        monkeypatch.setattr(os, "replace", replace_and_die)
        monkeypatch.setattr(os, "remove", die)
        with pytest.raises(Killed):
            tensordict.append_memmap(tmpdir, self._append_memmap_rows(2, 1))
        monkeypatch.undo()
        num_leftovers = len(list(Path(tmpdir).rglob(".meta.json.append.tmp")))
        assert num_leftovers > 2
        remove = os.remove

        def remove_and_die(path):
            remove(path)
            raise Killed

        monkeypatch.setattr(os, "remove", remove_and_die)
        with pytest.raises(Killed):
            tensordict.append_memmap(tmpdir, self._append_memmap_rows(2, 1))
        monkeypatch.undo()
        leftovers = list(Path(tmpdir).rglob(".meta.json.append.tmp"))
        assert len(leftovers) == num_leftovers - 1
        tensordict.append_memmap(tmpdir, self._append_memmap_rows(4, 2))
        assert not list(Path(tmpdir).rglob(".meta.json.append.tmp"))
        expected = torch.cat(
            [self._append_memmap_rows(3, 0), self._append_memmap_rows(4, 2)]
        )
        loaded = tensordict.load_memmap(tmpdir)
        assert loaded.batch_size == expected.batch_size
        assert (loaded == expected).all()

    @pytest.mark.parametrize("resave", ["dtype", "key", "memmap_like"])
    def test_append_memmap_killed_then_saved_again(self, tmpdir, resave):
        # An append killed after its first meta.json was replaced leaves a
        # .meta.json.append.tmp in "nested". A save over the directory with
        # the same number of rows keeps it, next to a new nested meta.json:
        # the next append must not rename the stale file over the new one.
        TensorDict(
            a=torch.zeros(3), nested={"b": torch.zeros(3)}, batch_size=[3]
        ).memmap(tmpdir)
        code = (
            "import os, torch\n"
            "from tensordict import TensorDict, append_memmap\n"
            "replace = os.replace\n"
            "def replace_and_die(src, dst):\n"
            "    replace(src, dst)\n"
            "    os._exit(9)\n"
            "os.replace = replace_and_die\n"
            "rows = TensorDict(a=torch.ones(2), nested={'b': torch.ones(2)}, "
            "batch_size=[2])\n"
            f"append_memmap({str(tmpdir)!r}, rows)\n"
        )
        # The child imports the tensordict that this test imports.
        package_root = os.path.dirname(os.path.dirname(tensordict.__file__))
        pythonpath = os.pathsep.join(
            filter(None, [package_root, os.environ.get("PYTHONPATH")])
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONPATH": pythonpath},
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 9, result.stderr
        assert len(list(Path(tmpdir).rglob(".meta.json.append.tmp"))) == 1

        def rows(start, stop):
            values = torch.arange(start, stop)
            nested = {"b": values.to(torch.int32)}
            if resave == "key":
                nested = {"b": values.float(), "c": values.to(torch.int64)}
            return TensorDict(
                a=values.float(), nested=nested, batch_size=[stop - start]
            )

        if resave == "memmap_like":
            rows(0, 5).memmap_like(tmpdir, existsok=True).update_(rows(0, 5))
        else:
            rows(0, 5).memmap(tmpdir, existsok=True)
        tensordict.append_memmap(tmpdir, rows(5, 6))
        assert not list(Path(tmpdir).rglob(".meta.json.append.tmp"))
        loaded = tensordict.load_memmap(tmpdir)
        expected = rows(0, 6)
        assert set(loaded.keys(True, True)) == set(expected.keys(True, True))
        for key in expected.keys(True, True):
            assert loaded.get(key).dtype == expected.get(key).dtype
        assert loaded.batch_size == expected.batch_size
        assert (loaded == expected).all()

    def test_memmap_format_version(self, tmp_path):
        td = TensorDict(
            a=torch.zeros(3),
            s=LazyStackedTensorDict(*TensorDict(b=torch.ones(3, 2), batch_size=[3])),
            batch_size=[3],
        )
        td.memmap(tmp_path)
        metadata = json.loads((tmp_path / "meta.json").read_text())
        # _type stays for the readers that have no version.
        assert metadata["_type"] == str(TensorDict)
        assert metadata["_format_version"] == 1
        assert metadata["_class"] == "tensordict:TensorDict"
        stack_metadata = json.loads((tmp_path / "s" / "meta.json").read_text())
        assert stack_metadata["_format_version"] == 1
        assert stack_metadata["_class"] == "tensordict:LazyStackedTensorDict"

        # The class identifier is read before _type, which names the private
        # module that defines a class.
        stack_metadata["_type"] = "<class 'tensordict._moved.LazyStackedTensorDict'>"
        (tmp_path / "s" / "meta.json").write_text(json.dumps(stack_metadata))
        loaded = TensorDict.load_memmap(tmp_path)
        assert isinstance(loaded["s"], LazyStackedTensorDict)
        assert (loaded == td).all()

        # A file without a version is version 0.
        del metadata["_format_version"], metadata["_class"]
        (tmp_path / "meta.json").write_text(json.dumps(metadata))
        assert (TensorDict.load_memmap(tmp_path) == td).all()

        metadata["_format_version"] = 2
        (tmp_path / "meta.json").write_text(json.dumps(metadata))
        with pytest.raises(RuntimeError, match="saved in the format version 2"):
            TensorDict.load_memmap(tmp_path)

    @pytest.mark.parametrize("name", ["_format_version", "_class"])
    def test_memmap_format_entry_as_key(self, name, tmp_path):
        # A key named like a format entry keeps its entry in meta.json.
        td = TensorDict(
            {
                name: torch.arange(3),
                "n": TensorDict({name: TensorDict(x=torch.ones(3))}, [3]),
            },
            batch_size=[3],
        )
        td.memmap(tmp_path)
        loaded = TensorDict.load_memmap(tmp_path)
        assert set(loaded.keys(True, True)) == {name, ("n", name, "x")}
        assert (loaded == td).all()

    @pytest.mark.parametrize("name", ["shape", "device", "_type"])
    def test_memmap_reserved_entry_name_warns(self, name, tmp_path):
        # #3455: meta.json uses these names for the batch size, device and
        # type of a level, so load_memmap does not restore an entry with one
        # of them. Saving warns, at any depth, and still returns the entry.
        match = f"The entry '{name}' is saved, but load_memmap will not restore it"
        td = TensorDict({name: torch.ones(3), "x": torch.zeros(3)}, [3])
        with pytest.warns(UserWarning, match=match) as record:
            out = td.memmap(tmp_path / "flat")
        assert all(w.filename == __file__ for w in record)
        assert set(out.keys()) == {name, "x"}
        with pytest.warns(UserWarning, match=match):
            td.clone().memmap_(tmp_path / "inplace")
        with pytest.warns(UserWarning, match=match):
            td.save(tmp_path / "td.tdz")
        with pytest.warns(UserWarning, match=match):
            td.memmap(tmp_path / "threads", num_threads=2)
        nested = TensorDict(n=TensorDict({name: torch.ones(3)}, [3]), batch_size=[3])
        with pytest.warns(UserWarning, match=match):
            nested.memmap(tmp_path / "nested")
        stack = lazy_stack([TensorDict({name: torch.ones(3)}) for _ in range(2)])
        with pytest.warns(UserWarning, match=match):
            out = stack.memmap(tmp_path / "stack")
        assert set(out.keys()) == {name}
        # The files are written as before: the entry is not loaded.
        assert set(TensorDict.load_memmap(tmp_path / "flat").keys()) == {"x"}

    @pytest.mark.parametrize("name", ["_format_version", "_class", "_names", "x"])
    def test_memmap_entry_name_no_warning(self, name, tmp_path):
        # #3455: the names that load_memmap restores do not warn, nor does a
        # memmap without a prefix, which writes no meta.json.
        td = TensorDict(
            {name: torch.ones(3), "n": TensorDict({name: torch.ones(3)}, [3])}, [3]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            td.memmap(tmp_path / "dir")
            td.save(tmp_path / "td.tdz")
            loaded = TensorDict.load_memmap(tmp_path / "dir")
            TensorDict({"shape": torch.ones(3)}, [3]).memmap()
        assert (loaded == td).all()

    @pytest.mark.parametrize("inplace", [True, False])
    def test_select_nested(self, inplace):
        tensor_1 = torch.rand(4, 5, 6, 7)
        tensor_2 = torch.rand(4, 5, 6, 7)
        sub_sub_tensordict = TensorDict(
            {"t1": tensor_1, "t2": tensor_2}, batch_size=[4, 5, 6]
        )
        sub_tensordict = TensorDict(
            {"double_nested": sub_sub_tensordict}, batch_size=[4, 5]
        )
        tensordict = TensorDict(
            {
                "a": torch.rand(4, 3),
                "b": torch.rand(4, 2),
                "c": torch.rand(4, 1),
                "nested": sub_tensordict,
            },
            batch_size=[4],
        )

        selected = tensordict.select(
            "b", ("nested", "double_nested", "t2"), inplace=inplace
        )

        assert set(selected.keys(include_nested=True)) == {
            "b",
            "nested",
            ("nested", "double_nested"),
            ("nested", "double_nested", "t2"),
        }

        if inplace:
            assert selected is tensordict
            assert set(tensordict.keys(include_nested=True)) == {
                "b",
                "nested",
                ("nested", "double_nested"),
                ("nested", "double_nested", "t2"),
            }
        else:
            assert selected is not tensordict
            assert set(tensordict.keys(include_nested=True)) == {
                "a",
                "b",
                "c",
                "nested",
                ("nested", "double_nested"),
                ("nested", "double_nested", "t1"),
                ("nested", "double_nested", "t2"),
            }

    @set_list_to_stack(True)
    @set_capture_non_tensor_stack(False)
    def test_select_nested_missing(self):
        # checks that we keep a nested key even if missing nested keys are present
        td = TensorDict({"a": {"b": [1], "c": [2]}}, [])
        td_select = td.select(("a", "b"), "r", ("a", "z"), strict=False)
        assert ("a", "b") in list(td_select.keys(True, True))
        assert ("a", "b") in td_select.keys(True, True)

    @pytest.mark.parametrize(
        "key", [("x", "q"), ("x", "q", "r"), ("n", "y", "q")], ids=str
    )
    @pytest.mark.parametrize(
        "container",
        ["td", "lazy", "tensorclass", "td_of_lazy", "td_of_tensorclass"],
    )
    def test_get_pop_default_through_leaf(self, container, key):
        # With a default, get and pop return it for a key that runs through a
        # leaf; without one, get, pop and indexing raise the error that names
        # the leaf (#2678)
        @tensorclass
        class Leaves:
            x: torch.Tensor
            n: TensorDict

        td = TensorDict(
            x=torch.zeros(3),
            n=TensorDict(y=torch.zeros(3), batch_size=[3]),
            batch_size=[3],
        )
        if container.endswith("lazy"):
            td = lazy_stack(list(td.unbind(0)))
        elif container.endswith("tensorclass"):
            td = Leaves(x=td["x"], n=td["n"], batch_size=[3])
        if container.startswith("td_of"):
            td = TensorDict(t=td, batch_size=[3])
            key = ("t", *key)
        keys = set(td.keys(True))
        assert td.get(key, None) is None
        assert td.get(key, default="D") == "D"
        assert td.pop(key, "D") == "D"
        assert td.pop(key, default=None) is None
        assert set(td.keys(True)) == keys
        reads = [lambda: td.pop(key)]
        if container != "tensorclass":
            # a tensorclass is indexed by batch index only
            reads.append(lambda: td[key])
        if container != "tensorclass" or key[0] != "x":
            reads.append(lambda: td.get(key))
        else:
            # a tensorclass returns None for a field that is a tensor, and
            # raises from 0.17 (#2979)
            with pytest.warns(FutureWarning, match="TensorDict 0.17"):
                assert td.get(key) is None
        match = f"'{'x' if 'x' in key else 'y'}' is a Tensor, not a tensordict"
        for read in reads:
            with pytest.raises(ValueError, match=match):
                read()
        assert set(td.keys(True)) == keys

    @pytest.mark.parametrize("inplace", [True, False])
    def test_select_exclude_nested_through_leaf(self, inplace):
        # A nested key through a leaf is missing, as ("x", "q") in td says (#2617)
        def make():
            return TensorDict(x=torch.zeros(3), n=TensorDict(y=torch.zeros(3)))

        td = make()
        with pytest.raises(KeyError, match="'x' is a Tensor, not a tensordict"):
            td.select(("x", "q"), inplace=inplace)
        with pytest.raises(KeyError, match="'y' is a Tensor, not a tensordict"):
            td.select(("n", "y", "q"), inplace=inplace)
        assert set(td.keys(True)) == {"x", "n", ("n", "y")}
        out = make().select(("x", "q"), "n", strict=False, inplace=inplace)
        assert set(out.keys(True)) == {"n", ("n", "y")}
        out = make().select("x", ("x", "q"), strict=False, inplace=inplace)
        assert set(out.keys(True)) == {"x"}
        out = make().select(("n", "y"), ("n", "y", "q"), strict=False, inplace=inplace)
        assert set(out.keys(True)) == {"n", ("n", "y")}
        td = make()
        out = td.exclude(("x", "q"), ("n", "y", "q"), inplace=inplace)
        assert set(out.keys(True)) == {"x", "n", ("n", "y")}
        assert out["x"] is td["x"]

    @pytest.mark.parametrize(
        "kind",
        [
            "flat",
            "nested",
            "locked",
            "named",
            "device",
            "memmap",
            "shared",
            "non_tensor",
            "tensorclass",
            "lazy_stack",
            "parameter",
            "unbatched",
        ],
    )
    def test_shallow_copy_select_exclude_entries(self, kind, tmp_path):
        # #3575: copy(), clone(False), select and exclude build their result
        # in one pass. The result keeps the type, batch size, names, device
        # and key order, is not locked, shared or memory-mapped, and shares
        # its entries with the source: a shallow copy holds the same leaves
        # and a new shallow copy of each nested collection; select and exclude
        # hold the same entries, and a new node only on the path of a nested
        # key.
        def leaf(*shape):
            return torch.zeros(3, *shape)

        source = {"a": leaf(2), "b": leaf()}
        kwargs = {}
        if kind != "flat":
            source["n"] = {"c": leaf(), "m": {"e": leaf(1)}}
        if kind == "named":
            kwargs["names"] = ["time"]
        elif kind == "device":
            kwargs["device"] = "cpu"
        elif kind == "non_tensor":
            source["s"] = NonTensorData("x", batch_size=[3])
            source["st"] = NonTensorStack("x", "y", "z")
        elif kind == "tensorclass":
            source["tc"] = _AppendMemmapRows(x=leaf(2), label="x", batch_size=[3])
        elif kind == "lazy_stack":
            source["ls"] = lazy_stack([TensorDict(q=torch.zeros(2)) for _ in range(3)])
        elif kind == "parameter":
            source["p"] = nn.Parameter(leaf(2))
            source["buffer"] = nn.Buffer(leaf())
        elif kind == "unbatched":
            source["u"] = tensordict.UnbatchedTensor(torch.zeros(7))
            source["mmt"] = MemoryMappedTensor.from_tensor(leaf(2))
        td = TensorDict(source, batch_size=[3], **kwargs)
        if kind == "locked":
            td.lock_()
        elif kind == "memmap":
            td.memmap_(tmp_path)
        elif kind == "shared":
            td.share_memory_()
        keys = list(td.keys())

        def check_node(src, out):
            assert out is not src
            assert type(out) is type(src)
            assert out.batch_size == src.batch_size
            assert out.names == src.names
            assert out.device == src.device
            assert not out.is_locked
            assert not out.is_shared()
            assert not out.is_memmap()

        def check_copy(src, out):
            check_node(src, out)
            assert list(out._tensordict) == list(src._tensordict)
            for key, value in src._tensordict.items():
                new = out._tensordict[key]
                assert type(new) is type(value)
                if not is_tensor_collection(value):
                    assert new is value
                    continue
                assert new is not value
                if type(value) is TensorDict:
                    check_copy(value, new)

        def check_same_entries(src, out, expected_keys):
            check_node(src, out)
            assert list(out._tensordict) == expected_keys
            for key in expected_keys:
                assert out._tensordict[key] is src._tensordict[key]

        check_copy(td, td.copy())
        check_copy(td, td.clone(False))
        check_same_entries(td, td.exclude(keys[0]), keys[1:])
        check_same_entries(td, td.select(*keys[1:]), keys[1:])
        check_same_entries(td, td.select(*keys[::-1]), keys[::-1])
        check_same_entries(td, td.select(*keys, "missing", strict=False), keys)
        check_same_entries(td, td.select(), [])
        if kind != "flat":
            node = td._tensordict["n"]
            selected = td.select("a", ("n", "c"))
            excluded = td.exclude(("n", "c"), "b")
            for out, out_keys, node_keys in (
                (selected, ["a", "n"], ["c"]),
                (excluded, [key for key in keys if key != "b"], ["m"]),
            ):
                check_node(td, out)
                assert list(out._tensordict) == out_keys
                for key in out_keys:
                    assert (out._tensordict[key] is td._tensordict[key]) == (key != "n")
                check_same_entries(node, out._tensordict["n"], node_keys)
        if not td.is_locked:
            # in place: the tensordict itself, with the same entries
            for inplace_op, kept in (
                (lambda src: src.select(*keys[1:], inplace=True), keys[1:]),
                (lambda src: src.exclude(keys[0], inplace=True), keys[1:]),
            ):
                src = td.copy()
                entries = dict(src._tensordict)
                assert inplace_op(src) is src
                assert list(src._tensordict) == kept
                for key in kept:
                    assert src._tensordict[key] is entries[key]

    def test_shallow_copy_keeps_tensors_without_a_call(self, monkeypatch):
        # #3575: a shallow copy keeps each exact Tensor as it is, without a
        # call for each leaf. Every other entry still goes through
        # _clone_value, which keeps a tensor of another class and makes a
        # shallow copy of a tensor collection.
        seen = []
        clone_value = tensordict._td._clone_value

        def counting_clone_value(value, recurse):
            seen.append((type(value), recurse))
            return clone_value(value, recurse)

        monkeypatch.setattr(tensordict._td, "_clone_value", counting_clone_value)
        td = TensorDict({f"k{i}": torch.zeros(3) for i in range(10)}, batch_size=[3])
        for out in (td.copy(), td.clone(False)):
            assert seen == []
            assert list(out.keys()) == list(td.keys())
            for key, value in td.items():
                assert out._tensordict[key] is value
        td = TensorDict(
            a=torch.zeros(3),
            p=nn.Parameter(torch.zeros(3)),
            u=tensordict.UnbatchedTensor(torch.zeros(2)),
            m=MemoryMappedTensor.from_tensor(torch.zeros(3)),
            n=TensorDict(c=torch.zeros(3), batch_size=[3]),
            batch_size=[3],
        )
        out = td.copy()
        assert seen == [
            (nn.Parameter, False),
            (tensordict.UnbatchedTensor, False),
            (MemoryMappedTensor, False),
            (TensorDict, False),
        ]
        for key in ("a", "p", "u", "m"):
            assert out._tensordict[key] is td._tensordict[key]
        assert out["n"] is not td["n"]
        assert out["n", "c"] is td["n", "c"]
        # a deep copy clones every entry, as before
        del seen[:]
        cloned = td.clone()
        for key in ("a", "p", "m", ("n", "c")):
            assert cloned[key] is not td[key]

    @pytest.mark.parametrize("reports_tensordict", [False, True])
    def test_shallow_copy_select_exclude_subclass_new_unsafe(self, reports_tensordict):
        # #3575: only an exact TensorDict builds its copy in one pass. A
        # subclass whose _new_unsafe takes no `nested` argument keeps
        # copy(), clone(), select, exclude and split_keys, also when its
        # instances report TensorDict as their __class__.
        class StrictNewUnsafe(TensorDict):
            if reports_tensordict:
                __class__ = property(lambda self: TensorDict)

            @classmethod
            def _new_unsafe(
                cls,
                source=None,
                batch_size=None,
                device=None,
                names=None,
                non_blocking=None,
                lock=False,
            ):
                return super()._new_unsafe(
                    source=source,
                    batch_size=batch_size,
                    device=device,
                    names=names,
                    non_blocking=non_blocking,
                    lock=lock,
                )

        td = StrictNewUnsafe(
            {"a": torch.zeros(3, 2), "b": torch.zeros(3), "n": {"c": torch.zeros(3)}},
            batch_size=[3],
        )

        def check(out, keys, same_leaves=True):
            assert type(out) is StrictNewUnsafe
            assert out is not td
            assert out.batch_size == td.batch_size
            assert list(out.keys()) == keys
            for key in out.keys(True, True):
                assert (out[key] is td[key]) == same_leaves
                assert (out[key] == td[key]).all()

        check(td.copy(), ["a", "b", "n"])
        check(td.clone(False), ["a", "b", "n"])
        check(td.clone(), ["a", "b", "n"], same_leaves=False)
        check(td.select("a", "n"), ["a", "n"])
        check(td.select("b", ("n", "c")), ["b", "n"])
        check(td.exclude("a"), ["b", "n"])
        check(td.exclude(("n", "c")), ["a", "b", "n"])
        first, second = td.split_keys(["a"])
        check(first, ["a"])
        check(second, ["b", "n"])
        # as an entry of a TensorDict, and in place
        parent = TensorDict(x=torch.zeros(3), sub=td, batch_size=[3])
        for out in (parent.copy(), parent.select("sub"), parent.exclude("x")):
            assert type(out["sub"]) is StrictNewUnsafe
            assert out["sub", "a"] is td["a"]
        src = td.copy()
        assert src.select("a", inplace=True) is src
        check(src, ["a"])

    def test_shallow_copy_select_exclude_without_entries(self, monkeypatch):
        # #3575: a result without entries has nothing to gain from the
        # one-pass call, so it is built with the call that every result was
        # built with before, without `nested`. So is each shallow copy of a
        # NonTensorData, whose tensordict has no entries.
        nested_args = []
        new_unsafe = TensorDict._new_unsafe.__func__

        def recording_new_unsafe(cls, *args, **kwargs):
            nested_args.append(kwargs.get("nested"))
            return new_unsafe(cls, *args, **kwargs)

        monkeypatch.setattr(
            TensorDict, "_new_unsafe", classmethod(recording_new_unsafe)
        )
        empty = TensorDict(batch_size=[3], names=["time"], device="cpu")
        # without a device, the deep clone is built by the same call as the copy
        no_device = TensorDict(batch_size=[3])
        td = TensorDict(a=torch.zeros(3, 2), b=torch.zeros(3), batch_size=[3])
        for src, call in (
            (empty, lambda: empty.copy()),
            (empty, lambda: empty.clone(False)),
            (empty, lambda: empty.clone()),
            (no_device, lambda: no_device.clone()),
            (empty, lambda: empty.select()),
            (empty, lambda: empty.exclude("a")),
            (td, lambda: td.select()),
            (td, lambda: td.select("missing", strict=False)),
            (td, lambda: td.exclude("a", "b")),
        ):
            del nested_args[:]
            out = call()
            assert nested_args == [None]
            assert type(out) is TensorDict
            assert out is not src
            assert out.batch_size == src.batch_size
            assert out.names == src.names
            assert out.device == src.device
            assert out.is_empty()
            assert not out.is_locked
        data = NonTensorData("x", batch_size=[3])
        for call in (data.copy, lambda: data.clone(False)):
            del nested_args[:]
            out = call()
            assert nested_args and set(nested_args) == {None}
            assert type(out) is NonTensorData
            assert out is not data
            assert out.data == "x"
            assert out.batch_size == data.batch_size

    def test_separates(self):
        td = TensorDict(a=0, b=TensorDict(c=0, d=0))
        td_sep = td.separates("a", ("b", ("d",)))
        assert "a" in td_sep
        assert "a" not in td
        assert ("b", "d") in td_sep
        assert ("b", "d") not in td
        with pytest.raises(KeyError):
            td = TensorDict(a=0, b=TensorDict(c=0, d=0))
            td_sep = td.separates("a", ("b", ("d",)), "e")
        td = TensorDict(a=0, b=TensorDict(c=0, d=0))
        td_sep = td.separates("a", ("b", ("d",)), "e", default=None)
        assert td_sep["e"] is None
        td = TensorDict(a=0, b=TensorDict(c=0, d=0), unique=TensorDict(val=0))
        td_sep = td.separates("a", ("b", ("d",)), "e", ("unique", "val"), default=None)
        assert "unique" not in td
        assert "unique" in td_sep
        td = TensorDict(a=0, b=TensorDict(c=0, d=0), unique=TensorDict(val=0))
        td_sep = td.separates(
            "a", ("b", ("d",)), "e", ("unique", "val"), default=None, filter_empty=False
        )
        assert "unique" in td
        assert "unique" in td_sep

    def test_separates_default_keeps_source(self):
        # #4096: the default was written into the nested tensordict of td too
        td = TensorDict(
            a=torch.ones(2), info=TensorDict(batch_size=[2]), batch_size=[2]
        )
        out = td.separates(("info", "m"), default=torch.zeros(2), filter_empty=False)
        assert (out["info", "m"] == 0).all()
        assert list(td.keys(True)) == ["a", "info"]

    def test_separates_default(self):
        # A missing key gets the default, as with split_keys (#2948)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            td = TensorDict(a=torch.zeros(3), batch_size=[3])
            out = td.separates("a", "zz", default=torch.ones(3))
            assert (out["zz"] == 1).all()
            assert "a" not in td
            out = TensorDict(batch_size=[3]).separates(("n", "zz"), default="str")
            assert out["n", "zz"] == "str"
            out = TensorDict(batch_size=[3]).separates("zz", default=None)
            assert out["zz"] is None
            # a scalar fits an empty batch size
            assert TensorDict().separates("zz", default=0)["zz"] == 0
        # a default that does not fit the batch size gives a None entry until 0.17
        for default in (0, torch.ones(2)):
            td = TensorDict(a=torch.zeros(3), batch_size=[3])
            with pytest.warns(FutureWarning, match="TensorDict 0.17"):
                out = td.separates("a", "zz", default=default)
            assert out["zz"] is None
            assert (out["a"] == 0).all()
            assert "a" not in td
        # the same for a lazy stack and a TensorDictParams
        td = lazy_stack([TensorDict(a=torch.zeros(2), batch_size=[2])] * 3)
        with pytest.warns(FutureWarning, match="TensorDict 0.17"):
            out = td.separates("zz", default=[1, 2])
        assert out.get("zz").tolist() == [[None, None]] * 3
        td = TensorDictParams(TensorDict(a=torch.zeros(3), batch_size=[3]))
        with pytest.warns(FutureWarning, match="TensorDict 0.17"):
            out = td.separates("zz", default=torch.ones(2))
        assert out["zz"] is None

    @set_list_to_stack(True)
    def test_set_list_nontensor(self):
        td = TensorDict(a=["a string", "another string"], batch_size=2)
        assert td["a"] == ["a string", "another string"]
        assert td[0]["a"] == "a string"
        assert td[1]["a"] == "another string"

    @set_list_to_stack(True)
    def test_set_list_tensor(self):
        td = TensorDict(a=[torch.zeros(()), torch.ones(())], batch_size=2)
        assert (td["a"] == torch.tensor([0, 1])).all()
        assert td[0]["a"] == 0
        assert td[1]["a"] == 1

    @set_list_to_stack(True)
    def test_set_list_mixed(self):
        td = TensorDict(a=[torch.zeros(()), "another string"], batch_size=2)
        assert td[0]["a"] == 0
        assert td[1]["a"] == "another string"

    @set_list_to_stack(True)
    def test_set_list_empty(self):
        td = TensorDict()
        td["key"] = []
        assert isinstance(td["key"], torch.Tensor)
        assert td["key"].shape == torch.Size([0])

    @pytest.mark.parametrize("default_dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize(
        "value",
        [
            (1.0, 2.0),
            (1, 2.0),
            ((1.0, 2.0), (3.0, 4.0)),
            (1j, 2.0),
            (),
            (1, 2),
            (True, False),
            (_Pair(1.0, 2.0), _Pair(3.0, 4.0)),
        ],
    )
    def test_set_tuple_of_numbers_dtype(self, value, default_dtype):
        # A tuple of numbers keeps NumPy's dtype until 0.17, with a
        # FutureWarning where torch.tensor gives another dtype (#2679)
        old = torch.as_tensor(np.asarray(value)).dtype
        default = torch.get_default_dtype()
        torch.set_default_dtype(default_dtype)
        try:
            new = torch.tensor(value).dtype
            with warnings.catch_warnings(record=True) as record:
                warnings.simplefilter("always")
                td = TensorDict(a=value)
                td["b"] = value
        finally:
            torch.set_default_dtype(default)
        assert td["a"].dtype == td["b"].dtype == old
        assert (td["a"] == torch.tensor(value)).all()
        record = [w for w in record if issubclass(w.category, FutureWarning)]
        if default_dtype == torch.float64 or old in (torch.int64, torch.bool):
            assert old == new
            assert not record
        else:
            assert old != new
            assert len(record) == 2
            for w in record:
                assert w.filename == __file__
                assert (
                    f"stored as a {old} tensor today. Starting with TensorDict "
                    f"0.17, the default will change to the tensor that "
                    f"torch.tensor(value) gives ({new})"
                ) in str(w.message)

    def test_set_unknown_kwargs_warn(self):
        # set ignores unknown keywords with a FutureWarning, which raises a
        # TypeError from 0.17, as set_ does (#2979)
        x = torch.ones(3)
        params = TensorDictParams(TensorDict(a=torch.zeros(3)))
        for td in (TensorDict(), lazy_stack([TensorDict(), TensorDict()]), params):
            value = x if td.batch_dims == 0 else torch.ones(2, 3)
            with pytest.warns(FutureWarning, match="'inplcae'"):
                assert td.set("a", value, inplcae=True) is td
            assert (td["a"] == 1).all()
        td = TensorDict(a=torch.zeros(3))
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            td.set("a", x, inplace=True, non_blocking=False)
            td.set("b", x)

    def test_set_tuple_no_warning(self):
        # Tuples that do not hold only Python numbers, and lists, do not warn (#2679)
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            td = TensorDict(
                a=("a", "b"),
                b=(torch.ones(2), torch.ones(2)),
                c=(np.float32(1.0), np.float32(2.0)),
                d=[1.0, 2.0],
                e=np.array([1.0, 2.0]),
                f=(np.float64(1.0), 2.0),
                g=(np.float32(1.0), 2.0),
                h=(np.int64(1), np.uint64(1)),
            )
        assert td["b"].dtype == td["c"].dtype == td["d"].dtype == torch.float32
        for key in "efgh":
            assert td[key].dtype == torch.float64
        # torch has no complex dtype for a bfloat16 default: store as on main
        default = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            td["i"] = (1j, 2.0)
        finally:
            torch.set_default_dtype(default)
        assert td["i"].dtype == torch.complex128

    @pytest.fixture
    def _set_list_none(self):
        import tensordict.utils

        v = tensordict.utils._LIST_TO_STACK
        tensordict.utils._LIST_TO_STACK = None
        yield
        tensordict.utils._LIST_TO_STACK = v

    def test_set_nested_keys(self):
        tensor = torch.randn(4, 5, 6, 7)
        tensor2 = torch.ones(4, 5, 6, 7)
        tensordict = TensorDict({}, [4])
        sub_tensordict = TensorDict({}, [4, 5])
        sub_sub_tensordict = TensorDict({"c": tensor}, [4, 5, 6])
        sub_sub_tensordict2 = TensorDict({"c": tensor2}, [4, 5, 6])
        sub_tensordict.set("b", sub_sub_tensordict)
        tensordict.set("a", sub_tensordict)
        assert tensordict.get(("a", "b")) is sub_sub_tensordict

        tensordict.set(("a", "b"), sub_sub_tensordict2)
        assert tensordict.get(("a", "b")) is sub_sub_tensordict2
        assert (tensordict.get(("a", "b", "c")) == 1).all()

    @pytest.mark.parametrize("index0", [None, slice(None)])
    def test_set_sub_key(self, index0):
        # tests that parent tensordict is affected when subtensordict is set with a new key
        batch_size = [10, 10]
        source = {"a": torch.randn(10, 10, 10), "b": torch.ones(10, 10, 2)}
        td = TensorDict(source, batch_size=batch_size)
        idx0 = (index0, 0) if index0 is not None else 0
        td0 = td._get_sub_tensordict(idx0)
        idx = (index0, slice(2, 4)) if index0 is not None else slice(2, 4)
        sub_td = td._get_sub_tensordict(idx)
        if index0 is None:
            c = torch.randn(2, 10, 10)
        else:
            c = torch.randn(10, 2, 10)
        sub_td.set("c", c)
        assert (td.get("c")[idx] == sub_td.get("c")).all()
        assert (sub_td.get("c") == c).all()
        assert (td.get("c")[idx0] == 0).all()
        assert (td._get_sub_tensordict(idx0).get("c") == 0).all()
        assert (td0.get("c") == 0).all()

    @pytest.mark.parametrize(
        "idx",
        [slice(1, 3), torch.tensor([0, 2]), torch.tensor([True, False, True, False])],
    )
    @pytest.mark.parametrize("lazy", [False, True])
    def test_sub_td_inplace_methods(self, idx, lazy):
        # The entries of a sub-tensordict are copies for an index tensor, a
        # mask or a lazy stack source: the in-place methods write them back
        td = TensorDict(
            a=torch.arange(8.0).view(4, 2),
            nested=TensorDict(b=torch.arange(4.0), batch_size=[4]),
            batch_size=[4],
        )
        expected = td.clone()
        if lazy:
            td = lazy_stack(list(td.unbind(0)))
        sub_td = td._get_sub_tensordict(idx)
        assert sub_td.add_(1.0) is sub_td
        sub_td *= 2
        assert sub_td.clamp_max_(9.0) is sub_td
        expected[idx] = expected[idx].add(1.0).mul(2).clamp_max(9.0)
        assert (td.to_tensordict() == expected).all()

    @pytest.mark.parametrize("idx", [1, slice(1, 3), (slice(1, 3), 0)])
    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_sub_td_inplace_methods_nested_lazy(self, idx, stack_dim):
        # The leaves of a lazy stack below a sub-tensordict are stacked
        # copies: the in-place methods write them into the members (#3043)
        expected = TensorDict(
            a=torch.arange(24.0).view(4, 3, 2),
            nested=TensorDict(b=torch.arange(12.0).view(4, 3), batch_size=[4, 3]),
            batch_size=[4, 3],
        )
        td = expected.clone()
        td["nested"] = lazy_stack(list(td["nested"].unbind(stack_dim)), stack_dim)
        sub_td = td._get_sub_tensordict(idx)
        w = torch.arange(1.0, 1.0 + sub_td.batch_size.numel()).view(sub_td.batch_size)
        end = sub_td.to_tensordict().apply(lambda x: x + 5)
        assert sub_td.add_(1.0) is sub_td
        r = sub_td.add_(w)
        if r is not sub_td:
            # the result holds copies, not a view of the source
            assert not isinstance(r["nested"], _SubTensorDict)
            r.lock_()
        sub_td += 2
        assert sub_td.mul_(3) is sub_td
        sub_td.clamp_min_(w * 20)
        assert sub_td.lerp_(end, 0.5) is sub_td
        expected_sub = expected._get_sub_tensordict(idx)
        expected_sub.add_(1.0)
        expected_sub.add_(w)
        expected_sub.add_(2).mul_(3)
        expected_sub.clamp_min_(w * 20)
        expected_sub.lerp_(end, 0.5)
        assert (td.to_tensordict() == expected).all()

    @pytest.mark.parametrize("idx", [lambda j: (slice(None), j), lambda j: (..., j)])
    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_lazy_stack_of_sub_td_inplace_methods_nested_lazy(self, idx, stack_dim):
        # A lazy stack of sub-tensordicts of a tensordict that holds a lazy
        # stack, as TorchRL's replay buffer builds: the in-place methods write
        # into the members of the nested stack (#3048)
        expected = TensorDict(
            a=torch.arange(24.0).view(4, 3, 2),
            nested=TensorDict(b=torch.arange(12.0).view(4, 3), batch_size=[4, 3]),
            batch_size=[4, 3],
        )
        td = expected.clone()
        td["nested"] = lazy_stack(list(td["nested"].unbind(stack_dim)), stack_dim)
        ptrs = [member["b"].data_ptr() for member in td["nested"].tensordicts]
        lz = lazy_stack([td._get_sub_tensordict(idx(j)) for j in range(3)], 1)
        expected_lz = lazy_stack(
            [expected._get_sub_tensordict(idx(j)) for j in range(3)], 1
        )
        end = lz.to_tensordict().apply(lambda x: x + 5)
        for lazy in (lz, expected_lz):
            assert lazy.add_(1.0) is lazy
            lazy += 2
            assert lazy.clamp_min_(4.0) is lazy
            assert lazy.lerp_(end, 0.5) is lazy
            assert lazy.sqrt_() is lazy
        assert (td.to_tensordict() == expected).all()
        assert [member["b"].data_ptr() for member in td["nested"].tensordicts] == ptrs

    def test_setdefault_nested(self):
        tensor = torch.randn(4, 5, 6, 7)
        tensor2 = torch.ones(4, 5, 6, 7)
        sub_sub_tensordict = TensorDict({"c": tensor}, [4, 5, 6])
        sub_tensordict = TensorDict({"b": sub_sub_tensordict}, [4, 5])
        tensordict = TensorDict({"a": sub_tensordict}, [4])

        # if key exists we return the existing value
        assert tensordict.setdefault(("a", "b", "c"), tensor2) is tensor

        assert tensordict.setdefault(("a", "b", "d"), tensor2) is tensor2
        assert (tensordict["a", "b", "d"] == 1).all()
        assert tensordict.get(("a", "b", "d")) is tensor2

    @pytest.mark.parametrize("lazy_leg", [True, False])
    @pytest.mark.parametrize("shared", [True, False])
    def test_shared_inheritance(self, shared, lazy_leg):
        with legacy_lazy_mode() if lazy_leg else set_lazy_legacy(False):
            if shared:

                def assert_not_shared(td0):
                    assert not td0.is_shared()
                    assert not td0.is_locked

                def assert_shared(td0):
                    assert td0.is_shared()
                    assert td0.is_locked

            else:

                def assert_not_shared(td0):
                    assert not td0.is_memmap()
                    assert not td0.is_locked

                def assert_shared(td0):
                    assert td0.is_memmap()
                    assert td0.is_locked

            td = TensorDict({"a": torch.randn(3, 4)}, [3, 4])
            if shared:
                td.share_memory_()
            else:
                td.memmap_()

            # Key-based operations propagate the shared status
            td0 = td.exclude("a")
            assert_not_shared(td0)

            td0 = td.select("a")
            assert_not_shared(td0)

            with td.unlock_():
                td0 = td.rename_key_("a", "a.a")
            if not shared:
                assert not td0.is_memmap()
            else:
                assert not td0.is_shared()
            assert td.is_locked
            if not shared:
                assert not td.is_memmap()
            else:
                assert not td.is_shared()
            if shared:
                td.share_memory_()
            else:
                td.memmap_()

            td0 = td.unflatten_keys(".")
            assert_not_shared(td0)

            td0 = td.flatten_keys(".")
            assert_not_shared(td0)

            # Shape operations propagate the shared status
            td0, *_ = td.unbind(1)
            assert_shared(td0)

            td0, *_ = td.split(1, 0)
            assert_shared(td0)

            td0 = td.view(-1)
            assert_shared(td0)

            td0 = td.permute(1, 0)
            assert_shared(td0)

            td0 = td.unsqueeze(0)
            assert_shared(td0)

            td0 = td0.squeeze(0)
            assert_shared(td0)

            # Indexing propagates the shared status if it gives a view
            td0 = td[0]
            assert_shared(td0)

            # torch reads a bool as a 0-d mask, which copies
            for index in (True, False, (0, True), torch.tensor(True)):
                td0 = td[index]
                assert_not_shared(td0)

    def test_sorted_keys(self):
        td = TensorDict(
            {
                "a": {"b": 0, "c": 1},
                "d": 2,
                "e": {"f": 3, "g": {"h": 4, "i": 5}, "j": 6},
            }
        )
        tdflat = td.flatten_keys()
        tdflat["d"] = tdflat.pop("d")
        tdflat["a.b"] = tdflat.pop("a.b")
        for key1, key2 in zip(
            td.keys(True, True, sort=True), tdflat.keys(True, True, sort=True)
        ):
            if isinstance(key1, str):
                assert key1 == key2
            else:
                assert ".".join(key1) == key2
        for v1, v2 in zip(
            td.values(True, True, sort=True), tdflat.values(True, True, sort=True)
        ):
            assert v1 == v2
        for (k1, v1), (k2, v2) in zip(
            td.items(True, True, sort=True), tdflat.items(True, True, sort=True)
        ):
            if isinstance(k1, str):
                assert k1 == k2
            else:
                assert ".".join(k1) == k2
            assert v1 == v2

    def test_split_keys(self):
        td = TensorDict(
            {
                "a": 0,
                "b": {"c": 1},
                "d": {"e": "a string!", "f": 2},
                "g": 3,
            }
        )
        td0, td1, td3 = td.split_keys(["b"], ["d"])
        assert set(td0.keys()) == {"b"}
        assert set(td1.keys()) == {"d"}
        assert "b" not in td3
        assert "d" not in td3
        assert "a" in td3
        assert "g" in td3
        assert td3 is not td
        td0, td1, td3 = td.split_keys(
            [("b", "c")], [("d", "e"), ("d", "f")], inplace=True
        )
        assert ("b", "c") in td0
        assert ("d", "e") in td1
        assert ("d", "f") in td1
        assert td is td3
        assert "d" not in td

    @staticmethod
    def _split_keys_rollout():
        return TensorDict(
            observation=torch.randn(4, 3),
            action=torch.randn(4, 2),
            done=torch.zeros(4, 1, dtype=torch.bool),
            step_count=torch.zeros(4, 1, dtype=torch.int64),
            collector=TensorDict(traj_ids=torch.zeros(4, dtype=torch.int64)),
            next=TensorDict(
                observation=torch.randn(4, 3),
                reward=torch.randn(4, 1),
                done=torch.zeros(4, 1, dtype=torch.bool),
            ),
            info=NonTensorData("a string"),
            batch_size=[4],
        )

    def test_split_keys_callable(self):
        td = self._split_keys_rollout()
        seen = []

        def is_float(key, val):
            seen.append(key)
            assert isinstance(key, tuple)
            assert isinstance(val, torch.Tensor)
            return val.is_floating_point()

        floats, rest = td.split_keys(is_float)
        # tensor leaves only, keys always tuples
        assert set(seen) == {
            ("observation",),
            ("action",),
            ("done",),
            ("step_count",),
            ("collector", "traj_ids"),
            ("next", "observation"),
            ("next", "reward"),
            ("next", "done"),
        }
        assert set(floats.keys(True, True)) == {
            "observation",
            "action",
            ("next", "observation"),
            ("next", "reward"),
        }
        assert set(rest.keys(True, True)) == {
            "done",
            "step_count",
            ("collector", "traj_ids"),
            ("next", "done"),
        }
        assert rest["info"] == "a string"
        assert "info" not in floats.keys()
        assert floats["observation"].data_ptr() == td["observation"].data_ptr()
        assert floats.batch_size == td.batch_size
        assert "observation" in td

    def test_split_keys_callable_first_match_wins(self):
        td = self._split_keys_rollout()
        nxt, done, floats, rest = td.split_keys(
            lambda k, v: k[0] == "next",
            lambda k, v: k[-1] == "done",
            lambda k, v: v.is_floating_point(),
        )
        assert set(nxt.keys(True, True)) == {
            ("next", "observation"),
            ("next", "reward"),
            ("next", "done"),
        }
        assert set(done.keys(True, True)) == {"done"}
        assert set(floats.keys(True, True)) == {"observation", "action"}
        assert set(rest.keys(True, True)) == {
            "step_count",
            ("collector", "traj_ids"),
        }
        assert "info" in rest.keys()

    def test_split_keys_callable_rank(self):
        td = TensorDict(
            s1=torch.randn(10),
            s2=torch.randn(10),
            v=torch.randn(10, 3),
            m=torch.randn(10, 4, 4),
            batch_size=[10],
        )
        nb = td.batch_dims
        scalars, vectors, rest = td.split_keys(
            lambda k, v: v.ndim == nb, lambda k, v: v.ndim == nb + 1
        )
        assert set(scalars.keys()) == {"s1", "s2"}
        assert set(vectors.keys()) == {"v"}
        assert set(rest.keys()) == {"m"}

    @pytest.mark.parametrize("reproduce_struct", [False, True])
    def test_split_keys_callable_mixed(self, reproduce_struct):
        td = self._split_keys_rollout()
        collector, bools, rest = td.split_keys(
            ["collector"],
            lambda k, v: v.dtype == torch.bool,
            reproduce_struct=reproduce_struct,
        )
        assert set(collector.keys(True, True)) == {("collector", "traj_ids")}
        assert set(bools.keys(True, True)) == {"done", ("next", "done")}
        assert "collector" not in rest
        assert "done" not in rest
        assert ("next", "done") not in rest
        assert ("next", "reward") in rest
        if reproduce_struct:
            assert "next" in collector.keys()
            assert "collector" in bools.keys()
        else:
            assert "next" not in collector.keys()
            assert "collector" not in bools.keys()

    def test_split_keys_callable_inplace(self):
        td = self._split_keys_rollout()
        bools, rest = td.split_keys(lambda k, v: v.dtype == torch.bool, inplace=True)
        assert rest is td
        assert set(bools.keys(True, True)) == {"done", ("next", "done")}
        assert "done" not in td
        assert ("next", "done") not in td
        assert ("next", "reward") in td

    def test_split_keys_callable_lazy_stack(self):
        td = lazy_stack(
            [
                TensorDict(a=torch.zeros(3), b=torch.zeros(3, dtype=torch.long)),
                TensorDict(a=torch.ones(3), b=torch.ones(3, dtype=torch.long)),
            ]
        )
        floats, rest = td.split_keys(lambda k, v: v.is_floating_point())
        assert isinstance(floats, LazyStackedTensorDict)
        assert set(floats.keys()) == {"a"}
        assert set(rest.keys()) == {"b"}
        assert (floats["a"] == td["a"]).all()

    def test_split_keys_callable_tensorclass(self):
        class TC(TensorClass):
            x: torch.Tensor
            y: torch.Tensor

        tc = TC(x=torch.zeros(3), y=torch.zeros(3, dtype=torch.long), batch_size=[3])
        floats, rest = tc.split_keys(lambda k, v: v.is_floating_point())
        assert isinstance(floats, TC)
        assert isinstance(rest, TC)
        assert floats.x is not None and floats.y is None
        assert rest.x is None and rest.y is not None

    def test_split_keys_enum_class(self):
        # An Enum class is callable but also iterable: it is a list of keys.
        class K(str, enum.Enum):
            a = "a"

        td = TensorDict(a=torch.zeros(3), b=torch.zeros(3), batch_size=[3])
        td_a, rest = td.split_keys(K)
        assert set(td_a.keys()) == {"a"}
        assert set(rest.keys()) == {"b"}

    @pytest.mark.parametrize("lazy", [False, True])
    @pytest.mark.parametrize("reproduce_struct", [False, True])
    def test_split_keys_non_tensor(self, reproduce_struct, lazy):
        # A non-tensor entry goes only to the output whose key set names it,
        # or to the last output, with or without reproduce_struct.
        td = TensorDict(
            a=torch.zeros(3),
            b=torch.ones(3),
            info=NonTensorData("run 7", batch_size=[3]),
            n=TensorDict(
                c=torch.zeros(3),
                s=NonTensorData("label", batch_size=[3]),
                batch_size=[3],
            ),
            batch_size=[3],
        )
        if lazy:
            td = LazyStackedTensorDict(*td.unbind(0))

        def leaves(part):
            return set(part.keys(True, True, is_leaf=is_leaf_nontensor))

        td_a, td_b, rest = td.split_keys(
            ["a"], ["b"], reproduce_struct=reproduce_struct
        )
        assert leaves(td_a) == {"a"}
        assert leaves(td_b) == {"b"}
        assert leaves(rest) == {"info", ("n", "c"), ("n", "s")}
        assert rest[0]["info"] == "run 7"
        td_a, td_info, rest = td.split_keys(
            ["a"], ["info", ("n", "s")], reproduce_struct=reproduce_struct
        )
        assert leaves(td_a) == {"a"}
        assert leaves(td_info) == {"info", ("n", "s")}
        assert td_info[0]["n", "s"] == "label"
        assert leaves(rest) == {"b", ("n", "c")}
        if reproduce_struct:
            # the sub-tensordicts are kept, even without leaves
            assert "n" in td_a.keys()
            assert td_a["n"].is_empty()
        else:
            assert "n" not in td_a.keys()

    @pytest.mark.parametrize("reproduce_struct", [False, True])
    def test_split_keys_tensorclass_non_tensor(self, reproduce_struct):
        # A non-tensor tensorclass field goes only to the output whose key set
        # names it, or to the last output: the other outputs hold None.
        @tensorclass
        class MyClass:
            x: torch.Tensor
            y: torch.Tensor
            s: str

        tc = MyClass(x=torch.zeros(3), y=torch.ones(3), s="hello", batch_size=[3])
        parts = tc.split_keys(["x"], ["y"], reproduce_struct=reproduce_struct)
        assert all(isinstance(part, MyClass) for part in parts)
        assert [part.s for part in parts] == [None, None, "hello"]
        parts = tc.split_keys(["x"], ["s"], reproduce_struct=reproduce_struct)
        assert all(isinstance(part, MyClass) for part in parts)
        assert [part.s for part in parts] == [None, "hello", None]
        if not reproduce_struct:
            # the nested tensorclass is only kept with reproduce_struct=True
            return
        td = TensorDict(a=torch.zeros(3), t=tc, batch_size=[3])
        parts = td.split_keys(["a"], [("t", "x")], reproduce_struct=True)
        assert all(isinstance(part["t"], MyClass) for part in parts)
        assert [part["t"].s for part in parts] == [None, None, "hello"]
        parts = td.split_keys(["a"], [("t", "s")], reproduce_struct=True)
        assert all(isinstance(part["t"], MyClass) for part in parts)
        assert [part["t"].s for part in parts] == [None, "hello", None]

    @pytest.mark.parametrize("sign", ["plus", "minus"])
    def test_split_uneven(self, sign):
        a = torch.arange(6).unsqueeze(-1).expand(6, 3)
        b = torch.arange(18).view(6, 3)
        c = torch.arange(36).view(6, 3, 2)
        td = TensorDict({"a": a, "b": b, "c": c}, [6, 3])

        if sign == "plus":
            tds = td.split(5, 0)
        else:
            tds = td.split(5, -2)
        assert tds[0].shape == torch.Size([5, 3])
        assert tds[1].shape == torch.Size([1, 3])
        assert tds[0]["a"].shape == torch.Size([5, 3])
        assert tds[1]["a"].shape == torch.Size([1, 3])
        assert tds[0]["b"].shape == torch.Size([5, 3])
        assert tds[1]["b"].shape == torch.Size([1, 3])
        assert tds[0]["c"].shape == torch.Size([5, 3, 2])
        assert tds[1]["c"].shape == torch.Size([1, 3, 2])
        if sign == "plus":
            tds = td.split(2, 1)
        else:
            tds = td.split(2, -1)
        assert tds[0].shape == torch.Size([6, 2])
        assert tds[1].shape == torch.Size([6, 1])
        assert tds[0]["a"].shape == torch.Size([6, 2])
        assert tds[1]["a"].shape == torch.Size([6, 1])
        assert tds[0]["b"].shape == torch.Size([6, 2])
        assert tds[1]["b"].shape == torch.Size([6, 1])
        assert tds[0]["c"].shape == torch.Size([6, 2, 2])
        assert tds[1]["c"].shape == torch.Size([6, 1, 2])

    def test_setitem_nested(self):
        tensor = torch.randn(4, 5, 6, 7)
        tensor2 = torch.ones(4, 5, 6, 7)
        tensordict = TensorDict({}, [4])
        sub_tensordict = TensorDict({}, [4, 5])
        sub_sub_tensordict = TensorDict({"c": tensor}, [4, 5, 6])
        sub_sub_tensordict2 = TensorDict({"c": tensor2}, [4, 5, 6])
        sub_tensordict["b"] = sub_sub_tensordict
        tensordict["a"] = sub_tensordict
        assert tensordict["a", "b"] is sub_sub_tensordict
        tensordict["a", "b"] = sub_sub_tensordict2
        assert tensordict["a", "b"] is sub_sub_tensordict2
        assert (tensordict["a", "b", "c"] == 1).all()

        # check the same with set method
        sub_tensordict.set("b", sub_sub_tensordict)
        tensordict.set("a", sub_tensordict)
        assert tensordict["a", "b"] is sub_sub_tensordict

        tensordict.set(("a", "b"), sub_sub_tensordict2)
        assert tensordict["a", "b"] is sub_sub_tensordict2
        assert (tensordict["a", "b", "c"] == 1).all()

    def test_split_with_empty_tensordict(self):
        td = TensorDict({}, [10])

        tds = td.split(4, 0)
        assert len(tds) == 3
        assert tds[0].shape == torch.Size([4])
        assert tds[1].shape == torch.Size([4])
        assert tds[2].shape == torch.Size([2])

        tds = td.split([1, 9], 0)

        assert len(tds) == 2
        assert tds[0].shape == torch.Size([1])
        assert tds[1].shape == torch.Size([9])

        td = TensorDict({}, [10, 10, 3])

        tds = td.split(4, 1)
        assert len(tds) == 3
        assert tds[0].shape == torch.Size([10, 4, 3])
        assert tds[1].shape == torch.Size([10, 4, 3])
        assert tds[2].shape == torch.Size([10, 2, 3])

        tds = td.split([1, 9], 1)
        assert len(tds) == 2
        assert tds[0].shape == torch.Size([10, 1, 3])
        assert tds[1].shape == torch.Size([10, 9, 3])

    def test_split_with_invalid_arguments(self):
        td = TensorDict({"a": torch.zeros(2, 1)}, [])
        # Test empty batch size
        with pytest.raises(IndexError, match="Incompatible dim"):
            td.split(1, 0)

        td = TensorDict({}, [3, 2])

        # Test invalid split_size input
        with pytest.raises(TypeError, match="must be int or list of ints"):
            td.split("1", 0)
        with pytest.raises(TypeError, match="must be int or list of ints"):
            td.split(["1", 2], 0)
        with pytest.raises(TypeError, match="must be int or list of ints"):
            td.split(torch.tensor([1.0, 2.0]), 0)
        # integer sizes in a tensor or a numpy array
        for sizes in (torch.tensor([1, 2]), np.array([1, 2])):
            assert [t.shape[0] for t in td.split(sizes, 0)] == [1, 2]

        # Test invalid split_size sum
        with pytest.raises(
            RuntimeError, match="Insufficient number of elements in split_size"
        ):
            td.split([], 0)

        with pytest.raises(RuntimeError, match="expects split_size to sum exactly"):
            td.split([1, 1], 0)

        # Test invalid dimension input
        with pytest.raises(IndexError, match="Incompatible dim"):
            td.split(1, 2)
        with pytest.raises(IndexError, match="Incompatible dim"):
            td.split(1, -3)
        with pytest.raises(ValueError, match="split_size must be positive, got 0."):
            td.split(0, -1)
        with pytest.raises(ValueError, match="split_size must be positive, got -1."):
            td.split(-1, -1)

    def test_tensor_split_invalid_tensor(self):
        td = TensorDict({"a": torch.zeros(5)}, [5])
        for indices in (
            torch.tensor([1.0]),
            torch.tensor([1], dtype=torch.int32),
            torch.tensor([[1]]),
        ):
            with pytest.raises(ValueError, match="long tensor on the CPU"):
                td.tensor_split(indices)

    @pytest.mark.parametrize("indices", [[2], [3, 1]], ids=["asc", "desc"])
    def test_tensor_split_locked_views(self, indices):
        td = TensorDict({"a": torch.arange(5)}, [5]).lock_()
        chunks = td.tensor_split(indices)
        assert all(chunk.is_locked for chunk in chunks)
        chunks[-1]["a"].zero_()
        assert (td["a"][indices[-1] :] == 0).all()

    def test_split_with_negative_dim(self):
        td = TensorDict(
            {"a": torch.zeros(5, 4, 2, 1), "b": torch.zeros(5, 4, 1)}, [5, 4]
        )

        tds = td.split([1, 3], -1)
        assert len(tds) == 2
        assert tds[0].shape == torch.Size([5, 1])
        assert tds[0]["a"].shape == torch.Size([5, 1, 2, 1])
        assert tds[0]["b"].shape == torch.Size([5, 1, 1])
        assert tds[1].shape == torch.Size([5, 3])
        assert tds[1]["a"].shape == torch.Size([5, 3, 2, 1])
        assert tds[1]["b"].shape == torch.Size([5, 3, 1])

    def test_reshape_view_zero_size_dim(self):
        td = TensorDict(
            {"a": torch.zeros(0, 3, 4), "b": {"c": torch.zeros(0, 3)}}, [0, 3]
        )
        ref = torch.zeros(0, 3)
        for shape in ((-1,), (-1, 3), (3, -1), (1, -1, 3)):
            for out in (td.reshape(*shape), td.view(*shape)):
                assert out.batch_size == ref.reshape(*shape).shape
                assert out["a"].shape == (*out.batch_size, 4)
                assert out["b", "c"].shape == out.batch_size
        assert TensorDict({}, [0, 3]).reshape(-1).batch_size == torch.Size([0])
        # -1 next to a 0 is ambiguous: torch raises too. The error is an
        # AssertionError on main and a RuntimeError once #2119 lands.
        with pytest.raises((AssertionError, RuntimeError), match="invalid shape"):
            td.reshape(-1, 0)

    def test_split_chunk_zero_size_dim(self):
        td = TensorDict(
            {"a": torch.zeros(0, 3, 4), "b": {"c": torch.zeros(0, 3)}}, [0, 3]
        )
        ref = torch.zeros(0, 3)
        # along dim 0, of size 0, split gives one piece and chunk gives `chunks`
        for dim in (0, 1):
            for pieces, ref_pieces in (
                (td.split(2, dim), ref.split(2, dim)),
                (td.chunk(2, dim), ref.chunk(2, dim)),
                (td.chunk(3, dim), ref.chunk(3, dim)),
            ):
                assert [p.batch_size for p in pieces] == [r.shape for r in ref_pieces]
                for piece in pieces:
                    assert piece["a"].shape == (*piece.batch_size, 4)
                    assert piece["b", "c"].shape == piece.batch_size
        # split(0) gives one empty piece and split([]) none, as in torch
        for split_size in (0, []):
            pieces = td.split(split_size, 0)
            ref_pieces = ref.split(split_size, 0)
            assert [p.batch_size for p in pieces] == [r.shape for r in ref_pieces]
            for piece in pieces:
                assert piece["a"].shape == (*piece.batch_size, 4)
        # along dim 1, of size 3, both raise as in torch
        with pytest.raises(ValueError, match="split_size must be positive"):
            td.split(0, 1)
        with pytest.raises(RuntimeError, match="Insufficient number of elements"):
            td.split([], 1)

    def test_chunk_zero_size_dim_views(self, tmp_path):
        # sub-tensordicts, legacy lazy views and h5 tensordicts have their own
        # chunk, which must give `chunks` empty pieces like torch.chunk
        big = TensorDict({"a": torch.zeros(2, 0, 4)}, [2, 0])
        cases = [(big._get_sub_tensordict(0), 0)]
        with legacy_lazy_mode():
            cases += [(big.unsqueeze(0), 2), (big.permute(1, 0), 0)]
            if _has_h5py:
                h5 = PersistentTensorDict.from_dict(big, filename=tmp_path / "file.h5")
                cases.append((h5, 1))
            for td, dim in cases:
                for chunks in (2, 3):
                    pieces = td.chunk(chunks, dim)
                    ref_pieces = torch.zeros(td.batch_size).chunk(chunks, dim)
                    assert [p.batch_size for p in pieces] == [
                        r.shape for r in ref_pieces
                    ]
                    for piece in pieces:
                        assert piece["a"].shape == (*piece.batch_size, 4)

    def test_chunk_arguments(self):
        # every class shares one chunk: same checks, and numpy integers work
        big = TensorDict({"a": torch.zeros(2, 5, 4)}, [2, 5])
        cases = [
            big[0],
            big._get_sub_tensordict(0),
            lazy_stack([big[0], big[1]]),
            lazy_stack([big[0], big[1]], 1),
        ]
        for td in cases:
            for chunks in (0, -1):
                with pytest.raises(ValueError, match="strictly positive"):
                    td.chunk(chunks)
            pieces = td.chunk(np.int64(2), -1)
            assert [p.batch_size for p in pieces] == [
                r.shape for r in torch.zeros(td.batch_size).chunk(2, -1)
            ]
            for piece in pieces:
                assert all(type(s) is int for s in piece.batch_size)

    @pytest.mark.parametrize("device", get_available_devices())
    def test_squeeze(self, device):
        torch.manual_seed(1)
        d = {
            "key1": torch.randn(4, 5, 6, device=device),
            "key2": torch.randn(4, 5, 10, device=device),
        }
        td1 = TensorDict(batch_size=(4, 5), source=d)
        td2 = torch.unsqueeze(td1, dim=1)
        assert td2.batch_size == torch.Size([4, 1, 5])

        td1b = torch.squeeze(td2, dim=1)
        assert td1b.batch_size == td1.batch_size

    @pytest.mark.parametrize("batch_size", [[1], [1, 1]])
    def test_squeeze_all_dims_leaf_without_feature_dims(self, batch_size):
        # #3647: squeeze() raised a TypeError when every batch dim has size 1
        # and a leaf has no dims after the batch dims
        td = TensorDict(
            a=torch.arange(1.0).view(batch_size),
            b=torch.ones(*batch_size, 2),
            nested=TensorDict(c=torch.zeros(batch_size), batch_size=batch_size),
            batch_size=batch_size,
            names=[f"d{i}" for i in range(len(batch_size))],
        )
        for out in (td.squeeze(), torch.squeeze(td)):
            assert out.batch_size == torch.Size([])
            assert out.names == []
            assert out["a"].shape == torch.Size([])
            assert out["a"].data_ptr() == td["a"].data_ptr()
            assert out["b"].shape == torch.Size([2])
            assert out["nested"].batch_size == torch.Size([])
            assert out["nested", "c"].shape == torch.Size([])
            assert (out == td.reshape(())).all()

        @tensorclass
        class MyData:
            a: torch.Tensor

        data = MyData(a=torch.zeros(batch_size), batch_size=batch_size)
        out = data.squeeze()
        assert out.batch_size == torch.Size([])
        assert out.a.shape == torch.Size([])

    def test_stack_from_tensordict(self):
        td = TensorDict(
            {"a": torch.zeros(3, 4), "b": {"c": torch.ones(3, 4)}}, batch_size=[3, 4]
        )
        tensor = td.stack_from_tensordict(dim=1)
        assert tensor.shape == (3, 2, 4)
        assert (tensor[:, 0] == 0).all()
        assert (tensor[:, 1] == 1).all()

    def test_stack_names(self):
        td = TensorDict(
            {"a": torch.zeros(3, 4)}, batch_size=[3, 4], names=["first", "second"]
        )
        td2 = torch.stack([td, td], dim=0)
        assert td2.names == [None, "first", "second"]
        td2 = torch.stack([td, td], dim=1)
        assert td2.names == ["first", None, "second"]
        td2 = torch.stack([td, td], dim=-1)
        assert td2.names == ["first", "second", None]

        # Mess with the names
        td_copy = td.clone()
        td_copy.names = ["first", "third"]
        td2 = torch.stack([td, td_copy], dim=0)
        assert td2.names == [None, None, None]

    @pytest.mark.parametrize("dim", [0, 1, -1])
    def test_stack_lazy_views(self, dim):
        # Sub-tensordicts and legacy lazy views are lazy but are not lazy
        # stacks: they are stacked densely
        td = TensorDict(
            {"a": torch.randn(2, 3, 4), "b": {"c": torch.randn(2, 3)}},
            batch_size=[2, 3],
        )
        sub_tds = [td._get_sub_tensordict(0), td._get_sub_tensordict(1)]
        expected = torch.stack([td[0], td[1]], dim)
        for stack in (torch.stack, TensorDict.maybe_dense_stack):
            result = stack(sub_tds, dim)
            assert type(result) is TensorDict
            assert (result == expected).all()
        with legacy_lazy_mode():
            unsqueezed = [td[0].unsqueeze(0), td[1].unsqueeze(0)]
        expected = torch.stack([td[0].unsqueeze(0), td[1].unsqueeze(0)], dim)
        assert (torch.stack(unsqueezed, dim) == expected).all()

    class _StackSlowPathTensorDict(TensorDict):
        """A TensorDict subclass: torch.stack never takes the fast path of TensorDict."""

    @staticmethod
    def _stack_outcome(cls, make, stack, dim):
        """What ``stack`` gives for the tensordicts that ``make(cls)`` builds."""
        tds = make(cls)
        try:
            result = stack(tds, dim)
        except Exception as err:
            return type(err), str(err).replace(cls.__name__, "TensorDict")
        if isinstance(result, LazyStackedTensorDict):
            return (
                type(result).__name__,
                result.stack_dim,
                [td is orig for td, orig in zip(result.tensordicts, tds)],
            )
        state = {}
        for key, leaf in result.items(True, True, is_leaf=is_leaf_nontensor):
            if is_non_tensor(leaf):
                value = leaf.tolist()
            elif leaf.is_nested:
                value = [t.tolist() for t in leaf.unbind()]
            else:
                value = (leaf.shape, leaf.tolist())
            state[key] = (type(leaf).__name__, leaf.dtype, value)
        return (
            type(result).__name__.replace(cls.__name__, "TensorDict"),
            state,
            list(state),
            result.batch_size,
            result.names if result._has_names() else None,
            result.device,
            result.is_locked,
        )

    _STACK_FIXTURES = {
        "flat": lambda cls: [
            cls(a=torch.full((3, 4), i), b=torch.arange(3) > i, batch_size=[3])
            for i in range(3)
        ],
        "nested": lambda cls: [
            cls(
                a=torch.full((3, 4), i),
                n=TensorDict(x=torch.full((3, 2), i), batch_size=[3]),
                batch_size=[3],
            )
            for i in range(3)
        ],
        "0-d": lambda cls: [cls(a=torch.ones(4), b=torch.ones(())) for _ in range(2)],
        "empty": lambda cls: [cls(batch_size=[3]) for _ in range(2)],
        "named": lambda cls: [
            cls(a=torch.zeros(3, 4), batch_size=[3], names=["t"]) for _ in range(2)
        ],
        "names differ": lambda cls: [
            cls(a=torch.zeros(3, 4), batch_size=[3], names=[name])
            for name in ("t", "u")
        ],
        "locked": lambda cls: [
            cls(a=torch.zeros(3, 4), batch_size=[3]).lock_() for _ in range(2)
        ],
        "with a device": lambda cls: [
            cls(a=torch.zeros(3, 4), batch_size=[3], device="cpu") for _ in range(2)
        ],
        "keys in another order": lambda cls: [
            # the first tensordict's keys are not sorted: the result keeps them
            cls(b=torch.ones(3), a=torch.zeros(3), batch_size=[3]),
            cls(a=torch.full((3,), 3.0), b=torch.full((3,), 2.0), batch_size=[3]),
        ],
        "exclusive keys": lambda cls: [
            cls(a=torch.zeros(3), batch_size=[3]),
            cls(b=torch.zeros(3), batch_size=[3]),
        ],
        "one key more": lambda cls: [
            cls(a=torch.zeros(3), batch_size=[3]),
            cls(a=torch.zeros(3), b=torch.zeros(3), batch_size=[3]),
        ],
        "shapes differ": lambda cls: [
            cls(a=torch.zeros(3, 4), b=torch.zeros(3), batch_size=[3]),
            cls(a=torch.zeros(3, 5), b=torch.zeros(3), batch_size=[3]),
        ],
        "dtypes differ": lambda cls: [
            cls(a=torch.zeros(3), batch_size=[3]),
            cls(a=torch.ones(3, dtype=torch.float64), batch_size=[3]),
        ],
        "parameter": lambda cls: [
            cls(a=nn.Parameter(torch.zeros(3)), b=torch.zeros(3), batch_size=[3])
            for _ in range(2)
        ],
        "parameter after a tensor": lambda cls: [
            cls(a=torch.zeros(3), batch_size=[3]),
            cls(a=nn.Parameter(torch.ones(3)), batch_size=[3]),
        ],
        "nested tensor": lambda cls: [
            cls(
                a=torch.nested.nested_tensor([torch.zeros(2), torch.ones(3)]),
                batch_size=[2],
            )
            for _ in range(2)
        ],
        "nested tensor after a tensor": lambda cls: [
            cls(a=torch.zeros(2, 3), batch_size=[2]),
            cls(
                a=torch.nested.nested_tensor([torch.zeros(3), torch.ones(3)]),
                batch_size=[2],
            ),
        ],
        "non-tensor": lambda cls: [
            cls(a=torch.zeros(3), s=NonTensorData(str(i)), batch_size=[3])
            for i in range(2)
        ],
        "unbatched": lambda cls: [
            cls(
                a=torch.zeros(3),
                u=tensordict.UnbatchedTensor(torch.ones(2)),
                batch_size=[3],
            )
            for _ in range(2)
        ],
        "tensor-collection subclass child": lambda cls: [
            cls(
                a=torch.zeros(3),
                p=TensorDictParams(TensorDict(x=torch.zeros(3, 2), batch_size=[3])),
                batch_size=[3],
            )
            for _ in range(2)
        ],
    }

    @pytest.mark.parametrize("fixture", list(_STACK_FIXTURES))
    @pytest.mark.parametrize("dim", [0, 1, -1])
    @pytest.mark.parametrize(
        "stack", [torch.stack, TensorDict.maybe_dense_stack], ids=["dense", "maybe"]
    )
    def test_stack_fast_path_matches_general(self, fixture, dim, stack):
        # torch.stack of exact TensorDicts reads the keys and the dense leaves
        # from their dicts, without the per-tensordict calls of the general
        # path, which a subclass of TensorDict takes. Both give the same
        # result, lazy fallback and errors.
        make = self._STACK_FIXTURES[fixture]
        expected = self._stack_outcome(self._StackSlowPathTensorDict, make, stack, dim)
        assert self._stack_outcome(TensorDict, make, stack, dim) == expected

    def test_stack_fast_path_skips_per_td_calls(self, monkeypatch):
        # Exact TensorDicts of dense leaves are stacked without a _check_keys
        # call nor a _get_str call per tensordict and key; a subclass makes them.
        calls = []
        check_keys = tensordict._torch_func._check_keys
        get_str = TensorDict._get_str

        def counting_check_keys(*args, **kwargs):
            calls.append("_check_keys")
            return check_keys(*args, **kwargs)

        def counting_get_str(self, *args, **kwargs):
            calls.append("_get_str")
            return get_str(self, *args, **kwargs)

        monkeypatch.setattr(tensordict._torch_func, "_check_keys", counting_check_keys)
        monkeypatch.setattr(TensorDict, "_get_str", counting_get_str)
        make = self._STACK_FIXTURES["flat"]
        torch.stack(make(TensorDict), 0)
        assert calls == []
        torch.stack(make(self._StackSlowPathTensorDict), 0)
        assert calls.count("_check_keys") == 1
        assert calls.count("_get_str") == 6

    @pytest.mark.parametrize("dim", [0, -1])
    def test_stack_fast_path_tensorclass(self, dim):
        # A tensorclass stacks its tensordicts: exact TensorDicts take the fast
        # path, the subclass the general one.
        @tensorclass
        class TC:
            a: torch.Tensor
            s: str
            n: TensorDict

        def make(cls):
            return [
                TC._from_tensordict(
                    cls(
                        a=torch.full((3, 2), i),
                        s=NonTensorData("x"),
                        n=TensorDict(x=torch.zeros(3)),
                        batch_size=[3],
                    )
                )
                for i in range(2)
            ]

        def outcome(cls):
            result = torch.stack(make(cls), dim)
            return (
                type(result),
                result.batch_size,
                result.s,
                result.a.tolist(),
                type(result._tensordict["n"]),
                result._tensordict["n", "x"].shape,
            )

        assert outcome(TensorDict) == outcome(self._StackSlowPathTensorDict)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_record_stream(self):
        s0 = torch.cuda.Stream(0)
        s1 = torch.cuda.Stream(0)
        with torch.cuda.stream(s1):
            td = TensorDict(
                {
                    "a": torch.randn(3, device=f"{cur_device}:0"),
                    ("b", "c"): torch.randn(3, device=f"{cur_device}:0"),
                }
            )
            td.record_stream(s1)
        with pytest.raises(
            RuntimeError,
            match="A stream is already associated with this TensorDict instance",
        ):
            td.record_stream(s0)

    @pytest.mark.parametrize(
        "reduction", ["sum", "nansum", "mean", "nanmean", "std", "var", "quantile"]
    )
    def test_reduction_feature(self, reduction):
        td = TensorDict(
            a=torch.ones(3, 4, 5, 6),
            b=TensorDict(
                c=torch.ones(3, 4, 5, 6, 7),
                d=torch.ones(3, 4, 5, 6),
                e=torch.ones(3, 4, 5) if reduction not in ("std", "var") else None,
                none=None,
                batch_size=(3, 4, 5),
            ),
            f=torch.ones(3, 4) if reduction not in ("std", "var") else None,
            none=None,
            batch_size=(3, 4),
        )
        if reduction == "quantile":
            tdr = getattr(td, reduction)(0.5, dim="feature")
        else:
            tdr = getattr(td, reduction)(dim="feature")
        for k, v in td.items(True):
            other = tdr[k]
            if isinstance(v, TensorDict):
                assert v.batch_size == other.batch_size
            elif is_non_tensor(v):
                assert v.data is None
                assert other is None
            elif isinstance(k, str):
                assert other.shape == td.shape
            else:
                assert other.shape == td[k[:-1]].shape

    def test_cummin_cummax_reduce(self):
        td = TensorDict(
            a=torch.randn(3, 4, 5),
            b=TensorDict(
                c=torch.randn(3, 4, 5), d=torch.randn(3, 4, 5), batch_size=(3, 4, 5)
            ),
            batch_size=(3, 4),
        )
        cummax = td.cummax(reduce=True, dim=0)
        cummin = (-td).cummin(reduce=True, dim=0)
        assert isinstance(cummax, torch.return_types.cummax)
        torch.testing.assert_close(cummax.values, -cummin.values)
        torch.testing.assert_close(cummax.indices, cummin.indices)

    @pytest.mark.parametrize("reduction", ["max", "min"])
    def test_max_min_reduce_dim(self, reduction):
        td = TensorDict(
            a=torch.randn(3, 4, 5),
            b=TensorDict(
                c=torch.randn(3, 4, 5), d=torch.randn(3, 4, 5), batch_size=(3, 4, 5)
            ),
            batch_size=(3, 4),
        )
        agglomerate = torch.cat([td["a"], td["b", "c"], td["b", "d"]], dim=0)
        expected = getattr(torch, reduction)(agglomerate, dim=0)
        result = getattr(td, reduction)(dim=0, reduce=True)
        assert isinstance(result, getattr(torch.return_types, reduction))
        torch.testing.assert_close(result.values, expected.values)
        torch.testing.assert_close(result.indices, expected.indices)

    @pytest.mark.parametrize("reduce", [False, True])
    @pytest.mark.parametrize(
        "reduction",
        [
            "sum",
            "nansum",
            "mean",
            "nanmean",
            "std",
            "var",
            "prod",
            "quantile",
            "amax",
            "amin",
            "max",
            "min",
        ],
    )
    def test_reduction_dim_none(self, reduction, reduce):
        # dim=None reduces over all the elements, as a call without dim does
        td = TensorDict(
            a=torch.randn(3, 4, 5),
            b=TensorDict(c=torch.randn(3, 4, 5, 6), batch_size=(3, 4, 5)),
            batch_size=(3, 4),
        )
        args = (0.5,) if reduction == "quantile" else ()
        result = getattr(td, reduction)(*args, dim=None, reduce=reduce)
        expected = getattr(td, reduction)(*args, reduce=reduce)
        if reduce:
            torch.testing.assert_close(result, expected)
        else:
            assert result.batch_size == torch.Size([])
            assert result["b"].batch_size == torch.Size([])
            assert_allclose_td(result, expected)

    @pytest.mark.parametrize("reduction", ["sum", "mean", "max", "cummax"])
    @pytest.mark.parametrize("dim", ["omitted", 0])
    @pytest.mark.parametrize(
        "td",
        [
            TensorDict(batch_size=[3]),
            TensorDict(s="text", batch_size=[3]),
            NonTensorData("text", batch_size=[3]),
        ],
        ids=["empty", "non-tensor-only", "NonTensorData"],
    )
    def test_reduction_reduce_no_tensor_leaves(self, td, dim, reduction):
        # reduce=True with no tensor leaves names the cause, instead of the
        # error of torch.cat on an empty list
        if dim == "omitted" and reduction == "cummax":
            pytest.skip("cummax needs a dim")
        kwargs = {} if dim == "omitted" else {"dim": dim}
        with pytest.raises(ValueError, match="has no tensor leaves"):
            getattr(td, reduction)(reduce=True, **kwargs)

    @pytest.mark.parametrize(
        "reduction",
        ["sum", "nansum", "mean", "nanmean", "std", "var", "quantile", "amax", "amin"],
    )
    def test_reduction_dim_none_keepdim(self, reduction):
        # With keepdim=True, each leaf is reduced as torch reduces it with dim=None
        td = TensorDict(a=torch.randn(3, 4, 5), batch_size=(3, 4))
        args = (0.5,) if reduction == "quantile" else ()
        result = getattr(td, reduction)(*args, dim=None, keepdim=True)
        assert result.batch_size == torch.Size([1, 1])
        torch.testing.assert_close(
            result["a"], getattr(td["a"], reduction)(*args, dim=None, keepdim=True)
        )
        # An omitted dim gives the same result, on dense and lazy tensordicts
        lazy = lazy_stack(list(td.unbind(0)))
        for t in (td, lazy):
            omitted = getattr(t, reduction)(*args, keepdim=True)
            assert omitted.batch_size == torch.Size([1, 1])
            torch.testing.assert_close(omitted["a"], result["a"])
            torch.testing.assert_close(
                omitted["a"],
                getattr(t, reduction)(*args)["a"].reshape(1, 1, 1),
            )

    @pytest.mark.parametrize(
        "reduction", ["sum", "nansum", "mean", "nanmean", "std", "var", "quantile"]
    )
    def test_reduction_feature_full(self, reduction):
        td = TensorDict(
            a=torch.ones(3, 4, 5, 6),
            b=TensorDict(
                c=torch.ones(3, 4, 5, 6, 7),
                d=torch.ones(3, 4, 5, 6),
                e=torch.ones(3, 4, 5) if reduction not in ("std", "var") else None,
                none=None,
                batch_size=(3, 4, 5),
            ),
            f=torch.ones(3, 4) if reduction not in ("std", "var") else None,
            none=None,
            batch_size=(3, 4),
        )
        if reduction == "quantile":
            reduced = getattr(td, reduction)(0.5, dim="feature", reduce=True)
        else:
            reduced = getattr(td, reduction)(dim="feature", reduce=True)
        assert reduced.shape == (3, 4)

        td = TensorDict(
            a=torch.ones(3, 4, 5),
            b=TensorDict(
                c=torch.ones(3, 4, 5),
                d=torch.ones(3, 4, 5),
                batch_size=(3, 4, 5),
            ),
            batch_size=(3, 4),
        )
        if reduction == "quantile":
            assert getattr(td, reduction)(0.5, reduce=True, dim="feature").shape == (
                3,
                4,
            )
            assert getattr(td, reduction)(0.5, reduce=True, dim=1).shape == (3, 5)
        else:
            assert getattr(td, reduction)(reduce=True, dim="feature").shape == (3, 4)
            assert getattr(td, reduction)(reduce=True, dim=1).shape == (3, 5)

    @pytest.mark.parametrize(
        "reduction", ["sum", "mean", "std", "amax", "prod", "quantile"]
    )
    def test_reduction_negative_dim_reduce_warns(self, reduction):
        # With reduce=True, a negative dim counts from the end of the leaves. It
        # warns, and will count from the end of the batch dims in 0.17 (#2044).
        x = torch.rand(3, 4, 5)
        td = TensorDict(
            a=x, b=TensorDict(c=x + 1, batch_size=(3, 4)), batch_size=(3, 4)
        )
        args = (0.5,) if reduction == "quantile" else ()
        leaves = torch.cat([x, x + 1], -1)
        for dim in (-1, (0, -1)) if reduction in ("sum", "mean", "std") else (-1,):
            with pytest.warns(
                FutureWarning,
                match="Starting with TensorDict 0.17, the default will change to "
                "counting it from the end of the batch dims",
            ) as record:
                result = getattr(td, reduction)(*args, dim=dim, reduce=True)
            assert record[0].filename == __file__
            torch.testing.assert_close(
                result, getattr(torch, reduction)(leaves, *args, dim=dim)
            )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            # a non-negative dim, and a negative dim without feature dims
            getattr(td, reduction)(*args, dim=1, reduce=True)
            td_flat = TensorDict(a=x[..., 0], batch_size=(3, 4))
            getattr(td_flat, reduction)(*args, dim=-1, reduce=True)
            getattr(td, reduction)(*args, dim=-1)

    @pytest.mark.parametrize(
        "reduction", ["amax", "amin", "max", "min", "prod", "cummax", "cummin"]
    )
    def test_reduction_tuple_dim_warns(self, reduction):
        # amax, amin, max, min, prod, cummax and cummin use only the first dim of
        # a tuple. amax and amin will reduce every dim in 0.17, the others reject
        # a tuple, as torch does (#2044).
        x = torch.rand(3, 4, 5)
        td = TensorDict(a=x, batch_size=(3, 4))
        category, match = (
            (FutureWarning, "the default will change to reducing every dim")
            if reduction in ("amax", "amin")
            else (DeprecationWarning, "will be removed in TensorDict 0.17")
        )
        kwargs = (
            {"return_indices": False}
            if reduction in ("max", "min", "cummax", "cummin")
            else {}
        )
        tuples = [(0, 1), (-1,)]
        if reduction not in ("amax", "amin"):
            tuples.append((1,))
        for dim in tuples:
            with pytest.warns(category, match=match) as record:
                result = getattr(td, reduction)(dim=dim, **kwargs)
            assert record[0].filename == __file__
            torch_reduction = {"max": "amax", "min": "amin"}.get(reduction, reduction)
            expected = getattr(torch, torch_reduction)(x, dim=dim[0])
            if reduction in ("cummax", "cummin"):
                expected = expected.values
            # the first dim of the tuple, not checked against the batch dims
            torch.testing.assert_close(result["a"], expected)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            getattr(td, reduction)(dim=1, **kwargs)
            getattr(td, reduction)(dim=-1, **kwargs)
            if reduction in ("amax", "amin"):
                # one dim inside the batch dims: the same result as torch
                assert getattr(td, reduction)(dim=(1,)).batch_size == (3,)

    @pytest.mark.parametrize("dim", [0, 1, -2, -1])
    def test_prod_keepdim(self, dim):
        # keepdim=True keeps the reduced batch dim with size 1, as torch.prod does
        td = TensorDict(
            a=torch.rand(2, 3, 4),
            b=TensorDict(c=torch.rand(2, 3, 4, 5), batch_size=(2, 3, 4)),
            batch_size=(2, 3),
        )
        batch_dim = dim % td.batch_dims
        result = td.prod(dim, keepdim=True)
        assert result.batch_size == torch.Size(
            [1 if i == batch_dim else s for i, s in enumerate(td.batch_size)]
        )
        for key in ("a", ("b", "c")):
            torch.testing.assert_close(
                result[key], td[key].prod(batch_dim, keepdim=True)
            )

    @pytest.mark.parametrize("dim", [0, 1])
    def test_prod_keepdim_reduce(self, dim):
        # reduce=True reduces the leaves concatenated along dim, as sum does
        td = TensorDict(a=torch.rand(2, 3, 4), b=torch.rand(2, 3, 4), batch_size=(2, 3))
        torch.testing.assert_close(
            td.prod(dim, keepdim=True, reduce=True),
            torch.cat([td["a"], td["b"]], dim).prod(dim, keepdim=True),
        )

    def test_quantile(self):
        """Test quantile reduction functionality."""
        td = TensorDict(
            a=torch.randn(3, 4, 5),
            b=TensorDict(
                c=torch.randn(3, 4, 5, 6),
                d=torch.randn(3, 4, 5),
                batch_size=(3, 4, 5),
            ),
            batch_size=(3, 4),
        )

        # Test median (0.5 quantile)
        median_td = td.quantile(0.5)
        assert median_td.batch_size == torch.Size([])
        assert isinstance(median_td["a"], torch.Tensor)
        assert median_td["a"].shape == torch.Size([])

        # Test median with reduce=True
        median_reduced = td.quantile(0.5, reduce=True)
        assert isinstance(median_reduced, torch.Tensor)
        assert median_reduced.shape == torch.Size([])

        # Test quantile along dimension
        quantile_dim = td.quantile(0.5, dim=0)
        assert quantile_dim.batch_size == torch.Size([4])
        assert quantile_dim["a"].shape == torch.Size([4, 5])

        # Test multiple quantiles
        quantiles = torch.tensor([0.25, 0.5, 0.75])
        multi_quantile = td.quantile(quantiles, dim=0)
        assert multi_quantile.batch_size == torch.Size([3, 4])
        assert multi_quantile["a"].shape == torch.Size([3, 4, 5])

        # Test feature dimension
        quantile_feature = td.quantile(0.5, dim="feature")
        assert quantile_feature.batch_size == torch.Size([3, 4])
        assert quantile_feature["a"].shape == torch.Size([3, 4])

        # Test with keepdim
        quantile_keepdim = td.quantile(0.5, dim=0, keepdim=True)
        assert quantile_keepdim.batch_size == torch.Size([1, 4])
        assert quantile_keepdim["a"].shape == torch.Size([1, 4, 5])

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"dim": 0},
            {"dim": -1},
            {"dim": 0, "keepdim": True},
            {"keepdim": True},
            {"dim": "feature"},
        ],
        ids=["dim", "neg_dim", "dim_keepdim", "keepdim", "feature"],
    )
    def test_quantile_tensor_q(self, kwargs):
        # With a 1-d tensor q, the result stacks the results of each quantile
        # along a new first dim, as torch.quantile does
        td = TensorDict(
            a=torch.randn(3, 4, 5),
            b=TensorDict(c=torch.randn(3, 4, 5, 6), batch_size=(3, 4, 5)),
            batch_size=(3, 4),
        )
        q = torch.tensor([0.25, 0.5])
        result = td.quantile(q, **kwargs)
        expected = torch.stack([td.quantile(q_i.item(), **kwargs) for q_i in q])
        assert result.batch_size == expected.batch_size
        assert result["b"].batch_size == expected["b"].batch_size
        assert_allclose_td(result, expected)
        assert_allclose_td(result.unbind(0)[1], expected[1])
        # A 0-d tensor q adds no dim
        assert td.quantile(q[0], **kwargs).batch_size == expected.batch_size[1:]

        if "dim" in kwargs:
            td.names = ["x", "y"]
            result = td.quantile(q, **kwargs)
            expected = td.quantile(0.5, **kwargs)
            assert result.names == [None, *expected.names]
            assert result["b"].names == [None, *expected["b"].names]

    @pytest.mark.parametrize("keepdim", [False, True])
    @pytest.mark.parametrize("batch_size", [(3, 4), (3, 4, 5)])
    def test_quantile_tuple_dim(self, batch_size, keepdim):
        # torch.quantile takes one dim: a tuple reduces the leaves and the batch
        # size over its first dim only. Passing one is deprecated, and will be
        # rejected in 0.17, as torch does (#2044).
        x = torch.rand(3, 4, 5)
        td = TensorDict(a=x, batch_size=batch_size)
        for dim in [(0, 1), (-1,)]:
            with pytest.warns(
                DeprecationWarning, match="will be removed in TensorDict 0.17"
            ) as record:
                result = td.quantile(0.5, dim=dim, keepdim=keepdim)
            assert record[0].filename == __file__
            expected = td.quantile(0.5, dim=dim[0], keepdim=keepdim)
            assert result.batch_size == expected.batch_size
            assert_allclose_td(result, expected)
            assert result["a"].shape[: result.batch_dims] == result.batch_size
            result.unbind(0)

    def test_subclassing(self):
        class SubTD(TensorDict): ...

        t = SubTD(a=torch.randn(3))
        assert isinstance(t + t, SubTD)
        assert isinstance(t / 2, SubTD)
        assert isinstance(2 / t, SubTD)
        assert isinstance(t.to(torch.float), SubTD)
        assert isinstance(t.to("cpu"), SubTD)
        assert isinstance(torch.zeros_like(t), SubTD)
        assert isinstance(t.copy(), SubTD)
        assert isinstance(t.clone(), SubTD)
        assert isinstance(t.empty(), SubTD)
        assert isinstance(t.select(), SubTD)
        assert isinstance(t.exclude("a"), SubTD)
        assert isinstance(t.split_keys({"a"})[0], SubTD)
        assert isinstance(t.flatten_keys(), SubTD)
        assert isinstance(t.unflatten_keys(), SubTD)
        stack = torch.stack([t, t])
        assert isinstance(stack, SubTD)
        assert isinstance(stack[0], SubTD)
        assert isinstance(stack.unbind(0)[0], SubTD)
        assert isinstance(stack.split(1)[0], SubTD)
        assert isinstance(stack.gather(0, torch.ones((1,), dtype=torch.long)), SubTD)
        unsqueeze = stack.unsqueeze(0)
        assert isinstance(unsqueeze, SubTD)
        assert isinstance(unsqueeze.transpose(1, 0), SubTD)
        assert isinstance(unsqueeze.permute(1, 0), SubTD)
        assert isinstance(unsqueeze.squeeze(), SubTD)
        assert isinstance(unsqueeze.reshape(-1), SubTD)
        assert isinstance(unsqueeze.view(-1), SubTD)

    def test_sub_td_expand_shares_parent(self):
        td = TensorDict(
            {
                "a": torch.arange(24.0).view(2, 4, 3),
                ("n", "b"): torch.zeros(2, 4, 3, 1),
            },
            [2, 4, 3],
        )
        for index in (1, slice(0, 1), torch.tensor([1, 0])):
            sub = td._get_sub_tensordict(index)
            out = sub.expand(5, *sub.batch_size)
            assert type(out) is TensorDict
            assert out.batch_size == (5, *sub.batch_size)
            assert (out[0] == sub).all()
            if not isinstance(index, torch.Tensor):
                assert out["a"].untyped_storage().data_ptr() == (
                    td["a"].untyped_storage().data_ptr()
                )
            assert out.expand(-1, *sub.batch_size).batch_size == out.batch_size
        # names, as for a TensorDict
        td.names = ["x", "y", "z"]
        sub = td._get_sub_tensordict(1)
        out = sub.expand(2, 4, 3)
        assert out.names == sub.to_tensordict().expand(2, 4, 3).names
        assert out.names == [None, "y", "z"]
        assert out["n"].names == [None, "y", "z"]

    @pytest.mark.parametrize("device", get_available_devices())
    def test_subtensordict_construction(self, device):
        torch.manual_seed(1)
        td = TensorDict(batch_size=(4, 5))
        val1 = torch.randn(4, 5, 1, device=device)
        val2 = torch.randn(4, 5, 6, dtype=torch.double, device=device)
        val1_copy = val1.clone()
        val2_copy = val2.clone()
        td.set("key1", val1)
        td.set("key2", val2)
        std1 = td._get_sub_tensordict(2)
        std2 = std1._get_sub_tensordict(2)
        idx = (2, 2)
        std_control = td._get_sub_tensordict(idx)
        assert (std_control.get("key1") == std2.get("key1")).all()
        assert (std_control.get("key2") == std2.get("key2")).all()

        # write values
        with pytest.raises(RuntimeError, match="is prohibited for existing tensors"):
            std_control.set("key1", torch.randn(1, device=device))
        with pytest.raises(RuntimeError, match="is prohibited for existing tensors"):
            std_control.set("key2", torch.randn(6, device=device, dtype=torch.double))

        subval1 = torch.randn(1, device=device)
        subval2 = torch.randn(6, device=device, dtype=torch.double)
        std_control.set_("key1", subval1)
        std_control.set_("key2", subval2)
        assert (val1_copy[idx] != subval1).all()
        assert (td.get("key1")[idx] == subval1).all()
        assert (td.get("key1")[1, 1] == val1_copy[1, 1]).all()

        assert (val2_copy[idx] != subval2).all()
        assert (td.get("key2")[idx] == subval2).all()
        assert (td.get("key2")[1, 1] == val2_copy[1, 1]).all()

        assert (std_control.get("key1") == std2.get("key1")).all()
        assert (std_control.get("key2") == std2.get("key2")).all()

        assert std_control.get_parent_tensordict() is td
        assert (
            std_control.get_parent_tensordict()
            is std2.get_parent_tensordict().get_parent_tensordict()
        )

    @pytest.mark.parametrize("device", get_available_devices())
    def test_tensordict_device(self, device):
        tensordict = TensorDict({"a": torch.randn(3, 4)}, [])
        assert tensordict.device is None

        tensordict = TensorDict({"a": torch.randn(3, 4, device=device)}, [])
        assert tensordict["a"].device == device
        assert tensordict.device is None

        tensordict = TensorDict(
            {
                "a": torch.randn(3, 4, device=device),
                "b": torch.randn(3, 4),
                "c": torch.randn(3, 4, device="cpu"),
            },
            [],
            device=device,
        )
        assert tensordict.device == device
        assert tensordict["a"].device == device
        assert tensordict["b"].device == device
        assert tensordict["c"].device == device

        tensordict = TensorDict({}, [], device=device)
        tensordict["a"] = torch.randn(3, 4)
        tensordict["b"] = torch.randn(3, 4, device="cpu")
        assert tensordict["a"].device == device
        assert tensordict["b"].device == device

        tensordict = TensorDict(
            {"a": torch.randn(3, 4), "b": {"c": torch.randn(3, 4)}}, []
        )
        tensordict = tensordict.to(device)
        assert tensordict.device == device
        assert tensordict["a"].device == device

        tensordict_cpu = tensordict.to("cpu", inplace=True)
        assert tensordict_cpu.device == torch.device("cpu")
        for v in tensordict_cpu.values(True, True):
            assert v.device == torch.device("cpu")
        assert tensordict_cpu is tensordict
        assert tensordict_cpu["b"] is tensordict["b"]
        assert tensordict_cpu["b"].device == torch.device("cpu")

    @pytest.mark.skipif(
        torch.cuda.device_count() == 0 and npu_device_count == 0,
        reason="no cuda or npu device detected",
    )
    @pytest.mark.parametrize("device", get_available_devices()[1:])
    def test_tensordict_error_messages(self, device):
        sub1 = TensorDict({"a": torch.randn(2, 3)}, [2])
        sub2 = TensorDict({"a": torch.randn(2, 3, device=device)}, [2])
        td1 = TensorDict({"sub": sub1}, [2])
        td2 = TensorDict({"sub": sub2}, [2])

        with pytest.raises(
            RuntimeError, match='tensors on different devices at key "sub" / "a"'
        ):
            torch.cat([td1, td2], 0)

    @pytest.mark.parametrize("device", get_available_devices())
    def test_tensordict_indexing(self, device):
        torch.manual_seed(1)
        td = TensorDict(batch_size=(4, 5))
        td.set("key1", torch.randn(4, 5, 1, device=device))
        td.set("key2", torch.randn(4, 5, 6, device=device, dtype=torch.double))

        td_select = td[2, 2]
        td_select._check_batch_size()

        td_select = td[2, :2]
        td_select._check_batch_size()

        td_select = td[None, :2]
        td_select._check_batch_size()

        td_reconstruct = stack_td(list(td), 0, contiguous=False)
        assert (td_reconstruct == td).all(), (
            f"td and td_reconstruct differ, got {td} and {td_reconstruct}"
        )

        superlist = [stack_td(list(_td), 0, contiguous=False) for _td in td]
        td_reconstruct = stack_td(superlist, 0, contiguous=False)
        assert (td_reconstruct == td).all(), (
            f"td and td_reconstruct differ, got {td == td_reconstruct}"
        )

        x = torch.randn(4, 5, device=device)
        td = TensorDict(
            source={"key1": torch.zeros(3, 4, 5, device=device)},
            batch_size=[3, 4],
        )
        td[0].set_("key1", x)
        torch.testing.assert_close(td.get("key1")[0], x)
        torch.testing.assert_close(td.get("key1")[0], td[0].get("key1"))

        y = torch.randn(3, 5, device=device)
        td[:, 0].set_("key1", y)
        torch.testing.assert_close(td.get("key1")[:, 0], y)
        torch.testing.assert_close(td.get("key1")[:, 0], td[:, 0].get("key1"))

    @set_printoptions(compact=False)
    def test_tensordict_prealloc_nested(self):
        N = 3
        B = 5
        T = 4
        buffer = TensorDict(batch_size=[B, N])

        td_0 = TensorDict(
            {
                "env.time": torch.rand(N, 1),
                "agent.obs": TensorDict(
                    {  # assuming 3 agents in a multi-agent setting
                        "image": torch.rand(N, T, 64),
                        "state": torch.rand(N, T, 3, 32, 32),
                    },
                    batch_size=[N, T],
                ),
            },
            batch_size=[N],
        )

        td_1 = td_0.clone()
        buffer[0] = td_0
        buffer[1] = td_1
        assert (
            repr(buffer)
            == """TensorDict(
    fields={
        agent.obs: TensorDict(
            fields={
                image: Tensor(shape=torch.Size([5, 3, 4, 64]), device=cpu, dtype=torch.float32, is_shared=False),
                state: Tensor(shape=torch.Size([5, 3, 4, 3, 32, 32]), device=cpu, dtype=torch.float32, is_shared=False)},
            batch_size=torch.Size([5, 3, 4]),
            device=None,
            is_shared=False),
        env.time: Tensor(shape=torch.Size([5, 3, 1]), device=cpu, dtype=torch.float32, is_shared=False)},
    batch_size=torch.Size([5, 3]),
    device=None,
    is_shared=False)"""
        )
        assert buffer.batch_size == torch.Size([B, N])
        assert buffer["agent.obs"].batch_size == torch.Size([B, N, T])

    @pytest.mark.parametrize("device", get_available_devices())
    def test_tensordict_set(self, device):
        torch.manual_seed(1)
        td = TensorDict(batch_size=(4, 5), device=device)
        td.set("key1", torch.randn(4, 5))
        assert td.device == torch.device(device)
        # by default inplace:
        with pytest.raises(RuntimeError):
            td.set("key1", torch.randn(5, 5, device=device))

        # robust to dtype casting
        td.set_("key1", torch.ones(4, 5, device=device, dtype=torch.double))
        assert (td.get("key1") == 1).all()

        # robust to device casting
        td.set("key_device", torch.ones(4, 5, device="cpu", dtype=torch.double))
        assert td.get("key_device").device == torch.device(device)

        with pytest.raises(KeyError, match="not found in TensorDict with keys"):
            td.set_("smartypants", torch.ones(4, 5, device="cpu", dtype=torch.double))
        # test set_at_
        td.set("key2", torch.randn(4, 5, 6, device=device))
        x = torch.randn(6, device=device)
        td.set_at_("key2", x, (2, 2))
        assert (td.get("key2")[2, 2] == x).all()

        # test set_at_ with dtype casting
        x = torch.randn(6, dtype=torch.double, device=device)
        td.set_at_("key2", x, (2, 2))  # robust to dtype casting
        torch.testing.assert_close(td.get("key2")[2, 2], x.to(torch.float))

        td.set(
            "key1",
            torch.zeros(4, 5, dtype=torch.double, device=device),
            inplace=True,
            non_blocking=False,
        )
        assert (td.get("key1") == 0).all()
        td.set(
            "key1",
            torch.randn(4, 5, 1, 2, dtype=torch.double, device=device),
            inplace=False,
        )
        assert td["key1"].shape == td._tensordict["key1"].shape

    @pytest.mark.parametrize(
        "memory_format, shape",
        [
            (torch.channels_last, (2, 3, 4, 5)),
            (torch.channels_last_3d, (2, 3, 4, 5, 6)),
        ],
        ids=["channels_last", "channels_last_3d"],
    )
    @pytest.mark.parametrize(
        "args",
        [(), ("cpu",), ("meta",), (torch.float64,)],
        ids=["no-device", "same-device", "other-device", "dtype"],
    )
    @pytest.mark.parametrize("td_type", ["td", "consolidated", "sub_td"])
    def test_to_memory_format(self, memory_format, shape, args, td_type):
        # As in nn.Module.to, the memory format applies to the 4D and 5D leaves
        td = TensorDict(
            a=torch.randn(shape),
            b=torch.randn(2, 3),
            nested=TensorDict(c=torch.randn(shape), batch_size=[2]),
            batch_size=[2],
            device="cpu",
        )
        if td_type == "consolidated":
            td = td.consolidate()
        elif td_type == "sub_td":
            td = td._get_sub_tensordict(slice(None))
        out = td.to(*args, memory_format=memory_format)
        assert out["a"].is_contiguous(memory_format=memory_format)
        assert out["nested", "c"].is_contiguous(memory_format=memory_format)
        assert out["b"].stride() == (3, 1)
        if args != ("meta",):
            assert (out == td).all()

    @staticmethod
    def _cast_filter_td():
        return TensorDict(
            x=torch.zeros(2, 3),
            cells=torch.zeros(2, 3, dtype=torch.long),
            mask=torch.zeros(2, dtype=torch.bool),
            info=NonTensorData("info"),
            point_data=TensorDict(
                p=torch.zeros(2),
                zone=torch.zeros(2, dtype=torch.int32),
                batch_size=[2],
            ),
            batch_size=[2],
        )

    @pytest.mark.parametrize(
        "td_type", ["td", "locked", "lazy", "params", "sub_td", "unsqueezed"]
    )
    @pytest.mark.parametrize(
        "call",
        [
            ("to", (torch.bfloat16,), {}),
            ("to", ("cpu", torch.bfloat16), {}),
            ("to", (), {"dtype": torch.bfloat16, "non_blocking": True}),
            ("to", (torch.zeros((), dtype=torch.bfloat16),), {}),
            ("bfloat16", (), {}),
            ("type", (torch.bfloat16,), {}),
        ],
        ids=["to-dtype", "to-device-dtype", "to-kwargs", "to-tensor", "bf16", "type"],
    )
    def test_to_cast_filter(self, td_type, call):
        # cast_filter selects the leaves the dtype cast applies to; it gets
        # the key as a tuple of str and is never called on non-tensor data
        td = self._cast_filter_td()
        if td_type == "locked":
            td = td.lock_()
        elif td_type == "lazy":
            td = lazy_stack(list(td.unbind(0)))
        elif td_type == "params":
            td = TensorDictParams(td.exclude("info"))
        elif td_type == "sub_td":
            td = td._get_sub_tensordict(slice(None))
        elif td_type == "unsqueezed":
            td = td.unsqueeze(0)
        seen = []

        def cast_filter(key, value):
            assert isinstance(key, tuple) and all(isinstance(k, str) for k in key)
            assert isinstance(value, torch.Tensor)
            seen.append(key)
            return tensordict.is_inexact(value)

        name, args, kwargs = call
        with (
            pytest.warns(FutureWarning, match="type\\(\\) returns an unlocked")
            if name == "type" and td_type == "locked"
            else contextlib.nullcontext()
        ):
            out = getattr(td, name)(*args, cast_filter=cast_filter, **kwargs)
        assert set(seen) == {
            ("x",),
            ("cells",),
            ("mask",),
            ("point_data", "p"),
            ("point_data", "zone"),
        }
        assert out["x"].dtype == torch.bfloat16
        assert out["point_data", "p"].dtype == torch.bfloat16
        assert out["cells"].dtype == torch.long
        assert out["mask"].dtype == torch.bool
        assert out["point_data", "zone"].dtype == torch.int32
        assert (out == td.to(torch.bfloat16)).all()
        if td_type not in ("params", "lazy", "sub_td", "unsqueezed"):
            # The leaves left out are not copied
            assert out["cells"] is td["cells"]
            assert out.get_non_tensor("info") == "info"
        if td_type == "locked" and name != "type":
            # type() does not propagate the lock until 0.17 (#2959), with or
            # without cast_filter
            assert out.is_locked
        elif td_type == "lazy":
            assert isinstance(out, LazyStackedTensorDict)
        elif td_type == "params" and name == "to":
            assert isinstance(out, TensorDictParams)

    @pytest.mark.parametrize(
        "method",
        [
            "bool",
            "double",
            "float",
            "half",
            "int",
            "bfloat16",
            "complex64",
            "float16",
            "float32",
            "float64",
            "int16",
            "int32",
            "int64",
            "int8",
            "uint8",
        ],
    )
    def test_dtype_shorthand_cast_filter(self, method):
        td = self._cast_filter_td()
        dtype = getattr(td, method)()["x"].dtype
        # A keyed predicate: leave point_data out
        out = getattr(td, method)(
            cast_filter=lambda k, v: tensordict.is_inexact(v) and k[0] != "point_data"
        )
        assert out["x"].dtype == dtype
        assert out["point_data", "p"].dtype == torch.float32
        assert out["cells"].dtype == torch.long
        assert out["mask"].dtype == torch.bool
        assert out["point_data", "zone"].dtype == torch.int32
        # None casts every leaf, as without the keyword
        out = getattr(td, method)(cast_filter=None)
        assert out["cells"].dtype == out["mask"].dtype == dtype

    @pytest.mark.parametrize("cls", [TensorDict, LazyStackedTensorDict])
    def test_dtype_shorthand_signature(self, cls):
        # The generated dtype shorthands show their cast_filter keyword
        names = [
            "bfloat16",
            "complex128",
            "complex32",
            "complex64",
            "float16",
            "float32",
            "float64",
            "int16",
            "int32",
            "int64",
            "int8",
            "qint32",
            "qint8",
            "quint4x2",
            "quint8",
            "uint16",
            "uint32",
            "uint64",
            "uint8",
        ]
        for name in names:
            parameter = inspect.signature(getattr(cls, name)).parameters["cast_filter"]
            assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
            assert parameter.default is None

    @pytest.mark.parametrize("name", ["qint32", "qint8", "quint4x2", "quint8"])
    def test_quantized_dtype_shorthand_deprecated(self, name):
        # A cast cannot supply the scale and zero point of a quantized tensor,
        # so these raise for any float leaf (#3150)
        @tensorclass
        class MyClass:
            pass

        match = rf"{name}\(\) is deprecated and will be removed in TensorDict 0\.18\..*quantize_per_tensor"
        for obj in (TensorDict(batch_size=[3]), MyClass(batch_size=[3])):
            with pytest.warns(DeprecationWarning, match=match):
                out = getattr(obj, name)()
            assert type(out) is type(obj)
            assert out.batch_size == (3,)

    def test_to_cast_filter_integer_target(self):
        # An integer target does not raise: the filter does what it says
        td = self._cast_filter_td()
        out = td.to(torch.int64, cast_filter=tensordict.is_inexact)
        assert out["x"].dtype == torch.int64
        assert out["mask"].dtype == torch.bool
        assert out["point_data", "zone"].dtype == torch.int32

    @pytest.mark.parametrize("cast_filter", [None, tensordict.is_inexact])
    def test_to_cast_filter_attrs(self, cast_filter):
        # The attrs give each leaf its dtype: cast_filter does not apply
        td = self._cast_filter_td().exclude("info")
        attrs = td.double().attrs(fields=("device", "dtype"))
        out = td.to(attrs, cast_filter=cast_filter)
        assert (out == td.to(attrs)).all()
        assert out["cells"].dtype == out["mask"].dtype == torch.float64

    def test_to_cast_filter_device_and_memory_format(self):
        # The device and memory format apply to every leaf, the dtype to the
        # selected ones
        td = TensorDict(
            img=torch.randn(2, 3, 4, 5),
            ids=torch.zeros(2, 3, 4, 5, dtype=torch.long),
            batch_size=[2],
        )
        out = td.to(
            torch.float64,
            memory_format=torch.channels_last,
            cast_filter=tensordict.is_inexact,
        )
        assert out["img"].dtype == torch.float64
        assert out["ids"].dtype == torch.long
        for value in out.values():
            assert value.is_contiguous(memory_format=torch.channels_last)
        out = td.to("meta", torch.float64, cast_filter=tensordict.is_inexact)
        assert out.device == torch.device("meta")
        assert out["ids"].device == torch.device("meta")
        assert out["img"].dtype == torch.float64
        assert out["ids"].dtype == torch.long
        # Without a dtype, cast_filter is not called
        out = td.to("meta", cast_filter=lambda k, v: pytest.fail("called"))
        assert out["ids"].device == torch.device("meta")

    def test_to_cast_filter_inplace_and_context_manager(self):
        td = self._cast_filter_td()
        out = td.to(torch.float64, cast_filter=tensordict.is_inexact, inplace=True)
        assert out is td
        assert td["x"].dtype == torch.float64
        assert td["cells"].dtype == torch.long
        td = self._cast_filter_td()
        with td.to(torch.float64, cast_filter=tensordict.is_inexact) as td64:
            assert td64["x"].dtype == torch.float64
            assert td64["cells"].dtype == torch.long
            td64["x"] += 1
        assert td["x"].dtype == torch.float32
        assert (td["x"] == 1).all()
        assert td["cells"].dtype == torch.long

    def test_to_cast_filter_lazy_stack_exclusive_keys(self):
        # The keys are those of the members, without their index
        td = lazy_stack(
            [
                TensorDict(a=torch.zeros(()), n=TensorDict(b=torch.zeros(()))),
                TensorDict(a=torch.zeros(()), c=torch.zeros(())),
            ]
        )
        for locked in (False, True):
            if locked:
                td.lock_()
            seen = []
            out = td.to(
                torch.float64,
                cast_filter=lambda k, v, seen=seen: seen.append(k) or k != ("a",),
            )
            assert sorted(seen) == [("a",), ("a",), ("c",), ("n", "b")]
            assert out.tensordicts[0]["a"].dtype == torch.float32
            assert out.tensordicts[0]["n", "b"].dtype == torch.float64
            assert out.tensordicts[1]["c"].dtype == torch.float64

    def test_dtype_predicates(self):
        tensors = {
            torch.float32: (True, True, False, False),
            torch.bfloat16: (True, True, False, False),
            torch.complex64: (True, False, False, False),
            torch.int64: (False, False, True, False),
            torch.uint8: (False, False, True, False),
            torch.bool: (False, False, False, True),
        }
        predicates = (
            tensordict.is_inexact,
            tensordict.is_floating,
            tensordict.is_integer,
            tensordict.is_bool,
        )
        for dtype, expected in tensors.items():
            t = torch.zeros(2, dtype=dtype)
            # Called as fn(value) and as fn(key, value)
            assert tuple(p(t) for p in predicates) == expected
            assert tuple(p(("a", "b"), t) for p in predicates) == expected
        td = self._cast_filter_td()
        floats = td.apply(lambda t: t if tensordict.is_floating(t) else None)
        assert set(floats.keys(True, True)) == {"x", ("point_data", "p")}

    def test_to_memory_leak(self):
        """Test that the original tensordict is properly garbage collected when using to() method."""
        import gc

        # Create a tensordict
        td_make = lambda: TensorDict(
            {"a": torch.randn(3, 4), "b": torch.randn(3, 4)}, batch_size=[3]
        )

        # Create a weak reference to track the original tensordict
        td = td_make()
        td_ref = weakref.ref(td)

        # Verify the tensordict exists
        assert td_ref() is not None

        # Use the to method to create a new tensordict
        td = td_make()
        td_ref = weakref.ref(td)
        td_new = td.to("cpu")

        # The original tensordict should still exist (we have a reference to it)
        assert td_ref() is not None

        # Delete the original reference
        del td

        # Force garbage collection
        gc.collect()

        # The original tensordict should now be garbage collected
        assert td_ref() is None, "Original tensordict was not garbage collected"

        # Verify the new tensordict still works
        assert td_new["a"].device.type == "cpu"
        assert td_new["b"].device.type == "cpu"

    @pytest.mark.parametrize(
        "args,kwargs",
        [
            ((torch.float64,), {}),
            ((), {"dtype": torch.float64}),
            # The tensordict is on cpu already: to() returns a new one all the same
            (("cpu", torch.float64), {}),
            ((torch.zeros((), dtype=torch.float64),), {}),
            ((), {"other": TensorDict(a=torch.zeros((), dtype=torch.float64))}),
            (
                (
                    TensorDict(
                        x=torch.zeros(3, dtype=torch.float64),
                        i=torch.zeros(3, dtype=torch.float64),
                        batch_size=[3],
                    ).attrs(),
                ),
                {},
            ),
            ((torch.float64,), {"non_blocking": None}),
        ],
        ids=[
            "dtype",
            "dtype_kwarg",
            "device_dtype",
            "tensor",
            "other",
            "attrs",
            "non_blocking_none",
        ],
    )
    def test_to_context_manager_restores_dtype(self, args, kwargs):
        td = TensorDict(
            x=torch.zeros(3),
            i=torch.arange(3),
            nested=TensorDict(b=torch.ones(3, dtype=torch.bool), batch_size=[3]),
            batch_size=[3],
            device="cpu",
        )
        with td.to(*args, **kwargs) as td64:
            assert td64 is not td
            assert td64["i"].dtype == torch.float64
            td64["x"] += 0.5
            td64["y"] = td64["x"] * 2
        # On exit, each entry gets its original dtype back
        assert td["x"].dtype == torch.float32
        assert (td["x"] == 0.5).all()
        assert td["i"].dtype == torch.int64
        assert (td["i"] == torch.arange(3)).all()
        assert td["nested", "b"].dtype == torch.bool
        # An entry added in the block keeps its dtype
        assert td["y"].dtype == torch.float64
        assert (td["y"] == 1).all()

    @pytest.mark.parametrize(
        "args,kwargs",
        [
            (("cpu",), {}),
            (
                (
                    TensorDict(i=torch.zeros(3), batch_size=[3]).attrs(
                        fields=("device",)
                    ),
                ),
                {},
            ),
            (("cpu",), {"non_blocking": None}),
        ],
        ids=["device", "attrs", "device_non_blocking_none"],
    )
    def test_to_context_manager_device_only_keeps_dtype(self, args, kwargs):
        # A device-only to() restores the devices only: an entry given another
        # dtype in the block keeps it
        td = TensorDict(x=torch.zeros(3), i=torch.arange(3), batch_size=[3])
        with td.to(*args, **kwargs) as td_cpu:
            assert td_cpu is not td
            td_cpu["i"] = td_cpu["i"] / 2
        assert td["x"].dtype == torch.float32
        assert td["i"].dtype == torch.float32
        assert (td["i"] == torch.arange(3) / 2).all()

    @pytest.mark.parametrize(
        "kwargs",
        [{}, {"non_blocking": True}, {"num_threads": 2}, {"other": TensorDict()}],
        ids=["none", "non_blocking", "num_threads", "other"],
    )
    def test_to_sub_tensordict_copies(self, kwargs):
        # without a device, a sub-tensordict returns a TensorDict copy
        td = TensorDict(x=torch.zeros(4, 3), batch_size=[4])
        sub = td._get_sub_tensordict(slice(0, 2))
        out = sub.to(**kwargs)
        assert type(out) is TensorDict
        out["x"] += 1
        assert (td["x"] == 0).all()

    def test_to_context_manager_sub_tensordict_same_device(self):
        # to() on the device of a sub-tensordict returns it, so the block
        # writes to the source and nothing is written back on exit
        td = TensorDict(x=torch.zeros(4, 3), batch_size=[4], device="cpu")
        sub = td._get_sub_tensordict(slice(0, 2))
        with sub.to(sub.device) as same:
            assert same is sub
            same["x"] += 1
        assert (td["x"][:2] == 1).all()
        assert (td["x"][2:] == 0).all()

    @pytest.mark.skipif(not _has_streaming, reason="streaming is not installed")
    def test_to_mds(self, tmpdir):
        td = TensorDict(
            a=[0, 1, 2],
            b=[0, 1, 0],
            c=torch.tensor([[4, 5], [6, 7], [8, 9]]),
            d=["a string!", "another string!", "again!"],
            e=torch.tensor([0.5, 1.5, 2.5]),
            f=torch.tensor([0.25, 1.25, 2.25], dtype=torch.float64),
            batch_size=[3],
        )

        tmpdir = str(tmpdir)
        td.to_mds(out=tmpdir)

        # Load the dataset
        dataset = streaming_dataset(local=tmpdir, remote=None, batch_size=2)
        dl = torch.utils.data.DataLoader(  # noqa: TOR401
            dataset=dataset, batch_size=2, collate_fn=TensorDict.from_list
        )
        batches = list(dl)
        batches = [_batch for batch in batches for _batch in batch.unbind(0)]
        test_td = torch.stack(batches)
        assert_allclose_td(td, test_td)

    @pytest.mark.skipif(not _has_streaming, reason="streaming is not installed")
    def test_to_mds_zero_dim(self, tmpdir):
        # a tensordict without batch dims is written as one row
        td = TensorDict(a=torch.arange(3), s="a string", n=3, x=0.5)

        tmpdir = str(tmpdir)
        td.to_mds(out=tmpdir)

        dataset = streaming_dataset(local=tmpdir, remote=None, batch_size=1)
        assert len(dataset) == 1
        assert_allclose_td(td, TensorDict.from_list([dataset[0]])[0])

    @pytest.mark.skipif(not _has_streaming, reason="streaming is not installed")
    def test_to_mds_zero_dim_writer(self, tmpdir):
        # a writer passed by the caller stays open for more samples
        from streaming import MDSWriter

        tds = [
            TensorDict(a=torch.arange(3) + k, s=f"string {k}", n=k, x=k + 0.5)
            for k in range(3)
        ]

        tmpdir = str(tmpdir)
        writer = MDSWriter(
            out=tmpdir,
            columns={"a": "ndarray", "s": "str", "n": "int", "x": "float32"},
        )
        for td in tds:
            td.to_mds(out=tmpdir, writer=writer)
        writer.finish()

        dataset = streaming_dataset(local=tmpdir, remote=None, batch_size=1)
        assert len(dataset) == 3
        test_td = TensorDict.from_list([dataset[i] for i in range(3)])
        assert_allclose_td(torch.stack(tds), test_td)

    @pytest.mark.skipif(not _has_streaming, reason="streaming is not installed")
    def test_to_mds_zero_dim_writer_pkl(self, tmpdir):
        # a pkl column of the caller's writer stores the tensor itself, and
        # entries that NumPy cannot take are fine outside the converted columns
        from streaming import MDSWriter

        td = TensorDict(
            a=torch.arange(3, dtype=torch.bfloat16),
            b=torch.arange(2),
            g=torch.ones(2, requires_grad=True),
        )

        tmpdir = str(tmpdir)
        with MDSWriter(out=tmpdir, columns={"a": "pkl", "b": "ndarray"}) as writer:
            td.to_mds(out=tmpdir, writer=writer)

        dataset = streaming_dataset(
            local=tmpdir, remote=None, batch_size=1, allow_unsafe_types=True
        )
        row = dataset[0]
        assert isinstance(row["a"], torch.Tensor)
        assert row["a"].dtype == torch.bfloat16
        assert (row["a"] == td["a"]).all()
        assert "g" not in row
        assert isinstance(row["b"], np.ndarray)
        assert (row["b"] == td["b"].numpy()).all()

    @pytest.mark.skipif(not _has_streaming, reason="streaming is not installed")
    @pytest.mark.parametrize("finish_writer", [None, True, False])
    def test_to_mds_writer_finish(self, tmpdir, finish_writer):
        # after a tensordict with batch dims, a writer passed by the caller is
        # finished unless finish_writer=False; the default warns that it stays
        # open from 0.17 (#2967)
        from streaming import MDSWriter

        td = TensorDict(a=torch.arange(4), batch_size=[4])

        tmpdir = str(tmpdir)
        writer = MDSWriter(out=tmpdir, columns={"a": "int"})
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            td[:2].to_mds(out=tmpdir, writer=writer, finish_writer=finish_writer)
        record = [w for w in record if "finish_writer" in str(w.message)]
        assert len(record) == (finish_writer is None)
        if record:
            assert record[0].category is FutureWarning
            assert record[0].filename == __file__
        index = os.path.join(tmpdir, "index.json")
        assert os.path.exists(index) == (finish_writer is not False)
        if finish_writer is False:
            td[2:].to_mds(out=tmpdir, writer=writer, finish_writer=False)
            writer.finish()

        dataset = streaming_dataset(local=tmpdir, remote=None, batch_size=1)
        n = 4 if finish_writer is False else 2
        assert len(dataset) == n
        test_td = TensorDict.from_list([dataset[i] for i in range(n)])
        assert (test_td["a"] == td["a"][:n]).all()

    @pytest.mark.skipif(not _has_streaming, reason="streaming is not installed")
    @pytest.mark.parametrize("finish_writer", [None, True, False])
    @pytest.mark.parametrize("batched", [True, False])
    def test_to_mds_writer_finish_silent(self, tmpdir, finish_writer, batched):
        # calls whose result stays the same in 0.17 do not warn: a writer that
        # to_mds creates is always finished, and a caller's writer is left
        # open for a tensordict without batch dims unless finish_writer=True
        from streaming import MDSWriter

        td = TensorDict(a=torch.arange(2), batch_size=[2] if batched else [])

        tmpdir = str(tmpdir)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            if batched:
                td.to_mds(out=tmpdir, finish_writer=finish_writer)
            else:
                writer = MDSWriter(out=tmpdir, columns={"a": "ndarray"})
                td.to_mds(out=tmpdir, writer=writer, finish_writer=finish_writer)
                assert os.path.exists(os.path.join(tmpdir, "index.json")) == (
                    finish_writer is True
                )
                if finish_writer is not True:
                    writer.finish()
        assert not [w for w in record if "finish_writer" in str(w.message)]

        dataset = streaming_dataset(local=tmpdir, remote=None, batch_size=1)
        assert len(dataset) == (2 if batched else 1)

    def test_to_module_state_dict(self):
        net0 = nn.Transformer(
            d_model=16,
            nhead=2,
            num_encoder_layers=3,
            dim_feedforward=12,
            batch_first=True,
        )
        net1 = nn.Transformer(
            d_model=16,
            nhead=2,
            num_encoder_layers=3,
            dim_feedforward=12,
            batch_first=True,
        )

        def hook(
            module,
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        ):
            for key, val in list(state_dict.items()):
                state_dict[key] = val * 0

        for module in net0.modules():
            module._register_load_state_dict_pre_hook(hook, with_module=True)
        for module in net1.modules():
            module._register_load_state_dict_pre_hook(hook, with_module=True)

        params_reg = TensorDict.from_module(net0)
        params_reg.to_module(net0, use_state_dict=True)
        params_reg = TensorDict.from_module(net0)

        sd = net1.state_dict()
        net1.load_state_dict(sd)
        sd = net1.state_dict()

        assert (params_reg == 0).all()
        assert set(params_reg.flatten_keys(".").keys()) == set(sd.keys())
        assert_allclose_td(params_reg.flatten_keys("."), TensorDict(sd, []))

    @pytest.mark.parametrize("use_state_dict", [True, False])
    @pytest.mark.parametrize("kind", ["dict", "tensor", "inplace", "object"])
    def test_to_module_extra_state(self, kind, use_state_dict):
        # to_module loads the extra state that from_module(use_state_dict=True)
        # saves, also for nested modules, and the context manager restores it,
        # also when set_extra_state copies into the tensors get_extra_state
        # returned ("inplace").
        class Counter(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(2, 2)
                self.state = torch.zeros(())

            @property
            def count(self):
                return int(self.state)

            @count.setter
            def count(self, value):
                self.state.fill_(value)

            def get_extra_state(self):
                if kind == "dict":
                    return {"count": torch.tensor(self.count), "n": self.count}
                if kind == "tensor":
                    return torch.tensor(self.count)
                if kind == "inplace":
                    return self.state
                return self.count

            def set_extra_state(self, state):
                if kind == "dict":
                    assert isinstance(state["n"], int)
                    self.count = int(state["count"])
                    assert state["n"] == self.count
                elif kind == "tensor":
                    assert isinstance(state, torch.Tensor)
                    self.count = int(state)
                elif kind == "inplace":
                    self.state.copy_(state)
                else:
                    assert isinstance(state, int)
                    self.count = state

        def make():
            return nn.Sequential(nn.Linear(2, 2), nn.Sequential(Counter()))

        src = make()
        src[1][0].count = 7
        params = TensorDict.from_module(src, use_state_dict=True)
        assert (params.clone() == params).all()

        dst = make()
        params.to_module(dst, use_state_dict=use_state_dict)
        assert dst[1][0].count == 7
        assert (dst[0].weight == src[0].weight).all()

        dst = make()
        with params.to_module(dst, use_state_dict=use_state_dict):
            assert dst[1][0].count == 7
            dst[1][0].count = 8
        assert dst[1][0].count == 0

    @pytest.mark.parametrize("mask_key", [None, "mask"])
    def test_to_padded_tensor(self, mask_key):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            td = TensorDict(
                {
                    "nested": torch.nested.nested_tensor(
                        [torch.ones(3, 4, 5), torch.ones(3, 6, 5)]
                    )
                },
                batch_size=[2, 3, -1],
            )
        assert td.shape == torch.Size([2, 3, -1])
        td_padded = td.to_padded_tensor(padding=0, mask_key=mask_key)
        assert td_padded.shape == torch.Size([2, 3, 6])
        if mask_key:
            assert (td_padded[td_padded["mask"]] != 0).all()

    @set_list_to_stack(True)
    def test_to_struct_array_string(self):
        class TC(TensorClass["nocast"]):
            foo: str | list[str]
            bar: torch.Tensor | list[torch.Tensor]

        tc = TC(
            foo=[[f"foo{i}-{j}" for i in range(5)] for j in range(4)],
            bar=torch.zeros(4, 5, 6),
        )
        td = TensorDict(
            a=torch.arange(120).view(4, 5, 6),
            b=[[f"a{i}", f"b{i}", f"c{i}", f"d{i}", f"e{i}"] for i in range(4)],
            c=tc,
            batch_size=(4, 5),
        )
        sa = td.to_struct_array()
        assert (TensorDict.from_struct_array(sa) == td).all()

    @pytest.mark.parametrize("convert_nodes", [False, True])
    @pytest.mark.parametrize("convert_tensors", [False, True])
    def test_tolist(self, convert_nodes, convert_tensors):
        td = TensorDict(
            a=torch.arange(120).view(4, 5, 6),
            b=TensorDict(c=torch.arange(40).reshape(4, 5, 2), batch_size=(4, 5, 2)),
            batch_size=(4, 5),
        )
        with (
            pytest.raises(TypeError, match="convert_tensors")
            if convert_tensors and not convert_nodes
            else contextlib.nullcontext()
        ):
            tdlist = td.tolist(
                convert_nodes=convert_nodes, convert_tensors=convert_tensors
            )
            assert isinstance(tdlist, list)
            assert len(tdlist) == 4
            for i in range(4):
                assert len(tdlist[i]) == 5
            if not convert_tensors:
                assert (tdlist[0][0]["a"] == torch.arange(6)).all()
                assert (tdlist[0][0]["b"]["c"] == torch.arange(2)).all()
            else:
                assert tdlist[0][0]["a"] == torch.arange(6).tolist()
                assert tdlist[0][0]["b"]["c"] == torch.arange(2).tolist()
            if convert_nodes:
                assert isinstance(tdlist[0][0]["b"], dict)
            else:
                assert isinstance(tdlist[0][0]["b"], TensorDict)

    def test_tolist_first(self):
        """Tests the behavior of tolist_first parameter in tolist() method."""
        td = TensorDict(
            a=torch.arange(24).view(2, 3, 4),
            b=TensorDict(c=torch.arange(12).reshape(2, 3, 2), batch_size=(2, 3, 2)),
            batch_size=(2, 3),
        )

        # Test with tolist_first=True
        result_true = td.tolist(tolist_first=True)
        # First element should be a list of 3 dictionaries
        assert len(result_true[0]) == 3
        # Each dictionary should have 'a' as tensor and 'b' as a list of dictionaries
        assert isinstance(result_true[0][0]["a"], torch.Tensor)
        assert result_true[0][0]["a"].equal(torch.tensor([0, 1, 2, 3]))
        assert isinstance(result_true[0][0]["b"], list)
        assert len(result_true[0][0]["b"]) == 2
        assert result_true[0][0]["b"][0]["c"].equal(torch.tensor(0))

        # Test with tolist_first=False
        result_false = td.tolist(tolist_first=False)
        # First element should be a list of 3 dictionaries
        assert len(result_false[0]) == 3
        # Each dictionary should have 'a' as tensor and 'b' as a dictionary with 'c' as tensor
        assert isinstance(result_false[0][0]["a"], torch.Tensor)
        assert result_false[0][0]["a"].equal(torch.tensor([0, 1, 2, 3]))
        assert isinstance(result_false[0][0]["b"], dict)
        assert result_false[0][0]["b"]["c"].equal(torch.tensor([0, 1]))

    def test_unbind_batchsize(self):
        td = TensorDict({"a": TensorDict({"b": torch.zeros(2, 3)}, [2, 3])}, [2])
        td["a"].batch_size
        tds = td.unbind(0)
        assert tds[0].batch_size == torch.Size([])
        assert tds[0]["a"].batch_size == torch.Size([3])

    @pytest.mark.parametrize("device", get_available_devices())
    def test_unbind_td(self, device):
        torch.manual_seed(1)
        d = {
            "key1": torch.randn(4, 5, 6, device=device),
            "key2": torch.randn(4, 5, 10, device=device),
        }
        td = TensorDict(batch_size=(4, 5), source=d)
        td_unbind = torch.unbind(td, dim=1)
        assert td_unbind[0].batch_size == td[:, 0].batch_size, (
            f"got {td_unbind[0].batch_size} and {td[:, 0].batch_size}"
        )

    def test_unbind_writes_dense_leaves_directly(self):
        # #3459: unbind of a TensorDict writes the pieces of its plain tensors
        # straight into the results, without a _set_str call per piece (the
        # sub-tensordicts still go through _set_str)
        td = TensorDict(
            {"a": torch.randn(4, 3), "n": {"b": torch.randn(4)}}, batch_size=[4]
        )
        with mock.patch.object(
            TensorDict, "_set_str", autospec=True, side_effect=TensorDict._set_str
        ) as set_str:
            rows = td.unbind(0)
        written = [type(call.args[2]) for call in set_str.call_args_list]
        assert written == [TensorDict] * 4
        assert len(rows) == 4
        for i, row in enumerate(rows):
            assert row["a"].data_ptr() == td["a"][i].data_ptr()
            assert row["n", "b"].data_ptr() == td["n", "b"][i].data_ptr()
        # under torch.compile, unbind takes the generic path
        assert rows[0]._unbind_writes_dicts(td)
        with mock.patch.object(tensordict._td, "is_compiling", lambda: True):
            assert not rows[0]._unbind_writes_dicts(td)

    @staticmethod
    def _unbind_inputs():
        # #3459: inputs of the unbind equivalence test, as name -> factory
        def nested():
            return TensorDict(
                {
                    "a": torch.randn(4, 3, 2),
                    "b": torch.randint(5, (4, 3)),
                    "n": {"c": torch.randn(4, 3, 2), "d": {"e": torch.randn(4, 3)}},
                    "z": torch.randn(4, 3, 1),
                },
                batch_size=[4, 3],
            )

        def grad():
            return nested().apply(
                lambda x: (
                    x * torch.ones((), requires_grad=True)
                    if x.is_floating_point()
                    else x
                )
            )

        return {
            "nested": nested,
            "flat": lambda: TensorDict(
                {"a": torch.randn(4), "b": torch.randn(4, 2)}, batch_size=[4]
            ),
            "zero_d": lambda: TensorDict({"a": torch.randn(2)}, batch_size=[]),
            "empty": lambda: TensorDict(batch_size=[4, 3]),
            "zero_rows": lambda: TensorDict(
                {"a": torch.randn(0, 3), "n": {"b": torch.randn(0, 3)}},
                batch_size=[0, 3],
            ),
            "names": lambda: TensorDict(
                {"a": torch.randn(4, 3), "n": {"c": torch.randn(4, 3)}},
                batch_size=[4, 3],
                names=["x", "y"],
            ),
            "one_name": lambda: TensorDict(
                {"a": torch.randn(4, 3)}, batch_size=[4, 3], names=["x", None]
            ),
            "device": lambda: TensorDict(
                {"a": torch.randn(4, 3), "n": {"c": torch.randn(4, 3)}},
                batch_size=[4, 3],
                device="cpu",
            ),
            "non_tensor": lambda: TensorDict(
                {
                    "a": torch.randn(4, 3),
                    "s": NonTensorData("x", batch_size=[4, 3]),
                    "t": NonTensorStack(*[NonTensorStack(*"abc") for _ in range(4)]),
                },
                batch_size=[4, 3],
            ),
            "unbatched": lambda: TensorDict(
                {
                    "a": torch.randn(4, 3),
                    "u": tensordict.UnbatchedTensor(torch.randn(5)),
                },
                batch_size=[4, 3],
            ),
            "parameter": lambda: TensorDict(
                {"a": nn.Parameter(torch.randn(4, 3)), "b": torch.randn(4, 3)},
                batch_size=[4, 3],
            ),
            "lazy_entry": lambda: TensorDict(
                {
                    "a": torch.randn(4, 3),
                    "l": lazy_stack(
                        [TensorDict({"x": torch.randn(3, 2)}, [3]) for _ in range(4)]
                    ),
                },
                batch_size=[4, 3],
            ),
            "tensorclass_entry": lambda: TensorDict(
                {
                    "a": torch.randn(4, 3),
                    "t": _AppendMemmapRows(
                        x=torch.randn(4, 3, 2), label="l", batch_size=[4, 3]
                    ),
                },
                batch_size=[4, 3],
            ),
            "jagged": lambda: TensorDict(
                {
                    "j": torch.nested.nested_tensor(
                        [torch.randn(2), torch.randn(3)], layout=torch.jagged
                    ),
                    "a": torch.randn(2),
                },
                batch_size=[2],
            ),
            "non_contiguous": lambda: TensorDict(
                {"a": torch.randn(3, 4).t(), "b": torch.randn(8, 3)[::2]},
                batch_size=[4, 3],
            ),
            "grad": grad,
            "locked": lambda: nested().lock_(),
            "shared": lambda: nested().share_memory_(),
            "td_params": lambda: TensorDictParams(nested()),
            "sub_td": lambda: nested()._get_sub_tensordict((slice(None), slice(None))),
            "lazy_stack": lambda: lazy_stack([nested(), nested()], 1),
            "tensorclass": lambda: _AppendMemmapRows(
                x=torch.randn(4, 3), label="l", batch_size=[4, 3]
            ),
        }

    @classmethod
    def _describe_unbind(cls, x):
        # #3459: what unbind returns, for the equivalence test
        if isinstance(x, (list, tuple)):
            return (type(x), [cls._describe_unbind(v) for v in x])
        if is_non_tensor(x):
            return (type(x), x.batch_size, x.tolist())
        if is_tensor_collection(x):
            if isinstance(x, LazyStackedTensorDict):
                inner = (x.stack_dim, [cls._describe_unbind(t) for t in x.tensordicts])
            elif is_tensorclass(x):
                inner = cls._describe_unbind(x._tensordict)
            else:
                inner = [(k, cls._describe_unbind(v)) for k, v in x.items()]
            return (
                type(x),
                x.batch_size,
                x.names if x._has_names() else None,
                x.device,
                x.is_locked,
                x._is_shared,
                x._is_memmap,
                inner,
            )
        if isinstance(x, torch.Tensor):
            if x.is_nested:
                return (type(x), x.dtype, [t.tolist() for t in x.unbind()])
            return (
                type(x),
                x.dtype,
                x.device,
                x.shape,
                x.stride(),
                x.storage_offset(),
                x.untyped_storage().data_ptr(),
                x.requires_grad,
                type(x.grad_fn),
                x.detach().tolist(),
            )
        return (type(x), x)

    @pytest.mark.parametrize("dim", [0, 1, -1, -2, 2, -3])
    def test_unbind_dense_path_matches_generic(self, dim):
        # #3459: unbind of a TensorDict writes its plain tensors straight into
        # the results. Compare with the generic path, which _unbind takes when
        # TensorDict._unbind_writes_dicts returns False (as it does under
        # torch.compile), on inputs that take either path.
        def generic_path():
            return mock.patch.object(
                TensorDict, "_unbind_writes_dicts", lambda self, source: False
            )

        # the switch works: the generic path writes each piece with _set_str
        with (
            generic_path(),
            mock.patch.object(
                TensorDict, "_set_str", autospec=True, side_effect=TensorDict._set_str
            ) as set_str,
        ):
            TensorDict({"a": torch.zeros(2)}, batch_size=[2]).unbind(0)
        assert set_str.call_count == 2

        def run(td, generic):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                with generic_path() if generic else contextlib.nullcontext():
                    try:
                        out = self._describe_unbind(td.unbind(dim))
                    except Exception as err:
                        out = (type(err), str(err))
            return out, [(x.category, str(x.message)) for x in w]

        for name, make in self._unbind_inputs().items():
            torch.manual_seed(0)
            td = make()
            assert run(td, generic=False) == run(td, generic=True), name
            # the torch function and iteration take the same path
            if dim == 0 and td.batch_dims:
                assert self._describe_unbind(
                    torch.unbind(td, 0)
                ) == self._describe_unbind(td.unbind(0)), name
                assert self._describe_unbind(list(td)) == self._describe_unbind(
                    list(td.unbind(0))
                ), name

    def test_unbind_dense_path_grad(self):
        # #3459: gradients flow through the pieces that unbind writes directly
        x = torch.randn(4, 3, requires_grad=True)
        td = TensorDict({"a": x * 2, "n": {"b": x + 1}}, batch_size=[4])
        rows = td.unbind(0)
        assert type(rows[0]["a"].grad_fn).__name__ == "UnbindBackward0"
        sum(row["a"].sum() + row["n", "b"].sum() for row in rows).backward()
        torch.testing.assert_close(x.grad, torch.full((4, 3), 3.0))

    @pytest.mark.parametrize("stack", [True, False])
    @pytest.mark.parametrize("todict", [True, False])
    def test_update_(self, stack, todict):
        def make(val, todict=False, stack=False):
            if todict:
                return make(val, stack=stack).to_dict()
            if stack:
                return LazyStackedTensorDict.lazy_stack([make(val), make(val)])
            return TensorDict({"a": {"b": val, "c": {}}, "d": {"e": val, "f": val}}, [])

        td1 = make(1, stack=stack)
        td2 = make(2, stack=stack, todict=todict)

        # plain update_
        td1.update_(td2)
        assert (td1 == 2).all()

        td1 = make(1, stack=stack)
        for key in (("a",), "a"):
            td1.update_(td2, keys_to_update=[key])
            assert (td1.select("a") == 2).all()
            assert (td1.exclude("a") == 1).all()

        td1 = make(1, stack=stack)
        for key in (("a", "b"), (("a",), ((("b"),),))):
            td1.update_(td2, keys_to_update=[key])
            assert (td1.select(("a", "b")) == 2).all()
            assert (td1.exclude(("a", "b")) == 1).all()

        # Any extra key in dest will raise an exception
        with pytest.raises(KeyError):
            td_dest = TensorDict(a=0)
            td_source = TensorDict(b=1)
            td_dest.update_(td_source)
        with pytest.raises(KeyError):
            td_dest = TensorDict(a=0)
            td_source = {"b": torch.ones(())}
            td_dest.update_(td_source)
        with pytest.raises(KeyError):
            td_dest = TensorDict(a=0)
            td_source = TensorDict(b=1)
            td_dest.update_(td_source, keys_to_update="b")
        with pytest.raises(KeyError):
            td_dest = TensorDict(a=0)
            td_source = {"b": torch.ones(())}
            td_dest.update_(td_source, keys_to_update="b")

        td_dest = TensorDict(a=0, b=1, c=2)
        a, b = td_dest["a"], td_dest["b"]
        td_source = TensorDict(b=3, a=4)
        td_dest.update_(td_source)
        assert td_dest["a"] is a and td_dest["b"] is b
        assert a == 4 and b == 3 and td_dest["c"] == 2

    def test_update_kwargs(self):
        # update: kwargs create new keys
        td = TensorDict({"a": torch.zeros(3)}, batch_size=[3])
        td.update(b=torch.ones(3))
        assert "b" in td.keys()
        assert (td["b"] == 1).all()

        # update: kwargs overwrite existing keys
        td.update(a=torch.ones(3))
        assert (td["a"] == 1).all()

        # update: positional + kwargs, kwargs win on conflict
        td = TensorDict({"a": torch.zeros(3)}, batch_size=[3])
        td.update({"a": torch.ones(3) * 2, "b": torch.ones(3) * 3}, a=torch.ones(3) * 7)
        assert (td["a"] == 7).all()
        assert (td["b"] == 3).all()

        # update: positional TensorDict + kwargs both applied, kwargs win on conflict
        td = TensorDict({"a": torch.zeros(3), "b": torch.zeros(3)}, batch_size=[3])
        other = TensorDict(
            {"a": torch.ones(3) * 2, "b": torch.ones(3) * 5}, batch_size=[3]
        )
        td.update(other, b=torch.ones(3) * 9)
        assert (td["a"] == 2).all()
        assert (td["b"] == 9).all()

        # update: nested dict value via kwarg still recurses
        td = TensorDict({}, batch_size=[3])
        td.update(outer={"inner": torch.ones(3)})
        assert (td["outer", "inner"] == 1).all()

        # update: empty call is a no-op and returns self
        td = TensorDict({"a": torch.zeros(3)}, batch_size=[3])
        assert td.update() is td
        assert set(td.keys()) == {"a"}

        # update_: kwargs on existing key updates in place
        td = TensorDict({"a": torch.zeros(3)}, batch_size=[3])
        a_ref = td["a"]
        td.update_(a=torch.ones(3))
        assert td["a"] is a_ref
        assert (td["a"] == 1).all()

        # update_: kwargs on missing key raises KeyError
        td = TensorDict({"a": torch.zeros(3)}, batch_size=[3])
        with pytest.raises(KeyError, match="was not found"):
            td.update_(b=torch.ones(3))

        # update_: empty call is a no-op
        td = TensorDict({"a": torch.zeros(3)}, batch_size=[3])
        assert td.update_() is td

        # update_: positional + kwargs, kwargs applied (must exist)
        td = TensorDict({"a": torch.zeros(3), "b": torch.zeros(3)}, batch_size=[3])
        td.update_({"a": torch.ones(3)}, b=torch.ones(3) * 2)
        assert (td["a"] == 1).all()
        assert (td["b"] == 2).all()

    def test_update_kwargs_lazy_stack(self):
        td = LazyStackedTensorDict.lazy_stack(
            [TensorDict({"a": torch.zeros(())}, batch_size=[]) for _ in range(3)]
        )
        td.update(b=torch.ones(3))
        assert "b" in td.keys()
        assert (td["b"] == 1).all()

        td.update_(a=torch.ones(3))
        assert (td["a"] == 1).all()

        with pytest.raises(KeyError, match="was not found"):
            td.update_(c=torch.ones(3))

    @set_capture_non_tensor_stack(False)
    @pytest.mark.parametrize("flip", [False, True])
    def test_update_batch_size(self, flip):
        @tensorclass
        class TC:
            a: str
            b: torch.Tensor

        tdc_source = torch.stack(
            [
                TC(a="a string", b=torch.zeros(())),
                TC(a="another string", b=torch.zeros(())),
                TC(a="yet another string", b=torch.zeros(())),
            ]
        )
        tdc_dest = torch.stack(
            [
                TC(a="a fourth string", b=torch.ones(())),
                TC(a="and our fifth string", b=torch.ones(())),
            ]
        )
        td_source = TensorDict(
            td=TensorDict(
                foo=torch.ones((2,)),
                nested=TensorDict(bar=torch.ones((2, 4)), batch_size=(2, 4)),
                batch_size=(2,),
            ),
            tc=tdc_source,
            td_lazy_stack=lazy_stack(
                [
                    TensorDict(ragged=torch.ones((3,)), batch_size=(3,)),
                    TensorDict(ragged=torch.ones((4,)), batch_size=(4,)),
                ],
                -1,
            ),
        )
        td_dest = TensorDict(
            td=TensorDict(
                foo=torch.ones((3,)),
                nested=TensorDict(bar=torch.ones((3, 5)), batch_size=(3, 5)),
                batch_size=(3,),
            ),
            tc=tdc_dest,
            td_lazy_stack=lazy_stack(
                [
                    TensorDict(ragged=torch.ones((3,)), batch_size=(3,)),
                    TensorDict(ragged=torch.ones((4,)), batch_size=(4,)),
                    TensorDict(ragged=torch.ones((5,)), batch_size=(5,)),
                ],
                -1,
            ),
        )

        def make_weakrefs(td):
            return {
                "td": weakref.ref(td["td"]),
                ("td", "nested"): weakref.ref(td["td", "nested"]),
                "tc": weakref.ref(td["tc"]),
                "td_lazy_stack": weakref.ref(td["td_lazy_stack"]),
            }

        if not flip:
            ref = td_source.clone()
            wr_dict = make_weakrefs(td_dest)
            td_dest.update(td_source, update_batch_size=True)
            for k, r in wr_dict.items():
                assert r() is td_dest[k]
            # Check that source is unaltered
            assert (ref == td_source).all()
        else:
            ref = td_dest.clone()
            wr_dict = make_weakrefs(td_source)
            td_source.update(td_dest, update_batch_size=True)
            for k, r in wr_dict.items():
                assert r() is td_source[k]
            # Check that source is unaltered
            assert (ref == td_dest).all()
        assert td_dest.batch_size == td_source.batch_size
        assert td_dest["td"].batch_size == td_source["td"].batch_size
        assert td_dest["td", "foo"].shape == td_source["td", "foo"].shape
        assert (
            td_dest["td", "nested"].batch_size == td_source["td", "nested"].batch_size
        )
        assert (
            td_dest["td", "nested", "bar"].shape
            == td_source["td", "nested", "bar"].shape
        )
        assert td_dest["tc"].batch_size == td_source["tc"].batch_size
        assert td_dest["tc"].a == td_source["tc"].a
        assert (td_dest["tc"].b == td_source["tc"].b).all()

    def test_update_batch_size_keepdim(self):
        t = torch.arange(24).view(2, 3, 4)
        td0 = TensorDict(
            a=t,
            b=TensorDict(c=t, batch_size=(2, 3)),
            d=t,
            e=TensorDict(f=t, batch_size=(2, 3)),
            g=t,
            batch_size=(2,),
        )

        t1 = torch.arange(16).view(2, 2, 4)

        td1 = TensorDict(
            a=t,
            b=TensorDict(c=t1, batch_size=(2, 2)),
            d=t,
            e=TensorDict(f=t, batch_size=(2, 3)),
            g=t,
            batch_size=(2,),
        )

        td0.update(td1, update_batch_size=True, is_leaf=lambda cls: True)

        assert td0.batch_size == (2,)
        assert td0["b"].batch_size == (2, 2)
        assert td0["e"].batch_size == (2, 3)

    def test_update_batch_size_errors(self):
        td0 = TensorDict(batch_size=(3,))
        td1 = TensorDict(batch_size=(4,))
        with pytest.raises(
            RuntimeError,
            match=re.escape(
                "update() got a source with batch size torch.Size([4]) for a "
                "destination with batch size torch.Size([3]). "
                "Pass update_batch_size=True"
            ),
        ):
            td0.update(td1)
        td0.update(td1, update_batch_size=True)
        assert td0.batch_size == td1.batch_size
        td0 = TensorDict(batch_size=(3,))
        with pytest.raises(RuntimeError, match="inplace"):
            td0.update(td1, update_batch_size=True, inplace=True)

        td0 = TensorDict(batch_size=(3,), lock=True)
        with pytest.raises(RuntimeError, match="lock"):
            td0.update(td1, update_batch_size=True)
        td0_stack = lazy_stack([td0, td0]).lock_()
        td1_stack = lazy_stack([td1, td1]).lock_()
        with pytest.raises(RuntimeError, match="lock"):
            td0_stack.update(td1_stack, update_batch_size=True)

        td0 = TensorDict(a=torch.zeros((3,)), batch_size=(3,))
        td1 = TensorDict(a=torch.zeros((4,)), batch_size=(4,))
        with pytest.raises(RuntimeError, match="keys_to_update"):
            td0.update(td1, update_batch_size=True, keys_to_update=[("a",)])

    def test_update_batch_size_prefix_deprecated(self):
        # #2957: a destination batch size that is a prefix of the source's is
        # kept with a FutureWarning, until 0.17. More batch dims than the
        # source stays silent: TorchRL's Minari loader relies on it.
        def source():
            return TensorDict(x=torch.zeros(2, 3), batch_size=[2])

        match = (
            r"^update\(update_batch_size=True\) got a source with batch size "
            r".*, a prefix of it, .*Starting with TensorDict "
            r"0\.17, the default will change"
        )
        td = TensorDict(x=torch.ones(2, 3), y=torch.ones(5))
        with pytest.warns(FutureWarning, match=match) as record:
            td.update(source(), update_batch_size=True)
        assert record[0].filename == __file__
        assert td.batch_size == ()
        assert (td["x"] == 0).all()
        assert set(td.keys()) == {"x", "y"}
        nested = TensorDict(n=TensorDict(x=torch.ones(2, 3)))
        with pytest.warns(FutureWarning, match=match):
            nested.update(TensorDict(n=source()), update_batch_size=True)
        assert nested["n"].batch_size == ()
        out = TensorDict(x=torch.ones(2, 3))
        with pytest.warns(FutureWarning, match=match):
            source().where(
                torch.tensor([True, False]), 0.0, out=out, update_batch_size=True
            )
        assert out.batch_size == ()
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            td = TensorDict(x=torch.ones(2, 3))
            td.update(source())
            assert td.batch_size == ()
            td = TensorDict(x=torch.ones(2, 3), batch_size=[2, 3])
            td.update(source(), update_batch_size=True)
            assert td.batch_size == (2, 3)
            td = TensorDict(x=torch.ones(2, 3), batch_size=[2])
            td.update(source(), update_batch_size=True)
            assert td.batch_size == (2,)
            td = TensorDict(x=torch.ones(4, 3), batch_size=[4])
            td.update(source(), update_batch_size=True)
            assert td.batch_size == (2,)
            td = TensorDict(a=torch.zeros(5), batch_size=[5])
            td.update(TensorDict(b=torch.ones(5, 2)), update_batch_size=True)
            assert td.batch_size == (5,)
            assert set(td.keys()) == {"a", "b"}
            td = TensorDict(x=torch.ones(2, 3))
            td.update({"x": torch.zeros(2, 3)}, update_batch_size=True)
            assert td.batch_size == ()
            out = TensorDict(x=torch.ones(2, 3))
            source().where(
                torch.tensor([True, False]), source(), out=out, update_batch_size=True
            )
            assert out.batch_size == ()
        assert not [w for w in record if issubclass(w.category, FutureWarning)]

    @set_list_to_stack(True)
    def test_update_nested_dict(self):
        t = TensorDict({"a": {"d": [[[0]] * 3] * 2}}, [2, 3])
        assert ("a", "d") in t.keys(include_nested=True)
        t.update({"a": {"b": [[[1]] * 3] * 2}})
        assert ("a", "d") in t.keys(include_nested=True)
        assert ("a", "b") in t.keys(include_nested=True)
        assert t["a", "b"].shape == torch.Size([2, 3, 1])
        t.update({"a": {"d": [[[1]] * 3] * 2}})

    @pytest.mark.parametrize("lazy", [False, True])
    def test_update_ignore_lock_deprecated(self, lazy):
        # #2260: ignore_lock=True warns once per call, not once per nested
        # tensordict, and otherwise behaves as before.
        td = TensorDict({"a": torch.zeros(3), "n": {"b": {"c": torch.zeros(3)}}}, [3])
        if lazy:
            td = LazyStackedTensorDict(*td.unbind(0))
        source = TensorDict({"a": torch.ones(3), "n": {"b": {"c": torch.ones(3)}}}, [3])
        with pytest.warns(
            DeprecationWarning,
            match=r"^update\(ignore_lock=True\) is deprecated and will be removed in "
            r"TensorDict 0\.17\. Use 'with td\.unlock_\(\): td\.update\(\.\.\.\)' instead\.$",
        ) as record:
            assert td.update(source, ignore_lock=True) is td
        assert len(record) == 1
        assert record[0].filename == __file__
        assert (td == source).all()

        # On a locked tensordict, the call still raises for a new entry
        td.lock_()
        with (
            pytest.warns(DeprecationWarning, match=r"ignore_lock=True") as record,
            pytest.raises(RuntimeError, match="Cannot modify locked TensorDict"),
        ):
            td.update({"d": torch.ones(3)}, ignore_lock=True)
        assert len(record) == 1
        with pytest.warns(DeprecationWarning, match=r"ignore_lock=True") as record:
            td.update(source.zero_(), inplace=True, ignore_lock=True)
        assert len(record) == 1
        assert (td == 0).all()

    @pytest.mark.parametrize("lazy", [False, True])
    @pytest.mark.parametrize("ignore_lock", [None, False])
    def test_update_ignore_lock_not_deprecated(self, lazy, ignore_lock):
        td = TensorDict({"a": torch.zeros(3), "n": {"b": {"c": torch.zeros(3)}}}, [3])
        if lazy:
            td = LazyStackedTensorDict(*td.unbind(0))
        source = TensorDict({"a": torch.ones(3), "n": {"b": {"c": torch.ones(3)}}}, [3])
        kwargs = {} if ignore_lock is None else {"ignore_lock": ignore_lock}
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            td.update(source, **kwargs)
            td.lock_()
            td.update(source.zero_(), inplace=True, **kwargs)
        assert (td == 0).all()

    @pytest.mark.parametrize("method", ["set", "update", "update_td", "update_kwargs"])
    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("device", [None, "cpu", "meta"])
    def test_eager_tensor_mutation(self, method, nested, device):
        value = torch.ones(2, 3, device=device, requires_grad=True)
        source = {"x": value, "y": value + 1}
        child = TensorDict({"keep": torch.zeros(2)}, [2], device=device)
        td = TensorDict({"child": child}, [2], device=device) if nested else child
        td.rename_("batch")
        keep = child["keep"]
        payload = {"child": source} if nested else source
        if method == "set":
            for key, tensor in source.items():
                td.set(("child", key) if nested else key, tensor)
        elif method == "update_kwargs":
            td.update(**payload)
        elif method == "update_td":
            td.update(TensorDict(payload, [2], device=device))
        else:
            td.update(payload)
        assert child["x"] is value and child["y"] is source["y"]
        assert child["keep"] is keep and child.names == ["batch"]
        if nested:
            assert td["child"] is child
        source["x"] = torch.zeros_like(value)
        assert child["x"] is value
        if device != "meta":
            child["x"].sum().backward()
            torch.testing.assert_close(value.grad, torch.ones_like(value))

    def test_eager_update_fallbacks(self):
        value = torch.ones(2, 3)
        td = TensorDict({"x": torch.zeros_like(value)}, [2], device="cpu")
        with pytest.raises(RuntimeError, match="batch dimension mismatch"):
            td.update({"x": value, "bad": torch.ones(3)})
        assert td["x"] is value and "bad" not in td.keys()
        # TensorDict inputs must still reject incompatible batch metadata.
        with pytest.raises(RuntimeError, match="update_batch_size"):
            td.update(TensorDict({"x": torch.ones(3)}, [3]))
        td.lock_()
        with pytest.raises(RuntimeError, match="locked"):
            td.update({"x": value})
        td.unlock_()
        param = nn.Parameter(value.clone())
        td.update({"x": param, ("nested", "y"): value})
        assert td["x"] is param and td["nested", "y"] is value
        dest = TensorDict({}, [2], device="meta")
        dest.update({"x": value})
        assert dest["x"].device.type == "meta"

    @staticmethod
    def _count_batchfree_validations(monkeypatch):
        calls = []
        for name in (
            "_validate_value_batchfree",
            "_validate_value_batchfree_devicefree",
        ):
            orig = getattr(TensorDictBase, name)

            def counted(self, value, *args, _orig=orig, **kwargs):
                calls.append(value)
                return _orig(self, value, *args, **kwargs)

            monkeypatch.setattr(TensorDictBase, name, counted)
        return calls

    @pytest.mark.parametrize("method", ["set", "setitem", "inplace"])
    @pytest.mark.parametrize(
        "parent_device,value_device,validates",
        [
            (None, None, False),
            (None, "cpu", False),
            ("cpu", "cpu", False),
            ("cpu", None, True),
            ("meta", "meta", False),
            ("meta", "cpu", True),
        ],
    )
    def test_eager_batchfree_td_set(
        self, method, parent_device, value_device, validates, monkeypatch
    ):
        # A plain TensorDict stored in a TensorDict without batch dims skips
        # the validator unless it has to move to the parent's device.
        calls = self._count_batchfree_validations(monkeypatch)
        parent = TensorDict(device=parent_device)
        if method == "inplace":
            parent["sub"] = TensorDict(
                {"x": torch.zeros(3, 2, device=parent_device)}, [3, 2]
            )
            calls.clear()
        value = TensorDict(
            {"x": torch.ones(3, 2, device=value_device)},
            [3, 2],
            device=value_device,
            names=["a", None],
        ).lock_()
        if method == "setitem":
            parent["sub"] = value
        else:
            parent.set("sub", value, inplace=method == "inplace")
        assert len(calls) == int(validates)
        stored = parent["sub"]
        if method == "inplace":
            assert parent_device == "meta" or (stored["x"] == 1).all()
            return
        assert (stored is value) is not validates
        assert type(stored) is TensorDict
        assert stored.batch_size == (3, 2) and stored.names == ["a", None]
        device = parent_device or value_device
        assert stored.device == (device and torch.device(device))
        assert stored["x"].device.type == (parent_device or value_device or "cpu")
        assert stored.is_locked
        assert parent.names == [] and not parent.is_locked
        parent.lock_()
        with pytest.raises(RuntimeError, match="locked"):
            parent.set("other", value)
        assert "other" not in parent.keys()

    def test_eager_batchfree_td_set_fallbacks(self, monkeypatch):
        calls = self._count_batchfree_validations(monkeypatch)

        class SubTD(TensorDict):
            pass

        @tensorclass
        class TC:
            data: TensorDict

        # Subclasses on either side and non-tensor data keep the validator.
        TensorDict().set("a", SubTD())
        SubTD().set("a", TensorDict())
        TensorDict().set("a", NonTensorData("x"))
        assert len(calls) == 3
        calls.clear()
        # A TensorDict field of a tensorclass without batch dims skips it.
        sub = TensorDict({"x": torch.ones(3)}, [3])
        tc = TC(data=sub, batch_size=[])
        tc.data = sub
        assert not calls
        assert tc.data is sub

    class _SlowPathTensorDict(TensorDict):
        """A TensorDict subclass: update() never takes the fast path of TensorDict."""

    @staticmethod
    def _update_outcome(cls, make, call):
        """What ``call`` does to the tensordict that ``make(cls)`` builds."""
        made = []

        def tensor(*shape, value=1.0):
            made.append(torch.full(shape, value))
            return made[-1]

        td = make(cls)
        subs = {
            key: sub
            for key, sub in td.items(True)
            if is_tensor_collection(sub) and not is_non_tensor(sub)
        }
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                result = call(td, tensor)
            except Exception as err:
                outcome = (type(err), str(err).replace(cls.__name__, "TensorDict"))
            else:
                outcome = result is td
        state = {
            key: (
                type(leaf).__name__,
                leaf.shape,
                (
                    None
                    if isinstance(leaf, torch.Tensor) and leaf.is_meta
                    else leaf.tolist()
                ),
                any(leaf is tensor for tensor in made),
            )
            for key, leaf in td.items(True, True, is_leaf=is_leaf_nontensor)
        }
        warned = [
            (w.category, str(w.message), os.path.basename(w.filename)) for w in caught
        ]
        return (
            outcome,
            state,
            # the order of the keys, and which sub-tensordicts were merged
            # rather than replaced
            list(state),
            {key: td.get(key, None) is sub for key, sub in subs.items()},
            td.is_consolidated(),
            td.batch_size,
            td.names if td._has_names() else None,
            td.is_locked,
            warned,
        )

    _UPDATE_FIXTURES = {
        "flat": lambda cls: cls(a=torch.zeros(3, 4), b=torch.zeros(3), batch_size=[3]),
        "nested": lambda cls: cls(
            a=torch.zeros(3, 4),
            n=TensorDict(x=torch.zeros(3, 2), batch_size=[3]),
            batch_size=[3],
        ),
        "0-d": lambda cls: cls(a=torch.zeros(4), b=torch.zeros(()), batch_size=[]),
        "zero-size": lambda cls: cls(a=torch.zeros(0, 3, 2), batch_size=[0, 3]),
        "named": lambda cls: cls(a=torch.zeros(3, 4), batch_size=[3], names=["t"]),
        "locked": lambda cls: cls(a=torch.zeros(3, 4), batch_size=[3]).lock_(),
        "deep": lambda cls: cls(
            a=torch.zeros(3, 4),
            n=TensorDict(
                x=torch.zeros(3, 2),
                m=TensorDict(y=torch.zeros(3), batch_size=[3]),
                batch_size=[3],
            ),
            batch_size=[3],
        ),
        "two children": lambda cls: cls(
            a=torch.zeros(3, 4),
            n=TensorDict(x=torch.zeros(3, 2), batch_size=[3]),
            n2=TensorDict(x=torch.zeros(3, 2), batch_size=[3]),
            batch_size=[3],
        ),
        "aliased children": lambda cls: cls(
            a=torch.zeros(3, 4),
            n=(child := TensorDict(x=torch.zeros(3, 2), batch_size=[3])),
            n2=child,
            batch_size=[3],
        ),
        "aliased children with a grandchild": lambda cls: cls(
            a=torch.zeros(3, 4),
            n=(
                child := TensorDict(
                    x=torch.zeros(3, 2),
                    m=TensorDict(y=torch.zeros(3), batch_size=[3]),
                    batch_size=[3],
                )
            ),
            n2=child,
            batch_size=[3],
        ),
        "two children with grandchildren": lambda cls: cls(
            a=torch.zeros(3, 4),
            n=TensorDict(
                x=torch.zeros(3, 2),
                m=TensorDict(y=torch.zeros(3), batch_size=[3]),
                batch_size=[3],
            ),
            n2=TensorDict(
                x=torch.ones(3, 2),
                m=TensorDict(y=torch.ones(3), batch_size=[3]),
                batch_size=[3],
            ),
            batch_size=[3],
        ),
        "locked child": lambda cls: cls(
            a=torch.zeros(3, 4),
            n=TensorDict(x=torch.zeros(3, 2), batch_size=[3]).lock_(),
            batch_size=[3],
        ),
        "child with a device": lambda cls: cls(
            a=torch.zeros(3, 4),
            n=TensorDict(x=torch.zeros(3, 2), batch_size=[3], device="cpu"),
            batch_size=[3],
        ),
        "with a device": lambda cls: cls(
            a=torch.zeros(3, 4),
            n=TensorDict(x=torch.zeros(3, 2), batch_size=[3]),
            batch_size=[3],
            device="cpu",
        ),
    }

    _UPDATE_CASES = {
        "new key": lambda td, t: td.update({"new": t(*td.batch_size, 2)}),
        "overwrite": lambda td, t: td.update({"a": t(*td["a"].shape)}),
        "new shape": lambda td, t: td.update({"a": t(*td.batch_size, 7)}),
        "tuple key": lambda td, t: td.update({("m", "x"): t(*td.batch_size)}),
        "tuple key over a tensor": lambda td, t: td.update(
            {("a", "x"): t(*td.batch_size)}
        ),
        "nested dict": lambda td, t: td.update({"n": {"y": t(*td.batch_size)}}),
        "td source": lambda td, t: td.update(
            TensorDict(a=t(*td["a"].shape), batch_size=td.batch_size)
        ),
        "td source, prefix batch": lambda td, t: td.update(
            TensorDict(a=t(*td["a"].shape), batch_size=td.batch_size[:-1])
        ),
        "td source, bad batch": lambda td, t: td.update(
            TensorDict(a=t(5, 4), batch_size=[5])
        ),
        "clone": lambda td, t: td.update({"a": t(*td["a"].shape)}, clone=True),
        "inplace": lambda td, t: td.update({"a": t(*td["a"].shape)}, inplace=True),
        "keys_to_update": lambda td, t: td.update(
            {"a": t(*td["a"].shape), "new": t(*td.batch_size)}, keys_to_update=["a"]
        ),
        "nested keys_to_update": lambda td, t: td.update(
            {"n": {"y": t(*td.batch_size)}, "new": t(*td.batch_size)},
            keys_to_update=[("n", "y")],
        ),
        "empty keys_to_update": lambda td, t: td.update(
            {"new": t(*td.batch_size)}, keys_to_update=[]
        ),
        "kwargs": lambda td, t: td.update(new=t(*td.batch_size)),
        "dict and kwargs": lambda td, t: td.update(
            {"new": t(*td.batch_size)}, new=t(*td.batch_size, value=2.0)
        ),
        "td and kwargs": lambda td, t: td.update(
            TensorDict(new=t(*td.batch_size), batch_size=td.batch_size),
            new2=t(*td.batch_size),
        ),
        "None": lambda td, t: td.update(None),
        "self": lambda td, t: td.update(td),
        "empty dict": lambda td, t: td.update({}),
        "str value": lambda td, t: td.update({"s": "text"}),
        "non-tensor value": lambda td, t: td.update(
            {"s": NonTensorData("text", batch_size=td.batch_size)}
        ),
        "float value": lambda td, t: td.update({"f": 1.5}),
        "empty key": lambda td, t: td.update({(): t(*td.batch_size)}),
        "int key": lambda td, t: td.update({1: t(*td.batch_size)}),
        "parameter": lambda td, t: td.update({"p": nn.Parameter(t(*td.batch_size, 2))}),
        "td value": lambda td, t: td.update(
            {"m": TensorDict(x=t(*td.batch_size), batch_size=td.batch_size)}
        ),
        "update_batch_size": lambda td, t: td.update(
            TensorDict(a=t(2, 4), batch_size=[2]), update_batch_size=True
        ),
        "ignore_lock": lambda td, t: td.update(
            {"a": t(*td["a"].shape)}, ignore_lock=True
        ),
        "ignore_lock, inplace": lambda td, t: td.update(
            {"a": t(*td["a"].shape)}, inplace=True, ignore_lock=True
        ),
        "is_leaf": lambda td, t: td.update(
            {"n": {"y": t(*td.batch_size)}}, is_leaf=lambda cls: True
        ),
        "default is_leaf": lambda td, t: td.update(
            {"new": t(*td.batch_size)}, is_leaf=is_leaf_nontensor
        ),
        "lazy source": lambda td, t: td.update(
            lazy_stack([TensorDict(a=t(*td["a"].shape[1:])) for _ in td.unbind(0)])
            if td.batch_dims
            else lazy_stack([TensorDict(a=t(4)), TensorDict(a=t(4))])
        ),
        "dict with a sub-tensordict last": lambda td, t: td.update(
            {
                "new": t(*td.batch_size),
                "m": TensorDict(x=t(*td.batch_size), batch_size=td.batch_size),
            }
        ),
        "td source, nested": lambda td, t: td.update(
            TensorDict(
                a=t(*td["a"].shape),
                n=TensorDict(x=t(*td.batch_size, 2), y=t(*td.batch_size)),
                batch_size=td.batch_size,
            )
        ),
        "td source, nested only": lambda td, t: td.update(
            TensorDict(n=TensorDict(y=t(*td.batch_size)), batch_size=td.batch_size)
        ),
        "td source, deep": lambda td, t: td.update(
            TensorDict(
                n=TensorDict(m=TensorDict(z=t(*td.batch_size))),
                batch_size=td.batch_size,
            )
        ),
        "nested dict, deep": lambda td, t: td.update(
            {"n": {"m": {"z": t(*td.batch_size)}, "y": t(*td.batch_size)}}
        ),
        "nested values between tensors": lambda td, t: td.update(
            {
                "new": t(*td.batch_size),
                "n": {"y": t(*td.batch_size)},
                "n2": TensorDict(y=t(*td.batch_size), batch_size=td.batch_size),
                "new2": t(*td.batch_size),
            }
        ),
        "nested td, bad batch": lambda td, t: td.update(
            {"n": TensorDict(x=t(5, 2), batch_size=[5])}
        ),
        "nested empty td, bad batch": lambda td, t: td.update(
            {"n": TensorDict(batch_size=[5])}
        ),
        "nested td of a td, bad batch": lambda td, t: td.update(
            {"n": TensorDict(m=TensorDict(batch_size=[5, 2]), batch_size=[5])}
        ),
        "nested td, prefix batch": lambda td, t: td.update(
            {"n": TensorDict(y=t(*td.batch_size))}
        ),
        "nested tensor, bad shape": lambda td, t: td.update({"n": {"y": t(7, 1)}}),
        "nested tensor, bad device": lambda td, t: td.update(
            {"n": {"y": t(*td.batch_size).to("meta")}}
        ),
        "nested non-tensor": lambda td, t: td.update(
            {"n": {"y": t(*td.batch_size), "s": "text"}}
        ),
        "nested tuple key": lambda td, t: td.update(
            {"n": {("m", "w"): t(*td.batch_size)}}
        ),
        "nested lazy stack": lambda td, t: td.update(
            {"n": lazy_stack([TensorDict(y=t()) for _ in range(3)])}
            if td.batch_size == (3,)
            else {"n": {"y": t(*td.batch_size)}}
        ),
        "nested value, then a non-tensor": lambda td, t: td.update(
            {"n": {"y": t(*td.batch_size)}, "s": "text"}
        ),
        "nested value, then a bad shape": lambda td, t: td.update(
            {"n": {"y": t(*td.batch_size)}, "bad": t(5, 1), "after": t(*td.batch_size)}
        ),
        "nested value, then another device": lambda td, t: td.update(
            {"n": {"y": t(*td.batch_size)}, "m2": t(*td.batch_size).to("meta")}
        ),
        "nested value, then a parameter": lambda td, t: td.update(
            {"n": {"y": t(*td.batch_size)}, "p": nn.Parameter(t(*td.batch_size))}
        ),
        "nested value, then a tuple key": lambda td, t: td.update(
            {"n": {"y": t(*td.batch_size)}, ("n", "z"): t(*td.batch_size)}
        ),
        "child into itself": lambda td, t: td.update(
            {"n": td.get("n", {}), "new": t(*td.batch_size)}
        ),
        "child into another child": lambda td, t: td.update({"n2": td.get("n", {})}),
        "child as the source": lambda td, t: td.update(
            td.get("n", TensorDict(batch_size=td.batch_size))
        ),
        "grandchild replaced, then merged into": lambda td, t: td.update(
            {"n": {"m": t(*td.batch_size)}, "n2": {"m": {"z": t(*td.batch_size)}}}
        ),
        "grandchild replaced, then read": lambda td, t: td.update(
            {"n2": {"m": t(*td.batch_size)}, "n": td.get("n2", {})}
        ),
        "child read, then written": lambda td, t: td.update(
            {"n": td.get("n2", {}), "n2": {"y": t(*td.batch_size)}}
        ),
        "child written, then read": lambda td, t: td.update(
            {"n2": {"y": t(*td.batch_size)}, "n": td.get("n2", {})}
        ),
        "same dict twice": lambda td, t: td.update(
            {"n": (same := {"y": t(*td.batch_size)}), "n2": same}
        ),
    }

    @pytest.mark.parametrize("fixture", list(_UPDATE_FIXTURES))
    @pytest.mark.parametrize("case", list(_UPDATE_CASES))
    @set_printoptions(compact=False)
    def test_update_fast_path_matches_general(self, fixture, case):
        # TensorDict.update writes a dict or TensorDict of tensors, and merges
        # its sub-tensordicts, without the per-key loop of the general path,
        # which a subclass of TensorDict takes. Both give the same result,
        # errors, warnings, storage sharing and merged sub-tensordicts. The
        # verbose repr in the errors does not wrap by the class name's length.
        make, call = self._UPDATE_FIXTURES[fixture], self._UPDATE_CASES[case]
        expected = self._update_outcome(self._SlowPathTensorDict, make, call)
        assert self._update_outcome(TensorDict, make, call) == expected

    @pytest.mark.parametrize(
        "call",
        [
            lambda td: td.update({"n": td["n"], "new": torch.ones(3)}),
            lambda td: td.update({"n": {"y": torch.ones(3)}}),
            lambda td: td.update({"new": torch.ones(3), "n": {"y": torch.ones(3)}}),
            lambda td: td.update(
                TensorDict(n=TensorDict(x=torch.ones(3, 2)), batch_size=[3])
            ),
        ],
    )
    def test_update_fast_path_consolidated(self, call, monkeypatch):
        # An unpickled consolidated tensordict is not locked: update marks it
        # stale as the general path does.
        def outcome():
            td = pickle.loads(
                pickle.dumps(
                    TensorDict(
                        a=torch.zeros(3, 4),
                        n=TensorDict(x=torch.zeros(3, 2), batch_size=[3]),
                        batch_size=[3],
                    ).consolidate()
                )
            )
            assert td.is_consolidated() and not td.is_locked
            call(td)
            return td.is_consolidated(), td["n"].is_consolidated(), td.to_dict()

        fast = outcome()
        monkeypatch.setattr(TensorDict, "_update_fast", TensorDictBase._update_fast)
        general = outcome()
        assert fast[:2] == general[:2]
        assert (TensorDict(fast[2]) == TensorDict(general[2])).all()

    def test_update_fast_path_source_changed_by_a_merge(self):
        # td.update(source), where merging source["n"] into td["n"] writes a
        # string into source["b"]: like the general path, update then writes
        # the string into td["b"], not the tensor that source["b"] held before.
        def make(cls):
            source = TensorDict(
                n=TensorDict(s=TensorDict(b=NonTensorData("text"))),
                b=torch.zeros(3),
            )
            return cls(n=TensorDict(s=source), b=torch.ones(3))

        def call(td, tensor):
            return td.update(td["n", "s"])

        expected = self._update_outcome(self._SlowPathTensorDict, make, call)
        assert expected[0] is True
        assert self._update_outcome(TensorDict, make, call) == expected
        td = make(TensorDict)
        call(td, None)
        assert td["b"] == "text"

    @tensorclass
    class _KeysUpdateTC:
        x: torch.Tensor
        y: torch.Tensor

    @staticmethod
    def _keys_update_source(t, **entries):
        """A source for the tensordicts of test_update__keys_fast_path_matches_general."""
        source = TensorDict(
            a=t(3, 4),
            n=TensorDict(x=t(3, 2), y=t(3), batch_size=[3]),
            batch_size=[3],
        )
        source.set_non_tensor("s", "source")
        source["c"] = t(3, 2)
        for key, value in entries.items():
            if isinstance(value, str) or value is None:
                source.set_non_tensor(key, value)
            else:
                source[key] = value
        return source

    _KEYS_UPDATE_CASES = {
        "tensors": (["a", ("n", "x"), "c"], {}),
        "sub-tensordict key": (["n", "c"], {}),
        "overlapping keys": (["n", ("n", "y"), "a", "a"], {}),
        "invalid key selects all": ([("a", 0)], {}),
        "keys the source lacks": (["a", "nope", ("n", "z")], {}),
        "non-tensor between tensors": (["a", "s", "c"], {}),
        "non-tensor, then a missing key": (["a", "s", "zz", "c"], {"zz": (3,)}),
        "non-tensor, then a bad shape": (["a", "s", "c"], {"c": (3, 5)}),
        "non-tensor into a tensor": (["a", "c"], {"c": "text"}),
        "tensor into a non-tensor": (["a", "s", "c"], {"s": (3,)}),
        "non-tensor, shared dest": (["a", "s", "c"], {"s": None, "share": True}),
        "requires grad between tensors": (["a", "c", "b"], {"b": "grad"}),
        "requires grad, no_grad": (["a", "b", "c"], {"b": "grad", "no_grad": 1}),
        "parameter dest": (["a", "p", "c"], {"p": "param"}),
        "parameter dest, no_grad": (["a", "p"], {"p": "param", "no_grad": 1}),
        "tensorclass": (["a", "tc", "c"], {"tc": "tc"}),
        "tensorclass leaf key": ([("tc", "y"), "c"], {"tc": "tc"}),
        "tensorclass unselected": (["a", "c"], {"tc": "tc"}),
        "lazy stack in the source": (["a", "n", "c"], {"n": "lazy"}),
        "lazy stack in self, unselected": (["a", "c"], {"lz": "lazy dest"}),
        "lazy stack in self, selected": (["a", ("lz", "x")], {"lz": "lazy dest"}),
        "sub-tensordict into a tensor": (["a", "c"], {"c": "td"}),
        "sub-tensordict into a tensor, unselected": (["a"], {"c": "td"}),
        "tensor into a sub-tensordict": (["a", "n"], {"n": (3,)}),
        "TensorDictParams": (["a", "pr", "c"], {"pr": "params"}),
        "TensorDictParams, no_grad": (["a", "pr"], {"pr": "params", "no_grad": 1}),
        "locked": (["a", "n", "s", "c"], {"lock": True}),
        "locked, a bad shape": (["a", "c"], {"c": (3, 5), "lock": True}),
        "dim names": (["a", ("n", "x"), "c"], {"names": True}),
        "forward AD": (["a", "b", "c"], {"b": "dual"}),
    }

    @pytest.mark.parametrize("case", list(_KEYS_UPDATE_CASES))
    def test_update__keys_fast_path_matches_general(self, case, monkeypatch):
        # update_(keys_to_update=...) between exact TensorDicts copies the
        # selected tensors with _foreach_copy_ and writes each other entry
        # (non-tensors, tensors that require grad, Parameters, tensorclasses,
        # lazy stacks) at its place in the order, as the _apply_nest route
        # does: same result, errors, warnings and autograd graph.
        keys, options = self._KEYS_UPDATE_CASES[case]
        options = dict(options)
        share = options.pop("share", False)
        no_grad = options.pop("no_grad", False)
        lock = options.pop("lock", False)
        names = options.pop("names", False)
        dual = "dual" in options.values()
        tc_cls = self._KeysUpdateTC

        def make(cls):
            td = cls(
                a=torch.zeros(3, 4),
                n=TensorDict(x=torch.zeros(3, 2), y=torch.zeros(3), batch_size=[3]),
                batch_size=[3],
            )
            td.set_non_tensor("s", "dest")
            td["c"] = torch.zeros(3, 2)
            td["b"] = torch.zeros(3)
            td["p"] = nn.Parameter(torch.zeros(3))
            td["tc"] = tc_cls(x=torch.zeros(3, 2), y=torch.zeros(3), batch_size=[3])
            td["lz"] = lazy_stack([TensorDict(x=torch.zeros(2)) for _ in range(3)])
            td["pr"] = TensorDictParams(
                TensorDict(w=nn.Parameter(torch.zeros(3)), batch_size=[3])
            )
            if share:
                td.share_memory_()
            if names:
                td.names = ["batch"]
            if lock:
                td.lock_()
            return td

        def entry(t, value):
            if isinstance(value, tuple):
                return t(*value)
            if value == "grad":
                return t(3).requires_grad_() * 2
            if value == "param":
                return t(3)
            if value == "tc":
                return tc_cls(x=t(3, 2), y=t(3), batch_size=[3])
            if value == "lazy":
                return lazy_stack([TensorDict(x=t(2), y=t()) for _ in range(3)])
            if value == "lazy dest":
                return TensorDict(x=t(3, 2), batch_size=[3])
            if value == "td":
                return TensorDict(z=t(3), batch_size=[3])
            if value == "params":
                return TensorDict(w=t(3), batch_size=[3])
            if value == "dual":
                return forward_ad.make_dual(t(3), torch.full((3,), 2.0))
            return value

        tangents = []

        def call(td, t):
            with contextlib.ExitStack() as stack:
                if dual:
                    stack.enter_context(forward_ad.dual_level())
                entries = {key: entry(t, value) for key, value in options.items()}
                source = self._keys_update_source(t, **entries)
                if names:
                    source.names = ["batch"]
                if no_grad:
                    stack.enter_context(torch.no_grad())
                result = td.update_(source, keys_to_update=keys)
                if dual:
                    tangents.append(
                        {
                            key: forward_ad.unpack_dual(leaf).tangent.tolist()
                            for key, leaf in td.items(True, True)
                            if isinstance(leaf, torch.Tensor)
                            and forward_ad.unpack_dual(leaf).tangent is not None
                        }
                    )
                return result

        if dual:
            # the first make_dual warns, in torch: not in the outcomes
            with warnings.catch_warnings(), forward_ad.dual_level():
                warnings.simplefilter("ignore")
                forward_ad.make_dual(torch.zeros(()), torch.zeros(()))
        made = []

        def outcome():
            def tracked(cls):
                made.append(make(cls))
                return made[-1]

            tangents.clear()
            result = self._update_outcome(TensorDict, tracked, call)
            grads = {
                key: (leaf.requires_grad, type(leaf.grad_fn).__name__)
                for key, leaf in made[-1].items(True, True)
                if isinstance(leaf, torch.Tensor)
            }
            return result, grads, list(tangents)

        fast = outcome()
        monkeypatch.setattr(
            tensordict_base, "_keys_update_pairs", lambda *args, **kwargs: -1
        )
        assert outcome() == fast

    # #3333
    @pytest.mark.parametrize(
        "keys, checked, warns",
        [
            # every listed key names a leaf
            (["a", ("n", "x"), ("n", "y")], False, False),
            # a sub-tensordict and every leaf under it
            (["n", ("n", "x"), ("n", "y")], False, False),
            ("keys(True)", False, False),
            # a sub-tensordict and some of its leaves
            (["n", ("n", "x")], True, True),
            # a listed key under a leaf, which the source lacks
            (["n", ("n", "x"), ("n", "x", "z"), ("n", "y")], True, True),
            # a sub-tensordict alone
            (["a", "n"], True, False),
        ],
    )
    def test_update__keys_to_update_skip_narrowed_check(
        self, keys, checked, warns, monkeypatch
    ):
        # Between exact TensorDicts, update_ skips the narrowed-keys check
        # where it cannot warn: every listed key names a leaf or a
        # sub-tensordict of the source, and every leaf it writes is listed.
        # Batched environments call update_ at every step.
        calls = []
        check = tensordict_base._warn_update_keys_narrowed

        def counting(*args, **kwargs):
            calls.append(args[2])
            return check(*args, **kwargs)

        monkeypatch.setattr(tensordict_base, "_warn_update_keys_narrowed", counting)
        td = TensorDict(
            a=torch.zeros(3),
            n=TensorDict(x=torch.zeros(3), y=torch.zeros(3), batch_size=[3]),
            batch_size=[3],
        )
        source = td.clone().apply_(lambda t: t.fill_(1))
        if keys == "keys(True)":
            keys = list(td.keys(True))
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            td.update_(source, keys_to_update=keys)
        warned = any("keep only the deeper keys" in str(w.message) for w in record)
        assert bool(calls) == checked
        assert warned == warns
        # every list writes all of "n", and "a" only where it lists it
        assert (td["n"] == 1).all()
        assert bool((td["a"] == 1).all()) == ("a" in keys)

    @pytest.mark.parametrize("method", ["update_", "copy_"])
    def test_update__forward_ad(self, method):
        # inside a dual level, update_ and copy_ copy each leaf with copy_,
        # which keeps the tangents: _foreach_copy_ has no forward derivative
        # (#2886)
        fwAD = torch.autograd.forward_ad
        with fwAD.dual_level():
            with warnings.catch_warnings():
                # make_dual loads its decompositions with torch.jit.script
                # once, which warns that it is deprecated
                warnings.simplefilter("ignore", FutureWarning)
                warnings.simplefilter("ignore", DeprecationWarning)
                p = fwAD.make_dual(torch.ones(3), torch.full((3,), 5.0))
            td = TensorDict(a=torch.zeros(3), b=torch.zeros(3))
            getattr(td, method)(TensorDict(a=p * 2, b=torch.ones(3)))
            assert (fwAD.unpack_dual(td["a"]).tangent == 10).all()
            assert fwAD.unpack_dual(td["b"]).tangent is None
            assert (td["a"] == 2).all() and (td["b"] == 1).all()

    @pytest.mark.parametrize("method", ["update_", "copy_"])
    @pytest.mark.parametrize("lazy", [False, True])
    def test_update__autograd(self, method, lazy):
        # update_ and copy_ record the graph of a copy_ of each leaf (#2863):
        # torch._foreach_copy_ records none, and marks every leaf as
        # requiring grad.
        def make():
            if lazy:
                return lazy_stack(
                    [TensorDict(a=torch.zeros(3), b=torch.zeros(3)) for _ in range(2)]
                )
            return TensorDict(a=torch.zeros(2, 3), b=torch.zeros(2, 3))

        x = torch.randn(2, 3, requires_grad=True)
        td = make()
        getattr(td, method)(TensorDict(a=x * 2, b=torch.ones(2, 3)))
        assert td["a"].requires_grad and not td["b"].requires_grad
        td["a"].sum().backward()
        assert (x.grad == 2).all()
        assert (td["a"] == x * 2).all() and (td["b"] == 1).all()
        # a destination that requires grad: the graph of copy_ too
        x.grad = None
        getattr(td, method)(TensorDict(a=torch.ones(2, 3), b=x * 3))
        assert td["a"].requires_grad and td["b"].requires_grad
        td["b"].sum().backward()
        assert (x.grad == 3).all()
        # without grad mode, no graph
        td = make()
        with torch.no_grad():
            getattr(td, method)(TensorDict(a=x * 2, b=torch.ones(2, 3)))
        assert not td["a"].requires_grad and not td["b"].requires_grad
        # a leaf that requires grad raises before anything is written
        td = TensorDict(a=torch.zeros(3), b=nn.Parameter(torch.zeros(3)))
        with pytest.raises(RuntimeError, match="leaf Variable that requires grad"):
            getattr(td, method)(TensorDict(a=x[0] * 2, b=torch.ones(3)))
        assert (td["a"] == 0).all() and (td["b"] == 0).all()

    def test_update__intersection_ignores_unknown(self):
        # Without keys_to_update, update_ writes the keys of the source that
        # self has and ignores the others, as long as one key matches.
        td = TensorDict(a=torch.zeros(3), batch_size=[3])
        td.update_({"a": torch.ones(3), "zz": torch.ones(3)})
        assert (td["a"] == 1).all() and "zz" not in td.keys()
        with pytest.raises(KeyError, match="zz"):
            td.update_({"zz": torch.ones(3)})
        with pytest.raises(KeyError, match="zz"):
            td.update_({"a": torch.ones(3), "zz": torch.ones(3)}, keys_to_update=["zz"])
        with pytest.raises(KeyError):
            td.update_at_({"a": torch.ones(()), "zz": torch.ones(())}, 0)
        # a lazy stack at an int index writes into one member, with update_
        lazy = lazy_stack([TensorDict(a=torch.zeros(3), batch_size=[3])] * 2)
        lazy.update_at_({"a": torch.full((3,), 2.0), "zz": torch.ones(3)}, 0)
        assert (lazy[0]["a"] == 2).all() and "zz" not in lazy.keys()
        lazy.update_({"a": torch.ones(2, 3), "zz": torch.ones(2, 3)})
        assert (lazy["a"] == 1).all() and "zz" not in lazy.keys()
        # a sub-tensordict raises
        sub = TensorDict(a=torch.zeros(2, 3), batch_size=[2, 3])._get_sub_tensordict(0)
        with pytest.raises(KeyError, match="zz"):
            sub.update_({"a": torch.ones(3), "zz": torch.ones(3)})

    @staticmethod
    def _flat_td(value, *keys, cls=TensorDict, **kwargs):
        """A flat tensordict of batch size [3]: the i-th key holds ``value + i``."""
        return cls(
            {key: torch.full((3, 2), float(value + i)) for i, key in enumerate(keys)},
            batch_size=[3],
            **kwargs,
        )

    class _PlanTC(TensorClass):
        a: torch.Tensor
        b: torch.Tensor

    # (dest, source) pairs for update_ and copy_: the first five take the one
    # walk of _update_plan for two trees of TensorDicts, the others the
    # general route (#2859).
    _UPDATE__PLAN_CASES = {
        "same keys": lambda flat: (flat(0, "a", "b"), flat(1, "a", "b")),
        "other key order": lambda flat: (flat(0, "a", "b"), flat(1, "b", "a")),
        "nested": lambda flat: (
            flat(0, "a").set("n", flat(0, "x", "y")).set("b", torch.zeros(3, 2)),
            flat(1, "b").set("n", flat(1, "y", "x")).set("a", torch.ones(3, 2)),
        ),
        "nested twice": lambda flat: (
            flat(0, "a").set("n", flat(0, "x").set("m", flat(0, "z"))),
            flat(1, "a").set("n", flat(1, "x").set("m", flat(1, "z"))),
        ),
        "nested empty": lambda flat: (
            flat(0, "a").set("e", TensorDict(batch_size=[3])),
            flat(1, "a").set("e", TensorDict(batch_size=[3])),
        ),
        "only empty nested": lambda flat: (
            TensorDict(e=TensorDict(batch_size=[3]), batch_size=[3]),
            TensorDict(e=TensorDict(batch_size=[3]), batch_size=[3]),
        ),
        "nested extra source key": lambda flat: (
            flat(0, "a").set("n", flat(0, "x")),
            flat(1, "a").set("n", flat(1, "x", "y")),
        ),
        "nested missing source key": lambda flat: (
            flat(0, "a").set("n", flat(0, "x", "y")),
            flat(1, "a").set("n", flat(1, "x")),
        ),
        "nested other key": lambda flat: (
            flat(0, "a").set("n", flat(0, "x")),
            flat(1, "a").set("n", flat(1, "y")),
        ),
        "nested tensor source": lambda flat: (
            flat(0, "a").set("n", flat(0, "x")),
            flat(1, "a").set("n", torch.ones(3, 2)),
        ),
        "nested tensor dest": lambda flat: (
            flat(0, "a").set("n", torch.zeros(3, 2)),
            flat(1, "a").set("n", flat(1, "x")),
        ),
        "nested named": lambda flat: (
            flat(0, "a").set("n", flat(0, "x", names=["t"])),
            flat(1, "a").set("n", flat(1, "x")),
        ),
        "nested lazy stack source": lambda flat: (
            flat(0, "a").set("n", flat(0, "x")),
            flat(1, "a").set("n", lazy_stack(list(flat(1, "x").unbind(0)))),
        ),
        "nested subclass source": lambda flat: (
            flat(0, "a").set("n", flat(0, "x")),
            flat(1, "a").set("n", flat(1, "x", cls=TestGeneric._SlowPathTensorDict)),
        ),
        "nested non-tensor": lambda flat: (
            flat(0, "a").set("n", flat(0, "x").set_non_tensor("s", "x")),
            flat(1, "a").set("n", flat(1, "x").set_non_tensor("s", "y")),
        ),
        "nested grad source": lambda flat: (
            flat(0, "a").set("n", flat(0, "x")),
            flat(1, "a").set("n", flat(1, "x")).apply(lambda t: t.requires_grad_()),
        ),
        "extra source key": lambda flat: (flat(0, "a", "b"), flat(1, "a", "b", "c")),
        "missing source key": lambda flat: (flat(0, "a", "b"), flat(1, "a")),
        "one other key": lambda flat: (flat(0, "a", "b"), flat(1, "a", "c")),
        "no common key": lambda flat: (flat(0, "a"), flat(1, "c")),
        "empty": lambda flat: (flat(0), flat(1)),
        "parameter source": lambda flat: (
            flat(0, "a", "b"),
            flat(1, "a").set("b", nn.Parameter(torch.full((3, 2), 2.0))),
        ),
        "grad source": lambda flat: (
            flat(0, "a", "b"),
            flat(1, "a", "b").apply(lambda t: t.requires_grad_()),
        ),
        "non-tensor source": lambda flat: (
            flat(0, "a").set_non_tensor("s", "x"),
            flat(1, "a").set_non_tensor("s", "y"),
        ),
        "double source": lambda flat: (flat(0, "a", "b"), flat(1, "a", "b").double()),
        "bad shape source": lambda flat: (
            flat(0, "a", "b"),
            TensorDict(a=torch.ones(3, 5), b=torch.ones(3, 2), batch_size=[3]),
        ),
        "named dest": lambda flat: (
            flat(0, "a", "b", names=["x"]),
            flat(1, "a", "b"),
        ),
        "named source": lambda flat: (
            flat(0, "a", "b"),
            flat(1, "a", "b", names=["x"]),
        ),
        "locked dest": lambda flat: (flat(0, "a", "b").lock_(), flat(1, "a", "b")),
        "subclass dest": lambda flat: (
            flat(0, "a", "b", cls=TestGeneric._SlowPathTensorDict),
            flat(1, "a", "b"),
        ),
        "subclass source": lambda flat: (
            flat(0, "a", "b"),
            flat(1, "a", "b", cls=TestGeneric._SlowPathTensorDict),
        ),
        "tensorclass source": lambda flat: (
            flat(0, "a", "b"),
            TestGeneric._PlanTC(
                a=torch.ones(3, 2), b=torch.full((3, 2), 2.0), batch_size=[3]
            ),
        ),
        "lazy stack source": lambda flat: (
            flat(0, "a", "b"),
            lazy_stack(list(flat(1, "a", "b").unbind(0))),
        ),
        "lazy stack dest": lambda flat: (
            lazy_stack(list(flat(0, "a", "b").unbind(0))),
            flat(1, "a", "b"),
        ),
        "params dest": lambda flat: (
            TensorDictParams(flat(0, "a", "b"), no_convert=True),
            flat(1, "a", "b"),
        ),
        "memmap dest": lambda flat: (flat(0, "a", "b").memmap_(), flat(1, "a", "b")),
    }

    @staticmethod
    def _update__plan_outcome(case, op):
        dest, source = TestGeneric._UPDATE__PLAN_CASES[case](TestGeneric._flat_td)
        ptrs = {key: _leaf_storage(dest, key) for key in dest.keys(True, True)}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                if op == "row":
                    dest[1].copy_(source[1])
                    result = dest
                else:
                    result = getattr(dest, op)(source)
            except Exception as err:
                outcome = (type(err), str(err))
            else:
                outcome = result is dest
        state = {
            key: (
                type(leaf).__name__,
                leaf.tolist(),
                leaf.requires_grad,
                _leaf_storage(dest, key) == ptrs[key],
            )
            if isinstance(leaf, torch.Tensor)
            else (type(leaf).__name__, leaf.tolist())
            for key, leaf in dest.items(True, True, is_leaf=is_leaf_nontensor)
        }
        return (
            outcome,
            state,
            list(state),
            dest.is_locked,
            dest.names if dest._has_names() else None,
            [(w.category, str(w.message)) for w in caught],
        )

    @pytest.mark.parametrize("op", ["update_", "copy_", "row"])
    @pytest.mark.parametrize("case", list(_UPDATE__PLAN_CASES))
    def test_update__plan_fast_path_matches_general(self, case, op, monkeypatch):
        # _update_plan pairs the leaves of two flat TensorDicts in one walk:
        # update_ and copy_ give the same results, errors and warnings as on
        # the general route, which _is_dense_node gates (#2859).
        fast = self._update__plan_outcome(case, op)
        monkeypatch.setattr(TensorDict, "_is_dense_node", lambda self: False)
        assert self._update__plan_outcome(case, op) == fast

    def test_update__plan_flat_one_walk(self, monkeypatch):
        # copy_ and update_ between two flat TensorDicts of tensors pair the
        # leaves without listing them with _items_list (#2859).
        store = TensorDict(
            policy=torch.zeros(4, 3, 5), critic=torch.zeros(4, 3, 2), batch_size=[4, 3]
        )
        obs = TensorDict(critic=torch.ones(3, 2), policy=torch.full((3, 5), 2.0))
        obs.batch_size = [3]

        def items_list(*args, **kwargs):
            raise AssertionError("_items_list was called")

        monkeypatch.setattr(TensorDictBase, "_items_list", items_list)
        store[1].copy_(obs)
        store[2].update_(obs)
        assert (store[1:3]["critic"] == 1).all() and (store[1:3]["policy"] == 2).all()
        assert (store[0] == 0).all() and (store[3] == 0).all()

    def test_update__plan_nested_one_walk(self, monkeypatch):
        # copy_ and update_ between two trees of TensorDicts of tensors, such
        # as TorchRL transitions with a "next" entry, pair the leaves without
        # listing them with _items_list (#2859).
        def transition(value):
            return TensorDict(
                obs=torch.full((3, 4), value),
                next=TensorDict(
                    obs=torch.full((3, 4), value + 1),
                    reward=torch.full((3, 1), value + 2),
                    batch_size=[3],
                ),
                batch_size=[3],
            )

        dest, source = transition(0.0), transition(10.0)

        def items_list(*args, **kwargs):
            raise AssertionError("_items_list was called")

        monkeypatch.setattr(TensorDictBase, "_items_list", items_list)
        dest.copy_(source)
        assert (dest == transition(10.0)).all()
        dest.update_(transition(20.0))
        assert (dest == transition(20.0)).all()

    def test_sub_td_update_overwrites_in_place(self):
        # A sub-tensordict writes the entries it has into its source, in place,
        # and adds the others to the source
        source = TensorDict(
            a=torch.zeros(2, 3), n=TensorDict(x=torch.zeros(2, 3)), batch_size=[2, 3]
        )
        ptr = source["a"].data_ptr()
        sub = source._get_sub_tensordict(0)
        assert sub.update({"a": torch.ones(3), "new": torch.ones(3)}) is sub
        assert source["a"].data_ptr() == ptr
        assert (source["a"][0] == 1).all() and (source["a"][1] == 0).all()
        assert (source["new"][0] == 1).all() and (source["new"][1] == 0).all()
        assert sub.update(n={"x": torch.ones(3)}, b=torch.ones(3)) is sub
        assert (source["n", "x"][0] == 1).all() and (source["b"][0] == 1).all()
        assert sub.update({("n", "x"): torch.full((3,), 2.0)}) is sub
        assert (source["n", "x"][0] == 2).all()
        sub.update(
            TensorDict(a=torch.full((3,), 3.0), batch_size=[3]),
            n={"x": torch.full((3,), 3.0)},
        )
        assert (source["a"][0] == 3).all() and (source["n", "x"][0] == 3).all()
        assert sub.update(None) is sub and sub.update(sub) is sub
        assert sub.update({"a": torch.zeros(3)}, keys_to_update=[]) is sub
        assert (source["a"][0] == 3).all()
        sub.update({"a": torch.zeros(3), "b": torch.zeros(3)}, keys_to_update=["b"])
        assert (source["a"][0] == 3).all() and (source["b"][0] == 0).all()
        with pytest.raises(ValueError, match="incompatible object"):
            sub.update({"n": torch.zeros(3)})
        with pytest.raises(IndexError):
            sub.update({1: torch.zeros(3)})
        exclusive = lazy_stack(
            [TensorDict(a=torch.zeros(3)), TensorDict(b=torch.zeros(3))]
        )
        with pytest.raises(RuntimeError, match="exclusive keys"):
            exclusive._get_sub_tensordict(0).update({"a": torch.ones(3)})
        source.lock_()
        with pytest.raises(RuntimeError, match="locked"):
            sub.update({"a": torch.ones(3)})
        assert sub.update({"a": torch.ones(3)}, inplace=True) is sub

    def test_sub_td_update_nested_inplace_locked(self):
        # update(inplace=True) writes the nested entries of a locked source,
        # as a sub-tensordict and as a nested key (#2745)
        source = TensorDict(
            a=torch.zeros(2, 3), n=TensorDict(x=torch.zeros(2, 3)), batch_size=[2, 3]
        ).lock_()
        sub = source._get_sub_tensordict(0)
        sub.update({"a": torch.ones(3), "n": {"x": torch.ones(3)}}, inplace=True)
        assert (source["a"][0] == 1).all() and (source["n", "x"][0] == 1).all()
        sub.update({("n", "x"): torch.full((3,), 2.0)}, inplace=True)
        assert (source["n", "x"][0] == 2).all() and (source["n", "x"][1] == 0).all()
        # a lazy stack of views of locked tensordicts writes through them
        parents = [source, source.clone().lock_()]
        stack = lazy_stack([p._get_sub_tensordict(1) for p in parents])
        stack[0] = TensorDict(a=torch.ones(3), n={"x": torch.ones(3)}, batch_size=[3])
        assert (source["a"][1] == 1).all() and (source["n", "x"][1] == 1).all()
        assert (parents[1]["n", "x"][1] == 0).all()

    def test_sub_td_update_at_arguments(self):
        # _SubTensorDict.update_at_ and update_ take the arguments of
        # TensorDictBase, and still discard_idx_attr and input_dict
        source = TensorDict(a=torch.zeros(2, 3), batch_size=[2, 3])
        sub = source._get_sub_tensordict(0)
        assert sub.update_at_({"a": torch.ones(())}, 0, True) is sub
        assert sub.update_at_({"a": torch.ones(())}, 0, clone=True) is sub
        assert source["a"][0, 0] == 1 and source["a"][0, 1] == 0
        with pytest.warns(
            DeprecationWarning,
            match=r"discard_idx_attr=.*removed in TensorDict 0\.17.*get_parent_tensordict",
        ) as record:
            assert (
                sub.update_at_({"a": torch.ones(())}, 1, discard_idx_attr=True) is sub
            )
        assert record[0].filename == __file__
        assert (source["a"][1] == 1).all()
        with pytest.warns(DeprecationWarning, match="discard_idx_attr"):
            sub.update_at_({"a": torch.ones(())}, 0, discard_idx_attr=False)
        assert source["a"][0, 0] == 1 and source["a"][0, 1] == 0
        with pytest.warns(
            DeprecationWarning,
            match=r"update_at_\(input_dict=.*0\.17.*update_at_\(input_dict_or_td=",
        ) as record:
            sub.update_at_(input_dict={"a": torch.ones(())}, idx=0)
        assert record[0].filename == __file__
        assert sub.update_at_({"a": torch.zeros(())}, 0, keys_to_update=[]) is sub
        assert source["a"][0, 0] == 1
        with pytest.raises(TypeError, match="Expected value"):
            sub.update_at_({"a": "text"}, 0)
        with pytest.warns(
            DeprecationWarning,
            match=r"update_\(input_dict=.*0\.17.*update_\(input_dict_or_td=",
        ) as record:
            assert sub.update_(input_dict={"a": torch.full((3,), 2.0)}) is sub
        assert record[0].filename == __file__
        assert (source["a"][0] == 2).all()
        assert sub.update_(a=torch.full((3,), 3.0)) is sub
        assert (source["a"][0] == 3).all()
        assert sub.update_({"a": torch.full((3,), 4.0)}, a=torch.full((3,), 5.0)) is sub
        assert (source["a"][0] == 5).all()
        sub.update_(
            TensorDict(a=torch.full((3,), 6.0), batch_size=[3]), a=torch.ones(3)
        )
        assert (source["a"][0] == 1).all()
        assert sub.update_(None) is sub
        assert sub.update_(input_dict_or_td={"a": torch.full((3,), 7.0)}) is sub
        assert (source["a"][0] == 7).all()
        assert sub.update_at_({"a": torch.full((3,), 8.0)}, ()) is sub
        assert (source["a"][0] == 8).all()
        # a NumPy index is not compared with ()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert sub.update_at_({"a": torch.ones(())}, np.array([0, 1])) is sub
            assert sub.update_at_({"a": torch.ones(())}, np.int64(2)) is sub
        assert (source["a"][0] == 1).all()
        # discard_idx_attr writes leaf by leaf, so a lazy source broadcasts
        lazy = lazy_stack(
            [TensorDict(a=torch.zeros(3, 2), batch_size=[3]) for _ in range(2)], 1
        )
        sub = lazy._get_sub_tensordict((slice(None), 0))
        with pytest.warns(DeprecationWarning, match="discard_idx_attr"):
            sub.update_at_({"a": torch.tensor(4.0)}, 0, discard_idx_attr=True)
        assert (lazy["a"][0] == 4).all() and (lazy["a"][1:] == 0).all()
        # only a _SubTensorDict takes discard_idx_attr
        for td in (source, lazy, source.permute(1, 0)):
            with pytest.raises(TypeError, match="discard_idx_attr"):
                td.update_at_({"a": torch.ones(())}, 0, discard_idx_attr=True)

    def test_eager_mutation_custom_validation(self):
        class ValidatedTD(TensorDict):
            def _validate_value_generic(self, value, **kwargs):
                return super()._validate_value_generic(value, **kwargs) + 1

        td = ValidatedTD({}, [2], device="cpu")
        value = torch.zeros(2)
        td.set("x", value)
        td.update({"y": value})
        assert (td["x"] == 1).all() and (td["y"] == 1).all()

    def test_eager_set_validation(self):
        # Only exact tensors that match the batch size and device are stored
        # without validation; every other value is validated as before.
        value = torch.zeros(2, 3)
        for td in (
            TensorDict(batch_size=[2]),
            TensorDict(batch_size=[2], device="cpu"),
            TensorDict({"x": value}, batch_size=[2]),
        ):
            td.set("x", value)
            param = nn.Parameter(value.clone())
            td.set("p", param)
            nested = torch.nested.nested_tensor([torch.zeros(3), torch.zeros(4)])
            td.set("n", nested)
            assert td["x"] is value and td["p"] is param and td["n"] is nested
            with pytest.raises(RuntimeError, match="batch dimension mismatch"):
                td.set("bad", torch.zeros(3))
            assert "bad" not in td.keys()
            td.set("s", "abc")
            assert td["s"] == "abc" and is_non_tensor(td.get("s"))
            # a tensordict value gives its leading dim names to its parent
            sub = TensorDict({"a": value}, [2, 3], names=["a", "b"])
            td.set("sub", sub)
            assert td["sub"].batch_size == (2, 3) and td.names == ["a"]
            assert td["sub", "a"] is value
        meta = TensorDict(batch_size=[2], device="meta")
        meta.set("x", value)
        assert meta["x"].device.type == "meta"
        batch_free = TensorDict()
        batch_free.set("x", value)
        assert batch_free["x"] is value

    @pytest.mark.parametrize("operand", [None, "abc"])
    def test_comparison_unsupported_operand(self, operand):
        # An operand that is not a tensor, number, dict or tensor collection
        # gives a bool: True for != and ^, False for the other ops. All but
        # == and != warn that they return NotImplemented from 0.17 (#2979).
        td = TensorDict(a=torch.zeros(3, dtype=torch.long), batch_size=[3])
        for op, result in (
            ("__eq__", False),
            ("__ne__", True),
            ("__lt__", False),
            ("__le__", False),
            ("__gt__", False),
            ("__ge__", False),
            ("__or__", False),
            ("__xor__", True),
        ):
            with warnings.catch_warnings(record=True) as record:
                warnings.simplefilter("always")
                assert getattr(td, op)(operand) is result
            record = [w for w in record if "NotImplemented" in str(w.message)]
            if op in ("__eq__", "__ne__"):
                assert not record, op
                continue
            assert len(record) == 1, op
            assert record[0].category is FutureWarning
            assert f"{op} got an operand of type {type(operand).__name__}" in str(
                record[0].message
            )
            assert "Starting with TensorDict 0.17" in str(record[0].message)
        with pytest.warns(FutureWarning, match="__xor__ got an operand") as record:
            assert (operand ^ td) is True
        assert record[0].filename == __file__
        # the operands that keep their result in 0.17 stay silent
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            zeros = torch.zeros(3, dtype=torch.long)
            for other in (td, {"a": zeros}, zeros, 1, torch.tensor(1)):
                for result in (td < other, td | other, td ^ other):
                    assert type(result) is TensorDict

    @pytest.mark.parametrize("op", ["__ne__", "__xor__", "__or__"])
    def test_comparison_mismatched_keys_keyerror(self, op):
        td = TensorDict(a=torch.zeros(3, dtype=torch.long), batch_size=[3])
        other = TensorDict(b=torch.zeros(3, dtype=torch.long), batch_size=[3])
        with pytest.raises(KeyError, match="keys in TensorDict.* mismatch, got"):
            getattr(td, op)(other)

    @pytest.mark.parametrize("op", ["__eq__", "__lt__", "__le__", "__gt__", "__ge__"])
    def test_comparison_mismatched_keys(self, op):
        td = TensorDict(a=torch.zeros(3, dtype=torch.long), batch_size=[3])
        other = TensorDict(b=torch.zeros(3, dtype=torch.long), batch_size=[3])
        with pytest.raises(KeyError, match="keys in tensordicts mismatch. The first"):
            getattr(td, op)(other)

    @pytest.mark.parametrize("nested", [False, True])
    def test_where_out_without_leaves(self, nested):
        # A result without leaves leaves out alone, even if it is locked
        td = TensorDict({"a": TensorDict(batch_size=[3])} if nested else {}, [3])
        mask = torch.tensor([True, False, True])
        out = td.clone().lock_()
        assert td.where(mask, 0, out=out) is out

    @pytest.mark.parametrize(
        "other_order",
        [
            ("a", "b", "c", "d", "e"),
            ("e", "d", "c", "b", "a"),
            ("c", "a", "e", "b", "d"),
        ],
    )
    def test_where_pad_preserves_other_key_order(self, other_order):
        mask = torch.tensor([True, False])
        expected_tail = [k for k in other_order if k != "b"]

        td = TensorDict(
            {
                "x": torch.zeros(2),
                "b": torch.zeros(2),
                "nested": TensorDict(
                    {"x": torch.zeros(2), "b": torch.zeros(2)},
                    batch_size=[2],
                ),
            },
            batch_size=[2],
        )
        other = TensorDict(
            {
                **{k: torch.ones(2) for k in other_order},
                "nested": TensorDict(
                    {k: torch.ones(2) for k in other_order},
                    batch_size=[2],
                ),
                "other_only_nested": TensorDict(
                    {k: torch.ones(2) for k in other_order},
                    batch_size=[2],
                ),
            },
            batch_size=[2],
        )

        result = td.where(mask, other, pad=0)
        assert list(result.keys()) == [
            "x",
            "b",
            "nested",
            *expected_tail,
            "other_only_nested",
        ]
        assert list(result["nested"].keys()) == ["x", "b", *expected_tail]
        assert list(result["other_only_nested"].keys()) == list(other_order)
        for key in expected_tail:
            assert torch.equal(result[key], torch.tensor([0.0, 1.0]))
            assert torch.equal(result["nested", key], torch.tensor([0.0, 1.0]))

        out = td.clone()
        assert td.where(mask, other, pad=0, out=out) is out
        assert list(out.keys()) == list(result.keys())
        assert list(out["nested"].keys()) == list(result["nested"].keys())

    def test_torch_where_td_other_tensor_input(self):
        # torch.where(mask, tensor, td): the tensor broadcasts against each leaf
        # and the mask over the batch dims, as in torch.where(~mask, td, tensor)
        td = TensorDict(
            a=torch.randn(3, 4, 2),
            nested=TensorDict(b=torch.randn(3, 4, 5, 2), batch_size=[3, 4]),
            batch_size=[3, 4],
        )
        value = torch.randn(2)
        for mask in (torch.tensor([True, False, True]), torch.rand(3, 4) > 0.5):
            result = torch.where(mask, value, td)
            assert result.batch_size == td.batch_size
            for key in ("a", ("nested", "b")):
                leaf = td.get(key)
                expected = torch.where(expand_as_right(mask, leaf), value, leaf)
                assert torch.equal(result.get(key), expected)
            assert_allclose_td(result, torch.where(~mask, td, value))

    _SHARED_EXPANSION_CALLS = {
        # name: (the call on the tensordict, the same work on one leaf)
        "where": (
            lambda td, other, mask, t: td.where(mask, other),
            lambda x, y, mask, t: torch.where(expand_as_right(mask, x), x, y),
        ),
        "where_scalar": (
            lambda td, other, mask, t: td.where(mask, 0),
            lambda x, y, mask, t: torch.where(expand_as_right(mask, x), x, 0),
        ),
        "where_out": (
            lambda td, other, mask, t: td.where(
                mask, other=other, out=td, pad=0, update_batch_size=True
            ),
            lambda x, y, mask, t: torch.where(expand_as_right(mask, x), x, y),
        ),
        "masked_fill": (
            lambda td, other, mask, t: td.masked_fill(mask, 0),
            lambda x, y, mask, t: x.masked_fill(expand_as_right(mask, x), 0),
        ),
        "masked_fill_": (
            lambda td, other, mask, t: td.masked_fill_(mask, 0),
            lambda x, y, mask, t: x.masked_fill(expand_as_right(mask, x), 0),
        ),
        "mul": (
            lambda td, other, mask, t: td * t,
            lambda x, y, mask, t: x * expand_as_right(t, x),
        ),
        "mul_": (
            lambda td, other, mask, t: td.mul_(t),
            lambda x, y, mask, t: x * expand_as_right(t, x),
        ),
        "maximum": (
            lambda td, other, mask, t: td.maximum(t),
            lambda x, y, mask, t: x.maximum(expand_as_right(t, x)),
        ),
        "eq": (
            lambda td, other, mask, t: td == t,
            lambda x, y, mask, t: x == expand_as_right(t, x),
        ),
        "ge": (
            lambda td, other, mask, t: td >= t,
            lambda x, y, mask, t: x >= expand_as_right(t, x),
        ),
    }

    @staticmethod
    @contextlib.contextmanager
    def _expand_as_right_calls():
        # the calls of expand_as_right from where, masked_fill and the ops
        calls = mock.Mock(wraps=expand_as_right)
        with (
            mock.patch("tensordict.utils.expand_as_right", calls),
            mock.patch("tensordict.base.expand_as_right", calls),
            mock.patch("tensordict._base.pointwise.expand_as_right", calls),
        ):
            yield calls

    @pytest.mark.parametrize("call", list(_SHARED_EXPANSION_CALLS))
    def test_mask_expanded_once_per_leaf_shape(self, call):
        # #3609: where, masked_fill, td * tensor and td == tensor expand the
        # mask or the tensor once per leaf shape, not once per leaf
        td_call, leaf_call = self._SHARED_EXPANSION_CALLS[call]
        td = TensorDict(
            {f"a{i}": torch.randn(4, 3) for i in range(4)}
            | {f"b{i}": torch.randn(4, 1) for i in range(4)},
            batch_size=[4],
        )
        other = td + 1
        mask = torch.tensor([True, False, True, False])
        t = torch.tensor([0.0, 0.5, 1.0, 2.0])
        expected = {
            key: leaf_call(td[key].clone(), other[key], mask, t) for key in td.keys()
        }
        with self._expand_as_right_calls() as calls:
            result = td_call(td, other, mask, t)
        assert calls.call_count == 2
        assert list(result.keys()) == list(expected)
        for key, value in expected.items():
            assert result[key].dtype == value.dtype
            assert torch.equal(result[key], value), key

    @pytest.mark.parametrize("call", list(_SHARED_EXPANSION_CALLS))
    def test_shared_expansion_matches_per_leaf(self, call):
        # #3609: with leaves of one shape that differ in dtype, nested
        # tensordicts (one with a larger batch size) and a leaf with the shape
        # of the mask, each leaf gets the result of its own expansion
        td_call, leaf_call = self._SHARED_EXPANSION_CALLS[call]

        def make(shift):
            return TensorDict(
                a=torch.arange(12.0).reshape(4, 3) + shift,
                b=torch.arange(12, dtype=torch.float64).reshape(4, 3) - shift,
                c=torch.arange(4.0) + shift,
                d=torch.arange(8.0).reshape(4, 1, 2) * (shift + 1),
                nested=TensorDict(
                    a=torch.arange(12.0).reshape(4, 3) * (shift + 2),
                    c=torch.arange(4.0) - shift,
                    batch_size=[4],
                ),
                wide=TensorDict(
                    e=torch.arange(24.0).reshape(4, 3, 2) + shift, batch_size=[4, 3]
                ),
                batch_size=[4],
            )

        td, other = make(0), make(1)
        mask = torch.tensor([True, False, True, False])
        t = torch.tensor([0.0, 0.5, 1.0, 2.0])
        expected = {
            key: leaf_call(td[key].clone(), other[key], mask, t)
            for key in td.keys(True, True)
        }
        result = td_call(td, other, mask, t)
        assert result.batch_size == td.batch_size
        assert result["wide"].batch_size == td["wide"].batch_size
        assert list(result.keys(True, True)) == list(expected)
        for key, value in expected.items():
            assert result[key].dtype == value.dtype
            assert torch.equal(result[key], value), key

    @pytest.mark.parametrize("mask_first", [True, False])
    def test_shared_expansion_mask_among_leaves(self, mask_first):
        # #3609: a mask or an operand that is one of the leaves changes as the
        # leaves are written, and the leaves after it see the new values
        def make():
            leaves = {
                "done": torch.tensor([True, False, True, False]),
                "a": torch.arange(12.0).reshape(4, 3) + 1,
                "b": torch.arange(12.0).reshape(4, 3) + 2,
                "scale": torch.tensor([1.0, 2.0, 3.0, 4.0]),
                "flag": torch.tensor([True, True, False, False]),
            }
            if not mask_first:
                leaves = dict(reversed(leaves.items()))
            return TensorDict(leaves, batch_size=[4])

        td, expected = make(), make()
        assert td.masked_fill_(td["done"], 0) is td
        mask = expected["done"]
        for leaf in expected.values():
            leaf.masked_fill_(expand_as_right(mask, leaf), 0)
        assert (td == expected).all()
        assert (td["done"] == 0).all()
        assert bool((td["a"] == 0).any()) is not mask_first

        td, expected = make(), make()
        other = td.apply(lambda x: ~x if x.dtype == torch.bool else -x)
        assert td.where(td["done"], other, out=td) is td
        mask = expected["done"]
        for key, leaf in list(expected.items()):
            expected[key] = torch.where(expand_as_right(mask, leaf), leaf, other[key])
        assert (td == expected).all()
        assert (td["a"][1] < 0).all() and (td["a"][0] > 0).all()

        td, expected = make().float(), make().float()
        assert td.mul_(td["scale"]) is td
        scale = expected["scale"]
        for leaf in expected.values():
            leaf.mul_(expand_as_right(scale, leaf))
        assert (td == expected).all()
        assert (td["scale"] == torch.tensor([1.0, 4.0, 9.0, 16.0])).all()
        scaled_once = (td["a"][:, 0] == torch.tensor([1.0, 8.0, 21.0, 40.0])).all()
        assert bool(scaled_once) is mask_first

    @pytest.mark.parametrize("inplace", [False, True])
    def test_operand_with_grad_expanded_per_leaf(self, inplace):
        # #3609: an operand that requires grad keeps one expanded view per
        # leaf, so that its gradient is summed over the leaves as before
        def make():
            torch.manual_seed(0)
            return TensorDict(
                {f"a{i}": torch.randn(4, 3) for i in range(6)}, batch_size=[4]
            )

        td = make()
        t = torch.tensor([0.3, 0.7, 1.1, 1.9], requires_grad=True)
        with self._expand_as_right_calls() as calls:
            result = td.mul_(t) if inplace else td * t
        assert calls.call_count == 6
        sum(leaf.sin().sum() for leaf in result.values()).backward()

        t_ref = t.detach().clone().requires_grad_()
        leaves = [
            leaf.mul_(expand_as_right(t_ref, leaf))
            if inplace
            else leaf * expand_as_right(t_ref, leaf)
            for leaf in make().values()
        ]
        sum(leaf.sin().sum() for leaf in leaves).backward()
        assert torch.equal(t.grad, t_ref.grad)

    @pytest.mark.parametrize("call", list(_SHARED_EXPANSION_CALLS))
    def test_mask_expanded_per_leaf_when_compiling(self, call):
        # #3609: under torch.compile each leaf keeps its own expansion, so
        # that the traced code is the one from before the shared expansion
        td_call, leaf_call = self._SHARED_EXPANSION_CALLS[call]
        td = TensorDict(
            {f"a{i}": torch.randn(4, 3) for i in range(4)}
            | {f"b{i}": torch.randn(4, 1) for i in range(4)},
            batch_size=[4],
        )
        other = td + 1
        mask = torch.tensor([True, False, True, False])
        t = torch.tensor([0.0, 0.5, 1.0, 2.0])
        expected = {
            key: leaf_call(td[key].clone(), other[key], mask, t) for key in td.keys()
        }
        with (
            self._expand_as_right_calls() as calls,
            mock.patch("tensordict.utils.is_compiling", return_value=True),
        ):
            result = td_call(td, other, mask, t)
        assert calls.call_count == 8
        assert list(result.keys()) == list(expected)
        for key, value in expected.items():
            assert result[key].dtype == value.dtype
            assert torch.equal(result[key], value), key

    @pytest.mark.parametrize("call", list(_SHARED_EXPANSION_CALLS))
    def test_shared_expansion_symbolic_shapes(self, call):
        # #3609: traced with symbolic sizes outside torch.compile, the shape of
        # a leaf does not hash, and each leaf gets its own expansion, as before
        td_call, leaf_call = self._SHARED_EXPANSION_CALLS[call]

        def fn(a, b, c, mask, t):
            td = TensorDict(a=a, b=b, c=c, batch_size=a.shape[:1])
            result = td_call(td, td + 1, mask, t)
            return result["a"], result["b"], result["c"]

        def make():
            return (
                torch.arange(12.0).reshape(4, 3),
                torch.arange(12.0).reshape(4, 3) + 1,
                torch.arange(4.0).reshape(4, 1),
                torch.tensor([True, False, True, False]),
                torch.tensor([0.0, 0.5, 1.0, 2.0]),
            )

        with self._expand_as_right_calls() as calls:
            traced = make_fx(fn, tracing_mode="symbolic")(*make())
        assert calls.call_count == 3
        *leaves, mask, t = make()
        expected = [leaf_call(x.clone(), x + 1, mask, t) for x in leaves]
        for value, value_expected in zip(traced(*make()), expected, strict=True):
            assert value.dtype == value_expected.dtype
            assert torch.equal(value, value_expected)

    def test_apply_out_batch_size_list(self):
        # a batch_size list equal to out.batch_size is accepted
        td = TensorDict(a=torch.ones(3), b={"c": torch.ones(3, 2)}, batch_size=[3])
        out = td.clone()
        assert td.apply(lambda x: x * 2, batch_size=[3], out=out) is out
        assert_allclose_td(out, td * 2)

    def test_apply_inplace_frees_results(self):
        td = TensorDict(a=torch.ones(3), b={"c": torch.ones(3), "d": torch.ones(3)})
        refs = []

        def fn(x):
            assert all(r() is None for r in refs)
            refs.append(weakref.ref(y := x + 1))
            return y

        td.apply(fn, inplace=True)
        assert len(refs) == 3

    @pytest.mark.parametrize("nested_keys", [False, True])
    def test_named_apply_out(self, nested_keys):
        # named_apply writes into out= and returns it, as apply does
        td = TensorDict(a=torch.zeros(3), b={"c": torch.zeros(3, 2)}, batch_size=[3])
        out = td.apply(lambda x: torch.full_like(x, 7.0))
        names = []

        def fn(name, x):
            names.append(name)
            return x + 1

        result = td.named_apply(fn, nested_keys=nested_keys, out=out)
        assert result is out
        assert_allclose_td(out, td.apply(lambda x: x + 1))
        assert set(names) == ({"a", ("b", "c")} if nested_keys else {"a", "c"})

    @pytest.mark.parametrize("named", [False, True])
    def test_apply_is_leaf(self, named):
        # is_leaf is a documented keyword of apply and named_apply: it decides
        # which entries fn is called on, here non-tensor data too
        for cls in (TensorDictBase, TensorDict, TensorDictParams):
            meth = getattr(cls, "named_apply" if named else "apply")
            param = inspect.signature(meth).parameters["is_leaf"]
            assert param.kind is inspect.Parameter.KEYWORD_ONLY
            assert param.default is None

        @tensorclass
        class MyClass:
            x: torch.Tensor
            s: str

        td = TensorDict(a=torch.zeros(3), b="a string", batch_size=[3])
        tc = MyClass(x=torch.zeros(3), s="a string", batch_size=[3])
        params = TensorDictParams(
            TensorDict(a=torch.zeros(3), b={"c": torch.zeros(3)}, batch_size=[3])
        )
        cases = [
            (td, None, ["Tensor"]),
            (td, is_leaf_nontensor, ["Tensor", "NonTensorData"]),
            (
                lazy_stack([td[0], td[1]]),
                is_leaf_nontensor,
                ["Tensor", "NonTensorData"] * 2,
            ),
            (tc, is_leaf_nontensor, ["Tensor", "NonTensorData"]),
            (params, lambda cls: True, ["Parameter", "TensorDict"]),
        ]
        seen = []
        for data, is_leaf, expected in cases:
            seen.clear()
            if named:
                data.named_apply(
                    lambda name, x: seen.append(type(x).__name__), is_leaf=is_leaf
                )
            else:
                data.apply(lambda x: seen.append(type(x).__name__), is_leaf=is_leaf)
            assert seen == expected

    def test_apply_unknown_kwargs_warn(self):
        # apply, named_apply and apply_ ignore unknown keywords with a
        # FutureWarning, which raises a TypeError from 0.17 (#2979)
        td = TensorDict(a=torch.zeros(3), b={"c": torch.zeros(3)}, batch_size=[3])
        calls = [
            lambda: td.apply(lambda x: x + 1, batch_sise=[]),
            lambda: td.named_apply(lambda name, x: x + 1, foo=1),
            lambda: td.apply_(lambda x: x + 1, foo=1),
            lambda: lazy_stack([td, td]).apply(lambda x: x + 1, foo=1),
        ]
        for call in calls:
            with pytest.warns(FutureWarning, match="Starting with TensorDict 0.17"):
                result = call()
            assert result.batch_size[-1:] == torch.Size([3])
        # keywords that apply passes to its implementation stay silent
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            td.apply(lambda x: x + 1)
            td.apply(lambda x: x + 1, call_on_unbatched=True)
            out = td.apply(lambda name, x: x, named=True, nested_keys=True)
            td.named_apply(lambda name, x: x, prefix=())
            td.apply_(lambda x: x, default=0)
            # keywords that apply passes itself raise, without a warning
            with pytest.raises(TypeError, match="multiple values"):
                td.apply(lambda x: x, checked=True)
            with pytest.raises(TypeError, match="multiple values"):
                td.named_apply(lambda name, x: x, named=True)
        assert_allclose_td(out, td)

    def test_apply_out_batch_size_list_multithread(self):
        td = TensorDict(a=torch.ones(3), b=torch.ones(3, 2), batch_size=[3])
        out = td.clone()
        result = td._fast_apply(lambda x: x * 2, batch_size=[3], out=out, num_threads=2)
        assert result is out
        assert_allclose_td(out, td * 2)

    @pytest.mark.parametrize(
        "named,nested_keys", [[False, False], [True, False], [True, True]]
    )
    @pytest.mark.parametrize("filter_empty", [False, True, None])
    @pytest.mark.parametrize("drop", [False, True])
    @pytest.mark.parametrize("mixed", [False, True])
    def test_fast_apply_dense_tree(
        self, named, nested_keys, filter_empty, drop, mixed, monkeypatch
    ):
        # A tree of TensorDict nodes and tensors is rebuilt without the
        # generic _apply_nest walker, with the same result. Other entries
        # (here a NonTensorData and a lazy stack) take _apply_nest.
        b = TensorDict(
            c=torch.ones(3, 2), d={"e": torch.ones(3, 2, 1)}, batch_size=[3, 2]
        )
        td = TensorDict(a=torch.zeros(3), b=b, empty={}, batch_size=[3], device="cpu")
        if mixed:
            td["b", "s"] = NonTensorData("s", batch_size=[3, 2])
            td["b", "l"] = lazy_stack(
                [TensorDict(f=torch.ones(2, 4), batch_size=[2], device="cpu")] * 3
            )
            assert type(td["b", "l"]) is LazyStackedTensorDict
        td.lock_()
        calls = []

        def fn(*args):
            calls.append(args[:-1])
            return None if drop else args[-1] + 1

        kwargs = {
            "named": named,
            "nested_keys": nested_keys,
            "filter_empty": filter_empty,
            "propagate_lock": True,
        }
        # checked=False takes _apply_nest
        expected = td._fast_apply(fn, checked=False, **kwargs)
        expected_calls, calls[:] = list(calls), []
        neg, mul, add = -td, td * 2, td + td

        prefixes = []

        def record(cls):
            apply_nest = cls._apply_nest

            def record_apply_nest(self, *args, **kwargs):
                prefixes.append(kwargs.get("prefix", ()))
                return apply_nest(self, *args, **kwargs)

            monkeypatch.setattr(cls, "_apply_nest", record_apply_nest)

        record(TensorDictBase)
        record(LazyStackedTensorDict)
        result = td._fast_apply(fn, **kwargs)
        assert calls == expected_calls
        if expected is None:
            assert result is None
            result = expected = td.empty()
        results = [(result, expected), (-td, neg), (td * 2, mul), (td + td, add)]
        # Of the recorded _apply_nest copies (TensorDictBase and lazy stacks),
        # only the lazy stack's ran; the NonTensorData takes its own copy,
        # which is not recorded.
        assert bool(prefixes) is mixed
        assert all(prefix[:2] == ("b", "l") for prefix in prefixes)
        for res, exp in results:
            assert list(res.keys(True)) == list(exp.keys(True))
            nodes = [k for k in res.keys(True) if is_tensor_collection(res[k])]
            for r, e in [(res, exp)] + [(res[k], exp[k]) for k in nodes]:
                assert type(r) is type(e)
                assert r.batch_size == e.batch_size
                assert r.device == e.device
                assert r.names == e.names
                assert r.is_locked == e.is_locked
            assert_allclose_td(res, exp)

    @staticmethod
    def _apply_nested(batch=3):
        return TensorDict(
            a=torch.randn(batch, 2),
            b=torch.randint(5, (batch,)),
            n={"c": torch.randn(batch, 2, 2), "d": {"e": torch.randn(batch)}},
            z=torch.randn(batch, 1),
            batch_size=[batch],
        )

    # The tensordicts and functions of the equivalence test of public apply
    # (#3460): the dense ones take _dense_apply, the others _apply_nest.
    _APPLY_DENSE_TDS = {
        "nested": lambda: TestGeneric._apply_nested(),
        "empty": lambda: TensorDict(batch_size=[3]),
        "empty sub": lambda: TensorDict(n=TensorDict(batch_size=[3]), batch_size=[3]),
        "0-d": lambda: TensorDict(
            a=torch.randn(2), b=torch.randn(()), n={"c": torch.randn(3)}
        ),
        "device": lambda: TensorDict(
            a=torch.randn(3, 2), n={"c": torch.randn(3)}, batch_size=[3], device="cpu"
        ),
        "names": lambda: TensorDict(
            a=torch.randn(3, 2),
            n={"c": torch.randn(3, 2)},
            batch_size=[3, 2],
            names=["x", "y"],
        ),
        "named sub": lambda: TensorDict(
            a=torch.randn(3, 2),
            n=TensorDict(c=torch.randn(3, 2), batch_size=[3, 2], names=["x", "y"]),
            m={"d": torch.randn(3, 2)},
            batch_size=[3, 2],
        ),
        "deep named sub": lambda: TensorDict(
            m={"d": torch.randn(3, 2)},
            n={
                "o": TensorDict(
                    c=torch.randn(3, 2), batch_size=[3, 2], names=["x", "y"]
                )
            },
            p={"e": torch.randn(3, 2)},
            batch_size=[3],
        ),
        "locked": lambda: TestGeneric._apply_nested().lock_(),
        "non-tensor": lambda: TensorDict(
            a=torch.randn(3),
            s=NonTensorData("x", batch_size=[3]),
            n={"t": "y", "b": torch.randn(3)},
            batch_size=[3],
        ),
        "non-tensor stack": lambda: TensorDict(
            a=torch.randn(3), s=NonTensorStack("a", "b", "c"), batch_size=[3]
        ),
        "unbatched": lambda: TensorDict(
            a=torch.randn(3),
            u=tensordict.UnbatchedTensor(torch.randn(5)),
            batch_size=[3],
        ),
        "lazy stack entry": lambda: TensorDict(
            a=torch.randn(3),
            l=lazy_stack([TensorDict(x=torch.randn(2), batch_size=[2])] * 3),
            batch_size=[3],
        ),
        "tensorclass entry": lambda: TensorDict(
            a=torch.randn(3),
            t=TestGeneric._PlanTC(
                a=torch.randn(3, 2), b=torch.randn(3), batch_size=[3]
            ),
            batch_size=[3],
        ),
        "parameter": lambda: TensorDict(
            a=nn.Parameter(torch.randn(3)), n={"b": torch.randn(3, 2)}, batch_size=[3]
        ),
        "grad": lambda: TensorDict(
            a=torch.randn(3, 2, requires_grad=True) * 1, batch_size=[3]
        ),
        "longer sub batch": lambda: TensorDict(
            a=torch.randn(3, 4),
            n=TensorDict(c=torch.randn(3, 4), batch_size=[3, 4]),
            batch_size=[3],
        ),
        "view": lambda: TestGeneric._apply_nested(5)[1:4],
        "jagged": lambda: TensorDict(
            a=torch.nested.nested_tensor(
                [torch.randn(2), torch.randn(3)], layout=torch.jagged
            ),
            batch_size=[2],
        ),
        "strided nested": lambda: TensorDict(
            a=torch.nested.nested_tensor([torch.randn(2), torch.randn(3)]),
            batch_size=[2],
        ),
        # fn may give the result of a sub-td dim names, which go to the parent
        "sub only": lambda: TensorDict(n={"c": torch.randn(3, 2)}, batch_size=[3]),
        "leaf first": lambda: TensorDict(
            a=torch.randn(3), n={"c": torch.randn(3, 2)}, batch_size=[3]
        ),
    }

    _APPLY_DENSE_FNS = {
        "x2": lambda x: x * 2,
        "identity": lambda x: x,
        "none some": lambda x: None if x.ndim == 2 else x + 1,
        "none all": lambda x: None,
        "flatten": lambda x: x.reshape(-1),
        "unsqueeze 0": lambda x: x.unsqueeze(0),
        "unsqueeze -1": lambda x: x.unsqueeze(-1),
        "float": lambda x: 1.0,
        "int": lambda x: 3,
        "parameter": lambda x: nn.Parameter(x.float().clone()),
        "td": lambda x: TensorDict(q=x, batch_size=x.shape[:1]),
        "td no batch": lambda x: TensorDict(q=x),
        "dict": lambda x: {"q": x},
        "meta": lambda x: torch.empty_like(x, device="meta"),
        "str": lambda x: "s",
        "list": lambda x: [1, 2],
        "nested tensor": lambda x: (
            torch.nested.nested_tensor(
                [x.flatten()[:1], x.flatten()[:2]], layout=torch.jagged
            )
            if x.numel() >= 2
            else x
        ),
        "unbatched": lambda x: tensordict.UnbatchedTensor(x.flatten()),
        "non-tensor": lambda x: NonTensorData("v", batch_size=x.shape[:1]),
        "named td": lambda x: (
            TensorDict(q=x, batch_size=x.shape[:1], names=["w"]) if x.ndim else x
        ),
        "named td for 1-d": lambda x: (
            TensorDict(q=x, batch_size=x.shape[:1], names=["w"]) if x.ndim == 1 else x
        ),
        "double": lambda x: x.to(torch.float64),
        "raise on third": None,
    }

    _APPLY_DENSE_KWARGS = [
        {},
        {"filter_empty": True},
        {"filter_empty": False},
        {"device": "cpu"},
        {"device": None},
        {"device": "meta"},
        {"device": torch.device("meta")},
        {"device": "foo"},
        {"propagate_lock": True},
        {"is_leaf": is_leaf_nontensor},
        {"is_leaf": _NESTED_TENSORS_AS_LISTS},
        {"call_on_nested": True},
        {"batch_size": [3]},
        {"names": None},
    ]

    @staticmethod
    def _apply_describe(x, ptrs):
        # type, keys and their order, batch size, device, lock, names, and for
        # each tensor its dtype, device, shape, values, storage and grad_fn
        if is_non_tensor(x):
            return type(x).__name__, x.batch_size, repr(x.tolist())
        if is_tensor_collection(x):
            desc = (
                type(x).__name__,
                x.batch_size,
                x.device,
                x.is_locked,
                x.names if x._has_names() else None,
            )
            if isinstance(x, LazyStackedTensorDict):
                members = x.tensordicts
                return desc + (
                    x.stack_dim,
                    [TestGeneric._apply_describe(td, ptrs) for td in members],
                )
            src = x._tensordict if is_tensorclass(x) else x
            return desc + (
                [
                    (key, TestGeneric._apply_describe(value, ptrs))
                    for key, value in src.items()
                ],
            )
        if isinstance(x, torch.Tensor):
            desc = (type(x).__name__, x.dtype, x.device, x.requires_grad)
            if x.device.type == "meta":
                return desc + (x.is_nested or x.shape,)
            if x.is_nested:
                return desc + ([t.tolist() for t in x.unbind()],)
            return desc + (
                x.shape,
                x.stride(),
                x.tolist(),
                x.untyped_storage().data_ptr() in ptrs,
                type(x.grad_fn).__name__,
            )
        return repr(x)

    @staticmethod
    def _apply_outcome(td_case, fn_case, kwargs):
        torch.manual_seed(0)
        td = TestGeneric._APPLY_DENSE_TDS[td_case]()
        # Keep the leaves alive until the result is described: the leaves of a
        # lazy stack entry are temporaries, whose freed storage the result
        # could reuse
        leaves = [
            leaf
            for leaf in td.values(True, True, is_leaf=is_leaf_nontensor)
            if isinstance(leaf, torch.Tensor) and not leaf.is_nested
        ]
        ptrs = {leaf.untyped_storage().data_ptr() for leaf in leaves}
        calls = []
        fn0 = TestGeneric._APPLY_DENSE_FNS[fn_case]

        def fn(x):
            nested = getattr(x, "is_nested", False)
            calls.append((type(x).__name__, nested or getattr(x, "shape", None)))
            if fn0 is None:
                if len(calls) == 3:
                    raise ValueError("third call")
                return x
            return fn0(x)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                result = td.apply(fn, **kwargs)
            except Exception as err:
                # the size of a jagged dim is a symbol numbered at each call
                outcome = (type(err), re.sub(r"\bj\d+", "j", str(err)))
            else:
                outcome = TestGeneric._apply_describe(result, ptrs)
        del leaves
        return (
            outcome,
            calls,
            TestGeneric._apply_describe(td, ()),
            [(w.category, str(w.message)) for w in caught],
        )

    @pytest.mark.parametrize("td_case", list(_APPLY_DENSE_TDS))
    def test_apply_dense_path_matches_general(self, td_case, monkeypatch):
        # #3460: apply on a TensorDict without dim names takes _dense_apply,
        # with the results, errors, warnings and fn calls of _apply_nest, the
        # route that _is_dense_node gates.
        cases = [
            (fn_case, kwargs)
            for fn_case in self._APPLY_DENSE_FNS
            for kwargs in self._APPLY_DENSE_KWARGS
        ]
        fast = [self._apply_outcome(td_case, *case) for case in cases]
        monkeypatch.setattr(TensorDict, "_is_dense_node", lambda self: False)
        general = [self._apply_outcome(td_case, *case) for case in cases]
        for case, outcome, expected in zip(cases, fast, general):
            assert outcome == expected, case

    def test_apply_dense_path(self, monkeypatch):
        # #3460: public apply on a tree of TensorDicts without dim names builds
        # the result with _dense_apply, not with _apply_nest.
        def apply_nest(self, *args, **kwargs):
            raise AssertionError("_apply_nest was called")

        monkeypatch.setattr(TensorDictBase, "_apply_nest", apply_nest)
        td = self._apply_nested().lock_()
        result = td.apply(lambda x: x * 2, propagate_lock=True)
        assert result.is_locked
        assert_allclose_td(result, td.clone() * 2)
        assert td.apply(lambda x: None if x.ndim == 2 else x, filter_empty=True)[
            "n", "d"
        ].batch_size == torch.Size([3])
        result = td.apply(lambda x: x.to("meta"), device=torch.device("meta"))
        assert result["n", "d", "e"].device == torch.device("meta")

    def test_apply_dense_path_validates(self):
        # #3460: on the dense path of apply, the results of fn are validated as
        # before: names of a named child, Parameters, device moves, shape
        # errors, and an error stops the walk at the leaf that raised.
        td = self._APPLY_DENSE_TDS["named sub"]()
        assert td.apply(lambda x: x + 1).names == ["x", "y"]
        td = self._apply_nested()
        result = td.apply(lambda x: nn.Parameter(x.float()))
        assert type(result["a"]) is nn.Parameter
        assert type(result["n", "d", "e"]) is nn.Parameter
        td = self._APPLY_DENSE_TDS["device"]()
        result = td.apply(lambda x: x + 1, device="meta")
        assert result["a"].device == result["n", "c"].device == torch.device("meta")
        msg = r"value.shape=torch.Size\(\[6\]\) for key 'a'"
        with pytest.raises(RuntimeError, match=msg):
            self._apply_nested().apply(lambda x: x.reshape(-1))
        calls = []

        def fn(x):
            calls.append(x)
            if len(calls) == 3:
                raise ValueError("third call")
            return x

        with pytest.raises(ValueError, match="third call"):
            self._apply_nested().apply(fn)
        assert len(calls) == 3
        # a device given as a string is parsed only when a result is built
        calls.clear()
        assert self._apply_nested().apply(calls.append, device="foo") is None
        assert len(calls) == len(self._apply_nested().keys(True, True))

    _SHAPE_OPS = {
        "unsqueeze": lambda td: td.unsqueeze(0),
        "squeeze": lambda td: td.squeeze(1),
        "squeeze all": lambda td: td.squeeze(),
        "expand": lambda td: td.expand(2, *td.batch_size),
        "reshape": lambda td: td.reshape(-1, 1, 1),
        "view": lambda td: td.view(-1, 1, 1),
        "permute": lambda td: td.permute(1, 0),
        "transpose": lambda td: td.transpose(0, 1),
        "flatten": lambda td: td.flatten(0, 1),
        "unflatten": lambda td: td.unflatten(0, (-1, 1)),
        "sum dim": lambda td: td.sum(0),
        "sum": lambda td: td.sum(),
        "sum keepdim": lambda td: td.sum(0, keepdim=True),
        "mean dim": lambda td: td.float().mean(0),
        "new_zeros": lambda td: td.new_zeros(2, 0, device="cpu"),
    }

    @pytest.mark.parametrize("td_case", list(_APPLY_DENSE_TDS))
    def test_shape_ops_and_reductions_match_general_path(self, td_case, monkeypatch):
        # #3635: shape ops and reductions of a TensorDict take
        # _dense_apply_entries, with the results, errors, and warnings of
        # _apply_nest.
        def outcome(op):
            torch.manual_seed(0)
            td = self._APPLY_DENSE_TDS[td_case]()
            if td.batch_dims == 1:
                lock = td.is_locked
                td = td.unsqueeze(1)
                td = td.lock_() if lock else td
            leaves = [
                leaf
                for leaf in td.values(True, True, is_leaf=is_leaf_nontensor)
                if isinstance(leaf, torch.Tensor) and not leaf.is_nested
            ]
            ptrs = {leaf.untyped_storage().data_ptr() for leaf in leaves}
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    result = self._apply_describe(self._SHAPE_OPS[op](td), ptrs)
                except Exception as err:
                    # the size of a jagged dim is a symbol numbered at each call
                    result = (type(err), re.sub(r"\bj\d+", "j", str(err)))
            return result, [(w.category, str(w.message)) for w in caught]

        fast = {op: outcome(op) for op in self._SHAPE_OPS}
        # as in a frame that Dynamo runs: _fast_apply takes _apply_nest
        monkeypatch.setattr(tensordict.base, "_get_eval_frame_callback", None)
        for op, result in fast.items():
            assert result == outcome(op), op

    @pytest.mark.parametrize("op", _SHAPE_OPS)
    def test_shape_ops_and_reductions_dense_path(self, op, monkeypatch):
        # #3635: they build the result directly, not with _apply_nest
        td = self._apply_nested().unsqueeze(1).lock_()
        expected = self._SHAPE_OPS[op](td)

        def apply_nest(self, *args, **kwargs):
            raise AssertionError("_apply_nest was called")

        monkeypatch.setattr(TensorDictBase, "_apply_nest", apply_nest)
        result = self._SHAPE_OPS[op](td)
        assert_allclose_td(result, expected)
        assert result.is_locked is expected.is_locked

    def test_shape_ops_and_reductions_of_subclass_write_through_hooks(self):
        # #3635: a subclass keeps the general path, which writes each entry
        # with _set_str, also when a plain TensorDict holds it
        class Hooked(TensorDict):
            def _set_str(self, key, value, **kwargs):
                writes.append(key)
                return super()._set_str(key, value, **kwargs)

        writes = []
        td = Hooked(a=torch.ones(3), batch_size=[3])
        td = TensorDict(h=td, b=torch.ones(3), batch_size=[3])
        for op in ("unsqueeze", "expand", "reshape", "view", "unflatten", "sum dim"):
            writes.clear()
            result = self._SHAPE_OPS[op](td)
            assert writes == ["a"], op
            assert type(result["h"]) is Hooked, op

    def test_norm_out(self):
        td = TensorDict(a=torch.ones(3), b={"c": torch.ones(3, 2)}, batch_size=[3])
        out = td.norm().zero_()
        assert td.norm(out=out) is out
        assert_allclose_td(out, td.norm())

    @pytest.mark.parametrize("position", range(3))
    def test_norm_some_on_meta(self, position):
        # #4135: with one tensor on meta, the norms of all the others were
        # uninitialized memory
        keys = ["a", ("b", "c"), ("b", "d", "e")]
        td = TensorDict(batch_size=[2])
        for i, key in enumerate(keys):
            td[key] = torch.full((2, 2), i + 1.5)
        td[keys[position]] = torch.ones(2, 2, device="meta")
        for dtype in (None, torch.float64):
            norms = td.norm(dtype=dtype)
            for i, key in enumerate(keys):
                assert norms[key].shape == ()
                assert norms[key].dtype is (dtype or torch.float32)
                if i == position:
                    assert norms[key].is_meta
                else:
                    assert norms[key].item() == 2 * (i + 1.5)

    @pytest.mark.parametrize("device", ["cpu", "meta"])
    def test_norm_one_torch_call(self, device):
        # #4135: one call for all the tensors, unless only some are on meta
        td = TensorDict(a=torch.ones(3, device=device), b={"c": torch.ones(2)})
        td["b", "c"] = td["b", "c"].to(device)
        with mock.patch.object(
            torch, "_foreach_norm", wraps=torch._foreach_norm
        ) as foreach_norm:
            norms = td.norm()
        assert foreach_norm.call_count == 1
        assert norms["a"].device.type == norms["b", "c"].device.type == device

    def test_zero_grad_module(self):
        x = torch.randn(3, 3)
        linear = nn.Linear(3, 4)
        y = linear(x)
        y.sum().backward()
        p = TensorDict.from_module(linear).lock_()
        assert not p.grad.is_empty()
        linear.zero_grad(set_to_none=True)
        assert p.grad is None
        assert linear.weight.grad is None

    def test_contiguous_canonical(self):
        # Leaf with a size-1 dim and a non-canonical stride: torch reports
        # is_contiguous() == True even though the strides don't match the
        # C-row-major layout for the shape.
        non_canonical = torch.empty_strided((1, 4, 5), (5, 5, 1))
        non_canonical.copy_(torch.arange(20).view(1, 4, 5))
        assert non_canonical.is_contiguous()
        assert tuple(non_canonical.stride()) != (20, 5, 1)
        canonical = torch.randn(2, 3, 4)
        assert tuple(canonical.stride()) == (12, 4, 1)
        nested_leaf = torch.empty_strided((1, 4, 5), (5, 5, 1))
        nested_leaf.copy_(torch.arange(20).view(1, 4, 5))

        td = TensorDict(
            {
                "non_canonical": non_canonical,
                "canonical": canonical,
                "nested": TensorDict({"leaf": nested_leaf}, batch_size=[]),
            },
            batch_size=[],
        )

        # canonical=False (default) keeps the historical no-copy behaviour
        # for tensors that already pass is_contiguous().
        td_default = td.contiguous()
        assert td_default["non_canonical"].data_ptr() == non_canonical.data_ptr()
        assert tuple(td_default["non_canonical"].stride()) == (5, 5, 1)
        assert td_default["canonical"].data_ptr() == canonical.data_ptr()
        assert td_default["nested", "leaf"].data_ptr() == nested_leaf.data_ptr()

        # canonical=True materialises the leaf whose strides do not match
        # the canonical layout and leaves already-canonical tensors alone.
        td_canon = td.contiguous(canonical=True)
        assert tuple(td_canon["non_canonical"].stride()) == (20, 5, 1)
        assert td_canon["non_canonical"].data_ptr() != non_canonical.data_ptr()
        torch.testing.assert_close(td_canon["non_canonical"], non_canonical)
        assert td_canon["canonical"].data_ptr() == canonical.data_ptr()
        # Nested TensorDict leaf is also canonicalised.
        assert tuple(td_canon["nested", "leaf"].stride()) == (20, 5, 1)
        assert td_canon["nested", "leaf"].data_ptr() != nested_leaf.data_ptr()
        torch.testing.assert_close(td_canon["nested", "leaf"], nested_leaf)
        # Batch size / device / structure are preserved.
        assert td_canon.batch_size == td.batch_size
        assert td_canon.device == td.device
        assert set(td_canon.keys()) == set(td.keys())

    def test_pad_nontensor(self):
        td = TensorDict(
            {
                "x": torch.arange(3).unsqueeze(-1),
                "instr": NonTensorStack("a", "b", "c"),
            },
            batch_size=[3],
        )
        padded = pad(td, [0, 2])
        assert isinstance(padded.get("instr"), NonTensorStack)
        assert padded.get("instr").batch_size == torch.Size([5])
        assert padded.get("instr").tolist() == ["a", "b", "c", None, None]
        assert padded["x"].squeeze(-1).tolist() == [0, 1, 2, 0, 0]
        # left + right pad
        assert pad(td, [1, 1]).get("instr").tolist() == [None, "a", "b", "c", None]
        # negative pad crops
        assert pad(td, [-1, 1]).get("instr").tolist() == ["b", "c", None]

    def test_pad_nontensor_2dim(self):
        instr = torch.stack(
            [NonTensorStack(*[f"{i}{j}" for j in range(2)]) for i in range(3)]
        )
        td = TensorDict({"instr": instr, "x": torch.ones(3, 2)}, batch_size=[3, 2])
        padded = pad(td, [0, 1, 1, 0])
        assert padded.batch_size == torch.Size([4, 3])
        assert padded.get("instr").tolist() == [
            [None, "00", "01"],
            [None, "10", "11"],
            [None, "20", "21"],
            [None, None, None],
        ]

    def test_pad_nontensor_broadcast_data(self):
        td = TensorDict(
            {"meta": NonTensorData("m", batch_size=[3]), "x": torch.ones(3)},
            batch_size=[3],
        )
        padded = pad(td, [0, 2])
        assert padded.get("meta").tolist() == ["m", "m", "m", None, None]

    def test_pad_nontensor_inplace(self):
        td = TensorDict(
            {
                "x": torch.arange(3).float(),
                "instr": NonTensorStack("a", "b", "c"),
            },
            batch_size=[3],
        )
        instr = td.get("instr")
        out = pad(td, [0, 2], inplace=True)
        assert out is td
        # NonTensorStack entries are padded in place: identity preserved.
        assert out.get("instr") is instr
        assert out.get("instr").tolist() == ["a", "b", "c", None, None]
        assert out["x"].tolist() == [0.0, 1.0, 2.0, 0.0, 0.0]

    def test_pad_nontensor_top_level(self):
        stack = NonTensorStack("a", "b")
        padded = pad(stack, [1, 1])
        assert isinstance(padded, NonTensorStack)
        assert padded.tolist() == [None, "a", "b", None]
        # inplace preserves the stack's identity
        out = pad(stack, [0, 1], inplace=True)
        assert out is stack
        assert stack.tolist() == ["a", "b", None]
        # NonTensorData cannot be padded in place (it must become a stack)
        with pytest.raises(RuntimeError, match="cannot preserve the identity"):
            pad(NonTensorData("a", batch_size=[2]), [0, 1], inplace=True)

    def test_pad_nontensor_safe(self):
        td = TensorDict({"instr": NonTensorStack("a", "b", "c")}, batch_size=[3])
        with pytest.raises(RuntimeError, match="negative output size"):
            pad(td, [-4, 0])

    def test_pad_nontensor_lazy_stack(self):
        def _make():
            return lazy_stack(
                [
                    TensorDict(
                        {
                            "x": torch.ones(4) * i,
                            "instr": NonTensorStack(*[f"{i}{j}" for j in range(4)]),
                        },
                        batch_size=[4],
                    )
                    for i in range(2)
                ],
                dim=0,
            )

        expected = [
            ["00", "01", "02", "03", None, None],
            ["10", "11", "12", "13", None, None],
            [None] * 6,
        ]
        # Padding along both the stack dim and the constituent dim keeps
        # non-tensor values for the valid positions; new slots hold None.
        padded = pad(_make(), [0, 1, 0, 2], value=9.0)
        assert padded.get("instr").tolist() == expected
        lst = _make()
        out = pad(lst, [0, 1, 0, 2], value=9.0, inplace=True)
        assert out is lst
        assert out.get("instr").tolist() == expected

    @staticmethod
    def _named_nontensor_stack(stack_dim, names):
        stack = NonTensorStack(
            *[
                NonTensorStack(NonTensorData(f"{i}0"), NonTensorData(f"{i}1"))
                for i in range(3)
            ],
            stack_dim=stack_dim,
        )
        if names is not None:
            stack.names = names
        return stack

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize(
        "pad_size", [[0, 1, 0, 0], [0, 0, 0, 1], [1, 0, -1, 0], [-1, 0, 1, 0]]
    )
    @pytest.mark.parametrize("names", [["x", "y"], ["x", None], [None, "y"]])
    def test_pad_nontensor_stack_inplace_names(self, stack_dim, pad_size, names):
        # #2187: an in-place pad of a named NonTensorStack dropped some of its
        # names, or left .names raising, unlike a dense tensordict
        stack = self._named_nontensor_stack(stack_dim, names)
        expected = pad(self._named_nontensor_stack(stack_dim, None), pad_size)
        out = pad(stack, pad_size, inplace=True)
        assert out is stack
        assert stack.names == names
        assert stack.batch_size == expected.batch_size
        assert stack.tolist() == expected.tolist()

    def test_pad_nontensor_stack_inplace_names_nested(self):
        # #2187: the same for a NonTensorStack in a tensordict padded in place
        td = TensorDict(
            instr=self._named_nontensor_stack(0, None),
            batch_size=[3, 2],
            names=["x", "y"],
        )
        instr = td.get("instr")
        pad(td, [0, 1, 0, 1], inplace=True)
        assert td.get("instr") is instr
        assert td.names == ["x", "y"]
        assert instr.names == ["x", "y"]
        assert instr.tolist() == [
            ["00", "01", None],
            ["10", "11", None],
            ["20", "21", None],
            [None, None, None],
        ]

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_pad_nontensor_stack_names_unchanged(self, stack_dim):
        # #2187 changes only the names of a named stack padded in place: an
        # unnamed stack stays unnamed, and an out-of-place pad leaves the
        # input as it is
        stack = self._named_nontensor_stack(stack_dim, None)
        pad(stack, [0, 1, 0, 1], inplace=True)
        assert stack.names == [None, None]
        assert stack.batch_size == ((4, 3) if stack_dim == 0 else (3, 4))
        stack = self._named_nontensor_stack(stack_dim, ["x", "y"])
        before = stack.tolist()
        padded = pad(stack, [0, 0, 0, 1])
        assert padded is not stack
        assert stack.names == ["x", "y"]
        assert stack.tolist() == before
        assert padded.tolist() == [row + [None] for row in before]

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_pad_nontensor_stack_inplace_names_locked(self, stack_dim):
        # #2187: a locked stack read its cached names while locked, but its
        # members lost theirs
        stack = self._named_nontensor_stack(stack_dim, ["x", "y"])
        stack.lock_()
        pad(stack, [0, 1, 0, 1], inplace=True)
        assert stack.is_locked
        stack.unlock_()
        assert stack.names == ["x", "y"]

    @staticmethod
    def _nontensor_stack_names_taken():
        # a 3-D stack whose stack dim name is also used by its members, which
        # is deprecated but still accepted
        mids = [
            NonTensorStack(
                *[
                    NonTensorData(f"{i}{j}", batch_size=[2], names=["z"])
                    for j in range(3)
                ],
                stack_dim_name="x",
            )
            for i in range(2)
        ]
        with pytest.warns(FutureWarning, match="is also the name of a dim"):
            return NonTensorStack(*mids, stack_dim_name="x")

    def test_pad_nontensor_stack_inplace_names_taken(self):
        # #2187: on a stack whose stack dim name is also used by its members,
        # an in-place pad of the stack dim left .names raising
        stack = self._nontensor_stack_names_taken()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pad(stack, [0, 1], inplace=True)
        assert stack.batch_size == (3, 3, 2)
        assert stack.names == ["x", "x", "z"]
        members = [
            NonTensorStack(NonTensorData(f"{i}0"), NonTensorData(f"{i}1"))
            for i in range(3)
        ]
        for member in members:
            member.names = ["x"]
        stack = NonTensorStack(*members, stack_dim_name="x")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pad(stack, [0, 1, 0, 1], inplace=True)
        assert stack.names == ["x", "x"]

    def test_pad_nontensor_stack_inplace_names_taken_unchanged(self):
        # #2187 changes nothing where the names are already right: the inner
        # pad returns with the same names and the same single warning
        stack = self._nontensor_stack_names_taken()
        with pytest.warns(FutureWarning, match="is also the name of a dim") as record:
            pad(stack, [0, 0, 0, 1], inplace=True)
        assert len(record) == 1
        assert stack.batch_size == (2, 4, 2)
        assert stack.names == ["x", "x", "z"]

    def test_pad_nontensor_stack_inplace_names_member_dup_unchanged(self):
        # #2187 leaves alone a stack whose members use a name twice (their
        # stack dim name is also their leaves' name, which is deprecated):
        # the in-place pad adds no warning and keeps the values. Its names
        # are not checked: they are still wrong, as before this fix
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mids = [
                NonTensorStack(
                    *[
                        NonTensorData(f"{i}{j}", batch_size=[2], names=["z"])
                        for j in range(3)
                    ],
                    stack_dim_name="z",
                )
                for i in range(2)
            ]
            stack = NonTensorStack(*mids, stack_dim_name="x")
        assert stack.names == ["x", "z", "z"]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pad(stack, [1, 0, 1, 0, 1, 0], inplace=True)
        assert stack.batch_size == (3, 4, 3)
        assert stack[1:, 1:, 1:].tolist() == [
            [[f"{i}{j}"] * 2 for j in range(3)] for i in range(2)
        ]


class TestPRClaims:
    """Behaviour that the descriptions of merged PRs promise and no other test covers.

    Each test names the PR whose description makes the claim.
    """

    @staticmethod
    def _collate_samples(kind):
        class Base(TensorClass):
            x: torch.Tensor

        class Child(Base):
            pass

        @tensorclass
        class DecoratedBase:
            x: torch.Tensor

        @tensorclass
        class DecoratedChild(DecoratedBase):
            pass

        if kind == "TensorDictBase":
            return TensorDictBase, [TensorDict(x=torch.zeros(3)) for _ in range(4)]
        if kind == "TensorClass":
            return TensorClass, [Child(x=torch.zeros(3)) for _ in range(4)]
        if kind == "tensorclass_base":
            return Base, [Child(x=torch.zeros(3)) for _ in range(4)]
        return DecoratedBase, [DecoratedChild(x=torch.zeros(3)) for _ in range(4)]

    @pytest.mark.parametrize(
        "kind",
        ["TensorDictBase", "TensorClass", "tensorclass_base", "decorated_base"],
    )
    def test_collate_registration_for_base_class_wins(self, kind, monkeypatch):
        # #3180 says that tensordict's entries in default_collate_fn_map leave
        # a collate function that another library or the user registered in
        # charge. On 0.15.2 a function registered for a base class of the
        # samples ran (#3236).
        default_collate_fn_map = torch.utils.data._utils.collate.default_collate_fn_map
        key, samples = self._collate_samples(kind)

        def mine(batch, *, collate_fn_map=None):
            return "mine"

        monkeypatch.setitem(default_collate_fn_map, key, mine)
        result = torch.utils.data.default_collate(samples)
        assert isinstance(result, str) and result == "mine", (
            f"default_collate skipped the function registered for {key.__name__} "
            f"and returned a {type(result).__name__}"
        )
        loader = torch.utils.data.DataLoader(samples, batch_size=2)  # noqa: TOR401
        result = next(iter(loader))
        assert isinstance(result, str) and result == "mine", (
            f"the default collate_fn of a DataLoader skipped the function "
            f"registered for {key.__name__} and returned a {type(result).__name__}"
        )

    @pytest.mark.parametrize("order", ["tensordict_first", "tensorclass_first"])
    def test_collate_mixed_batch_raises_type_error(self, order):
        # #3180: only batches that raise a TypeError in the default collate
        # change behaviour. A batch that mixes a TensorDict and a tensorclass
        # raised TypeError on 0.15.2 and must still raise one.
        class Sample(TensorClass):
            x: torch.Tensor

        samples = [TensorDict(x=torch.zeros(3)), Sample(x=torch.zeros(3))]
        if order == "tensorclass_first":
            samples.reverse()
        try:
            torch.utils.data.default_collate(samples)
        except TypeError:
            pass
        except Exception as err:
            pytest.fail(
                "default_collate of a batch that mixes a TensorDict and a "
                f"tensorclass raised {type(err).__name__}: {err}, not the "
                "TypeError of 0.15.2"
            )
        else:
            pytest.fail(
                "default_collate of a batch that mixes a TensorDict and a "
                "tensorclass returned without an error"
            )

    @pytest.mark.parametrize(
        "samples",
        [
            [torch.ones(2), torch.zeros(2)],
            [{"a": torch.ones(2), "b": 1}, {"a": torch.zeros(2), "b": 2}],
            [(torch.ones(2), 1.0), (torch.zeros(2), 2.0)],
            [[1, 2], [3, 4]],
            ["a", "b"],
            [np.ones(2), np.zeros(2)],
        ],
        ids=["tensor", "dict", "tuple", "list", "str", "numpy"],
    )
    def test_collate_other_types_unchanged(self, samples):
        # #3180: "Only types that raise TypeError in the default collate today
        # change behaviour." Samples without tensordicts collate as torch's
        # map without tensordict's entries collates them.
        from tensordict.tensorclass import _collate_tensor_collection
        from torch.utils.data._utils.collate import collate, default_collate_fn_map

        torch_map = {
            key: fn
            for key, fn in default_collate_fn_map.items()
            if fn is not _collate_tensor_collection
        }
        expected = collate(samples, collate_fn_map=torch_map)
        result = torch.utils.data.default_collate(samples)
        assert type(result) is type(expected)
        assert str(result) == str(expected)

    @pytest.mark.skipif(not _has_safetensors, reason="safetensors not installed")
    def test_safetensors_newer_metadata_version_raises(self, tmp_path):
        # #3139: "The metadata includes a format version (1), so a later
        # version [...] this loader then raises a clear error instead of
        # loading such a file wrongly."
        from safetensors import safe_open
        from safetensors.torch import save_file

        path = tmp_path / "td.safetensors"
        tensordict.to_safetensors(TensorDict(a=torch.zeros(2)), path)
        with safe_open(path, framework="pt") as file:
            metadata = json.loads(file.metadata()["tensordict"])
        assert metadata["version"] == 1
        metadata["version"] = 2
        save_file(
            {"a": torch.zeros(2)}, path, metadata={"tensordict": json.dumps(metadata)}
        )
        with pytest.raises(ValueError, match="version 2"):
            tensordict.from_safetensors(path)

    @pytest.mark.skipif(not _has_safetensors, reason="safetensors not installed")
    def test_safetensors_unlisted_tensor_raises(self, tmp_path):
        # #3139: "A file with tensordict metadata that also holds tensors the
        # metadata does not list raises a ValueError."
        from safetensors import safe_open
        from safetensors.torch import save_file

        path = tmp_path / "td.safetensors"
        tensordict.to_safetensors(TensorDict(a=torch.zeros(2)), path)
        with safe_open(path, framework="pt") as file:
            metadata = file.metadata()
        save_file({"a": torch.zeros(2), "extra": torch.ones(2)}, path, metadata)
        with pytest.raises(ValueError, match="extra"):
            tensordict.from_safetensors(path)

    @pytest.mark.skipif(not _has_safetensors, reason="safetensors not installed")
    def test_safetensors_default_device_is_none(self, tmp_path):
        # #3139: "The device is not stored. [...] The default loads on CPU and
        # gives a result with no device."
        path = tmp_path / "td.safetensors"
        td = TensorDict(a=torch.zeros(2), b={"c": torch.ones(2)}, device="cpu")
        tensordict.to_safetensors(td, path)
        out = tensordict.from_safetensors(path)
        assert out.device is None
        assert out["b"].device is None
        assert out["a"].device == torch.device("cpu")

    def test_safetensors_missing_package_raises_import_error(
        self, tmp_path, monkeypatch
    ):
        # #3139: "the two functions raise an ImportError if it is missing."
        import tensordict._safetensors as safetensors_module

        monkeypatch.setattr(safetensors_module, "_has_safetensors", False)
        path = tmp_path / "td.safetensors"
        with pytest.raises(ImportError, match="safetensors"):
            tensordict.to_safetensors(TensorDict(a=torch.zeros(2)), path)
        with pytest.raises(ImportError, match="safetensors"):
            tensordict.from_safetensors(path)
        assert not path.exists()

    def test_import_loads_no_optional_dependency(self):
        # #3139: "`import tensordict` works without safetensors"; #3145:
        # "`import tensordict` does not import pyarrow."
        code = (
            "import sys\n"
            "import tensordict\n"
            "print(sorted(m for m in ('safetensors', 'pyarrow') if m in sys.modules))\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "[]", (
            f"import tensordict imported {result.stdout.strip()}"
        )

    def test_memmap_tensorclass_root_has_no_format_entries(self, tmp_path):
        # #3114: "A tensorclass meta.json gets no new entries [...] the root
        # meta.json of a saved tensorclass has no version, and its
        # _tensordict/meta.json has one."
        sample = _ClaimsSample(x=torch.zeros(3), label="a", batch_size=[3])
        sample.memmap(tmp_path)
        root = json.loads((tmp_path / "meta.json").read_text())
        assert "_format_version" not in root
        assert "_class" not in root
        inner = json.loads((tmp_path / "_tensordict" / "meta.json").read_text())
        assert inner["_format_version"] == 1
        assert inner["_class"] == "tensordict:TensorDict"
        loaded = _ClaimsSample.load_memmap(tmp_path)
        assert type(loaded) is _ClaimsSample
        assert loaded.label == "a"
        assert (loaded.x == 0).all()

    @staticmethod
    def _read_tree(path):
        return {p: p.read_bytes() for p in sorted(Path(path).rglob("*")) if p.is_file()}

    def test_append_memmap_rows_not_a_collection_raise_type_error(self, tmpdir):
        # #3142: "Rows that are not a tensor collection raise TypeError", and
        # no file changes.
        TensorDict(a=torch.zeros(3, 2), batch_size=[3]).memmap(tmpdir)
        files = self._read_tree(tmpdir)
        for rows in (torch.ones(2, 2), {"a": torch.ones(2, 2)}):
            with pytest.raises(TypeError):
                tensordict.append_memmap(tmpdir, rows)
        assert self._read_tree(tmpdir) == files
        assert tensordict.load_memmap(tmpdir).batch_size == (3,)

    def test_append_memmap_other_class_raises(self, tmpdir):
        # #3142: the rows must have the class of the save (tensordict or the
        # same tensorclass); a mismatch raises ValueError and no file changes.
        TensorDict(x=torch.zeros(3), label="a", batch_size=[3]).memmap(tmpdir)
        files = self._read_tree(tmpdir)
        with pytest.raises(ValueError):
            tensordict.append_memmap(
                tmpdir, _ClaimsSample(x=torch.ones(2), label="a", batch_size=[2])
            )
        assert self._read_tree(tmpdir) == files

    def test_jagged_index_out_of_range_raises_index_error(self):
        # #3113: "An out-of-range index tensor on a jagged leaf now raises
        # IndexError."
        nt = torch.nested.nested_tensor(
            [torch.zeros(2), torch.zeros(3), torch.zeros(1)], layout=torch.jagged
        )
        td = TensorDict(ids=nt, x=torch.arange(3), batch_size=[3])
        for index in (torch.tensor([0, 5]), torch.tensor([-4]), [3]):
            with pytest.raises(IndexError):
                td[index]

    def test_jagged_chunk_shares_values(self):
        # #3113: "A slice of step 1, split and chunk return views of the
        # values, as for dense tensors."
        nt = torch.nested.nested_tensor(
            [torch.arange(3), torch.arange(5), torch.arange(2), torch.arange(4)],
            layout=torch.jagged,
        )
        td = TensorDict(ids=nt, batch_size=[4])
        storage = nt.values().untyped_storage().data_ptr()
        for piece in td.chunk(2):
            assert piece["ids"].values().untyped_storage().data_ptr() == storage

    def test_group_by_reserves_no_tensorclass_field(self):
        # #3098: group_by "is not a method, so it reserves no tensorclass
        # field name."
        class Sample(TensorClass):
            group_by: torch.Tensor

        sample = Sample(group_by=torch.tensor([1, 0, 1]), batch_size=[3])
        assert (sample.group_by == torch.tensor([1, 0, 1])).all()
        values, groups = group_by(sample, "group_by")
        assert values.tolist() == [0, 1]
        assert all(type(group) is Sample for group in groups)
        assert [group.group_by.tolist() for group in groups] == [[0], [1, 1]]

    def test_to_non_blocking_pin_same_result_for_any_num_threads(self, monkeypatch):
        # #3228: the default num_threads now pins on the calling thread, and
        # "the results do not change": nested batch sizes, names, lazy stacks
        # and non-tensor data come out as with threads.
        if not torch.cuda.is_available():
            monkeypatch.setattr(torch.Tensor, "pin_memory", lambda tensor: tensor)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        td = TensorDict(
            a=torch.arange(6.0).reshape(3, 2),
            nested=TensorDict(b=torch.ones(3, 4, 2), batch_size=[3, 4]),
            lazy=lazy_stack([TensorDict(c=torch.zeros(2)) for _ in range(3)]),
            label="x",
            batch_size=[3],
            names=["time"],
        )
        for num_threads in (None, 0, 2):
            out = td.to(device, non_blocking_pin=True, num_threads=num_threads)
            assert out.batch_size == td.batch_size, num_threads
            assert out.names == td.names, num_threads
            assert out["nested"].batch_size == (3, 4), num_threads
            assert isinstance(out["lazy"], LazyStackedTensorDict), num_threads
            assert out["label"] == "x", num_threads
            assert set(out.keys(True, True)) == set(td.keys(True, True)), num_threads
            assert (out.cpu() == td).all(), num_threads

    @pytest.mark.parametrize(
        "index", [True, False, None, (), Ellipsis], ids=lambda index: repr(index)
    )
    def test_setitem_no_batch_dims_silent_indices(self, index):
        # #3225: on a tensordict without batch dims, td[...] = v, td[()] = v,
        # td[None] = v and 0-dim bool indices such as td[True] = v don't warn.
        td = TensorDict(a=torch.zeros(3), b={"c": torch.zeros(2, 2)})
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            td[index] = 1.0

    @pytest.mark.parametrize(
        "kind",
        [
            "names",
            pytest.param(
                "h5",
                marks=pytest.mark.skipif(not _has_h5py, reason="h5py not installed"),
            ),
        ],
    )
    @pytest.mark.parametrize(
        "index",
        [(slice(None), [0, 1]), (slice(None), torch.tensor([0, 1])), (slice(None), 0)],
        ids=["list", "tensor", "int"],
    )
    def test_getitem_past_batch_dims_still_raises(self, kind, index, tmp_path):
        # #3206 lists the containers where an index past the batch dims still
        # raises main's IndexError, without a warning: among them a
        # tensordict with dim names and a PersistentTensorDict (h5).
        td = TensorDict(a=torch.zeros(4, 3), batch_size=[4], names=["time"])
        if kind == "h5":
            td = PersistentTensorDict.from_dict(
                TensorDict(a=torch.zeros(4, 3), batch_size=[4]), tmp_path / "td.h5"
            )
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            with pytest.raises(IndexError, match="too many indices"):
                td[index]
        if kind == "h5":
            td.close()


class _ClaimsSample(TensorClass):
    x: torch.Tensor
    label: str


_SYNC_COUNTER = 0


@pytest.fixture
def _path_td_sync(monkeypatch):
    def _sync_td(self):
        global _SYNC_COUNTER
        _SYNC_COUNTER += 1
        super(TensorDict, self)._sync_all()

    # monkeypatch deletes the attribute on teardown, so TensorDict inherits
    # _sync_all again. Assigning the old value back would leave an override
    # in TensorDict.__dict__, which TestOneImplementation then reports.
    monkeypatch.setattr(TensorDict, "_sync_all", _sync_td)


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
