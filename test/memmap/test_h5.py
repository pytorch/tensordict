# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import argparse
import enum
import io
import itertools
import json
import operator
import os
import pickle
import re
import subprocess
import sys
import threading
import tracemalloc
import warnings
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import tensordict.persistent as tensordict_persistent
import torch
from tensordict import (
    lazy_stack,
    LazyStackedTensorDict,
    MemoryMappedTensor,
    MetaData,
    NonTensorData,
    NonTensorStack,
    PersistentTensorDict,
    TensorClass,
    TensorDict,
    TypedTensorDict,
    UnbatchedTensor,
)
from tensordict._td import _SubTensorDict
from tensordict.base import _is_leaf_nontensor, is_tensor_collection
from tensordict.nn import (
    ProbabilisticTensorDictModule,
    ProbabilisticTensorDictSequential,
    TensorDictModule,
    TensorDictParams,
    TensorDictSequential,
)
from tensordict.utils import is_non_tensor
from torch import multiprocessing as mp
from torch.autograd import forward_ad
from torch.utils._pytree import tree_map
from torch.utils.data import BatchSampler, DataLoader, SequentialSampler

TIMEOUT = 100

try:
    import h5py

    _has_h5py = True
except ImportError:
    _has_h5py = False


def _keep_batch(batch):
    return batch


class _Split(str, enum.Enum):
    TRAIN = "train"
    TEST = "test"


class _Level(str, enum.Enum):
    LOW = "low"
    HIGH = "high"

    def __int__(self):
        return ["low", "high"].index(self.value)

    def __float__(self):
        return float(int(self))


class _LyingStr(str):
    def __str__(self):
        return "lie"

    def encode(self, *args, **kwargs):
        return b"lie"


class _MetaList(list):
    # a list whose equality also compares an attribute (#3511)
    def __init__(self, items, meta):
        super().__init__(items)
        self.meta = meta

    def __eq__(self, other):
        return list.__eq__(self, other) and self.meta == getattr(other, "meta", None)

    __hash__ = None


def _nested_source():
    # n.y and n.m.y differ, so a write that reaches the wrong one shows
    return TensorDict(
        a=torch.zeros(3, 2),
        n=TensorDict(
            y=torch.arange(6.0).view(3, 2),
            m=TensorDict(y=torch.zeros(3, 2), batch_size=[3]),
            batch_size=[3],
        ),
        batch_size=[3],
    )


class _NestedData(TensorClass):
    a: torch.Tensor
    n: TensorDict


class _TypedX(TypedTensorDict):
    x: torch.Tensor


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
class TestH5Serialization:
    @pytest.mark.parametrize("key", [("n", "y"), ("n", "m", "y")])
    @pytest.mark.parametrize("method", ["set", "set_"])
    def test_nested_set_returns_root(self, tmp_path, key, method):
        source = TensorDict(
            n=TensorDict(
                y=torch.zeros(3),
                m=TensorDict(y=torch.zeros(3), batch_size=[3]),
                batch_size=[3],
            ),
            batch_size=[3],
        )
        td = PersistentTensorDict.from_dict(
            source, filename=tmp_path / "nested.h5", backend="h5"
        )
        try:
            result = getattr(td, method)(key, torch.ones(3))
            assert result is td
            result.set("z", torch.full((3,), 2.0))
            torch.testing.assert_close(td[key], torch.ones(3))
            torch.testing.assert_close(td["z"], torch.full((3,), 2.0))
            assert "z" not in td["n"].keys()
        finally:
            td.close()

    @pytest.fixture
    def nested_td(self, tmp_path):
        td = PersistentTensorDict.from_dict(
            _nested_source(), filename=tmp_path / "nested.h5", backend="h5"
        )
        try:
            yield td
        finally:
            td.close()

    @pytest.mark.parametrize("method", ["set", "set_"])
    def test_nested_set_tensorclass(self, nested_td, method):
        # before #3642, set wrote the value over n.y and set_ raised
        tc = _NestedData.from_tensordict(nested_td)
        result = getattr(tc, method)(("n", "m", "y"), torch.ones(3, 2))
        assert result is tc
        torch.testing.assert_close(nested_td["n", "m", "y"], torch.ones(3, 2))
        torch.testing.assert_close(nested_td["n", "y"], _nested_source()["n", "y"])

    def test_nested_set_params(self, nested_td):
        params = TensorDictParams(nested_td, no_convert=True)
        result = params.set(("n", "m", "y"), torch.ones(3, 2))
        assert result is params
        torch.testing.assert_close(nested_td["n", "m", "y"], torch.ones(3, 2))
        torch.testing.assert_close(nested_td["n", "y"], _nested_source()["n", "y"])

    @pytest.mark.parametrize(
        "method,op", [("stack_tensors", torch.stack), ("cat_tensors", torch.cat)]
    )
    def test_nested_out_key_returns_root(self, nested_td, method, op):
        source = _nested_source()
        result = getattr(nested_td, method)("a", ("n", "y"), out_key=("n", "c"), dim=-1)
        assert result is nested_td
        torch.testing.assert_close(
            nested_td["n", "c"], op([source["a"], source["n", "y"]], dim=-1)
        )
        torch.testing.assert_close(nested_td["n", "m", "y"], torch.zeros(3, 2))

    def test_nested_set_locked_chain(self, nested_td):
        # before #3642, the second set_ ran on td["n"] and raised a KeyError
        nested_td.lock_()
        result = nested_td.set_(("n", "y"), torch.ones(3, 2)).set_(
            "a", torch.full((3, 2), 2.0)
        )
        assert result is nested_td
        torch.testing.assert_close(nested_td["n", "y"], torch.ones(3, 2))
        torch.testing.assert_close(nested_td["a"], torch.full((3, 2), 2.0))
        torch.testing.assert_close(nested_td["n", "m", "y"], torch.zeros(3, 2))

    def test_nested_set_inplace_returns_root(self, nested_td):
        result = nested_td.set(("n", "y"), torch.ones(3, 2), inplace=True)
        assert result is nested_td
        torch.testing.assert_close(nested_td["n", "y"], torch.ones(3, 2))
        torch.testing.assert_close(nested_td["n", "m", "y"], torch.zeros(3, 2))

    @pytest.mark.parametrize(
        "key,value_type",
        [
            (("o", "p"), TensorDict),
            (("o", "p"), _NestedData),
            (("o", "p", "n"), TensorDict),
        ],
    )
    @pytest.mark.parametrize(
        "index",
        [0, slice(0, 2), [0, 2]],
        ids=["int", "slice", "list"],
    )
    def test_nested_set_at_tensordict(self, tmp_path, key, value_type, index):
        # #3732: set_at_ with a nested key and a tensordict or a tensorclass
        # as the value raised a TypeError. No mask index: with h5py 3.11 a
        # mask write into a 2-D leaf raises, through a one-part key too
        twin = TensorDict(
            o=TensorDict(p=_nested_source(), batch_size=[3]), batch_size=[3]
        )
        value = twin[key][index] + 1
        if value_type is not TensorDict:
            value = value_type.from_tensordict(value)
        td = PersistentTensorDict.from_dict(
            twin, filename=tmp_path / "set_at.h5", backend="h5"
        )
        try:
            result = td.set_at_(key, value, index)
            assert result is td
            expected = _nested_source()["n", "y"]
            expected[index] += 1
            torch.testing.assert_close(td["o", "p", "n", "y"], expected)
            # every entry is as after the same call on a TensorDict
            assert twin.set_at_(key, value, index) is twin
            assert (td.to_tensordict() == twin).all()
        finally:
            td.close()

    @pytest.mark.parametrize("key", ["n", ("n", "m")])
    @pytest.mark.parametrize("method", ["set_at_", "update_at_"])
    def test_nested_set_at_ellipsis_uses_batch_dimensions(self, nested_td, key, method):
        # #3741: an Ellipsis in the index was read against each leaf, not
        # the batch dims, so the write hit the wrong axes or raised
        twin = _nested_source()
        index = (..., 0)
        value = TensorDict(y=torch.tensor(7.0))

        if method == "set_at_":
            assert nested_td.set_at_(key, value, index) is nested_td
        else:
            assert nested_td.update_at_({key: value}, index) is nested_td

        twin[key][index] = value
        assert (nested_td.to_tensordict() == twin).all()

    def test_nested_set_at_tensordict_wrapped_or_locked(self, nested_td):
        # #3732: the same through a tensorclass over the file, with a
        # dictionary of nested keys, and on a locked file
        value = TensorDict(y=torch.ones(2))
        tc = _NestedData.from_tensordict(nested_td)
        assert tc.set_at_(("n", "m"), value, 0) is tc
        assert nested_td.update_at_({("n", "m"): value}, 1) is nested_td
        nested_td.lock_()
        assert nested_td.set_at_(("n", "m"), value, 2) is nested_td
        torch.testing.assert_close(nested_td["n", "m", "y"], torch.ones(3, 2))
        torch.testing.assert_close(nested_td["n", "y"], _nested_source()["n", "y"])
        torch.testing.assert_close(nested_td["a"], torch.zeros(3, 2))

    def test_nested_set_at_other_values_unchanged(self, nested_td):
        # #3732 left these alone: a tensor at a nested key and a tensordict at
        # a one-part key write, and a dict raises as it does on a TensorDict
        twin = _nested_source()
        for td in (nested_td, twin):
            assert td.set_at_(("n", "m", "y"), torch.ones(2), 0) is td
            assert td.set_at_("n", TensorDict(y=torch.full((2,), 7.0)), 1) is td
            with pytest.raises(RuntimeError, match="batch dimension mismatch"):
                td.set_at_(("n", "m"), {"y": torch.full((2,), 9.0)}, 2)
        assert (nested_td.to_tensordict() == twin).all()
        assert not (twin == 9).any()

    def test_nested_set_at_missing_key_creates_no_group(self, nested_td):
        # as td["n"].set_at_("zz", value, 0) does, the call creates the group
        # n/zz before its KeyError; a TensorDict raises and writes nothing
        with pytest.raises(KeyError):
            nested_td.set_at_(("n", "zz"), TensorDict(y=torch.ones(2)), 0)
        assert "zz" not in nested_td["n"].keys()

    @pytest.mark.parametrize("key", ["zz", ("n", "zz")])
    @pytest.mark.parametrize("method", ["set_at_", "update_at_"])
    def test_set_at_missing_key_raises_before_group(self, nested_td, key, method):
        # #3741: the group of a missing key was created before the KeyError;
        # a TensorDict raises and writes nothing
        value = TensorDict(w=TensorDict(), y=torch.ones(2))
        with pytest.raises(KeyError):
            if method == "set_at_":
                nested_td.set_at_(key, value, 0)
            else:
                nested_td.update_at_({key: value}, 0)
        assert set(nested_td.keys(True)) == set(_nested_source().keys(True))

    @pytest.mark.parametrize(
        "index",
        [0, -1, (1,)],
        ids=["int", "negative", "tuple"],
    )
    @pytest.mark.parametrize("key", ["n", ("n", "m")])
    @pytest.mark.parametrize("method", ["set_at_", "update_at_"])
    def test_set_at_value_with_new_key(self, nested_td, key, method, index):
        # #3741: a key of the value that td[key] lacks raised KeyError after
        # the other entries were written; a TensorDict adds it
        size = torch.zeros(3)[index].shape
        value = TensorDict(
            z=torch.ones(*size, 4),
            y=torch.full((*size, 2), 7.0),
            w=TensorDict(q=torch.ones(*size, 1), batch_size=size),
            batch_size=size,
        )
        twin = _nested_source()
        for td in (nested_td, twin):
            if method == "set_at_":
                assert td.set_at_(key, value, index) is td
            else:
                assert td.update_at_({key: value}, index) is td
        assert set(nested_td.keys(True)) == set(twin.keys(True))
        assert nested_td[key, "w"].batch_size == twin[key, "w"].batch_size
        assert (nested_td.to_tensordict() == twin).all()

    def test_set_at_read_only_file_unchanged(self, tmp_path):
        # #3741 left a read-only file on the old path: a missing key raises
        # the file's ValueError and a new key in a group raises KeyError
        path = tmp_path / "ro.h5"
        PersistentTensorDict.from_dict(
            _nested_source(), filename=path, backend="h5"
        ).close()
        td = PersistentTensorDict(filename=path, mode="r", backend="h5", batch_size=[3])
        try:
            with pytest.raises(ValueError):
                td.set_at_("zz", TensorDict(y=torch.ones(2)), 0)
            with pytest.raises(KeyError):
                td.set_at_("n", TensorDict(z=torch.ones(2)), 0)
        finally:
            td.close()

    @pytest.mark.parametrize(
        "index,size",
        [
            (torch.tensor([2, 0]), [2]),
            (torch.tensor([0, 0]), [2]),
            (torch.tensor([0, 5]), [2]),
            (torch.tensor([True, False, True]), [2]),
            ((0, None), [1]),
            (slice(0, 2), [2]),
            ((..., 0), []),
            ((0, 0), []),
        ],
        ids=[
            "unsorted",
            "repeated",
            "out-of-range",
            "mask",
            "none",
            "slice",
            "ellipsis",
            "too-many",
        ],
    )
    def test_set_at_new_key_tensor_index_unchanged(self, nested_td, index, size):
        # #3741 left an index other than ints on the old path: the file may
        # refuse it after the new entry is made, so the call raises KeyError
        # and writes nothing, as before
        value = TensorDict(z=torch.ones(*size, 2), batch_size=size)
        with pytest.raises(KeyError):
            nested_td.set_at_("n", value, index)
        assert set(nested_td.keys(True)) == set(_nested_source().keys(True))

    @pytest.mark.parametrize("key", ["zz", ("n", "zz")])
    def test_set_at_empty_slice_unchanged(self, nested_td, key):
        # #3741 left an empty slice on the old path: a missing key with an
        # empty NonTensorStack raises the IndexError that it raised before
        value = TensorDict(u=NonTensorStack(), batch_size=[0])
        with pytest.raises(IndexError):
            nested_td.set_at_(key, value, slice(2, 1))

    def test_set_at_new_key_nested_empty_batch_size(self, nested_td):
        # #3741: an empty sub-tensordict two levels under a new key got the
        # batch size of the value, where a TensorDict gives it its own
        value = TensorDict(zz=TensorDict(w=TensorDict(q=torch.ones(2), e=TensorDict())))
        twin = _nested_source()
        for td in (nested_td, twin):
            assert td.update_at_({"n": value}, 0) is td
        assert nested_td["n", "zz", "w", "e"].batch_size == torch.Size([3])
        assert set(nested_td.keys(True)) == set(twin.keys(True))
        assert (nested_td.to_tensordict() == twin).all()

    @pytest.mark.parametrize("method", ["set_at_", "update_at_"])
    def test_set_at_empty_or_string_value_unchanged(self, nested_td, method):
        # #3741 left these alone: an empty value returns, at a missing key
        # (which gets a group) or an index out of range, and a new string
        # entry still raises KeyError
        def write(key, value, index):
            if method == "set_at_":
                return nested_td.set_at_(key, value, index)
            return nested_td.update_at_({key: value}, index)

        assert write("zz", TensorDict(), 0) is nested_td
        assert "zz" in nested_td.keys()
        assert write("n", TensorDict(), 5) is nested_td
        assert write("n", TensorDict(w=TensorDict()), 0) is nested_td
        assert ("n", "w") in nested_td.keys(True)
        with pytest.raises(KeyError):
            write("n", TensorDict(u="x"), 0)
        assert "u" not in nested_td["n"].keys()
        torch.testing.assert_close(nested_td["n", "y"], _nested_source()["n", "y"])

    @pytest.mark.parametrize("allow_pickle", [None, True, False])
    def test_zarr_pickle_policy_does_not_change_h5(self, tmp_path, allow_pickle):
        path = tmp_path / "policy.h5"
        with h5py.File(path, "w") as file:
            file.create_dataset("x", data=np.arange(2))
            file.create_dataset("text", data=b"text")
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            td = PersistentTensorDict(filename=path, allow_pickle=allow_pickle)
            assert td["text"] == b"text"
            assert torch.equal(td["x"], torch.arange(2))
            clone = td.clone(recurse=False)
            assert clone["text"] == b"text"
            clone.close()
            td.close()

    @classmethod
    def worker(cls, cyberbliptronics, q1, q2):
        assert isinstance(cyberbliptronics, PersistentTensorDict)
        assert cyberbliptronics.file.filename.endswith("groups.hdf5")
        q1.put(cyberbliptronics["Base_Group"]["Sub_Group"])
        assert q2.get(timeout=TIMEOUT) == "checked"
        val = cyberbliptronics["Base_Group", "Sub_Group", "default"] + 1
        q1.put(val)
        assert q2.get(timeout=TIMEOUT) == "checked"
        q1.close()
        q2.close()

    def test_read_by_threads(self, tmp_path):
        # Several threads read one tensordict, as docs/source/thread_safety.rst
        # allows without a lock
        source = _nested_source()
        source.to_h5(tmp_path / "file.h5").close()
        td = PersistentTensorDict.from_h5(
            tmp_path / "file.h5", mode="r", batch_size=[3]
        )
        keys = set(source.keys(True, True))
        start = threading.Barrier(4)

        def read(thread):
            start.wait(60)
            for i in range(thread, thread + 6):
                assert (td[i % 3] == source[i % 3]).all()
                assert (td["n"]["m"]["y"] == source["n", "m", "y"]).all()
                assert (td["n"].to_tensordict() == source["n"]).all()
                clone = td.clone(False)
                assert set(clone.keys(True, True)) == keys
                clone.close()

        try:
            with ThreadPoolExecutor(4) as pool:
                list(pool.map(read, range(4)))
        finally:
            td.close()

    def test_h5_serialization(self, tmp_path):
        arr = np.random.randn(1000)
        fn = tmp_path / "groups.hdf5"
        with h5py.File(fn, "w") as f:
            g = f.create_group("Base_Group")
            gg = g.create_group("Sub_Group")

            _ = g.create_dataset("default", data=arr)
            _ = gg.create_dataset("default", data=arr)

        persistent_td = PersistentTensorDict(filename=fn, batch_size=[])
        q1 = mp.Queue(1)
        q2 = mp.Queue(1)
        p = mp.Process(target=self.worker, args=(persistent_td, q1, q2))
        p.start()
        try:
            val = q1.get(timeout=TIMEOUT)
            assert (torch.tensor(arr) == val["default"]).all()
            q2.put("checked")
            val = q1.get(timeout=TIMEOUT)
            assert (torch.tensor(arr) + 1 == val).all()
            q2.put("checked")
            q1.close()
            q2.close()
        finally:
            p.join()

    @pytest.mark.parametrize(
        "data",
        [
            {"c/d": torch.zeros(3), "c": {"d": torch.ones(3)}},
            {"c": {"d": torch.ones(3)}, "c/d": torch.zeros(3)},
            {"c/d": torch.zeros(3), "c": torch.ones(3)},
            {"/a": torch.zeros(3), "a": torch.ones(3)},
            {"n": {"a/b": torch.zeros(3), "a": {"b": torch.ones(3)}}},
            {"s/t": "x", "s": {"t": "y"}},
        ],
    )
    @pytest.mark.parametrize("source", ["td", "lazy", "dict"])
    def test_slash_key_collision_raises(self, tmp_path, data, source):
        # #3435: a key with "/" silently replaced the entry at the same h5 path
        if source == "dict":
            src = data
        else:
            src = TensorDict(data, batch_size=[3])
            if source == "lazy":
                src = lazy_stack([src, src.clone()])
        with pytest.raises(ValueError, match="replaced"):
            PersistentTensorDict.from_dict(src, tmp_path / "x.h5", backend="h5")

    def test_slash_key_alias_keeps_returning(self, tmp_path):
        # #3435: a "/" key that holds the same value as the nested key it maps
        # to, as after td.update(td.flatten_keys("/")), loses nothing: the
        # call returns, and the file reads back the nested key
        td = TensorDict(
            {"obs": {"pos": torch.arange(3.0)}, "r": torch.ones(3)}, batch_size=[3]
        )
        td.update(td.flatten_keys("/"))
        out = td.to_h5(tmp_path / "a.h5")
        out.close()
        loaded = TensorDict.from_h5(tmp_path / "a.h5")
        assert set(loaded.keys(True, True)) == {("obs", "pos"), "r"}
        assert (loaded["obs", "pos"] == torch.arange(3.0)).all()

    @pytest.mark.parametrize("case", ["nan_lazy", "nan_clone", "numpy", "tensor"])
    def test_slash_key_alias_equal_nan_or_array_keeps_returning(self, tmp_path, case):
        # #3511: a "/" key that holds the same value as the nested key it maps
        # to raised when the value held a NaN or was an array non-tensor
        nan = float("nan")
        if case == "nan_lazy":
            td = lazy_stack(
                [
                    TensorDict(a={"b": torch.tensor(nan)}),
                    TensorDict(a={"b": torch.tensor(2.0)}),
                ]
            )
            td.update(td.flatten_keys("/"))
        elif case == "nan_clone":
            td = TensorDict(a={"b": torch.tensor([nan, 1.0])})
            td["a/b"] = td["a", "b"].clone()
        else:
            make = np.arange if case == "numpy" else torch.arange
            td = TensorDict(a={"b": NonTensorData(make(3))})
            td["a/b"] = NonTensorData(make(3))
        td.to_h5(tmp_path / "a.h5").close()
        loaded = TensorDict.from_h5(tmp_path / "a.h5")
        assert set(loaded.keys(True)) == {"a", ("a", "b")}
        np.testing.assert_array_equal(
            np.asarray(loaded["a", "b"]), np.asarray(td["a", "b"])
        )

    @pytest.mark.parametrize(
        "first,second,raises",
        [
            ([0.0, float("nan")], [-0.0, float("nan")], False),
            ([float("nan"), 1.0], [1.0, float("nan")], True),
            ([float("nan"), 1.0], [float("nan"), 2.0], True),
        ],
    )
    def test_slash_key_clash_with_nan(self, tmp_path, first, second, raises):
        # #3511: NaN matches NaN at the same place only; a "/" key whose value
        # differs anywhere else keeps raising
        td = TensorDict({"a": {"b": torch.tensor(first)}, "a/b": torch.tensor(second)})
        if raises:
            with pytest.raises(ValueError, match="replaced"):
                td.to_h5(tmp_path / "a.h5")
        else:
            td.to_h5(tmp_path / "a.h5").close()

    @pytest.mark.parametrize(
        "make",
        [
            lambda: float("nan"),
            lambda: torch.tensor([float("nan")]),
            lambda: np.array([float("nan")]),
            lambda: [float("nan")],
        ],
        ids=["float", "tensor", "numpy", "list"],
    )
    def test_slash_key_alias_nontensor_nan_keeps_returning(self, tmp_path, make):
        # #3511: a "/" key whose non-tensor value holds a NaN, like the nested
        # key it maps to, raised although nothing was lost
        td = TensorDict(a={"b": NonTensorData(make())})
        td["a/b"] = NonTensorData(make())
        td.to_h5(tmp_path / "a.h5").close()
        loaded = TensorDict.from_h5(tmp_path / "a.h5")
        assert set(loaded.keys(True)) == {"a", ("a", "b")}

    @pytest.mark.parametrize(
        "make",
        [
            lambda: float("1.5"),
            lambda: int("1000"),
            lambda: "x" + str(1),
            lambda: np.arange(3),
            lambda: np.array([float("nan")]),
        ],
        ids=["float", "int", "str", "numpy", "numpy_nan"],
    )
    def test_slash_key_alias_equal_raw_values_keeps_returning(self, tmp_path, make):
        # #3511: a plain dict whose "/" key and nested key hold equal values,
        # built as distinct objects, raised although nothing was lost
        data = {"a": {"b": make()}, "a/b": make()}
        PersistentTensorDict.from_dict(data, tmp_path / "a.h5", backend="h5").close()

    @pytest.mark.parametrize(
        "make",
        [
            lambda: {"a": {"b": 1.0}, "a/b": 2.0},
            lambda: {"a": {"b": "x"}, "a/b": "y"},
            lambda: TensorDict({"a": {"b": "x"}, "a/b": "y"}),
            lambda: TensorDict(
                {"a": {"b": NonTensorData(1.0)}, "a/b": NonTensorData(2.0)}
            ),
            lambda: TensorDict({"a": {"b": torch.zeros(3)}, "a/b": torch.ones(3)}),
            lambda: TensorDict(
                {
                    "a": {"b": torch.tensor([float("nan"), 1.0])},
                    "a/b": torch.tensor([1.0, float("nan")]),
                }
            ),
            lambda: TensorDict(
                {
                    "a": {"b": torch.tensor([float("inf")])},
                    "a/b": torch.tensor([-float("inf")]),
                }
            ),
        ],
        ids=[
            "float",
            "str",
            "nontensor_str",
            "nontensor_float",
            "tensor",
            "nan",
            "inf",
        ],
    )
    def test_slash_key_clash_different_values_raises(self, tmp_path, make):
        # #3511: values that differ keep raising when they compare as tensors
        # or with ==
        with pytest.raises(ValueError, match="replaced"):
            PersistentTensorDict.from_dict(make(), tmp_path / "a.h5", backend="h5")

    @pytest.mark.parametrize(
        "make",
        [
            lambda: TensorDict(
                {
                    "a": {"b": NonTensorData(np.zeros(3, dtype=np.int64))},
                    "a/b": NonTensorData(np.ones(3)),
                }
            ),
            lambda: TensorDict(
                {
                    "a": {"b": NonTensorData(torch.tensor([1.0]))},
                    "a/b": NonTensorData(torch.tensor([1.0, 2.0])),
                }
            ),
            lambda: TensorDict(
                {
                    "a": {"b": NonTensorData(torch.tensor([1]))},
                    "a/b": NonTensorData(torch.tensor([2.0])),
                }
            ),
            lambda: TensorDict(
                {
                    "a": {"b": NonTensorData(np.arange(3))},
                    "a/b": NonTensorData(np.arange(4)),
                }
            ),
            lambda: {"a": {"b": torch.tensor(1.0)}, "a/b": 2.0},
            lambda: {"a": {"b": torch.zeros(3)}, "a/b": 1.0},
            lambda: {"a": {"b": np.arange(3)}, "a/b": np.arange(4)},
            lambda: {"a": {"b": np.zeros(3)}, "a/b": np.ones((2, 3))},
            lambda: {"a": {"b": np.array(1.0)}, "a/b": np.array([2.0])},
            lambda: {"a": {"b": torch.zeros(3)}, "a/b": np.ones(3)},
        ],
        ids=[
            "nontensor_numpy_dtype",
            "nontensor_tensor_shape",
            "nontensor_tensor_dtype",
            "nontensor_numpy_shape",
            "tensor_scalar",
            "tensor_broadcast",
            "numpy_shape",
            "numpy_broadcast",
            "numpy_0d",
            "tensor_numpy",
        ],
    )
    def test_slash_key_clash_mismatched_values_raises(self, tmp_path, make):
        # #3511: values of other shapes or types that differ keep raising
        with pytest.raises(ValueError, match="replaced"):
            PersistentTensorDict.from_dict(make(), tmp_path / "a.h5", backend="h5")

    @pytest.mark.parametrize(
        "first,second",
        [(1, 1.0), (True, 1), (torch.zeros(3), np.zeros(3))],
        ids=["int_float", "bool_int", "tensor_numpy"],
    )
    def test_slash_key_clash_mixed_types_raises(self, tmp_path, first, second):
        # #3511: raw values of different types keep raising, as with #3478
        data = {"a": {"b": first}, "a/b": second}
        with pytest.raises(ValueError, match="replaced"):
            PersistentTensorDict.from_dict(data, tmp_path / "a.h5", backend="h5")

    @pytest.mark.parametrize(
        "first,second",
        [
            (
                np.ma.array([1.0, 2.0], mask=[0, 1]),
                np.ma.array([1.0, 2.0], mask=[0, 0]),
            ),
            (OrderedDict(a=1, b=2), OrderedDict(b=2, a=1)),
            ({1}, {1.0}),
            ([{1}], [{1.0}]),
            (np.array([1, "x"], dtype=object), np.array([1.0, "x"], dtype=object)),
            (np.array([True, 2], dtype=object), np.array([1, 2], dtype=object)),
            (_MetaList([1], meta=1), _MetaList([1], meta=2)),
        ],
        ids=[
            "masked",
            "ordereddict",
            "set",
            "list_of_set",
            "object_str",
            "object_bool",
            "list_subclass",
        ],
    )
    def test_slash_key_clash_unknown_values_raises(self, first, second):
        # #3511: values whose == may ignore part of their state (masks, element
        # types, order, subclass attributes) are not known to be equal, so a
        # "/" clash between them keeps raising, as with #3478
        assert not tensordict_persistent._same_leaf_value(
            {"a": {"b": first}, "a/b": second}, ("a", "b"), ("a/b",)
        )

    @pytest.mark.parametrize(
        "first,second",
        [
            (
                np.array([1, 2.5, "x"], dtype=object),
                np.array([1, 2.5, "x"], dtype=object),
            ),
            ([1, (2.0, "x"), {"k": None}], [1, (2.0, "x"), {"k": None}]),
            (np.float32(float("nan")), np.float32(float("nan"))),
            (complex(float("nan"), 1.0), complex(float("nan"), 1.0)),
        ],
        ids=["object_array", "nested_plain", "np_float_nan", "complex_nan"],
    )
    def test_slash_key_alias_equal_plain_values_keeps_returning(self, first, second):
        # #3511: equal plain values of the same type at every level match
        assert tensordict_persistent._same_leaf_value(
            {"a": {"b": first}, "a/b": second}, ("a", "b"), ("a/b",)
        )

    def test_slash_key_alias_readonly_numpy_no_warning(self, tmp_path):
        # #3511: comparing read-only arrays warns about nothing
        first, second = np.arange(3.0), np.arange(3.0)
        first.flags.writeable = second.flags.writeable = False
        data = {"a": {"b": first}, "a/b": second}
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            same = tensordict_persistent._same_leaf_value(data, ("a", "b"), ("a/b",))
        assert same
        assert not record
        PersistentTensorDict.from_dict(data, tmp_path / "a.h5", backend="h5").close()

    @pytest.mark.parametrize("delta", [0, 1])
    def test_slash_key_nontensor_big_int(self, tmp_path, delta):
        # #3511: an int beyond int64 keeps h5py's error, equal or not
        td = TensorDict(a={"b": NonTensorData(2**70)})
        td["a/b"] = NonTensorData(2**70 + delta)
        with pytest.raises(TypeError) as excinfo:
            td.to_h5(tmp_path / "a.h5")
        assert "replaced" not in str(excinfo.value)

    @pytest.mark.parametrize(
        "first,second",
        [
            (lambda: torch.tensor([1]), lambda: torch.tensor([1.0])),
            (lambda: torch.tensor([1.0]), lambda: torch.tensor(1.0)),
            (lambda: np.array([1]), lambda: np.array(1)),
            (lambda: np.array([1.0]), lambda: 1.0),
        ],
        ids=["tensor_dtype", "tensor_0d", "numpy_0d", "numpy_float"],
    )
    def test_slash_key_alias_nontensor_one_element_keeps_returning(
        self, tmp_path, first, second
    ):
        # #3511: non-tensors that == counts as the same, as before the fix,
        # keep returning
        td = TensorDict(a={"b": NonTensorData(first())})
        td["a/b"] = NonTensorData(second())
        td.to_h5(tmp_path / "a.h5").close()

    @pytest.mark.parametrize(
        "make",
        [
            lambda: {"a": {"b": -0.0}, "a/b": 0.0},
            lambda: {"a": {"b": b"x" + b"1"}, "a/b": b"x" + b"1"},
        ],
        ids=["neg_zero", "bytes"],
    )
    def test_slash_key_alias_equal_same_type_keeps_returning(self, tmp_path, make):
        # #3511: equal values of one type return, as before #3478
        PersistentTensorDict.from_dict(make(), tmp_path / "a.h5", backend="h5").close()

    @pytest.mark.parametrize(
        "make",
        [
            lambda: TensorDict(
                {"a": {"b": NonTensorData([1, "x"])}, "a/b": NonTensorData(["1", "x"])}
            ),
            lambda: TensorDict(
                {
                    "a": {"b": NonTensorData([1.0, "x"])},
                    "a/b": NonTensorData(["1.0", "x"]),
                }
            ),
            lambda: TensorDict(
                {
                    "a": {"b": NonTensorData([True, "x"])},
                    "a/b": NonTensorData(["True", "x"]),
                }
            ),
            lambda: {"a": {"b": b"ab"}, "a/b": b"ab\x00"},
            lambda: TensorDict(
                {"a": {"b": NonTensorData(b"\x01\x00")}, "a/b": NonTensorData(b"\x01")}
            ),
            lambda: {"a": {"b": 2**53 + 1}, "a/b": 2.0**53},
            lambda: TensorDict(
                {"a": {"b": NonTensorData(2**53 + 1)}, "a/b": NonTensorData(2.0**53)}
            ),
            lambda: {
                "a": {"b": complex(float("nan"), 1)},
                "a/b": complex(1, float("nan")),
            },
            lambda: TensorDict(
                {
                    "a": {"b": torch.tensor([complex(float("nan"), 1)])},
                    "a/b": torch.tensor([complex(1, float("nan"))]),
                }
            ),
            lambda: TensorDict(
                {
                    "a": {
                        "b": NonTensorStack(NonTensorData(b"a"), NonTensorData(b"b"))
                    },
                    "a/b": NonTensorStack(NonTensorData(b"a"), NonTensorData(b"b\x00")),
                },
                batch_size=[2],
            ),
        ],
        ids=[
            "int_str_list",
            "float_str_list",
            "bool_str_list",
            "bytes_nul",
            "nontensor_bytes_nul",
            "int_float_2_53",
            "nontensor_int_float_2_53",
            "complex_nan",
            "tensor_complex_nan",
            "stack_bytes_nul",
        ],
    )
    def test_slash_key_clash_inexact_values_raises(self, tmp_path, make):
        # #3511: values that only a lossy conversion makes equal, such as
        # 2**53 + 1 and 2.0**53 or b"ab" and b"ab\x00", keep raising
        with pytest.raises(ValueError, match="replaced"):
            PersistentTensorDict.from_dict(make(), tmp_path / "a.h5", backend="h5")

    @pytest.mark.parametrize(
        "first,second,same",
        [
            ([[1, 2], [3]], [[1, 2], [3]], True),
            ([[1, 2], [3]], [[1, 2], [4]], False),
            (
                torch.tensor([float("nan"), 1.0], dtype=torch.bfloat16),
                torch.tensor([float("nan"), 1.0], dtype=torch.bfloat16),
                True,
            ),
            (torch.tensor([1.0], dtype=torch.bfloat16), 2.0, False),
        ],
        ids=["ragged", "ragged_differ", "bfloat16", "bfloat16_float"],
    )
    def test_slash_key_same_value_h5_cannot_store(self, first, second, same):
        # #3511: the check for values that h5py can't store, which zarr tests
        # end to end
        data = {"a": {"b": first}, "a/b": second}
        assert (
            tensordict_persistent._same_leaf_value(data, ("a", "b"), ("a/b",)) is same
        )

    def test_slash_key_without_collision(self, tmp_path):
        # #3435: a "/" key alone, or next to a disjoint group, keeps loading
        # as a nested key; a leaf before a "/" key under it keeps raising
        # h5py's error
        z, o = torch.zeros(3), torch.ones(3)
        TensorDict({"c/d": z}, batch_size=[3]).to_h5(tmp_path / "a.h5")
        out = TensorDict.from_h5(tmp_path / "a.h5")
        assert set(out.keys(True, True)) == {("c", "d")}
        assert (out["c", "d"] == z).all()
        td = TensorDict({"c/d": z, "c": {"e": o}}, batch_size=[3])
        td.to_h5(tmp_path / "b.h5")
        out = TensorDict.from_h5(tmp_path / "b.h5")
        assert set(out.keys(True, True)) == {("c", "d"), ("c", "e")}
        assert (out["c", "d"] == z).all()
        assert (out["c", "e"] == o).all()
        with pytest.raises(TypeError, match="already exists"):
            TensorDict({"c": o, "c/d": z}, batch_size=[3]).to_h5(tmp_path / "c.h5")

    @pytest.mark.parametrize(
        "data,error",
        [
            ({"a": torch.ones(3), "a/": torch.zeros(3)}, TypeError),
            ({"": torch.zeros(3), "/": torch.ones(3)}, TypeError),
            ({"/": torch.ones(3), "": torch.zeros(3)}, KeyError),
            ({"a/": torch.zeros(3), "a": torch.ones(3)}, ValueError),
            ({"a/b": torch.zeros(3), "a": [{"c": torch.ones(3)}] * 3}, TypeError),
        ],
    )
    def test_slash_key_clash_keeps_h5_error(self, tmp_path, data, error):
        # #3435: a clash that h5py rejects itself keeps its error
        with pytest.raises(error) as excinfo:
            PersistentTensorDict.from_dict(data, tmp_path / "x.h5", backend="h5")
        assert type(excinfo.value) is error
        assert "replaced" not in str(excinfo.value)

    def test_h5_nontensor(self, tmpdir):
        file = Path(tmpdir) / "file.h5"
        td = TensorDict(
            {
                "a": 0,
                "b": 1,
                "c": "a string!",
                ("d", "e"): "another string!",
            },
            [],
        )
        td = td.expand(10)
        h5td = PersistentTensorDict.from_dict(td, filename=file)
        assert "c" in h5td.keys(is_leaf=_is_leaf_nontensor)
        assert "c" in h5td.keys()
        assert "c" in h5td
        assert h5td["c"] == "a string!"
        assert h5td.get("c").batch_size == (10,)
        assert ("d", "e") in h5td.keys(True, True, is_leaf=_is_leaf_nontensor)
        assert ("d", "e") in h5td
        assert h5td["d", "e"] == "another string!"
        assert h5td.get(("d", "e")).batch_size == (10,)

        h5td.set("f", NonTensorData(1, batch_size=[10]))
        assert h5td["f"] == 1
        h5td.set(("g", "h"), NonTensorData(1, batch_size=[10]))
        assert h5td["g", "h"] == 1

        td_recover = h5td.to_tensordict()
        assert is_non_tensor(td_recover.get("c"))
        assert is_non_tensor(td_recover.get(("d", "e")))
        assert is_non_tensor(td_recover.get("f"))
        assert is_non_tensor(td_recover.get(("g", "h")))

    # the h5 backend reads these strings as bytes, with a FutureWarning
    @pytest.mark.filterwarnings("ignore:The h5 backend:FutureWarning")
    @pytest.mark.parametrize("case", ["str", "nested", "only_nested", "stack", "empty"])
    def test_from_h5_non_tensor_only(self, tmp_path, case):
        # a file or a group that holds only non-tensor entries, or no entries,
        # loads with the batch size it was written with (#3411)
        td = {
            "str": lambda: TensorDict(s="hello"),
            "nested": lambda: TensorDict(a=torch.zeros(3), sub=TensorDict(s="hello")),
            "only_nested": lambda: TensorDict(sub=TensorDict(s="hello")),
            "stack": lambda: TensorDict(s=NonTensorStack("a", "b"), batch_size=[2]),
            "empty": lambda: TensorDict(),
        }[case]()
        path = tmp_path / "file.h5"
        td.to_h5(path)

        def text(value):
            return value.decode() if isinstance(value, bytes) else value

        keys = set(td.keys(True, True, is_leaf=_is_leaf_nontensor))
        for h5td in (PersistentTensorDict.from_h5(path), TensorDict.from_h5(path)):
            assert h5td.batch_size == td.batch_size
            assert set(h5td.keys(True, True, is_leaf=_is_leaf_nontensor)) == keys
            for key in keys:
                if key == "a":
                    assert (h5td[key] == 0).all()
                elif case == "stack":
                    assert [text(v) for v in h5td[key]] == ["a", "b"]
                else:
                    assert text(h5td[key]) == "hello"
            if "sub" in keys or ("sub", "s") in keys:
                assert h5td["sub"].batch_size == ()

    def test_h5_str_read_as_str(self, tmp_path):
        # strings that tensordict writes are marked; reading one gives str
        td = TensorDict(
            {
                "label": "cat",
                "a": torch.zeros(3),
                ("n", "s"): "dog",
                "i": NonTensorData(1, batch_size=[3]),
            },
            [3],
        )
        h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
        for call, expected in (
            (lambda: h5td["label"], "cat"),
            (lambda: h5td.get("label").data, "cat"),
            (lambda: h5td["n", "s"], "dog"),
            (lambda: h5td.to_tensordict()["label"], "cat"),
            (lambda: h5td.clone(newfile=tmp_path / "copy.h5")["label"], "cat"),
        ):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                # to_tensordict also reads "i", which warns of #4246
                warnings.filterwarnings("ignore", ".* reads the int", FutureWarning)
                value = call()
            assert type(value) is str
            assert value == expected
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert (h5td["a"] == 0).all()
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", "The h5 backend", FutureWarning)
                assert h5td["i"] == 1
            h5td["label"] = "pig"
            assert h5td["label"] == "pig"
        h5td.close()

        # strings that another writer stored stay bytes, without a warning
        with h5py.File(tmp_path / "other.h5", "w") as f:
            f["s"] = "dog"
            f["x"] = np.zeros(3)
        h5td = PersistentTensorDict.from_h5(tmp_path / "other.h5")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert h5td["s"] == b"dog"
            assert h5td.to_tensordict()["s"] == b"dog"
        h5td.close()

    @pytest.mark.parametrize(
        "value", [b"raw", b"\xff\xfe raw"], ids=["ascii", "non_utf8"]
    )
    def test_h5_bytes_over_str_read_as_bytes(self, tmp_path, value):
        # #2255: bytes written in place over a str that tensordict wrote are
        # read back as bytes, also when they are not UTF-8
        td = TensorDict(s="cat", a=torch.zeros(3), batch_size=[3])
        PersistentTensorDict.from_dict(td, filename=tmp_path / "s.h5").close()
        h5td = PersistentTensorDict.from_h5(tmp_path / "s.h5", mode="r+")
        h5td["s"] = value
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert h5td["s"] == value
            assert h5td.to_tensordict()["s"] == value
        h5td.close()

    # from_h5 and to_tensordict read every key, so the other kinds warn too
    @pytest.mark.filterwarnings("ignore:The h5 backend:FutureWarning")
    def test_h5_number_read_as_numpy_scalar_warns(self, tmp_path):
        # #4246: the Python numbers that tensordict writes are marked; reading
        # one still gives a NumPy scalar and warns that it will give the number
        td = TensorDict(
            {
                "i": NonTensorData(7, batch_size=[3]),
                "f": NonTensorData(1.5, batch_size=[3]),
                ("n", "b"): NonTensorData(True, batch_size=[3]),
                "c": NonTensorData(1j, batch_size=[3]),
                "np": NonTensorData(np.int32(3), batch_size=[3]),
                "td64": NonTensorData(np.timedelta64(5, "s"), batch_size=[3]),
                "ints": NonTensorStack(1, 2, 3),
            },
            [3],
        )
        numbers = (
            ("i", "int", np.int64(7)),
            ("f", "float", np.float64(1.5)),
            (("n", "b"), "bool", np.True_),
            ("c", "complex", np.complex128(1j)),
        )
        files = [
            PersistentTensorDict.from_dict(td, filename=tmp_path / f"file{i}.h5")
            for i in range(3)
        ]
        for source in (
            lambda: files[0],
            lambda: files[1].to_tensordict(),
            lambda: TensorDict.from_h5(tmp_path / "file2.h5", batch_size=[3]),
        ):
            # the first read of each file and key warns, at the caller's line
            with pytest.warns(FutureWarning) as record:
                data = source()
                values = [data[key] for key, _, _ in numbers]
            assert {r.filename for r in record} == {__file__}
            messages = [str(r.message) for r in record]
            for (_, kind, expected), value in zip(numbers, values):
                assert type(value) is type(expected) and value == expected
                match = (
                    rf"reads the {kind} .* as numpy\.{type(expected).__name__}\. "
                    r"Starting with TensorDict 0\.18, the default will change to "
                    rf"reading it as {kind}"
                )
                assert sum(bool(re.search(match, m)) for m in messages) == 1
            # later reads of the same file and key do not warn
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                data = source()
                for key, _, expected in numbers:
                    assert data[key] == expected
        for f in files:
            f.close()

        h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "writes.h5")
        # stored NumPy scalars and stacks of numbers do not warn
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert type(h5td["np"]) is np.int32 and h5td["np"] == 3
            assert h5td["td64"] == np.timedelta64(5, "s")
            assert h5td["ints"] == [1, 2, 3]
            # a NumPy scalar written over a marked number removes the mark
            h5td.set_("i", NonTensorData(np.int64(8), batch_size=[3]))
            assert h5td["i"] == 8
        # update reads the entry that it replaces, as it does for strings
        with pytest.warns(FutureWarning, match="reads the float"):
            h5td.update(TensorDict(f=NonTensorData(np.float32(2.5), batch_size=[3])))
        assert "__tensordict_number__" not in h5td.file["f"].attrs
        assert h5td["f"] == 2.5
        # a Python number written over another value is marked
        h5td.set_("i", NonTensorData(9, batch_size=[3]))
        h5td.update(TensorDict(np=NonTensorData(5, batch_size=[3])))
        with pytest.warns(FutureWarning, match="reads the int"):
            assert h5td["i"] == 9
        with pytest.warns(FutureWarning, match="reads the int"):
            assert h5td["np"] == 5
        h5td.close()

        # numbers that another writer or an older version stored do not warn
        with h5py.File(tmp_path / "other.h5", "w") as f:
            f["i"] = np.array(7).astype(h5py.opaque_dtype(np.dtype("int64")))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert TensorDict.from_h5(tmp_path / "other.h5")["i"] == 7

    def test_h5_nontensor_stack(self, tmp_path):
        # one value per row is written as a dataset of the stack's shape and
        # read back as a NonTensorStack (#2544)
        grid = NonTensorStack(*(NonTensorStack(f"{i}0", f"{i}1") for i in range(3)))
        td = TensorDict(
            {
                "x": torch.zeros(3, 2),
                "text": NonTensorStack("a", "b", "c"),
                ("n", "y"): torch.zeros(3, 2),
                ("n", "grid"): grid,
                ("info", "mission"): NonTensorStack("u", "v", "w"),
                "ints": NonTensorStack(1, 2, 3),
                "bytes": NonTensorStack(b"a", b"bb", b"c"),
            },
            [3],
        )
        PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5").close()
        with h5py.File(tmp_path / "file.h5") as f:
            assert h5py.check_string_dtype(f["text"].dtype)
            assert f["text"].shape == (3,)
            assert f["n/grid"].shape == (3, 2)
        # the batch size is inferred from the stacks too
        h5td = PersistentTensorDict.from_h5(tmp_path / "file.h5")
        assert h5td.batch_size == (3,)
        assert h5td["info"].batch_size == (3,)
        with warnings.catch_warnings():
            # the strings of a stack are read as str
            warnings.simplefilter("error")
            assert h5td.entry_class("text") is NonTensorStack
            text = h5td.get("text")
            assert isinstance(text, NonTensorStack)
            assert text.batch_size == (3,)
            assert text.tolist() == ["a", "b", "c"]
            assert h5td[1]["text"] == "b"
            assert h5td.get(("n", "grid")).batch_size == (3, 2)
            assert h5td.get(("n", "grid")).tolist() == grid.tolist()
            assert h5td[2]["n", "grid"] == ["20", "21"]
            assert h5td.get("ints").tolist() == [1, 2, 3]
            assert h5td.get("bytes").tolist() == [b"a", b"bb", b"c"]
            assert h5td.to_tensordict()["text"] == ["a", "b", "c"]
            assert h5td.to_tensordict()["info", "mission"] == ["u", "v", "w"]
            copy = h5td.clone(newfile=tmp_path / "copy.h5")
            assert copy.get("text").tolist() == ["a", "b", "c"]
        # a stack is written whole: an in-place write raises, a whole one works
        with pytest.raises(RuntimeError, match="in place"):
            copy.set_at_("text", "q", 0)
        assert copy.get("text").tolist() == ["a", "b", "c"]
        copy["text"] = NonTensorStack("x", "yy", "z")
        assert copy.get("text").tolist() == ["x", "yy", "z"]
        # values that h5 cannot keep exactly raise
        with pytest.raises(TypeError, match="single type"):
            copy.set("mixed", NonTensorStack("a", 1, "c"))
        with pytest.raises(ValueError, match="NUL"):
            copy.set("nul", NonTensorStack("a\x00b", "c", "d"))
        assert "nul" not in copy.keys()
        copy.close()
        h5td.close()

    def test_h5_foreign_column_as_stack(self, tmp_path):
        # a string column that another tool wrote, one string per row, reads
        # as a NonTensorStack of its rows with non_tensor_as_stack=True (#2545)
        with h5py.File(tmp_path / "file.h5", "w") as f:
            f["pos"] = np.zeros(4, dtype=np.float32)
            strings = ["go left", "go right", "stop", "wait"]
            f.create_dataset("mission", data=strings, dtype=h5py.string_dtype())
            f.create_dataset("name", data="episode", dtype=h5py.string_dtype())
            f["info/x"] = np.zeros((4, 2), dtype=np.float32)
            f["info/s"] = np.array([b"a", b"b", b"c", b"d"])
            f["obs/y"] = np.zeros(4, dtype=np.float32)
            f["obs/s"] = np.array([b"a", b"b", b"c", b"d"])
            # how tensordict writes a NonTensorData of a list
            f["l"] = np.arange(4).astype(h5py.opaque_dtype(np.dtype("int64")))
        h5td = PersistentTensorDict.from_h5(tmp_path / "file.h5")
        # the default is unchanged: one value holds the whole column
        assert h5td.entry_class("mission") is NonTensorData
        assert h5td[1:3].get("mission").data.tolist() == [s.encode() for s in strings]
        h5td.close()

        h5td = PersistentTensorDict.from_h5(
            tmp_path / "file.h5", non_tensor_as_stack=True
        )
        assert h5td.batch_size == (4,)
        assert h5td.entry_class("mission") is NonTensorStack
        mission = h5td.get("mission")
        assert isinstance(mission, NonTensorStack)
        assert mission.batch_size == (4,)
        # decoded as the NonTensorData would be: bytes
        assert mission.tolist() == [b"go left", b"go right", b"stop", b"wait"]
        assert h5td[1:3].get("mission").tolist() == [b"go right", b"stop"]
        assert h5td[2]["mission"] == b"stop"
        assert h5td.get_at("mission", 1).data == b"go right"
        # a column that does not have the rows of the batch stays one value
        assert h5td.entry_class("name") is NonTensorData
        assert h5td["name"] == b"episode"
        # a value that tensordict wrote stays one value
        assert h5td.entry_class("l") is NonTensorData
        assert h5td[1]["l"].tolist() == [0, 1, 2, 3]
        # the rows of a nested column are those of its own tensordict
        assert h5td["info"].batch_size == (4, 2)
        assert h5td.entry_class(("info", "s")) is NonTensorData
        assert isinstance(h5td.get(("info", "s")), NonTensorData)
        assert h5td.entry_class(("obs", "s")) is NonTensorStack
        assert h5td["obs"][1]["s"] == b"b"
        assert h5td[1]["obs", "s"] == b"b"
        assert h5td.to_tensordict()[1:3]["mission"] == [b"go right", b"stop"]
        assert h5td.clone(False)[3]["mission"] == b"wait"
        h5td.close()

    # #3823: apply_ raised after a partial write on a string dataset that h5py wrote
    @pytest.mark.parametrize("kind", ["vlen", "S3", "utf8_3"])
    @pytest.mark.parametrize("shape", [(), (1,), (3,)])
    @pytest.mark.parametrize(
        "call", ["apply_", "apply", "named_apply", "set_read", "set_new"]
    )
    def test_h5_foreign_strings_write_back(self, tmp_path, kind, shape, call):
        dtype = {
            "vlen": h5py.string_dtype(),
            "S3": "S3",
            "utf8_3": h5py.string_dtype("utf-8", 3),
        }[kind]
        size = int(np.prod(shape))
        words = np.array([b"ann", b"bob", b"cy"][:size]).reshape(shape)
        path = tmp_path / "file.h5"
        with h5py.File(path, "w") as f:
            f["a"] = np.zeros(3, dtype=np.float32)
            f.create_dataset("names", shape, dtype=dtype)[()] = np.array(
                words.tolist(), dtype=dtype
            )
            f["z"] = np.zeros(3, dtype=np.float32)
        h5td = PersistentTensorDict(filename=path, mode="r+")
        expected, ones = words, np.ones(3, dtype=np.float32)
        if call == "apply_":
            h5td.apply_(lambda x: x + 1)
        elif call == "apply":
            assert h5td.apply(lambda x: x + 1, inplace=True) is h5td
        elif call == "named_apply":
            h5td.named_apply(lambda key, x: x + 1, inplace=True)
        elif call == "set_read":
            h5td.set_("names", h5td["names"])
            ones = np.zeros(3, dtype=np.float32)
        else:
            new = [b"xx", b"yy", b"zz"][:size]
            if kind == "vlen":
                # an object array, as h5py reads a variable-length dataset
                value = np.array(new, dtype=object).reshape(shape)
            else:
                value = np.array(new, dtype=dtype).reshape(shape)
            h5td.set_("names", value)
            expected, ones = np.array(new).reshape(shape), np.zeros(3, np.float32)
        h5td.close()
        with h5py.File(path, "r") as f:
            assert f["names"].dtype == np.dtype(dtype)
            assert h5py.check_string_dtype(f["names"].dtype) == (
                h5py.check_string_dtype(np.dtype(dtype))
            )
            assert f["names"].shape == shape
            assert np.array(f["names"][()]).tolist() == expected.tolist()
            assert dict(f["names"].attrs) == {}
            np.testing.assert_array_equal(f["a"][()], ones)
            np.testing.assert_array_equal(f["z"][()], ones)

    # #3989: a locked file read the old strings after set_ wrote them
    @pytest.mark.parametrize("kind", ["vlen", "S3", "utf8_3"])
    def test_h5_foreign_strings_set_locked(self, tmp_path, kind):
        dtype = {
            "vlen": h5py.string_dtype(),
            "S3": "S3",
            "utf8_3": h5py.string_dtype("utf-8", 3),
        }[kind]
        path = tmp_path / "file.h5"
        with h5py.File(path, "w") as f:
            f.create_dataset("names", (), dtype=dtype)[()] = np.array(
                b"ann", dtype=dtype
            )
        h5td = PersistentTensorDict(filename=path, mode="r+").lock_()
        assert h5td.detach()["names"] == b"ann"
        # an object array, as h5py reads a variable-length dataset
        h5td.set_("names", np.array(b"xx", dtype=object if kind == "vlen" else dtype))
        assert h5td.detach()["names"] == b"xx"
        h5td.close()

    # #3823: values that h5py cannot write raise as before, with nothing written
    @pytest.mark.parametrize(
        "kind,value,error",
        [
            ["vlen", np.array(["a\udcff"] * 3, dtype=object), TypeError],
            ["vlen", np.array([b"a\x00"] * 3, dtype=object), TypeError],
            ["vlen", np.array([b"a", "b", b"c"], dtype=object), TypeError],
            ["vlen", np.array([b"a"] * 4, dtype=object), TypeError],
            ["S3", np.array([b"long"] * 3), OSError],
            ["S3", np.array([b"a"] * 3, dtype=object), TypeError],
            ["utf8_3", np.array([b"a"] * 3), OSError],
        ],
    )
    def test_h5_foreign_strings_write_back_raises(self, tmp_path, kind, value, error):
        dtype = {
            "vlen": h5py.string_dtype(),
            "S3": "S3",
            "utf8_3": h5py.string_dtype("utf-8", 3),
        }[kind]
        path = tmp_path / "file.h5"
        words = [b"ann", b"bob", b"cy"]
        with h5py.File(path, "w") as f:
            f.create_dataset("names", (3,), dtype=dtype)[()] = np.array(
                words, dtype=dtype
            )
        h5td = PersistentTensorDict(filename=path, mode="r+")
        with pytest.raises(error) as info:
            h5td.set_("names", value)
        assert info.value.__context__ is None
        h5td.close()
        with h5py.File(path, "r") as f:
            assert f["names"][()].tolist() == words

    # #3823: a read-only file and the strings that tensordict wrote are unchanged
    def test_h5_foreign_strings_write_back_unchanged(self, tmp_path):
        path = tmp_path / "file.h5"
        with h5py.File(path, "w") as f:
            f.create_dataset("names", data=[b"ann", b"bob"], dtype=h5py.string_dtype())
        h5td = PersistentTensorDict(filename=path, mode="r")
        with pytest.raises(TypeError, match="opaque"):
            h5td.set_("names", h5td["names"])
        h5td.close()
        h5td = PersistentTensorDict(filename=path, mode="r+")
        h5td.set("text", NonTensorStack("a", "b"))
        h5td.set("blob", NonTensorData(np.array([b"ab", b"cd"])))
        h5td.set_("blob", NonTensorData(np.array([b"ef", b"gh"])))
        h5td.set_("text", NonTensorStack("c", "d"))
        assert h5td.get("text").tolist() == ["c", "d"]
        assert h5td.get("blob").data.tolist() == [b"ef", b"gh"]
        h5td.close()
        with h5py.File(path, "r") as f:
            assert h5py.check_opaque_dtype(f["blob"].dtype)

    # #3840: a nested list of different strings was written as its first string
    @pytest.mark.parametrize(
        "value", [[["a"], ["b"], ["c"]], [["a", "a"], ["b", "c"], ["d", "e"]]]
    )
    @pytest.mark.parametrize("target", ["new", "str", "stack", "names"])
    def test_h5_set_nested_strings(self, tmp_path, value, target):
        path = tmp_path / "file.h5"
        with h5py.File(path, "w") as f:
            f.create_dataset("names", data=["ann", "bob"], dtype=h5py.string_dtype())
        h5td = PersistentTensorDict(filename=path, mode="r+")
        h5td.set("str", "x")
        h5td.set("stack", ["x", "y"])
        if target == "new":
            h5td.set(target, value)
        elif target == "names":
            # set replaces a dataset that h5py wrote
            with pytest.warns(UserWarning, match="Replacing an array"):
                h5td.set(target, value)
        else:
            h5td.set_(target, value)
        assert h5td.get(target).tolist() == value
        h5td.close()
        h5td = PersistentTensorDict(filename=path, mode="r")
        assert isinstance(h5td.get(target), NonTensorStack)
        assert h5td.get(target).tolist() == value
        h5td.close()

    # #3840: set_ wrote the first string into every element of a string
    # dataset that h5py wrote; it raises as TensorDict.set_ does
    @pytest.mark.parametrize("kind", ["vlen", "S3"])
    @pytest.mark.parametrize("shape", [(), (3,)])
    def test_h5_set_nested_strings_foreign_raises(self, tmp_path, kind, shape):
        dtype = h5py.string_dtype() if kind == "vlen" else "S3"
        words = np.array([b"ann", b"bob", b"cy"][: int(np.prod(shape))]).reshape(shape)
        path = tmp_path / "file.h5"
        with h5py.File(path, "w") as f:
            f.create_dataset("names", shape, dtype=dtype)[()] = np.array(
                words.tolist(), dtype=dtype
            )
        h5td = PersistentTensorDict(filename=path, mode="r+")
        with pytest.raises(
            ValueError,
            match="Failed to update 'names' in tensordict PersistentTensorDict",
        ) as info:
            h5td.set_("names", [["a"], ["b"], ["c"]])
        # the error of TensorDict.set_
        assert type(info.value).__name__ == "_InplaceWriteError"
        h5td.close()
        with h5py.File(path, "r") as f:
            assert np.array(f["names"][()]).tolist() == words.tolist()
            assert dict(f["names"].attrs) == {}

    # #3840: a uniform nested list, a float dataset and a read-only file keep
    # their behavior
    def test_h5_set_nested_strings_unchanged(self, tmp_path):
        path = tmp_path / "file.h5"
        with h5py.File(path, "w") as f:
            f.create_dataset("names", data=["ann", "bob"], dtype=h5py.string_dtype())
            f["x"] = np.zeros(2)
        h5td = PersistentTensorDict(filename=path, mode="r+")
        with pytest.raises(ValueError, match="could not convert") as info:
            h5td.set_("x", [["a"], ["b"]])
        assert type(info.value) is ValueError
        h5td.set_("names", [["a"], ["a"]])
        h5td.close()
        h5td = PersistentTensorDict(filename=path, mode="r")
        with pytest.raises(OSError, match="no write intent"):
            h5td.set_("names", [["b"], ["c"]])
        h5td.close()
        with h5py.File(path, "r") as f:
            assert f["names"].asstr()[()].tolist() == ["a", "a"]
            assert f["x"][()].tolist() == [0.0, 0.0]

    # #3840: a nested list was written as its first value if the values of its
    # first inner list are equal, and td[key] read only the first string
    @pytest.mark.parametrize(
        "value",
        [
            [["a", "a"], ["b", "b"]],
            [[b"a", b"a"], [b"b", b"b"]],
            [[1, 1], [2, 2]],
            [[0.5, 0.5], [1.5, 1.5]],
            [[True, True], [False, False]],
            [[1, 1], [1, 2]],
            [[[1, 1], [1, 1]], [[1, 1], [2, 2]]],
        ],
        ids=str,
    )
    @pytest.mark.parametrize("write", ["to_h5", "set", "set_"])
    def test_h5_nested_values(self, tmp_path, value, write):
        path = tmp_path / "file.h5"
        td = TensorDict(s=NonTensorStack.from_list(value), batch_size=[2])
        if write == "to_h5":
            h5td = td.to_h5(path)
        else:
            h5td = PersistentTensorDict(filename=path, mode="w", batch_size=[2])
            if write == "set_":
                h5td.set("s", "x")
            getattr(h5td, write)("s", td.get("s"))
        assert h5td["s"] == td["s"] == value
        h5td.close()
        h5td = PersistentTensorDict(filename=path, mode="r", batch_size=[2])
        assert h5td["s"] == value
        assert h5td.get("s").tolist() == value
        assert h5td.to_tensordict()["s"] == value
        assert h5td[1]["s"] == value[1]
        h5td.close()

    # #3840: a nested list of equal values is still stored as one value
    @pytest.mark.parametrize(
        "value", [[[1, 1], [1, 1]], [[0.5], [0.5, 0.5]], [[[True]], [[True]]]], ids=str
    )
    def test_h5_nested_equal_values_unchanged(self, tmp_path, value):
        path = tmp_path / "file.h5"
        h5td = PersistentTensorDict(filename=path, mode="w", batch_size=[2])
        h5td.set("s", NonTensorStack.from_list(value))
        h5td.set_("s", NonTensorStack.from_list(value))
        first = np.array(value[0]).flat[0]
        assert h5td["s"] == first
        h5td.close()
        with h5py.File(path, "r") as f:
            assert f["s"].shape == ()
            assert f["s"][()] == first

    # #3840: a list that h5 cannot hold was written as its first value; it
    # raises, and the file keeps what it held
    @pytest.mark.parametrize(
        "value, error",
        [
            ([["a"], ["b", "c"]], TypeError),
            ([[1], [2, 3]], ValueError),
            ([["a", "a"], [1, 1]], TypeError),
        ],
        ids=str,
    )
    @pytest.mark.parametrize("target", ["new", "str", "names"])
    def test_h5_nested_values_raise(self, tmp_path, value, error, target):
        path = tmp_path / "file.h5"
        with h5py.File(path, "w") as f:
            f.create_dataset("names", data=["ann", "bob"], dtype=h5py.string_dtype())
        h5td = PersistentTensorDict(filename=path, mode="r+")
        h5td.set("str", "x")
        value = NonTensorStack.from_list(value)
        with pytest.raises(error):
            h5td.set(target, value)
        if target != "new":
            with pytest.raises((error, ValueError)):
                h5td.set_(target, value)
        h5td.close()
        with h5py.File(path, "r") as f:
            assert sorted(f) == ["names", "str"]
            assert f["names"].asstr()[()].tolist() == ["ann", "bob"]
            assert f["str"].asstr()[()] == "x"

    # #3840: set_ wrote the first value into every element of a dataset that
    # takes it; it raises as TensorDict.set_ does
    @pytest.mark.parametrize(
        "dtype, value",
        [
            ([("x", "f4"), ("y", "i4")], [[7, 7], [9, 9]]),
            ([("x", "f4"), ("y", "i4")], [[7], [9, 9]]),
            ("V2", [[7, 7], [9, 9]]),
            ("?", [["a"], ["b"]]),
            ("f8", [["1.5"], ["2.5"]]),
            ("i4", [["1", "1"], ["2", "2"]]),
            ("M8[s]", [[1, 1], [2, 2]]),
            ("M8[s]", [[np.datetime64("2020")], [np.datetime64("2021")]]),
        ],
        ids=str,
    )
    def test_h5_set_nested_values_foreign_raises(self, tmp_path, dtype, value):
        path = tmp_path / "file.h5"
        data = np.zeros(2, dtype)
        if data.dtype.kind == "M":
            data = data.astype(h5py.opaque_dtype(data.dtype))
        with h5py.File(path, "w") as f:
            f["c"] = data
        h5td = PersistentTensorDict(filename=path, mode="r+")
        with pytest.raises(ValueError, match="Failed to update 'c'"):
            h5td.set_("c", NonTensorStack.from_list(value))
        h5td.close()
        with h5py.File(path, "r") as f:
            assert f["c"].dtype == data.dtype
            assert f["c"][()].tolist() == data.tolist()

    # #3840: a stack with a MetaData raised, and it still does over another
    # tool's array, also if its values are equal
    @pytest.mark.parametrize("cls", [NonTensorData, MetaData])
    @pytest.mark.parametrize(
        "dtype, value",
        [("?", "a"), ("S3", "a"), ("V2", 7), ([("x", "f4")], 7), ("M8[s]", "2020")],
    )
    def test_h5_set_equal_metadata_foreign_raises(self, tmp_path, dtype, value, cls):
        path = tmp_path / "file.h5"
        data = np.zeros(2, dtype)
        if data.dtype.kind == "M":
            data = data.astype(h5py.opaque_dtype(data.dtype))
        with h5py.File(path, "w") as f:
            f["c"] = data
        h5td = PersistentTensorDict(filename=path, mode="r+", batch_size=[2])
        stack = NonTensorStack(cls(value), MetaData(value))
        with pytest.raises(ValueError, match="Failed to update 'c'"):
            h5td.set_("c", stack)
        with pytest.raises(RuntimeError, match="in place"):
            h5td.set_at_("c", stack, slice(None))
        h5td.close()
        with h5py.File(path, "r") as f:
            assert f["c"][()].tolist() == data.tolist()

    # #3840: a stack with a MetaData replaces an entry that tensordict wrote. One
    # value for all could lose its type or its end in the old array
    @pytest.mark.parametrize("cls", [NonTensorData, MetaData])
    @pytest.mark.parametrize("old, new", [(7, "1"), (b"x", "ab"), ("x", "a")])
    def test_h5_set_equal_metadata_own_entry(self, tmp_path, old, new, cls):
        h5td = PersistentTensorDict(
            filename=tmp_path / "file.h5", mode="w", batch_size=[2]
        )
        h5td.set("s", NonTensorData(old))
        h5td.set_("s", NonTensorStack(cls(new), MetaData(new)))
        assert h5td["s"] == new
        assert h5td.get("s").tolist() == [new, new]
        h5td.close()

    # #3840: a stack with a MetaData, and a nested list whose first inner list
    # holds one value, raise if the file would give another value back
    @pytest.mark.parametrize("write", ["set", "set_"])
    @pytest.mark.parametrize(
        "value",
        [
            NonTensorStack(MetaData((1, 2)), MetaData((1, 2))),
        ],
    )
    def test_h5_set_unstorable_values_raises(self, tmp_path, value, write):
        h5td = PersistentTensorDict(
            filename=tmp_path / "file.h5", mode="w", batch_size=[2]
        )
        h5td.set("s", NonTensorData(7))
        with pytest.raises((TypeError, ValueError)):
            getattr(h5td, write)("s", value)
        assert h5td["s"] == 7
        h5td.close()

    # #4089: h5 dropped the NUL characters at the end of bytes
    @pytest.mark.parametrize("write", ["to_h5", "set", "set_"])
    @pytest.mark.parametrize(
        "value",
        [
            NonTensorData(b"\0", batch_size=[2]),
            NonTensorData(b"a\0b\0\0", batch_size=[2]),
            NonTensorData(b"x" * 299 + b"\0", batch_size=[2]),
            NonTensorStack(b"a\0", b"b\0"),
            NonTensorStack(b"", b"\0"),
            NonTensorStack(b"a", b"a\0"),
            NonTensorStack(b"x" * 299 + b"\0", b"\0"),
            # #4094 made these raise
            NonTensorStack(MetaData(b"a"), MetaData(b"b\0")),
            NonTensorStack(MetaData(b"a\0"), MetaData(b"a\0")),
            NonTensorStack.from_list([[b"a", b"a"], [b"b\0", b"b"]]),
        ],
    )
    def test_h5_bytes_keep_nul(self, tmp_path, value, write):
        path = tmp_path / "file.h5"
        td = TensorDict(x=torch.zeros(2), batch_size=[2])
        if write == "to_h5":
            h5td = td.set("s", value).to_h5(path)
        else:
            h5td = td.to_h5(path)
            h5td.set("s", NonTensorStack("x", "y"))
            getattr(h5td, write)("s", value)
        expected = value.tolist()
        assert h5td.get("s").tolist() == expected
        assert h5td.to_tensordict().get("s").tolist() == expected
        assert [h5td[i].get("s").tolist() for i in range(2)] == expected
        h5td.rename_key_("s", "t")
        other = PersistentTensorDict(
            filename=tmp_path / "other.h5", mode="w", batch_size=[2]
        )
        other.update(h5td)
        assert other.get("t").tolist() == expected
        other.close()
        clone = h5td.clone(newfile=tmp_path / "clone.h5")
        assert clone.get("t").tolist() == expected
        clone.close()
        h5td.close()
        h5td = PersistentTensorDict(filename=path, mode="r", batch_size=[2])
        assert h5td.get("t").tolist() == expected
        # a pickle of an np.bytes_ would drop the NUL characters again
        data = pickle.loads(pickle.dumps(h5td.to_tensordict()))
        assert data.get("t").tolist() == expected
        h5td.close()

    # #4089: a file gives b"ab\0" as bytes and b"ab" as np.bytes_; a stack of
    # both, or of two np.bytes_, is a list of bytes
    @pytest.mark.parametrize("write", ["to_h5", "set", "set_"])
    @pytest.mark.parametrize("lazy", [False, True])
    @pytest.mark.parametrize("values", [[b"ab", b"ab\0"], [b"ab", b"cd"]])
    def test_h5_bytes_nul_two_files(self, tmp_path, values, lazy, write):
        files = [
            TensorDict(s=value, x=torch.zeros(3)).to_h5(tmp_path / f"{i}.h5")
            for i, value in enumerate(values)
        ]
        if lazy:
            td = lazy_stack(files)
        else:
            td = torch.stack([file.to_tensordict() for file in files])
        if write == "to_h5":
            h5td = td.to_h5(tmp_path / "out.h5")
        else:
            h5td = PersistentTensorDict(
                filename=tmp_path / "out.h5", mode="w", batch_size=[2]
            )
            h5td.set("s", NonTensorStack("x", "y"))
            getattr(h5td, write)("s", td.get("s"))
        assert h5td.get("s").tolist() == values
        for file in (*files, h5td):
            file.close()

    # #4089: a write in place updates or removes the length of the old value
    @pytest.mark.parametrize(
        "values",
        [
            [b"ab", b"a\0", b"cd", b"\0\0", np.array(b"a", dtype="S2")],
            [b"\0", b"", b"\0", b"a", b""],
        ],
    )
    def test_h5_bytes_nul_in_place(self, tmp_path, values):
        h5td = PersistentTensorDict(filename=tmp_path / "file.h5", mode="w")
        h5td["s"] = values[0]
        for value in values:
            h5td.set_("s", NonTensorData(value))
            assert h5td["s"] == value
        assert dict(h5td.file["s"].attrs) == {}
        h5td.close()

    # #4089: over a string of another tool, of fixed or variable length
    @pytest.mark.parametrize("old", [np.array(b"wxyz"), "wxyz"])
    def test_h5_bytes_nul_foreign(self, tmp_path, old):
        with h5py.File(tmp_path / "file.h5", "w") as f:
            f["s"] = old
        h5td = PersistentTensorDict(filename=tmp_path / "file.h5", mode="r+")
        for value in (b"a\0", b"abc", b"abc\0", b"", b"wxyz"):
            h5td.set_("s", NonTensorData(value))
            assert h5td["s"] == value
        h5td.close()

    # #4089: the file has no room for the lengths of so many values, so the
    # write raises before the old entry is deleted
    @pytest.mark.parametrize("write", ["set", "set_"])
    def test_h5_bytes_nul_long_list(self, tmp_path, write):
        n = 32_001
        h5td = PersistentTensorDict(
            filename=tmp_path / "file.h5", mode="w", batch_size=[2, n]
        )
        h5td.set("s", NonTensorData(7, batch_size=[2, n]))
        value = NonTensorStack(
            NonTensorData(b"a", batch_size=[n]), NonTensorData(b"a\0", batch_size=[n])
        )
        with pytest.raises(ValueError, match="NUL characters at the end of bytes"):
            getattr(h5td, write)("s", value)
        assert h5td["s"] == 7
        # values of one length need no list of lengths
        value = NonTensorStack(
            NonTensorData(b"ab", batch_size=[n]), NonTensorData(b"a\0", batch_size=[n])
        )
        getattr(h5td, write)("s", value)
        assert h5td.get("s").tolist() == value.tolist()
        h5td.close()

    # #3840: strings still replace datetimes, as the write of one string does
    @pytest.mark.parametrize("value", [["a", "b"], ["2020-01-01", "2021-01-01"]])
    def test_h5_set_nested_strings_over_datetimes(self, tmp_path, value):
        h5td = PersistentTensorDict(
            filename=tmp_path / "file.h5", mode="w", batch_size=[2]
        )
        h5td.set("s", np.datetime64("2000-01-01"))
        value = [[value[0]] * 2, [value[1]] * 2]
        h5td.set_("s", NonTensorStack.from_list(value))
        assert h5td["s"] == value
        h5td.close()

    # #3840: a stack of a value with a batch size and an inner stack, and a
    # stack of MetaData, still raise in place over a tensor or a sub-tensordict
    @pytest.mark.parametrize("key", ["x", "sub"])
    @pytest.mark.parametrize("write", ["set_", "__setitem__"])
    @pytest.mark.parametrize("cls", [NonTensorData, MetaData])
    def test_h5_set_stack_keeps_tensors(self, tmp_path, key, write, cls):
        td = TensorDict(x=torch.ones(2), sub={"w": torch.ones(2, 3)}, batch_size=[2])
        h5td = td.to_h5(tmp_path / "file.h5")
        if cls is MetaData:
            value = NonTensorStack(MetaData("a"), MetaData("b"))
        else:
            value = NonTensorStack(
                NonTensorData("a", batch_size=[2]), NonTensorStack("b", "b")
            )
        with pytest.raises((TypeError, ValueError)):
            getattr(h5td, write)(key, value)
        assert (h5td.to_tensordict() == td).all()
        h5td.close()

    # #3840: set_ over a key that holds a sub-tensordict raises as before
    def test_h5_set_nested_strings_group_unchanged(self, tmp_path):
        h5td = PersistentTensorDict(filename=tmp_path / "file.h5", mode="w")
        h5td["sub"] = TensorDict(x=torch.zeros(3), batch_size=[3])
        with pytest.raises(TypeError, match="A name should be string or bytes"):
            h5td.set_("sub", [["a"], ["b"], ["c"]])
        assert h5td["sub", "x"].tolist() == [0.0, 0.0, 0.0]
        h5td.close()

    # #3848: strings that h5 cannot hold raise before the old entry is deleted
    @pytest.mark.parametrize("write", ["set", "set_"])
    @pytest.mark.parametrize("key", ["k", ("g", "k")])
    @pytest.mark.parametrize("cls", [NonTensorData, MetaData])
    @pytest.mark.parametrize(
        "value, error",
        [
            (["a\0", "a\0"], ValueError),
            (["a", "b\0"], ValueError),
            (["\udcff", "\udcff"], UnicodeEncodeError),
            (["a", "\udcff"], UnicodeEncodeError),
        ],
        ids=ascii,
    )
    def test_h5_set_unstorable_strings_keeps_entry(
        self, tmp_path, value, error, cls, key, write
    ):
        h5td = PersistentTensorDict(
            filename=tmp_path / "file.h5", mode="w", batch_size=[2]
        )
        h5td.set(key, NonTensorStack("x", "y"))
        with pytest.raises(error):
            getattr(h5td, write)(key, NonTensorStack(*map(cls, value)))
        assert h5td.get(key).tolist() == ["x", "y"]
        h5td.close()

    # #4132: h5py cannot store most subclasses of str. The write raised, and
    # over a list it had deleted the old entry
    @pytest.mark.parametrize(
        "write",
        [
            lambda td, value: td.__setitem__("k", value),
            lambda td, value: td.set("k", value),
            lambda td, value: td.set_("k", value),
            lambda td, value: td.update({"k": value}),
            lambda td, value: td.update({"k": value}, inplace=True),
        ],
        ids=["setitem", "set", "set_", "update", "update_inplace"],
    )
    @pytest.mark.parametrize(
        "old", [["ann", "bob"], [b"ann", b"bob"], [1, 2]], ids=["str", "bytes", "int"]
    )
    @pytest.mark.parametrize(
        "value, text",
        [
            (np.str_("cy"), "cy"),
            (_Split.TRAIN, "train"),
            (_LyingStr("cy"), "cy"),
            ([_Split.TRAIN, _Split.TRAIN], "train"),
            (MetaData(np.str_("cy")), "cy"),
            ([_Split.TRAIN, _Split.TEST], ["train", "test"]),
            ([_LyingStr("cy"), "di"], ["cy", "di"]),
            ([["cy", "di"], ["ed", np.str_("flo")]], [["cy", "di"], ["ed", "flo"]]),
        ],
        ids=repr,
    )
    def test_h5_set_str_subclass(self, tmp_path, value, text, old, write):
        files = []
        for i, new in enumerate((value, text)):
            path = tmp_path / f"{i}.h5"
            h5td = PersistentTensorDict(filename=path, mode="w", batch_size=[2])
            h5td.set("k", NonTensorStack(*old))
            write(h5td, new)
            h5td.close()
            with h5py.File(path, "r") as f:
                node = f["k"]
                attrs = {name: np.array(v).tolist() for name, v in node.attrs.items()}
                files.append((node.dtype, node.asstr()[()], attrs))
        # the same file as with a plain str
        assert files[0][0] == files[1][0]
        assert np.array(files[0][1]).tolist() == np.array(files[1][1]).tolist() == text
        assert files[0][2] == files[1][2] != {}

    # #4132: these raised too, without a loss
    @pytest.mark.parametrize("value", [np.str_("cy"), _LyingStr("cy")], ids=repr)
    def test_h5_save_str_subclass(self, tmp_path, value):
        g = TensorDict(k=[value, "di"], batch_size=[2])
        td = TensorDict(x=torch.zeros(2), k=value, g=g)
        for i, save in enumerate((TensorDict.to_h5, PersistentTensorDict.from_dict)):
            h5td = save(td, tmp_path / f"{i}.h5")
            h5td.setdefault("new", value)
            assert h5td["k"] == h5td["new"] == "cy"
            assert h5td["g", "k"] == ["cy", "di"]
            h5td.close()

    # #4132: a string that h5 cannot hold raises as a plain str does
    @pytest.mark.parametrize("write", ["set", "set_"])
    @pytest.mark.parametrize(
        "value, error",
        [
            (_LyingStr("a\0"), ValueError),
            ([np.str_("a"), np.str_("b\0")], ValueError),
            (_LyingStr("\udcff"), UnicodeEncodeError),
            (["a", _LyingStr("\udcff")], UnicodeEncodeError),
        ],
        ids=ascii,
    )
    def test_h5_set_unstorable_str_subclass(self, tmp_path, value, error, write):
        h5td = PersistentTensorDict(
            filename=tmp_path / "file.h5", mode="w", batch_size=[2]
        )
        h5td.set("k", NonTensorStack("x", "y"))
        with pytest.raises(error):
            getattr(h5td, write)("k", value)
        assert h5td.get("k").tolist() == ["x", "y"]
        h5td.close()

    # #4132: over a number entry, h5py asks the object for its number
    @pytest.mark.parametrize(
        "write, rows",
        [
            (lambda td, value: td.__setitem__("k", value), [1, 1]),
            (lambda td, value: td.set_("k", value), [1, 1]),
            (lambda td, value: td.update({"k": value}, inplace=True), [1, 1]),
            (lambda td, value: td.set_at_("k", value, 0), [1, 0]),
            (lambda td, value: td.__setitem__(0, TensorDict(k=value)), [1, 0]),
        ],
        ids=["setitem", "set_", "update_inplace", "set_at_", "setitem_index"],
    )
    @pytest.mark.parametrize("dtype", [torch.int64, torch.float32], ids=str)
    def test_h5_set_str_subclass_over_numbers(self, tmp_path, dtype, write, rows):
        td = TensorDict(k=torch.zeros(2, dtype=dtype), batch_size=[2])
        h5td = td.to_h5(tmp_path / "file.h5")
        write(h5td, _Level.HIGH)
        assert h5td["k"].tolist() == rows
        h5td.close()

    # #4132: h5py converts the object itself to the dtype of the file's options
    def test_h5_set_str_subclass_with_dtype(self, tmp_path):
        h5td = PersistentTensorDict(
            filename=tmp_path / "file.h5", mode="w", batch_size=[], dtype="f4"
        )
        for _ in range(2):
            h5td["k"] = _Level.HIGH
            assert h5td.file["k"].dtype == np.float32
            assert h5td.file["k"][()] == 1
        h5td.close()

    # #4132: a single string has no dims to compress (#4119)
    @pytest.mark.parametrize("value", [np.str_("cy"), _Split.TRAIN], ids=repr)
    def test_h5_set_str_subclass_with_compression(self, tmp_path, value):
        td = TensorDict(k=["ann", "bob"], batch_size=[2])
        h5td = td.to_h5(tmp_path / "file.h5", compression="gzip")
        for key in ("k", "new"):
            h5td[key] = value
            assert h5td[key] == str.__str__(value)
        h5td.close()

    # #4132: these options do not fit the list, which h5py says only after the
    # old entry is deleted
    @pytest.mark.parametrize(
        "options",
        [
            {"chunks": (9, 9, 9)},
            {"dtype": "f4"},
            {"fletcher32": True},
            {"maxshape": (None,)},
        ],
        ids=str,
    )
    def test_h5_set_str_subclass_list_with_options(self, tmp_path, options):
        path = tmp_path / "file.h5"
        TensorDict(k=["x", "y"], batch_size=[2]).to_h5(path).close()
        h5td = PersistentTensorDict(filename=path, mode="r+", batch_size=[2], **options)
        value = [[_Split.TRAIN, "a"], ["b", np.str_("c")]]
        for key in ("k", "new"):
            with pytest.raises(TypeError, match="Cannot write a NonTensorStack"):
                h5td[key] = value
        assert list(h5td.keys()) == ["k"]
        assert h5td.get("k").tolist() == ["x", "y"]
        h5td.close()

    # #4090: HDF5 ends a path at its first NUL character, so these writes
    # replaced the entry "old", or created an entry under a shorter key
    @pytest.mark.parametrize(
        "key",
        ["old\0new", ("g", "old\0new"), ("old\0new", "x"), ("new", "a\0"), "a\0"],
        ids=repr,
    )
    @pytest.mark.parametrize(
        "write",
        [
            lambda td, key: td.set(key, torch.ones(2)),
            lambda td, key: td.set(key, TensorDict(x=torch.ones(2), batch_size=[2])),
            lambda td, key: td.update({key: "text"}),
            lambda td, key: td.setdefault(key, torch.ones(2)),
            lambda td, key: td.create_nested(key),
            lambda td, key: td.rename_key_("z", key),
            lambda td, key: lazy_stack([td, td]).set(key, torch.ones(2, 2)),
        ],
        ids=[
            "set",
            "set_td",
            "update",
            "setdefault",
            "create_nested",
            "rename_key_",
            "lazy_stack",
        ],
    )
    def test_h5_write_key_with_nul_raises(self, tmp_path, write, key):
        td = TensorDict(old=torch.zeros(2), z=torch.zeros(2), batch_size=[2])
        td["g"] = td.copy()
        h5td = td.to_h5(tmp_path / "file.h5")
        with pytest.raises(ValueError, match="cannot hold a NUL character"):
            write(h5td, key)
        assert set(h5td.keys(True)) == set(td.keys(True))
        assert (h5td == td).all()
        h5td.close()

    # #4090: these calls read, changed, moved, or deleted the entry "old"
    @pytest.mark.parametrize("key", ["old\0new", ("g", "old\0new")], ids=repr)
    def test_h5_key_with_nul_is_missing(self, tmp_path, key):
        td = TensorDict(old=torch.zeros(2), batch_size=[2])
        td["g"] = td.copy()
        h5td = td.to_h5(tmp_path / "file.h5")
        assert key not in h5td.keys(True)
        assert h5td.get(key, None) is None
        assert h5td.pop(key, None) is None
        for call in (
            lambda: h5td[key],
            lambda: h5td.set_(key, torch.ones(2)),
            lambda: h5td.set_at_(key, 1.0, 0),
            lambda: h5td.rename_key_(key, "new"),
            lambda: h5td.del_(key),
        ):
            with pytest.raises(KeyError):
                call()
        assert set(h5td.keys(True)) == set(td.keys(True))
        assert (h5td == td).all()
        h5td.close()

    # #4090: from_dict, which to_h5 calls, saved one of the two entries. It
    # raises before it creates a file or empties an existing one
    @pytest.mark.parametrize(
        "source",
        [
            {"old": torch.zeros(2), "old\0new": torch.ones(2)},
            {"old": torch.zeros(2), "g": {"old\0new": {}}},
        ],
        ids=["leaf", "empty"],
    )
    @pytest.mark.parametrize(
        "cls",
        [
            dict,
            TensorDict,
            lambda source: lazy_stack([TensorDict(source), TensorDict(source)]),
            lambda source: {"q": TensorDict(source)._get_sub_tensordict(())},
        ],
        ids=["dict", "TensorDict", "lazy_stack", "view"],
    )
    def test_h5_save_key_with_nul_keeps_file(self, tmp_path, cls, source):
        path = tmp_path / "file.h5"
        with pytest.raises(ValueError, match="cannot hold a NUL character"):
            PersistentTensorDict.from_dict(cls(source), path)
        assert not path.exists()
        TensorDict(kept=torch.ones(2)).to_h5(path).close()
        with pytest.raises(ValueError, match="cannot hold a NUL character"):
            PersistentTensorDict.from_dict(cls(source), path)
        with h5py.File(path, "r") as f:
            assert list(f) == ["kept"]

    # A string type of fixed size can hold a NUL, but not at the end
    @pytest.mark.parametrize("dtype", ["S5", lambda: h5py.string_dtype("utf-8", 5)])
    def test_h5_string_with_nul_fixed_size(self, tmp_path, dtype):
        dtype = dtype if isinstance(dtype, str) else dtype()
        h5td = TensorDict(a="x\0y").to_h5(tmp_path / "file.h5", dtype=dtype)
        assert h5td["a"] == "x\0y"
        for text in ("x\0", "x\0yzab"):
            with pytest.raises(ValueError, match="cannot hold a NUL character"):
                h5td["b"] = text
        assert set(h5td.keys()) == {"a"}
        h5td.close()

    # The string is refused before the old entry is deleted
    @pytest.mark.parametrize("dtype, text", [("S5", "\xe9\0y"), ("S", "x\0y")])
    def test_h5_string_with_nul_keeps_old_entry(self, tmp_path, dtype, text):
        path = tmp_path / "file.h5"
        TensorDict(a=NonTensorStack("ann", "bob"), batch_size=[2]).to_h5(path).close()
        h5td = PersistentTensorDict(
            filename=path, mode="r+", batch_size=[2], dtype=dtype
        )
        with pytest.raises(ValueError):
            h5td["a"] = text
        h5td.close()
        with h5py.File(path, "r") as f:
            assert f["a"].asstr()[:].tolist() == ["ann", "bob"]

    # #4090: a stack does not show a key that some of its members lack
    def test_h5_save_lazy_stack_member_key_with_nul(self, tmp_path):
        td = TensorDict(a=torch.ones(2))
        stack = lazy_stack([td, td.copy().set("a\0b", torch.zeros(2))])
        h5td = PersistentTensorDict.from_dict({"q": stack}, tmp_path / "file.h5")
        assert set(h5td.keys(True)) == {"q", ("q", "a")}
        h5td.close()

    # #4090: the check of the keys read the data of every nested file
    def test_h5_save_reads_nested_file_once(self, tmp_path, monkeypatch):
        td = TensorDict(a=torch.ones(2), n={"b": torch.zeros(2)}, batch_size=[2])
        file = td.to_h5(tmp_path / "file.h5")
        reads = []
        for name in ("__getitem__", "read_direct"):
            read = getattr(h5py.Dataset, name)
            monkeypatch.setattr(
                h5py.Dataset,
                name,
                lambda self, *args, _read=read, **kwargs: (
                    reads.append(self.name) or _read(self, *args, **kwargs)
                ),
            )
        PersistentTensorDict.from_dict({"q": file}, tmp_path / "copy.h5").close()
        assert sorted(reads) == ["/a", "/n/b"]
        # an indexed file, whose nested keys a TensorDict cannot list
        copy = PersistentTensorDict.from_dict({"q": file[:1]}, tmp_path / "view.h5")
        assert (copy["q"] == td[:1]).all()
        copy.close()
        file.close()

    # #3848: a write of strings that h5py cannot encode raised and left the
    # new key part-written in the file
    @pytest.mark.parametrize(
        "value",
        [["a", "\udcff", "c"], [["a"], ["\udcff"], ["c"]]],
        ids=["flat", "nested"],
    )
    @pytest.mark.parametrize("write", ["set", "setitem", "update"])
    def test_h5_set_unencodable_strings_new_key(self, tmp_path, value, write):
        path = tmp_path / "file.h5"
        h5td = PersistentTensorDict(filename=path, mode="w", batch_size=[3])
        h5td.set("old", torch.zeros(3))
        h5td.set(("g", "x"), torch.ones(3))
        h5td.file.attrs["note"] = "kept"
        with pytest.raises(UnicodeEncodeError, match="surrogates not allowed"):
            if write == "set":
                h5td.set("k", value)
            elif write == "setitem":
                h5td["k"] = value
            else:
                h5td.update({"k": value})
        assert set(h5td.keys(True, True)) == {("g", "x"), "old"}
        h5td.close()
        with h5py.File(path, "r") as f:
            # nothing else was deleted
            assert list(f) == ["g", "old"]
            assert list(f["g"]) == ["x"]
            assert f["g/x"][()].tolist() == [1.0, 1.0, 1.0]
            assert f["old"][()].tolist() == [0.0, 0.0, 0.0]
            assert f.attrs["note"] == "kept"

    # #4120: a string longer than the fixed length of an h5 entry was cut without
    # an error by every write in place
    @pytest.mark.parametrize(
        "key, write",
        [
            *itertools.product(
                ["answer", "chars", ("sub", "names"), ("sub", "text")],
                ["set_", "np.str_", "MetaData", "stack", "set", "update", "setitem"],
            ),
            # writes at an index
            *itertools.product(
                [("sub", "names"), ("sub", "text")],
                # h5py reads False as 0
                [1, False, slice(1, None), ..., torch.tensor([True, False, True])],
            ),
        ],
    )
    def test_h5_long_string_in_place_raises(self, tmp_path, key, write):
        path = tmp_path / "file.h5"
        # numpy strings have a fixed length in characters
        chars = NonTensorData(np.array("n\u00f3"))
        TensorDict(answer=b"no", chars=chars).to_h5(path).close()
        rows = [b"ann", b"bob", b"cy"]
        with h5py.File(path, "r+") as f:
            f["sub/names"] = np.array(rows, dtype="S3")
            f["sub/text"] = np.array(rows, dtype=h5py.string_dtype("utf-8", 3))
        h5td = PersistentTensorDict(filename=path, mode="r+", batch_size=[3])
        if isinstance(key, str):
            name, size = f"/{key}", 2
        else:
            name, size = f"/{'/'.join(key)}", 3
        with (
            warnings.catch_warnings(),
            pytest.raises(
                ValueError, match=f"string of 4 .*'{name}'.* at most {size} "
            ),
        ):
            warnings.simplefilter("error")
            if write == "set_":
                h5td.set_(key, "long")
            elif write == "np.str_":
                h5td.set_(key, np.str_("long"))
            elif write == "MetaData":
                h5td.set_(key, MetaData("long"))
            elif write == "stack":
                h5td.set_(key, NonTensorStack("long", "long", "long"))
            elif write == "set":
                h5td.set(key, "long", inplace=True)
            elif write == "update":
                h5td.update({key: "long"}, inplace=True)
            elif write == "setitem":
                h5td[key] = "long"
            else:
                h5td.set_at_(key, "long", write)
        assert h5td.file["answer"][()] == b"no"
        assert h5td["chars"] == "n\u00f3"
        assert h5td.file["sub/names"][()].tolist() == rows
        assert h5td.file["sub/text"][()].tolist() == rows
        # what the message advises
        if isinstance(key, str):
            h5td.set(key, "long")
            assert h5td.file[name].asstr()[()] == "long"
        else:
            column = h5td[key].astype("S4")
            column[1] = b"long"
            h5td.set(key, column)
            h5td.set_at_(key, "more", 2)
            assert h5td.file[name][()].tolist() == [b"ann", b"long", b"more"]
        h5td.close()

    # #4120: the length counts in the encoding of the file, and a string that
    # fits is written as before
    def test_h5_string_in_place_length(self, tmp_path):
        path = tmp_path / "file.h5"
        with h5py.File(path, "w") as f:
            f["ascii"] = np.array([b"abc", b"xyz"])
            f["utf8"] = np.array([b"abc", b"xyz"], dtype=h5py.string_dtype("utf-8", 3))
        h5td = PersistentTensorDict(filename=path, mode="r+", batch_size=[2])
        h5td["chars"] = NonTensorData(np.array("abc"))
        for key in ("ascii", "utf8"):
            for value in ("", "a", "a\0", "a\0b", "def"):
                h5td.set_(key, value)
                stored = value.encode().rstrip(b"\0")
                assert h5td.file[key][()].tolist() == [stored, stored]
            for value in ("abcd", "abcd\0", "abc\0d", "\0abc", "abc "):
                with pytest.raises(ValueError, match="4 bytes|5 bytes"):
                    h5td.set_(key, value)
            assert h5td.file[key][()].tolist() == [b"def", b"def"]
        h5td.set_at_("utf8", "a\u00e9", 0)
        with pytest.raises(ValueError, match="4 bytes"):
            h5td.set_at_("utf8", "ab\u00e9", 1)
        assert h5td.file["utf8"].asstr()[()].tolist() == ["a\u00e9", "def"]
        h5td.set_("chars", "ab\u00e9")
        with pytest.raises(ValueError, match="4 characters"):
            h5td.set_("chars", "ab\u00e9d")
        assert h5td["chars"] == "ab\u00e9"
        # h5py cannot encode these, whatever their length
        for value in ("\u00e9", "ab\u00e9d"):
            with pytest.raises(UnicodeEncodeError, match="ascii"):
                h5td.set_("ascii", value)
        for value in ("\udcff", "abcd\udcff"):
            with pytest.raises(UnicodeEncodeError, match="surrogates"):
                h5td.set_("utf8", value)
        h5td.close()

    # #4120: HDF5 keeps the last byte of a null-terminated string, the default of
    # C programs and PyTables, for a NUL character
    @pytest.mark.parametrize("encoding", ["ascii", "utf-8"])
    def test_h5_long_string_in_place_null_terminated(self, tmp_path, encoding):
        path = tmp_path / "file.h5"
        tid = h5py.h5t.C_S1.copy()
        tid.set_size(3)
        if encoding == "utf-8":
            tid.set_cset(h5py.h5t.CSET_UTF8)
        assert tid.get_strpad() == h5py.h5t.STR_NULLTERM
        with h5py.File(path, "w") as f:
            h5py.h5d.create(f.id, b"names", tid, h5py.h5s.create_simple((2,)))
        h5td = PersistentTensorDict(filename=path, mode="r+", batch_size=[2])
        # HDF5 ends the string at its first NUL character, in a longer column too
        for value in ("", "a", "a\0b", "a\0bcd", "ab\0\0\0", "ab"):
            h5td.set_("names", value)
            stored = value.encode().partition(b"\0")[0]
            assert h5td.file["names"][()].tolist() == [stored, stored]
        for value in ("abc", "ab ", "abc\0", "abc\0d", "abcd"):
            for write in (
                lambda value: h5td.set_("names", value),
                lambda value: h5td.set_at_("names", value, 1),
            ):
                with pytest.raises(ValueError, match="'/names'.* at most 2 bytes"):
                    write(value)
        if encoding == "utf-8":
            with pytest.raises(ValueError, match="string of 3 bytes"):
                h5td.set_("names", "a\u00e9")
            h5td.set_at_("names", "\u00e9", 0)
            assert h5td.file["names"].asstr()[()].tolist() == ["\u00e9", "ab"]
        else:
            assert h5td.file["names"][()].tolist() == [b"ab", b"ab"]
        h5td.close()

    # #4120: in a space-padded column, the spaces at the end are the padding
    def test_h5_long_string_in_place_space_padded(self, tmp_path):
        path = tmp_path / "file.h5"
        tid = h5py.h5t.C_S1.copy()
        tid.set_size(3)
        tid.set_strpad(h5py.h5t.STR_SPACEPAD)
        with h5py.File(path, "w") as f:
            h5py.h5d.create(f.id, b"names", tid, h5py.h5s.create_simple((2,)))
        h5td = PersistentTensorDict(filename=path, mode="r+", batch_size=[2])
        h5td.set_("names", "def")
        for value in ("abcd", "abcd  ", "ab c", "   a", "abcd\0"):
            with pytest.raises(ValueError, match="at most 3 bytes"):
                h5td.set_("names", value)
        assert h5td.file["names"][()].tolist() == [b"def", b"def"]
        h5td.close()

    # #4120: what an entry of any length would drop does not make a string too long
    @pytest.mark.parametrize(
        "entry, value, stored",
        [
            ("bytes", "ab\0\0\0", b"ab"),
            ("bytes", "abc\0", b"abc"),
            ("bytes", "\0\0\0\0", b""),
            ("chars", "ab\0\0\0", "ab"),
            ("chars", "\u00e9bc\0", "\u00e9bc"),
            ("NULLPAD", "ab\0\0\0", b"ab"),
            ("NULLPAD", "a\u00e9\0", b"a\xc3\xa9"),
            ("NULLTERM", "ab\0\0\0", b"ab"),
            ("NULLTERM", "a\0bcd", b"a"),
            ("SPACEPAD", "ab\0\0\0", b"ab"),
            ("SPACEPAD", "abc   ", b"abc"),
            ("SPACEPAD", "ab  \0 \0", b"ab"),
        ],
    )
    def test_h5_string_in_place_padding(self, tmp_path, entry, value, stored):
        path = tmp_path / "file.h5"
        chars = NonTensorData(np.array("xyz"))
        TensorDict(bytes=b"xyz", chars=chars).to_h5(path).close()
        with h5py.File(path, "r+") as f:
            for padding in ("NULLPAD", "NULLTERM", "SPACEPAD"):
                tid = h5py.h5t.C_S1.copy()
                tid.set_size(3)
                tid.set_strpad(getattr(h5py.h5t, f"STR_{padding}"))
                tid.set_cset(h5py.h5t.CSET_UTF8)
                space = h5py.h5s.create(h5py.h5s.SCALAR)
                h5py.h5d.create(f.id, padding.encode(), tid, space)
        h5td = PersistentTensorDict(filename=path, mode="r+", batch_size=[])
        h5td.set_(entry, value)
        assert h5td.file[entry][()] == stored
        h5td.close()

    # #4120: the check must not read the entry, which can be larger than memory
    def test_h5_long_string_in_place_memory(self, tmp_path):
        path = tmp_path / "file.h5"
        with h5py.File(path, "w") as f:
            f.create_dataset("names", (1000, 1000), dtype="S8", chunks=(100, 100))
        h5td = PersistentTensorDict(filename=path, mode="r+", batch_size=[1000])
        for idx in (..., slice(1, None)):
            tracemalloc.start()
            try:
                with pytest.raises(ValueError, match="at most 8 bytes"):
                    h5td.set_at_("names", "too long a name", idx)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            # the entry takes 8 MB
            assert peak < 1_000_000
        h5td.close()

    # #4120: only a string that would be cut raises the new error
    def test_h5_long_string_in_place_other_writes(self, tmp_path):
        path = tmp_path / "file.h5"
        with h5py.File(path, "w") as f:
            f["names"] = np.array([b"ann", b"bob"])
            f["grid"] = np.array([[b"a", b"b"], [b"c", b"d"]])
        h5td = PersistentTensorDict(filename=path, mode="r+", batch_size=[2])
        with pytest.raises(ValueError, match="4 bytes"):
            h5td.set_("names", "long")
        # nothing is selected
        for idx in (slice(0, 0), torch.tensor([False, False])):
            h5td.set_at_("names", "long", idx)
        # h5py refuses the index, or the broadcast
        with pytest.raises(IndexError):
            h5td.set_at_("names", "long", 2)
        with pytest.raises(TypeError):
            h5td.set_at_("grid", "long", torch.tensor([True, True]))
        assert h5td.file["names"][()].tolist() == [b"ann", b"bob"]
        assert h5td.file["grid"][()].tolist() == [[b"a", b"b"], [b"c", b"d"]]
        h5td.close()
        h5td = PersistentTensorDict(filename=path, mode="r", batch_size=[2])
        with pytest.raises(OSError, match="no write intent"):
            h5td.set_("names", "long")
        h5td.close()

    @pytest.mark.parametrize(
        "idx",
        [
            2,
            -1,
            slice(1, 5, 2),
            [0, 3],
            torch.tensor([4, 1]),
            torch.tensor([True, False, True, False, False, True]),
            (slice(1, 3),),
        ],
    )
    def test_h5_foreign_column_as_stack_reads_rows_at(self, tmp_path, idx, monkeypatch):
        # an indexed read of a column read as rows builds only the indexed
        # rows, with the result of indexing the whole column (#2814)
        with h5py.File(tmp_path / "file.h5", "w") as f:
            f["pos"] = np.zeros(6, dtype=np.float32)
            strings = [f"mission {i}" for i in range(6)]
            f.create_dataset("mission", data=strings, dtype=h5py.string_dtype())
            f["obs/y"] = np.zeros(6, dtype=np.float32)
            f["obs/s"] = np.array([f"s{i}".encode() for i in range(6)])
        h5td = PersistentTensorDict.from_h5(
            tmp_path / "file.h5", non_tensor_as_stack=True
        )
        expected = {key: h5td.get(key)[idx] for key in ("mission", ("obs", "s"))}
        num_rows = torch.zeros(6)[idx].numel()
        from_list = NonTensorStack._from_list.__func__
        sizes = []

        def spy(cls, datalist, *args, **kwargs):
            sizes.append(len(datalist))
            return from_list(cls, datalist, *args, **kwargs)

        monkeypatch.setattr(NonTensorStack, "_from_list", classmethod(spy))
        for key, value in expected.items():
            for out in (h5td.get_at(key, idx), h5td[idx].get(key)):
                assert type(out) is type(value)
                assert out.batch_size == value.batch_size
                assert out.tolist() == value.tolist()
        assert max(sizes, default=0) <= num_rows
        h5td.close()

    def test_h5_foreign_column_as_stack_locked_get_at_cached(self, tmp_path):
        # a locked td indexes the cached stack of the whole column, so
        # repeated reads return its members (#2814)
        with h5py.File(tmp_path / "file.h5", "w") as f:
            f["pos"] = np.zeros(6, dtype=np.float32)
            strings = [f"mission {i}" for i in range(6)]
            f.create_dataset("mission", data=strings, dtype=h5py.string_dtype())
        h5td = PersistentTensorDict.from_h5(
            tmp_path / "file.h5", non_tensor_as_stack=True
        )
        h5td.lock_()
        out = h5td.get_at("mission", 1)
        assert out is h5td.get_at("mission", 1)
        assert out.tolist() == h5td.get("mission")[1].tolist()
        h5td.unlock_()
        h5td.close()

    @pytest.mark.parametrize("non_tensor_as_stack", [False, True])
    @pytest.mark.parametrize("with_prefix", [False, True])
    def test_h5_memmap_enum(self, tmp_path, non_tensor_as_stack, with_prefix):
        # an enum column reads as a non-tensor: memmap() keeps it as one,
        # as to_tensordict().memmap() does (#2781)
        enum = h5py.enum_dtype({"A": 0, "B": 1}, basetype="i1")
        with h5py.File(tmp_path / "file.h5", "w") as f:
            f["pos"] = np.arange(4, dtype=np.float32)
            f.create_dataset("color", data=np.array([0, 1, 1, 0]), dtype=enum)
            f.create_dataset("sub/e", data=np.array([1, 0, 0, 1]), dtype=enum)
        h5td = PersistentTensorDict.from_h5(
            tmp_path / "file.h5", non_tensor_as_stack=non_tensor_as_stack
        )
        expected = h5td.to_tensordict().memmap()
        prefix = tmp_path / "memmap" if with_prefix else None
        out = h5td.memmap(prefix)
        h5td.close()
        assert isinstance(out.get("pos"), MemoryMappedTensor)
        assert (out.get("pos") == torch.arange(4)).all()
        cls = NonTensorStack if non_tensor_as_stack else NonTensorData
        for key in ("color", ("sub", "e")):
            assert type(out.get(key)) is cls
            assert type(expected.get(key)) is cls
            assert np.array_equal(out.get(key).tolist(), expected.get(key).tolist())

    def test_h5_memmap_non_tensor_list(self, tmp_path):
        # tensordict writes a NonTensorData that is not a str as an opaque
        # dataset, whose metadata also has a torch dtype (#2781)
        td = TensorDict({"a": torch.zeros(3), "l": NonTensorData([1, 2, 3])}, [3])
        PersistentTensorDict.from_dict(td, tmp_path / "file.h5").close()
        h5td = PersistentTensorDict.from_h5(tmp_path / "file.h5")
        expected = h5td.to_tensordict().memmap()
        out = h5td.memmap(tmp_path / "memmap")
        h5td.close()
        assert isinstance(out.get("a"), MemoryMappedTensor)
        assert type(out.get("l")) is NonTensorData
        assert type(expected.get("l")) is NonTensorData
        assert np.array_equal(out.get("l").data, expected.get("l").data)
        assert np.array_equal(out.get("l").data, [1, 2, 3])

    @pytest.mark.parametrize("method", ["memmap", "save"])
    def test_h5_view_memmap(self, tmp_path, method):
        # the view of a file gives the view of its memory-mapped copy, as the
        # view of a dense tensordict does
        td = TensorDict(
            a=torch.arange(12.0).reshape(4, 3), n={"b": torch.ones(4)}, batch_size=[4]
        )
        h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
        out = getattr(h5td[1:3], method)(tmp_path / "memmap")
        expected = td._get_sub_tensordict(slice(1, 3)).memmap(tmp_path / "dense")
        h5td.close()
        assert type(out) is type(expected)
        assert (out.is_locked, out.is_memmap()) == (
            expected.is_locked,
            expected.is_memmap(),
        )
        assert (out == expected).all()
        loaded = TensorDict.load_memmap(tmp_path / "memmap")
        assert (loaded == expected).all()

    @pytest.mark.parametrize("idx", [slice(1, 3), 1, [0, 2]])
    def test_h5_view_memmap_threads(self, tmp_path, idx):
        # a threaded memmap() of the view of a file writes every entry
        td = TensorDict(
            a=torch.arange(12.0).reshape(4, 3), n={"b": torch.ones(4)}, batch_size=[4]
        )
        h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
        for i in range(5):
            out = h5td[idx].memmap(tmp_path / f"memmap{i}", num_threads=2)
            assert (out == td[idx]).all()
            assert (TensorDict.load_memmap(tmp_path / f"memmap{i}") == td[idx]).all()
        h5td.close()

    def test_rename_key_missing(self, tmp_path):
        # the error names the missing source key, not the free destination
        td = TensorDict({"a": torch.zeros(3), ("b", "c"): torch.zeros(3)}, [3])
        h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
        with pytest.raises(KeyError, match="key nope not found"):
            h5td.rename_key_("nope", "x")
        with pytest.raises(KeyError, match="key b/nope not found"):
            h5td.rename_key_(("b", "nope"), "x")
        with pytest.raises(KeyError, match="key a already present"):
            h5td.rename_key_("nope", "a")
        assert set(h5td.keys(True, True)) == {"a", ("b", "c")}
        h5td.close()

    @pytest.mark.parametrize("key", [("n", "y", "z"), ("n", "y", "z", "w")])
    @pytest.mark.parametrize("method", ["set", "set_", "setitem", "update"])
    def test_set_key_through_leaf(self, tmp_path, key, method):
        # a key that goes through a leaf raises the KeyError of TensorDict:
        # the file raised an AttributeError (#3751)
        td = TensorDict(n=TensorDict(y=torch.zeros(3), batch_size=[3]), batch_size=[3])
        h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
        with pytest.raises(KeyError, match="The entry y is already present"):
            if method == "setitem":
                h5td[key] = torch.ones(3)
            elif method == "update":
                h5td.update({key: torch.ones(3)})
            else:
                getattr(h5td, method)(key, torch.ones(3))
        assert set(h5td.keys(True, True)) == {("n", "y")}
        assert (h5td["n", "y"] == 0).all()
        h5td.close()

    def test_rename_key_overwrite_read_group(self, tmp_path):
        # the overwritten group was read first: reads and writes after the
        # rename go to the new node, not to the deleted group
        td = TensorDict({"a": {"x": torch.zeros(3)}, "b": {"y": torch.ones(3)}}, [3])
        h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
        _ = h5td["b"], h5td["a"]
        h5td.rename_key_("a", "b")
        assert set(h5td["b"].keys()) == {"x"}
        h5td["b", "z"] = torch.full((3,), 2.0)
        assert set(h5td.keys(True, True)) == {("b", "x"), ("b", "z")}
        # a new "a" is not the moved group
        h5td["a"] = TensorDict(w=torch.zeros(3), batch_size=[3])
        assert set(h5td.keys(True, True)) == {("a", "w"), ("b", "x"), ("b", "z")}
        h5td.close()

    def test_rename_key_into_own_child(self, tmp_path):
        # an entry replaces the key that holds it, as in TensorDict: the file
        # raised a KeyError
        td = TensorDict(
            {
                "n": {"sub": {"x": torch.full((3,), 2.0)}, "c": torch.ones(3)},
                "n_": torch.ones(3),
            },
            [3],
        )
        h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
        with pytest.raises(KeyError, match="already present"):
            h5td.rename_key_(("n", "sub"), "n", safe=True)
        h5td.rename_key_(("n", "sub"), "n")
        assert set(h5td.keys(True, True)) == {("n", "x"), "n_"}
        h5td.rename_key_(("n", "x"), "n")
        assert set(h5td.keys(True, True)) == {"n", "n_"}
        assert (h5td["n"] == 2).all()
        assert (h5td["n_"] == 1).all()
        del h5td["n"]
        h5td["n"] = TensorDict(sub=torch.zeros(3), c=torch.ones(3), batch_size=[3])
        # a key moved into one of its own entries moves there, as in
        # TensorDict: the file raised, or lost the key
        h5td.rename_key_("n", ("n", "sub"))
        assert set(h5td.keys(True, True)) == {
            ("n", "sub", "sub"),
            ("n", "sub", "c"),
            "n_",
        }
        assert (h5td["n", "sub", "sub"] == 0).all()
        assert (h5td["n", "sub", "c"] == 1).all()
        h5td.rename_key_(("n", "sub", "c"), ("n", "sub", "c", "d", "e"))
        assert (h5td["n", "sub", "c", "d", "e"] == 1).all()
        h5td.close()

    def test_del_read_group_then_set(self, tmp_path):
        # a sub-tensordict read before del_ must not catch the new entry at its key
        td = TensorDict(
            a=torch.zeros(3),
            nested=TensorDict(d=torch.ones(3), batch_size=[3]),
            batch_size=[3],
        )
        h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
        h5td.get("nested")
        h5td.del_("nested")
        h5td.set("nested", TensorDict(z=torch.zeros(3), batch_size=[3]))
        assert set(h5td.keys(True, True)) == {"a", ("nested", "z")}
        assert set(h5td["nested"].keys()) == {"z"}
        # the same one level down
        h5td.get("nested")
        h5td.del_(("nested", "z"))
        h5td.set(("nested", "w"), torch.ones(3))
        assert set(h5td.keys(True, True)) == {"a", ("nested", "w")}
        h5td.close()

    @pytest.mark.parametrize("key", [("n", ""), ("", "a"), ("n", "/")], ids=repr)
    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("op", ["del_", "delitem", "pop", "pop_default"])
    def test_del_empty_key_part_deletes_nothing(self, tmp_path, key, nested, op):
        # #4273: ("n", "") or ("n", "/") deleted "n", and ("", "a") is the path
        # "/a", which deleted "a" of the root even in a nested tensordict
        td = TensorDict(
            a=torch.zeros(3),
            n={"a": torch.ones(3), "n": {"a": torch.full((3,), 2.0)}},
            batch_size=[3],
        )
        root = td.to_h5(tmp_path / "file.h5")
        h5td = root["n"] if nested else root
        with pytest.raises(KeyError, match="not found in PersistentTensorDict"):
            if op == "del_":
                h5td.del_(key)
            elif op == "delitem":
                del h5td[key]
            elif op == "pop":
                h5td.pop(key)
            else:
                h5td.pop(key, None)
        root.close()
        reopened = PersistentTensorDict.from_h5(tmp_path / "file.h5")
        assert (reopened.to_tensordict() == td).all()
        assert set(reopened.keys(True)) == set(td.keys(True))
        reopened.close()

    def test_del_empty_key_part_unchanged(self, tmp_path):
        # #4273: the calls that raised before deleting, or deleted the entry
        # that the key names, are as before
        td = TensorDict(
            a=torch.zeros(3), n={"a": torch.ones(3), "b": torch.ones(3)}, batch_size=[3]
        )
        h5td = td.to_h5(tmp_path / "file.h5")
        for target in (h5td, h5td["n"]):
            for key in [(), "", ("",)]:
                with pytest.raises(ValueError, match=re.escape("No name (no name)")):
                    target.del_(key)
            for key in ["/", "//", "n/."]:
                with pytest.raises(KeyError, match="Couldn't delete link"):
                    target.del_(key)
        with pytest.raises(KeyError, match="Couldn't delete link"):
            h5td["n"].del_("n/")
        assert h5td.pop("", None) is None
        assert h5td.pop("zz", None) is None
        assert h5td.pop(("n", "zz"), None) is None
        h5td.del_("n/b")
        assert set(h5td.keys(True, True)) == {"a", ("n", "a")}
        # a string key that holds a path deletes what h5py's path rules name, as on main
        h5td.del_("n//a")
        assert set(h5td.keys(True)) == {"a", "n"}
        h5td.del_("n/")
        assert set(h5td.keys(True)) == {"a"}
        h5td.close()
        read_only = PersistentTensorDict.from_h5(tmp_path / "file.h5", mode="r")
        with pytest.raises(KeyError, match="no write intent"):
            read_only.del_(("a", ""))
        read_only.close()

    @pytest.mark.parametrize("nested", [False, True])
    def test_rename_key_to_slash_part_deletes_nothing(self, tmp_path, nested):
        # #4294: ("n", "/") is the path "n//", which is "n": rename_key_
        # deleted it to make room, then moved "a" there
        td = TensorDict(
            a=torch.zeros(3),
            n={"a": torch.ones(3), "n": {"a": torch.full((3,), 2.0)}},
            batch_size=[3],
        )
        root = td.to_h5(tmp_path / "file.h5")
        with pytest.raises(KeyError, match="already present"):
            (root["n"] if nested else root).rename_key_("a", ("n", "/"))
        root.close()
        reopened = PersistentTensorDict.from_h5(tmp_path / "file.h5", mode="r")
        assert (reopened.to_tensordict() == td).all()
        assert set(reopened.keys(True)) == set(td.keys(True))
        # a read-only file raises its own error, as before
        with pytest.raises(KeyError, match="no write intent"):
            (reopened["n"] if nested else reopened).rename_key_("a", ("n", "/"))
        reopened.close()

    @pytest.mark.parametrize(
        "sub,old,new",
        [
            # two keys for one entry
            (None, ("n", "b"), "n/b"),
            (None, "a", "a/"),
            # the new key holds the old one
            (None, "n/b", "n"),
            (None, ("n", "b"), "n/"),
            # the old key holds the new one
            (None, "n", "n/z"),
            (None, "n/", ("n/", "z")),
            (None, ("n/", "b"), "n/"),
            # a key that h5 reads from the root of the file (#4327)
            ("n", ("", "n"), "new"),
            ("n", "/n", "new"),
            ("n", ("", "n"), ""),
            # "." names the group that it follows
            ("n", ("b",), (".", "b")),
            (None, "n", (".", "n", "b")),
            (None, ("n", "."), "a"),
        ],
        ids=repr,
    )
    def test_rename_key_overlapping_paths_loses_nothing(self, tmp_path, sub, old, new):
        # #4331: the keys do not show that one path is the other or lies in it:
        # rename_key_ deleted the entry
        td = TensorDict(a=torch.zeros(3), n={"b": torch.ones(3)}, batch_size=[3])
        h5td = td.to_h5(tmp_path / "file.h5")
        with pytest.raises(KeyError, match="already present|into itself"):
            (h5td[sub] if sub else h5td).rename_key_(old, new)
        h5td.close()
        reopened = PersistentTensorDict.from_h5(tmp_path / "file.h5", mode="r+")
        assert (reopened.to_tensordict() == td).all()
        assert set(reopened.keys(True)) == set(td.keys(True))
        # as before: the entry stays where it is
        reopened.rename_key_("n", ("n", ""))
        assert (reopened.to_tensordict() == td).all()
        reopened.close()

    @pytest.mark.parametrize(
        "key",
        [
            ("", "a"),
            ("n", "", "a"),
            ("n", "", "b"),
            ("", "n", "a"),
            ("", "", "b"),
            ("", "x", "b"),
        ],
        ids=repr,
    )
    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("op", ["set", "set_str", "update"])
    def test_set_empty_key_part_writes_nothing(self, tmp_path, key, nested, op):
        # #4293: ("", "a") is the path "/a", the root's "a": set replaced it,
        # or wrote a new root entry such as "b" or ("x", "b"), then raised a
        # KeyError for ""
        td = TensorDict(
            a=torch.zeros(3),
            n={"a": torch.ones(3), "n": {"a": torch.full((3,), 2.0)}},
            batch_size=[3],
        )
        root = td.to_h5(tmp_path / "file.h5")
        h5td = root["n"] if nested else root
        with pytest.raises(KeyError, match="key  not found in PersistentTensorDict"):
            if op == "set":
                h5td.set(key, torch.full((3,), 7.0))
            elif op == "set_str":
                h5td.set(key, "s")
            else:
                h5td.update({key: torch.full((3,), 7.0)})
        root.close()
        reopened = PersistentTensorDict.from_h5(tmp_path / "file.h5")
        assert (reopened.to_tensordict() == td).all()
        assert set(reopened.keys(True)) == set(td.keys(True))
        reopened.close()

    @pytest.mark.parametrize("nested", [False, True])
    def test_set_inplace_empty_key_part_unchanged(self, tmp_path, nested):
        # #4293: in-place writes raise before they write, with the errors of h5py,
        # and set(inplace=True) of a missing key writes nothing stray
        td = TensorDict(
            a=torch.zeros(3),
            n={"a": torch.ones(3), "n": {"a": torch.full((3,), 2.0)}},
            batch_size=[3],
        )
        root = td.to_h5(tmp_path / "file.h5")
        h5td = root["n"] if nested else root
        v = torch.full((3,), 7.0)
        with pytest.raises(TypeError, match="A name should be string or bytes"):
            h5td.set_(("", "n"), v)
        with pytest.raises(TypeError, match="A name should be string or bytes"):
            h5td.set(("", "n"), v, inplace=True)
        with pytest.raises(TypeError, match="A name should be string or bytes"):
            h5td.set_at_(("", "n"), 9.0, 0)
        with pytest.raises(KeyError, match="Unable to synchronously open object"):
            h5td.set_at_(("", "b"), 9.0, 0)
        with pytest.raises(KeyError, match="not found in PersistentTensorDict"):
            h5td.set_(("", "b"), v)
        with pytest.raises(KeyError, match="key  not found in PersistentTensorDict"):
            h5td.set(("", "b"), v, inplace=True)
        root.close()
        reopened = PersistentTensorDict.from_h5(tmp_path / "file.h5")
        assert (reopened.to_tensordict() == td).all()
        assert set(reopened.keys(True)) == set(td.keys(True))
        reopened.close()

    def test_create_nested_existing(self, tmp_path):
        # A string key replaces the existing entry. A tuple key keeps the
        # groups already on the path, as in TensorDict (#3008).
        td = TensorDict(
            a=torch.zeros(3),
            nested=TensorDict(d=torch.ones(3), batch_size=[3]),
            batch_size=[3],
        )
        h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
        assert h5td.create_nested(("nested", "b")) is h5td
        assert set(h5td.keys(True)) == {"a", "nested", ("nested", "d"), ("nested", "b")}
        assert (h5td["nested", "d"] == 1).all()
        # a group read before it is replaced is not served from the cache
        h5td["nested", "b", "c"] = torch.zeros(3)
        assert set(h5td["nested", "b"].keys()) == {"c"}
        h5td.create_nested(("nested", "b"))
        assert set(h5td["nested", "b"].keys()) == set()
        h5td.create_nested(("a", "b"))
        h5td.create_nested("nested")
        assert set(h5td.keys(True)) == {"a", ("a", "b"), "nested"}
        assert h5td["nested"].batch_size == (3,)
        h5td.close()

    @pytest.mark.parametrize("entry", ["str", "number", "stack", "column", "tensor"])
    @pytest.mark.parametrize("key", ["a", ("a", "b"), ("n", "a"), ("n", "a", "b", "c")])
    def test_create_nested_view_over_non_tensor(self, tmp_path, entry, key):
        # #4127: create_nested on a view of a file did nothing over a non-tensor
        # entry. It raises, as over a tensor, and the file keeps the entry.
        value = {
            "str": "text",
            "number": NonTensorData(3, batch_size=[3]),
            "stack": NonTensorStack("p", "q", "r"),
        }.get(entry, torch.ones(3))
        nested = TensorDict(a=value, y=torch.ones(3), batch_size=[3])
        td = TensorDict(a=value, n=nested, batch_size=[3])
        file = td.to_h5(tmp_path / "file.h5")
        if entry == "column":
            # a string column that another tool wrote
            for group in (file.file, file.file["n"]):
                del group["a"]
                group["a"] = np.array([b"p", b"q", b"r"])
        path = key if isinstance(key, tuple) else (key,)
        raw = file.file["/".join(path[: path.index("a") + 1])]
        before = raw[()]
        for view in (
            file[0],
            file[:2],
            file[[0, 1]],
            file[torch.tensor([True, False, True])],
            file[:2][0],
            lazy_stack([file[0], file[1]]),
        ):
            with pytest.raises(RuntimeError):
                view.create_nested(key)
        if path[0] == "n":
            with pytest.raises(RuntimeError):
                file["n"][0].create_nested(path[1:])
        assert set(file.keys(True)) == {"a", "n", ("n", "a"), ("n", "y")}
        np.testing.assert_array_equal(raw[()], before)
        file.close()

    def test_create_nested_view_adds_next_to_non_tensor(self, tmp_path):
        # #4127: a view of a file still creates a path without a leaf on it, and
        # keeps the groups that are there
        nested = TensorDict(a="text", y=torch.ones(3), batch_size=[3])
        file = TensorDict(a="text", n=nested, batch_size=[3]).to_h5(tmp_path / "f.h5")
        view = file[0]
        assert view.create_nested(("n", "b", "c")) is view
        view.create_nested("n").create_nested("new")
        assert set(file.keys(True)) == {
            "a",
            "n",
            ("n", "a"),
            ("n", "y"),
            ("n", "b"),
            ("n", "b", "c"),
            "new",
        }
        assert (file["n", "y"] == 1).all()
        assert file["new"].batch_size == (3,)
        # the file itself replaces the string
        file.create_nested(("a", "b"))
        assert set(file["a"].keys()) == {"b"}
        file.close()

    def test_create_nested_read_only(self, tmp_path):
        # a read-only file raises the ValueError of h5py's create_group, for a
        # string key and for a tuple key, as before #3008's fix
        td = TensorDict(
            a=torch.zeros(3),
            nested=TensorDict(d=torch.ones(3), batch_size=[3]),
            batch_size=[3],
        )
        PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5").close()
        h5td = PersistentTensorDict.from_h5(tmp_path / "file.h5", mode="r")
        for key in ("nested", ("a", "b"), ("nested", "d")):
            with pytest.raises(ValueError):
                h5td.create_nested(key)
        assert set(h5td.keys(True)) == {"a", "nested", ("nested", "d")}
        h5td.close()

    def test_create_nested_keeps_cached_and_locked_children(self, tmp_path):
        td = TensorDict(a=TensorDict(x=torch.zeros(3), batch_size=[3]), batch_size=[3])
        PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5").close()
        # a create_nested that raises on a read-only file leaves the cached
        # sub-tensordict and its lock as they were
        h5td = PersistentTensorDict.from_h5(tmp_path / "file.h5", mode="r")
        sub = h5td["a"].lock_()
        with pytest.raises(ValueError):
            h5td.create_nested(("a", "b"))
        assert h5td["a"] is sub
        assert sub.is_locked
        h5td.close()
        # a locked sub-tensordict is not written into: the call raises for
        # the existing group, as before #3008's fix
        h5td = PersistentTensorDict.from_h5(tmp_path / "file.h5", mode="r+")
        sub = h5td["a"].lock_()
        with pytest.raises(ValueError):
            h5td.create_nested(("a", "b"))
        assert set(sub.keys()) == {"x"}
        sub.unlock_()
        h5td.create_nested(("a", "b"))
        assert set(h5td["a"].keys()) == {"x", "b"}
        h5td.close()

    @pytest.mark.parametrize("entry", ["missing", "group"])
    @pytest.mark.parametrize("key", [("a", "b"), ("a", "b", "c")])
    def test_create_nested_lazy_stack(self, tmp_path, entry, key):
        # #4123: a lazy stack of files created only the first level of the key
        td = TensorDict(x=torch.zeros(3), batch_size=[3])
        expected = {"x", "a", ("a", "b"), key}
        if entry == "group":
            td["a", "y"] = torch.ones(3)
            expected.add(("a", "y"))
        files = [td.to_h5(tmp_path / f"{i}.h5") for i in range(4)]
        stack = lazy_stack(files[:2], 1)
        assert stack.create_nested(key) is stack
        assert set(stack.keys(True)) == expected
        assert stack[key].batch_size == (3, 2)
        lazy_stack([lazy_stack(files[2:])]).create_nested(key)
        for i, file in enumerate(files):
            file.close()
            with PersistentTensorDict(
                filename=tmp_path / f"{i}.h5", mode="r", batch_size=[3]
            ) as file:
                assert set(file.keys(True)) == expected
                if entry == "group":
                    assert (file["a", "y"] == 1).all()

    @pytest.mark.parametrize("entry", ["group", "tensor", "link", "path"])
    def test_create_nested_lazy_stack_keeps_entries(self, tmp_path, entry):
        # #4123: a lazy stack replaces no entry of a file, neither at the key
        # nor on the path to it
        if entry == "tensor":
            td = TensorDict(a=torch.ones(3), batch_size=[3])
        else:
            td = TensorDict(a={"b": {"z": torch.ones(3)}}, batch_size=[3])
        files = [
            TensorDict(batch_size=[3]).to_h5(tmp_path / "empty.h5"),
            td.to_h5(tmp_path / "file.h5"),
        ]
        if entry == "link":
            del files[1].file["a/b"]
            files[1].file["a/b"] = h5py.SoftLink("/nowhere")
        # h5 reads "/a" from the root of the file
        key = ("n", "/a") if entry == "path" else ("a", "b")
        if entry == "tensor":
            with pytest.raises(RuntimeError, match="in place of a non-tensor"):
                lazy_stack(files).create_nested(key)
        else:
            lazy_stack(files).create_nested(key)
        for file in files:
            file.close()
        with h5py.File(tmp_path / "file.h5", "r") as file:
            if entry == "link":
                assert file["a"].get("b", getlink=True).path == "/nowhere"
            else:
                assert (file["a" if entry == "tensor" else "a/b/z"][()] == 1).all()

    @pytest.mark.parametrize("view_first", [True, False])
    def test_create_nested_lazy_stack_view_of_file(self, tmp_path, view_first):
        # #4123: create_nested on a view of a file can do nothing without an
        # error, so a lazy stack with such a view must still raise
        td = TensorDict(x=torch.zeros(3), a=torch.ones(3), batch_size=[3])
        rows = TensorDict(
            x=torch.zeros(2, 3),
            a=NonTensorData("a", batch_size=[2, 3]),
            batch_size=[2, 3],
        )
        file = td.to_h5(tmp_path / "file.h5")
        rows = rows.to_h5(tmp_path / "rows.h5")
        members = [rows[0], file] if view_first else [file, rows[0]]
        for stack in (lazy_stack(members), lazy_stack([lazy_stack(members)])):
            with pytest.raises(RuntimeError):
                stack.create_nested(("a", "b"))
        assert set(file.keys(True)) == set(rows.keys(True)) == {"x", "a"}
        assert (file["a"] == 1).all()
        file.close()
        rows.close()

    @pytest.mark.parametrize("file_first", [True, False])
    def test_create_nested_lazy_stack_mixed(self, tmp_path, file_first):
        # #4123: next to a file, a TensorDict keeps the entries on the path
        td = TensorDict(a=TensorDict(y=torch.ones(3), batch_size=[3]), batch_size=[3])
        file = td.to_h5(tmp_path / "file.h5")
        lazy_stack([file, td] if file_first else [td, file]).create_nested(("a", "b"))
        assert set(td["a"].keys()) == set(file["a"].keys()) == {"y", "b"}
        file.close()

    def test_create_nested_lazy_stack_locked_file(self, tmp_path):
        # #4123: a lazy stack with an unlocked member is not locked, but it does
        # not write into a locked file
        td = TensorDict(a={"y": torch.ones(3)}, batch_size=[3])
        file = td.to_h5(tmp_path / "file.h5").lock_()
        with pytest.raises(RuntimeError, match="Cannot modify locked TensorDict"):
            lazy_stack([td, file]).create_nested(("a", "b"))
        assert set(file.keys(True)) == {"a", ("a", "y")}
        file.close()

    def test_create_nested_lazy_stack_read_only(self, tmp_path):
        # #4123: a lazy stack of read-only files that have only the first level
        # of the key did nothing. It raises, as one file does.
        td = TensorDict(a=TensorDict(y=torch.ones(3), batch_size=[3]), batch_size=[3])
        td.to_h5(tmp_path / "file.h5").close()
        with PersistentTensorDict(
            filename=tmp_path / "file.h5", mode="r", batch_size=[3]
        ) as file:
            with pytest.raises(ValueError):
                lazy_stack([td, file]).create_nested(("a", "b"))
            assert set(file.keys(True)) == {"a", ("a", "y")}
        # the members before the file were written
        assert set(td.keys(True)) == {"a", ("a", "y"), ("a", "b")}

    @pytest.mark.parametrize("op", ["del_", "pop", "create_nested", "rename_key_"])
    @pytest.mark.parametrize("source", ["file", "pickle", "clone"])
    def test_replace_group_through_child(self, tmp_path, op, source):
        # a group that a child deletes or replaces is not served from the
        # cache of the tensordicts above it (#3181)
        e = TensorDict(f=torch.zeros(3, 4), batch_size=[3, 4])
        td = TensorDict(
            n=TensorDict(d=TensorDict(e=e, batch_size=[3]), batch_size=[3]),
            batch_size=[3],
        )
        h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
        if source == "pickle":
            h5td = pickle.loads(pickle.dumps(h5td))
        elif source == "clone":
            h5td = h5td.clone(False)
        # the root and its child cache their own copies of the group
        assert set(h5td["n", "d", "e"].keys()) == {"f"}
        assert set(h5td["n"]["d", "e"].keys()) == {"f"}
        child = h5td["n"]["d"]
        new = TensorDict(g=torch.ones(3), batch_size=[3])
        if op == "del_":
            child.del_("e")
            child.set("e", new)
        elif op == "pop":
            child.pop("e")
            child.set("e", new)
        elif op == "create_nested":
            child.create_nested("e")
            child.set(("e", "g"), torch.ones(3))
        else:
            child.set("h", new)
            child.rename_key_("h", "e", safe=False)
        for sub in (h5td["n", "d", "e"], h5td["n"]["d", "e"], child["e"]):
            assert set(sub.keys()) == {"g"}
        h5td.close()

    @pytest.mark.parametrize("op", ["add", "add_", "mod", "bitwise_and"])
    def test_locked_operand_written_in_place(self, tmp_path, op):
        # #4075: a locked file as the right operand gives the values written
        # since an earlier op listed, and cached, its leaves
        data = TensorDict(x=torch.ones(3, dtype=torch.int64), batch_size=[3])
        h5td = PersistentTensorDict.from_dict(data, tmp_path / "file.h5").lock_()
        h5td * 2
        h5td.set_("x", torch.full((3,), 5))
        expected = getattr(data.clone(), op)(data * 5)
        out = getattr(data.clone(), op)(h5td)
        assert (out == expected).all()

    def test_device_setter(self, tmp_path):
        # as on a TensorDict, the device changes only through to()
        td = TensorDict({"a": torch.zeros(3)}, [3])
        h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
        with pytest.raises(RuntimeError, match="device cannot be set"):
            h5td.device = "cpu"
        assert h5td.device is None
        h5td.close()

    def test_set_named_sub_td_keeps_names(self, tmp_path):
        # as on a TensorDict, a nested tensordict keeps its names (#2252)
        td = TensorDict({"a": torch.zeros(4), "meta": {"m": torch.zeros(4, 3)}}, [4])
        td.names = ["t"]
        h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
        assert h5td["meta"].names == ["t"]
        h5td["s"] = TensorDict(
            {"y": torch.zeros(4, 2)}, batch_size=[4, 2], names=["t", "u"]
        )
        assert h5td["s"].names == ["t", "u"]
        h5td.close()

    def test_rename_clashing_with_nested_names_raises(self, tmp_path):
        # a new name that clashes with a kept nested name raises, as on
        # TensorDict, and the names stay as they were
        sub = TensorDict({"y": torch.zeros(4, 2)}, [4, 2], names=["t", "x"])
        td = TensorDict({"s": sub}, [4], names=["t"])
        with pytest.raises(ValueError, match="non-unique"):
            PersistentTensorDict.from_dict(td, filename=tmp_path / "a.h5", names=["x"])
        h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "b.h5")
        with pytest.raises(ValueError, match="non-unique"):
            h5td.names = ["x"]
        assert h5td.names == ["t"]
        assert h5td["s"].names == ["t", "x"]
        h5td.close()

    _STORED_METADATA_WARNING = "default will change to restoring the stored ones"

    @staticmethod
    def _stored_metadata(path):
        # the metadata that every group of the file stores, by group path
        with h5py.File(path, "r") as file:
            groups = {"": file}
            file.visititems(
                lambda name, node: (
                    groups.__setitem__(name, node)
                    if isinstance(node, h5py.Group)
                    else None
                )
            )
            return {
                name: json.loads(group.attrs["__tensordict__"])
                for name, group in groups.items()
                if "__tensordict__" in group.attrs
            }

    def _from_h5_warnings(self, path, **kwargs):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            td = TensorDict.from_h5(path, **kwargs)
        record = [w for w in record if self._STORED_METADATA_WARNING in str(w.message)]
        return td, record

    def test_h5_writers_store_batch_sizes_and_names(self, tmp_path):
        # #3263: every writer of an h5 file stores the batch size and the names
        # of each group, for from_h5 to restore them in 0.17
        td = TensorDict(
            a=torch.zeros(3),
            nested=TensorDict(
                c=torch.zeros(3, 1, 2),
                deep=TensorDict(x=torch.zeros(3, 2, 5), batch_size=[3, 2]),
                batch_size=[3],
            ),
            batch_size=[3],
            names=["time"],
        )
        expected = {
            "": {"batch_size": [3], "names": ["time"], "version": 1},
            "nested": {"batch_size": [3], "names": ["time"], "version": 1},
            "nested/deep": {
                "batch_size": [3, 2],
                "names": ["time", None],
                "version": 1,
            },
        }
        td.to_h5(tmp_path / "to_h5.h5").close()
        assert self._stored_metadata(tmp_path / "to_h5.h5") == expected
        h5td = PersistentTensorDict.from_dict(td, tmp_path / "from_dict.h5")
        clone = h5td.clone(newfile=tmp_path / "clone.h5")
        # an entry read under a nested key has the batch size of its parent
        h5td.get(("nested", "deep"))
        clone_nested_key = h5td.clone(newfile=tmp_path / "clone_nested_key.h5")
        h5td.close()
        clone.close()
        clone_nested_key.close()
        from_dict = self._stored_metadata(tmp_path / "from_dict.h5")
        assert from_dict["nested/deep"] == expected["nested/deep"]
        assert self._stored_metadata(tmp_path / "clone.h5") == from_dict
        assert self._stored_metadata(tmp_path / "clone_nested_key.h5") == from_dict
        PersistentTensorDict.from_dict(
            {"a": torch.zeros(3, 4), "b": {"c": torch.zeros(3, 4, 2)}},
            tmp_path / "dict.h5",
        ).close()
        assert self._stored_metadata(tmp_path / "dict.h5") == {
            "": {"batch_size": [3, 4], "version": 1},
            "b": {"batch_size": [3, 4, 2], "version": 1},
        }

    def test_from_dict_keeps_names_of_flat_source(self, tmp_path):
        # from_dict dropped the names of a source without a nested entry
        td = TensorDict(a=torch.ones(4, 3), batch_size=[4, 3], names=["t", "e"])
        h5td = PersistentTensorDict.from_dict(td, tmp_path / "s.h5")
        assert h5td.names == ["t", "e"]
        h5td.close()
        h5td = PersistentTensorDict.from_h5(tmp_path / "s.h5")
        assert h5td.names == ["t", "e"]
        h5td.close()
        # a batch size with other dims than the source still returns
        h5td = PersistentTensorDict.from_dict(td, tmp_path / "b.h5", batch_size=[4])
        assert h5td.batch_size == torch.Size([4])
        h5td.close()

    def test_clone_empty_nested(self, tmp_path):
        # #3412: clone(newfile=) raised a KeyError on an empty nested
        # tensordict, which has no leaf to copy
        td = TensorDict(
            a=torch.zeros(3),
            e=TensorDict(batch_size=[3]),
            f=TensorDict(g=TensorDict(batch_size=[3, 2]), batch_size=[3, 2]),
            batch_size=[3],
        )
        h5td = PersistentTensorDict.from_dict(td, tmp_path / "s.h5")
        clone = h5td.clone(newfile=tmp_path / "clone.h5")
        assert set(clone.keys(include_nested=True)) == {"a", "e", "f", ("f", "g")}
        assert clone["e"].batch_size == torch.Size([3])
        assert clone["f"].batch_size == torch.Size([3, 2])
        assert clone["f"]["g"].batch_size == torch.Size([3, 2])
        h5td.close()
        clone.close()
        stored = self._stored_metadata(tmp_path / "clone.h5")
        assert stored == self._stored_metadata(tmp_path / "s.h5")
        assert stored["e"]["batch_size"] == [3]
        assert stored["f/g"]["batch_size"] == [3, 2]

    @pytest.mark.parametrize(
        "td,kwargs,batch_size,nested_batch_size",
        [
            # the stored root batch size
            (TensorDict(a=torch.zeros(3, 4), batch_size=[3]), {}, [3], None),
            # names
            (
                TensorDict(a=torch.zeros(3), batch_size=[3], names=["t"]),
                {},
                [3],
                None,
            ),
            # the stored nested batch size
            (
                TensorDict(
                    a=torch.zeros(3),
                    nested=TensorDict(c=torch.zeros(3, 1, 2), batch_size=[3]),
                    batch_size=[3],
                ),
                {},
                [3],
                [3],
            ),
            # an empty tensordict
            (TensorDict(batch_size=[3]), {}, [3], None),
            # batch_size= is kept, and the nested groups get their stored ones
            (
                TensorDict(
                    a=torch.zeros(3),
                    nested=TensorDict(c=torch.zeros(3, 1), batch_size=[3, 1]),
                    batch_size=[3],
                ),
                {"batch_size": [3]},
                [3],
                [3, 1],
            ),
            # auto_batch_size=True keeps the names
            (
                TensorDict(a=torch.zeros(3), batch_size=[3], names=["t"]),
                {"auto_batch_size": True},
                [3],
                None,
            ),
            # auto_batch_size=True keeps the batch size of an empty tensordict
            (
                TensorDict(
                    a=torch.zeros(3),
                    nested=TensorDict(batch_size=[3]),
                    batch_size=[3],
                ),
                {"auto_batch_size": True},
                [3],
                [3],
            ),
            # batch_dims cuts the stored batch size of an empty tensordict
            (
                TensorDict(
                    a=torch.zeros(3),
                    nested=TensorDict(batch_size=[3, 2]),
                    batch_size=[3],
                ),
                {"auto_batch_size": True, "batch_dims": 1},
                [3],
                [3],
            ),
        ],
        ids=[
            "root_batch_size",
            "names",
            "nested_batch_size",
            "empty",
            "batch_size",
            "auto_names",
            "auto_empty",
            "auto_batch_dims",
        ],
    )
    def test_from_h5_restores_stored_metadata(
        self, tmp_path, td, kwargs, batch_size, nested_batch_size
    ):
        # #3263: from_h5 restores the stored batch sizes and names, as from_zarr
        path = tmp_path / "file.h5"
        td.to_h5(path).close()
        h5td, record = self._from_h5_warnings(path, **kwargs)
        assert not record
        assert h5td.batch_size == torch.Size(batch_size)
        assert h5td.names == td.names
        if nested_batch_size is not None:
            assert h5td["nested"].batch_size == torch.Size(nested_batch_size)
        h5td.close()

    def test_from_h5_silent_when_stored_metadata_matches(self, tmp_path):
        # #3263: no warning where from_h5 will return the same in 0.17
        td = TensorDict(
            a=torch.zeros(3),
            nested=TensorDict(c=torch.zeros(3, 1, 2), batch_size=[3]),
            batch_size=[3],
        )
        path = tmp_path / "file.h5"
        td.to_h5(path).close()
        # auto_batch_size=True infers the batch sizes of non-empty tensordicts
        h5td, record = self._from_h5_warnings(path, auto_batch_size=True)
        assert not record
        assert h5td["nested"].batch_size == torch.Size([3, 1, 2])
        h5td.close()
        # batch_size= is the stored batch size of every nested tensordict
        h5td, record = self._from_h5_warnings(path, batch_size=[3])
        assert not record
        assert h5td.batch_size == torch.Size([3])
        assert h5td["nested"].batch_size == torch.Size([3])
        h5td.close()
        # batch_dims cuts the batch size that a non-tensor entry keeps
        TensorDict(
            a=torch.zeros(3, 2),
            nested=TensorDict(s="hi", b=torch.zeros(3, 2, 5), batch_size=[3, 2]),
            batch_size=[3],
        ).to_h5(path).close()
        h5td, record = self._from_h5_warnings(path, auto_batch_size=True, batch_dims=1)
        assert not record
        assert h5td["nested"].batch_size == torch.Size([3])
        h5td.close()
        # the stored batch sizes are the inferred ones
        TensorDict(
            a=torch.zeros(3, 4),
            nested=TensorDict(c=torch.zeros(3, 4), batch_size=[3, 4]),
            batch_size=[3, 4],
        ).to_h5(path).close()
        for kwargs in ({}, {"batch_size": [3, 4]}):
            h5td, record = self._from_h5_warnings(path, **kwargs)
            assert not record
            h5td.close()
        # a file written before the metadata was stored loads as it did
        with h5py.File(path, "w") as file:
            file.create_dataset("a", data=np.zeros((3, 4)))
            file.create_dataset("nested/c", data=np.zeros((3, 1, 2)))
        for kwargs in ({}, {"batch_size": [3]}):
            h5td, record = self._from_h5_warnings(path, **kwargs)
            assert not record
            assert h5td["nested"].batch_size == (
                torch.Size(kwargs.get("batch_size", [3, 1, 2]))
            )
            h5td.close()
        # an attribute of that name that tensordict did not write is ignored
        with h5py.File(path, "a") as file:
            file.attrs["__tensordict__"] = "not json"
            file["nested"].attrs["__tensordict__"] = 1
        h5td, record = self._from_h5_warnings(path)
        assert not record
        assert h5td["nested"].batch_size == torch.Size([3, 1, 2])
        h5td.close()

    def test_named_file_new_batch_dims(self, tmp_path):
        # a file written with names raised in reshape, apply with a batch size
        # of other dims, and sum over all dims: they give the dense result
        td = TensorDict(
            a=torch.arange(12.0).reshape(4, 3), batch_size=[4, 3], names=["t", "e"]
        )
        path = tmp_path / "file.h5"
        td.to_h5(path).close()
        h5td = PersistentTensorDict.from_h5(path)
        for op in (
            lambda t: t.reshape(-1),
            lambda t: t.apply(lambda x: x[:, 0], batch_size=[4]),
            lambda t: t.apply(lambda x: x.unsqueeze(-1), batch_size=[4, 3, 1]),
            lambda t: t.sum(0),
            lambda t: t.sum(),
        ):
            result, expected = op(h5td), op(td)
            assert result.batch_size == expected.batch_size
            assert result.names == expected.names
            torch.testing.assert_close(result["a"], expected["a"])
        h5td.close()

    def test_named_file_empty_recurse_names_nested(self, tmp_path):
        # empty(True, batch_size=...) gave a named root an unnamed group
        td = TensorDict(
            a=torch.zeros(4, 3),
            n=TensorDict(x=torch.zeros(4, 3, 2), batch_size=[4, 3, 2]),
            batch_size=[4, 3],
            names=["t", "e"],
        )
        path = tmp_path / "file.h5"
        td.to_h5(path).close()
        h5td = PersistentTensorDict.from_h5(path)
        result = h5td.empty(True, batch_size=[4, 3])
        assert result.names == ["t", "e"]
        assert result["n"].names[:2] == ["t", "e"]
        h5td.close()

    def test_named_file_reshape_drops_names(self, tmp_path):
        # reshape to as many dims kept the stored names, on dims of other data
        td = TensorDict(
            a=torch.arange(12.0).reshape(4, 3),
            n=TensorDict(x=torch.zeros(4, 3, 2), batch_size=[4, 3, 2]),
            batch_size=[4, 3],
            names=["t", "e"],
        )
        path = tmp_path / "file.h5"
        td.to_h5(path).close()
        h5td = PersistentTensorDict.from_h5(path)
        for locked in (False, True):
            if locked:
                h5td.lock_()
            result, expected = h5td.reshape(3, 4), td.reshape(3, 4)
            assert result.names == expected.names == [None, None]
            assert result["n"].names == expected["n"].names
            assert result.is_locked is locked
            torch.testing.assert_close(result["a"], expected["a"])
        result, expected = h5td["n"].reshape(2, 3, 4), td["n"].reshape(2, 3, 4)
        assert result.names == expected.names
        h5td.close()

    @pytest.mark.parametrize(
        "root_attr,nested_attr,nested",
        [
            ('{"names": 5}', None, "tensor"),
            ('{"names": true}', None, "tensor"),
            ('{"names": "ab"}', None, "tensor"),
            ('{"batch_size": 3}', None, "tensor"),
            ('{"batch_size": [1e400]}', None, "tensor"),
            ('{"batch_size": [3]}', '{"batch_size": 3}', "empty"),
            ('{"batch_size": [3]}', '{"batch_size": 3}', "non_tensor"),
            ('{"batch_size": [3]}', '{"batch_size": {"x": 1}}', "empty"),
        ],
        ids=[
            "names_int",
            "names_bool",
            "names_str",
            "batch_size_int",
            "batch_size_float",
            "nested_batch_size_int_empty",
            "nested_batch_size_int_non_tensor",
            "nested_batch_size_dict_empty",
        ],
    )
    @pytest.mark.parametrize(
        "from_h5,kwargs",
        [
            (PersistentTensorDict.from_h5, {}),
            (PersistentTensorDict.from_h5, {"auto_batch_size": True}),
            (PersistentTensorDict.from_h5, {"auto_batch_size": True, "batch_dims": 1}),
            (TensorDict.from_h5, {}),
        ],
        ids=["default", "auto", "auto_batch_dims", "tensordict"],
    )
    def test_from_h5_ignores_malformed_stored_metadata(
        self, tmp_path, root_attr, nested_attr, nested, from_h5, kwargs
    ):
        # #3263: a "__tensordict__" attribute whose values have the wrong types
        # is ignored for its own group: the file loads, and warns, as without it
        def load(path, root_attr, nested_attr):
            with h5py.File(path, "w") as file:
                file["a"] = np.zeros((3, 4), dtype=np.float32)
                group = file.create_group("nested")
                if nested != "empty":
                    group["b"] = np.zeros((3, 2), dtype=np.float32)
                if nested == "non_tensor":
                    group["s"] = "hello"
                if root_attr is not None:
                    file.attrs["__tensordict__"] = root_attr
                if nested_attr is not None:
                    group.attrs["__tensordict__"] = nested_attr
            with warnings.catch_warnings(record=True) as record:
                warnings.simplefilter("always")
                td = from_h5(path, **kwargs)
            record = [
                w for w in record if self._STORED_METADATA_WARNING in str(w.message)
            ]
            result = (
                td.batch_size,
                td.names,
                td["nested"].batch_size,
                td["nested"].names,
                set(td.keys(True, True)),
                len(record),
            )
            td.close()
            return result

        result = load(tmp_path / "malformed.h5", root_attr, nested_attr)
        if nested_attr is None:
            # the root attribute is malformed: no stored metadata is left
            expected = load(tmp_path / "plain.h5", None, None)
            assert result[-1] == 0
        else:
            # the well-formed root attribute keeps its meaning
            expected = load(tmp_path / "plain.h5", root_attr, None)
        assert result == expected

    @pytest.mark.parametrize(
        "op_name,args,same_args",
        [
            ("reshape", (6,), (2, 3)),
            ("flatten", (0, 1), (0, 0)),
            ("repeat", (2, 1), (1, 1)),
            ("unflatten", (1, (3, 1)), (1, (3,))),
            ("repeat_interleave", (2, 0), (1, 0)),
            ("gather", (1, torch.zeros(2, 1, dtype=torch.long)), None),
            ("masked_select", (torch.ones(2, 3, dtype=torch.bool),), None),
        ],
    )
    def test_inplace_shape_op_raises_before_writing(
        self, tmp_path, op_name, args, same_args
    ):
        # The file cannot change its batch size in place: the call raises
        # before it rewrites any dataset
        td = TensorDict(
            {"x": torch.zeros(2, 3, 4), "n": {"y": torch.zeros(2, 3)}}, [2, 3]
        )
        h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
        with pytest.raises(
            NotImplementedError, match="changes the batch size.*to_tensordict"
        ):
            getattr(h5td, op_name)(*args, inplace=True)
        assert h5td.batch_size == (2, 3)
        assert h5td["x"].shape == (2, 3, 4)
        assert h5td["n", "y"].shape == (2, 3)
        if same_args is not None:
            # a call that keeps the batch size still works
            assert getattr(h5td, op_name)(*same_args, inplace=True) is h5td
        h5td.close()

    def test_masked_select_copies_nested_group(self, tmp_path):
        # masked_select copies the data: a nested group of the file, or of a
        # view of it, is not a view of the file
        td = TensorDict(
            a=torch.arange(3.0),
            n=TensorDict(x=torch.arange(3.0), batch_size=[3]),
            batch_size=[3],
        )
        h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
        mask = torch.tensor([True, False, True])
        for data in (h5td, h5td[:]):
            out = data.masked_select(mask)
            assert type(out["n"]) is TensorDict
            assert set(out.keys(True, True)) == {"a", ("n", "x")}
            assert (out == td.masked_select(mask)).all()
            out["n"].zero_()
            assert (h5td["n", "x"] == torch.arange(3.0)).all()
        h5td.close()

    def test_masked_select_view_keeps_tensorclass(self):
        # a view of a dense tensordict is not copied: its nested tensorclass
        # stays one, as in the masked_select of the dense tensordict
        tc = _NestedData(
            a=torch.arange(3.0), n=TensorDict(batch_size=[3]), batch_size=[3]
        )
        td = TensorDict(n=TensorDict(tc=tc, batch_size=[3]), batch_size=[3])
        mask = torch.tensor([True, False, True])
        expected = td.masked_select(mask)
        view = td._get_sub_tensordict(slice(None))
        holder = TensorDict(q=view, batch_size=[3])
        for out in (view.masked_select(mask), holder.masked_select(mask)["q"]):
            assert type(out["n", "tc"]) is type(expected["n", "tc"]) is _NestedData
            assert (out["n", "tc"].a == expected["n", "tc"].a).all()

    @pytest.mark.parametrize(
        "op",
        [
            lambda td: td.flatten(0, 1, inplace=True),
            lambda td: td.reshape(6, inplace=True),
            lambda td: td.pad([0, 1], inplace=True),
        ],
        ids=["flatten", "reshape", "pad"],
    )
    def test_inplace_shape_op_in_parent_raises_before_writing(self, tmp_path, op):
        # A tensordict that holds a file raises before it rewrites its own
        # leaves, which come before the file
        h5td = PersistentTensorDict.from_dict(
            TensorDict({"y": torch.zeros(2, 3)}, [2, 3]),
            filename=tmp_path / "file.h5",
        )
        td = TensorDict({"a": torch.arange(6.0).view(2, 3), "h": h5td}, [2, 3])
        with pytest.raises(
            NotImplementedError, match="PersistentTensorDict at key 'h'"
        ):
            op(td)
        assert td.batch_size == (2, 3)
        assert td["a"].shape == (2, 3)
        assert h5td.batch_size == (2, 3)
        assert h5td["y"].shape == (2, 3)
        h5td.close()

    def test_batch_size_setter_incompatible(self, tmp_path):
        # as on a TensorDict, an incompatible batch size raises and the old
        # one stays
        td = TensorDict({"a": torch.zeros(2, 3)}, [2])
        h5td = PersistentTensorDict.from_dict(
            td, filename=tmp_path / "file.h5", device="cpu"
        )
        with pytest.raises(RuntimeError, match="batch size and array size mismatch"):
            h5td.batch_size = [5]
        assert h5td.batch_size == (2,)
        with pytest.raises(RuntimeError, match="batch size and array size mismatch"):
            h5td.to(batch_size=[5])
        with pytest.raises(RuntimeError, match="batch size and array size mismatch"):
            h5td.to("cpu", batch_size=[5])
        assert h5td.batch_size == (2,)
        h5td.batch_size = [2, 3]
        assert h5td.batch_size == (2, 3)
        h5td.close()

    def test_replace_does_not_write_into_arg(self, tmp_path):
        # https://github.com/pytorch/tensordict/issues/2984
        h5td = PersistentTensorDict.from_dict(
            TensorDict(a=torch.zeros(3), nested={"x": torch.zeros(3)}, batch_size=[3]),
            filename=tmp_path / "file.h5",
        )
        td = TensorDict(a=torch.ones(3), batch_size=[3])
        out = td.replace(h5td, b=torch.ones(3), nested={"y": torch.ones(3)})
        assert set(h5td.keys(True)) == {"a", "nested", ("nested", "x")}
        assert type(out) is TensorDict
        assert set(out.keys(True)) == {
            "a",
            "b",
            "nested",
            ("nested", "x"),
            ("nested", "y"),
        }
        assert (out["a"] == 0).all()
        assert (out["b"] == 1).all()
        assert (out["nested", "y"] == 1).all()
        # An indexed file is a view that shares the file too.
        for index in (slice(0, 2), 0, torch.tensor([0, 2])):
            sub = h5td[index]
            out = TensorDict(batch_size=sub.batch_size).replace(
                sub, b=torch.ones(sub.batch_size)
            )
            assert set(h5td.keys()) == {"a", "nested"}
            assert type(out) is TensorDict
            assert out.batch_size == sub.batch_size
            assert set(out.keys()) == {"a", "b", "nested"}
            assert (out["b"] == 1).all()
        h5td.close()

    def test_replace_does_not_write_into_nested_file_of_arg(self, tmp_path):
        # https://github.com/pytorch/tensordict/issues/2984
        class Data(TensorClass):
            a: torch.Tensor

        class Typed(TypedTensorDict):
            a: torch.Tensor

        files = [
            PersistentTensorDict.from_dict(
                TensorDict(a=torch.zeros(3), batch_size=[3]),
                filename=tmp_path / f"file{i}.h5",
            )
            for i in range(6)
        ]
        # A lazy stack writes each entry into every member.
        stack = lazy_stack(files[:2])
        out = TensorDict(batch_size=[2, 3]).replace(stack, b=torch.ones(2, 3))
        assert [set(f.keys()) for f in files[:2]] == [{"a"}, {"a"}]
        assert set(out.keys()) == {"a", "b"}
        assert (out["b"] == 1).all()
        # A nested file that the keyword entries merge into, also deeper (by
        # a nested key) and inside a lazy stack; a nested tensorclass beside
        # it keeps its type.
        arg = TensorDict(
            h=files[2],
            tc=Data(a=torch.zeros(3), batch_size=[3]),
            batch_size=[3],
        )
        out = TensorDict(batch_size=[3]).replace(arg, h={"b": torch.ones(3)})
        assert set(files[2].keys()) == {"a"}
        assert set(out["h"].keys()) == {"a", "b"}
        assert (out["h", "b"] == 1).all()
        assert type(out["tc"]) is Data
        arg = lazy_stack(
            [TensorDict(n={"h": files[3]}, batch_size=[3]) for _ in range(2)]
        )
        out = TensorDict(batch_size=[2, 3]).replace(
            arg, n={("h", "b"): torch.ones(2, 3)}
        )
        assert set(files[3].keys()) == {"a"}
        assert (out["n", "h", "b"] == 1).all()
        # A tensorclass or a TypedTensorDict over a nested file keeps its type.
        arg = TensorDict(
            tc=Data.from_tensordict(files[4]),
            typed=Typed.from_tensordict(files[5]),
            batch_size=[3],
        )
        out = TensorDict(batch_size=[3]).replace(
            arg, tc={"a": torch.ones(3)}, typed={"b": torch.ones(3)}
        )
        assert type(out["tc"]) is Data
        assert type(out["typed"]) is Typed
        assert (out["tc"].a == 1).all()
        assert (out["typed", "b"] == 1).all()
        assert (files[4]["a"] == 0).all()
        assert set(files[5].keys()) == {"a"}
        # As the argument, it is read into a TensorDict, which takes any key.
        out = TensorDict(batch_size=[3]).replace(
            Data.from_tensordict(files[4]), b=torch.ones(3)
        )
        assert set(out.keys()) == {"a", "b"}
        assert set(files[4].keys()) == {"a"}
        for f in files:
            f.close()

    def test_replace_keeps_untouched_entries_of_arg_live(self, tmp_path):
        # https://github.com/pytorch/tensordict/issues/2984: the keyword
        # entries go into new containers only along the keys they touch, and
        # the other entries of the file stay live views of the type they had.
        class Data(TensorClass):
            x: torch.Tensor

        class Typed(TypedTensorDict):
            x: torch.Tensor

        h5td = PersistentTensorDict.from_dict(
            TensorDict(
                a=torch.zeros(3),
                g={"x": torch.zeros(3), "gg": {"y": torch.zeros(3)}},
                k={"x": torch.zeros(3)},
                batch_size=[3],
            ),
            filename=tmp_path / "file.h5",
        )
        keys = set(h5td.keys(True))
        out = TensorDict(batch_size=[3]).replace(
            h5td, b=torch.ones(3), g={"z": torch.ones(3)}
        )
        assert type(out["g"]) is TensorDict
        assert type(out["g", "gg"]) is PersistentTensorDict
        assert type(out["k"]) is PersistentTensorDict
        assert (out["g", "z"] == 1).all()
        sub_out = TensorDict(batch_size=[2]).replace(h5td[:2], b=torch.ones(2))
        assert type(sub_out["g"]) is type(h5td[:2]["g"])
        stack_out = TensorDict(batch_size=[2, 3]).replace(
            lazy_stack([h5td, h5td]), b=torch.ones(2, 3)
        )
        assert (stack_out["b"] == 1).all()
        arg = TensorDict(
            h=h5td,
            tc=Data.from_tensordict(h5td["k"]),
            typed=Typed.from_tensordict(h5td["k"]),
            batch_size=[3],
        )
        nested_out = TensorDict(batch_size=[3]).replace(
            arg, h={("g", "gg", "w"): torch.ones(3)}
        )
        assert type(nested_out["h", "g", "gg"]) is TensorDict
        assert set(nested_out["h", "g", "gg"].keys()) == {"y", "w"}
        assert type(nested_out["h", "k"]) is PersistentTensorDict
        assert type(nested_out["tc"]) is Data
        assert type(nested_out["tc"]._tensordict) is PersistentTensorDict
        assert type(nested_out["typed"]) is Typed
        assert set(h5td.keys(True)) == keys
        # a later write to the file shows through the untouched entries
        h5td["g", "gg", "y"] = torch.full((3,), 2.0)
        h5td["k", "x"] = torch.full((3,), 2.0)
        h5td["g", "x"] = torch.full((3,), 2.0)
        assert (out["g", "gg", "y"] == 2).all()
        assert (out["k", "x"] == 2).all()
        assert (sub_out["g", "x"] == 2).all()
        assert (stack_out["g", "x"] == 2).all()
        assert (nested_out["h", "k", "x"] == 2).all()
        assert (nested_out["tc"].x == 2).all()
        assert (nested_out["typed", "x"] == 2).all()
        h5td.close()

    @staticmethod
    def _loader_data(tmp_path, mode="r+"):
        td = TensorDict(
            {
                "x": torch.randn(300, 4),
                ("nested", "y"): torch.arange(300),
                "s": "text",
            },
            batch_size=[300],
        )
        PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5").close()
        return PersistentTensorDict.from_h5(tmp_path / "file.h5", mode=mode)

    # gh-3218: the workers sent a lazy view of the file, which pickles as the
    # file name, so the main process read every batch
    @pytest.mark.timeout(120)
    @pytest.mark.parametrize(
        "sampler",
        [
            "batch_sampler",
            pytest.param(
                "sampler",
                marks=pytest.mark.xfail(
                    strict=True,
                    raises=AssertionError,
                    reason="#3218: with sampler=BatchSampler and batch_size=None "
                    "the DataLoader calls __getitem__, so workers still send a "
                    "lazy view",
                ),
            ),
        ],
    )
    def test_dataloader_workers_read_rows(self, tmp_path, monkeypatch, sampler):
        # with spawn, the workers can open the file only if it is read-only
        h5td = self._loader_data(tmp_path, mode="r")
        reads = []
        read_array_at = PersistentTensorDict._read_array_at

        def logged_read_array_at(self, array, idx):
            reads.append(array.name)
            return read_array_at(self, array, idx)

        monkeypatch.setattr(
            PersistentTensorDict, "_read_array_at", logged_read_array_at
        )
        batch_sampler = BatchSampler(SequentialSampler(range(300)), 64, False)
        kwargs = {
            "batch_sampler": {"batch_sampler": batch_sampler},
            "sampler": {"sampler": batch_sampler, "batch_size": None},
        }[sampler]
        loader = DataLoader(  # noqa: TOR401
            h5td, num_workers=2, collate_fn=_keep_batch, **kwargs
        )
        batches = list(loader)
        assert len(batches) == 5
        for idx, batch in zip(batch_sampler, batches):
            assert type(batch) is TensorDict
            assert type(batch["nested"]) is TensorDict
            expected = h5td[idx].to_tensordict()
            assert batch.batch_size == expected.batch_size
            assert (batch["x"] == expected["x"]).all()
            assert (batch["nested", "y"] == expected["nested", "y"]).all()
            assert batch["s"] == expected["s"]
        # the workers read the rows, the main process none
        reads.clear()
        for batch in batches:
            batch["x"], batch["nested", "y"]
        assert reads == []
        h5td.close()

    @pytest.mark.timeout(120)
    def test_dataloader_no_workers_gives_view(self, tmp_path):
        h5td = self._loader_data(tmp_path)
        batch = next(iter(DataLoader(h5td, batch_size=64)))  # noqa: TOR401
        assert type(batch) is _SubTensorDict
        # a write to the batch reaches the file
        batch["x"] = torch.zeros(64, 4)
        assert (h5td["x"][:64] == 0).all()
        assert (h5td["x"][64:] != 0).any()
        h5td.close()

    # gh-3218: in a worker, the batch pickles with its rows. The lazy view
    # pickled as the file name, and unpickling it in the main process reopened
    # the file with mode="w", which raised.
    def test_getitems_in_worker(self, tmp_path, monkeypatch):
        h5td = PersistentTensorDict(
            filename=tmp_path / "w.h5", mode="w", batch_size=[100]
        )
        h5td["x"] = torch.arange(100.0)
        h5td["n", "y"] = torch.arange(100)
        monkeypatch.setattr(
            tensordict_persistent, "get_worker_info", object, raising=False
        )
        batch = pickle.loads(pickle.dumps(h5td.__getitems__([3, 1, 4])))
        assert type(batch) is TensorDict
        assert (batch["x"] == torch.tensor([3.0, 1.0, 4.0])).all()
        # a key still gives the entry
        assert (h5td.__getitems__("x") == h5td["x"]).all()
        assert (h5td.__getitems__(("n", "y")) == h5td["n", "y"]).all()
        h5td.close()

    @pytest.mark.parametrize("mode", ["w", "w-", "x", "a", "r+"])
    @pytest.mark.parametrize("op", ["copy", "to", "replace", "pickle", "clone"])
    def test_copy_keeps_file_data(self, tmp_path, mode, op):
        # #3606: a copy opened the file again with the mode of the original,
        # and "w", "w-" and "x" raised (the unpickling of a closed "w" file
        # emptied it). "a" and "r+" pin the modes that worked.
        path = tmp_path / "s.h5"
        if mode == "r+":
            PersistentTensorDict(filename=path, mode="w").close()
        h5td = PersistentTensorDict(filename=path, mode=mode, batch_size=[3])
        h5td["a"] = torch.arange(3.0)
        h5td["n", "b"] = torch.ones(3, 2)
        if op == "copy":
            out = h5td.copy()
        elif op == "to":
            out = h5td.to("cpu")
        elif op == "replace":
            out = h5td.replace(c=torch.zeros(3))
        elif op == "pickle":
            out = pickle.loads(pickle.dumps(h5td))
        else:
            out = h5td.clone(newfile=tmp_path / "clone.h5")
        assert out.mode == mode
        for td in (out, h5td):
            assert (td["a"] == torch.arange(3.0)).all()
            assert (td["n", "b"] == 1).all()
        # the copy is as writable as the original, and shares its file
        out["d"] = torch.full((3,), 2.0)
        assert ("d" in h5td.keys()) is (op != "clone")
        out.close()
        h5td.close()
        stored = PersistentTensorDict(filename=path, mode="r", batch_size=[3])
        assert (stored["a"] == torch.arange(3.0)).all()
        assert (stored["n", "b"] == 1).all()
        stored.close()

    @pytest.mark.parametrize("mode", ["w", "x", "a"])
    def test_unpickle_after_close_keeps_file_data(self, tmp_path, mode):
        # #3606: unpickling a tensordict made with mode="w" emptied the file
        # once the writer had closed it, and one made with "x" raised
        path = tmp_path / "s.h5"
        h5td = PersistentTensorDict(filename=path, mode=mode, batch_size=[3])
        h5td["a"] = torch.arange(3.0)
        payload = pickle.dumps(h5td)
        h5td.close()
        out = pickle.loads(payload)
        assert (out["a"] == torch.arange(3.0)).all()
        out.close()
        stored = PersistentTensorDict(filename=path, mode="r", batch_size=[3])
        assert (stored["a"] == torch.arange(3.0)).all()
        stored.close()

    @classmethod
    def unpickle_and_hold(cls, payload, q1, q2):
        out = pickle.loads(payload)

        def read():
            try:
                return out["a"].tolist()
            except Exception as err:
                return repr(err)

        q1.put(read())
        assert q2.get(timeout=TIMEOUT) == "loaded"
        q1.put(read())
        out.close()

    def test_unpickle_while_another_process_holds_file(self, tmp_path):
        # #3606: a second load of the pickle of a mode="w" tensordict, while
        # another process holds the file that it loaded, fails on the lock of
        # that process; it must not empty the file, which that process reads
        path = tmp_path / "s.h5"
        h5td = PersistentTensorDict(filename=path, mode="w", batch_size=[3])
        h5td["a"] = torch.arange(3.0)
        payload = pickle.dumps(h5td)
        h5td.close()
        q1 = mp.Queue(1)
        q2 = mp.Queue(1)
        p = mp.Process(target=self.unpickle_and_hold, args=(payload, q1, q2))
        p.start()
        try:
            first = q1.get(timeout=TIMEOUT)
            # h5py raises a plain OSError for a locked file on Windows (#4100)
            lock_error = OSError if os.name == "nt" else BlockingIOError
            try:
                out = pickle.loads(payload)
            except lock_error:
                locked = True
            else:
                locked = False
                out.close()
            q2.put("loaded")
            second = q1.get(timeout=TIMEOUT)
        finally:
            p.join()
        if not locked:
            pytest.skip("h5py does not lock files here")
        assert first == [0.0, 1.0, 2.0]
        assert second == [0.0, 1.0, 2.0]
        stored = PersistentTensorDict(filename=path, mode="r", batch_size=[3])
        assert (stored["a"] == torch.arange(3.0)).all()
        stored.close()

    def test_unpickle_locked_file_without_blocking_io_error(
        self, tmp_path, monkeypatch
    ):
        # #4100: for a file that another process holds, h5py on Windows raises
        # an OSError that is no BlockingIOError. The load of the pickle of a
        # mode="w" tensordict then opened the file with "w", which emptied it.
        path = tmp_path / "s.h5"
        h5td = PersistentTensorDict(filename=path, mode="w", batch_size=[3])
        h5td["a"] = torch.arange(3.0)
        payload = pickle.dumps(h5td)
        h5td.close()
        h5py_file = h5py.File

        def locked(name, mode="r", **kwargs):
            if mode == "r+":
                raise OSError(
                    0,
                    "Unable to synchronously open file (unable to lock file, "
                    "errno = 0, error message = 'No error', Win32 GetLastError() = 33)",
                )
            return h5py_file(name, mode=mode, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(h5py, "File", locked)
            with pytest.raises(OSError, match="unable to lock file"):
                pickle.loads(payload)
        stored = PersistentTensorDict(filename=path, mode="r", batch_size=[3])
        assert (stored["a"] == torch.arange(3.0)).all()
        stored.close()

    def test_h5_lazy_stack_setitem_stops_at_first_string(self, tmp_path, monkeypatch):
        # one string decides that the entry stays: the other files are not read
        td = lazy_stack(
            [
                PersistentTensorDict.from_dict(
                    TensorDict(a=torch.ones(2), s=f"row {i}"),
                    filename=tmp_path / f"{i}.h5",
                )
                for i in range(6)
            ]
        )
        get_str = PersistentTensorDict._get_str
        reads = []

        def counted(self, key, *args, **kwargs):
            reads.append(key)
            return get_str(self, key, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(PersistentTensorDict, "_get_str", counted)
            td[0] = torch.tensor(0.0)
        assert reads.count("s") <= 2
        assert td["a"][0].tolist() == [0.0, 0.0]
        assert td.get("s").tolist() == [f"row {i}" for i in range(6)]

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("value", [0, torch.tensor(0.0)], ids=["int", "0-d"])
    def test_h5_view_setitem_number_reads_rows_only(
        self, tmp_path, monkeypatch, value, nested
    ):
        # a write into a view must not read the whole arrays of the file, to
        # look for strings for instance
        td = TensorDict(
            a=torch.ones(4, 2), i=torch.ones(4, dtype=torch.int64), batch_size=[4]
        )
        if nested:
            td = TensorDict(n=td, b=torch.ones(4), batch_size=[4])
        h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")

        def read_full(node):
            raise AssertionError("the whole array was read")

        with monkeypatch.context() as patch:
            patch.setattr(h5td._backend, "read_full", read_full)
            h5td._get_sub_tensordict(slice(0, 2))[0] = value
        for _, stored in h5td.to_tensordict().items(True, True):
            assert (stored[0] == 0).all()
            assert (stored[1:] == 1).all()

    @pytest.mark.parametrize("mode", ["w", "x", "a"])
    def test_unpickle_after_file_removed(self, tmp_path, mode):
        # #3606: pins that unpickling creates a file that was removed: the
        # copy of a "w" or "x" tensordict tries "r+", which cannot open a
        # missing file, and then opens it with its own mode, as it did before
        path = tmp_path / "s.h5"
        h5td = PersistentTensorDict(filename=path, mode=mode, batch_size=[3])
        h5td["a"] = torch.arange(3.0)
        payload = pickle.dumps(h5td)
        h5td.close()
        path.unlink()
        out = pickle.loads(payload)
        assert out.mode == mode
        assert not list(out.keys())
        out["d"] = torch.zeros(3)
        out.close()
        assert path.exists()

    @pytest.mark.parametrize(
        "content,op",
        [
            ("unclean", "copy"),
            ("unclean", "to"),
            ("unclean", "pickle"),
            ("truncated", "copy"),
            ("truncated", "pickle"),
            ("not_h5", "copy"),
            ("not_h5", "pickle"),
            ("other_batch_size", "copy"),
            ("other_batch_size", "to"),
        ],
    )
    def test_copy_never_empties_file(self, tmp_path, content, op):
        # #4444: with mode="w", a copy or the load of a pickle emptied a file
        # that "r+" could not open, or whose arrays the copy then refused
        path = tmp_path / "s.h5"
        h5td = PersistentTensorDict(filename=path, mode="w", batch_size=[3])
        h5td["a"] = torch.arange(3.0)
        payload = pickle.dumps(h5td)
        h5td.close()
        if content == "unclean":
            # what a killed writer of the "latest" format leaves: a file with
            # all its data, and a flag that "h5clear -s" resets
            live = tmp_path / "live.h5"
            with h5py.File(live, "w", libver="latest", locking=False) as f:
                f["a"] = np.arange(3.0)
                f.flush()
                path.write_bytes(live.read_bytes())
        elif content == "truncated":
            path.write_bytes(path.read_bytes()[:-1])
        elif content == "not_h5":
            path.write_bytes(b"not an h5 file\n")
        else:
            with h5py.File(path, "w") as f:
                f["a"] = np.arange(5.0)
        before = path.read_bytes()
        error = ValueError if content == "other_batch_size" else OSError
        with pytest.raises(error, match=r"s\.h5") as excinfo:
            if op == "copy":
                h5td.copy()
            elif op == "to":
                h5td.to("cpu")
            else:
                pickle.loads(payload)
        assert path.read_bytes() == before
        # the error keeps no handle open: h5py cannot truncate an open file
        h5py.File(path, "w").close()
        assert excinfo.value is not None

    def test_copy_while_another_thread_makes_file(self, tmp_path, monkeypatch):
        # #4444: with mode="w", the copy makes a missing file. If another thread
        # was faster, it must open the file of that one
        path = tmp_path / "s.h5"
        h5td = PersistentTensorDict(filename=path, mode="w", batch_size=[3])
        h5td["a"] = torch.arange(3.0)
        h5td.close()
        path.unlink()
        h5py_file = h5py.File
        made = []

        def after_the_first_open(name, mode="r", **kwargs):
            try:
                return h5py_file(name, mode=mode, **kwargs)
            finally:
                if not made:
                    made.append(h5py_file(path, "w"))
                    made[0]["b"] = np.arange(3.0)

        with monkeypatch.context() as patch:
            patch.setattr(h5py, "File", after_the_first_open)
            out = h5td.copy()
        assert list(out.keys()) == ["b"]
        assert (out["b"] == torch.arange(3.0)).all()
        out.close()
        made[0].close()

    @pytest.mark.parametrize("as_bytes", [False, True])
    def test_unpickle_creates_target_of_dangling_link(self, tmp_path, as_bytes):
        # #4444: the load of a mode="w" pickle creates the file that a link
        # points to if it is missing, and must not empty it if it exists
        path = tmp_path / "s.h5"
        target = tmp_path / "target.h5"
        filename = os.fsencode(path) if as_bytes else path
        h5td = PersistentTensorDict(filename=filename, mode="w", batch_size=[3])
        h5td["a"] = torch.arange(3.0)
        payload = pickle.dumps(h5td)
        h5td.close()
        path.unlink()
        try:
            path.symlink_to(target)
        except OSError:
            pytest.skip("cannot create a symlink here")
        out = pickle.loads(payload)
        assert not list(out.keys())
        out["d"] = torch.zeros(3)
        out.close()
        before = target.read_bytes()[:-1]
        target.write_bytes(before)
        with pytest.raises(OSError, match="truncated file"):
            pickle.loads(payload)
        assert target.read_bytes() == before

    @pytest.mark.parametrize("mode", ["w", "w-", "x"])
    @pytest.mark.parametrize(
        "content,op",
        [
            ("truncated", "copy"),
            ("truncated", "pickle"),
            ("not_h5", "copy"),
            ("not_h5", "pickle"),
            ("other_batch_size", "copy"),
        ],
    )
    def test_copy_of_unreadable_file_follows_mode(self, tmp_path, mode, content, op):
        # #3606: pins what a copy does with a file that "r+" cannot open. The
        # mode of the original decides, as it did before the copy tried "r+":
        # "w-" and "x" refuse the file. "w" raises the error of "r+" and
        # leaves the file as it was (#4444).
        path = tmp_path / "s.h5"
        h5td = PersistentTensorDict(filename=path, mode=mode, batch_size=[3])
        h5td["a"] = torch.arange(3.0)
        payload = pickle.dumps(h5td)
        h5td.close()
        if content == "truncated":
            with open(path, "r+b") as f:
                f.truncate(path.stat().st_size // 2)
        elif content == "not_h5":
            path.write_bytes(b"not an h5 file\n")
        else:
            with h5py.File(path, "w") as f:
                f["a"] = np.arange(5.0)

        def reopen():
            return h5td.copy() if op == "copy" else pickle.loads(payload)

        if mode == "w":
            before = path.read_bytes()
            error = ValueError if content == "other_batch_size" else OSError
            with pytest.raises(error):
                reopen()
            assert path.read_bytes() == before
        else:
            with pytest.raises(FileExistsError) as excinfo:
                reopen()
            assert type(excinfo.value) is FileExistsError
            assert excinfo.value.__context__ is None

    @pytest.mark.parametrize("op", ["copy", "to", "pickle"])
    def test_copy_of_read_only_file_refuses_writes(self, tmp_path, op):
        # #3606: a copy of a read-only tensordict stays read-only
        path = tmp_path / "s.h5"
        h5td = PersistentTensorDict(filename=path, mode="w", batch_size=[3])
        h5td["a"] = torch.arange(3.0)
        h5td.close()
        h5td = PersistentTensorDict(filename=path, mode="r", batch_size=[3])
        if op == "copy":
            out = h5td.copy()
        elif op == "to":
            out = h5td.to("cpu")
        else:
            out = pickle.loads(pickle.dumps(h5td))
        assert out.mode == "r"
        assert (out["a"] == torch.arange(3.0)).all()
        with pytest.raises(ValueError):
            out["d"] = torch.zeros(3)
        out.close()
        h5td.close()

    @pytest.mark.parametrize(
        "dtype", [torch.bfloat16, torch.complex32, torch.float8_e4m3fn], ids=str
    )
    def test_unsupported_dtype_error_names_entry(self, tmp_path, dtype):
        # #3265: the error named no key
        td = TensorDict(
            obs=TensorDict(w=torch.zeros(2, dtype=dtype), batch_size=[2]),
            batch_size=[2],
        )
        with pytest.raises(TypeError, match=r"\('obs', 'w'\).*h5.*memmap"):
            td.to_h5(tmp_path / "d.h5")
        h5td = PersistentTensorDict(filename=tmp_path / "s.h5", mode="w")
        with pytest.raises(TypeError, match=r"\('x', 'y'\).*h5"):
            h5td["x", "y"] = torch.zeros(2, dtype=dtype)
        h5td.close()

    @pytest.mark.parametrize("layout", [torch.jagged, torch.strided], ids=str)
    def test_nested_tensor_error_names_entry(self, tmp_path, layout):
        # #3265: the error named no key
        nt = torch.nested.nested_tensor([torch.zeros(2), torch.zeros(3)], layout=layout)
        td = TensorDict(obs=TensorDict(j=nt, batch_size=[2]), batch_size=[2])
        with pytest.raises(RuntimeError, match=r"\('obs', 'j'\).*h5.*nested"):
            td.to_h5(tmp_path / "d.h5")

    @pytest.mark.parametrize(
        "make, err, hint",
        [
            (
                lambda: torch.zeros(2, dtype=torch.complex64).conj(),
                RuntimeError,
                "resolve_conj",
            ),
            (lambda: torch.zeros(2).to_sparse(), TypeError, "to_dense"),
        ],
        ids=["conj", "sparse"],
    )
    def test_other_numpy_error_names_entry(self, tmp_path, make, err, hint):
        # #3265: a numpy dtype that fails for another reason keeps torch's advice only
        h5td = PersistentTensorDict(filename=tmp_path / "s.h5", mode="w")
        with pytest.raises(err, match=rf"\('x', 'y'\).*h5.*{hint}") as info:
            h5td["x", "y"] = make()
        assert "numpy dtypes only" not in str(info.value)
        h5td.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_auto_batch_size(tmpdir):
    tmpdir = Path(tmpdir)
    td = TensorDict(
        {
            "a": torch.arange(12).view((3, 4)),
            "b": TensorDict(
                {
                    "c": torch.arange(60).view(3, 4, 5),
                    "d": "a string!",
                },
                batch_size=[3, 4, 5],
            ),
            "e": "another string!",
        },
        batch_size=[3, 4],
    )
    td.to_h5(tmpdir / "file.h5")
    td_recon = TensorDict.from_h5(tmpdir / "file.h5")
    assert td_recon.batch_size == torch.Size([3, 4])
    assert td_recon["b"].batch_size == torch.Size([3, 4, 5])

    assert (td_recon["a"] == td["a"]).all()
    assert (td_recon["b", "c"] == td["b", "c"]).all()
    # This breaks because str are loaded as bytes
    # assert (td_recon == td).all(), (td == td_recon).to_dict()

    td_dict = td.to_dict()
    td_recon_dict = td_recon.to_dict()

    # Checks that all items match
    def check(x, y):
        if isinstance(x, torch.Tensor):
            assert (x == y).all()
            return
        assert str(x) == y

    tree_map(check, td_dict, td_recon_dict)


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("batch_dims", [None, 1, 2])
def test_from_any_batch_size(tmpdir, batch_dims):
    filename = Path(tmpdir) / "file.h5"
    with h5py.File(filename, "w") as f:
        f["a"] = np.zeros((3, 4, 5))
        f["b/c"] = np.zeros((3, 4, 5, 6))
        f["b/d"] = np.zeros((3, 4, 5))
    expected = torch.Size([3, 4, 5][:batch_dims])
    with h5py.File(filename, "r") as f:
        td = TensorDict.from_any(f, auto_batch_size=True, batch_dims=batch_dims)
        assert td.batch_size == expected
        assert td["b"].batch_size == expected
        td = TensorDict.from_any(f, batch_size=expected)
        assert td.batch_size == expected
        assert td["b"].batch_size == expected
        assert TensorDict.from_any(f, batch_size=3).batch_size == (3,)


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("batch_dims", [False, 0.0, True])
def test_from_any_batch_dims_not_int(tmpdir, batch_dims):
    # #2979: batch_dims alone turns auto_batch_size on and applies as given,
    # where auto_batch_size=True ignores a batch_dims that is not an int
    filename = Path(tmpdir) / "file.h5"
    with h5py.File(filename, "w") as f:
        f["a"] = np.zeros((3, 4))
    with h5py.File(filename, "r") as f:
        td = TensorDict.from_any(f, batch_dims=batch_dims)
        assert td.batch_size == torch.Size([3, 4][: int(batch_dims)])
        td = TensorDict.from_any(f, auto_batch_size=True, batch_dims=batch_dims)
        assert td.batch_size == (3, 4)


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_kwargs_passthrough_nested(tmpdir):
    # create_dataset kwargs must reach the leaves of nested tensordicts too
    # https://github.com/pytorch/tensordict/issues/1758
    tmpdir = Path(tmpdir)
    td = TensorDict(
        {
            "a": torch.zeros(64, 3),
            "b": {"c": torch.zeros(64, 5), "d": {"e": torch.zeros(64, 7)}},
        },
        batch_size=[64],
    )
    td.to_h5(tmpdir / "file.h5", compression="gzip", compression_opts=9)
    with h5py.File(tmpdir / "file.h5", "r") as f:
        for key in ("a", "b/c", "b/d/e"):
            assert f[key].compression == "gzip", key
            assert f[key].compression_opts == 9, key
    td_recon = TensorDict.from_h5(tmpdir / "file.h5")
    for key in (("a",), ("b", "c"), ("b", "d", "e")):
        assert (td_recon[key] == td[key]).all(), key


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize(
    "options",
    [
        {"chunks": (10,)},
        {"chunks": True},
        {"compression": "gzip"},
        {"compression": "gzip", "compression_opts": 9},
        {"shuffle": True},
        {"fletcher32": True},
        {"scaleoffset": 3},
        {"maxshape": (None,)},
    ],
    ids=str,
)
def test_dataset_kwargs_without_dims(tmp_path, options):
    # #4119: h5py refuses these options for a string, a number, or a tensor
    # without dims, and to_h5 raised
    td = TensorDict(
        {
            "string": "x",
            "number": 5,
            "nested": {"tensor": torch.tensor(5.0)},
            "x": torch.arange(1000.0),
        }
    )
    file = td.to_h5(tmp_path / "file.h5", track_times=True, **options)
    file["set"] = "y"
    file.close()
    with (
        h5py.File(tmp_path / "file.h5", "r") as f,
        h5py.File(tmp_path / "ref.h5", "w") as ref,
    ):
        for key in ("string", "number", "nested/tensor", "set"):
            assert f[key].shape == (), key
            assert f[key].chunks is None, key
            # the other options stay
            assert f[key].id.get_create_plist().get_obj_track_times(), key
        # the larger tensor keeps every option
        x = ref.create_dataset("x", data=td["x"].numpy(), **options)
        for name in ("chunks", "compression", "compression_opts", "shuffle"):
            assert getattr(f["x"], name) == getattr(x, name), name
        for name in ("fletcher32", "scaleoffset", "maxshape"):
            assert getattr(f["x"], name) == getattr(x, name), name
        assert f["x"].chunks is not None
    loaded = PersistentTensorDict.from_h5(tmp_path / "file.h5", mode="r")
    assert loaded["nested", "tensor"] == 5
    assert (loaded["x"] == td["x"]).all()
    assert loaded.file["string"].asstr()[()] == "x"
    assert loaded.file["set"].asstr()[()] == "y"
    assert loaded.file["number"][()] == 5
    loaded.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("method", ["set_", "set"])
def test_dataset_kwargs_value_over_list(tmp_path, method):
    # #4119: set_ deleted the list, and then raised
    td = TensorDict(people=NonTensorStack("ann", "bob"), batch_size=[2])
    file = td.to_h5(tmp_path / "file.h5", compression="gzip")
    assert file.file["people"].compression == "gzip"
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Replacing an array", UserWarning)
        getattr(file, method)("people", "cy")
    assert file.file["people"].asstr()[()] == "cy"
    # and back to a list, which is compressed again
    file.set_("people", NonTensorStack("ann", "bob"))
    assert file["people"].tolist() == ["ann", "bob"]
    assert file.file["people"].compression == "gzip"
    file.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_dataset_kwargs_file_into_file(tmp_path):
    # #4119: a file whose entries have no dims, copied with options
    td = TensorDict(a="x", b=torch.tensor(5.0), x=torch.arange(1000.0))
    td.to_h5(tmp_path / "source.h5").close()
    source = PersistentTensorDict(
        filename=tmp_path / "source.h5", batch_size=[], mode="r", compression="gzip"
    )
    clone = source.clone(newfile=tmp_path / "clone.h5")
    saved = source.to_h5(tmp_path / "saved.h5", compression="gzip")
    for file in (clone, saved):
        assert file.file["a"].asstr()[()] == "x"
        assert file.file["b"][()] == 5
        assert file.file["b"].compression is None
        assert (file["x"] == td["x"]).all()
        assert file.file["x"].compression == "gzip"
        file.close()
    source.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_dataset_kwargs_without_dims_unchanged(tmp_path):
    # #4119: a shape gives a single value dims, and options that contradict each
    # other raise their own error
    file = PersistentTensorDict(
        filename=tmp_path / "shape.h5",
        batch_size=[],
        mode="w",
        shape=(1,),
        compression="gzip",
    )
    file["a"] = torch.tensor(5.0)
    assert file.file["a"].shape == (1,)
    assert file.file["a"].compression == "gzip"
    file.close()
    with pytest.raises(ValueError, match="Chunked format required"):
        TensorDict(a="x").to_h5(
            tmp_path / "chunks.h5", chunks=False, compression="gzip"
        )


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("method", ["set", "update"])
@pytest.mark.parametrize(
    "value,options",
    [
        (torch.tensor(1 + 2j), {"fillvalue": 1}),
        (torch.tensor(1 + 2j), {"dtype": "f8"}),
        (b"xx", {"dtype": "f4"}),
    ],
    ids=["fillvalue", "dtype", "bytes"],
)
def test_dataset_kwargs_unfit_value(tmp_path, value, options, method):
    # #4119: a value without dims that does not fit the other options raises, and
    # changes neither an existing entry nor the keys
    TensorDict(a=torch.tensor(7.0)).to_h5(tmp_path / "file.h5").close()
    file = PersistentTensorDict(
        filename=tmp_path / "file.h5",
        batch_size=[],
        mode="r+",
        compression="gzip",
        **options,
    )
    for key in ("a", "new"):
        with pytest.raises((TypeError, ValueError, OSError)):
            if method == "update":
                file.update({key: value})
            else:
                file.set(key, value)
    assert list(file.keys()) == ["a"]
    assert file.file["a"][()] == 7
    file.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("key", ["l/people", ("l", "people")], ids=["str", "tuple"])
@pytest.mark.parametrize("method", ["set_", "set"])
def test_dataset_kwargs_external_link(tmp_path, method, key):
    # #4119: a value without dims behind an external link. HDF5 cannot link a
    # dataset across files, so the new one must be made in the linked file
    td = TensorDict(people=NonTensorStack("ann", "bob"), batch_size=[2])
    td.to_h5(tmp_path / "linked.h5").close()
    with h5py.File(tmp_path / "file.h5", "w") as f:
        f["l"] = h5py.ExternalLink("linked.h5", "/")
    file = PersistentTensorDict(
        filename=tmp_path / "file.h5", batch_size=[], mode="r+", compression="gzip"
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Replacing an array", UserWarning)
        getattr(file, method)(key, "cy")
    file.close()
    with h5py.File(tmp_path / "file.h5") as f:
        assert isinstance(f.get("l", getlink=True), h5py.ExternalLink)
    with h5py.File(tmp_path / "linked.h5") as f:
        assert list(f) == ["people"]
        assert f["people"].asstr()[()] == "cy"


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_dataset_kwargs_bytes_nul(tmp_path):
    # #4119: bytes that end in NUL characters, with an option that h5py refuses
    file = TensorDict(a=b"x\0", b=b"y").to_h5(tmp_path / "file.h5", compression="gzip")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Replacing an array", UserWarning)
        file.set("b", b"z\0\0")
    clone = file.clone(newfile=tmp_path / "clone.h5")
    for f in (file, clone):
        assert f["a"] == b"x\0"
        assert f["b"] == b"z\0\0"
        f.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_inplace_methods_write(tmp_path):
    # #2217: the in-place methods, update_ and copy_ write to the file
    td = TensorDict(
        {"a": torch.full((3,), -1.0), "nested": {"b": torch.full((3, 2), -1.0)}},
        batch_size=[3],
    )
    filename = tmp_path / "file.h5"
    h5td = PersistentTensorDict.from_dict(td, filename=filename)
    other = td.apply(lambda x: torch.rand_like(x) + 1)
    for data in (h5td, td):
        assert data.abs_() is data
        assert data.add_(1.0) is data
        data += 1
        assert data.pow_(other) is data
        assert data.update_(other.select("a") * 3) is data
        assert data.update_(other, keys_to_update=[("nested", "b")]) is data
    h5td.close()
    with h5py.File(filename, "r") as file:
        torch.testing.assert_close(torch.as_tensor(file["a"][()]), td["a"])
        torch.testing.assert_close(
            torch.as_tensor(file["nested/b"][()]), td["nested", "b"]
        )


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_inplace_methods_write_lazy_stack(tmp_path):
    # #2570: the in-place methods of a lazy stack write to its h5 members, also
    # beside a dense member and in a stack of stacks
    def make():
        return TensorDict(
            {"a": torch.ones(3), "nested": {"b": torch.ones(3, 2)}}, batch_size=[3]
        )

    files = [
        PersistentTensorDict.from_dict(make(), filename=tmp_path / f"{i}.h5")
        for i in range(4)
    ]
    dense = make()
    expected = lazy_stack([make() for _ in range(3)])
    for data in (lazy_stack([files[0], dense, files[1]]), expected):
        assert data.add_(1.0) is data
        assert data.lerp_(expected.to_tensordict() * 0 + 10, 0.5) is data
        assert data.mul_(torch.arange(3.0).unsqueeze(-1).expand(3, 3)) is data
    for td, member in zip((files[0], dense, files[1]), expected.tensordicts):
        torch.testing.assert_close(td.to_tensordict(), member)
    stack = lazy_stack([lazy_stack(files[:2]), lazy_stack(files[2:])], dim=1)
    assert stack.zero_() is stack
    for td in files:
        assert (td["a"] == 0).all()
        assert (td["nested", "b"] == 0).all()
    # masked_fill_ writes as before
    assert stack.masked_fill_(torch.ones(2, 2, 3, dtype=torch.bool), 5.0) is stack
    for td in files:
        assert (td["a"] == 5).all()
        assert (td["nested", "b"] == 5).all()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_inplace_methods_write_nested_lazy_stack(tmp_path):
    # #2592: the in-place methods of a tensordict write to the h5 members of a
    # lazy stack that it holds, also beside a dense member and two levels deep
    def make():
        return TensorDict(
            {"a": torch.ones(3), "nested": {"b": torch.ones(3, 2)}}, batch_size=[3]
        )

    def outer(first, second):
        return TensorDict(
            {"x": torch.ones(2, 3), "s": first, "n": {"s": second}}, batch_size=[2]
        )

    files = [
        PersistentTensorDict.from_dict(make(), filename=tmp_path / f"{i}.h5")
        for i in range(3)
    ]
    dense = make()
    data = outer(lazy_stack(files[:2]), lazy_stack([files[2], dense]))
    expected = outer(lazy_stack([make(), make()]), lazy_stack([make(), make()]))
    end = expected * 0 + 10
    for td in (data, expected):
        assert td.add_(1.0) is td
        assert td.lerp_(end, 0.5) is td
        assert td.mul_(torch.tensor(2.0)) is td
        assert td.addcmul_(end, end, value=0.01) is td
    members = expected["s"].tensordicts + expected["n", "s"].tensordicts
    for td, member in zip(files + [dense], members):
        torch.testing.assert_close(td.to_tensordict(), member)
    torch.testing.assert_close(data["x"], expected["x"])
    # zero_, fill_, masked_fill_, apply_ and detach_ write as before
    assert data.zero_() is data
    assert data.fill_(("s", "a"), 2.0) is data
    assert data.masked_fill_(torch.tensor([True, False]), 3.0) is data
    assert data.apply_(lambda x: x.add_(1)) is data
    assert data.detach_() is data
    for td, a, b in zip(files + [dense], (4, 3, 4, 1), (4, 1, 4, 1)):
        assert (td["a"] == a).all()
        assert (td["nested", "b"] == b).all()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_inplace_methods_write_nested_file(tmp_path):
    # #2775: copy_, update_ and the in-place math write to the h5 files that a
    # tensordict holds, also in the members of a lazy stack, and to the lazy
    # stacks of files that those members hold
    files = []

    def h5():
        files.append(
            PersistentTensorDict.from_dict(
                TensorDict(x=torch.ones(3), batch_size=[3]),
                filename=tmp_path / f"{len(files)}.h5",
            )
        )
        return files[-1]

    def member(n):
        return TensorDict(a=torch.ones(3), n=n, batch_size=[3])

    layouts = (
        lambda: member(h5()),
        lambda: member(TensorDict(m=h5(), batch_size=[3])),
        lambda: lazy_stack([member(h5()), member(h5())]),
        lambda: lazy_stack([member(lazy_stack([h5(), h5()], 1)) for _ in range(2)]),
    )
    calls = (
        lambda td: td.add_(1.0),
        lambda td: td.mul_(torch.tensor(3.0)),
        lambda td: td.copy_(td.to_tensordict() * 0 + 2),
        lambda td: td.update_(td.to_tensordict() * 0 + 5),
        lambda td: td.update_(td.to_tensordict().apply(lambda x: x * 0 + 4).to_dict()),
    )
    for make in layouts:
        for call in calls:
            start = len(files)
            data = make()
            expected = data.to_tensordict()
            assert call(data) is data
            call(expected)
            torch.testing.assert_close(data.to_tensordict(), expected)
            for file in files[start:]:
                assert (file["x"] != 1).all()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize(
    "layout",
    [
        lambda td: td,
        lambda td: TensorDict(m=td, batch_size=[3]),
        lambda td: TensorDict(m=lazy_stack([td], 1), batch_size=[3]),
    ],
    ids=["dense", "nested", "nested-lazy"],
)
@pytest.mark.parametrize(
    "read, write",
    [
        # fills the cache of _items_list
        (lambda td: td + 1, lambda td, other: td.update_(other)),
        (lambda td: td + 1, lambda td, other: td.mul_(other)),
        # fills the cache of _values_list
        (lambda td: td.bytes(), lambda td, other: td.add_(1)),
        (lambda td: td.param_count(), lambda td, other: td.exp_()),
    ],
    ids=["update_", "mul_", "add_", "exp_"],
)
def test_inplace_methods_write_locked_nested_file(tmp_path, layout, read, write):
    # #4118: a locked tensordict caches the leaves that a read lists, which are
    # copies for an h5 file. An in-place method still writes to the file, and
    # the next read has the new values.
    n = TensorDict(w=torch.ones(3), batch_size=[3])
    file = PersistentTensorDict.from_dict(n, filename=tmp_path / "file.h5")
    data, expected = (
        layout(TensorDict(x=torch.ones(3), n=value, batch_size=[3]))
        for value in (file, n)
    )
    other = expected.to_tensordict() + 1
    data.lock_()
    for _ in range(2):
        read(data)
        assert write(data, other) is data
        write(expected, other)
        torch.testing.assert_close(file.to_tensordict(), n)
        for td in (data * 1, other.clone().update_(data)):
            torch.testing.assert_close(
                td.to_tensordict(), (expected * 1).to_tensordict()
            )


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("locked", [False, True])
def test_inplace_methods_grad_operand_nested_file(tmp_path, locked):
    # #4118: a file can't hold a gradient. The in-place methods with a
    # tensordict that requires grad raise for a locked tensordict too, also
    # after a read, instead of leaving the file as it is without an error.
    n = TensorDict(w=torch.ones(3), batch_size=[3])
    file = PersistentTensorDict.from_dict(n, filename=tmp_path / "file.h5")
    data = TensorDict(n=file, batch_size=[3])
    other = TensorDict(n=n + 1, batch_size=[3]).requires_grad_()
    if locked:
        data.lock_()
    data + 1
    for call in (data.update_, data.mul_):
        with pytest.raises(RuntimeError, match="Cannot set a tensor that has requires"):
            call(other)
        torch.testing.assert_close((data * 1)["n"].to_tensordict(), n)
    with torch.no_grad():
        data.mul_(other)
    assert (file["w"] == 2).all()
    assert ((data * 1)["n", "w"] == 2).all()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("closed", [False, True])
@pytest.mark.parametrize("deep", [False, True])
def test_update_without_values_for_nested_file(tmp_path, closed, deep):
    # #4118: update_ and copy_ of a locked tensordict don't access the h5 file
    # that it holds if the input has nothing for it. A read-only file would
    # warn, and a closed one would raise.
    empty = {"e": torch.zeros(3, 0)}
    n = TensorDict(x=torch.zeros(3), **empty, batch_size=[3])
    PersistentTensorDict.from_dict(n, filename=tmp_path / "file.h5").close()
    file = PersistentTensorDict.from_h5(tmp_path / "file.h5")
    entry = TensorDict(f=file, z=torch.zeros(3), batch_size=[3]) if deep else file
    stack = lazy_stack([n.clone(), n.clone()], 1)
    data = TensorDict(x=torch.zeros(3), n=entry, s=stack, batch_size=[3]).lock_()
    data + 1
    if closed:
        file.close()
    ones = TensorDict(x=torch.ones(3), batch_size=[3])
    for i, call in enumerate(
        (
            lambda v: data.update_({"x": v["x"]}),
            lambda v: data.update_(v),
            lambda v: data.copy_(v),
            # an entry of a lazy stack in memory, and one that data lacks
            lambda v: data.update_(v.clone().set("s", lazy_stack([v, v], 1))),
            lambda v: data.update_(v.clone().set("n", {"y": v["x"]})),
            # no elements for the file
            lambda v: data.update_(v.clone().set("n", {"f": empty} if deep else empty)),
            # a lazy stack along another dim than that of data
            lambda v: data.update_(
                lazy_stack(
                    [TensorDict(x=v["x"][i], s=v[:2], batch_size=[]) for i in range(3)]
                )
            ),
        ),
        1,
    ):
        assert call(ones * i) is data
        assert (data["x"] == i).all()
    assert (data["s", "x"] == 7).all()
    if deep:
        data.update_({"n": {"z": torch.ones(3)}})
        assert (data["n", "z"] == 1).all()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_update_select_missing_parent_h5_source(tmp_path):
    # #3360: update() from a h5 file into an entry that the destination lacks
    # writes only the listed keys, as from the same data in memory. The
    # written entry is a TensorDict with only those keys.
    data = TensorDict(
        nested={"b": torch.ones(2, 3), "c": torch.ones(2), "s": {"t": torch.ones(2)}},
        batch_size=[2],
    )
    file = data.to_h5(tmp_path / "file.h5")
    for keys_to_update in (
        [("nested", "b")],
        [("nested", "s", "t")],
        [("nested", "b"), ("nested", "s")],
        [("nested", "b"), ("nested", "zz")],
    ):
        for source in (file, TensorDict(nested=file["nested"], batch_size=[2])):
            dest = TensorDict(a=torch.zeros(2), batch_size=[2])
            expected = dest.clone().update(data, keys_to_update=keys_to_update)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                dest.update(source, keys_to_update=keys_to_update)
            assert type(dest["nested"]) is TensorDict
            assert dest["nested"].batch_size == (2,)
            assert set(dest.keys(True, True)) == set(expected.keys(True, True))
            assert (dest == expected).all()


def _update_from_file_as_select(file, data, keys_to_update):
    # the update from file and from a TensorDict holding its group, and the
    # result that select gives for the same data in memory
    expected = TensorDict(a=torch.zeros(2), batch_size=[2])
    expected.update(data.select(*keys_to_update, strict=False))
    for source in (file, TensorDict(n=file["n"], batch_size=[2])):
        dest = TensorDict(a=torch.zeros(2), batch_size=[2])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            dest.update(source, keys_to_update=keys_to_update)
        assert {
            key: getattr(value, "batch_size", value.shape)
            for key, value in dest.items(True)
        } == {
            key: getattr(value, "batch_size", value.shape)
            for key, value in expected.items(True)
        }
        assert (dest == expected).all()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_update_select_group_and_key_under_it_h5_source(tmp_path):
    # #3360: a sub-group listed with a key under it gives only that key, as select
    data = TensorDict(
        a=torch.ones(2),
        n={"x": torch.ones(2), "g": {"z": torch.ones(2), "w": torch.ones(2)}},
        batch_size=[2],
    )
    file = data.to_h5(tmp_path / "file.h5")
    for keys_to_update in (
        [("n", "g"), ("n", "g", "w")],
        [("n", "g"), ("n", "g", "zz")],
        [("n", "x"), ("n", "g"), ("n", "g", "z")],
    ):
        _update_from_file_as_select(file, data, keys_to_update)


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_update_select_group_batch_size_h5_source(tmp_path):
    # #3360: the narrowed entries keep the batch size of their group
    g = TensorDict(z=torch.ones(2, 3, 4), w=torch.ones(2, 3, 4), batch_size=[2, 3, 4])
    data = TensorDict(
        n=TensorDict(x=torch.ones(2, 3), g=g, batch_size=[2, 3]), batch_size=[2]
    )
    file = data.to_h5(tmp_path / "file.h5")
    for keys_to_update in ([("n", "g", "z")], [("n", "x"), ("n", "g", "w")]):
        _update_from_file_as_select(file, data, keys_to_update)


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_update_select_empty_group_h5_source(tmp_path):
    # #3360: a group with none of the keys listed under it stays, empty, as select
    data = TensorDict(
        n={"x": torch.ones(2), "g": {"z": torch.ones(2)}, "e": {}}, batch_size=[2]
    )
    file = data.to_h5(tmp_path / "file.h5")
    for keys_to_update in (
        [("n", "x"), ("n", "g", "zz")],
        [("n", "g", "zz")],
        [("n", "x"), ("n", "e")],
        [("n", "e", "zz")],
    ):
        _update_from_file_as_select(file, data, keys_to_update)


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("batch_size", [[4], [3, 5]])
def test_update_batch_size_h5_unchanged(tmp_path, batch_size):
    # #4236: a new batch size raises before the file changes, which kept
    # batch size [] after the error
    file = TensorDict(
        a=torch.zeros(3, 2),
        n=TensorDict(b=torch.zeros(3), batch_size=[3]),
        batch_size=[3],
        names=["t"],
    ).to_h5(tmp_path / "file.h5")
    new = TensorDict(
        a=torch.ones(*batch_size, 2),
        n=TensorDict(b=torch.ones(*batch_size), batch_size=batch_size),
        batch_size=batch_size,
    )
    with pytest.raises(NotImplementedError, match="Cannot call exclude"):
        file.update(new, update_batch_size=True)
    assert file.batch_size == (3,)
    assert file.names == ["t"]
    assert file["n"].batch_size == (3,)
    assert (file[1]["a"] == 0).all()
    assert (file["n", "b"] == 0).all()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("row_files", [False, True])
def test_update_nested_file_from_some_rows(tmp_path, row_files):
    # #4198: the file did not get "a", which only one row has
    data = TensorDict(a=torch.zeros(2), b=torch.zeros(2, 2), batch_size=[2])
    td = TensorDict(
        n=PersistentTensorDict.from_dict(data, filename=tmp_path / "n.h5"),
        x=torch.zeros(2),
        batch_size=[2],
    )
    rows = [
        TensorDict(a=torch.tensor(1.0), b=torch.ones(2)),
        TensorDict(b=torch.full((2,), 2.0)),
    ]
    if row_files:
        rows = [
            PersistentTensorDict.from_dict(row, filename=tmp_path / f"{i}.h5")
            for i, row in enumerate(rows)
        ]
    source = TensorDict(n=lazy_stack(rows), x=torch.ones(2), batch_size=[2])
    assert td.update_(source) is td
    assert td["n", "a"].tolist() == [1, 0]
    assert td["n", "b"].tolist() == [[1, 1], [2, 2]]
    assert td["x"].tolist() == [1, 1]


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("method", ["update_", "copy_"])
def test_update_one_row_stack_into_file_strings(tmp_path, method):
    # #3506: update_ broadcasts a one-row NonTensorStack only in memory. A
    # file reads copies of its strings, and a write into them would be lost:
    # the file either raises and keeps its rows, or gets the new rows.
    data = TensorDict(x=torch.zeros(3), s=NonTensorStack("a", "b", "c"), batch_size=[3])
    file = PersistentTensorDict.from_dict(data, filename=tmp_path / "f.h5")
    source = TensorDict(x=torch.ones(1), s=NonTensorStack("p"), batch_size=[1])
    try:
        getattr(file, method)(source)
    except ValueError:
        assert file.get("s").tolist() == ["a", "b", "c"]
    else:
        assert file.get("s").tolist() == ["p", "p", "p"]


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("method", ["update_", "copy_"])
@pytest.mark.parametrize("dim", [0, 1])
@pytest.mark.parametrize("values", ["all", "one member", "none"])
def test_update_nested_file_from_lazy_stack(tmp_path, method, dim, values):
    # #4118: a lazy stack lists its leaves under the index of each member, so
    # none matches the cached leaves of a locked tensordict
    file = TensorDict(w=torch.zeros(3, 2), batch_size=[3, 2]).to_h5(tmp_path / "f.h5")
    data = TensorDict(x=torch.zeros(3, 2), n=file, batch_size=[3, 2]).lock_()
    data + 1
    rows = TensorDict(x=torch.ones(3, 2), batch_size=[3, 2]).unbind(dim)
    held = {"all": len(rows), "one member": 1, "none": 0}[values]
    for row in rows[:held]:
        row["n"] = TensorDict(w=row["x"], batch_size=row.batch_size)
    expected = torch.zeros(3, 2)
    expected.narrow(dim, 0, held).fill_(1)
    assert getattr(data, method)(lazy_stack(rows, dim)) is data
    assert (data["x"] == 1).all()
    assert (file["w"] == expected).all()
    assert ((data + 0)["n", "w"] == expected).all()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.filterwarnings("error")
def test_inplace_methods_nested_file_without_tensors(tmp_path):
    # #4118: nothing in a file without tensors, or with tensors that have no
    # elements, can change, so the in-place methods of a locked tensordict that
    # has cached its leaves don't access the file: a closed one would raise
    n = TensorDict(s="text", g={"e": torch.zeros(3, 0)}, batch_size=[3])
    file = PersistentTensorDict.from_dict(n, filename=tmp_path / "file.h5")
    data = TensorDict(x=torch.zeros(3), n=file, batch_size=[3]).lock_()
    other = TensorDict(x=torch.ones(3), n=n, batch_size=[3])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "The h5 backend", FutureWarning)
        data + 1  # caches the list that add_(other) uses
        data.bytes()  # and add_(1)
    file.close()
    assert data.add_(other) is data
    assert data.add_(1) is data
    assert (data["x"] == 2).all()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_compiled_update_without_values_for_nested_file(tmp_path):
    # #4118: also in compiled code, which can't trace the access to the file
    n = TensorDict(x=torch.zeros(3), batch_size=[3])
    file = PersistentTensorDict.from_dict(n, filename=tmp_path / "file.h5")
    data = TensorDict(x=torch.zeros(3), n=file, batch_size=[3]).lock_()
    data + 1
    update = torch.compile(lambda td, x: td.update_({"x": x}), backend="eager")
    for i in range(1, 3):
        update(data, torch.full((3,), float(i)))
        assert (data["x"] == i).all()
    assert (file["x"] == 0).all()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("idx", [1, slice(1, 3), (slice(1, 3), 0)])
def test_sub_td_inplace_methods_tensor_write_nested_file(tmp_path, idx):
    # #3049: through a sub-tensordict, the in-place math with a tensor operand
    # writes to the h5 file that the tensordict holds, as with a number
    expected = TensorDict(
        h=TensorDict(
            x=torch.arange(12.0).view(4, 3),
            g=TensorDict(z=torch.arange(24.0).view(4, 3, 2), batch_size=[4, 3]),
            batch_size=[4, 3],
        ),
        y=torch.arange(12.0).view(4, 3),
        batch_size=[4, 3],
    )
    td = expected.clone()
    path = tmp_path / "file.h5"
    td["h"] = PersistentTensorDict.from_dict(td["h"], filename=path)
    for data in (td, expected):
        sub_td = data._get_sub_tensordict(idx)
        w = torch.arange(1.0, 1.0 + sub_td.batch_size.numel()).view(sub_td.batch_size)
        sub_td.add_(w)
        sub_td.mul_(w[..., :1])
        sub_td.clamp_min_(w * 3)
        sub_td.lerp_(sub_td.to_tensordict() * 0, w / 10)
        sub_td.addcmul_(w, w)
    torch.testing.assert_close(td.to_tensordict(), expected)
    td["h"].close()
    h5td = PersistentTensorDict.from_h5(path)
    torch.testing.assert_close(h5td.to_tensordict(), expected["h"])
    h5td.close()


class _FileX(TensorClass):
    x: torch.Tensor


class _TypedNested(TypedTensorDict):
    a: torch.Tensor
    n: TensorDict


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize(
    "layout",
    [
        lambda td: td,
        lambda td: td.lock_(),
        lambda td: TensorDict(m=td, batch_size=[3]),
        lambda td: TensorDictParams(td, no_convert=True),
        lambda td: TensorDict(m=_TypedNested._wrap_td(td), batch_size=[3]),
        lambda td: _NestedData._from_tensordict(td),
        lambda td: TensorDict(m=_NestedData._from_tensordict(td), batch_size=[3]),
        lambda td: lazy_stack([td, td.to_tensordict()], 1),
        lambda td: TensorDict(m=lazy_stack([td], 1), batch_size=[3]),
        lambda td: TensorDict(
            m=lazy_stack([td.to_tensordict()], 1), n=td, batch_size=[3]
        ),
    ],
    ids=[
        "dense",
        "locked",
        "nested",
        "params",
        "typed",
        "tensorclass",
        "nested-tensorclass",
        "lazy",
        "nested-lazy",
        "next-to-lazy",
    ],
)
def test_inplace_methods_tensor_write_nested_file(tmp_path, layout):
    # #4106: the in-place math with a tensor operand writes to the h5 file that
    # a tensordict holds and returns the tensordict, as in memory
    n = TensorDict(
        x=torch.arange(1.0, 4.0),
        g=TensorDict(z=torch.arange(6.0).view(3, 2), batch_size=[3]),
        batch_size=[3],
    )
    path = tmp_path / "file.h5"
    file = PersistentTensorDict.from_dict(n, filename=path)
    data, expected = (
        layout(TensorDict(a=torch.arange(3.0), n=value, batch_size=[3]))
        for value in (file, n)
    )
    w = torch.arange(1.0, 1.0 + data.numel()).view(data.shape)
    for call in (
        lambda td: td.add_(w),
        lambda td: td.sub_(w, alpha=3),
        lambda td: td.mul_(w),
        lambda td: td.div_(w * 2),
        lambda td: td.pow_(torch.full_like(w, 2)),
        lambda td: td.clamp_min_(w),
        lambda td: td.lerp_(w, 0.5),
        lambda td: td.lerp_(w, w / 10),
        lambda td: td.addcmul_(w, w, value=2),
        lambda td: td.addcdiv_(w, w + 1),
        lambda td: operator.iadd(td, w),
    ):
        assert call(data) is data
        call(expected)
        torch.testing.assert_close(file.to_tensordict(), n)
        torch.testing.assert_close(data.to_tensordict(), expected.to_tensordict())
    # the out-of-place math leaves the file as it is
    data.add(w)
    file.close()
    h5td = PersistentTensorDict.from_h5(path)
    torch.testing.assert_close(h5td.to_tensordict(), n)
    h5td.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_inplace_methods_tensor_nested_file_once(tmp_path):
    # #4106: a file that a tensordict holds twice changes once, as with a
    # number, and a call that raises leaves the file as it is
    td = TensorDict(x=torch.zeros(3), batch_size=[3])
    file = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
    one = torch.ones(3)
    data = TensorDict(f=file, g=file, batch_size=[3])
    assert data.add_(one) is data
    assert (file["x"] == 1).all()
    data = TensorDict(f=file, i=torch.zeros(3, dtype=torch.int), batch_size=[3])
    with pytest.raises(RuntimeError, match="result type Float can't be cast"):
        data.add_(one)
    with pytest.raises(RuntimeError):
        data.add_(torch.ones(2))
    assert (file["x"] == 1).all()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.filterwarnings("error")
def test_inplace_methods_tensor_nested_read_only_file(tmp_path):
    # #4106: a read-only file can't take the result: the call returns a new
    # tensordict with it. The writable file next to it is written.
    td = TensorDict(x=torch.zeros(3), batch_size=[3])
    PersistentTensorDict.from_dict(td, filename=tmp_path / "0.h5").close()
    read_only = PersistentTensorDict.from_h5(tmp_path / "0.h5")
    writable = PersistentTensorDict.from_dict(td, filename=tmp_path / "1.h5")
    data = TensorDict(f=read_only, g=writable, y=torch.zeros(3), batch_size=[3])
    result = data.add_(torch.ones(3))
    assert result is not data
    for value in result.values(True, True):
        assert (value == 1).all()
    assert (data["y"] == 1).all()
    assert (writable["x"] == 1).all()
    assert (read_only["x"] == 0).all()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("keys", [False, True])
@pytest.mark.parametrize("layout", ["files", "dim1", "nested", "held", "held_dense"])
def test_update_stack_read_only_member_writes_nothing(tmp_path, layout, keys):
    # #2979: update_ and copy_ on a lazy stack with a member that is or holds
    # a file opened read-only raise before any member is written
    td = TensorDict(a=torch.zeros(2), batch_size=[2])
    PersistentTensorDict.from_dict(td, filename=tmp_path / "r.h5").close()
    read_only = PersistentTensorDict.from_h5(tmp_path / "r.h5")
    writable = PersistentTensorDict.from_dict(td, filename=tmp_path / "w.h5")
    y = torch.zeros(())
    if layout == "files":
        stack = lazy_stack([writable, read_only])
    elif layout == "dim1":
        stack = lazy_stack([writable, read_only], 1)
    elif layout == "nested":
        stack = lazy_stack([lazy_stack([writable, read_only])])
    elif layout == "held":
        stack = lazy_stack([TensorDict(f=writable), TensorDict(f=read_only)])
    else:
        stack = lazy_stack(
            [TensorDict(f=writable, y=y), TensorDict(f=read_only, y=torch.zeros(()))]
        )
    source = stack.to_tensordict().apply(lambda x: x + 1)
    calls = [
        lambda: stack.update_(source, keys_to_update=list(source.keys(True, True)))
    ]
    if not keys:
        calls = [lambda: stack.update_(source), lambda: stack.copy_(source)]
    for call in calls:
        with pytest.raises(RuntimeError, match=r"update_\(\).*opened read-only"):
            call()
        assert (writable["a"] == 0).all()
        assert (read_only["a"] == 0).all()
        assert (y == 0).all()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("where", ["file", "nested", "lazy_stack"])
def test_inplace_methods_larger_batch_warn(tmp_path, where):
    # #4178: an operand that adds a batch dim leaves the file as it is, and the
    # result is a copy: one warning, as this raises from 0.18
    td = TensorDict(x=torch.zeros(3), batch_size=[3])
    file = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
    data = file
    if where == "nested":
        data = TensorDict(f=file, batch_size=[3])
    elif where == "lazy_stack":
        data = lazy_stack([file])
    with pytest.warns(FutureWarning, match="TensorDict 0.18") as record:
        result = data.add_(torch.ones(1, *data.shape))
    assert len(record) == 1
    assert record[0].filename == __file__
    assert result.shape == (1, *data.shape)
    assert all((value == 1).all() for value in result.values(True, True))
    assert (file["x"] == 0).all()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("writable_first", [False, True])
def test_inplace_methods_larger_batch_read_only_raises(tmp_path, writable_first):
    # #2979: a lazy stack of read-only files raises before the method runs,
    # also for an operand with a larger batch size, and writes nothing
    td = TensorDict(x=torch.zeros(3), batch_size=[3])
    files = []
    for i in range(2):
        path = tmp_path / f"file{i}.h5"
        PersistentTensorDict.from_dict(td, filename=path).close()
        mode = "r+" if writable_first and i == 0 else "r"
        files.append(PersistentTensorDict.from_h5(path, mode=mode))
    stack = lazy_stack(files)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        with pytest.raises(RuntimeError, match=r"add_\(\).*opened read-only"):
            stack.add_(torch.ones(4, 2, 3))
    assert all((file["x"] == 0).all() for file in files)


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_inplace_methods_larger_batch_keep_no_copy(tmp_path):
    # #4178: a locked tensordict caches its leaves for td + 0: the check for the
    # warning must not leave the old values of the file there
    td = TensorDict(x=torch.zeros(3), batch_size=[3])
    file = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
    data = TensorDict(f=file, batch_size=[3]).lock_()
    with pytest.warns(FutureWarning, match="TensorDict 0.18"):
        data.add_(torch.ones(1, 3))
    data.set_(("f", "x"), torch.full((3,), 9.0))
    assert ((data + 0)["f", "x"] == 9).all()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_inplace_methods_tensor_write_nested_rows(tmp_path):
    # #4106: the in-place math with a tensor operand writes to the rows of an
    # h5 file that a tensordict holds, and of a tensordict in memory
    dense = TensorDict(x=torch.zeros(4), batch_size=[4])
    file = PersistentTensorDict.from_dict(dense, filename=tmp_path / "file.h5")
    w = torch.arange(1.0, 4.0)
    idx = torch.tensor([0, 1, 3])
    for source, rows in (
        (file, file[idx]),
        (dense, dense._get_sub_tensordict(idx)),
    ):
        data = TensorDict(y=torch.zeros(3), rows=rows, batch_size=[3])
        assert data.add_(w) is data
        assert source["x"].tolist() == [1, 2, 0, 3]
    # h5py can read some rows that it can't write: as with a number, the call
    # raises once the tensors in memory have changed
    for idx, match in (
        (torch.tensor([3, 1, 0]), "must be in increasing order"),
        (torch.tensor([[0], [1], [3]]), "Only 1D arrays allowed"),
    ):
        rows = file[idx]
        data = TensorDict(y=torch.zeros(3), rows=rows, batch_size=[3])
        for other in (1, torch.ones(3)):
            with pytest.raises(TypeError, match=match):
                data.add_(other)
        assert (data["y"] == 2).all()
        assert file["x"].tolist() == [1, 2, 0, 3]


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.filterwarnings("error")
def test_inplace_methods_tensor_write_nested_wrapped_file(tmp_path):
    # #4106: also to a file, or its rows, that a tensorclass or a
    # TypedTensorDict wraps, without a warning
    dense = TensorDict(x=torch.zeros(4), batch_size=[4])
    file = PersistentTensorDict.from_dict(dense, filename=tmp_path / "file.h5")
    ones = torch.ones(4)
    for i, entry in enumerate(
        (
            _FileX._from_tensordict(file),
            _FileX._from_tensordict(file[:]),
            _TypedX._wrap_td(file),
            _TypedX._wrap_td(_FileX._from_tensordict(file)),
        ),
        1,
    ):
        data = TensorDict(y=torch.zeros(4), m=entry, batch_size=[4])
        if i > 2:
            # rows of a file can't be locked
            data.lock_()
        assert data.add_(ones) is data
        assert (file["x"] == i).all()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_inplace_methods_grad_tensor_nested_file(tmp_path):
    # #4106: a file can't hold a gradient, or a tangent of forward AD: the call
    # returns a new tensordict that has it, and leaves the file as it is
    dense = TensorDict(x=torch.full((3,), 2.0), batch_size=[3])
    file = PersistentTensorDict.from_dict(dense, filename=tmp_path / "file.h5")
    data = TensorDict(f=file, batch_size=[3])
    w = torch.full((3,), 3.0, requires_grad=True)
    result = data.mul_(w)
    assert (result["f", "x"] == 6).all()
    result["f", "x"].sum().backward()
    assert (w.grad == 2).all()
    with forward_ad.dual_level():
        dual = forward_ad.make_dual(w.detach(), torch.ones(3))
        result = data.mul_(dual)
        assert (forward_ad.unpack_dual(result["f", "x"]).tangent == 2).all()
    torch.testing.assert_close(file.to_tensordict(), dense)
    with torch.no_grad():
        assert data.mul_(w) is data
    assert (file["x"] == 6).all()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("other", [1, torch.ones(3)], ids=["number", "tensor"])
@pytest.mark.parametrize(
    "layout",
    [
        lambda td: td,
        lambda td: TensorDict(m=td, batch_size=[3]),
        lambda td: TensorDict(m=_TypedNested._wrap_td(td), batch_size=[3]),
        lambda td: TensorDict(m=_TypedX._wrap_td(td["n"]), batch_size=[3]),
    ],
    ids=["dense", "nested", "nested-typed", "typed-over-file"],
)
def test_inplace_methods_locked_nested_file_read_again(tmp_path, layout, other):
    # #4106: a locked tensordict caches the leaves that it has read from a
    # file. After an in-place method has written the file, it reads them again.
    dense = TensorDict(x=torch.zeros(3), g={"z": torch.zeros(3)}, batch_size=[3])
    file = PersistentTensorDict.from_dict(dense, filename=tmp_path / "file.h5")
    data = layout(TensorDict(a=torch.zeros(3), n=file, batch_size=[3])).lock_()
    # so does another locked tensordict that holds a group of the file
    holder = TensorDict(b=file["g"], batch_size=[3]).lock_()
    for _ in range(3):
        assert data.add_(other) is data
        nodes = [data, *(v for v in data.values() if is_tensor_collection(v))]
        for td in [*nodes, file["g"], holder]:
            torch.testing.assert_close((td * 1).to_tensordict(), td.to_tensordict())


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("key", [("x",), ("a", "x")], ids=["flat", "nested"])
@pytest.mark.parametrize("write", ["set_", "set_at_"])
@pytest.mark.parametrize("lock", ["file", "holder", "outer", "group"])
def test_set_locked_file_read_again(tmp_path, key, write, lock):
    # #3989: a locked tensordict caches the leaves that it has read from a
    # file. After set_ or set_at_ has written the file, it reads them again.
    dense = TensorDict(
        x=torch.zeros(3), a=TensorDict(x=torch.zeros(3), batch_size=[3]), batch_size=[3]
    )
    file = PersistentTensorDict.from_dict(dense, filename=tmp_path / "file.h5")
    group = file["a"]
    # each tensordict, and the key of the leaf in it
    reads = [(file, key)] + [(group, key[1:])] * (len(key) > 1)
    if lock == "file":
        file.lock_()
    elif lock == "holder":
        reads.append((TensorDict(f=file, batch_size=[3]).lock_(), ("f", *key)))
    elif lock == "outer":
        holder = TensorDict(f=file, batch_size=[3])
        outer = TensorDict(m=holder, batch_size=[3]).lock_()
        reads += [(holder, ("f", *key)), (outer, ("m", "f", *key))]
    elif len(key) > 1:
        # a locked tensordict holds a group of the unlocked file
        holder = TensorDict(g=group, batch_size=[3]).lock_()
        reads.append((holder, ("g", *key[1:])))
    for i in range(1, 3):
        for td, _ in reads:
            td.detach(), td + 0, td.flatten_keys()
        if write == "set_":
            file.set_(key, torch.full((3,), float(i)))
        else:
            file.set_at_(key, torch.tensor(float(i)), 1)
        expected = file.to_tensordict()[key]
        assert (expected != 0).any()
        for td, k in reads:
            torch.testing.assert_close(td.detach()[k], expected)
            torch.testing.assert_close((td + 0)[k], expected)
            torch.testing.assert_close(td.flatten_keys()[".".join(k)], expected)
    file.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_locked_file_gives_its_groups_after_write(tmp_path):
    # #3989: a locked file gives the groups that it gives unlocked, also after
    # a write has erased its lock cache, a change of its groups, and a reopen
    def check(td):
        td.lock_().set_("x", torch.full((3,), 2.0))
        groups = {k: td.get(k) for k in ("a", ("a", "y"), "c") if k in td.keys(True)}
        keys = {k: sorted(g.keys(True, True), key=str) for k, g in groups.items()}
        td.unlock_()
        for k, g in groups.items():
            assert td.get(k) is g
            assert sorted(g.keys(True, True), key=str) == keys[k]
        return groups

    dense = TensorDict(
        x=torch.zeros(3),
        a=TensorDict(
            x=torch.zeros(3),
            y=TensorDict(z=torch.zeros(3), batch_size=[3]),
            batch_size=[3],
        ),
        batch_size=[3],
    )
    file = PersistentTensorDict.from_dict(dense, filename=tmp_path / "file.h5")
    assert set(check(file)) == {"a", ("a", "y")}
    file.set("b", TensorDict(x=torch.ones(3), batch_size=[3]))
    del file["a"]
    file.set("a", TensorDict(w=torch.ones(3), batch_size=[3]))
    file.rename_key_("b", "c")
    groups = check(file)
    assert set(groups) == {"a", "c"}
    assert (file.lock_()["a", "w"] == 1).all()
    file.unlock_().close()
    file = PersistentTensorDict(
        filename=tmp_path / "file.h5", batch_size=[3], mode="r+"
    )
    assert set(check(file)) == {"a", "c"}
    file.close()


def _three_groups(batch_size):
    # a file with a group in a group in a group
    def group(**entries):
        entries["x"] = torch.zeros(*batch_size, 2)
        return TensorDict(entries, batch_size=batch_size)

    return group(a=group(b=group(c=group())))


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("batch_size", [[], [3]])
@pytest.mark.parametrize("hold", ["file", "td", "lazy", "pickle"])
def test_locked_file_locks_groups_read_later(tmp_path, batch_size, hold):
    # since #4290, from_h5 reads no group of a file with batch size [], so that
    # lock_() left them open: h["a"].del_("x") deleted the entry in the file
    files = []
    for i in range(2):
        path = tmp_path / f"{i}.h5"
        _three_groups(batch_size).to_h5(path).close()
        files.append(PersistentTensorDict.from_h5(path, mode="r+"))
    file = root = files[0]
    held = lambda td: td
    if hold == "td":
        root, held = TensorDict(f=file), operator.itemgetter("f")
    elif hold == "lazy":
        root, held = lazy_stack(files), lambda td: td.tensordicts[0]
    root.lock_()
    if hold == "pickle":
        root = file = pickle.loads(pickle.dumps(file))
    for key in ("a", ("a", "b"), ("a", "b", "c")):
        group = file[key]
        assert group.is_locked
        for write in (
            lambda group=group: group.del_("x"),
            lambda group=group: group.set("new", torch.zeros(3, 2)),
            lambda key=key: file.set((key, "new"), torch.zeros(3, 2)),
        ):
            with pytest.raises(RuntimeError, match="Cannot modify locked"):
                write()
        with pytest.raises(RuntimeError, match="part of a locked graph"):
            group.unlock_()
        # a write into an entry is allowed, and the locked root reads it
        root.detach()
        group.set_("x", torch.ones(*batch_size, 2))
        assert (group["x"] == 1).all()
        for value in (file, file.detach(), held(root.detach())):
            assert (value[key]["x"] == 1).all()
    # unlock_() reaches the groups that were read while the file was locked
    group = file["a", "b", "c"]
    with root.unlock_():
        assert not group.is_locked
        group.set("new", torch.ones(3, 2))
    assert group.is_locked
    root.unlock_()
    assert not group.is_locked
    group.del_("x")
    assert set(file["a", "b", "c"].keys()) == {"new"}
    for opened in (file, *files):
        opened.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_locked_file_given_batch_size_groups_read_later(tmp_path):
    # with a batch_size, from_h5 read no group before 0.17 either
    _three_groups([]).to_h5(tmp_path / "file.h5").close()
    file = PersistentTensorDict.from_h5(
        tmp_path / "file.h5", mode="r+", batch_size=[]
    ).lock_()
    file["a"].del_("x")
    assert "x" not in file["a"].keys()
    file.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_file_threads_read_one_group(tmp_path, monkeypatch):
    # since #4290: of two threads that first read a group, each got a tensordict
    # of its own, and lock_() reaches only one of them
    _three_groups([]).to_h5(tmp_path / "file.h5").close()
    file = PersistentTensorDict.from_h5(tmp_path / "file.h5", mode="r+")
    read_size = PersistentTensorDict._nested_batch_size_from_attrs
    other = []

    def read_group_meanwhile(self, group):
        if self is file and not other:
            other.append(None)
            other[0] = file._get_str("a", None)
        return read_size(self, group)

    monkeypatch.setattr(
        PersistentTensorDict, "_nested_batch_size_from_attrs", read_group_meanwhile
    )
    group = file["a"]
    assert other[0] is group
    file.lock_()
    assert group.is_locked
    file.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("keys", [("a",), ("a", "b", "c")])
def test_locked_file_first_read_compiled(tmp_path, keys):
    # since #4290, from_h5 reads no group of a file with batch size []: a
    # compiled function that first read one of a locked file raised in a later
    # call
    _three_groups([]).to_h5(tmp_path / "file.h5").close()
    file = PersistentTensorDict.from_h5(tmp_path / "file.h5", mode="r+").lock_()

    def read(file, value):
        for key in keys:
            file = file[key]
        return file["x"] + value

    compiled = torch.compile(read, backend="eager")
    for value in range(3):
        assert (compiled(file, torch.tensor(float(value))) == value).all()
    file.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_lock_closed_file(tmp_path):
    _three_groups([]).to_h5(tmp_path / "file.h5").close()
    file = PersistentTensorDict.from_h5(tmp_path / "file.h5", mode="r+").lock_()
    with file.unlock_():
        file.close()
    assert file.is_locked


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("wrap", ["stack", "typed", "held"])
def test_update_keys_locked_nested_stacks_after_file(tmp_path, wrap):
    # since #4290, once the process has opened a file, update_ with
    # keys_to_update looks for one opened read-only before it writes: that read
    # must not cache the old values of a locked stack
    class Typed(TypedTensorDict):
        a: torch.Tensor

    def stacks(value, text):
        def inner():
            members = [
                TensorDict(a=torch.full((2,), value), s=MetaData(text))
                for _ in range(2)
            ]
            if wrap == "held":
                members = [TensorDict(n=member) for member in members]
            stack = lazy_stack(members)
            return Typed.from_tensordict(stack) if wrap == "typed" else stack

        return lazy_stack([inner() for _ in range(3)])

    TensorDict(z=torch.zeros(2)).to_h5(tmp_path / "file.h5").close()
    td = stacks(0.0, "old").lock_()
    prefix = ("n",) if wrap == "held" else ()
    td.update_(stacks(1.0, "new"), keys_to_update=[(*prefix, "a"), (*prefix, "s")])
    for row in td.unbind(0):
        assert (row[(*prefix, "a")] == 1).all()
        assert row[(*prefix, "s")] == "new"


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_update_keys_nested_stacks_of_mixed_entries_after_file(tmp_path):
    # since #4290: the look before the write stacked the entries, which raised
    # for a tensor next to a string
    def stacks(value, text):
        return lazy_stack(
            [lazy_stack([TensorDict(s=text), TensorDict(s=value)]) for _ in range(2)]
        )

    TensorDict(z=torch.zeros(2)).to_h5(tmp_path / "file.h5").close()
    td = stacks(torch.zeros(2), "old")
    td.update_(stacks(torch.ones(2), "new"), keys_to_update=["s"])
    for stack in td.tensordicts:
        assert stack.tensordicts[0]["s"] == "new"
        assert (stack.tensordicts[1]["s"] == 1).all()


def _replace_group_through(other):
    del other["a"]
    other.set("a", torch.ones(3))


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize(
    "replace",
    [
        lambda td: td.set("a", torch.ones(3)),
        lambda td: td.update({"a": torch.ones(3)}),
        lambda td: _replace_group_through(
            PersistentTensorDict(group=td.file, batch_size=[3])
        ),
    ],
    ids=["set", "update", "other-handle"],
)
def test_locked_file_reads_group_replaced_by_tensor(tmp_path, replace):
    # #3989: a locked file looks a group up in the file, also after a write
    # has erased its lock cache: a tensor that replaced the group is read
    dense = TensorDict(
        x=torch.zeros(3), a=TensorDict(x=torch.zeros(3), batch_size=[3]), batch_size=[3]
    )
    file = PersistentTensorDict.from_dict(dense, filename=tmp_path / "file.h5")
    file["a"]
    replace(file)
    file.lock_()
    torch.testing.assert_close(file["a"], torch.ones(3))
    file.set_("x", torch.ones(3))
    torch.testing.assert_close(file["a"], torch.ones(3))
    file.unlock_().close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_locked_file_get_string_after_set_(tmp_path):
    # #3989: a locked file read the old string with get() after set_ wrote a
    # new one
    data = TensorDict(x=torch.zeros(3, 2), s="old", batch_size=[3])
    file = data.to_h5(tmp_path / "file.h5").lock_()
    file.get("s")
    file.set_("s", NonTensorData("new", batch_size=[3]))
    value = file.get("s").data
    assert (value.decode() if isinstance(value, bytes) else value) == "new"
    file.unlock_().close()


class _GrowsCacheWhenChecked:
    """A lock-cache entry whose type check adds another entry, as a read in another thread can."""

    def __init__(self, cache):
        self.cache = cache

    @property
    def __class__(self):
        self.cache[f"other{len(self.cache)}"] = None
        return type(self)


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_locked_file_write_while_lock_cache_grows(tmp_path):
    # a write into a locked file keeps the groups of its lock cache. A read in
    # another thread can add to that cache meanwhile, which raised
    # "dictionary changed size during iteration"
    dense = TensorDict(
        x=torch.zeros(3), a=TensorDict(x=torch.zeros(3), batch_size=[3]), batch_size=[3]
    )
    file = PersistentTensorDict.from_dict(dense, filename=tmp_path / "file.h5").lock_()
    group = file["a"]
    cache = file._cache["_get_str"]
    cache["grows"] = _GrowsCacheWhenChecked(cache)
    file.set_("x", torch.ones(3))
    torch.testing.assert_close(file["x"], torch.ones(3))
    assert file["a"] is group
    file.unlock_().close()


class _FileN(TensorClass):
    n: TensorDict


class _HidesMethods(TensorClass["shadow"]):
    keys: torch.Tensor
    s: str
    none: torch.Tensor | None
    file: TensorDict

    def __post_init__(self):
        # a copy of an instance that has changed would raise
        assert (self.keys == 0).all()


def _check_inplace_methods_write_nested_file(tmp_path, layout):
    """Runs in-place methods on ``layout(td)``, where ``td`` holds an h5 file, and on the same tree in memory."""
    n = TensorDict(
        x=torch.arange(1.0, 4.0),
        g=TensorDict(z=torch.arange(6.0).view(3, 2), batch_size=[3]),
        batch_size=[3],
    )
    file = PersistentTensorDict.from_dict(n, filename=tmp_path / "file.h5")
    data, expected = (
        layout(TensorDict(a=torch.arange(3.0), n=value, batch_size=[3]))
        for value in (file, n)
    )

    def same_layout(td):
        return td.apply(lambda x: x * 0 + 3)

    def flat(td):
        return same_layout(td).to_tensordict()

    for call in (
        lambda td: td.add_(1),
        lambda td: td.add_(torch.tensor(0.5)),
        lambda td: td.exp_(),
        lambda td: td.update_(same_layout(td)),
        lambda td: td.mul_(same_layout(td)),
        lambda td: td.sub_(flat(td), alpha=0.5),
        lambda td: td.lerp_(flat(td), 0.25),
        lambda td: td.addcmul_(flat(td), same_layout(td)),
        lambda td: td.copy_(flat(td)),
        lambda td: td.clamp_max_(2.5),
        lambda td: operator.imul(td, 2),
    ):
        assert call(data) is data
        call(expected)
        torch.testing.assert_close(file.to_tensordict(), n)
        torch.testing.assert_close(data.to_tensordict(), expected.to_tensordict())


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize(
    "layout",
    [
        lambda td: TensorDict(m=_NestedData._from_tensordict(td), batch_size=[3]),
        lambda td: TensorDict(m=_TypedNested._wrap_td(td), batch_size=[3]),
        lambda td: TensorDict(
            m=_TypedNested._wrap_td(_NestedData._from_tensordict(td)), batch_size=[3]
        ),
        lambda td: TensorDict(
            m=_FileN(n=_NestedData._from_tensordict(td), batch_size=[3]),
            batch_size=[3],
        ),
        lambda td: TensorDict(
            m=_FileN._from_tensordict(td.select("n")), y=td["a"], batch_size=[3]
        ).lock_(),
    ],
    ids=["tensorclass", "typed", "typed-over-tc", "tc-in-tc", "locked"],
)
def test_inplace_methods_write_file_in_nested_wrapper(tmp_path, layout):
    # #4117: the in-place methods write to the h5 file that a nested
    # tensorclass or TypedTensorDict holds
    _check_inplace_methods_write_nested_file(tmp_path, layout)


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_inplace_methods_nested_wrapper_fields(tmp_path):
    # #4117: the tree stays the same objects, a None field, a string, and a
    # field that hides a method included, and __post_init__ doesn't run
    td = TensorDict(x=torch.zeros(3), batch_size=[3])
    file = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")

    def make(value):
        return _HidesMethods(
            keys=torch.zeros(3), s="a", none=None, file=value, batch_size=[3]
        )

    data = TensorDict(m=make(file), other=make(td.clone()), batch_size=[3])
    held = [data["m"], data["other"], data["m"]._tensordict, data["m"].keys]
    assert data.add_(1) is data
    assert data.update_(data.to_tensordict() * 3) is data
    now = [data["m"], data["other"], data["m"]._tensordict, data["m"].keys]
    assert all(a is b for a, b in zip(held, now))
    assert (file["x"] == 3).all()
    for tc in (data["m"], data["other"]):
        assert (tc.keys == 3).all()
        assert tc.s == "a"
        assert tc.none is None
        assert (tc.file["x"] == 3).all()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_inplace_methods_nested_wrapper_limits(tmp_path):
    # #4117: as for a file that a TensorDict holds, a file can't hold a
    # gradient, and a read-only file raises before anything changes
    td = TensorDict(x=torch.zeros(3), batch_size=[3])
    file = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
    data = TensorDict(m=_FileN(n=file, batch_size=[3]), batch_size=[3])
    w = torch.ones(3, requires_grad=True)
    other = TensorDict(m={"n": {"x": w}}, batch_size=[3])
    with pytest.raises(RuntimeError, match="requires_grad=True"):
        data.add_(other)
    result = data.add_(w)
    assert result is not data
    assert result["m", "n", "x"].requires_grad
    assert (file["x"] == 0).all()
    with torch.no_grad():
        assert data.add_(other) is data
    assert (file["x"] == 1).all()
    file.close()
    file = PersistentTensorDict.from_h5(tmp_path / "file.h5")
    data = TensorDict(
        m=_FileN(n=file, batch_size=[3]), y=torch.zeros(3), batch_size=[3]
    )
    with pytest.raises(RuntimeError, match="opened read-only writes nothing"):
        data.add_(1)
    assert (data["y"] == 0).all()
    assert (file["x"] == 1).all()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize(
    "layout",
    [
        lambda td: _TypedNested._wrap_td(td),
        lambda td: _TypedNested._wrap_td(_TypedNested._wrap_td(td)),
        lambda td: _TypedNested._wrap_td(_NestedData._from_tensordict(td)),
        lambda td: _NestedData._from_tensordict(_TypedNested._wrap_td(td)),
    ],
    ids=["typed", "typed-over-typed", "typed-over-tc", "tc-over-typed"],
)
def test_inplace_methods_typed_write_nested_file(tmp_path, layout):
    # #4117: the in-place methods of a TypedTensorDict write to the h5 file
    # that it holds
    _check_inplace_methods_write_nested_file(tmp_path, layout)


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize(
    "layout",
    [
        lambda tds: LazyStackedTensorDict(*map(_NestedData._from_tensordict, tds)),
        lambda tds: LazyStackedTensorDict(*map(_TypedNested._wrap_td, tds)),
        lambda tds: TensorDict(m=lazy_stack([*map(_NestedData._from_tensordict, tds)])),
        lambda tds: TensorDict(m=_TypedNested._wrap_td(lazy_stack(tds))),
        lambda tds: TensorDict(
            m=_NestedData._from_tensordict(
                LazyStackedTensorDict(*map(_NestedData._from_tensordict, tds))
            )
        ),
    ],
    ids=["tensorclass", "typed", "nested", "nested-typed-over-lazy", "tc-lazy-tc"],
)
def test_inplace_methods_lazy_stack_of_wrappers_write_file(tmp_path, layout):
    # #4117: also to the files in the members of a lazy stack of tensorclasses
    # or TypedTensorDicts, or in a lazy stack that one of these wraps
    members = [
        TensorDict(
            a=torch.arange(3.0),
            n=TensorDict(x=torch.arange(3.0) + i, batch_size=[3]),
            batch_size=[3],
        )
        for i in range(2)
    ]
    files = [
        PersistentTensorDict.from_dict(td["n"], filename=tmp_path / f"{i}.h5")
        for i, td in enumerate(members)
    ]
    data = layout(
        [
            TensorDict(a=td["a"].clone(), n=file, batch_size=[3])
            for td, file in zip(members, files)
        ]
    )
    expected = layout(members)
    for call in (
        lambda td: td.add_(1),
        lambda td: td.exp_(),
        lambda td: td.update_(td.apply(lambda x: x * 0 + 3)),
        lambda td: td.mul_(td.apply(lambda x: x * 0 + 2)),
        lambda td: td.update_((td * 0 + 5).to_tensordict()),
    ):
        assert call(data) is data
        call(expected)
        for file, td in zip(files, members):
            torch.testing.assert_close(file.to_tensordict(), td["n"])
        torch.testing.assert_close(data.to_tensordict(), expected.to_tensordict())


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_inplace_methods_lazy_stack_of_wrappers_keep_class(tmp_path):
    # #4117: an operand with one more batch dim gives a new tensordict, which
    # keeps the class of the members
    td = TensorDict(x=torch.zeros(3), batch_size=[3])
    files = [
        PersistentTensorDict.from_dict(td, filename=tmp_path / f"{i}.h5")
        for i in range(4)
    ]
    other = TensorDict(x=torch.ones(2, 2, 3), batch_size=[2, 2, 3])
    data = LazyStackedTensorDict(*map(_FileX._from_tensordict, files[:2]))
    result = data.add_(other)
    assert type(result) is _FileX
    assert (result.x == 1).all()
    data = LazyStackedTensorDict(
        *(_TypedX._wrap_td(lazy_stack([f, f.to_tensordict()])) for f in files[2:])
    )
    result = data.add_(other.unsqueeze(2).expand(2, 2, 2, 3))
    assert type(result) is _TypedX
    assert (result["x"] == 1).all()
    for file in files:
        assert (file["x"] == 0).all()
    # a member that wraps a lazy stack of files writes to them itself, as before
    data.addcmul_(other[0].unsqueeze(1).expand(2, 2, 3), torch.ones(2, 2, 3))
    for file in files[2:]:
        assert (file["x"] == 1).all()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("method", ["clamp_max_", "clamp_min_", "maximum_", "minimum_"])
@pytest.mark.parametrize(
    "layout",
    [
        lambda file: TensorDict(m=_FileN(n=file, batch_size=[3]), batch_size=[3]),
        lambda file: _TypedNested(a=torch.zeros(3), n=file, batch_size=[3]),
    ],
    ids=["nested-tensorclass", "typed"],
)
def test_inplace_clamp_tensor_nested_wrapper(tmp_path, layout, method):
    # #4117: with a tensor operand, these methods write to a file in a
    # tensorclass or a TypedTensorDict too, and return a new tensordict where
    # the file can't take the result
    td = TensorDict(x=torch.arange(3.0), batch_size=[3])
    file = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
    w = torch.ones(3)
    data = layout(file)
    result = getattr(data, method)(w.clone().requires_grad_())
    assert result is not data
    (key,) = [key for key in data.keys(True, True) if key[-1] == "x"]
    expected = td["x"].clamp(
        **{"max" if method in ("clamp_max_", "minimum_") else "min": 1.0}
    )
    assert result[key].requires_grad
    torch.testing.assert_close(result[key].detach(), expected)
    torch.testing.assert_close(file["x"], td["x"])
    file.close()
    file = PersistentTensorDict.from_h5(tmp_path / "file.h5")
    result = getattr(layout(file), method)(w)
    torch.testing.assert_close(result[key], expected)
    torch.testing.assert_close(file["x"], td["x"])
    file.close()
    file = PersistentTensorDict.from_h5(tmp_path / "file.h5", mode="r+")
    data = layout(file)
    assert getattr(data, method)(w) is data
    torch.testing.assert_close(file["x"], expected)
    # a locked stack of tensorclasses over a file reads the file again
    data = LazyStackedTensorDict(_FileX._from_tensordict(file)).lock_()
    for bound in (data["x"] + 1, data["x"] - 1):
        data + 1
        getattr(data, method)(bound)
        torch.testing.assert_close((data * 1)["x"], data["x"])


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize(
    "layout",
    [
        lambda td: TensorDict(m=_NestedData._from_tensordict(td), batch_size=[3]),
        lambda td: _TypedNested._wrap_td(td),
        lambda td: TensorDict(m=_TypedNested._wrap_td(td), batch_size=[3]),
        lambda td: TensorDict(m=lazy_stack([_NestedData._from_tensordict(td)])),
    ],
    ids=["tensorclass", "typed", "nested-typed", "lazy-tensorclass"],
)
def test_update_nothing_for_file_in_wrapper(tmp_path, layout):
    # #4117: update_ doesn't write a file in a tensorclass or a TypedTensorDict
    # if its input has nothing for the file: a read-only one gives no warning
    td = TensorDict(x=torch.zeros(3), batch_size=[3])
    PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5").close()
    file = PersistentTensorDict.from_h5(tmp_path / "file.h5")
    data = layout(TensorDict(a=torch.zeros(3), n=file, batch_size=[3]))
    source = data.to_tensordict().apply(lambda x: x * 0 + 5)
    path = next(key for key in source.keys(True, True) if key[-1] == "a")
    name = (*path[:-1], "n")
    without = source.exclude(name)
    inputs = [without, without.to_dict()]
    for nothing in (None, {}, {"x": None}, "text"):
        value = without.to_dict()
        node = value
        for key in name[:-1]:
            node = node[key]
        node["n"] = nothing
        inputs.append(value)
    if data.batch_dims:
        inputs.append(lazy_stack(list(without.unbind(0))))
    for value in inputs:
        assert data.update_(value) is data
        assert (data[path] == 5).all()
        data.update_(without * 0)
    with pytest.raises(RuntimeError, match="opened read-only writes nothing"):
        data.update_(source)
    assert (data[path] == 0).all()
    assert (file["x"] == 0).all()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_update_input_forms_for_file_in_wrapper(tmp_path):
    # #4117: update_ finds what its input has for a file in a tensorclass in
    # each of these forms: an entry that only some members of a lazy stack
    # have, a file, and a number that names a member of a lazy stack
    td = TensorDict(x=torch.zeros(3), y=torch.zeros(3), batch_size=[3])
    files = [
        PersistentTensorDict.from_dict(td, filename=tmp_path / f"{i}.h5")
        for i in range(3)
    ]

    def member(i):
        return _FileN(n=files[i], batch_size=[3])

    ones = TensorDict(n=TensorDict(x=torch.ones(3), batch_size=[3]), batch_size=[3])
    data = TensorDict(
        s=LazyStackedTensorDict(member(0), member(1)), m=member(2), batch_size=[]
    )
    # only the second member has the entry
    data.update_({"s": LazyStackedTensorDict(TensorDict(batch_size=[3]), ones)})
    assert [file["x"][0].item() for file in files] == [0, 1, 0]
    data.update_(TensorDict(s=TensorDict({"0": ones})))
    assert [file["x"][0].item() for file in files] == [1, 1, 0]
    with TensorDict(m=ones * 3).to_h5(tmp_path / "in.h5") as source:
        data.update_(source)
    assert [file["x"][0].item() for file in files] == [1, 1, 3]
    # under two keys, a file keeps what is written under one of them
    data = TensorDict(p=member(0), q=member(0), batch_size=[3])
    data.update_({"p": {"n": {"x": torch.full((3,), 7.0)}}})
    assert (files[0]["x"] == 7).all()
    # a string over a tensor raises, as for a file that a TensorDict holds
    for data in (TensorDict(m=member(0)), TensorDict(m={"n": files[0]})):
        with pytest.raises(TypeError, match="copy_"):
            data.update_({"m": {"n": {"x": "text"}}})
        with pytest.raises(KeyError, match="'s'\\) was not found in the dest"):
            data.update_({"m": {"n": {"s": "text"}}})
    assert (files[0]["x"] == 7).all()
    # a list of strings before the tensor
    names = NonTensorStack("a", "b", "c")
    data = TensorDict(m=member(0))
    data.update_({"m": {"n": {"names": names, "x": torch.ones(3)}}})
    assert (files[0]["x"] == 1).all()
    # a name that is a number, where no row has anything for the file
    td.to_h5(tmp_path / "read.h5").close()
    file = PersistentTensorDict.from_h5(tmp_path / "read.h5", mode="r")
    for name in ("0", "\N{SUPERSCRIPT TWO}"):
        data = _NestedData(a=torch.zeros(3), n=file, batch_size=[3])
        data = TensorDict({name: data}, batch_size=[3])
        row = TensorDict({name: {"a": torch.ones(())}})
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            data.update_(LazyStackedTensorDict(row, row, row))
        assert (data[name].a == 1).all()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.filterwarnings("error:Calling")
def test_inplace_methods_file_without_tensors_in_wrapper(tmp_path):
    # #4117: a read-only file that holds no tensor can't change, so the in-place
    # methods don't warn that it stays unchanged
    contents = {"strings": {"s": "a"}, "empty": {}, "group": {"g": TensorDict()}}
    for name, content in contents.items():
        TensorDict(content).to_h5(tmp_path / f"{name}.h5").close()
        file = PersistentTensorDict.from_h5(tmp_path / f"{name}.h5")
        td = TensorDict(a=torch.zeros(3), n=file)
        for data in (
            TensorDict(m=_NestedData._from_tensordict(td)),
            _TypedNested._wrap_td(TensorDict(a=torch.zeros(3), n=file)),
        ):
            assert data.add_(1) is data
            assert data.mul_(2.0) is data
            assert data.clamp_max_(1.5) is data
        assert (td["a"] == 1.5).all()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_update_keys_to_update_writes_nested_file(tmp_path):
    # #2780: update_ with keys_to_update writes the h5 files that a tensordict
    # holds, as without keys_to_update, also for a key that names a
    # tensordict, and raises before it writes for a key that self lacks
    files = []

    def h5():
        files.append(
            PersistentTensorDict.from_dict(
                TensorDict(x=torch.ones(3), batch_size=[3]),
                filename=tmp_path / f"{len(files)}.h5",
            )
        )
        return files[-1]

    def member(n):
        return TensorDict(a=torch.ones(3), n=n, batch_size=[3])

    layouts = (
        lambda: member(h5()),
        lambda: member(TensorDict(m=h5(), batch_size=[3])),
        lambda: member(lazy_stack([h5(), h5()], 1)),
        lambda: lazy_stack([member(h5()), member(h5())]),
        lambda: lazy_stack([member(lazy_stack([h5(), h5()], 1)) for _ in range(2)]),
    )
    for make in layouts:
        for keys in (["n"], [key for key in make().keys(True, True) if "x" in key]):
            start = len(files)
            data = make()
            expected = data.to_tensordict()
            source = expected * 0 + 5
            assert data.update_(source, keys_to_update=keys) is data
            expected.update_(source, keys_to_update=keys)
            torch.testing.assert_close(data.to_tensordict(), expected)
            assert (data["a"] == 1).all()
            for file in files[start:]:
                assert (file["x"] == 5).all()
            # from a file
            source = PersistentTensorDict.from_dict(
                expected * 0 + 6, filename=tmp_path / f"src{start}.h5"
            )
            assert data.update_(source, keys_to_update=keys) is data
            for file in files[start:]:
                assert (file["x"] == 6).all()
            source = expected * 0 + 5
            source["n", "y"] = torch.zeros(source["n"].batch_size)
            with pytest.raises(KeyError, match="not found in the dest"):
                data.update_(source * 0, keys_to_update=["n"])
            for file in files[start:]:
                assert (file["x"] == 6).all()


def _lazy_source(name):
    """A lazy stack, or a tensordict that holds one, with a batch size of [2, 3]."""
    n = TensorDict(y=torch.arange(1.0, 13).view(2, 3, 2), batch_size=[2, 3])
    td = TensorDict(x=torch.arange(1.0, 7).view(2, 3), n=n, batch_size=[2, 3])
    rows = td.unbind(0)
    if name == "dim0":
        return lazy_stack(rows, 0)
    if name == "dim1":
        return lazy_stack(td.unbind(1), 1)
    if name == "stacks":
        return lazy_stack([lazy_stack(row.unbind(0), 0) for row in rows], 0)
    if name == "held":
        return TensorDict(n=lazy_stack(n.unbind(1), 1), batch_size=[2, 3])
    # only some rows have the entries
    if name == "ragged":
        return lazy_stack([rows[0].select("x"), rows[1].select("n")], 0)
    empty = TensorDict(batch_size=[3])
    return TensorDict(n=lazy_stack([n[0], empty], 0), batch_size=[2, 3])


def _lazy_dest():
    n = TensorDict(y=-torch.ones(2, 3, 2), batch_size=[2, 3])
    x = -torch.ones(2, 3)
    return TensorDict(x=x, n=n, other=x - 1, batch_size=[2, 3])


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("keys", [None, ["n"]], ids=["all", "keys"])
@pytest.mark.parametrize(
    "name", ["dim0", "dim1", "stacks", "held", "ragged", "ragged-held"]
)
def test_update_lazy_source(tmp_path, monkeypatch, name, keys):
    # #4154: update_ from a lazy stack wrote nothing into the file, without an
    # error. The entries that no row of the stack has are not written.
    source = _lazy_source(name)
    expected = _lazy_dest()
    h5td = PersistentTensorDict.from_dict(expected, filename=tmp_path / "file.h5")
    written = set()
    write_at = h5td._backend.write_at

    def recorded(node, *args):
        written.add(node.name)
        return write_at(node, *args)

    with monkeypatch.context() as patch:
        patch.setattr(h5td._backend, "write_at", recorded)
        assert h5td.update_(source, keys_to_update=keys) is h5td
    assert written == ({"/n/y"} if keys or "held" in name else {"/x", "/n/y"})
    expected.update_(source, keys_to_update=keys)
    assert (expected["n", "y"] > 0).any()
    torch.testing.assert_close(h5td.to_tensordict(), expected)
    h5td.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("name", ["batch0", "batch1", "deep", "rows"])
def test_update_lazy_source_unlisted(tmp_path, monkeypatch, name):
    # #4154: the update walks a nested lazy stack that no key lists, also where
    # the batch size of its parent does not have the stack dim
    n = TensorDict(y=torch.ones(2, 3, 2), batch_size=[2, 3])
    source = TensorDict(x=torch.ones(2, 3), n=lazy_stack(n.unbind(0), 0))
    if name == "batch1":
        source.batch_size = [2]
        source["n"] = lazy_stack(n.unbind(1), 1)
    elif name == "deep":
        source["n"] = TensorDict(m=source["n"], y=torch.ones(2))
    elif name == "rows":
        rows = [TensorDict(x=torch.ones(3), n=lazy_stack(m.unbind(0))) for m in n]
        source = lazy_stack(rows, 0)
    expected = source.to_tensordict().zero_()
    h5td = PersistentTensorDict.from_dict(expected, filename=tmp_path / "file.h5")
    read = set()
    read_full = h5td._backend.read_full

    def recorded(node, *args):
        read.add(node.name)
        return read_full(node, *args)

    with monkeypatch.context() as patch:
        patch.setattr(h5td._backend, "read_full", recorded)
        assert h5td.update_(source, keys_to_update=["absent"]) is h5td
        assert not read
        assert h5td.update_(source, keys_to_update=["x"]) is h5td
        assert read == {"/x"}
    expected["x"].fill_(1)
    torch.testing.assert_close(h5td.to_tensordict(), expected)
    h5td.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("nested", [False, True])
def test_update_lazy_source_rows_by_number(tmp_path, nested):
    # #4154: update_ pairs the rows of a lazy stack with nested tensordicts
    # named "0", "1", as in memory
    source = lazy_stack([TensorDict(x=torch.full((3,), i + 1.0)) for i in range(3)])
    expected = TensorDict({str(i): TensorDict(x=torch.zeros(3)) for i in range(2)})
    expected["2"] = torch.zeros(3)
    if nested:
        source = TensorDict(runs=source, step=torch.ones(1))
        expected = TensorDict(runs=expected, step=torch.zeros(1))
    h5td = PersistentTensorDict.from_dict(expected, filename=tmp_path / "file.h5")
    assert h5td.update_(source) is h5td
    expected.update_(source)
    runs = expected["runs"] if nested else expected
    assert (runs["0", "x"] == 1).all() and (runs["1", "x"] == 2).all()
    torch.testing.assert_close(h5td.to_tensordict(), expected)
    h5td.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("second", ["dense", "ragged", "ragged-held", "held"])
@pytest.mark.parametrize("first", ["dense", "dim0", "ragged-held"])
def test_update_lazy_source_same_file(tmp_path, first, second):
    # #4154: a file that is in a lazy stack twice gets both updates, in the
    # order of memory, and no old values
    def source(name, offset):
        td = _lazy_source("dim0" if name == "dense" else name)
        td = td.apply(lambda x: x + offset)
        return td.to_tensordict() if name == "dense" else td

    sources = lazy_stack([source(first, 0), source(second, 100)])
    expected = _lazy_dest()
    h5td = PersistentTensorDict.from_dict(expected, filename=tmp_path / "file.h5")
    lazy_stack([h5td, h5td]).update_(sources)
    lazy_stack([expected, expected]).update_(sources)
    torch.testing.assert_close(h5td.to_tensordict(), expected)
    h5td.close()


class _TypedXN(TypedTensorDict):
    x: torch.Tensor
    n: TensorDict
    other: torch.Tensor


class _ClassXN(TensorClass):
    x: torch.Tensor
    n: TensorDict
    other: torch.Tensor


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize(
    "wrap",
    [
        lambda file, _: file,
        lambda file, _: _ClassXN._from_tensordict(file),
        lambda file, _: _TypedXN.from_tensordict(file),
        lambda *files: lazy_stack(files, 1),
    ],
    ids=["file", "tensorclass", "typed", "lazy-dim1"],
)
@pytest.mark.parametrize(
    "call",
    [
        lambda td, source: td.copy_(source),
        lambda td, source: source.clamp(2, 5, out=td),
    ],
    ids=["copy_", "clamp"],
)
def test_copy_lazy_source(tmp_path, wrap, call):
    # #4154: also copy_, out=, and the containers over files
    source = _lazy_source("dim0")
    source["other"] = source["x"] * 2
    tds = _lazy_dest(), _lazy_dest()
    if wrap(*tds).ndim == 3:
        # one file per column
        tds = tuple(td[:, 0].clone() for td in tds)
        source = source[:, :2]
    h5tds = [
        PersistentTensorDict.from_dict(td, filename=tmp_path / f"{i}.h5")
        for i, td in enumerate(tds)
    ]
    call(wrap(*tds), source)
    assert (tds[0]["other"] > 0).all()
    call(wrap(*h5tds), source)
    for h5td, td in zip(h5tds, tds):
        torch.testing.assert_close(h5td.to_tensordict(), td)


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_update_lazy_source_raises(tmp_path):
    # #4154: a call that raises or warns writes nothing, as with a dense source
    old = _lazy_dest()
    h5td = PersistentTensorDict.from_dict(old, filename=tmp_path / "file.h5")
    source = _lazy_source("dim0")
    source.tensordicts[1]["x"] = torch.zeros(3, 4)
    with pytest.raises(RuntimeError, match="shape"):
        h5td.update_(source)
    source = _lazy_source("dim0")
    source.tensordicts[1]["new"] = torch.zeros(3)
    with pytest.raises(KeyError, match="new was not found in the dest"):
        h5td.update_(source)
    torch.testing.assert_close(h5td.to_tensordict(), old)
    h5td.close()
    h5td = PersistentTensorDict.from_h5(tmp_path / "file.h5")
    with pytest.raises(RuntimeError, match=r"update_\(\).*opened read-only"):
        h5td.update_(_lazy_source("dim0"))
    torch.testing.assert_close(h5td.to_tensordict(), old)
    h5td.close()
    # the source has no x: nothing is written, so the file can be closed
    assert h5td.update_(_lazy_source("held"), keys_to_update=["x"]) is h5td


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("name", ["dim0", "dim1", "stacks", "ragged"])
@pytest.mark.parametrize(
    "wrap",
    [
        lambda n: TensorDict(n=n, batch_size=[2, 3]),
        lambda n: TensorDict(n=_ClassXN._from_tensordict(n), batch_size=[2, 3]),
        lambda n: TensorDict(n=_TypedXN.from_tensordict(n), batch_size=[2, 3]),
        lambda n: _ClassXN(x=None, n=n, other=None, batch_size=[2, 3]),
    ],
    ids=["td", "holds-tensorclass", "holds-typed", "tensorclass"],
)
def test_update_inplace_lazy_source_into_held_file(tmp_path, wrap, name):
    # #4182: update(inplace=True) from a lazy stack replaced a file that the
    # tensordict holds by copies of its rows, and did not write it
    source = {"n": _lazy_source(name)}
    if name == "dim0":
        # the stack holds the entry
        source = lazy_stack([TensorDict(n=row) for row in source["n"].tensordicts])
    expected = _lazy_dest()
    file = PersistentTensorDict.from_dict(expected, filename=tmp_path / "file.h5")
    td = wrap(file)
    held = td.get("n")
    td.update(source, inplace=True)
    assert td.get("n") is held
    TensorDict(n=expected, batch_size=[2, 3]).update(source, inplace=True)
    assert (expected["n", "y"] > 0).any()
    torch.testing.assert_close(file.to_tensordict(), expected)
    # a later write reaches the file too
    held.zero_()
    assert (file["x"] == 0).all()
    file.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize(
    "wrap",
    [
        lambda n: TensorDict(n, batch_size=[2, 3]),
        lambda n: _ClassXN(**n, batch_size=[2, 3]),
        lambda n: _TypedXN(**n, batch_size=[2, 3]),
    ],
    ids=["td", "tensorclass", "typed"],
)
@pytest.mark.parametrize("name", ["dim0", "dim1"])
def test_update_inplace_lazy_source_above_held_file(tmp_path, wrap, name):
    # #4182: the lazy stack meets a tensordict in memory that holds the file
    old = _lazy_dest()
    file = PersistentTensorDict.from_dict(old, filename=tmp_path / "file.h5")
    held = wrap({"x": old["x"], "n": file, "other": old["other"]})
    td = TensorDict(deep=TensorDict(held=held, batch_size=[2, 3]), batch_size=[2, 3])
    source = _lazy_source(name)
    new = source.to_tensordict()
    rows = []
    for row in source.tensordicts:
        size = row.batch_size
        row = TensorDict(n=row, x=row["x"], batch_size=size)
        rows.append(TensorDict(held=row, batch_size=size))
    td.update({"deep": lazy_stack(rows, source.stack_dim)}, inplace=True)
    assert td["deep"].get("held") is held
    assert held.get("n") is file
    # the tensors in memory are written in place
    torch.testing.assert_close(old["x"], new["x"])
    torch.testing.assert_close(file["x"], new["x"])
    torch.testing.assert_close(file["n", "y"], new["n", "y"])
    assert (file["other"] == -2).all()
    file.close()


def _file_and_neighbors(tmp_path, to_file=True):
    """A tensordict that holds a tensordict with a file, a tensor, and a string."""
    file = TensorDict(x=torch.zeros(3, 3), y=torch.zeros(3), s="old", batch_size=[3])
    if to_file:
        file = file.to_h5(tmp_path / "file.h5")
    n = TensorDict(file=file, x=torch.zeros(3, 3), name="old", batch_size=[3])
    return TensorDict(n=n, batch_size=[3])


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("keys", [None, [("n", "file"), ("n", "name")]])
@pytest.mark.parametrize("files", [False, True], ids=["rows", "file-rows"])
def test_update_inplace_lazy_source_as_in_memory(tmp_path, keys, files):
    # #4182: each row is broadcast to its own row, only some rows have y, and
    # the entries next to the file are written too
    rows = []
    for i in range(3):
        x = torch.tensor(i + 1.0)
        row = TensorDict(file=TensorDict(x=x), x=x, name=f"{i}")
        if i:
            row["file", "y"] = x
        if files:
            row = row.to_h5(tmp_path / f"{i}.h5")
        rows.append(row)
    tds = [_file_and_neighbors(tmp_path, to_file) for to_file in (True, False)]
    n = tds[0]["n"]
    for td in tds:
        td.update({"n": lazy_stack(rows)}, inplace=True, keys_to_update=keys)
    assert tds[0]["n"] is n
    file, memory = n["file"], tds[1]["n"]
    assert isinstance(file, PersistentTensorDict)
    assert file["x"].tolist() == [[1.0] * 3, [2.0] * 3, [3.0] * 3]
    assert file["y"].tolist() == [0, 2, 3]
    assert (n["x"] == (0 if keys else file["x"])).all()
    for key in ("x", ("file", "x"), ("file", "y")):
        torch.testing.assert_close(n[key], memory[key])
    assert n.get("name").tolist() == memory.get("name").tolist() != ["old"] * 3
    file.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize(
    "key",
    [("file", "new"), "new", ("file", "s"), ("file", "y")],
    ids=["new", "next", "string", "lazy"],
)
def test_update_inplace_lazy_source_refused(tmp_path, key):
    # #4182: update_ cannot add an entry, and keeps a string of the file, which
    # takes one string for all rows. Next to a lazy stack, it skips an entry that
    # only some rows have. This raises before anything is written
    td = _file_and_neighbors(tmp_path)
    n, file = td["n"], td["n", "file"]
    one = torch.ones(3)
    rows = [TensorDict(file=TensorDict(x=one), x=one) for _ in range(3)]
    for i, row in enumerate(rows):
        row[key] = f"new{i}" if key == ("file", "s") else one
    if key == ("file", "y"):
        n["lazy"] = lazy_stack([TensorDict(z=one) for _ in range(3)])
        for row in rows:
            row[key] = one[0]
        del rows[0][key]
    source = lazy_stack(rows)
    with pytest.raises(KeyError, match="cannot write the entries .* of a lazy stack"):
        td.update({"n": source}, inplace=True)
    assert td["n"] is n
    assert not n["x"].any() and not file["x"].any()
    # the way out that the error names
    td.update({"n": source.to_tensordict()}, inplace=True)
    assert td["n"] is n
    assert n["x"].all() and file["x"].all()
    if key == ("file", "s"):
        assert list(file["s"]) == ["new0", "new1", "new2"]
    else:
        assert n[key].all() == (key != ("file", "y"))
    file.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("value", ["old", "new", None], ids=["same", "new", "own"])
def test_update_inplace_lazy_source_shared_string_of_file(tmp_path, value):
    # #4182: a string that all rows share is written into the file once, as from
    # a dense source, and nothing is written if the file has it already
    file = _file_and_neighbors(tmp_path)["n", "file"]
    td = TensorDict(n=file, batch_size=[3])
    # None: the file's own rows
    rows = [TensorDict(x=torch.ones(3), s=value) for _ in range(3)]
    rows = file.unbind(0) if value is None else rows
    td.update({"n": lazy_stack(rows)}, inplace=True)
    assert td["n"] is file
    assert file["s"] == ("new" if value == "new" else "old")
    assert (file["x"] == (0 if value is None else 1)).all()
    file.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("nested", [False, True])
def test_update_inplace_lazy_source_shared_string_locked(tmp_path, nested):
    # #4182: a locked tensordict reads the new string of the file
    file = TensorDict(s="old", g=TensorDict(s="old"), batch_size=[3])
    file = file.to_h5(tmp_path / "file.h5")
    td = TensorDict(n=file, batch_size=[3]).lock_()
    key = ("g", "s") if nested else ("s",)
    row = TensorDict(g=TensorDict(s="new")) if nested else TensorDict(s="new")
    assert td.get(("n", *key)).data == "old"
    td.update({"n": lazy_stack([row] * 3)}, inplace=True)
    assert td["n"] is file
    assert td.get(("n", *key)).data == "new"
    file.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("same", [True, False, "mixed"])
def test_update_inplace_lazy_source_tensor_for_string_of_file(tmp_path, same):
    # #4182: a tensor for a string of the file raises the error of main, and
    # nothing is written
    file = TensorDict(x=torch.zeros(3), s="old", batch_size=[3])
    file = file.to_h5(tmp_path / "file.h5")
    td = TensorDict(n=file, batch_size=[3])
    rows = [
        TensorDict(x=torch.ones(()), s=torch.tensor(5 if same else i)) for i in range(3)
    ]
    if same == "mixed":
        # a tensor first, then a string
        rows[1]["s"] = "new"
    with pytest.raises(RuntimeError, match="Failed to update 's'") as info:
        td.update({"n": lazy_stack(rows)}, inplace=True)
    assert type(info.value).__name__ == "_InplaceWriteError"
    assert not file["x"].any() and file["s"] == "old"
    file.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_update_inplace_lazy_source_bad_shape_next_to_string(tmp_path):
    # #4182: an error leaves the string next to the file as it was
    td = _file_and_neighbors(tmp_path)
    n, file = td["n"], td["n", "file"]
    rows = [
        TensorDict(file=TensorDict(x=torch.ones(5)), x=torch.ones(3), name=f"{i}")
        for i in range(3)
    ]
    with pytest.raises(RuntimeError, match="shape"):
        td.update({"n": lazy_stack(rows)}, inplace=True)
    assert td["n"] is n
    assert type(n.get("name")) is NonTensorData and n["name"] == "old"
    assert not n["x"].any() and not file["x"].any()
    file.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("nested", [False, True])
def test_update_inplace_lazy_source_into_read_only_file(tmp_path, nested):
    # #4182: as from a dense source, but before anything else is written
    TensorDict(x=torch.zeros(3), batch_size=[3]).to_h5(tmp_path / "file.h5").close()
    file = PersistentTensorDict.from_h5(tmp_path / "file.h5")
    x = torch.zeros(3)
    td = TensorDict(n=TensorDict(x=x, file=file), batch_size=[3])
    td["n"].batch_size = [3]
    one = torch.ones(())
    row = TensorDict(x=one, file=TensorDict(x=one))
    if not nested:
        td, row = TensorDict(n=file, batch_size=[3]), row["file"]
    held = td["n"]
    with pytest.raises(OSError, match="no write intent"):
        td.update({"n": lazy_stack([row] * 3)}, inplace=True)
    assert td["n"] is held
    assert not x.any() and not file["x"].any()
    file.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_update_inplace_lazy_source_without_value_for_file(tmp_path):
    # #4182: these calls write the entries that they wrote before
    td = _file_and_neighbors(tmp_path)
    x, file = td["n", "x"], td["n", "file"]
    rows = [TensorDict(x=torch.ones(3)), TensorDict(), TensorDict(new=torch.ones(3))]
    td.update({"n": lazy_stack(rows)}, inplace=True)
    assert x[:, 0].tolist() == [1, 0, 0]
    assert not file["x"].any()
    # the file itself stays the entry
    td = TensorDict(n=file, batch_size=[3])
    rows = [TensorDict(x=torch.zeros(i)) for i in (3, 4, 5)]
    td.update({"n": lazy_stack(rows)}, inplace=True, keys_to_update=[("n", "y")])
    assert td["n"] is file
    file.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_update_inplace_file_rows_into_held_file(tmp_path):
    # #4182: the rows of the source can be files, also the rows of the
    # destination in another order
    old = _lazy_dest()
    old["x"] = torch.arange(6.0).view(2, 3)
    file = PersistentTensorDict.from_dict(old, filename=tmp_path / "file.h5")
    td = TensorDict(n=file, batch_size=[2, 3])
    td.update({"n": lazy_stack(file.unbind(0)[::-1])}, inplace=True)
    torch.testing.assert_close(file["x"], old["x"].flip(0))
    rows = [
        PersistentTensorDict.from_dict(row, filename=tmp_path / f"{i}.h5")
        for i, row in enumerate(_lazy_source("dim0").tensordicts)
    ]
    td.update({"n": lazy_stack(rows)}, inplace=True, keys_to_update=[("n", "x")])
    assert td["n"] is file
    torch.testing.assert_close(file["x"], _lazy_source("dim0")["x"])
    torch.testing.assert_close(file["n", "y"], old["n", "y"])
    for f in (file, *rows):
        f.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_update_inplace_shorter_lazy_source_into_held_file(tmp_path):
    # #4182, #4309: with another number of rows, inplace=True raises, as for
    # a TensorDict entry, and the file keeps its rows
    old = TensorDict(x=torch.zeros(3), batch_size=[3])
    file = PersistentTensorDict.from_dict(old, filename=tmp_path / "file.h5")
    td = TensorDict(n=file)
    source = lazy_stack([TensorDict(x=torch.ones(())) for _ in range(2)])
    with pytest.raises(RuntimeError, match="update was called with inplace=True"):
        td.update({"n": source}, inplace=True, update_batch_size=True)
    assert td["n"] is file
    assert file.batch_size == (3,)
    assert (file["x"] == 0).all()
    file.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_update_inplace_lazy_source_without_files_in_process(tmp_path):
    # #4182: a process that has made no file never looks for one in update(),
    # and unpickling a file counts as making one
    file = PersistentTensorDict.from_dict(
        TensorDict(x=torch.zeros(2), batch_size=[2]), filename=tmp_path / "file.h5"
    )
    with open(tmp_path / "file.pkl", "wb") as f:
        pickle.dump(file, f)
    file.close()
    code = """
import pickle, sys
import tensordict.base as base
import torch
from tensordict import TensorDict, lazy_stack

def looks_for_files(*args):
    raise AssertionError("update() looked for files")

base._update_held_files = looks_for_files
td = TensorDict(n=TensorDict(x=torch.zeros(2), batch_size=[2]))
td.update({"n": lazy_stack([TensorDict(x=torch.ones(())) for _ in range(2)])}, inplace=True)
print(base._FILES_OPENED, td["n", "x"].tolist())
with open(sys.argv[1], "rb") as f:
    file = pickle.load(f)
print(base._FILES_OPENED)
file.close()
"""
    # The child imports the tensordict that this test imports.
    package_root = str(Path(tensordict_persistent.__file__).parents[1])
    pythonpath = os.pathsep.join(
        filter(None, [package_root, os.environ.get("PYTHONPATH")])
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "file.pkl")],
        env={**os.environ, "PYTHONPATH": pythonpath},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["False [1.0, 1.0]", "True"]


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_inplace_read_only_raises(tmp_path):
    # from_h5 opens files read-only by default: the in-place methods raise
    # before they change anything. Writes such as zero_() raise h5py's error.
    td = TensorDict({"a": torch.full((3,), -1.0)}, batch_size=[3])
    td.to_h5(tmp_path / "file.h5").close()
    h5td = PersistentTensorDict.from_h5(tmp_path / "file.h5")
    match = (
        r"^Calling abs_\(\) on a tensordict stored in a file opened read-only "
        r"writes nothing\. Open the file with mode='r\+'"
    )
    with pytest.raises(RuntimeError, match=match):
        h5td.abs_()

    def iadd():
        nonlocal h5td
        h5td += 1

    for call in (
        lambda: h5td.mul_(2.0),
        iadd,
        lambda: h5td[0:2].add_(1.0),
        lambda: h5td[0:2].zero_(),
        # #2570: a lazy stack of rows of the file
        lambda: lazy_stack([h5td[0], h5td[1]]).add_(1.0),
        lambda: lazy_stack([h5td[0], h5td[1]]).zero_(),
        lambda: lazy_stack([h5td, h5td]).zero_(),
        # #2592: and for a lazy stack of rows held by a tensordict
        lambda: TensorDict({"s": lazy_stack([h5td[0], h5td[1]])}, [2]).add_(1.0),
        # #2775: and for the file held by a tensordict
        lambda: TensorDict({"f": h5td}, [3]).add_(1.0),
        lambda: TensorDict({"f": h5td}, [3]).update_({"f": {"a": torch.zeros(3)}}),
        lambda: h5td.update_({"a": torch.zeros(3)}),
        lambda: h5td.copy_(td.clone().zero_()),
    ):
        with pytest.raises(RuntimeError, match="opened read-only writes nothing"):
            call()
    assert (h5td["a"] == -1).all()
    # a dense leaf next to the file is left unchanged too
    holder = TensorDict({"f": h5td, "y": torch.zeros(3)}, [3])
    with pytest.raises(RuntimeError, match="opened read-only writes nothing"):
        holder.add_(1.0)
    assert (holder["y"] == 0).all()
    with pytest.raises(OSError):
        h5td.zero_()
    # #2570: zero_ on a lazy stack raises before it writes the writable
    # files, also in nested stacks
    nested = TensorDict({"a": torch.ones(3), "n": {"b": torch.ones(3)}}, [3])
    nested.to_h5(tmp_path / "nested.h5").close()
    read_only = PersistentTensorDict.from_h5(tmp_path / "nested.h5")
    writable = PersistentTensorDict.from_dict(nested, filename=tmp_path / "w.h5")
    stack = lazy_stack(
        [lazy_stack([writable, read_only]), lazy_stack([read_only, writable])]
    )
    with pytest.raises(RuntimeError, match=r"zero_\(\).*opened read-only"):
        stack.zero_()
    torch.testing.assert_close(writable.to_tensordict(), nested)
    assert (read_only["a"] == 1).all()
    assert (read_only["n", "b"] == 1).all()
    # masked_fill_ raises on the rows of the file too, as it did before
    mask = torch.tensor([True, False])
    for call in (
        lambda: h5td[0:2].masked_fill_(mask, 0.0),
        lambda: lazy_stack([h5td[0], h5td[1]]).masked_fill_(mask, 0.0),
    ):
        with pytest.raises(OSError):
            call()
    assert (h5td["a"] == -1).all()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("file_state", ["closed", "read_only"])
@pytest.mark.parametrize(
    "write,read_only_error",
    [
        (lambda td: td.__setitem__("new", torch.ones(2)), ValueError),
        (lambda td: td.__setitem__("x", torch.ones(2)), OSError),
        (lambda td: td.set(("n", "new"), torch.ones(2)), ValueError),
        (lambda td: td.set(("q", "r", "s"), torch.ones(2)), ValueError),
        (lambda td: td.update({"new": torch.ones(2)}), ValueError),
        # replacing an entry of a read-only file fails to delete the old one
        (lambda td: td.update({"x": torch.ones(2)}), KeyError),
        (lambda td: td.set("x", torch.ones(2), inplace=True), OSError),
    ],
    ids=[
        "setitem_new",
        "setitem",
        "set_nested_new",
        "set_nested_deep_new",
        "update_new",
        "update",
        "set_inplace",
    ],
)
def test_write_that_cannot_be_made_raises(tmp_path, file_state, write, read_only_error):
    # #2964: these writes went silently missing from the file
    path = tmp_path / "file.h5"
    td = TensorDict(x=torch.zeros(2), n=TensorDict(y=torch.zeros(2)), batch_size=[2])
    h5td = td.to_h5(path)
    h5td.close()
    if file_state == "read_only":
        h5td = PersistentTensorDict.from_h5(path)
    # h5py's error; a closed file rejects every write with a ValueError
    error = ValueError if file_state == "closed" else read_only_error
    with pytest.raises(error):
        write(h5td)
    h5td.close()
    h5td = PersistentTensorDict.from_h5(path)
    torch.testing.assert_close(h5td.to_tensordict(), td)
    h5td.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_write_rejected_dataset_kwargs_raises(tmp_path):
    # #2964: h5py rejects the chunks of a 2-element array, and the entry was
    # not written, without an error
    h5td = PersistentTensorDict(
        filename=tmp_path / "file.h5", batch_size=[], mode="w", chunks=(4,)
    )
    with pytest.raises(ValueError, match="Chunk shape"):
        h5td["x"] = torch.zeros(2)
    h5td.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_inplace_methods_keep_key_order(tmp_path):
    # lerp_ pairs the leaves of its operand with those of the file by key, also
    # when a nested key comes first
    td = TensorDict(
        nested=TensorDict(d=torch.zeros(4, 3), batch_size=[4]),
        a=torch.zeros(4, 2),
        batch_size=[4],
    )
    h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
    for data in (h5td, td._get_sub_tensordict(torch.tensor([0, 2]))):
        end = data.to_tensordict()
        end["a"] = torch.full_like(end["a"], 10.0)
        end["nested", "d"] = torch.full_like(end["nested", "d"], -10.0)
        assert data.lerp_(end, 1.0) is data
        assert (data["a"] == 10).all()
        assert (data["nested", "d"] == -10).all()


def _assert_nested_key_get_matches_chained_get(td):
    # a tuple key reads every group and leaf as chained indexing does; the
    # tuple keys are read first, as chained indexing fills the cache
    keys = [key for key in td.keys(True) if isinstance(key, tuple)]
    by_tuple = {key: (td.get(key), td[key]) for key in keys}
    for key in keys:
        chained_get, chained_getitem = td, td
        for subkey in key:
            chained_get = chained_get.get(subkey)
            chained_getitem = chained_getitem[subkey]
        for value, chained in zip(by_tuple[key], (chained_get, chained_getitem)):
            assert type(value) is type(chained), key
            if isinstance(value, torch.Tensor):
                assert (value == chained).all(), key
            elif not is_tensor_collection(value):
                assert value == chained, key
            else:
                assert value.batch_size == chained.batch_size, key
                assert value.names == chained.names, key
                assert set(value.keys(True)) == set(chained.keys(True)), key


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("reopen", [False, True])
@pytest.mark.parametrize("source", ["tensordict", "dict"])
def test_nested_key_get_matches_chained_get(tmp_path, source, reopen):
    # #3410: a tuple key gave a nested group, and a non-tensor in it, the batch
    # size of the root instead of the one chained indexing gives it
    if source == "tensordict":
        k = TensorDict(x=torch.zeros(3, 2, 4, 5), batch_size=[3, 2, 4])
        m = TensorDict(k=k, s=NonTensorData("a", batch_size=[3, 2]), batch_size=[3, 2])
        data = TensorDict(
            n=TensorDict(m=m, batch_size=[3]), w=torch.ones(3), batch_size=[3]
        )
        data.names = ["b"]
    else:
        data = {"n": {"m": {"k": torch.ones(3, 2, 4), "q": torch.zeros(3, 2)}}}
        data["w"] = torch.ones(3)
    td = PersistentTensorDict.from_dict(data, filename=tmp_path / "file.h5")
    if reopen:
        td.close()
        td = PersistentTensorDict.from_h5(tmp_path / "file.h5")
    _assert_nested_key_get_matches_chained_get(td)
    if source == "tensordict" and not reopen:
        assert td.get(("n", "m", "k")).batch_size == (3, 2, 4)
        assert td["n", "m"].names == ["b", None]
        assert td.get(("n", "m", "s")).batch_size == (3, 2)


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_from_dict_stores_nested_batch_sizes_of_result(tmp_path):
    # #3410: from_dict of a dict cached its nested groups at the root with the
    # root's batch size, and stored that size, so from_h5 warned that the
    # stored batch sizes differ from the ones it returns
    data = {"n": {"m": {"k": torch.ones(3, 2, 4), "q": torch.zeros(3, 2)}}}
    data["n"]["z"] = torch.zeros(3, 9)
    data["w"] = torch.ones(3)
    td = PersistentTensorDict.from_dict(data, filename=tmp_path / "file.h5")
    fresh = td.to_tensordict()
    td.close()
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        td = PersistentTensorDict.from_h5(tmp_path / "file.h5")
    reopened = td.to_tensordict()
    for key in fresh.keys(True):
        if is_tensor_collection(fresh.get(key)):
            assert reopened.get(key).batch_size == fresh.get(key).batch_size, key
    assert reopened["n", "m"].batch_size == (3, 2)


def _h5_with_nested(tmp_path):
    td = TensorDict(
        a=torch.arange(12.0).view(4, 3),
        nested=TensorDict(b=torch.zeros(4, 3, 2), batch_size=[4, 3]),
        batch_size=[4, 3],
    )
    return PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_to_device_is_lazy(tmp_path, monkeypatch):
    # to(device) returns a PersistentTensorDict on the file, without reading it;
    # a dtype gives a TensorDict copy
    h5td = _h5_with_nested(tmp_path)

    def no_read(*args, **kwargs):
        raise AssertionError("the file was read")

    monkeypatch.setattr(type(h5td._backend), "read_full", staticmethod(no_read))
    monkeypatch.setattr(type(h5td._backend), "read_at", staticmethod(no_read))
    meta = h5td.to("meta")
    assert type(meta) is PersistentTensorDict and meta is not h5td
    assert meta.device == torch.device("meta")
    assert meta.batch_size == h5td.batch_size
    assert meta.to("meta") is meta
    meta_bs = h5td.to("meta", batch_size=[4])
    assert type(meta_bs) is PersistentTensorDict and meta_bs.batch_size == (4,)
    assert h5td.batch_size == (4, 3)
    monkeypatch.undo()
    assert meta["nested"].device == torch.device("meta")
    assert meta["a"].device == torch.device("meta")
    assert meta["nested", "b"].device == torch.device("meta")
    double = h5td.to(torch.float64)
    assert type(double) is TensorDict
    assert double["a"].dtype == torch.float64
    assert (double["a"] == h5td["a"]).all()
    # batch size alone: in place
    assert h5td.to(batch_size=[4]) is h5td
    assert h5td.batch_size == (4,)
    h5td.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_to_raises(tmp_path):
    h5td = _h5_with_nested(tmp_path)
    with pytest.raises(
        TypeError, match=r"Cannot use inplace=True with PersistentTensorDict.to\(\)"
    ):
        h5td.to(torch.float64, inplace=True)
    with pytest.raises(
        RuntimeError, match="Cannot use non_blocking_pin=True PersistentTensorDict"
    ):
        h5td.to("cpu", non_blocking_pin=True)
    h5td.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_to_memory_format(tmp_path):
    td = TensorDict(a=torch.arange(120.0).view(2, 3, 4, 5), batch_size=[2])
    h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
    # without a dtype too, a dense copy takes the memory format
    out = h5td.to(memory_format=torch.channels_last)
    assert type(out) is TensorDict
    assert out["a"].is_contiguous(memory_format=torch.channels_last)
    assert (out["a"] == td["a"]).all()
    meta = h5td.to("meta", memory_format=torch.channels_last)
    assert type(meta) is TensorDict and meta.device == torch.device("meta")
    assert meta["a"].is_contiguous(memory_format=torch.channels_last)
    # with a dtype, the dense copy takes the memory format
    out = h5td.to(torch.float64, memory_format=torch.channels_last)
    assert type(out) is TensorDict
    assert out["a"].is_contiguous(memory_format=torch.channels_last)
    assert (out["a"] == td["a"]).all()
    h5td.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_to_context_manager(tmp_path):
    h5td = _h5_with_nested(tmp_path)
    # the dense copy is written back to the file on exit, as on TensorDict
    # in place: no dataset is replaced, so nothing warns
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with h5td.to(torch.float64) as td64:
            assert type(td64) is TensorDict
            td64["a"] += 1
            td64["new"] = torch.ones(4, 3)
    assert h5td["a"].dtype == torch.float32
    assert (h5td["a"] == torch.arange(12.0).view(4, 3) + 1).all()
    assert (h5td["new"] == 1).all()
    # the device-only copy and the file itself write to the file in the block,
    # so nothing is written back
    with h5td.to("meta") as meta:
        assert meta.device == torch.device("meta")
    # a copy on meta holds no data to write back
    with h5td.to("meta", torch.float64) as meta:
        assert type(meta) is TensorDict
        meta["a"] += 1
    assert (h5td["a"] == torch.arange(12.0).view(4, 3) + 1).all()
    with h5td.to(batch_size=[4, 3]) as same:
        assert same is h5td
        same["a"] = same["a"] + 2
    assert (h5td["a"] == torch.arange(12.0).view(4, 3) + 3).all()
    h5td.close()
    # a file opened read-only raises at the end of the block, unchanged
    h5td = PersistentTensorDict.from_h5(tmp_path / "file.h5")
    with pytest.raises(
        RuntimeError,
        match=r"^Calling to\(\) on a tensordict stored in a file opened read-only",
    ):
        with h5td.to(torch.float64) as td64:
            td64["a"] += 1
    assert (h5td["a"] == torch.arange(12.0).view(4, 3) + 3).all()
    h5td.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_to_context_manager_writes_in_place(tmp_path, monkeypatch):
    # the write-back reads nothing and keeps the layout of the datasets, also
    # for a file reopened without its creation arguments
    td = TensorDict(
        a=torch.arange(4.0),
        nested=TensorDict(b=torch.zeros(4), batch_size=[4]),
        batch_size=[4],
    )
    PersistentTensorDict.from_dict(
        td, filename=tmp_path / "file.h5", compression="gzip"
    ).close()
    h5td = PersistentTensorDict.from_h5(tmp_path / "file.h5", mode="r+")
    reads = []
    getitem = h5py.Dataset.__getitem__

    def counting_getitem(self, *args, **kwargs):
        reads.append(self.name)
        return getitem(self, *args, **kwargs)

    with h5td.to(torch.float64) as td64:
        td64["a"] += 1
        td64["nested", "c"] = torch.ones(4)
        monkeypatch.setattr(h5py.Dataset, "__getitem__", counting_getitem)
    monkeypatch.undo()
    assert reads == []
    assert h5td.file["a"].compression == "gzip"
    assert h5td.file["nested/b"].compression == "gzip"
    assert h5td["a"].dtype == torch.float32
    assert (h5td["a"] == torch.arange(4.0) + 1).all()
    assert (h5td["nested", "c"] == 1).all()
    # an entry whose shape the block changes replaces its dataset
    with (
        pytest.warns(UserWarning, match="Replacing an array"),
        h5td.to(torch.float64) as td64,
    ):
        td64["nested", "b"] = torch.ones(4, 2)
    assert (h5td["nested", "b"] == torch.ones(4, 2)).all()
    h5td.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_to_context_manager_changes_entry_type(tmp_path):
    # as on a TensorDict, a group that the block replaces with a tensor is
    # replaced, and a tensor replaced with a tensordict raises
    td = TensorDict(
        a=torch.arange(4.0),
        nested=TensorDict(b=torch.zeros(4), batch_size=[4]),
        batch_size=[4],
    )
    h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
    with h5td.to(torch.float64) as td64:
        td64["nested"] = torch.ones(4)
    assert set(h5td.keys(True, True)) == {"a", "nested"}
    assert (h5td["nested"] == 1).all()
    with pytest.raises(RuntimeError, match="cannot set a tensor collection"):
        with h5td.to(torch.float64) as td64:
            td64["a"] = TensorDict(c=torch.ones(4), batch_size=[4])
    assert set(h5td.keys(True, True)) == {"a", "nested"}
    assert (h5td["a"] == torch.arange(4.0)).all()
    h5td.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("dest", ["meta", "cpu", torch.float64])
def test_to_context_manager_tensorclass(tmp_path, dest):
    # a tensorclass over a file writes back as the file does
    class H5Data(TensorClass):
        a: torch.Tensor

    td = TensorDict(a=torch.arange(4.0), batch_size=[4])
    h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
    tc = H5Data.from_tensordict(h5td)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with tc.to(dest) as out:
            assert type(out) is H5Data
            if dest is torch.float64:
                out.a += 1
    assert h5td["a"].dtype == torch.float32
    assert (h5td["a"] == torch.arange(4.0) + (dest is torch.float64)).all()
    h5td.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_from_h5_auto_batch_size(tmp_path):
    TensorDict(a=torch.zeros(4, 3), batch_size=[4, 3]).to_h5(tmp_path / "f.h5").close()
    h5td = PersistentTensorDict.from_h5(
        tmp_path / "f.h5", auto_batch_size=True, batch_dims=1
    )
    assert type(h5td) is PersistentTensorDict
    assert h5td.batch_size == (4,)
    h5td.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_batch_size_change_pads_and_cuts_names(tmp_path):
    # #3413: a new batch size kept the names as they were, fewer or more than
    # the batch dims, where TensorDict pads them with None or cuts them
    td = TensorDict(a=torch.zeros(2, 3, 4), batch_size=[2], names=["t"])
    td.to_h5(tmp_path / "f.h5").close()
    h5td = PersistentTensorDict.from_h5(tmp_path / "f.h5", batch_size=[2])
    h5td.names = ["t"]
    h5td.auto_batch_size_()
    assert h5td.batch_size == (2, 3, 4)
    assert h5td.names == td.clone().auto_batch_size_().names == ["t", None, None]
    h5td.batch_size = [2, 3]
    assert h5td.names == ["t", None]
    h5td.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_from_dict_batch_dims(tmp_path):
    h5td = PersistentTensorDict.from_dict(
        {"a": torch.zeros(4, 3)}, filename=tmp_path / "f.h5", batch_dims=1
    )
    assert h5td.batch_size == (4,)
    h5td.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("keys_to_update", [None, ["a"]])
def test_update_from_h5_reads(tmp_path, monkeypatch, keys_to_update):
    # update_ from an h5 file reads it as often as a TensorDict destination does
    td = TensorDict(
        {"a": torch.ones(3), "nested": {"b": torch.ones(3, 2)}}, batch_size=[3]
    )
    source = PersistentTensorDict.from_dict(td, filename=tmp_path / "src.h5")
    dest = PersistentTensorDict.from_dict(td * 0, filename=tmp_path / "dest.h5")
    reads = []
    read_full = source._backend.read_full

    def counting_read_full(node):
        reads.append(node.file.filename)
        return read_full(node)

    monkeypatch.setattr(
        type(source._backend), "read_full", staticmethod(counting_read_full)
    )
    (td * 0).update_(source, keys_to_update=keys_to_update)
    expected = reads.count(source.file.filename)
    assert expected
    reads.clear()
    dest.update_(source, keys_to_update=keys_to_update)
    assert reads.count(source.file.filename) == expected
    assert (dest["a"] == 1).all()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_fill_zero_empty(tmp_path):
    # fill_ and zero_ of a file with batch size [0]
    td = TensorDict({"a": torch.ones(0, 3), "n": {"b": torch.ones(0)}}, [0])
    h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
    assert h5td.fill_("a", 2.0) is h5td
    assert h5td.fill_("n", 1.0) is h5td
    assert h5td.zero_() is h5td
    assert h5td["a"].shape == (0, 3)


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_fill_zero_masked_fill_no_read(tmp_path, monkeypatch):
    # fill_, zero_, masked_fill_ and detach_ write to the file without reading it
    td = TensorDict(
        {"a": torch.ones(3, 2), "nested": {"b": torch.ones(3, 2, 4)}}, batch_size=[3]
    )
    h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")

    def no_read(*args, **kwargs):
        raise AssertionError("the file was read")

    backend = type(h5td._backend)
    with monkeypatch.context() as patch:
        patch.setattr(backend, "read_full", no_read)
        patch.setattr(backend, "read_at", no_read)
        assert h5td.detach_() is h5td
        mask = torch.tensor([True, False, True])
        for dest in (h5td, td):
            assert dest.fill_("a", 2.0) is dest
            assert dest.fill_("nested", 3.0) is dest
            assert dest.masked_fill_(mask, -1.0) is dest
    torch.testing.assert_close(h5td.to_tensordict(), td)
    with monkeypatch.context() as patch:
        patch.setattr(backend, "read_full", no_read)
        patch.setattr(backend, "read_at", no_read)
        # #2570: so does zero_ on a lazy stack of the file and a dense member
        stack = lazy_stack([h5td, td.clone()])
        assert stack.zero_() is stack
        # #2592: and on a tensordict that holds the stack
        holder = TensorDict({"n": {"s": stack}}, batch_size=[2])
        assert holder.zero_() is holder
        assert h5td.zero_() is h5td
    h5td.close()
    reopened = PersistentTensorDict.from_h5(tmp_path / "file.h5")
    torch.testing.assert_close(reopened.to_tensordict(), td.zero_())
    reopened.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_fill_write_blocks(tmp_path, monkeypatch):
    # fill_ writes a dataset in blocks of rows, a 0-d dataset at once, and
    # nothing into an empty dataset
    monkeypatch.setattr(tensordict_persistent, "_WRITE_FULL_BLOCK_BYTES", 100)
    td = TensorDict(
        {
            "a": torch.zeros(7, 3, dtype=torch.int64),
            "big": torch.zeros(2, 40),
            "s": 0.0,
            "empty": torch.zeros(0, 3),
        },
        batch_size=[],
    )
    h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
    for key in td.keys():
        assert h5td.fill_(key, 2.5) is h5td
        td.fill_(key, 2.5)
    torch.testing.assert_close(h5td.to_tensordict(), td)
    assert h5td.zero_() is h5td
    torch.testing.assert_close(h5td.to_tensordict(), td.zero_())
    # a value that is not a scalar is broadcast into the whole dataset, as
    # before, also when it is larger than one block
    value = torch.arange(21).view(7, 3)
    assert h5td.fill_("a", value) is h5td
    assert (h5td["a"] == value).all()
    assert h5td.fill_("a", torch.arange(3)) is h5td
    assert (h5td["a"] == torch.arange(3)).all()
    with pytest.raises(TypeError, match="Can't broadcast"):
        h5td.fill_("a", torch.arange(7))
    # the value is cast as h5py casts it: a complex value raises for a real
    # dataset, even an empty one
    for key in ("a", "empty"):
        with pytest.raises(TypeError, match="complex"):
            h5td.fill_(key, 1 + 2j)


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_dataset_kwargs(tmpdir):
    filename = Path(tmpdir) / "file.h5"
    td = PersistentTensorDict(
        filename=filename, batch_size=[3], mode="w", compression="gzip"
    )
    assert not hasattr(td, "kwargs")
    assert td._dataset_kwargs == {"compression": "gzip"}
    td["a"] = torch.zeros(3)
    td["b", "c"] = torch.zeros(3, 2)
    assert td.file["b/c"].compression == "gzip"
    td.close()
    td = PersistentTensorDict(
        filename=filename, batch_size=[3], mode="r", compression="gzip"
    )
    # pickles made with TensorDict 0.14 store the dataset options under "kwargs"
    state = td.__getstate__()
    state["kwargs"] = state.pop("_dataset_kwargs")
    loaded = PersistentTensorDict.__new__(PersistentTensorDict)
    loaded.__setstate__(state)
    assert "kwargs" not in vars(loaded)
    assert loaded._dataset_kwargs == {"compression": "gzip"}
    assert (loaded["b", "c"] == 0).all()
    td.close()
    loaded.close()


def _state_0_13(td):
    """The state of ``td`` as TensorDict 0.13 pickled it."""
    state = td.__getstate__()
    kwargs = state.pop("_dataset_kwargs")
    # a nested tensordict did not get the options of its file
    state["kwargs"] = kwargs if state["group_name"] == "/" else {}
    # 0.13 and earlier had only the h5 backend, and named none
    for name in (
        "_backend",
        "backend",
        "_non_tensor_as_stack",
        "_nested_parent",
        "_last_op",
        "_cache",
    ):
        del state[name]
    return state


class _Pickler013(pickle.Pickler):
    """Pickles each h5 tensordict, also a nested one, as TensorDict 0.13 did."""

    def reducer_override(self, obj):
        if not isinstance(obj, PersistentTensorDict):
            return NotImplemented
        return object.__new__, (type(obj),), _state_0_13(obj)


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("mode", ["r", "r+"])
def test_pickle_from_before_0_14(tmp_path, mode):
    # #4440: the h5 pickles of TensorDict 0.1.1 to 0.13.0 raised
    # KeyError: '_backend'. Nothing but the load holds the file.
    path = tmp_path / "x.h5"
    source = TensorDict(a=torch.arange(3), n=TensorDict(b=torch.ones(3)))
    PersistentTensorDict.from_dict(source, path).close()
    td = PersistentTensorDict(
        filename=path, mode=mode, batch_size=[3], compression="gzip"
    )
    td["n"]  # the nested tensordicts that were read are pickled too
    payload = io.BytesIO()
    _Pickler013(payload).dump({"step": 1, "data": td})
    td.close()
    loaded = pickle.loads(payload.getvalue())["data"]
    assert loaded.mode == mode
    assert loaded.batch_size == loaded["n"].batch_size == (3,)
    assert loaded["a"].tolist() == [0, 1, 2]
    assert loaded["n", "b"].tolist() == loaded["n"]["b"].tolist() == [1.0] * 3
    if mode == "r+":
        loaded["a"] = torch.zeros(3, dtype=torch.int64)
        loaded["n"]["b"] = torch.zeros(3)
        loaded["n", "c"] = torch.zeros(3)
        loaded["d"] = torch.zeros(3)
        assert loaded.file["d"].compression == "gzip"
        # a new pickle has the state of this release
        payload = pickle.dumps(loaded)
        loaded.close()
        loaded = pickle.loads(payload)
        assert (loaded.to_tensordict() == 0).all()
    loaded.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_pickle_from_before_0_14_locking(tmp_path):
    # #4440: the file is opened with the LOCKING of the class, as 0.13 did
    class Unlocked(PersistentTensorDict):
        LOCKING = False

    td = Unlocked(filename=tmp_path / "x.h5", mode="w", batch_size=[3])
    td["a"] = torch.ones(3)
    td.close()
    td = Unlocked(filename=tmp_path / "x.h5", batch_size=[3])
    loaded = Unlocked.__new__(Unlocked)
    loaded.__setstate__(_state_0_13(td))
    assert loaded._backend.locking is False
    assert (loaded["a"] == 1).all()
    td.close()
    loaded.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_pickle_locked_after_nested_access(tmp_path):
    # gh-2920: locking after reading a nested view left a weakref in the
    # pickled state
    td = PersistentTensorDict.from_dict(
        TensorDict({"a": torch.randn(3), ("b", "c"): torch.randn(3)}, batch_size=[3]),
        filename=tmp_path / "x.h5",
    )
    td["b"]
    td.lock_()
    loaded = pickle.loads(pickle.dumps(td))
    assert loaded.is_locked
    assert loaded["b"].is_locked
    assert (loaded["b", "c"] == td["b", "c"]).all()
    td.close()
    loaded.close()


def _h5_nested_pickled_and_closed(path, mode):
    """The pickle of a tensordict over a file with nested entries, read with ``mode`` and closed."""
    td = PersistentTensorDict(filename=path, mode="w", batch_size=[3])
    td["a"] = torch.arange(3.0)
    td["n", "b"] = torch.ones(3, 2)
    td["n", "m", "c"] = torch.zeros(3)
    if mode != "w":
        td.close()
        td = PersistentTensorDict(filename=path, mode=mode, batch_size=[3])
    # the root caches the nested tensordicts that were read
    td["n"]["m"]
    payload = pickle.dumps(td)
    td.close()
    return payload


def _h5_sums(path):
    with h5py.File(path, "r") as file:
        return {key: float(file[key][()].sum()) for key in ("a", "n/b", "n/m/c")}


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("mode", ["a", "r+"])
def test_pickle_nested_loads_after_close(tmp_path, mode):
    # #3678: the cached nested tensordicts reopened the file read-only before
    # the root did, and HDF5 then refused to open it for writing. Nothing
    # holds this file when the load runs: an open copy would hide the error.
    path = tmp_path / "x.h5"
    payload = _h5_nested_pickled_and_closed(path, mode)
    loaded = pickle.loads(payload)
    assert loaded.mode == mode
    assert set(loaded.keys(True, True)) == {"a", ("n", "b"), ("n", "m", "c")}
    assert (loaded["n", "b"] == 1).all()
    # as before pickling, the nested tensordicts are groups of the root's file
    assert loaded["n"].file.file.mode == loaded["n"]["m"].file.file.mode == "r+"
    assert loaded["n"].batch_size == loaded["n"]["m"].batch_size == (3,)
    # writes through the root and through the nested tensordicts reach the file
    loaded.set_("a", torch.full((3,), 2.0))
    loaded.set_(("n", "b"), torch.full((3, 2), 3.0))
    loaded["n"]["m"].set_("c", torch.full((3,), 4.0))
    loaded["n"]["d"] = torch.full((3,), 5.0)
    assert (loaded["n", "d"] == 5).all()
    loaded.close()
    assert _h5_sums(path) == {"a": 6.0, "n/b": 18.0, "n/m/c": 12.0}


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_pickle_nested_loads_moved_group(tmp_path):
    # #3678: a cached nested tensordict follows its group when the group is
    # moved in the file. The copy holds that group, as before pickling, and
    # not the group that is now at the key it was cached under.
    path = tmp_path / "x.h5"
    td = PersistentTensorDict(filename=path, mode="a", batch_size=[3])
    td["n", "b"] = torch.ones(3, 2)
    td["k", "e"] = torch.zeros(3)
    td["n"]
    td.file.move("n", "tmp")
    td.file.move("k", "n")
    td.file.move("tmp", "k")
    assert td._nested_tensordicts[("n",)].file.name == "/k"
    payload = pickle.dumps(td)
    td.close()
    loaded = pickle.loads(payload)
    nested = loaded._nested_tensordicts[("n",)]
    assert nested.file.name == "/k"
    assert list(nested.keys()) == ["b"]
    nested.set_("b", torch.full((3, 2), 3.0))
    loaded.close()
    with h5py.File(path, "r") as file:
        assert file["k/b"][()].sum() == 18
        assert file["n/e"][()].sum() == 0


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_pickle_nested_load_fails_as_before(tmp_path):
    # #3678: when the nested tensordicts are not what keeps the file from
    # opening, the load raises what it raised before, and holds no file after
    path = tmp_path / "x.h5"
    payload = _h5_nested_pickled_and_closed(path, "a")
    with h5py.File(path, "r"):
        with pytest.raises(OSError, match="already open") as info:
            pickle.loads(payload)
        assert type(info.value) is OSError
        del info
    # with a handle left, the file could not be opened for writing
    loaded = pickle.loads(payload)
    loaded.set_(("n", "b"), torch.full((3, 2), 3.0))
    loaded.close()
    assert _h5_sums(path) == {"a": 3.0, "n/b": 18.0, "n/m/c": 0.0}


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_pickle_nested_unchanged_modes(tmp_path):
    # #3678: pins the loads that the fix leaves alone
    # mode="r": the copy and its nested tensordicts are read-only
    loaded = pickle.loads(_h5_nested_pickled_and_closed(tmp_path / "r.h5", "r"))
    nested = [loaded["n"], loaded["n"]["m"]]
    assert loaded.mode == loaded.file.mode == "r"
    assert [td.file.file.mode for td in nested] == ["r", "r"]
    assert (loaded["n", "m", "c"] == 0).all()
    loaded.close()
    for td in nested:
        td.file.file.close()
    # mode="w": the load raises, and the file keeps its entries
    path = tmp_path / "w.h5"
    payload = _h5_nested_pickled_and_closed(path, "w")
    with pytest.raises(OSError, match="already open"):
        pickle.loads(payload)
    assert _h5_sums(path) == {"a": 3.0, "n/b": 6.0, "n/m/c": 0.0}


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_pickle_nested_external_link_fails_as_before(tmp_path):
    # #3678: a cached nested tensordict behind an external link holds another
    # file, and the load raises as before
    path, ext = tmp_path / "x.h5", tmp_path / "ext.h5"
    with h5py.File(ext, "w") as file:
        file.create_dataset("g/v", data=np.ones((3, 4)))
    td = PersistentTensorDict(filename=path, mode="w", batch_size=[3])
    td["n", "b"] = torch.ones(3, 2)
    td.close()
    with h5py.File(path, "a") as file:
        file["e"] = h5py.ExternalLink(str(ext), "/g")
    td = PersistentTensorDict(filename=path, mode="a", batch_size=[3])
    td["e"]
    td["n"]
    payload = pickle.dumps(td)
    linked = td._nested_tensordicts[("e",)].file.file
    assert Path(linked.filename) == ext
    td.close()
    linked.close()
    with pytest.raises(OSError, match="already open") as info:
        pickle.loads(payload)
    assert type(info.value) is OSError


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_pickle_nested_missing_group_fails_as_before(tmp_path):
    # #3678: the root's group was deleted after the pickle: the load raises
    # the error of the first open, and not the KeyError of the second one
    path = tmp_path / "x.h5"
    file = h5py.File(path, "a")
    td = PersistentTensorDict(group=file.create_group("g"), batch_size=[3], mode="a")
    td["n", "b"] = torch.ones(3, 2)
    td["n"]
    file.move("/g/n", "/out")
    payload = pickle.dumps(td)
    del file["g"]
    file.close()
    with pytest.raises(OSError, match="already open") as info:
        pickle.loads(payload)
    assert type(info.value) is OSError
    assert info.value.__context__ is None


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize(
    "shallow_copy",
    [
        lambda td: td.to("cpu"),
        lambda td: td.copy(),
        lambda td: td.clone(recurse=False),
    ],
    ids=["to", "copy", "clone"],
)
def test_pickle_nested_shallow_copy(tmp_path, shallow_copy):
    # #4012: a shallow copy of an unpickled tensordict read and wrote its nested
    # tensordicts at the root of the file
    path = tmp_path / "x.h5"
    source = TensorDict(
        a=torch.zeros(3),
        n=TensorDict(a=torch.ones(3), m=TensorDict(a=torch.full((3,), 2.0))),
    )
    td = PersistentTensorDict.from_dict(source, filename=path)
    td["n"]["m"]  # the nested tensordicts that were read are pickled too
    for copy in (
        shallow_copy(pickle.loads(pickle.dumps(td))),
        shallow_copy(shallow_copy(pickle.loads(pickle.dumps(td)))),
    ):
        assert copy["a"].tolist() == [0.0] * 3
        assert copy["n"]["a"].tolist() == copy["n", "a"].tolist() == [1.0] * 3
        assert copy["n"]["m"]["a"].tolist() == [2.0] * 3
    # a nested tensordict that is pickled on its own
    nested = shallow_copy(pickle.loads(pickle.dumps(td["n"])))
    assert nested["a"].tolist() == [1.0] * 3
    assert nested["m"]["a"].tolist() == [2.0] * 3
    # writes reach the group of the nested tensordict
    copy["n"].set_("a", torch.full((3,), 3.0))
    nested["m"].set_("a", torch.full((3,), 4.0))
    assert td["a"].tolist() == [0.0] * 3
    assert td["n", "a"].tolist() == [3.0] * 3
    assert td["n", "m", "a"].tolist() == [4.0] * 3


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_vmap_raises(tmp_path):
    td = PersistentTensorDict.from_dict(
        TensorDict(a=torch.zeros(3, 4), batch_size=[3]), filename=tmp_path / "x.h5"
    )
    with pytest.raises(RuntimeError, match="cannot be used with vmap"):
        torch.vmap(lambda x: x)(td)
    # A function that returns it used to give None, or an entry holding None
    with pytest.raises(RuntimeError, match="cannot be used with vmap"):
        torch.vmap(lambda x: td)(torch.zeros(2))
    with pytest.raises(RuntimeError, match="cannot be used with vmap"):
        torch.vmap(lambda x: TensorDict(h=td))(torch.zeros(2))
    td.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("value", [[], np.array([]), torch.zeros(0)])
@pytest.mark.parametrize("call", ["set_at_", "set", "setitem", "set_"])
@pytest.mark.parametrize("index", [0, (0,), -1])
def test_set_empty_value_into_element_raises(tmp_path, value, call, index):
    # #3923: h5py wrote a garbage number for an empty value into one element;
    # it raises as for a value of another wrong size, and the file is kept
    path = tmp_path / "file.h5"
    with h5py.File(path, "w") as f:
        f["x"] = np.arange(3.0)
        f["y"] = np.arange(6.0).reshape(3, 2)
    td = PersistentTensorDict.from_h5(path, mode="r+")
    try:
        for key, val in (("x", value), ("y", torch.zeros(0, 2))):
            with pytest.raises(TypeError, match="Can't broadcast"):
                if call == "set_at_":
                    td.set_at_(key, val, index)
                elif call == "set":
                    td[index].set(key, val, inplace=True)
                elif call == "setitem":
                    sub = td[index]
                    sub[key] = val
                else:
                    td[index].set_(key, val)
        assert td["x"].tolist() == [0.0, 1.0, 2.0]
        assert td["y"].tolist() == [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]
        # an empty value into an empty selection writes nothing, as before
        td.set_at_("x", [], slice(0, 0))
        td.set_at_("y", torch.zeros(0, 2), slice(1, 1))
        assert td["x"].tolist() == [0.0, 1.0, 2.0]
        assert td["y"].tolist() == [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]
    finally:
        td.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_set_empty_value_into_string_element_raises(tmp_path):
    # #3923: h5py crashed the process for an empty value into one element of
    # a string dataset; the writes run in a child, so that a crash fails only
    # this test
    code = """
import sys, h5py, numpy as np
from tensordict import PersistentTensorDict
path = sys.argv[1]
with h5py.File(path, "w") as f:
    f["names"] = np.array(["ann", "bob", "cy"], dtype=h5py.string_dtype())
    f["x"] = np.zeros(3)
td = PersistentTensorDict.from_h5(path, mode="r+")
for call in (
    lambda: td.set_at_("names", [], 0),
    lambda: td.set_at_("names", [], (0,)),
    lambda: td[0].set("names", [], inplace=True),
    lambda: td[0].set_("names", []),
):
    try:
        call()
    except TypeError as err:
        print(err)
td.set_at_("names", "", 1)
td.close()
with h5py.File(path, "r") as f:
    print([s.decode() for s in f["names"][()]])
"""
    # The child imports the tensordict that this test imports.
    package_root = str(Path(tensordict_persistent.__file__).parents[1])
    pythonpath = os.pathsep.join(
        filter(None, [package_root, os.environ.get("PYTHONPATH")])
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "file.h5")],
        env={**os.environ, "PYTHONPATH": pythonpath},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "Can't broadcast (0,) -> ()",
        "Can't broadcast (0,) -> ()",
        "Can't broadcast (0,) -> ()",
        "Can't broadcast (0,) -> ()",
        "['ann', '', 'cy']",
    ]


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("key", ["n", ("n", "m")])
@pytest.mark.parametrize("keep_root", [True, False])
def test_close_nested(tmp_path, key, keep_root):
    # #4136: close() of a nested tensordict raised an AttributeError and left
    # the file open
    path = tmp_path / "x.h5"
    TensorDict(n=TensorDict(m=TensorDict(x=torch.ones(2)))).to_h5(path).close()
    root = PersistentTensorDict.from_h5(path, batch_size=[])
    nested, tds = root[key], [root, root["n"]]
    if not keep_root:
        del root, tds[0]
    nested.close()
    for td in (nested, *tds):
        assert not td.file
        # closing a closed file does nothing
        td.close()
    # raises if the file is still open for reading
    root = PersistentTensorDict.from_h5(path, mode="r+", batch_size=[])
    nested = root[key]
    root.close()
    nested.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("save", ["to_h5", "nested", "clone"])
def test_save_over_source_after_close_keeps_file(tmp_path, save):
    # #4446: the file was emptied, and then the save raised the same error
    path = tmp_path / "data.h5"
    TensorDict(a=torch.arange(3), batch_size=[3]).to_h5(path).close()
    td = PersistentTensorDict.from_h5(path)
    with pytest.raises(OSError):  # HDF5 refuses to empty an open file
        td.to_h5(path)
    td.close()
    with pytest.raises((KeyError, ValueError)):
        if save == "to_h5":
            td.to_h5(str(path))
        elif save == "nested":
            TensorDict(x=td, batch_size=[3]).to_h5(path)
        else:
            td.clone(newfile=path)
    td = PersistentTensorDict.from_h5(path)
    assert td["a"].tolist() == [0, 1, 2]
    copy = td.to_tensordict()
    td.close()
    assert copy.to_h5(path)["a"].tolist() == [0, 1, 2]


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_close_runs_close_of_file_subclass(tmp_path):
    # #4136: close() of the tensordict of a whole file still calls the close()
    # of the object that it was given
    closed = []

    class File(h5py.File):
        def close(self):
            closed.append(True)
            super().close()

    td = PersistentTensorDict(group=File(tmp_path / "x.h5", "w"), batch_size=[])
    td.close()
    assert closed
    assert not td.file


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("locked", [False, True])
@pytest.mark.parametrize("kind", ["file", "params", "nested", "stack"])
def test_gather_out_file(tmp_path, kind, locked):
    # #4155: a file reads its entries as copies, and the result was written
    # into the copies only: the file kept its old values
    def case(tag, offset):
        return TensorDict(
            a=torch.arange(3.0) + offset,
            n=TensorDict(b=torch.arange(3) + offset, batch_size=[3]),
            s=NonTensorStack(*[f"{tag}{i}" for i in range(3)]),
            batch_size=[3],
        )

    td, old = case("new", 0), case("old", 7)
    if kind == "stack":
        del td["s"], old["s"]
        files = [row.to_h5(tmp_path / f"{i}.h5") for i, row in enumerate(old)]
        file = out = lazy_stack(files)
    else:
        files = [old.to_h5(tmp_path / "file.h5")]
        file = out = files[0]
    if kind == "params":
        out = TensorDictParams(file, no_convert=True)
    elif kind == "nested":
        td = TensorDict(a=td["a"], m=td, batch_size=[3])
        out = TensorDict(a=old["a"], m=file, batch_size=[3])
    if locked:
        out.lock_()
    try:
        assert torch.gather(td, 0, torch.tensor([2, 0, 1]), out=out) is out
        if kind == "nested":
            assert out["a"].tolist() == [2.0, 0.0, 1.0]
        assert file["a"].tolist() == [2.0, 0.0, 1.0]
        assert file["n", "b"].tolist() == [2, 0, 1]
        if kind != "stack":
            assert file.get("s").tolist() == ["new2", "new0", "new1"]
    finally:
        for file in files:
            file.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_gather_out_view_of_file(tmp_path):
    # #4155: a view writes its rows into the file, and nothing else
    td = TensorDict(a=torch.arange(3.0), batch_size=[3])
    index = torch.tensor([2, 0, 1])
    old = TensorDict(a=-torch.ones(5), batch_size=[5])
    file = old.to_h5(tmp_path / "file.h5")
    try:
        torch.gather(td, 0, index, out=file[1:4])
        assert file["a"].tolist() == [-1.0, 2.0, 0.0, 1.0, -1.0]
        # it raises for another dtype, as a dense out, and writes nothing
        with pytest.raises(RuntimeError, match="dtype"):
            torch.gather(td.int(), 0, index, out=file[1:4])
        assert file["a"].tolist() == [-1.0, 2.0, 0.0, 1.0, -1.0]
        # a view of a file cannot write different strings: it raises, as in
        # torch.cat, instead of keeping the old strings next to new tensors
        file["s"] = NonTensorStack(*"abcde")
        td["s"] = NonTensorStack(*"xyz")
        with pytest.raises(RuntimeError, match="Cannot write 's' in place"):
            torch.gather(td, 0, index, out=file[1:4])
        assert file.get("s").tolist() == list("abcde")
    finally:
        file.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_rename_clash_deep_renames_nothing(tmp_path):
    # #2979: a clash two levels down raises before any name is set, as on
    # TensorDict
    TensorDict(
        a=TensorDict(b=torch.zeros(2, 3), batch_size=[2, 3]),
        c=TensorDict(
            d=TensorDict(e=torch.zeros(2, 3, 4), batch_size=[2, 3, 4]),
            batch_size=[2, 3],
        ),
        batch_size=[2],
    ).to_h5(tmp_path / "f.h5").close()
    file = PersistentTensorDict.from_h5(tmp_path / "f.h5", mode="r+")
    try:
        file.names = ["t"]
        nested = [file["a"], file["c"], file["c", "d"]]
        # "x" is a name of c.d only, two levels down; "a" sorts before "c"
        for td, names in zip(nested, [["t", "y"], ["t", "u"], ["t", "u", "x"]]):
            td.names = names
        with pytest.raises(ValueError, match="non-unique"):
            file.names = ["x"]
        assert file.names == ["t"]
        assert [td.names for td in nested] == [
            ["t", "y"],
            ["t", "u"],
            ["t", "u", "x"],
        ]
    finally:
        file.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_from_h5_auto_batch_size_unbatched(tmp_path):
    # #3263: an UnbatchedTensor, saved as a plain array, does not fit the stored
    # batch size: auto_batch_size infers the batch size from the entries
    td = TensorDict(
        x=torch.zeros(3), u=UnbatchedTensor(torch.zeros(2, 5)), batch_size=[3]
    )
    with pytest.warns(UserWarning, match="UnbatchedTensor"):
        td.to_h5(tmp_path / "u.h5").close()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        file = TensorDict.from_h5(tmp_path / "u.h5", auto_batch_size=True)
    try:
        assert file.batch_size == torch.Size([])
        assert file["u"].shape == torch.Size([2, 5])
    finally:
        file.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_from_h5_array_added_by_another_tool_error(tmp_path):
    # since #4290, an array that does not fit the stored batch size raises:
    # the error names it, and auto_batch_size=True, which reads the file
    path = tmp_path / "f.h5"
    TensorDict(obs=torch.zeros(5, 3), batch_size=[5]).to_h5(path).close()
    with h5py.File(path, "a") as f:
        f["mean"] = np.zeros(3)
    with pytest.raises(
        ValueError, match="array '/mean'. .*Pass auto_batch_size=True to infer"
    ):
        TensorDict.from_h5(path)
    file = TensorDict.from_h5(path, auto_batch_size=True)
    try:
        assert file.batch_size == torch.Size([])
    finally:
        file.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_from_h5_batch_dims_unbatched(tmp_path):
    # #3263: batch_dims turns on auto_batch_size, also for a stored batch size
    # that the entries do not fit
    td = TensorDict(
        x=torch.zeros(3, 2), u=UnbatchedTensor(torch.zeros(5)), batch_size=[3]
    )
    with pytest.warns(UserWarning, match="UnbatchedTensor"):
        td.to_h5(tmp_path / "u.h5").close()
    for kwargs in ({"batch_dims": 1}, {"auto_batch_size": True, "batch_dims": 1}):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            file = TensorDict.from_h5(tmp_path / "u.h5", **kwargs)
        try:
            assert file.batch_size == torch.Size([])
        finally:
            file.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_from_h5_group_added_by_another_tool(tmp_path):
    # #3263: a group without a stored batch size takes that of the root, as
    # from_zarr gives it
    td = TensorDict(a=torch.zeros(3), batch_size=[3])
    PersistentTensorDict.from_dict(td, filename=tmp_path / "f.h5").close()
    with h5py.File(tmp_path / "f.h5", "r+") as f:
        f.create_group("tg")["v"] = np.zeros((3, 9))
    file = TensorDict.from_h5(tmp_path / "f.h5")
    try:
        assert file.batch_size == torch.Size([3])
        assert file["tg"].batch_size == torch.Size([3])
        assert file[0]["tg"].batch_size == torch.Size([])
        assert file[0]["tg", "v"].shape == torch.Size([9])
        assert [row["tg"].batch_size for row in file.unbind(0)] == [torch.Size([])] * 3
    finally:
        file.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize(
    "kwargs", [{"batch_dims": 2}, {"auto_batch_size": True}], ids=["dims", "auto"]
)
def test_from_h5_resized_with_group_added_by_another_tool(tmp_path, kwargs):
    # #3263: with batch_dims or auto_batch_size, an empty group that another
    # tool added keeps the batch size [] of 0.16, so expand works
    td = TensorDict(a=torch.zeros(3, 2), batch_size=[3])
    PersistentTensorDict.from_dict(td, filename=tmp_path / "f.h5").close()
    with h5py.File(tmp_path / "f.h5", "r+") as f:
        f.create_group("e")
    file = TensorDict.from_h5(tmp_path / "f.h5", **kwargs)
    try:
        # as in test_zarr.py, which asserts what holds in any order of members
        assert file["e"].batch_size == ()
        batch_size = file.batch_size
        assert file.expand(2, *batch_size).batch_size == (2, *batch_size)
    finally:
        file.close()


def _garble_next_error(monkeypatch, owner, name, error):
    """Makes the next error that ``owner.name`` raises an ``error``, as h5py can (#4116, h5py/h5py#3070).

    Returns a list that holds ``error`` until it is raised.
    """
    call = getattr(owner, name)
    left = [error]

    def garbled(*args, **kwargs):
        try:
            return call(*args, **kwargs)
        except Exception:
            if left:
                raise left.pop() from None
            raise

    monkeypatch.setattr(owner, name, garbled)
    return left


def _bad_utf8():
    return UnicodeDecodeError("utf-8", b"\xd7", 0, 1, "invalid continuation byte")


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_set_inplace_list_does_not_grow_file(tmp_path):
    # #4133: the old list must be released before set_ writes the new one,
    # or each open, set_ and close grows the file by one copy of the list
    n = 2000
    names = [b"%012d" % i for i in range(n)]
    path = tmp_path / "file.h5"
    TensorDict(x=torch.zeros(n), name=names, batch_size=[n]).to_h5(path).close()
    sizes = []
    for _ in range(10):
        h5td = PersistentTensorDict(filename=path, mode="r+", batch_size=[n])
        h5td.set_("name", names)
        h5td.close()
        sizes.append(os.path.getsize(path))
    # one copy of the list is 12 * n bytes; the file must not grow by half of one
    assert sizes[-1] - sizes[0] < 12 * n // 2, sizes
    h5td = PersistentTensorDict.from_h5(path)
    assert h5td["name"].tolist() == names
    h5td.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
class TestH5Indexing:
    @pytest.fixture
    def data(self, tmp_path):
        td = TensorDict(
            {
                "a": torch.arange(60.0).view(10, 6),
                "b": torch.randint(0, 2, (10, 3), dtype=torch.bool),
                "nested": {"c": torch.randn(10, 2)},
                "s": "a string!",
            },
            batch_size=[10],
        )
        h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
        return td, h5td

    @pytest.mark.parametrize(
        "idx",
        [
            0,
            -1,
            slice(2, 7),
            slice(None, None, 3),
            torch.tensor([1, 4, 7]),
            # indices h5py cannot read directly: unsorted, repeated, negative
            torch.tensor([7, 1, 4]),
            torch.tensor([2, 2, 5]),
            torch.tensor([-1, 0]),
            [0, 3],
            range(1, 4),
            np.int64(2),
            torch.tensor(3),
            torch.tensor([], dtype=torch.long),
            torch.tensor([True, False] * 5),
            torch.zeros(10, dtype=torch.bool),
            # h5py reads uint8 as integer indices, torch as a mask
            torch.tensor([1, 0] * 5, dtype=torch.uint8),
            (None,),
        ],
    )
    def test_index_matches_tensordict(self, data, idx):
        td, h5td = data
        result = h5td[idx]
        expected = td[idx]
        assert result.batch_size == expected.batch_size
        for key in expected.keys(True, True):
            assert result.get(key).shape == expected.get(key).shape, key
            assert result.get(key).dtype == expected.get(key).dtype, key
            assert (result.get(key) == expected.get(key)).all(), key
        assert result["s"] == "a string!"

    @pytest.mark.parametrize(
        "idx",
        [
            (torch.tensor([0, 2]), torch.tensor([1, 3])),
            (slice(1, 4), torch.tensor([5, 0])),
            (Ellipsis, torch.tensor([1, 2])),
            (None, torch.tensor([0, 3])),
            (-1, -2),
            (torch.tensor(1), torch.tensor(2)),
            torch.tensor([[0, 1], [2, 3]]),
            torch.rand(10, 6) > 0.5,
        ],
    )
    def test_index_multidim_batch(self, tmp_path, idx):
        td = TensorDict(
            {
                "a": torch.arange(180.0).view(10, 6, 3),
                "nested": {"b": torch.arange(60).view(10, 6)},
            },
            batch_size=[10, 6],
        )
        h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
        result = h5td[idx]
        expected = td[idx]
        assert result.batch_size == expected.batch_size
        for key in expected.keys(True, True):
            assert result.get(key).shape == expected.get(key).shape, key
            assert (result.get(key) == expected.get(key)).all(), key

    @pytest.mark.parametrize("idx", [True, False])
    def test_index_bool(self, data, idx):
        # h5py reads True / False as the integers 1 / 0
        td, h5td = data
        for key in ("a", ("nested", "c")):
            expected = td.get(key)[idx]
            assert h5td[idx].get(key).shape == expected.shape, key
            assert (h5td[idx].get(key) == expected).all(), key

    @pytest.mark.parametrize(
        "idx",
        [
            1,
            slice(1, 3),
            torch.tensor([0, 2]),
            torch.tensor([True, False, True, False]),
        ],
    )
    @pytest.mark.parametrize("value", [7, 0.1, True])
    def test_index_setitem_scalar(self, tmp_path, idx, value):
        # h5td[idx] = scalar writes the scalar into every tensor entry, in the
        # dtype of the entry, and leaves the non-tensor entries as they are
        td = TensorDict(
            {
                "a": torch.arange(8.0, dtype=torch.float64).view(4, 2),
                "b": torch.zeros(4, dtype=torch.bool),
                "nested": TensorDict(c=torch.arange(12).view(4, 3), batch_size=[4, 3]),
                "s": "a string!",
            },
            batch_size=[4],
        )
        td.set_non_tensor("f", 1)
        h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
        h5td[idx] = value
        expected = td.exclude("s", "f")
        expected[idx] = value
        for key in expected.keys(True, True):
            assert h5td.get(key).dtype == expected.get(key).dtype, key
            assert (h5td.get(key) == expected.get(key)).all(), key
        assert h5td["s"] == "a string!"
        assert h5td["f"] == 1

    @pytest.mark.parametrize("method", ["set_at_", "update_at_"])
    def test_write_with_broadcast_boolean_mask(self, tmp_path, method):
        td = TensorDict(a=torch.zeros(3, 2, 4), batch_size=[3, 2])
        mask = torch.tensor([[True, False], [False, True], [True, False]])
        values = torch.arange(1.0, 13.0).reshape(3, 4)
        expected = td["a"].clone()
        expected[mask] = values
        h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
        try:
            with pytest.warns(UserWarning, match="needs broadcasting"):
                if method == "set_at_":
                    h5td.set_at_("a", values, mask)
                else:
                    h5td.update_at_({"a": values}, mask)
            torch.testing.assert_close(h5td["a"], expected)
        finally:
            h5td.close()

    def test_write_with_broadcast_boolean_mask_value_shape(self, tmp_path):
        # #3755: h5py wrote any value of the right size into the points of
        # the expanded mask, and could not broadcast a value into them
        td = TensorDict(a=torch.zeros(3, 2, 4), batch_size=[3, 2])
        mask = torch.tensor([[True, False], [False, True], [True, False]])
        h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
        try:
            with pytest.warns(UserWarning, match="needs broadcasting"):
                with pytest.raises(RuntimeError):
                    h5td.set_at_("a", torch.arange(1.0, 13.0).reshape(4, 3), mask)
            torch.testing.assert_close(h5td["a"], td["a"])
            values = torch.arange(1.0, 5.0)
            expected = td["a"].clone()
            expected[mask] = values
            with pytest.warns(UserWarning, match="needs broadcasting"):
                h5td.set_at_("a", values, mask)
            torch.testing.assert_close(h5td["a"], expected)
            # leading dims of size 1 are dropped, as in torch and numpy
            values = torch.arange(1.0, 13.0).reshape(3, 4)
            expected[mask] = values
            with pytest.warns(UserWarning, match="needs broadcasting"):
                h5td.set_at_("a", values.reshape(1, 3, 4), (mask,))
            torch.testing.assert_close(h5td["a"], expected)
        finally:
            h5td.close()

    def test_h5_setitem_key_in_place(self, data):
        # h5td[key] = value writes into the existing array: the dtype of the
        # file is kept, and a new shape raises. A new key takes the value.
        td, h5td = data
        h5td["a"] = torch.ones(10, 6, dtype=torch.float64)
        assert h5td["a"].dtype == torch.float32
        assert (h5td["a"] == 1).all()
        with pytest.raises(TypeError, match="Can't broadcast"):
            h5td["a"] = torch.zeros(10, 7)
        h5td["new"] = torch.ones(10, dtype=torch.float64)
        assert h5td["new"].dtype == torch.float64
        h5td["nested", "c"] = torch.zeros(10, 2)
        assert (h5td["nested", "c"] == 0).all()
        # set_ of a missing nested key names its path in the file
        with pytest.raises(
            KeyError, match='key "zz/y" not found in PersistentTensorDict'
        ):
            h5td.set_(("zz", "y"), torch.zeros(10))

    def test_h5_setitem_index_values(self, data):
        # a list index, a dict, a tensordict that does not broadcast, an Ellipsis
        td, h5td = data
        h5td[[0, 3]] = td[[0, 3]].exclude("s") * 0
        assert (h5td["a"][[0, 3]] == 0).all()
        assert (h5td["a"][1] == td["a"][1]).all()
        h5td[1:3] = {"a": torch.full((6,), -1.0)}
        assert (h5td["a"][1:3] == -1).all()
        assert (h5td["nested", "c"][1:3] == td["nested", "c"][1:3]).all()
        with pytest.raises(RuntimeError, match="Cannot broadcast the tensordict"):
            h5td[0:2] = TensorDict(a=torch.ones(3, 6), batch_size=[3])
        h5td[..., 4] = 5
        assert (h5td["a"][4] == 5).all()
        assert (h5td["a"][5:] == td["a"][5:]).all()
        h5td[...] = 2
        assert (h5td["a"] == 2).all()
        assert h5td["s"] == "a string!"

    def test_h5_empty_reads_nothing(self, data, monkeypatch):
        td, h5td = data
        reads = []
        backend = type(h5td._backend)
        read_full = backend.read_full

        def counting_read_full(self, array):
            reads.append(array.name)
            return read_full(self, array)

        monkeypatch.setattr(backend, "read_full", counting_read_full)
        empty = h5td.empty()
        assert list(empty.keys()) == []
        empty = h5td.empty(recurse=True, batch_size=[10], names=["x"])
        assert type(empty) is TensorDict
        assert empty.names == ["x"]
        assert list(empty.keys(True)) == ["nested", "s"]
        assert empty["s"] == "a string!"
        assert reads == []

    @pytest.mark.parametrize("idx", [slice(0, 2), torch.tensor([1, 3])])
    def test_index_masked_fill_(self, tmp_path, idx):
        # h5td[idx] writes to the file: only the masked rows are filled
        td = TensorDict(
            {"a": torch.arange(8.0).view(4, 2), "nested": {"b": torch.arange(4)}},
            batch_size=[4],
        )
        h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
        mask = torch.tensor([True, False])
        h5td[idx].masked_fill_(mask, -1)
        td[idx] = td[idx].masked_fill(mask, -1)
        for key in td.keys(True, True):
            assert (h5td.get(key) == td.get(key)).all(), key

    @pytest.mark.parametrize("idx", [slice(0, 2), torch.tensor([1, 3])])
    def test_index_inplace_methods(self, tmp_path, idx):
        # h5td[idx] writes to the file: the in-place methods change only the
        # indexed rows (#2217)
        td = TensorDict(
            {"a": torch.arange(8.0).view(4, 2), "nested": {"b": torch.arange(4.0)}},
            batch_size=[4],
        )
        h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
        sub = h5td[idx]
        sub.add_(1.0)
        sub *= 2
        sub.update_(sub.to_tensordict().neg())
        td[idx] = td[idx].add(1.0).mul(2).neg()
        for key in td.keys(True, True):
            assert (h5td.get(key) == td.get(key)).all(), key

    def test_index_twice_set_new_nested(self, tmp_path):
        # #3443: new nested entries written through h5td[i][j:k] were lost;
        # they reach the file
        td = TensorDict(
            a=torch.zeros(2, 4),
            n=TensorDict(b=torch.zeros(2, 4), batch_size=[2, 4]),
            batch_size=[2, 4],
        )
        h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
        expected = [[0.0] * 4, [0.0, 7.0, 7.0, 0.0]]
        sub = h5td[1][1:3]
        sub.set(("p", "q"), torch.full((2,), 7.0))
        assert h5td.get(("p", "q")).tolist() == expected
        assert sub.get(("p", "q")).tolist() == [7.0, 7.0]
        sub.update({"n": {"z": torch.full((2,), 7.0)}})
        assert h5td.get(("n", "z")).tolist() == expected
        sub.update({("r", "s"): torch.full((2,), 7.0)})
        assert h5td.get(("r", "s")).tolist() == expected
        # an existing nested leaf is still written in place
        sub.set_(("n", "b"), torch.full((2,), 7.0))
        assert h5td.get(("n", "b")).tolist() == expected
        for key in (("p", "q"), ("n", "z"), ("r", "s")):
            assert h5td.get(key).dtype == torch.float32, key
        # update under "n" gives what one view gives
        one = PersistentTensorDict.from_dict(td, filename=tmp_path / "one.h5")
        value = {"n": {"z": torch.full((2,), 7.0), "y": torch.full((2,), 7)}}
        one._get_sub_tensordict((1, slice(1, 3))).update(value)
        sub.update(value)
        for key in (("n", "z"), ("n", "y")):
            assert h5td.get(key).dtype == one.get(key).dtype, key
            assert h5td.get(key).tolist() == one.get(key).tolist(), key

    def test_stack_items(self, data):
        # h5td[idx] is a lazy view of the file, not a lazy stack
        td, h5td = data
        result = torch.stack([h5td[0], h5td[3]])
        expected = torch.stack([td[0], td[3]])
        assert type(result) is TensorDict
        assert result.batch_size == expected.batch_size
        for key in expected.keys(True, True):
            assert (result.get(key) == expected.get(key)).all(), key

    def test_index_reads_only_selected_rows(self, data, monkeypatch):
        # Slicing must not load whole datasets from storage
        _, h5td = data

        def read_full(node):
            raise AssertionError(f"full read of {node.name}")

        monkeypatch.setattr(h5td._backend, "read_full", read_full)
        result = h5td[2:5]
        assert (result["a"] == torch.arange(12.0, 30.0).view(3, 6)).all()
        assert result["nested", "c"].shape == (3, 2)
        assert result.to_tensordict().batch_size == (3,)

    @pytest.mark.parametrize(
        "idx",
        [
            torch.arange(0, 1000, 2),
            torch.tensor([900, 10, 10, -1]),
            torch.arange(1000) % 3 == 0,
        ],
    )
    def test_fancy_index_reads_a_slice(self, tmp_path, monkeypatch, idx):
        # Integer indices and masks are read as a single slice: h5py point
        # selection is quadratic in the number of selected rows
        td = TensorDict({"a": torch.randn(1000, 4)}, batch_size=[1000])
        h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
        backend = h5td._backend
        read_at = backend.read_at
        indices = []

        def recording_read_at(node, index, device):
            indices.append(index)
            return read_at(node, index, device)

        def read_full(node):
            raise AssertionError(f"full read of {node.name}")

        monkeypatch.setattr(backend, "read_at", recording_read_at)
        monkeypatch.setattr(backend, "read_full", read_full)
        assert (h5td[idx]["a"] == td[idx]["a"]).all()
        assert indices and all(isinstance(index, slice) for index in indices)

    def test_get_at(self, data):
        td, h5td = data
        assert (h5td.get_at("a", torch.tensor([7, 1])) == td["a"][[7, 1]]).all()
        assert h5td.get_at("s", 0).data == "a string!"
        assert h5td.get_at("s", slice(2, 5)).batch_size == (3,)
        assert h5td.get_at(("nested", "c"), 3).shape == (2,)
        assert h5td.get_at("missing", 0, None) is None
        # a missing key returns None, as on TensorDict
        assert h5td.get_at("missing", 0) is None

    def test_get_at_index_kwarg(self, data):
        td, h5td = data
        assert (h5td.get_at("a", index=1) == td["a"][1]).all()
        with pytest.raises(TypeError, match="index argument missing"):
            h5td.get_at("a")

    def test_get_nested_through_tensor_default(self, data):
        # a path through a tensor gives the default, as on TensorDict (#2701)
        td, h5td = data
        assert h5td.get(("a", "x"), None) is None
        assert td.get(("a", "x"), None) is None

    @pytest.mark.parametrize("op", ["flatten_keys", "unflatten_keys"])
    def test_flatten_inplace_raises_before_read(self, data, op, monkeypatch):
        td, h5td = data
        keys = list(h5td.keys(True, True))
        reads = []
        monkeypatch.setattr(
            type(h5td), "to_tensordict", lambda self, **kw: reads.append(1)
        )
        with pytest.raises(ValueError, match=f"Cannot call {op} in_place"):
            getattr(h5td, op)(inplace=True)
        assert not reads
        assert list(h5td.keys(True, True)) == keys
        assert (h5td["a"] == td["a"]).all()
        monkeypatch.undo()
        flat = h5td.flatten_keys()
        assert type(flat) is TensorDict
        assert set(flat.keys()) == {"a", "b", "nested.c", "s"}

        def is_leaf(cls):
            return cls is TensorDict

        flat = h5td.flatten_keys(is_leaf=is_leaf)
        assert list(flat.keys()) == list(td.flatten_keys(is_leaf=is_leaf).keys())

    @pytest.mark.parametrize("idx", [slice(1, 3), 1, torch.tensor([1, 2])])
    def test_setitem_nested_on_locked_h5(self, data, idx):
        # writing rows into a locked file writes the nested group too, as on a
        # locked TensorDict, instead of raising after the top-level entries
        # (#2745)
        td, h5td = data
        td = td.exclude("s").lock_()
        h5td.lock_()
        value = td[idx].apply(torch.zeros_like)
        td[idx] = value
        h5td[idx] = value
        for key in td.keys(True, True):
            assert (h5td.get(key) == td.get(key)).all(), key
        assert (h5td["nested", "c"][idx] == 0).all()

    def test_subtd_rename_on_locked_h5(self, data):
        # a sub-tensordict renames in its locked h5 source, with the source's
        # warning
        td, h5td = data
        h5td.lock_()
        sub = h5td._get_sub_tensordict(0)
        assert sub.is_locked
        with pytest.raises(RuntimeError, match="locked"):
            sub.rename_key_("a", "z")
        assert "a" in h5td.keys()
        h5td.unlock_()
        assert sub.rename_key_("a", "z") is sub
        with pytest.raises(KeyError, match="already present"):
            sub.rename_key_("z", "b", safe=True)

    @pytest.mark.parametrize("typed", [False, True], ids=["view", "typed"])
    @pytest.mark.parametrize(
        "idx",
        [slice(0, 3), 1, [0, 2], torch.tensor([True, False, True, False])],
        ids=["slice", "int", "list", "mask"],
    )
    def test_view_cache_erased_when_file_unlocked(self, tmp_path, idx, typed):
        # #3991: a view of a file kept the results it cached while the file was
        # locked when the file was unlocked, and returned them after a write
        # once the file was locked again
        h5td = PersistentTensorDict.from_dict(
            TensorDict(x=torch.zeros(4), batch_size=[4]), filename=tmp_path / "file.h5"
        )
        view = h5td[idx]
        assert type(view) is _SubTensorDict
        if typed:
            view = _TypedX.from_tensordict(view)
        for i in range(3):
            h5td.lock_()
            assert view.is_locked
            view.detach(), view.flatten_keys(), view + 0
            h5td.unlock_()
            h5td.set_("x", torch.full((4,), i + 1.0))
            h5td.set(f"y{i}", torch.ones(4))
            for value in (i + 1.0, i + 10.0):
                h5td.lock_()
                for read in (view.detach(), view.flatten_keys(), view + 0):
                    assert (read["x"] == value).all()
                    assert set(read.keys()) == set(h5td.keys())
                h5td.unlock_()
                view.set_("x", torch.full(view.batch_size, i + 10.0))

    def test_select_exclude_unsupported(self, data):
        td, h5td = data
        with pytest.raises(
            NotImplementedError,
            match="Cannot call select on a PersistentTensorDict. Call to_tensordict",
        ):
            h5td.select("a")
        with pytest.raises(
            NotImplementedError,
            match="Cannot call exclude on a PersistentTensorDict. Call to_tensordict",
        ):
            h5td.exclude("a")

    def test_popitem(self, data):
        td, h5td = data
        key, value = h5td.popitem()
        assert key == "s"
        assert list(h5td.keys()) == ["a", "b", "nested"]

    def test_tensorclass_iter(self, tmp_path):
        class H5Data(TensorClass):
            a: torch.Tensor

        td = TensorDict(a=torch.arange(3.0), batch_size=[3])
        h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
        tc = H5Data.from_tensordict(h5td)
        # Indexing past the end of a persistent tensordict does not raise, so
        # iteration must stop at the batch size
        elements = list(itertools.islice(tc, 4))
        assert len(elements) == 3
        for i, element in enumerate(elements):
            assert type(element) is H5Data
            assert element.a == td["a"][i]

    @pytest.mark.parametrize("method", ["update_at_", "sub_update_"])
    def test_update_at_nested_keys_to_update(self, tmp_path, method):
        td = TensorDict(
            a=torch.ones(3, 2),
            n=TensorDict(b=torch.ones(3, 2), c=torch.ones(3), batch_size=[3]),
            batch_size=[3],
        )
        h5td = PersistentTensorDict.from_dict(td, filename=tmp_path / "file.h5")
        dest = td.clone().zero_()
        if method == "update_at_":
            dest.update_at_(h5td, slice(0, 3), keys_to_update=[("n", "b")])
        else:
            dest._get_sub_tensordict(slice(0, 3)).update_(
                h5td, keys_to_update=[("n", "b")]
            )
        assert (dest["n", "b"] == 1).all()
        assert (dest["n", "c"] == 0).all()
        assert (dest["a"] == 0).all()

    def test_keys_contains(self, data):
        _, h5td = data
        assert "a" in h5td.keys()
        assert "nested" in h5td.keys()
        assert "nested" not in h5td.keys(True, True)
        assert ("nested", "c") in h5td.keys(True)
        assert ("nested", "c") not in h5td.keys()
        assert "s" in h5td.keys()
        assert "s" in h5td.keys(True, True, is_leaf=_is_leaf_nontensor)
        # "/" is the storage separator, not a valid key character
        assert "nested/c" not in h5td.keys(True)
        # path components the storage library would resolve
        for key in (".", "..", ("nested", "."), ("nested", ""), ("nested", "..")):
            assert key not in h5td.keys(True), key
        assert "missing" not in h5td.keys()
        for include_nested, leaves_only in (
            (False, False),
            (True, False),
            (True, True),
        ):
            keys = h5td.keys(include_nested, leaves_only)
            assert all(key in keys for key in keys)

    def test_keys_sort(self, tmp_path):
        # #3749: keys(sort=True) returned the keys in file order
        source = TensorDict(
            {"a": {"z": torch.zeros(2)}, "a-b": torch.zeros(2)}, batch_size=[2]
        )
        h5td = PersistentTensorDict.from_dict(source, filename=tmp_path / "file.h5")
        assert list(h5td.keys(True, True)) == [("a", "z"), "a-b"]
        assert list(h5td.keys(True, True, sort=True)) == ["a-b", ("a", "z")]
        assert list(h5td.keys(True, sort=True)) == ["a", "a-b", ("a", "z")]
        assert list(h5td.keys(True, sort=True)) == list(source.keys(True, sort=True))
        h5td.close()
        # a file that keeps the creation order
        with h5py.File(tmp_path / "ordered.h5", "w", track_order=True) as f:
            for key in "cab":
                f[key] = np.zeros(2, dtype=np.float32)
        with h5py.File(tmp_path / "ordered.h5", "r") as f:
            file_order = list(f.keys())
        h5td = PersistentTensorDict.from_h5(tmp_path / "ordered.h5")
        # without sort, the keys keep the order h5py lists them in, which
        # depends on the h5py version
        assert list(h5td.keys()) == file_order
        assert list(h5td.keys(sort=True)) == ["a", "b", "c"]
        assert list(h5td.keys(True, True, sort=True)) == ["a", "b", "c"]
        h5td.close()

    def test_missing_key_reads_no_data(self, data, monkeypatch):
        # A membership test for a missing key, and the one in set, must not
        # read the datasets of the file
        _, h5td = data
        reads = []
        getitem = h5py.Dataset.__getitem__

        def counting_getitem(self, *args, **kwargs):
            reads.append(self.name)
            return getitem(self, *args, **kwargs)

        monkeypatch.setattr(h5py.Dataset, "__getitem__", counting_getitem)
        assert "missing" not in h5td.keys()
        assert ("nested", "missing") not in h5td.keys(True)
        assert "a" in h5td.keys()
        h5td.set(("new_group", "x"), torch.zeros(10))
        assert reads == []
        with pytest.raises(KeyError, match="key missing not found"):
            h5td._get_array("missing")
        assert reads == []

    def test_set_nested_reads_no_data(self, tmp_path, monkeypatch):
        # #3731: tc.set(("n", "y"), value) on a tensorclass over the file
        # read every dataset of n twice, and warned about its strings
        source = _nested_source()
        source.set(("n", "s"), NonTensorData("text", batch_size=[3]))
        h5td = PersistentTensorDict.from_dict(source, filename=tmp_path / "f.h5")
        tc = _NestedData.from_tensordict(h5td)
        reads = []
        getitem = h5py.Dataset.__getitem__

        def counting_getitem(self, *args, **kwargs):
            reads.append(self.name)
            return getitem(self, *args, **kwargs)

        monkeypatch.setattr(h5py.Dataset, "__getitem__", counting_getitem)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert tc.set(("n", "new"), torch.ones(3, 2)) is tc
            assert h5td.set("n", h5td["n"]) is h5td
        assert reads == []
        assert not [w for w in caught if issubclass(w.category, FutureWarning)]
        monkeypatch.undo()
        torch.testing.assert_close(h5td["n", "new"], torch.ones(3, 2))
        torch.testing.assert_close(h5td["n", "y"], source["n", "y"])
        torch.testing.assert_close(h5td["n", "m", "y"], source["n", "m", "y"])
        assert h5td["n", "s"] == "text"
        h5td.close()

    @pytest.mark.parametrize(
        "values", [("row 0", "row 1", "row 2"), (0.5, 1.5, 2.5)], ids=["str", "float"]
    )
    def test_to_h5_shared_non_tensor_stack(self, tmp_path, values):
        # #4017: the first value was written into every row
        td = TensorDict(s=NonTensorStack(*values), batch_size=[3]).share_memory_()
        for i in range(10):
            td.to_h5(tmp_path / f"{i}.h5").close()
            saved = PersistentTensorDict.from_h5(tmp_path / f"{i}.h5")
            assert saved["s"] == list(values)
            saved.close()

    def test_set_requires_grad_raises(self, data):
        # #3731: a value whose leaves require gradients is still refused
        _, h5td = data
        for value in (
            torch.ones(10, requires_grad=True),
            TensorDict(x=torch.ones(10, requires_grad=True), batch_size=[10]),
        ):
            with pytest.raises(RuntimeError, match="requires_grad=True"):
                h5td.set("new", value)
            with pytest.raises(RuntimeError, match="requires_grad=True"):
                h5td.set(("nested", "new"), value)
        assert "new" not in h5td.keys()
        assert h5td["nested"].requires_grad_().requires_grad is False
        assert not h5td["nested", "c"].requires_grad

    def test_entry_class(self, data):
        _, h5td = data
        assert h5td.entry_class("a") is torch.Tensor
        assert h5td.entry_class("nested") is PersistentTensorDict
        assert h5td.entry_class("s") is NonTensorData
        for key in h5td.keys(True):
            assert h5td.entry_class(key) is type(h5td.get(key)), key

    @pytest.mark.parametrize("error", [_bad_utf8(), KeyError("")], ids=["utf8", "text"])
    @pytest.mark.parametrize(
        "call",
        [
            lambda td: td.get("missing", None) is None,
            lambda td: td.get(("nested", "missing"), None) is None,
            lambda td: td.get(("a", "missing"), None) is None,
            lambda td: td.get("dangling", None) is None,
            lambda td: td.pop("missing", None) is None,
            lambda td: "missing" not in td.keys(),
            lambda td: td.update({"new": {"x": torch.ones(10)}}) is td,
        ],
        ids=["get", "nested", "under_tensor", "dangling", "pop", "in", "update"],
    )
    def test_garbled_error_of_missing_key(self, data, monkeypatch, call, error):
        # #4116: h5py can garble the error of a failed lookup, and get()
        # then raised a UnicodeDecodeError instead of returning the default
        _, h5td = data
        h5td.file["dangling"] = h5py.SoftLink("/nowhere")
        left = _garble_next_error(monkeypatch, h5py.Group, "__getitem__", error)
        assert call(h5td)
        assert not left

    def test_garbled_error_of_missing_key_raises(self, data, monkeypatch):
        # #4116: these raised a UnicodeDecodeError instead of a KeyError
        _, h5td = data
        left = _garble_next_error(monkeypatch, h5py.Group, "__getitem__", _bad_utf8())
        with pytest.raises(KeyError, match="key missing not found"):
            h5td["missing"]
        assert not left
        left = _garble_next_error(monkeypatch, h5py.Group, "__delitem__", _bad_utf8())
        with pytest.raises(KeyError, match="key missing not found"):
            h5td.del_("missing")
        assert not left

    @pytest.mark.parametrize(
        "error", [_bad_utf8(), ValueError("Hr\x05 ()")], ids=["utf8", "text"]
    )
    @pytest.mark.parametrize("key", ["a", ("nested", "c")])
    def test_garbled_error_of_set_over_entry(self, data, monkeypatch, key, error):
        # #4116: set() raised if h5py garbled "name already exists"
        _, h5td = data
        left = _garble_next_error(monkeypatch, h5py.Group, "create_dataset", error)
        assert h5td.set(key, torch.ones(10, 4)) is h5td
        assert not left
        assert (h5td[key] == torch.ones(10, 4)).all()

    @pytest.mark.parametrize("garbled", [True, False])
    def test_failed_set_keeps_entry(self, tmp_path, monkeypatch, garbled):
        # #4116: an entry is replaced only if its name is why h5py raised
        path = tmp_path / "file.h5"
        with h5py.File(path, "w") as file:
            file["a"] = np.arange(3.0)
            file["dangling"] = h5py.SoftLink("/nowhere")
        h5td = PersistentTensorDict(filename=path, mode="r+", chunks=(9,))
        for key, text in (("a", "Chunk shape"), ("dangling", "not found")):
            value = torch.ones(3 if key == "a" else 9)
            with monkeypatch.context() as patch:
                left = [None]
                if garbled:
                    left = _garble_next_error(
                        patch, h5py.Group, "create_dataset", _bad_utf8()
                    )
                    text = "invalid continuation byte"
                with pytest.raises(ValueError, match=text):
                    h5td.set(key, value)
                assert len(left) == (not garbled)
        assert h5td["a"].tolist() == [0, 1, 2]
        assert isinstance(h5td.file.get("dangling", getlink=True), h5py.SoftLink)
        h5td.close()

    @pytest.mark.parametrize("garbled", [True, False])
    @pytest.mark.parametrize("call", ["new", "over", "stack"])
    def test_failed_write_raises(self, tmp_path, monkeypatch, call, garbled):
        # #4116: h5py makes the dataset before it writes the data. If the write
        # fails, the name exists, but the entry must not count as written
        path = tmp_path / "file.h5"
        td = TensorDict(over=torch.ones(3), stack=NonTensorStack("p", "q", "r"))
        td.to_h5(path).close()
        dtype = h5py.string_dtype("ascii")
        h5td = PersistentTensorDict(filename=path, mode="r+", dtype=dtype)
        error = UnicodeEncodeError
        left = []
        if garbled:
            left = _garble_next_error(
                monkeypatch, h5py.Group, "create_dataset", _bad_utf8()
            )
        with warnings.catch_warnings():
            # a new key warns only if the error can be a garbled "name already exists"
            action = "error" if call == "new" and not garbled else "ignore"
            warnings.filterwarnings(action, "Replacing an array", UserWarning)
            if call == "stack":
                error = UnicodeDecodeError if garbled else error
                with pytest.raises(error):
                    h5td.set_("stack", NonTensorStack("h\xe9", "b", "c"))
            else:
                with pytest.raises(error):
                    h5td.set(call, "h\xe9")
        assert not left
        h5td.close()

    @pytest.mark.parametrize(
        "error", [None, _bad_utf8(), OSError("Hr\x05 ()")], ids=["none", "utf8", "text"]
    )
    def test_garbled_error_of_link(self, tmp_path, monkeypatch, error):
        # #4119: with compression, a value without dims gets its name last. h5py
        # can garble that error too (#4116)
        path = tmp_path / "file.h5"
        with h5py.File(path, "w") as file:
            file["a"] = 1.0
            file["dangling"] = h5py.SoftLink("/nowhere")
        h5td = PersistentTensorDict(filename=path, mode="r+", compression="gzip")
        for key in ("a", "dangling"):
            with monkeypatch.context() as patch, warnings.catch_warnings():
                warnings.filterwarnings("ignore", "Replacing an array", UserWarning)
                left = []
                if error is not None:
                    left = _garble_next_error(patch, h5py.Group, "__setitem__", error)
                if key == "a":
                    h5td.set(key, torch.tensor(2.0))
                else:
                    # h5py raises for another reason: the link stays
                    with pytest.raises(ValueError):
                        h5td.set(key, torch.tensor(2.0))
                assert not left
        assert h5td["a"] == 2
        assert isinstance(h5td.file.get("dangling", getlink=True), h5py.SoftLink)
        h5td.close()

    def test_garbled_error_of_other_calls(self, tmp_path, monkeypatch):
        # #4116: reads of non-tensors, writes of strings, clone, and from_h5
        # raised if h5py garbled an error that they handle
        path = tmp_path / "file.h5"
        td = TensorDict(b=b"bytes", x=torch.ones(3), n=TensorDict(e=TensorDict()))
        td.to_h5(path).close()
        with h5py.File(path, "r+") as file:
            file["s"] = "text"
            file["w"] = np.array([b"ann", b"bob"])
        h5td = PersistentTensorDict.from_h5(path, mode="r+")
        attributes = h5py.AttributeManager
        with monkeypatch.context() as patch:
            left = _garble_next_error(patch, attributes, "__getitem__", _bad_utf8())
            assert h5td["b"] == b"bytes"
            left.clear()
            _garble_next_error(patch, attributes, "__getitem__", _bad_utf8())
            assert h5td._backend.read_non_tensor(h5td.file["s"]) == b"text"
        with monkeypatch.context() as patch:
            left = _garble_next_error(patch, h5py.Dataset, "__setitem__", _bad_utf8())
            # the encoding of the strings doesn't fit the dataset (#3823)
            h5td.set_("w", np.array([b"cy", b"dan"]))
            assert not left
        assert h5td["w"].tolist() == [b"cy", b"dan"]
        with monkeypatch.context() as patch:
            left = _garble_next_error(patch, h5py.Group, "__getitem__", _bad_utf8())
            copy = h5td.clone(newfile=tmp_path / "copy.h5")
            assert not left
        assert list(copy["n"].keys()) == ["e"]
        copy.close()
        h5td.close()

    def test_garbled_error_of_load(self, tmp_path, monkeypatch):
        # #4116: the first open fails, as in #3678
        payload = _h5_nested_pickled_and_closed(tmp_path / "x.h5", "a")
        left = _garble_next_error(monkeypatch, h5py, "File", _bad_utf8())
        loaded = pickle.loads(payload)
        assert not left
        assert (loaded["n", "b"] == 1).all()
        loaded.close()


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_nontensor_from_tensordict_keeps_entry_on_disk(tmp_path):
    # #4192: NonTensorData.from_tensordict(file) deleted the entry from the file
    td = TensorDict(data=torch.arange(2.0), batch_size=[2])
    file = td.to_h5(tmp_path / "file.h5")
    result = NonTensorData.from_tensordict(file)
    assert (result.data == td["data"]).all()
    assert result.batch_size == td.batch_size
    assert (file["data"] == td["data"]).all()


def _sequence_and_args(kind):
    """A sequence of two modules, with the arguments of a call that must not write into its input."""
    m1 = TensorDictModule(lambda x: x + 1, ["x"], [("n", "y")])
    m2 = TensorDictModule(lambda y: y * 2, [("n", "y")], ["w"])
    if kind == "selected_out_keys":
        return TensorDictSequential(m1, m2, selected_out_keys=["w"], inplace=False), {}
    if kind == "tensordict_out":
        return TensorDictSequential(m1, m2), {"tensordict_out": TensorDict()}
    if kind == "probabilistic":
        scale = TensorDictModule(lambda y: y.abs() + 1, [("n", "y")], ["w"])
        sample = ProbabilisticTensorDictModule(
            in_keys={"loc": ("n", "y"), "scale": "w"},
            out_keys=["s"],
            distribution_class=torch.distributions.Normal,
            default_interaction_type="mode",
        )
        return ProbabilisticTensorDictSequential(m1, scale, sample, inplace=False), {}
    return TensorDictSequential(m1, m2, inplace=kind), {}


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize(
    "kind", [False, "empty", "selected_out_keys", "tensordict_out", "probabilistic"]
)
@pytest.mark.parametrize("source", ["file", "read_only", "lazy_stack"])
def test_sequence_copy_does_not_write_into_file(tmp_path, kind, source):
    # #4244: the sequence ran its modules on a copy of the file, which
    # wrote their outputs into the file
    td = TensorDict(
        x=torch.arange(4.0).reshape(2, 2),
        n=TensorDict(z=torch.ones(2, 2)),
        batch_size=[2],
    )
    seq, kwargs = _sequence_and_args(kind)
    expected = seq(td.clone(), **kwargs)
    seq, kwargs = _sequence_and_args(kind)
    if source == "lazy_stack":
        data = LazyStackedTensorDict(
            *(t.to_h5(tmp_path / f"{i}.h5") for i, t in enumerate(td.unbind(0))),
            stack_dim=0,
        )
    else:
        td.to_h5(tmp_path / "file.h5").close()
        mode = "r" if source == "read_only" else "r+"
        data = PersistentTensorDict(
            filename=tmp_path / "file.h5", batch_size=[2], mode=mode
        )
    out = seq(data, **kwargs)
    assert set(out.keys(True, True)) == set(expected.keys(True, True))
    for key in expected.keys(True, True):
        assert (out[key] == expected[key]).all()
    assert set(data.keys(True, True)) == {"x", ("n", "z")}


class _XAndN(TensorClass):
    x: torch.Tensor
    n: TensorDict
    w: torch.Tensor | None = None
    s: torch.Tensor | None = None


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize(
    "kind", [False, "empty", "selected_out_keys", "tensordict_out", "probabilistic"]
)
@pytest.mark.parametrize("holder", [TensorDict, _XAndN])
def test_sequence_copy_does_not_write_into_nested_file(tmp_path, kind, holder):
    # #4244: a file nested in the input got the outputs
    x = torch.arange(4.0).reshape(2, 2)
    n = TensorDict(z=torch.ones(2, 2), batch_size=[2])
    seq, kwargs = _sequence_and_args(kind)
    expected = seq(holder(x=x, n=n.clone(), batch_size=[2]), **kwargs)
    seq, kwargs = _sequence_and_args(kind)
    file = n.to_h5(tmp_path / "file.h5")
    out = seq(holder(x=x, n=file, batch_size=[2]), **kwargs)
    for key in expected.keys(True, True):
        assert (out.get(key) == expected.get(key)).all()
    assert set(file.keys(True, True)) == {"z"}


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("source", ["file", "locked", "slice"])
@pytest.mark.parametrize("group", ["with_entries", "empty"])
def test_sequence_copy_with_nested_sequence_does_not_write_into_file(
    tmp_path, source, group
):
    # #4244: an inner sequence writes keys that the outer one does not list
    n = TensorDict(z=torch.ones(2, 2)) if group == "with_entries" else TensorDict()
    td = TensorDict(x=torch.ones(2, 2), n=n, batch_size=[2])
    inner = TensorDictSequential(
        TensorDictModule(lambda x: x + 1, ["x"], [("n", "y")]),
        TensorDictModule(lambda y: y * 2, [("n", "y")], ["w"]),
        selected_out_keys=["w"],
    )
    seq = TensorDictSequential(
        inner, TensorDictModule(lambda w: w + 3, ["w"], ["v"]), inplace=False
    )
    file = td.to_h5(tmp_path / "file.h5")
    if source == "locked":
        data = file.lock_()
    elif source == "slice":
        data = file[:2]
    else:
        data = file
    out = seq(data)
    assert set(out.keys()) == {"v", "w"}
    assert (out["v"] == 7).all()
    assert set(data.keys(True)) == set(td.keys(True))


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("selected", [False, True])
@pytest.mark.parametrize("inplace", [True, None])
def test_sequence_inplace_writes_into_file(tmp_path, selected, inplace):
    # #4244: with inplace=True or None, the outputs still go into the file
    td = TensorDict(x=torch.arange(2.0), batch_size=[2])
    file = td.to_h5(tmp_path / "file.h5")
    m1 = TensorDictModule(lambda x: x + 1, ["x"], ["y"])
    m2 = TensorDictModule(lambda y: y * 2, ["y"], ["w"])
    seq = TensorDictSequential(
        m1, m2, inplace=inplace, selected_out_keys=["w"] if selected else None
    )
    assert seq(file) is file
    assert (file["w"] == (td["x"] + 1) * 2).all()


def _selected_sequence():
    """Three modules with intermediate and nested keys, of which only ``w`` is selected."""
    return TensorDictSequential(
        TensorDictModule(lambda x: x + 1, ["x"], [("n", "y")]),
        TensorDictModule(lambda y: y * 2, [("n", "y")], ["s"]),
        TensorDictModule(lambda s: s - 1, ["s"], ["w"]),
        selected_out_keys=["w"],
    )


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
@pytest.mark.parametrize("source", ["file", "nested", "tensorclass", "lazy_stack"])
def test_sequence_selected_out_keys_does_not_write_into_file(tmp_path, source):
    # #4244: with selected_out_keys, the outputs that were not selected went
    # into the file
    td = TensorDict(
        x=torch.arange(4.0).reshape(2, 2),
        n=TensorDict(z=torch.ones(2, 2)),
        batch_size=[2],
    )
    if source == "file":
        data = td.to_h5(tmp_path / "file.h5")
        files = [data]
    elif source == "lazy_stack":
        files = [t.to_h5(tmp_path / f"{i}.h5") for i, t in enumerate(td.unbind(0))]
        data = LazyStackedTensorDict(*files, stack_dim=0)
    else:
        holder = TensorDict if source == "nested" else _XAndN
        files = [td["n"].to_h5(tmp_path / "file.h5")]
        data = holder(x=td["x"], n=files[0], batch_size=[2])
        td = holder(x=td["x"], n=td["n"], batch_size=[2])
    expected = _selected_sequence()(td)
    out = _selected_sequence()(data)
    assert out is data
    assert set(out.keys(True, True)) == set(expected.keys(True, True))
    for key in expected.keys(True, True):
        assert (out.get(key) == expected.get(key)).all()
    on_disk = {"z"} if source in ("nested", "tensorclass") else {"x", ("n", "z"), "w"}
    for file in files:
        assert set(file.keys(True, True)) == on_disk


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_probabilistic_sequence_selected_out_keys_does_not_write_into_file(tmp_path):
    # #4244: with selected_out_keys, the outputs that were not selected went
    # into the file
    def sequence():
        return ProbabilisticTensorDictSequential(
            TensorDictModule(lambda x: x + 1, ["x"], [("n", "y")]),
            TensorDictModule(lambda y: y.abs() + 1, [("n", "y")], ["w"]),
            ProbabilisticTensorDictModule(
                in_keys={"loc": ("n", "y"), "scale": "w"},
                out_keys=["s"],
                distribution_class=torch.distributions.Normal,
                default_interaction_type="mode",
            ),
            selected_out_keys=["s"],
        )

    td = TensorDict(
        x=torch.arange(4.0).reshape(2, 2),
        n=TensorDict(z=torch.ones(2, 2)),
        batch_size=[2],
    )
    file = td.to_h5(tmp_path / "file.h5")
    expected = sequence()(td)
    out = sequence()(file)
    assert out is file
    assert set(out.keys(True, True)) == set(expected.keys(True, True))
    for key in expected.keys(True, True):
        assert (out.get(key) == expected.get(key)).all()
    assert set(file.keys(True, True)) == {"x", ("n", "z"), "s"}


@pytest.mark.skipif(not _has_h5py, reason="h5py not found.")
def test_sequence_selected_out_keys_locked_input_does_not_write_into_file(tmp_path):
    # #4244: on a locked input that holds a file, the outputs went into the
    # file before the call raised
    n = TensorDict(z=torch.ones(2, 2), batch_size=[2])
    x = torch.arange(4.0).reshape(2, 2)
    twin = TensorDict(x=x, n=n.clone(), batch_size=[2]).lock_()
    with pytest.raises(RuntimeError, match="locked") as expected:
        _selected_sequence()(twin)
    file = n.to_h5(tmp_path / "file.h5")
    data = TensorDict(x=x, n=file, batch_size=[2]).lock_()
    with pytest.raises(type(expected.value), match="locked"):
        _selected_sequence()(data)
    assert set(file.keys(True, True)) == set(twin["n"].keys(True, True)) == {"z"}


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
