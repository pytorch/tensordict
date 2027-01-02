# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import argparse
import copy
import os
import pickle
import re
import sys
import threading
import uuid
import warnings
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import tensordict.persistent as tensordict_persistent
import torch
from tensordict import (
    from_zarr,
    lazy_stack,
    MetaData,
    NonTensorData,
    NonTensorStack,
    PersistentTensorDict,
    TensorClass,
    TensorDict,
    UnbatchedTensor,
)
from tensordict._td import _SubTensorDict
from tensordict.base import _is_leaf_nontensor, is_tensor_collection
from tensordict.nn import TensorDictModule, TensorDictParams, TensorDictSequential
from tensordict.utils import _NUMPY_TO_TORCH_DTYPE_DICT, is_non_tensor
from torch import multiprocessing as mp
from torch.utils.data import BatchSampler, DataLoader, SequentialSampler

TIMEOUT = 100


def _keep_batch(batch):
    return batch


class _MetaList(list):
    # a list whose equality also compares an attribute (#3511)
    def __init__(self, items, meta):
        super().__init__(items)
        self.meta = meta

    def __eq__(self, other):
        return list.__eq__(self, other) and self.meta == getattr(other, "meta", None)

    __hash__ = None


class _CustomNonTensor:
    def __eq__(self, other):
        return isinstance(other, _CustomNonTensor)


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


try:
    import zarr

    _has_zarr = int(zarr.__version__.split(".")[0]) >= 3
except ImportError:
    _has_zarr = False

# dtypes that both torch and zarr v3 support natively
_ZARR_DTYPES = [
    torch_dtype
    for np_dtype, torch_dtype in _NUMPY_TO_TORCH_DTYPE_DICT.items()
    if np_dtype not in (np.dtype("uint16"), np.dtype("uint32"), np.dtype("uint64"))
    or torch_dtype in (torch.uint16, torch.uint32, torch.uint64)
]


@pytest.mark.skipif(not _has_zarr, reason="zarr>=3.0 not found.")
class TestZarrRoundTrip:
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
            source, filename=tmp_path / "nested.zarr", backend="zarr"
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

    def test_read_by_threads(self, tmp_path):
        # Several threads read one tensordict, as docs/source/thread_safety.rst
        # allows without a lock
        source = _nested_source()
        source.to_zarr(tmp_path / "file.zarr").close()
        td = from_zarr(tmp_path / "file.zarr", mode="r")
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

    def test_to_from_zarr(self, tmp_path):
        td = TensorDict(
            {
                "a": torch.arange(12, dtype=torch.float32).view(3, 4),
                "b": TensorDict(
                    {"c": torch.arange(60).view(3, 4, 5)},
                    batch_size=[3, 4, 5],
                ),
            },
            batch_size=[3, 4],
        )
        ptd = td.to_zarr(tmp_path / "store.zarr")
        assert isinstance(ptd, PersistentTensorDict)
        td_recon = TensorDict.from_zarr(tmp_path / "store.zarr")
        assert td_recon.batch_size == torch.Size([3, 4])
        assert td_recon["b"].batch_size == torch.Size([3, 4, 5])
        assert (td_recon["a"] == td["a"]).all()
        assert (td_recon["b", "c"] == td["b", "c"]).all()
        assert (td_recon.to_tensordict() == td).all()

    def test_keys_one_order(self, tmp_path):
        # #3749: zarr listed the keys in a new order on each call, so
        # zip(keys(), values()) paired keys with the values of other keys, and
        # keys(sort=True) did not sort
        source = TensorDict(
            {k: torch.full((2,), float(i)) for i, k in enumerate("fbdace")},
            batch_size=[2],
        )
        source["n"] = source.clone()
        # sorts between "n" and "n/a"
        source["n-b"] = torch.zeros(2)
        td = PersistentTensorDict.from_dict(
            source, filename=tmp_path / "td.zarr", backend="zarr"
        )
        try:
            for sub, ref in ((td, source), (td["n"], source["n"])):
                for args in ((), (True,), (True, True)):
                    orders = {tuple(sub.keys(*args)) for _ in range(20)}
                    assert len(orders) == 1, args
                    assert list(sub.keys(*args, sort=True)) == list(
                        ref.keys(*args, sort=True)
                    )
                    for key, value in zip(sub.keys(*args), sub.values(*args)):
                        assert (value == sub[key]).all(), key
        finally:
            td.close()

    def test_keys_consolidated_order(self, tmp_path):
        # #3749: a file opened read-only lists its keys from consolidated
        # metadata, in one order already: keys() keeps zarr's order there
        names = ["B", "a", "Z", "a-b", "1", "10", "2"]
        source = TensorDict(
            {k: torch.full((2,), float(i)) for i, k in enumerate(names)},
            batch_size=[2],
        )
        source["n"] = source.clone()
        path = tmp_path / "td.zarr"
        PersistentTensorDict.from_dict(source, filename=path, backend="zarr").close()
        root = zarr.open_group(str(path), mode="r")
        td = PersistentTensorDict(filename=path, backend="zarr", mode="r")
        try:
            for sub, group in ((td, root), (td["n"], root["n"])):
                assert list(sub.keys()) == list(group.keys())
                for key, value in zip(sub.keys(), sub.values()):
                    assert (value == sub[key]).all(), key
        finally:
            td.close()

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
        # #3435: a key with "/" silently replaced the entry at the same zarr path
        pytest.importorskip("zarr", minversion="3")
        if source == "dict":
            src = data
        else:
            src = TensorDict(data, batch_size=[3])
            if source == "lazy":
                src = lazy_stack([src, src.clone()])
        with pytest.raises(ValueError, match="replaced"):
            PersistentTensorDict.from_dict(src, tmp_path / "x.zarr", backend="zarr")

    def test_slash_key_alias_keeps_returning(self, tmp_path):
        # #3435: a "/" key that holds the same value as the nested key it maps
        # to, as after td.update(td.flatten_keys("/")), loses nothing: the
        # call returns, and the file reads back the nested key
        pytest.importorskip("zarr", minversion="3")
        td = TensorDict(
            {"obs": {"pos": torch.arange(3.0)}, "r": torch.ones(3)}, batch_size=[3]
        )
        td.update(td.flatten_keys("/"))
        out = td.to_zarr(tmp_path / "a.zarr")
        out.close()
        loaded = TensorDict.from_zarr(tmp_path / "a.zarr")
        assert set(loaded.keys(True, True)) == {("obs", "pos"), "r"}
        assert (loaded["obs", "pos"] == torch.arange(3.0)).all()

    @pytest.mark.parametrize("case", ["nan_lazy", "nan_clone", "numpy", "tensor"])
    def test_slash_key_alias_equal_nan_or_array_keeps_returning(self, tmp_path, case):
        # #3511: a "/" key that holds the same value as the nested key it maps
        # to raised when the value held a NaN or was an array non-tensor
        pytest.importorskip("zarr", minversion="3")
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
        td.to_zarr(tmp_path / "a.zarr").close()
        # an array non-tensor is pickled
        loaded = TensorDict.from_zarr(tmp_path / "a.zarr", allow_pickle=True)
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
        pytest.importorskip("zarr", minversion="3")
        td = TensorDict({"a": {"b": torch.tensor(first)}, "a/b": torch.tensor(second)})
        if raises:
            with pytest.raises(ValueError, match="replaced"):
                td.to_zarr(tmp_path / "a.zarr")
        else:
            td.to_zarr(tmp_path / "a.zarr").close()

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
        pytest.importorskip("zarr", minversion="3")
        td = TensorDict(a={"b": NonTensorData(make())})
        td["a/b"] = NonTensorData(make())
        td.to_zarr(tmp_path / "a.zarr").close()
        loaded = TensorDict.from_zarr(tmp_path / "a.zarr")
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
        pytest.importorskip("zarr", minversion="3")
        data = {"a": {"b": make()}, "a/b": make()}
        PersistentTensorDict.from_dict(
            data, tmp_path / "a.zarr", backend="zarr"
        ).close()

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
        pytest.importorskip("zarr", minversion="3")
        with pytest.raises(ValueError, match="replaced"):
            PersistentTensorDict.from_dict(make(), tmp_path / "a.zarr", backend="zarr")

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
        pytest.importorskip("zarr", minversion="3")
        with pytest.raises(ValueError, match="replaced"):
            PersistentTensorDict.from_dict(make(), tmp_path / "a.zarr", backend="zarr")

    @pytest.mark.parametrize(
        "first,second",
        [(1, 1.0), (True, 1), (torch.zeros(3), np.zeros(3))],
        ids=["int_float", "bool_int", "tensor_numpy"],
    )
    def test_slash_key_clash_mixed_types_raises(self, tmp_path, first, second):
        # #3511: raw values of different types keep raising, as with #3478
        pytest.importorskip("zarr", minversion="3")
        data = {"a": {"b": first}, "a/b": second}
        with pytest.raises(ValueError, match="replaced"):
            PersistentTensorDict.from_dict(data, tmp_path / "a.zarr", backend="zarr")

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

    def test_slash_key_clash_masked_array_keeps_raising(self, tmp_path):
        # #3511: masked arrays that differ only in their mask keep raising
        pytest.importorskip("zarr", minversion="3")
        td = TensorDict(a={"b": NonTensorData(np.ma.array([1.0, 2.0], mask=[0, 1]))})
        td["a/b"] = NonTensorData(np.ma.array([1.0, 2.0], mask=[0, 0]))
        with pytest.raises(ValueError, match="replaced"):
            td.to_zarr(tmp_path / "a.zarr")

    def test_slash_key_alias_readonly_numpy_no_warning(self, tmp_path):
        # #3511: comparing read-only arrays warns about nothing
        pytest.importorskip("zarr", minversion="3")
        first, second = np.arange(3.0), np.arange(3.0)
        first.flags.writeable = second.flags.writeable = False
        data = {"a": {"b": first}, "a/b": second}
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            same = tensordict_persistent._same_leaf_value(data, ("a", "b"), ("a/b",))
        assert same
        assert not record
        PersistentTensorDict.from_dict(
            data, tmp_path / "a.zarr", backend="zarr"
        ).close()

    @pytest.mark.parametrize("delta", [0, 1])
    def test_slash_key_nontensor_big_int(self, tmp_path, delta):
        # #3511: ints beyond int64 compare as Python ints: equal ones return,
        # different ones keep raising
        pytest.importorskip("zarr", minversion="3")
        td = TensorDict(a={"b": NonTensorData(2**70)})
        td["a/b"] = NonTensorData(2**70 + delta)
        if delta:
            with pytest.raises(ValueError, match="replaced"):
                td.to_zarr(tmp_path / "a.zarr")
        else:
            td.to_zarr(tmp_path / "a.zarr").close()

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
        pytest.importorskip("zarr", minversion="3")
        td = TensorDict(a={"b": NonTensorData(first())})
        td["a/b"] = NonTensorData(second())
        td.to_zarr(tmp_path / "a.zarr").close()

    @pytest.mark.parametrize(
        "make",
        [
            lambda: {"a": {"b": -0.0}, "a/b": 0.0},
            lambda: {"a": {"b": b"x" + b"1"}, "a/b": b"x" + b"1"},
            lambda: {"a": {"b": [[1, 2], [3]]}, "a/b": [[1, 2], [3]]},
            lambda: TensorDict(
                {
                    "a": {
                        "b": NonTensorData(
                            torch.tensor([float("nan")], dtype=torch.bfloat16)
                        )
                    },
                    "a/b": NonTensorData(
                        torch.tensor([float("nan")], dtype=torch.bfloat16)
                    ),
                }
            ),
        ],
        ids=["neg_zero", "bytes", "ragged", "bfloat16"],
    )
    def test_slash_key_alias_equal_same_type_keeps_returning(self, tmp_path, make):
        # #3511: equal values of one type return, as before #3478
        pytest.importorskip("zarr", minversion="3")
        PersistentTensorDict.from_dict(
            make(), tmp_path / "a.zarr", backend="zarr"
        ).close()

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
            lambda: {"a": {"b": [[1, 2], [3]]}, "a/b": [[1, 2], [4]]},
            lambda: TensorDict(
                {
                    "a": {
                        "b": NonTensorData(torch.tensor([1.0], dtype=torch.bfloat16))
                    },
                    "a/b": NonTensorData(2.0),
                }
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
            "ragged",
            "bfloat16",
        ],
    )
    def test_slash_key_clash_inexact_values_raises(self, tmp_path, make):
        # #3511: values that only a lossy conversion makes equal, such as
        # 2**53 + 1 and 2.0**53 or b"ab" and b"ab\x00", keep raising
        pytest.importorskip("zarr", minversion="3")
        with pytest.raises(ValueError, match="replaced"):
            PersistentTensorDict.from_dict(make(), tmp_path / "a.zarr", backend="zarr")

    def test_slash_key_without_collision(self, tmp_path):
        # #3435: a "/" key alone, or next to a disjoint group, keeps loading
        # as a nested key; a leaf before a "/" key under it keeps raising
        # zarr's error
        pytest.importorskip("zarr", minversion="3")
        z, o = torch.zeros(3), torch.ones(3)
        TensorDict({"c/d": z}, batch_size=[3]).to_zarr(tmp_path / "a.zarr")
        out = TensorDict.from_zarr(tmp_path / "a.zarr")
        assert set(out.keys(True, True)) == {("c", "d")}
        assert (out["c", "d"] == z).all()
        td = TensorDict({"c/d": z, "c": {"e": o}}, batch_size=[3])
        td.to_zarr(tmp_path / "b.zarr")
        out = TensorDict.from_zarr(tmp_path / "b.zarr")
        assert set(out.keys(True, True)) == {("c", "d"), ("c", "e")}
        assert (out["c", "d"] == z).all()
        assert (out["c", "e"] == o).all()
        with pytest.raises(TypeError, match="already exists"):
            TensorDict({"c": o, "c/d": z}, batch_size=[3]).to_zarr(tmp_path / "c.zarr")

    @pytest.mark.parametrize(
        "data,error",
        [
            ({"a": torch.ones(3), "a/": torch.zeros(3)}, TypeError),
            ({"": torch.zeros(3), "/": torch.ones(3)}, TypeError),
        ],
    )
    def test_slash_key_clash_keeps_zarr_error(self, tmp_path, data, error):
        # #3435: a clash that zarr rejects itself keeps its error
        pytest.importorskip("zarr", minversion="3")
        with pytest.raises(error) as excinfo:
            PersistentTensorDict.from_dict(data, tmp_path / "x.zarr", backend="zarr")
        assert type(excinfo.value) is error
        assert "replaced" not in str(excinfo.value)

    def test_empty_batch_size(self, tmp_path):
        td = TensorDict({"a": torch.randn(3)}, batch_size=[])
        td.to_zarr(tmp_path / "s.zarr")
        td_recon = TensorDict.from_zarr(tmp_path / "s.zarr")
        assert td_recon.batch_size == torch.Size([])
        assert (td_recon["a"] == td["a"]).all()

    @pytest.mark.parametrize("dtype", _ZARR_DTYPES, ids=[str(d) for d in _ZARR_DTYPES])
    def test_dtypes(self, tmp_path, dtype):
        if dtype.is_floating_point:
            value = torch.rand(3).to(dtype)
        elif dtype.is_complex:
            value = torch.complex(torch.rand(3), torch.rand(3)).to(dtype)
        elif dtype == torch.bool:
            value = torch.tensor([True, False, True])
        else:
            value = torch.arange(3).to(dtype)
        td = TensorDict({"x": value}, batch_size=[3])
        td.to_zarr(tmp_path / "s.zarr")
        td_recon = TensorDict.from_zarr(tmp_path / "s.zarr")
        assert td_recon["x"].dtype == dtype
        assert (td_recon["x"] == value).all()

    def test_bfloat16_raises(self, tmp_path):
        td = TensorDict({"x": torch.zeros(3, dtype=torch.bfloat16)}, batch_size=[3])
        with pytest.raises((TypeError, RuntimeError, ValueError)):
            td.to_zarr(tmp_path / "s.zarr")

    @pytest.mark.parametrize(
        "dtype", [torch.bfloat16, torch.complex32, torch.float8_e4m3fn], ids=str
    )
    def test_unsupported_dtype_error_names_entry(self, tmp_path, dtype):
        # #3265: the error named no key
        td = TensorDict(
            obs=TensorDict(w=torch.zeros(2, dtype=dtype), batch_size=[2]),
            batch_size=[2],
        )
        with pytest.raises(TypeError, match=r"\('obs', 'w'\).*zarr.*memmap"):
            td.to_zarr(tmp_path / "d.zarr")
        ztd = PersistentTensorDict(
            filename=tmp_path / "s.zarr", backend="zarr", mode="w"
        )
        with pytest.raises(TypeError, match=r"\('x', 'y'\).*zarr"):
            ztd["x", "y"] = torch.zeros(2, dtype=dtype)
        ztd.close()

    @pytest.mark.parametrize("layout", [torch.jagged, torch.strided], ids=str)
    def test_nested_tensor_error_names_entry(self, tmp_path, layout):
        # #3265: the error named no key
        nt = torch.nested.nested_tensor([torch.zeros(2), torch.zeros(3)], layout=layout)
        td = TensorDict(obs=TensorDict(j=nt, batch_size=[2]), batch_size=[2])
        with pytest.raises(RuntimeError, match=r"\('obs', 'j'\).*zarr.*nested"):
            td.to_zarr(tmp_path / "d.zarr")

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
        ztd = PersistentTensorDict(
            filename=tmp_path / "s.zarr", backend="zarr", mode="w"
        )
        with pytest.raises(err, match=rf"\('x', 'y'\).*zarr.*{hint}") as info:
            ztd["x", "y"] = make()
        assert "numpy dtypes only" not in str(info.value)
        ztd.close()

    def test_names_roundtrip(self, tmp_path):
        td = TensorDict({"a": torch.randn(3, 4)}, batch_size=[3, 4], names=["x", "y"])
        td.to_zarr(tmp_path / "s.zarr")
        td_recon = TensorDict.from_zarr(tmp_path / "s.zarr")
        assert td_recon.names == ["x", "y"]

    def test_from_dict_keeps_names_of_flat_source(self, tmp_path):
        # from_dict dropped the names of a source without a nested entry
        td = TensorDict(a=torch.ones(4, 3), batch_size=[4, 3], names=["t", "e"])
        ztd = PersistentTensorDict.from_dict(td, tmp_path / "s.zarr", backend="zarr")
        assert ztd.names == ["t", "e"]
        ztd.close()
        ztd = PersistentTensorDict.from_zarr(tmp_path / "s.zarr")
        assert ztd.names == ["t", "e"]
        ztd.close()
        # a batch size with other dims than the source still returns
        ztd = PersistentTensorDict.from_dict(
            td, tmp_path / "b.zarr", backend="zarr", batch_size=[4]
        )
        assert ztd.batch_size == torch.Size([4])
        ztd.close()

    def test_named_store_new_batch_dims(self, tmp_path):
        # a store written with names raised in reshape, apply with a batch size
        # of other dims, and sum over all dims: they give the dense result
        td = TensorDict(
            a=torch.arange(12.0).reshape(4, 3), batch_size=[4, 3], names=["t", "e"]
        )
        td.to_zarr(tmp_path / "s.zarr")
        ztd = PersistentTensorDict.from_zarr(tmp_path / "s.zarr")
        for op in (
            lambda t: t.reshape(-1),
            lambda t: t.apply(lambda x: x[:, 0], batch_size=[4]),
            lambda t: t.apply(lambda x: x.unsqueeze(-1), batch_size=[4, 3, 1]),
            lambda t: t.sum(0),
            lambda t: t.sum(),
        ):
            result, expected = op(ztd), op(td)
            assert result.batch_size == expected.batch_size
            assert result.names == expected.names
            torch.testing.assert_close(result["a"], expected["a"])
        ztd.close()

    def test_named_store_empty_recurse_names_nested(self, tmp_path):
        # empty(True, batch_size=...) gave a named root an unnamed group
        td = TensorDict(
            a=torch.zeros(4, 3),
            n=TensorDict(x=torch.zeros(4, 3, 2), batch_size=[4, 3, 2]),
            batch_size=[4, 3],
            names=["t", "e"],
        )
        td.to_zarr(tmp_path / "s.zarr")
        ztd = PersistentTensorDict.from_zarr(tmp_path / "s.zarr")
        result = ztd.empty(True, batch_size=[4, 3])
        assert result.names == ["t", "e"]
        assert result["n"].names[:2] == ["t", "e"]
        ztd.close()

    def test_named_store_reshape_drops_names(self, tmp_path):
        # reshape to as many dims kept the stored names, on dims of other data
        td = TensorDict(
            a=torch.arange(12.0).reshape(4, 3),
            n=TensorDict(x=torch.zeros(4, 3, 2), batch_size=[4, 3, 2]),
            batch_size=[4, 3],
            names=["t", "e"],
        )
        td.to_zarr(tmp_path / "s.zarr")
        ztd = PersistentTensorDict.from_zarr(tmp_path / "s.zarr")
        for locked in (False, True):
            if locked:
                ztd.lock_()
            result, expected = ztd.reshape(3, 4), td.reshape(3, 4)
            assert result.names == expected.names == [None, None]
            assert result["n"].names == expected["n"].names
            assert result.is_locked is locked
            torch.testing.assert_close(result["a"], expected["a"])
        result, expected = ztd["n"].reshape(2, 3, 4), td["n"].reshape(2, 3, 4)
        assert result.names == expected.names
        ztd.close()

    def test_explicit_batch_size(self, tmp_path):
        td = TensorDict({"a": torch.randn(3, 4)}, batch_size=[3, 4])
        td.to_zarr(tmp_path / "s.zarr")
        td_recon = TensorDict.from_zarr(tmp_path / "s.zarr", batch_size=torch.Size([3]))
        assert td_recon.batch_size == torch.Size([3])

    def test_batch_size_setter_incompatible(self, tmp_path):
        # as on a TensorDict, an incompatible batch size raises and the old
        # one stays
        td = TensorDict({"a": torch.zeros(3, 4)}, batch_size=[3])
        ztd = td.to_zarr(tmp_path / "s.zarr")
        with pytest.raises(RuntimeError, match="batch size and array size mismatch"):
            ztd.batch_size = [5]
        assert ztd.batch_size == (3,)
        with pytest.raises(RuntimeError, match="batch size and array size mismatch"):
            ztd.to(batch_size=[5])
        assert ztd.batch_size == (3,)
        ztd.batch_size = [3, 4]
        assert ztd.batch_size == (3, 4)

    def test_foreign_store_inference(self, tmp_path):
        # a store written by raw zarr, without tensordict metadata
        root = zarr.open_group(str(tmp_path / "foreign.zarr"), mode="w")
        arr = root.create_array("x", shape=(3, 4), dtype="float32")
        arr[...] = np.random.randn(3, 4)
        g = root.create_group("sub")
        arr2 = g.create_array("y", shape=(3, 4, 5), dtype="int64")
        arr2[...] = np.arange(60).reshape(3, 4, 5)
        td = TensorDict.from_zarr(tmp_path / "foreign.zarr")
        assert td.batch_size == torch.Size([3, 4])
        assert td["sub"].batch_size == torch.Size([3, 4, 5])

    def test_group_added_by_another_tool(self, tmp_path):
        # #3263: a group without a stored batch size takes that of the root
        path = str(tmp_path / "s.zarr")
        TensorDict(a=torch.zeros(3), batch_size=[3]).to_zarr(path)
        root = zarr.open_group(path, mode="r+")
        root.create_group("tg").create_array("v", data=np.zeros((3, 9)))
        zarr.consolidate_metadata(path)
        td = TensorDict.from_zarr(path)
        assert td.batch_size == torch.Size([3])
        assert td["tg"].batch_size == torch.Size([3])
        assert td[0]["tg"].batch_size == torch.Size([])
        assert td[0]["tg", "v"].shape == torch.Size([9])
        assert [row["tg"].batch_size for row in td.unbind(0)] == [torch.Size([])] * 3

    @pytest.mark.parametrize(
        "kwargs", [{"batch_dims": 2}, {"auto_batch_size": True}], ids=["dims", "auto"]
    )
    def test_resized_with_group_added_by_another_tool(self, tmp_path, kwargs):
        # #3263: with batch_dims or auto_batch_size, an empty group that
        # another tool added keeps the batch size [] of 0.16, so expand works
        path = str(tmp_path / "s.zarr")
        TensorDict(a=torch.zeros(3, 2), batch_size=[3]).to_zarr(path)
        zarr.open_group(path, mode="r+").create_group("e")
        zarr.consolidate_metadata(path)
        td = TensorDict.from_zarr(path, **kwargs)
        # the root's inferred batch size depends on the order in which zarr
        # lists the members, which zarr 3.1.1 changes between processes
        assert td["e"].batch_size == ()
        batch_size = td.batch_size
        assert td.expand(2, *batch_size).batch_size == (2, *batch_size)

    def test_foreign_store_non_tensor_only(self, tmp_path):
        # a store without tensordict metadata whose groups hold only string
        # columns loads with no batch dims (#3411)
        path = str(tmp_path / "foreign.zarr")
        root = zarr.open_group(path, mode="w")
        root.create_array("s", shape=(4,), dtype=str)[:] = ["a", "b", "c", "d"]
        sub = root.create_group("sub")
        sub.create_array("t", shape=(4,), dtype=str)[:] = ["e", "f", "g", "h"]
        root.create_group("empty")
        for td in (
            PersistentTensorDict.from_zarr(path),
            TensorDict.from_zarr(path),
            PersistentTensorDict.from_zarr(path, non_tensor_as_stack=True),
        ):
            assert td.batch_size == ()
            assert td["sub"].batch_size == ()
            assert td["empty"].batch_size == ()
            assert td["s"].tolist() == ["a", "b", "c", "d"]
            assert td["sub", "t"].tolist() == ["e", "f", "g", "h"]

    def test_auto_batch_size(self, tmp_path):
        td = TensorDict({"a": torch.randn(3, 4)}, batch_size=[3, 4])
        td.to_zarr(tmp_path / "s.zarr")
        td_recon = TensorDict.from_zarr(
            tmp_path / "s.zarr", auto_batch_size=True, batch_dims=1
        )
        assert td_recon.batch_size == torch.Size([3])

    def test_auto_batch_size_persistent(self, tmp_path):
        td = TensorDict({"a": torch.randn(3, 4)}, batch_size=[3, 4])
        td.to_zarr(tmp_path / "s.zarr")
        td_recon = PersistentTensorDict.from_zarr(
            tmp_path / "s.zarr", auto_batch_size=True, batch_dims=1
        )
        assert type(td_recon) is PersistentTensorDict
        assert td_recon.batch_size == torch.Size([3])

    @pytest.mark.parametrize("batch_dims", [None, 0, 1, 2, 3])
    def test_auto_batch_size_names(self, tmp_path, batch_dims):
        # #3413: the stored names were kept as they were, fewer or more than
        # the inferred batch dims, where auto_batch_size_ pads or cuts them
        td = TensorDict(
            a=torch.zeros(2, 3, 4, 5),
            b=TensorDict(
                c=torch.zeros(2, 3, 4, 6), batch_size=[2, 3], names=["t", "u"]
            ),
            batch_size=[2],
            names=["t"],
        )
        td.to_zarr(tmp_path / "s.zarr")
        ztd = PersistentTensorDict.from_zarr(
            tmp_path / "s.zarr", auto_batch_size=True, batch_dims=batch_dims
        )
        expected = td.clone().auto_batch_size_(batch_dims=batch_dims)
        for sub, ref in ((ztd, expected), (ztd["b"], expected["b"])):
            assert sub.batch_size == ref.batch_size
            assert sub.names == ref.names
        assert ztd.to_tensordict().names == expected.names
        ztd.close()

    def test_free_function(self, tmp_path):
        from tensordict import from_zarr

        td = TensorDict({"a": torch.randn(3)}, batch_size=[3])
        td.to_zarr(tmp_path / "s.zarr")
        td_recon = from_zarr(tmp_path / "s.zarr")
        assert (td_recon["a"] == td["a"]).all()

    # #4314: the dtype option is the dtype of each new array, as in h5
    @pytest.mark.parametrize(
        "route", ["set", "update", "sub", "from_dict", "to_zarr", "group", "clone"]
    )
    @pytest.mark.parametrize(
        "kwargs,source,expected",
        [
            ({"dtype": "<f4"}, torch.float64, torch.float32),
            ({"dtype": np.float32, "chunks": 2}, torch.float64, torch.float32),
            ({"dtype": "int64"}, torch.float64, torch.int64),
            ({"dtype": None}, torch.float32, torch.float32),
        ],
        ids=["f4", "np_float32_chunks", "int64", "none"],
    )
    def test_dtype_option(self, tmp_path, route, kwargs, source, expected):
        import zarr

        value = torch.tensor([1.0, -2.0, 3.0], dtype=source)
        path = tmp_path / "s.zarr"
        source = TensorDict(x=value, n=TensorDict(), batch_size=[])
        if route == "from_dict":
            td = PersistentTensorDict.from_dict(
                source, filename=path, backend="zarr", **kwargs
            )
            y = td["x"]
        elif route == "to_zarr":
            y = source.to_zarr(path, **kwargs)["x"]
        elif route == "clone":
            source.to_zarr(path)
            td = PersistentTensorDict(
                filename=path, backend="zarr", mode="r", batch_size=[], **kwargs
            )
            y = td.clone(newfile=tmp_path / "c.zarr")["x"]
        else:
            if route == "group":
                td = PersistentTensorDict(
                    group=zarr.open_group(path, mode="w"),
                    backend="zarr",
                    batch_size=[],
                    **kwargs,
                )
            else:
                td = PersistentTensorDict(
                    filename=path, backend="zarr", mode="w", batch_size=[], **kwargs
                )
            if route == "update":
                td.update({"y": value})
                y = td["y"]
            elif route == "sub":
                td.create_nested("n")
                td["n"].set("b", value)
                y = td["n", "b"]
            else:
                y = td.set("y", value)["y"]
        assert y.dtype == expected
        assert y.tolist() == [1, -2, 3]

    # #4314: values that the dtype option cannot hold raise, as in h5, and keep
    # the old array
    @pytest.mark.parametrize(
        "dtype,value",
        [
            ("<U1", torch.tensor([1.5, 2.5])),
            ("<f4", NonTensorStack("a", "bb")),
            ("bool", torch.tensor([0.5, 2.5])),
        ],
        ids=["str_dtype_float", "float_dtype_strings", "bool_dtype_float"],
    )
    def test_dtype_option_refuses(self, tmp_path, dtype, value):
        path = tmp_path / "s.zarr"
        TensorDict(x=torch.zeros(2), batch_size=[2]).to_zarr(path)
        td = PersistentTensorDict(
            filename=path, backend="zarr", mode="r+", batch_size=[2], dtype=dtype
        )
        for key in ("x", "y"):
            with pytest.raises(TypeError, match="Cannot store values of dtype"):
                td.set(key, value)
        assert td["x"].tolist() == [0, 0]
        assert "y" not in td.keys()

    # #4314: a number that the integer dtype option cannot hold raises, as on
    # main, instead of wrapping; one that it can hold is stored as h5 stores it
    @pytest.mark.parametrize("route", ["set", "clone"])
    @pytest.mark.parametrize(
        "dtype,value,expected",
        [
            ("int8", torch.tensor([2, 300]), None),
            ("uint8", torch.tensor([1.5, -2.5], dtype=torch.float64), None),
            ("int8", torch.tensor([0, 255], dtype=torch.uint8), None),
            ("int64", torch.tensor([1.0, float("nan")], dtype=torch.float64), None),
            ("int8", torch.tensor([2, -1]), [2, -1]),
            ("uint8", torch.tensor([1.5, 3.0], dtype=torch.float64), [1, 3]),
            ("bool", torch.tensor([0, 2]), [False, True]),
        ],
        ids=[
            "i64_300_int8",
            "f64_neg_uint8",
            "u8_255_int8",
            "f64_nan_int64",
            "i64_int8",
            "f64_uint8",
            "i64_bool",
        ],
    )
    def test_dtype_option_integer_range(self, tmp_path, route, dtype, value, expected):
        path = tmp_path / "s.zarr"
        if route == "clone":
            TensorDict(y=value, batch_size=[]).to_zarr(path)
            td = PersistentTensorDict(
                filename=path, backend="zarr", mode="r", batch_size=[], dtype=dtype
            )
            write = lambda: td.clone(newfile=tmp_path / "c.zarr")
        else:
            td = PersistentTensorDict(
                filename=path, backend="zarr", mode="w", batch_size=[], dtype=dtype
            )
            write = lambda: td.set("y", value)
        if expected is None:
            with pytest.raises(TypeError, match="Cannot store values from"):
                write()
            if route == "set":
                assert "y" not in td.keys()
        else:
            y = write()["y"]
            assert y.dtype == getattr(torch, dtype)
            assert y.tolist() == expected

    # #4314: a cloned non-tensor value keeps its encoding
    def test_dtype_option_clone_non_tensor(self, tmp_path):
        path = tmp_path / "s.zarr"
        TensorDict(
            x=torch.ones(2, dtype=torch.float64),
            s=NonTensorData("hello"),
            i=NonTensorStack(1, 2),
            batch_size=[2],
        ).to_zarr(path)
        td = PersistentTensorDict(
            filename=path, backend="zarr", mode="r", batch_size=[2], dtype="<f4"
        )
        clone = td.clone(newfile=tmp_path / "c.zarr")
        assert clone["x"].dtype == torch.float32
        assert clone["s"] == "hello"
        assert clone["i"].tolist() == [1, 2]


class _BytesSubclass(bytes):
    pass


@pytest.mark.skipif(not _has_zarr, reason="zarr>=3.0 not found.")
class TestZarrNonTensor:
    @pytest.mark.parametrize("allow_pickle", [None, True, False])
    @pytest.mark.parametrize("stack", [False, True])
    @pytest.mark.parametrize("factory", ["constructor", "persistent", "tensor", "free"])
    def test_pickle_read_policy(
        self, tmp_path, monkeypatch, allow_pickle, stack, factory
    ):
        value = (
            NonTensorStack(_CustomNonTensor(), {1, 2})
            if stack
            else NonTensorData(_CustomNonTensor(), batch_size=[2])
        )
        path = tmp_path / "policy.zarr"
        TensorDict({"obj": value, "json": "text", "x": torch.zeros(2)}, [2]).to_zarr(
            path
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            if factory == "constructor":
                td = PersistentTensorDict(
                    filename=path,
                    backend="zarr",
                    batch_size=[2],
                    allow_pickle=allow_pickle,
                )
            else:
                loader = {
                    "persistent": PersistentTensorDict.from_zarr,
                    "tensor": TensorDict.from_zarr,
                    "free": from_zarr,
                }[factory]
                td = loader(path, allow_pickle=allow_pickle)
            assert td["json"] == "text"
            assert td["x"].shape == (2,)
        if not allow_pickle:
            # None rejects pickle as False does (since TensorDict 0.17)

            def unexpected_loads(*args, **kwargs):
                pytest.fail("pickle.loads must not be called")

            monkeypatch.setattr("tensordict.persistent.pickle.loads", unexpected_loads)
            with pytest.raises(RuntimeError, match="allow_pickle=True"):
                td["obj"]
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("error", FutureWarning)
                actual = td["obj"]
                assert actual == (value.tolist() if stack else value.data)

    @pytest.mark.parametrize("allow_pickle", [None, True, False])
    @pytest.mark.parametrize(
        "operation",
        ["nested", "index", "get_at", "clone", "copy", "to", "pickle", "locked"],
    )
    def test_pickle_policy_propagation(self, tmp_path, allow_pickle, operation):
        path = tmp_path / "policy.zarr"
        TensorDict(
            {("nested", "obj"): NonTensorData(_CustomNonTensor(), batch_size=[2])},
            [2],
        ).to_zarr(path)
        td = PersistentTensorDict.from_zarr(path, allow_pickle=allow_pickle)
        # Exercise both cached nested views and those reconstructed from metadata.
        td["nested"]
        key = ("nested", "obj")
        if operation == "nested":
            td, key = td["nested"], "obj"
        elif operation == "index":
            td = td[0]
        elif operation == "clone":
            td = td.clone(recurse=False)
        elif operation == "copy":
            td = td.clone(newfile=tmp_path / "copy.zarr")
        elif operation == "to":
            td = td.to("cpu")
        elif operation == "pickle":
            td = pickle.loads(pickle.dumps(td))
        elif operation == "locked":
            td.lock_()
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            if not allow_pickle:
                with pytest.raises(RuntimeError, match="allow_pickle=True"):
                    td.get_at(key, 0) if operation == "get_at" else td[key]
            else:
                result = td.get_at(key, 0) if operation == "get_at" else td[key]
                assert (
                    result.data if is_non_tensor(result) else result
                ) == _CustomNonTensor()

    def test_pickle_refusal_names_node(self, tmp_path):
        # #3924: the refusal names the zarr node that it refused
        path = tmp_path / "named.zarr"
        TensorDict(
            {("nested", "obj"): NonTensorData(_CustomNonTensor(), batch_size=[2])},
            [2],
        ).to_zarr(path)
        td = PersistentTensorDict.from_zarr(path, allow_pickle=False)
        with pytest.raises(RuntimeError, match="allow_pickle=True") as err:
            td["nested", "obj"]
        assert str(err.value).endswith("Refused node: '/nested/obj'")

    def test_pickle_policy_old_state(self, tmp_path):
        path = tmp_path / "old.zarr"
        TensorDict({"obj": _CustomNonTensor()}, []).to_zarr(path)
        td = PersistentTensorDict.from_zarr(path)
        state = td.__getstate__()
        del state["_backend"].allow_pickle
        restored = PersistentTensorDict.__new__(PersistentTensorDict)
        restored.__setstate__(state)
        # an old pickle gets the default, which rejects pickled values
        with pytest.raises(RuntimeError, match="allow_pickle=True"):
            restored["obj"]

    @pytest.mark.parametrize(
        "marker",
        [{}, {"encoding": "other"}, {"encoding": None}, {"encoding": {}}, "pickle"],
    )
    @pytest.mark.parametrize("allow_pickle", [None, True, False])
    def test_unknown_non_tensor_encoding(
        self, tmp_path, monkeypatch, marker, allow_pickle
    ):
        path = tmp_path / "encoding.zarr"
        TensorDict({"obj": _CustomNonTensor()}, []).to_zarr(path)
        td = PersistentTensorDict.from_zarr(path, mode="r+", allow_pickle=allow_pickle)
        td.file["obj"].attrs["__tensordict_non_tensor__"] = marker

        def unexpected_loads(*args, **kwargs):
            pytest.fail("pickle.loads must not be called for an unknown encoding")

        monkeypatch.setattr("tensordict.persistent.pickle.loads", unexpected_loads)
        with pytest.raises(ValueError, match="Unknown zarr non-tensor encoding"):
            td["obj"]

    @pytest.mark.parametrize("writer", ["to_zarr", "from_dict"])
    @pytest.mark.parametrize("allow_pickle", [None, True, False])
    def test_pickle_policy_writer(self, tmp_path, writer, allow_pickle):
        path = tmp_path / "written.zarr"
        td = TensorDict({"obj": _CustomNonTensor()}, [])
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            if writer == "to_zarr":
                written = td.to_zarr(path, allow_pickle=allow_pickle)
            else:
                written = PersistentTensorDict.from_dict(
                    td, path, backend="zarr", allow_pickle=allow_pickle
                )
            if allow_pickle is False:
                with pytest.raises(RuntimeError, match="allow_pickle=True"):
                    written["obj"]
            else:
                assert written["obj"] == _CustomNonTensor()
        # Neither an independent reader nor append mode inherits writer trust.
        for mode in ("r", "a"):
            reopened = from_zarr(path, mode=mode)
            with pytest.raises(RuntimeError, match="allow_pickle=True"):
                reopened["obj"]

    @pytest.mark.parametrize(
        "factory", ["constructor", "from_zarr", "free", "from_dict", "to_zarr"]
    )
    @pytest.mark.parametrize("invalid", [0, 1, "yes", [], np.bool_(True)])
    def test_pickle_policy_validation(self, tmp_path, factory, invalid):
        path = tmp_path / "invalid.zarr"
        td = TensorDict({"x": torch.zeros(2)}, [2])
        with pytest.raises(TypeError, match="allow_pickle must be a bool or None"):
            if factory == "constructor":
                PersistentTensorDict(
                    filename=path, backend="zarr", mode="w", allow_pickle=invalid
                )
            elif factory == "from_zarr":
                TensorDict.from_zarr(path, allow_pickle=invalid)
            elif factory == "free":
                from_zarr(path, allow_pickle=invalid)
            elif factory == "from_dict":
                PersistentTensorDict.from_dict(
                    td, path, backend="zarr", allow_pickle=invalid
                )
            else:
                td.to_zarr(path, allow_pickle=invalid)
        assert not path.exists()

    def test_zarr_nontensor(self, tmpdir):
        path = Path(tmpdir) / "store.zarr"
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
        ztd = PersistentTensorDict.from_dict(td, filename=path, backend="zarr")
        assert "c" in ztd.keys(is_leaf=_is_leaf_nontensor)
        assert "c" in ztd.keys()
        assert "c" in ztd
        # unlike h5, strings round-trip as str, not bytes
        assert ztd["c"] == "a string!"
        assert ztd.get("c").batch_size == (10,)
        assert ("d", "e") in ztd.keys(True, True, is_leaf=_is_leaf_nontensor)
        assert ("d", "e") in ztd
        assert ztd["d", "e"] == "another string!"
        assert ztd.get(("d", "e")).batch_size == (10,)

        ztd.set("f", NonTensorData(1, batch_size=[10]))
        assert ztd["f"] == 1
        ztd.set(("g", "h"), NonTensorData(1, batch_size=[10]))
        assert ztd["g", "h"] == 1

        td_recover = ztd.to_tensordict()
        assert is_non_tensor(td_recover.get("c"))
        assert is_non_tensor(td_recover.get(("d", "e")))
        assert is_non_tensor(td_recover.get("f"))
        assert is_non_tensor(td_recover.get(("g", "h")))

    def test_pickle_encoded_object(self, tmp_path):
        td = TensorDict({"a": torch.zeros(3)}, batch_size=[3])
        ztd = td.to_zarr(tmp_path / "s.zarr")
        ztd.set("obj", NonTensorData(_CustomNonTensor(), batch_size=[3]))
        assert ztd["obj"] == _CustomNonTensor()

    def test_nontensor_is_marked(self, tmp_path):
        td = TensorDict({"c": "a string!"}, [])
        td.to_zarr(tmp_path / "s.zarr")
        root = zarr.open_group(str(tmp_path / "s.zarr"), mode="r")
        assert root["c"].attrs.get("__tensordict_non_tensor__") is not None
        assert root["c"].dtype == np.dtype("uint8")

    def test_clone_string_stack(self, tmp_path):
        td = TensorDict(text=NonTensorStack("x", "yy"), batch_size=[2])
        ztd = td.to_zarr(tmp_path / "source.zarr")
        clone = ztd.clone(newfile=tmp_path / "copy.zarr")
        assert clone["text"].tolist() == ["x", "yy"]
        assert ztd["text"].tolist() == ["x", "yy"]

    @pytest.mark.parametrize("nested", [False, True])
    def test_rename_string_stack(self, tmp_path, nested):
        key = ("old", "text") if nested else "old"
        td = TensorDict({key: NonTensorStack("x", "yy")}, batch_size=[2])
        ztd = td.to_zarr(tmp_path / "source.zarr")
        ztd.rename_key_("old", "new")
        assert "old" not in ztd.keys()
        new_key = ("new", "text") if nested else "new"
        assert ztd[new_key].tolist() == ["x", "yy"]

    def test_nontensor_stack(self, tmp_path):
        # one value per row is written as an array of the stack's shape (a
        # payload if the values are not strings) and read back as a
        # NonTensorStack (#2544)
        grid = NonTensorStack(*(NonTensorStack(f"{i}0", f"{i}1") for i in range(3)))
        td = TensorDict(
            {
                "x": torch.zeros(3),
                "text": NonTensorStack("a", "b", "c"),
                ("n", "y"): torch.zeros(3, 2),
                ("n", "grid"): grid,
                "dicts": NonTensorStack({"a": 1}, {"b": 2}, {"c": 3}),
            },
            [3],
        )
        ztd = td.to_zarr(tmp_path / "s.zarr")
        # a stack is written whole: an in-place write raises
        with pytest.raises(RuntimeError, match="in place"):
            ztd.set_at_("text", "q", 0)
        ztd.close()
        root = zarr.open_group(str(tmp_path / "s.zarr"), mode="r")
        assert root["text"].shape == (3,)
        assert root["text"].attrs["__tensordict_stack__"] == [3]
        assert root["n/grid"].shape == (3, 2)
        ztd = PersistentTensorDict.from_zarr(tmp_path / "s.zarr", mode="r+")
        assert ztd.entry_class("text") is NonTensorStack
        text = ztd.get("text")
        assert isinstance(text, NonTensorStack)
        assert text.batch_size == (3,)
        assert text.tolist() == ["a", "b", "c"]
        assert ztd[1]["text"] == "b"
        assert ztd.get(("n", "grid")).batch_size == (3, 2)
        assert ztd.get(("n", "grid")).tolist() == grid.tolist()
        assert ztd[2]["n", "grid"] == ["20", "21"]
        assert ztd.get("dicts").tolist() == [{"a": 1}, {"b": 2}, {"c": 3}]
        assert ztd.to_tensordict()["text"] == ["a", "b", "c"]
        ztd["text"] = NonTensorStack("x", "yy", "z")
        assert ztd.get("text").tolist() == ["x", "yy", "z"]
        ztd.close()

    @pytest.mark.parametrize("method", ["apply_", "apply", "named_apply"])
    def test_apply_inplace_keeps_nontensor(self, tmp_path, method):
        # #3733: an in-place apply wrote some tensors, then raised a TypeError
        # at the non-tensor entry
        td = TensorDict(a=torch.zeros(2), b=torch.zeros(2), batch_size=[2])
        td["s"] = NonTensorData("text", batch_size=[2])
        ztd = td.to_zarr(tmp_path / "s.zarr")
        if method == "apply_":
            result = ztd.apply_(lambda x: x + 1)
        elif method == "apply":
            result = ztd.apply(lambda x: x + 1, inplace=True)
        else:
            result = ztd.named_apply(lambda name, x: x + 1, inplace=True)
        assert result is ztd
        assert ztd["a"].tolist() == [1.0, 1.0]
        assert ztd["b"].tolist() == [1.0, 1.0]
        assert ztd["s"] == "text"
        ztd.close()

    @pytest.mark.parametrize("method", ["set_", "set", "update"])
    @pytest.mark.parametrize("value", ["new", 1234, {9}])
    @pytest.mark.parametrize("key", ["s", ("n", "s")])
    def test_set_nontensor_inplace(self, tmp_path, method, value, key):
        # #3733: an in-place write of a non-tensor value raised a TypeError
        td = TensorDict(a=torch.zeros(2), batch_size=[2])
        td[key] = NonTensorData("old", batch_size=[2])
        path = tmp_path / "s.zarr"
        ztd = td.to_zarr(path)
        written = value if isinstance(value, str) else NonTensorData(value, [2])
        if method == "set_":
            result = ztd.set_(key, written)
        elif method == "set":
            result = ztd.set(key, written, inplace=True)
        else:
            result = ztd.update({key: written}, inplace=True)
        assert result is ztd
        assert ztd[key] == value
        assert ztd.get(key).batch_size == (2,)
        ztd.close()
        ztd = PersistentTensorDict.from_zarr(path, allow_pickle=True)
        assert ztd.entry_class(key) is NonTensorData
        assert ztd[key] == value
        assert ztd["a"].tolist() == [0.0, 0.0]
        ztd.close()

    @pytest.mark.parametrize("dtype", [str, "U3"])
    @pytest.mark.parametrize("method", ["set_", "set", "setitem"])
    def test_set_foreign_string_array_inplace(self, tmp_path, dtype, method):
        # #3763: an in-place write into a string column of a foreign store
        # wrote the repr of the encoded payload instead of the string.
        path = tmp_path / "foreign.zarr"
        root = zarr.open_group(str(path), mode="w")
        root.create_array("x", data=np.arange(2, dtype=np.float32))
        column = root.create_array("labels", shape=(2,), dtype=dtype)
        column[:] = ["old", "xyz"]
        original_dtype = column.dtype

        td = PersistentTensorDict.from_zarr(path, mode="r+")
        if method == "set_":
            td.set_("labels", "new")
        elif method == "set":
            td.set("labels", "new", inplace=True)
        else:
            td["labels"] = "new"
        td.close()

        reopened = zarr.open_group(str(path), mode="r")
        assert reopened["labels"].dtype == original_dtype
        assert not reopened["labels"].attrs
        assert reopened["labels"][:].tolist() == ["new", "new"]
        assert reopened["x"][:].tolist() == [0.0, 1.0]

    # #3816: apply_ wrote an object repr into a string column that zarr wrote
    @pytest.mark.parametrize("dtype", [str, "U3"])
    @pytest.mark.parametrize(
        "method", ["apply_", "apply", "named_apply", "set_", "set_nested"]
    )
    @pytest.mark.parametrize("marked", [False, True])
    def test_inplace_foreign_string_array(self, tmp_path, dtype, method, marked):
        path = tmp_path / "foreign.zarr"
        td = TensorDict(x=torch.zeros(3), batch_size=[3])
        if marked:
            # a string that tensordict wrote, in the same store (#3762)
            td["s"] = NonTensorData("text", batch_size=[3])
        td.to_zarr(path).close()
        root = zarr.open_group(str(path), mode="a")
        group = root.create_group("g") if method == "set_nested" else root
        column = group.create_array("names", shape=(3,), dtype=dtype)
        column[:] = ["ann", "bob", "cy"]
        original_dtype = column.dtype
        expected = ["ann", "bob", "cy"]
        x = [1.0, 1.0, 1.0]

        td = PersistentTensorDict.from_zarr(path, mode="r+")
        if method == "apply_":
            result = td.apply_(lambda x: x + 1)
        elif method == "apply":
            result = td.apply(lambda x: x + 1, inplace=True)
        elif method == "named_apply":
            result = td.named_apply(lambda name, x: x + 1, inplace=True)
        else:
            key = ("g", "names") if method == "set_nested" else "names"
            # a string longer than the fixed width is cut to it
            result = td.set_(key, np.array(["xx", "yy", "zzzz"]))
            expected = ["xx", "yy", "zzz" if dtype == "U3" else "zzzz"]
            x = [0.0, 0.0, 0.0]
        assert result is td
        td.close()

        reopened = zarr.open_group(str(path), mode="r", use_consolidated=False)
        column = reopened["g"]["names"] if method == "set_nested" else reopened["names"]
        assert column.dtype == original_dtype
        assert not column.attrs
        assert column[:].tolist() == expected
        assert reopened["x"][:].tolist() == x
        if marked:
            td = PersistentTensorDict.from_zarr(path)
            assert td["s"] == "text"
            td.close()

    def test_inplace_foreign_string_array_misfit(self, tmp_path):
        # #3816: an array of strings that does not fit the column raises, and
        # the column keeps its strings
        path = tmp_path / "foreign.zarr"
        root = zarr.open_group(str(path), mode="w")
        root.create_array("names", shape=(3,), dtype=str)[:] = ["ann", "bob", "cy"]
        td = PersistentTensorDict.from_zarr(path, mode="r+")
        with pytest.raises(RuntimeError, match="Cannot write a value of shape"):
            td.set_("names", np.array(["xx", "yy"]))
        td.close()
        reopened = zarr.open_group(str(path), mode="r")
        assert reopened["names"][:].tolist() == ["ann", "bob", "cy"]

    def test_inplace_foreign_string_array_tensor_list(self, tmp_path):
        # #3816: a list that is not all strings is not handed to numpy, which
        # raises on tensors that require grad: the write names the list (#3851),
        # and the column keeps its strings
        path = tmp_path / "foreign.zarr"
        root = zarr.open_group(str(path), mode="w")
        root.create_array("names", shape=(3,), dtype="U3")[:] = ["ann", "bob", "cy"]
        td = PersistentTensorDict.from_zarr(path, mode="r+")
        value = NonTensorData([torch.zeros(1, requires_grad=True)] * 3, batch_size=[3])
        with pytest.raises(TypeError, match="Cannot write a value of type list"):
            td.set_("names", value)
        td.close()
        reopened = zarr.open_group(str(path), mode="r")
        assert reopened["names"][:].tolist() == ["ann", "bob", "cy"]

    # #3874: a whole-column write of a Fortran-ordered array of strings into a
    # single-chunk column put the strings in the wrong cells with zarr < 3.3
    @pytest.mark.parametrize("kind", ["U", "object", "masked", "matrix"])
    @pytest.mark.parametrize("layout", ["fortran", "transpose"])
    @pytest.mark.parametrize("method", ["set_", "setitem", "set_at_"])
    def test_set_foreign_string_array_fortran(self, tmp_path, kind, layout, method):
        path = tmp_path / "foreign.zarr"
        root = zarr.open_group(str(path), mode="w")
        root.create_array("names", shape=(2, 3), dtype=str)[...] = np.array(
            [["a", "b", "c"], ["d", "e", "f"]]
        )
        expected = [["u", "v", "w"], ["x", "y", "z"]]
        dtype = object if kind == "object" else "U1"
        if layout == "fortran":
            value = np.asfortranarray(np.array(expected, dtype=dtype))
        else:
            # the transpose of a C-ordered (3, 2) array
            value = np.array([list(col) for col in zip(*expected)], dtype=dtype).T
        if kind == "masked":
            value = np.ma.masked_array(value, mask=False)
        elif kind == "matrix":
            value = np.asmatrix(value)
        assert value.flags.f_contiguous and not value.flags.c_contiguous
        td = PersistentTensorDict.from_zarr(path, mode="r+")
        if method == "set_":
            assert td.set_("names", value) is td
        elif method == "setitem":
            td["names"] = value
        else:
            assert td.set_at_("names", value, ...) is td
        td.close()
        reopened = zarr.open_group(str(path), mode="r", use_consolidated=False)
        assert reopened["names"][...].tolist() == expected

    # #3851: set_at_ of an array of strings wrote an object repr into a string
    # column that zarr wrote
    @pytest.mark.parametrize("dtype", [str, "U3"])
    @pytest.mark.parametrize(
        "idx,value,expected",
        [
            (1, np.array("z"), ["ann", "z", "cy"]),
            (1, np.array(["z"]), ["ann", "z", "cy"]),
            (slice(0, 2), np.array(["x", "y"]), ["x", "y", "cy"]),
            (slice(0, 2), np.array("x"), ["x", "x", "cy"]),
            ([0, 2], np.array(["x", "y"]), ["x", "bob", "y"]),
            (slice(None), np.array(["x", "y", "z"]), ["x", "y", "z"]),
        ],
    )
    def test_set_at_foreign_string_array(self, tmp_path, dtype, idx, value, expected):
        path = tmp_path / "foreign.zarr"
        root = zarr.open_group(str(path), mode="w")
        root.create_array("names", shape=(3,), dtype=dtype)[:] = ["ann", "bob", "cy"]
        td = PersistentTensorDict.from_zarr(path, mode="r+")
        with warnings.catch_warnings():
            # zarr 3.1.x writes some of these indices through a copy
            warnings.filterwarnings("ignore", "Indexing a zarr.Array", UserWarning)
            assert td.set_at_("names", value, idx) is td
        td.close()
        reopened = zarr.open_group(str(path), mode="r", use_consolidated=False)
        assert reopened["names"][:].tolist() == expected

    # #3851: an array of strings that is not C-ordered, into a 2-D column,
    # keeps its strings in place
    @pytest.mark.parametrize("dtype", [str, "U3"])
    @pytest.mark.parametrize(
        "idx,value",
        [
            (slice(None), np.asfortranarray([["x", "y"], ["z", "u"], ["v", "w"]])),
            (slice(0, 3), np.array([["x", "z", "v"], ["y", "u", "w"]]).T),
            (None, np.asfortranarray([[["x", "y"], ["z", "u"], ["v", "w"]]])),
        ],
    )
    def test_set_at_foreign_string_array_fortran(self, tmp_path, dtype, idx, value):
        path = tmp_path / "foreign.zarr"
        root = zarr.open_group(str(path), mode="w")
        root.create_array("names", shape=(3, 2), dtype=dtype)[:] = [
            ["ann", "bob"],
            ["cy", "dee"],
            ["eve", "fo"],
        ]
        td = PersistentTensorDict.from_zarr(path, mode="r+")
        if idx is None:
            assert td.set_("names", value) is td
        else:
            assert td.set_at_("names", value, idx) is td
        td.close()
        reopened = zarr.open_group(str(path), mode="r", use_consolidated=False)
        assert reopened["names"][:].tolist() == [["x", "y"], ["z", "u"], ["v", "w"]]

    # #3851: set_ of an array of strings with another number of dimensions
    # than the column wrote an object repr
    @pytest.mark.parametrize("dtype", [str, "U3"])
    @pytest.mark.parametrize(
        "value,expected",
        [
            (np.array([["x", "y", "z"]]), ["x", "y", "z"]),
            (np.array("x"), ["x", "x", "x"]),
        ],
    )
    def test_set_foreign_string_array_ndim(self, tmp_path, dtype, value, expected):
        path = tmp_path / "foreign.zarr"
        root = zarr.open_group(str(path), mode="w")
        root.create_array("names", shape=(3,), dtype=dtype)[:] = ["ann", "bob", "cy"]
        td = PersistentTensorDict.from_zarr(path, mode="r+")
        assert td.set_("names", value) is td
        td.close()
        reopened = zarr.open_group(str(path), mode="r", use_consolidated=False)
        assert reopened["names"][:].tolist() == expected

    # #3851: an array of strings that does not fit the selection wrote an
    # object repr; it raises and the column keeps its strings
    @pytest.mark.parametrize("dtype", [str, "U3"])
    @pytest.mark.parametrize(
        "idx,value",
        [
            (None, np.array([["x"], ["y"], ["z"]])),
            (slice(0, 2), np.array(["x", "y", "z"])),
            (slice(None), np.array([["x"], ["y"], ["z"]])),
        ],
    )
    def test_set_at_foreign_string_array_misfit(self, tmp_path, dtype, idx, value):
        path = tmp_path / "foreign.zarr"
        root = zarr.open_group(str(path), mode="w")
        root.create_array("names", shape=(3,), dtype=dtype)[:] = ["ann", "bob", "cy"]
        td = PersistentTensorDict.from_zarr(path, mode="r+")
        with pytest.raises(RuntimeError, match="Cannot write a value of shape"):
            if idx is None:
                td.set_("names", value)
            else:
                td.set_at_("names", value, idx)
        td.close()
        reopened = zarr.open_group(str(path), mode="r", use_consolidated=False)
        assert reopened["names"][:].tolist() == ["ann", "bob", "cy"]

    # #3851: an empty array of strings into an empty selection returns and
    # writes nothing, as before
    @pytest.mark.parametrize("dtype", [str, "U3"])
    def test_set_at_foreign_string_array_empty(self, tmp_path, dtype):
        value = np.array([], dtype=str)
        path = tmp_path / "foreign.zarr"
        root = zarr.open_group(str(path), mode="w")
        root.create_array("names", shape=(3,), dtype=dtype)[:] = ["ann", "bob", "cy"]
        td = PersistentTensorDict.from_zarr(path, mode="r+")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Indexing a zarr.Array", UserWarning)
            assert td.set_at_("names", value, slice(0, 0)) is td
        td.close()
        reopened = zarr.open_group(str(path), mode="r", use_consolidated=False)
        assert reopened["names"][:].tolist() == ["ann", "bob", "cy"]

    # #3851: a value that is not a string wrote the text of an internal object
    # into a string or bytes column that zarr wrote; it raises and the column
    # keeps its values
    @pytest.mark.parametrize("dtype", [str, "U3", "S3"])
    @pytest.mark.parametrize("shape", [(), (3,)])
    @pytest.mark.parametrize(
        "value",
        [
            None,
            NonTensorData(1),
            NonTensorData([1, "a"]),
            NonTensorData({"a": 1}),
            np.array(["x", 1, None], dtype=object),
            np.array(b"x", dtype=object),
        ],
        ids=["none", "int", "list", "dict", "object", "object-0d"],
    )
    @pytest.mark.parametrize("method", ["set_", "setitem", "update", "set_at_"])
    def test_set_foreign_column_other_value(
        self, tmp_path, dtype, shape, value, method
    ):
        path = tmp_path / "foreign.zarr"
        root = zarr.open_group(str(path), mode="w")
        column = root.create_array("names", shape=shape, dtype=dtype)
        column[...] = np.full(shape, "ann", dtype="S3" if dtype == "S3" else "U3")
        td = PersistentTensorDict.from_zarr(path, mode="r+")
        with pytest.raises(TypeError, match="Cannot write a value of type .*/names"):
            if method == "set_":
                td.set_("names", value)
            elif method == "setitem":
                td["names"] = value
            elif method == "update":
                td.update({"names": value}, inplace=True)
            else:
                td.set_at_("names", value, slice(0, 2) if shape else ())
        td.close()
        reopened = zarr.open_group(str(path), mode="r", use_consolidated=False)
        expected = np.full(shape, b"ann" if dtype == "S3" else "ann", dtype=object)
        assert np.asarray(reopened["names"][...]).tolist() == expected.tolist()

    # #3851: no conversion between str and bytes: each wrote an object repr
    # into a column of the other
    @pytest.mark.parametrize(
        "dtype,value",
        [
            (str, b"x"),
            ("U3", b"x"),
            # numpy can't convert a value of this type without a dtype
            ("U3", _BytesSubclass(b"x")),
            ("U3", np.array([b"x", b"y", b"z"])),
            ("S3", "x"),
            ("S3", np.array(["x", "y", "z"])),
        ],
    )
    def test_set_foreign_column_str_bytes(self, tmp_path, dtype, value):
        path = tmp_path / "foreign.zarr"
        root = zarr.open_group(str(path), mode="w")
        old = np.array(["ann", "bob", "cy"]).astype("S3" if dtype == "S3" else "U3")
        root.create_array("names", shape=(3,), dtype=dtype)[:] = old
        td = PersistentTensorDict.from_zarr(path, mode="r+")
        with pytest.raises(TypeError, match="Cannot write a value of type"):
            td.set_("names", value)
        td.close()
        reopened = zarr.open_group(str(path), mode="r", use_consolidated=False)
        assert reopened["names"][:].tolist() == old.tolist()

    # #3851: a bytes value wrote an object repr into a fixed-width bytes column
    @pytest.mark.parametrize(
        "idx,expected",
        [(None, [b"x", b"x", b"x"]), (1, [b"ann", b"x", b"cy"])],
    )
    def test_set_foreign_bytes_column(self, tmp_path, idx, expected):
        path = tmp_path / "foreign.zarr"
        root = zarr.open_group(str(path), mode="w")
        old = np.array([b"ann", b"bob", b"cy"])
        root.create_array("names", shape=(3,), dtype="S3")[:] = old
        td = PersistentTensorDict.from_zarr(path, mode="r+")
        # a value that the column would cut, or whose last NUL it would drop
        for value, cut in (
            (b"long", "lon"),
            (b"x\x00", "x"),
            (_BytesSubclass(b"long"), "lon"),
        ):
            with pytest.raises(
                TypeError, match=f"which would store b'{cut}'. To replace"
            ):
                if idx is None:
                    td.set_("names", value)
                else:
                    td.set_at_("names", value, idx)
        assert zarr.open_array(str(path / "names"))[:].tolist() == old.tolist()
        if idx is None:
            td.set_("names", b"x")
        else:
            td.set_at_("names", b"x", idx)
        td.close()
        reopened = zarr.open_group(str(path), mode="r", use_consolidated=False)
        assert reopened["names"][:].tolist() == expected

    # #3851: every non-tensor value was written into a bool column as True
    def test_set_foreign_bool_column(self, tmp_path):
        path = tmp_path / "foreign.zarr"
        root = zarr.open_group(str(path), mode="w")
        old = [True, False, True]
        root.create_array("flags", shape=(3,), dtype=bool)[:] = np.array(old)
        td = PersistentTensorDict.from_zarr(path, mode="r+")
        for value in (None, "", b"x", NonTensorData(0), NonTensorData([False] * 3)):
            with pytest.raises(TypeError, match="Cannot write a value of type"):
                td.set_("flags", value)
            assert td["flags"].tolist() == old
        for value in (True, False, np.bool_(True), np.bool_(False)):
            td.set_("flags", NonTensorData(value))
            assert td["flags"].tolist() == [bool(value)] * 3
        td.close()

    # #3851: zarr writes at a mask and a list of ints, where numpy raises
    @pytest.mark.parametrize("dtype", [str, "U3", "S3", bool])
    def test_set_at_foreign_column_other_value_mask_list(self, tmp_path, dtype):
        path = tmp_path / "foreign.zarr"
        root = zarr.open_group(str(path), mode="w")
        column = root.create_array("names", shape=(3, 2), dtype=dtype)
        column[:] = np.ones((3, 2), dtype="U3" if dtype is str else dtype)
        old = column[:].tolist()
        td = PersistentTensorDict.from_zarr(path, mode="r+")
        idx = (np.array([True, False, True]), [0, 1])
        with pytest.raises(TypeError, match="Cannot write a value of type NoneType"):
            td.set_at_("names", None, idx)
        assert column[:].tolist() == old
        td.close()

    # #3851: a column of records got an object repr in a string field, and True
    # in a bool field
    @pytest.mark.parametrize("field", ["U3", "S3", "?"])
    @pytest.mark.parametrize(
        "shape,idx", [((2,), None), ((2,), 0), ((), None), ((), 0)]
    )
    def test_set_foreign_record_column(self, tmp_path, field, shape, idx):
        path = tmp_path / "foreign.zarr"
        root = zarr.open_group(str(path), mode="w")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "The data type")  # not in zarr v3's spec
            column = root.create_array("rows", shape=shape, dtype=[("a", field)])
        column[...] = np.ones(shape, dtype=[("a", field)])
        old = column[...].tolist()
        td = PersistentTensorDict.from_zarr(path, mode="r+")
        if idx is None or shape:
            error = pytest.raises(TypeError, match="Cannot write a value of type None")
        else:
            # zarr's error for an int index into a 0-d array
            error = pytest.raises(IndexError, match="too many indices")
        with error:
            if idx is None:
                td.set_("rows", None)
            else:
                td.set_at_("rows", None, idx)
        assert column[...].tolist() == old
        td.close()

    # #3851: numpy refuses the name of a field as an index, but the write takes
    # it, so it is not an empty selection
    @pytest.mark.parametrize("idx", ["x", (0, "x"), ("x", 0)])
    def test_set_at_foreign_record_field(self, tmp_path, idx):
        path = tmp_path / "foreign.zarr"
        root = zarr.open_group(str(path), mode="w")
        dtype = [("x", "f4"), ("n", "i4")]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "The data type")  # not in zarr v3's spec
            column = root.create_array("rows", shape=(2,), dtype=dtype)
        column[:] = np.array([(1.5, 7), (2.5, 8)], dtype=dtype)
        old = column[:].tolist()
        td = PersistentTensorDict.from_zarr(path, mode="r+")
        with pytest.raises(TypeError):
            td.set_at_("rows", None, idx)
        assert column[:].tolist() == old
        td.close()

    # #3851: an empty selection takes any value and writes nothing, as before
    @pytest.mark.parametrize("dtype", [str, "U3", "S3", bool])
    def test_set_at_foreign_column_other_value_empty(self, tmp_path, dtype):
        path = tmp_path / "foreign.zarr"
        root = zarr.open_group(str(path), mode="w")
        column = root.create_array("names", shape=(3,), dtype=dtype)
        column[:] = np.ones(3, dtype="U3" if dtype is str else dtype)
        old = column[:].tolist()
        td = PersistentTensorDict.from_zarr(path, mode="r+")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Indexing a zarr.Array", UserWarning)
            for value in (None, b"x", "x", np.array([1, "a"], dtype=object)):
                assert td.set_at_("names", value, slice(0, 0)) is td
                # an index that is out of bounds raises for the index
                with pytest.raises(IndexError):
                    td.set_at_("names", value, 7)
                # so does one that is empty for numpy and that zarr refuses
                with pytest.raises(IndexError):
                    td.set_at_("names", value, [])
            # zarr before 3.4 changes this index to -1 while it reads
            with pytest.raises(IndexError):
                td.set_at_("names", None, torch.tensor(-4))
        td.close()
        reopened = zarr.open_group(str(path), mode="r", use_consolidated=False)
        assert reopened["names"][:].tolist() == old

    # #3840: a nested list of different strings was written as its first string
    @pytest.mark.parametrize(
        "value", [[["a"], ["b"], ["c"]], [["a", "a"], ["b", "c"], ["d", "e"]]]
    )
    @pytest.mark.parametrize("target", ["new", "str", "stack", "names"])
    def test_set_nested_strings(self, tmp_path, value, target):
        path = tmp_path / "foreign.zarr"
        root = zarr.open_group(str(path), mode="w")
        root.create_array("names", shape=(2,), dtype=str)[:] = ["ann", "bob"]
        td = PersistentTensorDict.from_zarr(path, mode="r+")
        td.set("str", "x")
        td.set("stack", ["x", "y"])
        if target == "new":
            td.set(target, value)
        elif target == "names":
            # set replaces an array that zarr wrote
            with pytest.warns(UserWarning, match="Replacing an array"):
                td.set(target, value)
        else:
            td.set_(target, value)
        assert td.get(target).tolist() == value
        td.close()
        td = PersistentTensorDict.from_zarr(path)
        assert isinstance(td.get(target), NonTensorStack)
        assert td.get(target).tolist() == value
        td.close()

    # #3840: set_ wrote the first string into every element of a string
    # column that zarr wrote; it raises as TensorDict.set_ does
    @pytest.mark.parametrize("dtype", [str, "U3"])
    @pytest.mark.parametrize("shape", [(), (3,)])
    def test_set_nested_strings_foreign_raises(self, tmp_path, dtype, shape):
        path = tmp_path / "foreign.zarr"
        words = np.array(["ann", "bob", "cy"][: int(np.prod(shape))]).reshape(shape)
        root = zarr.open_group(str(path), mode="w")
        root.create_array("names", shape=shape, dtype=dtype)[...] = words
        td = PersistentTensorDict.from_zarr(path, mode="r+")
        with pytest.raises(
            ValueError,
            match="Failed to update 'names' in tensordict PersistentTensorDict",
        ) as info:
            td.set_("names", [["a"], ["b"], ["c"]])
        # the error of TensorDict.set_
        assert type(info.value).__name__ == "_InplaceWriteError"
        td.close()
        reopened = zarr.open_group(str(path), mode="r", use_consolidated=False)
        assert np.asarray(reopened["names"][...]).tolist() == words.tolist()
        assert not reopened["names"].attrs

    # #3840: a uniform nested list, a float column and a read-only store keep
    # their behavior
    def test_set_nested_strings_unchanged(self, tmp_path):
        path = tmp_path / "foreign.zarr"
        root = zarr.open_group(str(path), mode="w")
        root.create_array("names", shape=(2,), dtype="U3")[:] = ["ann", "bob"]
        root.create_array("x", shape=(2,), dtype="f8")[:] = np.zeros(2)
        td = PersistentTensorDict.from_zarr(path, mode="r+")
        with pytest.warns(UserWarning, match="Indexing a zarr.Array"):
            with pytest.raises(TypeError, match="float"):
                td.set_("x", [["a"], ["b"]])
        td.set_("names", [["a"], ["a"]])
        td.close()
        zarr.consolidate_metadata(str(path))
        td = PersistentTensorDict.from_zarr(path, mode="r")
        with pytest.raises(ValueError, match="read-only"):
            td.set_("names", [["b"], ["c"]])
        td.close()
        reopened = zarr.open_group(str(path), mode="r", use_consolidated=False)
        assert reopened["names"][:].tolist() == ["a", "a"]
        assert reopened["x"][:].tolist() == [0.0, 0.0]

    # #3840: a nested list was written as its first value if the values of its
    # first inner list are equal, and td[key] read only the first string
    @pytest.mark.parametrize(
        "value",
        [
            [["a", "a"], ["b", "b"]],
            [[1, 1], [2, 2]],
            [[0.5, 0.5], [1.5, 1.5]],
            [[1, 1], [1, 2]],
            [["a", "a"], [1, None]],
            [[1], [2, 3]],
            [[[1, 1], [1, 1]], [[1, 1], [2, 2]]],
            [[[1], [1]], [[2], [2, 3]]],
        ],
        ids=str,
    )
    @pytest.mark.parametrize("write", ["to_zarr", "set", "set_"])
    def test_nested_values(self, tmp_path, value, write):
        path = tmp_path / "s.zarr"
        td = TensorDict(s=NonTensorStack.from_list(value), batch_size=[2])
        if write == "to_zarr":
            ztd = td.to_zarr(path)
        else:
            ztd = PersistentTensorDict.from_zarr(path, mode="w", batch_size=[2])
            if write == "set_":
                ztd.set("s", "x")
            getattr(ztd, write)("s", td.get("s"))
        assert ztd["s"] == td["s"] == value
        ztd.close()
        ztd = PersistentTensorDict.from_zarr(path, batch_size=[2])
        assert ztd["s"] == value
        assert ztd.get("s").tolist() == value
        assert ztd.to_tensordict()["s"] == value
        assert ztd[1]["s"] == value[1]
        ztd.close()

    # #3840, #3848: a list of strings is stored as JSON if one ends in NUL, which
    # numpy drops there, or holds a lone surrogate, which zarr cannot encode
    @pytest.mark.parametrize("cls", [NonTensorData, MetaData])
    @pytest.mark.parametrize(
        "value",
        [
            ["a", "b\0"],
            [["a", "a"], ["a\0", "\0"]],
            ["a", "\udcff"],
            [["a", "a"], ["\udcff", "b"]],
        ],
        ids=ascii,
    )
    def test_strings_stored_as_json(self, tmp_path, value, cls):
        def stack(value):
            if isinstance(value, list):
                return NonTensorStack(*map(stack, value))
            return cls(value)

        path = tmp_path / "s.zarr"
        ztd = PersistentTensorDict.from_zarr(path, mode="w", batch_size=[2])
        ztd.set("s", stack(value))
        ztd.close()
        ztd = PersistentTensorDict.from_zarr(path, batch_size=[2])
        assert ztd["s"] == value
        assert ztd[1]["s"] == value[1]
        ztd.close()

    # #3840: numpy casts any value to bytes or bool, so that set_ wrote the
    # first value into every element of such an array; it raises too
    @pytest.mark.parametrize(
        "column", [np.array([b"ann", b"bob"]), np.array([True, False])], ids=str
    )
    @pytest.mark.parametrize(
        "value",
        [
            [["a"], ["b"]],
            [[1, 1], [2, 2]],
            [MetaData("a"), MetaData("a")],
            [NonTensorData("a"), MetaData("a")],
        ],
        ids=["str", "int", "equal MetaData", "with MetaData"],
    )
    def test_set_nested_values_foreign_raises(self, tmp_path, column, value):
        path = tmp_path / "foreign.zarr"
        root = zarr.open_group(str(path), mode="w")
        root.create_array("c", shape=(2,), dtype=column.dtype)[...] = column
        td = PersistentTensorDict.from_zarr(path, mode="r+")
        value = NonTensorStack.from_list(value)
        with pytest.raises(ValueError, match="Failed to update 'c'"):
            td.set_("c", value)
        with pytest.raises(RuntimeError, match="in place"):
            td.set_at_("c", value, slice(None))
        td.close()
        reopened = zarr.open_group(str(path), mode="r", use_consolidated=False)
        assert reopened["c"][...].tolist() == column.tolist()

    # #3840: a stack of a value with a batch size and an inner stack, and a
    # stack of MetaData, still raise in place over a tensor or a sub-tensordict
    @pytest.mark.parametrize("key", ["x", "sub"])
    @pytest.mark.parametrize("write", ["set_", "__setitem__"])
    @pytest.mark.parametrize("cls", [NonTensorData, MetaData])
    def test_set_stack_keeps_tensors(self, tmp_path, key, write, cls):
        td = TensorDict(x=torch.ones(2), sub={"w": torch.ones(2, 3)}, batch_size=[2])
        ztd = td.to_zarr(tmp_path / "s.zarr")
        if cls is MetaData:
            value = NonTensorStack(MetaData("a"), MetaData("b"))
        else:
            value = NonTensorStack(
                NonTensorData("a", batch_size=[2]), NonTensorStack("b", "b")
            )
        with pytest.raises((TypeError, AttributeError)):
            getattr(ztd, write)(key, value)
        assert (ztd.to_tensordict() == td).all()
        ztd.close()

    # #3840: a variable-length bytes column is not a string column: set_
    # raises as before and the column keeps its bytes
    def test_set_nested_strings_vlen_bytes_unchanged(self, tmp_path):
        from zarr.core.dtype import VariableLengthBytes

        path = tmp_path / "foreign.zarr"
        root = zarr.open_group(str(path), mode="w")
        column = root.create_array("b", shape=(3,), dtype=VariableLengthBytes())
        column[...] = np.array([b"ann", b"bob", b"cy"], dtype=object)
        td = PersistentTensorDict.from_zarr(path, mode="r+")
        with pytest.warns(UserWarning, match="Indexing a zarr.Array"):
            with pytest.raises(TypeError, match="bytes"):
                td.set_("b", [["a"], ["b"], ["c"]])
        td.close()
        reopened = zarr.open_group(str(path), mode="r", use_consolidated=False)
        assert reopened["b"][...].tolist() == [b"ann", b"bob", b"cy"]

    # #3840: set_ over a key that holds a sub-tensordict raises as before
    def test_set_nested_strings_group_unchanged(self, tmp_path):
        td = PersistentTensorDict.from_zarr(tmp_path / "s.zarr", mode="w")
        td["sub"] = TensorDict(x=torch.zeros(3), batch_size=[3])
        with pytest.raises(AttributeError, match="dtype"):
            td.set_("sub", [["a"], ["b"], ["c"]])
        assert td["sub", "x"].tolist() == [0.0, 0.0, 0.0]
        td.close()

    # #3830: apply_ wrote an object repr into a bytes column that zarr wrote
    @pytest.mark.parametrize("dtype", ["S3", "vlen"])
    @pytest.mark.parametrize(
        "method", ["apply_", "apply", "named_apply", "set_", "set_nested"]
    )
    @pytest.mark.parametrize("marked", [False, True])
    def test_inplace_foreign_bytes_array(self, tmp_path, dtype, method, marked):
        from zarr.core.dtype import VariableLengthBytes

        path = tmp_path / "foreign.zarr"
        td = TensorDict(x=torch.zeros(3), batch_size=[3])
        if marked:
            # a value that tensordict wrote, in the same store
            td["s"] = NonTensorData(b"text", batch_size=[3])
        td.to_zarr(path).close()
        root = zarr.open_group(str(path), mode="a")
        group = root.create_group("g") if method == "set_nested" else root
        column = group.create_array(
            "names",
            shape=(3,),
            dtype="S3" if dtype == "S3" else VariableLengthBytes(),
        )
        column[:] = np.array(
            [b"ann", b"bob", b"cy"], dtype="S3" if dtype == "S3" else object
        )
        original_dtype = column.dtype
        expected = [b"ann", b"bob", b"cy"]
        x = [1.0, 1.0, 1.0]

        td = PersistentTensorDict.from_zarr(path, mode="r+", allow_pickle=True)
        if method == "apply_":
            result = td.apply_(lambda x: x + 1)
        elif method == "apply":
            result = td.apply(lambda x: x + 1, inplace=True)
        elif method == "named_apply":
            result = td.named_apply(lambda name, x: x + 1, inplace=True)
        else:
            key = ("g", "names") if method == "set_nested" else "names"
            # a value wider than the fixed width is cut to it
            result = td.set_(key, np.array([b"xx", b"yy", b"zzzz"]))
            expected = [b"xx", b"yy", b"zzz" if dtype == "S3" else b"zzzz"]
            x = [0.0, 0.0, 0.0]
        assert result is td
        td.close()

        reopened = zarr.open_group(str(path), mode="r", use_consolidated=False)
        column = reopened["g"]["names"] if method == "set_nested" else reopened["names"]
        assert column.dtype == original_dtype
        assert not column.attrs
        assert column[:].tolist() == expected
        assert reopened["x"][:].tolist() == x
        if marked:
            td = PersistentTensorDict.from_zarr(path, allow_pickle=True)
            assert td["s"] == b"text"
            td.close()

    @pytest.mark.parametrize("dtype", ["S3", "vlen"])
    def test_inplace_foreign_bytes_array_zarr_format_2(self, tmp_path, dtype):
        # #3830: the same in a zarr format 2 store
        from zarr.core.dtype import VariableLengthBytes

        path = str(tmp_path / "foreign.zarr")
        root = zarr.open_group(path, mode="w", zarr_format=2)
        root.create_array("x", shape=(3,), dtype="float32")[:] = 0
        column = root.create_array(
            "names",
            shape=(3,),
            dtype="S3" if dtype == "S3" else VariableLengthBytes(),
        )
        column[:] = np.array(
            [b"ann", b"bob", b"cy"], dtype="S3" if dtype == "S3" else object
        )
        td = PersistentTensorDict(filename=path, mode="r+", backend="zarr")
        assert td.apply_(lambda x: x + 1) is td
        td.close()
        reopened = zarr.open_group(path, mode="r")
        assert reopened["names"][:].tolist() == [b"ann", b"bob", b"cy"]
        assert reopened["x"][:].tolist() == [1.0, 1.0, 1.0]

    def test_inplace_foreign_bytes_array_0d(self, tmp_path):
        # #3830: apply_ keeps the bytes of a 0-d bytes column that zarr wrote
        path = str(tmp_path / "foreign.zarr")
        root = zarr.open_group(path, mode="w")
        root.create_array("x", shape=(3,), dtype="float32")[:] = 0
        root.create_array("name", shape=(), dtype="S3")[...] = b"ann"
        td = PersistentTensorDict(filename=path, mode="r+", backend="zarr")
        assert td.batch_size == ()
        assert td.apply_(lambda x: x + 1) is td
        td.close()
        reopened = zarr.open_group(path, mode="r")
        assert reopened["x"][:].tolist() == [1.0, 1.0, 1.0]
        assert reopened["name"][()] == b"ann"

    @pytest.mark.parametrize("dtype", ["S3", "vlen"])
    def test_inplace_foreign_bytes_array_misfit(self, tmp_path, dtype):
        # #3830: an array of bytes that does not fit the column raises, and
        # the column keeps its bytes
        from zarr.core.dtype import VariableLengthBytes

        path = str(tmp_path / "foreign.zarr")
        root = zarr.open_group(path, mode="w")
        root.create_array(
            "names",
            shape=(3,),
            dtype="S3" if dtype == "S3" else VariableLengthBytes(),
        )[:] = np.array(
            [b"ann", b"bob", b"cy"], dtype="S3" if dtype == "S3" else object
        )
        td = PersistentTensorDict.from_zarr(path, mode="r+")
        with pytest.raises(RuntimeError, match="Cannot write a value of shape"):
            td.set_("names", np.array([b"xx", b"yy"]))
        td.close()
        reopened = zarr.open_group(path, mode="r")
        assert reopened["names"][:].tolist() == [b"ann", b"bob", b"cy"]

    # #3874: a whole-column write of a Fortran-ordered array of bytes into a
    # single-chunk column put the bytes in the wrong cells with zarr < 3.3
    @pytest.mark.parametrize("kind", ["S", "object"])
    @pytest.mark.parametrize("layout", ["fortran", "transpose"])
    @pytest.mark.parametrize("method", ["set_", "setitem", "set_at_"])
    def test_set_foreign_bytes_array_fortran(self, tmp_path, kind, layout, method):
        from zarr.core.dtype import VariableLengthBytes

        path = str(tmp_path / "foreign.zarr")
        root = zarr.open_group(path, mode="w")
        root.create_array("names", shape=(2, 3), dtype=VariableLengthBytes())[...] = (
            np.array([[b"a", b"b", b"c"], [b"d", b"e", b"f"]], dtype=object)
        )
        expected = [[b"u", b"v", b"w"], [b"x", b"y", b"z"]]
        dtype = "S1" if kind == "S" else object
        if layout == "fortran":
            value = np.asfortranarray(np.array(expected, dtype=dtype))
        else:
            # the transpose of a C-ordered (3, 2) array
            value = np.array([list(col) for col in zip(*expected)], dtype=dtype).T
        assert value.flags.f_contiguous and not value.flags.c_contiguous
        td = PersistentTensorDict.from_zarr(path, mode="r+")
        if method == "set_":
            assert td.set_("names", value) is td
        elif method == "setitem":
            td["names"] = value
        else:
            assert td.set_at_("names", value, ...) is td
        td.close()
        reopened = zarr.open_group(path, mode="r", use_consolidated=False)
        assert reopened["names"][...].tolist() == expected

    def test_set_nontensor_inplace_still_raises(self, tmp_path):
        # #3733: an indexed write, and a write over a tensor or into a
        # read-only store, still raise and leave the entries as they are. The
        # read-only store raises the error of an in-place tensor write there
        td = TensorDict(a=torch.zeros(2), batch_size=[2])
        td["s"] = NonTensorData("old", batch_size=[2])
        path = tmp_path / "s.zarr"
        ztd = td.to_zarr(path)
        with pytest.warns(UserWarning, match="Indexing a zarr.Array"):
            with pytest.raises(TypeError, match="_ZarrNonTensorPayload"):
                ztd.set_at_("s", "new", 0)
        with pytest.warns(UserWarning, match="Indexing a zarr.Array"):
            with pytest.raises(TypeError, match="_ZarrNonTensorPayload"):
                ztd.set_("a", "new")
        ztd.close()
        ztd = PersistentTensorDict.from_zarr(path, mode="r")
        with pytest.raises(ValueError, match="read-only"):
            ztd.set_("s", "new")
        ztd.close()
        ztd = PersistentTensorDict.from_zarr(path)
        assert ztd["s"] == "old"
        assert ztd["a"].tolist() == [0.0, 0.0]
        ztd.close()

    # #4397, #4328: a number or a tensor written in place over a non-tensor value
    # went into the bytes of its JSON or pickle, and the entry became unreadable
    @pytest.mark.parametrize("old", [0.1, 12, True, None, "hello", {"a": 1}, {1, 2}])
    @pytest.mark.parametrize("key", ["s", ("n", "s")])
    @pytest.mark.parametrize("locked", [False, True])
    @pytest.mark.parametrize(
        "write",
        [
            lambda td, key: td.__setitem__(key, 0.05),
            lambda td, key: td.set_(key, 5),
            lambda td, key: td.update({key: torch.tensor(True)}, inplace=True),
            lambda td, key: td.set_at_(key, torch.tensor(7.0), 0),
            lambda td, key: td.set_at_(key, 7, torch.tensor([-1])),
            lambda td, key: td.update_at_({key: torch.ones(2)}, slice(0, 2)),
        ],
        ids=["setitem", "set_", "update", "set_at_", "tensor_index", "update_at_"],
    )
    def test_set_tensor_over_nontensor_raises(self, tmp_path, old, key, locked, write):
        path = tmp_path / "s.zarr"
        td = TensorDict(a=torch.zeros(3))
        td[key] = NonTensorData(old)
        ztd = td.to_zarr(path)
        if locked:
            ztd.lock_()
        with pytest.raises(ValueError, match="which holds a non-tensor value"):
            write(ztd, key)
        assert ztd[key] == old
        ztd = PersistentTensorDict.from_zarr(path, mode="r+", allow_pickle=True)
        assert ztd[key] == old
        # the ways that the error names replace the entry
        ztd[key] = NonTensorData(0.05)
        assert ztd[key] == 0.05
        with pytest.warns(UserWarning, match="Replacing an array"):
            ztd.set(key, 0.5, inplace=False)
        assert ztd[key].tolist() == 0.5

    # #4328: a write that selects nothing returns, and a bad index, a value that
    # does not fit, a nested tensordict and a read-only store keep their own errors
    def test_set_tensor_over_nontensor_other_errors(self, tmp_path):
        path = tmp_path / "s.zarr"
        n = TensorDict(b=torch.ones(3))
        ztd = TensorDict(a=torch.zeros(3), s="hello", n=n).to_zarr(path)
        # zarr 3.1.1 raises an AssertionError
        with pytest.raises((TypeError, AssertionError)):
            ztd["n"] = torch.zeros(3)
        assert ztd["n", "b"].tolist() == [1.0, 1.0, 1.0]
        mask = torch.zeros(7, dtype=torch.bool)
        for idx in (slice(0, 0), mask):
            assert ztd.set_at_("s", torch.tensor(7.0), idx) is ztd
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Indexing a zarr.Array", UserWarning)
            with pytest.raises(IndexError):
                ztd.set_at_("s", torch.tensor(7.0), 99)
        with pytest.raises(RuntimeError, match="Cannot write a value of shape"):
            ztd.set_("s", torch.ones(3))
        assert ztd["s"] == "hello"
        ztd = PersistentTensorDict.from_zarr(path, mode="r")
        with pytest.raises(ValueError, match="read-only"):
            ztd.set_("s", 0.05)
        assert ztd["s"] == "hello"

    def test_foreign_column_as_stack(self, tmp_path):
        # a string column that another tool wrote, one string per row, reads
        # as a NonTensorStack of its rows with non_tensor_as_stack=True (#2545)
        path = str(tmp_path / "s.zarr")
        root = zarr.open_group(path, mode="w")
        root.create_array("pos", shape=(4,), dtype="float32")[:] = 0
        root.create_array("mission", shape=(4,), dtype=str)[:] = ["a", "b", "c", "d"]
        ztd = PersistentTensorDict.from_zarr(path)
        assert ztd.entry_class("mission") is NonTensorData
        ztd.close()
        ztd = PersistentTensorDict.from_zarr(path, mode="r+", non_tensor_as_stack=True)
        assert ztd.batch_size == (4,)
        assert ztd.entry_class("mission") is NonTensorStack
        assert ztd[1:3].get("mission").tolist() == ["b", "c"]
        assert ztd[2]["mission"] == "c"
        # a value that tensordict wrote is a payload of bytes, not rows
        ztd.set("n", NonTensorData(1234, batch_size=[4]))
        assert ztd.file["n"].shape == (4,)
        assert ztd.entry_class("n") is NonTensorData
        assert ztd[1]["n"] == 1234
        ztd.close()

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
    def test_foreign_column_as_stack_reads_rows_at(self, tmp_path, idx, monkeypatch):
        # an indexed read of a column read as rows builds only the indexed
        # rows, with the result of indexing the whole column (#2814)
        path = str(tmp_path / "s.zarr")
        root = zarr.open_group(path, mode="w")
        root.create_array("pos", shape=(6,), dtype="float32")[:] = 0
        root.create_array("mission", shape=(6,), dtype=str)[:] = [
            f"m{i}" for i in range(6)
        ]
        ztd = PersistentTensorDict.from_zarr(path, non_tensor_as_stack=True)
        expected = ztd.get("mission")[idx]
        num_rows = torch.zeros(6)[idx].numel()
        from_list = NonTensorStack._from_list.__func__
        sizes = []

        def spy(cls, datalist, *args, **kwargs):
            sizes.append(len(datalist))
            return from_list(cls, datalist, *args, **kwargs)

        monkeypatch.setattr(NonTensorStack, "_from_list", classmethod(spy))
        for out in (ztd.get_at("mission", idx), ztd[idx].get("mission")):
            assert type(out) is type(expected)
            assert out.batch_size == expected.batch_size
            assert out.tolist() == expected.tolist()
        assert max(sizes, default=0) <= num_rows
        ztd.close()


@pytest.mark.skipif(not _has_zarr, reason="zarr>=3.0 not found.")
class TestZarrIndexing:
    @pytest.fixture
    def ztd_and_td(self, tmp_path):
        td = TensorDict(
            {
                "a": torch.arange(12, dtype=torch.float32).view(3, 4),
                "b": {"c": torch.arange(60, dtype=torch.float32).view(3, 4, 5)},
            },
            batch_size=[3, 4],
        )
        ztd = td.to_zarr(tmp_path / "s.zarr")
        return ztd, td.to_tensordict()

    @pytest.mark.parametrize(
        "index",
        [
            0,
            slice(1, 3),
            (slice(None), 1),
            torch.tensor([0, 2]),
            [0, 2],
            range(2),
            torch.tensor([True, False, True]),
            (torch.tensor([0, 2]), torch.tensor([1, 3])),
        ],
        ids=[
            "int",
            "slice",
            "tuple_slice_int",
            "tensor",
            "list",
            "range",
            "bool_mask",
            "coordinates",
        ],
    )
    def test_get_at(self, ztd_and_td, index):
        ztd, td = ztd_and_td
        expected = td["a"][index]
        result = ztd.get_at("a", index)
        assert (result == expected).all(), (result, expected)

    def test_get_at_broadcast_mask_fallback(self, ztd_and_td):
        ztd, td = ztd_and_td
        mask = torch.zeros(3, 4, dtype=torch.bool)
        mask[0, 1] = True
        mask[2, 3] = True
        expected = td["a"][mask]
        result = ztd.get_at("a", mask)
        assert (result == expected).all()

    def test_getitem_subtd(self, ztd_and_td):
        ztd, td = ztd_and_td
        sub = ztd[1:3]
        assert (sub["a"] == td["a"][1:3]).all()
        assert (sub["b", "c"] == td["b", "c"][1:3]).all()

    def test_set_at(self, ztd_and_td):
        ztd, td = ztd_and_td
        ztd.set_at_("a", torch.zeros(4), 0)
        assert (ztd.get_at("a", 0) == 0).all()
        ztd.set_at_("a", torch.ones(2, 4), slice(1, 3))
        assert (ztd.get_at("a", slice(1, 3)) == 1).all()

    def test_set_at_mask(self, ztd_and_td):
        ztd, td = ztd_and_td
        mask = torch.tensor([True, False, True])
        ztd.set_at_("a", torch.zeros(2, 4), mask)
        assert (ztd.get_at("a", mask) == 0).all()
        assert (ztd.get_at("a", 1) == td["a"][1]).all()

    @pytest.mark.parametrize(
        "write",
        [
            lambda ztd: ztd.set_at_("a", torch.zeros(5), 0),
            lambda ztd: ztd.update_at_({"a": torch.zeros(5, 4)}, slice(0, 2)),
            lambda ztd: ztd.__setitem__(
                0, TensorDict({"a": torch.zeros(4, 5)}, batch_size=[4])
            ),
        ],
        ids=["set_at_", "update_at_", "setitem"],
    )
    def test_write_at_too_large_raises(self, ztd_and_td, write):
        # #3742: zarr cut a value larger than the selection to fit it
        ztd, td = ztd_and_td
        with pytest.raises(RuntimeError, match="Cannot write a value of shape"):
            write(ztd)
        assert (ztd["a"] == td["a"]).all()

    def test_write_at_broadcasts(self, ztd_and_td):
        ztd, td = ztd_and_td
        ztd.set_at_("a", torch.tensor(-1.0), 0)
        ztd.set_at_("a", torch.full((1, 4), -2.0), 1)
        ztd.update_at_({"a": torch.full((4,), -3.0)}, slice(2, 3))
        assert (ztd["a"][0] == -1).all()
        assert (ztd["a"][1] == -2).all()
        assert (ztd["a"][2] == -3).all()

    @pytest.mark.parametrize(
        "index,value",
        [
            (
                (0, slice(None), torch.tensor([0, 1])),
                -torch.arange(1.0, 7.0).view(3, 2),
            ),
            ((0, slice(None), torch.tensor([0, 1])), torch.tensor(-1.0)),
            ((0, Ellipsis, torch.tensor([1, 3])), torch.tensor(-1.0)),
            ((1, slice(None), [0, 2]), -torch.arange(1.0, 7.0).view(3, 2)),
        ],
        ids=["int-slice-tensor", "int-slice-tensor-0d", "int-ellipsis-0d", "list"],
    )
    def test_write_at_int_before_index_array(self, tmp_path, index, value):
        # #3742: a shape check with numpy's selection shape (2, 3), where
        # torch gives (3, 2), rejected these writes
        td = TensorDict(
            {"a": torch.arange(24, dtype=torch.float32).view(2, 3, 4)},
            batch_size=[2, 3, 4],
        )
        ztd = td.to_zarr(tmp_path / "s.zarr")
        td.set_at_("a", value, index)
        ztd.set_at_("a", value, index)
        assert (ztd["a"] == td["a"]).all()
        td[index] = 0.0
        ztd[index] = 0.0
        assert (ztd["a"] == td["a"]).all()

    @pytest.mark.parametrize(
        "index",
        [
            torch.tensor([-4]),
            torch.tensor([-1, -6]),
            np.array([-4]),
            [-4],
            (torch.tensor([-4]), slice(None)),
            (torch.tensor([-1]), torch.tensor([-5])),
            (torch.tensor(-1), torch.tensor(-5)),
        ],
        ids=["tensor", "two", "numpy", "list", "slice", "coordinates", "0d"],
    )
    @pytest.mark.parametrize("method", ["set_at_", "update_at_", "setitem"])
    def test_write_at_negative_out_of_range_raises(self, ztd_and_td, index, method):
        # #4126: zarr before 3.4 adds the length of the dim to the index in
        # place, and the second try, with numpy, wrote another row
        ztd, td = ztd_and_td
        expected = str(index)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Indexing a zarr.Array with this index")
            with pytest.raises(IndexError):
                if method == "set_at_":
                    ztd.set_at_("a", torch.tensor(-1.0), index)
                elif method == "update_at_":
                    ztd.update_at_({"a": torch.tensor(-1.0)}, index)
                else:
                    ztd[index] = -1.0
        assert (ztd.to_tensordict() == td).all()
        assert str(index) == expected

    @pytest.mark.parametrize(
        "write",
        [
            lambda td, index: td.set_at_("a", torch.tensor(-1.0), index),
            lambda td, index: td.update_at_(td[index].to_tensordict() + 1, index),
            lambda td, index: td.__setitem__(index, td[index].to_tensordict() + 1),
            lambda td, index: td.__setitem__(index, 7),
            # what an index of a file gives
            lambda td, index: td._get_sub_tensordict(index).add_(1),
            lambda td, index: td._get_sub_tensordict(index).fill_("a", 7.0),
        ],
        ids=["set_at_", "update_at_", "setitem", "setitem_scalar", "add_", "fill_"],
    )
    @pytest.mark.parametrize(
        "make_index",
        [
            lambda: torch.tensor([-1]),
            lambda: torch.tensor([0, -1], dtype=torch.int32),
            lambda: np.array([-3, -1]),
            lambda: (torch.tensor([-1, 0]), torch.tensor([-4, -1])),
            lambda: (torch.tensor(-1), torch.tensor(-1)),
            lambda: (slice(None), torch.tensor([-1])),
            # the same array for both dims, of different lengths
            lambda: (torch.tensor([-1]),) * 2,
        ],
        ids=["1d", "int32", "numpy", "coordinates", "0d", "slice", "shared"],
    )
    def test_write_at_keeps_index(self, ztd_and_td, make_index, write):
        # #4126: zarr before 3.4 changed the caller's index in place
        ztd, td = ztd_and_td
        index = make_index()
        write(ztd, index)
        assert str(index) == str(make_index())
        write(td, make_index())
        assert (ztd.to_tensordict() == td).all()

    @pytest.mark.parametrize(
        "index", [np.array([-1], np.int8), np.array([-1], np.int16), np.uint8([1])]
    )
    def test_write_at_small_int_index(self, tmp_path, index):
        # #4126: zarr before 3.4 adds the length of the dim to the index in the
        # dtype of the index, which cannot hold it
        td = TensorDict(a=torch.zeros(40_000), batch_size=[40_000])
        ztd = td.to_zarr(tmp_path / "s.zarr")
        ztd.set_at_("a", torch.tensor(1.0), index)
        assert ztd["a"].nonzero().tolist() == [[int(index[0]) % 40_000]]

    def test_setitem_index(self, ztd_and_td):
        ztd, td = ztd_and_td
        value = TensorDict(
            {"a": torch.zeros(4), "b": {"c": torch.zeros(4, 5)}}, batch_size=[4]
        )
        ztd[0] = value
        assert (ztd.get_at("a", 0) == 0).all()
        assert (ztd.get_at(("b", "c"), 0) == 0).all()

    def test_index_twice_set_new_nested(self, tmp_path):
        # #3443: new nested entries written through ztd[i][j:k] were lost;
        # they reach the store
        pytest.importorskip("zarr", minversion="3")
        td = TensorDict(
            a=torch.zeros(2, 4),
            n=TensorDict(b=torch.zeros(2, 4), batch_size=[2, 4]),
            batch_size=[2, 4],
        )
        ztd = PersistentTensorDict.from_dict(
            td, filename=tmp_path / "s.zarr", backend="zarr"
        )
        expected = [[0.0] * 4, [0.0, 7.0, 7.0, 0.0]]
        sub = ztd[1][1:3]
        sub.set(("p", "q"), torch.full((2,), 7.0))
        assert ztd.get(("p", "q")).tolist() == expected
        assert ztd.get(("p", "q")).dtype == torch.float32
        sub.update({("r", "s"): torch.full((2,), 7.0)})
        assert ztd.get(("r", "s")).tolist() == expected
        # update under "n" gives what one view gives
        one = PersistentTensorDict.from_dict(
            td, filename=tmp_path / "one.zarr", backend="zarr"
        )
        value = {"n": {"z": torch.full((2,), 7.0), "y": torch.full((2,), 7)}}
        one._get_sub_tensordict((1, slice(1, 3))).update(value)
        sub.update(value)
        for key in (("n", "z"), ("n", "y")):
            assert ztd.get(key).dtype == one.get(key).dtype, key
            assert ztd.get(key).tolist() == one.get(key).tolist(), key

    @pytest.mark.parametrize(
        "index",
        [0, (slice(None), 1), torch.tensor([0, 2])],
        ids=["int", "tuple", "tensor"],
    )
    def test_setitem_scalar(self, ztd_and_td, index):
        # a scalar is written into every entry at the index
        ztd, td = ztd_and_td
        ztd[index] = 7
        td[index] = 7
        for key in td.keys(True, True):
            assert (ztd.get(key) == td.get(key)).all(), key

    @pytest.mark.parametrize("reopen", [False, True])
    @pytest.mark.parametrize("source", ["tensordict", "dict"])
    def test_nested_key_get_matches_chained_get(self, tmp_path, source, reopen):
        # #3410: a tuple key gave a nested group the names, and a non-tensor
        # the batch size, of the root, and a store without batch sizes the
        # root's batch size, instead of what chained indexing gives
        if source == "tensordict":
            k = TensorDict(x=torch.zeros(3, 2, 4, 5), batch_size=[3, 2, 4])
            m = TensorDict(
                k=k, s=NonTensorData("a", batch_size=[3, 2]), batch_size=[3, 2]
            )
            data = TensorDict(
                n=TensorDict(m=m, batch_size=[3]), w=torch.ones(3), batch_size=[3]
            )
            data.names = ["b"]
        else:
            data = {"n": {"m": {"k": torch.ones(3, 2, 4), "q": torch.zeros(3, 2)}}}
            data["w"] = torch.ones(3)
        path = tmp_path / "s.zarr"
        ztd = PersistentTensorDict.from_dict(data, filename=path, backend="zarr")
        if reopen:
            ztd = from_zarr(path)
        # the tuple keys are read first, as chained indexing fills the cache
        keys = [key for key in ztd.keys(True) if isinstance(key, tuple)]
        by_tuple = {key: (ztd.get(key), ztd[key]) for key in keys}
        for key in keys:
            chained_get, chained_getitem = ztd, ztd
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
        if source == "tensordict":
            assert ztd["n", "m", "k"].names == ["b", None, None]
            assert ztd.get(("n", "m", "s")).batch_size == (3, 2)
        else:
            assert ztd["n", "m"].batch_size == (3, 2)

    def test_from_dict_stores_nested_batch_sizes_of_result(self, tmp_path):
        # #3410: from_dict of a dict cached its nested groups at the root with
        # the root's batch size, and stored that size, so the reopened store
        # gave them the root's batch size
        data = {"n": {"m": {"k": torch.ones(3, 2, 4), "q": torch.zeros(3, 2)}}}
        data["n"]["z"] = torch.zeros(3, 9)
        data["w"] = torch.ones(3)
        path = tmp_path / "s.zarr"
        fresh = PersistentTensorDict.from_dict(
            data, filename=path, backend="zarr"
        ).to_tensordict()
        reopened = from_zarr(path).to_tensordict()
        for key in fresh.keys(True):
            if is_tensor_collection(fresh.get(key)):
                assert reopened.get(key).batch_size == fresh.get(key).batch_size, key
        assert reopened["n", "m"].batch_size == (3, 2)

    def test_reopened_nested_group_keeps_names(self, tmp_path):
        # #3410: from_zarr gave the names to the group it cached at the root
        # under ("n", "m"), so td["n"]["m"] had no names
        k = TensorDict(k=torch.zeros(3, 2, 4), batch_size=[3, 2])
        data = TensorDict(n=TensorDict(m=k, batch_size=[3]), batch_size=[3])
        data.names = ["b"]
        path = tmp_path / "s.zarr"
        PersistentTensorDict.from_dict(data, filename=path, backend="zarr")
        ztd = from_zarr(path)
        stored = zarr.open_group(str(path), mode="r")["n"]["m"].attrs
        assert stored["__tensordict__"]["names"] == ["b", None]
        assert ztd["n"]["m"].names == ["b", None]
        assert ztd.to_tensordict()["n"]["m"].names == ["b", None]

    def test_reopened_locked_root_locks_nested_groups(self, tmp_path):
        # #3410: from_zarr cached "n", "m" at the root under its tuple key,
        # and lock_ left that group unlocked, so writes into it went through.
        # A reopened store now locks it, as a freshly written store and h5 do.
        k = TensorDict(k=torch.zeros(3, 2, 4), batch_size=[3, 2])
        data = TensorDict(n=TensorDict(m=k, batch_size=[3]), batch_size=[3])
        path = tmp_path / "s.zarr"
        PersistentTensorDict.from_dict(data, filename=path, backend="zarr")
        ztd = from_zarr(path, mode="r+")
        ztd.lock_()
        assert ztd["n"]["m"].is_locked
        assert ztd["n", "m"].is_locked
        with pytest.raises(RuntimeError, match="Cannot modify locked TensorDict"):
            ztd["n"]["m"].set("new", torch.zeros(3, 2))
        with pytest.raises(RuntimeError, match="Cannot modify locked TensorDict"):
            ztd.set(("n", "m", "new"), torch.zeros(3, 2))

    @pytest.mark.parametrize("idx", [slice(0, 3), 1], ids=["slice", "int"])
    def test_view_cache_erased_when_store_unlocked(self, tmp_path, idx):
        # #3991: a view of a store kept the results it cached while the store
        # was locked when the store was unlocked, and returned them after a
        # write once the store was locked again
        ztd = TensorDict(x=torch.zeros(4), batch_size=[4]).to_zarr(tmp_path / "s.zarr")
        view = ztd[idx]
        assert type(view) is _SubTensorDict
        for i in range(3):
            ztd.lock_()
            view.detach(), view.flatten_keys(), view + 0
            ztd.unlock_()
            ztd.set_("x", torch.full((4,), i + 1.0))
            ztd.set(f"y{i}", torch.ones(4))
            ztd.lock_()
            for read in (view.detach(), view.flatten_keys(), view + 0):
                assert (read["x"] == i + 1).all()
                assert set(read.keys()) == set(ztd.keys())
            ztd.unlock_()


@pytest.mark.skipif(not _has_zarr, reason="zarr>=3.0 not found.")
class TestZarrWriteOps:
    @pytest.fixture
    def ztd(self, tmp_path):
        td = TensorDict(
            {"a": torch.randn(3, 4), "b": {"c": torch.randn(3, 4, 5)}},
            batch_size=[3, 4],
        )
        return td.to_zarr(tmp_path / "s.zarr")

    def test_set_new_key(self, ztd):
        ztd["new"] = torch.rand(3, 4)
        assert "new" in ztd.keys()
        assert ztd["new"].shape == torch.Size([3, 4])

    @pytest.mark.parametrize("key", [("b", "c", "z"), ("b", "c", "z", "w")])
    @pytest.mark.parametrize("method", ["set", "set_", "setitem", "update"])
    def test_set_key_through_leaf(self, ztd, key, method):
        # a key that goes through a leaf raises the KeyError of TensorDict:
        # the zarr store raised an AttributeError (#3751)
        c = ztd["b", "c"].clone()
        with pytest.raises(KeyError, match="The entry c is already present"):
            if method == "setitem":
                ztd[key] = torch.ones(3, 4)
            elif method == "update":
                ztd.update({key: torch.ones(3, 4)})
            else:
                getattr(ztd, method)(key, torch.ones(3, 4))
        assert set(ztd.keys(True, True)) == {"a", ("b", "c")}
        torch.testing.assert_close(ztd["b", "c"], c)

    def test_set_replace_warns(self, ztd):
        with pytest.warns(UserWarning, match="Replacing an array"):
            ztd.set("a", torch.rand(3, 4), inplace=False)

    @pytest.fixture
    def nested_td(self, tmp_path):
        td = PersistentTensorDict.from_dict(
            _nested_source(), filename=tmp_path / "nested.zarr", backend="zarr"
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
        [0, slice(0, 2), [0, 2], torch.tensor([True, False, True])],
        ids=["int", "slice", "list", "mask"],
    )
    def test_nested_set_at_tensordict(self, tmp_path, key, value_type, index):
        # #3732: set_at_ with a nested key and a tensordict or a tensorclass
        # as the value raised a TypeError
        twin = TensorDict(
            o=TensorDict(p=_nested_source(), batch_size=[3]), batch_size=[3]
        )
        value = twin[key][index] + 1
        if value_type is not TensorDict:
            value = value_type.from_tensordict(value)
        td = PersistentTensorDict.from_dict(
            twin, filename=tmp_path / "set_at.zarr", backend="zarr"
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

    def test_nested_set_at_ellipsis_uses_collection_rank(self, tmp_path):
        # #3741: the same, at a key whose batch rank differs from the root's
        twin = TensorDict(
            n=TensorDict(y=torch.zeros(2, 3, 4), batch_size=[2, 3]),
            batch_size=[2],
        )
        value = TensorDict(y=torch.full((2, 4), 7.0), batch_size=[2])
        td = PersistentTensorDict.from_dict(
            twin, filename=tmp_path / "set_at.zarr", backend="zarr"
        )
        try:
            td.set_at_("n", value, (..., 0))
            twin["n"][..., 0] = value
            torch.testing.assert_close(td["n", "y"], twin["n", "y"])
        finally:
            td.close()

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
        path = tmp_path / "ro.zarr"
        PersistentTensorDict.from_dict(
            _nested_source(), filename=path, backend="zarr"
        ).close()
        td = PersistentTensorDict(
            filename=path, mode="r", backend="zarr", batch_size=[3]
        )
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

    def test_fill_zero(self, ztd):
        ztd.fill_("a", 1.0)
        assert (ztd["a"] == 1).all()
        ztd.zero_()
        assert (ztd["a"] == 0).all()
        assert (ztd["b", "c"] == 0).all()

    def test_inplace_methods_write(self, ztd, tmp_path):
        # #2242: the in-place methods write their result to the store
        expected = ztd.to_tensordict()
        other = expected.apply(lambda x: torch.rand_like(x) + 1)
        for td in (ztd, expected):
            assert td.abs_() is td
            assert td.add_(other, alpha=2.0) is td
            td *= 2
            assert td.clamp_max_(other) is td
            assert td.update_(other.select("a") + 1) is td
            assert td.update_(other * 3, keys_to_update=[("b", "c")]) is td
        reopened = PersistentTensorDict.from_zarr(tmp_path / "s.zarr")
        torch.testing.assert_close(reopened.to_tensordict(), expected)
        ztd.copy_(other)
        torch.testing.assert_close(reopened.to_tensordict(), other)

    def test_inplace_methods_write_lazy_stack(self, ztd, tmp_path):
        # #2570: the in-place methods of a lazy stack write to its zarr members
        expected = ztd.to_tensordict()
        dense = expected.clone()
        stack = lazy_stack([ztd, dense])
        assert stack.add_(1.0) is stack
        assert stack.lerp_(stack.to_tensordict() * 0, 0.5) is stack
        expected.add_(1.0).lerp_(expected * 0, 0.5)
        reopened = PersistentTensorDict.from_zarr(tmp_path / "s.zarr")
        torch.testing.assert_close(reopened.to_tensordict(), expected)
        torch.testing.assert_close(dense, expected)
        assert stack.zero_() is stack
        assert (reopened["a"] == 0).all()
        assert (reopened["b", "c"] == 0).all()
        # a read-only member raises before the writable one is written
        stack = lazy_stack([ztd, PersistentTensorDict.from_zarr(tmp_path / "s.zarr")])
        with pytest.raises(RuntimeError, match=r"add_\(\).*opened read-only"):
            stack.add_(1.0)
        assert (reopened["a"] == 0).all()

    def test_inplace_methods_write_locked_nested_store(self, ztd):
        # #4118: a locked tensordict caches the leaves that a read lists, which
        # are copies for a zarr store. The in-place methods still write to it.
        expected = ztd.to_tensordict()
        data = TensorDict(s=ztd, batch_size=[3, 4]).lock_()
        ones = TensorDict(s=torch.ones_like(expected), batch_size=[3, 4])
        for read, write in (
            (lambda: data + 1, lambda td, other: td.add_(other)),
            (lambda: data.bytes(), lambda td, other: td.mul_(3)),
        ):
            read()
            assert write(data, ones) is data
            write(expected, ones["s"])
            torch.testing.assert_close(ztd.to_tensordict(), expected)
            torch.testing.assert_close((data * 1)["s"], expected)

    def test_inplace_methods_nested_store_without_tensors(self, tmp_path, monkeypatch):
        # #4118: the in-place methods of a locked tensordict that has cached its
        # leaves don't access a zarr store without tensors: nothing can change
        n = TensorDict(s="text", batch_size=[3])
        store = n.to_zarr(tmp_path / "t.zarr")
        data = TensorDict(x=torch.zeros(3), n=store, batch_size=[3])
        other = TensorDict(x=torch.ones(3), n=n, batch_size=[3])
        data.lock_()
        data + 1  # caches the list that add_(other) uses
        data.bytes()  # and add_(1)
        monkeypatch.delattr(PersistentTensorDict, "_get_str")
        assert data.add_(other) is data
        assert data.add_(1) is data
        assert (data["x"] == 2).all()

    def test_inplace_methods_write_nested_lazy_stack(self, ztd, tmp_path):
        # #2592: the in-place methods of a tensordict write to the zarr
        # members of a lazy stack that it holds
        expected = ztd.to_tensordict()
        dense = expected.clone()
        data = TensorDict({"n": {"s": lazy_stack([ztd, dense])}}, batch_size=[2])
        assert data.add_(1.0) is data
        assert data.mul_(torch.tensor(2.0)) is data
        expected.add_(1.0).mul_(2.0)
        reopened = PersistentTensorDict.from_zarr(tmp_path / "s.zarr")
        torch.testing.assert_close(reopened.to_tensordict(), expected)
        torch.testing.assert_close(dense, expected)
        # a read-only member raises before the writable one is written
        stack = lazy_stack([ztd, PersistentTensorDict.from_zarr(tmp_path / "s.zarr")])
        data = TensorDict({"s": stack}, batch_size=[2])
        with pytest.raises(RuntimeError, match=r"add_\(\).*opened read-only"):
            data.add_(1.0)
        torch.testing.assert_close(reopened["a"], expected["a"])

    @pytest.mark.parametrize("dim", [0, 1])
    @pytest.mark.parametrize("keys", [None, ["a"]], ids=["all", "keys"])
    def test_update_lazy_source(self, ztd, tmp_path, dim, keys):
        # #4154: update_ and copy_ from a lazy stack wrote nothing into the store
        expected = ztd.to_tensordict()
        rows = list((expected + 1).unbind(dim))
        # an entry that only some rows have
        del rows[0]["a"]
        source = lazy_stack(rows, dim)
        assert ztd.update_(source, keys_to_update=keys) is ztd
        expected.update_(source, keys_to_update=keys)
        reopened = PersistentTensorDict.from_zarr(tmp_path / "s.zarr")
        torch.testing.assert_close(reopened.to_tensordict(), expected)
        ztd.copy_(source * 2)
        expected.copy_(source * 2)
        torch.testing.assert_close(reopened.to_tensordict(), expected)

    @pytest.mark.parametrize("nested", [False, True])
    def test_update_lazy_source_rows_by_number(self, tmp_path, nested):
        # #4154: the rows of a lazy stack go into the groups "0" and "1"
        source = lazy_stack([TensorDict(x=torch.full((3,), i + 1.0)) for i in range(2)])
        expected = TensorDict({str(i): TensorDict(x=torch.zeros(3)) for i in range(2)})
        if nested:
            source, expected = TensorDict(runs=source), TensorDict(runs=expected)
        ztd = expected.to_zarr(tmp_path / "rows.zarr")
        assert ztd.update_(source) is ztd
        expected.update_(source)
        runs = expected["runs"] if nested else expected
        assert (runs["1", "x"] == 2).all()
        torch.testing.assert_close(ztd.to_tensordict(), expected)

    @pytest.mark.parametrize("dim", [0, 1])
    def test_update_inplace_lazy_source_into_held_store(self, ztd, tmp_path, dim):
        # #4182: update(inplace=True) from a lazy stack replaced a store that
        # the tensordict holds by copies of its rows, and did not write it
        expected = ztd.to_tensordict()
        rows = list((expected + 1).unbind(dim))
        # an entry that only some rows have
        del rows[0]["a"]
        source = {"n": lazy_stack(rows, dim)}
        td = TensorDict(n=ztd, batch_size=[3, 4])
        td.update(source, inplace=True)
        assert td["n"] is ztd
        TensorDict(n=expected, batch_size=[3, 4]).update(source, inplace=True)
        reopened = PersistentTensorDict.from_zarr(tmp_path / "s.zarr")
        torch.testing.assert_close(reopened.to_tensordict(), expected)

    @pytest.mark.parametrize("same", [True, False, "mixed"])
    def test_update_inplace_lazy_source_tensor_for_string(self, tmp_path, same):
        # #4182: a tensor for a string of the store raises the error of main,
        # and nothing is written. A string that all rows share is written
        store = TensorDict(x=torch.zeros(3), s="old", batch_size=[3])
        store = store.to_zarr(tmp_path / "t.zarr")
        td = TensorDict(n=store, batch_size=[3]).lock_()
        rows = [
            TensorDict(x=torch.ones(()), s=torch.tensor(5 if same else i))
            for i in range(3)
        ]
        if same == "mixed":
            # a tensor first, then a string
            rows[1]["s"] = "new"
        with pytest.raises(RuntimeError, match="Failed to update 's'") as info:
            td.update({"n": lazy_stack(rows)}, inplace=True)
        assert type(info.value).__name__ == "_InplaceWriteError"
        assert not store["x"].any() and store["s"] == "old"
        for row in rows:
            row["s"] = "new"
        td.update({"n": lazy_stack(rows)}, inplace=True)
        assert td["n"] is store
        assert store["x"].all() and td["n", "s"] == "new"
        reopened = PersistentTensorDict.from_zarr(tmp_path / "t.zarr")
        assert reopened["s"] == "new"

    def test_inplace_methods_tensor_write_nested_store(self, ztd, tmp_path):
        # #4106: the in-place math with a tensor operand writes to the zarr
        # store that a tensordict holds and returns the tensordict
        expected = ztd.to_tensordict()
        data = TensorDict(x=torch.zeros(3, 4), n={"s": ztd}, batch_size=[3, 4])
        w = torch.arange(4.0)
        assert data.add_(w) is data
        assert data.lerp_(w, 0.5) is data
        assert data.addcmul_(w, w) is data
        expected.add_(w).lerp_(w, 0.5).addcmul_(w, w)
        reopened = PersistentTensorDict.from_zarr(tmp_path / "s.zarr")
        torch.testing.assert_close(reopened.to_tensordict(), expected)
        # a store can't hold a gradient: the call returns a new tensordict
        result = data.mul_(torch.ones(4, requires_grad=True))
        assert result["n", "s", "a"].requires_grad
        torch.testing.assert_close(reopened.to_tensordict(), expected)

    def test_inplace_methods_write_store_in_nested_tensorclass(self, ztd, tmp_path):
        # #4117: the in-place methods write to the zarr store that a nested
        # tensorclass holds
        expected = ztd.to_tensordict()
        tc = _NestedData(a=torch.zeros(3, 4), n=ztd, batch_size=[3, 4])
        data = TensorDict(tc=tc, batch_size=[3, 4])
        assert data.add_(1) is data
        assert data.update_(data.to_tensordict() * 2) is data
        expected.add_(1).mul_(2)
        reopened = PersistentTensorDict.from_zarr(tmp_path / "s.zarr")
        torch.testing.assert_close(reopened.to_tensordict(), expected)
        assert (tc.a == 2).all()

    @pytest.mark.parametrize("other", [1, torch.ones(4)], ids=["number", "tensor"])
    @pytest.mark.parametrize("nested", [False, True])
    def test_inplace_methods_locked_nested_store_read_again(self, ztd, nested, other):
        # #4106: a locked tensordict caches the leaves that it has read from a
        # store. After an in-place method has written it, it reads them again.
        expected = ztd.to_tensordict()
        data = TensorDict(s=ztd, batch_size=[3, 4])
        if nested:
            data = TensorDict(n=data, batch_size=[3, 4])
        data.lock_()
        for i in range(1, 4):
            assert data.add_(other) is data
            read = (data * 1)["n", "s"] if nested else (data * 1)["s"]
            torch.testing.assert_close(read, expected + i)

    @pytest.mark.parametrize("write", ["set_", "set_at_"])
    @pytest.mark.parametrize("lock", ["store", "holder", "group"])
    def test_set_locked_store_read_again(self, ztd, write, lock):
        # #3989: a locked tensordict caches the leaves that it has read from a
        # store. After set_ or set_at_ has written it, it reads them again.
        group = ztd["b"]
        reads = [(ztd, ("b", "c")), (group, ("c",))]
        if lock == "store":
            ztd.lock_()
        elif lock == "holder":
            reads.append(
                (TensorDict(s=ztd, batch_size=[3, 4]).lock_(), ("s", "b", "c"))
            )
        else:
            # a locked tensordict holds a group of the unlocked store
            reads.append((TensorDict(g=group, batch_size=[3, 4]).lock_(), ("g", "c")))
        for i in range(1, 3):
            for td, _ in reads:
                td.detach(), td.flatten_keys()
            if write == "set_":
                ztd.set_(("b", "c"), torch.full((3, 4, 5), float(i)))
            else:
                ztd.set_at_(("b", "c"), torch.tensor(float(i)), (1, 2))
            expected = ztd.to_tensordict()["b", "c"]
            for td, k in reads:
                torch.testing.assert_close(td.detach()[k], expected)
                torch.testing.assert_close(td.flatten_keys()[".".join(k)], expected)

    def test_locked_store_get_string_after_set_(self, tmp_path):
        # #3989: a locked store read the old string with get() after set_
        # wrote a new one
        data = TensorDict(x=torch.zeros(3, 2), s="old", batch_size=[3])
        store = data.to_zarr(tmp_path / "s.zarr").lock_()
        store.get("s")
        store.set_("s", NonTensorData("new", batch_size=[3]))
        assert store.get("s").data == "new"

    def test_locked_store_gives_its_groups_after_write(self, ztd, tmp_path):
        # #3989: a locked store gives the groups that it gives unlocked, also
        # after a write has erased its lock cache, a change of its groups, and
        # a reopen
        def check(td):
            td.lock_().set_("a", torch.full((3, 4), 2.0))
            groups = {k: td.get(k) for k in ("b", "d") if k in td.keys()}
            keys = {k: sorted(g.keys(True, True), key=str) for k, g in groups.items()}
            td.unlock_()
            for k, g in groups.items():
                assert td.get(k) is g
                assert sorted(g.keys(True, True), key=str) == keys[k]
            return groups

        assert set(check(ztd)) == {"b"}
        ztd.set("e", TensorDict(x=torch.ones(3, 4), batch_size=[3, 4]))
        del ztd["b"]
        ztd.set("b", TensorDict(w=torch.ones(3, 4), batch_size=[3, 4]))
        ztd.rename_key_("e", "d")
        assert sorted(check(ztd)) == ["b", "d"]
        assert (ztd.lock_()["b", "w"] == 1).all()
        ztd.unlock_()
        reopened = PersistentTensorDict.from_zarr(tmp_path / "s.zarr", mode="r+")
        assert sorted(check(reopened)) == ["b", "d"]

    def test_inplace_read_only_raises(self, ztd, tmp_path):
        # The in-place methods raise on a read-only store before they change
        # anything
        ro = PersistentTensorDict.from_zarr(tmp_path / "s.zarr")
        before = ro.to_tensordict()
        match = r"^Calling add_\(\) on a tensordict stored in a file opened read-only"
        with pytest.raises(RuntimeError, match=match):
            ro.add_(1.0)
        with pytest.raises(RuntimeError, match="update_"):
            ro.update_(before + 1)
        torch.testing.assert_close(ro.to_tensordict(), before)
        # masked_fill_ raises on the rows of the store too, as it did before
        mask = torch.tensor([True, False])
        for call in (
            lambda: ro[0:2].masked_fill_(mask, 0.0),
            lambda: lazy_stack([ro[0], ro[1]]).masked_fill_(mask, 0.0),
        ):
            with pytest.raises(ValueError, match="read-only"):
                call()
        torch.testing.assert_close(ro.to_tensordict(), before)

    def test_masked_fill_(self, ztd):
        ztd.zero_()
        ztd.masked_fill_(torch.tensor([True, False, False]), 3.0)
        assert (ztd["a"][0] == 3).all()
        assert (ztd["a"][1:] == 0).all()

    def test_missing_key_reads_no_data(self, ztd, monkeypatch):
        # A membership test for a missing key, and the one in set, must not
        # read the arrays of the store
        reads = []
        getitem = zarr.Array.__getitem__

        def counting_getitem(self, *args, **kwargs):
            reads.append(self.name)
            return getitem(self, *args, **kwargs)

        monkeypatch.setattr(zarr.Array, "__getitem__", counting_getitem)
        assert "missing" not in ztd.keys()
        assert ("b", "missing") not in ztd.keys(True)
        assert "a" in ztd.keys()
        ztd.set(("new_group", "x"), torch.zeros(3, 4))
        assert reads == []
        with pytest.raises(KeyError, match="key missing not found"):
            ztd._get_array("missing")
        assert reads == []

    def test_set_nested_reads_no_data(self, nested_td, monkeypatch):
        # #3731: tc.set(("n", "y"), value) on a tensorclass over the store
        # read every array of n twice
        tc = _NestedData.from_tensordict(nested_td)
        reads = []
        getitem = zarr.Array.__getitem__

        def counting_getitem(self, *args, **kwargs):
            reads.append(self.name)
            return getitem(self, *args, **kwargs)

        monkeypatch.setattr(zarr.Array, "__getitem__", counting_getitem)
        assert tc.set(("n", "new"), torch.ones(3, 2)) is tc
        assert nested_td.set("n", nested_td["n"]) is nested_td
        assert reads == []
        monkeypatch.undo()
        source = _nested_source()
        torch.testing.assert_close(nested_td["n", "new"], torch.ones(3, 2))
        torch.testing.assert_close(nested_td["n", "y"], source["n", "y"])
        torch.testing.assert_close(nested_td["n", "m", "y"], source["n", "m", "y"])

    def test_set_requires_grad_raises(self, ztd):
        # #3731: a value whose leaves require gradients is still refused
        for value in (
            torch.ones(3, 4, requires_grad=True),
            TensorDict(x=torch.ones(3, 4, requires_grad=True), batch_size=[3, 4]),
        ):
            with pytest.raises(RuntimeError, match="requires_grad=True"):
                ztd.set("new", value)
        assert "new" not in ztd.keys()
        assert ztd.requires_grad_().requires_grad is False
        assert not ztd["a"].requires_grad

    def test_fill_zero_masked_fill_no_read(self, ztd, tmp_path, monkeypatch):
        # fill_, zero_, masked_fill_ and detach_ write to the store without
        # reading it
        td = ztd.to_tensordict()

        def no_read(*args, **kwargs):
            raise AssertionError("the store was read")

        backend = type(ztd._backend)
        with monkeypatch.context() as patch:
            patch.setattr(backend, "read_full", no_read)
            patch.setattr(backend, "read_at", no_read)
            assert ztd.detach_() is ztd
            mask = torch.tensor([True, False, True])
            for dest in (ztd, td):
                assert dest.fill_("a", 2.0) is dest
                assert dest.fill_("b", 3.0) is dest
                assert dest.masked_fill_(mask, -1.0) is dest
        reopened = PersistentTensorDict.from_zarr(tmp_path / "s.zarr")
        torch.testing.assert_close(reopened.to_tensordict(), td)
        with monkeypatch.context() as patch:
            patch.setattr(backend, "read_full", no_read)
            patch.setattr(backend, "read_at", no_read)
            assert ztd.zero_() is ztd
        reopened = PersistentTensorDict.from_zarr(tmp_path / "s.zarr")
        torch.testing.assert_close(reopened.to_tensordict(), td.zero_())

    def test_del(self, ztd):
        ztd.del_("a")
        assert "a" not in ztd.keys()

    @pytest.mark.parametrize("key", ["a", "b", ("b", "c")])
    def test_del_existing_key_does_not_warn(self, ztd, key):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ztd.del_(key)
        assert key not in ztd.keys(True)

    @pytest.mark.parametrize("key", ["missing", ("b", "missing")])
    def test_del_missing_key_raises(self, ztd, key):
        # https://github.com/pytorch/tensordict/issues/2062
        with pytest.raises(KeyError):
            ztd.del_(key)
        assert set(ztd.keys(True, True)) == {"a", ("b", "c")}

    def test_rename_key(self, ztd):
        ztd.rename_key_("a", "a2")
        assert "a2" in ztd.keys()
        assert "a" not in ztd.keys()
        with pytest.raises(KeyError, match="already present"):
            ztd.rename_key_("a2", ("b", "c"), safe=True)
        # safe=False replaces the existing entry, as in TensorDict
        a2 = ztd["a2"].clone()
        assert ztd.rename_key_("a2", ("b", "c")) is ztd
        assert set(ztd.keys(True, True)) == {("b", "c")}
        torch.testing.assert_close(ztd["b", "c"], a2)
        # an entry replaces the key that holds it, as in TensorDict: it raised
        # a KeyError
        ztd.rename_key_(("b", "c"), "b")
        assert set(ztd.keys(True, True)) == {"b"}
        torch.testing.assert_close(ztd["b"], a2)

    def test_rename_key_locked_raises(self, ztd):
        # a locked PersistentTensorDict raises, as TensorDict does (#2349)
        ztd.lock_()
        with pytest.raises(RuntimeError, match="locked"):
            ztd.rename_key_("a", "a2")
        assert "a" in ztd.keys()
        assert "a2" not in ztd.keys()

    def test_rename_nested_group(self, ztd):
        ztd.rename_key_("b", "b2")
        assert ("b2", "c") in ztd.keys(True, True)

    def test_rename_key_inside_old_key(self, ztd):
        # a key moved into one of its own entries moves there, as in
        # TensorDict: a group raised RecursionError, and an array TypeError
        expected = ztd.to_tensordict()
        ztd.rename_key_("b", ("b", "b"))
        ztd.rename_key_("a", ("a", "x", "y"))
        assert set(ztd.keys(True, True)) == {("a", "x", "y"), ("b", "b", "c")}
        torch.testing.assert_close(ztd["a", "x", "y"], expected["a"])
        torch.testing.assert_close(ztd["b", "b", "c"], expected["b", "c"])

    def test_pop_nested(self, ztd):
        # https://github.com/pytorch/tensordict/issues/2089
        c = ztd["b", "c"].clone()
        out = ztd.pop("b")
        assert isinstance(out, TensorDict)
        assert set(out.keys()) == {"c"}
        assert (out["c"] == c).all()
        assert "b" not in ztd.keys()
        ztd["b"] = TensorDict(z=torch.zeros(3, 4), batch_size=[3, 4])
        assert set(out.keys()) == {"c"}

        ztd["d", "e", "f"] = torch.ones(3, 4)
        out = ztd.pop(("d", "e"))
        assert isinstance(out, TensorDict)
        assert (out["f"] == 1).all()
        assert ("d", "e") not in ztd.keys(True)

    def test_create_nested(self, ztd):
        ztd.create_nested("nested")
        assert "nested" in ztd.keys()
        ztd["nested", "x"] = torch.zeros(3, 4)
        assert (ztd["nested", "x"] == 0).all()

    def test_create_nested_existing(self, ztd):
        # A tuple key keeps the groups already on the path, and a string key
        # replaces the existing entry (#3008).
        ztd.create_nested(("b", "d"))
        assert set(ztd.keys(True)) == {"a", "b", ("b", "c"), ("b", "d")}
        # a group read before it is replaced is not served from the cache
        ztd["b", "d", "e"] = torch.zeros(3, 4)
        assert set(ztd["b", "d"].keys()) == {"e"}
        ztd.create_nested(("b", "d"))
        assert set(ztd["b", "d"].keys()) == set()
        ztd.create_nested("b")
        assert set(ztd.keys(True)) == {"a", "b"}

    def test_create_nested_lazy_stack(self, ztd):
        # #4123: a lazy stack of files created only the first level of the key
        lazy_stack([ztd]).create_nested(("b", "d"))
        lazy_stack([ztd]).create_nested(("n", "e", "f"))
        assert set(ztd.keys(True)) == {
            "a",
            "b",
            ("b", "c"),
            ("b", "d"),
            "n",
            ("n", "e"),
            ("n", "e", "f"),
        }

    def test_create_nested_read_only(self, ztd, tmp_path):
        # a read-only store raises the errors of zarr's create_group at the
        # first level of the key, as before #3008's fix
        ro = PersistentTensorDict.from_zarr(tmp_path / "s.zarr")
        for key in ("b", ("b", "c"), ("b", "d")):
            with pytest.raises(zarr.errors.ContainsGroupError):
                ro.create_nested(key)
        with pytest.raises(zarr.errors.ContainsArrayError):
            ro.create_nested(("a", "x"))
        with pytest.raises(ValueError, match="read-only"):
            ro.create_nested(("new", "y"))
        assert set(ro.keys(True)) == {"a", "b", ("b", "c")}

    @pytest.mark.parametrize("keys", [False, True])
    @pytest.mark.parametrize(
        "layout", ["files", "dim1", "nested", "held", "held_dense"]
    )
    def test_update_stack_read_only_member_writes_nothing(self, tmp_path, layout, keys):
        # #2979: update_ and copy_ on a lazy stack with a member that is or
        # holds a store opened read-only raise before any member is written
        td = TensorDict(a=torch.zeros(2), batch_size=[2])
        td.to_zarr(tmp_path / "r.zarr")
        read_only = PersistentTensorDict.from_zarr(tmp_path / "r.zarr")
        td.to_zarr(tmp_path / "w.zarr")
        writable = PersistentTensorDict.from_zarr(tmp_path / "w.zarr", mode="r+")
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
                [
                    TensorDict(f=writable, y=y),
                    TensorDict(f=read_only, y=torch.zeros(())),
                ]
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

    @pytest.mark.parametrize("key", ["missing", ("b", "missing")])
    def test_del_missing_key_read_only(self, tmp_path, key):
        # #2062: a store opened read-only raises its own error first
        TensorDict(a=torch.zeros(3), b={"c": torch.zeros(3)}, batch_size=[3]).to_zarr(
            tmp_path / "s.zarr"
        )
        ztd = PersistentTensorDict.from_zarr(tmp_path / "s.zarr", mode="r")
        with pytest.raises(ValueError):
            ztd.del_(key)
        assert set(ztd.keys(True, True)) == {"a", ("b", "c")}

    @pytest.mark.parametrize(
        "key,level,op",
        [
            (key, level, op)
            for key in [(), "", ("",), ("n", ""), "/", ("", "a"), ("n", "/")]
            for level in ("root", "nested", "group")
            for op in ("del_", "delitem", "pop", "pop_default")
            # pop raises for () before it deletes, as on TensorDict. A group
            # freshly opened on its own reads its consolidated metadata, where
            # get does not find the keys that name the group itself, so pop
            # deletes nothing for them
            if not (
                op.startswith("pop")
                and (key == () or (level == "group" and key in ("", ("",), "/")))
            )
        ],
        ids=repr,
    )
    def test_del_empty_key_part_deletes_nothing(self, tmp_path, key, level, op):
        # #4273: the path of an empty key named the group itself, so del_(())
        # deleted the whole store, and ("n", "") deleted "n"
        td = TensorDict(
            a=torch.zeros(3),
            n={"a": torch.ones(3), "n": {"a": torch.full((3,), 2.0)}},
            batch_size=[3],
        )
        ztd = td.to_zarr(tmp_path / "s.zarr")
        if level == "nested":
            ztd = ztd["n"]
        elif level == "group":
            ztd = PersistentTensorDict(
                group=zarr.open_group(tmp_path / "s.zarr", mode="r+")["n"],
                backend="zarr",
                mode="r+",
            )
        error = ValueError if key in ((), "", ("",)) else KeyError
        match = "group itself" if error is ValueError else "not found in Persistent"
        if op == "pop_default" and ztd.get(key, None) is None:
            # a key that the file does not find is missing: pop returns the
            # default, as on TensorDict (zarr 3.1 on a group opened on its own)
            assert ztd.pop(key, None) is None
        else:
            with pytest.raises(error, match=match):
                if op == "del_":
                    ztd.del_(key)
                elif op == "delitem":
                    del ztd[key]
                elif op == "pop":
                    ztd.pop(key)
                else:
                    ztd.pop(key, None)
        reopened = PersistentTensorDict.from_zarr(tmp_path / "s.zarr", mode="r")
        assert (reopened.to_tensordict() == td).all()
        assert set(reopened.keys(True)) == set(td.keys(True))

    def test_del_empty_key_part_unchanged(self, tmp_path):
        # #4273: the calls that raised before deleting, or deleted the entry
        # that the key names, are as before
        td = TensorDict(
            a=torch.zeros(3), n={"a": torch.ones(3), "b": torch.ones(3)}, batch_size=[3]
        )
        td.to_zarr(tmp_path / "s.zarr")
        read_only = PersistentTensorDict.from_zarr(tmp_path / "s.zarr", mode="r")
        for key in [(), "", "n/", ("n", ""), "/"]:
            with pytest.raises(ValueError, match="read-only"):
                read_only.del_(key)
        ztd = PersistentTensorDict.from_zarr(tmp_path / "s.zarr", mode="r+")
        with pytest.raises(KeyError, match="Only NestedKeys"):
            ztd.pop(())
        with pytest.raises(KeyError, match=re.escape("key ('n', 'n', '') not found")):
            ztd.del_(("n", "n", ""))
        with pytest.raises(ValueError, match="invalid"):
            ztd.del_("n/.")
        assert ztd.pop("zz", None) is None
        assert ztd.pop(("n", "zz"), None) is None
        ztd.del_("n/b")
        assert set(ztd.keys(True, True)) == {"a", ("n", "a")}
        # a string key that holds a path deletes what h5py's path rules name, as on main
        ztd.del_("n//a")
        assert set(ztd.keys(True)) == {"a", "n"}
        ztd.del_("n/")
        assert set(ztd.keys(True)) == {"a"}

    @pytest.mark.parametrize(
        "key,op",
        [
            (key, op)
            for key in [
                "",
                ("",),
                "/",
                ("", ""),
                ("n", ""),
                ("n", "/"),
                ("", "a"),
                ("n", "", "a"),
            ]
            for op in [
                "create_nested",
                "set",
                "set_str",
                "setitem",
                "update",
                "update_td",
            ]
            # td[key] = value raises a TypeError for the other keys, as before
            if op != "setitem" or key in (("", "a"), ("n", "", "a"))
            # a TensorDict source merges {"a": value} into the group that ""
            # names, as on main
            if op != "update_td" or key not in (("", "a"), ("n", "", "a"))
        ],
        ids=repr,
    )
    @pytest.mark.parametrize("nested", [False, True])
    def test_write_empty_key_part_replaces_nothing(self, tmp_path, key, nested, op):
        # #4293: zarr read the path without its empty parts, so the key named
        # the group itself or another entry, which the write replaced: ""
        # deleted the whole store, and ("n", "") emptied "n"
        td = TensorDict(
            a=torch.zeros(3),
            n={"a": torch.ones(3), "n": {"a": torch.full((3,), 2.0)}},
            batch_size=[3],
        )
        ztd = td.to_zarr(tmp_path / "s.zarr")
        if nested:
            ztd = ztd["n"]
        value = torch.full((3,), 7.0)
        # with consolidated metadata, zarr raises its own error first for
        # create_nested(("", "")) at the root, before it writes, as before
        own_error = (op, key, nested) == ("create_nested", ("", ""), False)
        with pytest.raises(
            Exception if own_error else ValueError,
            match=None if own_error else "Cannot write the key",
        ):
            if op == "create_nested":
                ztd.create_nested(key)
            elif op == "set":
                ztd.set(key, value)
            elif op == "set_str":
                ztd.set(key, "s")
            elif op == "setitem":
                ztd[key] = value
            elif op == "update":
                ztd.update({key: value})
            else:
                ztd.update(TensorDict({key: value}, batch_size=[3]))
        reopened = PersistentTensorDict.from_zarr(tmp_path / "s.zarr", mode="r")
        assert (reopened.to_tensordict() == td).all()
        assert set(reopened.keys(True)) == set(td.keys(True))

    @pytest.mark.parametrize("key", ["", ("",), ("n", "")], ids=repr)
    def test_write_empty_key_part_group_replaces_nothing(self, tmp_path, key):
        # #4293: in a group opened on its own, set("") replaced the group's
        # entries with the tensor
        td = TensorDict(
            a=torch.zeros(3),
            n={"a": torch.ones(3), "n": {"a": torch.full((3,), 2.0)}},
            batch_size=[3],
        )
        td.to_zarr(tmp_path / "s.zarr")
        ztd = PersistentTensorDict(
            group=zarr.open_group(tmp_path / "s.zarr", mode="r+")["n"],
            backend="zarr",
            mode="r+",
        )
        with pytest.raises(ValueError, match="Cannot write the key"):
            ztd.set(key, torch.full((3,), 7.0))
        reopened = PersistentTensorDict.from_zarr(tmp_path / "s.zarr", mode="r")
        assert (reopened.to_tensordict() == td).all()
        assert set(reopened.keys(True)) == set(td.keys(True))

    @pytest.mark.parametrize("key", [("", "a"), ("", "n")], ids=repr)
    def test_create_nested_through_locked_empty_key_handle(self, tmp_path, key):
        # #4293: a locked tensordict read at "" is not written into: zarr
        # raises for the existing group, as before
        from zarr.errors import ContainsGroupError

        td = TensorDict(
            a=torch.zeros(3),
            n={"a": torch.ones(3), "n": {"a": torch.full((3,), 2.0)}},
            batch_size=[3],
        )
        ztd = td.to_zarr(tmp_path / "s.zarr")
        ztd[""].lock_()
        with pytest.raises(ContainsGroupError):
            ztd.create_nested(key)
        reopened = PersistentTensorDict.from_zarr(tmp_path / "s.zarr", mode="r")
        assert (reopened.to_tensordict() == td).all()
        assert set(reopened.keys(True)) == set(td.keys(True))

    def test_write_empty_key_part_unchanged(self, tmp_path):
        # #4293: a key with an empty part that names no entry, and a string
        # key that holds a path, write as before
        td = TensorDict(
            a=torch.zeros(3),
            n={"a": torch.ones(3), "n": {"a": torch.full((3,), 2.0)}},
            batch_size=[3],
        )
        ztd = td.to_zarr(tmp_path / "s.zarr")
        # a group made by the call itself has nothing to lose
        ztd["n"].create_nested(("n", "n", ""))
        ztd.create_nested(("x", ""))
        ztd.set(("y", "", "b"), torch.full((3,), 7.0))
        reopened = PersistentTensorDict.from_zarr(tmp_path / "s.zarr", mode="r")
        assert {("n", "n", "n"), "x", ("y", "b")} <= set(reopened.keys(True))
        assert (reopened["y", "b"] == 7).all()
        for key in td.keys(True, True):
            assert (reopened[key] == td[key]).all()
        # the key names the group of the tensordict it is written to
        with pytest.raises(ValueError, match="an empty key names the group itself"):
            ztd["n"].set("", torch.full((3,), 7.0))

    def test_write_through_empty_key_handle_unchanged(self, tmp_path):
        # #4293: a tensordict read at an empty key part is the group itself:
        # it writes the entries it lists, as before
        td = TensorDict(
            a=torch.zeros(3),
            n={"a": torch.ones(3), "n": {"a": torch.full((3,), 2.0)}},
            batch_size=[3],
        )
        ztd = td.to_zarr(tmp_path / "s.zarr")
        ztd[""].set_("a", torch.full((3,), 5.0))
        ztd.get(("",)).set("a", torch.full((3,), 6.0))
        ztd["n", ""]["a"] = torch.full((3,), 7.0)
        ztd["n", ""].update({"b": torch.full((3,), 8.0)})
        reopened = PersistentTensorDict.from_zarr(tmp_path / "s.zarr", mode="r")
        assert (reopened["a"] == 6).all()
        assert (reopened["n", "a"] == 7).all()
        assert (reopened["n", "b"] == 8).all()
        assert (reopened["n", "n", "a"] == 2).all()

    @pytest.mark.parametrize("key", ["", (), ("",), "/", "//", ("", "")], ids=repr)
    @pytest.mark.parametrize("nested", [False, True])
    def test_rename_key_naming_group_renames_nothing(self, tmp_path, key, nested):
        # #4294: the path of the key named the group itself, which was copied
        # into its child "new", then deleted with the whole store. In a nested
        # tensordict, the copy never ended.
        td = TensorDict(a=torch.zeros(3), n={"b": torch.ones(3)}, batch_size=[3])
        ztd = td.to_zarr(tmp_path / "s.zarr")
        with pytest.raises(KeyError, match="not found in TensorDict"):
            (ztd["n"] if nested else ztd).rename_key_(key, "new")
        reopened = PersistentTensorDict.from_zarr(tmp_path / "s.zarr", mode="r")
        assert (reopened.to_tensordict() == td).all()
        assert set(reopened.keys(True)) == set(td.keys(True))

    @pytest.mark.parametrize("new_key", ["/", "//", ("n", "/")], ids=repr)
    @pytest.mark.parametrize("nested", [False, True])
    def test_rename_key_to_slash_deletes_nothing(self, tmp_path, new_key, nested):
        # #4294: "/" named the group itself, and ("n", "/") named "n": the
        # existing entry was deleted before the move
        td = TensorDict(
            a=torch.zeros(3),
            n={"a": torch.ones(3), "n": {"a": torch.ones(3)}},
            batch_size=[3],
        )
        ztd = td.to_zarr(tmp_path / "s.zarr")
        with pytest.raises(KeyError, match="already present"):
            (ztd["n"] if nested else ztd).rename_key_("a", new_key)
        reopened = PersistentTensorDict.from_zarr(tmp_path / "s.zarr", mode="r")
        assert (reopened.to_tensordict() == td).all()
        assert set(reopened.keys(True)) == set(td.keys(True))

    @pytest.mark.parametrize(
        "old,new",
        [
            # zarr cannot write an array at a path that ends in "/"
            ("a", "n/"),
            ("a", "x/"),
            ("a", ("n", "b/")),
            # one path is the other, or lies in it
            (("n", "b"), "n/b"),
            ("n/b", "n"),
            (("n/", "b"), "n/"),
            # the store itself
            (("", "a"), ""),
            ("n", "n/z"),
            ("n/", ("n/", "z")),
            # zarr reads a backslash as "/"
            (("n", "b"), "n\\b"),
            ("n", "n\\"),
            ("\\", "q"),
        ],
        ids=repr,
    )
    def test_rename_key_slash_path_loses_nothing(self, tmp_path, old, new):
        # #4331: rename_key_ deleted the entry at the new path, then raised
        td = TensorDict(
            a=torch.zeros(3), n={"b": torch.ones(3)}, x=torch.ones(3), batch_size=[3]
        )
        ztd = td.to_zarr(tmp_path / "s.zarr")
        with pytest.raises(KeyError, match="already present|into itself|not found"):
            ztd.rename_key_(old, new)
        reopened = PersistentTensorDict.from_zarr(tmp_path / "s.zarr", mode="r+")
        assert (reopened.to_tensordict() == td).all()
        assert set(reopened.keys(True)) == set(td.keys(True))
        # as before: the entry stays where it is
        reopened.rename_key_("n", ("n", ""))
        reopened.rename_key_(("n", ""), "n")
        assert (reopened.to_tensordict() == td).all()

    def test_rename_key_slash_array_below_itself(self, tmp_path):
        # the error is zarr's own, and its type depends on the zarr version
        td = TensorDict(a=torch.ones(3), batch_size=[3])
        ztd = td.to_zarr(tmp_path / "s.zarr")
        with pytest.raises((TypeError, ValueError)):
            ztd.rename_key_("a/", ("a/", "y", "z"))
        reopened = PersistentTensorDict.from_zarr(tmp_path / "s.zarr")
        assert set(reopened.keys(True)) == {"a"}
        assert (reopened["a"] == 1).all()

    @pytest.mark.parametrize("safe", [False, True])
    @pytest.mark.parametrize(
        "old,new",
        [
            ("n", ("x", "y")),
            ("n", "x/y"),
            ("n", ("x", "y", "z")),
            (("n", "c"), ("x", "y")),
            ("n", ("s", "y")),
            ("n", ("n2", "x", "y", "z")),
            ("a", ("x", "y", "z")),
            # zarr reads a backslash as "/"
            ("n", "x\\y"),
            ("a", "x\\y"),
            ("a", ("n2", "x\\y")),
            ("a\\", ("a\\", "y")),
        ],
        ids=repr,
    )
    def test_rename_key_below_array_loses_nothing(self, tmp_path, old, new, safe):
        # #4457: zarr 3.1.1 and 3.1.2 copied the entry below an array, where no
        # key shows it, and the entry was deleted
        td = TensorDict(
            a=torch.zeros(3),
            n={"b": torch.ones(3), "c": {"d": torch.ones(3)}},
            n2={"x": torch.ones(3)},
            s="text",
            x=torch.ones(3),
            batch_size=[3],
        )
        ztd = td.to_zarr(tmp_path / "s.zarr")
        with pytest.raises(ValueError):
            ztd.rename_key_(old, new, safe=safe)
        reopened = PersistentTensorDict.from_zarr(tmp_path / "s.zarr", mode="r+")
        assert (reopened.to_tensordict() == td).all()
        assert set(reopened.keys(True)) == set(td.keys(True))
        assert not (tmp_path / "s.zarr" / "x" / "y").exists()
        # as before: zarr has another error for a tensor right below an array, and
        # a tensor can make room for the group that holds it
        with pytest.raises(TypeError):
            reopened.rename_key_("a", ("x", "y"))
        reopened.rename_key_("a", ("a", "y", "z"))
        assert (reopened["a", "y", "z"] == 0).all()

    @pytest.mark.parametrize("key", ["x/y", "x/y/z", "x\\y"])
    def test_set_group_below_array_raises(self, tmp_path, key):
        # #4457: with zarr 3.1.1 and 3.1.2, no key showed the new entry
        td = TensorDict(x=torch.ones(3), batch_size=[3])
        nested = TensorDict(b=torch.ones(3), batch_size=[3])
        ztd = td.to_zarr(tmp_path / "s.zarr")
        with pytest.raises(ValueError):
            ztd.set(key, nested)
        with pytest.raises(ValueError):
            ztd.create_nested(key)
        reopened = PersistentTensorDict.from_zarr(tmp_path / "s.zarr")
        assert (reopened.to_tensordict() == td).all()
        assert [p.name for p in (tmp_path / "s.zarr" / "x").glob("y*")] == []
        td[key] = nested
        with pytest.raises(ValueError):
            td.to_zarr(tmp_path / "s2.zarr")

    def test_rename_clash_deep_renames_nothing(self, tmp_path):
        # #2979: a clash two levels down raises before any name is set, as on
        # TensorDict
        td = TensorDict(
            a=TensorDict(b=torch.zeros(2, 3), batch_size=[2, 3], names=["t", "y"]),
            c=TensorDict(
                d=TensorDict(
                    e=torch.zeros(2, 3, 4),
                    batch_size=[2, 3, 4],
                    names=["t", "u", "x"],
                ),
                batch_size=[2, 3],
                names=["t", "u"],
            ),
            batch_size=[2],
            names=["t"],
        )
        file = td.to_zarr(tmp_path / "s.zarr")
        nested = [file["a"], file["c"], file["c", "d"]]
        with pytest.raises(ValueError, match="non-unique"):
            file.names = ["x"]
        assert file.names == ["t"]
        assert [td.names for td in nested] == [
            ["t", "y"],
            ["t", "u"],
            ["t", "u", "x"],
        ]

    @pytest.mark.parametrize("key", ["s", ("s", "x"), ("b", "s", "x")])
    def test_create_nested_view_over_non_tensor(self, ztd, key):
        # #4127: create_nested on a view of a store did nothing over a string
        ztd["s"] = "text"
        ztd["b", "s"] = "text"
        for view in (ztd[0], ztd[:2]):
            with pytest.raises(RuntimeError, match="in place of a non-tensor"):
                view.create_nested(key)
        assert set(ztd.keys(True)) == {"a", "b", ("b", "c"), "s", ("b", "s")}
        assert ztd["s"] == ztd["b", "s"] == "text"

    @pytest.mark.parametrize("op", ["del_", "pop", "create_nested", "rename_key_"])
    def test_replace_group_through_child(self, tmp_path, op):
        # a group that a child deletes or replaces is not served from the
        # cache of the tensordicts above it (#3181)
        e = TensorDict(f=torch.zeros(3, 4), batch_size=[3, 4])
        td = TensorDict(
            n=TensorDict(d=TensorDict(e=e, batch_size=[3]), batch_size=[3]),
            batch_size=[3],
        )
        ztd = td.to_zarr(tmp_path / "t.zarr")
        # the root and its child cache their own copies of the group
        assert ztd["n", "d", "e"].batch_size == (3, 4)
        assert ztd["n"]["d", "e"].batch_size == (3, 4)
        child = ztd["n"]["d"]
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
        for sub in (ztd["n", "d", "e"], ztd["n"]["d", "e"], child["e"]):
            assert set(sub.keys()) == {"g"}
            assert sub.batch_size == (3,)

    def test_kwargs_passthrough(self, tmp_path):
        td = TensorDict({"a": torch.randn(64, 64)}, batch_size=[64])
        td.to_zarr(tmp_path / "s.zarr", chunks=(16, 64))
        root = zarr.open_group(str(tmp_path / "s.zarr"), mode="r")
        assert root["a"].chunks == (16, 64)

    def test_kwargs_passthrough_nested(self, tmp_path):
        # create-kwargs must reach the leaves of nested tensordicts too
        # https://github.com/pytorch/tensordict/issues/1758
        from zarr.codecs import ZstdCodec

        td = TensorDict(
            {
                "a": torch.zeros(64, 3),
                "b": {"c": torch.zeros(64, 3), "d": {"e": torch.zeros(64, 3)}},
            },
            batch_size=[64],
        )
        td.to_zarr(tmp_path / "s.zarr", chunks=(16,), compressors=ZstdCodec(level=3))
        root = zarr.open_group(str(tmp_path / "s.zarr"), mode="r")
        for key in ("a", "b/c", "b/d/e"):
            assert root[key].chunks == (16, 3), key
            assert root[key].compressors, key
        td_back = TensorDict.from_zarr(tmp_path / "s.zarr")
        assert (td_back == td).all()

    def test_to_context_manager_writes_in_place(self, tmp_path, monkeypatch):
        # the write-back of to() reads nothing and keeps the layout of the
        # arrays, also for a store reopened without its creation arguments
        td = TensorDict(
            {"a": torch.arange(8.0), "b": {"c": torch.zeros(8)}}, batch_size=[8]
        )
        td.to_zarr(tmp_path / "s.zarr", chunks=(2,))
        ztd = PersistentTensorDict.from_zarr(tmp_path / "s.zarr", mode="r+")
        reads = []
        getitem = zarr.Array.__getitem__

        def counting_getitem(self, *args, **kwargs):
            reads.append(self.path)
            return getitem(self, *args, **kwargs)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with ztd.to(torch.float64) as td64:
                td64["a"] += 1
                td64["b", "d"] = torch.ones(8)
                monkeypatch.setattr(zarr.Array, "__getitem__", counting_getitem)
        monkeypatch.undo()
        assert reads == []
        root = zarr.open_group(str(tmp_path / "s.zarr"), mode="r")
        assert root["a"].chunks == (2,)
        assert root["b/c"].chunks == (2,)
        assert ztd["a"].dtype == torch.float32
        assert (ztd["a"] == torch.arange(8.0) + 1).all()
        assert (ztd["b", "d"] == 1).all()

    def test_to_context_manager_changes_entry_type(self, tmp_path):
        # as on a TensorDict, a group that the block replaces with a tensor is
        # replaced, and a tensor replaced with a tensordict raises
        td = TensorDict(
            {"a": torch.arange(8.0), "b": {"c": torch.zeros(8)}}, batch_size=[8]
        )
        td.to_zarr(tmp_path / "s.zarr")
        ztd = PersistentTensorDict.from_zarr(tmp_path / "s.zarr", mode="r+")
        with ztd.to(torch.float64) as td64:
            td64["b"] = torch.ones(8)
        assert set(ztd.keys(True, True)) == {"a", "b"}
        assert (ztd["b"] == 1).all()
        with pytest.raises(RuntimeError, match="cannot set a tensor collection"):
            with ztd.to(torch.float64) as td64:
                td64["a"] = TensorDict(c=torch.ones(8), batch_size=[8])
        assert set(ztd.keys(True, True)) == {"a", "b"}
        assert (ztd["a"] == torch.arange(8.0)).all()

    def test_chunks_heterogeneous_ranks(self, tmp_path):
        # a single chunks spec constrains the leading dims of every leaf,
        # whatever its rank, and leaves non-tensor payloads untouched
        td = TensorDict(
            {
                "images": torch.randn(128, 3, 8, 8),
                "labels": torch.randint(10, (128,)),
                "note": "some text",
            },
            batch_size=[128],
        )
        td.to_zarr(tmp_path / "s.zarr", chunks=(16,))
        root = zarr.open_group(str(tmp_path / "s.zarr"), mode="r")
        assert root["images"].chunks == (16, 3, 8, 8)
        assert root["labels"].chunks == (16,)
        td_back = TensorDict.from_zarr(tmp_path / "s.zarr")
        assert (td_back["images"] == td["images"]).all()
        assert td_back["note"] == "some text"

    def test_consolidated_metadata_written(self, tmp_path):
        td = TensorDict({"a": torch.randn(3), "b": {"c": torch.randn(3)}}, [3])
        td.to_zarr(tmp_path / "s.zarr")
        root = zarr.open_group(str(tmp_path / "s.zarr"), mode="r")
        assert root.metadata.consolidated_metadata is not None

    def test_consolidated_metadata_stays_fresh(self, tmp_path):
        # structural mutations must not leave stale consolidated metadata behind
        td = TensorDict({"a": torch.randn(3)}, batch_size=[3])
        td.to_zarr(tmp_path / "s.zarr")
        ztd = PersistentTensorDict(
            filename=str(tmp_path / "s.zarr"), mode="r+", batch_size=[3], backend="zarr"
        )
        ztd["new"] = torch.rand(3)
        ztd.del_("a")
        reread = TensorDict.from_zarr(tmp_path / "s.zarr")
        assert "new" in reread.keys()
        assert "a" not in reread.keys()

    def test_default_layout(self, tmp_path):
        td = TensorDict({"a": torch.randn(8, 8)}, batch_size=[8])
        td.to_zarr(tmp_path / "s.zarr")
        root = zarr.open_group(str(tmp_path / "s.zarr"), mode="r")
        # single chunk, no compression by default
        assert root["a"].chunks == (8, 8)
        assert not root["a"].compressors

    def test_compression(self, tmp_path):
        from zarr.codecs import ZstdCodec

        td = TensorDict({"a": torch.zeros(1024, 1024)}, batch_size=[1024])
        td.to_zarr(tmp_path / "s.zarr", compressors=ZstdCodec())
        td_recon = TensorDict.from_zarr(tmp_path / "s.zarr")
        assert (td_recon["a"] == 0).all()
        root = zarr.open_group(str(tmp_path / "s.zarr"), mode="r")
        assert root["a"].compressors

    @pytest.mark.parametrize("locked", [False, True])
    @pytest.mark.parametrize("kind", ["file", "params", "nested", "stack"])
    def test_gather_out_file(self, tmp_path, kind, locked):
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
            files = [row.to_zarr(tmp_path / f"{i}.zarr") for i, row in enumerate(old)]
            file = out = lazy_stack(files)
        else:
            files = [old.to_zarr(tmp_path / "file.zarr")]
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

    def test_gather_out_view_of_file(self, tmp_path):
        # #4155: a view writes its rows into the file, and nothing else
        td = TensorDict(a=torch.arange(3.0), batch_size=[3])
        index = torch.tensor([2, 0, 1])
        old = TensorDict(a=-torch.ones(5), batch_size=[5])
        file = old.to_zarr(tmp_path / "file.zarr")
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


@pytest.mark.skipif(not _has_zarr, reason="zarr>=3.0 not found.")
class TestZarrStores:
    @pytest.mark.parametrize("call", ["to_zarr", "from_zarr", "persistent"])
    def test_zarr_2_raises_import_error(self, tmp_path, monkeypatch, call):
        # #3298: every zarr path names the zarr version it needs; to_zarr
        # failed inside zarr 2 with a TypeError about use_consolidated
        import zarr

        td = TensorDict(a=torch.zeros(3), batch_size=[3])
        td.to_zarr(tmp_path / "a.zarr")
        open_group = zarr.open_group

        def zarr_2_open_group(*args, **kwargs):
            # zarr 2's open_group has no use_consolidated
            if "use_consolidated" in kwargs:
                raise TypeError(
                    "open_group() got an unexpected keyword argument 'use_consolidated'"
                )
            return open_group(*args, **kwargs)

        monkeypatch.setattr(zarr, "__version__", "2.18.3")
        monkeypatch.setattr(zarr, "open_group", zarr_2_open_group)
        calls = {
            "to_zarr": lambda: td.to_zarr(tmp_path / "b.zarr"),
            "from_zarr": lambda: TensorDict.from_zarr(tmp_path / "a.zarr"),
            "persistent": lambda: PersistentTensorDict(
                filename=str(tmp_path / "c.zarr"),
                backend="zarr",
                mode="w",
                batch_size=[3],
            ),
        }
        with pytest.raises(
            ImportError, match=r"requires zarr>=3\.1\.1, got zarr==2\.18\.3"
        ):
            calls[call]()

    @pytest.mark.parametrize(
        "version,ok",
        [
            ("3.0.8", False),
            ("3.1.0", False),
            ("3.1.1rc1", False),
            ("3.1.1.dev3", False),
            ("3.1.1", True),
            ("3.1.2.dev5+g1234abc", True),
            ("3.2.0", True),
            ("4.0.0", True),
        ],
    )
    def test_zarr_below_3_1_1_raises_import_error(
        self, tmp_path, monkeypatch, version, ok
    ):
        # #3352: the zarr extra needs zarr>=3.1.1 (3.0.0-3.0.7 are yanked,
        # 3.0.8-3.1.0 warn on every string array); the check accepted any zarr 3
        import zarr

        monkeypatch.setattr(zarr, "__version__", version)
        backend = tensordict_persistent._ZarrBackend()
        if ok:
            backend.check_available()
            return
        with pytest.raises(
            ImportError,
            match=rf"requires zarr>=3\.1\.1, got zarr=={re.escape(version)}\. "
            r"Upgrade with `pip install 'zarr>=3\.1\.1'`",
        ):
            backend.check_available()
        with pytest.raises(ImportError, match=r"requires zarr>=3\.1\.1"):
            PersistentTensorDict(
                filename=str(tmp_path / "a.zarr"),
                backend="zarr",
                mode="w",
                batch_size=[3],
            )

    def test_explicit_store(self, tmp_path):
        from zarr.storage import LocalStore

        td = TensorDict({"a": torch.randn(3)}, batch_size=[3])
        store = LocalStore(str(tmp_path / "s.zarr"))
        td.to_zarr(store)
        td_recon = TensorDict.from_zarr(
            LocalStore(str(tmp_path / "s.zarr"), read_only=True)
        )
        assert (td_recon["a"] == td["a"]).all()

    def test_zip_store(self, tmp_path):
        from zarr.storage import ZipStore

        td = TensorDict(
            {"a": torch.randn(3), "b": {"c": torch.randn(3, 4)}}, batch_size=[3]
        )
        store = ZipStore(str(tmp_path / "s.zarr.zip"), mode="w")
        ztd = td.to_zarr(store)
        ztd.close()

        store_read = ZipStore(str(tmp_path / "s.zarr.zip"), mode="r")
        td_recon = TensorDict.from_zarr(store_read)
        assert td_recon.batch_size == torch.Size([3])
        assert (td_recon["a"] == td["a"]).all()
        assert (td_recon["b", "c"] == td["b", "c"]).all()
        td_recon.close()

    def test_zip_store_nontensor_written_once(self, tmp_path):
        # a zip entry cannot be replaced: the non-tensor marker must be
        # written with the array, not in a second zarr.json entry
        import zipfile

        from zarr.storage import ZipStore

        path = tmp_path / "s.zarr.zip"
        td = TensorDict({"a": torch.randn(3), "s": "a string"}, batch_size=[3])
        store = ZipStore(str(path), mode="w")
        td.to_zarr(store).close()

        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
        assert names.count("s/zarr.json") == 1
        td_recon = TensorDict.from_zarr(ZipStore(str(path), mode="r"))
        assert td_recon["s"] == "a string"
        td_recon.close()

    @pytest.mark.parametrize("named", [False, True])
    def test_zip_store_groups_written_once(self, tmp_path, named):
        # each group's zarr.json is written with its attributes, once
        import zipfile

        from zarr.storage import ZipStore

        path = tmp_path / "s.zarr.zip"
        td = TensorDict(
            {"a": torch.randn(4, 3), "b": {"c": {"d": torch.randn(4, 2, 5)}}},
            batch_size=[4],
        )
        td["b"].batch_size = [4, 2]
        if named:
            td.names = ["t"]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            store = ZipStore(str(path), mode="w")
            td.to_zarr(store).close()

        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
        assert len(names) == len(set(names))
        td_recon = TensorDict.from_zarr(ZipStore(str(path), mode="r"))
        assert td_recon.batch_size == torch.Size([4])
        assert td_recon["b"].batch_size == torch.Size([4, 2])
        assert td_recon["b", "c"].batch_size == torch.Size([4, 2])
        assert td_recon.names == (["t"] if named else [None])
        assert (td_recon["b", "c", "d"] == td["b", "c", "d"]).all()
        td_recon.close()

    def test_zip_store_from_dict_named_groups_written_once(self, tmp_path):
        # the nested groups of a named source keep their names, so that
        # from_dict writes each group's zarr.json once (#2252)
        import zipfile

        from zarr.storage import ZipStore

        path = tmp_path / "s.zarr.zip"
        td = TensorDict(
            {
                "meta": {"m": torch.randn(4, 3)},
                "b": {"c": {"d": torch.randn(4, 2, 5)}},
                "e": TensorDict({}, [4, 3]),
            },
            batch_size=[4],
            names=["t"],
        )
        # no warnings filter: the metadata rewrite is best effort and would
        # swallow the duplicate-entry warning raised as an error
        store = ZipStore(str(path), mode="w")
        ptd = PersistentTensorDict.from_dict(td, store, backend="zarr")
        assert ptd["meta"].names == ["t"]
        assert ptd["b"]["c"].names == ["t"]
        ptd["s"] = TensorDict(
            {"y": torch.zeros(4, 2)}, batch_size=[4, 2], names=["t", "u"]
        )
        assert ptd["s"].names == ["t", "u"]
        ptd.close()

        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
        assert len(names) == len(set(names))
        td_recon = TensorDict.from_zarr(ZipStore(str(path), mode="r"))
        assert td_recon["meta"].names == ["t"]
        assert (td_recon["b", "c", "d"] == td["b", "c", "d"]).all()
        td_recon.close()

    def test_rename_clashing_with_nested_names_raises(self, tmp_path):
        # a new name that clashes with a kept nested name raises, as on
        # TensorDict, and the names stay as they were
        sub = TensorDict({"y": torch.zeros(4, 2)}, [4, 2], names=["t", "x"])
        td = TensorDict({"s": sub}, [4], names=["t"])
        with pytest.raises(ValueError, match="non-unique"):
            PersistentTensorDict.from_dict(
                td, tmp_path / "a.zarr", backend="zarr", names=["x"]
            )
        ptd = PersistentTensorDict.from_dict(td, tmp_path / "b.zarr", backend="zarr")
        with pytest.raises(ValueError, match="non-unique"):
            ptd.names = ["x"]
        assert ptd.names == ["t"]
        assert ptd["s"].names == ["t", "x"]
        ptd.close()

    def test_group_kwarg(self, tmp_path):
        td = TensorDict({"a": torch.randn(3), "b": {"c": torch.randn(3)}}, [3])
        td.to_zarr(tmp_path / "s.zarr")
        root = zarr.open_group(str(tmp_path / "s.zarr"), mode="r")
        sub = PersistentTensorDict(group=root["b"], backend="zarr", batch_size=[3])
        assert (torch.as_tensor(sub["c"]) == td["b", "c"]).all()

    def test_from_schema(self, tmp_path):
        td = TensorDict.from_schema(
            {"obs": ([4], torch.float32), "reward": ([], torch.int64)},
            batch_size=[8],
            storage="zarr",
            filename=str(tmp_path / "s.zarr"),
        )
        assert isinstance(td, PersistentTensorDict)
        assert td["obs"].shape == torch.Size([8, 4])
        assert (td["obs"] == 0).all()
        td[0] = TensorDict(
            {"obs": torch.ones(4), "reward": torch.ones((), dtype=torch.int64)}, []
        )
        assert (td["obs"][0] == 1).all()
        assert (td["obs"][1:] == 0).all()

    def test_from_schema_unknown_storage_lists_zarr(self):
        with pytest.raises(ValueError, match="zarr"):
            TensorDict.from_schema({"a": ([1], torch.float32)}, storage="nope")


@pytest.mark.skipif(not _has_zarr, reason="zarr>=3.0 not found.")
class TestZarrSerialization:
    @classmethod
    def worker(cls, ztd, q1, q2):
        assert isinstance(ztd, PersistentTensorDict)
        q1.put(ztd["base", "sub"])
        assert q2.get(timeout=TIMEOUT) == "checked"
        val = ztd["base", "sub", "default"] + 1
        q1.put(val)
        assert q2.get(timeout=TIMEOUT) == "checked"
        q1.close()
        q2.close()

    def test_zarr_multiprocessing(self, tmp_path):
        arr = np.random.randn(1000)
        td = TensorDict(
            {("base", "sub", "default"): torch.as_tensor(arr)}, batch_size=[]
        )
        td.to_zarr(tmp_path / "groups.zarr")
        persistent_td = PersistentTensorDict(
            filename=str(tmp_path / "groups.zarr"), batch_size=[], backend="zarr"
        )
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

    def test_pickle_roundtrip(self, tmp_path):
        td = TensorDict(
            {"a": torch.randn(3, 4), "b": {"c": torch.randn(3, 4, 5)}},
            batch_size=[3, 4],
        )
        ztd = td.to_zarr(tmp_path / "s.zarr")
        ztd2 = pickle.loads(pickle.dumps(ztd))
        assert ztd2.batch_size == ztd.batch_size
        assert (ztd2["a"] == ztd["a"]).all()
        assert (ztd2["b", "c"] == ztd["b", "c"]).all()

    @pytest.mark.parametrize("mode", ["w", "w-", "x", "a", "r+"])
    @pytest.mark.parametrize("op", ["copy", "to", "replace", "pickle", "clone"])
    def test_copy_keeps_store_data(self, tmp_path, mode, op):
        # #3606: a copy opened the store again with the mode of the original,
        # and "w" emptied the store ("w-" and "x" raised). "a" and "r+" pin
        # the modes that worked, and "pickle" a call that worked in each mode.
        pytest.importorskip("zarr", minversion="3")
        path = str(tmp_path / "s.zarr")
        if mode == "r+":
            PersistentTensorDict(filename=path, mode="w", backend="zarr").close()
        ztd = PersistentTensorDict(
            filename=path, mode=mode, backend="zarr", batch_size=[3]
        )
        ztd["a"] = torch.arange(3.0)
        ztd["n", "b"] = torch.ones(3, 2)
        if op == "copy":
            out = ztd.copy()
        elif op == "to":
            out = ztd.to("cpu")
        elif op == "replace":
            out = ztd.replace(c=torch.zeros(3))
        elif op == "pickle":
            out = pickle.loads(pickle.dumps(ztd))
        else:
            out = ztd.clone(newfile=str(tmp_path / "clone.zarr"))
        assert out.mode == mode
        for td in (out, ztd):
            assert (td["a"] == torch.arange(3.0)).all()
            assert (td["n", "b"] == 1).all()
        # the copy is as writable as the original, and shares its store
        out["d"] = torch.full((3,), 2.0)
        assert ("d" in ztd.keys()) is (op != "clone")
        out.close()
        ztd.close()
        stored = PersistentTensorDict(
            filename=path, mode="r", backend="zarr", batch_size=[3]
        )
        assert (stored["a"] == torch.arange(3.0)).all()
        assert (stored["n", "b"] == 1).all()

    @pytest.mark.parametrize(
        "op", ["copy", "copy.copy", "to", "cpu", "replace", "clone", "stack"]
    )
    def test_copy_never_empties_store_with_unbatched(self, tmp_path, op):
        # #4444: with mode="w", the copy of a tensordict whose UnbatchedTensor
        # does not fit the batch size deleted every entry of the store
        pytest.importorskip("zarr", minversion="3")
        path = str(tmp_path / "s.zarr")
        ztd = PersistentTensorDict(
            filename=path, mode="w", backend="zarr", batch_size=[3]
        )
        ztd["a"] = torch.arange(3.0)
        with pytest.warns(UserWarning, match="UnbatchedTensor"):
            ztd["u"] = UnbatchedTensor(torch.ones(5))
        ops = {
            "copy": ztd.copy,
            "copy.copy": lambda: copy.copy(ztd),
            "to": lambda: ztd.to("cpu"),
            "cpu": ztd.cpu,
            "replace": lambda: ztd.replace(c=torch.zeros(3)),
            "clone": lambda: ztd.clone(newfile=str(tmp_path / "clone.zarr")),
            "stack": lambda: lazy_stack([ztd, ztd]).copy(),
        }
        with pytest.raises(ValueError, match=r"batch size .*s\.zarr"):
            ops[op]()
        assert sorted(ztd.keys()) == ["a", "u"]
        assert (ztd["a"] == torch.arange(3.0)).all()
        assert (ztd["u"] == 1).all()

    @pytest.mark.parametrize("content", ["missing", "empty", "truncated"])
    @pytest.mark.parametrize("as_store", [False, True])
    def test_copy_never_empties_store_without_metadata(
        self, tmp_path, content, as_store
    ):
        # #4444: with mode="w", a copy deleted the entries of a store whose
        # root metadata is missing or damaged
        pytest.importorskip("zarr", minversion="3")
        from zarr.storage import LocalStore

        root = tmp_path / "s.zarr"
        ztd = PersistentTensorDict(
            filename=LocalStore(root) if as_store else str(root),
            mode="w",
            backend="zarr",
            batch_size=[3],
        )
        ztd["a"] = torch.arange(3.0)
        metadata = root / "zarr.json"
        if content == "missing":
            metadata.unlink()
        else:
            size = 0 if content == "empty" else metadata.stat().st_size // 2
            os.truncate(metadata, size)

        def files():
            return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}

        before = files()
        # FileNotFoundError, or the ValueError of the JSON decoder
        error = FileNotFoundError if content == "missing" else ValueError
        with pytest.raises(error, match=r"s\.zarr"):
            ztd.copy()
        assert files() == before
        # a folder that holds nothing gets a new store
        for p in before:
            p.unlink()
        out = ztd.copy()
        assert not list(out.keys())
        assert metadata.exists()

    @pytest.mark.parametrize("mode", ["w", "w-", "x"])
    def test_copy_of_unreadable_store_follows_mode(self, tmp_path, mode):
        # #3606: pins what a copy does with a store that "r+" cannot open as a
        # group, here one whose path now holds an array. The mode of the
        # original decides, as it did before the copy tried "r+": "w-" and "x"
        # refuse the store. "w" raises the error of "r+" and leaves the store
        # as it was (#4444).
        pytest.importorskip("zarr", minversion="3")
        import zarr

        path = str(tmp_path / "s.zarr")
        ztd = PersistentTensorDict(
            filename=path, mode=mode, backend="zarr", batch_size=[3]
        )
        ztd["a"] = torch.arange(3.0)
        zarr.open_array(path, mode="w", shape=(3,), dtype="f4")
        if mode == "w":
            # zarr 3.1 raises an AssertionError, and later a ValueError
            with pytest.raises((ValueError, AssertionError)):
                ztd.copy()
            assert zarr.open_array(path, mode="r").shape == (3,)
        else:
            with pytest.raises(FileExistsError) as excinfo:
                ztd.copy()
            assert type(excinfo.value) is FileExistsError

    @pytest.mark.parametrize("op", ["copy", "to", "pickle"])
    def test_copy_of_read_only_store_refuses_writes(self, tmp_path, op):
        # #3606: a copy of a read-only tensordict stays read-only
        pytest.importorskip("zarr", minversion="3")
        path = str(tmp_path / "s.zarr")
        ztd = PersistentTensorDict(
            filename=path, mode="w", backend="zarr", batch_size=[3]
        )
        ztd["a"] = torch.arange(3.0)
        ztd.close()
        ztd = PersistentTensorDict(
            filename=path, mode="r", backend="zarr", batch_size=[3]
        )
        if op == "copy":
            out = ztd.copy()
        elif op == "to":
            out = ztd.to("cpu")
        else:
            out = pickle.loads(pickle.dumps(ztd))
        assert out.mode == "r"
        assert (out["a"] == torch.arange(3.0)).all()
        with pytest.raises(ValueError, match="read-only"):
            out["d"] = torch.zeros(3)

    def test_pickle_locked_after_nested_access(self, tmp_path):
        # gh-2920: locking after reading a nested view left a weakref in the
        # pickled state
        td = TensorDict(
            {"a": torch.randn(3), ("b", "c"): torch.randn(3), ("b", "s"): "text"},
            batch_size=[3],
        )
        ztd = td.to_zarr(tmp_path / "s.zarr")
        ztd["b"]
        ztd.lock_()
        ztd2 = pickle.loads(pickle.dumps(ztd))
        assert ztd2.is_locked
        assert ztd2["b"].is_locked
        assert (ztd2["a"] == ztd["a"]).all()
        assert (ztd2["b", "c"] == ztd["b", "c"]).all()
        assert ztd2["b", "s"] == "text"

    @staticmethod
    def _loader_data(tmp_path):
        td = TensorDict(
            {
                "x": torch.randn(300, 4),
                ("nested", "y"): torch.arange(300),
                "s": "text",
            },
            batch_size=[300],
        )
        return td.to_zarr(tmp_path / "s.zarr")

    # gh-3218: the workers sent a lazy view of the store, so the main process
    # read every batch
    @pytest.mark.timeout(120)
    def test_dataloader_workers_read_rows(self, tmp_path, monkeypatch):
        ztd = self._loader_data(tmp_path)
        reads = []
        read_array_at = PersistentTensorDict._read_array_at

        def logged_read_array_at(self, array, idx):
            reads.append(array.name)
            return read_array_at(self, array, idx)

        monkeypatch.setattr(
            PersistentTensorDict, "_read_array_at", logged_read_array_at
        )
        batch_sampler = BatchSampler(SequentialSampler(range(300)), 64, False)
        loader = DataLoader(  # noqa: TOR401
            ztd, batch_size=64, num_workers=2, collate_fn=_keep_batch
        )
        batches = list(loader)
        assert len(batches) == 5
        for idx, batch in zip(batch_sampler, batches):
            assert type(batch) is TensorDict
            assert type(batch["nested"]) is TensorDict
            expected = ztd[idx].to_tensordict()
            assert batch.batch_size == expected.batch_size
            assert (batch["x"] == expected["x"]).all()
            assert (batch["nested", "y"] == expected["nested", "y"]).all()
            assert batch["s"] == expected["s"]
        # the workers read the rows, the main process none
        reads.clear()
        for batch in batches:
            batch["x"], batch["nested", "y"]
        assert reads == []

    # gh-3218: in a worker, the batch pickles with its rows, not as a view
    def test_getitems_in_worker(self, tmp_path, monkeypatch):
        ztd = self._loader_data(tmp_path)
        monkeypatch.setattr(
            tensordict_persistent, "get_worker_info", object, raising=False
        )
        batch = pickle.loads(pickle.dumps(ztd.__getitems__([3, 1, 4])))
        assert type(batch) is TensorDict
        assert (batch["x"] == ztd["x"][[3, 1, 4]]).all()
        # a key still gives the entry
        assert (ztd.__getitems__("x") == ztd["x"]).all()
        assert (ztd.__getitems__(("nested", "y")) == ztd["nested", "y"]).all()

    @pytest.mark.timeout(120)
    def test_dataloader_no_workers_gives_view(self, tmp_path):
        ztd = self._loader_data(tmp_path)
        batch = next(iter(DataLoader(ztd, batch_size=64)))  # noqa: TOR401
        assert type(batch) is _SubTensorDict
        # a write to the batch reaches the store
        batch["x"] = torch.zeros(64, 4)
        assert (ztd["x"][:64] == 0).all()
        assert (ztd["x"][64:] != 0).any()


@pytest.mark.skipif(not _has_zarr, reason="zarr>=3.0 not found.")
class TestZarrInterop:
    def test_to_tensordict(self, tmp_path):
        td = TensorDict(
            {"a": torch.randn(3, 4), "b": {"c": torch.randn(3, 4, 5)}},
            batch_size=[3, 4],
        )
        ztd = td.to_zarr(tmp_path / "s.zarr")
        td2 = ztd.to_tensordict()
        assert (td2 == td).all()

    def test_memmap(self, tmp_path):
        td = TensorDict(
            {"a": torch.randn(3, 4), "b": {"c": torch.randn(3, 4, 5)}},
            batch_size=[3, 4],
        )
        ztd = td.to_zarr(tmp_path / "s.zarr")
        mm = ztd.memmap(tmp_path / "memmap")
        assert (mm["a"] == td["a"]).all()
        mm_loaded = TensorDict.load_memmap(tmp_path / "memmap")
        assert (mm_loaded["a"] == td["a"]).all()

    def test_clone(self, tmp_path):
        td = TensorDict(
            {"a": torch.randn(3, 4), "b": {"c": torch.randn(3, 4, 5)}, "d": "a string"},
            batch_size=[3, 4],
        )
        ztd = td.to_zarr(tmp_path / "s.zarr")
        clone = ztd._clone(recurse=True, newfile=str(tmp_path / "clone.zarr"))
        assert (clone["a"] == td["a"]).all()
        assert clone["d"] == "a string"
        # the cloned store is loadable on its own with the right batch size
        reload = TensorDict.from_zarr(tmp_path / "clone.zarr")
        assert reload.batch_size == torch.Size([3, 4])

    @staticmethod
    def _open_own(tmp_path, mode="r"):
        data = TensorDict(
            {"a": torch.arange(1, 5), "s": "text", "n": {"b": torch.ones(4, 2)}},
            batch_size=[4],
        )
        path = tmp_path / "s.zarr"
        data.to_zarr(path)
        return path, TensorDict.from_zarr(path, mode=mode)

    @staticmethod
    def _check_saved(path, out, expected):
        for td in (out, TensorDict.from_zarr(path)):
            assert td.batch_size == expected.batch_size
            assert set(td.keys(True, True)) == set(expected.keys(True, True))
            assert (td.to_tensordict() == expected).all()

    @pytest.mark.parametrize("mode", ["r", "r+"])
    @pytest.mark.parametrize("save", ["to_zarr", "from_dict", "clone"])
    def test_save_over_source(self, tmp_path, save, mode):
        # #4446: the store was emptied before it was read, so it held zeros or
        # nothing after the save
        for nested in (False, True):
            path, td = self._open_own(tmp_path, mode)
            source = td["n"] if nested else td
            expected = source.to_tensordict()
            for _ in range(2):
                if save == "to_zarr":
                    out = source.to_zarr(path)
                elif save == "from_dict":
                    out = PersistentTensorDict.from_dict(source, path, backend="zarr")
                else:
                    out = source.clone(newfile=path)
                self._check_saved(path, out, expected)
                source = out

    @pytest.mark.parametrize("mode", ["r", "r+"])
    @pytest.mark.parametrize(
        "source",
        [
            lambda td: td[:2],
            lambda td: td["n"][1],
            lambda td: TensorDict(x=td[:2], batch_size=[2]),
            lambda td: TensorDict(batch_size=[4]).update(td),
            lambda td: lazy_stack([td["n"].to_tensordict(), td["n"]]),
            lambda td: TensorDict(x=lazy_stack([td, td]), batch_size=[2]),
            lambda td: _NestedData(
                a=torch.ones(4),
                n=_NestedData(a=torch.ones(4), n=td["n"], batch_size=[4]),
                batch_size=[4],
            ),
            lambda td: TensorDictParams(
                TensorDict(x=td["n"], batch_size=[4]), no_convert=True
            ),
        ],
        ids=[
            "slice",
            "row",
            "slice_in_td",
            "update",
            "stack",
            "stack_in_td",
            "tensorclass",
            "params",
        ],
    )
    def test_save_part_or_holder_over_source(self, tmp_path, source, mode):
        # #4446
        path, td = self._open_own(tmp_path, mode)
        source = source(td)
        expected = source.to_tensordict()
        out = PersistentTensorDict.from_dict(source, path, backend="zarr")
        self._check_saved(path, out, expected)

    @pytest.mark.parametrize("through", ["path", "link", "url"])
    def test_save_over_source_spelled_otherwise(self, tmp_path, through, monkeypatch):
        # #4446
        from zarr.storage import LocalStore, StorePath

        source = path = tmp_path / "s.zarr"
        spellings = [
            lambda: "./s.zarr/",
            lambda: "missing/../s.zarr",
            lambda: LocalStore("s.zarr"),
            lambda: path / "n",
        ]
        if through == "link":
            if sys.platform == "win32":
                pytest.skip("Windows needs a permission to make links")
            source = tmp_path / "link"
            source.symlink_to(path)
            (tmp_path / "folder").symlink_to(tmp_path)
            spellings.insert(0, lambda: "folder/s.zarr")
        elif through == "url":
            pytest.importorskip("fsspec")
            source = f"file://{path.as_posix()}"
        else:
            spellings += [
                lambda: StorePath(LocalStore(tmp_path), "s.zarr"),
                lambda: tmp_path,
            ]
        monkeypatch.chdir(tmp_path)
        for spelling in spellings:
            self._open_own(tmp_path)
            td = TensorDict.from_zarr(source)
            expected = td.to_tensordict()
            self._check_saved(spelling(), td.to_zarr(spelling()), expected)

    @pytest.mark.parametrize("mode", ["r", "r+"])
    def test_save_over_shared_memory_store(self, mode):
        # #4446
        from zarr.storage import MemoryStore, StorePath

        expected = TensorDict(a=torch.ones(3), n={"b": torch.ones(3)})
        for target in (
            lambda store: store,
            lambda store: store._store_dict,
            lambda store: MemoryStore(store._store_dict),
            lambda store: StorePath(store, "n"),
        ):
            store = MemoryStore()
            expected.to_zarr(store)
            td = TensorDict.from_zarr(store, mode=mode)
            self._check_saved(target(store), td.to_zarr(target(store)), expected)

    def test_save_over_source_zeros_and_empty(self, tmp_path):
        # #4446: with mode="r", these saves were right before
        path = tmp_path / "s.zarr"
        ones = torch.ones(4)
        for mode in ("r", "r+"):
            for data in (
                TensorDict(batch_size=[3]),
                TensorDict(n=TensorDict(batch_size=[3]), batch_size=[3]),
                TensorDict(a=torch.ones(0, 2), batch_size=[0]),
                TensorDict(a=torch.zeros(3, 2), batch_size=[3]),
            ):
                data.to_zarr(path)
                TensorDict.from_zarr(path, mode=mode).to_zarr(path)
                left = TensorDict.from_zarr(path)
                assert left.batch_size == data.batch_size
                assert set(left.keys()) == set(data.keys())
                assert (left == data).all()
            # only the first row has the entry of the store: no row keeps it
            _, td = self._open_own(tmp_path, mode)
            first = TensorDict(k=ones, n=td["n"], batch_size=[4])
            stack = lazy_stack([first, TensorDict(k=ones, batch_size=[4])])
            assert set(stack.to_zarr(path).keys()) == {"k"}

    def test_save_over_source_read_fails(self, tmp_path):
        # #4446: the error comes out before the store is emptied
        path, td = self._open_own(tmp_path)
        chunk = path / "n" / "b" / "c" / "0" / "0"
        chunk.write_bytes(b"damaged")
        for save in (td.to_zarr, lambda path: td.clone(newfile=path)):
            with pytest.raises(ValueError):
                save(path)
            assert chunk.read_bytes() == b"damaged"
            assert TensorDict.from_zarr(path)["a"].tolist() == [1, 2, 3, 4]

    def test_save_near_source_reads_no_copy(self, tmp_path, monkeypatch):
        # #4446: only a save that deletes what it reads needs the memory for it
        path, td = self._open_own(tmp_path)
        expected = td.to_tensordict()
        copies = []
        to_tensordict = PersistentTensorDict.to_tensordict

        def counted(self, **kwargs):
            copies.append(self)
            return to_tensordict(self, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(PersistentTensorDict, "to_tensordict", counted)
            for target in (path / "new", path / "new", tmp_path / "s.zarr2"):
                td.to_zarr(target)
            assert not copies
            td.to_zarr(path)
            assert copies
        self._check_saved(path, td, expected)

    @pytest.mark.parametrize("group, mode", [("", "r+"), ("n", "r")])
    @pytest.mark.parametrize("save", ["to_zarr", "clone", "StorePath"])
    def test_save_below_source_ends(self, tmp_path, monkeypatch, group, mode, save):
        # #4446: if td lists its entries from the store, it also lists the new
        # group, which was copied into itself again and again
        from zarr.storage import LocalStore, StorePath

        path, _ = self._open_own(tmp_path)
        td = TensorDict.from_zarr(path / group, mode=mode)
        expected = td.to_tensordict()
        target = path / group / "new"
        writes = []
        write = LocalStore.set

        def limited(self, *args, **kwargs):
            writes.append(args)
            assert len(writes) < 100, "the save does not end"
            return write(self, *args, **kwargs)

        monkeypatch.setattr(LocalStore, "set", limited)
        if save == "to_zarr":
            out = td.to_zarr(target)
        elif save == "clone":
            out = td.clone(newfile=target)
        else:  # zarr makes the group "q" too
            target = path / group / "q" / "new"
            out = td.to_zarr(StorePath(LocalStore(path), f"{group}/q/new"))
        self._check_saved(target, out, expected)

    def test_save_over_fsmap_source(self):
        # follow-up of #4446: a save over the FSMap of a remote store
        fsspec = pytest.importorskip("fsspec")
        # the memory file system is shared by all threads
        bucket = f"bucket-{uuid.uuid4().hex}"
        url = f"memory://{bucket}/s.zarr"
        try:
            TensorDict(a=torch.arange(1, 5), batch_size=[4]).to_zarr(url)
            td = TensorDict.from_zarr(fsspec.get_mapper(url))
            expected = td.to_tensordict()
            for target in (fsspec.get_mapper(url), url):
                self._check_saved(target, td.to_zarr(target), expected)
        finally:
            fsspec.filesystem("memory").rm(bucket, recursive=True)

    def test_save_over_remote_source(self, tmp_path, monkeypatch):
        # #4446: a local folder with the name of the remote one is another store
        fsspec = pytest.importorskip("fsspec")
        monkeypatch.chdir(tmp_path)
        url = "memory://bucket-4446/s.zarr"
        try:
            TensorDict(a=torch.arange(1, 5), batch_size=[4]).to_zarr(url)
            td = TensorDict.from_zarr(url)
            expected = td.to_tensordict()
            with monkeypatch.context() as patch:
                patch.setattr(PersistentTensorDict, "to_tensordict", None)
                td.to_zarr("bucket-4446/s.zarr")
            # the root of a remote file system does not hold the local folder
            local = TensorDict.from_zarr("bucket-4446/s.zarr")
            assert not tensordict_persistent._changes_source(local, "memory://")
            for target in ("bucket-4446/s.zarr", url):
                self._check_saved(target, td.to_zarr(target), expected)
        finally:
            fsspec.filesystem("memory").rm("bucket-4446", recursive=True)

    def test_sources_of_cycle(self, tmp_path):
        # follow-up of #4446: a tensordict that holds itself. The search for the
        # stores that it reads, and so to_zarr(), did not end
        store = TensorDict(a=torch.ones(3)).to_zarr(tmp_path / "s.zarr")
        td = TensorDict(store=store)
        td["n"] = TensorDict(td=td, again=store)
        assert td["n", "td"] is td
        (found,) = tensordict_persistent._zarr_files_in(td)
        assert found is store

    @pytest.mark.parametrize("nested", [False, True])
    def test_clone_without_newfile(self, tmp_path, nested):
        # #3933: clone() with no destination copies to a temporary store
        td = TensorDict(
            {"a": torch.randn(3), "nested": {"b": torch.ones(3)}}, batch_size=[3]
        )
        ztd = td.to_zarr(tmp_path / "s.zarr")
        src = ztd["nested"] if nested else ztd
        with pytest.warns(UserWarning, match="A destination should be provided"):
            clone = src.clone()
        assert isinstance(clone, PersistentTensorDict)
        assert clone.filename != src.filename
        assert (clone == src.to_tensordict()).all()
        # the copy is independent of the source
        clone.set_("a" if not nested else "b", torch.full((3,), 7.0))
        assert not (src["a" if not nested else "b"] == 7).any()

    @pytest.mark.parametrize("read_nested_key", [False, True])
    def test_clone_keeps_nested_batch_sizes(self, tmp_path, read_nested_key):
        # #3263: clone(newfile=) of a store opened with from_zarr stores the
        # batch size of every nested group
        td = TensorDict(
            n=TensorDict(
                m=TensorDict(
                    k=TensorDict(x=torch.zeros(3, 2, 4, 5), batch_size=[3, 2, 4]),
                    batch_size=[3, 2],
                ),
                batch_size=[3],
            ),
            batch_size=[3],
            names=["t"],
        )
        td.to_zarr(tmp_path / "s.zarr")
        ztd = TensorDict.from_zarr(tmp_path / "s.zarr")
        if read_nested_key:
            ztd.get(("n", "m", "k"))
        ztd.clone(newfile=tmp_path / "clone.zarr")
        reload = TensorDict.from_zarr(tmp_path / "clone.zarr")
        assert reload.names == ["t"]
        assert reload["n"].batch_size == torch.Size([3])
        assert reload["n", "m"].batch_size == torch.Size([3, 2])
        assert reload["n", "m", "k"].batch_size == torch.Size([3, 2, 4])

    @pytest.mark.parametrize("writer", ["from_dict", "to_zarr", "from_zarr"])
    @pytest.mark.parametrize("read", [None, ("n", "m"), ("n", "m", "k")])
    def test_clone_stores_source_batch_sizes(self, tmp_path, writer, read):
        # #3409: the clone stores the batch size of each group of the source,
        # whichever entries were read before, however the source was written
        td = TensorDict(
            n=TensorDict(
                m=TensorDict(
                    k=TensorDict(x=torch.zeros(3, 2, 4, 5), batch_size=[3, 2, 4]),
                    batch_size=[3, 2],
                ),
                batch_size=[3],
            ),
            batch_size=[3],
        )
        path = tmp_path / "s.zarr"
        if writer == "from_dict":
            ztd = PersistentTensorDict.from_dict(td, path, backend="zarr")
        else:
            ztd = td.to_zarr(path)
            if writer == "from_zarr":
                ztd = TensorDict.from_zarr(path)
        if read is not None:
            ztd.get(read)
        ztd.clone(newfile=tmp_path / "clone.zarr")
        reload = TensorDict.from_zarr(tmp_path / "clone.zarr")
        assert reload.batch_size == torch.Size([3])
        assert reload["n"].batch_size == torch.Size([3])
        assert reload["n", "m"].batch_size == torch.Size([3, 2])
        assert reload["n", "m", "k"].batch_size == torch.Size([3, 2, 4])

    def test_clone_of_read_only_source_keeps_batch_sizes(self, tmp_path):
        # #3409: the clone of a source with nothing cached returned the root's
        # batch size for the nested groups, which the clone did not store
        td = TensorDict(
            n=TensorDict(
                m=TensorDict(
                    k=TensorDict(x=torch.zeros(3, 2, 4, 5), batch_size=[3, 2, 4]),
                    batch_size=[3, 2],
                ),
                batch_size=[3],
            ),
            batch_size=[3],
        )
        td.to_zarr(tmp_path / "s.zarr")
        ztd = PersistentTensorDict(
            filename=tmp_path / "s.zarr", mode="r", backend="zarr", batch_size=[3]
        )
        clone = ztd.clone(newfile=tmp_path / "clone.zarr")
        assert clone["n"].batch_size == torch.Size([3])
        assert clone["n"]["m"].batch_size == torch.Size([3, 2])
        assert clone["n"]["m"]["k"].batch_size == torch.Size([3, 2, 4])

    @pytest.mark.parametrize("reopen", [False, True])
    def test_clone_empty_nested(self, tmp_path, reopen):
        # #3412: clone(newfile=) raised a KeyError on an empty nested
        # tensordict, which has no leaf to copy
        td = TensorDict(
            a=torch.zeros(3),
            e=TensorDict(batch_size=[3]),
            f=TensorDict(g=TensorDict(batch_size=[3, 2]), batch_size=[3, 2]),
            batch_size=[3],
        )
        ztd = PersistentTensorDict.from_dict(td, tmp_path / "s.zarr", backend="zarr")
        if reopen:
            ztd = TensorDict.from_zarr(tmp_path / "s.zarr")
        clone = ztd.clone(newfile=tmp_path / "clone.zarr")
        for out in (clone, TensorDict.from_zarr(tmp_path / "clone.zarr")):
            assert set(out.keys(include_nested=True)) == {
                "a",
                "e",
                "f",
                ("f", "g"),
            }
            assert out["e"].batch_size == torch.Size([3])
            assert out["f"].batch_size == torch.Size([3, 2])
            assert out["f", "g"].batch_size == torch.Size([3, 2])

    def test_device_kwarg(self, tmp_path):
        td = TensorDict({"a": torch.randn(3)}, batch_size=[3])
        td.to_zarr(tmp_path / "s.zarr")
        ztd = PersistentTensorDict(
            filename=str(tmp_path / "s.zarr"),
            backend="zarr",
            batch_size=[3],
            device="cpu",
        )
        assert ztd.device == torch.device("cpu")
        assert ztd["a"].device == torch.device("cpu")

    def test_tensorclass(self, tmp_path):
        from tensordict import tensorclass

        @tensorclass
        class MyData:
            a: torch.Tensor

        data = MyData(a=torch.randn(3), batch_size=[3])
        out = data.to_zarr(tmp_path / "s.zarr")
        assert type(out) is MyData
        assert (out.a == data.a).all()


@pytest.mark.skipif(not _has_zarr, reason="zarr>=3.0 not found.")
def test_nontensor_from_tensordict_keeps_entry_on_disk(tmp_path):
    # #4192: NonTensorData.from_tensordict(file) deleted the entry from the file
    td = TensorDict(data=torch.arange(2.0), batch_size=[2])
    file = td.to_zarr(tmp_path / "file.zarr")
    result = NonTensorData.from_tensordict(file)
    assert (result.data == td["data"]).all()
    assert result.batch_size == td.batch_size
    assert (file["data"] == td["data"]).all()


@pytest.mark.skipif(not _has_zarr, reason="zarr>=3.0 not found.")
@pytest.mark.parametrize("inplace", [False, "empty"])
def test_sequence_copy_does_not_write_into_file(tmp_path, inplace):
    # #4244: the sequence ran its modules on a copy of the file, which
    # wrote their outputs into the file
    td = TensorDict(x=torch.arange(2.0), batch_size=[2])
    file = td.to_zarr(tmp_path / "file.zarr")
    seq = TensorDictSequential(
        TensorDictModule(lambda x: x + 1, ["x"], ["y"]), inplace=inplace
    )
    out = seq(file)
    assert (out["y"] == td["x"] + 1).all()
    assert set(file.keys()) == {"x"}


@pytest.mark.skipif(not _has_zarr, reason="zarr>=3.0 not found.")
@pytest.mark.parametrize("nested", [False, True])
def test_sequence_selected_out_keys_does_not_write_into_file(tmp_path, nested):
    # #4244: with selected_out_keys, the outputs that were not selected went
    # into the file
    td = TensorDict(x=torch.arange(2.0), n=TensorDict(z=torch.ones(2)), batch_size=[2])
    seq = TensorDictSequential(
        TensorDictModule(lambda x: x + 1, ["x"], [("n", "y")]),
        TensorDictModule(lambda y: y * 2, [("n", "y")], ["w"]),
        selected_out_keys=["w"],
    )
    if nested:
        file = td["n"].to_zarr(tmp_path / "file.zarr")
        data = TensorDict(x=td["x"], n=file, batch_size=[2])
    else:
        file = data = td.to_zarr(tmp_path / "file.zarr")
    out = seq(data)
    assert out is data
    assert (out["w"] == (td["x"] + 1) * 2).all()
    assert set(out.keys(True, True)) == {"x", ("n", "z"), "w"}
    reopened = PersistentTensorDict(
        filename=tmp_path / "file.zarr", batch_size=[2], backend="zarr"
    )
    assert set(reopened.keys(True, True)) == set(file.keys(True, True))
    assert set(file.keys(True, True)) == ({"z"} if nested else {"x", ("n", "z"), "w"})


@pytest.mark.skipif(not _has_zarr, reason="zarr>=3.0 not found.")
def test_update_select_missing_parent_zarr_source(tmp_path):
    # #3360: update() from a zarr store into an entry that the destination lacks
    # writes only the listed keys, as from the same data in memory. The
    # written entry is a TensorDict with only those keys.
    data = TensorDict(
        nested={"b": torch.ones(2, 3), "c": torch.ones(2), "s": {"t": torch.ones(2)}},
        batch_size=[2],
    )
    file = data.to_zarr(tmp_path / "file.zarr")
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


@pytest.mark.skipif(not _has_zarr, reason="zarr>=3.0 not found.")
def test_update_select_group_and_key_under_it_zarr_source(tmp_path):
    # #3360: a sub-group listed with a key under it gives only that key, as select
    data = TensorDict(
        a=torch.ones(2),
        n={"x": torch.ones(2), "g": {"z": torch.ones(2), "w": torch.ones(2)}},
        batch_size=[2],
    )
    file = data.to_zarr(tmp_path / "file.zarr")
    for keys_to_update in (
        [("n", "g"), ("n", "g", "w")],
        [("n", "g"), ("n", "g", "zz")],
        [("n", "x"), ("n", "g"), ("n", "g", "z")],
    ):
        _update_from_file_as_select(file, data, keys_to_update)


@pytest.mark.skipif(not _has_zarr, reason="zarr>=3.0 not found.")
def test_update_select_group_batch_size_zarr_source(tmp_path):
    # #3360: the narrowed entries keep the batch size of their group
    g = TensorDict(z=torch.ones(2, 3, 4), w=torch.ones(2, 3, 4), batch_size=[2, 3, 4])
    data = TensorDict(
        n=TensorDict(x=torch.ones(2, 3), g=g, batch_size=[2, 3]), batch_size=[2]
    )
    file = data.to_zarr(tmp_path / "file.zarr")
    for keys_to_update in ([("n", "g", "z")], [("n", "x"), ("n", "g", "w")]):
        _update_from_file_as_select(file, data, keys_to_update)


@pytest.mark.skipif(not _has_zarr, reason="zarr>=3.0 not found.")
def test_update_select_empty_group_zarr_source(tmp_path):
    # #3360: a group with none of the keys listed under it stays, empty, as select
    data = TensorDict(
        n={"x": torch.ones(2), "g": {"z": torch.ones(2)}, "e": {}}, batch_size=[2]
    )
    file = data.to_zarr(tmp_path / "file.zarr")
    for keys_to_update in (
        [("n", "x"), ("n", "g", "zz")],
        [("n", "g", "zz")],
        [("n", "x"), ("n", "e")],
        [("n", "e", "zz")],
    ):
        _update_from_file_as_select(file, data, keys_to_update)


@pytest.mark.skipif(not _has_zarr, reason="zarr>=3.0 not found.")
@pytest.mark.parametrize("batch_size", [[4], [3, 5]])
def test_update_batch_size_zarr_unchanged(tmp_path, batch_size):
    # #4236: a new batch size raises before the file changes, which kept
    # batch size [] after the error
    file = TensorDict(
        a=torch.zeros(3, 2),
        n=TensorDict(b=torch.zeros(3), batch_size=[3]),
        batch_size=[3],
        names=["t"],
    ).to_zarr(tmp_path / "file.zarr")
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


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
