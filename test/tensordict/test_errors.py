# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import argparse
import gc
import os
import re
import sys
import threading
import warnings

import pytest
import torch
from tensordict import (
    is_tensorclass,
    lazy_stack,
    LazyStackedTensorDict,
    NonTensorData,
    NonTensorStack,
    Packed,
    pad_sequence,
    TensorClass,
    tensorclass,
    TensorDict,
    TensorDictBase,
    TypedTensorDict,
    UnbatchedTensor,
)
from tensordict.base import (
    _is_tensor_collection,
)
from tensordict.nn import TensorDictParams
from tensordict.utils import _GENERIC_NESTED_ERR, _LOCK_ERROR
from torch import nn

if os.getenv("PYTORCH_TEST_FBCODE"):
    from pytorch.tensordict.test._utils_internal import is_npu_available
else:
    from _utils_internal import is_npu_available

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


class TestErrorMessage:
    @staticmethod
    def test_err_msg_missing_nested():
        td = TensorDict({"a": torch.zeros(())}, [])
        with pytest.raises(
            ValueError,
            match="'a' is a Tensor, not a tensordict, so it has no entry 'b'",
        ):
            td["a", "b"]

    @staticmethod
    def test_inplace_error():
        td = TensorDict({"a": torch.rand(())}, [])
        with pytest.raises(ValueError, match="Failed to update 'a'"):
            td.set_("a", torch.randn(2))

    @staticmethod
    def test_inplace_error_is_runtime_error():
        # update_ and copy_ raise torch's RuntimeError for the same mismatch:
        # the error of set_ is caught by except ValueError and except RuntimeError
        td = TensorDict(a=torch.zeros(3, 4), nested=TensorDict(b=torch.zeros(3)))
        for write in (
            lambda: td.set_("a", torch.zeros(3, 5)),
            lambda: td.set("a", torch.zeros(3, 5), inplace=True),
            lambda: td.update({"a": torch.zeros(3, 5)}, inplace=True),
            lambda: td.set_(("nested", "b"), torch.zeros(4)),
            lambda: LazyStackedTensorDict.lazy_stack([td, td]).set_(
                "a", torch.zeros(2, 3, 5)
            ),
        ):
            with pytest.raises(RuntimeError, match="Failed to update") as err:
                write()
            assert isinstance(err.value, ValueError)
        with pytest.raises(RuntimeError, match="must match"):
            td.update_({"a": torch.zeros(3, 5)})

    @staticmethod
    def test_binary_op_names_missing_keys():
        # #3079: the error lists the keys missing on each side, not only one
        td0 = TensorDict(a=torch.zeros(1), c=torch.zeros(1))
        td1 = TensorDict(b=torch.zeros(1), c=torch.zeros(1))
        match = re.escape(
            "keys in tensordicts mismatch. The first TD has keys {'a'} that the "
            "second does not have. The second TD has keys {'b'} that the first "
            "does not have."
        )
        for op in (
            lambda: td0 + td1,
            lambda: td0 * td1,
            lambda: td0 & td1,
            lambda: td0.clone().add_(td1),
        ):
            with pytest.raises(KeyError, match=match):
                op()

    @staticmethod
    def test_update_shape_error_names_key():
        # #3079: torch's error names "tensor a" and "tensor b", not the key
        td = TensorDict(a=torch.zeros(3), nested=TensorDict(b=torch.zeros(3)))
        for source, key in (
            ({"a": torch.zeros(4)}, "'a'"),
            (TensorDict(a=torch.zeros(4), nested={"b": torch.zeros(3)}), "'a'"),
            ({"nested": {"b": torch.zeros(4)}}, "('nested', 'b')"),
        ):
            with pytest.raises(
                RuntimeError,
                match=re.escape(
                    "update_() cannot copy the value of shape torch.Size([4]) "
                    f"under the key {key} into the entry of shape "
                    "torch.Size([3]): The size of tensor a (3) must match"
                ),
            ):
                td.update_(source)
        # only the entries that keys_to_update selects are named
        source = {"a": torch.zeros(4), "nested": {"b": torch.zeros(5)}}
        for keys_to_update in ([("nested", "b")], ["nested"]):
            with pytest.raises(
                RuntimeError,
                match=re.escape(
                    "update_() cannot copy the value of shape torch.Size([5]) "
                    "under the key ('nested', 'b') into the entry of shape "
                    "torch.Size([3]): The size of tensor a (3) must match"
                ),
            ):
                td.update_(source, keys_to_update=keys_to_update)
        # an error that is not about shapes is raised as it is
        td = TensorDict(a=torch.zeros(3), b=torch.zeros(3, requires_grad=True))
        with pytest.raises(RuntimeError, match="^a leaf Variable that requires grad"):
            td.update_({"a": torch.zeros(4), "b": torch.zeros(3)}, keys_to_update=["b"])
        with pytest.raises(RuntimeError, match="must match the size of tensor"):
            td.copy_(TensorDict(a=torch.zeros(4), nested={"b": torch.zeros(3)}))

    @staticmethod
    def test_set_shape_error_names_shapes():
        td = TensorDict(a=torch.zeros(3))
        with pytest.raises(
            ValueError,
            match=r"Failed to update 'a' in tensordict (.|\n)*: the value of "
            + re.escape("shape torch.Size([4]) does not fit the entry of shape")
            + re.escape(" torch.Size([3])"),
        ):
            td.set_("a", torch.zeros(4))
        # a value that broadcasts to the entry gives no shapes
        td = TensorDict(a=torch.zeros(3, requires_grad=True))
        with pytest.raises(ValueError, match=r"Failed to update 'a'") as err:
            td.set_("a", torch.zeros(1))
        assert "does not fit" not in str(err.value)

    @staticmethod
    def test_lazy_stack_error_names_key():
        td = LazyStackedTensorDict.lazy_stack(
            [TensorDict(x=torch.zeros(2)), TensorDict(x=torch.zeros(3))]
        )
        # TorchRL matches the start of the message with re.match
        with pytest.raises(
            RuntimeError,
            match="^"
            + re.escape(
                "Failed to stack tensors within a tensordict under the key 'x': "
                "their shapes are [torch.Size([2]), torch.Size([3])]. To read them, "
                "pass as_padded_tensor=True, as_nested_tensor=True or as_list=True "
                "to get()."
            ),
        ):
            td["x"]
        with pytest.raises(
            RuntimeError,
            match="^"
            + re.escape(
                "Failed to stack tensors within a tensordict. To stack tensors of "
                "different shapes, pass as_padded_tensor=True, "
                "as_nested_tensor=True or as_list=True."
            ),
        ):
            LazyStackedTensorDict.lazy_stack([torch.zeros(2), torch.zeros(3)])
        assert td.get_item_shape("x") == torch.Size([2, -1])

    @staticmethod
    @pytest.mark.parametrize("key", [1, None, (1, "a")])
    def test_non_str_key(key):
        err = re.escape(_GENERIC_NESTED_ERR.format(key))
        value = torch.zeros(2)
        td = TensorDict({"a": value}, [2])
        with pytest.raises(KeyError, match=err):
            TensorDict({key: value}, [2])
        with pytest.raises(KeyError, match=err):
            TensorDict.from_dict({key: value})
        with pytest.raises(KeyError, match=err):
            td.set(key, value)
        with pytest.raises(KeyError, match=err):
            td.set_(key, value)
        with pytest.raises(KeyError, match=err):
            td.update({key: value})
        with pytest.raises(KeyError, match=err):
            td.get(key)
        with pytest.raises(KeyError, match=err):
            td.get_at(key, 0)
        with pytest.raises(KeyError, match=err):
            td.pop(key)
        assert list(td.keys()) == ["a"]

    @staticmethod
    @pytest.mark.parametrize("td_type", ["td", "lazy_stack", "sub_td"])
    def test_set_self_error(td_type):
        td = TensorDict({"a": torch.zeros(3, 2)}, [3, 2])
        if td_type == "lazy_stack":
            td = LazyStackedTensorDict(*td.unbind(0), stack_dim=0)
        elif td_type == "sub_td":
            td = td._get_sub_tensordict(0)
        with pytest.raises(ValueError, match="Cannot set a tensordict inside itself"):
            td["self"] = td
        with pytest.raises(ValueError, match="Cannot set a tensordict inside itself"):
            td.set(("nested", "self"), td)
        assert set(td.keys()) == {"a"}

    @staticmethod
    def test_batch_mismatch_names_key():
        with pytest.raises(
            RuntimeError,
            match=re.escape(
                "batch dimension mismatch, got self.batch_size=torch.Size([3]) and "
                "value.shape=torch.Size([2]) for key 'b'."
            ),
        ):
            TensorDict(a=torch.zeros(3), b=torch.zeros(2), batch_size=[3])
        td = TensorDict(a=torch.zeros(3), batch_size=[3])
        with pytest.raises(RuntimeError, match="for key 'c'"):
            td["c"] = torch.zeros(4)
        with pytest.raises(RuntimeError, match="for key 'n'.*NonTensorData"):
            td["n"] = 1
        td["x"] = TensorDict(a=torch.zeros(3), batch_size=[3])
        with pytest.raises(RuntimeError, match="for key 'b'"):
            td["x", "b"] = torch.zeros(2)
        sub = TensorDict(a=torch.zeros(2, 3), batch_size=[2, 3])._get_sub_tensordict(0)
        with pytest.raises(RuntimeError, match="for key 'c'"):
            sub["c"] = torch.zeros(4)
        lazy = LazyStackedTensorDict(td, td.clone())
        with pytest.raises(RuntimeError, match="for key 'c'"):
            lazy["c"] = torch.zeros(4)
        with pytest.raises(RuntimeError, match=re.escape("for key ('x', 'b')")):
            lazy["x", "b"] = torch.zeros(4)

    @staticmethod
    def test_batch_mismatch_names_containers_for_shared_values():
        # What the error suggests works
        box, tags = torch.eye(3), ["a", "b"]
        td = TensorDict(pos=torch.zeros(2, 4, 3), batch_size=[2, 4])
        with pytest.raises(RuntimeError, match="wrap a tensor in UnbatchedTensor"):
            td["box"] = box
        td["box"] = UnbatchedTensor(box)
        assert (td[0]["box"] == box).all()

        class Sample(TensorClass):
            pos: torch.Tensor
            tags: list

        with pytest.raises(RuntimeError, match="a list .* in NonTensorData"):
            Sample(pos=torch.zeros(3), tags=tags, batch_size=[3])
        sample = Sample(pos=torch.zeros(3), tags=NonTensorData(tags), batch_size=[3])
        assert sample[0].tags == tags

    @staticmethod
    @pytest.mark.parametrize("batched", [False, True])
    def test_stack_of_different_sizes_names_lazy_stack(batched):
        samples = [
            TensorDict(x=torch.zeros(n), batch_size=[n] if batched else [])
            for n in (2, 3)
        ]
        with pytest.raises(RuntimeError, match="use lazy_stack, or pad them"):
            torch.stack(samples)
        assert lazy_stack(samples)[1]["x"].shape == (3,)
        assert pad_sequence(samples)["x"].shape == (2, 3)

    @staticmethod
    def test_dim_errors_name_the_dim_that_was_passed():
        td = TensorDict(x=torch.zeros(3, 4), batch_size=[3])
        with pytest.raises(ValueError, match=r"end_dim -2 .* batch_size torch.Size"):
            td.flatten(0, -2)
        with pytest.raises(IndexError, match="Incompatible dim -2 "):
            lazy_stack(list(td.unbind(0))).flatten(0, -2)

    @staticmethod
    def test_tensorclass_base_used_as_decorator():
        with pytest.raises(NotImplementedError, match=r"class Data\(TensorClass\)"):

            @TensorClass
            class Data:
                x: torch.Tensor

        for args in ((), (3,)):
            with pytest.raises(NotImplementedError, match="abstract base class"):
                TensorClass(*args)

    @staticmethod
    def test_cat_keys_mismatch():
        td0 = TensorDict(a=torch.zeros(2), batch_size=[2])
        td1 = TensorDict(a=torch.zeros(2), b=torch.zeros(2), batch_size=[2])
        with pytest.raises(
            KeyError,
            match=re.escape(
                "tensordict 2 has keys ['a', 'b'] but tensordict 0 has keys ['a']"
            ),
        ):
            torch.cat([td0, td0, td1])

    @staticmethod
    @pytest.mark.parametrize("lazy", [False, True])
    def test_pop_missing_key(lazy):
        td = TensorDict(a=torch.zeros(2), batch_size=[2])
        if lazy:
            td = LazyStackedTensorDict(td, td.clone())
        with pytest.raises(
            KeyError, match=f'key "zz" not found in {type(td).__name__} with keys'
        ):
            td.pop("zz")

    @staticmethod
    @pytest.mark.parametrize("lazy", [False, True])
    def test_pop_invalid_key(lazy):
        td = TensorDict(a=torch.zeros(2), batch_size=[2])
        if lazy:
            td = LazyStackedTensorDict(td, td.clone())
        with pytest.raises(KeyError, match=re.escape(_GENERIC_NESTED_ERR.format(()))):
            td.pop(())
        # with a default, a key that runs through a leaf is missing (#2678)
        assert td.pop(("a", "b"), None) is None
        assert td.get(("a", "b"), None) is None
        # without one, get, pop and indexing name the leaf
        for read in (lambda: td.pop(("a", "b")), lambda: td.get(("a", "b"))):
            with pytest.raises(ValueError, match="'a' is a Tensor, not a tensordict"):
                read()
        assert list(td.keys()) == ["a"]

    @staticmethod
    @pytest.mark.parametrize(
        "shape,match",
        [
            ((4, -1), "invalid shape [4, -1] for a batch of 6 elements"),
            ((-1, -1), "only one dimension can be inferred"),
            ((-2, 3), "invalid shape dimensions in [-2, 3]"),
        ],
        ids=["indivisible", "two_minus_one", "minus_two"],
    )
    @pytest.mark.parametrize("method", ["view", "reshape"])
    @pytest.mark.parametrize("lazy", [False, True])
    def test_view_invalid_shape(shape, match, method, lazy):
        # A tensor raises RuntimeError for these shapes too
        td = TensorDict(a=torch.zeros(6), batch_size=[6])
        if lazy:
            td = LazyStackedTensorDict(*td.unbind(0))
        with pytest.raises(RuntimeError, match=re.escape(match)):
            getattr(td, method)(*shape)

    @staticmethod
    @pytest.mark.parametrize("shape", [(5,), (2, 7)])
    @pytest.mark.parametrize(
        "td_type,method",
        [
            ("empty", "view"),
            ("empty", "reshape"),
            ("non_tensor", "view"),
            ("non_tensor", "reshape"),
            ("lazy", "reshape"),
            ("tensor", "view"),
            ("tensor", "reshape"),
        ],
    )
    def test_view_wrong_element_count(shape, td_type, method):
        # Without tensor leaves, nothing used to check the element count
        if td_type == "empty":
            td = TensorDict(batch_size=[4, 3])
        elif td_type == "non_tensor":
            td = TensorDict(s=NonTensorData("x", batch_size=[4, 3]), batch_size=[4, 3])
        elif td_type == "lazy":
            td = LazyStackedTensorDict(*[TensorDict(batch_size=[3]) for _ in range(4)])
        else:
            td = TensorDict(a=torch.zeros(4, 3), batch_size=[4, 3])
        with pytest.raises(
            RuntimeError,
            match=re.escape(f"invalid shape {list(shape)} for a batch of 12 elements"),
        ):
            getattr(td, method)(*shape)

    @staticmethod
    @pytest.mark.parametrize("td_type", ["td", "sub_td", "params"])
    def test_iter_0d(td_type):
        td = TensorDict({"a": torch.zeros(2, 3)}, [2])
        if td_type == "sub_td":
            td = td._get_sub_tensordict(0)
        else:
            td = td[0]
            if td_type == "params":
                td = TensorDictParams(td)
        assert td.batch_dims == 0
        err = "iteration over a 0-d tensordict"
        # iter() raises at once, as it does for a 0-d tensor
        with pytest.raises(TypeError, match=err):
            iter(td)
        with pytest.raises(TypeError, match=err):
            list(td)


class TestErrors:
    def test_error_get(self):
        td = TensorDict({"a": 0, "b": {"c": 1}})

        assert td.get("c") is None
        assert td.get(("b", "d")) is None

    def test_getitem(self):
        td = TensorDict({"a": 0, "b": {"c": 1}})

        with pytest.raises(KeyError), warnings.catch_warnings():
            td["c"]
        with pytest.raises(KeyError), warnings.catch_warnings():
            td["b", "d"]

    def test_rename(self):
        td = TensorDict({"a": 0, "b": {"c": 1}})

        tdclone = td.clone()
        with pytest.raises(KeyError), warnings.catch_warnings():
            td.rename_key_("c", "d")
        assert (td == tdclone).all()
        with pytest.raises(KeyError), warnings.catch_warnings():
            td.rename_key_(("b", "d"), "c")
        assert (td == tdclone).all()

    def test_del(self):
        td = TensorDict({"a": 0, "b": {"c": 1}})

        tdclone = td.clone()
        with pytest.raises(KeyError), warnings.catch_warnings():
            td.del_("c")
        assert (td == tdclone).all()
        with pytest.raises(KeyError), warnings.catch_warnings():
            td.del_(("b", "d"))
        assert (td == tdclone).all()

    def test_select(self):
        td = TensorDict({"a": 0, "b": {"c": 1}})

        tdclone = td.clone()
        with pytest.raises(KeyError), warnings.catch_warnings():
            td.select("c")
        assert (td == tdclone).all()
        with pytest.raises(KeyError), warnings.catch_warnings():
            td.select(("b", "d"))
        assert (td == tdclone).all()

    def test_split_keys(self):
        td = TensorDict({"a": 0, "b": {"c": 1}})

        tdclone = td.clone()
        with pytest.raises(KeyError), warnings.catch_warnings():
            td.split_keys(["c"])
        assert (td == tdclone).all()
        with pytest.raises(KeyError), warnings.catch_warnings():
            td.split_keys([("b", "d")])
        assert (td == tdclone).all()


class TestLock:
    @staticmethod
    def check_weakref_count(weakref_list, expected):
        count = 0
        ids = set()
        for wr in weakref_list:
            td = wr()
            count += (td is not None) and (td.is_locked) and (id(td) not in ids)
            if td is not None:
                ids.add(id(td))
        assert count == expected, {id(ref()) for ref in weakref_list}

    @pytest.mark.skipif(
        not torch.cuda.is_available() and not is_npu_available(),
        # and not torch.backends.mps.is_available(),
        reason="a device is required.",
    )
    def test_cached_data_lock_device(self):
        if torch.cuda.is_available():
            device = torch.device("cuda:0")
        elif is_npu_available():
            device = torch.device("npu:0")
        else:
            device = torch.device("mps:0")
        td = TensorDictParams(
            TensorDict(a=nn.Parameter(torch.ones(1)), device="cpu"), no_convert=True
        )
        dataptr = td.data.data_ptr()
        assert (td.to(device).data.data_ptr() != dataptr).all()
        original_td = TensorDict(a=nn.Parameter(torch.ones(1)), device="cpu")
        td = TensorDictParams(original_td, no_convert=True)
        td.lock_()
        dataptr = td.data.data_ptr()
        tddevice = nn.ModuleList([td]).to(device)[0]
        assert td.device == device
        assert original_td.device == torch.device("cpu")
        assert (td.data.data_ptr() != dataptr).all()
        assert tddevice.device == device
        assert (tddevice.data.data_ptr() != dataptr).all()

    def test_lock_stack(self):
        td0 = TensorDict({("a", "b", "c", "d"): 1.0}, [])
        td1 = td0.clone()
        td = LazyStackedTensorDict.lazy_stack([td0, td1])
        td = td.lock_()
        a = td["a"]
        b = td["a", "b"]
        c = td["a", "b", "c"]
        a0 = td0["a"]
        b0 = td0["a", "b"]
        c0 = td0["a", "b", "c"]
        self.check_weakref_count(a._lock_parents_weakrefs, 3)  # td, td0, td1
        self.check_weakref_count(b._lock_parents_weakrefs, 5)  # td, td0, td1, a0, a1
        self.check_weakref_count(
            c._lock_parents_weakrefs, 7
        )  # td, td0, td1, a0, a1, b0, b1
        self.check_weakref_count(a0._lock_parents_weakrefs, 2)  # td, td0
        self.check_weakref_count(b0._lock_parents_weakrefs, 3)  # td, td0, a0
        self.check_weakref_count(c0._lock_parents_weakrefs, 4)  # td, td0, a0, b0
        td.unlock_()
        td.lock_()
        del td, td0, td1
        gc.collect()
        a.unlock_()
        a.lock_()
        self.check_weakref_count(a._lock_parents_weakrefs, 0)
        self.check_weakref_count(b._lock_parents_weakrefs, 3)  # a, a0, a1
        self.check_weakref_count(c._lock_parents_weakrefs, 5)  # a, a0, a1, b0, b1
        self.check_weakref_count(a0._lock_parents_weakrefs, 1)  # a
        self.check_weakref_count(b0._lock_parents_weakrefs, 2)  # a, a0
        self.check_weakref_count(c0._lock_parents_weakrefs, 3)  # a, a0, b0
        del a, a0
        gc.collect()
        b.unlock_()
        b.lock_()
        del b

    def test_lock_two_roots(self):
        td = TensorDict({("a", "b", "c", "d"): 1.0}, [])
        td = td.lock_()
        a = td["a"]
        b = td["a", "b"]
        c = td["a", "b", "c"]
        other_td = TensorDict({"a": a}, [])
        other_td.lock_()
        # we cannot unlock anything anymore
        with pytest.raises(
            RuntimeError,
            match="Cannot unlock a tensordict that is part of a locked graph.",
        ):
            other_td.unlock_()
        assert td._is_locked
        assert td.is_locked
        with pytest.raises(
            RuntimeError,
            match="Cannot unlock a tensordict that is part of a locked graph.",
        ):
            td.unlock_()
        # if we group them we can't unlock
        supertd = TensorDict({"td": td, "other": other_td}, [])
        supertd = supertd.lock_()
        supertd = supertd.unlock_()
        supertd = supertd.lock_()
        del supertd, other_td
        gc.collect()
        self.check_weakref_count(td._lock_parents_weakrefs, 0)
        # self.check_td_not_in_weakref_list(supertd, a._lock_parents_weakrefs)
        # self.check_td_not_in_weakref_list(other_td, a._lock_parents_weakrefs)
        self.check_weakref_count(a._lock_parents_weakrefs, 1)
        # self.check_td_not_in_weakref_list(supertd, b._lock_parents_weakrefs)
        # self.check_td_not_in_weakref_list(other_td, b._lock_parents_weakrefs)
        self.check_weakref_count(b._lock_parents_weakrefs, 2)
        self.check_weakref_count(c._lock_parents_weakrefs, 3)
        td.unlock_()

    @staticmethod
    def _lock_case(case):
        """A tree to lock, and the objects that must stay alive with it."""

        @tensorclass
        class TC:
            x: torch.Tensor

        class SubTD(TensorDict):
            pass

        def leaf(*shape):
            return torch.zeros(*shape, requires_grad=True)

        if case == "nested":
            return TensorDict(a=leaf(2), b={"c": leaf(2), "d": {"e": leaf(2)}}), []
        if case == "names":
            td = TensorDict(a=leaf(2, 3), b={"c": leaf(2, 3)}, batch_size=[2, 3])
            return td.refine_names("x", "y"), []
        if case == "non_tensor":
            return (
                TensorDict(
                    a=leaf(2),
                    s=NonTensorData("s", batch_size=[2]),
                    st=NonTensorStack("a", "b"),
                    sub={"z": NonTensorData(3)},
                    batch_size=[2],
                ),
                [],
            )
        if case == "lazy_child":
            stack = LazyStackedTensorDict(
                TensorDict(x=leaf(3), n={"m": leaf(3)}, batch_size=[3]),
                TensorDict(x=leaf(3), n={"m": leaf(3)}, batch_size=[3]),
            )
            return TensorDict(s=stack, y=leaf(2), batch_size=[2]), []
        if case == "lazy_root":
            return (
                LazyStackedTensorDict(
                    TensorDict(x=leaf(3), n={"m": leaf(3)}, batch_size=[3]),
                    TensorDict(x=leaf(3), n={"m": leaf(3)}, batch_size=[3]),
                ),
                [],
            )
        if case == "tensorclass":
            tc = TC(x=leaf(2, 3), batch_size=[2])
            return TensorDict(tc=tc, n={"a": leaf(2)}, batch_size=[2]), []
        if case == "params":
            # The first TensorDictParams adds itself to the parents of the
            # entries that follow it.
            return (
                TensorDict(
                    p1=TensorDictParams(TensorDict(w=leaf(2), n={"b": leaf(2)})),
                    mid={"x": leaf(2)},
                    p2=TensorDictParams(TensorDict(w=leaf(2))),
                ),
                [],
            )
        if case == "subclass_child":
            return TensorDict(a=leaf(2), s=SubTD(c=leaf(2), d={"e": leaf(2)})), []
        if case == "subclass_root":
            return SubTD(a=leaf(2), b={"c": leaf(2), "d": {"e": leaf(2)}}), []
        if case == "shared_child":
            child = TensorDict(z=leaf(2), n={"y": leaf(2)})
            return TensorDict(a=child, b=child, d={"c": child}), []
        if case == "two_roots":
            # The shared entries hold a lock parent before the root locks.
            child = TensorDict(z=leaf(2), n={"y": leaf(2)})
            other = TensorDict(c=child, d={"c": child}).lock_()
            return TensorDict(a=child, b={"c": child}), [other]
        raise NotImplementedError(case)

    @staticmethod
    def _lock_state(td):
        """The lock state of each tensor collection of a tree, by path."""
        nodes = {}

        def walk(node, path):
            if id(node) in nodes:
                return
            nodes[id(node)] = (path, node)
            if isinstance(node, LazyStackedTensorDict):
                children = enumerate(node.tensordicts)
            elif isinstance(node, TensorDictParams):
                children = [("<params>", node._param_td)]
            elif is_tensorclass(node):
                children = [("<td>", node._tensordict)]
            else:
                children = node._tensordict.items()
            for key, child in children:
                if _is_tensor_collection(type(child)):
                    walk(child, path + (str(key),))

        walk(td, ())
        state = []
        for path, node in nodes.values():
            node_dict = node.__dict__
            parents = node_dict.get("__lock_parents_weakrefs")
            if parents is not None:
                parents = [
                    "dead" if ref() is None else nodes.get(id(ref()), ("outside",))[0]
                    for ref in parents
                ]
            state.append(
                (
                    path,
                    type(node).__name__,
                    node_dict.get("_is_locked"),
                    node.is_locked,
                    parents,
                    node_dict.get("_locked_schema"),
                    sorted(set(node_dict) - {"_cache"}),
                )
            )
        return state

    @pytest.mark.parametrize(
        "case",
        [
            "nested",
            "names",
            "non_tensor",
            "lazy_child",
            "lazy_root",
            "tensorclass",
            "params",
            "subclass_child",
            "subclass_root",
            "shared_child",
            "two_roots",
        ],
    )
    def test_lock_state_matches_generic_path(self, case, monkeypatch):
        # TensorDict locks a tree of exact TensorDicts in one recursion. Lock,
        # unlock and .data must leave the state of the generic
        # TensorDictBase._propagate_lock, which locks node by node.
        def run():
            td, keep_alive = self._lock_case(case)
            states = [self._lock_state(td)]
            for step in ("lock_", "lock_", "data", "unlock_", "lock_", "data"):
                if step == "data":
                    data = td.data
                    states.append(self._lock_state(data))
                    states.append(
                        [
                            (
                                key,
                                type(value).__name__,
                                value.requires_grad,
                                value.data_ptr() == td.get(key).data_ptr(),
                            )
                            for key, value in data.items(True, True)
                            if isinstance(value, torch.Tensor)
                        ]
                    )
                    continue
                try:
                    getattr(td, step)()
                except RuntimeError as err:
                    states.append((step, str(err).split(".")[0]))
                states.append(self._lock_state(td))
            del keep_alive
            gc.collect()
            try:
                td.unlock_()
            except RuntimeError as err:
                states.append(("unlock_", str(err).split(".")[0]))
            states.append(self._lock_state(td))
            return states

        dense = run()
        monkeypatch.setattr(
            TensorDict, "_propagate_lock", TensorDictBase._propagate_lock
        )
        generic = run()
        assert dense == generic

    def test_nested_lock(self):
        td = TensorDict({("a", "b", "c", "d"): 1.0}, [])
        td = td.lock_()
        assert not td._lock_parents_weakrefs, id(td)
        a = td["a"]
        b = td["a", "b"]
        c = td["a", "b", "c"]
        self.check_weakref_count(a._lock_parents_weakrefs, 1)
        self.check_weakref_count(b._lock_parents_weakrefs, 2)
        self.check_weakref_count(c._lock_parents_weakrefs, 3)
        td = td.unlock_()
        self.check_weakref_count(a._lock_parents_weakrefs, 0)
        self.check_weakref_count(b._lock_parents_weakrefs, 0)
        self.check_weakref_count(c._lock_parents_weakrefs, 0)
        td = td.lock_()
        del td
        gc.collect()
        self.check_weakref_count(a._lock_parents_weakrefs, 0)
        self.check_weakref_count(b._lock_parents_weakrefs, 1)
        self.check_weakref_count(c._lock_parents_weakrefs, 2)
        a = a.lock_()
        del a
        gc.collect()
        self.check_weakref_count(b._lock_parents_weakrefs, 0)
        self.check_weakref_count(c._lock_parents_weakrefs, 1)
        b = b.lock_()
        del b
        gc.collect()
        self.check_weakref_count(c._lock_parents_weakrefs, 0)

    def test_nested_lock_erros(self):
        td = TensorDict({("a", "b", "c", "d"): 1.0}, [])
        td = td.lock_()
        a = td["a"]
        b = td["a", "b"]
        c = td["a", "b", "c"]
        # we cannot unlock a
        with pytest.raises(
            RuntimeError,
            match="Cannot unlock a tensordict that is part of a locked graph.",
        ):
            a.unlock_()
        with pytest.raises(
            RuntimeError,
            match="Cannot unlock a tensordict that is part of a locked graph.",
        ):
            b.unlock_()
        self.check_weakref_count(a._lock_parents_weakrefs, 1)
        self.check_weakref_count(b._lock_parents_weakrefs, 2)
        self.check_weakref_count(c._lock_parents_weakrefs, 3)
        del td
        gc.collect()
        a.unlock_()
        a.lock_()
        with pytest.raises(
            RuntimeError,
            match="Cannot unlock a tensordict that is part of a locked graph.",
        ):
            b.unlock_()

    def test_failed_unlock_keeps_storage_flags(self):
        # A locked parent blocks the nested unlock_. The shared flag must stay.
        parent = TensorDict({"child": TensorDict({"a": torch.zeros(3)}, [3])}, [3])
        parent.share_memory_()
        child = parent["child"]
        assert child["a"].is_shared()
        with pytest.raises(
            RuntimeError,
            match="Cannot unlock a tensordict that is part of a locked graph.",
        ):
            child.unlock_()
        assert child.is_locked
        assert child._is_shared
        assert child["a"].is_shared()
        assert parent._is_shared

        # memmap_() locks without recording parents. Locking a new parent does,
        # so the nested unlock_ fails and must keep _is_memmap.
        child = TensorDict({"a": torch.zeros(3)}, [3])
        child.memmap_()
        parent = TensorDict({"child": child}, [3])
        parent.lock_()
        with pytest.raises(
            RuntimeError,
            match="Cannot unlock a tensordict that is part of a locked graph.",
        ):
            child.unlock_()
        assert child.is_locked
        assert child._is_memmap

        # parent.memmap_() still records no lock parents, so the child unlock_
        # succeeds today. It must not start raising.
        parent = TensorDict({"child": TensorDict({"a": torch.zeros(3)}, [3])}, [3])
        parent.memmap_()
        child = parent["child"]
        assert child._is_memmap
        child.unlock_()
        assert not child.is_locked
        assert not child._is_memmap
        assert parent._is_memmap
        assert parent.is_locked

        child = TensorDict({"a": torch.zeros(3)}, [3]).consolidate()
        assert hasattr(child, "_consolidated")
        parent = TensorDict({"child": child}, [3])
        parent.lock_()
        with pytest.raises(
            RuntimeError,
            match="Cannot unlock a tensordict that is part of a locked graph.",
        ):
            child.unlock_()
        assert child.is_locked
        assert hasattr(child, "_consolidated")

        # A successful unlock_ still clears the flags, including nested ones.
        parent = TensorDict({"child": TensorDict({"a": torch.zeros(3)}, [3])}, [3])
        parent.share_memory_()
        assert parent["child"]._is_shared
        parent.unlock_()
        assert not parent._is_shared
        assert not parent["child"]._is_shared

        parent = TensorDict({"child": TensorDict({"a": torch.zeros(3)}, [3])}, [3])
        parent.memmap_()
        assert parent["child"]._is_memmap
        parent.unlock_()
        assert not parent._is_memmap
        assert not parent["child"]._is_memmap

        child = TensorDict(
            {"a": torch.zeros(3), "nested": TensorDict({"b": torch.ones(3)}, [3])},
            [3],
        ).consolidate()
        assert hasattr(child, "_consolidated")
        child.unlock_()
        assert not hasattr(child, "_consolidated")
        assert not child.is_locked
        assert not child["nested"].is_locked

    @pytest.mark.parametrize("key", ["b", ("n", "b"), ("m", "b")])
    @pytest.mark.parametrize(
        "make",
        [
            lambda td, key: td.make_memmap(key, shape=(3,), dtype=torch.float32),
            lambda td, key: td.make_memmap_from_tensor(key, torch.ones(3)),
        ],
        ids=["make_memmap", "from_tensor"],
    )
    def test_lock_cache_make_memmap(self, key, make, tmp_path):
        # #3589: make_memmap adds an entry to a memory-mapped tensordict, which
        # is locked. The leaf lists that update_ and td + 1 read, and the
        # cached detach() and flatten_keys(), must hold the new entry.
        td = TensorDict(
            a=torch.zeros(3),
            n=TensorDict(x=torch.zeros(3), batch_size=[3]),
            batch_size=[3],
        ).memmap_(tmp_path)
        td.update_(td.clone().apply(lambda x: x + 1))
        td + 1, td.detach(), td.flatten_keys(), td.sorted_keys, td.clone()
        make(td, key)
        flat_key = key if isinstance(key, str) else ".".join(key)
        assert key in td.clone().keys(True)
        assert key in (td + 1).keys(True)
        assert key in td.detach().keys(True)
        assert flat_key in td.flatten_keys().keys()
        assert key[0] in td.sorted_keys
        src = td.clone().apply(lambda x: torch.full_like(x, 2.0))
        td.update_(src)
        assert (td[key] == 2).all()
        assert (TensorDict.load_memmap(tmp_path)[key] == 2).all()
        td.copy_(src + 1)
        assert (TensorDict.load_memmap(tmp_path)[key] == 3).all()
        td.add_(src)
        assert (TensorDict.load_memmap(tmp_path)[key] == 5).all()

    def test_lock_cache_erased_after_memmap_inplace(self, tmp_path):
        # #3589: memmap_() on a locked tensordict replaces the leaves and keeps
        # the lock cache, so update_ writes the replaced leaves, and td[key]
        # and the file miss the write. make_memmap erases the cache: the
        # cached reads then return the leaves that td[key] and the file hold,
        # not the replaced ones, and a later update_ writes them.
        td = TensorDict(a=torch.zeros(3), batch_size=[3]).lock_()
        td + 0, td.clone(), td.flatten_keys(), td.detach()
        td.memmap_(tmp_path)
        td.update_(TensorDict(a=torch.full((3,), 5.0), batch_size=[3]))
        td.make_memmap("b", shape=(3,), dtype=torch.float32)
        for expected in (td["a"].clone(), torch.full((3,), 7.0)):
            assert (TensorDict.load_memmap(tmp_path)["a"] == expected).all()
            assert (td["a"] == expected).all()
            assert ((td + 0)["a"] == expected).all()
            assert (td.clone()["a"] == expected).all()
            assert (td.flatten_keys()["a"] == expected).all()
            assert (td.detach()["a"] == expected).all()
            td.update_(TensorDict(a=torch.full((3,), 7.0), batch_size=[3]))

    class _X4399(TypedTensorDict):
        x: torch.Tensor

    @staticmethod
    def _memmap_twice(kind, value):
        """A tensordict of ``kind`` filled with ``value``, and a function that gives the tensors of one."""
        x = TensorDict(x=torch.full((2, 3), float(value)), batch_size=[2])
        if kind == "nested":
            return TensorDict(n=TensorDict(n=x)), lambda td: td["n", "n", "x"]
        if kind == "lazy":
            return lazy_stack(list(x.unbind(0))), lambda td: td["x"]
        if kind == "nested_lazy":
            td = TensorDict(n=lazy_stack(list(x.unbind(0))))
            return td, lambda td: td["n", "x"]
        if kind == "tensorclass":
            td = TestLock._tensorclass()(x=x["x"], d=x, batch_size=[2])
            return td, lambda td: td.get(("d", "x"))
        if kind == "typed":
            return TestLock._X4399.from_tensordict(x), lambda td: td["x"]
        if kind == "typed_lazy":
            x = lazy_stack(list(x.unbind(0)))
            return TestLock._X4399.from_tensordict(x), lambda td: td["x"]
        if kind == "packed":
            td = TensorDict(p=Packed(x))
            return torch.stack([td, td.clone()]), lambda td: td.get("p").rows["x"]
        return x, lambda td: td["x"]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {"num_threads": 2},
            {"num_threads": 2, "return_early": True},
            {"atomic": True},
        ],
        ids=["", "threads", "return_early", "atomic"],
    )
    @pytest.mark.parametrize(
        "kind",
        [
            "dense",
            "nested",
            "lazy",
            "nested_lazy",
            "tensorclass",
            "typed",
            "typed_lazy",
            "packed",
        ],
    )
    def test_lock_cache_memmap_twice(self, kind, kwargs, tmp_path):
        # #4399: update_ after a second memmap_() wrote into the first folder:
        # the lock caches kept the tensors that the second save had replaced
        if kwargs.get("atomic") and sys.platform == "win32":
            pytest.skip("atomic=True is not supported on Windows")
        td, get = self._memmap_twice(kind, 0)
        td.memmap_(tmp_path / "a")
        td.update_(self._memmap_twice(kind, 1)[0])
        td + 1, td.clone(), td.detach()
        saved = td.memmap_(tmp_path / "b", copy_existing=True, **kwargs)
        if "return_early" in kwargs:
            td + 1, td.clone(), td.detach()
            assert saved.result() is td
        td.update_(self._memmap_twice(kind, 2)[0])
        load = type(td).load_memmap if kind == "tensorclass" else TensorDict.load_memmap
        assert (get(load(tmp_path / "a")) == 1).all()
        assert (get(load(tmp_path / "b")) == 2).all()
        for out in (td, td + 0, td.clone(), td.detach()):
            assert (get(out) == 2).all()

    @pytest.mark.parametrize("folder", [False, True])
    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("kind", ["nested", "nested_lazy"])
    def test_lock_cache_first_memmap_of_locked(self, kind, nested, folder, tmp_path):
        # #4399: also the first save of a tensordict that lock_() locked, and
        # the save of a nested one, whose lock parents cache its tensors
        td, get = self._memmap_twice(kind, 0)
        td.lock_()
        td.update_(self._memmap_twice(kind, 1)[0])
        td.detach()
        (td["n"] if nested else td).memmap_(tmp_path if folder else None)
        td.update_(self._memmap_twice(kind, 2)[0])
        if folder:
            loaded = TensorDict.load_memmap(tmp_path)
            assert (get(TensorDict(n=loaded) if nested else loaded) == 2).all()
        for out in (td, td + 0, td.clone(), td.detach()):
            assert (get(out) == 2).all()

    @pytest.mark.parametrize("num_threads", [0, 2])
    @pytest.mark.parametrize("kind", ["dense", "nested", "lazy", "typed", "typed_lazy"])
    def test_lock_cache_memmap_again_without_folder(self, kind, num_threads, tmp_path):
        # #4399: a loop of update_ and memmap_() without a path keeps writing into
        # the folder, also where memmap_() moves the tensors out of it (#4405)
        td, get = self._memmap_twice(kind, 0)
        td.memmap_(tmp_path)
        for i in range(1, 4):
            td.update_(self._memmap_twice(kind, i)[0])
            assert (get(TensorDict.load_memmap(tmp_path)) == i).all()
            td.memmap_(num_threads=num_threads)

    def test_lock_cache_memmap_of_partly_saved_stack(self):
        # #4399: is_memmap() raises for such a stack, but memmap_() does not
        td = lazy_stack([TensorDict(x=torch.zeros(2), device="cpu") for _ in "ab"])
        td[0].memmap_()
        td.lock_()
        td + 1
        assert td.memmap_() is td
        td.update_(TensorDict(x=torch.ones(2, 2), batch_size=[2]))
        assert (td["x"] == 1).all() and (td + 0 == 1).all()

    def test_lock_cache_memmap_of_viewed(self, tmp_path):
        # #4399: a view caches the tensors of its source, also where the source
        # has cached nothing
        td = TensorDict(x=torch.zeros(4, 2), batch_size=[4]).lock_()
        view = td._get_sub_tensordict(slice(0, 2))
        typed = self._X4399.from_tensordict(td)
        for i in range(2):
            view.detach(), typed.detach()
            # as in a process that made no Packed: the check for one caches here
            td._cache = None
            td.memmap_(tmp_path / str(i), copy_existing=True)
            td["x"].fill_(i + 1)
            assert (view.detach()["x"] == i + 1).all()
            assert (typed.detach()["x"] == i + 1).all()

    @staticmethod
    def _tensorclass():
        @tensorclass
        class Tensors:
            x: torch.Tensor
            d: TensorDict

        return Tensors

    def test_lock_cache_make_memmap_tensorclass(self, tmp_path):
        # #3589: as test_lock_cache_make_memmap, for a key that passes through
        # a tensorclass entry: no warning, and the reads hold the new entry
        Tensors = self._tensorclass()
        td = TensorDict(
            a=torch.zeros(3),
            c=Tensors(
                x=torch.zeros(3),
                d=TensorDict(z=torch.zeros(3), batch_size=[3]),
                batch_size=[3],
            ),
            batch_size=[3],
        ).memmap_(tmp_path)
        td.update_(td.clone().apply(lambda x: x + 1))
        td + 1, td.detach(), td.flatten_keys(), td.clone(), td["c"].detach()
        key = ("c", "d", "y")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            td.make_memmap(key, shape=(3,), dtype=torch.float32)
        assert key in td.keys(True)
        assert key in td.clone().keys(True)
        assert key in (td + 1).keys(True)
        assert key in td.detach().keys(True)
        assert "y" in td["c"].detach().d.keys()
        assert "c.d.y" in td.flatten_keys().keys()
        td.update_(td.clone().apply(lambda x: torch.full_like(x, 2.0)))
        assert (td[key] == 2).all()
        assert (TensorDict.load_memmap(tmp_path)[key] == 2).all()

    @pytest.mark.parametrize("kind", ["dense", "nested", "lazy", "view_of_view"])
    @pytest.mark.parametrize("idx", [slice(0, 2), 1], ids=["slice", "int"])
    def test_lock_cache_sub_tensordict(self, kind, idx):
        # #3991: a _SubTensorDict kept the results it cached while its source
        # was locked when the source was unlocked, and returned them after a
        # write once the source was locked again
        source = TensorDict(x=torch.zeros(4, 3), batch_size=[4, 3])
        if kind == "lazy":
            source = LazyStackedTensorDict.lazy_stack(list(source.unbind(1)), 1)
        locker = source
        if kind == "nested":
            locker = TensorDict(n=source, batch_size=[4])
        view = source
        if kind == "view_of_view":
            view = view._get_sub_tensordict(slice(0, 3))
        view = view._get_sub_tensordict(idx)
        for i in range(3):
            locker.lock_()
            assert view.is_locked
            keys = view._sorted_keys()
            assert view._sorted_keys() is keys
            view.detach(), view.flatten_keys(), view + 0
            locker.unlock_()
            source.set("x", torch.full((4, 3), i + 1.0))
            source.set(f"y{i}", torch.ones(4, 3))
            locker.lock_()
            for read in (view.detach(), view.flatten_keys(), view + 0):
                assert (read["x"] == i + 1).all()
                assert set(read.keys()) == set(source.keys())
            locker.unlock_()

    @pytest.mark.parametrize(
        "kind, relock",
        [
            ("dense", "lock_"),
            ("nested", "lock_"),
            ("lazy", "lock_"),
            ("params", "lock_"),
            ("typed", "lock_"),
            ("dense", "memmap_"),
            ("nested", "memmap_"),
        ],
    )
    def test_lock_cache_late_thread_read(self, kind, relock, monkeypatch):
        # A read in another thread that found the lock could cache its result
        # after unlock_() had erased the cache. The next lock_() brought it back,
        # with the values from before the writes in between
        class State(TypedTensorDict):
            x: torch.Tensor

        source = TensorDict(x=torch.zeros(3), batch_size=[3])
        td = {
            "lazy": lambda: LazyStackedTensorDict.lazy_stack([source]),
            "params": lambda: TensorDictParams(source, no_convert=True),
            "typed": lambda: State.from_tensordict(source),
        }.get(kind, lambda: source)()
        root = TensorDict(n=td, batch_size=[]) if kind == "nested" else td
        root.lock_()
        found_lock, unlocked = threading.Event(), threading.Event()
        is_locked = type(td).is_locked

        def is_locked_then_wait(self):
            locked = is_locked.fget(self)
            if self is td and threading.current_thread() is reader:
                found_lock.set()
                unlocked.wait(30)
            return locked

        monkeypatch.setattr(
            type(td), "is_locked", property(is_locked_then_wait, is_locked.fset)
        )
        reader = threading.Thread(target=td.detach)
        reader.start()
        assert found_lock.wait(30)
        root.unlock_()
        unlocked.set()
        reader.join(30)
        assert td._cache is not None
        source["x"] = torch.ones(3)
        getattr(root, relock)()
        assert (td.detach()["x"] == 1).all()

    @pytest.mark.parametrize("kind", ["dense", "lazy", "params"])
    def test_lock_cache_kept_by_new_parent(self, kind):
        # A tensordict that is already locked keeps its cache when a new parent
        # is locked: nothing could write to it in between
        source = TensorDict(x=torch.zeros(3), batch_size=[3])
        td = {
            "lazy": lambda: LazyStackedTensorDict.lazy_stack([source]),
            "params": lambda: TensorDictParams(source, no_convert=True),
        }.get(kind, lambda: source)()
        td.lock_()
        td.detach()
        cache = td._cache
        assert cache is not None
        TensorDict(n=td).lock_()
        assert td._cache is cache

    def test_stack_cache_lock(self):
        td0 = TensorDict({("a", "b", "c", "d"): 1.0}, [])
        td1 = td0.clone()
        td = LazyStackedTensorDict.lazy_stack([td0, td1])
        assert td._is_locked is None
        td = td.lock_()
        assert td._is_locked
        td.unlock_()
        assert td._is_locked is None
        td0.lock_()
        # all tds must be locked
        assert not td.is_locked
        # lock td1
        td1.lock_()
        # we can unlock td0, even though td is locked
        assert td.is_locked
        assert td._is_locked is None  # lock wasn't called on td
        td0.unlock_()
        td.unlock_()
        assert not td0.is_locked
        assert td._is_locked is None

        td.lock_()
        assert td1.is_locked
        assert td0.is_locked
        with pytest.raises(RuntimeError):
            td1.unlock_()
        assert td1.is_locked

        # create a parent to td
        super_td = TensorDict({"td": td}, [])
        super_td.lock_()
        assert td._is_locked
        super_td.unlock_()
        assert td._is_locked is None

    def test_stacked_append_and_insert(self):
        td0 = TensorDict({("a", "b", "c", "d"): 1.0}, [])
        td1 = td0.clone()
        td = LazyStackedTensorDict.lazy_stack([td0, td1])
        td.lock_()
        with pytest.raises(RuntimeError, match=re.escape(_LOCK_ERROR)):
            td.insert(0, td0)
        with pytest.raises(RuntimeError, match=re.escape(_LOCK_ERROR)):
            td.append(td0)
        td.unlock_()
        td.insert(0, td0)
        td.append(td0)


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
