# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import argparse
import functools
import gc
import importlib.util
import io
import json
import math
import operator
import os
import pickle
import re
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
from tensordict import (
    is_leaf_nontensor,
    is_non_tensor,
    is_tensor_collection,
    is_tensorclass,
    lazy_stack,
    LazyStackedTensorDict,
    MemoryMappedTensor,
    MetaData,
    NonTensorData,
    NonTensorStack,
    Packed,
    PersistentTensorDict,
    set_printoptions,
    TensorClass,
    tensorclass,
    TensorDict,
    TypedTensorDict,
    UnbatchedTensor,
)
from tensordict._indexing import _getitem_batch_size
from tensordict._lazy import _LazyStackedTensorDictKeysView
from tensordict._reductions import _reduce_td
from tensordict._td import _SubTensorDict, _TensorDictKeysView
from tensordict._torch_func import _stack as stack_td
from tensordict.base import (
    _default_is_leaf,
    _has_typed_tensordict,
    _NESTED_TENSORS_AS_LISTS,
    TensorDictBase,
)
from tensordict.nn import TensorDictParams
from tensordict.utils import (
    assert_allclose_td,
    logger as tdlogger,
    set_lazy_legacy,
    set_list_to_stack,
)
from torch.overrides import resolve_name, TorchFunctionMode
from torch.testing._internal.two_tensor import TwoTensor
from torch.utils._python_dispatch import TorchDispatchMode

if os.getenv("PYTORCH_TEST_FBCODE"):
    from pytorch.tensordict.test._utils_internal import (
        decompose,
        get_available_devices,
        is_npu_available,
        streaming_dataset,
    )
else:
    from _utils_internal import (
        decompose,
        get_available_devices,
        is_npu_available,
        streaming_dataset,
    )


_has_streaming = importlib.util.find_spec("streaming", None) is not None

try:
    import h5py  # noqa

    _has_h5py = True
except ImportError:
    _has_h5py = False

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
if torch.cuda.is_available():
    cur_device = "cuda"
elif is_npu_available():
    cur_device = "npu"


class _NestedGetTC(TensorClass):
    a: torch.Tensor


def _nested_get_member(i, batch=4):
    g = torch.Generator().manual_seed(i)
    return TensorDict(
        a=torch.randn(batch, 3, generator=g),
        n=TensorDict(
            c=torch.randn(batch, 2, generator=g),
            d=TensorDict(e=torch.randn(batch, generator=g), batch_size=[batch]),
            s=NonTensorData("x", batch_size=[batch]),
            batch_size=[batch],
        ),
        batch_size=[batch],
    )


def _nested_get_with(members, *ops):
    for member, op in zip(members, ops):
        op(member)
    return members


def _nested_td(batch_size, device=None, names=None, **entries):
    return TensorDict(entries, batch_size=batch_size, device=device, names=names)


# #3452: lazy stacks for the equivalence test of the nested get fast path
_NESTED_GET_STACKS = {
    "dim0": lambda: lazy_stack([_nested_get_member(i) for i in range(3)]),
    "dim1": lambda: lazy_stack([_nested_get_member(i) for i in range(3)], 1),
    "dim-1": lambda: lazy_stack([_nested_get_member(i) for i in range(3)], -1),
    # from_dict keeps a negative stack_dim outside the batch dims as it is
    "from_dict_dim-3": lambda: LazyStackedTensorDict.from_dict(
        {
            "0": {"n": TensorDict(c=torch.zeros(2), batch_size=[2])},
            "1": {"n": TensorDict(c=torch.ones(2), batch_size=[2])},
        },
        batch_size=[2],
        stack_dim=-3,
    ),
    "2d members, dim 2": lambda: lazy_stack(
        [
            _nested_td([2, 3], n=_nested_td([2, 3], c=torch.arange(24.0).view(2, 3, 4)))
            for _ in range(2)
        ],
        2,
    ),
    "named members": lambda: lazy_stack(
        [_nested_get_member(i).refine_names("b") for i in range(3)],
        stack_dim_name="s",
    ),
    "stack dim name only": lambda: lazy_stack(
        [_nested_get_member(i) for i in range(3)], stack_dim_name="s"
    ),
    "exclusive top key": lambda: lazy_stack(
        _nested_get_with(
            [_nested_get_member(i) for i in range(3)],
            lambda td: None,
            lambda td: td.set("z", torch.ones(4)),
        )
    ),
    "exclusive nested key": lambda: lazy_stack(
        _nested_get_with(
            [_nested_get_member(i) for i in range(3)],
            lambda td: None,
            lambda td: td.set(("n", "z"), torch.ones(4)),
        )
    ),
    "nested key missing in a member": lambda: lazy_stack(
        _nested_get_with(
            [_nested_get_member(i) for i in range(3)],
            lambda td: None,
            lambda td: td.del_(("n", "c")),
        )
    ),
    "top key missing in a member": lambda: lazy_stack(
        _nested_get_with(
            [_nested_get_member(i) for i in range(3)],
            lambda td: None,
            lambda td: td.del_("n"),
        )
    ),
    "leaf in a member, tensordict in another": lambda: lazy_stack(
        [
            _nested_td([2], n=_nested_td([2], c=torch.zeros(2))),
            _nested_td([2], n=torch.zeros(2, 1)),
        ]
    ),
    "heterogeneous shapes": lambda: lazy_stack(
        [_nested_td([2], n=_nested_td([2], c=torch.zeros(2, i + 1))) for i in range(3)]
    ),
    "dtypes": lambda: lazy_stack(
        [
            _nested_td([2], n=_nested_td([2], c=torch.zeros(2, dtype=dtype)))
            for dtype in (torch.float32, torch.float64)
        ]
    ),
    "nested devices differ": lambda: lazy_stack(
        [
            _nested_td([2], n=_nested_td([2], device="cpu", c=torch.zeros(2))),
            _nested_td([2], n=_nested_td([2], c=torch.zeros(2))),
        ]
    ),
    "nested devices differ, deeper": lambda: lazy_stack(
        [
            _nested_td(
                [2],
                n=_nested_td([2], d=_nested_td([2], device="cpu", e=torch.zeros(2))),
            ),
            _nested_td([2], n=_nested_td([2], d=_nested_td([2], e=torch.zeros(2)))),
        ]
    ),
    "nested batch dims differ": lambda: lazy_stack(
        [
            _nested_td([2], n=_nested_td([2, 3], c=torch.zeros(2, 3))),
            _nested_td([2], n=_nested_td([2], c=torch.zeros(2, 3))),
        ]
    ),
    "nested batch dims differ, deeper": lambda: lazy_stack(
        [
            _nested_td([2], n=_nested_td([2], d=_nested_td([2], e=torch.zeros(2, 3)))),
            _nested_td(
                [2], n=_nested_td([2], d=_nested_td([2, 3], e=torch.zeros(2, 3)))
            ),
        ]
    ),
    "tensorclass entry": lambda: lazy_stack(
        [
            _nested_td([2], n=_NestedGetTC(a=torch.zeros(2) + i, batch_size=[2]))
            for i in range(2)
        ]
    ),
    "tensorclass members": lambda: lazy_stack(
        [_NestedGetTC(a=torch.zeros(2) + i, batch_size=[2]) for i in range(2)]
    ),
    "lazy stack entry": lambda: lazy_stack(
        [
            _nested_td(
                [],
                n=lazy_stack(
                    [_nested_get_member(i, 2), _nested_get_member(i + 1, 2)], 1
                ),
            )
            for i in range(2)
        ]
    ),
    "lazy stack members": lambda: lazy_stack(
        [
            lazy_stack([_nested_get_member(i), _nested_get_member(i + 1)])
            for i in range(2)
        ]
    ),
    "unbatched leaf": lambda: lazy_stack(
        [
            _nested_td([2], n=_nested_td([2], u=UnbatchedTensor(torch.ones(5))))
            for _ in range(2)
        ]
    ),
    "requires grad": lambda: lazy_stack(
        [
            _nested_td([2], n=_nested_td([2], c=torch.ones(2, requires_grad=True) * 2))
            for _ in range(2)
        ]
    ),
    "parameter leaf": lambda: lazy_stack(
        [
            _nested_td([2], n=_nested_td([2], c=torch.nn.Parameter(torch.ones(2))))
            for _ in range(2)
        ]
    ),
    "0-d members": lambda: lazy_stack(
        [_nested_td([], n=_nested_td([], c=torch.tensor(1.0))) for _ in range(2)]
    ),
    "locked": lambda: lazy_stack([_nested_get_member(i) for i in range(3)]).lock_(),
    "memmap members": lambda: lazy_stack(
        [_nested_get_member(i).memmap_like() for i in range(2)]
    ),
    "single member": lambda: lazy_stack([_nested_get_member(0)]),
    "same member twice": lambda: lazy_stack([_nested_get_member(0)] * 2),
    "empty stack": lambda: LazyStackedTensorDict(batch_size=[0]),
    "indexed stack": lambda: lazy_stack([_nested_get_member(i) for i in range(3)])[
        :, 1:3
    ],
}


def _describe_nested_get(value, storages):
    # what a nested get returned, for the equivalence test of #3452
    if isinstance(value, list):
        return [_describe_nested_get(item, storages) for item in value]
    if isinstance(value, torch.Tensor):
        return (
            type(value),
            value.shape,
            value.stride(),
            value.dtype,
            value.device,
            value.requires_grad,
            type(value.grad_fn),
            value.untyped_storage().data_ptr() in storages,
            value.detach().tolist(),
        )
    if isinstance(value, (TensorDictBase, TensorClass)):
        try:
            names = value.names
        except Exception as err:
            names = (type(err), str(err))
        leaves = []
        for key in value.keys(True, True):
            try:
                leaf = _describe_nested_get(value.get(key), storages)
            except Exception as err:
                leaf = (type(err), str(err))
            leaves.append((key, leaf))
        return (
            type(value),
            value.batch_size,
            names,
            value.device,
            value.is_locked,
            leaves,
        )
    return (type(value), repr(value))


def _nested_get_outcome(stack, key, call, fast):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        td = _NESTED_GET_STACKS[stack]()
    # held until the end, so that no storage address is reused
    alive = [
        leaf
        for member in td.tensordicts
        if type(member) is TensorDict
        for leaf in member.values(True, True)
        if isinstance(leaf, torch.Tensor)
    ]
    storages = {leaf.untyped_storage().data_ptr() for leaf in alive}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            if fast:
                result = call(td, key)
            else:
                # the general path
                with mock.patch("tensordict._lazy._nested_leaves", return_value=None):
                    result = call(td, key)
            outcome = ("ok", _describe_nested_get(result, storages))
        except Exception as err:
            outcome = ("error", type(err), str(err))
    warned = [(w.category, str(w.message)) for w in caught]
    del alive
    return outcome, warned


class _Pair(TensorClass):
    x: torch.Tensor
    y: torch.Tensor


class _ObjectSetattr3921(TensorClass):
    x: torch.Tensor

    def __setattr__(self, key, value):
        if key == "x":
            self.set(key, value)
        else:
            object.__setattr__(self, key, value)


class _Leaf3822(TensorClass):
    a: torch.Tensor


class _Row3822(TensorClass):
    a: torch.Tensor
    s: str
    inner: _Leaf3822


class _Typed4064(TypedTensorDict):
    a: torch.Tensor
    n: TensorDict
    s: str


class _Class4064(TensorClass):
    a: torch.Tensor
    n: TensorDict
    s: str


class _Sub4064(TensorDict):
    pass


class _TypedPart4064(TypedTensorDict):
    f: TensorDict
    p: TensorDict


class _ClassPart4064(TensorClass):
    f: TensorDict
    p: TensorDict = None


class _PostInit4064(TensorClass):
    a: torch.Tensor

    def __post_init__(self):
        self.a = self.a + 1


class _Class4178(TensorClass):
    x: torch.Tensor


class _Typed4178(TypedTensorDict):
    x: torch.Tensor


class _Values4178(TensorClass, shadow=True):
    values: torch.Tensor


class _SubTensor(torch.Tensor):
    pass


class _FlatGetTD(TensorDict):
    pass


class _FlatGetStack(LazyStackedTensorDict):
    pass


def _flat_get_member(i, batch=4, **entries):
    g = torch.Generator().manual_seed(i)
    entries = {
        "a": torch.randn(batch, 3, generator=g),
        "b": torch.arange(batch) + i,
        "n": TensorDict(c=torch.randn(batch, 2, generator=g), batch_size=[batch]),
        "s": NonTensorData(f"x{i}", batch_size=[batch]),
        "u": UnbatchedTensor(torch.ones(5) * i),
        "p": torch.nn.Parameter(torch.randn(batch, generator=g)),
        "t": torch.randn(batch, generator=g).as_subclass(_SubTensor),
        **entries,
    }
    return TensorDict(entries, batch_size=[batch])


def _flat_get_hooked():
    td = lazy_stack([_flat_get_member(i) for i in range(2)])
    td._hook_out = lambda value: value + 100
    return td


# #3573: lazy stacks for the equivalence test of the leaf get fast path
_FLAT_GET_STACKS = {
    "dim0": lambda: lazy_stack([_flat_get_member(i) for i in range(3)]),
    "dim1": lambda: lazy_stack([_flat_get_member(i) for i in range(3)], 1),
    "dim-1": lambda: lazy_stack([_flat_get_member(i) for i in range(3)], -1),
    "2d members, dim 2": lambda: lazy_stack(
        [_nested_td([2, 3], a=torch.arange(24.0).view(2, 3, 4)) for _ in range(2)], 2
    ),
    "named members": lambda: lazy_stack(
        [_flat_get_member(i).refine_names("b") for i in range(3)], stack_dim_name="s"
    ),
    "device": lambda: lazy_stack([_flat_get_member(i).to("cpu") for i in range(2)]),
    "locked": lambda: lazy_stack([_flat_get_member(i) for i in range(3)]).lock_(),
    "single member": lambda: lazy_stack([_flat_get_member(0)]),
    "same member twice": lambda: lazy_stack([_flat_get_member(0)] * 2),
    "empty stack": lambda: LazyStackedTensorDict(batch_size=[0]),
    "zero batch": lambda: lazy_stack([_flat_get_member(i, 0) for i in range(2)]),
    "0-d members": lambda: lazy_stack(
        [_nested_td([], a=torch.tensor(float(i))) for i in range(2)]
    ),
    "indexed stack": lambda: lazy_stack([_flat_get_member(i) for i in range(3)])[
        :, 1:3
    ],
    "heterogeneous shapes": lambda: lazy_stack(
        [_nested_td([2], a=torch.zeros(2, i + 1)) for i in range(3)]
    ),
    "exclusive key": lambda: lazy_stack(
        [_flat_get_member(0), _flat_get_member(1, z=torch.ones(4))]
    ),
    "key missing in member 0": lambda: lazy_stack(
        [_flat_get_member(0).exclude("a"), _flat_get_member(1)]
    ),
    "key missing in member 1": lambda: lazy_stack(
        [_flat_get_member(0), _flat_get_member(1).exclude("a", "b")]
    ),
    "leaf in member 0, tensordict in member 1": lambda: lazy_stack(
        [_nested_td([2], a=torch.zeros(2, 1)), _nested_td([2], a=_nested_td([2]))]
    ),
    "tensordict in member 0, leaf in member 1": lambda: lazy_stack(
        [_nested_td([2], a=_nested_td([2])), _nested_td([2], a=torch.zeros(2, 1))]
    ),
    "leaf in member 0, non-tensor in member 1": lambda: lazy_stack(
        [
            _nested_td([2], a=torch.zeros(2)),
            _nested_td([2], a=NonTensorData("x", batch_size=[2])),
        ]
    ),
    "leaf in member 0, parameter in member 1": lambda: lazy_stack(
        [
            _nested_td([2], a=torch.zeros(2)),
            _nested_td([2], a=torch.nn.Parameter(torch.ones(2))),
        ]
    ),
    "dtypes": lambda: lazy_stack(
        [
            _nested_td([2], a=torch.zeros(2, dtype=dtype))
            for dtype in (torch.float32, torch.float64)
        ]
    ),
    "requires grad": lambda: lazy_stack(
        [_nested_td([2], a=torch.ones(2, requires_grad=True) * 2) for _ in range(2)]
    ),
    "memmap members": lambda: lazy_stack(
        [_nested_get_member(i).memmap_like() for i in range(2)]
    ),
    "shared members": lambda: lazy_stack(
        [_nested_get_member(i).share_memory_() for i in range(2)]
    ),
    "tensorclass members": lambda: lazy_stack(
        [_NestedGetTC(a=torch.zeros(2) + i, batch_size=[2]) for i in range(2)]
    ),
    "tensordict subclass member": lambda: lazy_stack(
        [_nested_td([2], a=torch.zeros(2)), _FlatGetTD(a=torch.ones(2), batch_size=[2])]
    ),
    "lazy stack members": lambda: lazy_stack(
        [lazy_stack([_flat_get_member(i), _flat_get_member(i + 1)]) for i in range(2)]
    ),
    "lazy stack subclass": lambda: _FlatGetStack(
        *[_flat_get_member(i) for i in range(2)]
    ),
    "hook out": _flat_get_hooked,
}


def _flat_get_outcome(stack, key, call, fast):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        td = _FLAT_GET_STACKS[stack]()
    # held until the end, so that no storage address is reused
    alive = [
        leaf
        for member in td.tensordicts
        if isinstance(member, TensorDict)
        for leaf in member.values(True, True)
        if isinstance(leaf, torch.Tensor)
    ]
    storages = {leaf.untyped_storage().data_ptr() for leaf in alive}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            if fast:
                result = call(td, key)
            else:
                # the general path, which compiled code keeps
                with mock.patch("tensordict._lazy.is_compiling", return_value=True):
                    result = call(td, key)
            outcome = ("ok", _describe_nested_get(result, storages))
        except Exception as err:
            outcome = ("error", type(err), str(err))
    warned = [(w.category, str(w.message)) for w in caught]
    del alive
    return outcome, warned


class _TensorDictSubclass3574(TensorDict):
    pass


class _CpuTensorDict3574(TensorDict):
    # the device property reports another device than the _device attribute
    @property
    def device(self):
        return torch.device("cpu")


class TestLazyStackedTensorDict:
    @property
    def _idx_list(self):
        return {
            0: 1,
            1: slice(None),
            2: slice(1, 2),
            3: self._tensor_index,
            4: range(1, 2),
            5: None,
            6: [0, 1],
            7: self._tensor_index.numpy(),
        }

    @property
    def _tensor_index(self):
        torch.manual_seed(0)
        return torch.randint(2, (5, 2))

    def dense_stack_tds_v1(self, td_list, stack_dim: int) -> TensorDictBase:
        shape = list(td_list[0].shape)
        shape.insert(stack_dim, len(td_list))

        out = td_list[0].unsqueeze(stack_dim).expand(shape).clone()
        for i in range(1, len(td_list)):
            index = (slice(None),) * stack_dim + (i,)  # this is index_select
            out[index] = td_list[i]

        return out

    def dense_stack_tds_v2(self, td_list, stack_dim: int) -> TensorDictBase:
        shape = list(td_list[0].shape)
        shape.insert(stack_dim, len(td_list))
        out = td_list[0].unsqueeze(stack_dim).expand(shape).clone()

        data_ptr_set_before = {val.data_ptr() for val in decompose(out)}
        res = LazyStackedTensorDict.lazy_stack(td_list, dim=stack_dim, out=out)
        data_ptr_set_after = {val.data_ptr() for val in decompose(out)}
        assert data_ptr_set_before == data_ptr_set_after

        return res

    @staticmethod
    def nested_lazy_het_td(batch_size):
        shared = torch.zeros(4, 4, 2)
        hetero_3d = torch.zeros(3)
        hetero_2d = torch.zeros(2)

        individual_0_tensor = torch.zeros(1)
        individual_1_tensor = torch.zeros(1, 2)
        individual_2_tensor = torch.zeros(1, 2, 3)

        td_list = [
            TensorDict(
                {
                    "shared": shared,
                    "hetero": hetero_3d,
                    "individual_0_tensor": individual_0_tensor,
                },
                [],
            ),
            TensorDict(
                {
                    "shared": shared,
                    "hetero": hetero_3d,
                    "individual_1_tensor": individual_1_tensor,
                },
                [],
            ),
            TensorDict(
                {
                    "shared": shared,
                    "hetero": hetero_2d,
                    "individual_2_tensor": individual_2_tensor,
                },
                [],
            ),
        ]
        for i, td in enumerate(td_list):
            td[f"individual_{i}_td"] = td.clone()
            td["shared_td"] = td.clone()

        td_stack = LazyStackedTensorDict.lazy_stack(td_list, dim=0)
        obs = TensorDict(
            {"lazy": td_stack, "dense": torch.zeros(3, 3, 2)},
            [],
        )
        obs = obs.expand(batch_size).clone()
        return obs

    def recursively_check_key(self, td, value: int):
        if isinstance(td, LazyStackedTensorDict):
            for t in td.tensordicts:
                if not self.recursively_check_key(t, value):
                    return False
        elif isinstance(td, TensorDict):
            for i in td.values():
                if not self.recursively_check_key(i, value):
                    return False
        elif isinstance(td, torch.Tensor):
            return (td == value).all()
        else:
            return False

        return True

    def test_add_batch_dim_cache(self):
        td = TensorDict(
            {"a": torch.rand(3, 4, 5), ("b", "c"): torch.rand(3, 4, 5)}, [3, 4, 5]
        )
        td = LazyStackedTensorDict.lazy_stack([td, td.clone()], 0)
        from tensordict.nn import TensorDictModule  # noqa
        from torch import vmap

        tdlogger.info("first call to vmap")
        fun = vmap(lambda x: x)
        fun(td)
        td.zero_()
        # this value should be cached
        tdlogger.info("second call to vmap")
        std = fun(td)
        for value in std.values(True, True):
            assert (value == 0).all()

    def test_add_batch_dim_cache_nested(self):
        td = TensorDict(
            {"a": torch.rand(3, 4, 5), ("b", "c"): torch.rand(3, 4, 5)}, [3, 4, 5]
        )
        td = TensorDict(
            {"parent": LazyStackedTensorDict.lazy_stack([td, td.clone()], 0)},
            [2, 3, 4, 5],
        )
        from tensordict.nn import TensorDictModule  # noqa
        from torch import vmap

        fun = vmap(lambda x: x)
        tdlogger.info("first call to vmap")
        fun(td)
        td.zero_()
        # this value should be cached
        tdlogger.info("second call to vmap")
        std = fun(td)
        for value in std.values(True, True):
            assert (value == 0).all()

    def test_removed_members(self):
        td = LazyStackedTensorDict(
            TensorDict({"a": torch.zeros(3)}, [3]),
            TensorDict({"a": torch.ones(3)}, [3]),
        )
        assert td._hook_out is None
        assert td._hook_in is None
        for name in ("hook_out", "hook_in"):
            with pytest.raises(TypeError, match=name):
                LazyStackedTensorDict(*td.tensordicts, **{name: lambda x: x + 1})
        for name in ("hook_out", "hook_in", "valid_keys", "get_nestedtensor"):
            assert not hasattr(td, name)

    def test_setstate_hooks_of_old_pickles(self):
        # TensorDict 0.14 pickled the hooks under their public names
        td = lazy_stack(
            [
                TensorDict({"a": torch.zeros(3)}, [3]),
                TensorDict({"a": torch.ones(3)}, [3]),
            ]
        )
        state = td.__getstate__()
        state["hook_out"] = state.pop("_hook_out")
        state["hook_in"] = state.pop("_hook_in")
        loaded = LazyStackedTensorDict.__new__(LazyStackedTensorDict)
        loaded.__setstate__(state)
        assert "hook_out" not in vars(loaded)
        assert "hook_in" not in vars(loaded)
        assert loaded._hook_out is None
        assert loaded._hook_in is None
        assert (loaded == td).all()
        loaded = pickle.loads(pickle.dumps(td))
        assert loaded._hook_out is None
        assert (loaded == td).all()

    @pytest.mark.skipif(not _has_streaming, reason="streaming is not installed")
    def test_to_mds(self, tmpdir):
        td = LazyStackedTensorDict(
            TensorDict(a=0, b=1, c=torch.randn(2), d="a string"),
            TensorDict(a=0, b=1, c=torch.randn(3), d="another string"),
            TensorDict(a=0, b=1, c=torch.randn(3), d="yet another string"),
        )

        tmpdir = str(tmpdir)
        td.to_mds(out=tmpdir)

        # Load the dataset
        dataset = streaming_dataset(local=tmpdir, remote=None, batch_size=2)
        dl = torch.utils.data.DataLoader(  # noqa: TOR401
            dataset=dataset, batch_size=2, collate_fn=LazyStackedTensorDict.from_list
        )
        batches = list(dl)
        batches = [_batch for batch in batches for _batch in batch.unbind(0)]
        test_td = LazyStackedTensorDict(*batches)
        assert_allclose_td(td, test_td)

    def test_batched_indexing_ragged_lazy_stack(self):
        tensordict = lazy_stack([TensorDict(x=torch.zeros(i)) for i in range(5)])
        indices = [3, 0, 4]
        batch = tensordict.__getitems__(indices)
        assert isinstance(batch, LazyStackedTensorDict)
        assert [len(td["x"]) for td in batch] == indices

    def test_ragged_write_int_ragged_dim(self):
        # #3441: writes with an int on the ragged dim raised IndexError since 0.15.0
        def make():
            return lazy_stack(
                [TensorDict(a=torch.zeros(k, 1), batch_size=[k]) for k in (2, 3, 1)]
            )

        def rows(ls):
            return [t.flatten().tolist() for t in ls.get("a", as_list=True)]

        ls = make()
        ls[:, 0] = TensorDict(a=torch.ones(3, 1), batch_size=[3])
        assert rows(ls) == [[1.0, 0.0], [1.0, 0.0, 0.0], [1.0]]
        ls = make()
        ls[1, 0] = TensorDict(a=torch.ones(1))
        assert rows(ls) == [[0.0, 0.0], [1.0, 0.0, 0.0], [0.0]]
        ls = make()
        ls[1, -1] = TensorDict(a=torch.ones(1))
        assert rows(ls) == [[0.0, 0.0], [0.0, 0.0, 1.0], [0.0]]
        ls = make()
        ls.set_at_("a", torch.ones(1), (1, 0))
        assert rows(ls) == [[0.0, 0.0], [1.0, 0.0, 0.0], [0.0]]
        ls = make()
        ls.set_at_("a", torch.ones(1), (1, 2))
        assert rows(ls) == [[0.0, 0.0], [0.0, 0.0, 1.0], [0.0]]
        # update_at_ raised another error in 0.14.3
        ls = make()
        ls.update_at_({"a": torch.ones(1)}, (1, 0))
        assert rows(ls) == [[0.0, 0.0], [1.0, 0.0, 0.0], [0.0]]
        ls = make()
        ls.update_at_({"a": torch.ones(3, 1)}, (slice(None), 0))
        assert rows(ls) == [[1.0, 0.0], [1.0, 0.0, 0.0], [1.0]]
        # an int out of range for a later member only: the earlier members are
        # written before the IndexError, as in 0.14.3 and as number writes do
        ls = make()
        with pytest.raises(IndexError, match="with size 1"):
            ls[:, 1] = TensorDict(a=torch.ones(3, 1), batch_size=[3])
        assert rows(ls) == [[0.0, 1.0], [0.0, 1.0, 0.0], [0.0]]
        ls = make()
        with pytest.raises(IndexError, match="with size 1"):
            ls.set_at_("a", torch.ones(3, 1), (slice(None), 1))
        assert rows(ls) == [[0.0, 1.0], [0.0, 1.0, 0.0], [0.0]]

    def test_ragged_write_int_ragged_dim_unchanged(self):
        # #3441: out-of-range ints on the ragged dim still raise IndexError,
        # and reads and number writes are unchanged
        ls = lazy_stack(
            [TensorDict(a=torch.zeros(k, 1), batch_size=[k]) for k in (2, 3, 1)]
        )
        with pytest.raises(IndexError):
            ls[0, 2] = TensorDict(a=torch.ones(1))
        with pytest.raises(IndexError):
            ls[1, 5] = TensorDict(a=torch.ones(1))
        with pytest.raises(IndexError):
            ls[:, 2] = TensorDict(a=torch.ones(3, 1), batch_size=[3])
        with pytest.raises(IndexError):
            ls.set_at_("a", torch.ones(1), (0, 2))
        with pytest.raises(IndexError):
            ls[1, 5]
        assert ls.get("a", as_list=True)[0].flatten().tolist() == [0.0, 0.0]
        assert ls[1, 0]["a"].tolist() == [0.0]
        assert ls[:, 0]["a"].tolist() == [[0.0], [0.0], [0.0]]
        ls[1, 0] = 1.0
        assert ls[1]["a"].flatten().tolist() == [1.0, 0.0, 0.0]
        # number writes already write the members before the one that fails
        ls = lazy_stack(
            [TensorDict(a=torch.zeros(k, 1), batch_size=[k]) for k in (2, 3, 1)]
        )
        with pytest.raises(IndexError, match="with size 1"):
            ls[:, 1] = 1.0
        assert [t.flatten().tolist() for t in ls.get("a", as_list=True)] == [
            [0.0, 1.0],
            [0.0, 1.0, 0.0],
            [0.0],
        ]

    def test_ragged_write_slice_ragged_dim(self):
        # #3500: update_at_ and set_at_ with a slice or an Ellipsis on the
        # ragged dim raised ValueError since 0.15.0
        def make():
            return lazy_stack(
                [TensorDict(a=torch.zeros(k, 1), batch_size=[k]) for k in (2, 3, 1)]
            )

        def rows(ls):
            return [t.flatten().tolist() for t in ls.get("a", as_list=True)]

        ls = make()
        ls.update_at_(TensorDict(a=torch.ones(2, 1), batch_size=[2]), (1, slice(0, 2)))
        assert rows(ls) == [[0.0, 0.0], [1.0, 1.0, 0.0], [0.0]]
        ls = make()
        ls.update_at_(TensorDict(a=torch.ones(3, 1), batch_size=[3]), (1, ...))
        assert rows(ls) == [[0.0, 0.0], [1.0, 1.0, 1.0], [0.0]]
        ls = make()
        ls.set_at_("a", torch.ones(2, 1), (1, slice(0, 2)))
        assert rows(ls) == [[0.0, 0.0], [1.0, 1.0, 0.0], [0.0]]
        ls = make()
        ls.set_at_("a", torch.ones(3, 1), (1, ...))
        assert rows(ls) == [[0.0, 0.0], [1.0, 1.0, 1.0], [0.0]]
        # a value that broadcasts to the rows of every member
        ls = make()
        ls.set_at_("a", torch.ones(1), (slice(None), slice(0, 1)))
        assert rows(ls) == [[1.0, 0.0], [1.0, 0.0, 0.0], [1.0]]
        ls = make()
        ls.update_at_(
            TensorDict(a=torch.ones(1, 1), batch_size=[1]), (slice(0, 2), ...)
        )
        assert rows(ls) == [[1.0, 1.0], [1.0, 1.0, 1.0], [0.0]]
        ls = make()
        ls.update_at_(TensorDict(a=torch.ones(1), batch_size=[]), (0, slice(None)))
        assert rows(ls) == [[1.0, 1.0], [0.0, 0.0, 0.0], [0.0]]
        # a non-tensor value is written to the rows of each member silently
        ls = lazy_stack(
            [
                TensorDict(s=NonTensorData("z", batch_size=[k]), batch_size=[k])
                for k in (2, 3, 1)
            ]
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ls.set_at_("s", "x", (slice(None), slice(0, 1)))
        assert [t.tolist() for t in ls.get("s", as_list=True)] == [
            ["x", "z"],
            ["x", "z", "z"],
            ["x"],
        ]
        # a value that does not fit a member raises the error of that member
        # after the earlier members are written, as writing them one by one
        ls = make()
        with pytest.raises(RuntimeError):
            ls.set_at_("a", torch.ones(3, 2, 1), (slice(None), slice(0, 2)))
        assert rows(ls) == [[1.0, 1.0], [1.0, 1.0, 0.0], [0.0]]

    def test_ragged_write_slice_ragged_dim_unchanged(self):
        # #3500: a value with a non-tensor leaf either raises and writes
        # nothing, or writes every leaf of the selected rows; never a part of
        # the leaves (#3501). Dense stacks are unchanged.
        sizes = (2, 3, 1)

        def state(ls):
            return (
                [t.flatten().tolist() for t in ls.get("a", as_list=True)],
                [t.tolist() for t in ls.get("s", as_list=True)],
            )

        scalar = TensorDict(a=torch.ones(1), s=NonTensorData("y"), batch_size=[])
        stacked = TensorDict(
            a=torch.ones(3, 1),
            s=NonTensorStack(*(NonTensorData("y") for _ in range(3))),
            batch_size=[3],
        )
        for value, index in (
            (scalar, (1, ...)),
            (scalar, (0, slice(None))),
            (stacked, (1, ...)),
        ):
            nt = lazy_stack(
                [
                    TensorDict(
                        a=torch.zeros(k, 1),
                        s=NonTensorData("z", batch_size=[k]),
                        batch_size=[k],
                    )
                    for k in sizes
                ]
            )
            try:
                nt.update_at_(value, index)
            except Exception:
                written = None
            else:
                written = index[0]
            assert state(nt) == (
                [[1.0 if i == written else 0.0] * k for i, k in enumerate(sizes)],
                [["y" if i == written else "z"] * k for i, k in enumerate(sizes)],
            )
        dense = lazy_stack(
            [TensorDict(a=torch.zeros(3, 1), batch_size=[3]) for _ in range(2)]
        )
        with pytest.raises(RuntimeError):
            dense.set_at_("a", torch.ones(4, 1), (slice(None), slice(0, 2)))
        dense.update_at_(TensorDict(a=torch.ones(1, 1), batch_size=[1]), (0, ...))
        assert dense[0]["a"].flatten().tolist() == [1.0, 1.0, 1.0]

    def test_ragged_set_at_tensordict_broadcast_slice_ragged_dim(self):
        # #3500: set_at_ of a tensordict value that broadcasts over a sliced
        # ragged dim either raises and writes nothing, or writes the rows
        sizes = (2, 3, 1)
        ls = lazy_stack(
            [
                TensorDict(
                    a=torch.zeros(k, 1),
                    n=TensorDict(b=torch.zeros(k), batch_size=[k]),
                    batch_size=[k],
                )
                for k in sizes
            ]
        )

        def state():
            return (
                [t.flatten().tolist() for t in ls.get("a", as_list=True)],
                [t.tolist() for t in ls.get(("n", "b"), as_list=True)],
            )

        try:
            ls.set_at_(
                "n", TensorDict(b=torch.ones(()), batch_size=[]), (1, slice(0, 2))
            )
        except Exception:
            b = [[0.0] * k for k in sizes]
        else:
            b = [[0.0, 0.0], [1.0, 1.0, 0.0], [0.0]]
        assert state() == ([[0.0] * k for k in sizes], b)

    def test_ragged_set_at_non_tensor_empty_slice_ragged_dim(self):
        # #3551: set_at_ of a non-tensor value at an empty slice of a ragged
        # dim raised ValueError; it writes nothing, as for a tensor value
        sizes = (2, 3, 1)
        ls = lazy_stack(
            [
                TensorDict(
                    a=torch.zeros(k, 1),
                    s=NonTensorData("z", batch_size=[k]),
                    batch_size=[k],
                )
                for k in sizes
            ]
        )
        ls.set_at_("a", torch.ones(0, 1), (1, slice(0, 0)))
        ls.set_at_("s", "x", (1, slice(0, 0)))
        assert [t.flatten().tolist() for t in ls.get("a", as_list=True)] == [
            [0.0] * k for k in sizes
        ]
        assert [t.tolist() for t in ls.get("s", as_list=True)] == [
            ["z"] * k for k in sizes
        ]

    def test_ragged_update_at_nested_broadcast_slice_ragged_dim(self):
        # #3500: a value with a nested tensordict that the members would
        # broadcast over a sliced ragged dim either raises and leaves every
        # leaf of every member unchanged, or writes every leaf of the selected
        # rows; never a part of a member
        sizes = (2, 3, 1)

        def make():
            return lazy_stack(
                [
                    TensorDict(
                        a=torch.zeros(k, 2),
                        n=TensorDict(b=torch.zeros(k), batch_size=[k]),
                        batch_size=[k],
                    )
                    for k in sizes
                ]
            )

        def value(*batch_size):
            return TensorDict(
                a=torch.ones(*batch_size, 2),
                n=TensorDict(b=torch.ones(batch_size), batch_size=batch_size),
                batch_size=batch_size,
            )

        first_two = {i: range(min(2, k)) for i, k in enumerate(sizes)}
        for batch_size, index, rows in (
            ((1,), (0, slice(0, 2)), {0: range(2)}),
            ((1,), (slice(None), slice(0, 2)), first_two),
            ((1, 1), (slice(None), slice(0, 2)), first_two),
            ((3, 1), (slice(None), slice(0, 2)), first_two),
            (
                (1, 1),
                (slice(None), slice(1, None)),
                {i: range(1, k) for i, k in enumerate(sizes)},
            ),
        ):
            ls = make()
            try:
                ls.update_at_(value(*batch_size), index)
            except Exception:
                rows = {}
            expected = [
                [1.0 if row in rows.get(i, ()) else 0.0 for row in range(k)]
                for i, k in enumerate(sizes)
            ]
            assert [t.tolist() for t in ls.get("a", as_list=True)] == [
                [[x, x] for x in member] for member in expected
            ]
            assert [t.tolist() for t in ls.get(("n", "b"), as_list=True)] == expected

    def test_ragged_update_at_nested_broadcast_writes(self):
        # #3503: a value with a nested tensordict that the members broadcast
        # over a sliced ragged dim writes every leaf of the selected rows of
        # each member, as a stack without a ragged dim does
        def make(sizes):
            return lazy_stack(
                [
                    TensorDict(
                        a=torch.zeros(*bs, 1),
                        n=TensorDict(b=torch.zeros(bs), batch_size=bs),
                        batch_size=bs,
                    )
                    for bs in sizes
                ]
            )

        def value(*bs):
            return TensorDict(
                a=torch.ones(*bs, 1),
                n=TensorDict(b=torch.ones(bs), batch_size=bs),
                batch_size=bs,
            )

        ls = make(([2, 3], [3, 2], [1, 1]))
        ls.update_at_(value(2), (1, slice(None)))
        for key in ("a", ("n", "b")):
            got = [t.flatten().tolist() for t in ls.get(key, as_list=True)]
            assert got == [[0.0] * 6, [1.0] * 6, [0.0]]
        ls = make(([2], [3], [1]))
        ls.update_at_(value(1), (slice(None), slice(0, 2)))
        for key in ("a", ("n", "b")):
            got = [t.flatten().tolist() for t in ls.get(key, as_list=True)]
            assert got == [[1.0, 1.0], [1.0, 1.0, 0.0], [1.0]]
        ls = make(([2], [3], [1]))
        ls.update_at_(value(3, 1), (slice(None), slice(0, 1)))
        for key in ("a", ("n", "b")):
            got = [t.flatten().tolist() for t in ls.get(key, as_list=True)]
            assert got == [[1.0, 0.0], [1.0, 0.0, 0.0], [1.0]]
        # without grad mode, a leaf that requires grad is written
        ls = make(([2], [3], [1]))
        ls.tensordicts[2].set("a", torch.zeros(1, 1, requires_grad=True), inplace=False)
        with torch.no_grad():
            ls.update_at_(value(1), (slice(None), slice(0, 2)))
        got = [t.flatten().tolist() for t in ls.get("a", as_list=True)]
        assert got == [[1.0, 1.0], [1.0, 1.0, 0.0], [1.0]]
        # a value leaf that reads a member's memory at an offset, through a
        # storage of its own, writes what a copy of the value writes
        results = []
        for copy in (False, True):
            ls = lazy_stack(
                [
                    TensorDict(
                        a=torch.arange(3.0 * bs[0]).reshape(*bs, 3, 1) + 10 * i,
                        n=TensorDict(b=torch.zeros(bs), batch_size=bs),
                        batch_size=bs,
                    )
                    for i, bs in enumerate(([2], [3], [1]))
                ]
            )
            a = ls.tensordicts[0]["a"].numpy().reshape(-1)[1:4]
            val = TensorDict(
                a=torch.from_numpy(a).reshape(1, 3, 1),
                n=TensorDict(b=torch.ones(1), batch_size=[1]),
                batch_size=[1],
            )
            if copy:
                val = val.clone()
            ls.update_at_(val, (slice(None), slice(0, 1)))
            results.append([t.tolist() for t in ls.get("a", as_list=True)])
        assert results[0] == results[1]
        assert results[0][1][0] == [[1.0], [2.0], [3.0]]

    def test_ragged_update_at_nested_broadcast_unchanged(self):
        # #3503: a value that does not fit every member keeps the old error and
        # writes nothing; a list index out of range of a member, a missing key,
        # a lazy member and a dict value too
        def make(sizes=([2], [3], [1])):
            return lazy_stack(
                [
                    TensorDict(
                        a=torch.zeros(*bs, 1),
                        n=TensorDict(b=torch.zeros(bs), batch_size=bs),
                        batch_size=bs,
                    )
                    for bs in sizes
                ]
            )

        def value(*bs, extra=False):
            td = TensorDict(
                a=torch.ones(*bs, 1),
                n=TensorDict(b=torch.ones(bs), batch_size=bs),
                batch_size=bs,
            )
            if extra:
                td["n", "c"] = torch.ones(*bs)
            return td

        nested = lazy_stack([make(([2], [3])), make(([1], [2]))])
        for ls, val, index in (
            (make(), value(2, 1), (slice(None), slice(0, 2))),
            (make(), value(1, extra=True), (slice(None), slice(0, 2))),
            (
                make(([2, 3], [3, 2], [1, 1])),
                value(),
                (slice(None), slice(None), [0, 1]),
            ),
            (nested, value(1), (1, 1, slice(0, 1))),
            (
                make(),
                {"a": torch.ones(2, 1), "n": {"b": torch.ones(2)}},
                (1, slice(0, 2)),
            ),
        ):
            before = ls.clone()
            with pytest.raises(ValueError, match="length should not be negative"):
                ls.update_at_(val, index)
            assert (ls == before).all()

        # a sub-tensordict of the value that has no sub-tensordict of the same
        # batch size in a member, or a value that is not a plain TensorDict
        def with_entry(key, entry, *bs):
            td = value(*bs)
            td.set(key, entry)
            return td

        locked = make()
        for td in locked.tensordicts:
            td.lock_()
        tensor_m = make()
        tensor_m.tensordicts[-1].set(("n", "m"), torch.zeros(1), inplace=False)
        wide = lazy_stack(
            [
                TensorDict(
                    a=torch.zeros(*bs, 1),
                    n=TensorDict(b=torch.zeros(*bs, 2), batch_size=[*bs, 2]),
                    batch_size=bs,
                )
                for bs in ([2, 3], [3, 2], [1, 1])
            ]
        )
        wide_value = TensorDict(
            a=torch.ones(1, 1),
            n=TensorDict(b=torch.ones(1, 1), batch_size=[1, 1]),
            batch_size=[1],
        )
        empty = TensorDict({}, batch_size=[1])
        index = (slice(None), slice(0, 1))
        for ls, val in (
            (locked, with_entry(("n", "m"), empty, 1)),
            (make(), with_entry(("z",), empty, 1)),
            (tensor_m, with_entry(("n", "m"), empty, 1)),
            (wide, wide_value),
            (make(), lazy_stack([value()])),
        ):
            before = ls.clone()
            keys = [set(td.keys(True)) for td in ls.tensordicts]
            with pytest.raises(ValueError, match="length should not be negative"):
                ls.update_at_(val, index)
            assert [set(td.keys(True)) for td in ls.tensordicts] == keys
            assert (ls == before).all()

        # members whose leaves overlap in memory, through storages of their own
        memory = np.zeros(8, dtype=np.float32)
        ls = make()
        ls.tensordicts[0].set(
            "a", torch.from_numpy(memory[:2]).reshape(2, 1), inplace=False
        )
        ls.tensordicts[1].set(
            "a", torch.from_numpy(memory[1:4]).reshape(3, 1), inplace=False
        )
        with pytest.raises(ValueError, match="length should not be negative"):
            ls.update_at_(value(1), index)
        assert not memory.any()
        assert not ls.get(("n", "b"), as_list=True)[0].any()

    def test_ragged_update_at_nested_broadcast_failing_write_unchanged(self):
        # #3503: a leaf of the last member that the write would fail on keeps
        # the old error, and the members before it are not written
        def make(key, leaf, sizes=([2], [3], [1])):
            tds = [
                TensorDict(
                    a=torch.zeros(*bs, 1),
                    n=TensorDict(b=torch.zeros(bs), batch_size=bs),
                    batch_size=bs,
                )
                for bs in sizes
            ]
            tds[-1].set(key, leaf, inplace=False)
            return lazy_stack(tds)

        def value(*bs, requires_grad=False):
            return TensorDict(
                a=torch.ones(*bs, 1, requires_grad=requires_grad),
                n=TensorDict(
                    b=torch.ones(bs, requires_grad=requires_grad), batch_size=bs
                ),
                batch_size=bs,
            )

        def make_inner_lazy(leaf):
            # members whose sub-tensordict is a lazy stack, which reads a
            # stacked copy of its leaves
            tds = [
                TensorDict(
                    a=torch.zeros(*bs, 1),
                    n=lazy_stack(
                        [
                            TensorDict(b=torch.zeros(bs[1:]), batch_size=bs[1:])
                            for _ in range(bs[0])
                        ]
                    ),
                    batch_size=bs,
                )
                for bs in ([2, 2], [3, 2], [1, 2])
            ]
            tds[-1]["n"].tensordicts[0].set("b", leaf, inplace=False)
            return lazy_stack(tds)

        with torch.inference_mode():
            inference = torch.zeros(1)
            inference2 = torch.zeros(2)
        with torch.no_grad():
            no_grad_view = torch.zeros(2)[:1]
        index = (slice(None), slice(0, 2))
        for ls, val, idx in (
            (make_inner_lazy(torch.zeros(1).expand(2)), value(1), index),
            (make_inner_lazy(inference2), value(1), index),
            (make("a", torch.zeros(1, 1, requires_grad=True)), value(1), index),
            (
                make(("n", "b"), torch.zeros(1).expand(2), [[2], [3], [2]]),
                value(1),
                index,
            ),
            (make(("n", "b"), inference), value(1), index),
            (make(("n", "b"), no_grad_view), value(1, requires_grad=True), index),
            (
                make(
                    ("n", "b"), torch.zeros(1, 2, dtype=torch.float64), [[2, 2], [1, 2]]
                ),
                value(2),
                (slice(None), slice(0, 1), [0, 1]),
            ),
        ):
            before = ls.clone()
            with pytest.raises(ValueError, match="length should not be negative"):
                ls.update_at_(val, idx)
            assert (ls.detach() == before.detach()).all()

        # with keys_to_update, a sub-tensordict of the value that is not
        # selected, and that a member holds as a tensor, keeps the old error
        ls = lazy_stack(
            [
                TensorDict(a=torch.zeros(*bs, 1), n=torch.zeros(*bs, 2), batch_size=bs)
                for bs in ([2, 3], [3, 2], [1, 1])
            ]
        )
        val = TensorDict(
            a=torch.ones(1, 1),
            n=TensorDict(b=torch.ones(1), batch_size=[1]),
            batch_size=[1],
        )
        for keys in (["a"], ["zz"]):
            before = ls.clone()
            with pytest.raises(ValueError, match="length should not be negative"):
                ls.update_at_(val, (1, slice(None)), keys_to_update=keys)
            assert (ls == before).all()

    @pytest.mark.parametrize(
        "index,written",
        [
            (0, [0]),
            (-1, [2]),
            (torch.tensor(0), [0]),
            (slice(0, 2), [0, 1]),
            (slice(None), [0, 1, 2]),
            ([0, 2], [0, 2]),
            (torch.tensor([True, False, True]), [0, 2]),
        ],
    )
    @pytest.mark.parametrize("nested", [False, True])
    def test_ragged_update_at_keeps_ragged_dim(self, index, written, nested):
        # #3528: a value without the ragged dim that the index keeps is
        # broadcast over the rows of each member it selects
        ls = lazy_stack(
            [
                TensorDict(
                    a=torch.zeros(n, 2),
                    n=TensorDict(b=torch.zeros(n), batch_size=[n]),
                    batch_size=[n],
                )
                for n in (2, 3, 1)
            ]
        )
        if nested:
            value = TensorDict(
                a=torch.ones(2),
                n=TensorDict(b=torch.ones(()), batch_size=[]),
                batch_size=[],
            )
        else:
            value = TensorDict(a=torch.ones(2), batch_size=[])
        ls.update_at_(value, index)
        for i, td in enumerate(ls.tensordicts):
            assert (td["a"] == float(i in written)).all()
            assert (td["n", "b"] == float(nested and i in written)).all()

    @pytest.mark.parametrize(
        "index,written",
        [
            (0, [0]),
            (-1, [2]),
            (torch.tensor(0), [0]),
            (slice(0, 2), [0, 1]),
            (slice(None), [0, 1, 2]),
            ([0, 2], [0, 2]),
            (torch.tensor([True, False, True]), [0, 2]),
        ],
    )
    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("source", ["tensorclass", "decorated"])
    def test_ragged_update_at_tensorclass_keeps_ragged_dim(
        self, index, written, nested, source
    ):
        # #3561: a tensorclass value without the ragged dim that the index
        # keeps raised instead of being broadcast like a TensorDict value
        ls = lazy_stack(
            [
                TensorDict(
                    a=torch.zeros(n, 2),
                    n=TensorDict(b=torch.zeros(n), batch_size=[n]),
                    batch_size=[n],
                )
                for n in (2, 3, 1)
            ]
        )
        if nested:
            value = TensorDict(
                a=torch.ones(2),
                n=TensorDict(b=torch.ones(()), batch_size=[]),
                batch_size=[],
            )
        else:
            value = TensorDict(a=torch.ones(2), batch_size=[])
        base = TensorClass if source == "tensorclass" else object
        if nested:

            class Value(base):
                a: torch.Tensor
                n: TensorDict
        else:

            class Value(base):
                a: torch.Tensor

        cls = tensorclass(Value) if source == "decorated" else Value
        value = cls.from_tensordict(value)
        leaves = [dict(td.items(True, True)) for td in ls.tensordicts]
        ls.update_at_(value, index)
        for i, td in enumerate(ls.tensordicts):
            assert (td["a"] == float(i in written)).all()
            assert (td["n", "b"] == float(nested and i in written)).all()
            for key, leaf in td.items(True, True):
                assert leaf is leaves[i][key]

    @pytest.mark.parametrize("case", ["metadata", "dtype", "shape", "grad"])
    def test_ragged_update_at_tensorclass_rejected_without_writes(self, case):
        # #3561: a tensorclass value that cannot be broadcast raises before
        # any member is written
        class Value(TensorClass):
            a: torch.Tensor

        class WithMetadata(TensorClass):
            a: torch.Tensor
            label: str

        sizes = (2, 3, 1)
        ls = lazy_stack(
            [
                TensorDict(
                    a=torch.zeros(n, 3 if case == "shape" and i == 2 else 2),
                    batch_size=[n],
                )
                for i, n in enumerate(sizes)
            ]
        )
        leaf = torch.ones(
            2,
            dtype=torch.float64 if case == "dtype" else torch.float32,
            requires_grad=case == "grad",
        )
        value = (
            WithMetadata(a=leaf, label="keep") if case == "metadata" else Value(a=leaf)
        )
        with pytest.raises(RuntimeError, match="expanded size of the tensor"):
            ls.update_at_(value, slice(None))
        for td in ls.tensordicts:
            assert (td["a"] == 0).all()
        assert value.a is leaf
        if case == "metadata":
            assert value.label == "keep"

    @pytest.mark.xfail(
        os.name == "nt",
        reason="pytorch/pytorch#207507: expand(-1) of a 0-dim tensor returns the shape (-1,)",
        raises=RuntimeError,
        strict=False,  # passes once torch has the fix
    )
    def test_ragged_update_at_keeps_ragged_dim_keys_and_two_dims(self):
        # #3528: keys_to_update writes only the selected leaf, and a stack
        # with two ragged dims broadcasts a value that has neither
        ls = lazy_stack(
            [
                TensorDict(
                    a=torch.zeros(n, 2),
                    n=TensorDict(b=torch.zeros(n), batch_size=[n]),
                    batch_size=[n],
                )
                for n in (2, 3, 1)
            ]
        )
        value = TensorDict(
            a=torch.ones(2),
            n=TensorDict(b=torch.ones(()), batch_size=[]),
            batch_size=[],
        )
        ls.update_at_(value, 0, keys_to_update=["a"])
        for i, td in enumerate(ls.tensordicts):
            assert (td["a"] == float(i == 0)).all()
            assert (td["n", "b"] == 0).all()
        ls = lazy_stack(
            [
                TensorDict(a=torch.zeros(1, 2), batch_size=[1, 2]),
                TensorDict(a=torch.zeros(2, 3), batch_size=[2, 3]),
            ]
        )
        assert ls.batch_size == torch.Size([2, -1, -1])
        ls.update_at_(TensorDict(a=torch.tensor(5.0)), slice(None))
        for td in ls.tensordicts:
            assert (td["a"] == 5).all()

    @pytest.mark.parametrize(
        "index,keys_to_update",
        [
            (slice(0, 0), None),
            ([], None),
            (torch.tensor([False, False, False]), None),
            (0, ["b"]),
        ],
    )
    def test_ragged_update_at_keeps_ragged_dim_writes_nothing(
        self, index, keys_to_update
    ):
        # #3528: an empty selection, or a keys_to_update that selects no leaf
        # of the value, returns and writes nothing, as on a stack without a
        # ragged dim
        ls = lazy_stack(
            [TensorDict(a=torch.zeros(n, 2), batch_size=[n]) for n in (2, 3, 1)]
        )
        value = TensorDict(a=torch.ones(2), batch_size=[])
        if keys_to_update is None:
            assert ls.update_at_(value, index) is ls
        else:
            assert ls.update_at_(value, index, keys_to_update=keys_to_update) is ls
        for td in ls.tensordicts:
            assert (td["a"] == 0).all()

    def test_ragged_update_at_keeps_ragged_dim_unchanged(self):
        # #3528: a value that does not fit every selected member keeps the old
        # error and writes nothing
        def make(sizes=((2, 2), (3, 2), (1, 2))):
            return lazy_stack(
                [
                    TensorDict(
                        a=torch.zeros(n, f),
                        n=TensorDict(b=torch.zeros(n), batch_size=[n]),
                        batch_size=[n],
                    )
                    for n, f in sizes
                ]
            )

        def value(a, b=()):
            return TensorDict(
                a=torch.ones(a),
                n=TensorDict(b=torch.ones(b), batch_size=[]),
                batch_size=[],
            )

        for ls, val, index in (
            (make(), value(5), 0),
            (make(), value(2, 5), 0),
            (make(((2, 2), (3, 2), (1, 3))), value(2), slice(None)),
            (make(((2, 2), (3, 2), (1, 3))), value(2), [0, 2]),
            (make(), value(2).to(torch.float64), 0),
        ):
            before = ls.clone()
            with pytest.raises(RuntimeError, match="expanded size of the tensor"):
                ls.update_at_(val, index)
            assert (ls == before).all()

    # #3821: ls[i, a:b] = value raised ValueError on a ragged lazy stack
    @staticmethod
    def _ragged_setitem_stack(non_tensor=False):
        return lazy_stack(
            [
                TensorDict(
                    a=torch.zeros(k, 1),
                    n=TensorDict(b=torch.zeros(k), batch_size=[k]),
                    **({"s": NonTensorData("z", batch_size=[k])} if non_tensor else {}),
                    batch_size=[k],
                )
                for k in (2, 3, 1)
            ]
        )

    @staticmethod
    def _ragged_setitem_state(ls):
        return [
            {
                key: (type(leaf).__name__, leaf.tolist())
                for key, leaf in td.items(True, True, is_leaf=is_leaf_nontensor)
            }
            for td in ls.tensordicts
        ]

    @pytest.mark.parametrize(
        "index,value,members,non_tensor",
        [
            (
                (1, slice(0, 1)),
                lambda: TensorDict(a=torch.ones(1, 1), batch_size=[1]),
                {1: (slice(0, 1),)},
                False,
            ),
            (
                (1, slice(0, 3)),
                lambda: TensorDict(
                    a=torch.ones(3, 1),
                    n=TensorDict(b=torch.ones(3), batch_size=[3]),
                    batch_size=[3],
                ),
                {1: (slice(0, 3),)},
                False,
            ),
            (
                (slice(None), slice(0, 1)),
                lambda: TensorDict(a=torch.ones(1, 1), batch_size=[1]),
                {0: (slice(0, 1),), 1: (slice(0, 1),), 2: (slice(0, 1),)},
                False,
            ),
            (
                (1, slice(0, 1)),
                lambda: TensorDict(
                    a=torch.ones(1, 1), x=torch.ones(1, 4), batch_size=[1]
                ),
                {1: (slice(0, 1),)},
                False,
            ),
            (
                (slice(0, 2), slice(1, 2)),
                lambda: TensorDict(
                    a=torch.ones(1, 1),
                    n=TensorDict(c=torch.ones(1), batch_size=[1]),
                    batch_size=[1],
                ),
                {0: (slice(1, 2),), 1: (slice(1, 2),)},
                False,
            ),
            (
                (1, slice(0, 1)),
                lambda: TensorDict(
                    a=torch.ones(1, 1),
                    s=NonTensorData("x", batch_size=[1]),
                    batch_size=[1],
                ),
                {1: (slice(0, 1),)},
                True,
            ),
        ],
    )
    def test_ragged_setitem_slice_ragged_dim(self, index, value, members, non_tensor):
        # writes what ls.tensordicts[i][rest] = value writes, in place
        ls = self._ragged_setitem_stack(non_tensor)
        ptrs = [td["a"].data_ptr() for td in ls.tensordicts]
        ls[index] = value()
        expected = self._ragged_setitem_stack(non_tensor)
        for member, rest in members.items():
            expected.tensordicts[member][rest] = value()
        assert self._ragged_setitem_state(ls) == self._ragged_setitem_state(expected)
        assert self._ragged_setitem_state(ls) != self._ragged_setitem_state(
            self._ragged_setitem_stack(non_tensor)
        )
        assert [td["a"].data_ptr() for td in ls.tensordicts] == ptrs

    def test_ragged_setitem_slice_ragged_dim_tensorclass(self):
        ls = lazy_stack(
            [_NestedGetTC(a=torch.zeros(k, 1), batch_size=[k]) for k in (2, 3, 1)]
        )
        ls[1, 0:1] = _NestedGetTC(a=torch.ones(1, 1), batch_size=[1])
        ls[0:2, 1:2] = _NestedGetTC(a=torch.full((1, 1), 2.0), batch_size=[1])
        assert [ls[i].a.flatten().tolist() for i in range(3)] == [
            [0.0, 2.0],
            [1.0, 2.0, 0.0],
            [0.0],
        ]

    def test_ragged_setitem_slice_ragged_dim_unchanged(self):
        # a value that does not fit keeps the error, and nothing is written
        def value(*bs, b=(), **kwargs):
            return TensorDict(
                a=torch.ones(*bs, 1),
                n=TensorDict(b=torch.ones(*bs, *b), batch_size=bs),
                **kwargs,
                batch_size=bs,
            )

        nt = {"s": NonTensorData("x", batch_size=[1])}
        for index, val, non_tensor, lock in (
            # a nested leaf of the wrong shape, after a leaf that fits
            ((1, slice(0, 1)), value(1, b=(7,)), False, False),
            ((slice(None), slice(0, 1)), value(1, b=(7,)), False, False),
            # the last member has one row only
            ((slice(None), slice(0, 2)), value(2), False, False),
            # a dict, which a stack without a ragged dim converts first
            ((slice(None), slice(0, 1)), {"a": torch.ones(1, 1)}, False, False),
            ((1, slice(0, 2)), {"a": torch.ones(2, 1)}, False, False),
            (
                (1, slice(0, 1)),
                {"a": torch.ones(1, 1), "n": {"b": torch.ones(1, 7)}},
                False,
                False,
            ),
            (
                (1, slice(0, 2)),
                {"n": {"b": np.ones(2, dtype=np.float32)}},
                False,
                False,
            ),
            # a non-tensor leaf in a value that would be expanded
            ((slice(None), slice(0, 1)), value(1, **nt), True, False),
            # a locked stack
            ((1, slice(0, 1)), value(1, x=torch.ones(1)), False, True),
        ):
            ls = self._ragged_setitem_stack(non_tensor)
            if lock:
                ls.lock_()
            before = self._ragged_setitem_state(ls)
            with pytest.raises(ValueError, match="length should not be negative"):
                ls[index] = val
            assert self._ragged_setitem_state(ls) == before
        # an UnbatchedTensor leaf, new to the member or over one it holds
        for index, rows, member_u in (
            ((1, slice(None)), 3, False),
            ((1, slice(0, 2)), 2, False),
            ((1, slice(None)), 3, True),
        ):
            ls = self._ragged_setitem_stack()
            if member_u:
                ls.tensordicts[1]["u"] = UnbatchedTensor(torch.zeros(4))
            before = self._ragged_setitem_state(ls)
            with pytest.raises(ValueError, match="length should not be negative"):
                ls[index] = TensorDict(
                    a=torch.ones(rows, 1),
                    u=UnbatchedTensor(torch.ones(4)),
                    batch_size=[rows],
                )
            assert self._ragged_setitem_state(ls) == before

    def test_ragged_setitem_slice_ragged_dim_member_error(self):
        # a destination leaf that requires grad keeps the error after writing
        # what ls.tensordicts[1][0:1] = value writes before it raises
        def value():
            return TensorDict(
                a=torch.ones(1, 1),
                n=TensorDict(b=torch.ones(1), batch_size=[1]),
                batch_size=[1],
            )

        ls = self._ragged_setitem_stack()
        expected = self._ragged_setitem_stack()
        ls.tensordicts[1]["n", "b"].requires_grad_()
        expected.tensordicts[1]["n", "b"].requires_grad_()
        with pytest.raises(ValueError, match="length should not be negative"):
            ls[1, 0:1] = value()
        with pytest.raises(RuntimeError):
            expected.tensordicts[1][0:1] = value()
        assert self._ragged_setitem_state(ls) == self._ragged_setitem_state(expected)
        assert self._ragged_setitem_state(ls) != self._ragged_setitem_state(
            self._ragged_setitem_stack()
        )

    def test_ragged_setitem_slice_ragged_dim_whole_member(self):
        # a whole member keeps the error, and nothing is written
        def stack():
            ls = self._ragged_setitem_stack(non_tensor=True)
            ls.tensordicts[1]["a"] = TensorDict(q=torch.zeros(3), batch_size=[3])
            return ls

        for value in (
            TensorDict(n=TensorDict(b=torch.ones(3), batch_size=[3]), batch_size=[3]),
            # a tensor over a sub-tensordict
            {"n": torch.ones(3)},
            TensorDict(n=torch.ones(3), batch_size=[3]),
            # a NonTensorData over a NonTensorData, and over a sub-tensordict
            TensorDict(s=NonTensorData("x", batch_size=[3]), batch_size=[3]),
            TensorDict(a=NonTensorData("w", batch_size=[3]), batch_size=[3]),
        ):
            ls = stack()
            with pytest.raises(ValueError, match="length should not be negative"):
                ls[1, :] = value
            assert self._ragged_setitem_state(ls) == self._ragged_setitem_state(stack())
        # a slice of the member fills the sub-tensordict, as the member does
        ls = stack()
        ls[1, 0:2] = TensorDict(n=torch.ones(2), batch_size=[2])
        expected = stack()
        expected.tensordicts[1][0:2] = TensorDict(n=torch.ones(2), batch_size=[2])
        assert self._ragged_setitem_state(ls) == self._ragged_setitem_state(expected)
        assert self._ragged_setitem_state(ls) != self._ragged_setitem_state(stack())

    def test_to_dict_state_dict_exclusive_keys_raise(self):
        # to_dict and state_dict would silently drop the keys that are not in
        # every member, so they raise
        match = "cannot complete when there are exclusive keys"
        td = lazy_stack(
            [
                TensorDict(a=torch.zeros(()), b=torch.ones(())),
                TensorDict(a=torch.zeros(()), c=torch.ones(())),
            ]
        )
        nested = lazy_stack(
            [
                TensorDict(a=torch.zeros(()), n=TensorDict(x=torch.zeros(()))),
                TensorDict(a=torch.zeros(()), n=TensorDict(y=torch.ones(()))),
            ]
        )
        for data in (td, nested, TensorDict(s=nested)):
            for call in (data.to_dict, data.state_dict):
                with pytest.raises(RuntimeError, match=match):
                    call()
        # with tolist_first, the members of a nested stack are listed one by
        # one, so only exclusive keys at the top level are lost
        with pytest.raises(RuntimeError, match=match):
            td.to_dict(tolist_first=True)
        result = nested.to_dict(tolist_first=True)
        assert list(result) == ["a", "n"]
        assert (result["a"] == torch.zeros(2)).all()
        assert result["n"] == [{"x": torch.zeros(())}, {"y": torch.ones(())}]
        assert TensorDict(s=nested).to_dict(tolist_first=True) == {
            "s": [
                {"a": torch.zeros(()), "n": {"x": torch.zeros(())}},
                {"a": torch.zeros(()), "n": {"y": torch.ones(())}},
            ]
        }
        same_keys = lazy_stack(
            [TensorDict(a=torch.zeros(())), TensorDict(a=torch.ones(()))]
        )
        assert (same_keys.to_dict()["a"] == torch.tensor([0.0, 1.0])).all()
        assert list(same_keys.state_dict()) == ["a"]

    @set_printoptions(compact=False)
    def test_repr_exact(self):
        td = lazy_stack(
            [
                TensorDict(a=torch.zeros(3), b=torch.zeros(3, 2), batch_size=[3]),
                TensorDict(a=torch.ones(3), batch_size=[3]),
            ],
            1,
        )
        assert repr(td) == (
            "LazyStackedTensorDict(\n"
            "    fields={\n"
            "        a: Tensor(shape=torch.Size([3, 2]), device=cpu, "
            "dtype=torch.float32, is_shared=False)},\n"
            "    exclusive_fields={\n"
            "        0 ->\n"
            "            b: Tensor(shape=torch.Size([3, 2]), device=cpu, "
            "dtype=torch.float32, is_shared=False)},\n"
            "    batch_size=torch.Size([3, 2]),\n"
            "    device=None,\n"
            "    is_shared=False,\n"
            "    stack_dim=1)"
        )

    @set_printoptions(compact=False)
    def test_repr_does_not_stack(self):
        # Printing reads the entries' shapes and dtypes from the members.
        td = lazy_stack(
            [
                lazy_stack(
                    [
                        TensorDict(
                            a=torch.zeros(3, 2),
                            b=torch.zeros(3, i + 1),
                            n=TensorDict(c=torch.zeros(3), batch_size=[3]),
                            batch_size=[3],
                        )
                        for i in range(2)
                    ],
                    1,
                )
                for _ in range(2)
            ]
        )
        stack = torch.stack
        calls = []

        def counting_stack(tensors, *args, **kwargs):
            calls.append(len(tensors))
            return stack(tensors, *args, **kwargs)

        with mock.patch.object(torch, "stack", counting_stack):
            text = repr(td)
        assert calls == []
        assert (
            "a: Tensor(shape=torch.Size([2, 3, 2, 2]), device=cpu, "
            "dtype=torch.float32, is_shared=False)" in text
        )
        assert "b: Tensor(shape=torch.Size([2, 3, 2, -1])" in text
        assert "c: Tensor(shape=torch.Size([2, 3, 2])," in text

    @set_printoptions(compact=False)
    def test_repr_promoted_dtype(self):
        # The dtype is the one that td[key] has: torch.stack promotes it.
        td = lazy_stack(
            [
                TensorDict(a=torch.zeros(3)),
                TensorDict(a=torch.zeros(3, dtype=torch.float64)),
            ]
        )
        assert td["a"].dtype == torch.float64
        assert (
            "a: Tensor(shape=torch.Size([2, 3]), device=cpu, "
            "dtype=torch.float64, is_shared=False)" in repr(td)
        )

    def test_to_keeps_nested_tensorclass(self):
        class MC(TensorClass):
            x: torch.Tensor

        td = lazy_stack(
            [
                TensorDict(tc=MC(x=torch.zeros(3), batch_size=[3]), batch_size=[3])
                for _ in range(2)
            ]
        )
        out = td.to(torch.float64)
        assert type(out) is LazyStackedTensorDict
        assert type(out.tensordicts[0]["tc"]) is MC
        assert type(out["tc"]) is MC
        assert out["tc"].x.dtype == torch.float64
        # to_tensordict converts every tensorclass to a TensorDict
        dense = td.to_tensordict()
        assert type(dense) is TensorDict
        assert type(dense["tc"]) is TensorDict

    def test_all_keys(self):
        td = TensorDict({"a": torch.zeros(1)}, [])
        td2 = TensorDict({"a": torch.zeros(2)}, [])
        stack = LazyStackedTensorDict.lazy_stack([td, td2])
        assert set(stack.keys(True, True)) == {"a"}

    @pytest.mark.parametrize("include_nested", [False, True])
    @pytest.mark.parametrize("leaves_only", [False, True])
    def test_keys_len(self, include_nested, leaves_only):
        td = TensorDict(
            a=torch.zeros(3),
            nested=TensorDict(b=torch.zeros(3), c=torch.zeros(3), batch_size=[3]),
            batch_size=[3],
        )
        stack = lazy_stack([td[0], td[1]])
        keys = stack.keys(include_nested, leaves_only)
        assert len(keys) == len(list(keys))
        assert len(keys) == len(td.keys(include_nested, leaves_only))

    @pytest.mark.parametrize("include_nested", [False, True])
    @pytest.mark.parametrize("leaves_only", [False, True])
    def test_keys_heterogeneous_nested(self, include_nested, leaves_only):
        # A sub-tensordict that only one member has is not a key of the stack
        td0 = TensorDict(
            a=torch.zeros(3),
            nested0=TensorDict(b=torch.zeros(3, 1), batch_size=[3]),
            batch_size=[3],
        )
        td1 = TensorDict(
            a=torch.zeros(3),
            nested1=TensorDict(c=torch.zeros(3, 2), batch_size=[3]),
            batch_size=[3],
        )
        stack = lazy_stack([td0, td1])
        keys = stack.keys(include_nested, leaves_only)
        assert list(keys) == ["a"]
        assert len(keys) == 1
        assert len(list(stack.values(include_nested, leaves_only))) == 1
        assert [key for key, _ in stack.items(include_nested, leaves_only)] == ["a"]

    @pytest.mark.skipif(not _has_h5py, reason="h5py not found")
    @pytest.mark.parametrize("locked", [False, True])
    def test_persistent_keys_do_not_read_data(self, tmp_path, locked):
        td = TensorDict(
            {"a.b": torch.zeros(3), "a": {"c": torch.ones(3)}, "e": torch.ones(3)}, [3]
        )
        members = [
            PersistentTensorDict.from_dict(td, filename=tmp_path / f"keys-{i}.h5")
            for i in range(2)
        ]
        try:
            stack = lazy_stack(members)
            if locked:
                stack.lock_()
            backend = type(members[0]._backend)
            with mock.patch.object(
                backend, "read_full", autospec=True, side_effect=backend.read_full
            ) as read:
                assert list(stack.keys(True, True)) == [("a", "c"), "a.b", "e"]
                assert list(stack.keys(True, False)) == [("a", "c"), "a", "a.b", "e"]
                assert list(stack.keys(False, True)) == ["a.b", "e"]
                assert stack.entry_class("e") is torch.Tensor
                for key in ("missing", ("a", "missing"), ("e", "missing")):
                    assert stack.entry_class(key) is type(None)
            assert read.call_count == 0
        finally:
            for member in members:
                member.close()

    @pytest.mark.skipif(not _has_h5py, reason="h5py not found")
    @pytest.mark.parametrize("composition", ["nested_lazy", "mixed"])
    @pytest.mark.xfail(
        strict=True,
        raises=AssertionError,
        reason="#3209: a lazy stack of lazy stacks of files, or of a file and an "
        "in-memory tensordict, reads datasets to list its nested keys",
    )
    def test_persistent_keys_do_not_read_data_composed(self, tmp_path, composition):
        td = TensorDict({"a": {"c": torch.ones(3)}, "e": torch.ones(3)}, [3])
        members = [
            PersistentTensorDict.from_dict(td, filename=tmp_path / f"keys-{i}.h5")
            for i in range(4)
        ]
        try:
            if composition == "nested_lazy":
                stack = lazy_stack([lazy_stack(members[:2]), lazy_stack(members[2:])])
            else:
                stack = lazy_stack([members[0], td.clone()])
            backend = type(members[0]._backend)
            with mock.patch.object(
                backend, "read_full", autospec=True, side_effect=backend.read_full
            ) as read:
                assert set(stack.keys(True, True)) == {("a", "c"), "e"}
                assert stack.entry_class("e") is torch.Tensor
            assert read.call_count == 0
        finally:
            for member in members:
                member.close()

    @pytest.mark.skipif(not _has_h5py, reason="h5py not found")
    @pytest.mark.parametrize(
        "case",
        [
            "numeric",
            "exclusive",
            "non_tensor",
            "mixed",
            "mixed_reverse",
            "dense_member",
        ],
    )
    @pytest.mark.parametrize("leaves_only", [False, True])
    def test_persistent_keys_match_generic(self, tmp_path, case, leaves_only):
        dense = [
            TensorDict({"a": torch.zeros(3, i + 1), "sub": {"x": torch.ones(3)}}, [3])
            for i in range(2)
        ]
        if case == "exclusive":
            dense[1].del_(("sub", "x"))
        elif case == "non_tensor":
            for td in dense:
                td["label"] = "text"
        elif case in ("mixed", "mixed_reverse"):
            dense[int(case == "mixed_reverse")]["sub"] = torch.ones(3)
        members = [
            PersistentTensorDict.from_dict(td, filename=tmp_path / f"member-{i}.h5")
            for i, td in enumerate(dense)
        ]
        try:
            stack = lazy_stack(
                [members[0], dense[1]] if case == "dense_member" else members
            )
            for predicate in (_default_is_leaf, is_leaf_nontensor, lambda cls: True):

                def listed(view_type, predicate=predicate):
                    calls = []

                    def recorded(cls, predicate=predicate):
                        calls.append(cls)
                        return predicate(cls)

                    try:
                        view = view_type(stack, True, leaves_only, recorded)
                        return list(view), len(view), calls
                    except Exception as err:
                        return type(err), str(err), calls

                assert listed(_LazyStackedTensorDictKeysView) == listed(
                    _TensorDictKeysView
                )
        finally:
            for member in members:
                member.close()

    @pytest.mark.skipif(not _has_h5py, reason="h5py not found")
    def test_persistent_keys_deleted_during_iteration(self, tmp_path):
        td = TensorDict({"a": torch.zeros(3), "z": torch.ones(3)}, [3])
        members = [
            PersistentTensorDict.from_dict(td, filename=tmp_path / f"delete-{i}.h5")
            for i in range(2)
        ]
        try:
            keys = iter(lazy_stack(members).keys(True, True))
            assert next(keys) == "a"
            members[1].del_("z")
            assert list(keys) == []
        finally:
            for member in members:
                member.close()

    @staticmethod
    def _keys_nested_members(case):
        def member(i):
            return TensorDict(
                a=torch.zeros(3, 1 + i),
                nested=TensorDict(
                    b=torch.zeros(3),
                    sub=TensorDict(c=torch.zeros(3, 2 + i), batch_size=[3]),
                    batch_size=[3],
                ),
                batch_size=[3],
            )

        class MC(TensorClass):
            x: torch.Tensor

        tds = [member(0), member(1), member(2)]
        if case == "exclusive":
            tds[0]["nested", "sub", "d"] = torch.zeros(3)
            tds[1]["nested", "other"] = TensorDict(e=torch.zeros(3), batch_size=[3])
        elif case == "non_tensor":
            for i, td in enumerate(tds):
                td["nested", "s"] = "a string" if i else "another string"
        elif case == "tensorclass":
            for td in tds:
                td["nested", "tc"] = MC(x=torch.zeros(3), batch_size=[3])
        elif case == "tensor_and_tensordict":
            tds[1]["nested", "sub"] = torch.zeros(3)
        elif case == "batch_dims_differ":
            tds[1]["nested", "sub"] = TensorDict(c=torch.zeros(3, 2), batch_size=[3, 2])
        elif case == "devices_differ":
            tds[1]["nested", "sub"] = TensorDict(
                c=torch.zeros(3), batch_size=[3], device="cpu"
            )
        elif case == "lazy_stack_entry":
            for td in tds:
                td["nested", "ls"] = lazy_stack([member(0), member(1)], 1)
        elif case == "locked_entries":
            for td in tds:
                td["nested"].lock_()
        elif case == "locked":
            for td in tds:
                td.lock_()
        elif case == "list_entries":
            # Not stored by the public API
            for td in tds:
                td["nested"]._tensordict["lst"] = [torch.zeros(3)]
        return tds

    @pytest.mark.parametrize(
        "case",
        [
            "tensordicts",
            "exclusive",
            "non_tensor",
            "tensorclass",
            "tensor_and_tensordict",
            "batch_dims_differ",
            "devices_differ",
            "lazy_stack_entry",
            "locked_entries",
            "locked",
            "list_entries",
        ],
    )
    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize("leaves_only", [False, True])
    @pytest.mark.parametrize(
        "is_leaf",
        [None, is_leaf_nontensor, lambda cls: True],
        ids=["default", "nontensor", "all"],
    )
    def test_keys_nested_members(self, case, stack_dim, leaves_only, is_leaf):
        # The nested keys view of a lazy stack of TensorDict instances reads the
        # entries of the members. It must list what _TensorDictKeysView lists
        # by building the lazy stack of every sub-tensordict, raise the same
        # errors and call is_leaf with the same classes.
        stack = lazy_stack(self._keys_nested_members(case), stack_dim)

        def listed(view_type):
            calls = []

            def recorded_is_leaf(cls):
                calls.append(cls)
                return (is_leaf or _default_is_leaf)(cls)

            view = view_type(stack, True, leaves_only, recorded_is_leaf)
            try:
                return list(view), len(view), calls
            except Exception as err:
                return type(err), str(err), calls

        assert listed(_LazyStackedTensorDictKeysView) == listed(_TensorDictKeysView)

    @pytest.mark.parametrize(
        "change", ["delete_first", "delete_second", "replace", "add"]
    )
    def test_keys_nested_members_changed_while_listed(self, change):
        # The keys view lists the entries that the members have when it gets
        # to them, as _TensorDictKeysView does.
        def listed(view_type):
            tds = self._keys_nested_members("non_tensor")
            stack = lazy_stack(tds)
            keys = []
            try:
                for key in view_type(stack, True, False):
                    keys.append(key)
                    if key != ("nested", "b"):
                        continue
                    if change == "delete_first":
                        del tds[0]["nested", "s"]
                    elif change == "delete_second":
                        del tds[1]["nested", "sub"]
                    for td in tds:
                        if change == "replace":
                            td["nested", "sub"] = TensorDict(
                                z=torch.zeros(3), batch_size=[3]
                            )
                        elif change == "add":
                            td["nested", "new"] = torch.zeros(3)
            except Exception as err:
                return keys, type(err), str(err)
            return keys

        assert listed(_LazyStackedTensorDictKeysView) == listed(_TensorDictKeysView)

    def test_keys_nested_members_relocked(self):
        # A lazy stack whose members are locked caches its sub-tensordicts
        # when _TensorDictKeysView lists them. After the members are changed
        # while unlocked, the keys view lists the cached ones, as
        # _TensorDictKeysView does.
        tds = self._keys_nested_members("tensordicts")
        stack = lazy_stack([td.lock_() for td in tds])
        list(_TensorDictKeysView(stack, True, False))
        for td in tds:
            td.unlock_()
            td["nested", "new"] = torch.zeros(3)
            td.lock_()
        expected = list(_TensorDictKeysView(stack, True, False))
        assert list(stack.keys(True)) == expected

    @pytest.mark.parametrize("content_first", [True, False])
    def test_unlock_member_held_by_member(self, content_first):
        # #3889: unlock_() of a stack raised "part of a locked graph" when
        # one member also holds another, although the same call unlocks both
        content = TensorDict(x=torch.zeros(3))
        holder = TensorDict(c=content)
        stack = lazy_stack([content, holder] if content_first else [holder, content])
        stack.lock_()
        assert stack.unlock_() is stack
        assert not stack.is_locked
        assert not content.is_locked
        assert not holder.is_locked
        stack.set("y", torch.ones(2, 3))
        with stack.lock_():
            assert content.is_locked and holder.is_locked
        # another locked tensordict that holds the content still blocks it
        other = TensorDict(c=content)
        stack.lock_()
        other.lock_()
        with pytest.raises(RuntimeError, match="part of a locked graph"):
            stack.unlock_()
        assert stack.is_locked and content.is_locked and holder.is_locked

    @pytest.mark.parametrize("first", ["params", "content"])
    def test_unlock_non_tensor_stack_member_no_warning(self, first):
        # #3889: the check that lets these stacks unlock walked the
        # NonTensorData of a NonTensorStack entry through the tensorclass
        # fallback, which warned on every unlock_()
        content = TensorDict(x=torch.zeros(3))
        if first == "params":
            stack = lazy_stack(
                [
                    TensorDictParams(content, no_convert="skip"),
                    TensorDict(x=torch.zeros(3), s=NonTensorStack("u", "v")),
                ]
            )
        else:
            stack = lazy_stack(
                [
                    content,
                    TensorDict(c=content, x=torch.zeros(3), s=NonTensorStack("u", "v")),
                ]
            )
        stack.lock_()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert stack.unlock_() is stack
        assert not stack.is_locked
        assert not any(td.is_locked for td in stack.tensordicts)

    @pytest.mark.parametrize("include_nested", [False, True])
    def test_non_tensor_items_listed_keys(self, include_nested):
        # non_tensor_items() gives the non-tensor entries of the keys that the
        # stack lists, which none of these stacks has (#2705)
        stacks = [
            NonTensorStack("a", "b"),
            lazy_stack(
                [TensorDict(s=NonTensorData("x")), TensorDict(t=NonTensorData("y"))]
            ),
            lazy_stack(
                [
                    TensorDict(s=NonTensorData("x"), a=torch.zeros(())),
                    TensorDict(a=torch.ones(())),
                ]
            ),
            lazy_stack(
                [
                    TensorDict(n=TensorDict(s=NonTensorData("x"))),
                    TensorDict(n=TensorDict(t=NonTensorData("y"))),
                ]
            ),
        ]
        for stack in stacks:
            assert stack.non_tensor_items(include_nested=include_nested) == ()
        # A key that every member holds is stacked
        stack = lazy_stack(
            [
                TensorDict(s=NonTensorData("x"), n=TensorDict(u=NonTensorData("u"))),
                TensorDict(s=NonTensorData("y"), n=TensorDict(u=NonTensorData("v"))),
            ]
        )
        items = stack.non_tensor_items(include_nested=include_nested)
        expected = {"s": ["x", "y"]}
        if include_nested:
            expected["n", "u"] = ["u", "v"]
        assert [key for key, _ in items] == list(expected)
        for (_, val), data in zip(items, expected.values()):
            assert isinstance(val, NonTensorStack)
            assert val.tolist() == data

    @pytest.mark.parametrize("filter_empty", [True, None])
    @pytest.mark.parametrize("num_threads", [0, 2])
    def test_apply_member_without_result(self, filter_empty, num_threads):
        # A member for which fn gives no result becomes an empty member, as
        # with filter_empty=False, when other members give a result (#2136).
        a0 = torch.zeros(3, requires_grad=True)
        a1 = torch.zeros(3, requires_grad=True)
        a0.sum().backward()
        stack = lazy_stack(
            [
                TensorDict(w=a0, batch_size=[3], names=["n"]),
                TensorDict(w=a1, batch_size=[3], names=["n"]),
            ]
        )

        def check(out):
            assert isinstance(out, LazyStackedTensorDict)
            assert out.batch_size == stack.batch_size
            assert out.names == [None, "n"]
            assert (out.tensordicts[0]["w"] == 1).all()
            assert out.tensordicts[1].is_empty()
            assert out.tensordicts[1].batch_size == torch.Size([3])

        # apply() takes no num_threads: _fast_apply runs the threaded path
        if num_threads:
            apply = functools.partial(stack._fast_apply, num_threads=num_threads)
        else:
            apply = stack.apply
        check(apply(lambda x: x.grad, filter_empty=filter_empty))
        check(stack.grad)
        check(TensorDict(s=stack).grad["s"])
        # All members without a result still give None
        assert apply(lambda x: None, filter_empty=True) is None

    def test_apply_returns_self_and_kwargs(self):
        tds = [
            TensorDict(
                a=torch.arange(3.0) + i, n={"b": torch.zeros(3, 2)}, batch_size=[3]
            )
            for i in range(4)
        ]
        stack = lazy_stack(tds)
        dense = stack.to_tensordict()
        # fn returning None: apply_ returns self
        for td in (stack, dense):
            assert td.apply_(lambda x: None) is td
        # batch_size, names and device are accepted and ignored, as by TensorDict
        for kwargs in (
            {"batch_size": [4]},
            {"names": ["x", "y"]},
            {"device": "cpu"},
        ):
            for td in (stack, dense):
                assert td.apply_(lambda x: x + 1, **kwargs) is td
        assert stack.names == dense.names == [None, None]
        torch.testing.assert_close(stack.to_tensordict(), dense)
        for td in (stack, dense):
            assert td.apply_(lambda x: x + 1, propagate_lock=True) is td
        torch.testing.assert_close(stack.to_tensordict(), dense)
        # a fn that changes the shape of the leaves leaves the members unchanged
        before = stack.to_tensordict()
        assert stack.apply_(lambda x: x[..., :1]) is stack
        torch.testing.assert_close(stack.to_tensordict(), before)
        with pytest.raises(RuntimeError, match="batch dimension mismatch"):
            dense.apply_(lambda x: x[..., :1])

    @pytest.mark.parametrize("call", ["apply", "named_apply", "threads"])
    @pytest.mark.parametrize("shape", [(2, 2), (2, 3)])
    def test_apply_out_other_stack_dim(self, shape, call):
        # #2982: out stacked along another dim than self gets the results in
        # the matching entries, and is returned
        dense = TensorDict(
            x=torch.arange(math.prod(shape)).reshape(shape),
            n=TensorDict(y=torch.ones(*shape, 2), batch_size=shape),
            batch_size=shape,
        )
        expected = dense.apply(lambda v: v + 1)

        def run(source, out, fn=lambda v: v + 1, *others, **kwargs):
            if call == "apply":
                return source.apply(fn, *others, out=out, **kwargs)
            if call == "named_apply":
                return source.named_apply(
                    lambda key, *values: fn(*values), *others, out=out, **kwargs
                )
            return source._fast_apply(fn, *others, out=out, num_threads=2, **kwargs)

        source = lazy_stack(dense.unbind(0), 0)
        for out_dim in (0, 1):
            out = lazy_stack(torch.zeros_like(dense).unbind(out_dim), out_dim)
            members = list(out.tensordicts)
            result = run(source, out)
            assert out.stack_dim == out_dim
            assert out.tensordicts == members
            torch.testing.assert_close(out.to_tensordict(), expected)
            torch.testing.assert_close(result.to_tensordict(), expected)
            if out_dim == 0:
                # the same stack dim: a new stack of the members of out
                assert result is not out
                assert result.tensordicts == members
            else:
                assert result is out
        # out=self
        source = lazy_stack(dense.clone().unbind(0), 0)
        assert run(source, source).tensordicts == source.tensordicts
        torch.testing.assert_close(source.to_tensordict(), expected)
        if call == "threads":
            return
        source = lazy_stack(dense.unbind(0), 0)
        out = lazy_stack(torch.zeros_like(dense).unbind(1), 1)
        # others, names and batch_size
        assert run(source, out, lambda v, w: v + w, source) is out
        torch.testing.assert_close(out.to_tensordict(), dense * 2)
        assert run(source, out, names=["a", "b"]) is out
        assert out.names == ["a", "b"]
        torch.testing.assert_close(out.to_tensordict(), expected.refine_names("a", "b"))
        out = lazy_stack(torch.zeros_like(dense).unbind(1), 1)
        assert run(source, out, batch_size=shape) is out
        torch.testing.assert_close(out.to_tensordict(), expected)
        # fn returns None everywhere: out is returned unchanged
        out = lazy_stack(torch.zeros_like(dense).unbind(1), 1)
        for filter_empty in (None, True):
            assert run(source, out, lambda v: None, filter_empty=filter_empty) is out
            assert (out.to_tensordict() == 0).all()
        if call == "apply":
            assert source.apply(lambda v: v + 1, out=out, call_on_nested=True) is out
            torch.testing.assert_close(out.to_tensordict(), expected)
        # inplace=True writes into self, as without out
        out = lazy_stack(torch.zeros_like(dense).unbind(1), 1)
        source = lazy_stack(dense.clone().unbind(0), 0)
        assert source.apply(lambda v: v.add_(1), out=out, inplace=True) is source
        torch.testing.assert_close(source.to_tensordict(), expected)
        assert (out.to_tensordict() == 0).all()
        # a dense out still raises
        with pytest.raises(ValueError, match="out must be a LazyStackedTensorDict"):
            run(source, dense.clone())

    @pytest.mark.parametrize(
        "kind", ["nested_source", "nested_out", "tensorclass", "typed", "h5"]
    )
    def test_apply_out_other_stack_dim_members(self, kind, tmp_path):
        # #2982: with members of other types, nested lazy stacks included
        if kind == "h5" and not _has_h5py:
            pytest.skip("h5py not found.")

        class MC(TensorClass):
            x: torch.Tensor

        class Typed(TypedTensorDict):
            x: torch.Tensor

        dense = TensorDict(x=torch.arange(24).reshape(2, 3, 4), batch_size=[2, 3, 4])
        if kind == "tensorclass":
            dense = TensorDict(c=MC.from_tensordict(dense), batch_size=[2, 3, 4])
        expected = dense.apply(lambda v: v + 1)

        def members(td, dim):
            members = td.unbind(dim)
            if kind == "typed":
                return [Typed.from_tensordict(member) for member in members]
            if kind == "h5":
                return [
                    PersistentTensorDict.from_dict(
                        member, filename=tmp_path / f"{dim}-{i}.h5"
                    )
                    for i, member in enumerate(members)
                ]
            return members

        def nested(td, dim, inner_dim):
            return lazy_stack(
                [lazy_stack(m.unbind(inner_dim), inner_dim) for m in td.unbind(dim)],
                dim,
            )

        source = lazy_stack(members(dense, 0), 0)
        out = lazy_stack(members(torch.zeros_like(dense), 2), 2)
        if kind == "nested_source":
            source = nested(dense, 0, 0)
        elif kind == "nested_out":
            out = nested(torch.zeros_like(dense), 2, 0)
        types = [type(member) for member in out.tensordicts]
        assert source.apply(lambda v: v + 1, out=out) is out
        assert [type(member) for member in out.tensordicts] == types
        key = ("c", "x") if kind == "tensorclass" else "x"
        torch.testing.assert_close(out[key], expected[key])
        if kind == "tensorclass":
            assert isinstance(out["c"], MC)

    @pytest.mark.parametrize("stack_dim,vmap_dim", [(1, 0), (2, 0), (0, 1), (2, 1)])
    def test_apply_out_other_stack_dim_vmap(self, stack_dim, vmap_dim):
        # #2982: under vmap, with out stacked along another dim than self
        dense = TensorDict(x=torch.arange(12).reshape(2, 2, 3), batch_size=[2, 2, 3])
        source = lazy_stack(dense.unbind(stack_dim), stack_dim)
        for out_dim in {0, 1, 2} - {stack_dim, vmap_dim}:
            out = lazy_stack(torch.zeros_like(dense).unbind(out_dim), out_dim)
            result = torch.vmap(
                lambda td, out: td.apply(lambda v: v + 1, out=out),
                in_dims=vmap_dim,
                out_dims=vmap_dim,
            )(source, out)
            torch.testing.assert_close(result.to_tensordict(), dense + 1)

    @staticmethod
    def _inplace_stack(kind):
        def member(i, n=3):
            return TensorDict(
                a=torch.full((n,), float(i)), n=TensorDict(b=torch.arange(2) + i)
            )

        if kind == "tensorclass":
            return lazy_stack(
                [_NestedGetTC(a=torch.zeros(3)), _NestedGetTC(a=torch.ones(3))]
            )
        if kind == "ragged":
            return lazy_stack([member(0), member(1, 4)])
        if kind == "nested_stack":
            return lazy_stack(
                [
                    lazy_stack([member(0), member(1)]),
                    lazy_stack([member(2), member(3)]),
                ]
            )
        if kind == "dim1":
            return lazy_stack(
                [
                    TensorDict(a=torch.zeros(2, 3), batch_size=[2]),
                    TensorDict(a=torch.ones(2, 3), batch_size=[2]),
                ],
                1,
            )
        return lazy_stack([member(0), member(1)])

    @classmethod
    def _inplace_leaves(cls, td):
        # The tensors that the members hold, in order, without stacking them
        if is_tensorclass(td):
            td = td._tensordict
        if isinstance(td, LazyStackedTensorDict):
            return [
                leaf
                for member in td.tensordicts
                for leaf in cls._inplace_leaves(member)
            ]
        return list(td.values(True, True))

    @pytest.mark.parametrize("num_threads", [None, 2])
    @pytest.mark.parametrize("target", ["meta", "cpu", torch.float64])
    @pytest.mark.parametrize(
        "kind", ["tensordict", "tensorclass", "ragged", "nested_stack", "dim1"]
    )
    def test_to_inplace_lazy_stack_returns_self(self, kind, target, num_threads):
        # #3702: to(device or dtype, inplace=True) on a lazy stack cast the
        # stack and returned a new stack of its members. The stacks have no
        # device, so "cpu" is a change of device too.
        stack = self._inplace_stack(kind)
        expected = self._inplace_leaves(
            self._inplace_stack(kind).to(target, num_threads=num_threads)
        )
        inner = stack._tensordict if is_tensorclass(stack) else stack
        members = list(inner.tensordicts)
        result = stack.to(target, inplace=True, num_threads=num_threads)
        assert result is stack
        assert all(a is b for a, b in zip(inner.tensordicts, members, strict=True))
        assert not stack.is_locked
        assert not stack.is_consolidated()
        device = None if target is torch.float64 else torch.device(target)
        assert stack.device == device
        for leaf, value in zip(self._inplace_leaves(stack), expected, strict=True):
            assert leaf.device == value.device
            assert leaf.dtype == value.dtype
            assert leaf.shape == value.shape
            if target != "meta":
                assert (leaf == value).all()

    def test_inplace_lazy_stack_unchanged_calls(self):
        # #3702: the calls that the fix leaves as they were
        def calls(stack, **kwargs):
            return (
                lambda: stack.to("meta", **kwargs),
                lambda: stack.to(torch.float64, **kwargs),
            )

        def check_unchanged(stack):
            assert not stack.is_consolidated()
            assert stack.device is None
            leaves = self._inplace_leaves(stack)
            expected = self._inplace_leaves(self._inplace_stack("tensordict"))
            for leaf, value in zip(leaves, expected, strict=True):
                assert leaf.dtype == value.dtype
                assert (leaf == value).all()

        # Without inplace: a new stack, and the stack is left as it was
        stack = self._inplace_stack("tensordict")
        assert stack.consolidate() is not stack
        for call in calls(stack):
            assert call() is not stack
        check_unchanged(stack)
        assert not stack.is_locked
        # A locked stack keeps raising, and is left as it was
        stack.lock_()
        for call in calls(stack, inplace=True):
            with pytest.raises(RuntimeError, match="Cannot modify locked TensorDict"):
                call()
        check_unchanged(stack)
        assert stack.is_locked
        # A batch size keeps raising
        stack = self._inplace_stack("tensordict")
        with pytest.raises(TypeError, match="Cannot pass batch-size"):
            stack.to("meta", batch_size=[2], inplace=True)
        check_unchanged(stack)
        # A consolidated stack is returned itself, as before
        consolidated = stack.consolidate()
        assert consolidated.to("meta", inplace=True) is consolidated
        assert consolidated.is_consolidated()
        assert consolidated.is_locked
        # So is a TensorDict that holds a lazy stack
        td = TensorDict(s=self._inplace_stack("tensordict"), batch_size=[2])
        assert td.to(torch.float64, inplace=True) is td
        assert td.consolidate(inplace=True) is td
        assert td.is_consolidated()
        # apply(fn, out=target) writes into the members of target and returns
        # a new stack of them: see test_apply_out_other_stack_dim
        stack = self._inplace_stack("tensordict")
        target = self._inplace_stack("tensordict")
        result = stack.apply(lambda x: x + 1, out=target)
        assert result is not target
        assert all(
            a is b for a, b in zip(result.tensordicts, target.tensordicts, strict=True)
        )
        assert (target["a"] == torch.tensor([[1.0], [2.0]])).all()

    @pytest.mark.parametrize("heterogeneous", [False, True])
    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_detach_members(self, heterogeneous, stack_dim):
        w = torch.ones(3, requires_grad=True)
        tds = [
            TensorDict(
                a=w * 2,
                n={"b": w[:, None].expand(3, 2 + heterogeneous * i) * 3},
                batch_size=[3],
            )
            for i in range(4)
        ]
        stack = lazy_stack(tds, stack_dim)
        assert stack.detach_() is stack
        for td in tds:
            for value in td.values(True, True):
                assert not value.requires_grad
        assert not stack["a"].requires_grad

    @pytest.mark.parametrize("stack_dim", range(4))
    def test_transpose_matches_dense(self, stack_dim):
        dense = TensorDict(a=torch.randn(2, 3, 4, 5, 6), batch_size=[2, 3, 4, 5])
        stack = lazy_stack(list(dense.unbind(stack_dim)), stack_dim)
        for dim0 in range(4):
            for dim1 in range(dim0 + 1, 4):
                torch.testing.assert_close(
                    stack.transpose(dim0, dim1).to_tensordict(),
                    dense.transpose(dim0, dim1),
                )

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize("mask_dims", [2, 1, 0])
    def test_masked_fill_mask_shapes(self, stack_dim, mask_dims):
        # a mask aligned with the leading batch dims, as in TensorDict
        td = TensorDict(
            a=torch.zeros(4, 3, 5), n={"b": torch.zeros(4, 3)}, batch_size=[4, 3]
        )
        stack = lazy_stack(list(td.unbind(stack_dim)), stack_dim)
        mask = (torch.arange(12).view(4, 3) % 3 == 0)[
            (Ellipsis,) + (0,) * (2 - mask_dims)
        ]
        assert stack.masked_fill_(mask, 1.0) is stack
        torch.testing.assert_close(stack.to_tensordict(), td.masked_fill_(mask, 1.0))

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize("index", [(), slice(1, None)])
    def test_masked_fill_params(self, stack_dim, index):
        # Out-of-place masked_fill leaves the parameters untouched, as on a
        # single TensorDictParams (#2779)
        params = [
            TensorDictParams(
                TensorDict(a=torch.ones(3, 2), n={"b": torch.ones(3)}, batch_size=[3])
            )
            for _ in range(3)
        ]
        stack = lazy_stack(params, stack_dim)[index]
        mask = torch.arange(stack.numel()).view(stack.shape) % 2 == 0
        result = stack.masked_fill(mask, 0.0)
        assert isinstance(result, LazyStackedTensorDict)
        for p in params:
            assert all((value == 1).all() for value in p.values(True, True))
        expected = lazy_stack(
            [
                td.masked_fill(m, 0.0)
                for td, m in zip(stack.tensordicts, mask.unbind(stack_dim))
            ],
            stack_dim,
        )
        assert_allclose_td(result, expected)
        assert result["a"].requires_grad

    @pytest.mark.parametrize("ragged", [False, True])
    def test_arithmetic_ops(self, ragged):
        td0 = LazyStackedTensorDict(
            *[
                LazyStackedTensorDict(
                    *[
                        TensorDict(
                            {
                                "a": torch.zeros(
                                    (
                                        2,
                                        (_i + 2 if ragged else 4),
                                        3,
                                    )
                                ),
                                ("b", "c"): torch.zeros(2),
                            },
                            [2],
                        )
                        for _i in range(3)
                    ],
                    stack_dim=1,
                )
            ],
            stack_dim=0,
        )
        td1 = td0.clone()
        assert (td1 + 1 == td1.apply(lambda x: x + 1)).all()
        td1 += 1
        assert (td1 == td0.apply(lambda x: x + 1)).all()
        assert ((td0 + td1) == td0.apply(lambda x: x + 1)).all()
        assert (td0 * td1 == 0).all()
        assert ((td1 * 0) == 0).all()
        if ragged:
            # This doesn't work because tensors can't be reduced to a single value
            # as they're not contiguous
            with pytest.raises(
                RuntimeError, match="Failed to stack tensors within a tensordict"
            ):
                td1.norm()
        else:
            td1.norm()

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_arithmetic_ops_broadcast_tensor(self, stack_dim):
        # A tensor with the batch dims is split along the stack dim, as the
        # members' leaves lack it (#2365)
        dense = TensorDict(
            a=torch.arange(24.0).view(2, 3, 4),
            b=torch.arange(6.0).view(2, 3),
            batch_size=[2, 3],
        )
        for other in (torch.arange(6.0).view(2, 3), torch.arange(3.0)):
            lazy = lazy_stack(list(dense.clone().unbind(stack_dim)), stack_dim)
            for op in ("add", "mul", "sub", "rsub"):
                result = getattr(lazy, op)(other)
                assert isinstance(result, LazyStackedTensorDict)
                assert result.stack_dim == stack_dim
                assert (result == getattr(dense, op)(other)).all(), op
            weight = torch.full((3,), 0.5)
            assert (lazy.lerp(other, weight) == dense.lerp(other, weight)).all()
            assert lazy.add_(other) is lazy
            assert (lazy == dense + other).all()

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize("depth", [1, 2])
    def test_arithmetic_ops_broadcast_tensor_nested(self, stack_dim, depth):
        # A lazy stack nested in a tensordict also gives each member its slice
        # of a batch-shaped tensor. Here the leaves of a member have the shape
        # of the batch, so a misaligned tensor would give wrong values (#3005)
        def make(lazy):
            n = TensorDict(a=torch.arange(8.0).view(2, 2, 2), batch_size=[2, 2])
            if lazy:
                n = lazy_stack(list(n.unbind(stack_dim)), stack_dim)
            td = TensorDict(n=n, b=torch.arange(4.0).view(2, 2), batch_size=[2, 2])
            if depth == 2:
                td = TensorDict(o=td, batch_size=[2, 2])
            return td

        def check(result, expected):
            assert set(result.keys(True, True)) == set(expected.keys(True, True))
            for key, value in expected.items(True, True):
                torch.testing.assert_close(result[key], value)

        lazy_key = ("n",) if depth == 1 else ("o", "n")
        for other in (torch.arange(4.0).view(2, 2) * 10, torch.tensor([1.0, 2.0])):
            for op in ("add", "sub", "mul", "maximum", "clamp_min"):
                result = getattr(make(True), op)(other)
                assert isinstance(result.get(lazy_key), LazyStackedTensorDict)
                check(result, getattr(make(False), op)(other))
            check(make(True) + other, make(False) + other)
            check(
                make(True).lerp(make(True) + 1, other),
                make(False).lerp(make(False) + 1, other),
            )
            check(
                make(True).addcmul(other, make(True) + 1),
                make(False).addcmul(other, make(False) + 1),
            )
            td = make(True)
            assert td.mul_(other) is td
            check(td, make(False) * other)

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_pointwise_keyword_tensor(self, stack_dim):
        # A tensor passed by keyword broadcasts with each leaf from the right,
        # as on the dense tensordict: each member leaf gets its part of it,
        # which depends on the rank of the leaf (#3042)
        torch.manual_seed(0)
        members = [
            TensorDict(x=torch.randn(4, 3), y=torch.randn(4), batch_size=[4])
            for _ in range(3)
        ]
        lazy = lazy_stack(members, stack_dim)  # batch [3, 4] or [4, 3]
        dense = lazy.to_tensordict()

        def check(result, expected):
            assert set(result.keys(True, True)) == set(expected.keys(True, True))
            for key, value in expected.items(True, True):
                torch.testing.assert_close(result[key], value)

        # per-feature bounds for x, and bounds of the batch shape for y
        for lo in (torch.full((3,), -0.5), -torch.rand(lazy.batch_size)):
            if lo.shape != (3,):
                lazy_y = lazy.exclude("x")
                dense_y = dense.exclude("x")
            else:
                lazy_y = lazy.exclude("y")
                dense_y = dense.exclude("y")
            check(
                lazy_y.clamp(min=lo, max=lo + 0.5),
                dense_y.clamp(min=lo, max=lo + 0.5),
            )
            minus_one = torch.tensor(-1.0)
            check(lazy_y.clamp(minus_one, max=lo), dense_y.clamp(minus_one, max=lo))
        # the leaves of a member differ in rank: x gets the whole bound and y
        # its slice along the stack dim
        if stack_dim == 1:
            lo = torch.rand(3) - 0.5
            check(lazy.clamp(min=lo, max=lo + 0.5), dense.clamp(min=lo, max=lo + 0.5))
            check(lazy.mod(other=lo + 2), dense.mod(other=lo + 2))
            # a tensor bound next to a number raises, as on the dense
            # tensordict, though the slice of y's bound is 0-d
            with pytest.raises(TypeError):
                dense.exclude("x").clamp(min=lo, max=0.75)
            with pytest.raises(TypeError):
                lazy.exclude("x").clamp(min=lo, max=0.75)

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize(
        "kind", ["nested", "deep", "tensorclass", "typed", "typed_root"]
    )
    def test_pointwise_keyword_tensor_nested(self, stack_dim, kind):
        # A lazy stack below a dense root, or the one that a TypedTensorDict
        # wraps, also gives each member leaf its part of a tensor passed by
        # keyword, as the dense tensordict does (#3042)
        class MC(TensorClass):
            y: torch.Tensor

        class Typed(TypedTensorDict):
            y: torch.Tensor

        torch.manual_seed(0)
        members = [TensorDict(y=torch.randn(4), batch_size=[4]) for _ in range(3)]
        lazy = lazy_stack(members, stack_dim)  # batch [3, 4] or [4, 3]

        def make(n):
            if kind == "nested":
                z = torch.linspace(-1, 1, 12).view(n.batch_size).to(n.get("y").dtype)
                return TensorDict(n=n, z=z)
            if kind == "deep":
                return TensorDict(o=TensorDict(n=n), batch_size=[n.batch_size[0]])
            if kind == "tensorclass":
                return TensorDict(n=MC.from_tensordict(n))
            if kind == "typed":
                return TensorDict(n=Typed.from_tensordict(n))
            return Typed.from_tensordict(n)

        td, dense = make(lazy), make(lazy.to_tensordict())
        td_bool, dense_bool = make(lazy > 0), make(lazy.to_tensordict() > 0)

        def check(result, expected):
            assert type(result) is type(expected)
            assert set(result.keys(True, True)) == set(expected.keys(True, True))
            for key, value in expected.items(True, True):
                torch.testing.assert_close(result.get(key), value)

        lo = torch.rand(lazy.batch_size) - 0.5
        check(td.clamp(min=lo, max=lo + 0.5), dense.clamp(min=lo, max=lo + 0.5))
        check(td.mod(other=lo + 2), dense.mod(other=lo + 2))
        check(td_bool.bitwise_and(other=lo > 0), dense_bool.bitwise_and(other=lo > 0))
        check(td_bool.logical_and(other=lo > 0), dense_bool.logical_and(other=lo > 0))
        # the result keeps the lazy stack and the classes that wrap it
        result = td.clamp(min=lo, max=lo + 0.5)
        if kind == "deep":
            assert isinstance(result.get(("o", "n")), LazyStackedTensorDict)
        elif kind == "nested":
            assert isinstance(result.get("n"), LazyStackedTensorDict)
        elif kind == "tensorclass":
            assert isinstance(result.get("n")._tensordict, LazyStackedTensorDict)
        elif kind == "typed":
            assert isinstance(result.get("n")._source, LazyStackedTensorDict)
        else:
            assert isinstance(result._source, LazyStackedTensorDict)

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize("kind", ["root", "nested", "deep"])
    def test_pointwise_keyword_tensor_mixed(self, stack_dim, kind):
        # A positional tensor lines up with the batch dims and a tensor passed
        # by keyword broadcasts with each leaf from the right, as on the dense
        # tensordict, when both come in one call (#3042)
        torch.manual_seed(0)
        members = [TensorDict(y=torch.randn(4), batch_size=[4]) for _ in range(3)]
        lazy = lazy_stack(members, stack_dim)
        if kind == "deep":
            lazy = lazy_stack([lazy, lazy + 1], 0)
        shape = lazy.batch_size
        if kind == "root":
            td, dense = lazy, lazy.to_tensordict()
        else:
            td = TensorDict(n=lazy, batch_size=shape[:1])
            dense = TensorDict(n=lazy.to_tensordict(), batch_size=shape[:1])

        def check(result, expected):
            assert set(result.keys(True, True)) == set(expected.keys(True, True))
            for key, value in expected.items(True, True):
                torch.testing.assert_close(result.get(key), value)

        lo = torch.rand(td.batch_size) - 0.5
        for hi in (
            torch.rand(shape) + 0.5,
            torch.rand(shape[1:]) + 0.5,
            torch.rand(shape[:1] + (1,) * (len(shape) - 1)) + 0.5,
        ):
            check(td.clamp(lo, max=hi), dense.clamp(lo, max=hi))
            check(td.lerp(lo, weight=hi - 0.5), dense.lerp(lo, weight=hi - 0.5))
            if kind == "root":
                # a dense end next to the lazy stack
                end = dense + 1
                check(td.lerp(end, weight=hi - 0.5), dense.lerp(end, weight=hi - 0.5))
                check(dense.lerp(td + 1, weight=hi), dense.lerp(end, weight=hi))
        result = td.clamp(lo, max=hi)
        if kind == "root":
            assert isinstance(result, LazyStackedTensorDict)
        else:
            assert isinstance(result.get("n"), LazyStackedTensorDict)

    @pytest.mark.parametrize("op", ["addcmul_", "addcdiv_"])
    @pytest.mark.parametrize("kind", ["lazy", "tensorclass", "typed", "dense"])
    def test_inplace_keyword_tensor_raises_before_write(self, op, kind):
        # #3042: an in-place op with a keyword tensor that does not line up
        # with the batch dims raises the dense error and writes nothing
        class MC(TensorClass):
            y: torch.Tensor

        class Typed(TypedTensorDict):
            y: torch.Tensor

        def make():
            members = [TensorDict(y=torch.ones(4, 2), batch_size=[4]) for _ in range(3)]
            return lazy_stack(members)

        td = make()
        other = td.to_tensordict() + 1
        if kind == "tensorclass":
            td = MC.from_tensordict(td)
        elif kind == "typed":
            td = Typed.from_tensordict(td)
        elif kind == "dense":
            td, other = td.to_tensordict(), td + 1
        with pytest.raises(TypeError, match="tensor2"):
            getattr(td, op)(other, tensor2=torch.full((2,), 2.0))
        assert (td.get("y") == 1).all()
        # the errors of the leaves still come first
        td = lazy_stack(
            [TensorDict(y=torch.ones(1, 2).expand(4, 2), batch_size=[4])] * 3
        )
        with pytest.raises(RuntimeError, match="single memory location"):
            getattr(td, op)(td.to_tensordict(), tensor2=torch.full((2,), 2.0))

    @pytest.mark.parametrize("op", ["addcmul_", "addcdiv_"])
    def test_inplace_keyword_tensor_sparse_leaf(self, op):
        # #3042: a sparse leaf keeps its own error, which comes before the
        # dense error of a keyword tensor that does not fit
        td = lazy_stack(
            [TensorDict(y=torch.ones(4, 2).to_sparse(), batch_size=[4])] * 3
        )
        other = TensorDict(y=torch.ones(3, 4, 2), batch_size=[3, 4])
        with pytest.raises(NotImplementedError):
            getattr(td, op)(other, tensor2=torch.full((2,), 2.0))

    def test_permute_nested_stack_error_dims(self):
        # #2979: a lazy stack of lazy stacks prints the dims it was given
        td = lazy_stack(
            [lazy_stack([TensorDict(x=torch.ones(4), batch_size=[4])] * 2)] * 3
        )
        with pytest.raises(ValueError, match=r"dims \[2, 0\] are not a permutation"):
            td.permute(-1, 0)

    @pytest.mark.parametrize("hi_shape", [(2, 3, 4, 2), (5, 4, 2), (5, 1, 1)])
    def test_pointwise_keyword_tensor_mixed_unsliced(self, hi_shape):
        # A keyword tensor that has no part per member leaf keeps the result
        # of the call on each member, next to a positional tensor (#3042)
        torch.manual_seed(0)
        members = [TensorDict(y=torch.randn(4, 2), batch_size=[4]) for _ in range(3)]
        lazy = lazy_stack(members, 0)
        lo = torch.rand(3, 4) - 0.5
        hi = torch.rand(hi_shape) + 0.5
        for result, expected in (
            (
                lazy.clamp(lo, max=hi),
                [m.clamp(lo[i], max=hi) for i, m in enumerate(members)],
            ),
            (
                lazy.lerp(lo, weight=hi),
                [m.lerp(lo[i], weight=hi) for i, m in enumerate(members)],
            ),
        ):
            assert isinstance(result, LazyStackedTensorDict)
            torch.testing.assert_close(
                result["y"], torch.stack([e["y"] for e in expected])
            )

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_lerp_keyword_weight_trailing_dims(self, stack_dim):
        # With a dense end, a weight given by keyword that does not line up
        # with the batch dims raises, as on the dense tensordict (#3042)
        torch.manual_seed(0)
        members = [TensorDict(y=torch.randn(4, 2), batch_size=[4]) for _ in range(3)]
        lazy = lazy_stack(members, stack_dim)
        dense = lazy.to_tensordict()
        end = dense + 1
        weight = torch.rand(2)
        with pytest.raises(RuntimeError):
            dense.lerp(end, weight=weight)
        for td, td_end in ((lazy, end), (dense, lazy + 1)):
            with pytest.raises(RuntimeError):
                td.lerp(td_end, weight=weight)

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize("kind", ["tensorclass", "typed"])
    def test_arithmetic_ops_broadcast_tensor_nested_wrapped(self, stack_dim, kind):
        # A tensorclass or a TypedTensorDict that wraps a lazy stack, nested in
        # a tensordict, also gives each member its slice of a batch-shaped
        # tensor (#3005)
        class MC(TensorClass):
            a: torch.Tensor

        class Typed(TypedTensorDict):
            a: torch.Tensor

        def make(lazy):
            n = TensorDict(a=torch.arange(8.0).view(2, 2, 2), batch_size=[2, 2])
            if lazy:
                n = lazy_stack(list(n.unbind(stack_dim)), stack_dim)
            n = (MC if kind == "tensorclass" else Typed).from_tensordict(n)
            return TensorDict(n=n, batch_size=[2, 2])

        def check(result, expected):
            assert type(result["n"]) is type(expected["n"])
            torch.testing.assert_close(result["n", "a"], expected["n", "a"])

        other = torch.arange(4.0).view(2, 2) * 10
        for op in ("add", "mul", "maximum"):
            check(getattr(make(True), op)(other), getattr(make(False), op)(other))
        check(
            make(True).lerp(make(True) + 1, other),
            make(False).lerp(make(False) + 1, other),
        )
        check(
            make(True).addcmul(other, make(True) + 1),
            make(False).addcmul(other, make(False) + 1),
        )
        td = make(True)
        assert td.add_(other) is td
        check(td, make(False) + other)

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize(
        "op,args",
        [
            ("add", ()),
            ("sub", ()),
            ("rsub", ()),
            ("mul", ()),
            ("div", ()),
            ("pow", ()),
            ("mod", ()),
            ("maximum", ()),
            ("minimum", ()),
            ("clamp_max", ()),
            ("clamp_min", ()),
            ("lerp", (0.3,)),
            ("addcmul", ("other",)),
            ("addcdiv", ("other",)),
            ("add_", ()),
            ("sub_", ()),
            ("mul_", ()),
            ("div_", ()),
            ("pow_", ()),
            ("maximum_", ()),
            ("minimum_", ()),
            ("clamp_max_", ()),
            ("clamp_min_", ()),
            ("lerp_", (0.3,)),
            ("addcmul_", ("other",)),
            ("addcdiv_", ("other",)),
        ],
    )
    @pytest.mark.parametrize("lazy_first", [True, False])
    def test_arithmetic_with_dense(self, stack_dim, op, args, lazy_first):
        # The pointwise ops pair the leaves of a lazy stack and of a dense
        # tensordict by key, in both orders (#1932).
        def make_dense():
            return TensorDict(
                a=torch.rand(2, 3) + 1,
                nested=TensorDict(b=torch.rand(2, 3, 4) + 1, batch_size=[2, 3]),
                batch_size=[2, 3],
            )

        stack = lazy_stack(list(make_dense().unbind(stack_dim)), stack_dim)
        dense = make_dense()
        self_td, other = (stack, dense) if lazy_first else (dense, stack)
        expected = getattr(self_td.to_tensordict(), op)(
            other.to_tensordict(),
            *[other.to_tensordict() if arg == "other" else arg for arg in args],
        )
        args = [other if arg == "other" else arg for arg in args]
        members = stack.tensordicts if lazy_first else [dense]
        data_ptrs = [td["nested", "b"].data_ptr() for td in members]

        out = getattr(self_td, op)(other, *args)

        assert isinstance(out, type(self_td))
        # pow rounds differently on the strided members of a lazy stack
        for key, value in expected.items(True, True):
            torch.testing.assert_close(out[key], value)
        if op.endswith("_"):
            assert out is self_td
            assert [td["nested", "b"].data_ptr() for td in members] == data_ptrs

    @pytest.mark.parametrize("op", ["addcmul", "addcmul_", "addcdiv_", "lerp", "lerp_"])
    @pytest.mark.parametrize("lazy_self", [True, False])
    @pytest.mark.parametrize("lazy_first", [True, False])
    def test_arithmetic_with_stack_and_dense(self, op, lazy_self, lazy_first):
        # One operand is of the kind of self and the other one is not: a check
        # that stops at the first (#1932) would pair rows with whole entries.
        def make(lazy):
            td = TensorDict(a=torch.rand(2, 3) + 1, b=torch.rand(2) + 1, batch_size=[2])
            return lazy_stack(list(td.unbind(0))) if lazy else td

        self_td, others = make(lazy_self), [make(lazy_first), make(not lazy_first)]
        if op.endswith("_"):
            # An entry that only the dense operand has is ignored, but one per
            # member that it lacks raises
            others[lazy_first]["extra"] = torch.ones(2)
        expected = getattr(self_td.to_tensordict(), op)(
            *[other.to_tensordict() for other in others]
        )
        out = getattr(self_td, op)(*others)
        assert type(out) is type(self_td)
        assert_allclose_td(out.to_tensordict(), expected)

    def test_arithmetic_with_dense_mismatched_keys(self):
        # As with two dense tensordicts, a key that only one operand has raises
        dense = TensorDict(a=torch.ones(2, 3), z=torch.ones(2, 3), batch_size=[2, 3])
        stack = lazy_stack(list(dense.exclude("z").unbind(0)))
        with pytest.raises(KeyError, match="keys in tensordicts mismatch"):
            stack + dense
        with pytest.raises(KeyError, match="keys in tensordicts mismatch"):
            dense + stack

    @pytest.mark.parametrize("lazy_first", [True, False])
    def test_arithmetic_with_dense_keeps_lock(self, lazy_first):
        # As with two dense tensordicts, a locked left operand gives a locked result
        dense = TensorDict(a=torch.ones(2, 3), batch_size=[2, 3])
        stack = lazy_stack(list(dense.clone().unbind(0)))
        self_td, other = (stack, dense) if lazy_first else (dense, stack)
        self_td.lock_()
        assert (self_td + other).is_locked
        assert self_td.lerp(other, 0.5).is_locked
        assert not (other + self_td).is_locked

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize("lazy_first", [True, False])
    @pytest.mark.parametrize("nested", [False, True])
    def test_and_with_dense(self, stack_dim, lazy_first, nested):
        # & pairs the leaves by key, as | and ^ do, also with the lazy stack
        # nested in a dense tensordict (#1932)
        def make_dense():
            return TensorDict(
                a=torch.rand(2, 3) > 0.5,
                nested=TensorDict(b=torch.rand(2, 3, 4) > 0.5, batch_size=[2, 3]),
                batch_size=[2, 3],
            )

        stack = lazy_stack(list(make_dense().unbind(stack_dim)), stack_dim)
        dense = make_dense()
        self_td, other = (stack, dense) if lazy_first else (dense, stack)
        if nested:
            self_td = TensorDict(n=self_td, batch_size=[2, 3])
            other = TensorDict(n=other, batch_size=[2, 3])
        expected = self_td.to_tensordict() & other.to_tensordict()

        out = self_td & other

        assert isinstance(out, type(self_td))
        assert_allclose_td(out.to_tensordict(), expected)

    @pytest.mark.parametrize("op", ["add", "add_", "lerp_", "__and__"])
    @pytest.mark.parametrize("lazy_first", [True, False])
    @pytest.mark.parametrize("wrap", ["both", "other"])
    def test_arithmetic_with_dense_tensorclass(self, op, lazy_first, wrap):
        # A tensorclass operand counts as the tensordict it wraps (#1932)
        class MC(TensorClass):
            a: torch.Tensor

        dtype = torch.bool if op == "__and__" else torch.float
        dense = TensorDict(a=torch.rand(2, 3) + 1, batch_size=[2, 3]).to(dtype)
        stack = lazy_stack(
            list(TensorDict(a=torch.rand(2, 3) + 1, batch_size=[2, 3]).unbind(0))
        ).to(dtype)
        self_td, other = (stack, dense) if lazy_first else (dense, stack)
        args = (0.3,) if op == "lerp_" else ()
        expected = getattr(self_td.to_tensordict(), op)(other.to_tensordict(), *args)
        if wrap == "both":
            self_td = MC._from_tensordict(self_td)
        other = MC._from_tensordict(other)

        out = getattr(self_td, op)(other, *args)

        if op.endswith("_") and not op.endswith("__"):
            assert out is self_td
        if wrap == "both" or op == "__and__":
            # as with |, & with a tensorclass operand gives a tensorclass
            assert isinstance(out, MC)
            out = out._tensordict
        torch.testing.assert_close(out["a"], expected["a"])

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize(
        "op,args",
        [
            ("add", ()),
            ("mul", ()),
            ("lerp", (0.3,)),
            ("add_", ()),
            ("maximum_", ()),
            ("minimum_", ()),
            ("clamp_max_", ()),
            ("clamp_min_", ()),
            ("lerp_", (0.3,)),
        ],
    )
    @pytest.mark.parametrize("lazy_first", [True, False])
    def test_arithmetic_with_nested_dense(self, stack_dim, op, args, lazy_first):
        # A lazy stack nested in a dense tensordict pairs with the dense
        # tensordict under the same key (#1932)
        def make_dense():
            return TensorDict(
                a=torch.rand(2, 3) + 1,
                nested=TensorDict(b=torch.rand(2, 3, 4) + 1, batch_size=[2, 3]),
                batch_size=[2, 3],
            )

        stack = lazy_stack(list(make_dense().unbind(stack_dim)), stack_dim)
        dense = make_dense()
        first, second = (stack, dense) if lazy_first else (dense, stack)
        self_td = TensorDict(x=torch.ones(2, 3), n=first, batch_size=[2, 3])
        other = TensorDict(x=torch.ones(2, 3), n=second, batch_size=[2, 3])
        expected = getattr(self_td.to_tensordict(), op)(other.to_tensordict(), *args)

        out = getattr(self_td, op)(other, *args)

        if op.endswith("_"):
            assert out is self_td
        assert_allclose_td(out.to_tensordict(), expected)

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize(
        "op,args,kwargs",
        [
            ("lerp", (), {"end": "other", "weight": 0.3}),
            ("lerp", (), {"end": "other", "weight": torch.tensor(0.3)}),
            ("lerp", (), {"end": "other", "weight": "other"}),
            ("lerp", ("other",), {"weight": "other"}),
            ("add", (), {"other": "other", "alpha": 2.0}),
            ("add_", (), {"other": "other"}),
            ("maximum", (), {"other": "other"}),
            ("clamp_min", (), {"other": "other"}),
            ("clamp", ("other",), {"max": "other"}),
            ("pow", (), {"other": "other"}),
            ("addcmul", (), {"other1": "other", "other2": "other"}),
            ("addcdiv_", ("other",), {"other2": "other"}),
        ],
    )
    @pytest.mark.parametrize("lazy_first", [True, False])
    @pytest.mark.parametrize("nested", [False, True])
    def test_arithmetic_with_dense_by_keyword(
        self, stack_dim, op, args, kwargs, lazy_first, nested
    ):
        # A tensordict operand passed by keyword pairs a lazy stack with a
        # dense tensordict by key, as one passed by position does (#3193)
        def make_dense():
            return TensorDict(
                a=torch.rand(2, 3) + 1,
                nested=TensorDict(b=torch.rand(2, 3, 4) + 1, batch_size=[2, 3]),
                batch_size=[2, 3],
            )

        stack = lazy_stack(list(make_dense().unbind(stack_dim)), stack_dim)
        dense = make_dense()
        self_td, other = (stack, dense) if lazy_first else (dense, stack)
        if nested:
            self_td = TensorDict(n=self_td, batch_size=[2, 3])
            other = TensorDict(n=other, batch_size=[2, 3])

        def fill(td):
            return (
                [td if arg == "other" else arg for arg in args],
                {k: td if v == "other" else v for k, v in kwargs.items()},
            )

        dense_args, dense_kwargs = fill(other.to_tensordict())
        expected = getattr(self_td.to_tensordict(), op)(*dense_args, **dense_kwargs)
        lazy_args, lazy_kwargs = fill(other)

        out = getattr(self_td, op)(*lazy_args, **lazy_kwargs)

        if op.endswith("_"):
            assert out is self_td
        assert isinstance(out, type(self_td))
        assert_allclose_td(out.to_tensordict(), expected)

    def test_arithmetic_with_nested_dense_mismatched_keys(self):
        # A key that only one operand has still raises, before any write
        dense = TensorDict(a=torch.ones(2, 3), z=torch.ones(2, 3), batch_size=[2, 3])
        stack = lazy_stack(list(dense.exclude("z").unbind(0)))
        self_td = TensorDict(n=stack, batch_size=[2, 3])
        other = TensorDict(n=dense, batch_size=[2, 3])
        with pytest.raises(KeyError):
            self_td + other
        with pytest.raises(KeyError):
            other + self_td
        with pytest.raises(KeyError):
            self_td.add_(other)
        for op in ["maximum_", "minimum_", "clamp_max_", "clamp_min_"]:
            with pytest.raises(KeyError):
                getattr(self_td, op)(other)
            with pytest.raises(KeyError):
                getattr(other, op)(self_td)
        with pytest.raises(KeyError):
            self_td.lerp_(other, 0.3)
        with pytest.raises(KeyError):
            self_td.bool() & other.bool()
        assert (self_td["n", "a"] == 1).all()

    @pytest.mark.parametrize(
        "op", ["add", "add_", "mul_", "maximum_", "clamp_max_", "clamp_min_"]
    )
    def test_arithmetic_with_nested_dense_member_key(self, op):
        # A key that only one member of the lazy stack has raises with that
        # key, and an in-place op writes nothing first
        dense = TensorDict(a=torch.ones(2, 3), batch_size=[2, 3])
        members = list(dense.clone().unbind(0))
        members[1].set("z", torch.ones(3))
        self_td = TensorDict(n=lazy_stack(members), batch_size=[2, 3])
        other = TensorDict(n=dense * 2, batch_size=[2, 3])
        with pytest.raises(KeyError, match="z"):
            getattr(self_td, op)(other)
        assert (self_td["n", "a"] == 1).all()

    @staticmethod
    def _stack_of_values(values, stack_dim, kind):
        # values as the leaf "x" of a lazy stack along stack_dim, and the
        # leaf "y" with a feature dim
        def stack(values):
            dense = TensorDict(x=values, y=values.unsqueeze(-1) + 1)
            dense.batch_size = values.shape
            return lazy_stack([td.clone() for td in dense.unbind(stack_dim)], stack_dim)

        if kind == "root":
            return stack(values)
        if kind == "stack":
            return lazy_stack([stack(values), stack(values + 1)], 0)
        if kind.startswith("typed"):

            class TT(TypedTensorDict):
                x: torch.Tensor
                y: torch.Tensor

            typed = TT.from_tensordict(stack(values))
            return typed if kind == "typed" else TensorDict(n=typed)
        if kind == "tensorclass":

            class MC(TensorClass):
                x: torch.Tensor
                y: torch.Tensor

            return TensorDict(n=MC._from_tensordict(stack(values)))
        nested = TensorDict(n=stack(values), z=values, batch_size=values.shape)
        return TensorDict(m=nested, batch_size=values.shape[:1])

    @pytest.mark.parametrize(
        "kind", ["root", "nested", "stack", "tensorclass", "typed", "typed nested"]
    )
    @pytest.mark.parametrize("shape,dims", [((2, 2), (1, 0)), ((2, 3, 2), (2, 0))])
    @pytest.mark.parametrize(
        "op",
        [
            lambda a, b: a + b,
            lambda a, b: a.mul(other=b),
            lambda a, b: a % b,
            lambda a, b: a.bool() & (b > 5),
            lambda a, b: a.add(b, default="intersection"),
            lambda a, b: a.sub(b, default=torch.zeros(())),
            lambda a, b: a.lerp(b, b),
            lambda a, b: a.addcmul(a + 1, b),
            lambda a, b: a.add_(b),
            lambda a, b: a.maximum_(b),
            lambda a, b: a.clamp_min_(b),
            lambda a, b: a.lerp_(b, 0.5),
            lambda a, b: a.addcdiv_(b, b + 1),
            lambda a, b: a.update_(b),
            lambda a, b: a.copy_(b),
            lambda a, b: setattr(a, "data", b),
        ],
        ids=(
            "+ mul-keyword % & add-intersection sub-default lerp addcmul add_ "
            "maximum_ clamp_min_ lerp_ addcdiv_ update_ copy_ data="
        ).split(),
    )
    def test_arithmetic_other_stack_dim(self, op, shape, dims, kind, request):
        # #4075: two lazy stacks along different dims pair their entries, not
        # the first member of one, a column, with that of the other, a row
        if kind == "typed" and "data=" in request.node.callspec.id:
            pytest.skip("raises a KeyError, also with the same stack dim")

        def make(values, stack_dim):
            return self._stack_of_values(values, stack_dim, kind)

        values = torch.arange(1.0, 1 + torch.Size(shape).numel()).view(shape)
        a, b = make(values.flip(0), dims[0]), make(values * 2, dims[1])
        dense = a.to_tensordict()
        expected = op(dense, b.to_tensordict())

        out = op(a, b)

        if out is None:
            out, expected = a, dense
        # the result is a lazy stack where, and along the dim that, a is
        same_dim = op(make(values, dims[0]), make(values, dims[0]))
        if same_dim is not None:
            assert str(out) == str(same_dim)
        assert_allclose_td(out.to_tensordict(), expected.to_tensordict())

    @pytest.mark.parametrize("op", ["add_", "update_"])
    def test_arithmetic_other_stack_dim_locked(self, op):
        # #4075: a locked tensordict keeps the paths of its lazy stacks. A new
        # stack after unlock_() is seen, also one with the same leaf keys.
        values = torch.arange(1.0, 5.0).view(2, 2)

        def stack(values, dim):
            return self._stack_of_values(values, dim, "root").select("x")

        zeros = TensorDict(x=torch.zeros(2, 2), batch_size=[2, 2])
        td = TensorDict(n={"0": zeros, "1": zeros.clone()}, batch_size=[2, 2])
        td.lock_()
        for _ in range(2):
            getattr(td, op)(td)
        for dim, other_dim in [(0, 1), (1, 0), (0, 0)]:
            td.unlock_()
            td["n"] = stack(torch.zeros(2, 2), dim)
            td.lock_()
            other = TensorDict(n=stack(values, other_dim), batch_size=[2, 2])
            for i in range(1, 3):
                getattr(td, op)(other)
                expected = values * i if op == "add_" else values
                assert (td["n", "x"] == expected).all()

    def test_arithmetic_other_stack_dim_locked_after_partial_update_(self):
        # update_() with some of the keys keeps no paths for the calls with all
        # of them: these find the stack along another dim too (#4075)
        values = torch.arange(1.0, 5.0).view(2, 2)

        def stack(dim):
            return self._stack_of_values(values, dim, "root").select("x")

        td = TensorDict(m=stack(0), n=stack(0), batch_size=[2, 2]).lock_()
        td.update_(TensorDict(m=stack(0), batch_size=[2, 2]))
        td.add_(TensorDict(m=stack(0), n=stack(1), batch_size=[2, 2]))
        assert (td["m", "x"] == values * 2).all()
        assert (td["n", "x"] == values * 2).all()

    @pytest.mark.parametrize("held", [True, False])
    @pytest.mark.parametrize(
        "op",
        [
            lambda td, other: td.add_(other=other),
            lambda td, other: td.maximum_(other),
            lambda td, other: td.lerp_(other, 0.5),
            lambda td, other: td.lerp(end=other, weight=0.5),
            lambda td, other: td.addcmul(td, other2=other),
            lambda td, other: TensorDict(q=td).update_(TensorDict(q=other)),
        ],
        ids=["add_", "maximum_", "lerp_", "lerp", "addcmul", "update_"],
    )
    def test_longer_stack_raises(self, op, held):
        # #4200: only the first rows of the longer stack were used
        def make(num_rows, value):
            stack = lazy_stack([TensorDict(x=value.clone()) for _ in range(num_rows)])
            # the tensor comes before the stack
            return TensorDict(t=value.clone(), n=stack) if held else stack

        td = make(2, torch.tensor(1.0))
        with pytest.raises(RuntimeError, match="with a longer one of 3"):
            op(td, make(3, torch.tensor(5.0)))
        # nothing is written before the error
        assert (td == 1).all()

    @pytest.mark.parametrize("op", ["add_", "maximum_", "update_"])
    def test_longer_stack_next_to_other_stack_dim(self, op):
        # #4200: "n" is stacked along another dim, which is right, but "m" is longer
        def make(stack_dim, num_rows, value):
            row = TensorDict(x=torch.full((2,), value), batch_size=[2])
            stack = lazy_stack([row.clone(), row.clone()], stack_dim)
            rows = [TensorDict(x=torch.tensor(value)) for _ in range(num_rows)]
            return TensorDict(n=stack, m=lazy_stack(rows))

        td = make(0, 2, 1.0)
        with pytest.raises(RuntimeError, match="with a longer one of 3"):
            getattr(td, op)(make(1, 3, 5.0))
        assert (td == 1).all()
        getattr(td, op)(make(1, 2, 5.0))
        assert (td == (6 if op == "add_" else 5)).all()

    def test_stacks_along_other_dims_broadcast(self):
        # #4200: "a" broadcasts from the right, and the stack dims do not matter
        row = TensorDict(a=torch.zeros(2, 2), batch_size=[2, 2])
        td = TensorDict(n=lazy_stack([row], 2))
        rows = [TensorDict(a=torch.tensor([v]), batch_size=[1]) for v in (5.0, 7.0)]
        # two rows of batch size [1, 1]: more than the one member of td["n"]
        other = TensorDict(n=lazy_stack([lazy_stack([r], 1) for r in rows], 0))
        td.add_(other)
        assert td["n", "a"].tolist() == [[[5.0], [5.0]], [[7.0], [7.0]]]
        # [2, 1, 2] and [2, 1, 1]: a member of batch size [1, 2] meets one of [2, 1]
        row = TensorDict(a=torch.zeros(2), batch_size=[2])
        td = lazy_stack([lazy_stack([row.clone()], 0) for _ in range(2)], 0)
        td = TensorDict(n=td).add_(TensorDict(n=lazy_stack([lazy_stack(rows, 0)], 1)))
        assert td["n", "a"].tolist() == [[[5.0, 5.0]], [[7.0, 7.0]]]
        # 4 steps and 8 agents with 16 features, times one number per agent
        rows = [TensorDict(a=torch.ones(4, 16), batch_size=[4]) for _ in range(8)]
        scale = [TensorDict(a=torch.tensor([i]), batch_size=[1]) for i in range(8)]
        td = TensorDict(n=lazy_stack(rows, 1)).mul_(TensorDict(n=lazy_stack(scale, 0)))
        assert (td["n", "a"] == torch.arange(8)[:, None]).all()
        # 2 rows of 8 numbers, times the same number for each of the 8 columns
        rows = [TensorDict(a=torch.ones(8), batch_size=[8]) for _ in range(2)]
        td = TensorDict(n=lazy_stack(rows, 0))
        scale = [TensorDict(a=torch.tensor(0.5)) for _ in range(8)]
        td.mul_(TensorDict(n=lazy_stack(scale, 0)))
        assert (td == 0.5).all()
        # [1, 3, 1] and [3, 1], with 2 features: more rows in the inner stack
        row = TensorDict(a=torch.zeros(1, 2), batch_size=[1])
        td = lazy_stack([lazy_stack([row.clone()], 0) for _ in range(3)], 1)
        rows = [TensorDict(a=torch.full((2,), v)) for v in (1.0, 2.0, 3.0)]
        other = TensorDict(n=lazy_stack([lazy_stack(rows, 0)], 1))
        td = TensorDict(n=td).update_(other)
        assert td["n", "a"][0, :, 0].tolist() == [[1.0] * 2, [2.0] * 2, [3.0] * 2]

    def test_longer_stack_along_other_batch_dim(self):
        # #4200: [2, 2] along dim 1 and [3] along dim 0 are stacks of columns
        row = TensorDict(a=torch.ones(2), batch_size=[2])
        td = TensorDict(n=lazy_stack([row.clone(), row.clone()], 1))
        rows = [TensorDict(a=torch.tensor(v)) for v in (1.0, 2.0, 3.0)]
        with pytest.raises(RuntimeError, match="with a longer one of 3"):
            td.add_(TensorDict(n=lazy_stack(rows, 0)))
        assert (td == 1).all()

    def test_longer_stack_without_values(self):
        # the last row holds no entry of td, so nothing is lost
        rows = [TensorDict(a=torch.tensor(1.0)) for _ in range(2)]
        td = TensorDict(n=lazy_stack([row.clone() for row in rows]))
        other = TensorDict(n=lazy_stack([*rows, TensorDict(b=torch.tensor(1.0))]))
        assert (td.add_(other) == 2).all()
        # an UnbatchedTensor is one value for all rows
        td, other = (
            lazy_stack([TensorDict(u=UnbatchedTensor(v)) for _ in range(num_rows)])
            for num_rows, v in ((2, torch.zeros(3)), (3, torch.ones(3)))
        )
        td = TensorDict(n=td).update_(TensorDict(n=other))
        assert (td["n", "u"] == 1).all()

    def test_arithmetic_other_stack_dim_in_place(self):
        # #4075: an in-place op writes into the leaves of self. With one
        # member, it used the first member of the other stack for all rows.
        a = self._stack_of_values(torch.zeros(1, 2), 0, "root")
        b = self._stack_of_values(torch.tensor([[1.0, 2.0]]), 1, "root")
        x = a.tensordicts[0]["x"]
        assert a.add_(b) is a
        assert a.tensordicts[0]["x"] is x
        assert x.tolist() == [1.0, 2.0]

    def test_arithmetic_other_stack_dim_keys(self):
        # #4075: a key that only one of the two stacks has raises as before,
        # and default= fills it in as for dense tensordicts
        values = torch.arange(4.0).view(2, 2)
        a = self._stack_of_values(values, 0, "root")
        b = self._stack_of_values(values, 1, "root")
        b["k"] = values + 1
        with pytest.raises(KeyError):
            a + b
        with pytest.raises(KeyError):
            b.add_(a)
        assert (b["x"] == values).all()
        assert sorted(b.add(a, default="intersection").keys()) == ["x", "y"]
        out = b.add(a, default=torch.tensor(5.0))
        assert (out["k"] == values + 6).all()
        assert (out["x"] == values * 2).all()

    @pytest.mark.parametrize("nested", [False, True])
    def test_arithmetic_other_stack_dim_member_key(self, nested):
        # #4075: a key that both stacks have, but only in some members, is on
        # a row of one and on a column of the other: it raises, as for ==,
        # before any write
        def make(values, stack_dim):
            stack = self._stack_of_values(values, stack_dim, "root")
            stack.tensordicts[1]["k"] = torch.ones(2)
            return TensorDict(n=stack, batch_size=[2, 2]) if nested else stack

        values = torch.arange(4.0).view(2, 2)
        a, b = make(values, 0), make(torch.ones(2, 2), 1)
        for op in [
            lambda: a * b,
            lambda: a.lerp(a, b),
            lambda: a.mul(b, default="intersection"),
            lambda: a.add_(b),
            lambda: a == b,
        ]:
            with pytest.raises(KeyError, match="k"):
                op()
        assert ((a["n"] if nested else a)["x"] == values).all()

    @pytest.mark.parametrize("nested", [False, True])
    def test_arithmetic_other_stack_dim_extra_member_key(self, nested):
        # #4075: a key that only one member of the other stack has raises
        # before any write, or is ignored by the ops that ignore it with equal
        # stack dims
        values = torch.arange(4.0).view(2, 2)
        a = self._stack_of_values(values, 0, "root")
        b = self._stack_of_values(values * 2, 1, "root")
        b.tensordicts[1]["k"] = torch.ones(2)
        # a string that one member has changes nothing
        b.tensordicts[1]["s"] = "text"
        if nested:
            a = TensorDict(n=a, batch_size=[2, 2])
            b = TensorDict(n=b, batch_size=[2, 2])

        def x(td):
            return td["n", "x"] if nested else td["x"]

        for op in [
            lambda: a.add(b, default=torch.zeros(())),
            lambda: setattr(a, "data", b),
        ]:
            with pytest.raises(KeyError, match="'k'"):
                op()
            assert (x(a) == values).all()
        assert (x(a.mul(b, default="intersection")) == values * values * 2).all()
        assert (x(a + b) == values * 3).all()
        assert (x(a.add_(b)) == values * 3).all()
        # only the string is left
        del (b["n"] if nested else b).tensordicts[1]["k"]
        a.data = b
        assert (x(a) == values * 2).all()
        # a nested tensordict without tensors needs nothing of b
        (a["n"] if nested else a)["m"] = TensorDict(batch_size=[2, 2])
        member = (b["n"] if nested else b).tensordicts[1]
        member["m"] = TensorDict(k=torch.ones(2), batch_size=[2])
        assert (x(a.add_(b)) == values * 4).all()

    @pytest.mark.parametrize("op", ["update_", "copy_"])
    def test_update_other_stack_dim_member_key(self, op):
        # #4075: only row 0 of the source has tensors. They reach that row of
        # the destination, where "b" is one tensor and "n" a stack of columns.
        zeros, row = torch.zeros(2, 2), torch.tensor([1.0, 2.0])
        columns = [lazy_stack([TensorDict(x=x) for x in col]) for col in zeros.clone()]
        td = TensorDict(b=zeros, n=lazy_stack(columns, 1), batch_size=[2, 2])
        full = lazy_stack([TensorDict(b=x, n=TensorDict(x=x)) for x in row])
        empty = TensorDict(n=TensorDict(batch_size=[2]), batch_size=[2])
        getattr(td, op)(lazy_stack([full, empty], 0))
        expected = torch.stack([row, torch.zeros(2)])
        assert td["b"].equal(expected)
        assert td["n", "x"].equal(expected)

    @pytest.mark.parametrize("nested", [False, True])
    def test_arithmetic_other_stack_dim_extra_ragged_key(self, nested):
        # #4075: an entry that only the other stack has is not read by the ops
        # that ignore it: this one cannot be read as one tensor
        values = torch.arange(4.0).view(2, 2)
        a = self._stack_of_values(values, 0, "root")
        b = self._stack_of_values(values * 2, 1, "root")
        for i, td in enumerate(b.tensordicts):
            td["obs"] = torch.ones(2, 3 + i)
        if nested:
            a = TensorDict(n=a, batch_size=[2, 2])
            b = TensorDict(n=b, batch_size=[2, 2])

        def x(td):
            return td["n", "x"] if nested else td["x"]

        assert (x(a.mul(b, default="intersection")) == values * values * 2).all()
        assert (x(a.lerp(b, 0.5)) == values * 1.5).all()
        assert (x(a.clone().add_(b)) == values * 3).all()
        assert (x(a.clone().addcmul_(b, b)) == values + 4 * values**2).all()
        with pytest.raises(KeyError, match="obs"):
            a + b
        if nested:
            assert (x(a.clone().update_(b)) == values * 2).all()

    def test_arithmetic_other_stack_dim_feature_dim(self):
        # #4075: leaves with a different number of dims are paired by member,
        # as before. This equals the dense result for these dims.
        values = torch.arange(9.0).view(3, 3)

        def make(values, stack_dim):
            dense = TensorDict(x=values, batch_size=[3, 3])
            return lazy_stack([td.clone() for td in dense.unbind(stack_dim)], stack_dim)

        a, b = make(values.unsqueeze(-1), 1), make(values * 10, 0)
        expected = values.unsqueeze(-1) + values * 10
        assert (a + b)["x"].equal(expected)
        a = TensorDict(n=a, batch_size=[3, 3])
        b = TensorDict(n=b, batch_size=[3, 3])
        assert (a + b)["n", "x"].equal(expected)

    @pytest.mark.parametrize("ragged", [False, True])
    @pytest.mark.parametrize("nested", [False, True])
    def test_arithmetic_default_no_tensor(self, nested, ragged):
        # #4139: default= stands in for the entries of a lazy stack that has no
        # tensors, and the entries of a lazy stack that only the other has are
        # still stacked, not listed under the index of their member
        tds = [TensorDict(x=torch.full((1 + ragged * i,), i + 1.0)) for i in range(2)]
        stack = lazy_stack(tds)
        empty = lazy_stack([TensorDict(), TensorDict()])
        zero = torch.zeros(())

        def wrap(td):
            return TensorDict(n=td, batch_size=[2]) if nested else td

        results = [
            wrap(empty).sub(wrap(stack), default=zero),
            wrap(stack).sub(wrap(empty), default=zero),
        ]
        if nested or not ragged:
            # a dense tensordict cannot hold the ragged entry at its root
            results.append(TensorDict(batch_size=[2]).sub(wrap(stack), default=zero))
        for sign, result in zip((-1, 1, -1), results):
            result = result["n"] if nested else result
            assert list(result.keys()) == ["x"]
            for i, td in enumerate(tds):
                assert (result[i]["x"] == sign * td["x"]).all()
        assert isinstance(
            results[0]["n"] if nested else results[0], LazyStackedTensorDict
        )
        assert (wrap(empty) % 2).is_empty()

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_arithmetic_default_no_tensor_dims(self, stack_dim, nested):
        # #4139: a default with dims broadcasts with the stacked entry, not with
        # that of each member
        dense = TensorDict(x=torch.arange(12.0).view(2, 2, 3), batch_size=[2, 2])
        stack = lazy_stack(list(dense.unbind(stack_dim)), stack_dim)
        empty = TensorDict(batch_size=[2, 2])
        if nested:
            stack = TensorDict(n=stack, batch_size=[2, 2])
        key = ("n", "x") if nested else "x"
        for shape in [(3,), (2, 1), (2, 2, 3), (1, 2, 1)]:
            default = torch.randn(shape)
            assert stack.sub(empty, default=default)[key].equal(dense["x"] - default)
            assert empty.sub(stack, default=default)[key].equal(default - dense["x"])
        for left, right in [(stack, empty), (empty, stack)]:
            with pytest.raises(RuntimeError, match="does not broadcast"):
                left.sub(right, default=torch.ones(2, 1, 1, 1))

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize(
        "op",
        (
            "add sub rsub mul div pow maximum minimum clamp_max clamp_min "
            "logical_and bitwise_and"
        ).split(),
    )
    def test_arithmetic_default_mixed(self, op, stack_dim, nested):
        # #4164: with default=, the values of a lazy stack next to a dense
        # tensordict were lost without an error
        x = torch.tensor([[1, 2], [3, 4]])
        dense = TensorDict(a=x, b=x, batch_size=[2, 2])
        stack = lazy_stack(list(dense.unbind(stack_dim)), stack_dim)
        other = TensorDict(a=x + 4, c=x, batch_size=[2, 2])
        other_stack = lazy_stack(list(other.unbind(stack_dim)), stack_dim)

        def wrap(td):
            return TensorDict(n=td, z=x, batch_size=[2, 2]) if nested else td

        for left, right in [
            (stack, other),
            (stack, other.select("a")),
            (dense, other_stack),
            (stack, other_stack),
            (dense.select("b"), other_stack.select("c")),
        ]:
            for default in [torch.tensor(3), torch.tensor([3, 2])]:
                with pytest.raises(RuntimeError, match="Cannot pair the entry"):
                    getattr(wrap(left), op)(wrap(right), default=default)
            # the way out that the error names
            left, right = wrap(left).to_tensordict(), wrap(right).to_tensordict()
            result = getattr(left, op)(right, default=default)
            assert set(result.keys(True, True)) == {
                *left.keys(True, True),
                *right.keys(True, True),
            }
            for key, value in result.items(True, True):
                values = left.get(key, default), right.get(key, default)
                if op == "rsub":
                    expected = values[1] - values[0]
                else:
                    expected = getattr(torch, op)(*values)
                assert value.equal(expected)

    def test_arithmetic_default_mixed_some_members(self):
        # #4164: also if only some members of the lazy stack hold the entry
        one = torch.tensor(1.0)
        zero = torch.tensor(0.0)
        dense = TensorDict(a=torch.tensor([10.0, 20.0]), batch_size=[2])
        for tds in [
            [TensorDict(a=one), TensorDict(b=one)],
            [TensorDict(), TensorDict(a=one)],
        ]:
            stack = lazy_stack(tds)
            for left, right in [(stack, dense), (dense, stack)]:
                with pytest.raises(RuntimeError, match="Cannot pair the entry 'a'"):
                    left.add(right, default=zero)
            pairs = zip(stack.unbind(0), dense.unbind(0))
            result = lazy_stack([x.add(y, default=zero) for x, y in pairs])
            assert result["a"].tolist() == [
                value + ("a" in td.keys()) for value, td in zip((10, 20), tds)
            ]
            assert ("b" in result[1].keys()) is ("b" in tds[1].keys())

    def test_arithmetic_default_mixed_no_shared_entry(self):
        # #4164: still no error if no value is lost
        x = torch.tensor([1.0, 2.0])
        zero = torch.tensor(0.0)
        stack = lazy_stack([TensorDict(x=x[0]), TensorDict(x=x[1])])
        # td has no tensors
        for td in [TensorDict(batch_size=[2]), lazy_stack([TensorDict()] * 2)]:
            for op in "add sub mul div pow maximum".split():
                result = getattr(td, op)(stack, default=zero)
                assert result["x"].equal(getattr(torch, op)(zero, x))
        result = stack.add(TensorDict(y=x, batch_size=[2]), default=zero)
        assert result["x"].equal(x)
        assert result["y"].equal(x)
        # two lazy stacks, also if td has more entries
        assert stack.add(stack, default=zero)["x"].equal(2 * x)
        assert result.add(stack, default=zero)["x"].equal(2 * x)
        # a shared entry next to a lazy stack that shares none
        td = TensorDict(a=zero + 1, n=stack)
        result = td.add(TensorDict(a=zero + 4, n=TensorDict(y=x)), default=zero)
        assert result["a"] == 5
        assert result["n", "x"].equal(x)
        assert result["n", "y"].equal(x)
        # keys that look like the index of a member
        td = TensorDict({"0": {"a": x}, "1": x})
        result = td.add(TensorDict({"0": {"a": x, "b": x}}), default=zero)
        assert result["0", "a"].equal(2 * x)
        assert result["0", "b"].equal(x)

    def test_arithmetic_default_params_over_stack(self):
        # #4164: still no error for a TensorDictParams, which lists a lazy
        # stack in a tensorclass whole, next to a key such as "0"
        @tensorclass
        class Held:
            n: TensorDict

        x = torch.tensor([1.0, 2.0])
        zero = torch.tensor(0.0)
        stack = lazy_stack([TensorDict(n=TensorDict(a=value)) for value in x])
        held = TensorDict(m=Held.from_tensordict(stack), batch_size=[2])
        td = TensorDict({"p": TensorDictParams(held), "0": {"q": x}}, batch_size=[2])
        nested = {"m": {"n": {"a": 10 * x, "b": x}}}
        other = TensorDict({"p": nested, "0": {"w": x}}, batch_size=[2])
        result = td.add(other, default=zero)
        assert result["p", "m", "n", "a"].equal(11 * x)
        assert result["p", "m", "n", "b"].equal(x)
        assert result["0", "q"].equal(x)
        assert result["0", "w"].equal(x)
        dense = TensorDict({"0": {"q": x}}, batch_size=[2])
        result = dense.add(td, default=zero)
        assert result["p", "m", "n", "a"].equal(x)
        assert result["0", "q"].equal(2 * x)

    def test_arithmetic_other_stack_dim_grad(self):
        # #4075: the gradients reach the entry that was used
        a = self._stack_of_values(torch.zeros(2, 2), 1, "nested")
        b = self._stack_of_values(torch.ones(2, 2), 0, "nested").requires_grad_()
        weight = torch.arange(4.0).view(2, 2)
        ((a + b)["m", "n", "x"] * weight).sum().backward()
        members = b["m", "n"].tensordicts
        assert torch.stack([td["x"].grad for td in members]).equal(weight)

    def test_data_setter_same_stack_dim_shares(self):
        # #4075: with the same stack dim, td.data = other still shares the
        # storage of other
        a = self._stack_of_values(torch.zeros(2, 2), 1, "nested")
        b = self._stack_of_values(torch.ones(2, 2), 1, "nested")
        a.data = b
        for dest, source in zip(a["m", "n"].tensordicts, b["m", "n"].tensordicts):
            assert dest["x"].data_ptr() == source["x"].data_ptr()

    @pytest.mark.parametrize("kind", ["stack", "nested", "tensorclass", "typed"])
    @pytest.mark.parametrize("shape", [(1, 3), (2, 3)])
    def test_inplace_op_larger_batch_warns(self, kind, shape):
        # #4178: an operand with a larger batch size leaves the stack as it is,
        # and the result is a copy: one warning, as this raises from 0.18
        values = torch.arange(1.0, 4.0)
        stack = lazy_stack([TensorDict(x=v) for v in values.clone()])
        td, key = stack, "x"
        if kind == "nested":
            td, key = TensorDict(n=stack, batch_size=[3]), ("n", "x")
        elif kind == "tensorclass":
            td = _Class4178.from_tensordict(stack)
        elif kind == "typed":
            td = _Typed4178.from_tensordict(stack)
        x = torch.arange(1.0, 1.0 + math.prod(shape)).view(shape)
        ops = {
            "add_": (lambda td: td.add_(x), values + x),
            "+=": (lambda td: operator.iadd(td, x), values + x),
            "maximum_": (lambda td: td.maximum_(x), values.maximum(x)),
            "lerp_": (lambda td: td.lerp_(x, 0.5), (values + x) / 2),
        }
        for op, expected in ops.values():
            with pytest.warns(FutureWarning, match="TensorDict 0.18") as record:
                result = op(td)
            assert len(record) == 1
            assert record[0].filename == __file__
            assert result.shape == shape
            assert result.get(key).equal(expected)
            assert stack["x"].equal(values)

    def test_inplace_op_larger_batch_partly_written(self):
        # #4178: beside the stack, a tensor is written
        x = torch.ones(1, 3)
        stack = lazy_stack([TensorDict(x=torch.tensor(0.0)) for _ in range(3)])
        td = TensorDict(y=torch.zeros(3), n=stack, batch_size=[3])
        with pytest.warns(FutureWarning, match="TensorDict 0.18"):
            td.add_(x)
        assert (td["y"] == 1).all()
        assert (stack["x"] == 0).all()

    def test_inplace_op_larger_batch_shadowed_values(self):
        # #4178: a field that hides values() does not break the check
        members = [_Values4178(values=torch.tensor(float(i))) for i in range(3)]
        td = TensorDict(n=LazyStackedTensorDict(*members), batch_size=[3])
        with pytest.warns(FutureWarning, match="TensorDict 0.18"):
            result = td.add_(torch.ones(1, 3))
        assert result["n"].get("values").tolist() == [[1, 2, 3]]

    def test_inplace_op_larger_batch_no_warning(self):
        # #4178: no warning if the call raises, if it writes every entry, or if
        # there is no element to write
        ragged = lazy_stack([TensorDict(x=torch.zeros(i)) for i in (1, 2)])
        with pytest.raises(RuntimeError, match="unsupported operation"):
            ragged.add_(torch.ones(2, 2))
        ragged.add_(torch.ones(1, 2))
        assert all((td["x"] == 1).all() for td in ragged.tensordicts)
        empty = lazy_stack([TensorDict(), TensorDict()])
        assert empty.add_(torch.ones(3, 2)).shape == (3, 2)
        # also beside a tensor, which is written
        empty = lazy_stack([TensorDict(x=torch.zeros(0)) for _ in range(2)])
        td = TensorDict(y=torch.zeros(2), n=empty, batch_size=[2])
        td.add_(torch.ones(1, 2))
        assert (td["y"] == 1).all()
        # a view of a view writes into the tensordict
        td = TensorDict(x=torch.zeros(2, 2, 3), batch_size=[2, 2, 3])
        td._get_sub_tensordict(0)._get_sub_tensordict(1).add_(torch.ones(1, 3))
        assert (td["x"][0, 1] == 1).all()

    def test_auto_device(self):
        # The device of a lazy stack is read from its members, so auto_device_
        # sets it on them, also when the lazy stack is nested in a tensordict.
        cpu = torch.device("cpu")
        stack = lazy_stack([TensorDict(a=torch.zeros(2)), TensorDict(a=torch.zeros(2))])
        assert stack.auto_device_() is stack
        assert stack.device == cpu
        assert [td.device for td in stack.tensordicts] == [cpu, cpu]

        td = TensorDict(
            x=torch.zeros(2),
            stack=lazy_stack(
                [TensorDict(a=torch.zeros(2)), TensorDict(a=torch.zeros(2))]
            ),
            batch_size=[2],
        )
        assert td.auto_device_().device == cpu
        assert td["stack"].device == cpu

        # Members whose leaves have different shapes, which cannot be stacked
        stack = lazy_stack([TensorDict(a=torch.zeros(2)), TensorDict(a=torch.zeros(3))])
        assert stack.auto_device_().device == cpu

    @set_list_to_stack(True)
    def test_best_intention_stack(self):
        td0 = TensorDict({"a": 1, "b": TensorDict({"c": 2}, [])}, [])
        td1 = TensorDict({"a": 1, "b": TensorDict({"d": 2}, [])}, [])
        with set_lazy_legacy(False):
            td = LazyStackedTensorDict.maybe_dense_stack([td0, td1])
        assert isinstance(td, TensorDict)
        assert isinstance(td.get("b"), LazyStackedTensorDict)
        td1 = TensorDict({"a": 1, "b": TensorDict({"c": [2]}, [])}, [])
        with set_lazy_legacy(False):
            td = LazyStackedTensorDict.maybe_dense_stack([td0, td1])
        assert isinstance(td, TensorDict)
        assert isinstance(td.get("b"), LazyStackedTensorDict)

    @pytest.mark.parametrize("batch_size", [(), (2,), (1, 2)])
    @pytest.mark.parametrize("cat_dim", [0, 1, 2])
    def test_cat_lazy_stack(self, batch_size, cat_dim):
        if cat_dim > len(batch_size):
            return
        td_lazy = self.nested_lazy_het_td(batch_size)["lazy"]
        assert isinstance(td_lazy, LazyStackedTensorDict)
        res = torch.cat([td_lazy], dim=cat_dim)
        assert assert_allclose_td(res, td_lazy)
        assert res is not td_lazy
        td_lazy_clone = td_lazy.clone()
        data_ptr_set_before = {val.data_ptr() for val in decompose(td_lazy)}
        res = torch.cat([td_lazy_clone], dim=cat_dim, out=td_lazy)
        data_ptr_set_after = {val.data_ptr() for val in decompose(td_lazy)}
        assert data_ptr_set_after == data_ptr_set_before
        assert res is td_lazy
        assert assert_allclose_td(res, td_lazy_clone)

        td_lazy_2 = td_lazy.clone()
        td_lazy_2.apply_(lambda x: x + 1)

        res = torch.cat([td_lazy, td_lazy_2], dim=cat_dim)
        assert res.stack_dim == len(batch_size)
        assert res.shape[cat_dim] == td_lazy.shape[cat_dim] + td_lazy_2.shape[cat_dim]
        index = (slice(None),) * cat_dim + (slice(0, td_lazy.shape[cat_dim]),)
        assert assert_allclose_td(res[index], td_lazy)
        index = (slice(None),) * cat_dim + (slice(td_lazy.shape[cat_dim], None),)
        assert assert_allclose_td(res[index], td_lazy_2)

        res = torch.cat([td_lazy, td_lazy_2], dim=cat_dim)
        assert res.stack_dim == len(batch_size)
        assert res.shape[cat_dim] == td_lazy.shape[cat_dim] + td_lazy_2.shape[cat_dim]
        index = (slice(None),) * cat_dim + (slice(0, td_lazy.shape[cat_dim]),)
        assert assert_allclose_td(res[index], td_lazy)
        index = (slice(None),) * cat_dim + (slice(td_lazy.shape[cat_dim], None),)
        assert assert_allclose_td(res[index], td_lazy_2)

        if cat_dim != len(batch_size):  # cat dim is not stack dim
            batch_size = list(batch_size)
            batch_size[cat_dim] *= 2
            td_lazy_dest = self.nested_lazy_het_td(batch_size)["lazy"]
            data_ptr_set_before = {val.data_ptr() for val in decompose(td_lazy_dest)}
            res = torch.cat([td_lazy, td_lazy_2], dim=cat_dim, out=td_lazy_dest)
            data_ptr_set_after = {val.data_ptr() for val in decompose(td_lazy_dest)}
            assert data_ptr_set_after == data_ptr_set_before
            assert res is td_lazy_dest
            index = (slice(None),) * cat_dim + (slice(0, td_lazy.shape[cat_dim]),)
            assert assert_allclose_td(res[index], td_lazy)
            index = (slice(None),) * cat_dim + (slice(td_lazy.shape[cat_dim], None),)
            assert assert_allclose_td(res[index], td_lazy_2)

    @pytest.mark.parametrize("num_inputs", [2, 3])
    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize("out_stack_dim", [0, 1])
    @pytest.mark.parametrize("cat_dim", [0, 1])
    @pytest.mark.parametrize("batch_dims", [2, 3])
    def test_cat_lazy_stack_out(
        self, num_inputs, stack_dim, out_stack_dim, cat_dim, batch_dims
    ):
        # The members of out have the same shapes, so they could be stacked densely
        inputs = []
        for i in range(num_inputs):
            batch_size = [2, 3, 2][:batch_dims]
            batch_size[cat_dim] = i + 1
            td = TensorDict(
                {
                    "a": torch.randn(*batch_size, 4),
                    ("nested", "b"): torch.randn(batch_size),
                },
                batch_size,
            )
            inputs.append(td.to_lazystack(stack_dim))
        expected = torch.cat([td.to_tensordict() for td in inputs], cat_dim)
        out = lazy_stack(
            [td.clone() for td in torch.zeros_like(expected).unbind(out_stack_dim)],
            out_stack_dim,
        )
        data_ptrs = [td["a"].data_ptr() for td in out.tensordicts]

        assert torch.cat(inputs, cat_dim, out=out) is out
        assert [td["a"].data_ptr() for td in out.tensordicts] == data_ptrs
        assert assert_allclose_td(out, expected)

    @pytest.mark.parametrize("empty_lazy", [False, True])
    @pytest.mark.parametrize("empty_first", [False, True])
    def test_cat_lazy_stack_out_zero_size(self, empty_lazy, empty_first):
        # An input with size 0 along the stack dim fills no member of out
        td = TensorDict(a=torch.arange(6.0).view(2, 3), batch_size=[2, 3])
        empty = TensorDict(a=torch.zeros(0, 3), batch_size=[0, 3])
        if empty_lazy:
            empty = LazyStackedTensorDict(stack_dim=0, batch_size=[3])
        inputs = [td.to_lazystack(0), empty]
        if empty_first:
            inputs = inputs[::-1]
        out = lazy_stack(
            [TensorDict(a=torch.zeros(3), batch_size=[3]) for _ in range(2)]
        )
        assert torch.cat(inputs, 0, out=out) is out
        assert (out["a"] == td["a"]).all()

    def test_cat_mixed_lazy_dense_stack_dim(self):
        td_lazy = LazyStackedTensorDict(
            *[
                TensorDict({"a": torch.full((2, 3), float(i))}, [2, 3])
                for i in range(2)
            ],
            stack_dim=0,
        )
        td_dense = TensorDict(
            {"a": torch.arange(12, dtype=torch.float).reshape(2, 2, 3)},
            [2, 2, 3],
        )

        res = torch.cat([td_lazy, td_dense], dim=0)
        assert isinstance(res, LazyStackedTensorDict)
        assert res.stack_dim == 0
        assert res.batch_size == torch.Size([4, 2, 3])
        assert len(res.tensordicts) == 4
        assert assert_allclose_td(res[:2], td_lazy)
        assert assert_allclose_td(res[2:], td_dense)

        res = torch.cat([td_dense, td_lazy], dim=0)
        assert isinstance(res, LazyStackedTensorDict)
        assert res.stack_dim == 0
        assert res.batch_size == torch.Size([4, 2, 3])
        assert len(res.tensordicts) == 4
        assert assert_allclose_td(res[:2], td_dense)
        assert assert_allclose_td(res[2:], td_lazy)

    @pytest.mark.parametrize("cat_dim", [1, -2])
    def test_cat_mixed_lazy_dense_non_stack_dim(self, cat_dim):
        td_lazy = LazyStackedTensorDict(
            *[
                TensorDict({"a": torch.full((2, 3), float(i))}, [2, 3])
                for i in range(2)
            ],
            stack_dim=0,
        )
        td_dense = TensorDict(
            {"a": torch.arange(18, dtype=torch.float).reshape(2, 3, 3)},
            [2, 3, 3],
        )

        res = torch.cat([td_lazy, td_dense], dim=cat_dim)
        assert isinstance(res, LazyStackedTensorDict)
        assert res.stack_dim == 0
        assert res.batch_size == torch.Size([2, 5, 3])
        dense_lazy = td_dense.to_lazystack(0)
        for i, sub_td in enumerate(res.tensordicts):
            expected = torch.cat([td_lazy.tensordicts[i], dense_lazy.tensordicts[i]], 0)
            assert assert_allclose_td(sub_td, expected)

    def test_cat_mixed_lazy_dense_preserves_non_densifiable_lazy_stack(self):
        td_lazy = LazyStackedTensorDict(
            TensorDict({"a": torch.ones(1), "only0": torch.zeros(1)}, []),
            TensorDict({"a": torch.ones(2), "only1": torch.zeros(1)}, []),
            stack_dim=0,
        )
        td_dense = TensorDict(
            {
                "a": torch.full((1, 3), 3.0),
                "dense_only": torch.ones(1, 4),
            },
            [1],
        )

        res = torch.cat([td_lazy, td_dense], dim=0)
        assert isinstance(res, LazyStackedTensorDict)
        assert res.stack_dim == 0
        assert res.batch_size == torch.Size([3])
        assert len(res.tensordicts) == 3
        assert [item.shape for item in res.get("a", as_list=True)] == [
            torch.Size([1]),
            torch.Size([2]),
            torch.Size([3]),
        ]
        assert "dense_only" in res.tensordicts[2].keys()

    def test_cat_mixed_lazy_zero_length_dense_stack_dim(self):
        td_lazy = LazyStackedTensorDict(
            *[TensorDict({"a": torch.full((2,), float(i))}, [2]) for i in range(2)],
            stack_dim=0,
        )
        td_dense_empty = TensorDict({"a": torch.empty(0, 2)}, [0, 2])

        res = torch.cat([td_lazy, td_dense_empty], dim=0)
        assert isinstance(res, LazyStackedTensorDict)
        assert res.batch_size == torch.Size([2, 2])
        assert len(res.tensordicts) == 2
        assert assert_allclose_td(res, td_lazy)

        res = torch.cat([td_dense_empty, td_lazy], dim=0)
        assert isinstance(res, LazyStackedTensorDict)
        assert res.batch_size == torch.Size([2, 2])
        assert len(res.tensordicts) == 2
        assert assert_allclose_td(res, td_lazy)

        td_lazy_empty = LazyStackedTensorDict(stack_dim=0, batch_size=[2])
        res = torch.cat([td_dense_empty, td_lazy_empty], dim=0)
        assert isinstance(res, LazyStackedTensorDict)
        assert res.batch_size == torch.Size([0, 2])
        assert len(res.tensordicts) == 0

    def test_cat_mixed_lazy_dense_non_stack_dim_mismatched_slices(self):
        td_lazy = LazyStackedTensorDict(
            *[TensorDict({"a": torch.full((2,), float(i))}, [2]) for i in range(2)],
            stack_dim=0,
        )
        td_dense = TensorDict({"a": torch.zeros(3, 2)}, [3, 2])

        with pytest.raises(
            RuntimeError,
            match="same number of stacked tensordicts",
        ):
            torch.cat([td_lazy, td_dense], dim=1)

    def test_cat_mixed_lazy_dense_out_dense(self):
        td_lazy = LazyStackedTensorDict(
            *[
                TensorDict({"a": torch.full((2, 3), float(i))}, [2, 3])
                for i in range(2)
            ],
            stack_dim=0,
        )
        td_dense = TensorDict(
            {"a": torch.arange(12, dtype=torch.float).reshape(2, 2, 3)},
            [2, 2, 3],
        )
        out = TensorDict({"a": torch.empty(4, 2, 3)}, [4, 2, 3])

        res = torch.cat([td_lazy, td_dense], dim=0, out=out)
        assert res is out
        assert assert_allclose_td(
            out,
            TensorDict(
                {"a": torch.cat([td_lazy.get("a"), td_dense.get("a")], 0)},
                [4, 2, 3],
            ),
        )

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize(
        "batch_size,other_batch_size",
        [
            ((2, 3), (4, 2, 3)),
            ((2, 3), (1, 3)),
            ((2, 3), (2, 1)),
            ((2, 1), (2, 4)),
            ((1, 3), (4, 1, 3)),
        ],
    )
    def test_comparison_broadcast(self, stack_dim, batch_size, other_batch_size):
        # Comparisons broadcast the two batch sizes, as for dense tensordicts
        torch.manual_seed(0)
        dense = TensorDict(a=torch.randint(3, (*batch_size, 2)), batch_size=batch_size)
        lazy = lazy_stack(list(dense.unbind(stack_dim)), stack_dim)
        other = TensorDict(
            a=torch.randint(3, (*other_batch_size, 2)), batch_size=other_batch_size
        )
        for op in ("__eq__", "__ne__", "__lt__", "__ge__"):
            result = getattr(lazy, op)(other)
            expected = getattr(dense, op)(other)
            assert result.batch_size == expected.batch_size
            assert torch.equal(result["a"], expected["a"])

    def test_comparison_broadcast_ragged(self):
        lazy = lazy_stack(
            [
                TensorDict(a=torch.zeros(3, 1), batch_size=[3]),
                TensorDict(a=torch.ones(3, 2), batch_size=[3]),
            ]
        )
        others = [
            lazy_stack(
                [
                    TensorDict(a=torch.zeros(4, 3, 1), batch_size=[4, 3]),
                    TensorDict(a=torch.zeros(4, 3, 2), batch_size=[4, 3]),
                ],
                1,
            ),
            lazy_stack(
                [
                    TensorDict(a=torch.zeros(1, 1), batch_size=[1]),
                    TensorDict(a=torch.zeros(1, 2), batch_size=[1]),
                ]
            ),
        ]
        for other in others:
            result = lazy == other
            assert isinstance(result, LazyStackedTensorDict)
            assert result.batch_size == torch.broadcast_shapes(
                lazy.batch_size, other.batch_size
            )
            # the first member holds zeros, the second ones
            assert result[..., 0, :]["a"].all()
            assert not result[..., 1, :]["a"].any()

    @staticmethod
    def _compare_stack(stack_dim, heterogeneous):
        torch.manual_seed(0)
        return lazy_stack(
            [
                TensorDict(
                    a=torch.randint(3, (4, 2)),
                    n=TensorDict(
                        b=torch.randint(3, (4, i + 1) if heterogeneous else (4,)),
                        batch_size=[4],
                    ),
                    batch_size=[4],
                )
                for i in range(3)
            ],
            stack_dim,
        )

    @pytest.mark.parametrize("heterogeneous", [False, True])
    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize(
        "op",
        [
            "__eq__",
            "__ne__",
            "__lt__",
            "__le__",
            "__gt__",
            "__ge__",
            "__or__",
            "__xor__",
        ],
    )
    def test_comparison_ops_lazy_result(self, op, stack_dim, heterogeneous):
        # The comparisons run on each member and stack the results lazily
        lazy = self._compare_stack(stack_dim, heterogeneous)
        lazy.lock_()
        for other in (1, lazy.clone()):
            result = getattr(lazy, op)(other)
            assert isinstance(result, LazyStackedTensorDict)
            assert result.stack_dim == stack_dim
            assert result.batch_size == lazy.batch_size
            assert not result.is_locked
            for member, td in zip(result.tensordicts, lazy.tensordicts):
                expected = getattr(td, op)(
                    other if isinstance(other, int) else td.clone()
                )
                assert (member == expected).all()
            if not heterogeneous:
                dense_other = other if isinstance(other, int) else other.to_tensordict()
                expected = getattr(lazy.to_tensordict(), op)(dense_other)
                assert (result.to_tensordict() == expected).all()

    @pytest.mark.parametrize("operand", [None, "abc"])
    def test_comparison_unsupported_operand(self, operand):
        # == and != return a bool, as on TensorDict; the other ops raise
        lazy = self._compare_stack(0, False)
        assert (lazy == operand) is False
        assert (lazy != operand) is True
        for op in ("__lt__", "__le__", "__gt__", "__ge__", "__or__", "__xor__"):
            with pytest.raises(ValueError, match=f"Incompatible value .* for op {op}"):
                getattr(lazy, op)(operand)

    def test_comparison_prefix_tensor_stack_dim1(self):
        # A tensor of the batch shape up to the stack dim goes to each member
        lazy = self._compare_stack(1, False)
        assert lazy.batch_size == (4, 3)
        other = torch.ones(4, dtype=torch.long)
        result = lazy == other
        assert isinstance(result, LazyStackedTensorDict)
        assert result.batch_size == (4, 3)
        for member, td in zip(result.tensordicts, lazy.tensordicts):
            assert (member == (td == other)).all()

    @pytest.mark.parametrize("op", ["__eq__", "__lt__", "__or__"])
    @pytest.mark.parametrize("shape", ["batch", "ends in 1", "starts with 1"])
    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_comparison_full_batch_tensor(self, stack_dim, shape, op):
        # A tensor that broadcasts to the batch shape is split along the stack
        # dim, as TensorDict pairs it with its rows
        lazy = self._compare_stack(stack_dim, False)
        other_shape = {
            "batch": lazy.shape,
            "ends in 1": (*lazy.shape[:-1], 1),
            "starts with 1": (1, *lazy.shape[1:]),
        }[shape]
        other = torch.arange(math.prod(other_shape)).view(other_shape) % 3
        result = getattr(lazy, op)(other)
        assert isinstance(result, LazyStackedTensorDict)
        assert result.stack_dim == stack_dim
        expected = getattr(lazy.to_tensordict(), op)(other)
        assert result.batch_size == expected.batch_size == lazy.batch_size
        assert (result.to_tensordict() == expected).all()

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_comparison_dict_operand(self, stack_dim):
        # A dict is read with the batch size of the stack
        lazy = self._compare_stack(stack_dim, False)
        other = lazy.to_tensordict().apply(torch.ones_like).to_dict()
        result = lazy == other
        assert isinstance(result, LazyStackedTensorDict)
        assert result.stack_dim == stack_dim
        expected = lazy.to_tensordict() == other
        assert (result.to_tensordict() == expected).all()

    def test_comparison_broadcast_error(self):
        lazy = self._compare_stack(1, False)
        other = TensorDict(a=torch.ones(5, 2, dtype=torch.long), batch_size=[5])
        with pytest.raises(
            RuntimeError,
            match=r"Could not compare tensordicts with shapes torch.Size\(\[4, 3\]\) "
            r"and torch.Size\(\[5\]\)",
        ):
            _ = lazy == other

    @pytest.mark.parametrize("device", [None, *get_available_devices()])
    @pytest.mark.parametrize("use_file", [False, True])
    def test_consolidate(self, device, use_file, tmpdir):
        td = TensorDict(
            {
                "a": torch.arange(3).expand(1, 3).clone(),
                "b": {"c": torch.arange(3, dtype=torch.double).expand(1, 3).clone()},
                "d": "a string!",
            },
            device=device,
            batch_size=[1, 3],
        )
        td = LazyStackedTensorDict(*td.unbind(1), stack_dim=1)

        if not use_file:
            td_c = td.consolidate()
            assert td_c.device == device
        else:
            filename = Path(tmpdir) / "file.mmap"
            td_c = td.consolidate(filename=filename)
            assert td_c.device == torch.device("cpu")
            assert (TensorDict.from_consolidated(filename) == td_c).all()
        assert hasattr(td_c, "_consolidated")
        assert type(td_c) == type(td)  # noqa
        assert (td.to(td_c.device) == td_c).all()
        assert td["d"] == [["a string!"] * 3]
        assert td_c["d"] == [["a string!"] * 3]

        storage = td_c._consolidated["storage"]
        storage *= 0
        assert (td.to(td_c.device) != td_c).any()

        filename = Path(tmpdir) / "file.pkl"
        torch.save(td, filename)
        tdload = torch.load(filename, weights_only=False)
        assert (td == tdload).all()

        td_c = td.consolidate()
        torch.save(td_c, filename)
        tdload = torch.load(filename, weights_only=False)
        assert (td == tdload).all()

        def check_id(a, b):
            if isinstance(a, (torch.Size, str)):
                assert a == b
            if isinstance(a, torch.Tensor):
                assert (a == b).all()

        torch.utils._pytree.tree_map(check_id, td_c._consolidated, tdload._consolidated)
        assert tdload.is_consolidated()

    @pytest.mark.parametrize("device", [None, *get_available_devices()])
    @pytest.mark.parametrize("use_file", [False, True])
    @pytest.mark.parametrize("num_threads", [0, 1, 4])
    def test_consolidate_njt(self, device, use_file, tmpdir, num_threads):
        td = TensorDict(
            {
                "a": torch.arange(3).expand(4, 3).clone(),
                "b": {"c": torch.arange(3, dtype=torch.double).expand(4, 3).clone()},
                "d": "a string!",
                "njt": torch.nested.nested_tensor_from_jagged(
                    torch.arange(10, device=device),
                    offsets=torch.tensor([0, 2, 5, 8, 10], device=device),
                ),
                "njt_lengths": torch.nested.nested_tensor_from_jagged(
                    torch.arange(10, device=device),
                    offsets=torch.tensor([0, 2, 5, 8, 10], device=device),
                    lengths=torch.tensor([2, 3, 3, 2], device=device),
                ),
            },
            device=device,
            batch_size=[4],
        )

        if not use_file:
            td_c = td.consolidate(num_threads=num_threads)
            assert td_c.device == device
        else:
            filename = Path(tmpdir) / "file.mmap"
            td_c = td.consolidate(filename=filename, num_threads=num_threads)
            assert td_c.device == torch.device("cpu")
            assert assert_allclose_td(TensorDict.from_consolidated(filename), td_c)
        assert hasattr(td_c, "_consolidated")
        assert type(td_c) == type(td)  # noqa
        assert td_c["d"] == "a string!"

        assert_allclose_td(td.to(td_c.device), td_c)

        tdload_make, tdload_data = _reduce_td(td)
        tdload = tdload_make(*tdload_data)
        assert (td == tdload).all()

        td_c = td.consolidate(num_threads=num_threads)
        tdload_make, tdload_data = _reduce_td(td_c)
        tdload = tdload_make(*tdload_data)
        assert assert_allclose_td(td, tdload)

        def check_id(a, b):
            if isinstance(a, (torch.Size, str)):
                assert a == b
            if isinstance(a, torch.Tensor):
                assert (a == b).all()

        torch.utils._pytree.tree_map(check_id, td_c._consolidated, tdload._consolidated)
        assert tdload.is_consolidated()
        assert tdload["njt_lengths"]._lengths is not None

    @pytest.mark.parametrize("device", [None, *get_available_devices()])
    @pytest.mark.parametrize("num_threads", [0, 1, 4])
    def test_consolidate_njt_ragged_idx(self, device, num_threads):
        ragged_tensors = [torch.randn(20, 10, i, device=device) for i in range(1, 5)]
        ragged = torch.nested.as_nested_tensor(ragged_tensors, layout=torch.jagged)
        ragged_td = TensorDict({"ragged": ragged}, batch_size=[len(ragged_tensors)])
        ragged_td_c = ragged_td.consolidate(num_threads=num_threads)
        buffer = io.BytesIO()
        pickle.dump(ragged_td_c, buffer)
        buffer.seek(0)
        ragged_td_load = pickle.load(buffer)
        assert ragged_td_load["ragged"]._ragged_idx == ragged._ragged_idx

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
        td = LazyStackedTensorDict(*td.unbind(1), stack_dim=1)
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
        assert td_c_device["d"] == [["a string!"] * 3]
        assert len(dataptrs) == 1

    @pytest.mark.skipif(
        not torch.cuda.is_available() and not is_npu_available(),
        reason="no cuda or npu device detected",
    )
    def test_consolidate_to_device_njt(self):
        td = TensorDict(
            {
                "a": torch.arange(3).expand(4, 3).clone(),
                "d": "a string!",
                "njt": torch.nested.nested_tensor_from_jagged(
                    torch.arange(10), offsets=torch.tensor([0, 2, 5, 8, 10])
                ),
                "njt_lengths": torch.nested.nested_tensor_from_jagged(
                    torch.arange(10),
                    offsets=torch.tensor([0, 2, 5, 8, 10]),
                    lengths=torch.tensor([2, 3, 3, 2]),
                ),
            },
            device="cpu",
            batch_size=[4],
        )
        device = torch.device(f"{cur_device}:0")
        td_c = td.consolidate()
        assert td_c.device == torch.device("cpu")
        td_c_device = td_c.to(device)
        assert td_c_device.device == device
        assert td_c_device.is_consolidated()
        dataptrs = set()
        for tensor in td_c_device.values(True, True, is_leaf=_NESTED_TENSORS_AS_LISTS):
            assert tensor.device == device
            if tensor.is_nested:
                vals = tensor._values
                dataptrs.add(vals.untyped_storage().data_ptr())
                offsets = tensor._offsets
                dataptrs.add(offsets.untyped_storage().data_ptr())
                lengths = tensor._lengths
                if lengths is not None:
                    dataptrs.add(lengths.untyped_storage().data_ptr())
            else:
                dataptrs.add(tensor.untyped_storage().data_ptr())
        assert len(dataptrs) == 1
        assert assert_allclose_td(td_c_device.cpu(), td)
        assert td_c_device["njt_lengths"]._lengths is not None

    @staticmethod
    def _consolidate_unlock_members(tensorclass=False, batch=()):
        cls = _Pair if tensorclass else TensorDict
        return [
            cls(
                x=torch.full((*batch, 3), float(i)),
                y=torch.full((*batch, 3), float(i + 5)),
                batch_size=batch,
            )
            for i in range(2)
        ]

    @pytest.mark.parametrize("tensorclass", [False, True])
    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize("write", ["stack", "member", "with", "relock"])
    def test_consolidate_unlock_replace(self, tensorclass, stack_dim, write):
        # #3738: unlock_() kept the consolidated record of a lazy stack. A
        # pickle then stored the values from before a later write, and
        # to(device) read the new leaves at their offsets in the old storage.
        members = self._consolidate_unlock_members(tensorclass, batch=(4,))
        out = lazy_stack(members, dim=stack_dim).consolidate()
        assert out.is_consolidated()
        assert out.is_locked
        new = torch.full(out.get("x").shape, 7.0)
        y = out.get("y").clone()
        if write == "with":
            with out.unlock_():
                out.set("x", new)
            assert out.is_locked
        elif write == "member":
            out.unlock_()
            for member, value in zip(out.tensordicts, new.unbind(stack_dim)):
                member.set("x", value)
        else:
            out.unlock_()
            out.set("x", new)
            if write == "relock":
                out.lock_()
        for result in (
            pickle.loads(pickle.dumps(out)),
            out.to("cpu"),
            out.consolidate(),
            pickle.loads(pickle.dumps(out.consolidate())),
        ):
            assert type(result) is type(out)
            assert result.batch_size == out.batch_size
            assert (result.get("x") == new).all()
            assert (result.get("y") == y).all()
        buffer = io.BytesIO()
        torch.save(out, buffer)
        buffer.seek(0)
        loaded = torch.load(buffer, weights_only=False)
        assert (loaded.get("x") == new).all()
        assert (loaded.get("y") == y).all()
        # A new consolidate() builds a new storage, and the stack is as before
        again = out.consolidate()
        assert again is not out
        assert again.is_consolidated()
        assert again.is_locked
        assert not out.is_consolidated()
        if not out.is_locked:
            assert (out.to("cpu", inplace=True).get("x") == new).all()
        assert (out.get("x") == new).all()
        assert (out.get("y") == y).all()

    @pytest.mark.parametrize("write", ["add", "delete"])
    def test_consolidate_unlock_add_delete(self, write):
        # #3738: an entry added after unlock_() was missing from the pickle,
        # and a deleted one was still in it.
        out = lazy_stack(self._consolidate_unlock_members()).consolidate()
        out.unlock_()
        if write == "add":
            out["z"] = torch.full((2, 3), 7.0)
        else:
            del out["x"]
        expected = out.to_tensordict()
        assert set(expected.keys()) == ({"x", "y", "z"} if write == "add" else {"y"})
        for result in (
            pickle.loads(pickle.dumps(out)),
            out.to("cpu"),
            out.consolidate(),
        ):
            assert isinstance(result, LazyStackedTensorDict)
            assert set(result.keys()) == set(expected.keys())
            assert (result.to_tensordict() == expected).all()

    def test_consolidate_unlock_nested_lazy(self):
        # #3738, for a lazy stack of lazy stacks
        members = self._consolidate_unlock_members()
        out = lazy_stack(
            [lazy_stack(members), lazy_stack([member + 2 for member in members])]
        ).consolidate()
        out.unlock_()
        new = torch.full((2, 2, 3), 7.0)
        out["x"] = new
        y = torch.tensor([5.0, 6.0, 7.0, 8.0]).reshape(2, 2, 1).expand(2, 2, 3)
        for result in (pickle.loads(pickle.dumps(out)), out.to("cpu")):
            assert isinstance(result, LazyStackedTensorDict)
            assert (result["x"] == new).all()
            assert (result["y"] == y).all()
        assert not out.is_consolidated()

    @pytest.mark.parametrize("tensorclass", [False, True])
    def test_consolidate_unlock_matches_dense(self, tensorclass):
        # unlock_() ends the consolidated state of a lazy stack, as it does
        # for the dense tensordict with the same content (#3738).
        members = self._consolidate_unlock_members(tensorclass)
        lazy = lazy_stack(members).consolidate().unlock_()
        dense = torch.stack(members).consolidate().unlock_()
        for td in (lazy, dense):
            assert not td.is_consolidated()
            assert not td.is_locked
            for result in (pickle.loads(pickle.dumps(td)), td.to("cpu")):
                assert type(result) is type(td)
                assert not result.is_consolidated()
                assert not result.is_locked
                assert (result == dense).all()
            again = td.consolidate()
            assert again is not td
            assert again.is_consolidated()
            assert again.is_locked
            assert (again == dense).all()
            # Locked again, it is a locked tensordict that is not consolidated
            td.lock_()
            assert not td.is_consolidated()
            with pytest.raises(RuntimeError, match="Cannot modify locked"):
                td.to("cpu", inplace=True)
            with pytest.raises(RuntimeError, match="Cannot modify locked"):
                td.consolidate(inplace=True)
            assert (td == again).all()

    def test_consolidate_lazy_stack_keeps_record(self):
        # What #3738 leaves alone: a consolidated lazy stack that stays locked
        # keeps its storage through writes in place, and its unpickled copy,
        # which is not locked, takes a write without unlock_().
        out = lazy_stack(self._consolidate_unlock_members()).consolidate()
        storage = out._consolidated["storage"]
        out.set_("x", torch.full((2, 3), 7.0))
        assert out.is_consolidated()
        assert out.is_locked
        assert out._consolidated["storage"] is storage
        assert out.consolidate() is out
        loaded = pickle.loads(pickle.dumps(out))
        assert loaded.is_consolidated()
        assert not loaded.is_locked
        assert (loaded["x"] == 7).all()
        loaded["x"] = torch.full((2, 3), 8.0)
        assert not loaded.is_consolidated()
        assert (pickle.loads(pickle.dumps(loaded))["x"] == 8).all()
        assert (loaded.to("cpu")["x"] == 8).all()

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize("method", ["append", "insert", "extend"])
    @pytest.mark.parametrize("nested", [False, True])
    def test_consolidate_unpickled_add_members(self, stack_dim, method, nested):
        # #3867: after append, insert or extend on an unpickled consolidated
        # lazy stack, is_consolidated() stayed True, pickle and torch.save
        # dropped the new member, and to("cpu") read another member's values.
        members = [
            TensorDict(x=torch.full((2,), float(i)), batch_size=[2]) for i in (1, 2)
        ]
        stack = lazy_stack(members, stack_dim)
        if nested:
            loaded = pickle.loads(pickle.dumps(TensorDict(s=stack).consolidate()))
            out = loaded["s"]
        else:
            loaded = out = pickle.loads(pickle.dumps(stack.consolidate()))
        assert loaded.is_consolidated()
        new = TensorDict(x=torch.full((2,), 9.0), batch_size=[2])
        if method == "append":
            out.append(new)
            values = [1.0, 2.0, 9.0]
        elif method == "insert":
            out.insert(1, new)
            values = [1.0, 9.0, 2.0]
        else:
            out.extend([new, new.clone()])
            values = [1.0, 2.0, 9.0, 9.0]
        expected = torch.stack([torch.full((2,), v) for v in values], stack_dim)
        buffer = io.BytesIO()
        torch.save(loaded, buffer)
        buffer.seek(0)
        for result in (
            pickle.loads(pickle.dumps(loaded)),
            torch.load(buffer, weights_only=False),
            loaded.to("cpu"),
            loaded.consolidate(),
        ):
            if nested:
                result = result["s"]
            assert isinstance(result, LazyStackedTensorDict)
            torch.testing.assert_close(result["x"], expected)
        assert not out.is_consolidated()
        assert not loaded.is_consolidated()

    def test_batch_size_equal_list(self):
        lazy = lazy_stack(
            [TensorDict(a=torch.zeros(3), batch_size=[3]) for _ in range(2)]
        )
        sub = _SubTensorDict(
            TensorDict(a=torch.zeros(4, 3), batch_size=[4, 3]), (slice(0, 2),)
        )
        nontensor = lazy_stack(
            [
                lazy_stack([NonTensorData("a"), NonTensorData("b"), NonTensorData("c")])
                for _ in range(2)
            ]
        )
        for td in (lazy, sub, nontensor):
            td.batch_size = torch.Size([2, 3])
            td.batch_size = [2, 3]
            td.batch_size = (2, 3)
            for new_batch_size in ([2], 3, None, [2.0]):
                with pytest.raises(RuntimeError, match="Modifying the batch size"):
                    td.batch_size = new_batch_size
            assert td.batch_size == torch.Size([2, 3])

    def test_create_empty(self):
        td = LazyStackedTensorDict(stack_dim=0)
        assert td.device is None
        assert td.shape == torch.Size([0])
        td = LazyStackedTensorDict(stack_dim=1, batch_size=[1, 2], device="cpu")
        assert td.device == torch.device("cpu")
        assert td.shape == torch.Size([1, 0, 2])
        for clone in (td.clone(), td.clone(recurse=False)):
            assert clone.shape == torch.Size([1, 0, 2])
            assert clone.device == torch.device("cpu")

    def test_create_empty_state(self):
        # as on an empty TensorDict
        empty = LazyStackedTensorDict(stack_dim=0, batch_size=[3], device="cpu")
        assert empty._is_shared is False
        assert empty._is_memmap is False
        assert empty.is_shared() is False
        assert empty.is_memmap() is False
        assert empty.clear_device_() is empty
        assert empty.device is None

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize("names", [None, ["a"]])
    def test_create_empty_names(self, stack_dim, names):
        # A stack without members keeps the names it was built with, and the
        # stack dim has no name.
        td = LazyStackedTensorDict(stack_dim=stack_dim, batch_size=[3], names=names)
        expected = [None] if names is None else list(names)
        expected.insert(stack_dim, None)
        batch_size = [3]
        batch_size.insert(stack_dim, 0)
        assert td.names == expected
        for out in (td.to_tensordict(), td.contiguous(), td.clone()):
            assert out.batch_size == torch.Size(batch_size)
            assert out.names == expected
        refined = ["s", "a"] if stack_dim == 0 else ["a", "s"]
        assert td.refine_names(*refined) is td
        assert td.names == refined
        assert td.to_tensordict().names == refined
        td.names = None
        assert td.names == [None, None]

    # #3451: to_tensordict of a lazy stack of plain TensorDicts stacks each
    # leaf of the members once, without lazy sub-stacks or a clone.
    @pytest.mark.parametrize("stack_dim", [0, 1, -1])
    def test_to_tensordict_stacks_members_leaves(self, stack_dim):
        tds = [
            TensorDict(
                a=torch.full((3, 2), float(i)),
                n=TensorDict(b=torch.full((3, 2, 4), i), batch_size=[3, 2]),
                batch_size=[3],
            )
            for i in range(2)
        ]
        stack = lazy_stack(tds, stack_dim)
        with mock.patch.object(
            LazyStackedTensorDict, "_get_str", side_effect=AssertionError
        ):
            dense = stack.to_tensordict()
        assert type(dense) is TensorDict
        assert dense.batch_size == stack.batch_size
        assert list(dense.keys(True, True)) == ["a", ("n", "b")]
        assert dense["n"].batch_size == stack["n"].batch_size
        for key in ("a", ("n", "b")):
            assert (
                dense.get(key)
                == torch.stack([td.get(key) for td in tds], stack.stack_dim)
            ).all()

    @staticmethod
    def _describe_to_tensordict(make, call):
        # What to_tensordict returns, warns and raises, for the equivalence test
        with torch.random.fork_rng():
            torch.manual_seed(0)
            stack = make()
        # Keep the leaves alive until the call is described: the leaves of a
        # nested lazy stack are temporaries, whose freed storage the result
        # could reuse
        leaves = [
            leaf
            for td in stack.tensordicts
            for leaf in td.values(True, True)
            if isinstance(leaf, torch.Tensor) and not leaf.is_nested
        ]
        ptrs = {leaf.untyped_storage().data_ptr() for leaf in leaves}

        def describe(value):
            if isinstance(value, torch.Tensor):
                return (
                    type(value),
                    value.shape,
                    None if value.is_nested else value.stride(),
                    value.dtype,
                    value.device,
                    value.requires_grad,
                    type(value.grad_fn),
                    None
                    if value.is_nested
                    else value.untyped_storage().data_ptr() in ptrs,
                    None
                    if value.is_nested
                    else (value._is_view(), value._base is None),
                    None if value.is_nested else value.detach().tolist(),
                )
            if is_non_tensor(value):
                return (type(value), value.batch_size, value.tolist())
            return (
                type(value),
                value.batch_size,
                value.device,
                value.is_locked,
                value.names if value._has_names() else None,
                [
                    (key, describe(item))
                    for key, item in value.items(is_leaf=is_leaf_nontensor)
                ],
            )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                out = ("ok", describe(call(stack)))
            except Exception as err:
                # the symbolic sizes of jagged tensors are numbered per tensor
                out = ("err", type(err), re.sub(r"j\d+", "j", str(err)))
        del leaves
        return out, [(w.category, str(w.message)) for w in caught]

    _TO_TENSORDICT_STACKS = {
        "flat": lambda: lazy_stack(
            [TensorDict(a=torch.randn(3, 2), b=torch.arange(3), batch_size=[3])] * 2
        ),
        "nested": lambda: lazy_stack(
            [
                TensorDict(
                    a=torch.randn(3),
                    n=TensorDict(
                        b=torch.randn(3, 2, 4),
                        m=TensorDict(c=torch.randn(3, 2), batch_size=[3, 2]),
                        batch_size=[3, 2],
                    ),
                    batch_size=[3],
                )
                for _ in range(3)
            ],
            1,
        ),
        "stack dim -1": lambda: lazy_stack(
            [TensorDict(a=torch.randn(3, 2, 4), batch_size=[3, 2]) for _ in range(2)],
            -1,
        ),
        "keys in another order": lambda: lazy_stack(
            [
                TensorDict(a=torch.zeros(3), b=torch.ones(3), batch_size=[3]),
                TensorDict(b=torch.ones(3), a=torch.zeros(3), batch_size=[3]),
            ]
        ),
        "exclusive key": lambda: lazy_stack(
            [
                TensorDict(a=torch.zeros(3), batch_size=[3]),
                TensorDict(a=torch.zeros(3), b=torch.ones(3), batch_size=[3]),
            ]
        ),
        "other keys": lambda: lazy_stack(
            [
                TensorDict(a=torch.zeros(3), b=torch.ones(3), batch_size=[3]),
                TensorDict(a=torch.zeros(3), c=torch.ones(3), batch_size=[3]),
            ]
        ),
        "exclusive nested key": lambda: lazy_stack(
            [
                TensorDict(n=TensorDict(a=torch.zeros(3)), batch_size=[3]),
                TensorDict(
                    n=TensorDict(a=torch.zeros(3), b=torch.ones(3)), batch_size=[3]
                ),
            ]
        ),
        "member names": lambda: lazy_stack(
            [TensorDict(a=torch.zeros(3, 2), batch_size=[3], names=["x"])] * 2
        ),
        "stack dim name": lambda: lazy_stack(
            [TensorDict(a=torch.zeros(3, 2), batch_size=[3])] * 2,
            stack_dim_name="s",
        ),
        "non-tensor": lambda: lazy_stack(
            [TensorDict(a=torch.zeros(3), s="x", batch_size=[3]) for _ in range(2)]
        ),
        "nested non-tensor": lambda: lazy_stack(
            [
                TensorDict(
                    a=torch.zeros(3),
                    n=TensorDict(s="x", b=torch.ones(3)),
                    batch_size=[3],
                )
                for _ in range(2)
            ]
        ),
        "tensorclass entry": lambda: lazy_stack(
            [
                TensorDict(
                    a=torch.zeros(3),
                    c=_Pair(x=torch.zeros(3, 2), y=torch.ones(3), batch_size=[3]),
                    batch_size=[3],
                )
                for _ in range(2)
            ]
        ),
        "lazy members": lambda: lazy_stack(
            [
                lazy_stack([TensorDict(a=torch.randn(3), batch_size=[3])] * 2)
                for _ in range(2)
            ]
        ),
        "lazy entry": lambda: lazy_stack(
            [
                TensorDict(
                    n=lazy_stack([TensorDict(a=torch.randn(3)) for _ in range(3)]),
                    batch_size=[3],
                )
                for _ in range(2)
            ]
        ),
        "leaf shapes differ": lambda: lazy_stack(
            [
                TensorDict(a=torch.zeros(3, 2), batch_size=[3]),
                TensorDict(a=torch.zeros(3, 4), batch_size=[3]),
            ]
        ),
        "nested batch sizes differ": lambda: lazy_stack(
            [
                TensorDict(n=TensorDict(a=torch.zeros(3, 2), batch_size=[3, 2])),
                TensorDict(n=TensorDict(a=torch.zeros(3, 2), batch_size=[3])),
            ]
        ),
        "requires grad": lambda: lazy_stack(
            [
                TensorDict(
                    a=torch.zeros(3),
                    b=torch.ones(3, requires_grad=True),
                    batch_size=[3],
                ),
                TensorDict(a=torch.zeros(3), b=torch.ones(3), batch_size=[3]),
            ]
        ),
        "devices": lambda: lazy_stack(
            [TensorDict(a=torch.zeros(3), batch_size=[3], device="cpu")] * 2
        ),
        "nested devices differ": lambda: lazy_stack(
            [
                TensorDict(
                    n=TensorDict(a=torch.zeros(3), batch_size=[3], device="cpu"),
                    batch_size=[3],
                ),
                TensorDict(
                    n=TensorDict(a=torch.zeros(3), batch_size=[3]), batch_size=[3]
                ),
            ]
        ),
        "nested device": lambda: lazy_stack(
            [
                TensorDict(
                    n=TensorDict(a=torch.zeros(3), batch_size=[3], device="cpu"),
                    batch_size=[3],
                )
            ]
            * 2
        ),
        "leaf types": lambda: lazy_stack(
            [
                TensorDict(
                    p=torch.nn.Parameter(torch.zeros(3)),
                    m=MemoryMappedTensor.from_tensor(torch.zeros(3)),
                    batch_size=[3],
                )
            ]
            * 2
        ),
        "leaf layouts": lambda: lazy_stack(
            [
                TensorDict(
                    t=torch.randn(4, 3).T,
                    c=torch.randn(3, 2, 4, 5).to(memory_format=torch.channels_last),
                    e=torch.randn(1, 4).expand(3, 4),
                    batch_size=[3],
                )
                for _ in range(2)
            ]
        ),
        "dtypes differ": lambda: lazy_stack(
            [
                TensorDict(a=torch.zeros(3), b=torch.ones(3, dtype=torch.bool)),
                TensorDict(a=torch.zeros(3, dtype=torch.double), b=torch.ones(3)),
            ]
        ),
        "locked": lambda: lazy_stack(
            [TensorDict(a=torch.zeros(3), n=TensorDict(b=torch.ones(3)))] * 2
        ).lock_(),
        "locked members": lambda: lazy_stack(
            [TensorDict(a=torch.zeros(3), n=TensorDict(b=torch.ones(3))).lock_()] * 2
        ),
        "0-d members": lambda: lazy_stack(
            [TensorDict(a=torch.zeros(()), b=torch.zeros(2))] * 2
        ),
        "empty members": lambda: lazy_stack(
            [TensorDict(batch_size=[3]), TensorDict(batch_size=[3])]
        ),
        "no members": lambda: LazyStackedTensorDict(stack_dim=0, batch_size=[3]),
        "one member": lambda: lazy_stack([TensorDict(a=torch.zeros(3, 2))]),
        "unbatched": lambda: lazy_stack(
            [TensorDict(u=UnbatchedTensor(torch.zeros(4)), batch_size=[3])] * 2
        ),
        "nested tensor": lambda: lazy_stack(
            [
                TensorDict(
                    a=torch.nested.nested_tensor(
                        [torch.zeros(2), torch.zeros(3)], layout=torch.jagged
                    ),
                    batch_size=[2],
                )
            ]
            * 2
        ),
        "tensor subclass": lambda: lazy_stack(
            [TensorDict(a=torch.zeros(3).as_subclass(_SubTensor), batch_size=[3])] * 2
        ),
        "permuted members": lambda: lazy_stack(
            [TensorDict(a=torch.zeros(2, 3), batch_size=[2, 3]).permute(1, 0)] * 2
        ),
        # one member built in inference mode, first or last
        "inference member first": lambda: lazy_stack(
            [
                torch.inference_mode()(
                    lambda: TensorDict(a=torch.randn(3, 2), batch_size=[3])
                )(),
                TensorDict(a=torch.randn(3, 2), batch_size=[3]),
            ]
        ),
        "inference member last": lambda: lazy_stack(
            [
                TensorDict(a=torch.randn(3, 2), batch_size=[3]),
                torch.inference_mode()(
                    lambda: TensorDict(a=torch.randn(3, 2), batch_size=[3])
                )(),
            ]
        ),
        # members built in inference mode, stacked outside it
        "inference members": torch.inference_mode()(
            lambda: lazy_stack(
                [
                    TensorDict(
                        a=torch.randn(3, 2),
                        n=TensorDict(b=torch.ones(3)),
                        batch_size=[3],
                    )
                    for _ in range(2)
                ]
            )
        ),
    }

    # #3451: the dense path of to_tensordict gives what the general path of
    # TensorDictBase gives, and the inputs it does not take keep that path.
    @pytest.mark.parametrize("retain_none", [None, True])
    @pytest.mark.parametrize("case", sorted(_TO_TENSORDICT_STACKS))
    def test_to_tensordict_same_as_general_path(self, case, retain_none):
        make = self._TO_TENSORDICT_STACKS[case]
        out = self._describe_to_tensordict(
            make, lambda stack: stack.to_tensordict(retain_none=retain_none)
        )
        expected = self._describe_to_tensordict(
            make,
            lambda stack: TensorDictBase._to_tensordict(stack, retain_none=retain_none),
        )
        assert out == expected

    # #3509: from_dict keeps a negative stack_dim outside the batch dims as
    # it is; to_tensordict of such a stack raises, or warns, as before #3489
    def test_to_tensordict_negative_stack_dim_raises(self):
        stack = LazyStackedTensorDict.from_dict(
            [{"a": torch.zeros(3, 4, 5)}, {"a": torch.ones(3, 4, 5)}],
            batch_size=[3],
            stack_dim=-3,
        )
        assert stack.stack_dim == -3
        with pytest.raises(RuntimeError, match="batch dimension mismatch"):
            stack.to_tensordict()

    def test_to_tensordict_negative_stack_dim_nested_raises(self):
        # #3509: from_dict keeps a stack dim below the batch dims, which
        # raises an IndexError when the members are stacked, since TensorDict
        # 0.17 (#2148)
        stack = LazyStackedTensorDict.from_dict(
            [{"sub": {"b": torch.full((3, 4, 5), float(i))}} for i in range(2)],
            batch_size=[3],
            stack_dim=-4,
        )
        assert stack.stack_dim == -4
        with pytest.raises(IndexError, match="Dimension out of range"):
            stack.to_tensordict()

    def test_to_tensordict_negative_stack_dim_sub_stack_raises(self):
        # #3509: the sub-stack of such a stack is stacked along its stack dim,
        # which is below the batch dims: an IndexError since TensorDict 0.17
        # (#2148)
        stack = LazyStackedTensorDict.from_dict(
            [
                {"a": torch.zeros(3, 4), "sub": {"b": torch.zeros(3, 4)}}
                for _ in range(2)
            ],
            batch_size=[3],
            stack_dim=-3,
        )
        with pytest.raises(IndexError, match="Dimension out of range"):
            stack.get("sub")
        with pytest.raises(IndexError, match="Dimension out of range"):
            stack.to_tensordict()

    def test_to_tensordict_stack_dim_past_batch_dims_raises(self):
        # #3509: from_dict keeps a positive stack_dim past the batch dims too
        stack = LazyStackedTensorDict.from_dict(
            [{"a": torch.zeros(3, 4)}] * 2, batch_size=[3], stack_dim=2
        )
        assert stack.stack_dim == 2
        with pytest.raises(RuntimeError, match="batch dimension mismatch"):
            stack.to_tensordict()
        nested = LazyStackedTensorDict.from_dict(
            [{"sub": {"b": torch.zeros(3)}}] * 2, batch_size=[3], stack_dim=2
        )
        with pytest.raises(RuntimeError, match="Stack dim 2 is too big"):
            nested.to_tensordict()

    def test_to_tensordict_grad_leaf_is_cloned(self):
        # #3451: a leaf that requires grad is still cloned, as before
        tds = [TensorDict(a=torch.ones(3, requires_grad=True)) for _ in range(2)]
        dense = lazy_stack(tds).to_tensordict()
        assert type(dense["a"].grad_fn).__name__ == "CloneBackward0"
        dense["a"].sum().backward()
        assert all((td["a"].grad == 1).all() for td in tds)

    def test_get_str_cache_while_locked(self):
        # A locked lazy stack caches its sub-stacks, not its leaves
        stack = lazy_stack(
            [TensorDict(a=torch.zeros(3), n=TensorDict(b=torch.ones(3)))] * 2
        ).lock_()
        assert stack.get("n") is stack.get("n")
        assert stack.get("a") is not stack.get("a")
        assert (stack.to_tensordict()["n", "b"] == 1).all()
        assert stack.get("n") is stack.get("n")

    @pytest.mark.parametrize("recurse", [False, True])
    def test_lazy_empty_keeps_member_types(self, recurse):
        # empty() gives a lazy stack of the empty members, each of its own type
        inner = lazy_stack(
            [TensorDict(a=torch.zeros(()), sub=TensorDict()) for _ in range(3)]
        )
        dense = TensorDict(
            a=torch.zeros(3), sub=TensorDict(batch_size=[3]), batch_size=[3]
        )
        lazy = lazy_stack([dense, inner], 1, stack_dim_name="s")
        empty = lazy.empty(recurse)
        assert type(empty) is LazyStackedTensorDict
        assert empty.stack_dim == 1
        assert empty.batch_size == torch.Size([3, 2])
        assert empty.names == [None, "s"]
        assert [type(td) for td in empty.tensordicts] == [
            TensorDict,
            LazyStackedTensorDict,
        ]
        assert empty.tensordicts[1].stack_dim == 0
        assert all(
            td is not member for td, member in zip(empty.tensordicts, lazy.tensordicts)
        )
        assert list(empty.keys(True)) == (["sub"] if recurse else [])

    def test_empty_recurse_leaves_no_reference_cycle(self):
        # empty(recurse=True) frees what it builds by reference counting: a
        # cycle per call would leave garbage for the collector, and the
        # collections it adds can run at any point of the caller's code
        tds = [
            TensorDict(
                a=torch.zeros(2),
                n=TensorDict(b=torch.zeros(2), batch_size=[2]),
                batch_size=[2],
            ),
            TensorDict(
                n=lazy_stack(
                    [
                        TensorDict(a=torch.zeros(2), batch_size=[2]),
                        TensorDict(a=torch.zeros(2), e=torch.ones(2), batch_size=[2]),
                    ]
                ),
                batch_size=[2],
            ),
        ]
        for td in tds:
            td.empty(recurse=True)  # warm up caches
        # freeing what earlier tests left, such as compiled graphs, can leave
        # more garbage
        while gc.collect():
            pass
        gc.disable()
        try:
            for td in tds:
                for _ in range(10):
                    td.empty(recurse=True)
            assert gc.collect() == 0
        finally:
            gc.enable()

    def test_lazy_empty_recurse_drops_member_leaves(self):
        # empty(recurse=True) drops the tensors that only some members of a
        # nested lazy stack hold, as on a lazy stack at the root, and keeps
        # the non-tensor entries, as a dense tensordict does (#2840)
        class MC(TensorClass):
            n: TensorDict

        class Typed(TypedTensorDict):
            n: TensorDictBase

        lazy = lazy_stack(
            [
                TensorDict(a=torch.zeros(2), batch_size=[2]),
                TensorDict(
                    a=torch.zeros(2),
                    e=torch.ones(2),
                    s=TensorDict(x=torch.ones(2, 3), batch_size=[2, 3]),
                    f=NonTensorData("f", batch_size=[2]),
                    batch_size=[2],
                ),
            ],
            1,
            stack_dim_name="m",
        )
        expected = [[], ["f", "s"]]
        assert [sorted(td.keys()) for td in lazy.empty(True).tensordicts] == expected
        stacks = lazy_stack([lazy, lazy.clone()])
        for td, path in (
            (TensorDict(n=lazy, batch_size=[2]), ("n",)),
            (TensorDict(t=TensorDict(n=lazy, batch_size=[2])), ("t", "n")),
            (MC(n=lazy, batch_size=[2]), ("n",)),
            (Typed(n=lazy, batch_size=[2]), ("n",)),
            (TensorDict(n=stacks, batch_size=[2]), ("n",)),
        ):
            for empty in (
                td.empty(recurse=True),
                td.empty(recurse=True, batch_size=td.batch_size),
            ):
                assert type(empty) is type(td)
                nested = empty.get(path)
                assert type(nested) is LazyStackedTensorDict
                assert nested.batch_size == td.get(path).batch_size
                members = nested.tensordicts
                if type(members[0]) is LazyStackedTensorDict:
                    # the stack of stacks
                    assert nested.stack_dim == 0
                    members = [td for stack in members for td in stack.tensordicts]
                else:
                    assert nested.stack_dim == 1
                    assert nested.names == [None, "m"]
                assert [sorted(td.keys()) for td in members] == expected * (
                    len(members) // 2
                )
                assert members[1]["s"].batch_size == torch.Size([2, 3])
                assert members[1]["s"].is_empty()
                assert members[1]["f"] == "f"
                assert not list(empty.keys(True, True))

    def test_lazy_empty_batch_size_list_vs_size(self):
        # the same batch size as a list, a tuple or a torch.Size gives a lazy stack
        lazy = lazy_stack([TensorDict(a=torch.zeros(3), batch_size=[3])] * 2, 1)
        for recurse in (False, True):
            for batch_size in ([3, 2], torch.Size([3, 2]), (3, 2)):
                empty = lazy.empty(recurse, batch_size=batch_size)
                assert type(empty) is LazyStackedTensorDict
                assert empty.batch_size == torch.Size([3, 2])

    def test_lazy_empty_new_stack_dim_size(self):
        # a new size of the stack dim, or fewer dims, gives a TensorDict of the
        # requested size, as a new size of the leading dims does
        lazy = lazy_stack([TensorDict(a=torch.zeros(3), batch_size=[3])] * 2)
        for recurse in (False, True):
            for batch_size in ([5, 3], torch.Size([5, 3]), [], [3, 3]):
                empty = lazy.empty(recurse, batch_size=batch_size)
                assert type(empty) is TensorDict
                assert empty.batch_size == torch.Size(batch_size)
        nested = lazy_stack(
            [
                TensorDict(
                    b=TensorDict(a=torch.zeros(3, 2), batch_size=[3, 2]), batch_size=[3]
                )
            ]
            * 2,
            1,
        )
        # as on the dense copy, a sub-tensordict must fit the new batch size
        for td in (nested, nested.to_tensordict()):
            with pytest.raises(RuntimeError, match="cannot give the batch size"):
                td.empty(True, batch_size=[3, 4])
        # the leading dims and the stack dim kept: a lazy stack
        empty = nested.empty(True, batch_size=[3, 2])
        assert type(empty) is LazyStackedTensorDict
        assert empty["b"].batch_size == torch.Size([3, 2, 2])
        # along dim 0 too, a sub-tensordict that does not fit raises
        member = TensorDict(
            a=torch.zeros(3),
            s=TensorDict(x=torch.zeros(3, 4), batch_size=[3, 4]),
            batch_size=[3],
        )
        heterogeneous = lazy_stack(
            [TensorDict(s=TensorDict(x=torch.zeros(n), batch_size=[n])) for n in (3, 4)]
        )
        for td, batch_size in (
            (lazy_stack([member] * 2), [5, 3]),
            (lazy_stack([member] * 2), [5]),
            (heterogeneous, [5]),
            # along dim 1 too, for a batch size that is not a list and keeps
            # the dims before the stack dim
            (lazy_stack([member] * 2, 1), torch.Size([3, 5])),
            (lazy_stack([member] * 2, 1), (3, 5)),
        ):
            with pytest.raises(RuntimeError, match="cannot give the batch size"):
                td.empty(True, batch_size=batch_size)
        # a list, or new dims before the stack dim, raised a TypeError before
        for batch_size in ([3, 5], torch.Size([4, 2])):
            with pytest.raises(RuntimeError, match="cannot give the batch size"):
                lazy_stack([member] * 2, 1).empty(True, batch_size=batch_size)
        # where the members raise, as before 0.15, the call does not warn
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            with pytest.raises(RuntimeError, match="cannot give the batch size"):
                lazy_stack([member] * 2).empty(True, batch_size=[5, 7])

    def test_nontensor_stack_empty_names_other_length(self):
        # #2711: a NonTensorStack checks the names of empty() as the names
        # setter does
        nts = NonTensorStack.from_list(["a", "b"])
        for kwargs in ({"names": ["a", "b", "c"]}, {"batch_size": [], "names": ["a"]}):
            with pytest.raises(ValueError, match="length of the dimension names"):
                nts.empty(**kwargs)
        nts2 = NonTensorStack.from_list([["a", "b"], ["c", "d"]])
        with pytest.raises(ValueError, match="length of the dimension names"):
            nts2.empty(names=["a"])
        with pytest.raises(ValueError, match="non-unique"):
            nts2.empty(names=["a", "a"])
        assert nts.empty(names=["x"]).names == ["x"]
        # 0.16 gave a stack without members these names without a warning
        empty = NonTensorStack.from_list([])
        assert empty.empty(names=[None, "y"]).names == [None]
        with pytest.raises(ValueError, match="length of the dimension names"):
            empty.empty(names=["x", None])
        # also for a batch size asked for that the result has
        for empty in (
            LazyStackedTensorDict(stack_dim=0, batch_size=[0]),
            NonTensorStack(stack_dim=0, batch_size=[0]),
        ):
            for names in ([None, "y"], [None, "y", "z"]):
                assert empty.empty(names=names, batch_size=[0]).names == [None]
            with pytest.raises(ValueError, match="length of the dimension names"):
                empty.empty(names=[None, "y", "z"])

    def test_lazy_empty_names_other_length(self):
        # names of another length than the new batch size raise the error of
        # the names setter (#2711)
        member = TensorDict(a=torch.zeros(3), batch_size=[3])
        wide = TensorDict(a=torch.zeros(2, 3), batch_size=[2, 3])
        for td, recurse, batch_size, names in (
            (lazy_stack([member] * 2), False, [], ["a"]),
            (lazy_stack([member] * 2), True, [], ["a"]),
            (lazy_stack([member] * 2, 1), False, torch.Size([3, 5]), ["a"]),
            (lazy_stack([wide] * 2), True, [5], [None, "x"]),
            (lazy_stack([wide] * 2), True, [5, 3], [None, None, "x"]),
        ):
            with pytest.raises(ValueError, match="length of the dimension names"):
                td.empty(recurse, batch_size=batch_size, names=names)
        # names that fit, and names=None, give the TensorDict
        lazy = lazy_stack([member] * 2)
        lazy.names = ["p", "q"]
        for recurse in (False, True):
            empty = lazy.empty(recurse, batch_size=[5, 3], names=["a", "b"])
            assert type(empty) is TensorDict and empty.names == ["a", "b"]
            empty = lazy.empty(recurse, batch_size=[5, 3])
            assert type(empty) is TensorDict and empty.names == ["p", "q"]
            empty = lazy.empty(recurse, batch_size=[])
            assert type(empty) is TensorDict and empty.batch_size == torch.Size([])

    def test_lazy_empty_names_misfit_first(self):
        # #2711: a sub-tensordict that cannot take the batch size raises its
        # RuntimeError before the ValueError of the names, as in 0.16
        lazy = lazy_stack(
            [TensorDict(s=TensorDict(b=torch.zeros(3), batch_size=[3]))] * 2
        )
        with pytest.raises(RuntimeError, match="cannot give the batch size"):
            lazy.empty(recurse=True, batch_size=[2, 4], names=[None])
        with pytest.raises(ValueError, match="length of the dimension names"):
            lazy.empty(recurse=True, batch_size=[2, 3], names=[None])

    def test_lazy_empty_names_member_order(self):
        # #2711: the members raise in order, as in 0.16: a member that fits
        # raises the ValueError of its names before a later misfit member
        fits = TensorDict(a=torch.zeros(4), batch_size=[4])
        misfit = TensorDict(
            a=torch.zeros(4),
            s=TensorDict(b=torch.zeros(4), batch_size=[4]),
            batch_size=[4],
        )
        for names in ([None, None, None], ["a"]):
            with pytest.raises(ValueError, match="length of the dimension names"):
                lazy_stack([fits, misfit]).empty(
                    recurse=True, batch_size=[2, 5], names=names
                )
            with pytest.raises(RuntimeError, match="cannot give the batch size"):
                lazy_stack([misfit, fits]).empty(
                    recurse=True, batch_size=[2, 5], names=names
                )

    def test_lazy_empty_names_all_none_members(self):
        # #2711: right-length all-None member names are kept as in 0.16, so
        # the stack dim name survives to_tensordict()
        lazy = lazy_stack([TensorDict(a=torch.zeros(4, 3), batch_size=[4, 3])] * 2)
        out = lazy.empty(names=["m0", None, None])
        assert out.to_tensordict().names == ["m0", None, None]
        assert out.contiguous().names == ["m0", None, None]

    def test_lazy_empty_names_str(self):
        # #2711: names given as a string work as in 0.16, and a string that
        # repeats a name raises the names setter's ValueError
        lazy = lazy_stack([TensorDict(a=torch.zeros(4, 3), batch_size=[4, 3])] * 2)
        assert lazy.empty(names="mbc").names == ["m", "b", "c"]
        out = lazy.empty(True, batch_size=[2, 4, 3], names="mbc")
        assert out.names == ["m", "b", "c"]
        with pytest.raises(ValueError, match="non-unique"):
            lazy.empty(names="mbb")
        td = TensorDict(a=torch.zeros(2, 4, 3), batch_size=[2, 4, 3])
        assert td.empty(names="abc").names == ["a", "b", "c"]
        with pytest.raises(ValueError, match="non-unique"):
            td.empty(names="aab")

    def test_lazy_stack_onto_non_stack_dim(self):
        # torch.stack(..., out=lazy) along another dim than the stack dim
        # writes into the members, which keep their storage
        tds = [TensorDict(a=torch.zeros(3), batch_size=[3]) for _ in range(2)]
        ptrs = [td["a"].data_ptr() for td in tds]
        lazy = lazy_stack(tds)
        items = [
            TensorDict(a=torch.full((2,), float(i)), batch_size=[2]) for i in range(3)
        ]
        assert torch.stack(items, 1, out=lazy) is lazy
        for td, ptr in zip(tds, ptrs):
            assert td["a"].data_ptr() == ptr
            assert (td["a"] == torch.arange(3.0)).all()

    def test_create_names_with_members_warns(self):
        # With members, the constructor applies the names (#2559).
        tds = [TensorDict(batch_size=[3]), TensorDict(batch_size=[3])]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            td = LazyStackedTensorDict(*tds, names=["s", None])
        assert td.names == ["s", None]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            td = LazyStackedTensorDict(*tds, stack_dim_name="s")
            assert td.names == ["s", None]
            td = LazyStackedTensorDict(batch_size=[3], names=["a"])
            assert td.names == [None, "a"]

    @pytest.mark.parametrize("key", ["a", ("n", "x"), "n"])
    @pytest.mark.parametrize("op", ["del", "pop"])
    def test_del_repeated_member(self, key, op):
        # A member that appears twice in the stack loses the entry once.
        def make():
            return TensorDict(
                a=torch.zeros(3),
                b=torch.zeros(3),
                n=TensorDict(x=torch.zeros(3), y=torch.zeros(3), batch_size=[3]),
                batch_size=[3],
            )

        def remove(td):
            if op == "del":
                del td[key]
            else:
                td.pop(key)

        t, u = make(), make()
        td = lazy_stack([t, t, u])
        remove(td)
        for member in (td, t, u):
            assert key not in member.keys(True)
        assert "b" in td.keys()

        inner = lazy_stack([make(), make()])
        td = lazy_stack([inner, inner, lazy_stack([make(), make()])])
        remove(td)
        for member in (td, inner, *inner.tensordicts):
            assert key not in member.keys(True)

        with pytest.raises(KeyError):
            del td[key]

    def test_densify(self):
        td0 = TensorDict(
            a=torch.zeros((1,)),
            b=torch.zeros((2,)),
            d=TensorDict(e=torch.zeros(())),
        )
        td1 = TensorDict(
            b=torch.ones((1,)), c=torch.ones((2,)), d=TensorDict(e=torch.ones(()))
        )
        td = LazyStackedTensorDict(td0, td1, stack_dim=0)
        td_jagged = td.densify(layout=torch.jagged)
        assert (td_jagged.exclude("c").unbind(0)[0] == 0).all()
        assert (td_jagged.exclude("a").unbind(0)[1] == 1).all()
        assert not td_jagged["d", "e"].is_nested
        td_strided = td.densify(layout=torch.strided)
        assert (td_strided.exclude("c")[0] == 0).all()
        assert (td_strided.exclude("a")[1] == 1).all()
        assert not td_strided["d", "e"].is_nested
        td_nest = TensorDict(td=td, batch_size=[2])
        td_nest_jagged = td_nest.densify(layout=torch.jagged)
        assert (td_nest_jagged.exclude(("td", "c")).unbind(0)[0] == 0).all()
        assert (td_nest_jagged.exclude(("td", "a")).unbind(0)[1] == 1).all()
        assert not td_nest_jagged["td", "d", "e"].is_nested
        td_nest_strided = td_nest.densify(layout=torch.strided)
        assert (td_nest_strided.exclude(("td", "c"))[0] == 0).all()
        assert (td_nest_strided.exclude(("td", "a"))[1] == 1).all()
        assert not td_nest_strided["td", "d", "e"].is_nested

    @pytest.mark.parametrize("layout", [torch.strided, torch.jagged])
    def test_densify_drops_gradient_warns(self, layout):
        # #4046: the nested tensor of entries whose shapes differ has no gradient
        # history
        p = torch.ones(4, requires_grad=True)
        samples = lazy_stack([TensorDict(a=p[:n] * 2, b=p.sum()) for n in (2, 3)])
        with pytest.warns(FutureWarning, match="drops the gradient history of .* 'a'"):
            batch = samples.densify(layout=layout)
        assert not batch["a"].requires_grad
        assert batch["b"].requires_grad
        # No warning if nothing is dropped, or if 0.18 changes nothing: warnings
        # are errors in this file
        samples.detach().densify(layout=layout)
        with torch.no_grad():
            samples.densify(layout=layout)
        lazy_stack([TensorDict(a=p[:2] * 2) for _ in range(2)]).densify(layout=layout)
        lazy_stack([TensorDict(a=p[:n] * 2j) for n in (2, 3)]).densify(layout=layout)

    def test_densify_names(self):
        named = TensorDict(x=torch.zeros(3), batch_size=[3], names=["n"])
        unnamed = TensorDict(x=torch.zeros(3), batch_size=[3])
        # When only some of the stacked tensordicts have names, the dims are
        # left unnamed, as in contiguous().
        td = lazy_stack([named, unnamed])
        assert td.densify().names == td.contiguous().names == [None, None]
        # The name of the stack dim is kept.
        td = LazyStackedTensorDict.lazy_stack([named, unnamed], 1, stack_dim_name="s")
        assert td.densify().names == [None, "s"]
        td = LazyStackedTensorDict.lazy_stack(
            [unnamed, unnamed.clone()], stack_dim_name="s"
        )
        assert td.densify().names == ["s", None]
        td = LazyStackedTensorDict.lazy_stack(
            [named, named.clone()], stack_dim_name="s"
        )
        assert td.densify().names == ["s", "n"]
        # The names of nested lazy stacks are kept.
        inner = LazyStackedTensorDict.lazy_stack(
            [unnamed, unnamed.clone()], stack_dim_name="s"
        )
        td = lazy_stack([inner, inner.clone()])
        assert td.densify().names == [None, "s", None]

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_expand_minus_one(self, stack_dim):
        # A -1 keeps the size of its dim, as in torch.Tensor.expand
        td = lazy_stack(
            [TensorDict(a=torch.arange(3), batch_size=[3]) for _ in range(2)], stack_dim
        )
        batch = torch.zeros(td.batch_size)
        for shape in [(4, -1, -1), (4, *td.batch_size[:1], -1), (-1, -1)]:
            expected = batch.expand(shape).shape
            assert td.expand(*shape).batch_size == expected
            assert td.broadcast_to(shape).batch_size == expected
            assert td.expand(*shape)["a"].shape == expected
        single = lazy_stack([TensorDict(a=torch.arange(3), batch_size=[3])])
        assert single.expand(4, -1, 3).batch_size == (4, 1, 3)
        with pytest.raises(RuntimeError, match="leading, non-existing dimension"):
            td.expand(-1, *td.batch_size)
        # the -1 of a ragged dim stays
        ragged = lazy_stack(
            [TensorDict(a=torch.zeros(n, 4), batch_size=[n]) for n in (2, 3)]
        )
        assert ragged.expand(3, -1, -1).batch_size == (3, 2, -1)
        ragged.update_at_(TensorDict({}, []), 0)
        assert ragged.batch_size == (2, -1)

    @pytest.mark.parametrize("auto_batch_size", [False, True])
    @pytest.mark.parametrize("stack_dim", [0, 1, -1])
    @pytest.mark.parametrize("as_list", [False, True])
    def test_from_dict_names(self, auto_batch_size, stack_dim, as_list):
        # names includes the stack dimension: names[stack_dim] names the stack
        # and the other entries name the member dimensions
        members = [{"a": torch.zeros(3)}, {"a": torch.ones(3)}]
        if not as_list:
            members = {str(i): member for i, member in enumerate(members)}
        names = ["x", "s"] if stack_dim else ["s", "x"]
        td = LazyStackedTensorDict.from_dict(
            members,
            auto_batch_size=auto_batch_size,
            batch_size=[3],
            stack_dim=stack_dim,
            names=names,
        )
        assert td.batch_size == torch.Size([3, 2] if stack_dim else [2, 3])
        assert td.names == names
        assert all(member.names == ["x"] for member in td.tensordicts)

    @pytest.mark.parametrize("batch_size", [None, [3]])
    @pytest.mark.parametrize("stack_dim", [-1, -2])
    @pytest.mark.parametrize("names", [False, True])
    @pytest.mark.parametrize("as_list", [False, True])
    def test_from_dict_negative_stack_dim(self, batch_size, stack_dim, names, as_list):
        # a negative stack_dim counts from the end of the stack's dims, as in
        # LazyStackedTensorDict(*members, stack_dim=stack_dim)
        members = [{"a": torch.zeros(3, 4)}, {"a": torch.ones(3, 4)}]
        if not as_list:
            members = {str(i): member for i, member in enumerate(members)}
        kwargs = {"batch_size": batch_size}
        if batch_size is None:
            kwargs["auto_batch_size"] = True
            kwargs["batch_dims"] = 1
        if names:
            kwargs["names"] = ["x", "s"] if stack_dim == -1 else ["s", "x"]
        with warnings.catch_warnings():
            # without a batch_size, names warns about the 0.17 change
            warnings.simplefilter("ignore", FutureWarning)
            td = LazyStackedTensorDict.from_dict(members, stack_dim=stack_dim, **kwargs)
        expected = LazyStackedTensorDict(
            TensorDict(a=torch.zeros(3, 4), batch_size=[3]),
            TensorDict(a=torch.ones(3, 4), batch_size=[3]),
            stack_dim=stack_dim,
        )
        assert td.stack_dim == expected.stack_dim
        assert td.batch_size == expected.batch_size
        assert td["a"].shape == expected["a"].shape
        assert td.to_tensordict()["a"].shape == expected["a"].shape
        if names:
            assert td.names[td.stack_dim] == "s"

    @pytest.mark.parametrize("auto_batch_size", [False, True])
    def test_from_dict_member_names(self, auto_batch_size):
        # names with one entry per member dimension keeps its current meaning:
        # the members get all of it and names[stack_dim] names the stack
        members = [{"a": torch.zeros(3, 4)}, {"a": torch.ones(3, 4)}]
        td = LazyStackedTensorDict.from_dict(
            members,
            auto_batch_size=auto_batch_size,
            batch_size=[3, 4],
            names=[None, None],
        )
        assert td.names == [None, None, None]
        td = LazyStackedTensorDict.from_dict(
            members,
            auto_batch_size=auto_batch_size,
            batch_size=[3, 4],
            stack_dim=1,
            names=["s", None],
        )
        assert td.batch_size == torch.Size([3, 2, 4])
        assert td.names == ["s", None, None]

    @pytest.mark.parametrize(
        "batch_size,stack_dim,names,stack_names",
        [
            ([3], 0, ["x"], ["x", "x"]),
            ([3], 0, ["x", "x"], ["x", "x"]),
            ([3, 4], 0, ["s", None], ["s", "s", None]),
            ([3, 4], 1, [None, "s"], [None, "s", "s"]),
        ],
    )
    def test_from_dict_names_non_unique(
        self, batch_size, stack_dim, names, stack_names
    ):
        # names that would name two dimensions of the stack alike are rejected
        # as TensorDict rejects them, instead of building an invalid stack
        members = [{"a": torch.zeros(3, 4)}, {"a": torch.ones(3, 4)}]
        with pytest.raises(ValueError) as excinfo:
            LazyStackedTensorDict.from_dict(
                members, batch_size=batch_size, stack_dim=stack_dim, names=names
            )
        assert str(excinfo.value) == (
            f"Some dimension names are non-unique: {stack_names}."
        )

    def test_from_dict_names_tensordict_members(self):
        # TensorDict members keep their own names and batch size: the check
        # looks at the names they have, not at the names that were asked for
        td = TensorDict(a=torch.zeros(3, 4), batch_size=[3], names=["t"])
        stack = LazyStackedTensorDict.from_list(
            [td, td.clone()], batch_size=[3], names=["x"]
        )
        assert stack.names == ["x", "t"]
        assert stack.to_tensordict().names == ["x", "t"]
        stack = LazyStackedTensorDict.from_list([], batch_size=[3], names=["x"])
        assert stack.names == ["x"]
        td = TensorDict(a=torch.zeros(3, 4), batch_size=[3], names=["x"])
        with pytest.raises(ValueError, match="names are non-unique: \\['x', 'x'\\]"):
            LazyStackedTensorDict.from_list([td, td.clone()], names=["x"])

    @pytest.mark.parametrize("from_list", [False, True])
    def test_from_dict_names_without_batch_size(self, from_list):
        # without a batch_size, the members get the names once their batch
        # size is known; a list of another length raises (#1955)
        def build(members, **kwargs):
            if from_list:
                return LazyStackedTensorDict.from_list(members, **kwargs)
            return LazyStackedTensorDict.from_dict(members, **kwargs)

        members = [{"a": torch.zeros(3)}, {"a": torch.ones(3)}]
        scalars = [{"a": torch.zeros(())}, {"a": torch.ones(())}]
        mixed = [{"a": torch.zeros(3)}, {"a": torch.ones(3, 4)}]
        for data, kwargs, batch_size, names in [
            (members, {"auto_batch_size": True}, [2, 3], ["s", "x"]),
            (members, {"auto_batch_size": True, "batch_dims": 1}, [2, 3], ["s", "x"]),
        ]:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                td = build(data, names=["s", "x"], **kwargs)
            assert td.batch_size == torch.Size(batch_size)
            assert td.names == names
            assert all(member.names == ["x"] for member in td.tensordicts)
        for data, kwargs in [
            (members, {"auto_batch_size": True, "names": ["s"]}),
            (members, {"names": ["s", "x"]}),
            (scalars, {"auto_batch_size": True, "names": ["s", "x"]}),
            (mixed, {"auto_batch_size": True, "names": ["s", "x"]}),
        ]:
            with pytest.raises(ValueError, match="length of the dimension names"):
                build(data, **kwargs)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            td = build(scalars, auto_batch_size=True, names=["s"])
            assert td.names == ["s"]
            td = build(scalars, names=["s"])
            assert td.names == ["s"]
            td = build(members, batch_size=[3], names=["s", "x"])
            assert td.names == ["s", "x"]
            td = build(members, auto_batch_size=True)
            assert td.names == [None, None]

    def test_lazy_get(self):
        inner_td = lazy_stack(
            [
                TensorDict({"x": torch.ones(1)}),
                TensorDict({"x": torch.ones(2) * 2}),
            ]
        )
        td = TensorDict(inner=inner_td, batch_size=[2])
        with pytest.raises(
            RuntimeError, match="Failed to stack tensors within a tensordict"
        ):
            td.get(("inner", "x"))
        x = td.get(("inner", "x"), as_nested_tensor=True)
        assert x.is_nested
        x = td.get(("inner", "x"), as_list=True)
        assert isinstance(x, list)
        x = td.get(("inner", "x"), as_padded_tensor=True)
        assert isinstance(x, torch.Tensor)
        assert x[0, 1] == 0
        x = td.get(
            ("inner", "x"),
            as_padded_tensor=True,
            padding_side="left",
            padding_value=100,
        )
        assert isinstance(x, torch.Tensor)
        assert x[0, 0] == 100

    def test_dense_get_rows_unbatched(self):
        # #2551: as a lazy stack gives them, each row of an UnbatchedTensor
        # holds the whole tensor
        u = UnbatchedTensor(torch.arange(5.0))
        td = TensorDict(x=torch.ones(3, 4), u=u, batch_size=[3, 4])
        rows = td.get("u", as_list=True)
        lazy_rows = td.to_lazystack(0).get("u", as_list=True)
        assert len(rows) == len(lazy_rows) == 3
        for row, lazy_row in zip(rows, lazy_rows):
            assert type(row) is UnbatchedTensor
            assert row.batch_size == lazy_row.batch_size
            assert (row == u).all()

    def test_create_names_renames_members(self):
        # #2559: the names go to the stack, and so to the given tensordicts,
        # which stay its members. A wrong list renames no member.
        tds = [TensorDict(batch_size=[3], names=["m"]) for _ in range(2)]
        for names in (["s"], ["s", None, None], ["s", "s"]):
            with pytest.raises(ValueError):
                LazyStackedTensorDict(*tds, names=names)
            assert [td.names for td in tds] == [["m"], ["m"]]
        with pytest.raises(ValueError, match="different names"):
            LazyStackedTensorDict(*tds, names=["s", "t"], stack_dim_name="u")
        td = LazyStackedTensorDict(*tds, names=["s", "t"])
        assert td.names == ["s", "t"]
        assert td.tensordicts[0] is tds[0] and tds[0].names == ["t"]

    @pytest.mark.parametrize("build", ["torch.stack", "contiguous", "sub"])
    def test_dense_get_as_list_warns(self, build):
        # a dense tensordict returns the rows for as_list and
        # as_nested_tensor, as a lazy stack does (#2551)
        rows = [TensorDict(x=torch.arange(4.0) + i) for i in range(2)]
        lazy = lazy_stack(rows)
        if build == "torch.stack":
            td = torch.stack(rows)
        elif build == "contiguous":
            td = lazy.contiguous()
        else:
            td = torch.stack([torch.stack(rows)] * 3)._get_sub_tensordict(1)
        x = torch.stack([row["x"] for row in rows])
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = td.get("x", as_list=True)
            assert type(out) is list and len(out) == 2
            assert all((row == x_row).all() for row, x_row in zip(out, x))
            out = td.get("x", as_nested_tensor=True)
            assert out.is_nested and (out.to_padded_tensor(0.0) == x).all()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert (td.get("x", as_padded_tensor=True) == x).all()
            assert td.get("missing", 0, as_list=True) == 0
            assert isinstance(lazy.get("x", as_list=True), list)
            assert lazy.get("x", as_nested_tensor=True).is_nested
            outer = TensorDict(inner=lazy, batch_size=[2])
            assert isinstance(outer.get(("inner", "x"), as_list=True), list)
        with pytest.raises(TypeError, match="as_lst"):
            lazy.get("x", as_lst=True)

    @pytest.mark.parametrize("source", ["dense", "stack_dim0", "stack_dim1"])
    @pytest.mark.parametrize("depth", [1, 2, 3])
    def test_sub_of_sub_set_new_nested(self, source, depth):
        # #3443: new nested entries written through a view of a view were
        # lost; they reach the root as through one view
        def make():
            td = TensorDict(
                a=torch.zeros(2, 4),
                n=TensorDict(b=torch.zeros(2, 4), batch_size=[2, 4]),
                batch_size=[2, 4],
            )
            if source == "stack_dim0":
                return lazy_stack(list(td.unbind(0)))
            if source == "stack_dim1":
                return lazy_stack(list(td.unbind(1)), 1)
            return td

        def view(root):
            if depth == 1:
                return root._get_sub_tensordict((1, slice(1, 3)))
            if depth == 2:
                return root._get_sub_tensordict(1)._get_sub_tensordict(slice(1, 3))
            return (
                root._get_sub_tensordict(slice(None))
                ._get_sub_tensordict(1)
                ._get_sub_tensordict(slice(1, 3))
            )

        expected = [[0.0] * 4, [0.0, 7.0, 7.0, 0.0]]
        root = make()
        view(root).set(("p", "q"), torch.full((2,), 7.0))
        assert root.get(("p", "q")).tolist() == expected
        root = make()
        view(root).set(("p", "q", "r"), torch.full((2,), 7.0))
        assert root.get(("p", "q", "r")).tolist() == expected
        if source == "dense" or depth == 1:
            # deeper views of a nested lazy stack: see
            # test_sub_of_sub_update_nested_lazy_new_key
            root = make()
            view(root).update({"n": {"z": torch.full((2,), 7.0)}})
            assert root.get(("n", "z")).tolist() == expected
        root = make()
        view(root).update({("p", "q"): torch.full((2,), 7.0)})
        assert root.get(("p", "q")).tolist() == expected
        # set_ with a missing parent still raises and creates nothing (#3391)
        root = make()
        keys = set(root.keys(True))
        with pytest.raises(KeyError, match='key "p" not found'):
            view(root).set_(("p", "q"), torch.full((2,), 7.0))
        assert set(root.keys(True)) == keys

    @pytest.mark.xfail(
        strict=True,
        reason="#3481: update through a view of a view of a nested lazy stack "
        "still writes a copy and loses the new key",
    )
    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_sub_of_sub_update_nested_lazy_new_key(self, stack_dim):
        td = TensorDict(
            a=torch.zeros(2, 4),
            n=TensorDict(b=torch.zeros(2, 4), batch_size=[2, 4]),
            batch_size=[2, 4],
        )
        root = lazy_stack(list(td.unbind(stack_dim)), stack_dim)
        sub = root._get_sub_tensordict(1)._get_sub_tensordict(slice(1, 3))
        sub.update({"n": {"z": torch.full((2,), 7.0)}})
        assert root.get(("n", "z")).tolist() == [[0.0] * 4, [0.0, 7.0, 7.0, 0.0]]

    @pytest.mark.parametrize("idx", [torch.tensor([1]), torch.tensor([False, True])])
    def test_sub_of_sub_update_nested_tensor_index(self, idx):
        # #3443: through a view of a view indexed by a tensor, update wrote an
        # existing nested leaf into a copy; set_ and update_ write it
        expected = [[0.0] * 4, [0.0, 7.0, 7.0, 0.0]]
        for method in ("update", "update_", "set_"):
            root = TensorDict(
                n=TensorDict(b=torch.zeros(2, 4), batch_size=[2, 4]),
                batch_size=[2, 4],
            )
            sub = root._get_sub_tensordict(idx)._get_sub_tensordict((0, slice(1, 3)))
            if method == "set_":
                sub.set_(("n", "b"), torch.full((2,), 7.0))
            else:
                getattr(sub, method)({"n": {"b": torch.full((2,), 7.0)}})
            assert root.get(("n", "b")).tolist() == expected, method

    @pytest.mark.parametrize("depth", [1, 2])
    def test_sub_of_sub_update_tensorclass_field_check(self, depth):
        # #3443: update through a view of a view still checks the fields of a
        # tensorclass entry, as through one view
        class MC(TensorClass):
            x: torch.Tensor

        root = TensorDict(
            c=MC(x=torch.zeros(2, 4), batch_size=[2, 4]), batch_size=[2, 4]
        )
        if depth == 1:
            sub = root._get_sub_tensordict((1, slice(1, 3)))
        else:
            sub = root._get_sub_tensordict(1)._get_sub_tensordict(slice(1, 3))
        with pytest.raises(ValueError, match="must correspond to the class"):
            sub.update({"c": {"y": torch.full((2,), 7.0)}})
        assert set(root["c"].keys()) == {"x"}

    def test_sub_of_sub_update_nested_lazy_stack(self):
        # #3443: update through a view of a view keeps the exclusive-keys
        # guard of a nested lazy stack, and leaves its other elements alone
        def make():
            tds = [TensorDict(b=torch.zeros(4), batch_size=[4]) for _ in range(2)]
            tds[0]["x"] = torch.ones(4)
            root = TensorDict(
                a=torch.zeros(2, 4), n=lazy_stack(tds, 0), batch_size=[2, 4]
            )
            return root, tds

        root, tds = make()
        sub = root._get_sub_tensordict(slice(None))._get_sub_tensordict(
            (1, slice(1, 3))
        )
        with pytest.raises(RuntimeError, match="exclusive keys"):
            sub.update({"n": {"x": torch.full((2,), 7.0)}})
        assert tds[0]["x"].tolist() == [1.0] * 4
        assert "x" not in tds[1].keys()
        root, tds = make()
        sub = root._get_sub_tensordict(1)._get_sub_tensordict(slice(1, 3))
        sub.update({"n": {"x": torch.full((2,), 7.0)}})
        assert tds[0]["x"].tolist() == [1.0] * 4
        assert tds[1]["x"].tolist() == [0.0, 7.0, 7.0, 0.0]

    @pytest.mark.parametrize("idx", [1, torch.tensor([1])])
    def test_sub_of_sub_tensordict_params_root(self, idx):
        # #3443: new nested entries set through a view of a view of a
        # TensorDictParams are not written, as before
        root = TensorDictParams(
            TensorDict(
                a=torch.zeros(2, 4),
                n=TensorDict(b=torch.zeros(2, 4), batch_size=[2, 4]),
                batch_size=[2, 4],
            )
        )
        inner = slice(1, 3) if isinstance(idx, int) else (0, slice(1, 3))
        sub = root._get_sub_tensordict(idx)._get_sub_tensordict(inner)
        sub.set(("p", "q"), torch.full((2,), 7.0))
        sub.update({"n": {"z": torch.full((2,), 7.0)}})
        sub.update({("r", "s"): torch.full((2,), 7.0)})
        # no leaf of the root becomes a plain tensor
        assert all(isinstance(p, torch.nn.Parameter) for p in root.values(True, True))

    @pytest.mark.xfail(
        strict=True,
        reason="#3481: new nested keys set through a view of a view of a "
        "TensorDictParams are still lost",
    )
    def test_sub_of_sub_tensordict_params_root_new_key(self):
        root = TensorDictParams(
            TensorDict(
                a=torch.zeros(2, 4),
                n=TensorDict(b=torch.zeros(2, 4), batch_size=[2, 4]),
                batch_size=[2, 4],
            )
        )
        sub = root._get_sub_tensordict(1)._get_sub_tensordict(slice(1, 3))
        sub.set(("p", "q"), torch.full((2,), 7.0))
        assert ("p", "q") in root.keys(True, True)

    def test_lazy_stack_nested_get(self):
        td0 = TensorDict(a=torch.randn(3))
        td1 = TensorDict(a=torch.randn(4))

        td = lazy_stack([td0, td1])
        td = lazy_stack([td, td.copy()])
        td = lazy_stack([td, td.copy()])

        assert isinstance(td.get("a", as_list=True), list)

        assert isinstance(td.get("a", as_padded_tensor=True), torch.Tensor)

    def test_nested_get_stacks_members_leaves(self):
        # #3452: a nested leaf of members that are TensorDict instances is
        # stacked from the members, without a lazy stack per key level
        members = [_nested_get_member(i) for i in range(3)]
        for stack_dim in (0, 1):
            td = lazy_stack(members, stack_dim)
            expected = {
                key: torch.stack([member[key] for member in members], stack_dim)
                for key in [("n", "c"), ("n", "d", "e")]
            }
            with mock.patch.object(
                LazyStackedTensorDict,
                "_get_str",
                side_effect=AssertionError("built a lazy sub-stack"),
            ):
                for key, value in expected.items():
                    assert torch.equal(td.get(key), value)
                    assert torch.equal(td[key], value)
                    assert torch.equal(td.get(key, None), value)

    @pytest.mark.parametrize("stack", list(_NESTED_GET_STACKS))
    def test_nested_get_same_as_general_path(self, stack):
        # #3452: the nested get that stacks the members' leaves returns,
        # raises and warns as the general path does
        keys = [
            ("n", "c"),
            ("n", "d", "e"),
            ("n", "d", "e", "f"),
            ("n", "d"),
            ("n", "s"),
            ("n", "u"),
            ("n", "a"),
            ("n", "z"),
            ("n", "zz"),
            ("zz", "c"),
            ("a", "b"),
            ("n", "c", "x"),
            ("n",),
            "a",
        ]
        calls = {
            "get": lambda td, key: td.get(key),
            "getitem": lambda td, key: td[key],
            "default": lambda td, key: td.get(key, "default"),
            "as_list": lambda td, key: td.get(key, as_list=True),
        }
        for key in keys:
            for name, call in calls.items():
                fast = _nested_get_outcome(stack, key, call, fast=True)
                general = _nested_get_outcome(stack, key, call, fast=False)
                assert fast == general, (key, name)

    def test_nested_get_keeps_lazy_stack_checks(self):
        # #3452: sub-tensordicts that a lazy stack of them rejects, or warns
        # about, still raise or warn on a nested get
        td = lazy_stack(
            [
                TensorDict(
                    n=TensorDict(c=torch.zeros(2), batch_size=[2], device="cpu")
                ),
                TensorDict(n=TensorDict(c=torch.zeros(2), batch_size=[2])),
            ]
        )
        with pytest.raises(RuntimeError, match="devices differ"):
            td.get(("n", "c"))
        td = lazy_stack(
            [
                TensorDict(n=TensorDict(c=torch.zeros(2, 3), batch_size=[2, 3])),
                TensorDict(n=TensorDict(c=torch.zeros(2, 3), batch_size=[2])),
            ]
        )
        with pytest.raises(RuntimeError, match="batch sizes in tensordicts differs"):
            td.get(("n", "c"))
        member = TensorDict(
            n=TensorDict(c=torch.zeros(2), batch_size=[2]), batch_size=[2], names=["s"]
        )
        with pytest.raises(ValueError, match="already taken"):
            lazy_stack([member, member.clone()], stack_dim_name="s")
        td = lazy_stack(
            [
                TensorDict(n=TensorDict(c=torch.zeros(2, i + 1), batch_size=[2]))
                for i in range(2)
            ]
        )
        with pytest.raises(RuntimeError, match="under the key 'c': their shapes are"):
            td.get(("n", "c"))

    def test_nested_get_subclass_reads_with_its_get_str(self):
        # #3452: a subclass that overrides _get_str still reads the first part
        # of a nested key with it
        read = []

        class MyStack(LazyStackedTensorDict):
            def _get_str(self, key, *args, **kwargs):
                read.append(key)
                return super()._get_str(key, *args, **kwargs)

        members = [
            TensorDict(n=TensorDict(c=torch.zeros(2), batch_size=[2]), batch_size=[2])
            for _ in range(2)
        ]
        assert MyStack(*members).get(("n", "c")).shape == (2, 2)
        assert read == ["n"]

    @pytest.mark.parametrize("lock", [False, True])
    @pytest.mark.parametrize("stack_dim", [0, 1, -1])
    def test_flat_get_stacks_members_leaves(self, stack_dim, lock):
        # #3573: a leaf that every member, a TensorDict instance, holds as a
        # plain tensor is stacked from the members' entries, without a
        # _get_str call per member
        members = [_flat_get_member(i) for i in range(3)]
        td = lazy_stack(members, stack_dim)
        if lock:
            td.lock_()
        expected = {
            key: torch.stack([member[key] for member in members], td.stack_dim)
            for key in ["a", "b"]
        }
        with mock.patch.object(
            TensorDict,
            "_get_str",
            side_effect=AssertionError("read a member with _get_str"),
        ):
            for key, value in expected.items():
                for result in (
                    td.get(key),
                    td[key],
                    td.get(key, None),
                    td.get(key, torch.zeros(())),
                    td._get_str(key, None),
                ):
                    assert type(result) is torch.Tensor
                    assert result.dtype == value.dtype
                    assert torch.equal(result, value)
        # a locked stack does not cache the stacked tensors
        assert not (td._cache or {}).get("_get_str")

    @pytest.mark.parametrize("stack", list(_FLAT_GET_STACKS))
    def test_flat_get_same_as_general_path(self, stack):
        # #3573: the leaf get that stacks the members' entries returns,
        # raises and warns as the general path does
        keys = ["a", "b", "n", "s", "u", "p", "t", "c", "z", "zz", ("a",)]
        calls = {
            "get": lambda td, key: td.get(key),
            "getitem": lambda td, key: td[key],
            "default None": lambda td, key: td.get(key, None),
            "default": lambda td, key: td.get(key, "default"),
            "default tensor": lambda td, key: td.get(key, torch.zeros(1)),
            "as_list": lambda td, key: td.get(key, as_list=True),
            "as_padded_tensor": lambda td, key: td.get(key, as_padded_tensor=True),
            "as_nested_tensor": lambda td, key: td.get(key, as_nested_tensor=True),
        }
        for key in keys:
            for name, call in calls.items():
                fast = _flat_get_outcome(stack, key, call, fast=True)
                general = _flat_get_outcome(stack, key, call, fast=False)
                assert fast == general, (key, name)

    def test_flat_get_keeps_general_path(self):
        # #3573: the reads that do not qualify for the fast path are read
        # from the members with _get_str, and return and raise as before
        members = [_flat_get_member(i) for i in range(2)]
        td = lazy_stack(members)
        default = torch.zeros(1)
        with mock.patch.object(
            TensorDict, "_get_str", autospec=True, side_effect=TensorDict._get_str
        ) as get_str:

            def read(call):
                get_str.reset_mock()
                result = call()
                assert get_str.called
                return result

            node = read(lambda: td.get("n"))
            assert type(node) is LazyStackedTensorDict
            assert node.batch_size == (2, 4)
            assert is_non_tensor(read(lambda: td.get("s")))
            # entries that are tensor subclasses
            param = read(lambda: td.get("p"))
            assert torch.equal(param, torch.stack([m["p"] for m in members]))
            assert param.requires_grad
            sub = read(lambda: td.get("t"))
            assert torch.equal(sub, torch.stack([m["t"] for m in members]))
            # a missing key
            assert read(lambda: td.get("zz", None)) is None
            assert read(lambda: td.get("zz", default)) is default
            get_str.reset_mock()
            with pytest.raises(
                KeyError, match='key "zz" not found in LazyStackedTensorDict'
            ):
                td["zz"]
            assert get_str.called
            # the other forms of the result
            as_list = read(lambda: td.get("a", as_list=True))
            assert isinstance(as_list, list)
            assert all(a is m["a"] for a, m in zip(as_list, members))
            assert read(lambda: td.get("a", as_padded_tensor=True)).shape == (2, 4, 3)
            assert read(lambda: td.get("a", as_nested_tensor=True)).is_nested
            # a subclass of the lazy stack, a stack with a hook, compiled code
            a = torch.stack([m["a"] for m in members])
            assert torch.equal(read(lambda: _FlatGetStack(*members).get("a")), a)
            hooked = lazy_stack(members)
            hooked._hook_out = lambda value: value + 100
            assert torch.equal(read(lambda: hooked.get("a")), a + 100)
            with mock.patch("tensordict._lazy.is_compiling", return_value=True):
                assert torch.equal(read(lambda: td.get("a")), a)
            # a member that is not a TensorDict instance
            mixed = lazy_stack(
                [members[0], _FlatGetTD(a=torch.ones(4, 3), batch_size=[4])]
            )
            assert read(lambda: mixed.get("a")).shape == (2, 4, 3)
            # leaves of different shapes
            ragged = lazy_stack(
                [TensorDict(a=torch.zeros(2, i + 1), batch_size=[2]) for i in range(2)]
            )
            with pytest.raises(
                RuntimeError, match="under the key 'a': their shapes are"
            ):
                read(lambda: ragged.get("a"))
            assert read(lambda: ragged.get("a", as_padded_tensor=True)).shape == (
                2,
                2,
                2,
            )

    @pytest.mark.parametrize(
        "late",
        ["missing", "parameter", "non-tensor", "subclass member", "shape", "sparse"],
    )
    @pytest.mark.parametrize("position", [1, 3])
    def test_flat_get_late_rejection_reads_each_member_once(self, late, position):
        # #3573: when member 0 holds a plain tensor and a later member does
        # not qualify, the general path reads only the members from that one
        # on, and returns and raises as it does on its own. Leaves that cannot
        # be stacked (different shapes, a sparse one) raise its error after
        # one attempt to stack them.
        def make():
            members = [_flat_get_member(i) for i in range(4)]
            if late == "missing":
                del members[position]["a"]
            elif late == "parameter":
                members[position]["a"] = torch.nn.Parameter(torch.ones(4, 3))
            elif late == "non-tensor":
                members[position]["a"] = NonTensorData("x", batch_size=[4])
            elif late == "subclass member":
                members[position] = _FlatGetTD(a=torch.ones(4, 3), batch_size=[4])
            elif late == "shape":
                members[position]["a"] = torch.ones(4, 5)
            else:
                members[position]["a"] = torch.ones(4, 3).to_sparse()
            return lazy_stack(members)

        def outcome(call, td):
            try:
                result = call(td)
            except Exception as err:
                return type(err), str(err), str(err.__cause__)
            if isinstance(result, torch.Tensor):
                return type(result), result.requires_grad, result.tolist()
            return type(result), result

        calls = {
            "get": lambda td: td.get("a"),
            "default None": lambda td: td.get("a", None),
            "default tensor": lambda td: td.get("a", torch.zeros(4, 3)),
        }
        for name, call in calls.items():
            td = make()
            with (
                mock.patch.object(
                    TensorDict,
                    "_get_str",
                    autospec=True,
                    side_effect=TensorDict._get_str,
                ) as get_str,
                mock.patch.object(torch, "stack", wraps=torch.stack) as stack,
            ):
                result = outcome(call, td)
            read = [args.args[0] for args in get_str.call_args_list]
            if late in ("shape", "sparse"):
                # every member holds a plain tensor: none is read again
                expected = []
            elif late == "missing":
                # get reads the stack with _get_str(key, None), which returns
                # None at a member that lacks the key, and reads no member
                expected = []
            else:
                expected = td.tensordicts[position:]
            assert len(read) == len(expected), name
            assert all(a is b for a, b in zip(read, expected)), name
            # a read that raises attempts one stack
            assert stack.call_count <= 1, name
            with mock.patch("tensordict._lazy.is_compiling", return_value=True):
                assert result == outcome(call, make()), name

    @pytest.mark.parametrize("entry", ["missing", "None"])
    @pytest.mark.parametrize("count, position", [(4, 1), (4, 2), (4, 3), (1, 0)])
    def test_flat_get_missing_key_in_member(self, entry, count, position):
        # #3573: when member 0 holds a plain tensor and a later member lacks
        # the key or holds None, _get_str(key, None), which get and td[key]
        # call, returns None without a _get_str call on the members; any other
        # default, and none, take the general path from that member on. With
        # one member, a key that it holds is stacked from its dict, and one
        # that it lacks takes the general path. Each read returns and raises
        # as the general path does
        def make():
            members = [_flat_get_member(i) for i in range(count)]
            if entry == "missing":
                del members[position]["a"]
            else:
                members[position]._tensordict["a"] = None
            return lazy_stack(members)

        def outcome(call, td):
            try:
                result = call(td)
            except Exception as err:
                return type(err), str(err)
            if isinstance(result, torch.Tensor):
                return type(result), result.shape, result.tolist()
            return type(result), result

        default = torch.zeros(4, 3)
        calls = {
            "get": lambda td: td.get("a"),
            "default None": lambda td: td.get("a", None),
            "_get_str None": lambda td: td._get_str("a", None),
            "default tensor": lambda td: td.get("a", default),
            "getitem": lambda td: td["a"],
            "_get_str": lambda td: td._get_str("a"),
            "_get_str tensor": lambda td: td._get_str("a", default),
        }
        for name, call in calls.items():
            td = make()
            with mock.patch.object(
                TensorDict, "_get_str", autospec=True, side_effect=TensorDict._get_str
            ) as get_str:
                result = outcome(call, td)
            with mock.patch("tensordict._lazy.is_compiling", return_value=True):
                assert result == outcome(call, make()), name
            if name in ("_get_str", "_get_str tensor"):
                assert get_str.called, name
            else:
                assert get_str.called is (position == 0), name
            if name in ("get", "default None", "_get_str None"):
                assert result == (type(None), None), name
            elif name == "default tensor":
                assert result == outcome(lambda td: default, None), name
            elif entry == "missing" and name in ("getitem", "_get_str"):
                assert result[0] is KeyError, name
        # one member that holds the key: read from its dict
        td = lazy_stack([_flat_get_member(0)])
        with mock.patch.object(
            TensorDict, "_get_str", side_effect=AssertionError("read with _get_str")
        ):
            result = td.get("a")
        assert torch.equal(result, td.tensordicts[0]["a"].unsqueeze(0))

    @pytest.mark.parametrize("value", [0, 0.0, None, "", ()])
    @pytest.mark.parametrize(
        "flag", ["as_list", "as_padded_tensor", "as_nested_tensor"]
    )
    def test_flat_get_falsy_flag_keeps_general_path(self, flag, value):
        # #3573: only a flag that is False takes the fast path; any other
        # value, the falsy ones included, is read as the general path reads it
        def call(td, key):
            return td.get(key, **{flag: value})

        fast = _flat_get_outcome("dim0", "a", call, fast=True)
        assert fast == _flat_get_outcome("dim0", "a", call, fast=False)
        td = lazy_stack([_flat_get_member(i) for i in range(2)])
        with mock.patch.object(
            TensorDict, "_get_str", autospec=True, side_effect=TensorDict._get_str
        ) as get_str:
            try:
                call(td, "a")
            except TypeError:
                pass
            assert get_str.called

    @pytest.mark.parametrize("where", ["every member", "last member"])
    def test_flat_get_nested_tensor_leaf(self, where):
        # #3573: a nested tensor is a torch.Tensor instance whose shape cannot
        # be read, and that cannot be stacked. The general path stacks the
        # leaves: get_item_shape returns, and a read that raises does so with
        # the general path's error
        def make():
            return lazy_stack(
                [
                    TensorDict(
                        a=torch.nested.nested_tensor([torch.zeros(4)] * 3)
                        if where == "every member" or i == 2
                        else torch.zeros(3, 4),
                        b=torch.zeros(3),
                        batch_size=[3],
                    )
                    for i in range(3)
                ]
            )

        def outcome(call):
            try:
                return call(make())
            except Exception as err:
                return type(err), str(err), type(err.__cause__), str(err.__cause__)

        td = make()
        assert td.get_item_shape("a") == torch.Size([3, 3, 4])
        as_list = td.get("a", as_list=True)
        assert all(a is member["a"] for a, member in zip(as_list, td.tensordicts))
        assert td.get("b").shape == (3, 3)
        for call in (
            lambda td: td.get_item_shape("a"),
            lambda td: td.get("a"),
            lambda td: td["a"],
            lambda td: td.get("a", None),
        ):
            result = outcome(call)
            with mock.patch("tensordict._lazy.is_compiling", return_value=True):
                assert result == outcome(call)

    def test_flat_get_under_function_mode(self):
        # #3573: under a torch function mode (torch.set_default_device, `with
        # torch.device(...)`) every attribute read of a tensor goes through
        # the mode. The read of the members' leaves reads none: the mode sees
        # the torch.stack call of the general path, and nothing else
        members = [_flat_get_member(i) for i in range(3)]
        td = lazy_stack(members)
        expected = torch.stack([member["a"] for member in members])
        called = []

        class Record(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                called.append(resolve_name(func))
                return func(*args, **(kwargs or {}))

        with Record():
            result = td.get("a")
        assert called == ["torch.stack"]
        assert torch.equal(result, expected)
        with (
            mock.patch.object(
                TensorDict, "_get_str", autospec=True, side_effect=TensorDict._get_str
            ) as get_str,
            torch.device("cpu"),
        ):
            result = td.get("a")
        assert not get_str.called
        assert torch.equal(result, expected)

    @pytest.mark.parametrize("padding_side", ["right", "left"])
    def test_lazy_stack_nested_get_padded_ragged(self, padding_side):
        # a [prompts, samples] stack with ragged lengths: every ragged dim is
        # padded, not only dim 0 of each member
        lengths = [[1, 2], [2, 3]]
        grouped = lazy_stack(
            [
                lazy_stack([TensorDict(tokens=torch.full((n,), n + 1.0)) for n in row])
                for row in lengths
            ]
        )
        padded = grouped.get("tokens", as_padded_tensor=True, padding_side=padding_side)
        assert padded.shape == (2, 2, 3)
        flat = grouped.view(-1).get(
            "tokens", as_padded_tensor=True, padding_side=padding_side
        )
        assert (padded == flat.view(2, 2, 3)).all()
        # members ragged after dim 0, such as [1, L] token rows
        rows = [torch.ones(1, 3), torch.ones(1, 5)]
        td = lazy_stack([TensorDict(tokens=row) for row in rows])
        expected = torch.zeros(2, 1, 5)
        if padding_side == "right":
            expected[0, :, :3] = 1
        else:
            expected[0, :, 2:] = 1
        expected[1] = 1
        for out in (
            td.get("tokens", as_padded_tensor=True, padding_side=padding_side),
            LazyStackedTensorDict.lazy_stack(
                rows, as_padded_tensor=True, padding_side=padding_side
            ),
        ):
            assert (out == expected).all()
        # the jagged layout has a single ragged level
        with pytest.raises(ValueError, match=r"view\(-1\)"):
            grouped.get("tokens", as_nested_tensor=True)

    def test_get_padded_no_broadcast(self):
        # #3445: as_padded_tensor broadcast size-1 dims instead of padding them
        ls = lazy_stack(
            [
                lazy_stack(
                    [
                        TensorDict(t=torch.tensor([1, 2, 3])),
                        TensorDict(t=torch.tensor([4, 5])),
                    ]
                ),
                lazy_stack(
                    [TensorDict(t=torch.tensor([7])), TensorDict(t=torch.tensor([8]))]
                ),
            ]
        )
        assert ls.get("t", as_padded_tensor=True, padding_value=-1).tolist() == [
            [[1, 2, 3], [4, 5, -1]],
            [[7, -1, -1], [8, -1, -1]],
        ]
        # the result does not depend on the order of the members
        a = TensorDict(x=torch.ones(2, 3), batch_size=[2])
        b = TensorDict(x=torch.full((2, 1), 2.0), batch_size=[2])
        expected = [[2.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
        assert lazy_stack([a, b]).get("x", as_padded_tensor=True)[1].tolist() == (
            expected
        )
        assert lazy_stack([b, a]).get("x", as_padded_tensor=True)[0].tolist() == (
            expected
        )

    def test_get_padded_unchanged(self):
        # #3445: inputs that were padded correctly keep their result
        ls = lazy_stack(
            [TensorDict(t=torch.tensor([1, 2, 3])), TensorDict(t=torch.tensor([4, 5]))]
        )
        out = ls.get("t", as_padded_tensor=True, padding_value=-1)
        assert out.dtype == torch.int64
        assert out.tolist() == [[1, 2, 3], [4, 5, -1]]
        out = ls.get("t", as_padded_tensor=True, padding_side="left")
        assert out.tolist() == [[1, 2, 3], [0, 4, 5]]
        # equal trailing dims, ragged dim 0
        ls = lazy_stack(
            [
                TensorDict(x=torch.ones(1, 2), batch_size=[]),
                TensorDict(x=torch.full((3, 2), 2.0), batch_size=[]),
            ]
        )
        out = ls.get("x", as_padded_tensor=True, padding_value=-1)
        assert out.dtype == torch.float32
        assert out.tolist() == [
            [[1.0, 1.0], [-1.0, -1.0], [-1.0, -1.0]],
            [[2.0, 2.0], [2.0, 2.0], [2.0, 2.0]],
        ]
        # mixed dtypes keep the cast to the first member's dtype if it is the
        # promoted dtype, if torch cannot promote them, or if the padding value
        # does not fit the promoted dtype
        for first, second, expected in (
            (torch.float32, torch.int64, [[1.0, 2.0, 3.0], [0.0, 0.0, -1.0]]),
            (torch.bool, torch.uint8, [[True, True, True], [False, False, True]]),
            (torch.int64, torch.uint16, [[1, 2, 3], [0, 0, -1]]),
            (torch.float32, torch.float8_e4m3fn, [[1, 2, 3], [0.25, 0.75, -1]]),
        ):
            ls = lazy_stack(
                [
                    TensorDict(r=torch.tensor([1, 2, 3], dtype=first)),
                    TensorDict(r=torch.tensor([0.25, 0.75]).to(second)),
                ]
            )
            out = ls.get("r", as_padded_tensor=True, padding_value=-1)
            assert out.dtype == first
            assert out.tolist() == expected
        # tensors of different ndims still raise
        ls = lazy_stack([TensorDict(x=torch.ones(2, 3)), TensorDict(x=torch.ones(2))])
        with pytest.raises(RuntimeError):
            ls.get("x", as_padded_tensor=True)

    @pytest.mark.parametrize("padding_side", ["right", "left"])
    def test_get_padded_mixed_dtypes(self, padding_side):
        # #3466: members of mixed dtypes were cast to the first member's
        # dtype, which truncated floats; they get the dtype ls[key] gives
        right = padding_side == "right"
        # the issue's case, of equal sizes
        for values in ([[1, 0], [0.25, 0.75]], [[0.25, 0.75], [1, 0]]):
            ls = lazy_stack([TensorDict(r=torch.tensor(v)) for v in values])
            out = ls.get("r", as_padded_tensor=True, padding_side=padding_side)
            assert out.dtype == ls["r"].dtype == torch.float32
            assert (out == ls["r"]).all()
        # ragged sizes, flat and nested keys
        ints, floats = torch.tensor([1, 2, 3]), torch.tensor([0.25, 0.75])
        ls = lazy_stack(
            [TensorDict(r=ints, n={"r": ints}), TensorDict(r=floats, n={"r": floats})]
        )
        expected = [[1, 2, 3], [0.25, 0.75, -1] if right else [-1, 0.25, 0.75]]
        for key in ("r", ("n", "r")):
            out = ls.get(
                key, as_padded_tensor=True, padding_value=-1, padding_side=padding_side
            )
            assert out.dtype == torch.float32
            assert out.tolist() == expected
        out = LazyStackedTensorDict.lazy_stack(
            [ints, floats],
            as_padded_tensor=True,
            padding_value=-1,
            padding_side=padding_side,
        )
        assert out.dtype == torch.float32
        assert out.tolist() == expected
        # a lazy stack of lazy stacks
        ls = lazy_stack(
            [
                lazy_stack([TensorDict(r=ints), TensorDict(r=ints[:1])]),
                lazy_stack([TensorDict(r=floats), TensorDict(r=floats)]),
            ]
        )
        out = ls.get("r", as_padded_tensor=True, padding_value=-1)
        assert out.dtype == torch.float32
        assert out.tolist() == [
            [[1, 2, 3], [1, -1, -1]],
            [[0.25, 0.75, -1], [0.25, 0.75, -1]],
        ]
        # neither dtype holds the other's values: uint8 and int8 give int16
        small = [torch.tensor([200], dtype=torch.uint8), torch.tensor([-1, -2]).char()]
        for members, expected in (
            (small, [[200, 0], [-1, -2]] if right else [[0, 200], [-1, -2]]),
            (small[::-1], [[-1, -2], [200, 0]] if right else [[-1, -2], [0, 200]]),
        ):
            ls = lazy_stack([TensorDict(r=t) for t in members])
            out = ls.get("r", as_padded_tensor=True, padding_side=padding_side)
            assert out.dtype == torch.int16
            assert out.tolist() == expected
        # 2-D members whose trailing dims differ are padded, not broadcast
        ls = lazy_stack(
            [
                TensorDict(x=torch.ones(1, 2).long()),
                TensorDict(x=torch.full((2, 1), 0.5)),
            ]
        )
        out = ls.get("x", as_padded_tensor=True, padding_side=padding_side)
        assert out.dtype == torch.float32
        assert out.tolist() == [
            [[1.0, 1.0], [0.0, 0.0]] if right else [[0.0, 0.0], [1.0, 1.0]],
            [[0.5, 0.0], [0.5, 0.0]] if right else [[0.0, 0.5], [0.0, 0.5]],
        ]

    def test_get_padded_mixed_dtypes_unchanged(self):
        # #3466: mixed dtypes keep the cast to the first member's dtype when
        # the padding value does not fit the promoted dtype
        ls = lazy_stack(
            [
                TensorDict(r=torch.tensor([1, 2, 3], dtype=torch.int32)),
                TensorDict(r=torch.tensor([0.25, 0.75], dtype=torch.float16)),
            ]
        )
        out = ls.get("r", as_padded_tensor=True, padding_value=1e5)
        assert out.dtype == torch.int32
        assert out[0].tolist() == [1, 2, 3] and out[1, -1].item() == 100000
        # padding values that are not real numbers raise as before
        for padding_value in (1j, None, "x"):
            with pytest.raises(TypeError, match="pad_sequence"):
                ls.get("r", as_padded_tensor=True, padding_value=padding_value)
        # an int that int64 holds but its double does not
        ls = lazy_stack(
            [
                TensorDict(r=torch.tensor([True, False, True])),
                TensorDict(r=torch.tensor([1])),
            ]
        )
        out = ls.get("r", as_padded_tensor=True, padding_value=2**63 - 1)
        assert out.dtype == torch.bool
        # members on different devices raise as before
        ls = lazy_stack(
            [
                TensorDict(r=torch.tensor([1, 2, 3], dtype=torch.uint8)),
                TensorDict(r=torch.tensor([-1, -2], dtype=torch.int8, device="meta")),
            ]
        )
        with pytest.raises(RuntimeError, match="uint8_t without overflow"):
            ls.get("r", as_padded_tensor=True, padding_value=-1)

    @pytest.mark.parametrize("padding_side", ["right", "left"])
    def test_get_padded_zero_dim(self, padding_side):
        # 0-d entries have no dim to pad: they are stacked, as get() does
        ls = lazy_stack(
            [TensorDict(a=torch.tensor(1.0)), TensorDict(a=torch.tensor(2))]
        )
        out = ls.get("a", as_padded_tensor=True, padding_side=padding_side)
        torch.testing.assert_close(out, ls.get("a"))
        assert out.dtype == torch.float32
        # members with batch dims and 0-d leaves read a padded 1-d entry
        ls = lazy_stack(
            [
                TensorDict(n=TensorDict(a=torch.tensor(1.0))),
                TensorDict(n=TensorDict(a=torch.tensor(2.0))),
            ]
        )
        out = ls.get(("n", "a"), as_padded_tensor=True, padding_side=padding_side)
        assert out.tolist() == [1.0, 2.0]
        # 0-d and 1-d entries still raise
        ls = lazy_stack([TensorDict(a=torch.tensor(1.0)), TensorDict(a=torch.ones(2))])
        with pytest.raises(RuntimeError):
            ls.get("a", as_padded_tensor=True, padding_side=padding_side)

    def test_lazy_stack_nested_tensordict_as_list(self):
        """Regression test: as_list should return list for leaf tensors,
        but properly stack nested TensorDicts"""
        # Create nested structure with TensorDicts
        inner_td0 = TensorDict({"full": torch.randn(3)})
        inner_td1 = TensorDict({"full": torch.randn(4)})

        td0 = TensorDict({"log_probs": inner_td0})
        td1 = TensorDict({"log_probs": inner_td1})

        stacked = lazy_stack([td0, td1])

        # This should return a list of tensors (the leaf values), not a list of TensorDicts
        result = stacked.get(("log_probs", "full"), as_list=True)
        assert isinstance(result, list)
        assert len(result) == 2
        assert isinstance(result[0], torch.Tensor)
        assert isinstance(result[1], torch.Tensor)
        assert result[0].shape == torch.Size([3])
        assert result[1].shape == torch.Size([4])

        # Verify intermediate TensorDict is properly stacked
        log_probs = stacked.get("log_probs")
        assert isinstance(log_probs, LazyStackedTensorDict)

    @pytest.mark.parametrize("pos1", range(8))
    @pytest.mark.parametrize("pos2", range(8))
    @pytest.mark.parametrize("pos3", range(8))
    def test_lazy_indexing(self, pos1, pos2, pos3):
        torch.manual_seed(0)
        td_leaf_1 = TensorDict({"a": torch.ones(2, 3)}, [])
        inner = LazyStackedTensorDict.lazy_stack([td_leaf_1] * 4, 0)
        middle = LazyStackedTensorDict.lazy_stack([inner] * 3, 0)
        outer = LazyStackedTensorDict.lazy_stack([middle] * 2, 0)
        outer_dense = outer.to_tensordict(retain_none=True)
        pos1 = self._idx_list[pos1]
        pos2 = self._idx_list[pos2]
        pos3 = self._idx_list[pos3]
        index = (pos1, pos2, pos3)
        result = outer[index]
        ref_tensor = torch.zeros(outer.shape)
        assert result.batch_size == ref_tensor[index].shape, (
            result.batch_size,
            ref_tensor[index].shape,
            index,
        )
        assert result.batch_size == outer_dense[index].shape, (
            result.batch_size,
            outer_dense[index].shape,
            index,
        )

    def test_lazy_mask_hetero(self):
        td = LazyStackedTensorDict(
            TensorDict({"a": torch.zeros(6, 3), "b": "a string!"}, batch_size=[6]),
            TensorDict({"a": torch.ones(6, 4), "b": "another string!"}, batch_size=[6]),
            TensorDict(
                {"a": torch.ones(6, 5) * 2, "b": "a third string!"}, batch_size=[6]
            ),
            stack_dim=1,
        )
        mask0a = torch.zeros(6, dtype=torch.bool)
        mask0a[:3] = 1
        mask0b = ~mask0a
        split0 = td[mask0a], td[mask0b]
        assert (torch.cat(split0, dim=0) == td).all()

        mask0a = torch.zeros(6, dtype=torch.bool)
        mask0c = mask0a.clone()
        mask0a[:3] = 1
        mask0b = ~mask0a
        split0 = td[mask0a], td[mask0b], td[mask0c]
        assert (torch.cat(split0, dim=0) == td).all()

        mask1a = torch.zeros(3, dtype=torch.bool)
        mask1a[:2] = 1
        mask1b = ~mask1a
        split1 = td[:, mask1a], td[:, mask1b]
        assert (torch.cat(split1, dim=1) == td).all()

        mask1a = torch.zeros(3, dtype=torch.bool)
        mask1c = mask1a.clone()
        mask1a[:2] = 1
        mask1b = ~mask1a
        split1b = td[:, mask1a], td[:, mask1b], td[:, mask1c]
        assert (torch.cat(split1b, dim=1) == td).all()

    @pytest.mark.parametrize("stack_dim", [0, 1, 2])
    @pytest.mark.parametrize("mask_dim", [0, 1, 2])
    @pytest.mark.parametrize("single_mask_dim", [True, False])
    @pytest.mark.parametrize("device", get_available_devices())
    def test_lazy_mask_indexing(self, stack_dim, mask_dim, single_mask_dim, device):
        torch.manual_seed(0)
        td = TensorDict({"a": torch.zeros(9, 10, 11)}, [9, 10, 11], device=device)
        td = LazyStackedTensorDict.lazy_stack(
            [
                td,
                td.apply(lambda x: x + 1),
                td.apply(lambda x: x + 2),
                td.apply(lambda x: x + 3),
            ],
            stack_dim,
        )
        mask = torch.zeros(())
        while not mask.any():
            if single_mask_dim:
                mask = torch.zeros(td.shape[mask_dim], dtype=torch.bool).bernoulli_()
            else:
                mask = torch.zeros(
                    td.shape[mask_dim : mask_dim + 2], dtype=torch.bool
                ).bernoulli_()
        index = (slice(None),) * mask_dim + (mask,)
        tdmask = td[index]
        assert tdmask["a"].shape == td["a"][index].shape
        assert (tdmask["a"] == td["a"][index]).all()
        index = (0,) * mask_dim + (mask,)
        tdmask = td[index]
        assert tdmask["a"].shape == td["a"][index].shape
        assert (tdmask["a"] == td["a"][index]).all()
        index = (slice(1),) * mask_dim + (mask,)
        tdmask = td[index]
        assert tdmask["a"].shape == td["a"][index].shape
        assert (tdmask["a"] == td["a"][index]).all()

    @pytest.mark.parametrize("stack_dim", [0, 1, 2, 3])
    @pytest.mark.parametrize(
        "pattern",
        [
            "ts t",
            "t st",
            "ts ts",
            "st st",
            "ts s t",
            "t s s t",
            "t is t",
            "t s i t",
            "s t s t",
        ],
    )
    def test_lazy_separated_tensor_indices(self, stack_dim, pattern):
        # tensor indices separated by a slice put the broadcast dim first,
        # as in the dense tensordict (#1838)
        shape = (3, 4, 2)
        tds = [TensorDict({"x": torch.randn(*shape)}, list(shape)) for _ in range(5)]
        lazy = lazy_stack(tds, stack_dim)
        dense = lazy.to_tensordict()
        index = []
        for code, size in zip(pattern.replace(" ", ""), lazy.batch_size):
            if code == "t":
                index.append(torch.randint(0, size, (2,)))
            elif code == "s":
                index.append(slice(None))
            else:
                index.append(0)
        index = tuple(index)
        expected = dense[index]
        result = lazy[index]
        assert result.batch_size == expected.batch_size
        assert (result["x"] == expected["x"]).all()

    def test_lazy_separated_tensor_indices_slice_bounds(self):
        tds = [TensorDict({"x": torch.randn(3, 4)}, [3, 4]) for _ in range(5)]
        lazy = lazy_stack(tds, 2)
        dense = lazy.to_tensordict()
        index = (torch.tensor([0, 2]), slice(1, 3), torch.tensor([4, 1]))
        result = lazy[index]
        expected = dense[index]
        assert result.batch_size == expected.batch_size
        assert (result["x"] == expected["x"]).all()

    @pytest.mark.parametrize("stack_dim", [0, 1, 2])
    @pytest.mark.parametrize(
        "index",
        [
            (slice(None), 0),
            # scalar bools inside a tuple are advanced indices that use no dim
            (True, slice(None), [0, 1]),
            (slice(None), torch.tensor(True), [1, 0]),
            (0, False),
            (False, slice(None)),
            # None between advanced indices puts their block first
            ([0, 1], None, [1, 0]),
            # N-D index tensors that broadcast together
            (torch.tensor([[0], [2]]), torch.tensor([1, 3])),
            # the same position twice
            (torch.tensor([1, 0, 1]), torch.tensor([1, 0, 1])),
            # a 2-D mask
            (
                slice(None),
                torch.tensor(
                    [[True, False], [False, True], [True, True], [False, False]]
                ),
            ),
        ],
    )
    @pytest.mark.parametrize(
        "op", ["getitem", "setitem", "setitem_scalar", "set_at_", "update_at_"]
    )
    def test_lazy_index_matches_dense(self, stack_dim, index, op):
        dense = TensorDict(
            {
                "a": torch.arange(24.0).view(3, 4, 2),
                # torch casts a written scalar to the dtype of the entry
                "c": torch.arange(24).view(3, 4, 2),
                "nested": {"b": torch.arange(48.0).view(3, 4, 2, 2)},
            },
            [3, 4, 2],
        )
        lazy = LazyStackedTensorDict.lazy_stack(
            dense.clone().unbind(stack_dim), stack_dim
        )
        if op == "getitem":
            result, expected = lazy[index], dense[index]
            assert result.batch_size == expected.batch_size
            assert (result.to_tensordict() == expected).all()
            return
        if op == "setitem":
            value = dense[index].apply(lambda x: -1 - x)
            lazy[index] = value
            dense[index] = value
        elif op == "setitem_scalar":
            lazy[index] = -1.0
            dense[index] = -1.0
        elif op == "set_at_":
            value = -1 - dense["nested", "b"][index]
            lazy.set_at_(("nested", "b"), value, index)
            dense.set_at_(("nested", "b"), value, index)
        else:
            value = dense[index].apply(lambda x: -1 - x)
            lazy.update_at_(value, index)
            dense.update_at_(value, index)
        assert (lazy.to_tensordict() == dense).all()

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize(
        "index",
        [
            ([0], [1, 3]),
            ([2], [[1, 3], [0, 2]]),
            ([0, 2], [[1], [3]]),
            (range(2, -1, -1), [[0], [3]]),
            ([0, 2], slice(None), [1, 0]),
            ([1, 0], 0, [1, 0]),
            ([], [1]),
            ([1], []),
            ([-1, 0, -1], [[3, 2, 1]]),
        ],
        ids=str,
    )
    @pytest.mark.parametrize("op", ["getitem", "setitem", "setitem_scalar"])
    def test_lazy_index_list_broadcast_matches_dense(self, stack_dim, index, op):
        # #3901: a list on the stack dim is read without a tensor; it
        # broadcasts against the other advanced indices as in the dense
        # tensordict
        shape = (3, 4, 2) if stack_dim == 0 else (2, 3, 4, 2)
        if stack_dim == 1:
            index = (slice(None),) + index
        numel = math.prod(shape)
        dense = TensorDict(
            {
                "a": torch.arange(float(numel)).view(shape),
                "nested": {"b": torch.arange(2.0 * numel).view(*shape, 2)},
            },
            shape,
        )
        lazy = LazyStackedTensorDict.lazy_stack(
            dense.clone().unbind(stack_dim), stack_dim
        )
        if op == "getitem":
            result, expected = lazy[index], dense[index]
            assert result.batch_size == expected.batch_size
            assert (result.to_tensordict() == expected).all()
            return
        if op == "setitem":
            value = dense[index].apply(lambda x: -1 - x)
            lazy[index] = value
            dense[index] = value
        else:
            lazy[index] = -1.0
            dense[index] = -1.0
        assert (lazy.to_tensordict() == dense).all()

    @pytest.mark.parametrize(
        "stack_dim,member_shape,index,source_index",
        [
            (0, (), torch.tensor([1, 0]), torch.tensor([0, 1])),
            (0, (), [1, 0], [0, 1]),
            (0, (), np.array([1, 0]), np.array([0, 1])),
            (0, (), [3, 2, 1, 0], [0, 1, 2, 3]),
            (0, (), [1, 2, 3], [0, 1, 2]),
            (0, (), torch.tensor([[1], [0]]), torch.tensor([[0], [1]])),
            (
                0,
                (),
                torch.tensor([False, True, True, True]),
                torch.tensor([True, True, True, False]),
            ),
            (0, (), slice(None), [3, 2, 1, 0]),
            (0, (3,), torch.tensor([1, 0]), torch.tensor([0, 1])),
            (
                0,
                (3,),
                torch.tensor([False, True, True, True]),
                torch.tensor([True, True, True, False]),
            ),
            (0, (3,), ([1, 0], slice(0, 2)), ([0, 1], slice(0, 2))),
            (0, (3,), ([1, 0], slice(None)), ([0, 1], slice(None))),
            (1, (3,), (slice(None), [1, 0]), (slice(None), [0, 1])),
            (
                1,
                (3,),
                (slice(None), torch.tensor([False, True, True, True])),
                (slice(None), torch.tensor([True, True, True, False])),
            ),
        ],
    )
    @pytest.mark.parametrize("op", ["setitem", "setitem_copy", "update_at_"])
    def test_lazy_setitem_overlapping_value(
        self, stack_dim, member_shape, index, source_index, op
    ):
        # the value is a read of the same stack, so its members share memory
        # with the members that the write changes
        lazy = LazyStackedTensorDict.lazy_stack(
            [
                TensorDict(
                    {
                        "a": torch.arange(2.0 * torch.Size(member_shape).numel())
                        .view(*member_shape, 2)
                        .add(100 * i),
                        "nested": {"b": torch.full(member_shape, float(i))},
                    },
                    member_shape,
                )
                for i in range(4)
            ],
            stack_dim,
        )
        dense = lazy.to_tensordict()
        for td in (lazy, dense):
            value = td[source_index]
            if op == "setitem":
                td[index] = value
            elif op == "setitem_copy":
                # new tensordicts that share the tensors of the members
                td[index] = value.copy()
            else:
                td.update_at_(value, index)
        assert (lazy.to_tensordict() == dense).all()

    @pytest.mark.parametrize("transform", ["vmap", "vjp"])
    def test_lazy_setitem_overlapping_value_functorch(self, transform):
        # #4048: the tensors that these transforms wrap have no storage of their
        # own, and the write raised when it looked for shared memory
        class Row(TensorClass):
            a: torch.Tensor

        def params(**kwargs):
            return TensorDictParams(TensorDict(**kwargs), no_convert=True)

        def shift(x, cls=TensorDict):
            td = lazy_stack([cls(a=row.clone(), batch_size=[1]) for row in x.unbind(0)])
            td[None, 1:] = td[None, :-1]
            other = lazy_stack([cls(a=row + 10, batch_size=[1]) for row in x.unbind(0)])
            td[1:3] = other[:2]
            return td.get("a")

        x = torch.arange(8.0).view(2, 4, 1)
        expected = torch.stack([shift(row) for row in x])
        assert expected[0].flatten().tolist() == [0.0, 10.0, 11.0, 2.0]
        if transform == "vmap":
            for cls in (TensorDict, Row, params):
                result = torch.vmap(functools.partial(shift, cls=cls))(x)
                assert (result == expected).all()
        else:
            result, pullback = torch.func.vjp(shift, x[0])
            assert (result == expected[0]).all()
            (grad,) = pullback(torch.ones(4, 1))
            # the first row is read twice, and the last one is overwritten
            assert grad.flatten().tolist() == [2.0, 1.0, 1.0, 0.0]

    @pytest.mark.parametrize("remove", ["mutations", "mutations_and_views"])
    def test_lazy_setitem_overlapping_value_functionalize(self, remove):
        # #4048: a view gets new memory after a write to its base
        def shift(x):
            td = lazy_stack(
                [TensorDict(a=row.clone(), batch_size=[1]) for row in x.unbind(0)]
            )
            value = td[None, :-1]
            td[1:] = td[:-1].clone()
            td[None, 1:] = value
            return td.get("a")

        x = torch.arange(4.0).view(4, 1)
        result = torch.func.functionalize(shift, remove=remove)(x)
        assert result.flatten().tolist() == [0.0, 0.0, 0.0, 1.0]

    def test_lazy_setitem_overlapping_value_wrapper_subclass(self):
        # #4048: a wrapper subclass, such as a DTensor, has no storage of its own
        def row(i):
            a = torch.full((1, 2), float(i))
            return TensorDict(a=TwoTensor(a, a.clone()), batch_size=[1])

        td = lazy_stack([row(i) for i in range(4)])
        td[None, 1:] = td[None, :-1]
        assert [m["a"].a[0, 0].item() for m in td.tensordicts] == [0.0, 0.0, 1.0, 2.0]
        td[1:3] = lazy_stack([row(5), row(6)])
        assert [m["a"].a[0, 0].item() for m in td.tensordicts] == [0.0, 5.0, 6.0, 2.0]
        # the copy keeps the gradient of a nested TensorDictParams
        value = TensorDict(a=TwoTensor(torch.ones(2, 1, 2), torch.ones(2, 1, 2)))
        value["p"] = TensorDictParams(TensorDict(w=torch.ones(2, 1)))
        value.batch_size = [2, 1]
        for member in td.tensordicts:
            member["p"] = TensorDict(w=torch.zeros(1), batch_size=[1])
        td[1:3] = value
        td[1:3]["p", "w"].sum().backward()
        assert (value["p", "w"].grad == 1).all()

    def test_lazy_setitem_overlapping_value_non_tensor(self):
        stack = NonTensorStack("a", "b", "c", "d")
        stack[1:] = stack[:3]
        assert stack.tolist() == ["a", "a", "b", "c"]

    @pytest.mark.parametrize("op", ["copy_", "update_"])
    @pytest.mark.parametrize(
        "index", [[3, 2, 1, 0], [0, 0, 1, 1], "list", "explicit_reversed"]
    )
    def test_update_from_reordered_read(self, op, index):
        # #3444: copy_/update_ from a read of the same stack that holds its
        # members in another order write the values of the read
        t = lazy_stack([TensorDict(a=torch.full((2,), float(i))) for i in range(4)])
        ptrs = [m["a"].data_ptr() for m in t.tensordicts]
        if index == "list":
            source = t[[3, 2, 1, 0]]
            expected = [3.0, 2.0, 1.0, 0.0]
        elif index == "explicit_reversed":
            source = lazy_stack(t.tensordicts[::-1])
            expected = [3.0, 2.0, 1.0, 0.0]
        else:
            source = t[torch.tensor(index)]
            expected = [float(i) for i in index]
        getattr(t, op)(source)
        assert t["a"][:, 0].tolist() == expected
        # the members keep their storage
        assert [m["a"].data_ptr() for m in t.tensordicts] == ptrs

    @pytest.mark.parametrize("op", ["copy_", "inner copy_", "inner update_"])
    @pytest.mark.parametrize("source", ["tensor", "reversed", "list", "roll", "unbind"])
    def test_copy_from_reordered_read_tensorclass(self, op, source):
        # #3822: copy_ from a reordered read of a lazy stack of tensorclasses
        # wrote the wrong rows
        ls = lazy_stack(
            [
                _Row3822(
                    a=torch.full((2,), float(i)),
                    s=f"x{i}",
                    inner=_Leaf3822(a=torch.full((2,), float(i)), batch_size=[2]),
                    batch_size=[2],
                )
                for i in range(4)
            ]
        )
        members = ls._tensordict.tensordicts
        ptrs = [(m["a"].data_ptr(), m["inner", "a"].data_ptr()) for m in members]
        index = [1, 2, 3, 0] if source == "roll" else [3, 2, 1, 0]
        if source == "tensor":
            value = ls[torch.tensor(index)]
        elif source == "reversed":
            value = ls[::-1]
        elif source == "unbind":
            value = lazy_stack(list(ls.unbind(0))[::-1])
        else:
            value = ls[index]
        if op == "copy_":
            ls.copy_(value)
        else:
            getattr(ls._tensordict, op.split()[1])(value)
        assert ls.a[:, 0].tolist() == [float(i) for i in index]
        assert ls.inner.a[:, 0].tolist() == [float(i) for i in index]
        assert [m.s for m in ls.unbind(0)] == [f"x{i}" for i in index]
        # the members keep their storage
        assert [
            (m["a"].data_ptr(), m["inner", "a"].data_ptr()) for m in members
        ] == ptrs

    @pytest.mark.parametrize("op", ["copy_", "update_", "inner update_"])
    @pytest.mark.parametrize("index", [[0, 2, 2, 3], [0, 1, 1, 3], [0, 0, 2, 3]])
    def test_copy_from_read_tensorclass_expanded_member(self, op, index):
        # #3822: a member that is its own piece is written from itself, as
        # before, also where its leaf is expanded and could not be written to
        ls = lazy_stack(
            [
                _Leaf3822(
                    a=torch.zeros(1).expand(3)
                    if i == 0
                    else torch.full((3,), float(i)),
                    batch_size=[3],
                )
                for i in range(4)
            ]
        )
        if op == "inner update_":
            ls._tensordict.update_(ls[index])
        else:
            getattr(ls, op)(ls[index])
        assert ls.a[:, 0].tolist() == [float(i) for i in index]

    @pytest.mark.parametrize("op", ["copy_", "update_"])
    @pytest.mark.parametrize("index", [[1, 2, 3, 3], [1, 1, 2, 3], [3, 2, 1, 0]])
    def test_update_from_reordered_read_non_tensor(self, op, index):
        # #3444: the non-tensor data of a reordered read is written by
        # reference, and data that cannot be deep-copied does not raise
        objs = [(i for i in range(j)) for j in range(4)]
        t = lazy_stack(
            [
                TensorDict(a=torch.full((2,), float(i)), o=NonTensorData(objs[i]))
                for i in range(4)
            ]
        )
        getattr(t, op)(t[torch.tensor(index)])
        assert t["a"][:, 0].tolist() == [float(i) for i in index]
        assert all(m["o"] is objs[i] for m, i in zip(t.tensordicts, index))

    @pytest.mark.parametrize("op", ["copy_", "update_"])
    @pytest.mark.parametrize("source", ["self", "slice", "flip", "fresh"])
    def test_update_from_same_order_read(self, op, source):
        # #3444: sources that are not reordered reads of the stack are
        # written as before
        t = lazy_stack([TensorDict(a=torch.full((2,), float(i))) for i in range(4)])
        ptrs = [m["a"].data_ptr() for m in t.tensordicts]
        if source == "self":
            value, expected = t, [0.0, 1.0, 2.0, 3.0]
        elif source == "slice":
            value, expected = t[:], [0.0, 1.0, 2.0, 3.0]
        elif source == "flip":
            value, expected = t.flip(0), [3.0, 2.0, 1.0, 0.0]
        else:
            value = lazy_stack(
                [TensorDict(a=torch.full((2,), float(10 + i))) for i in range(4)]
            )
            expected = [10.0, 11.0, 12.0, 13.0]
        getattr(t, op)(value)
        assert t["a"][:, 0].tolist() == expected
        assert [m["a"].data_ptr() for m in t.tensordicts] == ptrs

    @pytest.mark.parametrize("keys_to_update", [None, ["a"]])
    def test_update_from_reordered_read_member_into_itself(self, keys_to_update):
        # #3444: a member that is its own piece of a reordered read is written
        # as before: with keys_to_update, its leaf is not copied into itself,
        # so a graph that saved the leaf still runs backward
        w = torch.ones(2, requires_grad=True)
        t = lazy_stack([TensorDict(a=torch.full((2,), float(i)) * w) for i in range(4)])
        leaf = t.tensordicts[3]["a"]
        version = leaf._version
        y = (leaf * w).sum()
        t.update_(t[torch.tensor([1, 2, 3, 3])], keys_to_update=keys_to_update)
        assert t["a"][:, 0].tolist() == [1.0, 2.0, 3.0, 3.0]
        if keys_to_update is not None:
            assert leaf._version == version
            y.backward()

    @pytest.mark.parametrize("clone", [False, True])
    @pytest.mark.parametrize("index", [[2, 1, 0], [1, 2, 0], [0, 0, 1], [1, 2, 2]])
    @pytest.mark.parametrize("kind", ["td", "typed", "tensorclass"])
    def test_replacing_update_from_reordered_read(self, kind, index, clone):
        # #4064: update from a read of the same stack that holds its members in
        # another order writes the values of the read
        cls = {"td": TensorDict, "typed": _Typed4064, "tensorclass": _Class4064}[kind]
        t = lazy_stack(
            [
                cls(
                    a=torch.full((2,), float(i)),
                    n=TensorDict(b=torch.tensor(i)),
                    s=str(i),
                    batch_size=[],
                )
                for i in range(3)
            ]
        )
        tensors = [t[i].get("a") for i in range(3)]
        assert t.update(t[index], clone=clone) is t
        assert t.get("a")[:, 0].tolist() == index
        assert t.get(("n", "b")).tolist() == index
        assert [t[i].to_dict()["s"] for i in range(3)] == [str(i) for i in index]
        if not clone:
            # each member holds the tensors of the row that it took
            assert all(t[i].get("a") is tensors[j] for i, j in enumerate(index))
        # the members share no nested tensordict
        t[0].get("n")["b"] = torch.tensor(7)
        assert t.get(("n", "b")).tolist() == [7, *index[1:]]

    @pytest.mark.parametrize("key", ["p", ("n", "p")])
    def test_replacing_update_from_reordered_read_exclusive_keys(self, key):
        # #4064: an entry that only the first member holds goes to the last one
        # as it is: a copy of a TensorDictParams would be another module
        params = TensorDictParams(TensorDict(w=torch.nn.Parameter(torch.ones(2))))
        t = lazy_stack(
            [
                TensorDict({"a": torch.tensor(i), ("n", "b"): torch.tensor(i)})
                for i in range(3)
            ]
        )
        t.tensordicts[0][key] = params
        t.update(t[[2, 1, 0]])
        assert t["a"].tolist() == [2, 1, 0]
        assert t["n", "b"].tolist() == [2, 1, 0]
        assert t.tensordicts[2][key] is params

    def test_replacing_update_from_reordered_read_missing_key(self):
        # #4064: a member that lacks a nested tensordict gets the values that
        # its source held before the update
        t = lazy_stack(
            [
                TensorDict({"a": torch.tensor(i), ("n", "b"): torch.tensor(i)})
                for i in range(3)
            ]
        )
        del t.tensordicts[0]["n"]
        t.update(t[[1, 2, 0]])
        assert t["a"].tolist() == [1, 2, 0]
        assert t["n", "b"].tolist() == [1, 2, 2]

    def test_replacing_update_from_reordered_read_mixed_entries(self):
        # #4064: an entry that is a tensordict in one member and a tensor in the
        # other is replaced, not merged
        nested = TensorDict(b=torch.tensor(0))
        t = lazy_stack([TensorDict(n=nested), TensorDict(n=torch.tensor(1))])
        t.update(t[[1, 0]])
        first, last = t.tensordicts
        assert first["n"] == 1
        assert last["n"] is nested

    def test_replacing_update_from_reordered_read_other_shapes(self):
        # #4064: an entry that the update does not read is not stacked, which
        # would raise here
        ragged = lazy_stack([TensorDict(b=torch.ones(1)), TensorDict(b=torch.ones(2))])
        nested = TensorDict(b=TensorDict(), batch_size=[2])
        t = lazy_stack(
            [
                TensorDict(a=torch.tensor(0), n=nested),
                TensorDict(a=torch.tensor(1), n=ragged),
            ]
        )
        t.update(t[[1, 0]], keys_to_update=["a"])
        assert t["a"].tolist() == [1, 0]

    def test_replacing_update_from_reordered_read_non_tensor(self):
        # #4064: the non-tensor data is not deep-copied
        values = [(i for _ in range(i)) for i in range(3)]
        t = lazy_stack([TensorDict(s=NonTensorData(value)) for value in values])
        t.update(t[[2, 1, 0]])
        assert [td["s"] for td in t.tensordicts] == values[::-1]

    def test_replacing_update_from_reordered_read_batch_size(self):
        # #4064: update_batch_size=True changes non-tensor stacks of other
        # sizes in place
        t = lazy_stack(
            [TensorDict(s=NonTensorStack(*"ab")), TensorDict(s=NonTensorStack(*"cde"))]
        )
        t.update(t[[1, 0]], update_batch_size=True)
        assert [td.get("s").tolist() for td in t.tensordicts] == [[*"cde"], [*"ab"]]
        # one of the same size goes to the other member as it is
        values = [NonTensorData(i).lock_() for i in range(2)]
        t = lazy_stack([TensorDict(s=value) for value in values])
        t.update(t[[1, 0]], update_batch_size=True)
        assert all(td.get("s") is v for td, v in zip(t.tensordicts, values[::-1]))

    @pytest.mark.parametrize("nested", [False, True])
    def test_replacing_update_from_reordered_read_files(self, nested, tmpdir):
        # #4064: an update writes into the arrays of a file
        pytest.importorskip("h5py")
        files = [
            PersistentTensorDict.from_dict(
                TensorDict(a=torch.tensor(i), n=TensorDict(b=torch.tensor(i))),
                str(tmpdir / f"{i}.h5"),
            )
            for i in range(3)
        ]
        t = lazy_stack([TensorDict(f=f) for f in files] if nested else files)
        with pytest.warns(UserWarning, match="Replacing an array"):
            t.update(t[[2, 1, 0]])
        assert [f["a"].item() for f in files] == [2, 1, 0]
        assert [f["n", "b"].item() for f in files] == [2, 1, 0]

    @pytest.mark.parametrize(
        "make, holder",
        [
            (_Sub4064, lambda row: row),
            (
                lambda **kw: TensorDict(
                    q=_TypedPart4064.from_tensordict(TensorDict(kw), check=False)
                ),
                lambda row: row["q"],
            ),
            (lambda **kw: TensorDict(q=_ClassPart4064(**kw)), lambda row: row["q"]),
            # an update wraps the nested tensordicts that it reads from it
            (lambda **kw: TensorDict(q=TensorDictParams(TensorDict(kw))), None),
            (lambda **kw: TensorDict(q=TensorDictParams(_ClassPart4064(**kw))), None),
            (
                lambda **kw: TensorDict(q=lazy_stack([TensorDict(kw)])),
                lambda row: row["q"].tensordicts[0],
            ),
        ],
        ids=[
            "subclass",
            "typed",
            "tensorclass",
            "params",
            "params_class",
            "lazy_stack",
        ],
    )
    def test_replacing_update_from_reordered_read_classes(self, make, holder, tmpdir):
        # #4064: whatever class holds them, a file is read before the update
        # writes into it, and an entry that only the first member holds goes to
        # the last one as it is
        pytest.importorskip("h5py")
        files = [
            PersistentTensorDict.from_dict(
                TensorDict(b=torch.tensor(i)), str(tmpdir / f"{i}.h5")
            )
            for i in range(3)
        ]
        locked = TensorDict(b=torch.tensor(0)).lock_()
        t = lazy_stack([make(f=files[0], p=locked), *(make(f=f) for f in files[1:])])
        with pytest.warns(UserWarning, match="Replacing an array"):
            t.update(t[[2, 1, 0]])
        assert [f["b"].item() for f in files] == [2, 1, 0]
        if holder is not None:
            assert holder(t.tensordicts[2]).get("p") is locked

    def test_replacing_update_from_reordered_read_dense_row(self):
        # #4064: an update also merges a dense tensordict into a nested lazy
        # stack, member by member
        params = TensorDictParams(TensorDict(w=torch.ones(1)))
        stack = lazy_stack(
            [TensorDict(p=params, b=torch.tensor(0)), TensorDict(b=torch.tensor(0))]
        )
        dense = TensorDict(b=torch.ones(2), batch_size=[2])
        t = lazy_stack([TensorDict(q=stack), TensorDict(q=dense)])
        t.update(t[[1, 0]])
        first, last = (td["q"] for td in t.tensordicts)
        assert first["b"].tolist() == [1, 1]
        assert last["b"].tolist() == [0, 0]
        assert last.tensordicts[0]["p"] is params

    def test_replacing_update_from_reordered_read_is_leaf(self):
        # #4064: with this is_leaf, the update replaces the nested tensordicts,
        # so each member takes the one of its source as it is
        t = lazy_stack([TensorDict(n=TensorDict(b=torch.tensor(i))) for i in range(3)])
        nested = [td["n"] for td in t.tensordicts]
        t.update(t[[2, 1, 0]], is_leaf=lambda cls: True)
        assert all(td["n"] is n for td, n in zip(t.tensordicts, nested[::-1]))
        # is_leaf does not reach below the entries: m is merged
        t = lazy_stack(
            [TensorDict({("n", "m"): _Sub4064(b=torch.tensor(i))}) for i in range(3)]
        )
        t.update(t[[2, 1, 0]], is_leaf=lambda cls: cls is not TensorDict)
        assert t["n", "m", "b"].tolist() == [2, 1, 0]

    @pytest.mark.parametrize("source", ["self", "repeat", "shift", "partial", "fresh"])
    def test_replacing_update_from_same_order_read(self, source):
        # #4064: a source that is read before the update changes it is not copied
        t = lazy_stack(
            [
                TensorDict({"a": torch.tensor(i), ("n", "b"): torch.tensor(i)})
                for i in range(3)
            ]
        )
        del t.tensordicts[1]["n"]
        fresh = [
            TensorDict({"a": torch.tensor(i), ("n", "b"): torch.tensor(i)})
            for i in range(5, 8)
        ]
        value, expected = {
            "self": (t, [0, 1, 2]),
            "repeat": (t[[0, 0, 0]], [0, 0, 0]),
            "shift": (t[[1, 2, 2]], [1, 2, 2]),
            "partial": (lazy_stack([t.tensordicts[0], *fresh[:2]]), [0, 5, 6]),
            "fresh": (lazy_stack(fresh), [5, 6, 7]),
        }[source]
        nested = value.tensordicts[1].get("n", None)
        t.update(value)
        assert t["a"].tolist() == expected
        # the member that had no nested tensordict takes that of its source
        assert t.tensordicts[1].get("n", None) is nested

    @pytest.mark.parametrize("index", [[2, 1, 0], [1, 2, 2]])
    def test_replacing_update_from_reordered_read_post_init(self, index):
        # #4064: update does not run __post_init__ on a nested tensorclass
        t = lazy_stack(
            [TensorDict(n=_PostInit4064(a=torch.tensor(i))) for i in range(3)]
        )
        t.update(t[index])
        values = [td["n"]._tensordict["a"].item() for td in t.tensordicts]
        assert values == [i + 1 for i in index]

    def test_replacing_update_from_reordered_read_extra_members(self):
        # #4064: the extra members of the source are appended as they were
        # before the update
        t = lazy_stack([TensorDict(a=torch.tensor(i)) for i in range(3)])
        t.update(t[[2, 1, 0, 0]], update_batch_size=True)
        assert t["a"].tolist() == [2, 1, 0, 0]

    @pytest.mark.parametrize("stack_dim", [0, 1, 2])
    @pytest.mark.parametrize(
        "index", [(..., 0), (0, ..., 1), (..., [1, 0]), (..., None)]
    )
    @pytest.mark.parametrize("op", ["set_at_", "set_at_ scalar", "update_at_"])
    def test_lazy_set_at_ellipsis(self, stack_dim, index, op):
        # set_at_ reads the index on the entry, as torch does: the Ellipsis
        # also covers the dims of the entry after the batch dims
        dense = TensorDict(
            {
                "b": torch.arange(48.0).view(3, 4, 2, 2),
                "nested": {"c": torch.arange(48).view(3, 4, 2, 2)},
            },
            [3, 4, 2],
        )
        lazy = LazyStackedTensorDict.lazy_stack(
            dense.clone().unbind(stack_dim), stack_dim
        )
        if op == "set_at_":
            value = -1 - dense["b"][index]
            lazy.set_at_("b", value, index)
            dense.set_at_("b", value, index)
        elif op == "set_at_ scalar":
            lazy.set_at_(("nested", "c"), -7.5, index)
            dense.set_at_(("nested", "c"), -7.5, index)
        else:
            value = TensorDict({"b": -1 - dense["b"][index]})
            lazy.update_at_(value, index)
            dense.update_at_(value, index)
        assert (lazy.to_tensordict() == dense).all()

    def test_lazy_setitem_scalar_unbatched(self):
        # each member writes a scalar as it is, also into an entry that the
        # batch dims don't index
        tds = [
            TensorDict({"a": torch.zeros(2), "u": UnbatchedTensor(torch.zeros(5))}, [2])
            for _ in range(3)
        ]
        lazy = lazy_stack(tds)
        lazy[1] = 5.0
        lazy[[0, 2]] = torch.tensor(4.0)
        for td, value in zip(tds, (4.0, 5.0, 4.0)):
            assert (td["a"] == value).all()
            assert (td["u"] == value).all()

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_set_unbatched(self, stack_dim):
        # #2864: the stack dim does not apply to an unbatched value, so each
        # member holds the whole of it, as unbind of a tensordict gives it
        members = [
            TensorDict(a=torch.zeros(2), n={"b": torch.zeros(2)}, batch_size=[2])
            for _ in range(3)
        ]
        lazy = lazy_stack(members, stack_dim)
        u = UnbatchedTensor(torch.zeros(5))
        lazy.set("u", u)
        lazy["v"] = u
        lazy["n", "u"] = u
        lazy.set(("m", "u"), u)
        for key in ("u", "v", ("n", "u"), ("m", "u")):
            for member in members:
                value = member.get(key)
                assert isinstance(value, UnbatchedTensor)
                assert value.data_ptr() == u.data_ptr()
            with warnings.catch_warnings():
                # the members share the storage
                warnings.simplefilter("error")
                value = lazy.get(key)
            assert isinstance(value, UnbatchedTensor)
            assert value.batch_size == lazy.batch_size
        lazy.set_("u", UnbatchedTensor(torch.ones(5)))
        assert (u == 1).all()

        def check_flatten(td):
            flat = td.flatten_keys()
            assert isinstance(flat.get("n.u"), UnbatchedTensor)
            assert set(flat.keys()) == {"a", "n.b", "n.u", "u", "v", "m.u"}
            out = flat.unflatten_keys()
            assert isinstance(out.get(("n", "u")), UnbatchedTensor)
            assert (out == td).all()

        check_flatten(lazy)
        check_flatten(lazy_stack([lazy, lazy.copy()], 0))
        nested = TensorDict(s=lazy, batch_size=lazy.batch_size).flatten_keys()
        assert isinstance(nested.get("s.n.u"), UnbatchedTensor)
        assert (nested.unflatten_keys()["s"] == lazy).all()

    @pytest.mark.parametrize("index", [0, (0,), (0, Ellipsis), slice(0, 1)])
    def test_lazy_setitem_new_key_is_exclusive(self, index):
        # a new key written at an index goes only into the members that the
        # index touches; the members keep their storage
        tds = [TensorDict(a=torch.zeros(3), batch_size=[3]) for _ in range(2)]
        a_ptrs = [td["a"].data_ptr() for td in tds]
        lazy = lazy_stack(tds)
        value = TensorDict(a=torch.ones(3), zz=torch.ones(3), batch_size=[3])
        if isinstance(index, slice):
            value = value.unsqueeze(0)
        lazy[index] = value
        assert [list(td.keys()) for td in lazy.tensordicts] == [["a", "zz"], ["a"]]
        assert [td["a"].data_ptr() for td in tds] == a_ptrs
        assert (tds[0]["a"] == 1).all() and (tds[1]["a"] == 0).all()
        assert (tds[0]["zz"] == 1).all()

    def test_lazy_mask_indexing_single(self):
        td = LazyStackedTensorDict(
            TensorDict({"a": torch.ones(())}),
            TensorDict({"a": torch.zeros(())}),
        )
        tdi = td[torch.tensor([True, False])]
        assert tdi.shape == (1,)

        td[torch.tensor([True, False])] = TensorDict({"a": 0.0})
        assert (td == 0).all()
        td[torch.tensor([True, False])] = TensorDict({"b": 0.0})
        td[torch.tensor([False, True])] = TensorDict({"b": 0.0})
        assert (td["b"] == 0).all()
        assert (td == 0).all()
        td[torch.tensor([True, False])] = TensorDict({("c", "d"): 0.0})
        td[torch.tensor([False, True])] = TensorDict({("c", "d"): 0.0})
        assert (td["c", "d"] == 0).all()
        assert (td == 0).all()

    @pytest.mark.parametrize("stack_dim", [0, 1, 2])
    @pytest.mark.parametrize("mask_dim", [0, 1, 2])
    @pytest.mark.parametrize("single_mask_dim", [True, False])
    @pytest.mark.parametrize("device", get_available_devices())
    def test_lazy_mask_setitem(self, stack_dim, mask_dim, single_mask_dim, device):
        torch.manual_seed(0)
        td = TensorDict({"a": torch.zeros(9, 10, 11)}, [9, 10, 11], device=device)
        td = LazyStackedTensorDict.lazy_stack(
            [
                td,
                td.apply(lambda x: x + 1),
                td.apply(lambda x: x + 2),
                td.apply(lambda x: x + 3),
            ],
            stack_dim,
        )
        mask = torch.zeros(())
        while not mask.any():
            if single_mask_dim:
                mask = torch.zeros(td.shape[mask_dim], dtype=torch.bool).bernoulli_()
            else:
                mask = torch.zeros(
                    td.shape[mask_dim : mask_dim + 2], dtype=torch.bool
                ).bernoulli_()
        index = (slice(None),) * mask_dim + (mask,)
        tdset = TensorDict({"a": td["a"][index] * 0 - 1}, [])
        # we know that the batch size is accurate from test_lazy_mask_indexing
        tdset.batch_size = td[index].batch_size
        td[index] = tdset
        assert (td["a"][index] == tdset["a"]).all()
        assert (td["a"][index] == tdset["a"]).all()
        index = (slice(1),) * mask_dim + (mask,)
        tdset = TensorDict({"a": td["a"][index] * 0 - 1}, [])
        tdset.batch_size = td[index].batch_size
        td[index] = tdset
        assert (td["a"][index] == tdset["a"]).all()
        assert (td["a"][index] == tdset["a"]).all()

    @pytest.mark.parametrize(
        "batch_size,index",
        [
            # the examples of issue #1834
            ((3, 4), (torch.tensor([True, False, True]), torch.tensor([0, 3]))),
            ((3, 4), (torch.tensor([0, 2]), torch.tensor([True, False, True, False]))),
            ((2, 2), (torch.tensor([True, True]), torch.tensor([1, 0]))),
            # int list and second mask as the other advanced index
            ((3, 4, 2), (torch.tensor([True, False, True]), [3, 1])),
            (
                (3, 4, 2),
                (
                    torch.tensor([True, False, True]),
                    torch.tensor([False, True, False, True]),
                ),
            ),
            # mask on a middle dim, after a slice, an int or an ellipsis
            (
                (3, 4, 2),
                (
                    slice(None),
                    torch.tensor([True, False, True, True]),
                    torch.tensor([1, 0, 1]),
                ),
            ),
            (
                (3, 4, 2),
                (0, torch.tensor([True, False, True, True]), torch.tensor([1, 0, 1])),
            ),
            (
                (3, 4, 2),
                (
                    Ellipsis,
                    torch.tensor([True, False, True, True]),
                    torch.tensor([1, 0, 1]),
                ),
            ),
            # an int between the mask and the other advanced index
            ((3, 4, 2), (torch.tensor([True, False, True]), 0, torch.tensor([1, 0]))),
            # three advanced indices, two of them masks
            (
                (3, 4, 2),
                (
                    torch.tensor([True, False, True]),
                    torch.tensor([1]),
                    torch.tensor([False, True]),
                ),
            ),
            # 2-dim masks before and after the other advanced index
            (
                (3, 4, 2),
                (
                    torch.tensor(
                        [
                            [True, False, False, True],
                            [False, False, False, False],
                            [False, True, False, False],
                        ]
                    ),
                    torch.tensor([0, 1, 1]),
                ),
            ),
            (
                (3, 4, 2),
                (
                    torch.tensor([2, 0]),
                    torch.tensor(
                        [[False, True], [False, False], [True, False], [False, False]]
                    ),
                ),
            ),
        ],
    )
    @pytest.mark.parametrize("stack_dim", [0, 1, -1])
    @pytest.mark.parametrize("op", ["getitem", "setitem", "set_at_"])
    def test_lazy_mask_with_advanced_index(self, batch_size, index, stack_dim, op):
        # a mask combined with other advanced indices must behave like its
        # nonzero() indices, as in torch and in the dense TensorDict
        numel = torch.Size(batch_size).numel()
        dense = TensorDict(
            {
                "a": torch.arange(numel).view(batch_size),
                "b": torch.arange(numel * 2).view(*batch_size, 2),
            },
            batch_size,
        )
        lazy = LazyStackedTensorDict.lazy_stack(
            dense.clone().unbind(stack_dim), stack_dim
        )
        if op == "getitem":
            result = lazy[index]
            expected = dense[index]
            assert result.batch_size == expected.batch_size
            assert (result == expected).all()
            return
        value = dense[index].apply(lambda x: -x - 1)
        if op == "setitem":
            lazy[index] = value
            dense[index] = value
        else:
            lazy.set_at_("a", value["a"], index)
            dense.set_at_("a", value["a"], index)
        assert (lazy.to_tensordict() == dense).all()

    @staticmethod
    def _lazy_mask_op(td, index, op):
        value = TensorDict(a=-1.0, nested=TensorDict(b=-1.0)).expand(
            _getitem_batch_size(td.batch_size, index)
        )
        if op == "getitem":
            return td[index]
        if op == "get_at":
            return td.get_at("nested", index)
        if op == "setitem":
            td[index] = -1.0
        elif op == "setitem_td":
            td[index] = value
        elif op == "set_at_":
            td.set_at_("a", value["a"], index)
        else:
            td.update_at_(value, index)

    @staticmethod
    def _lazy_mask_tds(stack_dim):
        batch_size = (4, 3)
        dense = TensorDict(
            a=torch.arange(12.0).view(batch_size),
            nested=TensorDict(
                b=torch.arange(12.0).view(batch_size), batch_size=batch_size
            ),
            batch_size=batch_size,
        )
        lazy = LazyStackedTensorDict.lazy_stack(
            dense.clone().unbind(stack_dim), stack_dim
        )
        return dense, lazy

    _LAZY_MASK_OPS = [
        "getitem",
        "get_at",
        "setitem",
        "setitem_td",
        "set_at_",
        "update_at_",
    ]

    @pytest.mark.parametrize(
        "index",
        [
            torch.tensor([True, False, True]),
            torch.tensor([True, False, True, False, True]),
            (slice(None), torch.tensor([True, False])),
            (slice(None), torch.tensor([True, False, True, True])),
            torch.ones(4, 2, dtype=torch.bool),
            torch.ones(3, 3, dtype=torch.bool),
            (torch.tensor([0, 2]), torch.tensor([True, False])),
            (torch.tensor([True, False, True]), torch.tensor([0, 2])),
            (Ellipsis, torch.tensor([True, True])),
        ],
        ids=[
            "dim0-short",
            "dim0-long",
            "dim1-short",
            "dim1-long",
            "2d-dim1-short",
            "2d-dim0-short",
            "index-and-dim1-short",
            "dim0-short-and-index",
            "ellipsis-dim1-short",
        ],
    )
    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize("op", _LAZY_MASK_OPS)
    def test_lazy_mask_wrong_shape(self, index, stack_dim, op):
        # a mask that does not have the shape of the dims it indexes raises as
        # in torch, along the stack dim and along the dims of the members
        dense, lazy = self._lazy_mask_tds(stack_dim)
        with pytest.raises(IndexError) as torch_error:
            torch.zeros(dense.batch_size)[index]
        with pytest.raises(IndexError) as error:
            self._lazy_mask_op(lazy, index, op)
        assert str(error.value) == str(torch_error.value)
        # nothing was written
        assert (lazy.to_tensordict() == dense).all()

    @pytest.mark.parametrize(
        "index",
        [
            torch.tensor([True, False, True, False]),
            (slice(None), torch.tensor([True, False, True])),
            torch.tensor([[True, False, True]] * 2 + [[False, True, False]] * 2),
            (torch.tensor([0, 2]), torch.tensor([True, False, True])),
            (torch.tensor([True, False, True, False]), torch.tensor([0, 2])),
            (Ellipsis, torch.tensor([True, True, False])),
        ],
        ids=["dim0", "dim1", "2d", "index-and-dim1", "dim0-and-index", "ellipsis-dim1"],
    )
    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize("op", _LAZY_MASK_OPS)
    def test_lazy_mask_right_shape(self, index, stack_dim, op):
        # a mask that has the shape of the dims it indexes behaves as in the
        # dense TensorDict
        dense, lazy = self._lazy_mask_tds(stack_dim)
        result = self._lazy_mask_op(lazy, index, op)
        expected = self._lazy_mask_op(dense, index, op)
        if result is not None:
            assert result.batch_size == expected.batch_size
            assert (result == expected).all()
        assert (lazy.to_tensordict() == dense).all()

    @pytest.mark.parametrize("batch_size", [(), (32,), (32, 4)])
    def test_lazy_stack_stack(self, batch_size):
        obs = self.nested_lazy_het_td(batch_size)

        assert isinstance(obs, TensorDict)
        assert isinstance(obs["lazy"], LazyStackedTensorDict)
        assert obs["lazy"].stack_dim == len(obs["lazy"].shape) - 1  # succeeds
        assert obs["lazy"].shape == (*batch_size, 3)
        assert isinstance(obs["lazy"][..., 0], TensorDict)  # succeeds

        obs_stack = LazyStackedTensorDict.lazy_stack([obs])

        assert (
            isinstance(obs_stack, LazyStackedTensorDict) and obs_stack.stack_dim == 0
        )  # succeeds
        assert obs_stack.batch_size == (1, *batch_size)  # succeeds
        assert obs_stack[0] is obs  # succeeds
        assert isinstance(obs_stack["lazy"], LazyStackedTensorDict)
        assert obs_stack["lazy"].shape == (1, *batch_size, 3)
        assert obs_stack["lazy"].stack_dim == 0  # succeeds
        assert obs_stack["lazy"][0] is obs["lazy"]

        obs2 = obs.clone()
        obs_stack = LazyStackedTensorDict.lazy_stack([obs, obs2])

        assert (
            isinstance(obs_stack, LazyStackedTensorDict) and obs_stack.stack_dim == 0
        )  # succeeds
        assert obs_stack.batch_size == (2, *batch_size)  # succeeds
        assert obs_stack[0] is obs  # succeeds
        assert isinstance(obs_stack["lazy"], LazyStackedTensorDict)
        assert obs_stack["lazy"].shape == (2, *batch_size, 3)
        assert obs_stack["lazy"].stack_dim == 0  # succeeds
        assert obs_stack["lazy"][0] is obs["lazy"]

    @staticmethod
    def _stack_calls():
        return (
            torch.stack,
            TensorDict.stack,
            LazyStackedTensorDict.maybe_dense_stack,
        )

    @pytest.mark.parametrize(
        "shape,stack_dims",
        [((2, 2), (0, 1)), ((2, 2), (1, 0)), ((2, 3, 2), (0, 2)), ((2, 3, 2), (2, 0))],
    )
    def test_stack_lazy_stacks_other_stack_dims(self, shape, stack_dims):
        # #3587: lazy stacks with the same number of members that are stacked
        # along different dims were stacked member by member, which gave one
        # of them transposed, or a batch-size error for equal batch sizes
        td = TensorDict(
            x=torch.arange(math.prod(shape)).reshape(shape),
            sub=TensorDict(
                y=torch.arange(3.0 * math.prod(shape)).reshape(*shape, 3),
                batch_size=shape,
            ),
            batch_size=shape,
        )
        tds = [lazy_stack(list(td.unbind(d)), d) for d in stack_dims]
        for dim in range(-len(shape) - 1, len(shape) + 1):
            expected = torch.stack([td, td], dim)
            for stack in self._stack_calls():
                result = stack(tds, dim)
                assert isinstance(result, LazyStackedTensorDict)
                assert result.batch_size == expected.batch_size
                assert (result.to_tensordict() == expected).all()
                assert (result["x"] == expected["x"]).all()
                # the result holds copies, as any dense stack does
                result.fill_("x", -1)
                assert all((lazy_td["x"] == td["x"]).all() for lazy_td in tds)

    @pytest.mark.parametrize("lock", [False, True])
    @pytest.mark.parametrize("fill", ["zeros", "arange"])
    def test_stack_lazy_stacks_other_stack_dims_copies(self, fill, lock):
        # #3587: the stack of lazy stacks with different stack dims copies
        # its inputs and is not locked, as before, also where the result had
        # the right values before (zeros)
        x = torch.zeros(2, 2) if fill == "zeros" else torch.arange(4.0).reshape(2, 2)
        td = TensorDict(x=x, batch_size=[2, 2])
        tds = [lazy_stack(list(td.unbind(d)), d) for d in (0, 1)]
        if lock:
            tds = [lazy_td.lock_() for lazy_td in tds]
        expected = torch.stack([td, td], 0)
        for stack in self._stack_calls():
            result = stack(tds, 0)
            assert type(result) is LazyStackedTensorDict
            assert not result.is_locked
            assert (result.to_tensordict() == expected).all()
            result.set("new", torch.ones(2, 2, 2))
            result.fill_("x", -1)
            for lazy_td in tds:
                assert "new" not in lazy_td.keys()
                assert (lazy_td["x"] == x).all()

    @pytest.mark.parametrize("stack_dims", [(0, 0), (0, 1)])
    def test_stack_lazy_stacks_two_tensorclasses(self, stack_dims):
        # #3587: lazy stacks in two tensorclass types give the first type,
        # whatever their stack dims are
        class A(TensorClass):
            x: torch.Tensor

        class B(TensorClass):
            x: torch.Tensor

        tds = [
            lazy_stack(list(cls(x=torch.zeros(2, 2), batch_size=[2, 2]).unbind(d)), d)
            for cls, d in zip((A, B), stack_dims)
        ]
        result = LazyStackedTensorDict.maybe_dense_stack(tds, 0)
        assert type(result) is A
        assert result.batch_size == (2, 2, 2)
        assert (result.x == 0).all()

    @pytest.mark.parametrize("fill", ["zeros", "arange"])
    @pytest.mark.parametrize("kind", ["plain", "names", "stack_dim_name", "device"])
    def test_stack_lazy_stacks_other_stack_dims_layout(self, kind, fill):
        # #3587: the stack of lazy stacks with different stack dims is a lazy
        # stack of dense tensordicts along the first input's stack dim, without
        # dim names, as before, also for inputs with dim names or with
        # different devices; its values are now right (arange)
        x = torch.zeros(2, 2) if fill == "zeros" else torch.arange(4.0).reshape(2, 2)
        td = TensorDict(
            x=x, batch_size=[2, 2], names=["t", "e"] if kind == "names" else None
        )
        tds = [
            lazy_stack(
                list(td.unbind(d)),
                d,
                stack_dim_name="s" if kind == "stack_dim_name" and d else None,
            )
            for d in (0, 1)
        ]
        if kind == "device":
            tds[1] = tds[1].to("cpu")
        for stack in self._stack_calls():
            result = stack(tds, 0)
            assert type(result) is LazyStackedTensorDict
            assert result.stack_dim == 1
            assert all(type(m) is TensorDict for m in result.tensordicts)
            assert result.batch_size == (2, 2, 2)
            assert result.names == [None, None, None]
            assert result.to_tensordict().names == [None, None, None]
            assert (result["x"] == torch.stack([x, x])).all()

    @pytest.mark.parametrize(
        "kind", ["ragged_lazy_entry", "ragged_lazy_member", "non_tensor_entry"]
    )
    def test_stack_lazy_stacks_other_stack_dims_lazy_members(self, kind):
        # #3587: members that are lazy stacks, or that hold a lazy stack or
        # non-tensor data, are stacked member by member as before, whatever
        # the stack dims are. The entries of a ragged lazy stack cannot be
        # read, and the call must not try to.
        def member():
            if kind == "ragged_lazy_member":
                return lazy_stack(
                    [
                        TensorDict(x=torch.zeros(()), r=torch.zeros(i + 1))
                        for i in range(2)
                    ]
                )
            td = TensorDict(x=torch.zeros(2), batch_size=[2])
            if kind == "ragged_lazy_entry":
                td["agents"] = lazy_stack(
                    [
                        TensorDict(obs=torch.zeros(2, i + 1), batch_size=[2])
                        for i in range(3)
                    ],
                    1,
                )
            else:
                td["s"] = NonTensorData("a")
            return td

        tds = [lazy_stack([member(), member()], d) for d in (0, 1)]
        for stack in self._stack_calls():
            result = stack(tds, 0)
            assert type(result) is LazyStackedTensorDict
            assert result.stack_dim == 1
            assert result.batch_size == (2, 2, 2)
            assert (result["x"] == 0).all()
            for stacked in result.tensordicts:
                assert stacked.batch_size == (2, 2)
                if kind == "ragged_lazy_member":
                    assert type(stacked) is LazyStackedTensorDict
                    assert stacked.stack_dim == 1
                    continue
                assert type(stacked) is TensorDict
                if kind == "ragged_lazy_entry":
                    agents = stacked.get("agents")
                    assert type(agents) is LazyStackedTensorDict
                    assert agents.stack_dim == 2
                    assert agents.batch_size == (2, 2, 3)
                else:
                    assert isinstance(stacked.get("s"), NonTensorStack)

    @pytest.mark.parametrize("kind", ["dtypes", "member_names"])
    def test_stack_lazy_stacks_other_stack_dims_member_metadata(self, kind):
        # #3587: where the members of a lazy stack differ in dtype, or carry
        # dim names of their own, the slice of the other input that a member
        # is stacked with merges several of its members: the result's members
        # take the promoted dtype and no dim names, and the values are right
        td = TensorDict(x=torch.arange(4.0).reshape(2, 2), batch_size=[2, 2])

        def member(i, m):
            m = m.clone()
            if kind == "dtypes":
                return m.set("x", m["x"].to(torch.int64 if i == 0 else torch.float32))
            return m.refine_names("q")

        tds = [
            lazy_stack([member(i, m) for i, m in enumerate(td.unbind(d))], d)
            for d in (0, 1)
        ]
        for dim in range(-3, 3):
            expected = torch.stack([td, td], dim)
            for stack in self._stack_calls():
                result = stack(tds, dim)
                assert type(result) is LazyStackedTensorDict
                assert all(type(m) is TensorDict for m in result.tensordicts)
                assert result.batch_size == expected.batch_size
                assert (result["x"] == expected["x"]).all()
                assert result.names == [None, None, None]
                assert all(m["x"].dtype is torch.float32 for m in result.tensordicts)
                if kind == "dtypes" and dim == 0:
                    # int64 before, as in tds[0][0]
                    assert result[0, 0]["x"].dtype is torch.float32

    def test_stack_lazy_stacks_other_stack_dims_grad(self):
        # #3587: the stack of lazy stacks with different stack dims keeps the
        # autograd link to the leaves of its inputs
        params = [torch.nn.Parameter(torch.zeros(2)) for _ in range(4)]
        tds = [
            lazy_stack([TensorDict(x=p, batch_size=[2]) for p in params[:2]], 0),
            lazy_stack([TensorDict(x=p, batch_size=[2]) for p in params[2:]], 1),
        ]
        torch.stack(tds, 0)["x"].sum().backward()
        assert all((p.grad == 1).all() for p in params)

    @pytest.mark.parametrize("shape", [(2, 2), (2, 3, 2)])
    def test_stack_lazy_stacks_same_stack_dim(self, shape):
        # #3587: lazy stacks that share a stack dim are stacked member by
        # member, into a lazy stack of dense tensordicts along that dim
        td = TensorDict(
            x=torch.arange(math.prod(shape)).reshape(shape), batch_size=shape
        )
        for stack_dim in range(len(shape)):
            tds = [lazy_stack(list(td.unbind(stack_dim)), stack_dim) for _ in range(2)]
            for dim in range(-len(shape) - 1, len(shape) + 1):
                expected = torch.stack([td, td], dim)
                pos_dim = dim % (len(shape) + 1)
                for stack in self._stack_calls():
                    result = stack(tds, dim)
                    assert type(result) is LazyStackedTensorDict
                    assert result.stack_dim == stack_dim + (pos_dim <= stack_dim)
                    assert all(type(m) is TensorDict for m in result.tensordicts)
                    assert result.batch_size == expected.batch_size
                    assert (result.to_tensordict() == expected).all()

    @pytest.mark.parametrize("lock", [False, True])
    @pytest.mark.parametrize(
        "shape,stack_dims", [((1, 1), (0, 1)), ((1, 1, 3), (0, 1)), ((1, 1, 1), (0, 2))]
    )
    def test_stack_lazy_stacks_one_member(self, shape, stack_dims, lock):
        # #3587: stacks of one member along dims of size 1 have nothing to
        # transpose, and keep their result: dense members, never locked
        td = TensorDict(
            x=torch.arange(math.prod(shape)).reshape(shape), batch_size=shape
        )
        tds = [lazy_stack(list(td.unbind(d)), d) for d in stack_dims]
        if lock:
            tds = [lazy_td.lock_() for lazy_td in tds]
        expected = torch.stack([td, td], 0)
        for stack in self._stack_calls():
            result = stack(tds, 0)
            assert type(result) is LazyStackedTensorDict
            assert result.stack_dim == stack_dims[0] + 1
            assert all(type(m) is TensorDict for m in result.tensordicts)
            assert not result.is_locked
            assert result.batch_size == expected.batch_size
            assert (result.to_tensordict() == expected).all()

    @pytest.mark.parametrize(
        "stack_dims,stack_dim,batch_size",
        [((0, -3), 1, (2, 2, 3)), ((-3, -4), 0, (2, 3, 2)), ((1, 2), 2, (2, 3, 2))],
    )
    def test_stack_lazy_stacks_stack_dim_past_batch_dims(
        self, stack_dims, stack_dim, batch_size
    ):
        # #3587: from_dict keeps a stack dim outside the batch dims as it is
        # (#3509), so two stacks can name one dim differently; they are
        # stacked member by member, as before
        tds = [
            LazyStackedTensorDict.from_dict(
                [{"x": torch.full((3,), i + 10.0 * j)} for i in range(2)],
                batch_size=[3],
                stack_dim=d,
            )
            for j, d in enumerate(stack_dims)
        ]
        assert tuple(lazy_td.stack_dim for lazy_td in tds) == stack_dims
        for stack in self._stack_calls():
            result = stack(tds, 0)
            assert type(result) is LazyStackedTensorDict
            assert result.stack_dim == stack_dim
            assert all(type(m) is TensorDict for m in result.tensordicts)
            assert result.batch_size == batch_size
            x = result["x"]
            assert x.shape == (*batch_size,)
            assert sorted(x.unique().tolist()) == [0.0, 1.0, 10.0, 11.0]
        if stack_dims == (0, -3):
            # member i of input j
            assert (result["x"][1, 0] == 10).all()
            assert (result["x"][0, 1] == 1).all()

    @pytest.mark.parametrize("dim", range(2))
    @pytest.mark.parametrize("device", get_available_devices())
    def test_lazy_stacked_append(self, dim, device):
        td = TensorDict({"a": torch.zeros(4)}, [4], device=device)
        lstd = LazyStackedTensorDict.lazy_stack([td] * 2, dim=dim)

        lstd.append(
            TensorDict(
                {"a": torch.ones(4), "invalid": torch.rand(4)}, [4], device=device
            )
        )

        bs = [4]
        bs.insert(dim, 3)

        assert lstd.batch_size == torch.Size(bs)
        assert set(lstd.keys()) == {"a"}

        t = torch.zeros(*bs, device=device)

        if dim == 0:
            t[-1] = 1
        else:
            t[:, -1] = 1

        torch.testing.assert_close(lstd["a"], t)

        with pytest.raises(
            TypeError, match="Expected new value to be TensorDictBase instance"
        ):
            lstd.append(torch.rand(10))

        if device != torch.device("cpu"):
            with pytest.raises(ValueError, match="Devices differ"):
                lstd.append(TensorDict({"a": torch.ones(4)}, [4], device="cpu"))

        with pytest.raises(ValueError, match="Batch sizes in tensordicts differs"):
            lstd.append(TensorDict({"a": torch.ones(17)}, [17], device=device))

    def test_lazy_stacked_contains(self):
        td = TensorDict(
            {"a": TensorDict({"b": torch.rand(1, 2)}, [1, 2]), "c": torch.rand(1)}, [1]
        )
        lstd = LazyStackedTensorDict.lazy_stack([td, td, td])

        assert td in lstd
        assert td.clone() not in lstd

        assert "random_string" not in lstd
        assert "a" in lstd

    @pytest.mark.parametrize("include_nested", [False, True])
    @pytest.mark.parametrize(
        "is_leaf", [None, lambda cls: True], ids=["default", "all_leaves"]
    )
    def test_lazy_stacked_contains_leaves_only(self, include_nested, is_leaf):
        class MC(TensorClass):
            x: torch.Tensor

        td = TensorDict(
            a=torch.zeros(3),
            nested=TensorDict(
                b=torch.zeros(3),
                sub=TensorDict(c=torch.zeros(3), batch_size=[3]),
                s="a string",
                batch_size=[3],
            ),
            tc=MC(x=torch.zeros(3), batch_size=[3]),
            batch_size=[3],
        )
        lstd = lazy_stack([td, td.clone()])
        keys = lstd.keys(include_nested, leaves_only=True, is_leaf=is_leaf)
        listed = list(keys)
        for key in [
            *lstd.keys(include_nested=True),
            ("a", "x"),
            ("nested", "x"),
            ("nested", "s", "data"),
        ]:
            assert (key in keys) == (key in listed), key
        if include_nested and is_leaf is None:
            assert ("nested", "b") in keys
            assert ("nested", "sub", "c") in keys
            assert ("nested", "sub") not in keys

    @pytest.mark.parametrize(
        "is_leaf", [None, is_leaf_nontensor], ids=["default", "nontensor"]
    )
    def test_lazy_stacked_contains_nested(self, is_leaf):
        # A nested key that goes through a tensor is absent, as in TensorDict
        td = TensorDict(
            a=torch.zeros(3),
            nested=TensorDict(b=torch.zeros(3), s="a string", batch_size=[3]),
            batch_size=[3],
        )
        lstd = lazy_stack([td, td.clone()])
        keys = lstd.keys(include_nested=True, is_leaf=is_leaf)
        listed = list(keys)
        for key in [
            *listed,
            ("a", "x"),
            ("a", "x", "y"),
            ("nested", "x"),
            ("nested", "b", "x"),
            ("nested", "s", "data"),
        ]:
            assert (key in keys) == (key in listed), key
            assert (key in keys) == (key in td.keys(True, is_leaf=is_leaf)), key

    @pytest.mark.parametrize("layout", ["lazy_of_lazy", "lazy_in_td", "lazy_in_tc"])
    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize("ragged", [True, False])
    def test_lazy_stacked_keys_ragged_nested(self, layout, stack_dim, ragged):
        # #3580: the keys view reads the class of an entry by stacking it,
        # which raised for a ragged entry of a lazy stack inside a lazy stack,
        # in a membership test and when keys(leaves_only=True) is listed.
        # ragged=False pins the answers of the same stacks with entries of one
        # shape.
        class MC(TensorClass):
            obs: torch.Tensor
            nest: TensorDict

        def inner():
            cls = MC if layout == "lazy_in_tc" else TensorDict
            return lazy_stack(
                [
                    cls(
                        obs=torch.zeros(2, n),
                        nest=TensorDict(x=torch.zeros(2, n), batch_size=[2]),
                        batch_size=[2],
                    )
                    for n in ((3, 5) if ragged else (3, 3))
                ],
                stack_dim,
            )

        if layout == "lazy_of_lazy":
            td = lazy_stack([inner(), inner()], stack_dim)
            prefix = ()
            top_leaves = ["obs"]
        else:
            td = lazy_stack(
                [
                    TensorDict(agents=inner(), done=torch.zeros(2, 1), batch_size=[2])
                    for _ in range(2)
                ],
                stack_dim,
            )
            prefix = ("agents",)
            top_leaves = ["done"]
        obs = "obs" if not prefix else (*prefix, "obs")
        x = (*prefix, "nest", "x")
        keys = td.keys(True, True)
        assert set(keys) == {obs, x, *(["done"] if prefix else [])}
        assert obs in keys
        assert x in keys
        leaves = td.keys(leaves_only=True)
        assert list(leaves) == top_leaves
        assert len(leaves) == 1
        assert list(td.keys(leaves_only=True, sort=True)) == top_leaves
        assert repr(top_leaves[0]) in repr(leaves)
        assert ("obs" in leaves) == (not prefix)
        # keys that are absent, and the keys of the nested tensordicts
        for key in ["absent", (*prefix, "absent"), (*prefix, "nest"), *prefix]:
            assert key not in keys, key
            assert key not in leaves, key
        if ragged:
            # get() still cannot stack the entry
            with pytest.raises(RuntimeError, match="Failed to stack tensors"):
                td.get(obs)
        else:
            assert td.get(obs).shape == (2, 2, 2, 3)

    @pytest.mark.parametrize("leaf", ["tensor", "parameter", "memmap"])
    def test_lazy_stacked_keys_ragged_nested_is_leaf(self, leaf):
        # #3580: for a ragged entry of a lazy stack inside a lazy stack, the
        # keys view tests is_leaf on the class of the first leaf, as it does
        # when the nested keys are listed and in a one-level lazy stack, so
        # membership agrees with the listed keys for every is_leaf
        make, leaf_class = {
            "tensor": (torch.zeros, torch.Tensor),
            "parameter": (
                lambda n: torch.nn.Parameter(torch.zeros(n)),
                torch.nn.Parameter,
            ),
            "memmap": (
                lambda n: MemoryMappedTensor.from_tensor(torch.zeros(n)),
                MemoryMappedTensor,
            ),
        }[leaf]
        one_level = lazy_stack([TensorDict(a=make(n)) for n in (3, 2)])
        td = lazy_stack(
            [
                lazy_stack([TensorDict(a=make(n)) for n in (3, 2)]),
                lazy_stack([TensorDict(a=make(n)) for n in (4, 4)]),
            ]
        )
        for is_leaf in (
            None,
            is_leaf_nontensor,
            lambda cls: cls is torch.nn.Parameter,
            lambda cls: cls is torch.Tensor,
        ):
            expected = ["a"] if is_leaf is None or is_leaf(leaf_class) else []
            for include_nested in (False, True):
                for stack in (one_level, td):
                    keys = stack.keys(include_nested, True, is_leaf=is_leaf)
                    assert list(keys) == expected
                    assert len(keys) == len(expected)
                    assert ("a" in keys) == bool(expected)

    def test_lazy_stack_keys_tc(self):
        class MC(TensorClass):
            a: torch.Tensor

        x = TensorDict(
            b=MC.from_tensordict(
                lazy_stack([TensorDict(a=torch.randn(3)), TensorDict(a=torch.randn(5))])
            )
        )
        assert list(x.keys()) == ["b"]
        assert list(x["b"].keys()) == ["a"]
        assert set(x.keys(include_nested=True)) == {"b", ("b", "a")}
        assert set(x.keys(include_nested=True, leaves_only=True)) == {("b", "a")}

    @pytest.mark.parametrize(
        "entries",
        ["nt", "nt_stack", "nt_td", "tc", "tc_other", "tc_td", "td_tc"],
    )
    @pytest.mark.parametrize("nested", [False, True])
    def test_lazy_stack_entry_class(self, entries, nested):
        # entry_class() gives the class of get(), which keeps non-tensor data
        # and tensorclasses only if every member holds one
        class MC(TensorClass):
            x: torch.Tensor

        class Other(TensorClass):
            x: torch.Tensor

        values = {
            "nt": lambda i: NonTensorData(str(i), batch_size=[3]),
            "nt_stack": lambda i: NonTensorStack(
                *[NonTensorData(str(i)) for _ in range(3)]
            ),
            "td": lambda i: TensorDict(x=torch.zeros(3), batch_size=[3]),
            "tc": lambda i: MC(x=torch.zeros(3), batch_size=[3]),
            "other": lambda i: Other(x=torch.zeros(3), batch_size=[3]),
        }
        first, second = {
            "nt": ("nt", "nt"),
            "nt_stack": ("nt", "nt_stack"),
            "nt_td": ("nt", "td"),
            "tc": ("tc", "tc"),
            "tc_other": ("tc", "other"),
            "tc_td": ("tc", "td"),
            "td_tc": ("td", "tc"),
        }[entries]
        tds = [
            TensorDict(a=torch.zeros(3), v=values[name](i), batch_size=[3])
            for i, name in enumerate((first, second))
        ]
        key = "v"
        if nested:
            tds = [TensorDict(n=td, batch_size=[3]) for td in tds]
            key = ("n", "v")
        lstd = lazy_stack(tds)
        assert lstd.entry_class(key) is type(lstd.get(key))
        for is_leaf in (_default_is_leaf, is_leaf_nontensor, lambda cls: cls is MC):
            keys = lstd.keys(True, True, is_leaf=is_leaf)
            assert (key in keys) == (key in list(keys))
            if not nested:
                # the keys view of leaves tests the class of each entry
                keys = lstd.keys(False, True, is_leaf=is_leaf)
                expected = [k for k in lstd.keys() if is_leaf(type(lstd.get(k)))]
                assert list(keys) == expected
                assert (key in keys) == (key in expected)

    @pytest.mark.parametrize("dim", range(2))
    @pytest.mark.parametrize("index", range(2))
    @pytest.mark.parametrize("device", get_available_devices())
    def test_lazy_stacked_insert(self, dim, index, device):
        td = TensorDict({"a": torch.zeros(4)}, [4], device=device)
        lstd = LazyStackedTensorDict.lazy_stack([td] * 2, dim=dim)

        lstd.insert(
            index,
            TensorDict(
                {"a": torch.ones(4), "invalid": torch.rand(4)}, [4], device=device
            ),
        )

        bs = [4]
        bs.insert(dim, 3)

        assert lstd.batch_size == torch.Size(bs)
        assert set(lstd.keys()) == {"a"}

        t = torch.zeros(*bs, device=device)

        if dim == 0:
            t[index] = 1
        else:
            t[:, index] = 1

        torch.testing.assert_close(lstd["a"], t)

        with pytest.raises(
            TypeError, match="Expected new value to be TensorDictBase instance"
        ):
            lstd.insert(index, torch.rand(10))

        if device != torch.device("cpu"):
            with pytest.raises(ValueError, match="Devices differ"):
                lstd.insert(index, TensorDict({"a": torch.ones(4)}, [4], device="cpu"))

        with pytest.raises(ValueError, match="Batch sizes in tensordicts differs"):
            lstd.insert(index, TensorDict({"a": torch.ones(17)}, [17], device=device))

    @pytest.mark.parametrize("dim", range(2))
    def test_lazy_stacked_extend(self, dim):
        td = TensorDict({"a": torch.zeros(4)}, [4])
        lstd = LazyStackedTensorDict(stack_dim=dim)
        lstd.extend([])
        # an empty stack takes the batch size of the new members, as append does
        lstd.extend([td, td.clone()])
        # a generator is not used up by the type check
        lstd.extend(td.clone() for _ in range(2))
        lstd.extend([])
        lstd.extend(torch.stack([TensorDict({"a": torch.ones(4)}, [4])] * 2, dim))

        bs = [4]
        bs.insert(dim, 6)
        assert lstd.batch_size == torch.Size(bs)
        expected = torch.stack([torch.zeros(4)] * 4 + [torch.ones(4)] * 2, dim)
        torch.testing.assert_close(lstd["a"], expected)

        with pytest.raises(ValueError, match="Batch sizes in tensordicts differs"):
            LazyStackedTensorDict(stack_dim=dim).extend(
                [td, TensorDict({"a": torch.ones(17)}, [17])]
            )

    def test_non_tensor_stack_append_insert_extend(self):
        # a NonTensorStack takes its own member type, NonTensorData
        s = NonTensorStack("a", "b")
        s.append(NonTensorData("c"))
        s.insert(0, s.tensordicts[0])
        s.extend([NonTensorData("d"), MetaData("e")])
        s.extend(NonTensorStack("f", "g"))
        assert s.batch_size == torch.Size([8])
        assert s.tolist() == ["a", "a", "b", "c", "d", "e", "f", "g"]
        with pytest.raises(
            TypeError, match="Expected new value to be TensorDictBase instance"
        ):
            s.append(torch.rand(10))
        # a lazy stack of tensordicts still refuses it
        lstd = lazy_stack([TensorDict(), TensorDict()])
        with pytest.raises(
            TypeError, match="Expected new value to be TensorDictBase instance"
        ):
            lstd.append(NonTensorData("c"))
        with pytest.raises(
            TypeError, match="Expected new value to be TensorDictBase instance"
        ):
            lstd.extend([NonTensorData("c")])

    @pytest.mark.parametrize("dim", range(3))
    @pytest.mark.parametrize("method", ["append", "insert", "extend"])
    def test_lazy_stacked_add_heterogeneous(self, dim, method):
        # the dims where the members differ stay -1, as in lazy_stack
        td0 = TensorDict({"a": torch.zeros(4, 2)}, [4, 2])
        td1 = TensorDict({"a": torch.zeros(4, 3)}, [4, 3])
        lstd = lazy_stack([td0, td1], dim)
        if method == "append":
            lstd.append(td0.clone())
        elif method == "insert":
            lstd.insert(0, td0.clone())
        else:
            lstd.extend([td0.clone(), td0.clone()])

        bs = [4, -1]
        bs.insert(dim, len(lstd.tensordicts))
        assert lstd.batch_size == torch.Size(bs)

        # a member that differs from the first one only in the -1 dim fits,
        # whatever the order of the members
        td5 = TensorDict({"a": torch.ones(4, 5)}, [4, 5])
        if method == "append":
            lstd.append(td5)
            idx = -1
        elif method == "insert":
            lstd.insert(1, td5)
            idx = 1
        else:
            lstd.extend([td5, td5.clone()])
            idx = -2
        bs = [4, -1]
        bs.insert(dim, len(lstd.tensordicts))
        assert lstd.batch_size == torch.Size(bs)
        assert lstd.tensordicts[idx].batch_size == torch.Size([4, 5])
        assert lstd.tensordicts[idx] is td5

        # a member that differs in another dim, or has another number of
        # dims, is still rejected
        for bad in (
            TensorDict({"a": torch.zeros(3, 2)}, [3, 2]),
            TensorDict({"a": torch.zeros(4)}, [4]),
            TensorDict({"a": torch.zeros(4, 2, 1)}, [4, 2, 1]),
        ):
            with pytest.raises(ValueError, match="Batch sizes in tensordicts differs"):
                if method == "append":
                    lstd.append(bad)
                elif method == "insert":
                    lstd.insert(0, bad)
                else:
                    lstd.extend([td0.clone(), bad])
        assert lstd.batch_size == torch.Size(bs)

    def test_lazy_stacked_add_heterogeneous_nested(self):
        # a stack of lazy stacks has -1 in the dim where the inner members
        # differ
        inner = lazy_stack([TensorDict(batch_size=[2]), TensorDict(batch_size=[3])])
        outer = lazy_stack([inner, inner.clone()])
        assert outer.batch_size == torch.Size([2, 2, -1])
        outer.append(TensorDict(batch_size=[2, 5]))
        assert outer.batch_size == torch.Size([3, 2, -1])
        with pytest.raises(ValueError, match="Batch sizes in tensordicts differs"):
            outer.append(TensorDict(batch_size=[3, 5]))
        assert outer.batch_size == torch.Size([3, 2, -1])

    def test_lazy_stack_view_full_size(self):
        tds = LazyStackedTensorDict(*[TensorDict(a=i) for i in range(60)], stack_dim=0)
        tdview = tds.view(3, 4, 5)
        assert isinstance(tdview, LazyStackedTensorDict)
        assert isinstance(tdview[0], LazyStackedTensorDict)
        assert isinstance(tdview[0, 0], LazyStackedTensorDict)
        assert (tdview["a"].view(60) == tds["a"]).all()
        assert (tdview.view(tds.shape) == tds).all()
        assert (tdview == tds.unflatten(0, (3, 4, 5))).all()
        assert (tds == tdview.flatten()).all()

    def test_lazy_stack_view_part_size(self):
        tds = LazyStackedTensorDict(
            *[TensorDict(a=a, batch_size=(2,)) for a in torch.arange(120).chunk(60)],
            stack_dim=1,
        )
        assert tds.shape == (2, 60)
        tdview = tds.view(2, 3, 4, 5)
        assert isinstance(tdview[0], LazyStackedTensorDict)
        assert isinstance(tdview[0, 0], LazyStackedTensorDict)
        assert isinstance(tdview[0, 0, 0], LazyStackedTensorDict)
        assert (tdview["a"].view(120) == tds["a"].view(120)).all()
        assert (tdview.view(tds.shape) == tds).all()
        assert (tdview == tds.unflatten(1, (3, 4, 5))).all()
        assert (tds == tdview.flatten(1, -1)).all()

    @pytest.mark.parametrize(
        "old_shape,new_shape",
        [((2, 1, 3), (2, 3)), ((3, 1, 2), (3, 2)), ((2, 1, 1, 1, 3), (2, 1, 3))],
    )
    @pytest.mark.parametrize("op", ["view", "reshape"])
    def test_lazy_stack_view_drop_size_one_dims(self, old_shape, new_shape, op):
        dense = TensorDict(
            {
                "a": torch.arange(6).view(old_shape),
                "nested": {"b": torch.arange(24.0).view(*old_shape, 4)},
            },
            old_shape,
        )
        expected = dense.reshape(new_shape)
        for stack_dim in range(len(old_shape)):
            tds = lazy_stack(list(dense.unbind(stack_dim)), stack_dim)
            out = getattr(tds, op)(new_shape)
            assert out.batch_size == new_shape
            assert out["nested", "b"].shape == (*new_shape, 4)
            assert (out == expected).all()
        # members that cannot be squeezed, such as sub-tensordicts
        subs = [dense._get_sub_tensordict(k) for k in range(old_shape[0])]
        out = getattr(lazy_stack(subs, 0), op)(new_shape)
        assert out.batch_size == new_shape
        assert (out == expected).all()

    def test_neg_dim_lazystack(self):
        td0 = TensorDict(batch_size=(3, 5))
        td1 = TensorDict(batch_size=(4, 5))
        assert lazy_stack([td0, td1], -1).shape == (-1, 5, 2)
        assert lazy_stack([td0, td1], -2).shape == (-1, 2, 5)
        assert lazy_stack([td0, td1], -3).shape == (2, -1, 5)
        # a dim below the batch dims raises, since TensorDict 0.17 (#2148)
        with pytest.raises(IndexError, match="Dimension out of range"):
            lazy_stack([td0, td1], -4)
        with pytest.raises(RuntimeError):
            assert lazy_stack([td0, td1, TensorDict()])
        with pytest.raises(RuntimeError):
            assert lazy_stack([TensorDict(), td0, td1])

    def test_lazy_stack_stack_dim_too_big(self):
        # The valid stack dims of two tensordicts of batch size [3] are 0 and 1
        tds = [
            TensorDict({"a": torch.zeros(3, 4)}, [3]),
            TensorDict({"a": torch.ones(3, 4)}, [3]),
        ]
        with pytest.raises(RuntimeError, match="too big for batch size"):
            LazyStackedTensorDict(*tds, stack_dim=2)
        with pytest.raises(RuntimeError, match="too big for batch size"):
            lazy_stack(tds, 2)

    def test_lazy_stack_empty_stack_dim(self):
        # An empty stack built without a batch size does not know the batch dims
        # of its members until they are added: it accepts stack dims 0 and 1
        td = TensorDict({"a": torch.zeros(3, 4)}, [3])
        for stack_dim, batch_size in ((0, [2, 3]), (1, [3, 2])):
            lstd = LazyStackedTensorDict(stack_dim=stack_dim)
            lstd.append(td)
            lstd.append(td.clone())
            assert lstd.batch_size == torch.Size(batch_size)
            assert lstd["a"].shape == torch.Size([*batch_size, 4])
        with pytest.raises(RuntimeError, match="too big for batch size"):
            LazyStackedTensorDict(stack_dim=2)
        # append takes the batch size of the new members, even if the empty stack
        # was built with a batch size: with [3], it accepts stack dims 0 to 2
        lstd = LazyStackedTensorDict(stack_dim=1, batch_size=[])
        lstd.append(td)
        assert lstd.batch_size == torch.Size([3, 1])
        assert LazyStackedTensorDict(stack_dim=2, batch_size=[3]).batch_size == (3, 0)
        with pytest.raises(RuntimeError, match="too big for batch size"):
            LazyStackedTensorDict(stack_dim=3, batch_size=[3])

    def test_numel_ragged(self):
        # #3442: numel() of a lazy stack with a ragged batch dim returned 1
        ls = lazy_stack(
            [TensorDict(a=torch.zeros(k), batch_size=[k]) for k in (2, 3, 1)]
        )
        assert ls.batch_size == torch.Size([3, -1])
        assert ls.numel() == 6 == ls.reshape(-1).numel()
        assert lazy_stack([ls, ls]).numel() == 12
        tds = [TensorDict(batch_size=[2]), TensorDict(batch_size=[3])]
        assert lazy_stack(tds, 1).numel() == 5
        assert ls[0:2].numel() == 5
        # a member with an empty batch counts 0 rows
        assert lazy_stack([TensorDict(batch_size=[0]), tds[0]]).numel() == 2
        # with two ragged dims, main returned the product of the batch size, 2
        double = lazy_stack(
            [TensorDict(batch_size=[2, 3]), TensorDict(batch_size=[4, 5])]
        )
        assert double.batch_size == torch.Size([2, -1, -1])
        assert double.numel() == 26
        # vmapped over a dim that is not the stack dim, a slice holds 2 + 3 rows
        numels = []

        def record(td):
            numels.append((td.batch_size, td.numel()))
            return torch.zeros(())

        torch.vmap(record, (0,))(
            lazy_stack(
                [TensorDict(batch_size=[2, 2]), TensorDict(batch_size=[2, 3])], 1
            )
        )
        assert numels == [(torch.Size([2, -1]), 5)]

    def test_numel_homogeneous_unchanged(self):
        # #3442: stacks without a ragged batch dim keep the product of batch_size
        assert lazy_stack([TensorDict(batch_size=[2])] * 3).numel() == 6
        assert lazy_stack([TensorDict(batch_size=[2])] * 3, 1).numel() == 6
        assert lazy_stack([TensorDict(batch_size=[0])] * 2).numel() == 1
        assert lazy_stack([TensorDict(), TensorDict()]).numel() == 2
        assert LazyStackedTensorDict(stack_dim=0).numel() == 1

    def test_numel_ragged_uncounted_unchanged(self):
        # #3442: ragged stacks whose members cannot give the count keep returning 1
        def ragged(ks):
            return lazy_stack([TensorDict(batch_size=[2, k]) for k in ks], 1)

        sub = lazy_stack([TensorDict(batch_size=[k]) for k in (2, 3, 1)])
        sub = sub._get_sub_tensordict(slice(0, 2))
        assert sub.batch_size == torch.Size([2, -1])
        assert lazy_stack([sub, TensorDict(batch_size=[2, 3])]).numel() == 1

        numels = []

        def record(td):
            numels.append((td.batch_size, td.numel()))
            return torch.zeros(())

        # vmapped over the stack dim, the stack still holds every slice's members
        torch.vmap(record, (1,))(ragged([2, 3]))
        assert numels == [(torch.Size([2, -1]), 1)]

    @pytest.mark.parametrize(
        "sizes,stack_dim,shape,expected",
        [
            ([[2], [3], [1]], 0, (-1,), None),
            ([[2, 3], [4, 5]], 0, (-1,), (26,)),
            ([[1, 2], [2, 1]], 0, (-1,), (4,)),
            ([[1, 0], [0, 1]], 0, (-1,), (0,)),
            ([[2, 3], [4, 5]], 0, (-1, 2), None),
            ([[2, 2], [2, 3]], 1, (-1,), None),
            ([[0], [2]], 0, (2, -1), (2, -1)),
        ],
    )
    def test_view_ragged_unchanged(self, sizes, stack_dim, shape, expected):
        # #3442: view() of a ragged stack infers its -1 from the product of the
        # batch size, not from numel(), so its results and errors do not change
        ls = lazy_stack(
            [TensorDict(a=torch.zeros(*s, 1), batch_size=s) for s in sizes], stack_dim
        )
        if expected is None:
            with pytest.raises(
                RuntimeError, match="Cannot call `view` on a lazy stacked"
            ):
                ls.view(*shape)
        else:
            assert ls.view(*shape).batch_size == torch.Size(expected)

    def test_new_methods(self):
        td = TensorDict(
            dense=torch.randn(1, 10),
            sparse=LazyStackedTensorDict(
                *[TensorDict(smth=torch.ones((1,)), batch_size=1) for _ in range(10)],
                stack_dim=1,
            ),
            batch_size=(1, 10),
        )
        assert isinstance(
            td.new_empty((10, 1), empty_lazy=True)["sparse"], LazyStackedTensorDict
        )
        assert isinstance(
            td.new_empty((1, 10, 1), empty_lazy=True)["sparse"], LazyStackedTensorDict
        )
        assert isinstance(
            td.new_empty((1, 100, 1), empty_lazy=True)["sparse"], LazyStackedTensorDict
        )
        assert td.new_empty((1, 100, 1), empty_lazy=True)["sparse"].is_empty()
        assert not isinstance(td.new_empty((10, 1)), LazyStackedTensorDict)

    def test_lazy_swap_stack_dim(self):
        ltd = LazyStackedTensorDict(
            TensorDict(a=torch.randn(3, 4), batch_size=[3, 4]),
            TensorDict(a=torch.randn(3, 4), batch_size=[3, 4]),
            stack_dim=1,
        )
        assert len(ltd.tensordicts) == 2
        ltd2 = ltd.to_lazystack(0)
        assert_allclose_td(ltd2, ltd)
        assert len(ltd2.tensordicts) == 3
        ltd4 = ltd.to_lazystack(-1)
        assert len(ltd4.tensordicts) == 4
        assert_allclose_td(ltd4, ltd)

    def test_popitem(self):
        tds = [
            TensorDict(a=torch.zeros(2), b=TensorDict(c=torch.zeros(1))),
            TensorDict(a=torch.ones(2), b=TensorDict(c=torch.ones(1))),
        ]
        lazy = lazy_stack(tds)
        key, val = lazy.popitem()
        assert key == "b"
        # popitem pops as pop does: a sub-tensordict is a lazy stack
        assert type(val) is LazyStackedTensorDict
        assert (val["c"] == torch.tensor([[0.0], [1.0]])).all()
        key, val = lazy.popitem()
        assert key == "a"
        assert (val == torch.tensor([[0.0, 0.0], [1.0, 1.0]])).all()
        assert all(td.is_empty() for td in tds)

    def test_pop_default_under_tensor(self):
        td = TensorDict(a=torch.zeros(2), n=TensorDict(x=torch.ones(2)))
        lazy = lazy_stack([td.clone(), td.clone()])
        assert lazy.pop(("n", "x", "deeper"), "D") == "D"
        assert lazy.pop(("n", "x", "deeper", "z"), None) is None
        assert lazy.pop(("n", "y"), 0) == 0
        # two parts: the default too, as for three or more (#2678)
        assert lazy.pop(("a", "b"), "D") == "D"
        assert lazy.get(("a", "b"), "D") == "D"
        assert lazy.get(("n", "x", "deeper"), None) is None
        with pytest.raises(ValueError, match="'a' is a Tensor, not a tensordict"):
            lazy.pop(("a", "b"))
        with pytest.raises(ValueError, match="'x' is a Tensor, not a tensordict"):
            lazy.pop(("n", "x", "deeper"))
        assert (lazy.pop(("n", "x"), None) == 1).all()
        assert list(lazy.keys(True)) == ["a", "n"]

    def test_popitem_error_keeps_entries(self):
        # popitem pops the last key of keys(), "a"; the error of the ragged
        # stack must leave every member with the same entries, in the same
        # order.
        tds = [
            TensorDict(b=torch.ones(1), a=torch.zeros(2)),
            TensorDict(a=torch.zeros(2), b=torch.ones(1)),
            TensorDict(b=torch.ones(1), a=torch.zeros(3)),
        ]
        entries = [list(td.items()) for td in tds]
        with pytest.raises(RuntimeError, match="Failed to stack tensors"):
            lazy_stack(tds).popitem()
        for td, td_entries in zip(tds, entries):
            assert list(td.keys()) == [key for key, _ in td_entries]
            assert all(td[key] is value for key, value in td_entries)

    def test_popitem_key_missing_from_a_member(self):
        # popitem pops the last key that every member has
        tds = [
            TensorDict(b=torch.ones(1), a=torch.zeros(2)),
            TensorDict(a=torch.zeros(2), b=torch.ones(1)),
            TensorDict(b=torch.ones(1)),
        ]
        key, val = lazy_stack(tds).popitem()
        assert key == "b"
        assert (val == 1).all()
        assert [list(td.keys()) for td in tds] == [["a"], ["a"], []]

    def test_popitem_repeated_member(self):
        # A member that is stacked twice is popped once
        td0 = TensorDict(b=torch.ones(1), a=torch.zeros(2))
        td1 = TensorDict(b=torch.ones(1), a=torch.ones(2))
        key, val = lazy_stack([td0, td1, td1]).popitem()
        assert key == "a"
        assert val.tolist() == [[0.0, 0.0], [1.0, 1.0], [1.0, 1.0]]
        assert list(td0.keys()) == ["b"]
        assert list(td1.keys()) == ["b"]

    def test_popitem_shared_source(self):
        # Two rows of one tensordict share its entries: deleting "a" from the
        # first row deletes it from the second
        td0 = TensorDict(b=torch.ones(1), a=torch.zeros(2))
        src = TensorDict(b=torch.ones(2, 1), a=torch.ones(2, 2), batch_size=[2])
        lazy = LazyStackedTensorDict(
            td0, src._get_sub_tensordict(0), src._get_sub_tensordict(1)
        )
        key, val = lazy.popitem()
        assert key == "a"
        assert val.tolist() == [[0.0, 0.0], [1.0, 1.0], [1.0, 1.0]]
        assert list(td0.keys()) == ["b"]
        assert list(src.keys()) == ["b"]

    def test_items_values_as_lists_member_prefix(self):
        # with _NESTED_TENSORS_AS_LISTS, items() and values() walk each member
        # (items() prefixes the member index), and keys() lists the keys once
        td = TensorDict(
            a=torch.zeros(2, 3),
            n=TensorDict(x=torch.ones(2, 3), batch_size=[2, 3]),
            batch_size=[2, 3],
        )
        lazy = lazy_stack(list(td.unbind(0)))
        items = list(lazy.items(True, True, is_leaf=_NESTED_TENSORS_AS_LISTS))
        assert [key for key, _ in items] == [
            ("0", "a"),
            ("0", "n", "x"),
            ("1", "a"),
            ("1", "n", "x"),
        ]
        assert all(value is lazy.tensordicts[0]["a"] for _, value in items[:1])
        values = list(lazy.values(True, True, is_leaf=_NESTED_TENSORS_AS_LISTS))
        assert all(v is w for v, (_, w) in zip(values, items, strict=True))
        assert list(lazy.keys(True, True, is_leaf=_NESTED_TENSORS_AS_LISTS)) == [
            "a",
            ("n", "x"),
        ]
        # sort sorts each member, in the order of the members ("10" after "9")
        lazy = lazy_stack([TensorDict(b=1, a=0) for _ in range(11)])
        keys = [
            key
            for key, _ in lazy.items(
                True, True, is_leaf=_NESTED_TENSORS_AS_LISTS, sort=True
            )
        ]
        assert keys[:2] == [("0", "a"), ("0", "b")]
        assert keys[-2:] == [("10", "a"), ("10", "b")]
        values = list(
            lazy.values(True, True, is_leaf=_NESTED_TENSORS_AS_LISTS, sort=True)
        )
        assert [v.item() for v in values[:2]] == [0, 1]

    def test_contains_member_identity(self):
        td = TensorDict(a=torch.zeros(2, 3), batch_size=[2, 3])
        lazy = lazy_stack(list(td.unbind(0)))
        assert lazy.tensordicts[0] in lazy
        assert lazy.tensordicts[0].clone() not in lazy
        assert "a" in lazy
        assert ("a",) in lazy
        with pytest.raises(RuntimeError, match="NestedKey"):
            td in td  # noqa: B015
        with pytest.raises(RuntimeError, match="NestedKey"):
            0 in lazy  # noqa: B015

    def test_get_lazy_kwargs_nested(self):
        lazy = lazy_stack(
            [
                TensorDict(n=TensorDict(x=torch.zeros(2))),
                TensorDict(n=TensorDict(x=torch.ones(3))),
            ]
        )
        as_list = lazy.get(("n", "x"), as_list=True)
        assert [t.tolist() for t in as_list] == [[0.0, 0.0], [1.0, 1.0, 1.0]]
        padded = lazy.get(("n", "x"), as_padded_tensor=True)
        assert padded.tolist() == [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]
        padded = lazy.get(("n", "x"), as_padded_tensor=True, padding_value=-1)
        assert padded.tolist() == [[0.0, 0.0, -1.0], [1.0, 1.0, 1.0]]
        nested = lazy.get(("n", "x"), as_nested_tensor=True)
        assert nested.is_nested
        with pytest.raises(TypeError):
            lazy.get(("n", "x"), not_a_keyword=True)

    def test_get_missing_tensor_default(self):
        td = TensorDict(a=torch.zeros(2, 3), batch_size=[2, 3])
        lazy = lazy_stack(list(td.unbind(0)))
        default = torch.zeros(1)
        assert lazy.get("zz", default) is default
        assert lazy.get(("zz", "y"), default) is default
        assert lazy.get("zz") is None

    @pytest.mark.parametrize("op", ["flatten_keys", "unflatten_keys"])
    @pytest.mark.parametrize("inplace", [False, True])
    def test_flatten_keys_exclusive_keys_keeps_members(self, op, inplace):
        if op == "flatten_keys":
            tds = [
                TensorDict(a=0, n=TensorDict(x=1)),
                TensorDict(a=0, n=TensorDict(x=1, y=2)),
            ]
        else:
            tds = [
                TensorDict({"a": 0, "n.x": 1}),
                TensorDict({"a": 0, "n.x": 1, "n.y": 2}),
            ]
        keys = [list(td.keys(True)) for td in tds]
        with pytest.raises(RuntimeError, match=f"the method {op} cannot complete"):
            getattr(lazy_stack(tds), op)(inplace=inplace)
        assert [list(td.keys(True)) for td in tds] == keys

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_flatten_keys_per_member(self, stack_dim):
        # each member is flattened: it keeps its own values, an UnbatchedTensor
        # included, and the result shares the leaves of the members (#2869)
        tds = [
            TensorDict(
                n=TensorDict(
                    x=torch.full((2,), float(i)),
                    s=NonTensorData(f"s{i}", batch_size=[2]),
                ),
                u=UnbatchedTensor(torch.full((4,), float(i))),
                batch_size=[2],
                names=["b"],
            )
            for i in range(3)
        ]
        lazy = lazy_stack(tds, stack_dim, stack_dim_name="s")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            flat = lazy.flatten_keys()
            out = flat.unflatten_keys()
        assert isinstance(flat, LazyStackedTensorDict)
        assert flat.stack_dim == stack_dim
        assert flat.names == lazy.names
        assert set(flat.keys()) == {"n.x", "n.s", "u"}
        for i, (td, member, back) in enumerate(
            zip(tds, flat.tensordicts, out.tensordicts)
        ):
            assert member.get("n.x") is td.get(("n", "x"))
            assert member.get("u").data_ptr() == td.get("u").data_ptr()
            assert member["n.s"] == f"s{i}"
            assert back.get(("n", "x")) is td.get(("n", "x"))
            assert back.get("u").data_ptr() == td.get("u").data_ptr()
        assert (out == lazy).all()
        # a stack of stacks flattens each inner stack in the same way
        outer = lazy_stack([lazy, lazy_stack([td.clone() for td in tds], stack_dim)])
        flat = outer.flatten_keys()
        assert isinstance(flat.tensordicts[0], LazyStackedTensorDict)
        assert flat.tensordicts[0].tensordicts[2].get("u").data_ptr() == (
            tds[2].get("u").data_ptr()
        )
        assert (flat.unflatten_keys() == outer).all()

    def test_non_tensor_items_ragged_tensors(self):
        lazy = lazy_stack(
            [
                TensorDict(s=NonTensorData("x"), a=torch.zeros(2)),
                TensorDict(s=NonTensorData("y"), a=torch.zeros(3)),
            ]
        )
        ((key, value),) = lazy.non_tensor_items()
        assert key == "s"
        assert value.tolist() == ["x", "y"]
        nested = lazy_stack(
            [
                TensorDict(n=TensorDict(s=NonTensorData("x"))),
                TensorDict(n=TensorDict(s=NonTensorData("y"))),
            ]
        )
        ((key, value),) = nested.non_tensor_items(include_nested=True)
        assert key == ("n", "s")
        assert value.tolist() == ["x", "y"]
        assert nested.non_tensor_items() == ()

    @pytest.mark.parametrize(
        "reduction", ["sum", "nansum", "mean", "nanmean", "std", "var", "prod"]
    )
    def test_reduction_feature_full(self, reduction):
        td = TensorDict.lazy_stack(
            [
                TensorDict.lazy_stack(
                    [
                        TensorDict(
                            a=torch.ones(3, 4),
                            b=torch.zeros(3, 4, 5),
                            batch_size=[3, 4],
                        )
                        for _ in range(2)
                    ],
                    1,
                )
                for _ in range(5)
            ],
            -1,
        )
        assert td.shape == (3, 2, 4, 5)
        tensor = getattr(td, reduction)(dim="feature", reduce=True)
        assert tensor.shape == td.shape

    @staticmethod
    def _reduce_tds(stack_dim):
        dense = TensorDict(
            a=torch.rand(2, 3, 4),
            nested=TensorDict(b=torch.rand(2, 3, 4), batch_size=[2, 3]),
            batch_size=[2, 3],
        )
        return dense, lazy_stack(dense.unbind(stack_dim), stack_dim)

    @pytest.mark.parametrize(
        "kwargs",
        [{}, {"dim": 0}, {"dim": 1}, {"dim": 1, "keepdim": True}, {"dim": "feature"}],
        ids=["no-dim", "dim0", "dim1", "dim1-keepdim", "feature"],
    )
    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize(
        "reduction",
        [
            "sum",
            "nansum",
            "mean",
            "nanmean",
            "prod",
            "std",
            "var",
            "amax",
            "amin",
            "quantile",
        ],
    )
    def test_reduction_reduce_true(self, reduction, stack_dim, kwargs):
        # with reduce=True, a lazy stack gives the tensor of its dense copy
        dense, lazy = self._reduce_tds(stack_dim)
        args = (0.5,) if reduction == "quantile" else ()
        torch.testing.assert_close(
            getattr(lazy, reduction)(*args, reduce=True, **kwargs),
            getattr(dense, reduction)(*args, reduce=True, **kwargs),
        )

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_reduction_reduce_true_max_min(self, stack_dim):
        # max and min without a dim, cummax and cummin along a batch dim
        dense, lazy = self._reduce_tds(stack_dim)
        for reduction in ("max", "min"):
            torch.testing.assert_close(
                getattr(lazy, reduction)(reduce=True),
                getattr(dense, reduction)(reduce=True),
            )
        # the (values, indices) named tuples are compared item by item
        for reduction in ("cummax", "cummin"):
            for dim in (0, 1):
                torch.testing.assert_close(
                    getattr(lazy, reduction)(dim, reduce=True),
                    getattr(dense, reduction)(dim, reduce=True),
                )

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize(
        "reduction",
        ["sum", "nansum", "mean", "nanmean", "std", "var", "amax", "amin", "quantile"],
    )
    def test_reduction_reduce_true_dim_none(self, reduction, stack_dim):
        # dim=None reduces all the dims, as a call without a dim does
        dense, lazy = self._reduce_tds(stack_dim)
        args = (0.5,) if reduction == "quantile" else ()
        expected = getattr(dense, reduction)(*args, reduce=True)
        for kwargs in ({}, {"keepdim": False}):
            torch.testing.assert_close(
                getattr(lazy, reduction)(*args, dim=None, reduce=True, **kwargs),
                expected,
            )

    @pytest.mark.parametrize("heterogeneous", [False, True])
    def test_reduction_reduce_true_dim_none_mixed_ndims(self, heterogeneous):
        # Leaves with different numbers of dims, or members with different
        # shapes: dim=None reduces all the elements
        lazy = lazy_stack(
            [
                TensorDict(
                    a=torch.ones(4, 2 + i * heterogeneous),
                    b=torch.ones(4),
                    n=TensorDict(c=torch.ones(4, 5), batch_size=[4]),
                    batch_size=[4],
                )
                for i in range(3)
            ]
        )
        expected = sum(td.sum(reduce=True) for td in lazy.tensordicts)
        for kwargs in ({}, {"keepdim": False}):
            torch.testing.assert_close(
                lazy.sum(dim=None, reduce=True, **kwargs), expected
            )
        if not heterogeneous:
            torch.testing.assert_close(
                lazy.mean(dim=None, reduce=True),
                lazy.to_tensordict().mean(dim=None, reduce=True),
            )

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_all_any_dim_none_heterogeneous(self, stack_dim):
        # Without a dim, all() and any() combine the members, which need not
        # stack into dense tensors
        lazy = lazy_stack(
            [
                TensorDict(a=torch.ones(4, 2), batch_size=[4]),
                TensorDict(a=torch.ones(4, 3), batch_size=[4]),
            ],
            stack_dim,
        )
        assert lazy.all() is True
        assert lazy.any() is True
        lazy.tensordicts[1]["a"][0, 0] = 0
        assert lazy.all() is False
        assert lazy.any() is True
        lazy.apply_(torch.zeros_like)
        assert lazy.all() is False
        assert lazy.any() is False

    @pytest.mark.parametrize("op,value", [("all", 0), ("any", 1)])
    def test_all_any_dim_none_stops_early(self, op, value):
        # Without a dim, all() stops at the first member that is not all True
        # and any() at the first member that holds a True
        lazy = lazy_stack(
            [TensorDict(a=torch.full((4,), value), batch_size=[4]) for _ in range(3)]
        )
        with mock.patch.object(
            TensorDict, op, autospec=True, side_effect=getattr(TensorDict, op)
        ) as reduce:
            assert getattr(lazy, op)() is bool(value)
        assert reduce.call_count == 1

    @pytest.mark.parametrize("op", ["all", "any"])
    def test_all_any_dim_mismatched_member_names(self, op):
        # The result has no names when the members' names differ, or when the
        # names left are not unique
        lazy = lazy_stack(
            [
                TensorDict(a=torch.ones(3, 4, 2), batch_size=[3, 4], names=["x", "y"]),
                TensorDict(a=torch.ones(3, 4, 2), batch_size=[3, 4], names=["x", "z"]),
            ]
        )
        for dim in (0, 1, 2, -1):
            result = getattr(lazy, op)(dim)
            assert result.names == [None, None]
            assert (result["a"] == getattr(lazy["a"], op)(dim % lazy.ndim)).all()
        member = TensorDict(a=torch.ones(3, 4, 2), batch_size=[3, 4], names=["x", "y"])
        # non-unique names raise (#2690)
        with pytest.raises(ValueError, match="already taken"):
            lazy_stack([member, member.clone()], stack_dim_name="y")

    @pytest.mark.parametrize("op", ["all", "any"])
    def test_all_any_dim_out_of_range(self, op):
        lazy = self._compare_stack(0, False)
        for dim in (2, -3):
            with pytest.raises(RuntimeError, match="dim must be greater than"):
                getattr(lazy, op)(dim)

    @pytest.mark.parametrize("method", ["rename_", "refine_names"])
    def test_rename_locked_names(self, method):
        tds = [TensorDict(a=torch.zeros(3), batch_size=[3]) for _ in range(2)]
        lazy = lazy_stack(tds).lock_()
        assert lazy.names == [None, None]
        getattr(lazy, method)("s", "x")
        assert tds[0].names == ["x"]
        assert lazy.names == ["s", "x"]
        lazy.unlock_()
        assert lazy.names == ["s", "x"]

    @pytest.mark.parametrize("method", ["rename", "rename_"])
    def test_rename_none(self, method):
        tds = [TensorDict(batch_size=[3], names=["x"]) for _ in range(2)]
        lazy = lazy_stack(tds, stack_dim_name="s")
        out = getattr(lazy, method)(None)
        assert out.names == [None, None]
        assert lazy.names == ([None, None] if method == "rename_" else ["s", "x"])
        assert tds[0].names == ([None] if method == "rename_" else ["x"])

    @pytest.mark.parametrize("method", ["rename", "rename_"])
    def test_rename_short_names_raises(self, method):
        # one None left for the members is a list too short, not a clear
        tds = [TensorDict(batch_size=[3, 4], names=["x", "y"]) for _ in range(2)]
        lazy = lazy_stack(tds, stack_dim_name="s")
        with pytest.raises(ValueError, match="the length of the dimension names"):
            getattr(lazy, method)("s", None)
        assert lazy.names == ["s", "x", "y"]

    def test_views_is_shared_mixed_members(self):
        tds = [TensorDict(a=torch.zeros(3), batch_size=[3]) for _ in range(2)]
        tds[0].share_memory_()
        lazy = lazy_stack(tds)
        with pytest.raises(RuntimeError, match="shared status mismatch"):
            lazy.is_shared()
        assert not lazy.is_memmap()
        # a view reads the flags of its source, which hold for every member
        sub = _SubTensorDict(lazy, (slice(0, 1),))
        assert sub.is_shared() is False
        assert sub.is_memmap() is False

    @pytest.mark.parametrize("safe", [False, True])
    @pytest.mark.parametrize(
        "key,new_key",
        [("a", "c"), (("n", "x"), ("n", "y")), ("n", ("n", "m")), ("a", ("a", "b"))],
    )
    def test_rename_key_repeated_member(self, key, new_key, safe):
        # A tensordict that is in the stack more than once is renamed once,
        # also when the old key is still there after the rename.
        def make():
            return TensorDict(
                a=torch.zeros(3),
                n=TensorDict(x=torch.zeros(3), batch_size=[3]),
                batch_size=[3],
            )

        expected = make()
        expected.set(new_key, expected.pop(key))
        keys = set(expected.keys(True, True))
        t, u = make(), make()
        td = lazy_stack([t, t, u])
        assert td.rename_key_(key, new_key, safe=safe) is td
        for member in (td, t, u):
            assert set(member.keys(True, True)) == keys

        # also when a nested lazy stack repeats it, or is repeated
        t = make()
        inner = lazy_stack([t, make()])
        others = [t, make()]
        td = lazy_stack([inner, inner, lazy_stack(others)])
        td.rename_key_(key, new_key, safe=safe)
        for member in (td, inner, *inner.tensordicts, *others):
            assert set(member.keys(True, True)) == keys

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("error", ["safe", "missing", "locked"])
    def test_rename_key_error_leaves_stack_unchanged(self, error, nested):
        # A rename that raises renames the key in no member.
        tds = [TensorDict(a=torch.zeros(3), batch_size=[3]) for _ in range(4)]
        if error == "safe":
            tds[-1]["c"] = torch.ones(3)
            raises = pytest.raises(KeyError, match="key c already present")
        elif error == "missing":
            tds[-1] = TensorDict(b=torch.zeros(3), batch_size=[3])
            raises = pytest.raises(KeyError, match='key "a" not found')
        else:
            tds[-1].lock_()
            raises = pytest.raises(RuntimeError, match="Cannot modify locked")
        if nested:
            td = lazy_stack([lazy_stack(tds[:2]), lazy_stack(tds[2:])])
        else:
            td = lazy_stack(tds)
        assert not td.is_locked
        with raises:
            td.rename_key_("a", "c", safe=error == "safe")
        for member in tds[:-1]:
            assert list(member.keys()) == ["a"]

    @pytest.mark.parametrize("safe", [False, True])
    def test_rename_key_inside_old_key_leaves_stack_unchanged(self, safe):
        # A new key inside the old one is not taken, even with safe=True, and
        # a member without the old key raises before any member moves it.
        tds = [
            TensorDict(a=TensorDict(b=torch.zeros(3), batch_size=[3]), batch_size=[3])
            for _ in range(3)
        ]
        tds[-1] = TensorDict(c=torch.zeros(3), batch_size=[3])
        td = lazy_stack(tds)
        with pytest.raises(KeyError, match='key "a" not found'):
            td.rename_key_("a", ("a", "b"), safe=safe)
        for member in tds[:-1]:
            assert set(member.keys(True, True)) == {("a", "b")}

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize("dim", [0, 1])
    @pytest.mark.parametrize(
        "repeats",
        [2, torch.tensor(2), torch.tensor([2]), torch.tensor([1, 0, 2])],
        ids=["int", "0d", "one-element", "per-element"],
    )
    def test_repeat_interleave_matches_torch(self, stack_dim, dim, repeats):
        # a 0-d or one-element repeats is broadcast to the size of dim, also
        # along the stack dim
        a = torch.arange(9.0).view(3, 3)
        lazy = LazyStackedTensorDict.lazy_stack(
            TensorDict(a=a, batch_size=[3, 3]).unbind(stack_dim), stack_dim
        )
        result = lazy.repeat_interleave(repeats, dim=dim)
        expected = a.repeat_interleave(repeats, dim=dim)
        assert result.batch_size == expected.shape
        assert (result["a"] == expected).all()

    @set_list_to_stack(True)
    def test_set_list_stack(self):
        td = LazyStackedTensorDict(TensorDict(), TensorDict())
        td["a"] = ["0", "1"]
        assert td[0]["a"] == "0"
        assert td[1]["a"] == "1"
        td["b"] = [torch.ones((2,)) * 2, torch.ones((1,))]
        assert (
            td.get("b", as_padded_tensor=True) == torch.tensor([[2, 2], [1, 0]])
        ).all()
        # note that we start by the outer td then nest the inner one (ie, batch-dim 1 is more out than batch-dim 0)
        td = lazy_stack(
            [lazy_stack([TensorDict() for _ in range(2)]) for _ in range(3)], 1
        )
        shapes = [[1, 2, 3], [4, 5, 6]]
        # note that the order matches the shape [2, 3]
        elt = [[torch.ones(shapes[i][j]) for j in range(3)] for i in range(2)]
        td["a"] = elt
        assert td[0, 0]["a"].shape == (1,)
        assert td[0, 1]["a"].shape == (2,)
        assert td[0, 2]["a"].shape == (3,)
        assert td[1, 0]["a"].shape == (4,)
        assert td[1, 1]["a"].shape == (5,)
        assert td[1, 2]["a"].shape == (6,)

    @pytest.mark.parametrize("batch_size", [(), (2,), (1, 2)])
    @pytest.mark.parametrize("stack_dim", [0, 1, 2])
    def test_setitem_hetero(self, batch_size, stack_dim):
        obs = self.nested_lazy_het_td(batch_size)
        obs1 = obs.clone()
        obs1.apply_(lambda x: x + 1)

        if stack_dim > len(batch_size):
            return

        res1 = self.dense_stack_tds_v1([obs, obs1], stack_dim=stack_dim)
        res2 = self.dense_stack_tds_v2([obs, obs1], stack_dim=stack_dim)

        index = (slice(None),) * stack_dim + (0,)  # get the first in the stack
        assert self.recursively_check_key(res1[index], 0)  # check all 0
        assert self.recursively_check_key(res2[index], 0)  # check all 0
        index = (slice(None),) * stack_dim + (1,)  # get the second in the stack
        assert self.recursively_check_key(res1[index], 1)  # check all 1
        assert self.recursively_check_key(res2[index], 1)  # check all 1

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_split_stack_dim_invalid_sizes(self, stack_dim):
        # Along the stack dim, sizes that are negative or do not add up to the
        # stack size raise, as in TensorDict.split (#2361)
        td = lazy_stack(
            [TensorDict({"a": torch.full((2,), float(i))}, [2]) for i in range(3)],
            stack_dim,
        )
        for split_size in (
            [1, 1],
            [2, 2],
            [4],
            [],
            [-1, 4],
            [1, -1, 3],
            (s for s in (1, 1)),
        ):
            with pytest.raises(RuntimeError):
                td.split(split_size, stack_dim)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for split_size in ([1, 0, 2], [3], (s for s in (1, 2)), 1, 2, 4):
                pieces = td.split(split_size, stack_dim)
                assert (torch.cat(pieces, stack_dim) == td).all()
            td.split([1, 1], 1 - stack_dim)
            td.chunk(2, stack_dim)
            with pytest.raises(ValueError, match="split_size must be positive"):
                td.split(0, stack_dim)

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize("inner_stack_dim", [0, 1])
    @pytest.mark.parametrize("dim", [0, 1, 2, -1])
    def test_softmax_nested(self, stack_dim, inner_stack_dim, dim):
        # The members of a lazy stack, and their leaves, lack the stack dim:
        # a lazy stack of lazy stacks, and one nested in a tensordict, a
        # tensorclass or a TypedTensorDict, give the result of their dense
        # copy (#2359).
        class Holder(TensorClass):
            n: TensorDict

        class Typed(TypedTensorDict):
            a: torch.Tensor
            n: TensorDict

        dense = TensorDict(
            a=torch.randn(2, 3, 4, 5),
            n=TensorDict(b=torch.randn(2, 3, 4), batch_size=[2, 3, 4]),
            batch_size=[2, 3, 4],
        )
        lazy = lazy_stack(
            [
                lazy_stack(td.unbind(inner_stack_dim), inner_stack_dim)
                for td in dense.unbind(stack_dim)
            ],
            stack_dim,
        )
        expected = dense.softmax(dim)
        result = lazy.softmax(dim)
        assert isinstance(result, LazyStackedTensorDict)
        assert all(isinstance(td, LazyStackedTensorDict) for td in result.tensordicts)
        for key, value in expected.items(True, True):
            torch.testing.assert_close(result.get(key), value)
        holder = TensorDict(
            lazy=lazy,
            h=Holder(n=lazy, batch_size=[2, 3, 4]),
            t=Typed.from_tensordict(lazy),
            batch_size=[2, 3],
        )
        result = holder.softmax(dim % 2)
        expected = dense.softmax(dim % 2)
        assert isinstance(result["lazy"], LazyStackedTensorDict)
        assert isinstance(result["h"], Holder)
        assert isinstance(result["t"], Typed)
        for key, value in expected.items(True, True):
            torch.testing.assert_close(result["lazy"].get(key), value)
            torch.testing.assert_close(result["h"].n.get(key), value)
            torch.testing.assert_close(result["t"].get(key), value)
        result = Typed.from_tensordict(lazy).softmax(dim)
        assert isinstance(result, Typed)
        for key, value in dense.softmax(dim).items(True, True):
            torch.testing.assert_close(result.get(key), value)

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_softmax_vmap(self, stack_dim):
        # vmap over the dim that is not the stack dim leaves a lazy stack
        # whose members lack the stack dim
        dense = TensorDict(a=torch.randn(2, 3, 4), batch_size=[2, 3])
        lazy = lazy_stack(dense.unbind(stack_dim), stack_dim)
        in_dim = 1 - stack_dim

        def fn(td):
            return td.softmax(0)

        result = torch.vmap(fn, (in_dim,), (in_dim,))(lazy)
        expected = torch.vmap(fn, (in_dim,), (in_dim,))(dense)
        torch.testing.assert_close(result["a"], expected["a"])

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize("in_dim", [0, 1, -1])
    def test_vmap_memmap_stack_dim(self, tmp_path, stack_dim, in_dim):
        # a memory-mapped stack maps over the same dim as a dense copy
        dense = TensorDict(a=torch.arange(6.0).view(2, 3), batch_size=[2, 3])
        lazy = lazy_stack(list(dense.unbind(stack_dim)), stack_dim)
        memmap = lazy.memmap(tmp_path)

        def fn(td):
            return td["a"] * 1

        expected = torch.vmap(fn, (in_dim,))(dense)
        torch.testing.assert_close(torch.vmap(fn, (in_dim,))(memmap), expected)

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_softmax_stack_dim_ragged(self, stack_dim):
        # Along the stack dim, members whose entries have different shapes
        # have no dense copy: each leaf of each member is normalised along its
        # own dim, as before (#2359). That holds for a nested lazy stack too.
        lazy = lazy_stack(
            [
                TensorDict(a=torch.randn(3, 4), b=torch.randn(3, 2), batch_size=[3]),
                TensorDict(a=torch.randn(3, 5), b=torch.randn(3, 2), batch_size=[3]),
            ],
            stack_dim,
        )
        holder = TensorDict(n=lazy, batch_size=lazy.shape)
        outer = lazy_stack([lazy, lazy.clone()], 0)
        for result, dim in (
            (lazy.softmax(stack_dim), stack_dim),
            (holder.softmax(stack_dim)["n"], stack_dim),
            (outer.softmax(0)[0], 0),
        ):
            for td, member in zip(result.tensordicts, lazy.tensordicts):
                for key in ("a", "b"):
                    torch.testing.assert_close(td[key], member[key].softmax(dim))
        result = lazy.softmax(1 - stack_dim)
        for td, member in zip(result.tensordicts, lazy.tensordicts):
            torch.testing.assert_close(td["a"], member["a"].softmax(0))

    def test_split_lazy(self):
        td = LazyStackedTensorDict(
            TensorDict({"a": torch.zeros(2, 3), "b": "a string!"}, batch_size=[2]),
            TensorDict(
                {"a": torch.zeros(2, 4), "b": "another string!"}, batch_size=[2]
            ),
            TensorDict(
                {"a": torch.zeros(2, 5), "b": "a third string!"}, batch_size=[2]
            ),
            stack_dim=1,
        )
        split0 = td.split([1, 1], 0)
        split1 = td.split([2, 1], 1)
        split1b = td.split([2, 0, 1], 1)
        assert (torch.cat(split0, dim=0) == td).all()
        assert (torch.cat(split1, dim=1) == td).all()
        assert (torch.cat(split1b, dim=1) == td).all()

    def test_split_lazy_zero_size_dim(self):
        td = LazyStackedTensorDict(
            *[TensorDict({"a": torch.zeros(0, 4)}, [0]) for _ in range(3)],
            stack_dim=0,
        )
        (piece,) = td.split(2, 1)
        assert piece.batch_size == torch.Size([3, 0])
        assert piece["a"].shape == torch.Size([3, 0, 4])
        # split(0) gives one empty piece and split([]) none, as in torch
        (piece,) = td.split(0, 1)
        assert piece.batch_size == torch.Size([3, 0])
        assert piece["a"].shape == torch.Size([3, 0, 4])
        assert td.split([], 1) == ()
        # along the stack dim of a stack with no members
        empty = LazyStackedTensorDict(batch_size=(3,), stack_dim=0)
        for split_size in (0, 2):
            (piece,) = empty.split(split_size, 0)
            assert piece.batch_size == torch.Size([0, 3])
        assert empty.split([], 0) == ()

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize(
        "nesting", ["stack", "stack of stacks", "in a td", "typed", "typed in a td"]
    )
    @pytest.mark.parametrize("inplace", [False, True])
    @pytest.mark.parametrize("reproduce_struct", [False, True])
    def test_split_keys_exclusive_entries(
        self, stack_dim, nesting, inplace, reproduce_struct
    ):
        # An entry that only some members hold goes to the part that holds it
        # in those members, the last one, and is not copied into the other
        # parts with reproduce_struct=True (#2803)
        class Typed(TypedTensorDict):
            a: torch.Tensor
            b: torch.Tensor

        prefix = ("s",) if nesting.endswith("in a td") else ()

        def make():
            members = [
                TensorDict(
                    a=torch.zeros(2),
                    b=torch.ones(2),
                    n=TensorDict(c=torch.zeros(2), batch_size=[2]),
                    batch_size=[2],
                )
                for _ in range(2)
            ]
            members[1]["extra"] = NonTensorData("q", batch_size=[2])
            members[1]["t"] = torch.ones(2)
            members[1]["n", "x"] = NonTensorData("r", batch_size=[2])
            td = lazy_stack(members, stack_dim)
            if nesting == "stack of stacks":
                td = lazy_stack([td, td.clone()], stack_dim)
            if nesting.startswith("typed"):
                td = Typed.from_tensordict(td)
            if prefix:
                td = TensorDict(s=td, batch_size=td.batch_size)
            return td

        def leaves(td, depth=2 if nesting == "stack of stacks" else 1):
            # the leaves of each member: a part may be dense
            if depth:
                return [leaves(member, depth - 1) for member in td.unbind(stack_dim)]
            return {
                key if isinstance(key, tuple) else (key,)
                for key in td.keys(True, True, is_leaf=is_leaf_nontensor)
            }

        def split(*key_sets, **kwargs):
            td = make()
            key_sets = [[(*prefix, *key) for key in keys] for keys in key_sets]
            parts = td.split_keys(
                *key_sets,
                inplace=inplace,
                reproduce_struct=reproduce_struct,
                **kwargs,
            )
            if inplace:
                assert parts[-1] is td
            if nesting == "typed":
                assert all(type(part) is Typed for part in parts)
            elif nesting == "typed in a td":
                assert type(parts[-1]["s"]) is Typed
            if prefix:
                # a part without leaves may have no "s"
                parts = [part.get("s", part) for part in parts]
            return [leaves(part) for part in parts]

        def expected(*parts):
            if nesting == "stack of stacks":
                return [[part, part] for part in parts]
            return list(parts)

        common = {("b",), ("n", "c")}
        exclusive = {("extra",), ("t",), ("n", "x")}
        assert split([("a",)]) == expected(
            [{("a",)}, {("a",)}], [common, common | exclusive]
        )
        assert split([("a",)], [("b",)]) == expected(
            [{("a",)}, {("a",)}],
            [{("b",)}, {("b",)}],
            [{("n", "c")}, {("n", "c"), ("extra",), ("t",), ("n", "x")}],
        )
        # A key set that names an exclusive entry gets it from the members
        # that hold it; a key that no member holds raises (#2827)
        assert split([("a",)], [("extra",)]) == expected(
            [{("a",)}, {("a",)}],
            [set(), {("extra",)}],
            [common, common | {("t",), ("n", "x")}],
        )
        assert split([("b",), ("t",), ("n", "x")]) == expected(
            [{("b",)}, {("b",), ("t",), ("n", "x")}],
            [{("a",), ("n", "c")}, {("a",), ("n", "c"), ("extra",)}],
        )
        with pytest.raises(KeyError):
            split([("a",)], [("extra",), ("nope",)])
        # with strict=False too (#2827)
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            parts = split([("a",)], [("extra",), ("t",)], strict=False)
        assert parts == expected(
            [{("a",)}, {("a",)}],
            [set(), {("extra",), ("t",)}],
            [common, common | {("n", "x")}],
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            split([("a",)], [("nope",)], strict=False)
        # a renamed exclusive entry stays in its lazy stack
        parts = make().split_keys({(*prefix, "extra"): (*prefix, "e")})
        parts = [part.get("s", part) if prefix else part for part in parts]
        assert leaves(parts[0]) == expected([set(), {("e",)}])[0]
        # a key set may be an iterator
        parts = make().split_keys(
            (key for key in [(*prefix, "a")]), [(*prefix, "extra")], inplace=inplace
        )
        parts = [part.get("s", part) if prefix else part for part in parts]
        assert [leaves(part) for part in parts[:2]] == expected(
            [{("a",)}, {("a",)}], [set(), {("extra",)}]
        )
        if prefix:
            # main's error for a key that no member holds
            for keys, missed in (
                ([("s", "nope")], "nope"),
                ([("s", "extra"), ("s", "nope")], "extra"),
            ):
                with pytest.raises(KeyError) as err:
                    make().split_keys(keys)
                assert err.value.args[0].startswith(f"key \"('s', '{missed}')\"")
            with pytest.raises(KeyError, match="outside that stack"):
                make().split_keys({("s", "extra"): "e"})
            # an entry moved out of the stack is in no other part
            parts = make().split_keys(
                {("s", "a"): "a2"},
                [("s", "extra")],
                inplace=inplace,
                reproduce_struct=reproduce_struct,
            )
            assert set(parts[0].keys(True, True)) == {"a2"}
            assert leaves(parts[1]["s"]) == [set(), {("extra",)}]
            assert leaves(parts[2]["s"]) == [common, common | {("t",), ("n", "x")}]

        if nesting == "in a td":
            # a lazy stack in a tensorclass is split in the same way
            class MC(TensorClass):
                a: torch.Tensor
                extra: torch.Tensor | None = None

            members = [TensorDict(a=torch.zeros(2), batch_size=[2]) for _ in range(2)]
            members[1]["extra"] = torch.ones(2)
            td = TensorDict(
                s=MC._from_tensordict(lazy_stack(members, stack_dim)),
                batch_size=[2, 2],
            )
            with warnings.catch_warnings():
                warnings.simplefilter("error", FutureWarning)
                parts = td.split_keys(
                    [("s", "extra")],
                    inplace=inplace,
                    reproduce_struct=reproduce_struct,
                )
            assert all(isinstance(part["s"], MC) for part in parts)
            assert [leaves(part["s"]._tensordict) for part in parts] == [
                [set(), {("extra",)}],
                [{("a",)}, {("a",)}],
            ]

    def test_chunk_lazy_zero_size_dim(self):
        # torch.chunk gives `chunks` empty pieces along a zero-size dim
        for stack_dim, dim in ((0, 1), (0, -1), (1, 0)):
            td = LazyStackedTensorDict(
                *[TensorDict({"a": torch.zeros(0, 4)}, [0]) for _ in range(3)],
                stack_dim=stack_dim,
            )
            for chunks in (2, 3):
                pieces = td.chunk(chunks, dim)
                ref_pieces = torch.zeros(td.batch_size).chunk(chunks, dim)
                assert [p.batch_size for p in pieces] == [r.shape for r in ref_pieces]
                for piece in pieces:
                    assert isinstance(piece, LazyStackedTensorDict)
                    assert piece["a"].shape == (*piece.batch_size, 4)
        # unflattening the zero-size stack dim goes through chunk
        out = td.reshape(2, 0, 3)
        assert out.batch_size == torch.Size([2, 0, 3])
        assert out["a"].shape == torch.Size([2, 0, 3, 4])

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_reshape_view_lazy_zero_size_dim(self, stack_dim):
        # Unbinding a zero-size dim leaves no members to stack, so these
        # calls build a dense tensordict with the shared keys
        td = LazyStackedTensorDict(
            *[
                TensorDict({"a": torch.zeros(0, 4), "n": {"b": torch.zeros(0)}}, [0])
                for _ in range(3)
            ],
            stack_dim=stack_dim,
        )
        ref = torch.zeros(td.batch_size)
        calls = {
            "reshape(-1)": (lambda x: x.reshape(-1)),
            "view(-1)": (lambda x: x.view(-1)),
            "flatten()": (lambda x: x.flatten()),
            "reshape(3, -1)": (lambda x: x.reshape(3, -1)),
            "reshape(-1, 2)": (lambda x: x.reshape(-1, 2)),
        }
        for name, call in calls.items():
            out = call(td)
            assert out.batch_size == call(ref).shape, name
            assert out["a"].shape == (*out.batch_size, 4), name
            assert out["n", "b"].shape == out.batch_size, name
        # A shape that matches the batch size returns the stack itself
        assert td.reshape([size or -1 for size in td.batch_size]) is td

    def test_reshape_same_shape_returns_self(self):
        # a 1-D stack returns itself, as a multi-dim stack (which raised
        # before) and a TensorDict do
        td = LazyStackedTensorDict(
            *[TensorDict(a=torch.zeros(2) + i) for i in range(3)]
        )
        for call in (
            lambda x: x.reshape(3),
            lambda x: x.view(3),
            lambda x: x.flatten(),
            lambda x: x.flatten(0, 0),
        ):
            assert call(td) is td

    @pytest.mark.parametrize("keyed", [True, False])
    @pytest.mark.parametrize("n", [3, 0])
    def test_unflatten_same_shape_returns_self(self, keyed, n):
        # an unflatten to the batch size returns the stack, as reshape and
        # view do. Before, it returned the stack for some sizes with a -1 on
        # an empty batch and raised "Cannot call view" otherwise.
        members = [
            TensorDict(a=torch.zeros(n, 2), batch_size=[n])
            if keyed
            else TensorDict(batch_size=[n])
            for _ in range(2)
        ]
        non_tensor = [NonTensorData("x", batch_size=[n]) for _ in range(2)]
        for td in (
            LazyStackedTensorDict(*members, stack_dim=0),
            LazyStackedTensorDict(*members, stack_dim=1),
            NonTensorStack(*non_tensor, stack_dim=1),
        ):
            for dim in (0, 1, -1):
                for sizes in ((td.batch_size[dim],), (-1,)):
                    assert td.unflatten(dim, sizes) is td

    @pytest.mark.parametrize("sizes", [(3, 3), (2, 2)])
    def test_unflatten_lazy_zero_size_dim_bad_sizes(self, sizes):
        # Sizes that don't multiply up to the dim raise, as on TensorDict.
        # They returned batch sizes [3, 1, 0] and [2, -1, 0] before.
        td = LazyStackedTensorDict(
            *[TensorDict(a=torch.zeros(0, 4), batch_size=[0]) for _ in range(3)],
            stack_dim=0,
        )
        with pytest.raises(RuntimeError, match="don't multiply up"):
            td.unflatten(0, sizes)
        with pytest.raises(RuntimeError, match="don't multiply up"):
            td.to_tensordict().unflatten(0, sizes)

    def test_unflatten_lazy_no_keys_bad_sizes(self):
        # A stack with no keys raises, as a TensorDict with no keys does: it
        # can't regroup its members into these sizes.
        td = LazyStackedTensorDict(*[TensorDict(batch_size=[3])] * 2, stack_dim=1)
        with pytest.raises(RuntimeError, match="don't multiply up"):
            td.unflatten(1, (3, 1))
        empty = LazyStackedTensorDict(*[TensorDict(batch_size=[0])] * 2, stack_dim=1)
        with pytest.raises(RuntimeError, match="don't multiply up"):
            empty.unflatten(1, (3, 1))
        # with no keys to lose, the members are regrouped, as on a non-empty
        # stack
        out = empty.unflatten(-1, (1, -1))
        assert type(out) is LazyStackedTensorDict
        assert out.batch_size == (0, 1, 2)
        # regrouping into a stack of no members would lose the device and the
        # lock: these calls return a dense copy, as before
        empty = LazyStackedTensorDict(
            *[TensorDict(batch_size=[0], device="cpu")] * 2, stack_dim=1
        ).lock_()
        for out in (empty.flatten(), empty.reshape(-1), empty.repeat_interleave(2)):
            assert type(out) is TensorDict
            assert out.batch_size == (0,)
            assert out.device == torch.device("cpu")
            assert out.is_locked
        with pytest.raises(RuntimeError, match="don't multiply up"):
            TensorDict(batch_size=[3, 2]).unflatten(1, (3, 1))

    @staticmethod
    def _shape_stack(stack_dim=1, n=2, hetero=False, **kwargs):
        # members of batch [3] with a nested tensordict; with hetero=True the
        # feature shape of "a" and the keys differ between members
        tds = []
        for i in range(n):
            td = TensorDict(
                a=torch.arange(6.0 * (1 + hetero * i)).view(3, -1) + 10 * i,
                nested=TensorDict(c=torch.full((3,), float(i)), batch_size=[3]),
                batch_size=[3],
            )
            if hetero and i:
                td["extra"] = torch.zeros(3)
            tds.append(td)
        return LazyStackedTensorDict(*tds, stack_dim=stack_dim, **kwargs)

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_split_stack_dim_shares_members(self, stack_dim):
        td = self._shape_stack(stack_dim, n=3)
        pieces = td.split([1, 2], stack_dim)
        assert [type(p) for p in pieces] == [LazyStackedTensorDict] * 2
        assert [p.batch_size[stack_dim] for p in pieces] == [1, 2]
        members = [m for p in pieces for m in p.tensordicts]
        assert all(m is orig for m, orig in zip(members, td.tensordicts))
        # sizes given as a tensor, a numpy array or integer scalars, as
        # TorchRL's TopKRewardSelector passes them
        for sizes in (
            torch.tensor([1, 2]),
            np.array([1, 2]),
            [torch.tensor(1), torch.tensor(2)],
            [np.int64(1), np.int64(2)],
        ):
            pieces = td.split(sizes, stack_dim)
            assert [p.batch_size[stack_dim] for p in pieces] == [1, 2]
            assert pieces[1].tensordicts[0] is td.tensordicts[1]
        # along another dim, the pieces stay lazy and share the leaves
        other = 1 - stack_dim
        pieces = td.split(2, other)
        assert [type(p) for p in pieces] == [LazyStackedTensorDict] * 2
        assert [p.batch_size[other] for p in pieces] == [2, 1]
        for p in pieces:
            for member, orig in zip(p.tensordicts, td.tensordicts):
                assert member["a"].untyped_storage().data_ptr() == (
                    orig["a"].untyped_storage().data_ptr()
                )
        assert (torch.cat(pieces, other) == td).all()

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_split_stack_dim_bad_sizes_warn(self, stack_dim):
        # #2361: sizes that do not add up to the stack size raise
        td = self._shape_stack(stack_dim, n=3)
        with pytest.raises(RuntimeError, match="Insufficient number of elements"):
            td.split([], stack_dim)
        with pytest.raises(RuntimeError, match="sum exactly to 3"):
            td.split([1, 5], stack_dim)
        # an invalid int raises as in TensorDict.split (#2361), also on a
        # NonTensorStack and along the other dim
        stack = NonTensorStack.from_list([["a", "b"], ["c", "d"], ["e", "f"]])
        for split_size in (0, -1):
            msg = f"TensorDict.split: split_size must be positive, got {split_size}."
            for x, dim in ((td, stack_dim), (td, 1 - stack_dim), (stack, 0)):
                with pytest.raises(ValueError, match=re.escape(msg)):
                    x.split(split_size, dim)
        with pytest.raises(TypeError, match="must be int or list of ints"):
            td.split(2.0, stack_dim)

    def test_split_stack_dim_bad_sizes_warn_once(self):
        # #3256, #2361: sizes that do not add up raise, without a warning
        td = lazy_stack([TensorDict(a=torch.zeros(3)) for _ in range(60)])
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("default")
            for size in range(1, 51):
                with pytest.raises(RuntimeError, match="sum exactly to 60"):
                    td.split([size, 1], 0)
        assert not record

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_expand_dense_or_lazy_result(self, stack_dim):
        td = self._shape_stack(stack_dim, stack_dim_name="s")
        result = td.expand(4, *td.batch_size)
        assert type(result) is TensorDict
        assert result.batch_size == (4, *td.batch_size)
        assert result.names[stack_dim + 1] == "s"
        assert (result[0] == td).all()
        hetero = self._shape_stack(stack_dim, hetero=True, stack_dim_name="s")
        result = hetero.expand(4, *hetero.batch_size)
        assert type(result) is LazyStackedTensorDict
        assert result.batch_size == (4, *hetero.batch_size)
        assert result._td_dim_name == "s"
        assert (result[1] == hetero).all()
        # a stack dim of size 1 grows by copying its member
        single = self._shape_stack(stack_dim, n=1)
        shape = list(single.batch_size)
        shape[stack_dim] = 3
        result = single.expand(shape)
        assert result.batch_size == torch.Size(shape)
        index = (slice(None),) * stack_dim
        for i in range(3):
            assert (result[index + (i,)] == single[index + (0,)]).all()
        # an incompatible size, too few sizes, and the size= keyword, as in
        # TensorDict.expand
        for size in (3, 5):
            shape = list(td.batch_size)
            shape[stack_dim] = size
            with pytest.raises(RuntimeError, match="Incompatible expanded shape"):
                td.expand(shape)
        with pytest.raises(RuntimeError, match="the number of sizes provided"):
            td.expand(())
        result = td.expand(size=(4, *td.batch_size))
        assert result.batch_size == (4, *td.batch_size)

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_expand_single_member_to_none(self, stack_dim):
        # #4464: raised "list_of_tensordicts cannot be empty"
        td = self._shape_stack(stack_dim, n=1, stack_dim_name="s")
        shape = list(td.batch_size)
        shape[stack_dim] = 0
        for leading in ((), (4,)):
            result = td.expand(*leading, *shape)
            expected = td.to_tensordict().expand(*leading, *shape)
            assert type(result) is TensorDict
            assert result.batch_size == expected.batch_size
            assert result.names[len(leading) + stack_dim] == "s"
            assert set(result.keys(True)) == set(expected.keys(True))
            for key in expected.keys(True, True):
                assert result[key].shape == expected[key].shape
                assert result[key].dtype == expected[key].dtype
        # -1 has no meaning for a new dim, as in torch
        with pytest.raises(RuntimeError):
            td.expand(-1, *shape)
        # so a comparison with a tensordict without rows returns
        assert (td == td.to_tensordict().expand(shape)).batch_size == tuple(shape)
        # a stack that never had a member has no keys to return yet
        new = LazyStackedTensorDict(stack_dim=0, batch_size=[2])
        for fn in (lambda: new.expand(3, 0, 2), lambda: new == new, lambda: new == 1):
            with pytest.raises(RuntimeError, match="cannot be empty"):
                fn()

    def test_expand_inplace_raises(self):
        # LazyStackedTensorDict.expand had an undocumented inplace=True that
        # changed the members but not the batch size of the stack: it raises
        # as in TensorDict.expand
        td = self._shape_stack(1)
        with pytest.raises(TypeError):
            td.expand(2, 3, 2, inplace=True)
        assert td.batch_size == (3, 2)
        assert td.tensordicts[0].batch_size == (3,)

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_heterogeneous_shape_ops_stay_lazy(self, stack_dim):
        td = self._shape_stack(stack_dim, hetero=True)
        calls = {
            "reshape(6)": lambda x: x.reshape(6),
            "reshape(-1)": lambda x: x.reshape(-1),
            "flatten(0, 1)": lambda x: x.flatten(0, 1),
            "unflatten": lambda x: x.unflatten(1 - stack_dim, (3, 1)),
            "expand": lambda x: x.expand(4, *x.batch_size),
            "repeat_interleave": lambda x: x.repeat_interleave(2, stack_dim),
            "split": lambda x: x.split(1, stack_dim)[1],
        }

        def feature_shapes(x):
            if isinstance(x, LazyStackedTensorDict):
                return {s for m in x.tensordicts for s in feature_shapes(m)}
            return {x["a"].shape[x.ndim :]}

        for name, call in calls.items():
            out = call(td)
            assert type(out) is LazyStackedTensorDict, name
            assert feature_shapes(out) == {(2,), (4,)} or name == "split", name
        assert feature_shapes(td.split(1, stack_dim)[1]) == {(4,)}

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_repeat_interleave_stack_dim_tensor_repeats(self, stack_dim):
        td = self._shape_stack(stack_dim)
        dense = td.to_tensordict()
        for repeats in (torch.tensor(3), torch.tensor([3]), torch.tensor([1, 2])):
            out = td.repeat_interleave(repeats, stack_dim)
            assert type(out) is LazyStackedTensorDict
            assert (out == dense.repeat_interleave(repeats, stack_dim)).all()
        # the members are repeated, not copied
        out = td.repeat_interleave(torch.tensor([2, 1]), stack_dim)
        assert [id(m) for m in out.tensordicts] == [
            id(m) for m in td.tensordicts[:1]
        ] * 2 + [id(td.tensordicts[1])]
        # dim=None on a 1-d stack, and a negative dim out of range
        flat = self._shape_stack(0).reshape(-1)
        assert (
            flat.repeat_interleave(2) == flat.to_tensordict().repeat_interleave(2)
        ).all()
        with pytest.raises(ValueError, match="out of range"):
            td.repeat_interleave(2, -3)
        # the repeats are checked along the stack dim, as torch does
        with pytest.raises(RuntimeError, match="repeats can not be negative"):
            td.repeat_interleave(torch.tensor(-1), stack_dim)
        with pytest.raises(RuntimeError, match="repeats must have the same size"):
            td.repeat_interleave(torch.tensor([1, 2, 3]), stack_dim)

    def test_repeat_interleave_past_batch_dims_raises(self):
        # a stack of 0-d members raises an IndexError for a dim past its batch
        # dims, as a TensorDict does, since TensorDict 0.17 (#2148)
        td = LazyStackedTensorDict(
            *[TensorDict(a=torch.arange(4.0) + i) for i in range(3)]
        )
        with pytest.raises(IndexError, match="Dimension out of range"):
            td.repeat_interleave(2, 1)

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_repeat_stack_dim_copies_rows(self, stack_dim):
        # repeat copies the data along the stack dim too: a write into one row
        # of the result changes no other row, as in a TensorDict
        td = TensorDict(a=torch.arange(6.0).view(2, 3), batch_size=[2, 3])
        lazy = lazy_stack(list(td.unbind(stack_dim)), stack_dim)
        repeats = (2, 1) if stack_dim == 0 else (1, 2)
        out = lazy.repeat(*repeats)
        expected = td.repeat(*repeats)
        assert type(out) is LazyStackedTensorDict
        out.tensordicts[0]["a"].add_(10)
        expected[(slice(None),) * stack_dim + (0,)]["a"].add_(10)
        assert (out.to_tensordict() == expected).all()

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_repeat_negative_count_stack_dim_raises(self, stack_dim):
        # #4310: a negative count along the stack dim raises a RuntimeError, as
        # in a TensorDict, instead of returning an empty stack
        td = TensorDict(
            a=torch.zeros(2, 3, 4), b={"c": torch.zeros(2, 3)}, batch_size=[2, 3]
        )
        lazy = lazy_stack(list(td.unbind(stack_dim)), stack_dim)
        repeats = [1, 1]
        repeats[stack_dim] = -1
        with pytest.raises(RuntimeError, match="negative dimension"):
            td.repeat(*repeats)
        with pytest.raises(RuntimeError, match="negative dimension"):
            lazy.repeat(*repeats)
        # also with members that hold only non-tensor data
        nt = TensorDict(s=NonTensorData("x", batch_size=[2, 3]), batch_size=[2, 3])
        nt = lazy_stack(list(nt.unbind(stack_dim)), stack_dim)
        with pytest.raises(RuntimeError, match="negative dimension"):
            nt.repeat(*repeats)
        # a count of 0 does not raise
        lazy.repeat(*[max(r, 0) for r in repeats])
        # the same under a meta default device; a stack with no members returns
        with torch.device("meta"):
            with pytest.raises(RuntimeError, match="negative dimension"):
                lazy.repeat(*repeats)
            assert LazyStackedTensorDict(stack_dim=0).repeat(-1).batch_size == (0,)
        assert LazyStackedTensorDict(stack_dim=0).repeat(-1).batch_size == (0,)

    def test_densify_paths(self):
        # an exclusive key is stacked with empty entries for the members that
        # lack it
        td = LazyStackedTensorDict(
            TensorDict(a=torch.ones(3), b=torch.ones(2, 3), batch_size=[]),
            TensorDict(a=torch.ones(3), batch_size=[]),
            stack_dim=0,
        )
        out = td.densify()
        assert type(out) is TensorDict
        # the empty entry has zero rows and keeps the feature dims (#3215)
        assert [t.shape for t in out.get("b").unbind(0)] == [(2, 3), (0, 3)]
        # a key of empty shape that is exclusive cannot be padded
        td = LazyStackedTensorDict(
            TensorDict(a=torch.ones(3), b=torch.ones(())),
            TensorDict(a=torch.ones(3)),
        )
        with pytest.raises(RuntimeError, match="empty shape and exclusive keys"):
            td.densify()
        # different shapes give a nested tensor along stack dim 0
        td = LazyStackedTensorDict(
            TensorDict(a=torch.ones(2), batch_size=[]),
            TensorDict(a=torch.ones(3), batch_size=[]),
            stack_dim=0,
        )
        assert td.densify().get("a").is_nested
        # ... and raise along another stack dim
        td = LazyStackedTensorDict(
            TensorDict(a=torch.ones(2, 2), batch_size=[2]),
            TensorDict(a=torch.ones(2, 3), batch_size=[2]),
            stack_dim=1,
        )
        with pytest.raises(NotImplementedError, match="stack_dim is 1"):
            td.densify()
        # a nested non-tensor entry and a missing nested collection
        td = LazyStackedTensorDict(
            TensorDict(
                s=NonTensorData("x"), n=TensorDict(c=torch.ones(())), batch_size=[]
            ),
            TensorDict(s=NonTensorData("y"), batch_size=[]),
        )
        out = td.densify()
        assert out["s"] == ["x", "y"]
        # the layout can be positional, as in TensorDict.densify
        assert td.densify(torch.strided)["s"] == ["x", "y"]
        # a NonTensorStack is its own dense form
        stack = NonTensorStack("a", "b")
        assert stack.densify() is stack

    @pytest.mark.parametrize("layout", [torch.jagged, torch.strided])
    @pytest.mark.parametrize("sizes", [(2, 3), (2, 4, 3)])
    @pytest.mark.parametrize("batch_size", [(), (2,)])
    def test_densify_exclusive_key_feature_dims(self, layout, sizes, batch_size):
        # a per-atom key with feature dims that the last sample lacks gets an
        # empty entry with zero rows and the same feature dims, so the ragged
        # dim is the first dim after the batch dims, as for the other keys.
        # It got a placeholder with an empty last dim, which put the ragged
        # dim last or raised with the jagged layout (#3215)
        missing = len(sizes) - 1
        td = LazyStackedTensorDict(
            *[
                TensorDict(
                    pos=torch.zeros(*batch_size, n, 3),
                    **(
                        {}
                        if i == missing
                        else {
                            "forces": torch.ones(*batch_size, n, 3),
                            "charge": torch.ones(*batch_size, n),
                        }
                    ),
                    batch_size=batch_size,
                )
                for i, n in enumerate(sizes)
            ]
        )
        out = td.densify(layout=layout)
        forces, charge = out["forces"], out["charge"]
        rows = [0 if i == missing else n for i, n in enumerate(sizes)]
        assert [t.shape for t in forces.unbind(0)] == [
            (*batch_size, n, 3) for n in rows
        ]
        # a 1-d key had the right placeholder already
        assert [t.shape for t in charge.unbind(0)] == [(*batch_size, n) for n in rows]
        assert forces.layout == charge.layout == out["pos"].layout == layout
        assert forces.dim() == out["pos"].dim() and forces.size(-1) == 3
        if layout is torch.strided:
            # the padded result is unchanged: all padding for the missing sample
            padded = torch.nested.to_padded_tensor(forces, -1.0)
            assert padded.shape == (len(sizes), *batch_size, max(rows), 3)
            assert (padded[missing] == -1).all()

    def test_densify_exclusive_key_member_batch_size(self):
        # members with different batch sizes: the empty entry of the member
        # that lacks the key should have that member's batch size
        a = TensorDict(
            pos=torch.zeros(2, 5, 3), forces=torch.zeros(2, 5, 3), batch_size=[2]
        )
        b = TensorDict(pos=torch.zeros(3, 4, 3), batch_size=[3])
        out = LazyStackedTensorDict(a, b).densify(layout=torch.strided)
        assert [t.shape for t in out["forces"].unbind(0)] == [(2, 5, 3), (3, 0, 3)]

    def test_densify_exclusive_key_member_batch_size_jagged(self):
        # members with different batch sizes and a key that one lacks: the
        # empty entry has that member's batch size and no rows, so it differs
        # from the other entry in two dims, which the jagged layout cannot
        # hold. The empty entry took the batch size of the other member, and
        # gave the member the wrong number of rows (#3219)
        a = TensorDict(x=torch.zeros(2, 4), y=torch.ones(2, 4), batch_size=[2])
        b = TensorDict(x=torch.zeros(3, 4), batch_size=[3])
        td = LazyStackedTensorDict(a, b)
        with pytest.raises(RuntimeError, match="jagged layout"):
            td.densify(layout=torch.jagged)
        out = td.densify(layout=torch.strided)
        assert [t.shape for t in out["y"].unbind(0)] == [(2, 4), (3, 0)]
        assert [t.shape for t in out["x"].unbind(0)] == [(2, 4), (3, 4)]
        # a key with only batch dims: one ragged dim, the jagged layout works
        a = TensorDict(x=torch.zeros(2), y=torch.ones(2), batch_size=[2])
        b = TensorDict(x=torch.zeros(3), batch_size=[3])
        out = LazyStackedTensorDict(a, b).densify(layout=torch.jagged)
        assert out["y"].layout == torch.jagged
        assert [t.shape for t in out["y"].unbind(0)] == [(2,), (0,)]

    def test_densify_exclusive_key_member_batch_size_nested(self):
        # the empty entry has the batch size of its member in a lazy stack
        # held by a tensordict, under a sub-tensordict, in a stack of lazy
        # stacks and with two batch dims per member (#3219)
        a = TensorDict(
            x=torch.zeros(2, 4),
            y=torch.ones(2, 5, 3),
            sub=TensorDict(z=torch.ones(2, 5, 3), batch_size=[2]),
            batch_size=[2],
        )
        b = TensorDict(
            x=torch.zeros(3, 4), sub=TensorDict(batch_size=[3]), batch_size=[3]
        )
        out = TensorDict(s=LazyStackedTensorDict(a, b)).densify()
        for key in (("s", "y"), ("s", "sub", "z")):
            assert [t.shape for t in out[key].unbind(0)] == [(2, 5, 3), (3, 0, 3)]
        out = LazyStackedTensorDict(
            LazyStackedTensorDict(a.clone(), a.clone()),
            LazyStackedTensorDict(b.clone(), b.clone()),
        ).densify()
        assert [t.shape for t in out["y"].unbind(0)] == [(2, 2, 5, 3), (2, 3, 0, 3)]
        a = TensorDict(
            x=torch.zeros(2, 3, 4), y=torch.ones(2, 3, 4, 3), batch_size=[2, 3]
        )
        b = TensorDict(x=torch.zeros(2, 1, 4), batch_size=[2, 1])
        out = LazyStackedTensorDict(a, b).densify()
        assert [t.shape for t in out["y"].unbind(0)] == [(2, 3, 4, 3), (2, 1, 0, 3)]
        # a member with a ragged batch dim keeps the shape of the other member
        a = TensorDict(y=torch.ones(2, 2, 5, 3), batch_size=[2, 2])
        b = LazyStackedTensorDict(
            TensorDict(batch_size=[2]), TensorDict(batch_size=[3])
        )
        out = LazyStackedTensorDict(a, b).densify()
        assert [t.shape for t in out["y"].unbind(0)] == [(2, 2, 5, 3), (2, 2, 0, 3)]

    def test_get_item_shape_heterogeneous(self):
        td = LazyStackedTensorDict(
            TensorDict(
                a=torch.ones(2, 3, 4), n=TensorDict(b=torch.ones(2, 5)), batch_size=[2]
            ),
            TensorDict(
                a=torch.ones(2, 3, 5), n=TensorDict(b=torch.ones(2, 5)), batch_size=[2]
            ),
            stack_dim=1,
        )
        assert td.get_item_shape("a") == torch.Size([2, 2, 3, -1])
        assert td.get_item_shape(("n", "b")) == torch.Size([2, 2, 5])
        td = LazyStackedTensorDict(
            TensorDict(a=torch.ones(2, 3), batch_size=[2]),
            TensorDict(a=torch.ones(2, 3, 1), batch_size=[2]),
        )
        assert td.get_item_shape("a") == torch.Size([-1])
        with pytest.raises(KeyError, match="missing"):
            td.get_item_shape("missing")

    @pytest.mark.parametrize("stack_dim", [0, 1, 2])
    def test_view_flatten_regroup_shares(self, stack_dim):
        tds = [
            TensorDict(a=torch.arange(8.0).view(2, 2, 2) + 10 * i, batch_size=[2, 2])
            for i in range(2)
        ]
        td = LazyStackedTensorDict(*tds, stack_dim=stack_dim)
        dense = td.to_tensordict()

        def leaf_members(x):
            if isinstance(x, LazyStackedTensorDict):
                return [m for member in x.tensordicts for m in leaf_members(member)]
            return [x]

        for call in (
            lambda x: x.view(-1),
            lambda x: x.flatten(0, 1),
            lambda x: x.flatten(1, 2),
            lambda x: x.view(4, 2) if stack_dim < 2 else x.view(2, 4),
            lambda x: x.unflatten(0, (2, 1)),
        ):
            out = call(td)
            assert type(out) is LazyStackedTensorDict
            assert (out == call(dense)).all()
            ptrs = {m["a"].untyped_storage().data_ptr() for m in tds}
            assert {
                m["a"].untyped_storage().data_ptr() for m in leaf_members(out)
            } <= ptrs

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_shape_ops_names(self, stack_dim):
        # The lazy shape ops give the names that TensorDict gives
        td = self._shape_stack(stack_dim, stack_dim_name="s")
        td.names = ["s", "r"] if stack_dim == 0 else ["r", "s"]
        dense = td.to_tensordict()
        calls = {
            "split(1, 0)": lambda x: [p.names for p in x.split(1, 0)],
            "split(1, 1)": lambda x: [p.names for p in x.split(1, 1)],
            "chunk(2, 1)": lambda x: [p.names for p in x.chunk(2, 1)],
            "reshape": lambda x: x.reshape(*reversed(x.batch_size)).names,
            "reshape(6)": lambda x: x.reshape(6).names,
            "flatten()": lambda x: x.flatten().names,
            "unflatten(0)": lambda x: x.unflatten(0, (1, -1)).names,
            "unflatten(1)": lambda x: x.unflatten(1, (-1, 1)).names,
            "expand": lambda x: x.expand(2, *x.batch_size).names,
            "broadcast_to": lambda x: x.broadcast_to((2, *x.batch_size)).names,
        }
        for name, call in calls.items():
            assert call(td) == call(dense), name
        # the input keeps its names
        assert td.names == dense.names
        assert td.tensordicts[0].names == ["r"]

    def test_shape_ops_arguments(self):
        td = self._shape_stack(1)
        # the identity returns the stack in view and flatten, as torch does
        assert td.view(3, 2) is td
        assert td.flatten(1, 1) is td
        # start_dim > end_dim, and repeated dims including the stack dim,
        # raise as in TensorDict
        with pytest.raises(ValueError, match="greater or equal to the start dim"):
            td.flatten(1, 0)
        with pytest.raises(ValueError, match="not a permutation"):
            self._shape_stack(0).permute(0, 0)
        # squeeze and unsqueeze out of range, as in TensorDict
        with pytest.raises(IndexError, match="Incompatible dim"):
            td.squeeze(5)
        with pytest.raises(RuntimeError, match="unsqueezing is allowed"):
            td.unsqueeze(5)
        # unflatten with sizes that do not fit, as TensorDict.unflatten
        with pytest.raises(RuntimeError, match="don't multiply up to the size"):
            td.unflatten(0, (2, 2))
        # flatten past the batch dims raises, as before: the members have no
        # such dims
        with pytest.raises(IndexError, match="Incompatible dim"):
            td.flatten(0, 3)
        # reshape(inplace=True)
        with pytest.raises(
            NotImplementedError,
            match="reshape.inplace=True. is not supported on LazyStackedTensorDict",
        ):
            td.reshape(6, inplace=True)
        with pytest.raises(
            NotImplementedError,
            match="repeat_interleave.inplace=True. is not supported on LazyStackedTensorDict",
        ):
            td.repeat_interleave(2, 0, inplace=True)
        with pytest.raises(
            NotImplementedError,
            match="repeat_interleave.inplace=True. is not supported on LazyStackedTensorDict",
        ):
            td.repeat_interleave(2, inplace=True)

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize("method", ["reshape", "view"])
    @pytest.mark.parametrize(
        "shape", [(6, 0), (1, 0), (0,), (3, 0, 1), (0, 3), (0, 1, 3), (2, 0, 2)]
    )
    def test_reshape_view_lazy_zero_size_dim_explicit(self, stack_dim, method, shape):
        # Explicit sizes give torch's shape and keep the keys, as -1 does
        td = LazyStackedTensorDict(
            *[
                TensorDict({"a": torch.zeros(0, 4), "n": {"b": torch.zeros(0)}}, [0])
                for _ in range(3)
            ],
            stack_dim=stack_dim,
        )
        expected = torch.zeros(td.batch_size).reshape(shape).shape
        out = getattr(td, method)(shape)
        assert out.batch_size == expected
        assert out["a"].shape == (*expected, 4)
        assert out["n", "b"].shape == expected
        assert not out.is_locked
        assert not td.is_locked
        assert getattr(td.lock_(), method)(shape).is_locked

    @pytest.mark.parametrize("method", ["reshape", "view"])
    @pytest.mark.parametrize(
        "stack_dim,shape", [(0, (1, 3, 0)), (0, (3, 1, 0)), (1, (0, 1, 3))]
    )
    def test_reshape_view_lazy_zero_size_dim_regroup(self, method, stack_dim, shape):
        # Shapes the regrouping gets right keep a lazy stack of the members,
        # with their ragged leaves and exclusive keys
        td = LazyStackedTensorDict(
            *[
                TensorDict({"a": torch.zeros(0, i + 1), f"e{i}": torch.zeros(0)}, [0])
                for i in range(3)
            ],
            stack_dim=stack_dim,
        )
        out = getattr(td, method)(shape)
        assert isinstance(out, LazyStackedTensorDict)
        assert out.batch_size == shape

        def member_keys(td):
            if isinstance(td, LazyStackedTensorDict):
                return set().union(*map(member_keys, td.tensordicts))
            return set(td.keys())

        assert member_keys(out) == {"a", "e0", "e1", "e2"}
        if method == "view":
            out.set("new", torch.zeros(shape))
            assert "new" in td.keys()

    @pytest.mark.parametrize("device", get_available_devices())
    def test_stack(self, device):
        torch.manual_seed(1)
        tds_list = [TensorDict(source={}, batch_size=(4, 5)) for _ in range(3)]
        tds = LazyStackedTensorDict.lazy_stack(tds_list, 0)
        assert tds[0] is tds_list[0]

        td = TensorDict(
            source={"a": torch.randn(4, 5, 3, device=device)}, batch_size=(4, 5)
        )
        td_list = list(td)
        td_reconstruct = stack_td(td_list, 0)
        assert td_reconstruct.batch_size == td.batch_size
        assert (td_reconstruct == td).all()

    def test_stack_apply(self):
        td0 = TensorDict(
            {
                ("a", "b", "c"): torch.ones(3, 4),
                ("a", "b", "d"): torch.ones(3, 4),
                "common": torch.ones(3),
            },
            [3],
        )
        td1 = TensorDict(
            {
                ("a", "b", "c"): torch.ones(3, 5) * 2,
                "common": torch.ones(3) * 2,
            },
            [3],
        )
        td = TensorDict(
            {"parent": LazyStackedTensorDict.lazy_stack([td0, td1], 0)}, [2]
        )
        td2 = td.clone()
        tdapply = td.apply(lambda x, y: x + y, td2)
        assert isinstance(tdapply["parent", "a", "b"], LazyStackedTensorDict)
        assert (tdapply["parent", "a", "b"][0]["c"] == 2).all()
        assert (tdapply["parent", "a", "b"][1]["c"] == 4).all()
        assert (tdapply["parent", "a", "b"][0]["d"] == 2).all()

    @pytest.mark.parametrize("batch_size", [(), (32,), (32, 4)])
    def test_stack_hetero(self, batch_size):
        obs = self.nested_lazy_het_td(batch_size)

        obs2 = obs.clone()
        obs2.apply_(lambda x: x + 1)

        obs_stack = LazyStackedTensorDict.lazy_stack([obs, obs2])
        obs_stack_resolved = self.dense_stack_tds_v2([obs, obs2], stack_dim=0)

        assert isinstance(obs_stack, LazyStackedTensorDict) and obs_stack.stack_dim == 0
        assert isinstance(obs_stack_resolved, TensorDict)

        assert obs_stack.batch_size == (2, *batch_size)
        assert obs_stack_resolved.batch_size == obs_stack.batch_size

        assert obs_stack["lazy"].shape == (2, *batch_size, 3)
        assert obs_stack_resolved["lazy"].batch_size == obs_stack["lazy"].batch_size

        assert obs_stack["lazy"].stack_dim == 0
        assert (
            obs_stack_resolved["lazy"].stack_dim
            == len(obs_stack_resolved["lazy"].batch_size) - 1
        )
        for stack in [obs_stack_resolved, obs_stack]:
            for index in range(2):
                assert (stack[index]["dense"] == index).all()
                assert (stack["dense"][index] == index).all()
                assert (stack["lazy"][index]["shared"] == index).all()
                assert (stack[index]["lazy"]["shared"] == index).all()
                assert (stack["lazy"]["shared"][index] == index).all()
                assert (
                    stack["lazy"][index][..., 0]["individual_0_tensor"] == index
                ).all()
                assert (
                    stack[index]["lazy"][..., 0]["individual_0_tensor"] == index
                ).all()
                assert (
                    stack["lazy"][..., 0]["individual_0_tensor"][index] == index
                ).all()
                assert (
                    stack["lazy"][..., 0][index]["individual_0_tensor"] == index
                ).all()

    def test_stack_keys(self):
        td1 = TensorDict(source={"a": torch.randn(3)}, batch_size=[])
        td2 = TensorDict(
            source={
                "a": torch.randn(3),
                "b": torch.randn(3),
                "c": torch.randn(4),
                "d": torch.randn(5),
            },
            batch_size=[],
        )
        td = LazyStackedTensorDict.maybe_dense_stack([td1, td2], 0)
        assert "a" in td.keys()
        assert "b" not in td.keys()
        assert "b" in td[1].keys()
        td.set("b", torch.randn(2, 10), inplace=False)  # overwrites
        with pytest.raises(KeyError):
            td.set_("c", torch.randn(2, 10))  # overwrites
        td.set_("b", torch.randn(2, 10))  # b has been set before

        td1.set("c", torch.randn(4))
        td[
            "c"
        ]  # we must first query that key for the stacked tensordict to update the list
        assert "c" in td.keys(), list(td.keys())  # now all tds have the key c
        td.get("c")

        td1.set("d", torch.randn(6))
        with pytest.raises(RuntimeError):
            td.get("d")

        td["e"] = torch.randn(2, 4)
        assert "e" in td.keys()  # now all tds have the key c
        td.get("e")

    def test_stack_keys_order(self):
        # The keys follow the insertion order of the first tensordict, as for a
        # dense tensordict, whatever the order in the other tensordicts.
        td0 = TensorDict(x=0.0, R=1.0, n=TensorDict(b=2.0, a=3.0))
        td1 = TensorDict(R=1.0, x=0.0, n=TensorDict(a=3.0, b=2.0))
        td = lazy_stack([td0, td1])
        for args in ((), (False, True), (True,), (True, True)):
            assert list(td.keys(*args)) == list(td0.keys(*args))
            assert [key for key, _ in td.items(*args)] == [
                key for key, _ in td0.items(*args)
            ]
        assert list(td.flatten_keys().keys()) == ["x", "R", "n.b", "n.a"]
        # values() follows the same order, so it can be zipped with keys()
        for key, value in zip(td.keys(True, True), td.values(True, True)):
            assert (value == td.get(key)).all()

    @pytest.mark.parametrize("unsqueeze_dim", [0, 1, -1, -2])
    def test_stack_unsqueeze(self, unsqueeze_dim):
        td = TensorDict({("a", "b"): torch.ones(3, 4, 5)}, [3, 4])
        td_stack = LazyStackedTensorDict.lazy_stack(td.unbind(1), 1)
        td_unsqueeze = td.unsqueeze(unsqueeze_dim)
        td_stack_unsqueeze = td_stack.unsqueeze(unsqueeze_dim)
        assert isinstance(td_stack_unsqueeze, LazyStackedTensorDict)
        for key in td_unsqueeze.keys(True, True):
            assert td_unsqueeze.get(key).shape == td_stack_unsqueeze.get(key).shape

    @pytest.mark.parametrize("stack_dim", [0, 1, -1])
    def test_stack_update_heter_stacked_td(self, stack_dim):
        td1 = TensorDict({"a": torch.randn(3, 4)}, [3])
        td2 = TensorDict({"a": torch.randn(3, 5)}, [3])
        td_a = LazyStackedTensorDict.lazy_stack([td1, td2], stack_dim)
        td_b = td_a.clone()
        td_a.update(td_b)
        with pytest.raises(
            RuntimeError,
            match="Failed to stack tensors within a tensordict",
        ):
            td_a.update(td_b.to_tensordict(retain_none=True))
        td_a.update_(td_b)
        with pytest.raises(
            RuntimeError,
            match="Failed to stack tensors within a tensordict",
        ):
            td_a.update_(td_b.to_tensordict(retain_none=True))

    def test_stack_with_heterogeneous_stacks(self):
        # tests that we can stack several stacks in a dense manner
        def make_tds():
            td0 = TensorDict(
                {
                    "a": torch.zeros(3),
                    "b": torch.zeros(4),
                    "c": {"d": 0, "e": "a string!"},
                    "f": "another string",
                },
                [],
            )
            # we intentionally swap the order of the keys to make sure that the comparison is robust to that
            td1 = TensorDict(
                {
                    "b": torch.zeros(5),
                    "c": {"d": 0, "e": "a string!"},
                    "f": "another string",
                    "a": torch.zeros(3),
                },
                [],
            )
            td_a = TensorDict.maybe_dense_stack([td0, td1])
            td_b = TensorDict.maybe_dense_stack([td0, td1]).clone()
            td = TensorDict.maybe_dense_stack([td_a, td_b])
            return (td, td_a, td_b, td0, td1)

        td, td_a, td_b, td0, td1 = make_tds()
        assert isinstance(td, LazyStackedTensorDict)
        assert isinstance(td.tensordicts[0], TensorDict)
        assert isinstance(td.tensordicts[1], TensorDict)
        # If we remove the "a" key from one of the tds, the resulting element of the stack cannot be dense
        td, td_a, td_b, td0, td1 = make_tds()
        del td_a["a"]
        td = TensorDict.maybe_dense_stack([td_a, td_b])
        assert isinstance(td, LazyStackedTensorDict)
        assert isinstance(td.tensordicts[0], LazyStackedTensorDict)
        assert isinstance(td.tensordicts[1], LazyStackedTensorDict)

        td, td_a, td_b, td0, td1 = make_tds()
        del td0["a"]
        td = TensorDict.maybe_dense_stack([td_a, td_b])
        assert isinstance(td, LazyStackedTensorDict)
        assert isinstance(td.tensordicts[0], LazyStackedTensorDict)
        assert isinstance(td.tensordicts[1], LazyStackedTensorDict)

        # this isn't true if we remove ("c", "d") on one td
        td, td_a, td_b, td0, td1 = make_tds()
        del td0["c", "d"]
        assert isinstance(td, LazyStackedTensorDict)
        assert isinstance(td.tensordicts[0], TensorDict)
        assert isinstance(td.tensordicts[1], TensorDict)

    @pytest.mark.parametrize(
        "stack_order", [[0, 1, 2], [2, 1, 0], [1, 2, 0], [1, 0, 2], [2, 0, 1]]
    )
    def test_stack_with_homogeneous_stack(self, stack_order):
        # tests the condition where all(
        #                 isinstance(_tensordict, LazyStackedTensorDict)
        #                 for _tensordict in list_of_tensordicts
        #             ):
        data = TensorDict(
            {
                ("level0", "level1", "level2", "entry"): torch.arange(60).reshape(
                    3, 4, 5
                )
            },
            [3, 4, 5],
        )
        stacked_data = data.clone()
        stacked_data["level0", "level1"] = LazyStackedTensorDict(
            *stacked_data["level0", "level1"].unbind(stack_order[0]),
            stack_dim=stack_order[0],
        )
        stacked_data["level0"] = LazyStackedTensorDict(
            *stacked_data["level0"].unbind(stack_order[1]), stack_dim=stack_order[1]
        )
        stacked_data = stacked_data.unbind(stack_order[2])
        stacked_data = torch.stack(stacked_data, stack_order[2])
        assert stacked_data.batch_size == data.batch_size
        assert (stacked_data == data).all()

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("stack_dim", [0, 1, 2])
    def test_stacked_indexing(self, device, stack_dim):
        tensordict = TensorDict(
            {"a": torch.randn(3, 4, 5), "b": torch.randn(3, 4, 5)},
            batch_size=[3, 4, 5],
            device=device,
        )

        tds = LazyStackedTensorDict.lazy_stack(
            list(tensordict.unbind(stack_dim)), stack_dim
        )

        for item, expected_shape in (
            ((2, 2), torch.Size([5])),
            ((slice(1, 2), 2), torch.Size([1, 5])),
            ((..., 2), torch.Size([3, 4])),
        ):
            assert tds[item].batch_size == expected_shape
            assert (tds[item].get("a") == tds.get("a")[item]).all()
            assert (tds[item].get("a") == tensordict[item].get("a")).all()

    @pytest.mark.parametrize("device", get_available_devices())
    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_stacked_td(self, stack_dim, device):
        tensordicts = [
            TensorDict(
                batch_size=[11, 12],
                source={
                    "key1": torch.randn(11, 12, 5, device=device),
                    "key2": torch.zeros(
                        11, 12, 50, device=device, dtype=torch.bool
                    ).bernoulli_(),
                },
            )
            for _ in range(10)
        ]

        tensordicts0 = tensordicts[0]
        tensordicts1 = tensordicts[1]
        tensordicts2 = tensordicts[2]
        tensordicts3 = tensordicts[3]
        sub_td = LazyStackedTensorDict(*tensordicts, stack_dim=stack_dim)

        std_bis = stack_td(tensordicts, dim=stack_dim)
        assert (sub_td == std_bis).all()

        item = (*[slice(None) for _ in range(stack_dim)], 0)
        tensordicts0.zero_()
        assert (sub_td[item].get("key1") == sub_td.get("key1")[item]).all()
        assert (
            sub_td.contiguous()[item].get("key1")
            == sub_td.contiguous().get("key1")[item]
        ).all()
        assert (sub_td.contiguous().get("key1")[item] == 0).all()

        item = (*[slice(None) for _ in range(stack_dim)], 1)
        std2 = sub_td[:5]
        tensordicts1.zero_()
        assert (std2[item].get("key1") == std2.get("key1")[item]).all()
        assert (
            std2.contiguous()[item].get("key1") == std2.contiguous().get("key1")[item]
        ).all()
        assert (std2.contiguous().get("key1")[item] == 0).all()

        std3 = sub_td[:5, :, :5]
        tensordicts2.zero_()
        item = (*[slice(None) for _ in range(stack_dim)], 2)
        assert (std3[item].get("key1") == std3.get("key1")[item]).all()
        assert (
            std3.contiguous()[item].get("key1") == std3.contiguous().get("key1")[item]
        ).all()
        assert (std3.contiguous().get("key1")[item] == 0).all()

        std4 = sub_td.select("key1")
        tensordicts3.zero_()
        item = (*[slice(None) for _ in range(stack_dim)], 3)
        assert (std4[item].get("key1") == std4.get("key1")[item]).all()
        assert (
            std4.contiguous()[item].get("key1") == std4.contiguous().get("key1")[item]
        ).all()
        assert (std4.contiguous().get("key1")[item] == 0).all()

        std5 = sub_td.unbind(1)[0]
        assert (std5.contiguous() == sub_td.contiguous().unbind(1)[0]).all()

    @set_list_to_stack(True)
    def test_stacked_td_nested_keys(self):
        td = LazyStackedTensorDict.lazy_stack(
            [
                TensorDict({"a": {"b": {"d": [1]}, "c": [2]}}, []),
                TensorDict({"a": {"b": {"d": [1]}, "d": [2]}}, []),
            ],
            0,
        )
        assert ("a", "b") in td.keys(True)
        assert ("a", "c") not in td.keys(True)
        assert ("a", "b", "d") in td.keys(True)
        td["a", "c"] = [[2], [3]]
        assert ("a", "c") in td.keys(True)

        keys, items = zip(*td.items(True))
        assert ("a", "b") in keys
        assert ("a", "c") in keys
        assert ("a", "d") not in keys

        td["a", "c"] = td["a", "c"] + 1
        assert (td["a", "c"] == torch.tensor([[3], [4]], device=td.device)).all()

    @pytest.mark.parametrize("strict_shape", [False, True])
    def test_stack_member_checks_match_properties(self, strict_shape, tmp_path):
        # #3574: a stack reads the batch size and the device of a member that
        # is a TensorDict from its attributes. The batch size, the device and
        # the errors are those that the batch_size and device properties of
        # the members give, wherever the members of another type are.
        def member(batch_size=(3,), cls=TensorDict, **kwargs):
            return cls(a=torch.zeros(*batch_size, 2), batch_size=batch_size, **kwargs)

        tensordicts = [
            member(),
            member(device="cpu"),
            member((4,)),
            member((3, 4)),
            member(()),
            member(names=["x"]),
            member().lock_(),
            member().share_memory_(),
            member().memmap_(tmp_path / "memmap"),
            member((2, 3))[0],
        ]
        assert all(type(td) is TensorDict for td in tensordicts)
        others = [
            member(cls=_TensorDictSubclass3574),
            member(cls=_CpuTensorDict3574),
            member((2, 3))._get_sub_tensordict(0),
            lazy_stack([member(()) for _ in range(3)]),
            _Pair(x=torch.zeros(3), y=torch.zeros(3), batch_size=[3]),
            TensorDictParams(member()),
        ]
        if _has_h5py:
            others.append(
                PersistentTensorDict.from_dict(member(), filename=tmp_path / "td.h5")
            )
        assert not any(type(td) is TensorDict for td in others)
        not_tensordicts = [torch.zeros(3), {"a": torch.zeros(3, 2)}, None]

        def reference(members):
            batch_size, device = members[0].batch_size, members[0].device
            for td in members[1:]:
                if not is_tensor_collection(td):
                    return TypeError, (
                        "Expected all inputs to be TensorDictBase instances but got "
                        f"{type(td)} instead."
                    )
                if td.device != device:
                    return RuntimeError, f"devices differ, got {device} and {td.device}"
                bs = td.batch_size
                if bs != batch_size:
                    if strict_shape or len(bs) != len(batch_size):
                        return RuntimeError, (
                            "batch sizes in tensordicts differs, LazyStackedTensorDict "
                            f"cannot be created. Got td[0].batch_size={batch_size} "
                            f"and td[i].batch_size={bs}. If the length match and you "
                            "wish to stack these tensordicts, set strict_shape to False."
                        )
                    batch_size = torch.Size(
                        [s if s == o else -1 for s, o in zip(batch_size, bs)]
                    )
            return torch.Size([len(members), *batch_size]), device

        def outcome(members):
            try:
                stack = LazyStackedTensorDict(*members, strict_shape=strict_shape)
            except (TypeError, RuntimeError) as err:
                return type(err), str(err)
            return stack.batch_size, stack.device

        try:
            collections = tensordicts + others
            everything = collections + not_tensordicts
            for first in collections:
                for second in everything:
                    for third in everything:
                        members = [first, second, third]
                        assert outcome(members) == reference(members), [
                            type(td).__name__ for td in members
                        ]
        finally:
            if _has_h5py:
                others[-1].close()

    def test_stack_member_checks_without_calls(self):
        # #3574: building a stack of TensorDicts does not call
        # is_tensor_collection for each member
        tds = [TensorDict(a=torch.zeros(3), batch_size=[3]) for _ in range(8)]
        with mock.patch(
            "tensordict._lazy.is_tensor_collection", side_effect=is_tensor_collection
        ) as check:
            assert LazyStackedTensorDict(*tds).batch_size == (8, 3)
            assert lazy_stack(tds, 1).batch_size == (3, 8)
            assert check.call_count == 0
            # a member of another type is checked as before
            tds[3] = _TensorDictSubclass3574(a=torch.zeros(3), batch_size=[3])
            assert LazyStackedTensorDict(*tds).batch_size == (8, 3)
            assert check.call_count == 1
            # and so is every member while torch.compile traces the call
            check.reset_mock()
            with mock.patch("tensordict._lazy.is_compiling", return_value=True):
                assert LazyStackedTensorDict(*tds).batch_size == (8, 3)
            assert check.call_count == 7

    def test_strict_shape(self):
        td0 = TensorDict(batch_size=[3, 4])
        td1 = TensorDict(batch_size=[3, 5])
        with pytest.raises(RuntimeError, match="stacking tensordicts requires"):
            TensorDict.lazy_stack([td0, td1], strict_shape=True)
        with pytest.raises(RuntimeError, match="batch sizes in tensordicts differs"):
            LazyStackedTensorDict(*[td0, td1], strict_shape=True)
        td = LazyStackedTensorDict(td0, td1, stack_dim=1)
        assert td.shape == torch.Size([3, 2, -1])
        assert td[0].shape == torch.Size([2, -1])
        assert td[:, :, 0].shape == torch.Size([3, 2])
        assert td[:, :, :2].shape == torch.Size([3, 2, 2])
        assert td[:, :, -2:].shape == torch.Size([3, 2, 2])
        assert td[:, 0, :].shape == torch.Size([3, 4])

    def test_unbind_lazystack(self):
        td0 = TensorDict(
            {
                "a": {"b": torch.randn(3, 4), "d": torch.randn(3, 4)},
                "c": torch.randn(3, 4),
            },
            [3, 4],
        )
        td = LazyStackedTensorDict.lazy_stack([td0, td0, td0], 1)

        assert all(_td is td0 for _td in td.unbind(1))

    def test_update_with_lazy(self):
        td0 = TensorDict(
            {
                ("a", "b", "c"): torch.ones(3, 4),
                ("a", "b", "d"): torch.ones(3, 4),
                "common": torch.ones(3),
            },
            [3],
        )
        td1 = TensorDict(
            {
                ("a", "b", "c"): torch.ones(3, 5) * 2,
                "common": torch.ones(3) * 2,
            },
            [3],
        )
        td = TensorDict(
            {"parent": LazyStackedTensorDict.lazy_stack([td0, td1], 0)}, [2]
        )

        td_void = TensorDict(
            {
                ("parent", "a", "b", "c"): torch.zeros(2, 3, 4),
                ("parent", "a", "b", "e"): torch.zeros(2, 3, 4),
                ("parent", "a", "b", "d"): torch.zeros(2, 3, 5),
            },
            [2],
        )
        td_void.update(td)
        assert type(td_void.get("parent")) is LazyStackedTensorDict
        assert type(td_void.get(("parent", "a"))) is LazyStackedTensorDict
        assert type(td_void.get(("parent", "a", "b"))) is LazyStackedTensorDict
        assert (td_void.get(("parent", "a", "b"))[0].get("c") == 1).all()
        assert (td_void.get(("parent", "a", "b"))[1].get("c") == 2).all()
        assert (td_void.get(("parent", "a", "b"))[0].get("d") == 1).all()
        assert (td_void.get(("parent", "a", "b"))[1].get("d") == 0).all()  # unaffected
        assert (td_void.get(("parent", "a", "b")).get("e") == 0).all()  # unaffected

    @pytest.mark.parametrize("non_tensor", [False, True])
    def test_update__heterogeneous_nested_lazy(self, non_tensor):
        # update_ must not stack the leaves of a nested lazy stack: here they
        # have different shapes and cannot be stacked.
        members = [
            TensorDict(obs=torch.zeros(2, 8), batch_size=[2]),
            TensorDict(obs=torch.zeros(2, 0), batch_size=[2]),
        ]
        if non_tensor:
            for i, member in enumerate(members):
                member.set_non_tensor("s", f"old{i}")
        td = TensorDict(nested=lazy_stack(members), a=torch.zeros(2), batch_size=[2])
        source = td.clone()
        source.apply_(lambda x: x.fill_(1))
        if non_tensor:
            for member in source.get("nested").tensordicts:
                member.set_non_tensor("s", "new")
        td.update_(source)
        assert (td.get("a") == 1).all()
        for member in td.get("nested").tensordicts:
            assert (member.get("obs") == 1).all()
            if non_tensor:
                assert member.get_non_tensor("s") == "new"

    @staticmethod
    def _update_source_members(nested, leaf=lambda tensor: tensor):
        def member(i):
            td = TensorDict(
                a=leaf(torch.full((3, 2), float(i))),
                b=leaf(torch.full((3,), float(i))),
                batch_size=[3],
            )
            if nested:
                td["n"] = TensorDict(
                    c=leaf(torch.full((3, 4), float(i))), batch_size=[3]
                )
            return td

        return [member(i) for i in range(1, 5)]

    @pytest.mark.parametrize(
        "leaf",
        [
            lambda tensor: tensor,
            functools.partial(torch.nn.Parameter, requires_grad=False),
            MemoryMappedTensor.from_tensor,
        ],
        ids=["tensor", "parameter", "memmap"],
    )
    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("op", ["update_", "copy_"])
    def test_update__dense_from_lazy_no_stack(self, op, nested, leaf):
        # #3593: update_ and copy_ from a lazy stack first stacked every leaf
        # of the stack into a temporary tensor that they did not use
        members = self._update_source_members(nested, leaf)
        source = lazy_stack(members)
        expected = torch.stack(members)
        dest = expected.clone().zero_()
        stack = torch.stack
        calls = []

        def counting_stack(tensors, *args, **kwargs):
            calls.append(len(tensors))
            return stack(tensors, *args, **kwargs)

        with mock.patch.object(torch, "stack", counting_stack):
            assert getattr(dest, op)(source) is dest
        assert calls == []
        assert sorted(dest.keys(True, True), key=str) == sorted(
            expected.keys(True, True), key=str
        )
        assert (dest == expected).all()

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("op", ["update_", "copy_"])
    def test_update__dense_from_typed_over_lazy(self, op, nested):
        # #3593: a TypedTensorDict over a lazy stack, also one that a
        # tensordict holds, still writes every leaf (#2774)
        class TypedAB(TypedTensorDict):
            a: torch.Tensor
            b: torch.Tensor

        members = self._update_source_members(False)
        expected = torch.stack(members)
        source = TypedAB.from_tensordict(lazy_stack(members))
        if nested:
            expected = TensorDict(n=expected, batch_size=[4])
            source = TensorDict(n=source, batch_size=[4])
        dest = expected.clone().zero_()
        assert getattr(dest, op)(source) is dest
        assert (dest == expected).all()

    def test_update__dense_from_lazy_exclusive_key(self):
        # #3593: a key that only some members of the source hold is written
        # at those members, and the keys that every member holds at all
        members = self._update_source_members(False)
        expected = torch.stack(members)
        members[1]["only"] = torch.ones(3)
        dest = expected.clone().zero_()
        dest["only"] = torch.zeros(4, 3)
        assert dest.update_(lazy_stack(members)) is dest
        assert (dest.exclude("only") == expected).all()
        assert (dest["only"][1] == 1).all()
        assert (dest["only"][[0, 2, 3]] == 0).all()

    def test_has_typed_tensordict_lazy_stack(self):
        # #3593: _has_typed_tensordict reads only the entries of a lazy stack
        # that are not tensors of one shape and dtype. It gives the answer of
        # the walk of values() that it replaced.
        def reference(td):
            while is_tensorclass(td):
                td = td._tensordict
            if isinstance(td, TypedTensorDict):
                return True
            if td._reads_return_copies:
                return False
            return any(
                reference(value)
                for value in td.values()
                if is_tensor_collection(value) and not is_non_tensor(value)
            )

        def outcome(fn, td):
            try:
                return fn(td)
            except Exception as err:
                return type(err), str(err)

        class TypedA(TypedTensorDict):
            a: torch.Tensor

        def plain(i=0, shape=(3,)):
            return TensorDict(a=torch.full(shape, float(i)), batch_size=shape[:1])

        def typed(i=0):
            return TypedA.from_tensordict(plain(i))

        def stack(make, **kwargs):
            return lazy_stack([make(i, **kwargs) for i in range(2)])

        def holding(make):
            return lambda i: TensorDict(a=torch.zeros(3), n=make(i), batch_size=[3])

        sources = {
            "plain members": stack(plain),
            "nested members": stack(holding(plain)),
            "typed members": stack(typed),
            "members holding typed": stack(holding(typed)),
            "members holding typed, twice": stack(holding(holding(typed))),
            "members holding typed over lazy": stack(
                lambda i: TensorDict(
                    n=TypedA.from_tensordict(stack(plain)), batch_size=[2]
                )
            ),
            "typed over lazy": TypedA.from_tensordict(stack(plain)),
            "holding typed over lazy": TensorDict(
                n=TypedA.from_tensordict(stack(plain)), batch_size=[2]
            ),
            "tensorclass members": stack(
                lambda i: _NestedGetTC(a=torch.zeros(3), batch_size=[3])
            ),
            "tensorclass holding typed": stack(
                lambda i: _NestedGetTC(a=typed(i), batch_size=[3])
            ),
            "lazy stack of lazy stacks": lazy_stack([stack(plain), stack(plain)]),
            "lazy stack of lazy stacks of typed": lazy_stack(
                [stack(holding(typed)), stack(holding(typed))]
            ),
            "exclusive typed": lazy_stack(
                [plain(), TensorDict(a=torch.zeros(3), n=typed(), batch_size=[3])]
            ),
            "non-tensor": stack(
                lambda i: plain(i).set_non_tensor("s", f"s{i}"),
            ),
            "parameters": stack(
                lambda i: TensorDict(a=torch.nn.Parameter(torch.zeros(3)))
            ),
            "memory-mapped": stack(
                lambda i: TensorDict(a=MemoryMappedTensor.from_tensor(torch.zeros(3)))
            ),
            "tensor subclass": stack(
                lambda i: TensorDict(a=torch.zeros(3).as_subclass(_SubTensor))
            ),
            "dtypes": lazy_stack([plain(), plain().int()]),
            "sparse": stack(lambda i: TensorDict(a=torch.zeros(3, 3).to_sparse())),
            "no leaf": lazy_stack([TensorDict(batch_size=[3]) for _ in range(2)]),
        }
        answers = {}
        for name, source in sources.items():
            answers[name] = outcome(_has_typed_tensordict, source)
            assert answers[name] == outcome(reference, source), name
        # the members of a lazy stack are not searched, only their stack
        assert not answers["typed members"] and not answers["members holding typed"]
        assert answers["typed over lazy"] and answers["holding typed over lazy"]

    def test_has_typed_tensordict_lazy_stack_stacks(self):
        # #3593: _has_typed_tensordict skips a key of a lazy stack only where
        # torch.stack of its leaves is sure to return a tensor, without an
        # error or a warning. It stacks the leaves of any other key, as before.
        def stack_calls(tensors, stack_dim=0):
            source = lazy_stack([TensorDict(a=tensor) for tensor in tensors])
            source.stack_dim = stack_dim
            stack = torch.stack
            calls = []

            def counting_stack(*args, **kwargs):
                calls.append(args)
                return stack(*args, **kwargs)

            with (
                mock.patch.object(torch, "stack", counting_stack),
                warnings.catch_warnings(),
            ):
                warnings.simplefilter("ignore")
                try:
                    assert not _has_typed_tensordict(source)
                except (RuntimeError, IndexError):
                    # torch.stack rejects some of the leaves that are stacked
                    assert calls
            return len(calls)

        a = torch.zeros(3, 2)
        skipped = {
            "tensors": [a, a + 1],
            "one tensor": [a],
            "no dim": [torch.zeros(()), torch.ones(())],
            "no element": [torch.zeros(3, 0), torch.zeros(3, 0)],
            "integers": [a.int(), a.int() + 1],
            "booleans": [a.bool(), a.bool()],
            "complex": [a.cfloat(), a.cfloat().conj()],
            "parameters": [torch.nn.Parameter(a), torch.nn.Parameter(a + 1)],
            "memory-mapped": [MemoryMappedTensor.from_tensor(a) for _ in range(2)],
            "classes": [a, torch.nn.Parameter(a), MemoryMappedTensor.from_tensor(a)],
            "requires grad": [a.clone().requires_grad_(), a],
            "expanded": [torch.zeros(1, 2).expand(3, 2), a],
            "meta": [torch.zeros(3, 2, device="meta") for _ in range(2)],
        }
        for name, tensors in skipped.items():
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                assert type(torch.stack(tensors)) is torch.Tensor, name
            assert stack_calls(tensors) == 0, name
        read = {
            "shapes": [a, torch.zeros(3, 1)],
            "dtypes": [a, a.int()],
            "dtypes that torch does not promote": [a.to(torch.uint16), a.long()],
            "another dtype": [torch.ones(3, 2, dtype=torch.float8_e5m2)] * 2,
            "devices": [a, torch.zeros(3, 2, device="meta")],
            "sparse": [a.to_sparse(), a.to_sparse()],
            "sparse and dense": [a, a.to_sparse()],
            "nested": [torch.nested.nested_tensor([torch.zeros(2), torch.zeros(3)])]
            * 2,
            "nested and dense": [a, torch.nested.nested_tensor([a[0], a[1], a[2]])],
            "tensor subclass": [a, a.as_subclass(_SubTensor)],
        }
        for name, tensors in read.items():
            assert stack_calls(tensors) == 1, name
        # a stack dim that torch.stack rejects
        assert stack_calls([a, a], stack_dim=3) == 1
        assert stack_calls([a, a], stack_dim=-4) == 1
        # leaves that outlived a torch.func transform, which torch.stack rejects
        leaked = []
        torch.vmap(lambda x: leaked.append(x) or x)(a)
        torch.vmap(torch.func.grad(lambda x: leaked.append(x) or x.sum()))(a)
        for tensor in leaked:
            assert stack_calls([a[0], tensor]) == 1

        # a torch.compile region keeps the walk, also in a frame that Dynamo
        # runs eagerly: there, the callback of Dynamo is set
        with mock.patch.dict(
            _has_typed_tensordict.__globals__, _get_eval_frame_callback=lambda: True
        ):
            assert stack_calls([a, a + 1]) == 1

        # torch.jit.trace keeps the walk: it records the stack, as before
        with mock.patch.dict(
            _has_typed_tensordict.__globals__, _is_jit_tracing=lambda: True
        ):
            assert stack_calls([a, a + 1]) == 1

        # autocast keeps the walk: there, torch.stack rejects float16 leaves
        # of one shape and device
        with torch.autocast("cpu"):
            assert stack_calls([a.half(), a.half() + 1]) == 1

        # the torch function and dispatch modes keep the walk: they see the
        # stack, or change what it does
        class FunctionMode(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                return func(*args, **(kwargs or {}))

        class DispatchMode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                return func(*args, **(kwargs or {}))

        with FunctionMode():
            assert stack_calls([a, a + 1]) == 1
        with DispatchMode():
            assert stack_calls([a, a + 1]) == 1
        # a default device is a torch function mode
        with torch.device("cpu"):
            assert stack_calls([a, a + 1]) == 1
        assert stack_calls([a, a + 1]) == 0

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_update__keys_to_update_nested_lazy(self, stack_dim):
        # #2780: update_ with keys_to_update writes the members of a lazy stack
        # that self holds, as without keys_to_update, also for a key that names
        # a tensordict, and raises before it writes for a key that self lacks
        class MC(TensorClass):
            x: torch.Tensor

        def holder(cls=TensorDict):
            # a lazy stack of batch size [2, 3]
            size = (2, 3)[1 - stack_dim]
            members = [
                cls(x=torch.zeros(size, 4), batch_size=[size])
                for _ in range((2, 3)[stack_dim])
            ]
            return TensorDict(
                a=torch.zeros(2, 3), n=lazy_stack(members, stack_dim), batch_size=[2, 3]
            )

        def deep():
            return TensorDict(b=torch.zeros(2, 3), m=holder(), batch_size=[2, 3])

        for make, key in (
            (holder, ("n", "x")),
            (holder, "n"),
            (lambda: holder(MC), ("n", "x")),
            (lambda: lazy_stack([holder(), holder()]), ("n", "x")),
            (deep, ("m", "n", "x")),
            (deep, "m"),
        ):
            td = make()
            expected = td.to_tensordict()
            source = expected + 1
            assert td.update_(source, keys_to_update=[key]) is td
            expected.update_(source, keys_to_update=[key])
            assert (expected.get(key) == 1).all()
            torch.testing.assert_close(td.to_tensordict(), expected)
            source.get(key).zero_()
            prefix = (key,) if isinstance(key, str) else key[:-1]
            source.set(prefix + ("y",), torch.zeros(source.batch_size))
            with pytest.raises(KeyError, match="not found in the dest"):
                td.update_(source, keys_to_update=[prefix])
            torch.testing.assert_close(td.to_tensordict(), expected)

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_update__dense_source_nested_lazy(self, stack_dim):
        # #2775: update_ and copy_ from a dense tensordict write the members of
        # a lazy stack that self holds, also in a lazy stack of such members,
        # and a lazy stack of tensorclasses
        class MC(TensorClass):
            x: torch.Tensor

        def holder(cls=TensorDict):
            # a lazy stack of batch size [2, 3]
            size = (2, 3)[1 - stack_dim]
            members = [
                cls(x=torch.zeros(size, 4), batch_size=[size])
                for _ in range((2, 3)[stack_dim])
            ]
            return TensorDict(
                a=torch.zeros(2, 3), n=lazy_stack(members, stack_dim), batch_size=[2, 3]
            )

        for td in (holder(), lazy_stack([holder(), holder()]), holder(MC)):
            source = td.to_tensordict() + 1
            assert td.update_(source) is td
            assert (td.to_tensordict() == 1).all()
            source["n", "x"] += 1
            assert td.copy_(source) is td
            assert (td["a"] == 1).all()
            assert (td["n", "x"] == 2).all()
            # an input without the other entries
            assert td.update_(source.select(("n", "x")) + 1) is td
            assert (td["a"] == 1).all()
            assert (td["n", "x"] == 3).all()

    @pytest.mark.parametrize("op", ["update_", "copy_"])
    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize("both", [False, True])
    def test_update__nested_lazy_at_other_depth(self, op, stack_dim, both):
        # #4091: self stacks the entry "n", and the source stacks ("n", "m"),
        # or both: then self lists ("n", "0", "m", "x"), and the source
        # ("n", "0", "m", "0", "x")
        def make(value, *lazy_dims):
            td = TensorDict(
                y=torch.full((2, 3), value),
                n=TensorDict(
                    m=TensorDict(x=torch.full((2, 3, 4), value), batch_size=[2, 3]),
                    batch_size=[2, 3],
                ),
                batch_size=[2, 3],
            )
            for key, dim in lazy_dims:
                td[key] = lazy_stack(list(td[key].unbind(dim)), dim)
            return td

        td = make(0.0, ("n", stack_dim))
        if both:
            # each member of "n" stacks its "m" along the other dim
            source = make(1.0, (("n", "m"), 1 - stack_dim), ("n", stack_dim))
        else:
            source = make(1.0, (("n", "m"), stack_dim))
        assert getattr(td, op)(source) is td
        assert (td["y"] == 1).all()
        assert (td["n", "m", "x"] == 1).all()

    @pytest.mark.parametrize("op", ["update_", "copy_"])
    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize("other_lazy", [False, True])
    def test_update__dense_source_entry_beside_lazy(self, op, stack_dim, other_lazy):
        # #4091: only self stacks the entry "p", and the source stacks "r"
        def make(value, lazy_keys):
            td = TensorDict(
                {
                    key: TensorDict(x=torch.full((2, 3, 4), value), batch_size=[2, 3])
                    for key in ("p", "r")
                },
                batch_size=[2, 3],
            )
            for key in lazy_keys:
                td[key] = lazy_stack(list(td[key].unbind(stack_dim)), stack_dim)
            # an entry that matches in any case
            return td.set("y", torch.full((2, 3), value))

        td = make(0.0, ("p", "r") if other_lazy else ("p",))
        leaves = [member["x"] for member in td["p"].tensordicts]
        assert getattr(td, op)(make(1.0, ("r",))) is td
        assert (td.to_tensordict() == 1).all()
        # the members keep their tensors
        assert all((leaf == 1).all() for leaf in leaves)

    @pytest.mark.parametrize("op", ["update_", "copy_"])
    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_update__partial_beside_lazy(self, op, stack_dim):
        # #4091: keys that one side lacks are skipped, in an entry that both
        # sides stack and in one that only self stacks
        def lazy(**values):
            size = (2, 3)[1 - stack_dim]
            return lazy_stack(
                [
                    TensorDict(
                        {key: torch.full((size,), val) for key, val in values.items()},
                        batch_size=[size],
                    )
                    for _ in range((2, 3)[stack_dim])
                ],
                stack_dim,
            )

        td = TensorDict(
            p=lazy(x=0.0, only_self=0.0),
            r=lazy(x=0.0, only_self=0.0),
            batch_size=[2, 3],
        )
        source = TensorDict(
            p=lazy(x=1.0, only_source=1.0).to_tensordict(),
            r=lazy(x=1.0, only_source=1.0),
            batch_size=[2, 3],
        )
        assert getattr(td, op)(source) is td
        for key in ("p", "r"):
            assert set(td[key].keys()) == {"x", "only_self"}
            assert (td[key, "x"] == 1).all()
            assert (td[key, "only_self"] == 0).all()

    @pytest.mark.parametrize("op", ["update_", "copy_"])
    def test_update__entry_named_as_member_index(self, op):
        # #4091: an entry named "0" is not member 0 of a lazy stack
        def lazy(**entries):
            return lazy_stack(list(TensorDict(entries, batch_size=[2]).unbind(0)))

        def named(**entries):
            zero = TensorDict(entries, batch_size=[2])
            return TensorDict({"0": zero}, batch_size=[2])

        # the source lists ("n", "0", "z"), and holds "y" of member 0 at ("n", "y")
        td = TensorDict(
            a=torch.zeros(2),
            n=lazy(y=torch.zeros(2), only_self=torch.zeros(2)),
            batch_size=[2],
        )
        source = TensorDict(
            a=torch.ones(2),
            n=named(z=torch.ones(2)).set("y", torch.ones(2)),
            other=lazy(x=torch.ones(2)),
            batch_size=[2],
        )
        getattr(td, op)(source)
        assert (td["n", "y"] == 1).all()
        assert (td["n", "only_self"] == 0).all()
        # the source lists ("n", "0", "a"), and stacks ("n", "0", "b")
        td = TensorDict(
            a=torch.zeros(2),
            n=named(b=torch.zeros(2)).set("a", torch.zeros(2)),
            batch_size=[2],
        )
        node = named(b=torch.ones(2)).set("a", torch.ones(2))
        source = TensorDict(
            a=torch.ones(2), n=lazy_stack(list(node.unbind(0))), batch_size=[2]
        )
        getattr(td, op)(source)
        assert (td == 1).all()

    @pytest.mark.parametrize("op", ["update_", "copy_"])
    def test_update__tensor_in_place_of_lazy(self, op):
        # #4091: a tensor in place of a lazy stack of self still raises if the
        # source holds a lazy stack elsewhere
        def lazy():
            return lazy_stack([TensorDict(x=torch.zeros(())) for _ in range(2)])

        td = TensorDict(a=torch.zeros(2), n=lazy(), batch_size=[2])
        source = TensorDict(
            a=torch.ones(2), n=torch.ones(2), other=lazy(), batch_size=[2]
        )
        with pytest.raises(ValueError, match="'n' is a Tensor, not a tensordict"):
            getattr(td, op)(source)
        assert (td["a"] == 0).all()

    @pytest.mark.parametrize("op", ["update_", "copy_"])
    def test_update__lookup_through_tensor_named_as_index(self, op):
        # #4091: only one member of the source holds ("0", "x"), and its lookup
        # for member 1 of self goes through the tensor "1", which raises
        def member(**nested):
            return TensorDict({"1": torch.ones(3), **nested})

        zero = {"0": TensorDict(x=torch.ones(()))}
        td = TensorDict(a=torch.zeros(2), batch_size=[2])
        td["n"] = lazy_stack([member(**zero), member(**zero)])
        source = TensorDict(a=torch.ones(2), b=torch.ones(2), batch_size=[2])
        source["n"] = lazy_stack([member(**zero), member()])
        with pytest.raises(ValueError, match="'1' is a Tensor, not a tensordict"):
            getattr(td, op)(source)
        assert (td["a"] == 0).all()

    @pytest.mark.parametrize("op", ["update_", "copy_"])
    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize("beside", ["nothing", "tensor", "lazy", "lazy_other_dim"])
    def test_update__entry_of_some_rows(self, op, stack_dim, beside):
        # #4198: an entry that only some rows of the source have was skipped if
        # a tensor next to the rows matched, or if self held a lazy stack
        shape = [2, 3] if stack_dim == 0 else [3, 2]
        q = TensorDict(
            a=torch.zeros(*shape, 4),
            b=torch.zeros(*shape),
            n=TensorDict(c=torch.zeros(*shape), batch_size=shape),
            batch_size=shape,
        )
        td = TensorDict(q=q, batch_size=shape)
        rows = [
            TensorDict(a=torch.ones(3, 4), b=torch.ones(3), batch_size=[3]),
            TensorDict(
                b=torch.full((3,), 2.0),
                n=TensorDict(c=torch.full((3,), 2.0), batch_size=[3]),
                batch_size=[3],
            ),
        ]
        source = TensorDict(q=lazy_stack(rows, stack_dim), batch_size=shape)
        if beside == "tensor":
            td["x"] = torch.zeros(shape)
            source["x"] = torch.ones(shape)
        elif beside != "nothing":
            dim = stack_dim if beside == "lazy" else 1 - stack_dim
            entry = TensorDict(c=torch.zeros(shape), batch_size=shape)
            td["q", "x"] = lazy_stack(list(entry.unbind(dim)), dim)
        keys = ["a", "b", ("n", "c")]
        ptrs = [q[key].data_ptr() for key in keys]
        assert getattr(td, op)(source) is td
        for key, values in zip(keys, ((1, 0), (1, 2), (0, 2))):
            for i, value in enumerate(values):
                assert (td["q"][key].select(stack_dim, i) == value).all()
        assert ptrs == [td["q"][key].data_ptr() for key in keys]
        if beside == "tensor":
            assert (td["x"] == 1).all()

    def test_update__entry_of_some_rows_of_rows(self):
        # #4198: each row is a lazy stack itself, or lacks the nested tensordict
        n = TensorDict(a=torch.zeros(3, 2), b=torch.zeros(3, 2), batch_size=[3, 2])
        q = TensorDict(n=n, batch_size=[3])
        td = TensorDict(q=q, x=torch.zeros(3), batch_size=[3])
        one = torch.ones(())
        some = lazy_stack([TensorDict(a=one), TensorDict(b=one)])
        both = lazy_stack([TensorDict(b=one), TensorDict(b=one)])
        rows = [TensorDict(n=some), TensorDict(), TensorDict(n=both)]
        td.update_({"q": lazy_stack(rows), "x": torch.ones(3)})
        assert td["q", "n", "a"].tolist() == [[1, 0], [0, 0], [0, 0]]
        assert td["q", "n", "b"].tolist() == [[0, 1], [0, 0], [1, 1]]
        assert (td["x"] == 1).all()

    @pytest.mark.parametrize("view", [False, True])
    @pytest.mark.parametrize("order", ["a, z", "z, a"])
    def test_update__entry_of_some_rows_shares_memory(self, view, order):
        # #4198: where two entries of td are one tensor, the row that only some
        # rows of the source have does not change the value that was written
        t = torch.full((2,), -8.0)
        entries = {"a": t, "b": torch.zeros(2), "z": t[:] if view else t}
        if order == "z, a":
            entries = dict(reversed(entries.items()))
        q = TensorDict(entries, batch_size=[2])
        td = TensorDict(x=torch.zeros(2), q=q, batch_size=[2])
        rows = [
            TensorDict(b=torch.tensor(1.0), z=torch.tensor(2.0)),
            TensorDict(a=torch.tensor(3.0), b=torch.tensor(4.0), z=torch.tensor(5.0)),
        ]
        td.update_(TensorDict(x=torch.ones(2), q=lazy_stack(rows), batch_size=[2]))
        assert t.tolist() == [2.0, 5.0]
        assert td["q", "b"].tolist() == [1.0, 4.0]
        assert (td["x"] == 1).all()

    @pytest.mark.parametrize("params", [False, True])
    def test_update__entry_of_some_rows_shares_memory_of_member(self, params):
        # #4198: in a lazy stack td, the row that only some rows of the source
        # have is not written where an entry of another member holds its
        # memory, also of a member that update_ writes on another route
        t = torch.full((2,), -8.0)
        m0 = TensorDict(
            x=torch.zeros(2),
            q=TensorDict(a=t, b=torch.zeros(2), batch_size=[2]),
            batch_size=[2],
        )
        m1 = TensorDict(
            x=torch.zeros(2),
            q=TensorDict(a=torch.zeros(2), b=t, batch_size=[2]),
            batch_size=[2],
        )
        td = lazy_stack([m0, TensorDictParams(m1, no_convert=True) if params else m1])

        def source(k):
            rows = [
                TensorDict(b=torch.tensor(1.0 + k)),
                TensorDict(a=torch.tensor(3.0 + k), b=torch.tensor(4.0 + k)),
            ]
            return TensorDict(x=torch.ones(2), q=lazy_stack(rows), batch_size=[2])

        td.update_(lazy_stack([source(0), source(10)]))
        assert t.tolist() == [11.0, 14.0]
        assert m0["q", "b"].tolist() == [1.0, 4.0]
        assert m1["q", "a"].tolist() == [0.0, 13.0]

    def test_update__entry_of_some_rows_copies_no_entry(self):
        # #4198: the row that only some rows of the source have is written
        # without a copy of the entries that the update writes
        class Allocations(TorchDispatchMode):
            numel = 0

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                out = func(*args, **(kwargs or {}))
                if not func._schema.is_mutable and not func.is_view:
                    for leaf in torch.utils._pytree.tree_leaves(out):
                        if isinstance(leaf, torch.Tensor):
                            self.numel += leaf.numel()
                return out

        q = TensorDict(a=torch.zeros(2), b=torch.zeros(2), batch_size=[2])
        td = TensorDict(x=torch.zeros(2, 1000), q=q, batch_size=[2])
        x = td["x"]
        rows = [
            TensorDict(b=torch.tensor(1.0)),
            TensorDict(a=torch.tensor(3.0), b=torch.tensor(4.0)),
        ]
        source = TensorDict(x=torch.ones(2, 1000), q=lazy_stack(rows), batch_size=[2])
        with Allocations() as allocations:
            td.update_(source)
        assert td["q", "a"].tolist() == [0.0, 3.0]
        assert td["x"] is x and (x == 1).all()
        assert allocations.numel < 1000

    def test_update__entry_of_some_rows_shares_memory_reentrant(self):
        # #4198: a member on another route whose update_ updates another td,
        # in which two entries are one tensor, keeps the values of that td
        def update_other():
            t = torch.full((2,), -8.0)
            q = TensorDict(a=t, b=torch.zeros(2), z=t, batch_size=[2])
            other = TensorDict(x=torch.zeros(2), q=q, batch_size=[2])
            rows = [
                TensorDict(b=torch.tensor(1.0), z=torch.tensor(2.0)),
                TensorDict(
                    a=torch.tensor(3.0), b=torch.tensor(4.0), z=torch.tensor(5.0)
                ),
            ]
            source = TensorDict(x=torch.ones(2), q=lazy_stack(rows), batch_size=[2])
            other.update_(source)
            return t.tolist()

        results = []

        class Updates(TensorDict):
            def update_(self, *args, **kwargs):
                result = super().update_(*args, **kwargs)
                results.append(update_other())
                return result

        def member(cls):
            q = TensorDict(a=torch.zeros(2), b=torch.zeros(2), batch_size=[2])
            return cls(x=torch.zeros(2), q=q, batch_size=[2])

        td = lazy_stack([member(TensorDict), member(Updates)])
        rows = [
            TensorDict(b=torch.tensor(1.0)),
            TensorDict(a=torch.tensor(3.0), b=torch.tensor(4.0)),
        ]
        source = TensorDict(x=torch.ones(2), q=lazy_stack(rows), batch_size=[2])
        td.update_(lazy_stack([source, source.clone()]))
        assert results == [[2.0, 5.0]]
        assert td["q", "a"].tolist() == [[0.0, 3.0], [0.0, 3.0]]

    def test_update__entry_of_some_rows_shares_memory_two_stacks(self):
        # #4198: a member on another route whose update_ updates another lazy
        # stack, whose members share a tensor, keeps the values of that stack
        def source(k):
            rows = [
                TensorDict(b=torch.tensor(1.0 + k)),
                TensorDict(a=torch.tensor(3.0 + k), b=torch.tensor(4.0 + k)),
            ]
            return TensorDict(x=torch.ones(2), q=lazy_stack(rows), batch_size=[2])

        def member(cls=TensorDict, a=None, b=None):
            q = TensorDict(
                a=torch.zeros(2) if a is None else a,
                b=torch.zeros(2) if b is None else b,
                batch_size=[2],
            )
            return cls(x=torch.zeros(2), q=q, batch_size=[2])

        results = []

        def update_other():
            t = torch.full((2,), -8.0)
            other = lazy_stack([member(a=t), member(b=t)])
            other.update_(lazy_stack([source(0), source(10)]))
            return t.tolist()

        class Updates(TensorDict):
            def update_(self, *args, **kwargs):
                result = super().update_(*args, **kwargs)
                results.append(update_other())
                return result

        td = lazy_stack([member(), member(Updates)])
        td.update_(lazy_stack([source(0), source(20)]))
        assert results == [[11.0, 14.0]]
        assert td["q", "a"].tolist() == [[0.0, 3.0], [0.0, 23.0]]

    def test_update__entry_of_some_rows_fake(self):
        # #4198: under FakeTensorMode the row is skipped, as on main, without a
        # read of the storage of a fake tensor, whose data pointer warns
        from torch._subclasses.fake_tensor import FakeTensorMode

        data_ptr = torch.UntypedStorage.data_ptr
        read = []

        def read_data_ptr(self):
            read.append(self)
            return data_ptr(self)

        with (
            FakeTensorMode(),
            mock.patch.object(torch.UntypedStorage, "data_ptr", read_data_ptr),
        ):
            q = TensorDict(a=torch.zeros(2), b=torch.zeros(2), batch_size=[2])
            td = TensorDict(x=torch.zeros(2), q=q, batch_size=[2])
            rows = [
                TensorDict(b=torch.tensor(1.0)),
                TensorDict(a=torch.tensor(3.0), b=torch.tensor(4.0)),
            ]
            td.update_(TensorDict(x=torch.ones(2), q=lazy_stack(rows), batch_size=[2]))
        assert not read

    def test_update__entry_of_some_rows_does_not_fit(self):
        # #4198: a row that does not fit raises next to a tensor, too
        q = TensorDict(a=torch.zeros(2, 2), batch_size=[2])
        td = TensorDict(x=torch.zeros(2), q=q, batch_size=[2])
        rows = lazy_stack([TensorDict(a=torch.ones(3)), TensorDict()])
        for source in ({"q": rows}, {"q": rows, "x": torch.ones(2)}):
            with pytest.raises(RuntimeError, match="must match"):
                td.update_(source)
        assert (td["q", "a"] == 0).all()
        assert (td["x"] == 0).all()

    def test_update__entry_of_some_rows_autograd(self):
        # #4198: the gradient goes to the rows that wrote a value. An entry that
        # no row has is not written with its own values, which would raise.
        leaf = torch.ones(3, requires_grad=True)
        q = TensorDict(a=torch.zeros(3, 2), b=leaf, batch_size=[3])
        td = TensorDict(q=q, x=torch.zeros(3), batch_size=[3])
        value = torch.tensor([[3.0, 4.0], [5.0, 6.0]], requires_grad=True)
        rows = [TensorDict(c=TensorDict(b=value)), *(TensorDict(a=v) for v in value)]
        td.update_({"q": lazy_stack(rows), "x": torch.ones(3)})
        assert td["q", "a"].tolist() == [[0, 0], [3, 4], [5, 6]]
        (td["q", "a"] ** 2).sum().backward()
        assert value.grad.tolist() == [[6, 8], [10, 12]]
        assert td["q", "b"] is leaf

    def test_update__entry_of_some_rows_shared_storage(self):
        # #4198: only the rows with a value are written. "part" shares its
        # storage with "whole", whose new second row must stay.
        whole = torch.zeros(2, 3)
        q = TensorDict(part=whole[:, :2], whole=whole, batch_size=[2])
        td = TensorDict(q=q, x=torch.zeros(2), batch_size=[2])
        one, two = torch.ones(3), torch.full((3,), 2.0)
        rows = [TensorDict(part=one[:2], whole=one), TensorDict(whole=two)]
        td.update_({"q": lazy_stack(rows), "x": torch.ones(2)})
        assert whole.tolist() == [[1, 1, 1], [2, 2, 2]]
        # the values are read before the rows are written
        a, x = torch.tensor([1.0, 2.0, 3.0]), torch.zeros(3)
        rows = [TensorDict(a=a[1]), TensorDict(a=a[0]), TensorDict()]
        for td in (TensorDict(q={"a": a}, x=x), TensorDict(x=x, q={"a": a})):
            old = a.tolist()
            td.update_({"q": lazy_stack(rows), "x": a})
            assert x.tolist() == old
            assert a.tolist() == [old[1], old[0], 3]

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_update__entry_of_some_rows_vmap(self, stack_dim):
        # #4198: vmap can hide the dim of the stack, and with it the rows
        q = TensorDict(a=torch.zeros(2, 2), b=torch.zeros(2, 2), batch_size=[2, 2])
        td = TensorDict(q=q, x=torch.zeros(2, 2), batch_size=[2, 2])
        one = torch.ones(2)
        rows = [
            TensorDict(a=one, b=one, batch_size=[2]),
            TensorDict(b=one, batch_size=[2]),
        ]
        source = TensorDict(q=lazy_stack(rows, stack_dim), x=torch.ones(2, 2))
        source.batch_size = [2, 2]
        out = torch.vmap(lambda td, source: td.update_(source))(td, source)
        assert (out["q", "b"] == 1).all()
        assert (out["x"] == 1).all()

    @pytest.mark.parametrize(
        "case",
        [
            "tensorclass",
            "int64",
            "more_rows",
            "unbatched",
            "expanded",
            "nested_tensor",
        ],
    )
    def test_update__entry_of_some_rows_by_type(self, case):
        @tensorclass
        class Row:
            a: torch.Tensor | None = None

        one, no_row = torch.ones(()), TensorDict()
        if case == "tensorclass":
            # #4198: a field that is None in one row
            a, rows, expected = torch.zeros(2), [Row(), Row(a=one)], [0, 1]
        elif case == "int64":
            # #4198: float32 cannot hold the value that stays
            a, rows = torch.tensor([0, 2**60 + 1]), [TensorDict(a=one), no_row]
            expected = [1, 2**60 + 1]
        elif case == "more_rows":
            # no row of td is that of the source: nothing is written, as before
            a, rows = torch.zeros(2), [TensorDict(a=one), no_row, no_row]
            expected = [0, 0]
        elif case in ("unbatched", "expanded"):
            # one value for all rows: nothing is written, as before
            a = UnbatchedTensor(torch.zeros(2))
            if case == "expanded":
                a = torch.zeros(()).expand(2)
            rows, expected = [TensorDict(a=one), no_row], [0, 0]
        else:
            # it cannot be written row by row: the other entries are written
            a = torch.nested.nested_tensor([torch.zeros(1), torch.zeros(2)])
            n = TensorDict(a=one)
            rows = [TensorDict(a=one[None], n=n), TensorDict(n=n)]
        n = TensorDict(a=torch.zeros(2), batch_size=[2])
        td = TensorDict(q=TensorDict(a=a, n=n, batch_size=[2]), x=torch.zeros(2))
        td.update_({"q": lazy_stack(rows), "x": torch.ones(2)})
        assert (td["x"] == 1).all()
        if case == "nested_tensor":
            assert td["q", "n", "a"].tolist() == [1, 1]
        else:
            assert td["q", "a"].tolist() == expected

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize("kind", ["dense", "h5", "holds_h5", "lazy"])
    @pytest.mark.parametrize("kind_rejects", [False, True])
    def test_update__rejected_writes_nothing(
        self, stack_dim, kind, kind_rejects, tmp_path
    ):
        # #2776: a part of the source that a member rejects raises before the
        # members before it are written
        if kind in ("h5", "holds_h5") and not _has_h5py:
            pytest.skip("h5py not found.")
        from tensordict import PersistentTensorDict

        def make(kind, rejects):
            # a member of batch size [3], whose "a" an entry of shape [3, 2] fits
            shape = (3, 3) if rejects else (3, 2)
            if kind == "lazy":
                return lazy_stack(
                    [TensorDict(a=torch.ones(shape[1:])) for _ in range(3)]
                )
            if kind == "dense":
                return TensorDict(a=torch.ones(shape), batch_size=[3])
            h5 = PersistentTensorDict.from_dict(
                TensorDict(a=torch.ones(shape), batch_size=[3]),
                filename=tmp_path / f"{rejects}.h5",
            )
            if kind == "h5":
                return h5
            return TensorDict(a=torch.ones(shape), n=h5, batch_size=[3])

        if kind_rejects:
            members = [make("dense", False), make(kind, True)]
        else:
            members = [make(kind, False), make("dense", True)]
        td = lazy_stack(members, stack_dim)
        source = TensorDict(a=torch.zeros(*td.batch_size, 2), batch_size=td.batch_size)
        with pytest.raises(RuntimeError, match="must match the size of tensor"):
            td.update_(source)
        with pytest.raises(RuntimeError, match="must match the size of tensor"):
            td.copy_(source)
        for member in td.tensordicts:
            assert (member["a"] == 1).all()
        # a member before it that lacks the key raises first
        td_key = lazy_stack(
            [TensorDict(b=torch.ones(3, 2), batch_size=[3]), members[1]], stack_dim
        )
        with pytest.raises(KeyError, match="The key a was not found"):
            td_key.update_(source)
        if kind == "holds_h5" and not kind_rejects:
            # update_ writes such a member before it reaches the next one
            return
        # a key that a member lacks
        td = lazy_stack(
            [members[0], TensorDict(b=torch.ones(3, 2), batch_size=[3])], stack_dim
        )
        with pytest.raises(KeyError, match="The key a was not found"):
            td.update_(source)
        assert (members[0]["a"] == 1).all()

    def test_update__rejected_non_tensor_missing_node(self):
        # #3630: a non-tensor entry under a node that a member lacks, which
        # update_ of that member skips, does not raise before the copy does
        td = lazy_stack(
            [TensorDict(text="x"), TensorDict(text="y", obs=torch.zeros(3))]
        )
        source = lazy_stack(
            [
                TensorDict(text="a", next=TensorDict(text="b")),
                TensorDict(text="c", obs=torch.zeros(4)),
            ]
        )
        with pytest.raises(RuntimeError, match="must match the size of tensor"):
            td.update_(source)

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize("kind", ["dense", "tensorclass", "typed", "h5"])
    def test_update__broadcast_nested_lazy(self, stack_dim, kind, tmp_path):
        # #2834: update_ and copy_ broadcast an entry that lacks the stack dim
        # of a lazy stack that self holds, or has it with size 1, into each
        # member, as into a dense tensordict, and raise before they write
        # where it cannot broadcast
        if kind == "h5" and not _has_h5py:
            pytest.skip("h5py not found.")

        class MC(TensorClass):
            x: torch.Tensor

        class Typed(TypedTensorDict):
            x: torch.Tensor

        files = []

        def holder():
            # a lazy stack of batch size [2, 3]
            size = (2, 3)[1 - stack_dim]
            members = []
            for _ in range((2, 3)[stack_dim]):
                member = TensorDict(x=torch.ones(size, 4), batch_size=[size])
                if kind == "tensorclass":
                    member = MC.from_tensordict(member)
                elif kind == "h5":
                    files.append(tmp_path / f"{len(files)}.h5")
                    member = PersistentTensorDict.from_dict(member, filename=files[-1])
                members.append(member)
            n = lazy_stack(members, stack_dim)
            if kind == "typed":
                n = Typed.from_tensordict(n)
            return TensorDict(a=torch.ones(2, 3), n=n, batch_size=[2, 3])

        calls = (
            lambda td, src: td.update_(src),
            lambda td, src: td.update_(src, keys_to_update=[("n", "x")]),
            lambda td, src: td.update_(src, keys_to_update=["n"]),
            lambda td, src: td.copy_(src),
        )
        # n["x"] has shape [2, 3, 4]: the last shape has the stack dim, of size 1
        shapes = [(), (4,), (3, 1), ((1, 3, 4), (2, 1, 4))[stack_dim]]
        for call in calls:
            for shape in shapes:
                td = holder()
                expected = td.to_tensordict()
                source = TensorDict(
                    a=torch.zeros(2, 3),
                    n={"x": torch.arange(2.0, 2 + math.prod(shape)).reshape(shape)},
                )
                assert call(td, source) is td
                call(expected, source)
                assert (expected["n", "x"] != 1).all()
                torch.testing.assert_close(td.to_tensordict(), expected)
            td = holder()
            source = TensorDict(a=torch.zeros(2, 3), n={"x": torch.zeros(5)})
            with pytest.raises(RuntimeError, match="must match the size of tensor"):
                call(td.to_tensordict(), source)
            with pytest.raises(RuntimeError, match="must match the size of tensor"):
                call(td, source)
            assert (td.to_tensordict() == 1).all()

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_update__broadcast_nested_lazy_unbatched(self, stack_dim):
        # #2834: each member holds the whole of an unbatched leaf, which has
        # no stack dim: update_ and copy_ broadcast the source into it
        batch_size = [(2, 3)[stack_dim], (2, 3)[1 - stack_dim]]

        def holder():
            members = [
                TensorDict(
                    x=torch.ones(3, 4),
                    u=UnbatchedTensor(torch.ones(7)),
                    batch_size=[3],
                )
                for _ in range(2)
            ]
            n = lazy_stack(members, stack_dim)
            return TensorDict(n=n, batch_size=batch_size), members

        calls = (
            lambda td, src: td.update_(src),
            lambda td, src: td.update_(src, keys_to_update=[("n", "x"), ("n", "u")]),
            lambda td, src: td.copy_(src),
        )
        for call in calls:
            for u in (torch.zeros(7), torch.zeros(1), UnbatchedTensor(torch.zeros(7))):
                td, members = holder()
                # copy_ needs a source of the same batch size, which only
                # holds u unbatched
                copy = call is calls[2]
                source = TensorDict(
                    n={
                        "x": torch.zeros(*batch_size, 4),
                        "u": UnbatchedTensor(u) if copy else u,
                    },
                    batch_size=batch_size if copy else [],
                )
                assert call(td, source) is td
                for member in members:
                    assert (member["x"] == 0).all()
                    assert (member["u"] == 0).all()
            td, members = holder()
            source = TensorDict(
                n=TensorDict(
                    x=torch.zeros(*batch_size, 4),
                    u=UnbatchedTensor(torch.zeros(5)),
                    batch_size=batch_size,
                ),
                batch_size=batch_size,
            )
            with pytest.raises(RuntimeError, match="must match the size of tensor"):
                call(td, source)
            for member in members:
                assert (member["x"] == 1).all()
                assert (member["u"] == 1).all()

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_update__unbatched(self, stack_dim):
        # #2868: the stack dim does not index an unbatched leaf of the
        # members, along any stack dim: update_ writes the source into each
        # member, in place, as along dim 0
        def u(value):
            return UnbatchedTensor(torch.full((4,), float(value)))

        members = [
            TensorDict(a=torch.zeros(3), u=u(0), batch_size=[3]) for _ in range(2)
        ]
        lazy = lazy_stack(members, stack_dim)
        ptrs = [member["u"].data_ptr() for member in members]
        calls = (
            lambda: lazy.update_({"u": u(1)}),
            lambda: lazy.update_(TensorDict(u=u(2))),
            lambda: lazy.update_(TensorDict(u=u(3), batch_size=lazy.batch_size)),
            lambda: lazy.update_({"u": torch.full((4,), 4.0)}),
            lambda: lazy.copy_(TensorDict(a=torch.tensor(5.0), u=u(5))),
        )
        for value, call in enumerate(calls, 1):
            assert call() is lazy
            for member, ptr in zip(members, ptrs):
                assert isinstance(member["u"], UnbatchedTensor)
                assert member["u"].data_ptr() == ptr
                assert (member["u"] == value).all()
        # a source with a leading dim of the size of the stack gives each
        # member its row
        lazy.update_({"u": torch.arange(8.0).view(2, 4)})
        for member, row in zip(members, torch.arange(8.0).view(2, 4)):
            assert (member["u"] == row).all()
        # a leaf whose first dim is the size of the stack: a dict source is
        # split along that dim, along any stack dim, as on main
        members = [
            TensorDict(
                a=torch.zeros(3), u=UnbatchedTensor(torch.zeros(2)), batch_size=[3]
            )
            for _ in range(2)
        ]
        lazy = lazy_stack(members, stack_dim)
        lazy.update_({"u": torch.arange(2.0)})
        for i, member in enumerate(members):
            assert (member["u"] == i).all()

    @pytest.mark.parametrize("source_is_lazy", [True, False])
    def test_update_batch_size(self, source_is_lazy):
        td = TensorDict(
            a=torch.zeros(3, 4), b=torch.randn(3, 4), batch_size=[3, 4]
        ).to_lazystack(0)
        td2 = TensorDict(a=torch.ones(2, 4), b=torch.randn(2, 4), batch_size=[2, 4])
        if source_is_lazy:
            td2 = td2.to_lazystack(0)
        td.update(td2, update_batch_size=True)
        assert td.batch_size == td2.batch_size
        assert td.batch_size == (2, 4)
        assert td.batch_size == td2.batch_size

    @staticmethod
    def _members(n, value=0.0, **kwargs):
        return [
            TensorDict(a=torch.full((3,), value + i), batch_size=[3], **kwargs)
            for i in range(n)
        ]

    def test_lazy_update_per_member_shares_storage(self):
        # update writes each member of a lazy source into the member of self
        # by reference, and keeps the members of self
        members = self._members(2)
        lazy = lazy_stack(members)
        source = lazy_stack(self._members(2, 10.0))
        assert lazy.update(source) is lazy
        for member, dest, src in zip(lazy.tensordicts, members, source.tensordicts):
            assert member is dest
            assert member["a"] is src["a"]
        # a dense source is split along the stack dim
        dense = TensorDict(
            a=torch.full((2, 3), 20.0), b=torch.ones(2, 3), batch_size=[2, 3]
        )
        assert lazy.update(dense) is lazy
        assert (lazy["a"] == 20).all() and (lazy["b"] == 1).all()
        assert lazy.tensordicts[0]["a"].data_ptr() == dense["a"].data_ptr()
        # dicts, kwargs, None, self and empty keys_to_update
        assert lazy.update({"c": torch.zeros(2, 3)}, d=torch.ones(2, 3)) is lazy
        assert (lazy["c"] == 0).all() and (lazy["d"] == 1).all()
        assert (
            lazy.update(
                TensorDict(c=torch.ones(2, 3), batch_size=[2, 3]), e=torch.ones(2, 3)
            )
            is lazy
        )
        assert (lazy["c"] == 1).all() and (lazy["e"] == 1).all()
        assert lazy.update(e=torch.zeros(2, 3)) is lazy and (lazy["e"] == 0).all()
        assert lazy.update(None) is lazy and lazy.update(lazy) is lazy
        assert lazy.update({"e": torch.ones(2, 3)}, keys_to_update=[]) is lazy
        assert (lazy["e"] == 0).all()
        # a source whose batch size can be reset to that of self
        assert lazy.update(TensorDict(a=torch.zeros(2, 3), batch_size=[])) is lazy
        assert (lazy["a"] == 0).all()
        with pytest.raises(ValueError, match="different shapes"):
            lazy.update(TensorDict(a=torch.zeros(3, 3), batch_size=[]))
        with pytest.raises(ValueError, match="update_batch_size=False"):
            lazy.update(lazy_stack(self._members(1)))
        with pytest.raises(RuntimeError, match="Some keys of the dest"):
            lazy.update(lazy_stack(self._members(1)), update_batch_size=True)
        lazy.lock_()
        with pytest.raises(RuntimeError, match="locked"):
            lazy.update({"a": torch.ones(2, 3)})
        assert lazy.update({"a": torch.ones(2, 3)}, inplace=True) is lazy
        # inplace given by position, as TensorDict accepts it
        assert lazy.update({"a": torch.zeros(2, 3)}, False, True) is lazy
        assert (lazy["a"] == 0).all()

    def test_lazy_update_vmap(self):
        # Under vmap over the stack dim, update writes each member
        lazy = lazy_stack(self._members(2))

        def add_b(td):
            return td.update({"b": td["a"] + 1})

        def add_c(td):
            return td.update(TensorDict(c=td["a"] + 2, batch_size=[]))

        out = torch.vmap(add_b)(lazy)
        assert (out["b"] == lazy["a"] + 1).all()
        out = torch.vmap(add_c)(lazy)
        assert (out["c"] == lazy["a"] + 2).all()

    @pytest.mark.parametrize(
        "stack_dim,source",
        [
            (0, {}),
            (0, {"a": torch.full((), 2.0)}),
            (0, {"a": torch.arange(3.0)}),
            (0, TensorDict(a=torch.arange(3.0), batch_size=[])),
            (0, TensorDict(a=torch.arange(3.0).expand(1, 3), batch_size=[1, 3])),
            (1, TensorDict(a=torch.arange(6.0).view(2, 3), batch_size=[2])),
            (1, TensorDict(a=torch.arange(6.0).view(2, 3), batch_size=[])),
            (1, {"a": torch.arange(6.0).view(2, 3)}),
            (1, {"a": torch.arange(3.0)}),
        ],
    )
    def test_lazy_update__broadcasts(self, stack_dim, source):
        # update_ broadcasts the leaves of a source that does not have the
        # stack dim to the leaves of self, as TensorDict.update_ does
        lazy = lazy_stack(
            [TensorDict(a=torch.zeros(2), batch_size=[2]) for _ in range(3)], 1
        )
        if stack_dim == 0:
            lazy = lazy_stack(self._members(2))
        expected = lazy.to_tensordict().update_(source)
        assert lazy.update_(source) is lazy
        assert (lazy == expected).all()

    def test_lazy_update__arguments(self):
        lazy = lazy_stack(self._members(2))
        # kwargs, None, self, and a source of another length
        assert lazy.update_({"a": torch.ones(2, 3)}, a=torch.full((2, 3), 2.0)) is lazy
        assert (lazy["a"] == 2).all()
        lazy.update_(
            TensorDict(a=torch.ones(2, 3), batch_size=[2, 3]), a=torch.zeros(2, 3)
        )
        assert (lazy["a"] == 0).all()
        assert lazy.update_(a=torch.ones(2, 3)) is lazy and (lazy["a"] == 1).all()
        assert lazy.update_(None) is lazy and lazy.update_(lazy) is lazy
        with pytest.raises(ValueError, match="different shapes"):
            lazy.update_(TensorDict(a=torch.ones(3, 3), batch_size=[3, 3]))

    def test_lazy_update_at_signature(self):
        # LazyStackedTensorDict.update_at_ takes the arguments of
        # TensorDictBase.update_at_
        lazy = lazy_stack(self._members(2))
        with pytest.raises(TypeError, match="index"):
            lazy.update_at_({"a": torch.full((3,), 5.0)}, index=0)
        assert lazy.update_at_({"a": torch.full((3,), 7.0)}, idx=0) is lazy
        assert (lazy[0]["a"] == 7).all() and (lazy[1]["a"] == 1).all()
        lazy.update_at_(
            {"a": torch.full((3,), 8.0), "b": torch.ones(3)}, 0, keys_to_update=["a"]
        )
        assert (lazy[0]["a"] == 8).all() and "b" not in lazy.keys()
        assert lazy.update_at_({"a": torch.full((3,), 6.0)}, (1, Ellipsis)) is lazy
        assert (lazy[1]["a"] == 6).all()

    @pytest.mark.parametrize(
        "layout", ["dim0", "dim1", "ragged", "nested", "nested_dim1"]
    )
    @pytest.mark.parametrize("lead", [[1], [1, 1]])
    @pytest.mark.parametrize(
        "kwargs", [{}, {"keys_to_update": [("n", "b")]}, {"clone": True}]
    )
    def test_lazy_update_at_element_leading_ones(self, layout, lead, kwargs):
        # #3498: a value for one element with leading dims of size 1 raised
        # RuntimeError, while TensorDict.update_at_ and 0.14.3 write it
        def member(n):
            return TensorDict(
                a=torch.zeros(n, 1),
                n=TensorDict(b=torch.zeros(n, 2), batch_size=[n]),
                batch_size=[n],
            )

        if layout == "dim0":
            lazy, index = lazy_stack([member(3), member(3)]), (1, 2)
        elif layout == "dim1":
            lazy, index = lazy_stack([member(3), member(3)], 1), (2, 1)
        elif layout == "ragged":
            lazy, index = lazy_stack([member(n) for n in (2, 3, 1)]), (1, 2)
        elif layout == "nested":
            lazy = lazy_stack([lazy_stack([member(3), member(3)]) for _ in range(2)])
            index = (1, 0, 2)
        else:
            lazy = lazy_stack([lazy_stack([member(3), member(3)], 1) for _ in range(2)])
            index = (1, 2, 0)
        value = TensorDict(
            a=torch.full((*lead, 1), 5.0),
            n=TensorDict(b=torch.full((*lead, 2), 7.0), batch_size=lead),
            batch_size=lead,
        )
        if layout == "ragged":
            dense = member(3)
            dense.update_at_(value, index[1], **kwargs)
            assert lazy.update_at_(value, index, **kwargs) is lazy
            assert (lazy.tensordicts[1] == dense).all()
            assert (lazy.tensordicts[0] == 0).all()
            assert (lazy.tensordicts[2] == 0).all()
        else:
            dense = lazy.to_tensordict()
            dense.update_at_(value, index, **kwargs)
            assert lazy.update_at_(value, index, **kwargs) is lazy
            assert (lazy.to_tensordict() == dense).all()

    def test_lazy_update_at_element_leading_ones_unchanged(self):
        # #3498: only leading dims of size 1 are dropped, and only for a value
        # for one element
        lazy = lazy_stack(
            [TensorDict(a=torch.zeros(3, 1), batch_size=[3]) for _ in range(2)]
        )
        # a value with the batch size of the element writes as before
        lazy.update_at_(TensorDict(a=torch.ones(1)), (1, 0))
        assert lazy["a"][:, :, 0].tolist() == [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        # and a value that does not broadcast to it still raises
        with pytest.raises(RuntimeError):
            lazy.update_at_(TensorDict(a=torch.ones(2, 1), batch_size=[2]), (1, 0))
        with pytest.raises(RuntimeError):
            lazy.update_at_(
                TensorDict(a=torch.ones(1, 2, 1), batch_size=[1, 2]), (1, 0)
            )

    def test_lazy_update_at_element_leading_ones_non_tensor(self):
        # #3498: an element of a NonTensorStack takes a NonTensorData with a
        # leading dim of size 1 without the FutureWarning of an internal expand
        stack = NonTensorStack(
            NonTensorStack(*[NonTensorData("x") for _ in range(3)]),
            NonTensorStack(*[NonTensorData("y") for _ in range(3)]),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            stack.update_at_(NonTensorData("z", batch_size=[1]), (1, 0))
        assert stack.tolist() == [["x", "x", "x"], ["z", "y", "y"]]

    def test_lazy_update_longer_source(self):
        # A source with more members along the stack dim: with
        # update_batch_size=True, the members of self are updated and copies
        # of the extra members are appended (#2206)
        for source in (
            lazy_stack(self._members(3, 10.0)),
            TensorDict(a=torch.full((3, 3), 10.0), batch_size=[3, 3]),
        ):
            lazy = lazy_stack(self._members(2))
            members = list(lazy.tensordicts)
            lazy.update(source, update_batch_size=True)
            assert lazy.batch_size == (3, 3)
            assert (lazy["a"] == source["a"]).all()
            assert lazy.tensordicts[:2] == members
            if isinstance(source, LazyStackedTensorDict):
                assert lazy.tensordicts[2] is not source.tensordicts[2]
                assert lazy.tensordicts[2]["a"] is source.tensordicts[2]["a"]
        # without it, the extra members are left out, as before
        lazy = lazy_stack(self._members(2))
        lazy.update(lazy_stack(self._members(3, 10.0)))
        assert lazy.batch_size == (2, 3)
        # it raises where a TensorDict does, before writing anything
        lazy = lazy_stack(self._members(2))
        lazy.set("b", torch.zeros(2, 3))
        before = lazy["a"].clone()
        for kwargs, match in (
            ({}, "Some keys of the dest"),
            ({"inplace": True}, "inplace=True"),
            ({"keys_to_update": ["a"]}, "keys_to_update"),
        ):
            with pytest.raises(RuntimeError, match=match):
                lazy.to_tensordict().update(
                    lazy_stack(self._members(3, 10.0)).to_tensordict(),
                    update_batch_size=True,
                    **kwargs,
                )
            with pytest.raises(RuntimeError, match=match):
                lazy.update(
                    lazy_stack(self._members(3, 10.0)),
                    update_batch_size=True,
                    **kwargs,
                )
            assert lazy.batch_size == (2, 3) and (lazy["a"] == before).all()

    @pytest.mark.parametrize("n", [1, 3])
    @pytest.mark.parametrize("clone", [False, True])
    def test_lazy_update_batch_size_keeps_source_members(self, n, clone):
        # update(..., update_batch_size=True) from a lazy stack of another
        # length leaves the members of the source out of self, and clone=True
        # copies their leaves, as a TensorDict does
        source = lazy_stack(self._members(n, 10.0))
        lazy = lazy_stack(self._members(2))
        lazy.update(source, update_batch_size=True, clone=clone)
        assert lazy.batch_size == source.batch_size == (n, 3)
        assert (lazy["a"] == source["a"]).all()
        member, src = lazy.tensordicts[-1], source.tensordicts[-1]
        assert member is not src
        assert (member["a"].data_ptr() == src["a"].data_ptr()) is not clone
        lazy["b"] = torch.zeros(n, 3)
        assert list(source.keys()) == ["a"]

    @pytest.mark.parametrize("source", ["lazy", "dense", "lazy1"])
    @pytest.mark.parametrize(
        "kwargs", [{"inplace": True}, {"keys_to_update": ["a"]}], ids=str
    )
    @pytest.mark.parametrize("extra_dest_key", [False, True])
    def test_lazy_update_shorter_source_raises(self, source, kwargs, extra_dest_key):
        # #4309: update(..., update_batch_size=True) from a source with fewer
        # members raises as a TensorDict does for inplace=True and
        # keys_to_update, and changes neither the stack nor the source
        src = lazy_stack(
            [
                TensorDict(
                    a=torch.full((3,), 10.0 + i), c=torch.ones(3), batch_size=[3]
                )
                for i in range(2)
            ]
        )
        if source == "dense":
            src = src.to_tensordict()
        elif source == "lazy1":
            src = lazy_stack(list(src.to_tensordict().unbind(1)), 1)
        src_before = src.to_tensordict()
        lazy = lazy_stack(self._members(3))
        if extra_dest_key:
            lazy.set("b", torch.zeros(3, 3))
        dense = lazy.to_tensordict()
        before = lazy.to_tensordict()
        members = list(lazy.tensordicts)
        if kwargs.get("inplace"):
            lazy.lock_()
            dense.lock_()
        with pytest.raises(RuntimeError) as dense_err:
            dense.update(src, update_batch_size=True, **kwargs)
        with pytest.raises(RuntimeError) as err:
            lazy.update(src, update_batch_size=True, **kwargs)
        assert str(err.value) == str(dense_err.value)
        assert lazy.batch_size == (3, 3)
        assert all(a is b for a, b in zip(lazy.tensordicts, members, strict=True))
        assert lazy.is_locked is bool(kwargs.get("inplace"))
        assert set(lazy.keys()) == set(before.keys())
        assert (lazy.to_tensordict() == before).all()
        assert src.batch_size == (2, 3) and set(src.keys()) == {"a", "c"}
        assert (src.to_tensordict() == src_before).all()

    @pytest.mark.parametrize("members", ["lazy0", "lazy1", "dense"])
    def test_lazy_update_batch_size_members_grow(self, members):
        # update(..., update_batch_size=True) can grow the members of a lazy
        # stack along a dim other than the stack dim: the stack then takes
        # the batch size of its members, as the dense update does (#2206)
        if members == "dense":
            lazy = lazy_stack(
                [TensorDict(a=torch.zeros(2), batch_size=[2]) for _ in range(2)]
            )
            source = TensorDict(a=torch.ones(2, 3), batch_size=[2, 3])
        else:
            stack_dim = int(members[-1])
            lazy = lazy_stack(
                [lazy_stack(self._members(2)) for _ in range(2)], stack_dim
            )
            source = lazy_stack(
                [lazy_stack(self._members(3, 10.0)) for _ in range(2)], stack_dim
            )
        expected = lazy.to_tensordict().update(
            source.to_tensordict(), update_batch_size=True
        )
        lazy.update(source, update_batch_size=True)
        assert lazy.batch_size == source.batch_size == expected.batch_size
        assert (lazy.to_tensordict() == expected).all()
        # members that grow to different sizes give -1, as lazy_stack does
        lazy = lazy_stack(
            [TensorDict(a=torch.zeros(2), batch_size=[2]) for _ in range(2)]
        )
        source = lazy_stack(
            [
                TensorDict(a=torch.ones(3), batch_size=[3]),
                TensorDict(a=torch.ones(4), batch_size=[4]),
            ]
        )
        lazy.update(source, update_batch_size=True)
        assert lazy.batch_size == source.batch_size == (2, -1)
        # under vmap, the batch size of the stack leaves out the stack dim
        sizes = []

        def fn(x, s):
            sizes.append(x.update(s, update_batch_size=True).batch_size)
            return x["a"]

        lazy = lazy_stack(self._members(2))
        torch.vmap(fn)(lazy, lazy_stack(self._members(2)))
        source = TensorDict(a=torch.ones(2, 4), batch_size=[2, 4])
        torch.vmap(fn)(lazy, source.to_lazystack(0))
        assert sizes == [(3,), (4,)]

    def test_lazy_update_tuple_key_over_tensor(self):
        # A tuple key whose prefix is a tensor of the members raises, as on a
        # TensorDict, instead of replacing the tensor with a sub-tensordict
        lazy = lazy_stack([TensorDict(x=torch.zeros(3), batch_size=[3])] * 2)
        with pytest.raises(KeyError, match="already present"):
            lazy.to_tensordict().update({("x", "y"): torch.ones(2, 3)})
        with pytest.raises(KeyError, match="already present"):
            lazy.update({("x", "y"): torch.ones(2, 3)})
        assert (lazy.get("x") == 0).all()
        nested = TensorDict(lazy=lazy, batch_size=[2])
        with pytest.raises(KeyError, match="already present"):
            nested.update({("lazy", "x", "y"): torch.ones(2, 3)})
        lazy.update({("z", "y"): torch.ones(2, 3)})
        assert (lazy.get(("z", "y")) == 1).all()

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_where_scalar_tensor(self, stack_dim):
        # A 0-dim tensor goes whole to each member, as a scalar does
        lazy = lazy_stack(
            [
                TensorDict(a=torch.arange(3.0) + 10 * i, batch_size=[3])
                for i in range(2)
            ],
            stack_dim,
        )
        cond = torch.arange(6).reshape(lazy.shape) % 2 == 0
        other = torch.tensor(-1.0)
        expected = lazy.to_tensordict().where(cond, other)
        assert (lazy.where(cond, other) == expected).all()
        assert (torch.where(cond, lazy, other) == expected).all()

    @pytest.mark.parametrize(
        "stack_dim,other_shape,broadcasts",
        [
            (0, (3,), True),
            (0, (1, 3), True),
            (1, (3, 1), True),
            (0, (1, 2), False),
            (1, (3,), False),
        ],
    )
    def test_where_tensor_not_batch_shaped(self, stack_dim, other_shape, broadcasts):
        # A tensor `other` broadcasts with the leaves, as in TensorDict.where
        # (#2056)
        lazy = lazy_stack(
            [
                TensorDict(a=torch.arange(3.0) + 10 * i, batch_size=[3])
                for i in range(2)
            ],
            stack_dim,
        )
        cond = torch.arange(6).reshape(lazy.shape) % 2 == 0
        other = torch.full(other_shape, -1.0)
        if not broadcasts:
            # A tensor that does not broadcast against the batch fails as before
            with pytest.raises((RuntimeError, IndexError)):
                lazy.where(cond, other)
            return
        expected = lazy.to_tensordict().where(cond, other)
        assert (lazy.where(cond, other) == expected).all()
        # Expanded to the batch shape, it gives what TensorDict.where gives
        other = other.expand(lazy.shape)
        expected = lazy.to_tensordict().where(cond, other)
        assert (lazy.where(cond, other) == expected).all()

    @pytest.mark.parametrize("other_type", ["lazy", "dense", "tensor", "scalar"])
    def test_where_whole_members(self, other_type):
        # With 0-dim members, the condition selects whole members: the result
        # matches TensorDict.where, in tensors that are not those of the inputs
        lazy = lazy_stack([TensorDict(a=torch.tensor(float(i))) for i in range(3)])
        dense_other = TensorDict(a=-torch.arange(1.0, 4.0), batch_size=[3])
        other = {
            "lazy": lazy_stack(list(dense_other.unbind(0))),
            "dense": dense_other,
            "tensor": dense_other["a"],
            "scalar": torch.tensor(-1.0),
        }[other_type]
        cond = torch.tensor([True, False, True])
        expected = lazy.to_tensordict().where(
            cond, other.to_tensordict() if other_type == "lazy" else other
        )
        result = lazy.where(cond, other)
        assert (result == expected).all()
        result["a"] = torch.full((3,), 100.0)
        assert (lazy["a"] == torch.arange(3.0)).all()
        assert (dense_other["a"] == -torch.arange(1.0, 4.0)).all()

    @pytest.mark.parametrize("use_out", [False, True])
    def test_where_whole_members_pad(self, use_out):
        # With 0-dim members, pad fills the entries that only one side has, as
        # in TensorDict.where (#2056)
        def tds():
            return [
                TensorDict(a=torch.tensor(float(i)), b=torch.tensor(1.0 + i))
                for i in range(2)
            ]

        others = [
            TensorDict(
                a=-torch.tensor(1.0 + i),
                c=torch.full((3,), 5 + i),
                n=TensorDict(x=torch.ones(2, 3), batch_size=[2]),
            )
            for i in range(2)
        ]
        cond = torch.tensor([True, False])
        expected = torch.stack(tds()).where(cond, torch.stack(others), pad=0)
        lazy = lazy_stack(tds())
        out = lazy if use_out else None
        result = lazy.where(cond, lazy_stack(others), pad=0, out=out)
        for td in result.tensordicts:
            assert set(td.keys(True, True)) == {"a", "b", "c", ("n", "x")}
            assert td["n"].batch_size == (2,)
        assert (result.to_tensordict() == expected).all()
        assert result["c"].dtype == torch.long

        # A lazy sub-tensordict whose members have leaves of different shapes
        # is padded member by member
        def ragged(value):
            return lazy_stack([TensorDict(x=torch.full((n,), value)) for n in (2, 3)])

        plain = [TensorDict(a=torch.tensor(float(i))) for i in range(2)]
        with_g = [TensorDict(a=-torch.tensor(1.0), g=ragged(1.0)) for _ in range(2)]
        for padded, (first, second) in enumerate(((plain, with_g), (with_g, plain))):
            first = lazy_stack([td.clone() for td in first])
            out = first if use_out else None
            result = first.where(cond, lazy_stack(second), pad=0, out=out)
            for i, td in enumerate(result.tensordicts):
                xs = td["g"].get("x", as_list=True)
                assert [x.shape for x in xs] == [(2,), (3,)]
                assert all((x == float(i != padded)).all() for x in xs)

        # A sub-tensordict gets nothing from the other side where that side is
        # a lazy stack and it is not, or where the batch sizes differ
        def with_sub(g):
            return [TensorDict(a=torch.tensor(0.0), g=g.clone()) for _ in range(2)]

        dense_g = with_sub(TensorDict(y=torch.ones(2), batch_size=[2]))
        scalar_g = with_sub(TensorDict(y=torch.tensor(1.0)))
        ragged_g = with_sub(ragged(2.0))
        for first, second, keys in (
            (dense_g, ragged_g, ({"y"}, {"x", "y"})),
            (ragged_g, dense_g, ({"x", "y"}, {"y"})),
            (scalar_g, ragged_g, ({"y"}, {"x"})),
            (ragged_g, scalar_g, ({"x"}, {"y"})),
        ):
            batch_sizes = (first[0]["g"].batch_size, second[1]["g"].batch_size)
            result = lazy_stack(first).where(cond, lazy_stack(second), pad=0)
            for td, batch_size, g_keys in zip(result.tensordicts, batch_sizes, keys):
                assert td["g"].batch_size == batch_size
                assert set(td["g"].keys()) == g_keys

    @pytest.mark.parametrize("use_out", [False, True])
    def test_where_whole_members_pad_tensorclass(self, use_out):
        # A tensorclass gets the fields it lacks and none of the other keys,
        # which it cannot hold (#2056)
        cond = torch.tensor([True, False])

        class TC(TensorClass):
            x: torch.Tensor
            z: torch.Tensor = None

        tc_side = [
            TensorDict(a=torch.tensor(1.0), tc=TC(x=torch.ones(3), batch_size=[]))
            for _ in range(2)
        ]
        td_side = [
            TensorDict(
                a=torch.tensor(0.0),
                tc=TensorDict(y=torch.tensor(2.0), z=torch.tensor(3.0)),
            )
            for _ in range(2)
        ]
        for i, (first, second) in enumerate(((tc_side, td_side), (td_side, tc_side))):
            result = lazy_stack(first).where(cond, lazy_stack(second), pad=0)
            tc = result.tensordicts[i]["tc"]
            assert isinstance(tc, TC)
            assert set(tc.to_tensordict().keys()) == {"x", "z"}
            assert (tc.x == 1).all() and tc.z == 0
            result.clone()

        # also where the tensorclass wraps a lazy stack with leaves of
        # different shapes
        def ragged_tc():
            return lazy_stack([TC(x=torch.zeros(n), batch_size=[]) for n in (2, 3)])

        tc_side = [TensorDict(a=torch.tensor(1.0), tc=ragged_tc()) for _ in range(2)]
        td_side = [
            TensorDict(
                a=torch.tensor(0.0),
                tc=TensorDict(y=torch.ones(2), z=torch.ones(2), batch_size=[2]),
            )
            for _ in range(2)
        ]
        for i, (first, second) in enumerate(((tc_side, td_side), (td_side, tc_side))):
            result = lazy_stack(first).where(cond, lazy_stack(second), pad=0)
            tc = result.tensordicts[i]["tc"]
            assert isinstance(tc, TC)
            for td in tc._tensordict.tensordicts:
                assert set(td.keys()) == {"x", "z"}
                assert td["z"] == 0
            assert [x.shape for x in tc.get("x", as_list=True)] == [(2,), (3,)]
            # the dense side gets nothing from the lazy one, as without pad
            assert set(result.tensordicts[1 - i]["tc"].keys()) == {"y", "z"}
            result.clone()

        class M(TensorClass):
            a: torch.Tensor
            b: torch.Tensor = None

        def ms(shape=()):
            return lazy_stack(
                [
                    M(a=torch.ones(shape), b=torch.full(shape, 2.0), batch_size=shape)
                    for _ in range(2)
                ]
            )

        def with_y(shape=()):
            return lazy_stack(
                [
                    TensorDict(
                        a=torch.zeros(shape), y=torch.ones(shape), batch_size=shape
                    )
                    for _ in range(2)
                ]
            )

        # with a tensorclass wrapping the lazy stack
        out = ms() if use_out else None
        result = ms().where(cond, with_y(), pad=0, out=out)
        assert type(result) is M
        for td in result._tensordict.tensordicts:
            assert set(td.keys()) == {"a", "b"}
        assert (result.a == torch.tensor([1.0, 0.0])).all()
        assert (result.b == torch.tensor([2.0, 0.0])).all()
        # also where the members are lazy stacks with members selected whole
        nested = lazy_stack([lazy_stack(ms((1,)).unbind(0), 1) for _ in range(2)])
        result = nested.where(cond, with_y((1, 2)).to_tensordict(), pad=0)
        assert result.batch_size == (2, 1, 2)
        assert (result.b == torch.tensor([2.0, 0.0]).view(2, 1, 1)).all()
        assert "y" not in result._tensordict.keys(True)
        # When no member is selected whole, the members get every key of other,
        # which a tensorclass cannot hold, as in TensorDict.where
        with pytest.raises(ValueError, match="class attributes"):
            ms((3,)).where(cond, with_y((3,)), pad=0)

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_where_tensor_other_leaf_dims(self, stack_dim):
        # A tensor `other` with the dims of the leaves gives what
        # TensorDict.where gives, without a warning
        lazy = lazy_stack(
            [
                TensorDict(a=torch.full((3,), 11.0 * i), batch_size=[3])
                for i in range(3)
            ],
            stack_dim,
        )
        cond = torch.eye(3, dtype=torch.bool)
        other = -torch.arange(1.0, 10.0).view(3, 3)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = lazy.where(cond, other)
        assert (result == lazy.to_tensordict().where(cond, other)).all()

    def test_where_tensor_other_fewer_dims(self):
        # A tensor `other` with fewer dims than a leaf broadcasts from the
        # right, as in TensorDict.where (#2056)
        lazy = lazy_stack(
            [TensorDict(a=torch.full((3,), 11.0 * i), batch_size=[3]) for i in range(3)]
        )
        cond = torch.eye(3, dtype=torch.bool)
        other = -torch.arange(1.0, 4.0)
        result = lazy.where(cond, other)
        assert (result == lazy.to_tensordict().where(cond, other)).all()
        # Members with feature dims, where TensorDict.where raises
        lazy = lazy_stack([TensorDict(a=torch.full((4,), float(i))) for i in range(3)])
        cond = torch.tensor([True, False, True])
        with pytest.raises(RuntimeError):
            lazy.where(cond, other)
        with pytest.raises(RuntimeError):
            lazy.to_tensordict().where(cond, other)

    def test_where_tensor_other_widens_member(self):
        # #2056: a tensor `other` that would widen a size-1 batch dim of a
        # member raises, since no member can hold the result
        lazy = lazy_stack([TensorDict(y=torch.zeros(4, 1), batch_size=[4, 1])] * 2)
        cond = torch.ones(2, 4, 1, dtype=torch.bool)
        with pytest.raises(RuntimeError, match="does not broadcast from the right"):
            lazy.where(cond, -torch.ones(2))
        # also where `other` has the dims of the leaves
        with pytest.raises(RuntimeError, match="does not broadcast from the right"):
            lazy.where(cond, -torch.ones(2, 4, 3))
        # the error of 0.16, which did not warn here
        with pytest.raises(ValueError, match="start with the batch shape"):
            lazy.where(cond, -torch.ones(1, 2))

    def test_where_tensor_other_lazy_below_dense(self):
        # #2056: a lazy stack below a dense member gets its rows of `other`, as
        # in the dense result
        inner = lazy_stack(
            [TensorDict(x=torch.arange(4.0) + j, batch_size=[4]) for j in range(2)], 1
        )
        lazy = lazy_stack(
            [TensorDict(l=inner.clone(), batch_size=[4]) for _ in range(3)]
        )
        cond = torch.zeros(3, 4, dtype=torch.bool)
        other = -torch.arange(24.0).view(3, 4, 2)
        result = lazy.where(cond, other)
        assert (result["l", "x"] == other).all()
        assert (
            result["l", "x"] == lazy.to_tensordict().where(cond, other)["l", "x"]
        ).all()

    def test_where_tensor_other_whole_to_members(self):
        # #2056: a tensor `other` that does not start with the batch shape up
        # to the stack dim goes whole to each member, as in 0.16, where the
        # members keep their batch shape
        lazy = lazy_stack(
            [TensorDict(a=torch.zeros(1, 3, 2), batch_size=[1, 3])] * 2, 2
        )
        cond = torch.zeros(1, 3, 2, dtype=torch.bool)
        other = -torch.arange(1.0, 4.0).view(3, 1)
        result = lazy.where(cond, other)
        assert result.batch_size == (1, 3, 2)
        for td in result.tensordicts:
            assert (td["a"] == other.expand(1, 3, 2)).all()
        # The dense result raises here
        with pytest.raises(RuntimeError):
            lazy.to_tensordict().where(cond, other)

    def test_where_tensor_other_sparse_leaf(self):
        # #2056: a sparse leaf raises the error of torch.where, or the
        # ValueError of 0.16 where it raised that first
        lazy = lazy_stack(
            [TensorDict(a=torch.ones(3, 1, 2).to_sparse(), batch_size=[3, 1])] * 3,
            2,
        )
        cond = torch.ones(3, 1, 3, dtype=torch.bool)
        with pytest.raises(NotImplementedError):
            lazy.where(cond, -torch.ones(3, 2, 3, 1, 1))
        with pytest.raises(NotImplementedError):
            lazy.where(cond, -torch.ones(3, 1, 2, 1, 3))
        with pytest.raises(ValueError, match="start with the batch shape"):
            lazy.where(cond, -torch.ones(3, 1, 1))

    def test_where_tensor_other_packed(self):
        # #2056: a stack that holds a Packed entry splits a tensor other as 0.16
        # did, as the leaves of the entry do not start with the batch dims
        def member(counts):
            rows = TensorDict(x=torch.zeros(sum(counts), 2), batch_size=[sum(counts)])
            return TensorDict(
                a=torch.zeros(2), p=Packed(rows, counts=counts), batch_size=[2]
            )

        lazy = lazy_stack([member([1, 2]), member([3, 1])])
        cond = torch.tensor([[True, False], [False, True]])
        result = lazy.where(cond, torch.full((2,), 5.0))
        assert (result["a"] == torch.tensor([[0.0, 5.0], [5.0, 0.0]])).all()
        assert result[1]["p"].rows["x"].tolist() == [[5.0, 5.0]] * 3 + [[0.0, 0.0]]
        with pytest.raises(NotImplementedError, match="Pass a number"):
            lazy.where(cond, torch.full((2, 2), 5.0))
        with pytest.raises(ValueError, match="start with the batch shape"):
            lazy.where(cond, torch.full((1,), 5.0))

    def test_where_tensor_other_sub_tensordict(self):
        # #2056: a leaf of a member's sub-tensordict keeps the batch size of
        # that sub-tensordict, also where it has a size-1 dim of its own
        sub = TensorDict(z=torch.zeros(1, 2), batch_size=[1])
        lazy = lazy_stack([TensorDict(s=sub.clone()) for _ in range(2)])
        cond = torch.ones(2, dtype=torch.bool)
        with pytest.raises(RuntimeError, match="does not broadcast from the right"):
            lazy.where(cond, -torch.arange(1.0, 3.0).view(2, 1))
        result = lazy.where(cond, -torch.arange(1.0, 3.0))
        assert result["s", "z"].shape == (2, 1, 2)

        def member():
            return TensorDict(
                s=TensorDict(z=torch.zeros(3, 1, 2), batch_size=[3, 1]),
                a=torch.zeros(3, 2, dtype=torch.int64),
                batch_size=[3],
            )

        lazy = lazy_stack([member(), member()], 1)
        cond = torch.ones(3, 2, dtype=torch.bool)
        with pytest.raises(RuntimeError, match="does not broadcast from the right"):
            lazy.where(cond, -torch.arange(1.0, 3.0).view(1, 2, 1))

    def test_where_tensor_other_dtype(self):
        # #2056: the result has the dtype of the dense result, also where the
        # part of `other` that a member meets has no dims
        one = -torch.ones(1, dtype=torch.float64)
        for lazy, other in (
            (lazy_stack([TensorDict(x=torch.zeros(2), batch_size=[2])], 1), one),
            (
                lazy_stack(
                    [TensorDict(x=torch.zeros(2), batch_size=[2]) for _ in range(3)],
                    1,
                ),
                one.expand(3),
            ),
        ):
            cond = torch.ones(lazy.shape, dtype=torch.bool)
            expected = lazy.to_tensordict().where(cond, other)
            assert expected["x"].dtype == torch.float64
            assert lazy.where(cond, other)["x"].dtype == torch.float64

    def test_where_tensor_other_single_member(self):
        # #2056: with one member, a tensor `other` with more dims than a leaf
        # gives the dense result, whose row the member holds
        lazy = lazy_stack([TensorDict(y=torch.tensor(5.0), x=torch.ones(2))])
        cond = torch.tensor([False])
        other = -torch.arange(1.0, 3.0).view(1, 2)
        for td in (lazy, lazy_stack([lazy])):
            if td is not lazy:
                cond, other = cond.unsqueeze(0), other.unsqueeze(0)
            result = td.where(cond, other)
            expected = td.to_tensordict().where(cond, other)
            assert isinstance(result, LazyStackedTensorDict)
            assert result["y"].shape == expected["y"].shape == other.shape
            assert (result == expected).all()

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_where_condition_fewer_dims(self, stack_dim):
        # A condition with fewer dims than the batch is expanded on the right
        lazy = lazy_stack(
            [
                TensorDict(a=torch.arange(8.0).view(4, 2) + 10 * i, batch_size=[4])
                for i in range(3)
            ],
            stack_dim,
        )
        cond = torch.arange(lazy.shape[0]) % 2 == 0
        expected = lazy.to_tensordict().where(cond, -1.0)
        result = lazy.where(cond, -1.0)
        assert isinstance(result, LazyStackedTensorDict)
        assert result.stack_dim == stack_dim
        assert (result == expected).all()

    @pytest.mark.parametrize("stack_dim", [0, 2])
    @pytest.mark.parametrize("all_ones", [True, False])
    def test_where_condition_size_one_stack_dim(self, stack_dim, all_ones):
        # #2056: a condition of size 1 along the stack dim broadcasts to all
        # members, as in TensorDict.where
        lazy = lazy_stack(
            [
                TensorDict(
                    a=torch.arange(6.0).view(2, 3) + i,
                    b=torch.ones(2, 3, 2) * i,
                    batch_size=[2, 3],
                )
                for i in range(2)
            ],
            stack_dim,
        )
        shape = [1] * 3 if all_ones else list(lazy.batch_size)
        shape[stack_dim] = 1
        cond = torch.arange(math.prod(shape)).view(shape) % 2 == 0
        for other in (
            -torch.ones(2, 1, 1) if stack_dim == 0 else -torch.ones(2),
            -lazy.to_tensordict().double(),
        ):
            expected = lazy.to_tensordict().where(cond, other)
            result = lazy.where(cond, other)
            assert isinstance(result, LazyStackedTensorDict)
            assert result.stack_dim == stack_dim
            assert result.batch_size == expected.batch_size
            for key in ("a", "b"):
                assert result[key].dtype == expected[key].dtype
                assert result[key].shape == expected[key].shape
            assert (result == expected).all()
        # pins main's bug, where a dense tensordict returns empty: its fix changes this
        # on a stack without members, it raises as the expanded condition does
        empty = LazyStackedTensorDict(stack_dim=stack_dim, batch_size=[2, 3])
        for cond in (
            torch.ones(empty.batch_size, dtype=torch.bool),
            torch.ones(1, 1, 1, dtype=torch.bool),
        ):
            with pytest.raises(RuntimeError, match="items cannot be empty"):
                empty.where(cond, 0.0)

    def test_where_tensordict_condition_tensor_other(self):
        # #2056: a tensordict condition with a tensor `other` raises the
        # TypeError of TensorDict.where
        lazy = lazy_stack(
            [
                TensorDict(a=torch.arange(6.0).view(2, 3), batch_size=[2, 3])
                for _ in range(2)
            ]
        )
        cond = TensorDict(
            a=torch.ones(2, 2, 3, dtype=torch.bool), batch_size=lazy.batch_size
        )
        for other in (-torch.ones(2), -torch.ones(2, 2, 3)):
            with pytest.raises(TypeError):
                lazy.to_tensordict().where(cond, other)
            with pytest.raises(TypeError):
                lazy.where(cond, other)

    def test_where_tensorclass_pad_condition_size_one(self):
        # #2056: a tensorclass over a lazy stack, with a condition of size 1
        # along the stack dim, keeps the extra keys of other, as a dense one does
        @tensorclass
        class TC:
            a: torch.Tensor

        lazy = lazy_stack(
            [TensorDict(a=torch.zeros(2, 3) + i, batch_size=[2, 3]) for i in range(2)]
        )
        other = TensorDict(
            a=-torch.ones(2, 2, 3, dtype=torch.float64),
            z=torch.full((2, 2, 3), 7.0),
            batch_size=[2, 2, 3],
        )
        cond = torch.ones(1, 1, 1, dtype=torch.bool)
        cond[..., 0] = False
        for td in (lazy.to_tensordict(), lazy):
            with pytest.raises(ValueError, match="must correspond to the class"):
                TC._from_tensordict(td).where(cond, other, pad=0)

    def test_lazy_mask_nested_stack(self):
        # Boolean-masking a lazy stack whose constituents are themselves lazy
        # stacks: the per-constituent scalar masks must behave like new-axis
        # indices, not integer indices.
        outer = LazyStackedTensorDict(
            *[
                LazyStackedTensorDict(
                    *[
                        TensorDict({"a": torch.full((), float(i * 10 + j))}, [])
                        for j in range(2)
                    ],
                    stack_dim=0,
                )
                for i in range(3)
            ],
            stack_dim=0,
        )
        mask = torch.tensor([True, False, True])
        masked = outer[mask]
        assert masked.batch_size == torch.Size([2, 2])
        assert masked["a"].tolist() == [[0.0, 1.0], [20.0, 21.0]]

    def test_lazy_scalar_bool_index(self):
        lst = LazyStackedTensorDict(
            *[TensorDict({"a": torch.full((), float(i))}, []) for i in range(2)],
            stack_dim=0,
        )
        # bare scalar masks: True adds a size-1 leading dim, False a size-0 one
        assert lst[torch.tensor(True)].batch_size == torch.Size([1, 2])
        assert lst[torch.tensor(False)].batch_size == torch.Size([0, 2])
        assert lst[True].batch_size == torch.Size([1, 2])
        assert lst[False].batch_size == torch.Size([0, 2])
        # scalar True inside a tuple index (matches dense semantics)
        indexed = lst[(torch.tensor(True),)]
        assert indexed.batch_size == torch.Size([1, 2])
        assert indexed["a"].tolist() == [[0.0, 1.0]]
        # scalar False inside a tuple index adds a size-0 dim
        assert lst[(torch.tensor(False),)].batch_size == torch.Size([0, 2])
        assert lst[(0, False)].batch_size == torch.Size([0])
        # None and scalar bools next to each other
        assert lst[(None, True)].batch_size == torch.Size([1, 1, 2])
        assert lst[(True, None, 1)].batch_size == torch.Size([1, 1])
        # scalar False assignment is a no-op
        before = lst["a"].tolist()
        lst[torch.tensor(False)] = TensorDict({"a": torch.full((1, 2), 5.0)}, [1, 2])
        assert lst["a"].tolist() == before

    def test_select_exclude_nested_through_leaf(self):
        # A nested key through a leaf is missing in each member (#2617)
        lst = LazyStackedTensorDict(
            *[
                TensorDict(x=torch.zeros(3), n=TensorDict(y=torch.zeros(3)))
                for _ in range(2)
            ],
            stack_dim=0,
        )
        with pytest.raises(KeyError, match="'x' is a Tensor, not a tensordict"):
            lst.select(("x", "q"))
        out = lst.select(("x", "q"), "n", strict=False)
        assert isinstance(out, LazyStackedTensorDict)
        assert set(out.keys(True)) == {"n", ("n", "y")}
        out = lst.exclude(("x", "q"), ("n", "y", "q"))
        assert isinstance(out, LazyStackedTensorDict)
        assert set(out.keys(True)) == {"x", "n", ("n", "y")}

    @staticmethod
    def _member_with_empty_groups(value):
        return TensorDict(
            x=torch.full((2,), value),
            e=TensorDict(batch_size=[2]),
            n=TensorDict(
                e=TensorDict(f=TensorDict(batch_size=[2]), batch_size=[2]),
                y=torch.zeros(2),
                batch_size=[2],
            ),
            batch_size=[2],
        )

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize("nesting", ["stack", "stack of stacks", "in a td"])
    def test_filter_empty_matches_dense(self, stack_dim, nesting):
        # filter_empty_ and split_keys remove the empty sub-tensordicts that
        # the dense stack loses, instead of raising a KeyError (#2796)
        def make(stack):
            members = [self._member_with_empty_groups(float(i)) for i in range(4)]
            if nesting == "stack of stacks":
                return stack(
                    [stack(members[:2], stack_dim), stack(members[2:], stack_dim)],
                    stack_dim,
                )
            td = stack(members[:2], stack_dim)
            if nesting == "in a td":
                td = TensorDict(a=td, b=td.clone(), batch_size=td.batch_size)
            return td

        def check(result, expected):
            assert set(result.keys(True)) == set(expected.keys(True))
            assert (result == expected).all()

        lazy = make(lazy_stack)
        dense = make(torch.stack)
        result = lazy.copy().filter_empty_()
        assert type(result) is type(lazy)
        check(result, dense.copy().filter_empty_())
        keys = ["x"] if nesting != "in a td" else [("a", "x")]
        for reproduce_struct in (False, True):
            parts = lazy.split_keys(keys, reproduce_struct=reproduce_struct)
            expected = dense.split_keys(keys, reproduce_struct=reproduce_struct)
            for part, part_expected in zip(parts, expected, strict=True):
                check(part, part_expected)

    def test_filter_empty_member_types(self, tmp_path):
        # An empty group in only some members is removed from them, and the
        # other members keep their entries (#2796)
        member = self._member_with_empty_groups
        other = TensorDict(
            x=torch.zeros(2),
            e=TensorDict(z=torch.zeros(2), batch_size=[2]),
            n=TensorDict(y=torch.zeros(2), batch_size=[2]),
            batch_size=[2],
        )
        lazy = lazy_stack([member(0.0), other]).filter_empty_()
        assert set(lazy[0].keys(True)) == {"x", "n", ("n", "y")}
        assert set(lazy[1].keys(True)) == set(other.keys(True))

        # a tensorclass over a lazy stack
        class MC(TensorClass):
            x: torch.Tensor
            e: TensorDict
            n: TensorDict

        tc = MC.from_tensordict(lazy_stack([member(0.0), member(1.0)]))
        assert type(tc.filter_empty_()) is MC
        assert set(tc.keys(True)) == {"x", "n", ("n", "y")}
        if not _has_h5py:
            return
        lazy = lazy_stack(
            [
                PersistentTensorDict.from_dict(
                    member(float(i)), filename=tmp_path / f"{i}.h5"
                )
                for i in range(2)
            ]
        )
        assert set(lazy.filter_empty_().keys(True)) == {"x", "n", ("n", "y")}
        assert set(lazy[1].keys(True)) == {"x", "n", ("n", "y")}

    def test_filter_empty_keeps_member_leaves(self):
        # A lazy stack in a tensordict is kept if one of its members keeps a
        # leaf, even when the members share no leaf (#2796)
        td = TensorDict(
            l=lazy_stack(
                [TensorDict(e=TensorDict()), TensorDict(e=TensorDict(x=torch.ones(())))]
            ),
            y=torch.zeros(2),
            batch_size=[2],
        )
        td.filter_empty_()
        assert set(td.keys()) == {"l", "y"}
        assert set(td["l"].tensordicts[0].keys()) == set()
        assert set(td["l"].tensordicts[1].keys(True)) == {"e", ("e", "x")}
        assert td["l"].tensordicts[1]["e", "x"] == 1
        assert (td["y"] == 0).all()
        td = TensorDict(
            p=TensorDict(
                l=lazy_stack(
                    [TensorDict(a=torch.ones(())), TensorDict(b=torch.full((), 2.0))]
                ),
                batch_size=[2],
            ),
            x=torch.zeros(2),
            batch_size=[2],
        )
        td.filter_empty_()
        assert set(td.keys(True)) == {"p", ("p", "l"), "x"}
        assert td["p", "l"].tensordicts[0]["a"] == 1
        assert td["p", "l"].tensordicts[1]["b"] == 2
        assert (td["x"] == 0).all()

    def test_lazy_empty_selection_batch_size(self):
        lst = LazyStackedTensorDict(
            *[TensorDict({"a": torch.ones(2)}, [2]) for _ in range(3)],
            stack_dim=0,
        )
        # empty slice along the stack dim used to raise "items cannot be empty"
        assert lst[0:0].batch_size == torch.Size([0, 2])
        # all-False mask used to return batch_size [0, 0, 2]
        assert lst[torch.zeros(3, dtype=torch.bool)].batch_size == torch.Size([0, 2])
        # the empty result is dense, and cat with siblings still gives a lazy stack
        recat = torch.cat([lst[0:1], lst[0:0], lst[1:]], 0)
        assert isinstance(recat, LazyStackedTensorDict)
        assert recat.batch_size == torch.Size([3, 2])
        assert (recat == lst).all()
        # zero-size in a non-leading position
        lst_sd1 = LazyStackedTensorDict(
            *[TensorDict({"a": torch.ones(3)}, [3]) for _ in range(2)],
            stack_dim=1,
        )
        empty = lst_sd1[:, torch.zeros(2, dtype=torch.bool)]
        assert empty.batch_size == torch.Size([3, 0])
        # with an Ellipsis before the empty selection
        assert lst_sd1[..., 1:1].batch_size == torch.Size([3, 0])

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize(
        "selection",
        ["slice", "mask", "index tensor", "list", "slice and int", "2-D mask", "masks"],
    )
    def test_lazy_empty_selection_matches_dense(self, stack_dim, selection):
        # An index that keeps no element along the stack dim gives what the
        # dense copy gives, keys and names included
        lazy = LazyStackedTensorDict(
            *[
                TensorDict(
                    {"a": torch.zeros(4, 2), "nested": {"b": torch.zeros(4)}},
                    [4],
                    names=["r"],
                )
                for _ in range(3)
            ],
            stack_dim=stack_dim,
            stack_dim_name="s",
        )
        none3 = torch.zeros(3, dtype=torch.bool)
        none4 = torch.zeros(4, dtype=torch.bool)
        # the index for a stack along dim 0 and along dim 1
        index = {
            "slice": (slice(1, 1), (slice(None), slice(1, 1))),
            "mask": (none3, (slice(None), none3)),
            "index tensor": (
                torch.zeros(0, dtype=torch.long),
                (slice(None), torch.zeros(0, dtype=torch.long)),
            ),
            "list": ([], (slice(None), [])),
            "slice and int": ((slice(1, 1), 0), (0, slice(1, 1))),
            "2-D mask": (
                torch.zeros(3, 4, dtype=torch.bool),
                torch.zeros(4, 3, dtype=torch.bool),
            ),
            "masks": ((none3, none4), (none4, none3)),
        }[selection][stack_dim]
        expected = lazy.to_tensordict()[index]
        result = lazy[index]
        assert type(result) is TensorDict
        assert result.batch_size == expected.batch_size
        assert result.names == expected.names
        assert set(result.keys(True)) == set(expected.keys(True))
        assert (result == expected).all()

    def test_lazy_empty_selection_heterogeneous(self):
        # Members that differ: the result has the keys that all members share,
        # as the dense copy does, with the shapes of the first member
        lazy = LazyStackedTensorDict(
            TensorDict({"a": torch.zeros(4, 1), "b": torch.zeros(4)}, [4]),
            TensorDict({"a": torch.zeros(4, 2), "c": torch.zeros(4)}, [4]),
            stack_dim=0,
        )
        empty = lazy[torch.zeros(2, dtype=torch.bool)]
        assert set(empty.keys()) == {"a"}
        assert empty["a"].shape == torch.Size([0, 4, 1])
        recat = torch.cat([lazy[:1], empty, lazy[1:]], 0)
        assert isinstance(recat, LazyStackedTensorDict)
        assert len(recat.tensordicts) == 2
        assert all(a is b for a, b in zip(recat.tensordicts, lazy.tensordicts))

    def test_lazy_empty_selection_non_tensor(self):
        # A non-tensor stack keeps returning a non-tensor stack without members
        stack = NonTensorStack("a", "b", "c")
        empty = stack[torch.zeros(3, dtype=torch.bool)]
        assert isinstance(empty, NonTensorStack)
        assert empty.batch_size == torch.Size([0])
        assert empty.tolist() == []
        # a mask copies the selection, and the copy keeps the batch size
        stack = NonTensorStack(*[NonTensorStack("a", "b") for _ in range(3)])
        empty = stack[torch.zeros(3, dtype=torch.bool)]
        assert empty.batch_size == torch.Size([0, 2])
        # an N-D index that selects nothing keeps the other dims of the block
        index = torch.zeros(2, 0, dtype=torch.long)
        for idx in ((index,), (index, index), (slice(None), index)):
            expected = torch.zeros(stack.batch_size)[idx].shape
            assert stack[idx].batch_size == expected

    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_lazy_empty_selection_non_tensor_entries(self, stack_dim):
        # Members with a non-tensor entry: the entry follows the batch size
        lazy = LazyStackedTensorDict(
            *[
                TensorDict({"a": torch.zeros(4), "b": f"string {i}"}, [4])
                for i in range(3)
            ],
            stack_dim=stack_dim,
        )
        index = (slice(None),) * stack_dim + (torch.zeros(3, dtype=torch.bool),)
        empty = lazy[index]
        assert empty.get("b").batch_size == empty.batch_size
        assert empty.clone().get("b").batch_size == empty.batch_size
        assert empty["b"] == []

    @pytest.mark.parametrize("member_batch_size", [(), (2,)])
    @pytest.mark.parametrize("index", [1, slice(0, 2), torch.tensor([0, 2])])
    def test_lazy_set_at_non_tensor(self, member_batch_size, index):
        # An index along the stack dim writes whole members, with the index ()
        lazy = LazyStackedTensorDict.lazy_stack(
            [TensorDict(a="s0", batch_size=member_batch_size) for _ in range(3)]
        )
        dense = TensorDict(a="s0", batch_size=(3, *member_batch_size))
        lazy.set_at_("a", "s1", index)
        dense.set_at_("a", "s1", index)
        assert lazy.get("a").tolist() == dense.get("a").tolist()

    @pytest.mark.parametrize("member_batch_size", [(), (2,)])
    @pytest.mark.parametrize("value", [[1, 2, 3], torch.tensor([1, 2])], ids=type)
    @pytest.mark.parametrize(
        "index",
        [(), slice(0, 2), 1, [0, 2], torch.tensor([True, False, True]), Ellipsis],
    )
    def test_lazy_set_at_non_tensor_list(self, member_batch_size, value, index):
        # A value with more dims than the non-tensor entry is written whole
        # into each element, as in a dense tensordict, not split over the
        # members, which also raised when its size did not match (#2522)
        dense = TensorDict(a="s0", batch_size=(3, *member_batch_size))
        lazy = lazy_stack(list(dense.clone().unbind(0)))
        for td in (dense, lazy):
            # a list is stored as non-tensor data, a tensor as it is
            td.set_at_("a", value, index)
        written = torch.arange(3)[index].reshape(-1).tolist()
        for td in (dense, lazy):
            for i in range(3):
                elements = td[i].get("a").tolist()
                if not member_batch_size:
                    elements = [elements]
                for element in elements:
                    if i in written and isinstance(value, list):
                        assert element == value
                    elif i in written:
                        assert torch.equal(element, value)
                    else:
                        assert element == "s0"

    @pytest.mark.parametrize(
        "index",
        [1, slice(0, 2), torch.tensor([0, 2]), (slice(None), 0), (Ellipsis, 1)],
    )
    @pytest.mark.parametrize("entry_dims", [(), (5,)])
    def test_set_at_non_tensor_expand(self, index, entry_dims):
        # The string is converted to a NonTensorData with the batch size of
        # the tensordict, which must not be expanded to the indexed batch
        # size, a shape that torch.Tensor.expand rejects (#2175)
        batch_size = (3, 4, 2)
        tds = [
            TensorDict(
                a=NonTensorData("s0", batch_size=(*batch_size, *entry_dims)),
                batch_size=batch_size,
            )
        ]
        if not entry_dims:
            tds.append(
                LazyStackedTensorDict.lazy_stack(
                    [TensorDict(a="s0", batch_size=batch_size[1:]) for _ in range(3)]
                )
            )
        expected = np.full((*batch_size, *entry_dims), "s0", dtype=object)
        expected[
            tuple(
                idx.numpy() if isinstance(idx, torch.Tensor) else idx
                for idx in (index if isinstance(index, tuple) else (index,))
            )
        ] = "s1"
        for td in tds:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                td.set_at_("a", "s1", index)
            assert td.get("a").tolist() == expected.tolist()

    @staticmethod
    def _saved_3579(form, n, first):
        def stack(first):
            return lazy_stack(
                [TensorDict(a=torch.full((2,), float(first + i))) for i in range(n)]
            )

        if form == "stack":
            return stack(first)
        if form == "entry":
            return TensorDict(s=stack(first), x=torch.arange(n) + first, batch_size=[n])
        if form == "stack_of_stacks":
            return lazy_stack([stack(first + 10 * j) for j in range(n)])
        if form == "tensorclass":
            return _Pair(x=stack(first), y=torch.arange(n) + first, batch_size=[n])
        raise ValueError(form)

    @staticmethod
    def _save_3579(route, td, path, **kwargs):
        if route == "memmap_like":
            return td.memmap_like(path, **kwargs)
        if route == "save":
            return td.save(path, **kwargs)
        if route == "return_early":
            return td.memmap(path, num_threads=2, return_early=True, **kwargs).result()
        method, _, threads = route.partition("-")
        if threads:
            kwargs["num_threads"] = 2
        return getattr(td, method)(path, **kwargs)

    @pytest.mark.parametrize(
        "form", ["stack", "entry", "stack_of_stacks", "tensorclass"]
    )
    @pytest.mark.parametrize(
        "route",
        [
            "memmap",
            "memmap_",
            "memmap_like",
            "save",
            "memmap-threads",
            "memmap_-threads",
            "return_early",
        ],
    )
    def test_memmap_over_longer_lazy_stack(self, tmp_path, form, route):
        # #3579: a lazy stack saved over a longer one in the same directory
        # loaded the leftover members of the earlier save.
        self._save_3579(route, self._saved_3579(form, 5, 0), tmp_path)
        latest = self._saved_3579(form, 3, 10)
        result = self._save_3579(route, latest, tmp_path)
        if route == "memmap_like":
            latest = latest.apply(torch.zeros_like)
        loaded = TensorDict.load_memmap(tmp_path)
        assert type(loaded) is type(latest)
        assert loaded.batch_size == latest.batch_size
        assert (loaded == latest).all()
        out = self._saved_3579(form, 3, 100)
        assert out.load_memmap_(tmp_path) is out
        assert (out == latest).all()
        if form == "entry":
            assert (result.memmap_refresh_() == latest).all()
        # A save of the longer stack loads in full again.
        self._save_3579(route, self._saved_3579(form, 5, 20), tmp_path)
        assert TensorDict.load_memmap(tmp_path).batch_size[0] == 5

    @pytest.mark.parametrize("num_threads", [0, 2])
    def test_memmap_over_longer_lazy_stack_empty_and_dim(self, tmp_path, num_threads):
        # #3579: an empty stack, and a stack along another dim
        lazy_stack([TensorDict(a=torch.zeros(2)) for _ in range(5)]).memmap_(
            tmp_path / "empty", num_threads=num_threads
        )
        LazyStackedTensorDict(stack_dim=0).memmap_(
            tmp_path / "empty", num_threads=num_threads
        )
        assert TensorDict.load_memmap(tmp_path / "empty").batch_size == (0,)
        for n in (5, 3):
            lazy_stack(
                [TensorDict(a=torch.zeros(2), batch_size=[2]) for _ in range(n)],
                dim=1,
            ).memmap(tmp_path / "dim1", num_threads=num_threads)
        loaded = TensorDict.load_memmap(tmp_path / "dim1")
        assert loaded.batch_size == (2, 3)
        assert loaded.stack_dim == 1

    @pytest.mark.parametrize("num_threads", [0, 2])
    def test_memmap_refused_save_keeps_stack_of_stacks(self, tmp_path, num_threads):
        # #3579: a save that is refused after an inner stack whose members are
        # already mapped in the directory leaves the earlier save loading in full.
        stacks = self._saved_3579("stack_of_stacks", 5, 0).memmap_(tmp_path)
        new = lazy_stack([TensorDict(a=torch.zeros(2), device="cpu") for _ in range(3)])
        refused = lazy_stack([stacks.tensordicts[0][:3], new])
        with pytest.raises(RuntimeError, match="already exists"):
            refused.memmap(tmp_path, num_threads=num_threads, existsok=False)
        loaded = TensorDict.load_memmap(tmp_path)
        assert loaded.batch_size == (5, 5)
        assert (loaded == self._saved_3579("stack_of_stacks", 5, 0)).all()

    @pytest.mark.parametrize("refusal", ["existsok", "copy_existing"])
    def test_memmap_refused_save_keeps_lazy_stack_entry(self, tmp_path, refusal):
        # #3579: the same for a stack entry of a tensordict, refused at a later
        # entry
        if refusal == "existsok":
            x, kwargs = torch.arange(3) + 10, {"existsok": False}
        else:
            x = MemoryMappedTensor.from_tensor(
                torch.arange(3) + 10, filename=tmp_path / "elsewhere.memmap"
            )
            kwargs = {}
        saved = self._saved_3579("entry", 5, 0).memmap_(tmp_path / "saved")
        refused = TensorDict(s=saved["s"][:3], x=x, batch_size=[3])
        with pytest.raises(RuntimeError):
            refused.memmap(tmp_path / "saved", **kwargs)
        loaded = TensorDict.load_memmap(tmp_path / "saved")
        assert (loaded == self._saved_3579("entry", 5, 0)).all()

    def test_memmap_lazy_stack_format(self, tmp_path):
        # #3579: a stack that finds a member left by a longer save records its
        # number of members, which a load reads only with the save id that the
        # top-level meta.json records.
        def saved(n):
            return TensorDict(
                s=lazy_stack([TensorDict(a=torch.zeros(2))] * n), batch_size=[n]
            )

        def meta(*path):
            with open(tmp_path.joinpath(*path, "meta.json")) as f:
                return json.load(f)

        saved(5).memmap(tmp_path)
        # a save that leaves no stale member writes no new entry
        assert "_completed_save" not in meta()
        assert "num_members" not in meta("s")
        assert "save_id" not in meta("s")
        saved(3).memmap(tmp_path)
        top, stack = meta(), meta("s")
        assert top["_format_version"] == stack["_format_version"] == 1
        assert stack["num_members"] == 3
        assert top["_completed_save"] == stack["save_id"]
        # a save without a lazy stack writes no save id
        TensorDict(a=torch.zeros(3), batch_size=[3]).memmap(tmp_path / "flat")
        assert "_completed_save" not in meta("flat")

        # an entry named like the record keeps its entry
        def named(n):
            return TensorDict(
                {
                    "_completed_save": torch.zeros(n),
                    "s": lazy_stack([TensorDict()] * n),
                },
                batch_size=[n],
            )

        named(5).memmap(tmp_path / "named")
        named(3).memmap(tmp_path / "named")
        assert "num_members" in meta("named", "s")
        assert meta("named")["_completed_save"]["shape"] == [3]

    @pytest.mark.parametrize("route", ["memmap", "memmap_like", "save"])
    @pytest.mark.parametrize("num_threads", [0, 2])
    @pytest.mark.parametrize("stack_dim", [0, 1])
    def test_memmap_lazy_stack_of_tensorclass(
        self, tmp_path, route, num_threads, stack_dim
    ):
        # #3921: the out-of-place routes return a lazy stack of the members,
        # as memmap_() does, instead of raising after the files are written
        def stack(n=2, first=0):
            return LazyStackedTensorDict(
                *[
                    _Pair(
                        x=torch.full((2, 3), i), y=torch.full((2,), i), batch_size=[2]
                    )
                    for i in range(first, first + n)
                ],
                stack_dim=stack_dim,
            )

        def call(td, path):
            return getattr(td, route)(path, num_threads=num_threads)

        out = call(stack(), tmp_path / "s")
        assert type(out) is LazyStackedTensorDict
        assert out.stack_dim == stack_dim
        assert out.is_memmap() and out.is_locked
        assert all(type(td) is _Pair for td in out.tensordicts)
        assert all(td.is_memmap() for td in out.tensordicts)
        if route != "memmap_like":
            assert (out == stack()).all()
        loaded = TensorDict.load_memmap(tmp_path / "s")
        assert type(loaded) is LazyStackedTensorDict
        assert all(type(td) is _Pair for td in loaded.tensordicts)
        assert (loaded == out).all()
        # a TensorDict that holds the stack
        parent = TensorDict(s=stack(), batch_size=stack().batch_size)
        out = call(parent, tmp_path / "p")
        assert type(out["s"]) is LazyStackedTensorDict
        if route != "memmap_like":
            assert (out == parent).all()
        # a save over a longer stack: the load reads the new members only
        stack(3).memmap_(tmp_path / "long")
        out = call(stack(first=7), tmp_path / "long")
        loaded = TensorDict.load_memmap(tmp_path / "long")
        assert len(loaded.tensordicts) == 2
        assert (loaded == out).all()

    @pytest.mark.parametrize("route", ["memmap", "memmap_like", "save"])
    def test_memmap_lazy_stack_of_same_metadata(self, tmp_path, route):
        # #3921: lazy_stack merges equal MetaData members into one MetaData;
        # the out-of-place routes keep the lazy stack, as memmap_() does
        cfg = {"lr": 0.1}
        out = getattr(LazyStackedTensorDict(MetaData(cfg), MetaData(cfg)), route)(
            tmp_path / "s"
        )
        assert type(out) is LazyStackedTensorDict
        assert out.is_memmap() and out.is_locked
        assert [type(td) for td in out.tensordicts] == [MetaData, MetaData]
        assert [td.data for td in out.tensordicts] == [cfg, cfg]
        loaded = TensorDict.load_memmap(tmp_path / "s")
        assert type(loaded) is LazyStackedTensorDict
        assert [td.data for td in loaded.tensordicts] == [cfg, cfg]
        parent = TensorDict(
            m=LazyStackedTensorDict(MetaData(cfg), MetaData(cfg)), batch_size=[2]
        )
        out = getattr(parent, route)(tmp_path / "p")
        assert type(out.get("m")) is LazyStackedTensorDict
        assert [td.data for td in out.get("m").tensordicts] == [cfg, cfg]

    @pytest.mark.parametrize("route", ["memmap", "memmap_like", "save"])
    @pytest.mark.parametrize("num_threads", [0, 2])
    def test_memmap_lazy_stack_of_tensorclass_own_setattr(
        self, tmp_path, route, num_threads
    ):
        # #3921: a tensorclass whose __setattr__ accepts _device already
        # returns that class from the out-of-place routes; it still does
        def stack():
            return LazyStackedTensorDict(
                _ObjectSetattr3921(x=torch.zeros(3)),
                _ObjectSetattr3921(x=torch.ones(3)),
            )

        def call(td, path):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", "The method", UserWarning)
                return getattr(td, route)(path, num_threads=num_threads)

        out = call(stack(), tmp_path / "s")
        assert type(out) is _ObjectSetattr3921
        assert out.is_memmap() and out.is_locked
        if route != "memmap_like":
            assert (out.x == torch.stack([torch.zeros(3), torch.ones(3)])).all()
        out = call(TensorDict(s=stack(), batch_size=[2]), tmp_path / "p")
        assert type(out["s"]) is _ObjectSetattr3921


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
