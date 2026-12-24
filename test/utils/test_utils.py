# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import ast
import collections
import contextvars
import functools
import gc
import importlib
import inspect
import itertools
import json
import os
import pkgutil
import queue
import random
import re
import signal
import subprocess
import sys
import sysconfig
import threading
import time
import types
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import pyvers
import tensordict
import tensordict._td
import tensordict.tensordict
import torch
from _utils_internal import get_available_devices, LockContention
from tensordict import (
    _deprecation,
    assert_close,
    KEY_SEPARATOR,
    lazy_stack,
    NonTensorData,
    set_printoptions,
    TensorClass,
    tensorclass,
    TensorDict,
    UnbatchedTensor,
    unravel_key,
    unravel_key_list,
    unravel_key_to_tuple,
)
from tensordict._indexing import _slice_length, convert_ellipsis_to_idx
from tensordict._tensorcollection import TensorCollection
from tensordict.utils import (
    _cache_while_locked,
    _can_defer_dynamo,
    _check_recursive_properties,
    _get_shared_executor,
    _getitem_batch_size,
    _make_cache_key,
    _pin_mem,
    _TensorDictPropertyError,
    _unravel_key_to_tuple,
    _unravel_keys,
    expand_as_right,
    isin,
    parse_tensor_dict_string,
    remove_duplicates,
    timeit,
)


def test_timeit_preserves_both_updates(monkeypatch):
    race = LockContention(monkeypatch, timeit, "_lock")

    class Count(int):
        def __add__(self, other):
            race.pause()
            return super().__add__(other)

    monkeypatch.setattr(timeit, "_REG", {"step": [0.0, 0.0, Count(0)]})

    def step():
        with timeit("step"):
            pass

    race.run(step, step)
    assert timeit._REG["step"][2] == 2


def test_concurrent_timeit(monkeypatch):
    monkeypatch.setattr(timeit, "_REG", {})
    clock = threading.local()
    monkeypatch.setattr(
        tensordict.utils,
        "time",
        types.SimpleNamespace(time=lambda: clock.now, perf_counter=lambda: clock.now),
    )
    start = threading.Barrier(8, timeout=10)

    @timeit("step")
    def step(nested=False):
        if nested:
            start.wait()
            clock.now += 1
            step()
        clock.now += 1

    def run(offset):
        clock.now = offset * 10000
        step(nested=True)
        for _ in range(1000):
            step()

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(run, range(8)))
    assert timeit._REG["step"] == [1004 / 1002, 8 * 1004, 8 * 1002]
    timeit.erase()
    assert timeit._REG["step"] == [0, 0, 0]


def test_timeit_interleaved_generators(monkeypatch):
    # Timers held across a yield exit in another order than they entered:
    # each must record its own duration.
    monkeypatch.setattr(timeit, "_REG", {})
    clock = types.SimpleNamespace(now=0.0)
    monkeypatch.setattr(
        tensordict.utils,
        "time",
        types.SimpleNamespace(time=lambda: clock.now, perf_counter=lambda: clock.now),
    )

    def gen(name):
        with timeit(name):
            yield

    x, y = gen("x"), gen("y")
    next(x)
    clock.now = 1.0
    next(y)
    clock.now = 3.0
    next(x, None)
    clock.now = 7.0
    next(y, None)
    assert timeit._REG == {"x": [3.0, 3.0, 1], "y": [6.0, 6.0, 1]}


def test_timeit_subclass_decorator_keeps_its_instance(monkeypatch):
    # A subclass used as a decorator times each call with the instance it was
    # given: its __init__ may take other arguments, and its instance may hold
    # state.
    monkeypatch.setattr(timeit, "_REG", {})
    seen = []

    class Scaled(timeit):
        def __init__(self, name, scale):
            super().__init__(name)
            self.scale = scale

        def __exit__(self, *exc):
            seen.append(self.scale)
            return super().__exit__(*exc)

    @Scaled("scaled", 2.0)
    def f(x):
        return x + 1

    assert [f(1), f(2)] == [2, 3]
    assert seen == [2.0, 2.0]
    assert timeit._REG["scaled"][2] == 2


@pytest.mark.skipif(
    sys.platform != "linux", reason="forks a process that runs other threads"
)
def test_timeit_lock_reset_after_fork(monkeypatch):
    # After a fork while another thread holds the timeit lock, the child's
    # next timeit exit, print or erase must not wait for that thread, which
    # does not exist in the child.
    monkeypatch.setattr(timeit, "_REG", {})
    held, release = threading.Event(), threading.Event()

    def hold():
        with timeit._lock:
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
                with timeit("child"):
                    pass
                timeit.print()
                timeit.erase()
                code = 0
            finally:
                os._exit(code)
    finally:
        release.set()
        thread.join()
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, status


@pytest.mark.skipif(sys.platform != "linux", reason="forks a process to catch a hang")
def test_timeit_reentry_from_signal_handler(monkeypatch):
    # A signal handler that uses timeit can run in the thread that holds the
    # timeit lock, here while timeit records the outer block: it must not
    # wait for itself.
    class HookedReg(dict):
        hook = None

        def setdefault(self, *args):
            hook, HookedReg.hook = HookedReg.hook, None
            if hook is not None:
                hook()
            return super().setdefault(*args)

    monkeypatch.setattr(timeit, "_REG", HookedReg())
    with warnings.catch_warnings():
        # Python 3.12+ warns about fork() in a process with threads
        warnings.simplefilter("ignore", DeprecationWarning)
        pid = os.fork()
    if pid == 0:
        code = 1
        try:
            # the child is killed, instead of hanging, if it waits
            signal.alarm(10)

            def handler(signum, frame):
                with timeit("handler"):
                    pass

            signal.signal(signal.SIGUSR1, handler)
            HookedReg.hook = lambda: signal.raise_signal(signal.SIGUSR1)
            with timeit("outer"):
                pass
            if timeit._REG["outer"][2] == 1 and timeit._REG["handler"][2] == 1:
                code = 0
        finally:
            os._exit(code)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, status


@pytest.mark.parametrize("tensor", [torch.rand(2, 3, 4, 5), torch.rand(2, 3, 4, 5, 6)])
@pytest.mark.parametrize(
    "index1",
    [
        slice(None),
        slice(0, 1),
        0,
        [0],
        [0, 1],
        np.arange(2),
        torch.arange(2),
        [True, True],
        Ellipsis,
    ],
)
@pytest.mark.parametrize(
    "index2",
    [
        slice(None),
        slice(1, 3, 1),
        slice(-3, -1),
        0,
        [0],
        [0, 1],
        np.arange(0, 1),
        torch.arange(2),
        range(2),
        torch.tensor([[0, 1], [0, 1]]),
        [True, False, True],
        Ellipsis,
    ],
)
@pytest.mark.parametrize(
    "index3",
    [
        slice(None),
        slice(1, 3, 1),
        slice(-3, -1),
        0,
        [0],
        [0, 1],
        np.arange(1, 3),
        torch.arange(2),
        range(2),
        torch.tensor([[0, 1], [0, 1]]),
        [True, False, True, False],
        Ellipsis,
    ],
)
@pytest.mark.parametrize(
    "index4",
    [
        slice(None),
        slice(0, 4, 2),
        slice(-4, -2),
        0,
        [0],
        [0, 1],
        np.arange(0, 4, 2),
        torch.arange(2),
        range(2),
        torch.tensor([[0, 1], [0, 1]]),
        [True, False, False, False, True],
        Ellipsis,
    ],
)
def test_getitem_batch_size(tensor, index1, index2, index3, index4):
    # cannot have 2 ellipsis
    if (index1 is Ellipsis) + (index2 is Ellipsis) + (index3 is Ellipsis) + (
        index4 is Ellipsis
    ) > 1:
        pytest.skip("cannot have more than one ellipsis in an index.")
    if (index1 is Ellipsis) + (index2 is Ellipsis) + (index3 is Ellipsis) + (
        index4 is Ellipsis
    ) == 1 and tensor.ndim == 5:
        pytest.skip("index possibly incompatible with tensor shape.")
    index = (index1, index2, index3, index4)
    index = convert_ellipsis_to_idx(index, tensor.shape)
    assert tensor[index].shape == _getitem_batch_size(tensor.shape, index), index


@pytest.mark.parametrize("tensor", [torch.rand(2, 3, 4, 5), torch.rand(2, 3, 4, 5, 6)])
@pytest.mark.parametrize("idx", range(3))
@pytest.mark.parametrize("ndim", range(1, 4))
@pytest.mark.parametrize("slice_leading_dims", [True, False])
def test_getitem_batch_size_mask(tensor, idx, ndim, slice_leading_dims):
    # test n-dimensional boolean masks are handled correctly
    if idx + ndim > 4:
        pytest.skip(
            "Not enough dimensions in test tensor for this combination of parameters"
        )
    mask_shape = (2, 3, 4, 5)[idx : idx + ndim]
    mask = torch.randint(2, mask_shape, dtype=torch.bool)
    if slice_leading_dims:
        index = (slice(None),) * idx + (mask,)
    else:
        index = (0,) * idx + (mask,)
    index = convert_ellipsis_to_idx(index, tensor.shape)
    assert tensor[index].shape == _getitem_batch_size(tensor.shape, index), index


@pytest.mark.parametrize(
    "index",
    [
        [np.True_, np.False_, np.True_],
        np.array([True, False, True]),
        (slice(None), [[0, 1], [1, 2]]),
        ([[True, False, True, False], [False, True, False, True], [True] * 4],),
        True,
        False,
        (slice(None), False),
        (True, [0, 2]),
        (True, slice(None), [0, 1]),
        (torch.ones(3, 4, dtype=torch.bool), Ellipsis),
        (Ellipsis, torch.ones(4, 5, dtype=torch.bool)),
        (slice(None), [2], None, torch.tensor([2])),
        # torch reads a uint8 tensor as a mask (deprecated)
        torch.tensor([1, 0, 2], dtype=torch.uint8),
        (slice(None), torch.tensor([[0, 1, 1, 0, 1]] * 4, dtype=torch.uint8)),
        (Ellipsis, torch.tensor(1, dtype=torch.uint8)),
        (torch.ones(3, 4, dtype=torch.uint8), Ellipsis),
        # torch reads a 0-d integer index as an int, not as an advanced index
        (torch.tensor(1), slice(None), [0, 1]),
        (np.array(1), slice(None), [0, 1]),
        ([0, 1], slice(None), torch.tensor(1)),
    ],
)
def test_getitem_batch_size_index_types(index):
    tensor = torch.zeros(3, 4, 5)
    expected = tensor[index].shape
    index = convert_ellipsis_to_idx(index, tensor.shape)
    assert _getitem_batch_size(tensor.shape, index) == expected


@pytest.mark.parametrize("index", [np.True_, (slice(None), np.False_)])
def test_getitem_batch_size_numpy_bool_scalar(index):
    with pytest.raises(IndexError, match="NumPy bool"):
        _getitem_batch_size(torch.Size([3, 4]), index)


@pytest.mark.parametrize(
    "index",
    [
        Ellipsis,
        (Ellipsis, 0),
        (None, Ellipsis, None),
        (torch.ones(3, 4, dtype=torch.bool), Ellipsis),
        ([0, 1], Ellipsis, [0, 1]),
    ],
)
def test_getitem_batch_size_ellipsis(index):
    # the Ellipsis does not need to be converted first
    tensor = torch.zeros(3, 4, 5)
    assert _getitem_batch_size(tensor.shape, index) == tensor[index].shape


def test_slice_length_symbolic(monkeypatch):
    # gh-2889: the formula that torch.compile takes, on ints, gives the length
    # that slice.indices gives, also for a negative step, which a TensorDict
    # without tensor leaves takes
    monkeypatch.setattr(tensordict._indexing, "is_dynamo_compiling", lambda: True)
    bounds = [None, -12, -7, -3, -1, 0, 1, 2, 3, 7, 12]
    for n in range(9):
        for start, stop, step in itertools.product(
            bounds, bounds, [None, 1, 2, 3, -1, -2, -3]
        ):
            index = slice(start, stop, step)
            assert _slice_length(index, n) == len(range(n)[index]), (index, n)


@pytest.fixture
def check_invariants(monkeypatch):
    # what the TD_CHECK_INVARIANTS environment variable turns on
    monkeypatch.setattr(tensordict._td, "_CHECK_INVARIANTS", True)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        (
            {"source": {"a": torch.zeros(3)}, "batch_size": torch.Size([4])},
            "does not start with the batch size",
        ),
        (
            {
                "source": {"a": TensorDict(batch_size=[3])},
                "batch_size": torch.Size([4]),
            },
            "does not start with the batch size",
        ),
        (
            {
                "source": {"a": torch.zeros(4)},
                "batch_size": torch.Size([4]),
                "names": ["x", "y"],
            },
            "dim names",
        ),
        ({"source": {"a": torch.zeros(4)}, "batch_size": [4]}, "not a torch.Size"),
    ],
)
def test_check_invariants_raises(check_invariants, kwargs, match):
    with pytest.raises(AssertionError, match=match):
        TensorDict._new_unsafe(**kwargs)


def test_check_invariants_valid(check_invariants):
    td = TensorDict(
        a=torch.zeros(4, 3),
        nested=TensorDict(b=torch.zeros(4, 3, 2), batch_size=[4, 3, 2]),
        batch_size=[4, 3],
        names=["x", "y"],
    )
    # these are built with _new_unsafe
    td[0], td[:, [0, 2]], td.clone(), td.apply(lambda x: x + 1)
    # unbatched entries and values without a shape are not checked
    TensorDict._new_unsafe(
        {"u": UnbatchedTensor(torch.zeros(5)), "t": (torch.zeros(4),)},
        batch_size=torch.Size([4]),
    )


@pytest.mark.parametrize("name", ["min", "max", "cummin", "cummax"])
@pytest.mark.parametrize("dim", [0, 1])
def test_check_invariants_reduction_with_indices(check_invariants, name, dim):
    td = TensorDict(a=torch.randn(4, 3, 2), batch_size=[4, 3])
    out = getattr(td, name)(dim=dim, return_indices=True)
    expected = getattr(td["a"], name)(dim=dim)
    assert (out.values["a"] == expected.values).all()
    assert (out.indices["a"] == expected.indices).all()


def test_make_cache_key():
    Q = torch.rand(3)
    V = torch.zeros(2)
    args = (1, (2, 3), Q)
    kwargs = {"a": V, "b": "c", "d": ("e", "f")}
    assert _make_cache_key(args, kwargs) == (
        (1, (2, 3), id(Q)),
        (("a", id(V)), ("b", "c"), ("d", ("e", "f"))),
    )


def _new_is_leaf(tensors_only):
    # a new function at each call, as a lambda or a closure in user code
    def is_leaf(cls):
        return issubclass(cls, torch.Tensor) if tensors_only else True

    return is_leaf


def _locked_td_counting_cached_calls():
    calls = []

    class CountingTD(TensorDict):
        @_cache_while_locked
        def cached(self, *args, **kwargs):
            calls.append(None)
            return [len(calls)]

    return CountingTD(a=torch.zeros(3)).lock_(), calls


def test_cache_while_locked_freed_function():
    # #3608: the cache keyed a function by its id(). Once the function is
    # freed, the next one can get the same id(), and must not get its result.
    td = TensorDict(a=TensorDict(b=torch.zeros(3)), c=torch.ones(3)).lock_()
    for _ in range(10):
        is_leaf = _new_is_leaf(tensors_only=False)
        assert sorted(td.flatten_keys(is_leaf=is_leaf).keys()) == ["a", "c"]
        del is_leaf
        is_leaf = _new_is_leaf(tensors_only=True)
        assert sorted(td.flatten_keys(is_leaf=is_leaf).keys()) == ["a.b", "c"]
        del is_leaf


def test_cache_while_locked_skips_callables():
    # #3608: a call with a callable argument is computed at each call, and
    # nothing is stored for it.
    class IsLeaf:
        def method(self, cls):
            return True

        __call__ = method

    is_leaf = _new_is_leaf(tensors_only=True)
    ref = weakref.ref(is_leaf)
    td, calls = _locked_td_counting_cached_calls()
    for args, kwargs in [
        ((), {"is_leaf": is_leaf}),
        ((is_leaf,), {}),
        (("a", (1, [is_leaf])), {"default": 0.5}),
        ((), {"is_leaf": lambda cls: True}),
        ((), {"is_leaf": IsLeaf().method}),
        ((), {"is_leaf": functools.partial(is_leaf)}),
        ((), {"is_leaf": IsLeaf()}),
        ((), {"is_leaf": tensordict.base._default_is_leaf}),
    ]:
        assert _make_cache_key(args, kwargs) is None
        expected = len(calls) + 1
        assert td.cached(*args, **kwargs) == [expected]
        assert td.cached(*args, **kwargs) == [expected + 1]
        assert not td._cache["cached"]
    del is_leaf, args, kwargs
    gc.collect()
    assert ref() is None

    td = TensorDict(a=TensorDict(b=torch.zeros(3)), c=torch.ones(3)).lock_()
    for _ in range(100):
        out = td.flatten_keys(is_leaf=lambda cls: issubclass(cls, torch.Tensor))
        assert sorted(out.keys()) == ["a.b", "c"]
    assert not td._cache["flatten_keys"]


def test_cache_while_locked_hits():
    # #3608: a call without a callable argument is cached as before, under
    # the same key.
    class Unhashable(type):
        def __eq__(cls, other):
            return cls is other

    class OfUnhashableClass(metaclass=Unhashable):
        pass

    td, calls = _locked_td_counting_cached_calls()
    tensor, obj, flt, raw = torch.zeros(1), object(), 0.5, b"a"
    unhashable = OfUnhashableClass()
    for args, kwargs, key in [
        ((), {}, ((), ())),
        (("a",), {}, (("a",), ())),
        ((True, 1, ("a", "b"), ...), {}, ((True, 1, ("a", "b"), ...), ())),
        (
            (True, True),
            {"sorting_keys": ["a", ("b", "c")], "default": None},
            (
                (True, True),
                (("default", id(None)), ("sorting_keys", ("a", ("b", "c")))),
            ),
        ),
        (("a", flt, tensor), {}, (("a", id(flt), id(tensor)), ())),
        ((obj, [td]), {"x": raw}, ((id(obj), (id(td),)), (("x", id(raw)),))),
        ((unhashable, [unhashable]), {}, ((id(unhashable), (id(unhashable),)), ())),
        ((), {"layout": torch.strided}, ((), (("layout", id(torch.strided)),))),
    ]:
        assert _make_cache_key(args, kwargs) == key
        expected = [len(calls) + 1]
        first = td.cached(*args, **kwargs)
        assert first == expected
        assert td.cached(*args, **kwargs) is first
        assert td._cache["cached"][key] is first
    assert len(td._cache["cached"]) == len(calls) == 8


@tensorclass
class _RecursivePropertiesTensorClass:
    tensor: torch.Tensor
    nested: TensorDict
    metadata: str


def _valid_nested_recursive_properties_tree():
    td = TensorDict(
        {
            "tensor": torch.zeros(3, 2),
            "nested": TensorDict({"value": torch.ones(3, 4)}, batch_size=[3]),
        },
        batch_size=[3],
    )
    td["metadata"] = "value"
    return td


def _valid_lazy_recursive_properties_tree():
    left = _valid_nested_recursive_properties_tree()
    right = _valid_nested_recursive_properties_tree()
    return lazy_stack([left, right], 0)


def _valid_tensorclass_recursive_properties_tree():
    return _RecursivePropertiesTensorClass(
        tensor=torch.zeros(3, 2),
        nested=TensorDict({"value": torch.ones(3, 4)}, batch_size=[3]),
        metadata="value",
        batch_size=[3],
    )


@pytest.mark.parametrize(
    "make_tree",
    [
        _valid_nested_recursive_properties_tree,
        _valid_lazy_recursive_properties_tree,
        _valid_tensorclass_recursive_properties_tree,
    ],
    ids=["nested", "lazy-stack", "tensorclass"],
)
def test_check_recursive_properties_valid_tree(make_tree):
    assert _check_recursive_properties(make_tree())


def test_check_recursive_properties_stale_unbatched_metadata():
    td = TensorDict(
        {
            "tensor": torch.zeros(3),
        },
        batch_size=[3],
    )
    td._set_str(
        "unbatched",
        UnbatchedTensor(torch.ones(())),
        inplace=False,
        validated=True,
    )

    assert not _check_recursive_properties(td, raise_exception=False)
    with pytest.raises(
        _TensorDictPropertyError,
        match=r"Batch-size mismatch.*\('unbatched',\)",
    ):
        _check_recursive_properties(td)


def test_check_recursive_properties_device_mismatch():
    td = TensorDict({"tensor": torch.zeros(3)}, batch_size=[3])
    td._device = torch.device("meta")

    with pytest.raises(
        _TensorDictPropertyError,
        match="Device mismatch: parent device=meta, leaf device=cpu",
    ):
        _check_recursive_properties(td)


def test_check_recursive_properties_lock_mismatch():
    nested = TensorDict({"value": torch.ones(3)}, batch_size=[3])
    td = TensorDict({"nested": nested}, batch_size=[3]).lock_()
    nested._is_locked = False

    with pytest.raises(
        _TensorDictPropertyError,
        match=r"Lock mismatch.*\('nested',\)",
    ):
        _check_recursive_properties(td)


def test_check_recursive_properties_names_mismatch():
    td = TensorDict(
        {
            "tensor": torch.zeros(3),
            "nested": TensorDict({"value": torch.ones(3)}, batch_size=[3]),
        },
        batch_size=[3],
        names=["batch"],
    )
    td["nested"].rename_("other")

    with pytest.raises(
        _TensorDictPropertyError,
        match=r"Names mismatch.*\('nested',\)",
    ):
        _check_recursive_properties(td)


def test_check_recursive_properties_lazy_stack_unbatched_metadata():
    data = torch.ones(())
    td = TensorDict(
        {
            "tensor": torch.zeros(3),
            "unbatched": UnbatchedTensor(data, batch_size=[3]),
        },
        batch_size=[3],
    )
    result = lazy_stack([td, td], 0)

    assert result["unbatched"].batch_size == result.batch_size
    assert _check_recursive_properties(result)


# (key, unravel_key(key))
_VALID_KEYS = [
    ("a", "a"),
    (("a",), "a"),
    (("a", "b"), ("a", "b")),
    ((("a", "b"), "c"), ("a", "b", "c")),
    (("a", ("b", ("c",))), ("a", "b", "c")),
    ((("a",),), "a"),
]
# Tuples with a part that is neither a str nor a tuple of str unravel to ().
# TorchRL's Composite.__getitem__ relies on index tuples such as
# (slice(None), 0) unravelling to ().
_INVALID_TUPLE_KEYS = [
    ("a", 1),
    (("a", 1), "b"),
    ("a", ()),
    (),
    ((),),
    ("a", (1,), ("b",)),
    ("a", (slice(None),), ("b",)),
    (slice(None), 0),
    (0, Ellipsis),
]
_NON_TUPLE_INVALID_KEYS = [1, None, ["a"]]


@pytest.mark.parametrize("listtype", (list, tuple))
def test_unravel_key_list(listtype):
    keys_in = listtype(["a0", ("b0",), ("c0", ("d",))])
    keys_out = unravel_key_list(keys_in)
    assert keys_out == ["a0", "b0", ("c0", "d")]


@pytest.mark.parametrize("key", _INVALID_TUPLE_KEYS + _NON_TUPLE_INVALID_KEYS)
def test_unravel_key_list_invalid(key):
    with pytest.raises(RuntimeError, match="key should be a Sequence<NestedKey>"):
        unravel_key_list(["a", key])


@pytest.mark.parametrize("key,expected", _VALID_KEYS)
def test_unravel_key(key, expected):
    assert unravel_key(key) == expected


@pytest.mark.parametrize("key", _INVALID_TUPLE_KEYS)
def test_unravel_key_invalid_tuple(key):
    assert unravel_key(key) == ()


@pytest.mark.parametrize("key", _NON_TUPLE_INVALID_KEYS)
def test_unravel_key_invalid(key):
    with pytest.raises(RuntimeError, match="key should be a Sequence<NestedKey>"):
        unravel_key(key)


def test_unravel_keys():
    assert _unravel_keys(("a",)) == "a"
    assert _unravel_keys("a", ("b", ("c",)), ("d",)) == ("a", ("b", "c"), "d")


@pytest.mark.parametrize("key,expected", _VALID_KEYS)
def test_unravel_key_to_tuple(key, expected):
    expected = (expected,) if isinstance(expected, str) else expected
    assert unravel_key_to_tuple(key) == expected


@pytest.mark.parametrize("key", _INVALID_TUPLE_KEYS + _NON_TUPLE_INVALID_KEYS)
def test_unravel_key_to_tuple_invalid(key):
    assert unravel_key_to_tuple(key) == ()


def test_unravel_key_to_tuple_public():
    assert "unravel_key_to_tuple" in tensordict.__all__
    assert tensordict.unravel_key_to_tuple is tensordict.utils.unravel_key_to_tuple
    # The private name keeps working for current callers.
    assert _unravel_key_to_tuple is unravel_key_to_tuple


def test_TensorCollection_public():
    assert "TensorCollection" in tensordict.__all__
    assert tensordict.TensorCollection is TensorCollection

    class Data(tensordict.TensorClass):
        x: torch.Tensor

    td = TensorDict(x=torch.zeros(3), batch_size=[3])
    assert isinstance(td, tensordict.TensorCollection)
    assert isinstance(lazy_stack([td, td]), tensordict.TensorCollection)
    assert isinstance(Data(x=torch.zeros(3), batch_size=[3]), TensorCollection)
    assert not isinstance(torch.zeros(3), tensordict.TensorCollection)


def _reference_unravel_key_to_tuple(key):
    # What _unravel_key_to_tuple computes, written for clarity rather than speed.
    if isinstance(key, str):
        return (key,)
    if not isinstance(key, tuple):
        return ()
    parts = []
    for subkey in key:
        subkey = _reference_unravel_key_to_tuple(subkey)
        if not subkey:
            return ()
        parts.extend(subkey)
    return tuple(parts)


class _StrKey(str):
    pass


_KeyPair = collections.namedtuple("_KeyPair", ["first", "second"])
_VALID_LEAVES = ["a", "b", "", _StrKey("c")]
_INVALID_LEAVES = [0, None, slice(None), Ellipsis, (), ["a"]]


def _random_key(rng, depth=0):
    if depth == 3 or rng.random() < 0.4:
        if rng.random() < 0.85:
            return rng.choice(_VALID_LEAVES)
        return rng.choice(_INVALID_LEAVES)
    parts = tuple(_random_key(rng, depth + 1) for _ in range(rng.randint(1, 3)))
    if len(parts) == 2 and rng.random() < 0.2:
        return _KeyPair(*parts)
    return parts


def test_unravel_key_matches_reference():
    rng = random.Random(0)
    for _ in range(3000):
        key = _random_key(rng)
        expected = _reference_unravel_key_to_tuple(key)
        result = _unravel_key_to_tuple(key)
        assert result == expected, key
        assert type(result) is tuple, key
        # str subclasses are kept, as the C++ extension kept them
        assert [type(part) for part in result] == [type(part) for part in expected]
        if isinstance(key, (str, tuple)):
            expected_key = expected[0] if len(expected) == 1 else expected
            if isinstance(key, str):
                expected_key = key
            assert unravel_key(key) == expected_key, key
        else:
            with pytest.raises(RuntimeError, match="Sequence<NestedKey>"):
                unravel_key(key)


def _reference_unravel_key_list(keys):
    result = []
    for key in keys:
        if isinstance(key, str):
            result.append(key)
            continue
        if not isinstance(key, tuple):
            raise RuntimeError("key should be a Sequence<NestedKey>")
        parts = _reference_unravel_key_to_tuple(key)
        if not parts:
            raise RuntimeError("key should be a Sequence<NestedKey>")
        result.append(parts[0] if len(parts) == 1 else parts)
    return result


def _key_types(key):
    if isinstance(key, tuple):
        return (type(key), [type(part) for part in key])
    return type(key)


def test_unravel_key_list_matches_reference():
    rng = random.Random(1)
    for _ in range(2000):
        keys = [_random_key(rng) for _ in range(rng.randint(0, 4))]
        # flat tuples of str, including single ones
        keys += [
            tuple(rng.choice(_VALID_LEAVES) for _ in range(rng.randint(1, 3)))
            for _ in range(rng.randint(0, 4))
        ]
        rng.shuffle(keys)
        try:
            expected = _reference_unravel_key_list(keys)
        except RuntimeError:
            with pytest.raises(RuntimeError, match="Sequence<NestedKey>"):
                unravel_key_list(keys)
            continue
        result = unravel_key_list(keys)
        assert result == expected, keys
        assert [_key_types(key) for key in result] == [
            _key_types(key) for key in expected
        ], keys


def test_unravel_key_tuple_subclass():
    key = _KeyPair("a", ("b", "c"))
    assert _unravel_key_to_tuple(key) == ("a", "b", "c")
    flat = _KeyPair("a", "b")
    assert _unravel_key_to_tuple(flat) == ("a", "b")
    assert type(_unravel_key_to_tuple(flat)) is tuple


@pytest.mark.parametrize("keys", ["ab", iter(["a"]), {"a"}], ids=["str", "iter", "set"])
def test_unravel_key_list_rejects_non_sequences(keys):
    # "incompatible function arguments" is the C++ binding's wording, which
    # TorchRL's tests match.
    with pytest.raises(
        TypeError, match="incompatible function arguments.*list or a tuple of keys"
    ):
        unravel_key_list(keys)


def test_key_separator_is_the_flatten_keys_default():
    assert KEY_SEPARATOR == "."
    assert tensordict.utils.KEY_SEPARATOR is KEY_SEPARATOR
    # Every flatten_keys/unflatten_keys signature, stubs included, names the
    # constant as its default rather than repeating the literal.
    package = Path(tensordict.__file__).parent
    root = package.parent
    found, offenders = [], []
    for path in sorted([*package.rglob("*.py"), *package.rglob("*.pyi")]):
        for node in ast.walk(ast.parse(path.read_text())):
            if not (
                isinstance(node, ast.FunctionDef)
                and node.name in ("flatten_keys", "unflatten_keys")
            ):
                continue
            args = node.args.args
            defaults = dict(
                zip(
                    [arg.arg for arg in args][-len(node.args.defaults) :],
                    node.args.defaults,
                )
            )
            if "separator" not in defaults:
                continue
            location = f"{path.relative_to(root)}:{node.lineno}"
            found.append(location)
            default = defaults["separator"]
            if not (isinstance(default, ast.Name) and default.id == "KEY_SEPARATOR"):
                offenders.append(f"{location}: {ast.unparse(default)}")
    assert len(found) >= 16, found
    assert not offenders, "\n".join(offenders)
    for cls in (
        tensordict.TensorDictBase,
        tensordict.TensorDict,
        tensordict.LazyStackedTensorDict,
        tensordict.PersistentTensorDict,
        tensordict.TensorDictStore,
        tensordict.LazyStackedTensorDictStore,
        tensordict.TensorDictParams,
    ):
        for name in ("flatten_keys", "unflatten_keys"):
            parameters = inspect.signature(getattr(cls, name)).parameters
            assert parameters["separator"].default == KEY_SEPARATOR, (cls, name)


def test_C_module_is_deprecated():
    sys.modules.pop("tensordict._C", None)
    with pytest.warns(DeprecationWarning, match="tensordict._C is deprecated") as w:
        import tensordict._C as _C
    # The message names only public replacements.
    (message,) = [str(r.message) for r in w if "tensordict._C" in str(r.message)]
    assert "Use tensordict.unravel_key (also for unravel_keys)," in message
    assert "tensordict.unravel_key_list and" in message
    assert "tensordict.unravel_key_to_tuple (for _unravel_key_to_tuple)" in message
    assert "from tensordict.utils" not in message
    assert _C.unravel_key is unravel_key
    assert _C.unravel_key_list is unravel_key_list
    assert _C._unravel_key_to_tuple is _unravel_key_to_tuple
    # the C++ binding took a single key
    assert _C.unravel_keys(("a", ("b",))) == ("a", "b")


_NESTED_KEY_REPLACEMENT = (
    "isinstance(key, tensordict.NestedKey) (which rejects lists and accepts "
    "nested tuples)"
)
_SEQ_OF_NESTED_KEY_REPLACEMENT = (
    "isinstance(key, tensordict.NestedKey) on each key (which rejects lists "
    "and accepts nested tuples)"
)
# The deprecated names of tensordict.utils, with the private object that each
# one returns and what to use instead.
_DEPRECATED_UTILS_NAMES = {
    "BufferLegacy": ("_BufferLegacy", None),
    "KeyDependentDefaultDict": ("_KeyDependentDefaultDict", None),
    "NESTED_TENSOR_ERR": ("_NESTED_TENSOR_ERR", None),
    "NUMPY_TO_TORCH_DTYPE_DICT": ("_NUMPY_TO_TORCH_DTYPE_DICT", None),
    "TORCH_TO_NUMPY_DTYPE_DICT": ("_TORCH_TO_NUMPY_DTYPE_DICT", None),
    "cache": ("_cache_while_locked", None),
    "erase_cache": ("_erase_cache_first", None),
    "infer_size_impl": ("_infer_size_impl", None),
    "int_generator": ("_int_generator", None),
    "is_namedtuple": ("_is_namedtuple", None),
    "is_namedtuple_class": ("_is_namedtuple_class", None),
    "is_nested_key": ("_is_nested_key", _NESTED_KEY_REPLACEMENT),
    "is_seq_of_nested_key": ("_is_seq_of_nested_key", _SEQ_OF_NESTED_KEY_REPLACEMENT),
    "lock_blocked": ("_lock_blocked", None),
    "prod": ("_prod", "math.prod"),
    "strtobool": ("_strtobool", None),
    "unravel_keys": ("_unravel_keys", "unravel_key or unravel_key_list"),
}


def _deprecated_message_pattern(what, replacement):
    message = f"{what} is deprecated and will be removed in TensorDict 0.17."
    if replacement is not None:
        message += f" Use {replacement} instead."
    return "^" + re.escape(message) + "$"


@pytest.mark.parametrize(
    "name,private,replacement",
    [(name, *value) for name, value in _DEPRECATED_UTILS_NAMES.items()]
    + [
        (
            "convert_ellipsis_to_idx",
            tensordict._indexing.convert_ellipsis_to_idx,
            None,
        ),
        ("get_json_backend", tensordict._utils_key_json.get_json_backend, None),
        ("implement_for", pyvers.implement_for, "pyvers.implement_for"),
        (
            "json_dumps",
            tensordict._utils_key_json.json_dumps,
            "json.dumps or orjson.dumps",
        ),
        ("set_json_backend", tensordict._utils_key_json.set_json_backend, None),
    ],
)
def test_utils_deprecated_names(name, private, replacement):
    if isinstance(private, str):
        private = getattr(tensordict.utils, private)
    with pytest.warns(
        DeprecationWarning,
        match=_deprecated_message_pattern(f"tensordict.utils.{name}", replacement),
    ) as record:
        value = getattr(tensordict.utils, name)
    assert record[0].filename == __file__
    assert value is private


def test_utils_deprecated_names_behave_as_before():
    with pytest.warns(DeprecationWarning, match="tensordict.utils.prod"):
        from tensordict.utils import prod
    assert prod([2, 3, 4]) == 24
    assert prod(torch.Size([2, 3])) == 6
    assert prod([]) == 1
    with pytest.warns(DeprecationWarning, match="tensordict.utils.strtobool"):
        from tensordict.utils import strtobool
    assert strtobool("Yes") == 1
    assert strtobool("off") == 0
    with pytest.raises(ValueError, match="invalid truth value"):
        strtobool("maybe")
    with pytest.warns(DeprecationWarning, match="tensordict.utils.infer_size_impl"):
        from tensordict.utils import infer_size_impl
    assert infer_size_impl([2, -1], 6) == [2, 3]
    with pytest.warns(DeprecationWarning, match="tensordict.utils.is_nested_key"):
        from tensordict.utils import is_nested_key
    with pytest.warns(
        DeprecationWarning, match="tensordict.utils.is_seq_of_nested_key"
    ):
        from tensordict.utils import is_seq_of_nested_key
    # Unlike NestedKey, lists are nested keys and nested tuples are not.
    assert is_nested_key(["a", "b"])
    assert not is_nested_key(("a", ("b",)))
    assert is_seq_of_nested_key([("a", "b"), "c"])


def test_utils_buffer_is_torch_buffer():
    # tensordict.utils.Buffer is torch.nn.Buffer, and reading it does not warn.
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        buffer_cls = tensordict.utils.Buffer
    assert buffer_cls is torch.nn.Buffer
    tensor = torch.zeros(3)
    assert isinstance(torch.nn.Buffer(tensor), buffer_cls)
    buffer = buffer_cls(tensor, persistent=False)
    assert isinstance(buffer, torch.nn.Buffer)
    assert not buffer.persistent
    torch.testing.assert_close(buffer, tensor)


def test_tensordict_module_deprecated_names():
    legacy_module = tensordict.tensordict
    # Importing the legacy module, and the names that it still exports, does not warn.
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        importlib.reload(legacy_module)
        from tensordict.tensordict import (  # noqa: F401
            assert_allclose_td,
            dense_stack_tds,
            expand_as_right,
            expand_right,
            is_tensor_collection,
            is_tensorclass,
            LazyStackedTensorDict,
            make_tensordict,
            MemoryMappedTensor,
            merge_tensordicts,
            NestedKey,
            NO_DEFAULT,
            pad,
            pad_sequence,
            TensorDict,
            TensorDictBase,
        )
    assert legacy_module.TensorDict is TensorDict

    deprecated = {
        name: value
        for name, value in _DEPRECATED_UTILS_NAMES.items()
        if name
        in (
            "cache",
            "erase_cache",
            "infer_size_impl",
            "int_generator",
            "is_nested_key",
            "is_seq_of_nested_key",
            "lock_blocked",
        )
    }
    deprecated["convert_ellipsis_to_idx"] = (
        tensordict._indexing.convert_ellipsis_to_idx,
        None,
    )
    deprecated["implement_for"] = (pyvers.implement_for, "pyvers.implement_for")
    for name, (private, replacement) in deprecated.items():
        if isinstance(private, str):
            private = getattr(tensordict.utils, private)
        with pytest.warns(
            DeprecationWarning,
            match=_deprecated_message_pattern(
                f"tensordict.tensordict.{name}", replacement
            ),
        ) as record:
            value = getattr(legacy_module, name)
        assert record[0].filename == __file__
        assert value is private


class TestDeprecationHelpers:
    def test_warn_deprecated(self):
        with pytest.warns(
            DeprecationWarning,
            match=r"^old\(\) is deprecated and will be removed in TensorDict 0\.17\. "
            r"Use new\(\) instead\.$",
        ) as record:
            _deprecation.warn_deprecated(
                "old()", removal="0.17", replacement="new()", stacklevel=1
            )
        assert record[0].filename == __file__

    def test_warn_deprecated_env_var(self):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            _deprecation.warn_deprecated_env_var(
                "OLD", "0", removal="0.17", replacement="new()"
            )
        assert len(record) == 1
        # A FutureWarning, which Python's default filters show
        assert record[0].category is FutureWarning
        assert str(record[0].message) == (
            "OLD=0 is deprecated and will be removed in TensorDict 0.17. "
            "Use new() instead."
        )
        assert record[0].filename == __file__

    def test_deprecated(self):
        @_deprecation.deprecated("old()", removal="0.17")
        def old(x):
            """Adds one."""
            return x + 1

        assert old.__name__ == "old"
        assert old.__doc__ == "Adds one."
        with pytest.warns(
            DeprecationWarning,
            match=r"^old\(\) is deprecated and will be removed in TensorDict 0\.17\.$",
        ) as record:
            assert old(1) == 2
        # The warning points to the caller of the deprecated function.
        assert record[0].filename == __file__

    def test_deprecated_attributes(self):
        module = types.ModuleType("mod")
        module.__getattr__ = _deprecation.deprecated_attributes(
            "mod", {"old": (1, "mod.new")}, removal="0.17"
        )
        with pytest.warns(
            DeprecationWarning,
            match=r"^mod\.old is deprecated and will be removed in TensorDict 0\.17\. "
            r"Use mod\.new instead\.$",
        ) as record:
            assert module.old == 1
        assert record[0].filename == __file__
        with pytest.raises(
            AttributeError, match="module 'mod' has no attribute 'other'"
        ):
            module.other


def _version_tuple(version):
    return tuple(int(part) for part in version.split(".")[:2])


# The phrases that name the release of a removal or of a default change, in
# messages, docstrings and docs. Line breaks and indentation may split them.
_DEADLINE_PATTERNS = (
    re.compile(r"removed\s+in\s+TensorDict\s+(\d+\.\d+)"),
    re.compile(r"TensorDict\s+(\d+\.\d+),\s+the\s+default\s+will\s+change"),
    re.compile(
        r"default\s+(?:will\s+change|will\s+become|becomes)\b[^.]*?\bin\s+"
        r"(?:TensorDict\s+)?(\d+\.\d+)"
    ),
)


def _deadlines(text):
    # Yields the offset and the version of each deadline phrase in text.
    for pattern in _DEADLINE_PATTERNS:
        for match in pattern.finditer(text):
            yield match.start(), match.group(1)


@pytest.mark.parametrize(
    "text,versions",
    [
        ("x is deprecated and will be removed in TensorDict 0.17.", ["0.17"]),
        ("is deprecated and will be removed in\n        TensorDict 0.17", ["0.17"]),
        (
            "Starting with TensorDict 0.16, the default will change to "
            "allow_pickle=False.",
            ["0.16"],
        ),
        ("the default will change to ``False`` in 0.16. Saves", ["0.16"]),
        ("the default becomes\n``x=False`` (which raises) in 0.16.", ["0.16"]),
        ("The default\nwill become ``False`` in TensorDict 0.16.", ["0.16"]),
        (".. deprecated:: 0.15", []),
        ("Since 0.15, the default is False. Set it in 0.16.", []),
    ],
)
def test_deprecation_deadline_phrases(text, versions):
    assert [version for _, version in _deadlines(text)] == versions


def test_deprecation_deadlines():
    # Every deprecation names the release that removes it, either as the
    # removal= argument of a tensordict._deprecation helper or as "removed in
    # TensorDict X.Y" in a message or docstring. Every announced default change
    # names the release that makes it, as "Starting with TensorDict X.Y, the
    # default will change" or "the default will change ... in X.Y". Once
    # version.txt reaches that release, the deprecated code has to go, the
    # default has to change, and the docs have to follow.
    package = Path(tensordict.__file__).parent
    root = package.parent
    version_file = root / "version.txt"
    if not version_file.exists():
        pytest.skip("version.txt is only available in a source checkout")
    current = _version_tuple(version_file.read_text().strip())
    deadlines = []
    for path in sorted([*package.rglob("*.py"), *package.rglob("*.pyi")]):
        for node in ast.walk(ast.parse(path.read_text())):
            if (
                isinstance(node, ast.keyword)
                and node.arg == "removal"
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                versions = [node.value.value]
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                versions = [version for _, version in _deadlines(node.value)]
            else:
                continue
            location = f"{path.relative_to(root)}:{node.lineno}"
            deadlines.extend((location, version) for version in versions)
    for path in [
        root / "README.md",
        *sorted((root / "docs" / "source").rglob("*.rst")),
    ]:
        text = path.read_text()
        for offset, version in _deadlines(text):
            line = text.count("\n", 0, offset) + 1
            deadlines.append((f"{path.relative_to(root)}:{line}", version))
    overdue = [
        f"{location}: {version}"
        for location, version in deadlines
        if _version_tuple(version) <= current
    ]
    assert not overdue, (
        f"version.txt is {'.'.join(map(str, current))}; remove these "
        "deprecations, or make these default changes and update their docs:\n"
        + "\n".join(overdue)
    )


def test_agent_skill(monkeypatch, tmp_path):
    # The guide for coding agents that the package ships: its code runs, and the
    # mistakes that it names are the ones that tensordict makes easy
    skill = Path(tensordict.__file__).parent / ".agents/skills/tensordict/SKILL.md"
    _, front_matter, guide = skill.read_text().split("---\n", 2)
    fields = dict(line.split(": ", 1) for line in front_matter.splitlines())
    # the rules of https://agentskills.io/specification
    assert list(fields) == ["name", "description"]
    assert fields["name"] == skill.parent.name
    assert len(fields["description"]) <= 1024

    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    monkeypatch.setattr(
        torch, "compile", functools.partial(torch.compile, backend="eager")
    )
    scope = {"__name__": __name__}
    exec("\n".join(re.findall(r"```python\n(.*?)```", guide, re.DOTALL)), scope)
    assert scope["one"].batch_size == (100,)
    assert scope["pair"].batch_size == (2, 8, 100)
    assert scope["atoms"].system.tolist() == [0] * 5 + [1] * 3
    torch.testing.assert_close(scope["centers"][1], scope["second"].pos.mean(0))
    p, path, load = scope["p"], scope["path"], scope["Particles"].load_memmap
    assert p.pos.dtype == scope["loaded"].pos.dtype == torch.float64
    trajectory = load(path)
    assert trajectory.batch_size == (20, 8, 100)
    assert (trajectory[-1] == p).all()
    trajectory.clone()[0] = p
    assert not (load(path)[0].pos == p.pos).any()
    trajectory[0] = p
    assert (load(path)[0].pos == p.pos).all()

    assert "`names`" in guide
    with pytest.raises(AttributeError, match="shadow=True"):
        exec("class Mesh(TensorClass):\n    names: torch.Tensor", scope)

    class Mesh(TensorClass, shadow=True):
        load: torch.Tensor
        index: torch.Tensor
        box: torch.Tensor
        info: object

    mesh = Mesh(
        load=torch.ones(2),
        index=torch.arange(2),
        box=UnbatchedTensor(torch.eye(3)),
        info=NonTensorData([1, 2, 3]),
        batch_size=[2],
    )
    assert mesh[0].box.shape == (3, 3)
    assert mesh[0].info == [1, 2, 3]
    assert mesh.replace(info=["a", "b"])[0].info == "a"
    assert mesh.to(torch.float64).index.dtype == torch.float64
    cast = mesh.to(torch.float64, cast_filter=tensordict.is_inexact)
    assert (cast.load.dtype, cast.index.dtype) == (torch.float64, torch.int64)
    with pytest.raises(ValueError, match="use the attribute"):
        mesh["load"]


def test_agent_plugin():
    # Claude Code and Codex install the guide as a plugin from the repository
    root = Path(__file__).parents[2]
    if not (root / "pyproject.toml").exists():
        pytest.skip("the plugin files are only available in a source checkout")
    marketplace = json.loads((root / ".claude-plugin/marketplace.json").read_text())
    (entry,) = marketplace["plugins"]
    # Claude Code rejects a relative source without the leading "./"
    assert entry["source"].startswith("./")
    plugin = root / entry["source"]
    manifest = json.loads((plugin / ".claude-plugin/plugin.json").read_text())
    assert marketplace["name"] == entry["name"] == manifest["name"] == "tensordict"
    guides = [path.relative_to(plugin) for path in plugin.rglob("SKILL.md")]
    assert guides == [Path("skills/tensordict/SKILL.md")]


# Warning hygiene (#3232). Python builds a warning's message before it
# looks at the filters, and shows a warning once per call site and message
# text. A message that holds a runtime value, such as an index, a tensor or a
# shape, pays for its repr on every call, even when the warning is filtered
# out, and warns again for each new value.

# The arguments that hold the message text, by position and keyword, of
# warnings.warn and of the helpers in tensordict/_deprecation.py.
_WARNING_MESSAGE_ARGS = {
    "warn": ((0,), ("message",)),
    "warn_deprecated": ((0,), ("what", "replacement")),
    "deprecation_message": ((0,), ("what", "replacement")),
    "warn_deprecated_env_var": ((0, 1), ("name", "value", "replacement")),
    "deprecated": ((0,), ("what", "replacement")),
}
# The allow-list: what a warning message may interpolate. Names of types,
# classes and functions (x.__name__, type(x)); variables and attributes that
# hold keys, names, methods, ops, functions, attributes or options, by their
# name; and constants: literals, UPPER_CASE names, and local variables that
# hold only allowed values. str(), repr(), sorted(), list(), tuple(), map(),
# "sep".join() and str.format() pass their arguments through.
_WARNING_SAFE_ATTRS = frozenset({"__name__", "__qualname__", "__module__"})
_WARNING_SAFE_NAMES = re.compile(
    r"_*(\w+_)?(key|name|method|op|func|attr|option|what)s?_*|_*[A-Z][A-Z0-9_]*"
)
_WARNING_PASS_THROUGH = frozenset(
    {"str", "repr", "sorted", "list", "tuple", "join", "format"}
)
# The exemptions: parts that the rules above flag but whose value is bounded
# and cheap to print, by "path:function" of the call site and the part's text.
_WARNING_EXEMPT = {
    # constants, key and field names, and string templates
    "tensordict/_contextlib.py:_warn_kept_in_place": {"result"},
    "tensordict/tensorclass.py:_set": {"type(self)._set_dict_warn_msg"},
    "tensordict/typedtensordict.py:_warn_missing_required": {
        "call",
        "cls.__required_keys__.difference(keys)",
        "opt_out",
    },
    "tensordict/base.py:_warn_update_skipped": {"skipped"},
    "tensordict/_base/convert.py:_warn_structseq_keys": {
        "range(len(obj))",
        "obj_type.__match_args__",
    },
    "tensordict/tensorclass.py:_warn_get_through_tensor": {
        "_key_through_leaf_error(key, 1, entry)"
    },
    "tensordict/nn/cudagraphs.py:_warn_if_interaction_type_changed": {
        "self._graph_interaction_types",
        "self._interaction_types()",
    },
    # an environment variable's value, warned once at import
    "tensordict/base.py:<module>": {"os.environ"},
    "tensordict/nn/functional_modules.py:<module>": {"os.environ"},
    # small ints, dims, dtypes, bools and file names
    "tensordict/_base/reductions.py:_warn_negative_dim_with_reduce": {"dim"},
    "tensordict/_base/reductions.py:_warn_tuple_dim": {"dim"},
    "tensordict/_base/serialization.py:consolidate": {"filename"},
    "tensordict/_td_memmap.py:_warn_if_existing_file_smaller": {
        "filename",
        "os.path.getsize(filename)",
        "value.dtype.itemsize * numel",
        "value.dtype",
    },
    "tensordict/base.py:_warn_names_length": {"batch_dims"},
    "tensordict/utils.py:_warn_batch_dims_ignored": {"batch_dims"},
    "tensordict/base.py:_warn_tuple_dtype": {
        "torch.as_tensor(array).dtype",
        "torch.get_default_dtype()",
        "{torch.float16: torch.complex32, torch.float32: torch.complex64}.get(new)",
    },
    "tensordict/base.py:_warn_unsupported_operand": {"result"},
    "tensordict/tensorclass.py:_warn_if_int_wraps": {"ctypes.c_longlong(val).value"},
    "tensordict/tensorclass.py:_warn_exclusive_flags": {
        "autocast",
        "nocast",
        "tensor_only",
    },
    "tensordict/tensorclass.py:_update_shared_nontensor": {
        "len(nontensor)",
        "len(val)",
    },
}


def _call_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _message_parts(call, assignments):
    # Yields the parts of the message of the warning call that are not allowed.
    positions, keywords = _WARNING_MESSAGE_ARGS[_call_name(call.func)]
    args = [call.args[i] for i in positions if i < len(call.args)]
    args += [k.value for k in call.keywords if k.arg in keywords]
    for arg in args:
        yield from _unsafe_parts(arg, assignments, frozenset())


def _unsafe_parts(node, assignments, safe):
    # Yields the parts of node that are not allowed. assignments maps each
    # name in scope to the values assigned to it; safe holds the names bound
    # by an enclosing comprehension over allowed values.
    children = []
    name = _call_name(node.func) if isinstance(node, ast.Call) else None
    if isinstance(node, ast.Constant):
        pass
    elif isinstance(node, ast.JoinedStr):
        children = node.values
    elif isinstance(node, ast.FormattedValue):
        children = [node.value]
    elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
        children = [node.left, node.right]
    elif isinstance(node, (ast.Tuple, ast.List)):
        children = node.elts
    elif isinstance(node, ast.IfExp):
        children = [node.body, node.orelse]
    elif isinstance(node, ast.BoolOp):
        children = node.values
    elif isinstance(node, ast.Subscript):
        children = [node.value]
    elif isinstance(node, (ast.GeneratorExp, ast.ListComp)):
        children = [gen.iter for gen in node.generators]
        targets = {
            target.id
            for gen in node.generators
            for target in ast.walk(gen.target)
            if isinstance(target, ast.Name)
        }
        yield from _unsafe_parts(node.elt, assignments, safe | targets)
    elif isinstance(node, ast.Attribute) and node.attr in _WARNING_SAFE_ATTRS:
        pass
    elif name == "type":
        pass
    elif name in _WARNING_MESSAGE_ARGS:
        yield from _message_parts(node, assignments)
    elif name == "map":
        children = node.args[1:]
    elif name in _WARNING_PASS_THROUGH:
        children = list(node.args)
        if name in ("join", "format") and isinstance(node.func, ast.Attribute):
            children.append(node.func.value)
    elif isinstance(node, (ast.Name, ast.Attribute)) and (
        _call_name(node) in safe or _WARNING_SAFE_NAMES.fullmatch(_call_name(node))
    ):
        pass
    elif isinstance(node, ast.Name) and node.id in assignments:
        # message = f"..." or op = "..." before the call: check what it holds
        children = assignments[node.id]
        assignments = {k: v for k, v in assignments.items() if k != node.id}
    else:
        yield node
    for child in children:
        yield from _unsafe_parts(child, assignments, safe)


def _warning_message_violations(path, root):
    # Lists the parts of the warning messages in path that are not allowed.
    tree = ast.parse(path.read_text())
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node

    def scopes(node):
        # the enclosing functions, innermost first, then the module
        while node is not tree:
            node = parents[node]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
                yield node

    assigned = collections.defaultdict(lambda: collections.defaultdict(list))
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)) and node.value:
            targets = [node.target]
        else:
            continue
        scope = next(scopes(node))
        for target in targets:
            for name in ast.walk(target):
                if isinstance(name, ast.Name):
                    assigned[scope][name.id].append(node.value)
    violations, reported = [], set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and _call_name(node.func) in _WARNING_MESSAGE_ARGS
        ):
            assignments = {}
            for scope in reversed(list(scopes(node))):
                assignments.update(assigned[scope])
            # warn(deprecation_message(...)): report each part once
            parts = [
                part
                for part in _message_parts(node, assignments)
                if part not in reported
            ]
            reported.update(parts)
            site = getattr(next(scopes(node)), "name", "<module>")
            exempt = _WARNING_EXEMPT.get(
                f"{path.relative_to(root).as_posix()}:{site}", ()
            )
            parts = [ast.unparse(part) for part in parts]
            parts = [part for part in parts if part not in exempt]
            if parts:
                location = f"{path.relative_to(root)}:{node.lineno}"
                violations.append(f"{location}: {', '.join(parts)}")
    return violations


def test_warning_messages_hold_no_runtime_values():
    # #3232: a warning's message interpolates only what the allow-list and
    # the exemptions above name. tensordict/_deprecation.py itself is skipped: its helpers pass on
    # the text that their callers give, which this test checks at each call.
    package = Path(tensordict.__file__).parent
    violations = []
    for path in sorted(package.rglob("*.py")):
        if path.name != "_deprecation.py":
            violations.extend(_warning_message_violations(path, package.parent))
    assert not violations, (
        "These warning messages interpolate a runtime value, whose repr is "
        "built on every call, even when the warning is filtered out, and which "
        "makes Python warn again for each new value (#3232). Name the kind of "
        "value in a fixed text instead:\n" + "\n".join(violations)
    )


def _distinct_masks(width, count=50):
    # count random boolean masks of the given width, distinct for width >= 16
    generator = torch.Generator().manual_seed(0)
    return list(torch.rand(count, width, generator=generator) > 0.5)


def _past_batch_dims_get():
    td = TensorDict(a=torch.zeros(8, 16), b=torch.zeros(8, 16), batch_size=[8])
    return (lambda mask: td[:, mask]), _distinct_masks(16)


def _past_batch_dims_set():
    td = TensorDict(a=torch.zeros(8, 16), b=torch.zeros(8, 16), batch_size=[8])

    def write(mask):
        td[:, mask] = 0.0

    return write, _distinct_masks(16)


def _no_batch_dims_set():
    td = TensorDict(a=torch.zeros(16), b=torch.zeros(16))

    def write(mask):
        td[mask] = 0.0

    return write, _distinct_masks(16)


def _lazy_split_sizes():
    td = lazy_stack([TensorDict(a=torch.zeros(3)) for _ in range(60)])
    return (lambda size: td.split([size, 1], 0)), range(1, 51)


def _non_tensor_expand():
    data = NonTensorData("a", batch_size=[2])
    return (lambda size: data.expand(size, 3)), range(1, 51)


# Each case returns a call and 50 values that make it warn with the same
# warning: an index past the batch dims (#3206), a write into a tensordict
# without batch dims (#3225), split sizes that do not add up (#2437) and a
# shape that torch.Tensor.expand rejects (#2421).
_WARNING_ONCE_CASES = [
    pytest.param(_past_batch_dims_get, id="td[:, mask]-past-batch-dims"),
    pytest.param(_past_batch_dims_set, id="td[:, mask]=v-past-batch-dims"),
    pytest.param(_no_batch_dims_set, id="td[mask]=v-no-batch-dims"),
    pytest.param(
        _lazy_split_sizes,
        id="LazyStackedTensorDict.split-sizes",
    ),
    pytest.param(
        _non_tensor_expand,
        id="NonTensorData.expand-shape",
    ),
]


@pytest.mark.parametrize("case", _WARNING_ONCE_CASES)
def test_warning_once_per_call_site(case):
    # #3232: the same warning, from one call site, with 50 values, warns once
    # under the default filters, not once per value.
    call, values = case()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("default")
        for value in values:
            call(value)
    messages = [str(w.message) for w in record]
    assert len(messages) == 1, (
        f"{len(messages)} warnings from one call site for {len(values)} "
        "values, instead of one: the message holds the value (#3232). The "
        "first two:\n" + "\n".join(messages[:2])
    )


def _from_list_batch_sizes():
    td = TensorDict(a=torch.zeros(3))
    return (lambda size: TensorDict.from_list([td, td], batch_size=[2, size])), range(
        1, 21
    )


def _empty_names_batch_sizes():
    td = TensorDict()
    return (lambda size: td.empty(batch_size=[size, 2], names=["a", "a"])), range(1, 21)


def _update_prefix_batch_sizes():
    def update(size):
        TensorDict(x=torch.ones(size)).update(
            TensorDict(x=torch.zeros(size), batch_size=[size]),
            update_batch_size=True,
        )

    return update, range(1, 21)


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(_from_list_batch_sizes, id="from_list-tensor-collections"),
        pytest.param(_empty_names_batch_sizes, id="empty-names"),
        pytest.param(_update_prefix_batch_sizes, id="update-prefix-batch-size"),
    ],
)
def test_future_warning_once_per_call_site(case):
    # #3256: these FutureWarnings printed the batch sizes of the call, so one
    # call site warned again for each new batch size.
    call, values = case()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("default")
        for value in values:
            call(value)
    messages = [str(w.message) for w in record]
    assert len(messages) == 1, "\n".join(messages[:2])


def _min_time_interleaved(calls, values, rounds=7):
    # The least time of each call over values, timed in turn in each round,
    # so that a change in the machine's load affects them alike.
    best = [float("inf")] * len(calls)
    for _ in range(rounds):
        for i, call in enumerate(calls):
            start = time.perf_counter()
            for value in values:
                call(value)
            best[i] = min(best[i], time.perf_counter() - start)
    return best


def _past_batch_dims_get_cost():
    td = TensorDict(a=torch.zeros(8, 256), b=torch.zeros(8, 256), batch_size=[8])
    plain = TensorDict(
        a=torch.zeros(8, 256), b=torch.zeros(8, 256), batch_size=[8, 256]
    )
    return (lambda mask: td[:, mask]), (lambda mask: plain[:, mask])


def _past_batch_dims_set_cost():
    td = TensorDict(a=torch.zeros(8, 256), b=torch.zeros(8, 256), batch_size=[8])
    plain = TensorDict(
        a=torch.zeros(8, 256), b=torch.zeros(8, 256), batch_size=[8, 256]
    )

    def write(mask):
        td[:, mask] = 0.0

    def write_plain(mask):
        plain[:, mask] = 0.0

    return write, write_plain


def _no_batch_dims_set_cost():
    td = TensorDict(a=torch.zeros(256), b=torch.zeros(256))
    plain = TensorDict(a=torch.zeros(256), b=torch.zeros(256), batch_size=[256])

    def write(mask):
        td[mask] = 0.0

    def write_plain(mask):
        plain[mask] = 0.0

    return write, write_plain


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(_past_batch_dims_get_cost, id="td[:, mask]-past-batch-dims"),
        pytest.param(_past_batch_dims_set_cost, id="td[:, mask]=v-past-batch-dims"),
        pytest.param(_no_batch_dims_set_cost, id="td[mask]=v-no-batch-dims"),
    ],
)
def test_ignored_warning_costs_little(case):
    # #3232: with the warning filtered out, a call that warns costs about as
    # much as the same index within the batch dims, which does not warn. The
    # message held the index, whose repr made each call 25 to 75 times slower.
    # A screen, with a generous bound: the call that warns also takes a
    # longer path to the leaves, 2 to 3 times as long as the plain call, and
    # more under load, so the bound is 10 times.
    warn_call, plain_call = case()
    masks = _distinct_masks(256)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warn_time, plain_time = _min_time_interleaved([warn_call, plain_call], masks)
    assert warn_time < 10 * plain_time, (
        f"With the warning ignored, the call that warns takes "
        f"{warn_time / len(masks) * 1e6:.0f} us, {warn_time / plain_time:.1f} "
        f"times the {plain_time / len(masks) * 1e6:.0f} us of the plain call: "
        "building the message costs too much (#3232)"
    )


@pytest.mark.parametrize("key", ("tensor1", "tensor3"))
@pytest.mark.parametrize("dim", (0, 1, -1, -2))
def test_isin_1dim(key, dim):
    td = TensorDict(
        {
            "tensor1": torch.tensor([[1, 2, 3], [4, 5, 6], [1, 2, 3], [7, 8, 9]]),
            "tensor2": torch.tensor([[10, 20], [30, 40], [40, 50], [50, 60]]),
        },
        batch_size=[4],
    )
    td_ref = TensorDict(
        {
            "tensor1": torch.tensor([[1, 2, 3], [4, 5, 6], [10, 11, 12]]),
            "tensor2": torch.tensor([[10, 20], [30, 40], [50, 60]]),
        },
        batch_size=[3],
    )

    if key == "tensor3":
        with pytest.raises(
            KeyError, match=f"Key '{key}' not found in input or not a tensor."
        ):
            isin(td, td_ref, key, dim)
    elif dim in (1, -2):
        with pytest.raises(
            ValueError,
            match=f"The specified dimension '{dim}' is invalid for an input TensorDict with batch size .*.",
        ):
            isin(td, td_ref, key, dim)
    else:
        in_ref = isin(td, td_ref, key, dim)
        expected_in_ref = torch.tensor([True, True, True, False])
        torch.testing.assert_close(in_ref, expected_in_ref)

        with pytest.raises(
            ValueError,
            match="The number of dimensions in the batch size of the input and reference must be the same.",
        ):
            td.batch_size = []
            isin(td, td_ref, key, dim)


@pytest.mark.parametrize("dim", (0, 1, -1, -2))
def test_isin_2dim(dim):
    key = "tensor1"
    input = TensorDict(
        {
            "tensor1": torch.ones(4, 4),
            "tensor2": torch.ones(4, 4),
        },
        batch_size=[4, 4],
    )
    td_ref = TensorDict(
        {
            "tensor1": torch.ones(4, 4),
            "tensor2": torch.ones(4, 4),
        },
        batch_size=[4, 4],
    )

    positive_dim = dim if dim >= 0 else dim + 2
    input[key][(slice(None),) * positive_dim + (0,)] = 2
    in_ref = isin(input, td_ref, key, dim)
    expected_in_ref = torch.tensor([False, True, True, True])
    torch.testing.assert_close(in_ref, expected_in_ref)


@pytest.mark.parametrize("dim", (0, 1))
def test_isin_repeated_rows_not_in_reference(dim):
    # #3607: a row that repeats in the input and is not in the reference came
    # back as True once the reference had a dozen rows or more
    x = torch.tensor([100, 100, 7, 100])
    reference_x = torch.arange(20)
    if dim == 1:
        x, reference_x = x.expand(2, 4), reference_x.expand(2, 20)
    td = TensorDict(x=x, batch_size=x.shape)
    reference = TensorDict(x=reference_x, batch_size=reference_x.shape)
    in_ref = isin(td, reference, key="x", dim=dim)
    assert in_ref.tolist() == [False, False, True, False]


def test_isin_random_sweep():
    # #3607: a seeded sweep against a brute-force comparison of the rows
    generator = torch.Generator().manual_seed(0)
    for case in range(200):
        n_ref, n_in, n_feature_dims = (
            int(torch.randint(low, high, (), generator=generator))
            for low, high in ((1, 40), (1, 12), (0, 3))
        )
        shape = (2,) * n_feature_dims
        dtype = (torch.long, torch.float)[case % 2]
        ref = torch.randint(0, 2, (n_ref, *shape), generator=generator).to(dtype)
        inp = torch.randint(0, 3, (n_in, *shape), generator=generator).to(dtype)
        in_ref = isin(
            TensorDict(x=inp, batch_size=[n_in]),
            TensorDict(x=ref, batch_size=[n_ref]),
            key="x",
        )
        expected = inp.reshape(n_in, 1, -1) == ref.reshape(1, n_ref, -1)
        expected = expected.all(-1).any(-1)
        assert in_ref.dtype == torch.bool
        assert in_ref.tolist() == expected.tolist(), (inp, ref)


def test_isin_docstring_example():
    # #3607: pins a mask that was right before the fix (a repeated row that is
    # in the reference)
    td = TensorDict(
        x=torch.tensor([[1, 2], [3, 4], [1, 2], [5, 6]]),
        y=torch.arange(4),
        batch_size=[4],
    )
    reference = TensorDict(x=torch.tensor([[1, 2], [5, 6]]), batch_size=[2])
    in_ref = isin(td, reference, key="x")
    assert in_ref.dtype == torch.bool
    assert in_ref.tolist() == [True, False, True, True]


@pytest.mark.parametrize("key", ("tensor1", "tensor3", "next"))
@pytest.mark.parametrize("dim", (0, 1, -1, -2))
@pytest.mark.parametrize("device", get_available_devices())
def test_remove_duplicates_1dim(key, dim, device):
    input_tensordict = TensorDict(
        {
            "tensor1": torch.tensor([[1, 2, 3], [4, 5, 6], [1, 2, 3], [7, 8, 9]]),
            "tensor2": torch.tensor([[10, 20], [30, 40], [40, 50], [50, 60]]),
            "next": TensorDict(
                {
                    "tensor3": torch.tensor([[0], [1], [2], [3]]),
                    "tensor4": torch.tensor([[10], [11], [12], [13]]),
                },
                batch_size=[4],
                device=device,
            ),
        },
        batch_size=[4],
        device=device,
    )

    # Test for non-existent key
    if key == "tensor3":
        with pytest.raises(
            KeyError, match=f"The key '{key}' does not exist in the TensorDict."
        ):
            remove_duplicates(input_tensordict, key, dim)

    # Test for non-leaf key
    elif key == "next":
        with pytest.raises(
            KeyError,
            match=f"The key '{key}' does not point to a tensor in the TensorDict.",
        ):
            remove_duplicates(input_tensordict, key, dim)

    # Test for invalid dimension
    elif dim in (1, -2):
        with pytest.raises(
            ValueError,
            match=f"The specified dimension '{dim}' is invalid for a TensorDict with batch size .*.",
        ):
            remove_duplicates(input_tensordict, key, dim)
    else:
        output_tensordict = remove_duplicates(input_tensordict, key, dim)
        expected_output = TensorDict(
            {
                "tensor1": torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]]),
                "tensor2": torch.tensor([[10, 20], [30, 40], [50, 60]]),
                "next": TensorDict(
                    {
                        "tensor3": torch.tensor([[0], [1], [3]]),
                        "tensor4": torch.tensor([[10], [11], [13]]),
                    },
                    batch_size=[3],
                    device=device,
                ),
            },
            batch_size=[3],
            device=device,
        )
        assert (output_tensordict == expected_output).all()


@pytest.mark.parametrize("dim", (0, 1, 2, -1, -2, -3))
@pytest.mark.parametrize("device", get_available_devices())
def test_remove_duplicates_2dims(dim, device):
    key = "tensor1"
    input_tensordict = TensorDict(
        {
            "tensor1": torch.ones(4, 4),
            "tensor2": torch.ones(4, 4),
        },
        batch_size=[4, 4],
        device=device,
    )

    if dim in (2, -3):
        with pytest.raises(
            ValueError,
            match=f"The specified dimension '{dim}' is invalid for a TensorDict with batch size .*.",
        ):
            remove_duplicates(input_tensordict, key, dim)

    else:
        output_tensordict = remove_duplicates(input_tensordict, key, dim)
        if dim in (0, -2):
            expected_output = TensorDict(
                {
                    "tensor1": torch.ones(1, 4),
                    "tensor2": torch.ones(1, 4),
                },
                batch_size=[1, 4],
                device=device,
            )
        else:
            expected_output = TensorDict(
                {
                    "tensor1": torch.ones(4, 1),
                    "tensor2": torch.ones(4, 1),
                },
                batch_size=[4, 1],
                device=device,
            )
        assert (output_tensordict == expected_output).all()


def test_parse_tensor_dict_string():
    td = TensorDict(a=0)
    assert str(td) == str(parse_tensor_dict_string(str(td)))
    td = TensorDict(a=[0], batch_size=[1])
    assert str(td) == str(parse_tensor_dict_string(str(td)))
    td = TensorDict(a=[[0] * 2], batch_size=[1, 2])
    assert str(td) == str(parse_tensor_dict_string(str(td)))
    td = TensorDict(
        a=[[0] * 2], b=TensorDict(c=[[1] * 2], batch_size=[1, 2]), batch_size=[1]
    )
    assert str(td) == str(parse_tensor_dict_string(str(td)))

    td = TensorDict(
        a=[[0] * 2],
        b=TensorDict(c=[[1] * 2], batch_size=[1, 2]),
        batch_size=[1],
        device="cpu",
    )
    assert str(td) == str(parse_tensor_dict_string(str(td)))
    td = TensorDict(
        a=[[0] * 2],
        b=TensorDict(c=[[1] * 2], batch_size=[1, 2], device="cpu"),
        batch_size=[1],
    )
    assert str(td) == str(parse_tensor_dict_string(str(td)))


def test_parse_tensor_dict_string_nested_twice():
    td = TensorDict(
        a=torch.zeros(2),
        b=TensorDict(
            c=TensorDict(e=torch.zeros(2, 3), batch_size=[2]),
            d=torch.zeros(2),
            batch_size=[2],
        ),
        batch_size=[2],
    )
    out = parse_tensor_dict_string(repr(td))
    assert set(out.keys(True, True)) == {"a", ("b", "c", "e"), ("b", "d")}
    assert str(out) == str(td)


@pytest.mark.parametrize("key", ["my-key", "a.b", "a b", "x:y"])
def test_parse_tensor_dict_string_key_characters(key):
    td = TensorDict(
        {key: torch.zeros(2), f"{key}-td": TensorDict({key: torch.zeros(3)})}
    )
    out = parse_tensor_dict_string(repr(td))
    assert set(out.keys(True, True)) == {key, (f"{key}-td", key)}
    assert str(out) == str(td)


@pytest.mark.parametrize(
    "device",
    [
        "cpu:0",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA not available"
            ),
        ),
    ],
)
def test_parse_tensor_dict_string_device_index(device):
    text = repr(TensorDict(a=torch.zeros(2), device="cpu"))
    out = parse_tensor_dict_string(text.replace("device=cpu", f"device={device}"))
    assert out.device == torch.device(device)
    assert set(out.keys()) == {"a"}


@pytest.mark.parametrize("compact", [True, False])
@pytest.mark.parametrize(
    "kind", ["plain", "non_tensor", "nested_non_tensor", "lazy", "ragged", "no_dtype"]
)
def test_parse_tensor_dict_string_unparsable_field(kind, compact):
    if compact and kind == "plain":
        pytest.skip("the compact repr ignores plain")
    if not compact and kind in ("ragged", "no_dtype"):
        pytest.skip("only the compact repr is checked")
    with set_printoptions(compact=compact):
        if kind == "plain":
            with set_printoptions(plain=True):
                text = repr(TensorDict(a=torch.zeros(2, 3), batch_size=[2]))
        elif kind == "non_tensor":
            text = repr(TensorDict(a=torch.zeros(2), s="hello", batch_size=[2]))
        elif kind == "nested_non_tensor":
            text = repr(TensorDict(a=torch.zeros(2), b=TensorDict(s="hello")))
        elif kind == "lazy":
            lazy = lazy_stack(
                [
                    TensorDict(a=torch.zeros(2), b=torch.zeros(())),
                    TensorDict(a=torch.zeros(2)),
                ]
            )
            text = repr(TensorDict(x=lazy, batch_size=[2]))
        elif kind == "ragged":
            text = repr(
                lazy_stack([TensorDict(a=torch.zeros(2)), TensorDict(a=torch.zeros(3))])
            )
        else:
            with set_printoptions(show_dtype=False):
                text = repr(TensorDict(a=torch.zeros(2)))
    with pytest.raises(ValueError, match="Cannot parse the field"):
        parse_tensor_dict_string(text)


@pytest.mark.parametrize("compact", [True, False])
@pytest.mark.parametrize("exclusive", ["tensor", "nested", "same_shape"])
def test_parse_tensor_dict_string_lazy_exclusive_keys(exclusive, compact):
    # The exclusive keys must not be read as fields of the whole stack, even when
    # their shape fits its batch size ("same_shape")
    if exclusive == "tensor":
        td0 = TensorDict(a=torch.zeros(2), b=torch.zeros(()))
    elif exclusive == "nested":
        td0 = TensorDict(a=torch.zeros(2), b=TensorDict(c=torch.zeros(())))
    else:
        td0 = TensorDict(a=torch.zeros(2), b=torch.zeros(2))
    lazy = lazy_stack([td0, TensorDict(a=torch.zeros(2))])
    with set_printoptions(compact=compact):
        text = repr(lazy)
    with pytest.raises(ValueError, match="exclusive_fields of a lazy stack"):
        parse_tensor_dict_string(text)
    # Without exclusive keys, the repr of a lazy stack still parses
    lazy = lazy_stack([TensorDict(a=torch.zeros(2)), TensorDict(a=torch.zeros(2))])
    with set_printoptions(compact=compact):
        text = repr(lazy)
    out = parse_tensor_dict_string(text)
    assert set(out.keys()) == {"a"}
    assert out.batch_size == torch.Size([2])


@tensorclass
class _ParsedMesh:
    points: torch.Tensor
    cells: torch.Tensor
    data: TensorDict


def _parse_inputs():
    flat = TensorDict(
        obs=torch.zeros(3, 4),
        done=torch.zeros(3, 1, dtype=torch.bool),
        step=torch.zeros(3, dtype=torch.int64),
        half=torch.zeros(3, 2, dtype=torch.bfloat16),
        batch_size=[3],
    )
    nested = TensorDict(
        a=torch.zeros(3, 2),
        sub=TensorDict(
            b=torch.zeros(3, 5, 2, dtype=torch.float64),
            deeper=TensorDict(c=torch.zeros(3, 5, dtype=torch.uint8)),
            batch_size=[3, 5],
        ),
        empty=TensorDict(batch_size=[3]),
        batch_size=[3],
        device="cpu",
    )
    lazy = lazy_stack(
        [TensorDict(a=torch.zeros(4), b=torch.zeros((), dtype=torch.int32))] * 2
    )
    mesh = _ParsedMesh(
        points=torch.zeros(5, 3),
        cells=torch.zeros(5, 4, dtype=torch.long),
        data=TensorDict(pressure=torch.zeros(5, 2), batch_size=[5]),
        batch_size=[5],
    )
    return {"flat": flat, "nested": nested, "lazy": lazy, "tensorclass": mesh}


@pytest.mark.parametrize("compact", [True, False])
@pytest.mark.parametrize("kind", ["flat", "nested", "lazy", "tensorclass"])
def test_parse_tensor_dict_string_round_trip(kind, compact):
    # Logs hold both formats: the compact default and compact=False
    td = _parse_inputs()[kind]
    with set_printoptions(compact=compact):
        out = parse_tensor_dict_string(repr(td))
    assert type(out) is TensorDict
    assert out.batch_size == td.batch_size
    assert out.device == td.device
    keys = list(td.keys(True, True))
    assert sorted(out.keys(True, True), key=str) == sorted(keys, key=str)
    for key in keys:
        assert out.get(key).shape == td.get(key).shape, key
        assert out.get(key).dtype == td.get(key).dtype, key
        assert out.get(key).device == td.get(key).device, key
    for key in td.keys(True, False):
        if key not in keys:
            # a nested tensordict is rebuilt as a TensorDict with its batch size
            assert type(out.get(key)) is TensorDict
            assert out.get(key).batch_size == td.get(key).batch_size, key


def test_parse_tensor_dict_string_compact_text():
    # the compact repr as it appears in a log
    out = parse_tensor_dict_string(
        "step 3: TensorDict(batch_size=[8,100], device=cpu, fields={\n"
        "    action: f32[6],\n"
        "    next: [2]{obs: f64[17], reward: f32[1]},\n"
        "    x:y: i64[]})"
    )
    assert out.batch_size == torch.Size([8, 100])
    assert out.device == torch.device("cpu")
    assert out["action"].shape == torch.Size([8, 100, 6])
    assert out["next"].batch_size == torch.Size([8, 100, 2])
    assert out["next", "obs"].dtype == torch.float64
    assert out["next", "reward"].shape == torch.Size([8, 100, 2, 1])
    assert out["x:y"].dtype == torch.int64
    # a leaf on another device than the one of its device-less tensordict
    out = parse_tensor_dict_string(
        "TensorDict(batch_size=[2], fields={a: f32[3]@meta})"
    )
    assert out.device is None
    assert out["a"].device == torch.device("meta")
    # every leaf without a device suffix is on the CPU
    out = parse_tensor_dict_string("TensorDict(batch_size=[], fields={})")
    assert out.is_empty()
    assert out.device is None
    with pytest.raises(ValueError, match="Batch size not found"):
        parse_tensor_dict_string("TensorDict(fields={a: f32[3]})")


def test_assert_close_keeps_torch_message():
    # The key line comes first, and torch's description of the mismatch follows
    a = TensorDict(x=torch.zeros(3))
    b = TensorDict(x=torch.zeros(3, dtype=torch.float64))
    with pytest.raises(AssertionError, match="key \\('x',\\) does not match") as err:
        assert_close(a, b)
    assert "'dtype' do not match" in str(err.value)
    b = TensorDict(x=torch.full((3,), 0.01))
    with pytest.raises(AssertionError) as err:
        assert_close(a, b, msg="extra")
    assert str(err.value).startswith(
        "key ('x',) does not match, got mse = 0.0100,\textra\n"
    )
    assert "Tensor-likes are not close!" in str(err.value)


def test_expand_as_right_fewer_dims_message():
    with pytest.raises(RuntimeError, match="at least as many dimensions"):
        expand_as_right(torch.zeros(3, 2), torch.zeros(3))


def test_expand_as_right_shapes_and_messages():
    # #3609: the results and the error texts of expand_as_right, for leading
    # dims that are equal, of size one, or that do not fit
    x = torch.arange(3)
    out = expand_as_right(x, torch.zeros(3, 2, 4))
    assert out.shape == (3, 2, 4)
    assert out._base is x
    assert (out == x.reshape(3, 1, 1)).all()
    assert expand_as_right(x, x) is not x
    assert expand_as_right(x, TensorDict(batch_size=[3, 5])).shape == (3, 5)
    assert expand_as_right(torch.tensor(1), torch.zeros(3, 2)).shape == (3, 2)
    assert expand_as_right(torch.zeros(1), torch.zeros(3, 2)).shape == (3, 2)
    assert expand_as_right(torch.zeros(3, 1), torch.zeros(3, 2, 4)).shape == (3, 2, 4)
    assert expand_as_right(torch.zeros(1, 2), torch.zeros(3, 2, 4)).shape == (3, 2, 4)
    with pytest.raises(
        RuntimeError,
        match=re.escape(
            "expand_as_right requires the destination tensor to have at least "
            "as many dimensions as the input tensor, got "
            "tensor.ndimension()=2 and dest.ndimension()=1"
        ),
    ):
        expand_as_right(torch.zeros(3, 2), torch.zeros(3))
    with pytest.raises(
        RuntimeError,
        match=re.escape(
            "tensor shape is incompatible with dest shape, got: "
            "tensor.shape=torch.Size([3, 2]), dest=torch.Size([3, 4, 2])"
        ),
    ):
        expand_as_right(torch.zeros(3, 2), torch.zeros(3, 4, 2))
    with pytest.raises(
        RuntimeError,
        match=re.escape(
            "tensor shape is incompatible with dest shape, got: "
            "tensor.shape=torch.Size([4]), dest=torch.Size([3, 2])"
        ),
    ):
        expand_as_right(torch.zeros(4), TensorDict(batch_size=[3, 2]))


def test_serialization_workers_do_not_retain_the_first_save(monkeypatch):
    monkeypatch.setattr(tensordict.utils, "_SHARED_EXECUTORS", {})
    request = contextvars.ContextVar("request", default=None)
    with _get_shared_executor(2) as executor:
        token = request.set("first save")
        try:
            out = TensorDict(x=torch.ones(4)).memmap(num_threads=2)
        finally:
            request.reset(token)
        ref = weakref.ref(out)
        del out
        barrier = threading.Barrier(2, timeout=10)

        def worker_context():
            barrier.wait()
            return request.get()

        tasks = [executor.submit(worker_context) for _ in range(2)]
        assert all(task.result() is None for task in tasks)
        gc.collect()
        assert ref() is None


def test_get_shared_executor():
    executor = _get_shared_executor(2)
    # repeated calls with the same thread count reuse the pool
    assert _get_shared_executor(2) is executor
    # distinct thread counts get distinct pools
    assert _get_shared_executor(3) is not executor
    assert executor.submit(lambda: 1).result() == 1
    # the pool survives (i.e. is not shut down by) a threaded save
    td = TensorDict({"a": torch.zeros(2), "b": torch.ones(3)})
    td.consolidate(num_threads=2)
    assert executor.submit(lambda: 2).result() == 2


@pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork is not available")
def test_get_shared_executor_after_fork_with_lock_held():
    # A process forked while a thread holds the executors lock must still be
    # able to get a shared executor. The fork happens in a fresh interpreter,
    # and the child is killed by SIGALRM if it hangs.
    code = (
        "import os, signal, threading\n"
        "import tensordict.utils as tu\n"
        "held, release = threading.Event(), threading.Event()\n"
        "def hold():\n"
        "    with tu._SHARED_EXECUTORS_LOCK:\n"
        "        held.set()\n"
        "        release.wait()\n"
        "thread = threading.Thread(target=hold)\n"
        "thread.start()\n"
        "held.wait()\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    signal.alarm(10)\n"
        "    ok = tu._get_shared_executor(2).submit(lambda: 1).result() == 1\n"
        "    os._exit(0 if ok else 1)\n"
        "release.set()\n"
        "thread.join()\n"
        "_, status = os.waitpid(pid, 0)\n"
        "assert os.waitstatus_to_exitcode(status) == 0, status\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "level,expected_level,shows_debug",
    [
        (None, 20, False),
        ("info", 20, False),
        ("INFO", 20, False),
        ("debug", 10, True),
        ("DEBUG", 10, True),
    ],
)
def test_logging_level_env_var(level, expected_level, shows_debug):
    # The logger is set up at import, so each level needs a fresh process.
    code = (
        "from tensordict.utils import logger\n"
        "logger.debug('debug message')\n"
        "logger.info('info message')\n"
        "print(logger.level)\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "TD_LOGGING_LEVEL"}
    if level is not None:
        env["TD_LOGGING_LEVEL"] = level
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(expected_level)
    assert "[tensordict][INFO] info message" in result.stderr
    assert ("[tensordict][DEBUG] debug message" in result.stderr) is shows_debug


@pytest.mark.skipif(
    not (sysconfig.get_config_var("Py_GIL_DISABLED") and _can_defer_dynamo()),
    reason="needs free-threaded Python and PyTorch 2.16 or later",
)
def test_eager_import_does_not_load_triton(tmp_path):
    (tmp_path / "triton.py").write_text(
        "raise AssertionError('eager import loaded Triton')"
    )
    code = (
        "import sys, torch\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import tensordict, tensordict.nn\n"
        "td = tensordict.TensorDict(x=torch.ones(4), batch_size=[4])\n"
        "assert torch.equal((td + 1)['x'], torch.full((4,), 2.0))\n"
        "assert 'triton' not in sys.modules\n"
        "assert not sys._is_gil_enabled()\n"
        "sys.path.pop(0)\n"
        "def run(td):\n"
        "    return torch.vmap(lambda row: row['x'] + 1)(td)\n"
        "out = torch.compile(run, fullgraph=True, backend='eager')(td)\n"
        "assert torch.equal(out, td['x'] + 1)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        env={k: v for k, v in os.environ.items() if k != "PYTHON_GIL"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(
    not _can_defer_dynamo(), reason="PyTorch 2.16 and later can import Dynamo late"
)
def test_eager_use_does_not_load_dynamo():
    # Dynamo and SymPy take about as long to import as torch, and only
    # torch.compile needs them.
    code = (
        "import sys, torch\n"
        "import tensordict, tensordict.nn\n"
        "td = tensordict.TensorDict(x=torch.ones(4, 3), batch_size=[4])\n"
        "td = torch.stack([td, td.expand(4)])[0].reshape(2, 2).to(torch.float64)\n"
        "module = tensordict.nn.TensorDictModule(torch.neg, ['x'], ['y'])\n"
        "assert (module(td.lock_().unlock_())['y'] == -1).all()\n"
        "print([m for m in ('torch._dynamo', 'sympy') if m in sys.modules])\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


@pytest.mark.parametrize(
    "version, can_defer",
    [
        ("2.15.1", False),
        ("2.16.0a0+cba4a42aa4", False),
        ("2.16.0+cu135", True),
        ("2.17.0a0+git123", True),
    ],
)
def test_can_defer_dynamo(monkeypatch, version, can_defer):
    # A pre-release of 2.16 can lack the fix of pytorch/pytorch#201689
    monkeypatch.setattr(torch, "__version__", type(torch.__version__)(version))
    assert _can_defer_dynamo() is can_defer


@pytest.mark.parametrize("scenario", ["import", "dynamo_first"])
def test_import_registers_dynamo_functions(scenario):
    # tensordict registers some of its functions with Dynamo when it is
    # imported. They must be in place whether Dynamo is imported before
    # tensordict or not.
    code = (
        "import torch\n"
        f"scenario = {scenario!r}\n"
        "if scenario == 'dynamo_first':\n"
        "    import torch._dynamo\n"
        "import tensordict, tensordict.nn\n"
        "from tensordict import base\n"
        "from torch._dynamo import trace_rules\n"
        "assert trace_rules.lookup(base._foreach_copy_compiled) is trace_rules.TorchInGraphFunctionVariable\n"
        "def lock(td):\n"
        "    td.lock_()\n"
        "    return td['a'] + 1\n"
        "def vmap(td):\n"
        "    return torch.vmap(lambda t: t['a'] + 1)(td)\n"
        "td = tensordict.TensorDict(a=torch.zeros(4, 3), batch_size=[4])\n"
        "for fn in (lock, vmap):\n"
        "    torch.compile(fn, fullgraph=True, backend='eager')(td.clone())\n"
        "print('ok')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_import_loads_dynamo_before_runtime_wrappers():
    # #3231: torch has a circular import between
    # torch._functorch._aot_autograd.runtime_wrappers and torch._dynamo. If
    # runtime_wrappers is imported first, torch._dynamo stays half-initialized
    # and every later torch.compile call raises. import tensordict loads
    # torch._dynamo, so that this import order works after it. The PyTorch
    # issue is pytorch/pytorch#201689.
    code = (
        "import torch, tensordict\n"
        "import torch._functorch._aot_autograd.runtime_wrappers\n"
        "out = torch.compile(lambda x: x + 1, backend='eager')(torch.ones(1))\n"
        "assert out.item() == 2, out\n"
        "print('ok')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_import_loads_utils_before_archive_and_memmap():
    # #3928: when tensordict.utils was first imported from tensordict.memmap,
    # which tensordict._archive imports, torch._inductor.config, which
    # tensordict.utils imports through torch._dynamo, took 5 to 13 times
    # longer to import. The finder records which of the two modules had
    # started to import when tensordict.utils started.
    code = (
        "import sys\n"
        "class Finder:\n"
        "    started = None\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'tensordict.utils' and Finder.started is None:\n"
        "            Finder.started = [\n"
        "                n for n in ('tensordict._archive', 'tensordict.memmap')\n"
        "                if n in sys.modules\n"
        "            ]\n"
        "        return None\n"
        "sys.meta_path.insert(0, Finder())\n"
        "import tensordict\n"
        "print(Finder.started)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def _run_in_fresh_interpreter(steps):
    """Runs ``(label, source)`` steps in one fresh interpreter, in order.

    A step that raises does not stop the next ones, as downstream code often
    wraps its early imports in ``except Exception``. Returns the list of
    ``"<label> raised <error>"`` messages and the value the last step printed.
    """
    code = (
        "import sys\n"
        f"steps = {list(steps)!r}\n"
        "ns = {}\n"
        "failed = []\n"
        "for label, source in steps:\n"
        "    try:\n"
        "        exec(source, ns)\n"
        "    except BaseException as e:\n"
        "        failed.append(f'{label} raised {type(e).__name__}: {e}')\n"
        "print(repr((failed, ns.get('result'))))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr
    return ast.literal_eval(result.stdout.strip().splitlines()[-1])


# The import that PhysicsNeMo's domain_parallel makes when it is imported (#3231).
_RUNTIME_WRAPPERS_IMPORT = (
    "from torch._functorch._aot_autograd.runtime_wrappers import AOTDispatchAutograd"
)
_DEFINE_TENSORCLASS = (
    "from tensordict import tensorclass\n"
    "@tensorclass\n"
    "class Point:\n"
    "    x: torch.Tensor\n"
    "point = Point(x=torch.zeros(4, 3), batch_size=[4])\n"
)

# Import orders that downstream code uses. Each is followed by the checks of
# _COMPILE_CHECKS, in the same interpreter.
_IMPORT_ORDERS = {
    "tensordict.nn-then-runtime_wrappers": (
        "import torch",
        "import tensordict.nn",
        _RUNTIME_WRAPPERS_IMPORT,
    ),
    "tensorclass-then-runtime_wrappers": (
        "import torch",
        _DEFINE_TENSORCLASS,
        _RUNTIME_WRAPPERS_IMPORT,
    ),
    "tensordict-then-export-fx-data": (
        "import torch",
        "import tensordict",
        "import torch.export",
        "import torch.fx",
        "import torch.utils.data",
        _RUNTIME_WRAPPERS_IMPORT,
    ),
    "dynamo-first": (
        "import torch._dynamo",
        "import tensordict",
        "import tensordict.nn",
        _RUNTIME_WRAPPERS_IMPORT,
    ),
    "export-fx-data-then-tensordict": (
        "import torch",
        "import torch.export",
        "import torch.fx",
        "import torch.utils.data",
        "import tensordict",
        "import tensordict.nn",
        _RUNTIME_WRAPPERS_IMPORT,
    ),
    "dynamo-and-aot_autograd-then-tensordict": (
        "import torch._dynamo",
        "import torch._functorch.aot_autograd",
        _RUNTIME_WRAPPERS_IMPORT,
        "import tensordict",
        "import tensordict.nn",
    ),
    "tensordict-only": (
        "import torch",
        "import tensordict",
    ),
}

_COMPILE_CHECKS = (
    (
        "torch._dynamo and runtime_wrappers fully importable",
        "import torch._dynamo\n"
        "from torch._dynamo.convert_frame import convert_frame\n"
        "from torch._dynamo.eval_frame import optimize\n"
        "from torch._dynamo.compiled_autograd import AutogradCompilerInstance\n"
        "from torch._functorch._aot_autograd.runtime_wrappers import (\n"
        "    AOTDispatchAutograd, AutogradLazyBackwardCompileInfo)\n",
    ),
    (
        "torch.compile(lambda x: x + 1, backend='eager')",
        "import torch\n"
        "assert torch.compile(lambda x: x + 1, backend='eager')(torch.ones(1)) == 2\n",
    ),
    (
        "tensordict's Dynamo registrations",
        "from tensordict import base\n"
        "from torch._dynamo import trace_rules\n"
        "assert trace_rules.lookup(base._foreach_copy_compiled) is trace_rules.TorchInGraphFunctionVariable\n",
    ),
    (
        "torch.compile of a locked TensorDict",
        "import tensordict\n"
        "def lock(td):\n"
        "    td.lock_()\n"
        "    return td['a'] + 1\n"
        "td = tensordict.TensorDict(a=torch.zeros(4, 3), batch_size=[4])\n"
        "out = torch.compile(lock, fullgraph=True, backend='eager')(td)\n"
        "assert (out == 1).all()\n",
    ),
    (
        "torch.compile of torch.vmap over a TensorDict",
        "import tensordict\n"
        "def vmap(td):\n"
        "    return torch.vmap(lambda t: t['a'] + 1)(td)\n"
        "td = tensordict.TensorDict(a=torch.zeros(4, 3), batch_size=[4])\n"
        "out = torch.compile(vmap, fullgraph=True, backend='eager')(td)\n"
        "assert (out == 1).all()\n",
    ),
    (
        "torch.compile of a TensorDictModule",
        "import tensordict\n"
        "from tensordict.nn import TensorDictModule\n"
        "module = TensorDictModule(lambda a: a + 1, in_keys=['a'], out_keys=['b'])\n"
        "td = tensordict.TensorDict(a=torch.zeros(4, 3), batch_size=[4])\n"
        "out = torch.compile(module, fullgraph=True, backend='eager')(td)\n"
        "assert (out['b'] == 1).all()\n",
    ),
    (
        "torch.compile of a tensorclass",
        _DEFINE_TENSORCLASS + "out = torch.compile(lambda p: p.x + 1, fullgraph=True, "
        "backend='eager')(point)\n"
        "assert (out == 1).all()\n",
    ),
)


@pytest.mark.parametrize("order", list(_IMPORT_ORDERS))
def test_import_order_keeps_compile_working(order):
    # #3231: torch has a circular import between
    # torch._functorch._aot_autograd.runtime_wrappers and torch._dynamo. When
    # runtime_wrappers comes first, torch._dynamo is left half-initialized and
    # every later torch.compile raises. PhysicsNeMo's domain_parallel makes that
    # import, and up to 0.15.2 import tensordict loaded torch._dynamo first.
    # Whatever order downstream code imports torch, its submodules and
    # tensordict in, each import must work, and so must torch.compile.
    steps = [(source, source) for source in _IMPORT_ORDERS[order]]
    failed, _ = _run_in_fresh_interpreter(steps + list(_COMPILE_CHECKS))
    assert not failed, f"import order {order!r}:\n" + "\n".join(failed)


_TORCH_STATE = (
    "import warnings\n"
    "import torch\n"
    "import torch.utils._pytree as pytree\n"
    "def name(obj):\n"
    "    if obj is None:\n"
    "        return None\n"
    "    return f'{obj.__module__}.{obj.__qualname__}'\n"
    "result = {\n"
    "    'default dtype': str(torch.get_default_dtype()),\n"
    "    'default device': str(torch.get_default_device()),\n"
    "    'grad mode': torch.is_grad_enabled(),\n"
    "    'inference mode': torch.is_inference_mode_enabled(),\n"
    "    'deterministic algorithms': torch.are_deterministic_algorithms_enabled(),\n"
    # A filter for the warnings of another package, such as the one sympy adds
    # for its own when torch._dynamo imports it, affects only that package.
    "    'warnings filters': [\n"
    "        repr(f) for f in warnings.filters\n"
    "        if f[2].__module__.split('.')[0] in ('builtins', 'torch', 'tensordict')\n"
    "    ],\n"
    "    'pytree nodes': {\n"
    "        name(cls): (name(node.flatten_fn), name(node.unflatten_fn),\n"
    "                    name(node.flatten_with_keys_fn))\n"
    "        for cls, node in pytree.SUPPORTED_NODES.items()\n"
    "    },\n"
    "    'pytree serialized type names': {\n"
    "        serialized: name(cls)\n"
    "        for serialized, cls in pytree.SERIALIZED_TYPE_TO_PYTHON_TYPE.items()\n"
    "        if serialized != pytree.NO_SERIALIZED_TYPE_NAME_FOUND\n"
    "    },\n"
    "}\n"
)


def test_import_keeps_torch_global_state():
    # import tensordict must leave the global torch state that other code relies
    # on as a fresh import torch has it. It may register its own types with
    # pytree, but not change the entries of the types that torch registered.
    steps = [("import torch", "import torch"), ("state", _TORCH_STATE)]
    failed, torch_state = _run_in_fresh_interpreter(steps)
    assert not failed, failed
    steps.insert(1, ("import tensordict", "import tensordict"))
    failed, td_state = _run_in_fresh_interpreter(steps)
    assert not failed, failed
    changed = [
        f"{key}: {torch_state[key]!r} -> {td_state[key]!r}"
        for key in torch_state
        if not isinstance(torch_state[key], dict) and torch_state[key] != td_state[key]
    ]
    for key in ("pytree nodes", "pytree serialized type names"):
        changed += [
            f"{key}[{name!r}]: {value!r} -> {td_state[key].get(name)!r}"
            for name, value in torch_state[key].items()
            if td_state[key].get(name) != value
        ]
    assert not changed, "import tensordict changed the global torch state:\n" + (
        "\n".join(changed)
    )


def test_import_keeps_pytree_specs_serializable():
    # torch.export.save and torch.export.load store the tree specs of the inputs
    # and outputs with treespec_dumps and treespec_loads. After import tensordict,
    # a spec of a built-in container must still load as the spec it was saved
    # from, or torch.export.load gives programs that reject their own inputs.
    check = (
        "import collections\n"
        "import torch.utils._pytree as pytree\n"
        "trees = {\n"
        "    'list': [1, 2],\n"
        "    'tuple': (1, 2),\n"
        "    'dict': {'a': 1, 'b': 2},\n"
        "    'OrderedDict': collections.OrderedDict(a=1, b=2),\n"
        "    'defaultdict': collections.defaultdict(int, a=1),\n"
        "    'nested': {'a': [1, (2, 3)], 'b': [[4]]},\n"
        "}\n"
        "result = []\n"
        "for kind, tree in trees.items():\n"
        "    spec = pytree.tree_structure(tree)\n"
        "    loaded = pytree.treespec_loads(pytree.treespec_dumps(spec))\n"
        "    if loaded != spec:\n"
        "        saved, loaded = (' '.join(str(s).split()) for s in (spec, loaded))\n"
        "        result.append(f'{kind}: saved {saved}, loaded {loaded}')\n"
    )
    steps = [
        ("import torch", "import torch"),
        ("import tensordict", "import tensordict"),
        ("round trip", check),
    ]
    failed, changed = _run_in_fresh_interpreter(steps)
    assert not failed, failed
    assert not changed, (
        "after import tensordict, treespec_loads(treespec_dumps(spec)) != spec:\n"
        + "\n".join(changed)
    )


def test_pin_mem_stops_when_another_thread_took_the_last_input(monkeypatch):
    # to(device, non_blocking_pin=True) runs _pin_mem in several threads on one
    # input queue. A thread that saw an input left must stop, not wait, when
    # another thread takes that input first.
    class TakenQueue(queue.SimpleQueue):
        # Still reports the input that another thread has taken
        def empty(self):
            return False

    class Pinnable:
        def pin_memory(self):
            return "pinned"

    monkeypatch.setattr(tensordict.utils, "_PIN_MEM_TIMEOUT", 0.1)
    q_in = TakenQueue()
    q_in.put_nowait(("a", Pinnable()))
    q_out = queue.SimpleQueue()
    _pin_mem(q_in, q_out)
    assert q_out.get_nowait() == ("a", "pinned")
    assert q_out.empty()


# Modules that another change turns into deprecated shims over private modules.
_NOT_PUBLIC_MODULES = {"tensordict.tabular", "tensordict.testing"}

# Public functions and classes that other changes of the API cleanup remove or
# make private, and so are left out of ``__all__``. Remove the entries as those
# changes land; entries for names that no longer exist are ignored.
_NOT_IN_ALL_PENDING = {
    "tensordict.nn.functional_modules": {"set_tensor", "set_tensor_dict"},
    "tensordict.nn.params": {"implements_for_tdparam"},
    "tensordict.nn.utils": {"StrEnum"},
}

# Public functions and classes that stay out of ``__all__`` on purpose.
_NOT_IN_ALL = {
    # Python < 3.11 has no typing.dataclass_transform, so these modules define a
    # fallback with that name. On Python >= 3.11 the name is imported from typing.
    "tensordict.tensorclass": {"dataclass_transform"},
    "tensordict.typedtensordict": {"dataclass_transform"},
    # The names in ``discrete.__all__`` are the classes of
    # ``tensordict.nn.distributions.distributions_maps``. rand_one_hot is
    # public through ``tensordict.nn``.
    "tensordict.nn.distributions.discrete": {"rand_one_hot"},
}


def _public_module_names(package=tensordict):
    yield package.__name__
    for info in pkgutil.iter_modules(package.__path__, package.__name__ + "."):
        if info.name.rsplit(".", 1)[-1].startswith("_"):
            continue
        if info.name in _NOT_PUBLIC_MODULES:
            continue
        if info.ispkg:
            yield from _public_module_names(importlib.import_module(info.name))
        else:
            yield info.name


@pytest.mark.parametrize("module_name", sorted(_public_module_names()))
def test_public_module_all(module_name):
    # Import by name: ``tensordict.memmap`` and ``tensordict.tensorclass`` are
    # a function and a decorator as attributes of the package.
    module = importlib.import_module(module_name)
    namespace = vars(module)
    assert "__all__" in namespace, f"{module_name} does not define __all__"
    module_all = namespace["__all__"]
    assert isinstance(module_all, (list, tuple))
    assert all(isinstance(name, str) for name in module_all)
    assert len(set(module_all)) == len(module_all), "__all__ has duplicates"
    # A name served by a module __getattr__ is not in vars(module).
    undefined = [name for name in module_all if name not in namespace]
    assert not undefined, f"{module_name}.__all__ lists undefined names: {undefined}"
    exempt = _NOT_IN_ALL_PENDING.get(module_name, set()) | _NOT_IN_ALL.get(
        module_name, set()
    )
    missing = sorted(
        name
        for name, obj in namespace.items()
        if not name.startswith("_")
        and (inspect.isfunction(obj) or inspect.isclass(obj))
        and obj.__module__ == module_name
        and name not in module_all
        and name not in exempt
    )
    assert not missing, f"{module_name}.__all__ misses public names: {missing}"


def _is_no_default(node):
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return any(_is_no_default(elt) for elt in node.elts)
    return (isinstance(node, ast.Name) and node.id == "NO_DEFAULT") or (
        isinstance(node, ast.Attribute) and node.attr == "NO_DEFAULT"
    )


def test_no_default_compared_by_identity():
    # NO_DEFAULT is an IntEnum equal to 0, so ==, != and in also match dim=0
    package = Path(tensordict.__file__).parent
    root = package.parent
    offenders = []
    for path in sorted(package.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Compare):
                continue
            operands = [node.left, *node.comparators]
            for op, left, right in zip(node.ops, operands, operands[1:]):
                if isinstance(op, (ast.Is, ast.IsNot)):
                    continue
                if _is_no_default(left) or _is_no_default(right):
                    offenders.append(
                        f"{path.relative_to(root)}:{node.lineno}: {ast.unparse(node)}"
                    )
    assert not offenders, "compare NO_DEFAULT with is / is not:\n" + "\n".join(
        offenders
    )


def test_public_module_names():
    module_names = set(_public_module_names())
    for module_name in (
        "tensordict",
        "tensordict.memmap",
        "tensordict.nn.distributions.truncated_normal",
        "tensordict.prototype.fx",
        "tensordict.tensorclass",
    ):
        assert module_name in module_names
    assert not any(
        part.startswith("_") for name in module_names for part in name.split(".")
    )


def test_testing_module_is_deprecated():
    import tensordict._testing
    import tensordict.testing

    with pytest.warns(
        DeprecationWarning,
        match=r"^tensordict\.testing\.MyDistData is deprecated and will be removed "
        r"in TensorDict 0\.17\.$",
    ) as record:
        from tensordict.testing import MyDistData
    assert record[0].filename == __file__
    assert MyDistData is tensordict._testing.MyDistData
    assert MyDistData.__module__ == "tensordict._testing"


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
