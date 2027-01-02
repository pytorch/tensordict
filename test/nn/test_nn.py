# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import asyncio
import contextlib
import copy
import functools
import gc
import importlib
import inspect
import math
import os
import pathlib
import pickle
import queue
import re
import signal
import subprocess
import sys
import threading
import typing
import unittest
import warnings
import weakref
from collections import OrderedDict
from collections.abc import MutableSequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import tensordict.nn.common
import tensordict.nn.distributions
import tensordict.nn.distributions.truncated_normal
import tensordict.nn.params
import tensordict.nn.probabilistic
import tensordict.nn.utils
import torch
from _utils_internal import is_npu_available
from functorch import make_functional_with_buffers as make_functional_functorch
from tensordict import (
    is_leaf_nontensor,
    is_tensor_collection,
    lazy_stack,
    MemoryMappedTensor,
    MetaData,
    NonTensorData,
    NonTensorStack,
    PersistentTensorDict,
    set_list_to_stack,
    tensorclass,
    TensorDict,
    TensorDictBase,
    TypedTensorDict,
    unravel_key,
    unravel_key_list,
)
from tensordict.nn import (
    as_tensordict_module,
    dispatch,
    inv_softplus,
    mappings,
    ProbabilisticTensorDictModule,
    ProbabilisticTensorDictSequential,
    TensorClassModuleBase,
    TensorDictModuleBase,
    TensorDictParams,
    TensorDictSequential,
    WrapModule,
)
from tensordict.nn.common import TensorDictModule, TensorDictModuleWrapper
from tensordict.nn.distributions import (
    AddStateIndependentNormalScale,
    Delta,
    NormalParamExtractor,
    OneHotCategorical,
    TruncatedNormal,
)
from tensordict.nn.distributions.composite import CompositeDistribution
from tensordict.nn.distributions.truncated_normal import TruncatedStandardNormal
from tensordict.nn.ensemble import EnsembleModule, functional_vmap
from tensordict.nn.probabilistic import (
    _interaction_type,
    interaction_type,
    InteractionType,
    set_interaction_type,
)
from tensordict.nn.tensorclass_module import InputClass, OutputClass
from tensordict.nn.utils import (
    _composite_lp_aggregate,
    _dispatch_td_nn_modules,
    _set_dispatch_td_nn_modules,
    _set_dispatch_td_nn_modules_thread_local,
    _skip_existing,
    composite_lp_aggregate,
    set_composite_lp_aggregate,
    set_skip_existing,
    skip_existing,
)
from tensordict.tensorclass import TensorClass
from tensordict.utils import (
    _CONTEXT_MANAGERS,
    _ContextManager,
    _MAX_OPEN_BLOCKS,
    _OwnModeBlock,
)
from torch import distributions, nn, vmap
from torch.distributions import Categorical, Normal
from torch.nn.parameter import Buffer
from torch.utils._pytree import tree_map

_has_onnx = importlib.util.find_spec("onnxruntime", None) is not None

IS_FB = os.getenv("PYTORCH_TEST_FBCODE")

# Capture all warnings
pytestmark = [
    pytest.mark.filterwarnings("error"),
    # #3815: their tests wrap tensorclasses with float tensors
    pytest.mark.filterwarnings(
        "ignore:TensorDictParams keeps the float tensors inside a tensorclass"
    ),
    pytest.mark.filterwarnings(
        "ignore:You are using `torch.load` with `weights_only=False`"
    ),
    pytest.mark.filterwarnings("ignore:enable_nested_tensor is True"),
    pytest.mark.filterwarnings(
        "ignore:`include_sum` wasn't set when building the `CompositeDistribution`"
    ),
    pytest.mark.filterwarnings(
        "ignore:`inplace` wasn't set when building the `CompositeDistribution`"
    ),
]

PYTORCH_TEST_FBCODE = os.getenv("PYTORCH_TEST_FBCODE")
if PYTORCH_TEST_FBCODE:
    pytestmark.append(
        pytest.mark.filterwarnings("ignore:aggregate_probabilities"),
    )
    pytestmark.append(
        pytest.mark.filterwarnings("ignore:include_sum"),
    )
    pytestmark.append(
        pytest.mark.filterwarnings("ignore:inplace"),
    )


def get_device():
    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
    elif is_npu_available():
        device = torch.device("npu:0")
    elif torch.mps.is_available():
        device = torch.device("mps:0")
    return device


def _run_in_fork_while_held(lock, action):
    # Forks while another thread holds lock, and runs action in the child under
    # a time limit: the child exits 0 if action returns, and is killed if it
    # waits for the thread that holds the lock, which the child does not have.
    held, release = threading.Event(), threading.Event()

    def hold():
        with lock:
            held.set()
            release.wait(30)

    thread = threading.Thread(target=hold)
    thread.start()
    try:
        assert held.wait(30)
        with warnings.catch_warnings():
            # Python 3.12+ warns that fork() in a process with threads may
            # deadlock in the child: the case this checks
            warnings.simplefilter("ignore", DeprecationWarning)
            pid = os.fork()
        if pid == 0:
            code = 1
            try:
                signal.alarm(10)
                action()
                code = 0
            finally:
                os._exit(code)
    finally:
        release.set()
        thread.join(30)
    assert not thread.is_alive()
    _, status = os.waitpid(pid, 0)
    return status


@pytest.fixture
def _isolated_modes():
    # For the per-thread mode tests: hides the default blocks that earlier
    # tests left open in this thread, and the warnings that an earlier test
    # stopped for good (_ModeManager.give_up), then puts all back as it was
    managers = (_interaction_type, _skip_existing, _composite_lp_aggregate)
    names = ("_open_default", "_gave_up", "_base_mode")
    saved = [[getattr(m, name) for name in names] for m in managers]
    stacks = [m._local.stack for m in managers]
    for m in managers:
        m._open_default, m._gave_up, m._base_mode = [], False, m._mode
        m._local.stack = []
    yield
    for m, values, stack in zip(managers, saved, stacks):
        for name, value in zip(names, values):
            setattr(m, name, value)
        m._local.stack = stack


class TestInteractionType:
    def test_public_interaction_type(self):
        assert "interaction_type" in tensordict.nn.__all__
        assert tensordict.nn.interaction_type is interaction_type
        with set_interaction_type("mode"):
            assert tensordict.nn.interaction_type() == InteractionType.MODE

    def test_base(self):
        with set_interaction_type("DETERMINISTIC"):
            assert interaction_type() == InteractionType.DETERMINISTIC

        with set_interaction_type("MODE"):
            assert interaction_type() == InteractionType.MODE

        with set_interaction_type("MEDIAN"):
            assert interaction_type() == InteractionType.MEDIAN

        with set_interaction_type("MEAN"):
            assert interaction_type() == InteractionType.MEAN

        with set_interaction_type("RANDOM"):
            assert interaction_type() == InteractionType.RANDOM

        with set_interaction_type("mode"):
            assert interaction_type() == InteractionType.MODE

        with set_interaction_type("median"):
            assert interaction_type() == InteractionType.MEDIAN

        with set_interaction_type("mean"):
            assert interaction_type() == InteractionType.MEAN

        with set_interaction_type("random"):
            assert interaction_type() == InteractionType.RANDOM

        with set_interaction_type(InteractionType.DETERMINISTIC):
            assert interaction_type() == InteractionType.DETERMINISTIC

        with set_interaction_type(InteractionType.MODE):
            assert interaction_type() == InteractionType.MODE

        with set_interaction_type(InteractionType.MEDIAN):
            assert interaction_type() == InteractionType.MEDIAN

        with set_interaction_type(InteractionType.MEAN):
            assert interaction_type() == InteractionType.MEAN

        with set_interaction_type(InteractionType.RANDOM):
            assert interaction_type() == InteractionType.RANDOM

    @pytest.mark.parametrize(
        "str_and_expected_type",
        [
            ("mode", InteractionType.MODE),
            ("deterministic", InteractionType.DETERMINISTIC),
            ("MEDIAN", InteractionType.MEDIAN),
            ("Mean", InteractionType.MEAN),
            ("RanDom", InteractionType.RANDOM),
        ],
    )
    def test_from_str_correct_conversion(self, str_and_expected_type):
        type_str, expected_type = str_and_expected_type
        assert InteractionType.from_str(type_str) == expected_type

    @pytest.mark.parametrize("unsupported_type_str", ["foo"])
    def test_from_str_correct_raise(self, unsupported_type_str):
        with pytest.raises(ValueError, match=" is not a valid InteractionType"):
            InteractionType.from_str(unsupported_type_str)

    # Each switch, the function that reads it, and two values with the mode
    # that each gives
    _SWITCHES = [
        (
            set_interaction_type,
            interaction_type,
            ("random", InteractionType.RANDOM),
            ("mean", InteractionType.MEAN),
        ),
        (set_skip_existing, skip_existing, (True, True), (["out"], ["out"])),
        (
            set_composite_lp_aggregate,
            composite_lp_aggregate,
            (True, True),
            (False, False),
        ),
    ]

    @pytest.mark.parametrize("switch, read, first, second", _SWITCHES)
    def test_thread_local(self, switch, read, first, second):
        # A thread_local block changes the mode of its own thread only, and
        # blocks that overlap in two threads restore their own thread's mode.
        base = read()
        in_block, release = threading.Event(), threading.Event()
        seen = {}

        def other_thread():
            with switch(first[0], thread_local=True):
                seen["inside"] = read()
                # a block without the flag stays in this thread too
                with switch(second[0]):
                    seen["nested"] = read()
                    in_block.set()
                    release.wait(10)
            seen["after"] = read()

        thread = threading.Thread(target=other_thread)
        thread.start()
        try:
            assert in_block.wait(10)
            assert read() == base
            with switch(second[0], thread_local=True):
                assert read() == second[1]
                release.set()
                thread.join(10)
                assert read() == second[1]
            assert read() == base
        finally:
            release.set()
            thread.join(10)
        assert seen == {"inside": first[1], "nested": second[1], "after": base}
        assert switch(first[0], thread_local=True).clone().thread_local

    @pytest.mark.parametrize("switch, read, first, second", _SWITCHES)
    def test_process_wide_default(self, switch, read, first, second):
        # Without thread_local, the mode that a thread sets applies to all
        # threads, as before.
        base = read()
        seen = {}

        def other_thread():
            seen["thread"] = read()

        with switch(first[0]):
            thread = threading.Thread(target=other_thread)
            with pytest.warns(FutureWarning, match="Starting with TensorDict 0.18"):
                thread.start()
                thread.join(10)
        assert seen == {"thread": first[1]}
        assert read() == base

    _ALL_SWITCHES = [s[:3] for s in _SWITCHES]

    class _Seen(list):
        # The modes that a thread read, and the warnings that it got
        warnings = 0

    @staticmethod
    def _counted_read(read, seen):
        # One read, which records its warnings. Without free threading,
        # catch_warnings changes the warning state of all threads: the test
        # holds the other threads still while a thread reads.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            value = read()
        seen.warnings += sum(
            issubclass(w.category, FutureWarning)
            and "TensorDict 0.18" in str(w.message)
            for w in caught
        )
        return value

    def _hold_block_in_thread(self, block, read):
        # Opens the block in another thread and keeps it open until released
        in_block, release = threading.Event(), threading.Event()
        seen = self._Seen()

        def other():
            with block:
                seen.append(self._counted_read(read, seen))
                in_block.set()
                release.wait(10)
                seen.append(self._counted_read(read, seen))

        thread = threading.Thread(target=other, name="owner")
        thread.start()
        assert in_block.wait(10)
        return thread, release, seen

    @staticmethod
    def _read_in_thread(read, times=1):
        # Reads the mode in a new thread, which opened no block, and counts
        # the warnings of the change in TensorDict 0.18 that the reads give
        seen = {}

        def reader():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                for _ in range(times):
                    seen["value"] = read()
            seen["warnings"] = sum(
                issubclass(w.category, FutureWarning)
                and "TensorDict 0.18" in str(w.message)
                for w in caught
            )

        thread = threading.Thread(target=reader)
        thread.start()
        thread.join(10)
        assert not thread.is_alive()
        return seen["value"], seen["warnings"]

    @pytest.mark.usefixtures("_isolated_modes")
    @pytest.mark.parametrize("switch, read, first", _ALL_SWITCHES)
    def test_default_block_read_warns_threads(self, switch, read, first):
        # A thread that reads a mode which another thread's still-open block
        # set, with thread_local unspecified, gets one FutureWarning however
        # often it reads; the block's own thread gets none.
        base = read()
        thread, release, seen = self._hold_block_in_thread(switch(first[0]), read)
        try:
            assert self._read_in_thread(read, times=3) == (first[1], 1)
            assert self._read_in_thread(read) == (first[1], 1)
        finally:
            release.set()
            thread.join(10)
        assert not thread.is_alive()
        assert seen == [first[1], first[1]]
        assert seen.warnings == 0
        assert self._read_in_thread(read) == (base, 0)

    @pytest.mark.usefixtures("_isolated_modes")
    @pytest.mark.parametrize("thread_local", [False, True])
    @pytest.mark.parametrize("switch, read, first", _ALL_SWITCHES)
    def test_explicit_block_read_no_warning_threads(
        self, switch, read, first, thread_local
    ):
        # A block that passes thread_local does not warn other threads.
        base = read()
        thread, release, seen = self._hold_block_in_thread(
            switch(first[0], thread_local=thread_local), read
        )
        try:
            expected = base if thread_local else first[1]
            assert self._read_in_thread(read) == (expected, 0)
        finally:
            release.set()
            thread.join(10)
        assert not thread.is_alive()

    @pytest.mark.usefixtures("_isolated_modes")
    def test_set_read_no_warning_threads(self):
        # .set() sets a process-wide default that other threads are meant to
        # read: no warning.
        base = composite_lp_aggregate()
        setter = set_composite_lp_aggregate(not base)
        setter.set()
        try:
            assert self._read_in_thread(composite_lp_aggregate) == (not base, 0)
        finally:
            setter.unset()
        assert composite_lp_aggregate() == base

    @pytest.mark.usefixtures("_isolated_modes")
    def test_default_block_pool_worker_no_warning_threads(self):
        # A worker of tensordict's own thread pool reads the mode of the
        # thread that submitted the task, and gets no warning.
        td = TensorDict(a=torch.zeros(()), b=torch.zeros(()))
        caught = []

        def fn(x):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                is_random = interaction_type() is InteractionType.RANDOM
            caught.extend(w)
            return x + is_random

        with set_interaction_type("random"):
            out = td._fast_apply(fn, num_threads=2)
        assert (out == 1).all()
        assert caught == []

    @pytest.mark.usefixtures("_isolated_modes")
    def test_default_blocks_two_modes_pool_worker_no_warning_threads(self):
        # A caller in default blocks of two modes: the workers of tensordict's
        # thread pool read both of the caller's modes, without a warning, and
        # end each task with no block of their own.
        td = TensorDict(a=torch.zeros(()), b=torch.zeros(()), c=torch.zeros(()))
        caught, stacks = [], []
        aggregate = not composite_lp_aggregate()

        def fn(x):
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                ok = interaction_type() is InteractionType.RANDOM and (
                    composite_lp_aggregate() is aggregate
                )
            caught.extend(w)
            stacks.append(len(_interaction_type._local.stack))
            return x + ok

        with set_interaction_type("random"), set_composite_lp_aggregate(aggregate):
            out = td._fast_apply(fn, num_threads=2)
        assert (out == 1).all()
        assert caught == []
        assert stacks == [1, 1, 1]
        assert not _interaction_type._open_default
        assert not _composite_lp_aggregate._open_default

    # set_composite_lp_aggregate is left out: its default mode, None, reads
    # as False, so no block keeps it
    @pytest.mark.parametrize(
        "switch, read, first",
        [s for s in _ALL_SWITCHES if s[0] is not set_composite_lp_aggregate],
    )
    @pytest.mark.usefixtures("_isolated_modes")
    def test_default_block_keeps_mode_no_warning_threads(self, switch, read, first):
        # A default block that keeps the mode changes nothing that other
        # threads read: no warning.
        value = read()
        thread, release, seen = self._hold_block_in_thread(switch(value), read)
        try:
            assert self._read_in_thread(read) == (value, 0)
        finally:
            release.set()
            thread.join(10)
        assert not thread.is_alive()
        assert seen == [value, value]

    @pytest.mark.usefixtures("_isolated_modes")
    def test_default_blocks_same_mode_no_warning_threads(self):
        # Two threads each hold a default block with the same mode: each reads
        # its own block's mode, as it will in TensorDict 0.18, without a
        # warning.
        entered = [threading.Event(), threading.Event()]
        go = threading.Event()
        both_read = threading.Barrier(2, timeout=10)
        seen = []

        def holder(i):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with set_interaction_type("random"):
                    entered[i].set()
                    go.wait(10)
                    # Both blocks are open here
                    seen.append(interaction_type())
                    both_read.wait()
            seen.append(len(caught))

        threads = [threading.Thread(target=holder, args=(i,)) for i in range(2)]
        threads[0].start()
        try:
            assert entered[0].wait(10)
            threads[1].start()
            assert entered[1].wait(10)
            go.set()
        finally:
            go.set()
            for thread in threads:
                if thread.is_alive() or thread.ident is not None:
                    thread.join(10)
        assert not any(thread.is_alive() for thread in threads)
        assert seen.count(InteractionType.RANDOM) == 2
        assert seen.count(0) == 2
        # The second block restores the mode that the first one set, as
        # process-wide blocks did before: put the default back
        _interaction_type.set_mode(None)

    class _Holder:
        # A thread that holds a block open and reads the mode when asked, and
        # counts the warnings of the change in TensorDict 0.18 that it gets
        def __init__(self, block, read):
            self.block, self.read = block, read
            self.ask, self.answered = threading.Event(), threading.Event()
            self.entered, self.leave = threading.Event(), threading.Event()
            self.value, self.warnings = None, 0
            self.thread = threading.Thread(target=self._run)
            self.thread.start()
            assert self.entered.wait(10)

        def _run(self):
            with self.block:
                self.entered.set()
                while True:
                    self.ask.wait(10)
                    self.ask.clear()
                    if self.leave.is_set():
                        break
                    self.value = TestInteractionType._counted_read(self.read, self)
                    self.answered.set()

        def read_now(self):
            self.answered.clear()
            self.ask.set()
            assert self.answered.wait(10)
            return self.value

        def exit(self):
            self.leave.set()
            self.ask.set()
            self.thread.join(10)
            assert not self.thread.is_alive()

    @pytest.mark.usefixtures("_isolated_modes")
    @pytest.mark.parametrize("thread_local", [None, False])
    def test_own_block_exit_back_to_other_thread_mode_threads(self, thread_local):
        # A thread enters and exits a block of its own while another thread's
        # default block is open, then reads the other thread's mode, which it
        # will not read in TensorDict 0.18: a warning.
        a = self._Holder(set_interaction_type("random"), lambda: None)
        try:

            def read_after_block():
                with set_interaction_type("mean", thread_local=thread_local):
                    pass
                return interaction_type()

            assert self._read_in_thread(read_after_block) == (
                InteractionType.RANDOM,
                1,
            )
        finally:
            a.exit()
        assert interaction_type() is None

    @pytest.mark.usefixtures("_isolated_modes")
    def test_set_while_default_block_open_threads(self):
        # .set() while another thread holds a default block: a thread outside
        # of any block reads the set mode without a warning, the block's thread
        # reads it with one, since in TensorDict 0.18 it reads its block's.
        base = composite_lp_aggregate()
        a = self._Holder(set_composite_lp_aggregate(base), composite_lp_aggregate)
        setter = set_composite_lp_aggregate(not base)
        try:
            setter.set()
            try:
                assert self._read_in_thread(composite_lp_aggregate) == (not base, 0)
                assert a.read_now() is (not base)
            finally:
                setter.unset()
        finally:
            a.exit()
        assert a.warnings == 1
        assert composite_lp_aggregate() is base

    @pytest.mark.usefixtures("_isolated_modes")
    def test_set_and_block_methods_mixed(self):
        # .set() then __exit__ restores the mode, and __enter__ then unset()
        # ends the block, as each pair did before.
        base = composite_lp_aggregate()
        setter = set_composite_lp_aggregate(not base)
        setter.set()
        assert composite_lp_aggregate() is (not base)
        setter.__exit__(None, None, None)
        assert composite_lp_aggregate() is base
        setter.__enter__()
        assert composite_lp_aggregate() is (not base)
        setter.unset()
        assert composite_lp_aggregate() is base
        assert not _composite_lp_aggregate._open_default

    @pytest.mark.usefixtures("_isolated_modes")
    def test_default_block_back_to_base_no_warning_threads(self):
        # A default block that sets the mode back to the base, while another
        # thread's default block is open: a thread in no block reads the base,
        # as it will in TensorDict 0.18, without a warning.
        a, release_a, _ = self._hold_block_in_thread(
            set_interaction_type("random"), interaction_type
        )
        b = None
        try:
            b, release_b, _ = self._hold_block_in_thread(
                set_interaction_type(None), interaction_type
            )
            assert self._read_in_thread(interaction_type) == (None, 0)
        finally:
            if b is not None:
                release_b.set()
                b.join(10)
                assert not b.is_alive()
            release_a.set()
            a.join(10)
        assert not a.is_alive()
        assert interaction_type() is None

    @pytest.mark.usefixtures("_isolated_modes")
    def test_default_blocks_exit_out_of_order_threads(self):
        # Two threads' default blocks that exit out of order: the mode that
        # the first one restores at its exit is the base, which a thread in
        # no block reads without a warning.
        a, release_a, _ = self._hold_block_in_thread(
            set_interaction_type("random"), interaction_type
        )
        b = None
        try:
            b, release_b, seen_b = self._hold_block_in_thread(
                set_interaction_type("mean"), interaction_type
            )
            assert self._read_in_thread(interaction_type) == (
                InteractionType.MEAN,
                1,
            )
            release_a.set()
            a.join(10)
            assert not a.is_alive()
            assert self._read_in_thread(interaction_type) == (None, 0)
        finally:
            release_a.set()
            a.join(10)
            if b is not None:
                release_b.set()
                b.join(10)
                assert not b.is_alive()
            # The second block restores the mode that the first one set, as
            # process-wide blocks did before: put the default back
            _interaction_type.set_mode(None)
        assert interaction_type() is None
        # The second thread read None after the first thread's exit, while in
        # TensorDict 0.18 it reads its own block's mode: it was warned
        assert seen_b == [InteractionType.MEAN, None]
        assert seen_b.warnings == 1

    @pytest.mark.usefixtures("_isolated_modes")
    def test_explicit_block_inside_default_block_threads(self):
        # A thread_local=False block, entered while another thread's default
        # block is open, sets a mode that other threads read without a
        # warning; once it exits, the default block's mode is back, and
        # reading it warns.
        a, release_a, _ = self._hold_block_in_thread(
            set_interaction_type("random"), interaction_type
        )
        try:
            b, release_b, _ = self._hold_block_in_thread(
                set_interaction_type("mean", thread_local=False), interaction_type
            )
            try:
                assert self._read_in_thread(interaction_type) == (
                    InteractionType.MEAN,
                    0,
                )
            finally:
                release_b.set()
                b.join(10)
            assert not b.is_alive()
            assert self._read_in_thread(interaction_type) == (
                InteractionType.RANDOM,
                1,
            )
        finally:
            release_a.set()
            a.join(10)
        assert not a.is_alive()
        assert interaction_type() is None

    @pytest.mark.usefixtures("_isolated_modes")
    def test_explicit_block_inside_own_default_block_threads(self):
        # A thread_local=False block inside a thread's own default block: the
        # thread reads both modes without a warning, and a thread in no block
        # that reads the default block's mode gets one.
        entered, release = threading.Event(), threading.Event()
        seen = []

        def owner():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with set_interaction_type("random"):
                    with set_interaction_type("mean", thread_local=False):
                        seen.append(interaction_type())
                    seen.append(interaction_type())
                    entered.set()
                    release.wait(10)
            seen.append(len(caught))

        thread = threading.Thread(target=owner)
        thread.start()
        try:
            assert entered.wait(10)
            assert self._read_in_thread(interaction_type) == (
                InteractionType.RANDOM,
                1,
            )
        finally:
            release.set()
            thread.join(10)
        assert not thread.is_alive()
        assert seen == [InteractionType.MEAN, InteractionType.RANDOM, 0]
        assert self._read_in_thread(interaction_type) == (None, 0)

    @pytest.mark.usefixtures("_isolated_modes")
    def test_default_block_nested_in_itself_threads(self):
        # One default block instance nested in itself closes both of its
        # blocks: afterwards, no block is open for the warning.
        block = set_interaction_type("random")
        with block:
            with block:
                pass
        assert not _interaction_type._open_default
        # The mode stays as the inner block found it, as before
        _interaction_type.set_mode(None)
        assert self._read_in_thread(interaction_type) == (None, 0)

    _MANAGERS = {
        set_interaction_type: _interaction_type,
        set_skip_existing: _skip_existing,
        set_composite_lp_aggregate: _composite_lp_aggregate,
    }

    @classmethod
    def _in_one_thread(cls, switch, fn):
        # Runs fn in a new thread, the only one with blocks, so that the test
        # thread keeps its warning state; returns what fn returns and the
        # warnings of the change in TensorDict 0.18. Puts the mode back after.
        manager = cls._MANAGERS[switch]
        before = manager._mode
        open_before = len(manager._open_default)
        out = {}

        def run():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                warnings.simplefilter("error", FutureWarning)
                try:
                    out["value"] = fn()
                except FutureWarning as warning:
                    caught.append(warning)
            out["warnings"] = sum("TensorDict 0.18" in str(w) for w in caught)

        thread = threading.Thread(target=run)
        thread.start()
        thread.join(10)
        manager.set_mode(before)
        assert len(manager._open_default) == open_before
        return out.get("value"), out["warnings"]

    @pytest.mark.usefixtures("_isolated_modes")
    @pytest.mark.parametrize("switch, read, first, second", _SWITCHES)
    def test_out_of_order_exits_in_one_thread_do_not_warn(
        self, switch, read, first, second
    ):
        # Three default blocks c, a, b; a exits, then b. The mode is the one
        # that b found, as before, and that this thread reads in 0.18 too.
        def run():
            c, a, b = switch(first[0]), switch(second[0]), switch(first[0])
            c.__enter__()
            a.__enter__()
            b.__enter__()
            a.__exit__(None, None, None)
            b.__exit__(None, None, None)
            inside = read()
            c.__exit__(None, None, None)
            return inside, read()

        base = read()
        assert self._in_one_thread(switch, run) == ((second[1], base), 0)

    @pytest.mark.usefixtures("_isolated_modes")
    def test_out_of_order_async_tasks_in_one_thread_do_not_warn(self):
        # asyncio tasks of one thread hold default blocks across awaits and
        # end in the order 2, 3, 1: they read the modes they read before.
        async def task(mode, start, stop, log):
            await start.wait()
            with set_interaction_type(mode):
                log.append((mode, "in", interaction_type()))
                await stop.wait()
                log.append((mode, "end", interaction_type()))
            log.append((mode, "out", interaction_type()))

        async def main():
            log = []
            events = {k: asyncio.Event() for k in "s1 s2 s3 e1 e2 e3".split()}
            tasks = [
                asyncio.create_task(task(mode, events[f"s{i}"], events[f"e{i}"], log))
                for i, mode in [(1, "mean"), (2, "random"), (3, "mode")]
            ]
            for k in ["s1", "s2", "s3", "e2", "e3", "e1"]:
                events[k].set()
                await asyncio.sleep(0)
                await asyncio.sleep(0)
            await asyncio.gather(*tasks)
            return log

        log, n_warnings = self._in_one_thread(
            set_interaction_type, lambda: asyncio.run(main())
        )
        mean, rand, mode = (
            InteractionType.MEAN,
            InteractionType.RANDOM,
            InteractionType.MODE,
        )
        assert log == [
            ("mean", "in", mean),
            ("random", "in", rand),
            ("mode", "in", mode),
            ("random", "end", mode),
            ("random", "out", mean),
            ("mode", "end", mean),
            ("mode", "out", rand),
            ("mean", "end", rand),
            ("mean", "out", None),
        ]
        assert n_warnings == 0

    @pytest.mark.usefixtures("_isolated_modes")
    @pytest.mark.parametrize("switch, read, first, second", _SWITCHES)
    def test_generator_blocks_in_one_thread_do_not_warn(
        self, switch, read, first, second
    ):
        # Two generators of one thread hold default blocks across yield and
        # end out of order, inside a third block.
        def gen(mode):
            with switch(mode):
                yield read()
                yield read()
            yield read()

        def run():
            seen = []
            with switch(first[0]):
                g1, g2 = gen(second[0]), gen(first[0])
                seen += [next(g1), next(g2), next(g1), next(g1)]
                seen += [read(), next(g2), next(g2), read()]
            return seen

        base = read()
        assert self._in_one_thread(switch, run) == (
            [second[1], first[1], first[1], first[1]]
            + [first[1], first[1], second[1], second[1]],
            0,
        )
        assert read() == base

    @pytest.mark.usefixtures("_isolated_modes")
    @pytest.mark.parametrize("thread_local", [None, False])
    @pytest.mark.parametrize("switch, read, first, second", _SWITCHES)
    def test_block_nested_in_itself_in_one_thread_does_not_warn(
        self, switch, read, first, second, thread_local
    ):
        # An instance nested in itself, inside another default block: both of
        # its exits restore the mode from before its last entry, as before.
        def run():
            block = switch(second[0], thread_local=thread_local)
            with switch(first[0]):
                with block:
                    with block:
                        pass
                    inside = read()
                after = read()
            with switch(first[0]):
                return inside, after, read()

        assert self._in_one_thread(switch, run) == (
            (second[1], second[1], first[1]),
            0,
        )

    @pytest.mark.usefixtures("_isolated_modes")
    @pytest.mark.parametrize("switch, read, first, second", _SWITCHES)
    def test_default_exit_in_thread_local_block_in_one_thread_does_not_warn(
        self, switch, read, first, second
    ):
        # A default block that exits inside a later thread_local=True block of
        # its thread, inside a third default block.
        def run():
            with switch(first[0]):
                a = switch(second[0])
                a.__enter__()
                with switch(first[0], thread_local=True):
                    a.__exit__(None, None, None)
                    inside = read()
                return inside, read()

        assert self._in_one_thread(switch, run) == ((first[1], second[1]), 0)

    @pytest.mark.usefixtures("_isolated_modes")
    @pytest.mark.parametrize("use_set", [False, True])
    @pytest.mark.parametrize("switch, read, first, second", _SWITCHES)
    def test_explicit_exit_in_thread_local_block_in_one_thread_does_not_warn(
        self, switch, read, first, second, use_set
    ):
        # A thread_local=False block entered inside a default block, that
        # exits inside a later thread_local=True block of its thread.
        if use_set and switch is not set_composite_lp_aggregate:
            pytest.skip("only set_composite_lp_aggregate has set()")

        def run():
            with switch(first[0]):
                block = switch(second[0], thread_local=False)
                if use_set:
                    block.set()
                else:
                    block.__enter__()
                with switch(first[0], thread_local=True):
                    if use_set:
                        block.unset()
                    else:
                        block.__exit__(None, None, None)
                    inside = read()
                return inside, read()

        assert self._in_one_thread(switch, run) == ((first[1], second[1]), 0)

    @pytest.mark.usefixtures("_isolated_modes")
    def test_explicit_exit_in_thread_local_block_other_thread_threads(self):
        # The same, and another thread that reads outside any block: it reads
        # the explicit block's mode, which it does not read in 0.18 (the base),
        # so it is warned, and the thread with the blocks is not.
        block = set_interaction_type("random", thread_local=False)

        def run():
            with set_interaction_type("mean"):
                block.__enter__()
                with set_interaction_type("mode", thread_local=True):
                    block.__exit__(None, None, None)
                return interaction_type(), self._read_in_thread(interaction_type)

        assert self._in_one_thread(set_interaction_type, run) == (
            (InteractionType.RANDOM, (InteractionType.RANDOM, 1)),
            0,
        )

    @pytest.mark.usefixtures("_isolated_modes")
    @pytest.mark.parametrize("read_between", [False, True])
    def test_other_thread_block_open_across_exit_threads(self, read_between):
        # T1 enters c; T2 enters e; T1 enters and exits d; T2 exits e. T1 then
        # reads c's mode, today and in 0.18: no warning. A read of T1 between
        # the two exits gets e's mode, which T1 does not read in 0.18: warned.
        steps = [threading.Event() for _ in range(4)]
        seen = self._Seen()

        def t1():
            with set_interaction_type("mean"):
                seen.append(self._counted_read(interaction_type, seen))
                steps[0].set()
                assert steps[1].wait(10)
                with set_interaction_type("mode"):
                    seen.append(self._counted_read(interaction_type, seen))
                if read_between:
                    seen.append(self._counted_read(interaction_type, seen))
                steps[2].set()
                assert steps[3].wait(10)
                seen.append(self._counted_read(interaction_type, seen))

        def t2():
            assert steps[0].wait(10)
            with set_interaction_type("random"):
                steps[1].set()
                assert steps[2].wait(10)
            steps[3].set()

        threads = [threading.Thread(target=t1), threading.Thread(target=t2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        _interaction_type.set_mode(None)
        mean, mode = InteractionType.MEAN, InteractionType.MODE
        if read_between:
            assert seen == [mean, mode, InteractionType.RANDOM, mean]
            assert seen.warnings == 1
        else:
            assert seen == [mean, mode, mean]
            assert seen.warnings == 0

    @pytest.mark.usefixtures("_isolated_modes")
    def test_thread_local_block_while_other_thread_block_open_threads(self):
        # T1, inside c, enters and leaves a thread_local=True block while T2's
        # default block is open; after T2's exit, T1 reads c's mode with no
        # warning, as in 0.18.
        steps = [threading.Event() for _ in range(3)]
        seen = self._Seen()

        def t1():
            with set_interaction_type("mean"):
                steps[0].set()
                assert steps[1].wait(10)
                with set_interaction_type("mode", thread_local=True):
                    seen.append(self._counted_read(interaction_type, seen))
                steps[2].set()
                thread2.join(10)
                seen.append(self._counted_read(interaction_type, seen))

        def t2():
            assert steps[0].wait(10)
            with set_interaction_type("random"):
                steps[1].set()
                assert steps[2].wait(10)

        thread1 = threading.Thread(target=t1)
        thread2 = threading.Thread(target=t2)
        thread1.start()
        thread2.start()
        thread1.join(10)
        thread2.join(10)
        _interaction_type.set_mode(None)
        assert seen == [InteractionType.MODE, InteractionType.MEAN]
        assert seen.warnings == 0

    @pytest.mark.usefixtures("_isolated_modes")
    @pytest.mark.parametrize("thread_local", [None, False])
    @pytest.mark.parametrize("switch, read, first, second", _SWITCHES)
    def test_extra_exit_returns(self, switch, read, first, second, thread_local):
        # An exit more than the entries returns, and restores the mode from
        # before the last entry, as before.
        def run():
            block = switch(first[0], thread_local=thread_local)
            with switch(second[0]):
                with block:
                    pass
                block.__exit__(None, None, None)
                return read()

        assert self._in_one_thread(switch, run) == (second[1], 0)

    @pytest.mark.usefixtures("_isolated_modes")
    @pytest.mark.parametrize("thread_local", [None, False])
    def test_extra_unset_returns(self, thread_local):
        # .set(), .unset(), .unset(): the second unset() returns, as before
        def run():
            block = set_composite_lp_aggregate(True, thread_local=thread_local)
            with set_composite_lp_aggregate(False):
                block.set()
                block.unset()
                block.unset()
                return composite_lp_aggregate()

        assert self._in_one_thread(set_composite_lp_aggregate, run) == (False, 0)

    @pytest.mark.usefixtures("_isolated_modes")
    @pytest.mark.parametrize("other", [False, True])
    def test_log_prob_false_block_other_thread_threads(self, other):
        # With the default None, a thread that reads while another thread holds
        # set_composite_lp_aggregate(False) reads False, as in 0.18: no
        # warning. A True block is a change of 0.18, which warns.
        before = _composite_lp_aggregate._mode
        _composite_lp_aggregate.set_mode(None)
        try:
            a, release, _ = self._hold_block_in_thread(
                set_composite_lp_aggregate(other), composite_lp_aggregate
            )
            try:
                assert self._read_in_thread(composite_lp_aggregate) == (
                    other,
                    int(other),
                )
            finally:
                release.set()
                a.join(10)
            assert not a.is_alive()
        finally:
            _composite_lp_aggregate.set_mode(before)

    @pytest.mark.usefixtures("_isolated_modes")
    def test_log_prob_false_block_other_thread_module_threads(self):
        # The same through a module that writes its log-probability, while
        # another thread holds set_composite_lp_aggregate(False), as a loss
        # does: the module reads False and warns not.
        policy = ProbabilisticTensorDictModule(
            in_keys=["loc", "scale"],
            out_keys=["action"],
            distribution_class=Normal,
            return_log_prob=True,
        )
        obs = TensorDict(loc=torch.zeros(3), scale=torch.ones(3))
        before = _composite_lp_aggregate._mode
        _composite_lp_aggregate.set_mode(None)
        try:
            a, release, _ = self._hold_block_in_thread(
                set_composite_lp_aggregate(False), composite_lp_aggregate
            )
            try:
                keys, n_warnings = self._read_in_thread(
                    lambda: sorted(policy(obs.copy()).keys())
                )
            finally:
                release.set()
                a.join(10)
            assert not a.is_alive()
        finally:
            _composite_lp_aggregate.set_mode(before)
        assert keys == ["action", "action_log_prob", "loc", "scale"]
        assert n_warnings == 0

    @pytest.mark.usefixtures("_isolated_modes")
    @pytest.mark.parametrize("switch, read, first, second", _SWITCHES)
    def test_default_block_ends_after_thread_local_block_threads(
        self, switch, read, first, second
    ):
        # A default block entered inside a thread_local=True block of its
        # thread, which ends first: its exit writes the mode of all threads, as
        # before, but in 0.18 only its own thread's. Afterwards, the thread
        # holds a default block with the base mode, which another thread reads
        # without a warning, as in 0.18.
        manager = self._MANAGERS[switch]
        base = manager._base_mode

        def run():
            a = switch(first[0], thread_local=True)
            b = switch(second[0])
            a.__enter__()
            b.__enter__()
            a.__exit__(None, None, None)
            b.__exit__(None, None, None)
            leaked = read()
            with switch(base):
                return leaked, self._read_in_thread(read)

        assert self._in_one_thread(switch, run) == (
            (first[1], (read(), 0)),
            0,
        )

    @pytest.mark.usefixtures("_isolated_modes")
    @pytest.mark.parametrize("switch, read, first, second", _SWITCHES)
    def test_extra_exit_other_thread_threads(self, switch, read, first, second):
        # An extra exit of a default block restores, as before, the mode from
        # before its last entry for all threads, and in 0.18 for its own thread
        # only. Another thread then reads the base inside the thread's default
        # block with the base mode, without a warning, as in 0.18.
        manager = self._MANAGERS[switch]
        base = manager._base_mode

        def run():
            block = switch(first[0])
            with switch(second[0], thread_local=False):
                with block:
                    pass
            block.__exit__(None, None, None)
            leaked = read()
            with switch(base):
                return leaked, self._read_in_thread(read)

        assert self._in_one_thread(switch, run) == (
            (second[1], (read(), 0)),
            0,
        )

    @pytest.mark.usefixtures("_isolated_modes")
    @pytest.mark.parametrize("switch, read, first, second", _SWITCHES)
    def test_explicit_block_nested_in_itself_other_thread_threads(
        self, switch, read, first, second
    ):
        # A thread_local=False instance nested in itself leaves, as before and
        # in 0.18, the mode of its last entry for all threads. Another thread
        # reads it inside a default block of the same mode without a warning.
        def run():
            block = switch(second[0], thread_local=False)
            with block:
                with block:
                    pass
            with switch(second[0]):
                return self._read_in_thread(read)

        assert self._in_one_thread(switch, run) == ((second[1], 0), 0)

    def _other_thread_after(self, switch, read, first, trigger):
        # Runs trigger in a thread, then a thread_local=False block, as a
        # module write-back or .set() would write, then a default block with
        # the base mode: another thread reads the base there, now and in 0.18.
        # After the trigger, in 0.18 the thread keeps a mode of its own, which
        # the later writes change, so the record that the warning uses cannot
        # follow: no thread gets a warning for that mode any more.
        manager = self._MANAGERS[switch]
        base, base_read = manager._base_mode, read()

        def run():
            trigger()
            with switch(first[0], thread_local=False):
                with switch(base):
                    return self._read_in_thread(read)

        assert self._in_one_thread(switch, run) == ((base_read, 0), 0)
        assert manager._gave_up

    @pytest.mark.usefixtures("_isolated_modes")
    @pytest.mark.parametrize("switch, read, first, second", _SWITCHES)
    def test_reentry_stops_warnings_threads(self, switch, read, first, second):
        # A default block object entered again while it is open
        def trigger():
            block = switch(second[0])
            with block:
                with block:
                    pass

        self._other_thread_after(switch, read, first, trigger)

    @pytest.mark.usefixtures("_isolated_modes")
    @pytest.mark.parametrize("switch, read, first, second", _SWITCHES)
    def test_default_block_ends_after_thread_local_block_stops_warnings_threads(
        self, switch, read, first, second
    ):
        # A default block entered inside a thread_local=True block, which ends
        # first
        def trigger():
            a = switch(second[0], thread_local=True)
            b = switch(second[0])
            a.__enter__()
            b.__enter__()
            a.__exit__(None, None, None)
            b.__exit__(None, None, None)

        self._other_thread_after(switch, read, first, trigger)

    @pytest.mark.usefixtures("_isolated_modes")
    @pytest.mark.parametrize("switch, read, first, second", _SWITCHES)
    def test_default_block_ends_inside_thread_local_block_stops_warnings_threads(
        self, switch, read, first, second
    ):
        # A default block that ends inside a later thread_local=True block
        def trigger():
            a = switch(second[0])
            a.__enter__()
            with switch(second[0], thread_local=True):
                a.__exit__(None, None, None)

        self._other_thread_after(switch, read, first, trigger)

    @pytest.mark.usefixtures("_isolated_modes")
    @pytest.mark.parametrize("switch, read, first, second", _SWITCHES)
    def test_extra_exit_after_thread_local_block_stops_warnings_threads(
        self, switch, read, first, second
    ):
        # An exit more than the entries of a default block entered inside a
        # thread_local=True block
        def trigger():
            b = switch(second[0])
            with switch(second[0], thread_local=True):
                with b:
                    pass
            b.__exit__(None, None, None)

        self._other_thread_after(switch, read, first, trigger)

    @pytest.mark.usefixtures("_isolated_modes")
    @pytest.mark.parametrize("switch, read, first, second", _SWITCHES)
    def test_first_block_ends_first_stops_warnings_threads(
        self, switch, read, first, second
    ):
        # The first of a thread's open default blocks ends before a block it
        # entered later, as asyncio tasks that finish in the order they
        # started can
        def trigger():
            c, b = switch(second[0]), switch(first[0])
            c.__enter__()
            b.__enter__()
            c.__exit__(None, None, None)
            b.__exit__(None, None, None)

        self._other_thread_after(switch, read, first, trigger)

    @pytest.mark.usefixtures("_isolated_modes")
    def test_skip_existing_none_block_ends_after_thread_local_block_threads(self):
        # A set_skip_existing(None) block, which keeps the mode, entered inside
        # a thread_local=True block, which ends first
        def trigger():
            a = set_skip_existing(True, thread_local=True)
            b = set_skip_existing(None)
            b._called = True
            a.__enter__()
            b.__enter__()
            a.__exit__(None, None, None)
            b.__exit__(None, None, None)

        self._other_thread_after(
            set_skip_existing, skip_existing, (["out"], ["out"]), trigger
        )

    @pytest.mark.usefixtures("_isolated_modes")
    def test_out_of_order_exits_other_thread_block_open_threads(self):
        # T1 enters c and a; T2 enters e; T1 enters b, whose prev is e's mode
        # today and a's in 0.18; a exits, ending b with it; b exits; T2 exits
        # e. T1 then reads a's mode, now and in 0.18: no warning.
        steps = [threading.Event() for _ in range(4)]
        seen = self._Seen()

        def t1():
            with set_interaction_type("mean"):
                a = set_interaction_type("mode")
                b = set_interaction_type("deterministic")
                a.__enter__()
                steps[0].set()
                assert steps[1].wait(10)
                b.__enter__()
                a.__exit__(None, None, None)
                b.__exit__(None, None, None)
                steps[2].set()
                assert steps[3].wait(10)
                seen.append(self._counted_read(interaction_type, seen))

        def t2():
            assert steps[0].wait(10)
            with set_interaction_type("random"):
                steps[1].set()
                assert steps[2].wait(10)
            steps[3].set()

        threads = [threading.Thread(target=t1), threading.Thread(target=t2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        _interaction_type.set_mode(None)
        assert seen == [InteractionType.MODE]
        assert seen.warnings == 0
        assert not _interaction_type._open_default

    @pytest.mark.usefixtures("_isolated_modes")
    def test_default_block_exited_in_other_thread_threads(self):
        # A default block entered in one thread and exited in another returns
        # as on main. tensordict stops warning about the mode, so a third
        # thread gets no false warning, and no block counts as open.
        block = set_interaction_type("random")
        errors = []

        def exit_block():
            try:
                block.__exit__(None, None, None)
            except Exception as error:
                errors.append(error)

        for target in (block.__enter__, exit_block):
            thread = threading.Thread(target=target)
            thread.start()
            thread.join(10)
        assert errors == []
        assert interaction_type() is None
        assert _interaction_type._gave_up
        assert not _interaction_type._open_default
        with set_interaction_type(None):
            assert self._read_in_thread(interaction_type) == (None, 0)

    @staticmethod
    def _in_threads(num_threads, steps):
        # Runs steps, (thread number, function) pairs, one after the other, each
        # in the thread of its number; then returns the depth of each thread's
        # stack in each manager
        todo = [queue.Queue() for _ in range(num_threads)]
        done = queue.Queue()

        def work(tasks):
            while (task := tasks.get(timeout=60)) is not None:
                try:
                    done.put(task())
                except Exception as error:
                    done.put(error)

        def depths():
            managers = (_interaction_type, _skip_existing, _composite_lp_aggregate)
            return max(len(manager._local.stack) for manager in managers)

        threads = [threading.Thread(target=work, args=(tasks,)) for tasks in todo]
        for thread in threads:
            thread.start()
        try:
            for i, function in steps:
                todo[i].put(function)
                result = done.get(timeout=60)
                if isinstance(result, Exception):
                    raise result
            for tasks in todo:
                tasks.put(depths)
            return [done.get(timeout=60) for _ in todo]
        finally:
            for tasks in todo:
                tasks.put(None)
            for thread in threads:
                thread.join(60)

    @pytest.mark.usefixtures("_isolated_modes")
    @pytest.mark.parametrize("thread_local", [None, False])
    @pytest.mark.parametrize("first_out", [0, 1])
    @pytest.mark.parametrize(
        "switch,mode",
        [
            (set_interaction_type, "mean"),
            (set_skip_existing, True),
            (set_composite_lp_aggregate, True),
        ],
    )
    def test_block_shared_by_threads_leaves_nothing_open_threads(
        self, switch, mode, first_out, thread_local
    ):
        # Two threads that hold one block object at a time, over and over: no
        # block stays counted as open, and no cell stays on a thread's stack but
        # the last ones, which its next entry drops
        manager = self._MANAGERS[switch]
        before = manager._mode
        block = switch(mode, thread_local=thread_local)

        def leave():
            block.__exit__(None, None, None)

        round_ = [
            (0, block.__enter__),
            (1, block.__enter__),
            (first_out, leave),
            (1 - first_out, leave),
        ]
        try:
            assert max(self._in_threads(2, round_ * 20)) <= 1
            assert not manager._open_default
        finally:
            manager.set_mode(before)

    @pytest.mark.usefixtures("_isolated_modes")
    def test_blocks_handed_to_another_thread_leave_nothing_open_threads(self):
        # Generators that a thread pool starts in one thread and finishes in
        # another, as a streaming server does
        def stream():
            with set_interaction_type("mean"):
                yield

        steps = []
        for _ in range(20):
            generator = stream()
            steps += [
                (0, functools.partial(next, generator)),
                (1, functools.partial(next, generator, None)),
            ]
        assert max(self._in_threads(2, steps)) <= 1
        assert not _interaction_type._open_default
        assert interaction_type() is None

    @pytest.mark.usefixtures("_isolated_modes")
    def test_blocks_never_left_stay_bounded_threads(self):
        # A block entered and never left on each call sets the mode, as on main,
        # and does not fill the memory with cells
        def enter():
            for _ in range(2 * _MAX_OPEN_BLOCKS + 10):
                set_interaction_type("mean").__enter__()
            assert interaction_type() is InteractionType.MEAN

        before = _interaction_type._mode
        try:
            (depth,) = self._in_threads(1, [(0, enter)])
        finally:
            _interaction_type.set_mode(before)
        assert depth <= _MAX_OPEN_BLOCKS
        assert len(_interaction_type._open_default) <= _MAX_OPEN_BLOCKS

    @pytest.mark.usefixtures("_isolated_modes")
    def test_blocks_left_open_by_ended_threads_stay_bounded(self, monkeypatch):
        # A thread for each task, which enters a block and never leaves it
        monkeypatch.setattr(tensordict.utils, "_MAX_OPEN_BLOCKS", 10)
        before = _interaction_type._mode
        try:
            for _ in range(30):
                thread = threading.Thread(target=set_interaction_type("mean").__enter__)
                thread.start()
                thread.join(10)
            assert _interaction_type._mode is InteractionType.MEAN
        finally:
            _interaction_type.set_mode(before)
        assert len(_interaction_type._open_default) <= 10

    @pytest.mark.usefixtures("_isolated_modes")
    def test_skip_existing_none_block_outlives_default_block_threads(self):
        # A set_skip_existing(None) block, which keeps the mode, entered inside
        # a default block that ends first
        def trigger():
            c = set_skip_existing(True)
            b = set_skip_existing(None)
            b._called = True
            c.__enter__()
            b.__enter__()
            c.__exit__(None, None, None)
            b.__exit__(None, None, None)

        self._other_thread_after(
            set_skip_existing, skip_existing, (["out"], ["out"]), trigger
        )

    @pytest.mark.usefixtures("_isolated_modes")
    def test_skip_existing_none_block_nested_in_itself_in_one_thread_does_not_warn(
        self,
    ):
        # A set_skip_existing(None) block object entered again while open,
        # around an explicit block: both of its exits restore the mode from
        # before its last entry, now and in 0.18
        def run():
            b = set_skip_existing(None)
            b._called = True
            with set_skip_existing(False):
                b.__enter__()
                with set_skip_existing(True, thread_local=False):
                    b.__enter__()
                    b.__exit__(None, None, None)
                    b.__exit__(None, None, None)
                    return skip_existing()

        assert self._in_one_thread(set_skip_existing, run) == (True, 0)

    @pytest.mark.usefixtures("_isolated_modes")
    def test_failed_skip_existing_none_entry_leaves_no_trace_threads(self):
        # set_skip_existing(None) entered as a context manager raises, as on
        # main, and leaves no block open: the warnings keep firing
        block = set_skip_existing(None)
        with pytest.raises(RuntimeError, match="It seems"):
            with block:
                pass
        assert block._block is None
        assert not _skip_existing._gave_up
        a, release, _ = self._hold_block_in_thread(
            set_skip_existing(True), skip_existing
        )
        try:
            assert self._read_in_thread(skip_existing) == (True, 1)
        finally:
            release.set()
            a.join(10)
        assert not a.is_alive()

    @pytest.mark.usefixtures("_isolated_modes")
    @pytest.mark.parametrize("switch, read, first, second", _SWITCHES)
    def test_extra_thread_local_exit_in_default_block_threads(
        self, switch, read, first, second
    ):
        # An extra exit of a thread_local=True block object, while a default
        # block is open: in 0.18 it ends that block, so the thread's next
        # thread_local=False block writes the mode of all threads, as today.
        # Another thread reads it without a warning.
        def run():
            tl = switch(second[0], thread_local=True)
            tl.__enter__()
            tl.__exit__(None, None, None)
            with switch(second[0]):
                tl.__exit__(None, None, None)
                with switch(first[0], thread_local=False):
                    return self._read_in_thread(read)

        assert self._in_one_thread(switch, run) == ((first[1], 0), 0)
        assert self._MANAGERS[switch]._gave_up

    @pytest.mark.usefixtures("_isolated_modes")
    @pytest.mark.parametrize("switch, read, first, second", _SWITCHES)
    def test_thread_local_block_in_generator_resumed_in_other_thread_threads(
        self, switch, read, first, second
    ):
        # A generator that holds a thread_local=True block, started in thread A
        # and finished in thread B, which holds a default block: in 0.18 the
        # block's exit ends B's default block, so B's thread_local=False block
        # then writes the mode of all threads, as today. Thread C reads it
        # without a warning.
        def gen():
            with switch(second[0], thread_local=True):
                yield

        g = gen()
        out = {}

        def thread_a():
            next(g)

        def thread_b():
            with switch(second[0]):
                next(g, None)
                with switch(first[0], thread_local=False):
                    out["read"] = self._read_in_thread(read)

        manager = self._MANAGERS[switch]
        before = manager._mode
        for target in (thread_a, thread_b):
            thread = threading.Thread(target=target)
            thread.start()
            thread.join(10)
        manager.set_mode(before)
        assert out["read"] == (first[1], 0)

    @pytest.mark.usefixtures("_isolated_modes")
    @pytest.mark.parametrize("switch, read, first, second", _SWITCHES)
    def test_thread_local_block_inside_default_block_keeps_warnings_threads(
        self, switch, read, first, second
    ):
        # A thread_local=True block inside a default block, in order, does not
        # stop the warnings: another thread's default block still warns a
        # reader whose value 0.18 changes.
        def run():
            with switch(second[0]):
                with switch(first[0], thread_local=True):
                    pass

        self._in_one_thread(switch, run)
        assert not self._MANAGERS[switch]._gave_up
        a, release, _ = self._hold_block_in_thread(switch(first[0]), read)
        try:
            assert self._read_in_thread(read) == (first[1], 1)
        finally:
            release.set()
            a.join(10)
        assert not a.is_alive()

    class _Keys:
        in_keys = ["in"]
        out_keys = ["zz"]

    @pytest.mark.usefixtures("_isolated_modes")
    def test_skip_existing_none_function_leaves_blocks_open_in_one_thread_does_not_warn(
        self,
    ):
        # Two calls of a set_skip_existing(None) function, each leaving a
        # thread_local=False block open, then a default block and an exit of the
        # second block: the thread reads main's value, without a warning
        td = TensorDict({"in": torch.zeros(())}, [])
        f0 = set_skip_existing(True, thread_local=False)
        f1 = set_skip_existing(["out"], thread_local=False)

        def call(block):
            @set_skip_existing(None)
            def forward(self, tensordict):
                block.__enter__()

            forward(self._Keys(), td)

        def run():
            call(f0)
            call(f1)
            with set_skip_existing(False):
                f1.__exit__(None, None, None)
                inside = skip_existing()
            f0.__exit__(None, None, None)
            return inside

        assert self._in_one_thread(set_skip_existing, run) == (False, 0)

    @pytest.mark.usefixtures("_isolated_modes")
    @pytest.mark.parametrize("thread_local", [None, True])
    def test_skip_existing_none_function_keeps_warnings_threads(self, thread_local):
        # A set_skip_existing(None) function that changes no mode, called
        # outside any default block, does not stop the warnings
        td = TensorDict({"in": torch.zeros(())}, [])

        @set_skip_existing(None, thread_local=thread_local)
        def forward(self, tensordict):
            return tensordict

        def run():
            forward(self._Keys(), td)
            with set_skip_existing(True):
                forward(self._Keys(), td)

        self._in_one_thread(set_skip_existing, run)
        assert _skip_existing._gave_up is (thread_local is True)
        if thread_local:
            return
        a, release, _ = self._hold_block_in_thread(
            set_skip_existing(True), skip_existing
        )
        try:
            assert self._read_in_thread(skip_existing) == (True, 1)
        finally:
            release.set()
            a.join(10)
        assert not a.is_alive()

    @pytest.mark.usefixtures("_isolated_modes")
    def test_skip_existing_none_function_while_other_thread_holds_block_threads(
        self,
    ):
        # A set_skip_existing(None) function that changes no mode, called while
        # another thread holds a default block, does not stop the warnings: a
        # thread that reads the other thread's mode still gets its warning
        td = TensorDict({"in": torch.zeros(())}, [])

        @set_skip_existing(None)
        def forward(self, tensordict):
            return tensordict

        owner, release, _ = self._hold_block_in_thread(
            set_skip_existing(True), skip_existing
        )
        try:
            self._read_in_thread(lambda: forward(self._Keys(), td))
            assert not _skip_existing._gave_up
            assert self._read_in_thread(skip_existing) == (True, 1)
        finally:
            release.set()
            owner.join(10)
        assert not owner.is_alive()

    def test_one_thread_program_never_warns(self):
        # The warning blames another thread, so a program that runs none gets
        # no warning: not even when compiled code, whose writes the record of
        # 0.18 leaves out, leaves a mode set inside an eager block of that mode.
        # In a new process, as pytest can run other threads.
        script = """
import threading
import warnings

import torch
from tensordict.nn import (
    composite_lp_aggregate,
    interaction_type,
    InteractionType,
    set_composite_lp_aggregate,
    set_interaction_type,
    set_skip_existing,
    skip_existing,
)

warnings.filterwarnings("error", message="This thread read")


def run_compiled(enter):
    def fn(x):
        enter()
        return x + 1

    torch.compile(fn, backend="eager", fullgraph=True)(torch.zeros(3))


with set_interaction_type("random"):
    run_compiled(lambda: set_interaction_type("mean").__enter__())
    assert interaction_type() is InteractionType.MEAN
with set_skip_existing(True):
    run_compiled(lambda: set_skip_existing(False).__enter__())
    assert skip_existing() is False
with set_composite_lp_aggregate(True):
    run_compiled(lambda: set_composite_lp_aggregate(False).__enter__())
    assert composite_lp_aggregate() is False
assert threading.active_count() == 1
print("done")
"""
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, timeout=120
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "done"

    @pytest.mark.usefixtures("_isolated_modes")
    def test_compiled_set_then_block_of_same_mode_threads(self):
        # .set() makes True the process-wide mode, now and in 0.18, in compiled
        # code too: a thread that reads True while another thread holds a True
        # block gets no warning
        default = set_composite_lp_aggregate(True)

        def fn(x):
            default.set()
            return x + 1

        torch.compile(fn, backend="eager", fullgraph=True)(torch.zeros(3))
        try:
            owner, release, _ = self._hold_block_in_thread(
                set_composite_lp_aggregate(True), composite_lp_aggregate
            )
            try:
                assert self._read_in_thread(composite_lp_aggregate) == (True, 0)
            finally:
                release.set()
                owner.join(10)
            assert not owner.is_alive()
        finally:
            default.unset()

    # switch, reader, the mode of a program without blocks, a block's mode, the
    # value it reads, and a mode for a block that compiled code can enter
    _COMPILED = [
        (
            set_interaction_type,
            interaction_type,
            None,
            "random",
            InteractionType.RANDOM,
            "mean",
        ),
        (set_skip_existing, skip_existing, False, True, True, False),
        (set_composite_lp_aggregate, composite_lp_aggregate, False, True, True, False),
    ]

    @pytest.mark.usefixtures("_isolated_modes")
    @pytest.mark.parametrize("switch, read, base, mode, value, inner", _COMPILED)
    def test_eager_exit_of_block_that_compiled_code_entered_threads(
        self, switch, read, base, mode, value, inner
    ):
        # Compiled code enters a block while another thread holds one, and eager
        # code ends it: the other thread's mode is back, and a new thread, which
        # reads its own mode in 0.18, gets the warning. When that block has ended
        # too, a block with the first mode gives no warning.
        block = switch(inner)

        def fn(x):
            block.__enter__()
            return x + 1

        for held, expected in ((mode, (value, 1)), (base, (base, 0))):
            owner, release, _ = self._hold_block_in_thread(switch(held), read)
            try:
                if held is mode:
                    torch.compile(fn, backend="eager", fullgraph=True)(torch.zeros(3))
                    block.__exit__(None, None, None)
                assert self._read_in_thread(read) == expected
            finally:
                release.set()
                owner.join(10)
            assert not owner.is_alive()

    @pytest.mark.usefixtures("_isolated_modes")
    @pytest.mark.parametrize("state", ["newest", "not_newest", "gave_up"])
    @pytest.mark.parametrize("thread_local", [None, False])
    @pytest.mark.parametrize("switch, read, base, mode, value, inner", _COMPILED)
    def test_compiled_exit_of_block_that_eager_code_entered_threads(
        self, monkeypatch, switch, read, base, mode, value, inner, thread_local, state
    ):
        # Compiled code that ends a block which eager code entered: the block is
        # the thread's newest or not, or this mode's warnings stopped before. The
        # record of 0.18 stays as the entry made it, so no thread gets a warning
        # for this mode any more, and later blocks are not counted. In the test's
        # own thread: Python without the GIL can crash where compiled code runs in
        # another one.
        manager = self._MANAGERS[switch]
        monkeypatch.setattr(manager._local, "warned", False)
        before = manager._mode
        block = switch(mode, thread_local=thread_local)
        other = switch(mode)

        def fn(x):
            block.__exit__(None, None, None)
            return x + 1

        if state == "gave_up":
            with other:
                pass
            other.__exit__(None, None, None)
        block.__enter__()
        if state == "not_newest":
            other.__enter__()
        torch.compile(fn, backend="eager", fullgraph=True)(torch.zeros(3))
        owner, release, _ = self._hold_block_in_thread(switch(base), read)
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                assert read() == base
            assert not caught
            assert self._read_in_thread(read) == (base, 0)
        finally:
            release.set()
            owner.join(10)
            manager.set_mode(before)
        assert not owner.is_alive()
        assert not manager._open_default

    @pytest.mark.usefixtures("_isolated_modes")
    @pytest.mark.parametrize("leave", ["open", "close"])
    def test_thread_local_skip_existing_none_function_in_default_block_threads(
        self, leave
    ):
        # A set_skip_existing(None, thread_local=True) function whose body
        # leaves a default block open, or ends the one open at its call, then
        # a thread_local=False block: another thread reads main's value,
        # without a warning
        td = TensorDict({"in": torch.zeros(())}, [])
        b = set_skip_existing(True)

        @set_skip_existing(None, thread_local=True)
        def forward(self, tensordict):
            if leave == "open":
                b.__enter__()
            else:
                b.__exit__(None, None, None)

        def run():
            if leave == "close":
                b.__enter__()
            forward(self._Keys(), td)
            with set_skip_existing(["out"], thread_local=False):
                read = self._read_in_thread(skip_existing)
            if leave == "open":
                b.__exit__(None, None, None)
            return read

        assert self._in_one_thread(set_skip_existing, run) == ((["out"], 0), 0)

    def test_thread_local_module(self):
        # The policy of a thread outside the block returns the mean while
        # another thread samples.
        policy = ProbabilisticTensorDictModule(
            in_keys=["loc", "scale"],
            out_keys=["action"],
            distribution_class=Normal,
            default_interaction_type="deterministic",
        )
        obs = TensorDict(loc=torch.zeros(3), scale=torch.ones(3))
        in_block, release = threading.Event(), threading.Event()

        def learner():
            with set_interaction_type("random", thread_local=True):
                in_block.set()
                release.wait(10)

        thread = threading.Thread(target=learner)
        thread.start()
        try:
            assert in_block.wait(10)
            assert (policy(obs.clone())["action"] == 0).all()
        finally:
            release.set()
            thread.join(10)

    def test_modules_shared_by_threads(self):
        # Several threads call the same two policies, each with its own
        # tensordict, as docs/source/thread_safety.rst allows without a lock: the
        # deterministic one always returns what one thread gets, the other one
        # samples, and the interaction type is unset at the end (#3622)
        def policy(default):
            return ProbabilisticTensorDictSequential(
                TensorDictModule(nn.Linear(4, 3), in_keys=["obs"], out_keys=["loc"]),
                ProbabilisticTensorDictModule(
                    ["loc", "scale"],
                    ["action"],
                    distribution_class=Normal,
                    default_interaction_type=default,
                    return_log_prob=True,
                ),
            )

        greedy, sampling = policy("deterministic"), policy("random")
        inputs = [
            TensorDict(obs=torch.randn(5, 4), scale=torch.ones(5, 3)) for _ in range(4)
        ]
        expected = [greedy(td.copy()) for td in inputs]
        start = threading.Barrier(4)

        def call(thread):
            start.wait(60)
            for i in range(thread, thread + 40):
                td = inputs[i % 4]
                assert (greedy(td.copy()) == expected[i % 4]).all()
                sample = sampling(td.copy())
                assert (sample["action"] != sample["loc"]).any()

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(call, range(4)))
        assert interaction_type() is None

    def test_sequence_default_type_threads(self):
        # #3622: two sequences that run at the same time in two threads, with
        # different default interaction types, each see their own, and leave
        # the interaction type as it was.
        def policy(default, net):
            return ProbabilisticTensorDictSequential(
                TensorDictModule(net, in_keys=["obs"], out_keys=["loc"]),
                ProbabilisticTensorDictModule(
                    ["loc", "scale"],
                    ["action"],
                    distribution_class=Normal,
                    default_interaction_type=default,
                ),
            )

        def slow_net(inside, release, seen):
            def net(obs):
                inside.set()
                release.wait(10)
                seen.append(interaction_type())
                return obs

            return net

        in_a, out_a, in_b, out_b = (threading.Event() for _ in range(4))
        seen_a, seen_b = [], []
        td = TensorDict(obs=torch.zeros(3), scale=torch.ones(3))
        a = threading.Thread(
            target=policy("random", slow_net(in_a, out_a, seen_a)), args=(td.copy(),)
        )
        b = threading.Thread(
            target=policy("deterministic", slow_net(in_b, out_b, seen_b)),
            args=(td.copy(),),
        )
        try:
            a.start()
            assert in_a.wait(10)
            b.start()
            assert in_b.wait(10)
            out_a.set()
            a.join(10)
            assert not a.is_alive()
            out_b.set()
            b.join(10)
            assert not b.is_alive()
        finally:
            out_a.set()
            out_b.set()
            a.join(10)
            b.join(10)
        assert seen_a == [InteractionType.RANDOM]
        assert seen_b == [InteractionType.DETERMINISTIC]
        assert interaction_type() is None
        greedy = policy("deterministic", lambda obs: obs)
        assert (greedy(td.copy())["action"] == 0).all()

    @pytest.mark.parametrize(
        "default, expected",
        [
            ("random", InteractionType.RANDOM),
            ("deterministic", InteractionType.DETERMINISTIC),
            ("MODE", InteractionType.MODE),
            (5, None),
        ],
    )
    def test_sequence_default_type_str(self, default, expected):
        # #3622: get_dist_params converts a default that is a string into an
        # InteractionType for the modules it runs, and rejects other values.
        seen = []

        def net(obs):
            seen.append(interaction_type())
            return obs

        prob = ProbabilisticTensorDictModule(
            ["loc", "scale"], ["action"], distribution_class=Normal
        )
        prob.default_interaction_type = default
        seq = ProbabilisticTensorDictSequential(
            TensorDictModule(net, in_keys=["obs"], out_keys=["loc"]), prob
        )
        td = TensorDict(obs=torch.zeros(3), scale=torch.ones(3))
        if expected is None:
            with pytest.raises(ValueError, match="5 is not a valid InteractionType"):
                seq.get_dist_params(td)
            assert seen == []
        else:
            seq.get_dist_params(td)
            assert len(seen) == 1 and seen[0] is expected
        assert interaction_type() is None

    @pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork()")
    def test_own_block_after_fork_threads(self):
        # #3622: a child forked while another thread holds the lock of a mode
        # enters an internal block of that mode without waiting.
        cm = _ContextManager()
        assert cm in _CONTEXT_MANAGERS

        def enter():
            with _OwnModeBlock(cm, "own"):
                assert cm.get_mode() == "own"

        status = _run_in_fork_while_held(cm._lock, enter)
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, status

    def test_own_block_exit_first_thread_mode_threads(self):
        # #3622: a thread that sets its own mode for the first time while an
        # internal block of another thread exits reads its own mode.
        a_checked, a_after, d_progress = (threading.Event() for _ in range(3))
        go_a, go_a2, go_d = (threading.Event() for _ in range(3))
        events = (a_checked, a_after, d_progress, go_a, go_a2, go_d)
        reads = []

        class Lock:
            def __init__(self):
                self.lock = threading.Lock()

            def __enter__(self):
                if threading.current_thread().name == "d":
                    d_progress.set()
                self.lock.acquire()

            def __exit__(self, *exc):
                self.lock.release()

        class Manager(_ContextManager):
            @property
            def _thread_modes_set(self):
                value = self.__dict__["thread_modes_set"]
                if threading.current_thread().name == "a":
                    # Pause on the first and second reads of the exit
                    reads.append(value)
                    done, go = (
                        (a_checked, go_a) if len(reads) == 1 else (a_after, go_a2)
                    )
                    done.set()
                    go.wait(10)
                return value

            @_thread_modes_set.setter
            def _thread_modes_set(self, value):
                self.__dict__["thread_modes_set"] = value

        cm = Manager()
        cm._lock = Lock()
        seen = []

        def block():
            with _OwnModeBlock(cm, "own"):
                pass
            a_after.set()

        def first_thread_mode():
            cm.set_thread_mode("mine")
            d_progress.set()
            go_d.wait(10)
            seen.append(cm.get_mode())

        a = threading.Thread(target=block, name="a")
        d = threading.Thread(target=first_thread_mode, name="d")
        try:
            a.start()
            assert a_checked.wait(10)
            d.start()
            # d set its mode, or waits for the lock that a holds
            assert d_progress.wait(10)
            go_a.set()
            assert a_after.wait(10)
            go_d.set()
            d.join(10)
            assert not d.is_alive()
            go_a2.set()
            a.join(10)
            assert not a.is_alive()
        finally:
            for event in events:
                event.set()
            a.join(10)
            d.join(10)
        assert seen == ["mine"]
        assert cm.get_mode() is None

    def test_str_enum(self):
        # InteractionType derives from enum.StrEnum, or from the backport
        # tensordict.nn.utils._StrEnum before Python 3.11.
        assert InteractionType.MODE == "mode"
        assert InteractionType("MODE") is InteractionType.MODE
        assert pickle.loads(pickle.dumps(InteractionType.MODE)) is InteractionType.MODE

        class Backported(tensordict.nn.utils._StrEnum):
            MODE = "mode"

        assert Backported.MODE == "mode"
        assert isinstance(Backported.MODE, str)

    def test_str_enum_str(self):
        # str() and format() give the value, as with enum.StrEnum, on every
        # Python version.
        class Backported(tensordict.nn.utils._StrEnum):
            MODE = "mode"

        for member in (InteractionType.MODE, Backported.MODE):
            assert str(member) == "mode"
            assert "%s" % member == "mode"
            assert f"{member}" == "mode"
            assert format(member, ">5") == " mode"

    dist_partials = {
        "Bernoulli": functools.partial(
            distributions.Bernoulli, probs=torch.tensor([0.5, 0.5])
        ),
        "Beta": functools.partial(
            distributions.Beta, concentration1=1.0, concentration0=1.0
        ),
        "Binomial": functools.partial(
            distributions.Binomial, total_count=1, probs=torch.tensor([0.5, 0.5])
        ),
        "Categorical": functools.partial(
            distributions.Categorical, probs=torch.tensor([0.5, 0.5])
        ),
        "Cauchy": functools.partial(distributions.Cauchy, loc=0.0, scale=1.0),
        "Chi2": functools.partial(distributions.Chi2, df=1),
        "ContinuousBernoulli": functools.partial(
            distributions.ContinuousBernoulli, probs=torch.tensor([0.5, 0.5])
        ),
        "Dirichlet": functools.partial(
            distributions.Dirichlet, concentration=torch.tensor([0.5, 0.5])
        ),
        "Exponential": functools.partial(distributions.Exponential, rate=1.0),
        "FisherSnedecor": functools.partial(distributions.FisherSnedecor, df1=1, df2=1),
        "Gamma": functools.partial(distributions.Gamma, concentration=1.0, rate=1.0),
        "Geometric": functools.partial(
            distributions.Geometric, probs=torch.tensor([0.5, 0.5])
        ),
        "Gumbel": functools.partial(distributions.Gumbel, loc=0.0, scale=1.0),
        "HalfCauchy": functools.partial(distributions.HalfCauchy, scale=1.0),
        "HalfNormal": functools.partial(distributions.HalfNormal, scale=1.0),
        "InverseGamma": functools.partial(
            distributions.InverseGamma, concentration=1.0, rate=1.0
        ),
        "Kumaraswamy": functools.partial(
            distributions.Kumaraswamy, concentration1=1.0, concentration0=1.0
        ),
        "LKJCholesky": functools.partial(distributions.LKJCholesky, 3, 5),
        "Laplace": functools.partial(distributions.Laplace, loc=0.0, scale=1.0),
        "LogNormal": functools.partial(distributions.LogNormal, loc=0.0, scale=1.0),
        "LogisticNormal": functools.partial(
            distributions.LogisticNormal, loc=0.0, scale=1.0
        ),
        "LowRankMultivariateNormal": functools.partial(
            distributions.LowRankMultivariateNormal,
            loc=torch.zeros(2),
            cov_factor=torch.tensor([[1.0], [0.0]]),
            cov_diag=torch.ones(2),
        ),
        "MixtureSameFamily": functools.partial(
            distributions.MixtureSameFamily,
            mixture_distribution=distributions.Categorical(
                torch.ones(
                    5,
                )
            ),
            component_distribution=distributions.Normal(
                torch.randn(
                    5,
                ),
                torch.rand(
                    5,
                ),
            ),
        ),
        "Multinomial": functools.partial(
            distributions.Multinomial, total_count=1, probs=torch.tensor([0.5, 0.5])
        ),
        "MultivariateNormal": functools.partial(
            distributions.MultivariateNormal,
            loc=torch.ones(3),
            covariance_matrix=torch.eye(3),
        ),
        "NegativeBinomial": functools.partial(
            distributions.NegativeBinomial,
            total_count=1,
            probs=torch.tensor([0.5, 0.5]),
        ),
        "Normal": functools.partial(distributions.Normal, loc=0.0, scale=1.0),
        "OneHotCategorical": functools.partial(
            distributions.OneHotCategorical, probs=torch.tensor([0.5, 0.5])
        ),
        "OneHotCategoricalStraightThrough": functools.partial(
            distributions.OneHotCategoricalStraightThrough,
            probs=torch.tensor([0.5, 0.5]),
        ),
        "Pareto": functools.partial(distributions.Pareto, scale=1.0, alpha=1.0),
        "Poisson": functools.partial(distributions.Poisson, rate=1.0),
        "RelaxedBernoulli": functools.partial(
            distributions.RelaxedBernoulli,
            temperature=1,
            probs=torch.tensor([0.5, 0.5]),
        ),
        "RelaxedOneHotCategorical": functools.partial(
            distributions.RelaxedOneHotCategorical,
            temperature=1,
            probs=torch.tensor([0.5, 0.5]),
        ),
        "StudentT": functools.partial(distributions.StudentT, df=1, loc=0.0, scale=1.0),
        "Uniform": functools.partial(distributions.Uniform, low=0.0, high=1.0),
        "VonMises": functools.partial(
            distributions.VonMises, loc=0.0, concentration=1.0
        ),
        "Weibull": functools.partial(
            distributions.Weibull, scale=1.0, concentration=1.0
        ),
        "Wishart": functools.partial(
            distributions.Wishart, df=torch.tensor([2]), covariance_matrix=torch.eye(2)
        ),
    }

    @pytest.mark.parametrize("partial", dist_partials)
    def test_deterministic_sample(self, partial):
        with (
            pytest.raises(RuntimeError, match="DETERMINISTIC, MEAN and MODE")
            if partial in ("LKJCholesky",)
            else contextlib.nullcontext()
        ):
            partial = self.dist_partials[partial]
            dist_mod = ProbabilisticTensorDictModule(
                in_keys=[], out_keys=["out"], distribution_class=partial
            )
            with set_interaction_type("DETERMINISTIC"):
                td = dist_mod(TensorDict())
                assert td["out"] is not None


class TestTDModule:
    @pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork()")
    def test_class_keys_after_fork_threads(self):
        # #3622: a child forked while another thread holds the lock of the
        # class-level keys makes the first instance of such a class without
        # waiting.
        from tensordict.nn import common

        def first_instance():
            class Mod(TensorDictModuleBase):
                in_keys = ["a"]
                out_keys = ["b"]

                def forward(self, td):
                    return td

            assert Mod().in_keys == ["a"]

        status = _run_in_fork_while_held(common._CLASS_KEYS_LOCK, first_instance)
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, status

    def test_class_keys_first_instances_threads(self, monkeypatch):
        # #3622: two threads that build the first instances of a class with
        # class-level keys both get modules with these keys.
        paused, release, second = (threading.Event() for _ in range(3))
        unravel = tensordict.nn.common.unravel_key_list
        calls = []

        def slow_unravel(keys):
            calls.append(keys)
            if len(calls) == 1:
                paused.set()
                release.wait(10)
            return unravel(keys)

        class CountingLock:
            # Tells the test when a second thread waits for the lock
            def __init__(self):
                self.lock, self.entries = threading.Lock(), 0

            def __enter__(self):
                self.entries += 1
                if self.entries > 1:
                    second.set()
                self.lock.acquire()

            def __exit__(self, *exc):
                self.lock.release()

        monkeypatch.setattr(tensordict.nn.common, "unravel_key_list", slow_unravel)
        monkeypatch.setattr(
            tensordict.nn.common, "_CLASS_KEYS_LOCK", CountingLock(), raising=False
        )

        class Mod(TensorDictModuleBase):
            in_keys = ["a"]

            def __init__(self):
                super().__init__()
                self.out_keys = ["b"]
                try:
                    self.seen = list(self.in_keys)
                finally:
                    second.set()

            def forward(self, tensordict):
                return tensordict

        results = [None, None]

        def build(i):
            try:
                results[i] = Mod().seen
            except Exception as err:
                results[i] = err

        first = threading.Thread(target=build, args=(0,))
        other = threading.Thread(target=build, args=(1,))
        try:
            first.start()
            assert paused.wait(10)
            other.start()
            assert second.wait(10)
            release.set()
            first.join(10)
            other.join(10)
        finally:
            release.set()
            first.join(10)
            other.join(10)
        assert not first.is_alive() and not other.is_alive()
        assert results == [["a"], ["a"]]
        assert Mod().in_keys == ["a"]

    class MyMutableSequence(MutableSequence):
        def __init__(self, initial_data=None):
            self._data = [] if initial_data is None else list(initial_data)

        def __getitem__(self, index):
            return self._data[index]

        def __setitem__(self, index, value):
            self._data[index] = value

        def __delitem__(self, index):
            del self._data[index]

        def __len__(self):
            return len(self._data)

        def insert(self, index, value):
            self._data.insert(index, value)

    def test_module_method_and_kwargs(self):
        class MyNet(nn.Module):
            def my_func(self, tensor: torch.Tensor, *, an_integer: int):
                return tensor + an_integer

        s = TensorDictSequential(
            {
                "a": lambda td: td + 1,
                "b": lambda td: td * 2,
                "c": TensorDictModule(
                    MyNet(),
                    in_keys=["a"],
                    out_keys=["b"],
                    method="my_func",
                    method_kwargs={"an_integer": 2},
                ),
            }
        )
        td = s(TensorDict(a=0))

        assert td["b"] == 4

    @pytest.mark.parametrize("in_keys", [["obs"], {"x": "obs"}])
    def test_get_kwargs(self, in_keys):
        # get_kwargs reach get() whether in_keys is a list or a dict
        td = TensorDict.lazy_stack(
            [TensorDict(obs=torch.ones(2)), TensorDict(obs=torch.ones(3))]
        )
        module = TensorDictModule(
            lambda x: x,
            in_keys=in_keys,
            out_keys=["y"],
            get_kwargs={"as_padded_tensor": True, "padding_value": -1.0},
        )
        torch.testing.assert_close(
            module(td)["y"], torch.tensor([[1.0, 1.0, -1.0], [1.0, 1.0, 1.0]])
        )

    def test_repr(self):
        class MyModule(TensorDictModuleBase):
            in_keys = ["a"]
            out_keys = ["b"]

            def __init__(self):
                super().__init__()
                self.net = nn.Linear(3, 4)

            def forward(self, tensordict):
                tensordict.set("b", self.net(tensordict.get("a")))
                return tensordict

        string = repr(MyModule())
        assert "MyModule(" in string
        assert "net=Linear(in_features=3, out_features=4" in string
        assert "device=" not in string
        assert "in_keys=['a']" in string
        assert "out_keys=['b']" in string

        # an nn.Module payload is a child: listed once, and not through __dict__
        mod = TensorDictModule(nn.Linear(3, 4), in_keys=["a"], out_keys=["b"])
        assert "module" not in mod.__dict__
        string = repr(mod)
        assert string.count("module=") == 1
        assert "module=Linear(in_features=3, out_features=4" in string

        # a callable that is not an nn.Module is not a child: it comes from __dict__
        mod = TensorDictModule(lambda x: x + 1, in_keys=["a"], out_keys=["b"])
        assert dict(mod.named_children()) == {}
        string = repr(mod)
        assert string.count("module=") == 1
        assert "module=<function" in string

    def test_device_is_that_of_the_wrapped_module(self):
        # device is read from the wrapped module, as any missing attribute is
        linear = nn.Linear(3, 4)
        mod = TensorDictModule(linear, in_keys=["a"], out_keys=["b"])
        with pytest.raises(AttributeError, match="'Linear' object has no attribute"):
            mod.device
        linear.device = "of the wrapped module"
        assert mod.device == "of the wrapped module"

    def test_mutable_sequence(self):
        in_keys = self.MyMutableSequence(["a", "b", "c"])
        out_keys = self.MyMutableSequence(["d", "e", "f"])
        mod = TensorDictModule(lambda *x: x, in_keys=in_keys, out_keys=out_keys)
        td = mod(TensorDict(a=0, b=0, c=0))
        assert "d" in td
        assert "e" in td
        assert "f" in td

    @pytest.mark.parametrize("subclass", [False, True])
    def test_wrapper_runs_hooks_once(self, subclass):
        # gh-2942: the wrapper ran the wrapped module's forward hooks a second
        # time, and the copied selection hook raised a TypeError
        class PlusOne(TensorDictModuleWrapper):
            def forward(self, tensordict):
                tensordict = self.td_module(tensordict)
                tensordict["y"] = tensordict["y"] + 1
                return tensordict

        inner = TensorDictModule(lambda x: (x + 1, x * 2), ["x"], ["y", "z"])
        inner.register_forward_hook(
            lambda module, args, out: out.set("y", out["y"] * 10)
        )
        wrapper_cls = PlusOne if subclass else TensorDictModuleWrapper
        offset = 1 if subclass else 0
        td = wrapper_cls(inner)(TensorDict(x=torch.tensor(1.0)))
        assert td["y"] == 20 + offset
        inner.select_out_keys("y")
        td = wrapper_cls(inner)(TensorDict(x=torch.tensor(1.0)))
        assert td["y"] == 20 + offset
        assert "z" not in td

    @pytest.mark.parametrize("wrap", [False, True])
    def test_out_keys_setter(self, wrap):
        net = nn.Linear(3, 4)
        td_module = TensorDictModule(net, in_keys=["in"], out_keys=["out"])
        if wrap:
            td_module = TensorDictModuleWrapper(td_module)

        def split_output(module, args, output):
            return output, output.mean(dim=1)

        net.register_forward_hook(split_output)
        td_module.out_keys = ["out1", "out2"]

        x = torch.randn(3, 3)
        td_out = td_module(TensorDict({"in": x}, [3]))
        assert td_module.out_keys == td_module.out_keys_source == ["out1", "out2"]
        assert "out" not in td_out
        torch.testing.assert_close(td_out["out2"], td_out["out1"].mean(dim=1))

        out1, out2 = td_module(x)
        torch.testing.assert_close(out2, out1.mean(dim=1))

        td_module.select_out_keys("out1")
        td_module.out_keys = ["out1", "out2"]
        assert "out2" in td_module(TensorDict({"in": x}, [3]))

    def test_select_out_keys_property(self):
        class PropertyModule(TensorDictModuleBase):
            @property
            def out_keys(self):
                return self.keys

            @out_keys.setter
            def out_keys(self, value):
                self.keys = value

        module = PropertyModule()
        module.out_keys = ["a", "b"]
        module.select_out_keys("a").select_out_keys("a").reset_out_keys()
        assert module.out_keys == ["a", "b"]
        module.select_out_keys("a")
        module.out_keys = ["a", "c"]
        module.reset_out_keys()
        assert module.out_keys == ["a", "c"]

        module = ProbabilisticTensorDictModule(
            in_keys=["loc", "scale"],
            out_keys=["sample"],
            distribution_class=Normal,
            return_log_prob=True,
        )

        with pytest.raises(RuntimeError, match="does not support select_out_keys"):
            module.select_out_keys("sample")
        td = module(TensorDict({"loc": torch.zeros(()), "scale": torch.ones(())}, []))
        assert set(module.out_keys).issubset(td.keys())

    def test_auto_unravel(self):
        tdm = TensorDictModule(
            lambda x: x,
            in_keys=["a", ("b",), ("c", ("d",))],
            out_keys=["e", ("f",), ("g", ("h",))],
        )

        assert tdm.in_keys == ["a", "b", ("c", "d")]
        assert tdm.out_keys == ["e", "f", ("g", "h")]

        class MyClass(TensorDictModuleBase):
            def __init__(self):
                self.in_keys = ["a", ("b",), ("c", ("d",))]
                self.out_keys = ["e", ("f",), ("g", ("h",))]
                super().__init__()

        c = MyClass()
        assert c.in_keys == ["a", "b", ("c", "d")]
        c.in_keys = ["a1", ("b1",), ("c1", ("d1",))]
        assert c.in_keys == ["a1", "b1", ("c1", "d1")]
        assert c.out_keys == ["e", "f", ("g", "h")]
        c.out_keys = [("e1",), ("f1",), ("g1", "h1")]
        assert c.out_keys == ["e1", "f1", ("g1", "h1")]

        class MyClass2(TensorDictModuleBase):
            in_keys = ["a", ("b",), ("c", ("d",))]
            out_keys = ["e", ("f",), ("g", ("h",))]

        c = MyClass2()
        assert c.in_keys == ["a", "b", ("c", "d")]
        c.in_keys = ["a1", ("b1",), ("c1", ("d1",))]
        assert c.in_keys == ["a1", "b1", ("c1", "d1")]

        assert c.out_keys == ["e", "f", ("g", "h")]
        c.out_keys = [("e1",), ("f1",), ("g1", "h1")]
        assert c.out_keys == ["e1", "f1", ("g1", "h1")]

    def test_class_level_keys_not_shared(self):
        # #3804: the instances of a class with class-level in_keys and
        # out_keys each get their own lists.
        class MyModule(TensorDictModuleBase):
            in_keys = ["a", ("b", ("c",))]
            out_keys = ["d"]

            def forward(self, tensordict):
                return tensordict

        a, b = MyModule(), MyModule()
        a.in_keys.append("x")
        a.out_keys += ["y"]
        assert a.in_keys == ["a", ("b", "c"), "x"]
        assert a.out_keys == a.out_keys_source == ["d", "y"]
        for module in (b, MyModule()):
            assert module.in_keys == ["a", ("b", "c")]
            assert module.out_keys == module.out_keys_source == ["d"]
            assert module.out_keys is module.out_keys_source

    @pytest.mark.parametrize("args", [True, False])
    def test_input_keys(self, args):
        if args:
            args = ["1"]
            kwargs = {}
        else:
            args = []
            kwargs = {"1": "a", ("2", "smth"): "b", ("3", ("other", ("thing",))): "c"}

        def fn(a, b=None, *, c=None):
            if "c" in kwargs.values():
                assert c is not None
            if "b" in kwargs.values():
                assert b is not None
            return a + 1

        if kwargs:
            module = TensorDictModule(
                fn, in_keys=kwargs, out_keys=["a"], out_to_in_map=False
            )
            td = TensorDict(
                {
                    "1": torch.ones(1),
                    ("2", "smth"): torch.ones(2),
                    ("3", ("other", ("thing",))): torch.ones(3),
                },
                [],
            )
        else:
            module = TensorDictModule(fn, in_keys=args, out_keys=["a"])
            td = TensorDict({"1": torch.ones(1)}, [])
        assert (module(td)["a"] == 2).all()

    def test_unused_out_to_in_map(self):
        def fn(x, y):
            return x + y

        with pytest.warns(
            match="out_to_in_map is not None but is only used when in_key is a dictionary."
        ):
            _ = TensorDictModule(fn, in_keys=["x"], out_keys=["a"], out_to_in_map=False)

    def test_input_keys_dict_reversed(self):
        in_keys = {"x": "1", "y": "2"}

        def fn(x, y):
            return x + y

        module = TensorDictModule(
            fn, in_keys=in_keys, out_keys=["a"], out_to_in_map=True
        )

        td = TensorDict({"1": torch.ones(1), "2": torch.ones(1) * 3}, [])
        assert (module(td)["a"] == 4).all()

    def test_input_keys_match_reversed(self):
        in_keys = {"1": "x", "2": "y"}
        reversed_in_keys = {v: k for k, v in in_keys.items()}

        def fn(x, y):
            return y - x

        module = TensorDictModule(
            fn, in_keys=in_keys, out_keys=["a"], out_to_in_map=False
        )
        reversed_module = TensorDictModule(
            fn, in_keys=reversed_in_keys, out_keys=["a"], out_to_in_map=True
        )

        td = TensorDict({"1": torch.ones(1), "2": torch.ones(1) * 3}, [])

        assert module(td)["a"] == reversed_module(td)["a"] == torch.Tensor([2])

    @pytest.mark.parametrize("out_to_in_map", [True, False])
    def test_input_keys_wrong_mapping(self, out_to_in_map):
        in_keys = {"1": "x", "2": "y"}
        if not out_to_in_map:
            in_keys = {v: k for k, v in in_keys.items()}

        def fn(x, y):
            return x + y

        module = TensorDictModule(
            fn, in_keys=in_keys, out_keys=["a"], out_to_in_map=out_to_in_map
        )

        td = TensorDict({"1": torch.ones(1), "2": torch.ones(1) * 3}, [])

        with pytest.raises(TypeError, match="got an unexpected keyword argument '1'"):
            module(td)

    def test_reset(self):
        torch.manual_seed(0)
        net = nn.ModuleList([nn.Sequential(nn.Linear(1, 1), nn.ReLU())])
        old_param = net[0][0].weight.data.clone()
        module = TensorDictModule(net, in_keys=["in"], out_keys=["out"])
        another_module = TensorDictModule(
            nn.Conv2d(1, 1, 1, 1), in_keys=["in"], out_keys=["out"]
        )
        seq = TensorDictSequential(module, another_module)

        seq.reset_parameters_recursive()
        assert torch.all(old_param != net[0][0].weight.data)

    def test_reset_warning(self):
        torch.manual_seed(0)
        net = nn.ModuleList([nn.Tanh(), nn.ReLU()])
        module = TensorDictModule(net, in_keys=["in"], out_keys=["out"])
        with pytest.warns(
            UserWarning,
            match="reset_parameters_recursive was called without the parameters argument and did not find any parameters to reset",
        ):
            module.reset_parameters_recursive()

    @pytest.mark.parametrize(
        "net",
        [
            nn.ModuleList([nn.Sequential(nn.Linear(1, 1), nn.ReLU())]),
            nn.Linear(2, 1),
            nn.Sequential(nn.Tanh(), nn.Linear(1, 1), nn.Linear(2, 1)),
        ],
    )
    def test_reset_functional(self, net):
        torch.manual_seed(0)
        module = TensorDictModule(net, in_keys=["in"], out_keys=["out"])
        another_module = TensorDictModule(
            nn.Conv2d(1, 1, 1, 1), in_keys=["in"], out_keys=["out"]
        )
        seq = TensorDictSequential(module, another_module)

        params = TensorDict.from_module(seq)
        old_params = params.clone(recurse=True)
        new_params = params.clone(recurse=True)
        returned_params = seq.reset_parameters_recursive(new_params)

        weights_changed = new_params != old_params
        for w in weights_changed.values(include_nested=True, leaves_only=True):
            assert w.all(), f"Weights should have changed but did not for {w}"

        module_params = TensorDict.from_module(seq)
        overwrote_stateful_params = module_params != old_params
        for p in overwrote_stateful_params.values(
            include_nested=True, leaves_only=True
        ):
            assert not p.any(), f"Overwrote stateful weights from the module {p}"

        returned_params_eq_inplace_updated_params = returned_params == new_params
        for p in returned_params_eq_inplace_updated_params.values(
            include_nested=True, leaves_only=True
        ):
            assert p.all(), (
                f"Discrepancy between returned weights and those in-place updated {p}"
            )

    def test_reset_functional_called_once(self):
        import unittest.mock

        torch.manual_seed(0)
        lin = nn.Linear(1, 1)
        lin.reset_parameters = unittest.mock.Mock(return_value=None)
        net = nn.ModuleList([nn.Sequential(lin, nn.ReLU())])
        module = TensorDictModule(net, in_keys=["in"], out_keys=["out"])
        nested_module = TensorDictModule(module, in_keys=["in"], out_keys=["out"])
        tripled_nested = TensorDictModule(
            nested_module, in_keys=["in"], out_keys=["out"]
        )

        params = TensorDict.from_module(tripled_nested)
        tripled_nested.reset_parameters_recursive(params)
        lin.reset_parameters.assert_called_once()

    def test_reset_functional_non_float_buffers(self):
        # #3462: integer buffers and in-place buffer resets (BatchNorm) used to raise
        torch.manual_seed(0)
        net = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4))
        module = TensorDictModule(net, in_keys=["x"], out_keys=["y"])
        params = TensorDict.from_module(module).clone()
        params["module", "1", "running_mean"].fill_(5)
        params["module", "1", "num_batches_tracked"].fill_(7)
        old_weight = params["module", "0", "weight"].detach().clone()
        out = module.reset_parameters_recursive(params)

        assert (params["module", "1", "running_mean"] == 0).all()
        assert (params["module", "1", "num_batches_tracked"] == 0).all()
        assert (params["module", "0", "weight"] != old_weight).all()
        # the module keeps its own values
        assert net[1].num_batches_tracked == 0
        assert (net[0].weight == old_weight).all()
        assert out["module", "1", "num_batches_tracked"].dtype == torch.long
        assert not out["module", "1", "num_batches_tracked"].requires_grad
        # floating-point leaves, buffers included, require gradients as documented
        for key in [
            ("module", "0", "weight"),
            ("module", "1", "weight"),
            ("module", "1", "running_mean"),
            ("module", "1", "running_var"),
        ]:
            assert out[key].requires_grad, key
            assert out[key].data_ptr() == params[key].data_ptr(), key

    def test_reset_functional_float_leaves_unchanged(self):
        # #3462: modules with only floating-point leaves reset as before
        net = nn.Sequential(nn.Linear(3, 4), nn.Linear(4, 2))
        module = TensorDictModule(net, in_keys=["x"], out_keys=["y"])
        params = TensorDict.from_module(module).clone()
        torch.manual_seed(0)
        out = module.reset_parameters_recursive(params)
        torch.manual_seed(0)
        expected = copy.deepcopy(net)
        for layer in expected:
            layer.reset_parameters()
        expected = TensorDict.from_module(expected)
        for key, value in out.items(True, True):
            assert value.requires_grad, key
            assert value.data_ptr() == params[key].data_ptr(), key
            torch.testing.assert_close(value, expected[key[1:]])

    def test_reset_functional_float_leaves_grad_mode(self):
        # #3462: with only floating-point leaves, custom resets still run with
        # grad enabled, so they can use autograd or derive buffers from parameters
        class AutogradReset(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.ones(3))
                self.register_buffer("scale", torch.zeros(()))

            def reset_parameters(self):
                assert torch.is_grad_enabled()
                (grad,) = torch.autograd.grad((self.w**2).sum(), self.w)
                with torch.no_grad():
                    self.w.sub_(0.25 * grad)
                self.scale = self.w.norm()

            def forward(self, x):
                return x * self.w * self.scale

        module = TensorDictModule(AutogradReset(), in_keys=["x"], out_keys=["y"])
        params = TensorDict.from_module(module).clone()
        out = module.reset_parameters_recursive(params)
        torch.testing.assert_close(params["module", "w"], torch.full((3,), 0.5))
        assert out["module", "w"].requires_grad
        assert out["module", "w"].data_ptr() == params["module", "w"].data_ptr()
        scale = out["module", "scale"]
        assert scale.requires_grad
        assert scale.grad_fn is not None
        torch.testing.assert_close(scale.detach(), torch.tensor(0.75).sqrt())
        # the module keeps its own values
        assert (module.module.w == 1).all()

    @pytest.mark.parametrize(
        "case",
        ["extra_int_key", "non_tensor_next_to_bn", "empty_sub_td", "weight_as_long"],
    )
    def test_reset_functional_unknown_keys_unchanged(self, case):
        # #3462: params with an entry the module lacks still raise the dtype
        # error before the module is touched
        if case == "extra_int_key":
            net = nn.Linear(3, 2)
            params = TensorDict.from_module(net).clone()
            params["extra"] = torch.zeros(2, dtype=torch.long)
        elif case == "empty_sub_td":
            net = nn.BatchNorm1d(3)
            params = TensorDict.from_module(net).clone()
            params["extra"] = TensorDict()
        elif case == "weight_as_long":
            # a float parameter stored as an integer tensor
            net = nn.BatchNorm1d(3)
            params = TensorDict.from_module(net).clone()
            params["weight"] = params["weight"].long()
        else:
            net = nn.BatchNorm1d(3)
            params = TensorDict.from_module(net).clone()
            params.set_non_tensor("meta", "hi")
        module = TensorDictModule(net, in_keys=["x"], out_keys=["y"])
        params = TensorDict({"module": params})
        state = {key: value.clone() for key, value in net.state_dict().items()}
        with pytest.raises(
            RuntimeError,
            match="^only Tensors of floating point dtype can require gradients$",
        ):
            module.reset_parameters_recursive(params)
        assert net.state_dict().keys() == state.keys()
        for key, value in net.state_dict().items():
            assert torch.equal(value, state[key]), key

    def test_reset_extra_dims(self):
        torch.manual_seed(0)
        net = nn.Sequential(nn.Linear(1, 1), nn.ReLU())
        module = TensorDictModule(net, in_keys=["in"], out_keys=["mid"])
        another_module = TensorDictModule(
            nn.Linear(1, 1), in_keys=["mid"], out_keys=["out"]
        )
        seq = TensorDictSequential(module, another_module)

        params = TensorDict.from_module(seq)
        new_params = params.expand(2, 3, *params.shape).clone()
        # Does not inherit from test case, no assertRaises :(
        with pytest.raises(RuntimeError):
            seq.reset_parameters_recursive(new_params)

    @pytest.mark.parametrize("lazy", [True, False])
    def test_stateful(self, lazy):
        torch.manual_seed(0)
        param_multiplier = 1
        if lazy:
            net = nn.LazyLinear(4 * param_multiplier)
        else:
            net = nn.Linear(3, 4 * param_multiplier)

        tensordict_module = TensorDictModule(
            module=net, in_keys=["in"], out_keys=["out"]
        )

        td = TensorDict({"in": torch.randn(3, 3)}, [3])
        tensordict_module(td)
        assert td.shape == torch.Size([3])
        assert td.get("out").shape == torch.Size([3, 4])

    @pytest.mark.parametrize("lazy", [True, False])
    def test_stateful_tensorclass(self, lazy):
        @tensorclass
        class Data:
            inputs: torch.Tensor
            outputs: torch.Tensor = None

        torch.manual_seed(0)
        param_multiplier = 1
        if lazy:
            net = nn.LazyLinear(4 * param_multiplier)
        else:
            net = nn.Linear(3, 4 * param_multiplier)

        tensordict_module = TensorDictModule(
            module=net, in_keys=["inputs"], out_keys=["outputs"]
        )

        tc = Data(inputs=torch.randn(3, 3), batch_size=[3])
        tensordict_module(tc)
        assert tc.shape == torch.Size([3])
        assert tc.get("outputs").shape == torch.Size([3, 4])

    @pytest.mark.parametrize("out_keys", [["loc", "scale"], ["loc_1", "scale_1"]])
    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("it", [InteractionType.MODE, InteractionType.RANDOM, None])
    def test_stateful_probabilistic_deprec(self, lazy, it, out_keys):
        torch.manual_seed(0)
        param_multiplier = 2
        if lazy:
            net = nn.LazyLinear(4 * param_multiplier)
        else:
            net = nn.Linear(3, 4 * param_multiplier)

        in_keys = ["in"]
        net = TensorDictModule(
            module=nn.Sequential(net, NormalParamExtractor()),
            in_keys=in_keys,
            out_keys=out_keys,
        )

        kwargs = {"distribution_class": Normal}
        if out_keys == ["loc", "scale"]:
            dist_in_keys = ["loc", "scale"]
        elif out_keys == ["loc_1", "scale_1"]:
            dist_in_keys = {"loc": "loc_1", "scale": "scale_1"}
        else:
            raise NotImplementedError

        prob_module = ProbabilisticTensorDictModule(
            in_keys=dist_in_keys, out_keys=["out"], **kwargs
        )

        tensordict_module = ProbabilisticTensorDictSequential(net, prob_module)
        assert tensordict_module.default_interaction_type is not None

        td = TensorDict({"in": torch.randn(3, 3)}, [3])
        with set_interaction_type(it):
            tensordict_module(td)
        assert td.shape == torch.Size([3])
        assert td.get("out").shape == torch.Size([3, 4])

    @pytest.mark.parametrize("out_keys", [["low"], ["low1"], [("stuff", "low1")]])
    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("max_dist", [1.0, 2.0])
    @pytest.mark.parametrize("it", [InteractionType.MODE, InteractionType.RANDOM, None])
    def test_stateful_probabilistic_kwargs(self, lazy, it, out_keys, max_dist):
        torch.manual_seed(0)
        if lazy:
            net = nn.LazyLinear(4)
        else:
            net = nn.Linear(3, 4)

        in_keys = ["in"]
        net = TensorDictModule(module=net, in_keys=in_keys, out_keys=out_keys)
        corr = TensorDictModule(
            lambda low: max_dist - low.abs(), in_keys=out_keys, out_keys=out_keys
        )

        kwargs = {
            "distribution_class": distributions.Uniform,
            "distribution_kwargs": {"high": max_dist},
        }
        if out_keys == ["low"]:
            dist_in_keys = ["low"]
        else:
            dist_in_keys = {"low": out_keys[0]}

        prob_module = ProbabilisticTensorDictModule(
            in_keys=dist_in_keys, out_keys=["out"], **kwargs
        )

        tensordict_module = ProbabilisticTensorDictSequential(net, corr, prob_module)
        assert tensordict_module.default_interaction_type is not None

        td = TensorDict({"in": torch.randn(3, 3)}, [3])
        with set_interaction_type(it):
            tensordict_module(td)
        assert td.shape == torch.Size([3])
        assert td.get("out").shape == torch.Size([3, 4])

    @pytest.mark.parametrize("strict", [True, False])
    def test_strict(self, strict):
        def check(a, b):
            assert b is None
            return a

        tdm = TensorDictModule(
            check,
            in_keys=["present", "missing"],
            out_keys=["new_present"],
            strict=strict,
        )
        td = TensorDict(present=0)
        with pytest.raises(KeyError) if strict else contextlib.nullcontext():
            tdout = tdm(td)
            assert tdout["new_present"] is td["present"]

    def test_nontensor(self):
        tdm = TensorDictModule(
            lambda: NonTensorStack(NonTensorData(1), NonTensorData(2)),
            in_keys=[],
            out_keys=["out"],
        )
        assert tdm(TensorDict())["out"] == [1, 2]
        tdm = TensorDictModule(
            lambda: "a string!",
            in_keys=[],
            out_keys=["out"],
        )
        assert tdm(TensorDict())["out"] == "a string!"
        tdm = TensorDictModule(
            lambda a_string: a_string + " is a string!",
            in_keys=["string"],
            out_keys=["another string"],
        )
        assert (
            tdm(TensorDict(string="a string"))["another string"]
            == "a string is a string!"
        )
        tdm = TensorDictModule(
            lambda string: string + " is a string!",
            in_keys={"string": "key"},
            out_keys=["another string"],
            out_to_in_map=True,
        )
        assert (
            tdm(TensorDict(key="a string"))["another string"] == "a string is a string!"
        )

    @pytest.mark.parametrize(
        "out_keys",
        [
            ["loc", "scale"],
            ["loc_1", "scale_1"],
            [("params_td", "loc_1"), ("scale_1",)],
        ],
    )
    @pytest.mark.parametrize("lazy", [True, False])
    @pytest.mark.parametrize("it", [InteractionType.MODE, InteractionType.RANDOM, None])
    def test_stateful_probabilistic(self, lazy, it, out_keys):
        torch.manual_seed(0)
        param_multiplier = 2
        if lazy:
            net = nn.LazyLinear(4 * param_multiplier)
        else:
            net = nn.Linear(3, 4 * param_multiplier)

        in_keys = ["in"]
        net = TensorDictModule(module=net, in_keys=in_keys, out_keys=["params"])
        normal_params = TensorDictModule(
            NormalParamExtractor(), in_keys=["params"], out_keys=out_keys
        )

        kwargs = {"distribution_class": Normal}
        if out_keys == ["loc", "scale"]:
            dist_in_keys = ["loc", "scale"]
        else:
            dist_in_keys = {"loc": out_keys[0], "scale": out_keys[1]}

        prob_module = ProbabilisticTensorDictModule(
            in_keys=dist_in_keys, out_keys=["out"], **kwargs
        )

        tensordict_module = ProbabilisticTensorDictSequential(
            net, normal_params, prob_module
        )
        assert tensordict_module.default_interaction_type is not None

        td = TensorDict({"in": torch.randn(3, 3)}, [3])
        with set_interaction_type(it):
            tensordict_module(td)
        assert td.shape == torch.Size([3])
        assert td.get("out").shape == torch.Size([3, 4])

    def test_functional_functorch(self):
        torch.manual_seed(0)
        param_multiplier = 1

        net = nn.Linear(3, 4 * param_multiplier)

        tensordict_module = TensorDictModule(
            module=net, in_keys=["in"], out_keys=["out"]
        )

        with pytest.warns(FutureWarning, match="integrated functorch"):
            tensordict_module, params, buffers = make_functional_functorch(
                tensordict_module
            )

        td = TensorDict({"in": torch.randn(3, 3)}, [3])
        tensordict_module(params, buffers, td)
        assert td.shape == torch.Size([3])
        assert td.get("out").shape == torch.Size([3, 4])

    def test_vmap_kwargs(self):
        module = TensorDictModule(
            lambda x, *, y: x + y,
            in_keys={"1": "x", "2": "y"},
            out_keys=["z"],
            out_to_in_map=False,
        )
        td = TensorDict(
            {"1": torch.ones((10,)), "2": torch.ones((10,)) * 2}, batch_size=[10]
        )
        tdout = vmap(module)(td)
        assert tdout is not td
        assert (tdout["z"] == 3).all()

    def test_deepcopy(self):
        class DummyModule(nn.Linear):
            some_attribute = "a"

            def __deepcopy__(self, memodict=None):
                return DummyModule(self.in_features, self.out_features)

        tdmodule = TensorDictModule(DummyModule(1, 1), in_keys=["a"], out_keys=["b"])
        with pytest.raises(AttributeError):
            tdmodule.__deepcopy__
        assert tdmodule.some_attribute == "a"
        assert isinstance(copy.deepcopy(tdmodule), TensorDictModule)

    def test_dispatch_deactivate(self):
        tdm = TensorDictModule(nn.Linear(1, 1), ["a"], ["b"])
        td = TensorDict({"a": torch.zeros(1, 1)}, 1)
        tdm(td)
        with _set_dispatch_td_nn_modules(True):
            out = tdm(a=torch.zeros(1, 1))
            assert (out == td["b"]).all()
        with (
            _set_dispatch_td_nn_modules(False),
            pytest.raises(TypeError, match="missing 1 required positional argument"),
        ):
            tdm(a=torch.zeros(1, 1))

        # checks that things are back in place
        tdm = TensorDictModule(nn.Linear(1, 1), ["a"], ["b"])
        tdm(a=torch.zeros(1, 1))

    def test_dispatch_deactivate_restores_mode(self):
        # Leaving the block restores the previous mode, not the global
        # _ContextManager object (#1948).
        mode = _dispatch_td_nn_modules()
        with _set_dispatch_td_nn_modules(not mode):
            assert _dispatch_td_nn_modules() == (not mode)
        assert _dispatch_td_nn_modules() == mode

        tdm = TensorDictModule(nn.Linear(1, 1), ["a"], ["b"])
        with _set_dispatch_td_nn_modules(True):
            with _set_dispatch_td_nn_modules(False):
                with _set_dispatch_td_nn_modules(True):
                    assert _dispatch_td_nn_modules()
                assert not _dispatch_td_nn_modules()
                with pytest.raises(
                    TypeError, match="missing 1 required positional argument"
                ):
                    tdm(a=torch.zeros(1, 1))

            # A reused instance that changes nothing on entry restores nothing.
            set_dispatch_off = _set_dispatch_td_nn_modules(False)
            with set_dispatch_off:
                assert not _dispatch_td_nn_modules()
            with _set_dispatch_td_nn_modules(False):
                with set_dispatch_off:
                    pass
                assert not _dispatch_td_nn_modules()

            # An instance nested in itself restores the mode of the outer block.
            with set_dispatch_off:
                with set_dispatch_off:
                    assert not _dispatch_td_nn_modules()
                assert not _dispatch_td_nn_modules()
            assert _dispatch_td_nn_modules()

            # The mode is restored when the block raises.
            with pytest.raises(RuntimeError, match="inside"):
                with set_dispatch_off:
                    raise RuntimeError("inside")
            assert _dispatch_td_nn_modules()
        assert _dispatch_td_nn_modules() == mode

    def test_dispatch_thread_local_threads(self):
        # Two threads in per-thread blocks of opposite modes each see their
        # own mode, and leave the process-wide mode as it was.
        base = _dispatch_td_nn_modules()
        both_in = threading.Barrier(2, timeout=10)
        first_out = threading.Barrier(2, timeout=10)
        seen = {}

        def worker(name, mode, exits_first):
            with _set_dispatch_td_nn_modules_thread_local(mode):
                both_in.wait()
                seen[name, "inside"] = _dispatch_td_nn_modules()
                if not exits_first:
                    first_out.wait()
                    seen[name, "other_out"] = _dispatch_td_nn_modules()
            if exits_first:
                first_out.wait()
            seen[name, "after"] = _dispatch_td_nn_modules()

        threads = [
            threading.Thread(target=worker, args=("on", True, True)),
            threading.Thread(target=worker, args=("off", False, False)),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
            assert not thread.is_alive()
        assert seen == {
            ("on", "inside"): True,
            ("on", "after"): base,
            ("off", "inside"): False,
            ("off", "other_out"): False,
            ("off", "after"): base,
        }
        assert _dispatch_td_nn_modules() == base
        assert (
            type(_set_dispatch_td_nn_modules_thread_local(True).clone())
            is _set_dispatch_td_nn_modules_thread_local
        )

    def test_dispatch_thread_local_other_thread(self):
        # A per-thread block, and the process-wide blocks nested in it,
        # do not change the mode that another thread reads.
        base = _dispatch_td_nn_modules()
        in_block, release = threading.Event(), threading.Event()
        seen = {}

        def other_thread():
            with _set_dispatch_td_nn_modules_thread_local(not base):
                with _set_dispatch_td_nn_modules(base):
                    with _set_dispatch_td_nn_modules(not base):
                        seen["nested"] = _dispatch_td_nn_modules()
                        in_block.set()
                        release.wait(10)
                seen["inside"] = _dispatch_td_nn_modules()
            seen["after"] = _dispatch_td_nn_modules()

        thread = threading.Thread(target=other_thread)
        thread.start()
        try:
            assert in_block.wait(10)
            assert _dispatch_td_nn_modules() == base
        finally:
            release.set()
            thread.join(10)
        assert not thread.is_alive()
        assert seen == {"nested": not base, "inside": not base, "after": base}
        assert _dispatch_td_nn_modules() == base

    def test_dispatch_deactivate_function(self):
        @dispatch(source=["a"], dest=["b"])
        def func(tensordict):
            tensordict["b"] = tensordict["a"] + 1
            return tensordict

        assert (func(torch.zeros(1, 2)) == 1).all()
        td = TensorDict(a=torch.zeros(1, 2))
        with _set_dispatch_td_nn_modules(False):
            assert func(td) is td
        assert (td["b"] == 1).all()

    @pytest.mark.parametrize("dispatch_mode", [True, False])
    @pytest.mark.parametrize(
        "make_input",
        [
            lambda: TensorDict(a=torch.zeros(2, 1), batch_size=[2]),
            lambda: TensorDict(a=torch.zeros(2, 1), batch_size=[2], names=["n"]),
            lambda: lazy_stack([TensorDict(a=torch.zeros(1)) for _ in range(2)]),
            lambda: TensorDictParams(TensorDict(a=torch.zeros(2, 1))),
            lambda: TensorDict(a=torch.zeros(2, 1), batch_size=[2]).lock_(),
        ],
        ids=["td", "names", "lazy", "params", "locked"],
    )
    def test_dispatch_tensordict_input(self, dispatch_mode, make_input):
        # A tensordict is passed to forward as is, with dispatch on or off
        tdm = TensorDictModule(nn.Linear(1, 1), ["a"], ["b"])
        td = make_input()
        with _set_dispatch_td_nn_modules(dispatch_mode):
            if td.is_locked:
                with pytest.raises(RuntimeError, match="locked"):
                    tdm(td)
                assert "b" not in td.keys()
                return
            out = tdm(td)
        assert out is td
        assert type(td) is type(make_input())
        assert td["b"].shape == (2, 1)
        assert td.names == make_input().names

    @pytest.mark.parametrize("dispatch_mode", [True, False])
    @pytest.mark.parametrize("bound", [False, True])
    def test_dispatch_tensordict_reads_source(self, dispatch_mode, bound):
        # With a tensordict input, the source is read only when dispatch is
        # on: a missing one raises, and a property is resolved once
        class LazyKeys(nn.Module):
            reads = 0

            @property
            def in_keys(self):
                type(self).reads += 1
                return ["a"]

            out_keys = ["b"]

            def inner(self, tensordict):
                return tensordict.set("b", tensordict["a"] + 1)

            forward = dispatch(inner)

        class NoKeys(nn.Module):
            def inner(self, tensordict):
                return tensordict

            forward = dispatch(inner)

        lazy, nokeys = LazyKeys(), NoKeys()
        if bound:
            lazy_call = dispatch(lazy.inner)
            nokeys_call = dispatch(nokeys.inner)
        else:
            lazy_call, nokeys_call = lazy, nokeys
        td = TensorDict(a=torch.zeros(1))
        with _set_dispatch_td_nn_modules(dispatch_mode):
            assert lazy_call(td) is td
            assert LazyKeys.reads == int(dispatch_mode)
            if dispatch_mode:
                with pytest.raises(AttributeError, match="in_keys"):
                    nokeys_call(td)
            else:
                assert nokeys_call(td) is td
        assert (td["b"] == 1).all()

    def test_dispatch_tensordict_unbound_none_self(self):
        # An unbound call with self=None and a tensordict raises the error
        # of a function without in keys, as with any other input
        td = TensorDict(x=torch.randn(2, 3), batch_size=[2])
        with pytest.raises(RuntimeError, match="The in keys must be passed"):
            TensorDictModule.forward(None, td)

    @pytest.mark.parametrize("dispatch_mode", [True, False])
    def test_dispatch_tensordict_keyword(self, dispatch_mode):
        # ``module(tensordict=td)`` behaves like ``module(td)`` (#3199)
        linear = nn.Linear(6, 1)
        tdm = TensorDictModule(linear, in_keys=["x"], out_keys=["q"])
        seq = TensorDictSequential(tdm)
        prob = ProbabilisticTensorDictModule(
            in_keys=["param"], out_keys=["s"], distribution_class=Delta
        )
        prob_seq = ProbabilisticTensorDictSequential(
            TensorDictModule(linear, in_keys=["x"], out_keys=["param"]), prob
        )
        wrapper = TensorDictModuleWrapper(tdm)
        with _set_dispatch_td_nn_modules(dispatch_mode):
            for module, out_key in [
                (tdm, "q"),
                (seq, "q"),
                (prob_seq, "s"),
                (wrapper, "q"),
            ]:
                td = TensorDict(x=torch.randn(5, 6), batch_size=[5])
                assert module(tensordict=td) is td
                assert td[out_key].shape == (5, 1)
            td = TensorDict(param=torch.randn(5, 1), batch_size=[5])
            assert prob(tensordict=td) is td
            assert (td["s"] == td["param"]).all()

            td = TensorDict(x=torch.randn(5, 6), batch_size=[5])
            td_out = TensorDict(batch_size=[5])
            assert tdm(tensordict=td, tensordict_out=td_out) is td_out
            assert "q" in td_out.keys() and "q" not in td.keys()

            td = TensorDict(x=torch.randn(5, 6), q=torch.zeros(5, 1), batch_size=[5])
            with set_skip_existing(True):
                assert tdm(tensordict=td) is td
            assert (td["q"] == 0).all()

            params = dict(tdm.named_parameters())
            td = TensorDict(x=torch.randn(5, 6), batch_size=[5])
            out = torch.func.functional_call(tdm, params, (), {"tensordict": td})
            assert out is td
            torch.testing.assert_close(td["q"], linear(td["x"]))

            # A decorated function, as in CudaGraphModule
            @dispatch(source=["x"], dest=["y"])
            def func(tensordict):
                return tensordict.set("y", tensordict["x"] + 1)

            assert func(tensordict=td) is td
            assert (td["y"] == td["x"] + 1).all()

    def test_dispatch_tensordict_keyword_input_key(self):
        # An input key named "tensordict" keeps taking the keyword argument
        tdm = TensorDictModule(lambda x: x + 1, in_keys=["tensordict"], out_keys=["y"])
        assert (tdm(tensordict=torch.zeros(2)) == 1).all()
        tdm = TensorDictModule(
            lambda x: x.apply(lambda t: t + 1), in_keys=["tensordict"], out_keys=["y"]
        )
        out = tdm(tensordict=TensorDict(a=torch.zeros(2)))
        assert (out["a"] == 1).all()

    def test_dispatch(self):
        tdm = TensorDictModule(nn.Linear(1, 1), ["a"], ["b"])
        td = TensorDict({"a": torch.zeros(1, 1)}, 1)
        tdm(td)
        out = tdm(a=torch.zeros(1, 1))
        assert (out == td["b"]).all()

    def test_dispatch_changing_size(self):
        # regression test on non max batch-size for dispatch
        tdm = TensorDictModule(nn.Linear(1, 2), ["a"], ["b"])
        td = TensorDict({"a": torch.zeros(1, 1)}, 1)
        tdm(td)
        out = tdm(a=torch.zeros(1, 1))
        assert (out == td["b"]).all()

    def test_dispatch_nested(self):
        tdm = TensorDictModule(nn.Linear(1, 1), [("a", "c")], [("b", "d")])
        td = TensorDict({("a", "c"): torch.zeros(1, 1)}, [1])
        tdm(td)
        out = tdm(a_c=torch.zeros(1, 1))
        assert (out == td["b", "d"]).all()

    def test_dispatch_nested_confusing(self):
        tdm = TensorDictModule(nn.Linear(1, 1), [("a_1", "c")], [("b_2", "d")])
        td = TensorDict({("a_1", "c"): torch.zeros(1, 1)}, [1])
        tdm(td)
        out = tdm(a_1_c=torch.zeros(1, 1))
        assert (out == td["b_2", "d"]).all()

    def test_dispatch_nested_args(self):
        class MyModuleNest(nn.Module):
            in_keys = [("a", "c"), "d"]
            out_keys = ["b"]

            @dispatch(separator="_")
            def forward(self, tensordict):
                tensordict["b"] = tensordict["a", "c"] + tensordict["d"]
                return tensordict

        module = MyModuleNest()
        (b,) = module(torch.zeros(1, 2), d=torch.ones(1, 2))
        assert (b == 1).all()
        with pytest.raises(RuntimeError, match="Duplicated argument"):
            module(torch.zeros(1, 2), a_c=torch.ones(1, 2))

    @pytest.mark.parametrize("auto_batch_size", [True, False])
    def test_dispatch_auto_batch_size(self, auto_batch_size):
        class MyModuleNest(nn.Module):
            in_keys = [("a", "c"), "d"]
            out_keys = ["b"]

            @dispatch(auto_batch_size=auto_batch_size)
            def forward(self, tensordict):
                if auto_batch_size:
                    assert tensordict.shape == (2, 3)
                else:
                    assert tensordict.shape == ()
                tensordict["b"] = tensordict["a", "c"] + tensordict["d"]
                return tensordict

        module = MyModuleNest()
        b = module(torch.zeros(2, 3), d=torch.ones(2, 3))
        assert (b == 1).all()

    def test_dispatch_nested_extra_args(self):
        class MyModuleNest(nn.Module):
            in_keys = [("a", "c"), "d"]
            out_keys = ["b"]

            @dispatch(separator="_")
            def forward(self, tensordict, other):
                tensordict["b"] = tensordict["a", "c"] + tensordict["d"] + other
                return tensordict

        module = MyModuleNest()
        other = 1
        (b,) = module(torch.zeros(1, 2), torch.ones(1, 2), other)
        assert (b == 2).all()

    def test_dispatch_nested_sep(self):
        class MyModuleNest(nn.Module):
            in_keys = [("a", "c")]
            out_keys = ["b"]

            @dispatch(separator="sep")
            def forward(self, tensordict):
                tensordict["b"] = tensordict["a", "c"] + 1
                return tensordict

        module = MyModuleNest()
        (b,) = module(asepc=torch.zeros(1, 2))
        assert (b == 1).all()

    @pytest.mark.parametrize("source", ["keys_in", [("a", "c")]])
    def test_dispatch_nested_source(self, source):
        class MyModuleNest(nn.Module):
            keys_in = [("a", "c")]
            out_keys = ["b"]

            @dispatch(separator="sep", source=source)
            def forward(self, tensordict):
                tensordict["b"] = tensordict["a", "c"] + 1
                return tensordict

        module = MyModuleNest()
        (b,) = module(asepc=torch.zeros(1, 2))
        assert (b == 1).all()

    @pytest.mark.parametrize("dest", ["other", ["b"]])
    def test_dispatch_nested_dest(self, dest):
        class MyModuleNest(nn.Module):
            in_keys = [("a", "c")]
            other = ["b"]

            @dispatch(separator="sep", dest=dest)
            def forward(self, tensordict):
                tensordict["b"] = tensordict["a", "c"] + 1
                return tensordict

        module = MyModuleNest()
        (b,) = module(asepc=torch.zeros(1, 2))
        assert (b == 1).all()

    @pytest.mark.parametrize(
        "source,dest", [("in_keys", "out_keys"), (["a", "b"], ["c"])]
    )
    def test_dispatch_bound_method(self, source, dest):
        # https://github.com/pytorch/tensordict/issues/1459
        class MyModule(nn.Module):
            in_keys = ["a", "b"]
            out_keys = ["c"]

            def inner_forward(self, tensordict):
                tensordict["c"] = tensordict["a"] - tensordict["b"]
                return tensordict

            def forward(self, *args, **kwargs):
                return dispatch(source=source, dest=dest)(self.inner_forward)(
                    *args, **kwargs
                )

            def filler_forward(self, filler, tensordict):
                return self.inner_forward(tensordict)

        module = MyModule()
        a, b = torch.ones(1, 2), torch.zeros(1, 2)
        assert (module(a, b) == 1).all()
        assert (module(a=a, b=b) == 1).all()
        td = TensorDict(a=a, b=b)
        assert module(td) is td
        assert (td["c"] == 1).all()
        dispatched = dispatch(source=source, dest=dest)(module.inner_forward)
        td = TensorDict(a=a, b=b)
        with _set_dispatch_td_nn_modules(False):
            assert dispatched(td) is td
        assert (td["c"] == 1).all()
        # self is bound already: the first argument must be the tensordict
        with pytest.raises(RuntimeError, match="Got filler instead"):
            dispatch(source=source, dest=dest)(module.filler_forward)

    def test_dispatch_multi(self):
        tdm = TensorDictSequential(
            TensorDictModule(nn.Linear(1, 1), [("a", "c")], [("b", "d")]),
            TensorDictModule(nn.Linear(1, 1), [("a", "c")], ["e"]),
        )
        td = TensorDict({("a", "c"): torch.zeros(1, 1)}, [1])
        tdm(td)
        out1, out2 = tdm(a_c=torch.zeros(1, 1))
        assert (out1 == td["b", "d"]).all()
        assert (out2 == td["e"]).all()

    def test_dispatch_ignored_out_key(self):
        module = TensorDictModule(
            lambda x: (x + 1, x - 1, x + 2), in_keys=["x"], out_keys=["y", "_", "z"]
        )
        y, z = module(x=torch.zeros(2))
        assert (y == 1).all()
        assert (z == 2).all()
        seq = TensorDictSequential(
            TensorDictModule(
                lambda x: (x + 1, x - 1), in_keys=["x"], out_keys=["y", "_"]
            ),
            TensorDictModule(lambda y: y * 2, in_keys=["y"], out_keys=["w"]),
        )
        y, w = seq(x=torch.zeros(2))
        assert (y == 1).all()
        assert (w == 2).all()

    def test_dispatch_module_with_additional_parameters(self):
        class MyModule(nn.Identity):
            def forward(self, input, c):
                return input

        m = MyModule()
        tdm = TensorDictModule(m, ["a"], ["b"])
        tdm(a=torch.zeros(1, 1), c=1)

    @pytest.mark.parametrize("output_type", [dict, TensorDict])
    def test_tdmodule_dict_output(self, output_type):
        class MyModule(nn.Identity):
            def forward(self, input):
                if output_type is dict:
                    return {"b": input}
                else:
                    return TensorDict({"b": input}, [])

        module = TensorDictModule(MyModule(), in_keys=["a"], out_keys=["b"])
        out = module(TensorDict({"a": torch.randn(3)}, []))
        assert (out["b"] == out["a"]).all()

    @pytest.mark.parametrize("output_type", [dict, TensorDict])
    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("selected", [["b"], ["c", "b"], []])
    @pytest.mark.parametrize("call", ["tensordict", "positional", "keyword", "out"])
    def test_tdmodule_dict_output_selected(self, output_type, nested, selected, call):
        out_keys = [("result", key) if nested else key for key in ("b", "c")]
        selected = [("result", key) if nested else key for key in selected]

        def func(x):
            return output_type({out_keys[0]: x + 1, out_keys[1]: x * 10})

        module = TensorDictModule(func, in_keys=["x"], out_keys=out_keys)
        module.select_out_keys(*selected)
        assert module.out_keys_source == out_keys
        x = torch.arange(3.0)
        expected = {out_keys[0]: x + 1, out_keys[1]: x * 10}
        if call in ("tensordict", "out"):
            td = TensorDict(x=x, batch_size=[3])
            if call == "out":
                out = TensorDict(batch_size=[3])
                result = module(td, tensordict_out=out)
                assert result is out
                expected_keys = set(selected)
                assert set(td.keys()) == {"x"}
            else:
                result = module(td)
                assert result is td
                expected_keys = {"x", *selected}
            assert set(result.keys(True, True)) == expected_keys
            for key in selected:
                torch.testing.assert_close(result[key], expected[key])
        else:
            result = module(x) if call == "positional" else module(x=x)
            expected_values = tuple(expected[key] for key in selected)
            if len(expected_values) == 1:
                expected_values = expected_values[0]
            torch.testing.assert_close(result, expected_values)

        module.reset_out_keys()
        result = module(TensorDict(x=x, batch_size=[3]))
        assert module.out_keys == out_keys
        for key in out_keys:
            torch.testing.assert_close(result[key], expected[key])

    @set_list_to_stack(True)
    def test_tdmodule_inplace(self):
        tdm = TensorDictModule(
            lambda x: (x, x), in_keys=["x"], out_keys=["y", "z"], inplace=False
        )
        td = TensorDict(x=[0], batch_size=[1], device="cpu")
        td_out = tdm(td)
        assert td_out is not td
        assert "x" not in td_out
        assert "y" in td_out
        assert "z" in td_out
        assert td_out.batch_size == ()
        assert td_out.device is None

        tdm = TensorDictModule(
            lambda x: (x, x), in_keys=["x"], out_keys=["y", "z"], inplace="empty"
        )
        td = TensorDict(x=[0], batch_size=[1], device="cpu")
        td_out = tdm(td)
        assert "x" not in td_out
        assert "y" in td_out
        assert "z" in td_out
        assert td_out.batch_size == (1,)
        assert td_out.device == torch.device("cpu")

        td_out = tdm(td, tensordict_out=TensorDict())
        assert "x" not in td_out
        assert "y" in td_out
        assert "z" in td_out
        assert td_out.batch_size == ()
        assert td_out.device is None


class TestTDSequence:
    @pytest.mark.parametrize("inplace", [True, False, None])
    @pytest.mark.parametrize("module_inplace", [True, False])
    def test_tdseq_inplace(self, inplace, module_inplace):
        model = TensorDictSequential(
            TensorDictModule(
                lambda x: (x + 1, x - 1),
                in_keys=["input"],
                out_keys=[("intermediate", "0"), ("intermediate", "1")],
                inplace=module_inplace,
            ),
            TensorDictModule(
                lambda y0, y1: y0 * y1,
                in_keys=[("intermediate", "0"), ("intermediate", "1")],
                out_keys=["output"],
                inplace=module_inplace,
            ),
            inplace=inplace,
        )
        input = TensorDict(input=torch.zeros(()))
        output = model(input)
        if inplace:
            assert output is input
            assert "input" in output
        else:
            if not module_inplace or inplace is False:
                # In this case, inplace=False and inplace=None have the same behavior
                assert output is not input, (module_inplace, inplace)
                assert "input" not in output, (module_inplace, inplace)
            else:
                # In this case, inplace=False and inplace=None have the same behavior
                assert output is input, (module_inplace, inplace)
                assert "input" in output, (module_inplace, inplace)

        assert "output" in output

    @pytest.mark.parametrize("inplace", [False, "empty"])
    def test_tdseq_inplace_false_keeps_input(self, inplace):
        # https://github.com/pytorch/tensordict/issues/2257
        model = TensorDictSequential(
            TensorDictModule(
                lambda x: x + 1,
                in_keys=["x"],
                out_keys=[("nested", "y")],
            ),
            TensorDictModule(
                lambda y: y * 2,
                in_keys=[("nested", "y")],
                out_keys=["z"],
            ),
            inplace=inplace,
        )
        input = TensorDict(
            x=torch.zeros(2),
            nested=TensorDict(a=torch.zeros(2), batch_size=[2]),
            batch_size=[2],
        )
        output = model(input)
        assert output is not input
        assert set(input.keys(True, True)) == {"x", ("nested", "a")}
        assert set(output.keys(True, True)) == {("nested", "y"), "z"}
        assert (output["nested", "y"] == 1).all()
        assert (output["z"] == 2).all()

    def test_tdseq_nested_out_keys_write_only_out_keys(self):
        # #3367: the sequences write only their nested out_keys into a
        # tensordict that lacks the sub-tensordict, without a warning
        def modules():
            return [
                TensorDictModule(lambda x: x + 1, ["x"], [("nested", "y")]),
                TensorDictModule(lambda y: y * 2, [("nested", "y")], [("next", "h")]),
                TensorDictModule(
                    lambda h: (h * 3, h * 4), [("next", "h")], ["loc", ("next", "z")]
                ),
            ]

        def sample():
            return ProbabilisticTensorDictModule(
                in_keys=["loc"],
                out_keys=[("next", "s")],
                distribution_class=torch.distributions.Normal,
                distribution_kwargs={"scale": 1.0},
            )

        def run(model, tensordict_out=None):
            input = TensorDict(
                x=torch.zeros(2), nested={"a": torch.zeros(2)}, batch_size=[2]
            )
            with warnings.catch_warnings(record=True) as record:
                warnings.simplefilter("always")
                if tensordict_out is None:
                    output = model(input)
                else:
                    output = model(input, tensordict_out=tensordict_out)
            assert not record
            return set(output.keys(True, True))

        everything = {"loc", ("nested", "y"), ("next", "h"), ("next", "z")}
        for inplace in (False, "empty"):
            assert run(TensorDictSequential(*modules(), inplace=inplace)) == everything
        has_next = TensorDict(next={"q": torch.zeros(2)}, batch_size=[2])
        assert run(TensorDictSequential(*modules()), has_next) == {
            *everything,
            ("next", "q"),
        }
        selected = TensorDictSequential(*modules(), selected_out_keys=[("next", "z")])
        assert run(selected) == {"x", ("nested", "a"), ("next", "z")}
        assert run(selected, TensorDict(batch_size=[2])) == {("next", "z")}
        model = ProbabilisticTensorDictSequential(*modules(), sample(), inplace=False)
        assert run(model) == {*everything, ("next", "s")}
        model = ProbabilisticTensorDictSequential(
            *modules(), sample(), selected_out_keys=[("next", "s")]
        )
        assert run(model) == {"x", ("nested", "a"), ("next", "s")}

        # Lazy stacks whose members differ in holding "next"
        def dump(tensordict):
            return [
                {k: v.tolist() for k, v in member.items(True, True)}
                for member in tensordict.unbind(0)
            ]

        def lazy_input():
            return lazy_stack(
                [
                    TensorDict(x=torch.zeros(()), next={"q": torch.ones(())}),
                    TensorDict(x=torch.zeros(())),
                ]
            )

        def lazy_out():
            return lazy_stack(
                [TensorDict(next={"q": torch.full((), 5.0)}), TensorDict()]
            )

        everything = {("nested", "y"): 1.0, "loc": 6.0, ("next", "h"): 2.0}
        everything["next", "z"] = 8.0
        into_out = [{**everything, ("next", "q"): 5.0}, everything]
        selected_keys = {"selected_out_keys": [("next", "z")]}
        cases = [
            (
                {},
                None,
                [
                    {"x": 0.0, ("next", "q"): 1.0, **everything},
                    {"x": 0.0, **everything},
                ],
            ),
            ({}, lazy_out, into_out),
            ({"inplace": False}, lazy_out, into_out),
            ({"inplace": "empty"}, None, [everything, everything]),
            ({"inplace": "empty"}, lazy_out, into_out),
            (
                selected_keys,
                None,
                [
                    {"x": 0.0, ("next", "q"): 1.0, ("next", "z"): 8.0},
                    {"x": 0.0, ("next", "z"): 8.0},
                ],
            ),
            (
                selected_keys,
                lazy_out,
                [
                    {("next", "q"): 5.0, ("next", "z"): 8.0},
                    {("next", "z"): 8.0},
                ],
            ),
        ]
        for kwargs, tensordict_out, expected in cases:
            model = TensorDictSequential(*modules(), **kwargs)
            with warnings.catch_warnings(record=True) as record:
                warnings.simplefilter("always")
                if tensordict_out is None:
                    output = model(lazy_input())
                else:
                    output = model(lazy_input(), tensordict_out=tensordict_out())
            assert not record, kwargs
            assert dump(output) == expected, kwargs
        input = TensorDict(x=torch.zeros(2), next={"q": torch.ones(2)}, batch_size=[2])
        output = TensorDictSequential(*modules())(input, tensordict_out=lazy_out())
        assert dump(output) == [{**everything, ("next", "q"): 5.0}, everything]

    @pytest.mark.parametrize("backend", ["h5", "zarr"])
    def test_tdseq_nested_out_keys_of_file_input(self, tmp_path, backend):
        # #3367: a file input, which cannot exclude or select entries, gets
        # only the nested out keys written into an output that lacks them
        pytest.importorskip("h5py" if backend == "h5" else "zarr")
        modules = [
            TensorDictModule(lambda x: x + 1, ["x"], [("nested", "y")]),
            TensorDictModule(lambda y: y * 2, [("nested", "y")], [("nested", "z")]),
        ]
        calls = [
            lambda input: TensorDictSequential(*modules, inplace=False)(input),
            lambda input: TensorDictSequential(*modules)(
                input, tensordict_out=TensorDict(batch_size=[2])
            ),
            lambda input: TensorDictSequential(
                *modules, selected_out_keys=[("nested", "z")]
            )(input, tensordict_out=TensorDict(batch_size=[2])),
        ]
        expected = [
            {("nested", "y"): [1.0, 1.0], ("nested", "z"): [2.0, 2.0]},
            {("nested", "y"): [1.0, 1.0], ("nested", "z"): [2.0, 2.0]},
            {("nested", "z"): [2.0, 2.0]},
        ]
        for i, (call, values) in enumerate(zip(calls, expected)):
            input = PersistentTensorDict.from_dict(
                TensorDict(
                    x=torch.zeros(2), nested={"a": torch.ones(2)}, batch_size=[2]
                ),
                filename=tmp_path / f"file{i}.{backend}",
                backend=backend,
            )
            with warnings.catch_warnings(record=True) as record:
                warnings.simplefilter("always")
                output = call(input)
            assert not record
            assert {k: v.tolist() for k, v in output.items(True, True)} == values
            # the narrowed sub-tensordict is read entry by entry, as from memory
            assert type(output["nested"]) is TensorDict
            assert (output == call(input.to_tensordict())).all()
            input.close()

    def test_tdseq_nested_out_keys_with_and_without_other_entries(self):
        # #3367: a sequence whose output lacks the sub-tensordict of a nested
        # out key writes only the out key, whatever else the sub-tensordict
        # holds, and never warns.
        def modules():
            return [
                TensorDictModule(lambda x: x + 1, ["x"], [("nested", "y")]),
                TensorDictModule(lambda y: y * 2, [("nested", "y")], [("next", "h")]),
                TensorDictModule(
                    lambda h: (h * 3, h * 4), [("next", "h")], ["loc", ("next", "z")]
                ),
            ]

        def sample():
            return ProbabilisticTensorDictModule(
                in_keys=["loc"],
                out_keys=[("next", "s")],
                distribution_class=torch.distributions.Normal,
                distribution_kwargs={"scale": 1.0},
            )

        def run(model, input, **kwargs):
            with warnings.catch_warnings(record=True) as record:
                warnings.simplefilter("always")
                output = model(input, **kwargs)
            assert not record
            return set(output.keys(True, True))

        def with_a():
            return TensorDict(
                x=torch.zeros(2), nested={"a": torch.zeros(2)}, batch_size=[2]
            )

        def plain():
            return TensorDict(x=torch.zeros(2), batch_size=[2])

        outputs = {("nested", "y"), ("next", "h"), "loc", ("next", "z")}
        for inplace in (False, "empty"):
            model = TensorDictSequential(*modules(), inplace=inplace)
            assert run(model, with_a()) == outputs
            assert run(model, plain()) == outputs
        model = TensorDictSequential(*modules())
        out = TensorDict(batch_size=[2])
        assert run(model, with_a(), tensordict_out=out) == outputs
        # the output already holds the sub-tensordict: only the out key is written
        out = TensorDict(nested={"b": torch.zeros(2)}, batch_size=[2])
        assert run(model, with_a(), tensordict_out=out) == {*outputs, ("nested", "b")}
        # the default writes in place
        assert run(model, with_a()) == {*outputs, "x", ("nested", "a")}

        selected = TensorDictSequential(*modules(), selected_out_keys=[("next", "z")])
        assert run(selected, plain()) == {"x", ("next", "z")}
        # the input already holds "next": only the out key is written
        input = TensorDict(x=torch.zeros(2), next={}, batch_size=[2])
        assert run(selected, input) == {"x", ("next", "z")}
        selected = TensorDictSequential(*modules(), selected_out_keys=["loc"])
        assert run(selected, plain()) == {"x", "loc"}
        selected = TensorDictSequential(
            *modules(), selected_out_keys=[("next", "h"), ("next", "z")]
        )
        assert run(selected, plain()) == {"x", ("next", "h"), ("next", "z")}

        model = ProbabilisticTensorDictSequential(*modules(), sample(), inplace=False)
        assert run(model, with_a()) == {*outputs, ("next", "s")}
        assert run(model, plain()) == {*outputs, ("next", "s")}
        model = ProbabilisticTensorDictSequential(
            *modules(), sample(), selected_out_keys=[("next", "s")]
        )
        assert run(model, plain()) == {"x", ("next", "s")}

    @pytest.mark.parametrize("inplace", [False, "empty"])
    def test_tdseq_out_key_of_sub_tensordict_and_under_it(self, inplace):
        # #3367: out keys that name a sub-tensordict and a key under it write
        # what select() keeps: the deeper key, also where the output lacks
        # the sub-tensordict, as an output that already holds it gets
        def modules(first_key):
            return [
                TensorDictModule(
                    lambda x: TensorDict(a=x, b=TensorDict(c=x, d=x)),
                    in_keys=["x"],
                    out_keys=[first_key],
                ),
                TensorDictModule(
                    lambda c: c + 1,
                    in_keys=[(*first_key, "b", "c")],
                    out_keys=[(*first_key, "b", "e")],
                ),
            ]

        td = TensorDict(x=torch.zeros(2), n={"other": torch.zeros(2)})
        for first_key in (("m",), ("n", "m")):
            seq = TensorDictSequential(*modules(first_key), inplace=inplace)
            full = TensorDictSequential(*modules(first_key))(td.clone())
            selected = set(full.select(*seq.out_keys).keys(True, True))
            assert selected == {(*first_key, "b", "e")}
            assert set(seq(td).keys(True, True)) == selected
            out = TensorDict({(*first_key, "b"): {}})
            out = TensorDictSequential(*modules(first_key))(td, tensordict_out=out)
            assert set(out.keys(True, True)) == selected
            seq = TensorDictSequential(
                *modules(first_key), selected_out_keys=[(*first_key, "b", "e")]
            )
            out = seq(td, tensordict_out=TensorDict())
            assert set(out.keys(True)) == {
                "".join(first_key[:1]),
                *(first_key[:i] for i in range(2, len(first_key) + 1)),
                (*first_key, "b"),
                (*first_key, "b", "e"),
            }

    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize("module_inplace", [True, False, "empty"])
    def test_partial_tolerant_lazy_stack_keeps_outputs(self, module_inplace, stack_dim):
        # https://github.com/pytorch/tensordict/issues/2757
        stack = lazy_stack(
            [
                TensorDict(a=torch.zeros(3, 2), batch_size=[3, 2]),
                TensorDict(c=torch.zeros(3, 2), batch_size=[3, 2]),
            ],
            stack_dim,
        )
        module = TensorDictModule(
            lambda a: a + 1,
            in_keys=["a"],
            out_keys=[("nested", "b")],
            inplace=module_inplace,
        )
        out = TensorDictSequential(module, partial_tolerant=True)(stack)
        assert out is stack
        assert (out.tensordicts[0]["nested", "b"] == 1).all()
        assert set(out.tensordicts[1].keys()) == {"c"}

    def test_partial_tolerant_lazy_stack_copies_out_keys_only(self):
        # https://github.com/pytorch/tensordict/issues/2757
        class CopyModule(TensorDictModuleBase):
            in_keys = ["a"]
            out_keys = ["b", "missing"]

            def forward(self, td):
                out = td.copy()
                out["a"] = td["a"] + 5
                out["b"] = td["a"] + 1
                out["extra"] = td["a"]
                return out

        def make_stack():
            return lazy_stack(
                [
                    TensorDict(a=torch.zeros(3), batch_size=[3]),
                    TensorDict(c=torch.zeros(3), batch_size=[3]),
                ]
            )

        out = TensorDictSequential(CopyModule(), partial_tolerant=True)(make_stack())
        member = out.tensordicts[0]
        assert set(member.keys()) == {"a", "b"}
        assert (member["a"] == 0).all()
        assert (member["b"] == 1).all()

        # A locked stack raises as with a module that writes in place, unless
        # the module returns none of its out_keys.
        in_place = TensorDictModule(lambda a: a + 1, in_keys=["a"], out_keys=["b"])
        for module in (in_place, CopyModule()):
            stack = make_stack().lock_()
            with pytest.raises(RuntimeError, match="Cannot modify locked"):
                TensorDictSequential(module, partial_tolerant=True)(stack)
        no_outputs = CopyModule()
        no_outputs.out_keys = ["missing"]
        stack = make_stack().lock_()
        out = TensorDictSequential(no_outputs, partial_tolerant=True)(stack)
        assert set(out.tensordicts[0].keys()) == {"a"}

    def test_wrapmodule_keys_not_shared(self):
        # #3804: the WrapModule objects built without in_keys or out_keys,
        # such as the ones that a sequence builds around a callable, each get
        # their own lists.
        a = WrapModule(lambda td: td)
        a.in_keys.append("x")
        a.out_keys += ["y"]
        assert a.in_keys == ["x"]
        assert a.out_keys == ["y"]
        b = WrapModule(lambda td: td)
        assert b.in_keys == [] and b.out_keys == []
        seq = TensorDictSequential(lambda td: td)
        assert seq.in_keys == [] and seq.out_keys == []
        assert seq[0].in_keys == [] and seq[0].out_keys == []

        # A subclass keeps its class-level keys as the default.
        class MyWrap(WrapModule):
            in_keys = ["obs"]
            out_keys = [("next", ("obs",))]

        c = MyWrap(lambda td: td)
        c.in_keys.append("x")
        c.out_keys.append("y")
        d = MyWrap(lambda td: td)
        assert d.in_keys == ["obs"]
        assert d.out_keys == [("next", "obs")]
        assert MyWrap(lambda td: td, in_keys=["z"]).in_keys == ["z"]

    def test_ordered_dict(self):
        linear = nn.Linear(3, 4)
        linear.weight.data.fill_(0)
        linear.bias.data.fill_(1)
        layer0 = TensorDictModule(linear, in_keys=["x"], out_keys=["y"])
        ordered_dict = OrderedDict(
            layer0=layer0,
            layer1=lambda x: x + 1,
        )
        seq = TensorDictSequential(ordered_dict)
        td = seq(TensorDict(x=torch.ones(3)))
        assert (td["x"] == 2).all()
        assert (td["y"] == 2).all()
        assert seq["layer0"] is layer0

    @pytest.mark.parametrize("mapping", [dict, OrderedDict, None])
    @pytest.mark.parametrize("operation", ["replace", "delete"])
    def test_sequence_mutation(self, mapping, operation):
        first = TensorDictModule(lambda x: x + 1, ["x"], ["x"])
        second = TensorDictModule(lambda x: x * 2, ["x"], ["x"])
        seq = (
            TensorDictSequential(mapping(first=first, second=second))
            if mapping is not None
            else TensorDictSequential(first, second)
        )
        index = "first" if mapping is not None else 0
        if operation == "replace":
            replacement = TensorDictModule(lambda x: x + 3, ["x"], ["x"])
            seq[index] = replacement
            assert seq[index] is replacement
            assert len(seq) == 2
            expected = 8.0
        else:
            del seq[index]
            assert len(seq) == 1
            assert seq["second" if mapping is not None else 0] is second
            expected = 2.0
        result = seq(TensorDict(x=torch.tensor(1.0)))
        torch.testing.assert_close(result["x"], torch.tensor(expected))

    @pytest.mark.parametrize("mapping", [dict, None])
    def test_sequence_mutation_updates_keys(self, mapping):
        a = TensorDictModule(lambda x: x + 1, ["x"], ["y"])
        b = TensorDictModule(lambda y: y + 1, ["y"], ["z"])
        if mapping is None:
            seq = TensorDictSequential(a, b, inplace=False)
            first, second = 0, 1
        else:
            seq = TensorDictSequential(mapping(a=a, b=b), inplace=False)
            first, second = "a", "b"
        seq[second] = TensorDictModule(lambda y: y * 10, ["y"], ["u"])
        assert seq.in_keys == ["x"]
        assert seq.out_keys == ["y", "u"]
        result = seq(TensorDict(x=torch.tensor(1.0)))
        assert set(result.keys()) == {"y", "u"}
        torch.testing.assert_close(result["u"], torch.tensor(20.0))
        del seq[first]
        assert seq.in_keys == ["y"]
        assert seq.out_keys == ["u"]
        # a plain callable is wrapped, as in the constructor
        seq = TensorDictSequential(a, b)
        seq[1] = lambda td: td.set("w", td["y"] + 1)
        torch.testing.assert_close(
            seq(TensorDict(x=torch.tensor(1.0)))["w"], torch.tensor(3.0)
        )

    def test_sequence_mutation_keeps_selected_out_keys(self):
        a = TensorDictModule(lambda x: x + 1, ["x"], ["y"])
        b = TensorDictModule(lambda y: y + 1, ["y"], ["z"])
        seq = TensorDictSequential(a, b, selected_out_keys=["z"])
        with pytest.raises(ValueError, match="selected out_keys"):
            seq[1] = TensorDictModule(lambda y: y * 10, ["y"], ["u"])
        assert seq[1] is b
        assert seq.out_keys == ["z"]
        seq[0] = TensorDictModule(lambda x: x + 2, ["x"], ["y"])
        assert seq.out_keys == ["z"]
        result = seq(TensorDict(x=torch.tensor(1.0)))
        assert "y" not in result
        torch.testing.assert_close(result["z"], torch.tensor(4.0))
        seq.reset_out_keys()
        assert seq.out_keys == ["y", "z"]

    @pytest.mark.parametrize("how", ["select_out_keys", "selected_out_keys"])
    @pytest.mark.parametrize("operation", ["call", "replace", "delete"])
    def test_reset_out_keys_clears_selection(self, how, operation):
        # #3588: after reset_out_keys(), a sequence behaves as one that never
        # had a selection. It accepts an edit that removes a formerly selected
        # key, and returns every entry that its modules write.
        def make(reset):
            modules = (
                TensorDictModule(lambda x: x + 1, ["x"], ["y"]),
                TensorDictModule(lambda y: y + 1, ["y"], ["z"]),
                # a function declares no out_keys
                lambda td: td.set("w", td["y"] * 2),
            )
            if not reset:
                return TensorDictSequential(*modules)
            if how == "selected_out_keys":
                seq = TensorDictSequential(*modules, selected_out_keys=["z"])
            else:
                seq = TensorDictSequential(*modules).select_out_keys("z")
            assert seq.out_keys == ["z"]
            assert seq.reset_out_keys() is seq
            return seq

        seq, twin = make(True), make(False)
        for sequence in (seq, twin):
            if operation == "replace":
                sequence[1] = TensorDictModule(lambda y: y * 10, ["y"], ["u"])
            elif operation == "delete":
                del sequence[1]
        assert seq.in_keys == twin.in_keys
        assert seq.out_keys == seq.out_keys_source == twin.out_keys
        td = TensorDict(x=torch.tensor(1.0))
        result = seq(td)
        expected = twin(TensorDict(x=torch.tensor(1.0)))
        # the sequence writes into its input again, as its twin does
        assert result is td
        assert "w" in result
        assert list(result.keys()) == list(expected.keys())
        assert (result == expected).all()

    def test_prob_reset_out_keys_clears_selection(self):
        # #3588: ProbabilisticTensorDictSequential shares reset_out_keys.
        def make(reset):
            seq = ProbabilisticTensorDictSequential(
                TensorDictModule(
                    lambda x: (x, torch.ones_like(x)), ["x"], ["loc", "scale"]
                ),
                TensorDictModule(lambda loc: loc + 1, ["loc"], ["v"]),
                lambda td: td.set("w", td["loc"] * 2),
                ProbabilisticTensorDictModule(
                    in_keys=["loc", "scale"],
                    out_keys=["action"],
                    distribution_class=torch.distributions.Normal,
                ),
            )
            if reset:
                seq.select_out_keys("v", "action").reset_out_keys()
            return seq

        seq, twin = make(True), make(False)
        for delete in (False, True):
            if delete:
                del seq[1]
                del twin[1]
            assert seq.out_keys == seq.out_keys_source == twin.out_keys
            td = TensorDict(x=torch.ones(3), batch_size=[3])
            with set_interaction_type(InteractionType.DETERMINISTIC):
                result = seq(td)
                expected = twin(td.clone())
            assert result is td
            assert "w" in result
            assert list(result.keys()) == list(expected.keys())
            assert (result == expected).all()

    def test_selection_survives_other_calls(self):
        # #3588: only reset_out_keys() ends a selection. A sequence that has
        # one still refuses an edit that removes a selected key, and a
        # sequence that selects again after a reset has a selection again.
        a = TensorDictModule(lambda x: x + 1, ["x"], ["y"])
        b = TensorDictModule(lambda y: y + 1, ["y"], ["z"])
        message = re.escape(
            "The edit would remove the selected out_keys ['z']. Call "
            "reset_out_keys() before the edit, or select other keys."
        )
        for seq in (
            TensorDictSequential(a, b).select_out_keys("z"),
            TensorDictSequential(a, b, selected_out_keys=["z"]),
            TensorDictSequential(a, b)
            .select_out_keys("y")
            .reset_out_keys()
            .select_out_keys("z"),
        ):
            with pytest.raises(ValueError, match=message):
                del seq[1]
            with pytest.raises(ValueError, match=message):
                seq[1] = TensorDictModule(lambda y: y * 10, ["y"], ["u"])
            assert seq[1] is b
            assert seq.out_keys == ["z"]
            assert seq.out_keys_source == ["y", "z"]
            td = TensorDict(x=torch.tensor(1.0))
            result = seq(td)
            assert result is td
            assert list(result.keys()) == ["x", "z"]
            torch.testing.assert_close(result["z"], torch.tensor(3.0))

    @pytest.mark.parametrize("named", [True, False])
    def test_prob_sequence_mutation_rebuilds_det_part(self, named):
        def params(loc_shift):
            return TensorDictModule(
                lambda x: (x + loc_shift, torch.ones_like(x)),
                ["x"],
                ["loc", "scale"],
            )

        prob = ProbabilisticTensorDictModule(
            in_keys=["loc", "scale"],
            out_keys=["action"],
            distribution_class=torch.distributions.Normal,
        )
        if named:
            seq = ProbabilisticTensorDictSequential({"params": params(0), "prob": prob})
            index = "params"
        else:
            seq = ProbabilisticTensorDictSequential(params(0), prob)
            index = 0
        seq[index] = params(100)
        td = TensorDict(x=torch.ones(3), batch_size=[3])
        with set_interaction_type(InteractionType.DETERMINISTIC):
            torch.testing.assert_close(
                seq(td.clone())["action"], torch.full((3,), 101.0)
            )
        torch.testing.assert_close(
            seq.get_dist(td.clone()).mean, torch.full((3,), 101.0)
        )
        # the last module of a ProbabilisticTensorDictSequential stays probabilistic
        last = "prob" if named else 1
        with pytest.raises(TypeError, match="final module"):
            seq[last] = params(0)
        assert seq[last] is prob

    @pytest.mark.parametrize("mapping", [dict, OrderedDict])
    @pytest.mark.parametrize("key", ["x", ("nested", "x")])
    def test_named_sequence_shared_module(self, mapping, key):
        linear = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            linear.weight.fill_(2)
        shared = TensorDictModule(linear, in_keys=[key], out_keys=[key])
        seq = TensorDictSequential(
            mapping(
                first=shared,
                middle=TensorDictModule(lambda x: x + 1, [key], [key]),
                last=shared,
            )
        )
        x = torch.ones(1, requires_grad=True)
        result = seq(TensorDict({key: x}))[key]
        torch.testing.assert_close(result, torch.tensor([6.0]))
        result.sum().backward()
        torch.testing.assert_close(linear.weight.grad, torch.tensor([[5.0]]))
        torch.testing.assert_close(x.grad, torch.tensor([4.0]))

        selected = seq.select_subsequence(out_keys=[key])
        assert selected["first"] is selected["last"] is shared
        torch.testing.assert_close(
            selected(TensorDict({key: torch.ones(1)}))[key], torch.tensor([6.0])
        )

    def test_ordered_dict_select_subsequence(self):
        ordered_dict = OrderedDict(
            layer0=TensorDictModule(lambda x: x + 1, in_keys=["x"], out_keys=["y"]),
            layer1=TensorDictModule(lambda x: x - 1, in_keys=["y"], out_keys=["z"]),
            layer2=TensorDictModule(
                lambda x, y: x + y, in_keys=["x", "y"], out_keys=["a"]
            ),
        )
        seq = TensorDictSequential(ordered_dict)
        assert len(seq) == 3
        assert isinstance(seq.module, nn.ModuleDict)
        seq_select = seq.select_subsequence(out_keys=["a"])
        assert len(seq_select) == 2
        assert isinstance(seq_select.module, nn.ModuleDict)
        assert list(seq_select.module) == ["layer0", "layer2"]

    @pytest.mark.parametrize("mapping", [dict, OrderedDict])
    @pytest.mark.parametrize("in_keys", [None, ["y"]])
    def test_named_nested_select_subsequence(self, mapping, in_keys):
        first = TensorDictModule(lambda x: x + 1, ["x"], ["y"])
        second = TensorDictModule(lambda y: y + 2, ["y"], ["z"])
        unused = TensorDictModule(lambda y: y + 3, ["y"], ["unused"])
        nested = TensorDictSequential(first, second, unused)
        last = TensorDictModule(lambda z: z * 2, ["z"], ["out"])
        seq = TensorDictSequential(
            mapping(
                discarded=TensorDictModule(lambda x: x - 1, ["x"], ["discarded"]),
                nested=nested,
                last=last,
            )
        )

        selected = seq.select_subsequence(in_keys=in_keys, out_keys=["out"])
        assert list(selected.module) == ["nested", "last"]
        assert selected["last"] is last
        assert selected["nested"][-1] is second
        assert len(selected["nested"]) == (2 if in_keys is None else 1)
        assert len(nested) == 3
        assert len(seq) == 3
        td = TensorDict(x=torch.tensor(0.0), y=torch.tensor(1.0))
        torch.testing.assert_close(selected(td)["out"], torch.tensor(6.0))

    @pytest.mark.parametrize("named", [False, True])
    def test_select_subsequence_keeps_options(self, named):
        first = TensorDictModule(lambda a: a + 1, ["a"], ["b"])
        second = TensorDictModule(lambda x: x + 1, ["x"], ["y"])
        modules = {"first": first, "second": second} if named else [first, second]
        seq = TensorDictSequential(modules, partial_tolerant=True, inplace=False)
        subsequences = [seq.select_subsequence(out_keys=["b", "y"])]
        # A nested sequence keeps its own options.
        outer = TensorDictSequential(seq, TensorDictModule(lambda b: b, ["b"], ["c"]))
        subsequences.append(outer.select_subsequence(out_keys=["c"])[0])
        if not named:
            subsequences.append(seq[:])
        for sub in subsequences:
            assert sub.partial_tolerant is True
            assert sub.inplace is False
            td = TensorDict(a=torch.zeros(2), batch_size=[2])  # no "x"
            out = sub(td)
            assert out is not td
            assert set(out.keys()) == {"b"}
            assert set(td.keys()) == {"a"}

    def test_ordered_dict_select_outkeys(self):
        ordered_dict = OrderedDict(
            layer0=TensorDictModule(
                lambda x: x + 1, in_keys=["x"], out_keys=["intermediate"]
            ),
            layer1=TensorDictModule(
                lambda x: x - 1, in_keys=["intermediate"], out_keys=["z"]
            ),
            layer2=TensorDictModule(
                lambda x, y: x + y, in_keys=["x", "z"], out_keys=["a"]
            ),
        )
        seq = TensorDictSequential(ordered_dict)
        assert len(seq) == 3
        assert isinstance(seq.module, nn.ModuleDict)
        seq.select_out_keys("z", "a")
        td = seq(TensorDict(x=0))
        assert "intermediate" not in td
        assert "z" in td
        assert "a" in td

    @pytest.mark.parametrize("args", [True, False])
    def test_input_keys(self, args):
        module0 = TensorDictModule(lambda x: x + 0, in_keys=["input"], out_keys=["1"])
        if args:
            args = ["1"]
            kwargs = {}
        else:
            args = []
            kwargs = {"1": "a", ("2", "smth"): "b", ("3", ("other", ("thing",))): "c"}

        def fn(a, b=None, *, c=None):
            if "c" in kwargs.values():
                assert c is not None
            if "b" in kwargs.values():
                assert b is not None
            return a + 1

        if kwargs:
            module1 = TensorDictModule(
                fn, in_keys=kwargs, out_keys=["a"], out_to_in_map=False
            )
            td = TensorDict(
                {
                    "input": torch.ones(1),
                    ("2", "smth"): torch.ones(2),
                    ("3", ("other", ("thing",))): torch.ones(3),
                },
                [],
            )
        else:
            module1 = TensorDictModule(fn, in_keys=args, out_keys=["a"])
            td = TensorDict({"input": torch.ones(1)}, [])
        module = TensorDictSequential(module0, module1)
        assert (module(td)["a"] == 2).all()

    def test_tdseq_tdoutput(self):
        mod = TensorDictSequential(
            TensorDictModule(lambda x: x + 2, in_keys=["a"], out_keys=["c"]),
            TensorDictModule(lambda x: (x + 2, x), in_keys=["b"], out_keys=["d", "e"]),
        )
        inp = TensorDict({"a": 0, "b": 1})
        inp_clone = inp.clone()
        out = TensorDict()
        out2 = mod(inp, tensordict_out=out)
        assert out is out2
        assert set(out.keys()) == set(mod.out_keys)
        assert set(inp.keys()) == set(inp_clone.keys())
        mod.select_out_keys("d")
        out = TensorDict()
        out2 = mod(inp, tensordict_out=out)
        assert out is out2
        assert set(out.keys()) == set(mod.out_keys) == {"d"}
        assert set(inp.keys()) == set(inp_clone.keys())

    def test_key_exclusion(self):
        module1 = TensorDictModule(
            nn.Linear(3, 4), in_keys=["key1", "key2"], out_keys=["foo1"]
        )
        module2 = TensorDictModule(
            nn.Linear(3, 4), in_keys=["key1", "key3"], out_keys=["key1"]
        )
        module3 = TensorDictModule(
            nn.Linear(3, 4), in_keys=["foo1", "key3"], out_keys=["key2"]
        )
        seq = TensorDictSequential(module1, module2, module3)
        assert set(seq.in_keys) == set(unravel_key_list(("key1", "key2", "key3")))
        assert set(seq.out_keys) == set(unravel_key_list(("foo1", "key1", "key2")))

    def test_key_exclusion_constructor(self):
        module1 = TensorDictModule(
            nn.Linear(3, 4), in_keys=["key1", "key2"], out_keys=["foo1"]
        )
        module2 = TensorDictModule(
            nn.Linear(3, 4), in_keys=["key1", "key3"], out_keys=["key1"]
        )
        module3 = TensorDictModule(
            nn.Linear(3, 4), in_keys=["foo1", "key3"], out_keys=["key2"]
        )
        seq = TensorDictSequential(
            module1, module2, module3, selected_out_keys=["key2"]
        )
        assert set(seq.in_keys) == set(unravel_key_list(("key1", "key2", "key3")))
        assert seq.out_keys == ["key2"]
        assert seq.out_keys_source == ["foo1", "key1", "key2"]

    def test_out_keys_setter(self):
        module = TensorDictModule(
            lambda x: (x, x + 1), in_keys=["in"], out_keys=["out1", "out2"]
        )
        seq = TensorDictSequential(module)
        module.out_keys = ["new_out1", "new_out2"]
        seq.out_keys = module.out_keys

        seq.select_out_keys("new_out2").reset_out_keys()

        assert seq.out_keys == seq.out_keys_source == ["new_out1", "new_out2"]
        out1, out2 = seq(torch.zeros(()))
        torch.testing.assert_close(out2, out1 + 1)

    def test_key_exclusion_constructor_exec(self):
        module1 = TensorDictModule(
            lambda x, y: x + y, in_keys=["key1", "key2"], out_keys=["foo1"]
        )
        module2 = TensorDictModule(
            lambda x, y: x + y, in_keys=["key1", "key3"], out_keys=["key1"]
        )
        module3 = TensorDictModule(
            lambda x, y: x + y, in_keys=["foo1", "key3"], out_keys=["key2"]
        )
        seq = TensorDictSequential(
            module1, module2, module3, selected_out_keys=["key2"]
        )
        assert set(seq.in_keys) == set(unravel_key_list(("key1", "key2", "key3")))
        assert seq.out_keys == ["key2"]
        td = TensorDict(key1=0, key2=0, key3=1)
        out = seq(td)
        assert out is td
        assert "key1" in out
        assert "key2" in out
        assert "key3" in out
        assert "foo1" not in out
        assert out["key2"] == 1

    def test_prob_key_exclusion_constructor(self):
        module1 = TensorDictModule(
            nn.Linear(3, 4), in_keys=["key1", "key2"], out_keys=["foo1"]
        )
        module2 = TensorDictModule(
            nn.Linear(3, 4), in_keys=["key1", "key3"], out_keys=["key1"]
        )
        prob_module = ProbabilisticTensorDictModule(
            in_keys=["foo1", "key3"],
            out_keys=["key2"],
            distribution_class=Normal,
        )
        seq = TensorDictSequential(
            module1, module2, prob_module, selected_out_keys=["key2"]
        )
        assert set(seq.in_keys) == set(unravel_key_list(("key1", "key2", "key3")))
        assert seq.out_keys == ["key2"]

    def test_prob_key_exclusion_constructor_exec(self):
        module1 = TensorDictModule(
            lambda x, y: x + y, in_keys=["key1", "key2"], out_keys=["foo1"]
        )
        module2 = TensorDictModule(
            lambda x, y: x + y, in_keys=["key1", "key3"], out_keys=["key1"]
        )
        prob_module = ProbabilisticTensorDictModule(
            in_keys={"loc": "foo1", "scale": "key3"},
            out_keys=["key2"],
            distribution_class=Normal,
        )
        seq = ProbabilisticTensorDictSequential(
            module1, module2, prob_module, selected_out_keys=["key2"]
        )
        assert set(seq.in_keys) == set(unravel_key_list(("key1", "key2", "key3")))
        assert seq.out_keys == ["key2"]
        td = TensorDict(key1=0, key2=0, key3=1)
        out = seq(td)
        assert out is td
        assert "key1" in out
        assert "key2" in out
        assert "key3" in out
        assert "foo1" not in out

    def test_prob_seq_get_dist_params_return_hint(self):
        # get_dist_params returns the tensordict, not a (distribution, td) tuple
        hints = typing.get_type_hints(ProbabilisticTensorDictSequential.get_dist_params)
        assert hints["return"] is TensorDictBase

    def test_prob_seq_no_prob_modules(self):
        """Test ProbabilisticTensorDictSequential with no probabilistic modules.

        When no probabilistic modules are passed, it should initialize as a regular
        TensorDictSequential and still work correctly, including with selected_out_keys.
        """
        module1 = TensorDictModule(
            lambda x, y: x + y, in_keys=["key1", "key2"], out_keys=["foo1"]
        )
        module2 = TensorDictModule(
            lambda x, y: x + y, in_keys=["foo1", "key3"], out_keys=["result"]
        )
        # No probabilistic modules - should still work
        seq = ProbabilisticTensorDictSequential(module1, module2)
        assert set(seq.in_keys) == {"key1", "key2", "key3"}
        assert set(seq.out_keys) == {"foo1", "result"}

        # Verify internal attributes are set correctly for no-prob-modules case
        assert seq._requires_sample is False
        assert seq._det_part is None
        assert seq.return_composite is True

        td = TensorDict(key1=1, key2=2, key3=3)
        out = seq(td)
        assert out is td
        assert out["foo1"] == 3  # 1 + 2
        assert out["result"] == 6  # 3 + 3

    def test_prob_seq_no_prob_modules_selected_out_keys(self):
        """Test ProbabilisticTensorDictSequential with no prob modules and selected_out_keys."""
        module1 = TensorDictModule(
            lambda x, y: x + y, in_keys=["key1", "key2"], out_keys=["foo1"]
        )
        module2 = TensorDictModule(
            lambda x, y: x + y, in_keys=["foo1", "key3"], out_keys=["result"]
        )
        # No probabilistic modules, but with selected_out_keys
        seq = ProbabilisticTensorDictSequential(
            module1, module2, selected_out_keys=["result"]
        )
        assert set(seq.in_keys) == {"key1", "key2", "key3"}
        assert seq.out_keys == ["result"]

        td = TensorDict(key1=1, key2=2, key3=3)
        out = seq(td)
        assert out is td
        assert "foo1" not in out  # Should be excluded
        assert out["result"] == 6  # 3 + 3

    def test_prob_seq_subclass_without_selected_out_keys_arg(self):
        """Non-regression test: subclasses with MRO that doesn't support selected_out_keys.

        This mimics scenarios like TorchRL's SafeProbabilisticTensorDictSequential where
        an intermediate class in the MRO doesn't accept selected_out_keys.
        """

        class IntermediateSequential(TensorDictSequential):
            """A sequential that doesn't accept selected_out_keys in __init__."""

            def __init__(self, *modules, partial_tolerant=False, inplace=None):
                super().__init__(
                    *modules, partial_tolerant=partial_tolerant, inplace=inplace
                )

        class CustomProbabilisticSequential(
            ProbabilisticTensorDictSequential, IntermediateSequential
        ):
            """Subclass with IntermediateSequential in MRO."""

            def __init__(self, *modules, partial_tolerant=False):
                # This mirrors TorchRL's SafeProbabilisticTensorDictSequential pattern
                super().__init__(*modules, partial_tolerant=partial_tolerant)

        # Test with probabilistic modules - should not raise
        module1 = TensorDictModule(
            lambda x, y: x + y, in_keys=["key1", "key2"], out_keys=["foo1"]
        )
        prob_module = ProbabilisticTensorDictModule(
            in_keys={"loc": "foo1", "scale": "key3"},
            out_keys=["sample"],
            distribution_class=Normal,
        )
        seq = CustomProbabilisticSequential(module1, prob_module)
        td = TensorDict(key1=0, key2=0, key3=1)
        out = seq(td)
        assert "sample" in out

        # Test without probabilistic modules - should also not raise
        module2 = TensorDictModule(
            lambda x, y: x + y, in_keys=["foo1", "key3"], out_keys=["result"]
        )
        seq2 = CustomProbabilisticSequential(module1, module2)
        td2 = TensorDict(key1=1, key2=2, key3=3)
        out2 = seq2(td2)
        assert out2["result"] == 6

    @pytest.mark.parametrize("lazy", [True, False])
    def test_stateful(self, lazy):
        torch.manual_seed(0)
        param_multiplier = 1
        if lazy:
            net1 = nn.LazyLinear(4)
            dummy_net = nn.LazyLinear(4)
            net2 = nn.LazyLinear(4 * param_multiplier)
        else:
            net1 = nn.Linear(3, 4)
            dummy_net = nn.Linear(4, 4)
            net2 = nn.Linear(4, 4 * param_multiplier)

        kwargs = {}
        tdmodule1 = TensorDictModule(net1, in_keys=["in"], out_keys=["hidden"])
        dummy_tdmodule = TensorDictModule(
            dummy_net, in_keys=["hidden"], out_keys=["hidden"]
        )
        tdmodule2 = TensorDictModule(
            module=net2,
            in_keys=["hidden"],
            out_keys=["out"],
            **kwargs,
        )
        tdmodule = TensorDictSequential(tdmodule1, dummy_tdmodule, tdmodule2)

        assert hasattr(tdmodule, "__setitem__")
        assert len(tdmodule) == 3
        tdmodule[1] = tdmodule2
        assert len(tdmodule) == 3

        assert hasattr(tdmodule, "__delitem__")
        assert len(tdmodule) == 3
        del tdmodule[2]
        assert len(tdmodule) == 2

        assert hasattr(tdmodule, "__getitem__")
        assert tdmodule[0] is tdmodule1
        assert tdmodule[1] is tdmodule2

        td = TensorDict({"in": torch.randn(3, 3)}, [3])
        tdmodule(td)
        assert td.shape == torch.Size([3])
        assert td.get("out").shape == torch.Size([3, 4])

    @pytest.mark.parametrize("lazy", [True, False])
    def test_stateful_probabilistic_deprec(self, lazy):
        torch.manual_seed(0)
        param_multiplier = 2
        if lazy:
            net1 = nn.LazyLinear(4)
            dummy_net = nn.LazyLinear(4)
            net2 = nn.LazyLinear(4 * param_multiplier)
        else:
            net1 = nn.Linear(3, 4)
            dummy_net = nn.Linear(4, 4)
            net2 = nn.Linear(4, 4 * param_multiplier)
        net2 = nn.Sequential(net2, NormalParamExtractor())

        kwargs = {"distribution_class": Normal}
        tdmodule1 = TensorDictModule(net1, in_keys=["in"], out_keys=["hidden"])
        dummy_tdmodule = TensorDictModule(
            dummy_net, in_keys=["hidden"], out_keys=["hidden"]
        )
        tdmodule2 = TensorDictModule(
            net2, in_keys=["hidden"], out_keys=["loc", "scale"]
        )

        prob_module = ProbabilisticTensorDictModule(
            in_keys=["loc", "scale"], out_keys=["out"], **kwargs
        )
        tdmodule = ProbabilisticTensorDictSequential(
            tdmodule1, dummy_tdmodule, tdmodule2, prob_module
        )
        assert tdmodule.default_interaction_type is not None

        assert hasattr(tdmodule, "__setitem__")
        assert len(tdmodule) == 4
        tdmodule[1] = tdmodule2
        tdmodule[2] = prob_module
        assert len(tdmodule) == 4

        assert hasattr(tdmodule, "__delitem__")
        assert len(tdmodule) == 4
        del tdmodule[3]
        assert len(tdmodule) == 3

        assert hasattr(tdmodule, "__getitem__")
        assert tdmodule[0] is tdmodule1
        assert tdmodule[1] is tdmodule2
        assert tdmodule[2] is prob_module

        td = TensorDict({"in": torch.randn(3, 3)}, [3])
        tdmodule(td)
        assert td.shape == torch.Size([3])
        assert td.get("out").shape == torch.Size([3, 4])

        dist = tdmodule.get_dist(td)
        assert dist.rsample().shape[: td.ndimension()] == td.shape

    @pytest.mark.parametrize("return_log_prob", [True, False])
    @pytest.mark.parametrize("td_out", [True, False])
    @set_composite_lp_aggregate(False)
    def test_probtdseq(self, return_log_prob, td_out):
        mod = ProbabilisticTensorDictSequential(
            TensorDictModule(lambda x: x + 2, in_keys=["a"], out_keys=["c"]),
            TensorDictModule(lambda x: (x + 2, x), in_keys=["b"], out_keys=["d", "e"]),
            ProbabilisticTensorDictModule(
                in_keys={"loc": "d", "scale": "e"},
                out_keys=["f"],
                distribution_class=Normal,
                return_log_prob=return_log_prob,
                default_interaction_type="random",
            ),
        )
        assert mod.default_interaction_type is not None
        inp = TensorDict({"a": 0.0, "b": 1.0})
        inp_clone = inp.clone()
        if td_out:
            out = TensorDict()
        else:
            out = None
        out2 = mod(inp, tensordict_out=out)
        assert not mod._select_before_return
        if td_out:
            assert out is out2
        else:
            assert out2 is inp
        assert set(out2.keys()) - {"a", "b"} == set(mod.out_keys), (
            td_out,
            return_log_prob,
        )

        inp = inp_clone.clone()
        mod.select_out_keys("f")
        if td_out:
            out = TensorDict()
        else:
            out = None
        out2 = mod(inp, tensordict_out=out)
        assert mod._select_before_return
        if td_out:
            assert out is out2
        else:
            assert out2 is inp
        expected = {"f"}
        if td_out:
            assert set(out2.keys()) == set(mod.out_keys) == expected
        else:
            assert (
                set(out2.keys()) - set(inp_clone.keys())
                == set(mod.out_keys)
                == expected
            )

    @pytest.mark.parametrize("aggregate_probabilities", [None, False, True])
    @pytest.mark.parametrize("inplace", [None, False, True])
    @pytest.mark.parametrize("include_sum", [None, False, True])
    def test_probtdseq_multdist(self, include_sum, aggregate_probabilities, inplace):
        tdm0 = TensorDictModule(torch.nn.Linear(3, 4), in_keys=["x"], out_keys=["loc"])
        tdm1 = ProbabilisticTensorDictModule(
            in_keys=["loc"],
            out_keys=["y"],
            distribution_class=torch.distributions.Normal,
            distribution_kwargs={"scale": 1},
            default_interaction_type="random",
        )
        tdm2 = TensorDictModule(torch.nn.Linear(4, 5), in_keys=["y"], out_keys=["loc2"])
        tdm3 = ProbabilisticTensorDictModule(
            in_keys={"loc": "loc2"},
            out_keys=["z"],
            distribution_class=torch.distributions.Normal,
            distribution_kwargs={"scale": 1},
            default_interaction_type="random",
        )

        tdm = ProbabilisticTensorDictSequential(
            tdm0,
            tdm1,
            tdm2,
            tdm3,
            return_composite=True,
        )
        assert tdm.default_interaction_type is not None
        dist: CompositeDistribution = tdm.get_dist(TensorDict(x=torch.randn(10, 3)))
        s = dist.sample()
        assert isinstance(dist, CompositeDistribution)
        assert isinstance(dist.log_prob(s), TensorDict)

        v = tdm(TensorDict(x=torch.randn(10, 3)))
        assert set(v.keys()) == {"x", "loc", "y", "loc2", "z"}
        assert isinstance(tdm.log_prob(v), TensorDict)

    @set_composite_lp_aggregate(False)
    def test_probtdseq_intermediate_dist(self):
        tdm0 = TensorDictModule(torch.nn.Linear(3, 4), in_keys=["x"], out_keys=["loc"])
        tdm1 = ProbabilisticTensorDictModule(
            in_keys=["loc"],
            out_keys=["y"],
            distribution_class=torch.distributions.Normal,
            distribution_kwargs={"scale": 1},
            default_interaction_type="random",
        )
        tdm2 = TensorDictModule(torch.nn.Linear(4, 5), in_keys=["y"], out_keys=["loc2"])
        tdm = ProbabilisticTensorDictSequential(
            tdm0,
            tdm1,
            tdm2,
            return_composite=True,
        )
        assert tdm.default_interaction_type is not None
        dist: CompositeDistribution = tdm.get_dist(TensorDict(x=torch.randn(10, 3)))
        assert isinstance(dist, CompositeDistribution)

        s = dist.sample()
        assert isinstance(dist.log_prob(s), TensorDict)

        v = tdm(TensorDict(x=torch.randn(10, 3)))
        assert set(v.keys()) == {"x", "loc", "y", "loc2"}
        assert isinstance(tdm.log_prob(v), TensorDict)

    @pytest.mark.parametrize("nested_last", [True, False])
    @set_composite_lp_aggregate(False)
    def test_probtdseq_nested_seq_dist(self, nested_last):
        # A nested ProbabilisticTensorDictSequential adds its distribution to the
        # CompositeDistribution under its sample key, here "sample0".
        inner = ProbabilisticTensorDictSequential(
            TensorDictModule(lambda x: x + 1, in_keys=["x"], out_keys=["loc0"]),
            ProbabilisticTensorDictModule(
                in_keys={"loc": "loc0"},
                out_keys=["sample0"],
                distribution_class=Normal,
                distribution_kwargs={"scale": 1.0},
            ),
        )
        prob1 = ProbabilisticTensorDictModule(
            in_keys={"loc": "loc1"},
            out_keys=["sample1"],
            distribution_class=Normal,
            distribution_kwargs={"scale": 1.0},
        )
        if nested_last:
            loc1 = TensorDictModule(lambda x: x - 1, in_keys=["x"], out_keys=["loc1"])
            modules = [loc1, prob1, inner]
        else:
            loc1 = TensorDictModule(
                lambda s: s + 1, in_keys=["sample0"], out_keys=["loc1"]
            )
            modules = [inner, loc1, prob1]
        seq = ProbabilisticTensorDictSequential(*modules, return_composite=True)
        td = TensorDict(x=torch.randn(3), batch_size=[3])

        dist = seq.get_dist(td)
        assert set(dist) == {"sample0", "sample1"}
        if not nested_last:
            # loc1 is computed from the deterministic sample0, the mean x + 1
            torch.testing.assert_close(dist["sample1"].loc, td["x"] + 2)

        with set_interaction_type("random"):
            out = seq(td.copy())
        lp = seq.log_prob(out)
        assert set(lp.keys()) == {"sample0_log_prob", "sample1_log_prob"}
        torch.testing.assert_close(
            lp["sample0_log_prob"], Normal(out["loc0"], 1.0).log_prob(out["sample0"])
        )

    @pytest.mark.parametrize(
        "build", ["nested", "nested_twice", "set_item", "raw_input"]
    )
    def test_probtdseq_nested_last_get_dist_runs_its_modules(self, build):
        # get_dist and log_prob run the modules of a nested sequence in the
        # last position, instead of reading the parameters stored in the input.
        net = nn.Linear(1, 1, bias=False)

        def prob():
            return ProbabilisticTensorDictModule(
                ["loc"],
                ["action"],
                distribution_class=Normal,
                distribution_kwargs={"scale": 1.0},
            )

        # raw_input: the nested module reads a key of the input, not of pre
        in_key = "x" if build == "raw_input" else "obs"
        actor = ProbabilisticTensorDictSequential(
            TensorDictModule(net, [in_key], ["loc"]), prob()
        )
        if build == "nested_twice":
            actor = ProbabilisticTensorDictSequential(actor)
        pre = TensorDictModule(lambda x: x, ["x"], ["obs"])
        if build == "set_item":
            policy = ProbabilisticTensorDictSequential(pre, prob())
            policy[1] = actor
        else:
            policy = ProbabilisticTensorDictSequential(pre, actor)
        nn.init.constant_(net.weight, 1.0)
        data = policy(TensorDict(x=torch.ones(1, 1), batch_size=[1]))
        nn.init.constant_(net.weight, 3.0)
        expected = Normal(3.0, 1.0).log_prob(torch.ones(1, 1))
        torch.testing.assert_close(policy.log_prob(data.copy()), expected)
        torch.testing.assert_close(policy.get_dist(data.copy()).loc, 3 * data["x"])
        out = TensorDict(batch_size=[1])
        torch.testing.assert_close(policy.log_prob(data.copy(), out), expected)
        fresh = TensorDict(x=torch.ones(1, 1), batch_size=[1])
        torch.testing.assert_close(policy.get_dist(fresh).loc, 3 * fresh["x"])
        # With tensordict_out, get_dist builds the distribution from it, which
        # lacks the input keys and the parameters, as before
        with pytest.raises(ValueError):
            policy.get_dist(fresh, TensorDict(batch_size=[1]))

    @staticmethod
    def _nested_last_policy(net, outer_cls=None, inner_cls=None):
        actor = (inner_cls or ProbabilisticTensorDictSequential)(
            TensorDictModule(net, ["obs"], ["loc"]),
            ProbabilisticTensorDictModule(
                ["loc"],
                ["action"],
                distribution_class=Normal,
                distribution_kwargs={"scale": 1.0},
            ),
        )
        pre = TensorDictModule(lambda x: x, ["x"], ["obs"])
        return (outer_cls or ProbabilisticTensorDictSequential)(pre, actor)

    @staticmethod
    def _stale_input():
        # the parameters that a rollout stored, while the network now gives 3
        return TensorDict(
            x=torch.ones(2, 1),
            loc=torch.ones(2, 1),
            action=torch.ones(2, 1),
            batch_size=[2],
        )

    @pytest.mark.parametrize(
        "override",
        [
            "outer_get_dist_params",
            "outer_build_dist_from_params",
            "outer_last_module",
            "inner_get_dist",
            "inner_get_dist_params",
            "inner_build_dist_from_params",
        ],
    )
    def test_probtdseq_nested_last_get_dist_keeps_overrides(self, override):
        # With an override of a method that get_dist relies on, get_dist stays
        # get_dist_params followed by build_dist_from_params, and calls it
        def shift(dist):
            return Normal(dist.loc + 100, dist.scale)

        class Seq(ProbabilisticTensorDictSequential):
            if override.endswith("get_dist_params"):

                def get_dist_params(self, tensordict, *args, **kwargs):
                    out = super().get_dist_params(tensordict, *args, **kwargs)
                    if "loc" in out.keys():
                        out["loc"] = out["loc"] + 100
                    return out

            elif override.endswith("build_dist_from_params"):

                def build_dist_from_params(self, tensordict):
                    return shift(super().build_dist_from_params(tensordict))

            elif override == "inner_get_dist":

                def get_dist(self, tensordict, *args, **kwargs):
                    return shift(super().get_dist(tensordict, *args, **kwargs))

            else:

                @property
                def _last_module(self):
                    return super()._last_module

        net = nn.Linear(1, 1, bias=False)
        nn.init.constant_(net.weight, 3.0)
        outer = override.startswith("outer")
        policy = self._nested_last_policy(
            net, outer_cls=Seq if outer else None, inner_cls=None if outer else Seq
        )
        data = self._stale_input()
        expected = policy.build_dist_from_params(policy.get_dist_params(data.copy()))
        torch.testing.assert_close(policy.get_dist(data.copy()).loc, expected.loc)

    @pytest.mark.parametrize("pattern", ["flat", "nested", "head_in_model"])
    def test_probtdseq_get_dist_runs_each_module_once(self, pattern):
        # A network runs once per get_dist or log_prob call. With the head
        # inside the model, as in PPO's ProbabilisticTensorDictSequential(model,
        # actor_head), the model already runs the head.
        calls = []

        class Net(nn.Linear):
            def forward(self, x):
                calls.append(1)
                return super().forward(x)

        net = Net(1, 1, bias=False)
        nn.init.constant_(net.weight, 3.0)
        head = TensorDictModule(net, ["obs"], ["loc"])
        prob = ProbabilisticTensorDictModule(
            ["loc"],
            ["action"],
            distribution_class=Normal,
            distribution_kwargs={"scale": 1.0},
        )
        pre = TensorDictModule(lambda x: x, ["x"], ["obs"])
        if pattern == "flat":
            policy = ProbabilisticTensorDictSequential(pre, head, prob)
        else:
            actor = ProbabilisticTensorDictSequential(head, prob)
            model = (
                TensorDictSequential(pre, actor) if pattern == "head_in_model" else pre
            )
            policy = ProbabilisticTensorDictSequential(model, actor)
        data = self._stale_input()
        for call in (
            lambda: policy.get_dist(data.copy()).loc,
            lambda: policy.log_prob(data.copy()),
            lambda: policy.log_prob(data.copy(), TensorDict(batch_size=[2])),
        ):
            calls.clear()
            call()
            assert len(calls) == 1
        torch.testing.assert_close(policy.get_dist(data.copy()).loc, 3 * data["x"])

    @pytest.mark.parametrize("weight", [1.0, 3.0], ids=["same", "changed"])
    @pytest.mark.parametrize("method", ["get_dist", "log_prob"])
    def test_probtdseq_nested_last_compiled(self, method, weight):
        # #4307: compiled get_dist and log_prob read the parameters stored in the
        # input, with the old weights and without a gradient for the network
        net = nn.Linear(1, 1, bias=False)
        nn.init.constant_(net.weight, weight)
        policy = self._nested_last_policy(net)

        def call(data):
            out = getattr(policy, method)(data)
            return out.loc if method == "get_dist" else out

        torch._dynamo.reset()
        results = []
        for fn in (call, torch.compile(call, backend="eager", fullgraph=True)):
            data = self._stale_input()
            out = fn(data)
            (grad,) = torch.autograd.grad(out.sum(), net.weight)
            results.append((out, grad, data.detach().to_dict()))
            torch.testing.assert_close(data["loc"], weight * data["x"])
        torch.testing.assert_close(results[1], results[0])

    @pytest.mark.parametrize(
        "override",
        [
            "outer.get_dist_params",
            "outer.build_dist_from_params",
            "outer._last_module",
            "inner.get_dist",
            "inner.get_dist_params",
            "inner.build_dist_from_params",
        ],
    )
    def test_probtdseq_nested_last_compiled_keeps_overrides(self, override):
        # #4307: with an override of a method that get_dist relies on, compiled
        # get_dist stays get_dist_params followed by build_dist_from_params
        position, name = override.split(".")

        def method(self, tensordict, *args, **kwargs):
            base = getattr(ProbabilisticTensorDictSequential, name)
            out = base(self, tensordict, *args, **kwargs)
            if name != "get_dist_params":
                return Normal(out.loc + 100, out.scale)
            if "loc" in out.keys():
                out["loc"] = out["loc"] + 100
            return out

        if name == "_last_module":
            method = property(lambda self: self.module[-1])
        cls = type("Seq", (ProbabilisticTensorDictSequential,), {name: method})
        net = nn.Linear(1, 1, bias=False)
        nn.init.constant_(net.weight, 3.0)
        policy = self._nested_last_policy(net, **{f"{position}_cls": cls})

        def call(data):
            return policy.get_dist(data.copy()).loc, policy.log_prob(data.copy())

        torch._dynamo.reset()
        compiled = torch.compile(call, backend="eager", fullgraph=True)
        data = self._stale_input()
        dist = policy.build_dist_from_params(policy.get_dist_params(data.copy()))
        expected = dist.loc, dist.log_prob(data["action"])
        torch.testing.assert_close(compiled(data), expected)

    def test_probtdseq_nested_last_compiled_locked_input(self):
        # #4307: compiled code writes the output of the nested network into the
        # input too, so it raises for a locked input as eager code does, and
        # to_tensordict() makes an input that it can write to
        net = nn.Linear(1, 1, bias=False)
        nn.init.constant_(net.weight, 3.0)
        policy = ProbabilisticTensorDictSequential(self._nested_last_policy(net)[1])
        data = self._stale_input().set("obs", torch.ones(2, 1)).lock_()
        torch._dynamo.reset()
        for call in (policy.log_prob, torch.compile(policy.log_prob, backend="eager")):
            result = call(data.to_tensordict())
            torch.testing.assert_close(result, Normal(3.0, 1.0).log_prob(data["x"]))
            (grad,) = torch.autograd.grad(result.sum(), net.weight)
            assert grad.item() == -4.0
            with (
                torch.no_grad(),
                pytest.raises(RuntimeError, match="Cannot modify locked"),
            ):
                call(data)
        assert (data["loc"] == 1).all()

    @pytest.mark.parametrize("pattern", ["flat", "nested", "head_in_model"])
    def test_probtdseq_compiled_runs_each_module_once(self, pattern):
        # #4307: compiled code runs the network of a nested last sequence once per
        # call, and not again where the model before it holds that sequence
        calls = []

        def net(obs):
            calls.append(1)
            return 3 * obs

        pre = TensorDictModule(lambda x: x, ["x"], ["obs"])
        actor = self._nested_last_policy(net)[1]
        modules = {
            "flat": (pre, *actor.module),
            "nested": (pre, actor),
            "head_in_model": (TensorDictSequential(pre, actor), actor),
        }[pattern]
        policy = ProbabilisticTensorDictSequential(*modules)
        torch._dynamo.reset()
        for method in (policy.get_dist, policy.log_prob):
            calls.clear()
            torch.compile(method, backend="eager")(self._stale_input())
            assert len(calls) == 1

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("lazy", [False, True])
    @pytest.mark.parametrize("interaction", [None, "random"])
    @set_composite_lp_aggregate(False)
    def test_probtdseq_log_prob_stored_samples(self, nested, lazy, interaction):
        # #3447: log_prob conditions the later heads on the samples stored in
        # its input, not on values drawn again. It still draws as get_dist
        # does, so the random stream is the same as before.
        torch.manual_seed(0)
        head1 = ProbabilisticTensorDictModule(
            ["loc", "scale"], ["cont"], distribution_class=Normal
        )
        if nested:
            to_loc2 = TensorDictModule(nn.Linear(1, 1), ["cont"], ["loc2"])
            head1b = ProbabilisticTensorDictModule(
                {"loc": "loc2", "scale": "scale"}, ["cont2"], distribution_class=Normal
            )
            prefix = [
                ProbabilisticTensorDictSequential(
                    head1, to_loc2, head1b, return_composite=True
                )
            ]
            last_cont = "cont2"
        else:
            prefix = [head1]
            last_cont = "cont"
        to_logits = TensorDictModule(nn.Linear(1, 3), [last_cont], ["logits"])
        head2 = ProbabilisticTensorDictModule(
            ["logits"], ["disc"], distribution_class=Categorical
        )
        seq = ProbabilisticTensorDictSequential(
            *prefix, to_logits, head2, return_composite=True
        )
        td = TensorDict(loc=torch.zeros(4, 1), scale=torch.ones(4, 1), batch_size=[4])
        with set_interaction_type("random"):
            data = seq(td)
        if lazy:
            data = lazy_stack(list(data.unbind(0)))

        with torch.no_grad():
            expected = {
                "cont_log_prob": Normal(data["loc"], data["scale"]).log_prob(
                    data["cont"]
                ),
                "disc_log_prob": Categorical(
                    logits=to_logits.module(data[last_cont])
                ).log_prob(data["disc"]),
            }
            if nested:
                expected["cont2_log_prob"] = Normal(
                    to_loc2.module(data["cont"]), data["scale"]
                ).log_prob(data["cont2"])
            with set_interaction_type(interaction):
                torch.manual_seed(1)
                seq.get_dist(data)
                rng_expected = torch.get_rng_state()
                torch.manual_seed(1)
                lp = seq.log_prob(data)
                rng = torch.get_rng_state()
        assert set(lp.keys()) == set(expected)
        for key, value in expected.items():
            torch.testing.assert_close(lp[key], value)
        torch.testing.assert_close(rng, rng_expected)

    @pytest.mark.parametrize("interaction", [None, "random"])
    @set_composite_lp_aggregate(False)
    def test_probtdseq_log_prob_stored_samples_unchanged(self, interaction):
        # #3447: with heads that do not read each other's samples, log_prob
        # gives the same values and draws the same random numbers as before.
        # get_dist keeps conditioning the later heads on its own draw.
        torch.manual_seed(0)
        head1 = ProbabilisticTensorDictModule(
            ["loc", "scale"], ["cont"], distribution_class=Normal
        )
        to_logits = TensorDictModule(nn.Linear(1, 3), ["loc"], ["logits"])
        head2 = ProbabilisticTensorDictModule(
            ["logits"], ["disc"], distribution_class=Categorical
        )
        seq = ProbabilisticTensorDictSequential(
            head1, to_logits, head2, return_composite=True
        )
        td = TensorDict(loc=torch.zeros(4, 1), scale=torch.ones(4, 1), batch_size=[4])
        with set_interaction_type("random"):
            data = seq(td)
        with torch.no_grad(), set_interaction_type(interaction):
            torch.manual_seed(1)
            if interaction == "random":
                # The one draw of get_dist: a sample of the first head.
                head1.get_dist(data).sample()
            rng_expected = torch.get_rng_state()
            torch.manual_seed(1)
            lp = seq.log_prob(data)
            rng = torch.get_rng_state()
        torch.testing.assert_close(
            lp["cont_log_prob"],
            Normal(data["loc"], data["scale"]).log_prob(data["cont"]),
        )
        torch.testing.assert_close(
            lp["disc_log_prob"],
            Categorical(logits=to_logits.module(data["loc"])).log_prob(data["disc"]),
        )
        torch.testing.assert_close(rng, rng_expected)

        # An autoregressive get_dist reads the mean of the first head by default.
        to_logits_ar = TensorDictModule(to_logits.module, ["cont"], ["logits"])
        seq_ar = ProbabilisticTensorDictSequential(
            head1, to_logits_ar, head2, return_composite=True
        )
        with torch.no_grad():
            dist = seq_ar.get_dist(data)
            torch.testing.assert_close(
                dist["disc"].logits,
                Categorical(logits=to_logits.module(data["loc"])).logits,
            )

    def test_probtdseq_log_prob_stored_sample_other_dtype(self):
        # #3447: a stored sample of another dtype than the draw is not fed to
        # the later modules; they read the draw, as before
        torch.manual_seed(0)
        lin = nn.Linear(1, 3)
        seq = ProbabilisticTensorDictSequential(
            ProbabilisticTensorDictModule(
                ["loc", "scale"], ["cont"], distribution_class=Normal
            ),
            TensorDictModule(lin, ["cont"], ["logits"]),
            ProbabilisticTensorDictModule(
                ["logits"], ["disc"], distribution_class=Categorical
            ),
            return_composite=True,
        )
        td = TensorDict(loc=torch.randn(4, 1), scale=torch.ones(4, 1), batch_size=[4])
        data = seq(td.clone())
        data["cont"] = data["cont"].double()
        with set_composite_lp_aggregate(False):
            lp = seq.log_prob(data)
        expected = Categorical(logits=lin(data["loc"])).log_prob(data["disc"])
        torch.testing.assert_close(lp["disc_log_prob"], expected)

    @pytest.mark.parametrize("interaction", [None, "random"])
    @set_composite_lp_aggregate(False)
    def test_probtdseq_log_prob_stored_samples_composite_head(self, interaction):
        # #3447: a prefix module with a CompositeDistribution keeps its stored
        # samples too. log_prob used to raise here.
        torch.manual_seed(0)
        params = TensorDictModule(
            lambda loc, scale: TensorDict(
                cont={"loc": loc, "scale": scale},
                disc0={"logits": torch.zeros(*loc.shape[:-1], 3)},
                batch_size=loc.shape[:-1],
            ),
            ["loc", "scale"],
            ["params"],
        )
        head1 = ProbabilisticTensorDictModule(
            ["params"],
            ["cont", "disc0"],
            distribution_class=CompositeDistribution,
            distribution_kwargs={
                "distribution_map": {"cont": Normal, "disc0": Categorical}
            },
        )
        to_logits = TensorDictModule(nn.Linear(1, 3), ["cont"], ["logits"])
        head2 = ProbabilisticTensorDictModule(
            ["logits"], ["disc"], distribution_class=Categorical
        )
        seq = ProbabilisticTensorDictSequential(
            params, head1, to_logits, head2, return_composite=True
        )
        td = TensorDict(loc=torch.zeros(4, 1), scale=torch.ones(4, 1), batch_size=[4])
        with set_interaction_type("random"):
            data = seq(td)
        with torch.no_grad(), set_interaction_type(interaction):
            lp = seq.log_prob(data)
            expected = {
                "cont_log_prob": Normal(data["loc"], data["scale"]).log_prob(
                    data["cont"]
                ),
                "disc0_log_prob": Categorical(logits=torch.zeros(4, 3)).log_prob(
                    data["disc0"]
                ),
                "disc_log_prob": Categorical(
                    logits=to_logits.module(data["cont"])
                ).log_prob(data["disc"]),
            }
        assert set(lp.keys()) == set(expected)
        for key, value in expected.items():
            torch.testing.assert_close(lp[key], value)

    @pytest.mark.parametrize("aggregate", [True, False])
    @pytest.mark.parametrize("inner_return_composite", [None, True, False])
    def test_probtdseq_log_prob_custom_keys(self, aggregate, inner_return_composite):
        # log_prob() returns the keys a forward call writes, with the values
        # it writes there.
        with set_composite_lp_aggregate(aggregate):
            prob_a = ProbabilisticTensorDictModule(
                in_keys=["loc", "scale"],
                out_keys=["a"],
                distribution_class=Normal,
                return_log_prob=True,
                log_prob_key="lp_a",
            )
            prob_b = ProbabilisticTensorDictModule(
                in_keys={"loc": "a", "scale": "scale_b"},
                out_keys=["b"],
                distribution_class=Normal,
                return_log_prob=True,
                log_prob_key="lp_b",
            )
            if inner_return_composite is None:
                probs = [prob_a, prob_b]
            else:
                probs = [
                    ProbabilisticTensorDictSequential(
                        prob_a, prob_b, return_composite=inner_return_composite
                    )
                ]
            seq = ProbabilisticTensorDictSequential(
                TensorDictModule(
                    lambda x: (x, x.exp(), 2 * x.exp()),
                    in_keys=["x"],
                    out_keys=["loc", "scale", "scale_b"],
                ),
                *probs,
                return_composite=True,
            )
            assert set(seq.log_prob_keys) == {"lp_a", "lp_b"}
            td = seq(TensorDict(x=torch.zeros(3), batch_size=[3]))
            lp = seq.log_prob(td)
            # A nested sequence with return_composite=False adds only the
            # distribution of its last module.
            expected = {"lp_b"} if inner_return_composite is False else {"lp_a", "lp_b"}
            if aggregate:
                torch.testing.assert_close(lp, sum(td[key] for key in expected))
                return
            assert set(lp.keys()) == expected
            for key in expected:
                torch.testing.assert_close(lp[key], td[key])

    @pytest.mark.parametrize("aggregate", [True, False])
    def test_probtdseq_log_prob_key(self, aggregate):
        # The sequence gives its one log-probability key. With several, the
        # lookup fails with an AttributeError, as on main, so getattr() with a
        # default, hasattr() and inspect.getmembers() keep working.
        with set_composite_lp_aggregate(aggregate):
            prob_a = ProbabilisticTensorDictModule(
                in_keys=["loc"],
                out_keys=["a"],
                distribution_class=Normal,
                distribution_kwargs={"scale": 1.0},
                return_log_prob=True,
            )
            prob_b = ProbabilisticTensorDictModule(
                in_keys={"loc": "a"},
                out_keys=["b"],
                distribution_class=Normal,
                distribution_kwargs={"scale": 1.0},
                return_log_prob=True,
                log_prob_key="lp_b",
            )
            seq = ProbabilisticTensorDictSequential(prob_a)
            assert seq.log_prob_key == prob_a.log_prob_key
            nested = ProbabilisticTensorDictSequential(
                TensorDictModule(lambda x: x, in_keys=["x"], out_keys=["loc"]),
                seq,
            )
            assert nested.log_prob_key == prob_a.log_prob_key
            assert hasattr(nested, "log_prob_key")
            seq2 = ProbabilisticTensorDictSequential(prob_a, prob_b)
            with pytest.raises(AttributeError):
                seq2.log_prob_key
            assert getattr(seq2, "log_prob_key", None) is None
            assert not hasattr(seq2, "log_prob_key")
            # getmembers() reads every attribute, the deprecated ones too.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                assert isinstance(inspect.getmembers(seq2), list)

    @pytest.mark.parametrize("aggregate_changed", [False, True])
    def test_probtdseq_log_prob_key_composite(self, aggregate_changed):
        # A composite distribution with composite_lp_aggregate() False has
        # several log-probability keys, and a change of the setting after the
        # build makes log_prob_keys raise: log_prob_key is then missing.
        with set_composite_lp_aggregate(aggregate_changed):
            seq = ProbabilisticTensorDictSequential(
                ProbabilisticTensorDictModule(
                    in_keys=["params"],
                    out_keys=["a", "b"],
                    distribution_class=CompositeDistribution,
                    distribution_kwargs={
                        "distribution_map": {"a": Normal, "b": Normal}
                    },
                    return_log_prob=True,
                )
            )
        with set_composite_lp_aggregate(False):
            with pytest.raises(AttributeError):
                seq.log_prob_key
            assert getattr(seq, "log_prob_key", None) is None
            assert not hasattr(seq, "log_prob_key")
            if aggregate_changed:
                # getmembers() also reads log_prob_keys, which raises here.
                return
            # getmembers() reads every attribute, the deprecated ones too.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                assert isinstance(inspect.getmembers(seq), list)

    def test_probtdseq_log_prob_aggregate_changed_after_init(self):
        # Modules built while composite_lp_aggregate() was True keep the
        # default names when the sequence is scored with it False.
        with set_composite_lp_aggregate(True):
            seq = ProbabilisticTensorDictSequential(
                ProbabilisticTensorDictModule(
                    in_keys=["params"],
                    out_keys=["a", "b"],
                    distribution_class=CompositeDistribution,
                    distribution_kwargs={
                        "distribution_map": {"a": Normal, "b": Normal}
                    },
                    return_log_prob=True,
                ),
                return_composite=True,
            )
            params = TensorDict(
                {k: {"loc": torch.zeros(3), "scale": torch.ones(3)} for k in "ab"},
                batch_size=[3],
            )
            td = seq(TensorDict(params=params, batch_size=[3]))
        with set_composite_lp_aggregate(False):
            lp = seq.log_prob(td)
        assert set(lp.keys()) == {"a_log_prob", "b_log_prob"}

    def test_probtdseq_nested_last_return_composite_false(self):
        # return_composite=False passes _requires_sample into the last module.
        # A nested sequence must accept that argument and sample its out key.
        inner = ProbabilisticTensorDictSequential(
            TensorDictModule(lambda x: x + 1, in_keys=["x"], out_keys=["loc0"]),
            ProbabilisticTensorDictModule(
                in_keys={"loc": "loc0"},
                out_keys=["sample0"],
                distribution_class=Normal,
                distribution_kwargs={"scale": 1.0},
            ),
        )
        loc1 = TensorDictModule(lambda x: x - 1, in_keys=["x"], out_keys=["loc1"])
        prob1 = ProbabilisticTensorDictModule(
            in_keys={"loc": "loc1"},
            out_keys=["sample1"],
            distribution_class=Normal,
            distribution_kwargs={"scale": 1.0},
        )
        seq = ProbabilisticTensorDictSequential(
            loc1, prob1, inner, return_composite=False
        )
        x = torch.zeros(3)
        with set_interaction_type("mode"):
            out = seq(TensorDict(x=x, batch_size=[3]))
        torch.testing.assert_close(out["sample0"], x + 1)
        torch.testing.assert_close(out["sample1"], x - 1)

    def test_probtdseq_preset_last_sample_keeps_earlier_sample(self):
        # _requires_sample is False because "b" is already an out key of the
        # prefix. The earlier module must still sample "a". "b" stays preset.
        loc_a = torch.tensor([2.0, 3.0])
        preset_b = torch.tensor([7.0, 8.0])
        seq = ProbabilisticTensorDictSequential(
            ProbabilisticTensorDictModule(
                in_keys={"loc": "loc_a"},
                out_keys=["a"],
                distribution_class=Normal,
                distribution_kwargs={"scale": 1.0},
            ),
            TensorDictModule(lambda b: b, in_keys=["preset_b"], out_keys=["b"]),
            ProbabilisticTensorDictModule(
                in_keys={"loc": "loc_b"},
                out_keys=["b"],
                distribution_class=Normal,
                distribution_kwargs={"scale": 1.0},
            ),
        )
        assert seq.return_composite is True
        assert seq._requires_sample is False
        with set_interaction_type("mode"):
            out = seq(
                TensorDict(
                    loc_a=loc_a,
                    preset_b=preset_b,
                    loc_b=torch.zeros_like(preset_b),
                    batch_size=[2],
                )
            )
        assert "a" in out.keys()
        torch.testing.assert_close(out["a"], loc_a)
        torch.testing.assert_close(out["b"], preset_b)

    def test_probtdseq_single_module_samples_mode(self):
        seq = ProbabilisticTensorDictSequential(
            ProbabilisticTensorDictModule(
                in_keys={"loc": "loc"},
                out_keys=["sample"],
                distribution_class=Normal,
                distribution_kwargs={"scale": 1.0},
            )
        )
        assert seq._requires_sample is True
        loc = torch.tensor([1.5, -2.0])
        with set_interaction_type("mode"):
            out = seq(TensorDict(loc=loc, batch_size=[2]))
        torch.testing.assert_close(out["sample"], loc)

    def test_probtdseq_requires_sample_true_samples_last_key(self):
        # The last sample key is not produced earlier, so forward samples it.
        loc_a = torch.tensor([1.0, 2.0])
        loc_b = torch.tensor([-3.0, 4.0])
        seq = ProbabilisticTensorDictSequential(
            ProbabilisticTensorDictModule(
                in_keys={"loc": "loc_a"},
                out_keys=["a"],
                distribution_class=Normal,
                distribution_kwargs={"scale": 1.0},
            ),
            ProbabilisticTensorDictModule(
                in_keys={"loc": "loc_b"},
                out_keys=["b"],
                distribution_class=Normal,
                distribution_kwargs={"scale": 1.0},
            ),
        )
        assert seq.return_composite is True
        assert seq._requires_sample is True
        with set_interaction_type("mode"):
            out = seq(TensorDict(loc_a=loc_a, loc_b=loc_b, batch_size=[2]))
        torch.testing.assert_close(out["a"], loc_a)
        torch.testing.assert_close(out["b"], loc_b)

    @pytest.mark.parametrize(
        "last,return_composite", [(True, True), (False, True), (True, False)]
    )
    def test_probtdseq_nested_keeps_preset_sample(self, last, return_composite):
        # The inner prefix writes "b", so the inner sequence only scores it.
        # Nesting must not make it resample "b".
        inner = ProbabilisticTensorDictSequential(
            TensorDictModule(lambda b: b, in_keys=["preset_b"], out_keys=["b"]),
            ProbabilisticTensorDictModule(
                in_keys={"loc": "loc_b"},
                out_keys=["b"],
                distribution_class=Normal,
                distribution_kwargs={"scale": 1.0},
                return_log_prob=True,
            ),
        )
        assert inner._requires_sample is False
        prob_a = ProbabilisticTensorDictModule(
            in_keys={"loc": "loc_a"},
            out_keys=["a"],
            distribution_class=Normal,
            distribution_kwargs={"scale": 1.0},
        )
        modules = (prob_a, inner) if last else (inner, prob_a)
        seq = ProbabilisticTensorDictSequential(
            *modules, return_composite=return_composite
        )
        preset_b = torch.tensor([7.0, 8.0])
        loc_b = torch.tensor([-1.0, 4.0])
        with set_interaction_type("mode"):
            out = seq(
                TensorDict(
                    loc_a=torch.tensor([2.0, 3.0]),
                    loc_b=loc_b,
                    preset_b=preset_b,
                    batch_size=[2],
                )
            )
        torch.testing.assert_close(out["b"], preset_b)
        torch.testing.assert_close(
            out["b_log_prob"], Normal(loc_b, 1.0).log_prob(preset_b)
        )

    @pytest.mark.parametrize("last", [True, False])
    def test_probtdseq_nested_receives_kwargs(self, last):
        class Shift(nn.Module):
            def forward(self, x, shift=0.0):
                return x + shift

        def normal(loc, out):
            return ProbabilisticTensorDictModule(
                in_keys={"loc": loc},
                out_keys=[out],
                distribution_class=Normal,
                distribution_kwargs={"scale": 1.0},
            )

        inner = ProbabilisticTensorDictSequential(
            TensorDictModule(Shift(), in_keys=["x"], out_keys=["loc_i"]),
            normal("loc_i", "i"),
            return_composite=True,
        )
        modules = (normal("x", "a"), inner)
        if not last:
            modules = modules + (normal("x", "b"),)
        seq = ProbabilisticTensorDictSequential(*modules, return_composite=True)
        x = torch.zeros(2)
        with set_interaction_type("mode"):
            out = seq(TensorDict(x=x, batch_size=[2]), shift=10.0)
        torch.testing.assert_close(out["i"], x + 10.0)

    @pytest.mark.parametrize("nested", [True, False])
    def test_probtdseq_receives_kwargs_without_composite(self, nested):
        # https://github.com/pytorch/tensordict/issues/2976
        class Shift(nn.Module):
            def forward(self, x, shift=0.0):
                return x + shift

        modules = [
            TensorDictModule(Shift(), in_keys=["x"], out_keys=["loc"]),
            ProbabilisticTensorDictModule(
                in_keys=["loc"],
                out_keys=["a"],
                distribution_class=Normal,
                distribution_kwargs={"scale": 1.0},
            ),
        ]
        if nested:
            modules = [
                ProbabilisticTensorDictSequential(*modules, return_composite=False),
                TensorDictModule(Shift(), in_keys=["a"], out_keys=["loc_b"]),
                ProbabilisticTensorDictModule(
                    in_keys={"loc": "loc_b"},
                    out_keys=["b"],
                    distribution_class=Normal,
                    distribution_kwargs={"scale": 1.0},
                ),
            ]
        seq = ProbabilisticTensorDictSequential(*modules, return_composite=False)
        x = torch.zeros(2)

        def td():
            return TensorDict(x=x, batch_size=[2])

        with set_interaction_type("mode"):
            params = seq.get_dist_params(td(), shift=10.0)
            torch.testing.assert_close(params["loc"], x + 10.0)
            out = TensorDict()
            params = seq.get_dist_params(td(), out, shift=10.0)
            assert params is out
            assert "x" not in out
            torch.testing.assert_close(out["loc"], x + 10.0)
            dist = seq.get_dist(td(), shift=10.0)
            out = seq(td(), shift=10.0)
            lp = seq.log_prob(
                td().update(out.select("a", "b", strict=False)), shift=10.0
            )
        if nested:
            torch.testing.assert_close(params["loc_b"], x + 20.0)
            torch.testing.assert_close(dist.loc, x + 20.0)
            torch.testing.assert_close(out["b"], x + 20.0)
            torch.testing.assert_close(lp, dist.log_prob(x + 20.0))
        else:
            torch.testing.assert_close(dist.loc, x + 10.0)
            torch.testing.assert_close(out["a"], x + 10.0)
            torch.testing.assert_close(lp, dist.log_prob(x + 10.0))
        with pytest.raises(TypeError, match="shift"):
            seq.log_prob(out, dist=dist, shift=10.0)

    @pytest.mark.parametrize("custom", [True, False])
    @pytest.mark.parametrize("nested_last", [True, False])
    def test_probtdseq_log_prob_kwargs_last_module(self, custom, nested_last):
        # https://github.com/pytorch/tensordict/issues/2976: a last module whose
        # log_prob takes keyword arguments keeps getting them.
        class Shift(nn.Module):
            def forward(self, x, shift=0.0):
                return x + shift

        class ScaledLogProb(ProbabilisticTensorDictModule):
            def log_prob(self, tensordict, *, dist=None, shift=1.0):
                return super().log_prob(tensordict, dist=dist) * shift

        cls = ScaledLogProb if custom else ProbabilisticTensorDictModule
        last = cls(
            in_keys=["loc"],
            out_keys=["a"],
            distribution_class=Normal,
            distribution_kwargs={"scale": 1.0},
        )
        if nested_last:
            last = ProbabilisticTensorDictSequential(
                TensorDictModule(Shift(), in_keys=["x"], out_keys=["y"]),
                last,
                return_composite=False,
            )
        seq = ProbabilisticTensorDictSequential(
            TensorDictModule(Shift(), in_keys=["x"], out_keys=["loc"]),
            last,
            return_composite=False,
        )
        x = torch.zeros(2)
        td = TensorDict(x=x, a=x, batch_size=[2])
        lp = seq.log_prob(td, shift=2.0)
        if custom:
            # As on main: the keyword goes to the last module's log_prob only.
            expected = Normal(x, 1.0).log_prob(x) * 2.0
        else:
            expected = Normal(x + 2.0, 1.0).log_prob(x)
        torch.testing.assert_close(lp, expected)

    @pytest.mark.parametrize("lazy", [True, False])
    def test_stateful_probabilistic(self, lazy):
        torch.manual_seed(0)
        param_multiplier = 2
        if lazy:
            net1 = nn.LazyLinear(4)
            dummy_net = nn.LazyLinear(4)
            net2 = nn.LazyLinear(4 * param_multiplier)
        else:
            net1 = nn.Linear(3, 4)
            dummy_net = nn.Linear(4, 4)
            net2 = nn.Linear(4, 4 * param_multiplier)

        kwargs = {"distribution_class": Normal}
        tdmodule1 = TensorDictModule(net1, in_keys=["in"], out_keys=["hidden"])
        dummy_tdmodule = TensorDictModule(
            dummy_net, in_keys=["hidden"], out_keys=["hidden"]
        )
        tdmodule2 = TensorDictModule(net2, in_keys=["hidden"], out_keys=["params"])

        normal_params = TensorDictModule(
            NormalParamExtractor(), in_keys=["params"], out_keys=["loc", "scale"]
        )
        prob_module = ProbabilisticTensorDictModule(
            in_keys=["loc", "scale"], out_keys=["out"], **kwargs
        )
        tdmodule = ProbabilisticTensorDictSequential(
            tdmodule1, dummy_tdmodule, tdmodule2, normal_params, prob_module
        )

        assert hasattr(tdmodule, "__setitem__")
        assert len(tdmodule) == 5
        tdmodule[1] = tdmodule2
        tdmodule[2] = normal_params
        tdmodule[3] = prob_module
        assert len(tdmodule) == 5

        assert hasattr(tdmodule, "__delitem__")
        assert len(tdmodule) == 5
        del tdmodule[4]
        assert len(tdmodule) == 4

        assert hasattr(tdmodule, "__getitem__")
        assert tdmodule[0] is tdmodule1
        assert tdmodule[1] is tdmodule2
        assert tdmodule[2] is normal_params
        assert tdmodule[3] is prob_module

        td = TensorDict({"in": torch.randn(3, 3)}, [3])
        tdmodule(td)
        assert td.shape == torch.Size([3])
        assert td.get("out").shape == torch.Size([3, 4])

        dist = tdmodule.get_dist(td)
        assert dist.rsample().shape[: td.ndimension()] == td.shape

    def test_functional_functorch(self):
        torch.manual_seed(0)
        param_multiplier = 1

        net1 = nn.Linear(3, 4)
        dummy_net = nn.Linear(4, 4)
        net2 = nn.Linear(4, 4 * param_multiplier)

        tdmodule1 = TensorDictModule(net1, in_keys=["in"], out_keys=["hidden"])
        dummy_tdmodule = TensorDictModule(
            dummy_net, in_keys=["hidden"], out_keys=["hidden"]
        )
        tdmodule2 = TensorDictModule(net2, in_keys=["hidden"], out_keys=["out"])
        tdmodule = TensorDictSequential(tdmodule1, dummy_tdmodule, tdmodule2)

        with pytest.warns(FutureWarning):
            ftdmodule, params, buffers = make_functional_functorch(tdmodule)

        td = TensorDict({"in": torch.randn(3, 3)}, [3])
        ftdmodule(params, buffers, td)
        assert td.shape == torch.Size([3])
        assert td.get("out").shape == torch.Size([3, 4])

    @pytest.mark.parametrize(
        "in_keys", [None, ("a",), ("b",), ("d",), ("b", "d"), ("a", "d")]
    )
    @pytest.mark.parametrize(
        "out_keys",
        [None, ("b",), ("c",), ("d",), ("e",), ("b", "c"), ("b", "d"), ("b", "e")],
    )
    def test_submodule_sequence_nested(self, in_keys, out_keys):
        Seq = TensorDictSequential
        Mod = TensorDictModule
        idn = lambda x: x + 1
        module_1 = Seq(
            Mod(idn, in_keys=["a"], out_keys=["b"]),
            Mod(idn, in_keys=["b"], out_keys=["c"]),
            Mod(idn, in_keys=["b"], out_keys=["d"]),
            Mod(idn, in_keys=["d"], out_keys=["e"]),
        )
        module_2 = Seq(
            Seq(
                Mod(idn, in_keys=["a"], out_keys=["b"]),
                Mod(idn, in_keys=["b"], out_keys=["c"]),
            ),
            Seq(
                Mod(idn, in_keys=["b"], out_keys=["d"]),
                Mod(idn, in_keys=["d"], out_keys=["e"]),
            ),
        )
        try:
            sel_module_1 = module_1.select_subsequence(
                in_keys=in_keys, out_keys=out_keys
            )
        except ValueError:
            # incongruent keys
            return
        sel_module_2 = module_2.select_subsequence(in_keys=in_keys, out_keys=out_keys)
        td = TensorDict(
            {
                "a": torch.zeros(()),
                "b": torch.zeros(()),
                "c": torch.zeros(()),
                "d": torch.zeros(()),
                "e": torch.zeros(()),
            },
            [],
        )
        assert (sel_module_1(td.clone()) == sel_module_2(td.clone())).all()

    def test_subsequence_weight_update(self):
        td_module_1 = TensorDictModule(
            nn.Linear(3, 2), in_keys=["in"], out_keys=["hidden"]
        )
        td_module_2 = TensorDictModule(
            nn.Linear(2, 4), in_keys=["hidden"], out_keys=["out"]
        )
        td_module = TensorDictSequential(td_module_1, td_module_2)

        td_1 = TensorDict({"in": torch.randn(5, 3)}, [5])
        sub_seq_1 = td_module.select_subsequence(out_keys=["hidden"])
        copy = sub_seq_1[0].module.weight.clone()

        opt = torch.optim.SGD(td_module.parameters(), lr=0.1)
        opt.zero_grad()
        td_1 = td_module(td_1)
        td_1["out"].mean().backward()
        opt.step()

        assert not torch.allclose(copy, sub_seq_1[0].module.weight)
        assert torch.allclose(td_module[0].module.weight, sub_seq_1[0].module.weight)


@pytest.mark.parametrize("it", [InteractionType.RANDOM, InteractionType.MODE])
class TestSIM:
    def test_cm(self, it):
        with set_interaction_type(it):
            assert interaction_type() == it

    def test_dec(self, it):
        @set_interaction_type(it)
        def dummy():
            assert interaction_type() == it

        dummy()


def test_keyerr_msg():
    module = TensorDictModule(nn.Linear(2, 3), in_keys=["a"], out_keys=["b"])
    with pytest.raises(
        KeyError,
        match="Some tensors that are necessary for the module call may not have not been found in the input tensordict",
    ):
        module(TensorDict({"c": torch.randn(())}, []))


def test_input():
    class MyModule(nn.Module):
        pass

    def mycallable():
        pass

    # this should work
    for module in [MyModule(), mycallable]:
        TensorDictModule(module, in_keys=["i"], out_keys=["o"])
        TensorDictModule(module, in_keys=["i", "i2"], out_keys=["o"])
        TensorDictModule(module, in_keys=["i"], out_keys=["o", "o2"])
        TensorDictModule(module, in_keys=["i", "i2"], out_keys=["o", "o2"])
        TensorDictModule(module, in_keys=[tuple("i")], out_keys=[tuple("o")])
        TensorDictModule(module, in_keys=[("i", "i2")], out_keys=[tuple("o")])
        TensorDictModule(module, in_keys=[tuple("i")], out_keys=[("o", "o2")])
        TensorDictModule(module, in_keys=[("i", "i2")], out_keys=[("o", "o2")])
        TensorDictModule(
            module, in_keys=[(("i", "i2"), ("i3",))], out_keys=[("o", "o2")]
        )
        TensorDictModule(
            module, in_keys=[("i", "i2")], out_keys=[(("o", "o2"), ("o3",))]
        )
        TensorDictModule(
            module,
            in_keys={"i": "i1", (("i2",),): "i3"},
            out_keys=[("o", "o2")],
            out_to_in_map=False,
        )

        # corner cases that should work
        TensorDictModule(module, in_keys=[("_", "")], out_keys=[("_", "")])
        TensorDictModule(module, in_keys=[("_", "")], out_keys=[("a", "a")])
        TensorDictModule(module, in_keys=[""], out_keys=["_"])
        with pytest.warns(UserWarning, match='key "_"'):
            TensorDictModule(module, in_keys=["_"], out_keys=[""])

    # this should raise
    for wrong_model in (MyModule, int, [123], 1, torch.randn(2)):
        with pytest.raises(ValueError, match=r"Module .* is not callable"):
            TensorDictModule(wrong_model, in_keys=["in"], out_keys=["out"])

    # missing or wrong keys
    for wrong_keys in (None, 123, [123]):
        with pytest.raises(
            ValueError, match="out_keys must be of type list, str or tuples of str"
        ):
            TensorDictModule(MyModule(), in_keys=["in"], out_keys=wrong_keys)

        with pytest.raises(
            ValueError, match="in_keys must be of type list, str or tuples of str"
        ):
            TensorDictModule(MyModule(), in_keys=wrong_keys, out_keys=["out"])


def test_method_forward():
    # ensure calls to custom methods are correctly forwarded to wrapped module
    from unittest.mock import MagicMock

    class MyModule(nn.Module):
        def mycustommethod(self):
            pass

        def overwrittenmethod(self):
            pass

    MyModule.mycustommethod = MagicMock()
    MyModule.overwrittenmethod = MagicMock()

    module = TensorDictModule(MyModule(), in_keys=["in"], out_keys=["out"])
    module.mycustommethod()
    assert MyModule.mycustommethod.called

    module.mycustommethod()
    assert not MyModule.overwrittenmethod.called


class TestSkipExisting:
    @pytest.mark.parametrize("mode", [True, False, None])
    def test_global(self, mode):
        assert skip_existing() is False
        if mode is None:
            with pytest.raises(RuntimeError, match="It seems"):
                with set_skip_existing(mode):
                    pass
            assert skip_existing() is False
            return

        with set_skip_existing(mode):
            assert skip_existing() is mode
        assert skip_existing() is False

    def test_global_with_module(self):
        class MyModule(TensorDictModuleBase):
            in_keys = []
            out_keys = ["out"]

            @set_skip_existing(None)
            def forward(self, tensordict):
                tensordict.set("out", torch.ones(()))
                return tensordict

        module = MyModule()
        td = module(TensorDict({"out": torch.zeros(())}, []))
        assert (td["out"] == 1).all()
        with set_skip_existing(True):
            td = module(TensorDict({"out": torch.zeros(())}, []))  # no print
        assert (td["out"] == 0).all()
        with set_skip_existing(["other"]):
            td = module(TensorDict({"out": torch.zeros(())}, []))
        assert (td["out"] == 1).all()
        with set_skip_existing(["out"]):
            td = module(TensorDict({"out": torch.zeros(())}, []))
        assert (td["out"] == 0).all()
        td = module(TensorDict({"out": torch.zeros(())}, []))
        assert (td["out"] == 1).all()

    def test_module(self):
        class MyModule(TensorDictModuleBase):
            in_keys = []
            out_keys = ["out"]

            @set_skip_existing()
            def forward(self, tensordict):
                tensordict.set("out", torch.ones(()))
                return tensordict

        module = MyModule()
        td = module(TensorDict({"out": torch.zeros(())}, []))
        assert (td["out"] == 0).all()
        td = module(TensorDict())  # prints hello
        assert (td["out"] == 1).all()

    def test_tdmodule(self):
        module = TensorDictModule(lambda x: x + 1, in_keys=["in"], out_keys=["out"])
        td = TensorDict({"in": torch.zeros(())}, [])
        module(td)
        assert (td["out"] == 1).all()

        td = TensorDict({"in": torch.zeros(()), "out": torch.zeros(())}, [])
        module(td)
        assert (td["out"] == 1).all()

        td = TensorDict({"in": torch.zeros(()), "out": torch.zeros(())}, [])
        with set_skip_existing(True):
            module(td)
        assert (td["out"] == 0).all()

        td = TensorDict({"in": torch.zeros(()), "out": torch.zeros(())}, [])
        with set_skip_existing(False):
            module(td)
        assert (td["out"] == 1).all()

    def test_tdseq(self):
        class MyModule(TensorDictModuleBase):
            in_keys = ["in"]
            out_keys = ["out"]

            def forward(self, tensordict):
                tensordict["out"] = tensordict["in"] + 1
                return tensordict

        module = TensorDictSequential(MyModule())

        td = TensorDict({"in": torch.zeros(())}, [])
        module(td)
        assert (td["out"] == 1).all()

        td = TensorDict({"in": torch.zeros(()), "out": torch.zeros(())}, [])
        module(td)
        assert (td["out"] == 1).all()

        td = TensorDict({"in": torch.zeros(()), "out": torch.zeros(())}, [])
        with set_skip_existing(True):
            module(td)
        assert (td["out"] == 0).all()

        td = TensorDict({"in": torch.zeros(()), "out": torch.zeros(())}, [])
        with set_skip_existing(False):
            module(td)
        assert (td["out"] == 1).all()

    def test_selected_keys(self):
        value_module = TensorDictModule(
            lambda value: value + 1, in_keys=["input"], out_keys=["value"]
        )
        memory_module = TensorDictModule(
            lambda memory: memory + 1,
            in_keys=["memory"],
            out_keys=[("next", "memory")],
        )
        module = TensorDictSequential(value_module, memory_module)
        td = TensorDict(
            {
                "input": torch.zeros(()),
                "value": torch.full((), 10),
                "memory": torch.zeros(()),
                "next": {"memory": torch.full((), 10)},
            },
            [],
        )

        with set_skip_existing(["value"]):
            module(td)

        assert td["value"].item() == 10
        assert td["next", "memory"].item() == 1

    def test_nested_sequence_restores_mode(self):
        # The inner and outer sequences share the decorator of
        # TensorDictSequential.forward: the inner call must not change the
        # mode that the outer call restores.
        class Inner(TensorDictModuleBase):
            in_keys = ["in"]
            out_keys = ["out"]

            def __init__(self):
                super().__init__()
                self.seq = TensorDictSequential(
                    TensorDictModule(lambda x: x + 1, in_keys=["in"], out_keys=["out"])
                )

            @set_skip_existing(True)
            def forward(self, tensordict):
                return self.seq(tensordict)

        module = TensorDictSequential(Inner())
        td = module(TensorDict({"in": torch.zeros(())}, []))
        assert (td["out"] == 1).all()
        assert skip_existing() is False

    def test_exception_restores_mode(self):
        # The forward changes the mode without restoring it, then raises: the
        # decorator of TensorDictModule.forward must restore the mode it saw.
        def fail(x):
            set_skip_existing(True).__enter__()
            raise ValueError("fail")

        module = TensorDictModule(fail, in_keys=["in"], out_keys=["out"])
        with set_skip_existing(["other"]):
            with pytest.raises(ValueError, match="fail"):
                module(TensorDict({"in": torch.zeros(())}, []))
            assert skip_existing() == ["other"]
        assert skip_existing() is False

    def test_unchanged_mode_not_written_back(self, monkeypatch):
        # The decorator of forward writes the mode back only if the call
        # changed it, as setting an unchanged mode does nothing.
        _skip_existing = tensordict.nn.utils._skip_existing
        calls = []
        set_mode = _skip_existing.set_mode

        def counting_set_mode(mode):
            calls.append(mode)
            set_mode(mode)

        def leak(x):
            set_skip_existing(True).__enter__()
            return x + 1

        seq = TensorDictSequential(
            TensorDictModule(lambda x: x + 1, in_keys=["in"], out_keys=["mid"]),
            TensorDictModule(lambda x: x + 1, in_keys=["mid"], out_keys=["out"]),
        )
        leaky = TensorDictModule(leak, in_keys=["in"], out_keys=["out"])
        monkeypatch.setattr(_skip_existing, "set_mode", counting_set_mode)
        td = seq(TensorDict({"in": torch.zeros(())}, []))
        assert (td["out"] == 2).all()
        assert calls == []
        assert skip_existing() is False

        leaky(TensorDict({"in": torch.zeros(())}, []))
        assert calls == [True, False]
        assert skip_existing() is False

    @pytest.mark.usefixtures("_isolated_modes")
    def test_leaked_block_written_back_no_warning_threads(self):
        # A forward that leaves a block open, whose mode the module call
        # restores: other threads read the restored mode, as they will in
        # TensorDict 0.18, so they get no warning.
        leaked = []

        def leak(x):
            leaked.append(set_skip_existing(True))
            leaked[-1].__enter__()
            return x + 1

        leaky = TensorDictModule(leak, in_keys=["in"], out_keys=["out"])
        try:
            leaky(TensorDict({"in": torch.zeros(())}, []))
            assert TestInteractionType._read_in_thread(skip_existing) == (False, 0)
            # Another thread's default block that keeps the restored mode
            # does not make this thread's read warn either
            entered, release = threading.Event(), threading.Event()

            def hold():
                with set_skip_existing(False):
                    entered.set()
                    release.wait(10)

            thread = threading.Thread(target=hold)
            thread.start()
            try:
                assert entered.wait(10)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    assert skip_existing() is False
                assert caught == []
            finally:
                release.set()
                thread.join(10)
            assert not thread.is_alive()
        finally:
            for block in reversed(leaked):
                block.__exit__(None, None, None)
        assert skip_existing() is False


@pytest.mark.parametrize("out_d_key", [("d", "e"), ["d"], ["d", "e"]])
@pytest.mark.parametrize("unpack", [True, False])
class TestSelectOutKeys:
    def test_tdmodule(self, out_d_key, unpack):
        mod = TensorDictModule(
            lambda x, y: (x + 2, y + 2, x), in_keys=["a", "b"], out_keys=["c", "d", "e"]
        )
        assert mod.out_keys == unravel_key_list(["c", "d", "e"])
        td = mod(TensorDict({"a": torch.zeros(()), "b": torch.ones(())}, []))
        assert all(key in td.keys() for key in ["a", "b", "c", "d", "e"])
        if unpack:
            mod2 = mod.select_out_keys(*out_d_key)
            assert mod2 is mod
            assert mod.out_keys == unravel_key_list(out_d_key)
            assert mod.out_keys_source == ["c", "d", "e"]
            td = mod(TensorDict({"a": torch.zeros(()), "b": torch.ones(())}, []))
            assert "c" not in td.keys()
            assert all(key in td.keys() for key in ["a", "b", "d"])
            mod2 = mod.reset_out_keys()
            assert mod2 is mod
            td = mod(TensorDict({"a": torch.zeros(()), "b": torch.ones(())}, []))
            assert all(key in td.keys() for key in ["a", "b", "c", "d", "e"])
        else:
            with pytest.raises(
                (RuntimeError, ValueError),
                match=r"key should be a |Can't select non existent",
            ):
                mod2 = mod.select_out_keys(out_d_key)

    def test_tdmodule_missing_out_key(self, out_d_key, unpack):
        # One missing key and several keys with one missing raise the same
        # error, which is both a ValueError and a RuntimeError
        mod = TensorDictModule(
            lambda x, y: (x + 2, y + 2, x), in_keys=["a", "b"], out_keys=["c", "d", "e"]
        )
        keys = (*out_d_key, "z") if unpack else ("z",)
        for error in (ValueError, RuntimeError):
            with pytest.raises(error, match="Can't select non existent key.*z"):
                mod.select_out_keys(*keys)
        assert mod.out_keys == ["c", "d", "e"]

    def test_tdmodule_dispatch(self, out_d_key, unpack):
        mod = TensorDictModule(
            lambda x, y: (x + 2, y + 2, x), in_keys=["a", "b"], out_keys=["c", "d", "e"]
        )
        exp_res = {"c": 2, "d": 3, "e": 0}
        res = mod(torch.zeros(()), torch.ones(()))
        assert len(res) == 3
        for i, v in enumerate(["c", "d", "e"]):
            assert (res[i] == exp_res[v]).all()
        if unpack:
            mod2 = mod.select_out_keys(*out_d_key)
            assert mod2 is mod
            assert mod.out_keys == unravel_key_list(out_d_key)
            res = mod(torch.zeros(()), torch.ones(()))
            if len(list(out_d_key)) == 1:
                res = [res]
            for i, v in enumerate(list(out_d_key)):
                assert (res[i] == exp_res[v]).all()

            mod2 = mod.reset_out_keys()
            assert mod2 is mod
            assert mod.out_keys == ["c", "d", "e"]

            res = mod(torch.zeros(()), torch.ones(()))
            assert len(res) == 3
            for i, v in enumerate(["c", "d", "e"]):
                assert (res[i] == exp_res[v]).all()
        else:
            with pytest.raises(
                (RuntimeError, ValueError),
                match=r"key should be a |Can't select non existent",
            ):
                mod2 = mod.select_out_keys(out_d_key)

    def test_tdmodule_dispatch_kwargs(self, out_d_key, unpack):
        mod = TensorDictModule(
            lambda x, y: (x + 2, y + 2, x),
            in_keys=["a", ("b", ("1", ("2", ("3",))))],
            out_keys=["c", "d", "e"],
        )
        exp_res = {"c": 2, "d": 3, "e": 0}
        res = mod(a=torch.zeros(()), b_1_2_3=torch.ones(()))
        assert len(res) == 3
        for i, v in enumerate(["c", "d", "e"]):
            assert (res[i] == exp_res[v]).all()
        if unpack:
            mod2 = mod.select_out_keys(*out_d_key)
            assert mod2 is mod
            assert mod.out_keys == unravel_key_list(out_d_key)
            res = mod(torch.zeros(()), torch.ones(()))
            if len(list(out_d_key)) == 1:
                res = [res]
            for i, v in enumerate(list(out_d_key)):
                assert (res[i] == exp_res[v]).all()
            mod2 = mod.reset_out_keys()
            assert mod2 is mod
            res = mod(torch.zeros(()), torch.ones(()))
            assert len(res) == 3
            for i, v in enumerate(["c", "d", "e"]):
                assert (res[i] == exp_res[v]).all()
        else:
            with pytest.raises(
                (RuntimeError, ValueError),
                match=r"key should be a |Can't select non existent",
            ):
                mod2 = mod.select_out_keys(out_d_key)

    def test_tdmodule_dispatch_firstcall(self, out_d_key, unpack):
        # calling the dispatch first or not may mess up the init
        mod = TensorDictModule(
            lambda x, y: (x + 2, y + 2, x), in_keys=["a", "b"], out_keys=["c", "d", "e"]
        )
        exp_res = {"c": 2, "d": 3, "e": 0}
        res = mod(torch.zeros(()), torch.ones(()))
        assert len(res) == 3
        for i, v in enumerate(["c", "d", "e"]):
            assert (res[i] == exp_res[v]).all()
        if unpack:
            mod2 = mod.select_out_keys(*out_d_key)
            assert mod2 is mod
            assert mod.out_keys == unravel_key_list(out_d_key)
            # ignore result but make sure we call _init
            mod(TensorDict({"a": torch.zeros(()), "b": torch.ones(())}, []))
            res = mod(torch.zeros(()), torch.ones(()))
            if len(list(out_d_key)) == 1:
                res = [res]
            for i, v in enumerate(list(out_d_key)):
                assert (res[i] == exp_res[v]).all()
            mod2 = mod.reset_out_keys()
            assert mod2 is mod
            res = mod(torch.zeros(()), torch.ones(()))
            assert len(res) == 3
            for i, v in enumerate(["c", "d", "e"]):
                assert (res[i] == exp_res[v]).all()
        else:
            with pytest.raises(
                (RuntimeError, ValueError),
                match=r"key should be a |Can't select non existent",
            ):
                mod2 = mod.select_out_keys(out_d_key)

    def test_tdseq(self, out_d_key, unpack):
        mod = TensorDictSequential(
            TensorDictModule(lambda x: x + 2, in_keys=["a"], out_keys=["c"]),
            TensorDictModule(lambda x: (x + 2, x), in_keys=["b"], out_keys=["d", "e"]),
        )
        td = mod(TensorDict({"a": torch.zeros(()), "b": torch.ones(())}, []))
        assert all(key in td.keys() for key in ["a", "b", "c", "d"])
        if unpack:
            mod2 = mod.select_out_keys(*out_d_key)
            assert mod2 is mod
            assert mod.out_keys == unravel_key_list(out_d_key)
            assert mod.out_keys_source == ["c", "d", "e"]
            td = mod(TensorDict({"a": torch.zeros(()), "b": torch.ones(())}, []))
            assert "c" not in td.keys()
            assert all(key in td.keys() for key in ["a", "b", "d"])
            mod2 = mod.reset_out_keys()
            assert mod2 is mod
            td = mod(TensorDict({"a": torch.zeros(()), "b": torch.ones(())}, []))
            assert all(key in td.keys() for key in ["a", "b", "c", "d"])
        else:
            with pytest.raises(
                (RuntimeError, ValueError),
                match=r"key should be a |Can't select non existent|All keys in selected_out_keys must be in out_keys",
            ):
                mod2 = mod.select_out_keys(out_d_key)

    def test_tdseq_dispatch(self, out_d_key, unpack):
        mod = TensorDictSequential(
            TensorDictModule(lambda x: x + 2, in_keys=["a"], out_keys=["c"]),
            TensorDictModule(lambda x: (x + 2, x), in_keys=["b"], out_keys=["d", "e"]),
        )

        exp_res = {"c": 2, "d": 3, "e": 1}
        res = mod(torch.zeros(()), torch.ones(()))
        assert len(res) == 3
        for i, v in enumerate(["c", "d", "e"]):
            assert (res[i] == exp_res[v]).all()
        if unpack:
            mod2 = mod.select_out_keys(*out_d_key)
            assert mod2 is mod
            assert mod.out_keys == unravel_key_list(out_d_key)
            res = mod(torch.zeros(()), torch.ones(()))
            if len(list(out_d_key)) == 1:
                res = [res]
            for i, v in enumerate(list(out_d_key)):
                assert (res[i] == exp_res[v]).all()
            mod2 = mod.reset_out_keys()
            assert mod2 is mod
            res = mod(torch.zeros(()), torch.ones(()))
            assert len(res) == 3
            for i, v in enumerate(["c", "d", "e"]):
                assert (res[i] == exp_res[v]).all()
        else:
            with pytest.raises(
                (RuntimeError, ValueError),
                match=r"key should be a |Can't select non existent|All keys in selected_out_keys must be in out_keys",
            ):
                mod2 = mod.select_out_keys(out_d_key)

    @pytest.mark.parametrize("inplace", [True, False])
    def test_tdbase(self, inplace, out_d_key, unpack):
        class MyModule(TensorDictModuleBase):
            in_keys = ["a", "b"]
            out_keys = ["c", "d", "e"]

            def forward(self, tensordict):
                c = tensordict["a"] + 2
                d = tensordict["b"] + 2
                if not inplace:
                    tensordict = tensordict.select()
                tensordict["c"] = c
                tensordict["d"] = d
                tensordict["e"] = d + 2
                return tensordict

        # since we play with the __new__ and class attributes, let's check that everything's ok for a second instance
        for i in range(2):
            mod = MyModule()
            # some magic happened and in_keys and out_keys are not class attributes anymore!
            assert mod.out_keys is mod._out_keys, i
            td = mod(TensorDict({"a": torch.zeros(()), "b": torch.ones(())}, []))
            if inplace:
                assert set(td.keys()) == {"a", "b", "c", "d", "e"}
            else:
                assert set(td.keys()) == {"c", "d", "e"}
            if unpack:
                mod2 = mod.select_out_keys(*out_d_key)
                assert mod2 is mod
                assert mod.out_keys == unravel_key_list(out_d_key)
                td = mod(TensorDict({"a": torch.zeros(()), "b": torch.ones(())}, []))
                assert "c" not in td.keys()
                if inplace:
                    assert set(td.keys()) == {"a", "b", *out_d_key}
                else:
                    assert set(td.keys()) == {*out_d_key}
                mod2 = mod.reset_out_keys()
                assert mod2 is mod
                td = mod(TensorDict({"a": torch.zeros(()), "b": torch.ones(())}, []))
                if inplace:
                    assert set(td.keys()) == {"a", "b", "c", "d", "e"}
                else:
                    assert set(td.keys()) == {"c", "d", "e"}
            else:
                with pytest.raises(
                    (RuntimeError, ValueError),
                    match=r"key should be a |Can't select non existent",
                ):
                    mod2 = mod.select_out_keys(out_d_key)

    def test_tdmodule_missing_in_key(self, out_d_key, unpack):
        # strict=False passes the missing in_key "b" as None
        mod = TensorDictModule(
            lambda x, y: (x + 2, x + 2 if y is None else y + 2, x),
            in_keys=["a", "b"],
            out_keys=["c", "d", "e"],
        )
        if unpack:
            mod.select_out_keys(*out_d_key)
            td = mod(TensorDict(a=torch.zeros(())))
            assert set(td.keys()) == {"a", *out_d_key}
            td = mod(TensorDict(a=torch.zeros(())), tensordict_out=TensorDict())
            assert set(td.keys()) == {*out_d_key}
        else:
            with pytest.raises(
                (RuntimeError, ValueError),
                match=r"key should be a |Can't select non existent",
            ):
                mod.select_out_keys(out_d_key)

    def test_tdmodule_keeps_other_input_entries(self, out_d_key, unpack):
        # select_out_keys removes the out-keys that are not selected, and
        # keeps the input entries, including an in-key that is also an out-key
        mod = TensorDictModule(
            lambda x, y: (x + 2, y + 2, x, y, x),
            in_keys=["a", "b"],
            out_keys=["c", "d", "e", "b", ("n", "f")],
        )
        if unpack:
            mod.select_out_keys(*out_d_key)
            td = TensorDict(a=torch.zeros(()), b=torch.ones(()), other=torch.zeros(()))
            assert mod(td) is td
            assert set(td.keys(True)) == {"a", "b", "other", *out_d_key}
            td = TensorDict(
                a=torch.zeros(()), b=torch.ones(()), n={"g": torch.zeros(())}
            )
            mod(td)
            assert set(td.keys(True)) == {"a", "b", "n", ("n", "g"), *out_d_key}
        else:
            with pytest.raises(
                (RuntimeError, ValueError),
                match=r"key should be a |Can't select non existent",
            ):
                mod.select_out_keys(out_d_key)

    def test_tdbase_missing_in_key(self, out_d_key, unpack):
        class MyModule(TensorDictModuleBase):
            in_keys = ["a", "b"]
            out_keys = ["c", "d", "e"]

            def forward(self, tensordict):
                tensordict["c"] = tensordict["a"] + 2
                tensordict["d"] = tensordict.get("b", tensordict["a"]) + 2
                tensordict["e"] = tensordict["d"] + 2
                return tensordict

        mod = MyModule()
        if unpack:
            mod.select_out_keys(*out_d_key)
            td = mod(TensorDict(a=torch.zeros(())))
            assert set(td.keys()) == {"a", *out_d_key}
            td = mod(tensordict=TensorDict(a=torch.zeros(())))
            assert set(td.keys()) == {"a", *out_d_key}
        else:
            with pytest.raises(
                (RuntimeError, ValueError),
                match=r"key should be a |Can't select non existent",
            ):
                mod.select_out_keys(out_d_key)

    def test_tdmodule_wrap(self, out_d_key, unpack):
        mod = TensorDictModuleWrapper(
            TensorDictModule(
                lambda x, y: (x + 2, y + 2, x),
                in_keys=["a", "b"],
                out_keys=["c", "d", "e"],
            )
        )
        td = mod(TensorDict({"a": torch.zeros(()), "b": torch.ones(())}, []))
        assert all(key in td.keys() for key in ["a", "b", "c", "d", "e"])
        if unpack:
            mod2 = mod.select_out_keys(*out_d_key)
            assert mod2 is mod
            assert mod.out_keys == unravel_key_list(out_d_key)
            td = mod(TensorDict({"a": torch.zeros(()), "b": torch.ones(())}, []))
            assert all(key not in td.keys() for key in {"c", "d", "e"} - {*out_d_key})
            assert all(key in td.keys() for key in ["a", "b", *out_d_key])
            mod2 = mod.reset_out_keys()
            assert mod2 is mod
            td = mod(TensorDict({"a": torch.zeros(()), "b": torch.ones(())}, []))
            assert all(key in td.keys() for key in ["a", "b", "c", "d", "e"])
        else:
            with pytest.raises(
                (RuntimeError, ValueError),
                match=r"key should be a |Can't select non existent",
            ):
                mod2 = mod.select_out_keys(out_d_key)

    def test_tdmodule_wrap_dispatch(self, out_d_key, unpack):
        mod = TensorDictModuleWrapper(
            TensorDictModule(
                lambda x, y: (x + 2, y + 2, x),
                in_keys=["a", "b"],
                out_keys=["c", "d", "e"],
            )
        )
        exp_res = {"c": 2, "d": 3, "e": 0}
        res = mod(torch.zeros(()), torch.ones(()))
        assert len(res) == 3
        for i, v in enumerate(["c", "d", "e"]):
            assert (res[i] == exp_res[v]).all()
        if unpack:
            mod2 = mod.select_out_keys(*out_d_key)
            assert mod2 is mod
            assert mod.out_keys == unravel_key_list(out_d_key)
            res = mod(torch.zeros(()), torch.ones(()))
            if len(list(out_d_key)) == 1:
                res = [res]
            for i, v in enumerate(list(out_d_key)):
                assert (res[i] == exp_res[v]).all()
            mod2 = mod.reset_out_keys()
            assert mod2 is mod
            res = mod(torch.zeros(()), torch.ones(()))
            assert len(res) == 3
            for i, v in enumerate(["c", "d", "e"]):
                assert (res[i] == exp_res[v]).all()
        else:
            with pytest.raises(
                (RuntimeError, ValueError),
                match=r"key should be a |Can't select non existent",
            ):
                mod2 = mod.select_out_keys(out_d_key)


@pytest.mark.parametrize("has_lambda", [False, True])
def test_serialization(has_lambda):
    if has_lambda:
        mod = lambda x: x + 1
    else:
        mod = nn.Linear(3, 3)
    mod = TensorDictModule(mod, in_keys=["x"], out_keys=["y"])
    serialized = pickle.dumps(mod)
    mod_unpickle = pickle.loads(serialized)
    x = torch.randn(3)
    assert (mod(x=x) == mod_unpickle(x=x)).all()


def test_module_buffer():
    module = nn.ModuleList([])
    td = TensorDict(
        {
            "a": torch.zeros(3),
            ("b", "c"): torch.ones(3),
        },
        [],
    )
    # should we monkey-patch module.register_buffer to make this possible?
    module._buffers["td"] = td
    assert module.td is td
    # test some functions that call _apply
    module.double()
    assert module.td["b", "c"].dtype is torch.float64
    module.float()
    assert module.td["b", "c"].dtype is torch.float
    module.bfloat16()
    assert module.td["b", "c"].dtype is torch.bfloat16
    if torch.cuda.device_count():
        module.cuda()
        assert module.td.device.type == "cuda"
    elif is_npu_available():
        module = module.to("npu:0")
        assert module.td.device.type == "npu"


@pytest.mark.parametrize(
    "original_device",
    [
        None,
        torch.device("cpu"),
        get_device(),
    ],
)
@pytest.mark.parametrize(
    "new_device",
    [
        torch.device("cpu"),
        get_device(),
    ],
)
@pytest.mark.parametrize("tc", [True, False], ids=["tc", "td"])
def test_to_context(original_device, new_device, tc):
    if tc:

        class MyTC(TensorClass):
            x: torch.Tensor
            y: torch.Tensor | None = None

    mod = TensorDictModule(
        lambda x: x + 1,
        in_keys=["x"],
        out_keys=["y"],
    )
    td = TensorDict(x=torch.zeros(3), batch_size=[3], device=original_device)
    if tc:
        td = MyTC.from_tensordict(td)
    with td.to(new_device) as td_new:
        td_new = mod(td_new)
    if original_device is not None:
        y = td["y"] if not tc else td.y
        x = td["x"] if not tc else td.x
        assert y.device == x.device
    else:
        y = td["y"] if not tc else td.y
        assert y.device == new_device

    if original_device is not None:
        x = td["x"] if not tc else td.x
        assert x.device == original_device


class _TanhNormalJoint(distributions.TransformedDistribution):
    # tanh(Normal) with joint sample-and-score methods. Without a cache, its
    # log_prob recovers the draw as atanh(sample), which fails once tanh
    # saturates in float32.
    def __init__(self, loc, scale):
        super().__init__(
            distributions.Normal(loc, scale), [distributions.TanhTransform()]
        )

    def _score(self, x):
        transform = self.transforms[0]
        y = transform(x)
        return y, self.base_dist.log_prob(x) - transform.log_abs_det_jacobian(x, y)

    def rsample_and_log_prob(self, sample_shape=()):
        return self._score(self.base_dist.rsample(sample_shape))

    def sample_and_log_prob(self, sample_shape=()):
        return self._score(self.base_dist.sample(sample_shape))


class _TanhNormalJointNoRsample(_TanhNormalJoint):
    has_rsample = False


class TestProbabilisticTensorDictModule:
    def test_cache_dist_true_raises(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            ProbabilisticTensorDictModule(
                in_keys=["loc"], out_keys=["sample"], cache_dist=False
            )
        with pytest.raises(ValueError, match="cache_dist=True has no effect"):
            ProbabilisticTensorDictModule(
                in_keys=["loc"], out_keys=["sample"], cache_dist=True
            )

    def test_cache_dist_false_forwarded(self):
        # Only cache_dist=True raises. A wrapper that passes the default on
        # explicitly, as TorchRL's SafeProbabilisticModule does, must keep
        # working without a warning.
        class Wrapper(ProbabilisticTensorDictModule):
            def __init__(self, in_keys, out_keys, cache_dist: bool = False):
                super().__init__(
                    in_keys=in_keys, out_keys=out_keys, cache_dist=cache_dist
                )

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            module = Wrapper(in_keys=["param"], out_keys=["sample"])
            td = module(TensorDict(param=torch.arange(3.0)))
        assert module.cache_dist is False
        assert (td["sample"] == torch.arange(3.0)).all()

    def test_distribution_class_str(self):
        module = ProbabilisticTensorDictModule(
            in_keys=["param"], out_keys=["sample"], distribution_class="Delta"
        )
        assert module.distribution_class is Delta
        assert tensordict.nn.distributions._distributions_maps == {
            "normalparamextractor": NormalParamExtractor,
            "addstateindependentnormalscale": AddStateIndependentNormalScale,
            "delta": Delta,
            "onehotcategorical": OneHotCategorical,
        }

    def test_deterministic_register(self):
        probabilistic = tensordict.nn.probabilistic
        for name in ("dist_name", "dist_cls", "dist_has_enum_support"):
            assert not hasattr(probabilistic, name)
        register = probabilistic._DETERMINISTIC_REGISTER
        assert register[Normal] is InteractionType.MEAN
        assert register[Categorical] is InteractionType.MODE
        assert register[distributions.LogisticNormal] is InteractionType.DETERMINISTIC
        assert register[Delta] is InteractionType.DETERMINISTIC

    def test_truncated_normal_support(self):
        a, b = torch.tensor([8.0]), torch.tensor([12.0])
        dist = TruncatedNormal(
            torch.tensor([10.0]), torch.tensor([2.0]), a, b, validate_args=True
        )
        assert torch.equal(dist.support.lower_bound, a)
        assert torch.equal(dist.support.upper_bound, b)
        sample = dist.rsample((100,))
        assert dist.support.check(sample).all()
        # log_prob and cdf check the value, not the standardised value,
        # against the support, and still accept Python numbers
        dist.log_prob(sample)
        dist.cdf(sample)
        torch.testing.assert_close(
            dist.log_prob(11.0), dist.log_prob(torch.tensor([11.0]))
        )
        torch.testing.assert_close(dist.cdf(11.0), dist.cdf(torch.tensor([11.0])))
        with pytest.raises(ValueError, match="to be within the support"):
            dist.log_prob(torch.tensor([12.5]))
        with pytest.raises(ValueError, match="to be within the support"):
            dist.cdf(7.5)

    def test_truncated_normal_number_args(self):
        dist = TruncatedNormal(0.0, 2.0, -1.0, 1.0)
        ref = TruncatedNormal(
            torch.tensor(0.0), torch.tensor(2.0), torch.tensor(-1.0), torch.tensor(1.0)
        )
        assert dist.batch_shape == ref.batch_shape == torch.Size([])
        for attr in ("scale", "mean", "variance"):
            torch.testing.assert_close(getattr(dist, attr), getattr(ref, attr))
        torch.testing.assert_close(dist.entropy(), ref.entropy())
        value = torch.tensor(0.5)
        torch.testing.assert_close(dist.log_prob(value), ref.log_prob(value))
        assert TruncatedNormal(torch.zeros(3), 2.0, -1.0, 1.0).batch_shape == (3,)
        # a Number scale is clamped as a tensor scale is
        assert TruncatedNormal(0.0, 0.0, -1.0, 1.0).scale == TruncatedNormal.eps

    def test_truncated_normal_entropy(self):
        # entropy is a method, as in torch.distributions.Distribution
        loc = torch.tensor([0.0, 1.0, -0.5])
        scale = torch.tensor([1.0, 2.0, 0.5])
        a, b = loc - 2 * scale, loc + 1.5 * scale
        dist = TruncatedNormal(loc, scale, a, b)
        entropy = dist.entropy()
        assert entropy.shape == dist.batch_shape == (3,)
        # the closed form matches a Monte Carlo estimate of -E[log p(x)]
        torch.manual_seed(0)
        sample = dist.rsample((200_000,))
        torch.testing.assert_close(
            entropy, -dist.log_prob(sample).mean(0), atol=2e-2, rtol=0
        )
        # the standard distribution exposes entropy() too
        std = TruncatedStandardNormal(a, b)
        assert std.entropy().shape == std.batch_shape == (3,)

    @set_composite_lp_aggregate(False)
    @pytest.mark.parametrize("inplace", [True, False, None])
    @pytest.mark.parametrize("module_inplace", [True, False])
    def test_tdprobseq_inplace(self, inplace, module_inplace):
        model = ProbabilisticTensorDictSequential(
            TensorDictModule(
                lambda x: (x + 1, x - 1),
                in_keys=["input"],
                out_keys=[("intermediate", "0"), ("intermediate", "1")],
                inplace=module_inplace,
            ),
            TensorDictModule(
                lambda y0, y1: y0 * y1,
                in_keys=[("intermediate", "0"), ("intermediate", "1")],
                out_keys=["output"],
                inplace=module_inplace,
            ),
            ProbabilisticTensorDictModule(
                in_keys={"logits": "output"},
                out_keys=["sample"],
                return_log_prob=True,
                distribution_class=Categorical,
            ),
            inplace=inplace,
        )
        input = TensorDict(input=torch.zeros((5,)))
        output = model(input)
        assert "sample_log_prob" in output
        assert "sample" in output
        if inplace:
            assert output is input
            assert "input" in output
        else:
            if not module_inplace or inplace is False:
                # In this case, inplace=False and inplace=None have the same behavior
                assert output is not input, (module_inplace, inplace)
                assert "input" not in output, (module_inplace, inplace)
            else:
                # In this case, inplace=False and inplace=None have the same behavior
                assert output is input, (module_inplace, inplace)
                assert "input" in output, (module_inplace, inplace)

        assert "output" in output

    @set_composite_lp_aggregate(False)
    @pytest.mark.parametrize("inplace", [False, "empty"])
    def test_tdprobseq_inplace_false_keeps_input(self, inplace):
        # https://github.com/pytorch/tensordict/issues/2257
        model = ProbabilisticTensorDictSequential(
            TensorDictModule(
                lambda x: x + 1,
                in_keys=["input"],
                out_keys=["output"],
            ),
            ProbabilisticTensorDictModule(
                in_keys={"logits": "output"},
                out_keys=["sample"],
                return_log_prob=True,
                distribution_class=Categorical,
            ),
            inplace=inplace,
        )
        input = TensorDict(input=torch.zeros((5,)))
        output = model(input)
        assert output is not input
        assert set(input.keys()) == {"input"}
        assert {"output", "sample", "sample_log_prob"} <= set(output.keys())

    @pytest.mark.parametrize("return_log_prob", [True, False])
    @set_composite_lp_aggregate(False)
    @pytest.mark.parametrize("num_samples", [2, None, (2,)])
    def test_probabilistic_n_samples(self, return_log_prob, num_samples):
        prob = ProbabilisticTensorDictModule(
            in_keys=["loc"],
            out_keys=["sample"],
            distribution_class=Normal,
            distribution_kwargs={"scale": 1},
            return_log_prob=return_log_prob,
            num_samples=num_samples,
            default_interaction_type="random",
        )
        if num_samples is None:
            num_samples = ()
        elif num_samples == 2:
            num_samples = (2,)
        # alone
        td = TensorDict(loc=torch.randn(3, 4), batch_size=[3])
        td = prob(td)
        assert "sample" in td
        assert td.shape == (*num_samples, 3)
        assert td["sample"].shape == (*num_samples, 3, 4)
        if return_log_prob:
            assert "sample_log_prob" in td
        assert prob.dist_sample_keys == ["sample"]
        assert prob.dist_params_keys == ["loc"]

    @pytest.mark.parametrize("return_log_prob", [True, False])
    @set_composite_lp_aggregate(False)
    @pytest.mark.parametrize("interaction", [None, "mode", "mean", "deterministic"])
    def test_probabilistic_n_samples_non_random(self, return_log_prob, interaction):
        # The deterministic value is repeated num_samples times
        prob = ProbabilisticTensorDictModule(
            in_keys=["loc"],
            out_keys=["sample"],
            distribution_class=Normal,
            distribution_kwargs={"scale": 1},
            return_log_prob=return_log_prob,
            num_samples=3,
        )
        loc = torch.randn(2, 4)
        td = TensorDict(loc=loc, batch_size=[2])
        if interaction is None:
            td = prob(td)
        else:
            with set_interaction_type(interaction):
                td = prob(td)
        assert td.shape == (3, 2)
        assert td["sample"].shape == (3, 2, 4)
        assert (td["sample"] == loc).all()
        if return_log_prob:
            assert td["sample_log_prob"].shape == (3, 2, 4)

    @pytest.mark.parametrize("return_log_prob", [True, False])
    @set_composite_lp_aggregate(False)
    @pytest.mark.parametrize("interaction", [None, "mode", "mean", "deterministic"])
    def test_probabilistic_n_samples_non_random_composite(
        self, return_log_prob, interaction
    ):
        prob = ProbabilisticTensorDictModule(
            in_keys=["params"],
            out_keys=["a", "b"],
            distribution_class=CompositeDistribution,
            distribution_kwargs={"distribution_map": {"a": Normal, "b": Normal}},
            return_log_prob=return_log_prob,
            num_samples=3,
        )
        loc = torch.randn(2, 4)
        params = TensorDict(loc=loc, scale=torch.ones(2, 4), batch_size=[2])
        td = TensorDict(
            params=TensorDict(a=params, b=params.clone(), batch_size=[2]),
            batch_size=[2],
        )
        if interaction is None:
            td = prob(td)
        else:
            with set_interaction_type(interaction):
                td = prob(td)
        assert td.shape == (3, 2)
        for key in ("a", "b"):
            assert td[key].shape == (3, 2, 4)
            assert (td[key] == loc).all()
            if return_log_prob:
                assert td[f"{key}_log_prob"].shape == (3, 2, 4)

    @pytest.mark.parametrize(
        "dist_class", [_TanhNormalJoint, _TanhNormalJointNoRsample]
    )
    @pytest.mark.parametrize("num_samples", [None, 3])
    @set_composite_lp_aggregate(False)
    def test_joint_sample_and_log_prob(self, dist_class, num_samples):
        # The module scores the draw with the distribution's joint method,
        # rsample_and_log_prob or sample_and_log_prob depending on has_rsample
        loc = torch.tensor([[20.0, -20.0]])
        scale = torch.full_like(loc, 0.1)
        module = ProbabilisticTensorDictModule(
            in_keys=["loc", "scale"],
            out_keys=["action"],
            distribution_class=dist_class,
            default_interaction_type="random",
            return_log_prob=True,
            num_samples=num_samples,
        )
        torch.manual_seed(0)
        td = module(TensorDict(loc=loc, scale=scale, batch_size=[1]))
        dist = dist_class(loc, scale)
        joint = (
            dist.rsample_and_log_prob if dist.has_rsample else dist.sample_and_log_prob
        )
        torch.manual_seed(0)
        action, log_prob = joint(module.num_samples or ())
        assert log_prob.isfinite().all()
        assert (td["action"] == action).all()
        torch.testing.assert_close(td["action_log_prob"], log_prob)

    @set_composite_lp_aggregate(False)
    def test_torch_dist_sample_then_log_prob(self):
        # torch distributions have no joint method: the module scores the
        # sample with log_prob
        module = ProbabilisticTensorDictModule(
            in_keys=["loc", "scale"],
            out_keys=["action"],
            distribution_class=Normal,
            default_interaction_type="random",
            return_log_prob=True,
        )
        loc, scale = torch.randn(3, 2), torch.rand(3, 2) + 0.1
        torch.manual_seed(0)
        td = module(TensorDict(loc=loc, scale=scale, batch_size=[3]))
        torch.manual_seed(0)
        action = Normal(loc, scale).rsample()
        assert (td["action"] == action).all()
        torch.testing.assert_close(
            td["action_log_prob"], Normal(loc, scale).log_prob(action)
        )

    @pytest.mark.parametrize("return_log_prob", [True, False])
    def test_not_a_distribution(self, return_log_prob):
        # The check for a joint method must not hide the TypeError for an
        # object that is not a distribution
        class NotADist:
            def __init__(self, loc):
                self.loc = loc

        module = ProbabilisticTensorDictModule(
            in_keys=["loc"],
            out_keys=["action"],
            distribution_class=NotADist,
            default_interaction_type="random",
            return_log_prob=return_log_prob,
        )
        with pytest.raises(TypeError, match="Expected Distribution"):
            module(TensorDict(loc=torch.zeros(3), batch_size=[3]))

    @pytest.mark.parametrize("return_log_prob", [True, False])
    @pytest.mark.parametrize("return_composite", [True, False])
    @pytest.mark.parametrize("default_interaction_type", ["random", "deterministic"])
    @set_composite_lp_aggregate(False)
    def test_probabilistic_seq_n_samples(
        self,
        return_log_prob,
        return_composite,
        default_interaction_type,
    ):
        aggregate_probabilities = composite_lp_aggregate()
        prob = ProbabilisticTensorDictModule(
            in_keys=["loc"],
            out_keys=["sample"],
            distribution_class=Normal,
            distribution_kwargs={"scale": 1},
            return_log_prob=return_log_prob,
            num_samples=2,
            default_interaction_type=default_interaction_type,
        )
        # in a sequence
        seq = ProbabilisticTensorDictSequential(
            TensorDictModule(lambda x: x + 1, in_keys=["x"], out_keys=["loc"]),
            prob,
            return_composite=return_composite,
        )
        td = TensorDict(x=torch.randn(3, 4), batch_size=[3])
        if return_composite:
            assert isinstance(seq.get_dist(td), CompositeDistribution)
        else:
            assert isinstance(seq.get_dist(td), Normal)
        td = seq(td)
        assert "sample" in td
        assert td.shape == (2, 3)
        assert td["sample"].shape == (2, 3, 4)
        if return_log_prob:
            assert "sample_log_prob" in td

        # log-prob from the sequence
        log_prob = seq.log_prob(td)
        if aggregate_probabilities or not return_composite:
            assert isinstance(log_prob, torch.Tensor)
        else:
            assert isinstance(log_prob, TensorDict)
        assert seq.dist_sample_keys == ["sample"]
        assert seq.dist_params_keys == ["loc"]

    @pytest.mark.parametrize("return_log_prob", [True, False])
    @pytest.mark.parametrize("return_composite", [True])
    @pytest.mark.parametrize("default_interaction_type", ["random", "deterministic"])
    @set_composite_lp_aggregate(False)
    def test_intermediate_probabilistic_seq_n_samples(
        self,
        return_log_prob,
        return_composite,
        default_interaction_type,
    ):
        prob = ProbabilisticTensorDictModule(
            in_keys=["loc"],
            out_keys=["sample"],
            distribution_class=Normal,
            distribution_kwargs={"scale": 1},
            return_log_prob=return_log_prob,
            num_samples=2,
            default_interaction_type=default_interaction_type,
        )
        aggregate_probabilities = composite_lp_aggregate()
        # intermediate in a sequence
        seq = ProbabilisticTensorDictSequential(
            TensorDictModule(lambda x: x + 1, in_keys=["x"], out_keys=["loc"]),
            prob,
            TensorDictModule(
                lambda x: x + 1, in_keys=["sample"], out_keys=["new_sample"]
            ),
            return_composite=return_composite,
        )
        td = TensorDict(x=torch.randn(3, 4), batch_size=[3])
        assert isinstance(seq.get_dist(td), CompositeDistribution)
        td = seq(td)
        assert "sample" in td
        assert td.shape == (2, 3)
        assert td["sample"].shape == (2, 3, 4)
        if return_log_prob:
            assert "sample_log_prob" in td

        # log-prob from the sequence
        log_prob = seq.log_prob(td)
        if aggregate_probabilities or not return_composite:
            assert isinstance(log_prob, torch.Tensor)
        else:
            assert isinstance(log_prob, TensorDict)
        assert seq.dist_sample_keys == ["sample"]
        assert seq.dist_params_keys == ["loc"]

    @pytest.mark.parametrize(
        "log_prob_key",
        [
            None,
            "sample_log_prob",
            ("nested", "sample_log_prob"),
            ("data", "sample_log_prob"),
        ],
    )
    @set_composite_lp_aggregate(False)  # not a legacy test
    def test_nested_keys_probabilistic_delta(self, log_prob_key):
        policy_module = TensorDictModule(
            nn.Linear(1, 1), in_keys=[("data", "states")], out_keys=[("data", "param")]
        )
        td = TensorDict(
            {"data": TensorDict({"states": torch.zeros(3, 4, 1)}, [3, 4])}, [3]
        )

        module = ProbabilisticTensorDictModule(
            in_keys=[("data", "param")],
            out_keys=[("data", "action")],
            distribution_class=Delta,
            return_log_prob=True,
            log_prob_key=log_prob_key,
        )
        assert module.dist_sample_keys == [("data", "action")]
        assert module.dist_params_keys == [("data", "param")]
        td_out = module(policy_module(td))
        assert td_out["data", "action"].shape == (3, 4, 1)
        if log_prob_key:
            assert td_out[log_prob_key].shape == (3, 4)
        else:
            assert td_out[module.log_prob_key].shape == (3, 4)

        module = ProbabilisticTensorDictModule(
            in_keys={"param": ("data", "param")},
            out_keys=[("data", "action")],
            distribution_class=Delta,
            return_log_prob=True,
            log_prob_key=log_prob_key,
        )
        assert module.dist_sample_keys == [("data", "action")]
        assert module.dist_params_keys == [("data", "param")]
        td_out = module(policy_module(td))
        assert td_out["data", "action"].shape == (3, 4, 1)
        if log_prob_key:
            assert td_out[log_prob_key].shape == (3, 4)
        else:
            assert td_out[module.log_prob_key].shape == (3, 4)

    @pytest.mark.parametrize(
        "log_prob_key",
        [
            None,
            "sample_log_prob",
            ("nested", "sample_log_prob"),
            ("data", "sample_log_prob"),
        ],
    )
    @set_composite_lp_aggregate(False)
    def test_nested_keys_probabilistic_normal(self, log_prob_key):
        loc_module = TensorDictModule(
            nn.Linear(1, 1),
            in_keys=[("data", "states")],
            out_keys=[("data", "loc")],
        )
        scale_module = TensorDictModule(
            nn.Linear(1, 1),
            in_keys=[("data", "states")],
            out_keys=[("data", "scale")],
        )
        scale_module.module.weight.data.abs_()
        scale_module.module.bias.data.abs_()
        td = TensorDict(
            {"data": TensorDict({"states": torch.zeros(3, 4, 1)}, [3, 4])}, [3]
        )

        module = ProbabilisticTensorDictModule(
            in_keys=[("data", "loc"), ("data", "scale")],
            out_keys=[("data", "action")],
            distribution_class=Normal,
            return_log_prob=True,
            log_prob_key=log_prob_key,
        )
        td_out = module(loc_module(scale_module(td)))
        assert td_out["data", "action"].shape == (3, 4, 1)
        if log_prob_key:
            assert td_out[log_prob_key].shape == (3, 4, 1)
        else:
            assert td_out[module.log_prob_key].shape == (3, 4, 1)

        module = ProbabilisticTensorDictModule(
            in_keys={"loc": ("data", "loc"), "scale": ("data", "scale")},
            out_keys=[("data", "action")],
            distribution_class=Normal,
            return_log_prob=True,
            log_prob_key=log_prob_key,
        )
        td_out = module(loc_module(scale_module(td)))
        assert td_out["data", "action"].shape == (3, 4, 1)
        if log_prob_key:
            assert td_out[log_prob_key].shape == (3, 4, 1)
        else:
            assert td_out[module.log_prob_key].shape == (3, 4, 1)

    def test_index_prob_seq(self):
        m0 = ProbabilisticTensorDictModule(
            in_keys=["loc"], out_keys=["sample"], distribution_class=Normal
        )
        m1 = TensorDictModule(lambda x: x, in_keys=["other"], out_keys=["something"])
        m2 = ProbabilisticTensorDictModule(
            in_keys=["scale"], out_keys=["sample2"], distribution_class=Normal
        )
        seq = ProbabilisticTensorDictSequential(m0, m1, m2)
        assert isinstance(seq[0], ProbabilisticTensorDictModule)
        assert isinstance(seq[:2], TensorDictSequential)
        assert isinstance(seq[-2:], ProbabilisticTensorDictSequential)

        seq = ProbabilisticTensorDictSequential(m0, m1, m2, return_composite=True)
        assert isinstance(seq[0], ProbabilisticTensorDictModule)
        assert isinstance(seq[:2], ProbabilisticTensorDictSequential)
        assert isinstance(seq[-2:], ProbabilisticTensorDictSequential)

    @pytest.mark.parametrize("return_composite", [False, True])
    def test_prob_seq_subsequence_keeps_options(self, return_composite):
        loc = TensorDictModule(lambda x: x + 1, ["x"], ["loc"])
        prob0 = ProbabilisticTensorDictModule(
            in_keys=["loc"],
            out_keys=["sample0"],
            distribution_class=Normal,
            distribution_kwargs={"scale": 1.0},
        )
        prob1 = ProbabilisticTensorDictModule(
            in_keys={"loc": "sample0"},
            out_keys=["sample1"],
            distribution_class=Normal,
            distribution_kwargs={"scale": 1.0},
        )
        seq = ProbabilisticTensorDictSequential(
            loc,
            prob0,
            prob1,
            return_composite=return_composite,
            partial_tolerant=True,
            inplace=False,
        )
        for sub in (seq.select_subsequence(out_keys=["sample0"]), seq[1:], seq[:1]):
            assert sub.partial_tolerant is True
            assert sub.inplace is False

    @pytest.mark.skipif(IS_FB, reason="Not working within fbcode")
    def test_no_warning_single_key(self):
        # Check that there is no warning if the number of out keys is 1 and sample log prob is set
        torch.manual_seed(0)
        with set_composite_lp_aggregate(None):
            mod = ProbabilisticTensorDictModule(
                in_keys=["loc", "scale"],
                distribution_class=torch.distributions.Normal,
                out_keys=[("an", "action")],
                log_prob_key="sample_log_prob",
                return_log_prob=True,
            )
            td = TensorDict(loc=torch.randn(()), scale=torch.rand(()))
            mod(td.copy())
            mod.log_prob(mod(td.copy()))
            mod.log_prob_key

            # Don't set the key and trigger the warning
            mod = ProbabilisticTensorDictModule(
                in_keys=["loc", "scale"],
                distribution_class=torch.distributions.Normal,
                out_keys=[("an", "action")],
                return_log_prob=True,
            )
            mod(td.copy())
            mod.log_prob(mod(td.copy()))
            mod.log_prob_key

            # add another variable, and trigger the warning
            mod = ProbabilisticTensorDictModule(
                in_keys=["params"],
                distribution_class=CompositeDistribution,
                distribution_kwargs={
                    "distribution_map": {
                        "dirich": torch.distributions.Dirichlet,
                        "categ": torch.distributions.Categorical,
                    }
                },
                out_keys=[("dirich", "categ")],
                return_log_prob=True,
            )
            td = TensorDict(
                params=TensorDict(
                    dirich=TensorDict(
                        concentration=torch.rand(
                            (
                                10,
                                11,
                            )
                        )
                    ),
                    categ=TensorDict(logits=torch.rand((5,))),
                )
            )
            mod(td.copy())
            mod.log_prob(mod(td.copy()))
            mod.log_prob_key

    @pytest.mark.parametrize("error", [NotImplementedError, AttributeError])
    def test_mean_falls_back_to_empirical_estimate(self, error):
        class BrokenMeanNormal(Normal):
            @property
            def mean(self):
                raise error

        n_empirical_estimate = 8
        module = ProbabilisticTensorDictModule(
            in_keys=["loc", "scale"],
            out_keys=["sample"],
            distribution_class=BrokenMeanNormal,
            default_interaction_type="mean",
            n_empirical_estimate=n_empirical_estimate,
        )
        td = TensorDict(loc=torch.zeros(4), scale=torch.ones(4))
        torch.manual_seed(0)
        sample = module(td)["sample"]
        torch.manual_seed(0)
        dist = BrokenMeanNormal(td["loc"], td["scale"])
        expected = dist.rsample((n_empirical_estimate,)).mean(0)
        torch.testing.assert_close(sample, expected)

    def test_mean_does_not_sample_when_implemented(self):
        module = ProbabilisticTensorDictModule(
            in_keys=["loc", "scale"],
            out_keys=["sample"],
            distribution_class=Normal,
            default_interaction_type="mean",
        )
        td = TensorDict(loc=torch.tensor([1.0, 2.0, 3.0]), scale=torch.ones(3))
        torch.manual_seed(0)
        state_before = torch.get_rng_state()
        sample = module(td)["sample"]
        assert torch.equal(torch.get_rng_state(), state_before)
        assert torch.equal(sample, td["loc"])

    @pytest.mark.parametrize("param", ["logits", "probs"])
    def test_onehot_categorical_mode_ties(self, param):
        # Tied logits, e.g. from a zero-initialised head, give the first
        # maximum, as torch's OneHotCategorical does (pytorch/tensordict#2145).
        logits = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, 0.0], [0.3, 2.0, 1.0]])
        expected = torch.tensor([[1, 0, 0], [1, 0, 0], [0, 1, 0]])
        kwargs = {param: logits if param == "logits" else logits.softmax(-1)}
        dist = OneHotCategorical(**kwargs)
        assert dist.mode.dtype == torch.long
        assert torch.equal(dist.mode, expected)
        assert torch.equal(dist.deterministic_sample, expected)
        assert torch.equal(dist.mode, distributions.OneHotCategorical(**kwargs).mode)
        module = ProbabilisticTensorDictModule(
            in_keys=[param],
            out_keys=["action"],
            distribution_class=OneHotCategorical,
        )
        td = module(TensorDict(kwargs, batch_size=[3]))
        assert torch.equal(td["action"], expected)

    def test_deterministic_sample_read_once(self):
        reads = []

        class CountingDelta(Delta):
            @property
            def deterministic_sample(self):
                reads.append(None)
                return super().deterministic_sample

        module = ProbabilisticTensorDictModule(
            in_keys=["param"],
            out_keys=["out"],
            distribution_class=CountingDelta,
            default_interaction_type="deterministic",
        )
        td = module(TensorDict(param=torch.ones(3)))
        assert torch.equal(td["out"], torch.ones(3))
        assert len(reads) == 1

    @pytest.mark.parametrize("param", ["logits", "probs"])
    def test_onehot_categorical_rsample(self, param):
        torch.manual_seed(0)
        logits = torch.randn(3, 4, requires_grad=True)
        if param == "logits":
            dist = OneHotCategorical(logits=logits)
        else:
            dist = OneHotCategorical(probs=logits.softmax(-1))
        assert dist.rsample().shape == (3, 4)
        sample = dist.rsample((2,))
        assert sample.shape == (2, 3, 4)
        assert ((sample == 0) | (sample == 1)).all()
        assert (sample.sum(-1) == 1).all()
        (sample * torch.arange(1.0, 5.0)).sum().backward()
        assert logits.grad is not None
        assert logits.grad.abs().sum() > 0

    @pytest.mark.parametrize("base", ["Delta", "LogisticNormal"])
    def test_deterministic_sample_independent(self, base):
        # Independent has no deterministic_sample, and the register maps its
        # base to DETERMINISTIC: the module uses the base's deterministic_sample.
        def distribution_class(param):
            if base == "Delta":
                base_dist = Delta(param)
            else:
                base_dist = distributions.LogisticNormal(param, torch.ones_like(param))
            return distributions.Independent(base_dist, 1)

        module = ProbabilisticTensorDictModule(
            in_keys=["param"],
            out_keys=["sample"],
            distribution_class=distribution_class,
            default_interaction_type=InteractionType.DETERMINISTIC,
        )
        td = TensorDict(param=torch.randn(3, 4, 2), batch_size=[3])
        sample = module(td)["sample"]
        expected = distribution_class(td["param"]).base_dist.deterministic_sample
        torch.testing.assert_close(sample, expected)

    # ------------------------------------------------------------------
    # generator argument: Generator object, int seed, and tensordict-key forms
    # ------------------------------------------------------------------
    @staticmethod
    def _make_normal(generator=None, default_interaction_type="random"):
        return ProbabilisticTensorDictModule(
            in_keys=["loc"],
            out_keys=["sample"],
            distribution_class=Normal,
            distribution_kwargs={"scale": 1.0},
            default_interaction_type=default_interaction_type,
            generator=generator,
        )

    def test_generator_module_level_generator(self):
        """Two actors with same-seeded Generators should produce identical samples."""
        g1 = torch.Generator().manual_seed(0)
        g2 = torch.Generator().manual_seed(0)
        m1 = self._make_normal(generator=g1)
        m2 = self._make_normal(generator=g2)
        # Set the global RNG to a different state to make sure we're not relying on it
        torch.manual_seed(999)
        s1 = m1(TensorDict(loc=torch.zeros(4)))["sample"].clone()
        s2 = m2(TensorDict(loc=torch.zeros(4)))["sample"].clone()
        assert torch.equal(s1, s2)

    def test_generator_advances_in_place(self):
        """Consecutive calls advance the generator's stream."""
        g = torch.Generator().manual_seed(0)
        m = self._make_normal(generator=g)
        s1 = m(TensorDict(loc=torch.zeros(4)))["sample"].clone()
        s2 = m(TensorDict(loc=torch.zeros(4)))["sample"].clone()
        assert not torch.equal(s1, s2)

    def test_generator_int_seed_equivalent_to_generator(self):
        """Module-level int seed is shorthand for Generator().manual_seed(int)."""
        m_int = self._make_normal(generator=0)
        m_gen = self._make_normal(generator=torch.Generator().manual_seed(0))
        s_int = m_int(TensorDict(loc=torch.zeros(4)))["sample"].clone()
        s_gen = m_gen(TensorDict(loc=torch.zeros(4)))["sample"].clone()
        assert torch.equal(s_int, s_gen)

    def test_generator_isolates_global_rng(self):
        """Sampling with a generator must not advance the global RNG."""
        g = torch.Generator().manual_seed(0)
        m = self._make_normal(generator=g)
        torch.manual_seed(1234)
        before = torch.get_rng_state()
        m(TensorDict(loc=torch.zeros(4)))
        after = torch.get_rng_state()
        assert torch.equal(before, after)

    def test_generator_independent_streams(self):
        """Two same-seeded Generators on two actors stay synchronized only if used
        independently and identically; sampling on one must not perturb the other."""
        g1 = torch.Generator().manual_seed(0)
        g2 = torch.Generator().manual_seed(0)
        m1 = self._make_normal(generator=g1)
        m2 = self._make_normal(generator=g2)
        # Sample once on m1, then both — m2's first sample should match m1's first.
        s1a = m1(TensorDict(loc=torch.zeros(4)))["sample"].clone()
        s2a = m2(TensorDict(loc=torch.zeros(4)))["sample"].clone()
        assert torch.equal(s1a, s2a)
        s1b = m1(TensorDict(loc=torch.zeros(4)))["sample"].clone()
        s2b = m2(TensorDict(loc=torch.zeros(4)))["sample"].clone()
        assert torch.equal(s1b, s2b)
        assert not torch.equal(s1a, s1b)

    def test_generator_td_key_generator_form(self):
        """Generator passed via tensordict key works like a module-level Generator."""
        m_key = self._make_normal(generator="rng")
        td = TensorDict(loc=torch.zeros(4))
        td["rng"] = NonTensorData(torch.Generator().manual_seed(0))
        s_key = m_key(td)["sample"].clone()
        m_ref = self._make_normal(generator=torch.Generator().manual_seed(0))
        s_ref = m_ref(TensorDict(loc=torch.zeros(4)))["sample"].clone()
        assert torch.equal(s_key, s_ref)

    def test_generator_td_key_int_seed_writeback(self):
        """Int seed in the tensordict is treated as a stream-key: each call seeds a
        fresh Generator, samples, then writes the next seed back to the tensordict."""
        m = self._make_normal(generator="rng")

        # Two independent runs starting from the same seed must produce the same
        # trajectory.
        def run(initial_seed, n_steps):
            td = TensorDict(loc=torch.zeros(4))
            td["rng"] = NonTensorData(initial_seed)
            samples = []
            for _ in range(n_steps):
                out = m(td)
                samples.append(out["sample"].clone())
            return samples, td["rng"]

        traj_a, last_a = run(42, 3)
        traj_b, last_b = run(42, 3)
        for a, b in zip(traj_a, traj_b):
            assert torch.equal(a, b)
        assert last_a == last_b
        # And consecutive samples in a trajectory differ.
        assert not torch.equal(traj_a[0], traj_a[1])
        assert not torch.equal(traj_a[1], traj_a[2])
        # And different starting seeds give different trajectories.
        traj_c, _ = run(43, 3)
        assert not torch.equal(traj_a[0], traj_c[0])

    def test_generator_td_key_tensor_seed(self):
        """A scalar Tensor seed in the tensordict round-trips as a Tensor."""
        m = self._make_normal(generator="rng")
        td = TensorDict(loc=torch.zeros(4), rng=torch.tensor(7, dtype=torch.int64))
        m(td)
        assert isinstance(td["rng"], torch.Tensor)
        assert td["rng"].dtype == torch.int64
        assert int(td["rng"].item()) != 7  # Got advanced.

    def test_generator_no_overhead_when_unset(self):
        """generator=None must leave the global-RNG path untouched."""
        m = self._make_normal(generator=None)
        torch.manual_seed(0)
        s1 = m(TensorDict(loc=torch.zeros(4)))["sample"].clone()
        torch.manual_seed(0)
        s2 = m(TensorDict(loc=torch.zeros(4)))["sample"].clone()
        assert torch.equal(s1, s2)

    def test_generator_invalid_type(self):
        with pytest.raises(TypeError, match="generator must be"):
            ProbabilisticTensorDictModule(
                in_keys=["loc"],
                out_keys=["sample"],
                distribution_class=Normal,
                distribution_kwargs={"scale": 1.0},
                generator=1.5,
            )

    def test_generator_nested_key(self):
        """The generator NestedKey can be a tuple."""
        m = ProbabilisticTensorDictModule(
            in_keys=["loc"],
            out_keys=["sample"],
            distribution_class=Normal,
            distribution_kwargs={"scale": 1.0},
            default_interaction_type="random",
            generator=("meta", "rng"),
        )
        td = TensorDict(loc=torch.zeros(4))
        td["meta", "rng"] = NonTensorData(123)
        m(td)
        # Stream-key was written back at the nested location.
        assert td["meta", "rng"] != 123

    def test_generator_no_op_for_mode(self):
        """MODE doesn't sample, so the generator is irrelevant and not advanced."""
        g = torch.Generator().manual_seed(0)
        state_before = g.get_state().clone()
        m = self._make_normal(generator=g, default_interaction_type="mode")
        m(TensorDict(loc=torch.tensor([1.0, 2.0, 3.0])))
        assert torch.equal(g.get_state(), state_before)

    def test_generator_categorical_uses_sample_path(self):
        """Discrete distributions go through dist.sample (no rsample); generator must
        still produce reproducible results."""
        g1 = torch.Generator().manual_seed(0)
        g2 = torch.Generator().manual_seed(0)
        m1 = ProbabilisticTensorDictModule(
            in_keys={"logits": "logits"},
            out_keys=["sample"],
            distribution_class=Categorical,
            default_interaction_type="random",
            generator=g1,
        )
        m2 = ProbabilisticTensorDictModule(
            in_keys={"logits": "logits"},
            out_keys=["sample"],
            distribution_class=Categorical,
            default_interaction_type="random",
            generator=g2,
        )
        logits = torch.zeros(8, 4)
        s1 = m1(TensorDict(logits=logits))["sample"].clone()
        s2 = m2(TensorDict(logits=logits))["sample"].clone()
        assert torch.equal(s1, s2)

    def test_generator_in_sequential(self):
        """ProbabilisticActor inheritance: generator threads through Sequential."""
        prob = ProbabilisticTensorDictModule(
            in_keys={"loc": "loc"},
            out_keys=["sample"],
            distribution_class=Normal,
            distribution_kwargs={"scale": 1.0},
            default_interaction_type="random",
            generator=torch.Generator().manual_seed(0),
        )
        seq1 = ProbabilisticTensorDictSequential(
            TensorDictModule(lambda x: x, in_keys=["x"], out_keys=["loc"]),
            prob,
        )
        prob2 = ProbabilisticTensorDictModule(
            in_keys={"loc": "loc"},
            out_keys=["sample"],
            distribution_class=Normal,
            distribution_kwargs={"scale": 1.0},
            default_interaction_type="random",
            generator=torch.Generator().manual_seed(0),
        )
        seq2 = ProbabilisticTensorDictSequential(
            TensorDictModule(lambda x: x, in_keys=["x"], out_keys=["loc"]),
            prob2,
        )
        td = TensorDict(x=torch.zeros(4))
        s1 = seq1(td.copy())["sample"].clone()
        s2 = seq2(td.copy())["sample"].clone()
        assert torch.equal(s1, s2)

    def test_default_out_key_is_not_written(self):
        # Without out_keys, the sample is not written at "_" (#2971)
        td = TensorDict(loc=torch.zeros(3), scale=torch.ones(3))
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            module = ProbabilisticTensorDictModule(
                in_keys=["loc", "scale"], distribution_class=Normal
            )
            module.get_dist(td)
            explicit = ProbabilisticTensorDictModule(
                in_keys=["loc", "scale"], out_keys=["_"], distribution_class=Normal
            )
            assert "_" in explicit(td.clone()).keys()
            assert module.out_keys == ["_"]
            assert set(module(td.clone()).keys()) == {"loc", "scale"}
        assert not record


class TestEnsembleModule:
    def test_init(self):
        """Ensure that we correctly initialize copied weights s.t. they are not identical
        to the original weights."""
        torch.manual_seed(0)
        module = TensorDictModule(
            nn.Sequential(
                nn.Linear(2, 3),
                nn.ReLU(),
                nn.Linear(3, 1),
            ),
            in_keys=["a"],
            out_keys=["b"],
        )
        mod = EnsembleModule(module, num_copies=2)
        for param in mod.params_td.values(True, True):
            p0, p1 = param.unbind(0)
            assert not torch.allclose(p0, p1), (
                f"Ensemble params were not initialized correctly {p0}, {p1}"
            )

    @pytest.mark.skipif(PYTORCH_TEST_FBCODE, reason="vmap now working in fbcode")
    @pytest.mark.parametrize(
        "net",
        [
            nn.Linear(1, 1),
            nn.Sequential(nn.Linear(1, 1)),
            nn.Sequential(nn.Linear(1, 1), nn.ReLU(), nn.Linear(1, 1)),
        ],
    )
    def test_siso_forward(self, net):
        """Ensure that forward works for a single input and output"""
        module = TensorDictModule(
            net,
            in_keys=["bork"],
            out_keys=["dork"],
        )
        mod = EnsembleModule(module, num_copies=2)
        td = TensorDict({"bork": torch.randn(5, 1)}, batch_size=[5])
        out = mod(td)
        assert "dork" in out.keys(), "Ensemble forward failed to write keys"
        assert out["dork"].shape == torch.Size([2, 5, 1]), (
            "Ensemble forward failed to expand input"
        )
        outs = out["dork"].unbind(0)
        assert not torch.allclose(outs[0], outs[1]), "Outputs should be different"

    @pytest.mark.parametrize("expand_input", [True, False])
    def test_pickle(self, expand_input):
        # Pickling an ensemble raised. The loaded one runs its own module: eval()
        # on it turns off its dropout, which raises under vmap in training mode.
        module = TensorDictModule(
            nn.Sequential(nn.Linear(4, 3), nn.Dropout(0.5)),
            in_keys=["a"],
            out_keys=["b"],
        )
        ensemble = EnsembleModule(module, num_copies=2, expand_input=expand_input)
        loaded = pickle.loads(pickle.dumps(ensemble)).eval()
        assert ensemble.training
        batch_size = [5] if expand_input else [2, 5]
        td = TensorDict(a=torch.randn(*batch_size, 4), batch_size=batch_size)
        out = loaded(td.copy())
        torch.testing.assert_close(out["b"], ensemble.eval()(td.copy())["b"])

    def test_deepcopy_module_that_keeps_a_function(self):
        # The lambda still calls the layer of the original after a deep copy. The
        # copy of the ensemble must use its own parameters all the same.
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(4, 3)
                self.function = lambda x: self.linear(x)

            def forward(self, x):
                return self.function(x)

        ensemble = EnsembleModule(
            TensorDictModule(Net(), in_keys=["a"], out_keys=["b"]), num_copies=2
        )
        copied = copy.deepcopy(ensemble)
        td = TensorDict(a=torch.randn(5, 4), batch_size=[5])
        torch.testing.assert_close(copied(td.copy())["b"], ensemble(td.copy())["b"])
        with torch.no_grad():
            for param in copied.params_td.parameters():
                param.zero_()
        assert (copied(td.copy())["b"] == 0).all()
        assert (ensemble(td.copy())["b"] != 0).any()

    @pytest.mark.skipif(PYTORCH_TEST_FBCODE, reason="vmap now working in fbcode")
    @pytest.mark.parametrize(
        "net",
        [
            nn.Linear(1, 1),
            nn.Sequential(nn.Linear(1, 1)),
            nn.Sequential(nn.Linear(1, 1), nn.ReLU(), nn.Linear(1, 1)),
        ],
    )
    def test_chained_ensembles(self, net):
        """Ensure that the expand_input argument works"""
        module = TensorDictModule(net, in_keys=["bork"], out_keys=["dork"])
        next_module = TensorDictModule(
            copy.deepcopy(net), in_keys=["dork"], out_keys=["spork"]
        )
        e0 = EnsembleModule(module, num_copies=4, expand_input=True)
        e1 = EnsembleModule(next_module, num_copies=4, expand_input=False)
        seq = TensorDictSequential(e0, e1)
        td = TensorDict({"bork": torch.randn(5, 1)}, batch_size=[5])
        out = seq(td)

        for out_key in ["dork", "spork"]:
            assert out_key in out.keys(), f"Ensemble forward failed to write {out_key}"
            assert out[out_key].shape == torch.Size([4, 5, 1]), (
                f"Ensemble forward failed to expand input for {out_key}"
            )
            same_outputs = torch.isclose(
                out[out_key].repeat(4, 1, 1), out[out_key].repeat_interleave(4, dim=0)
            ).reshape(4, 4, 5, 1)
            mask_out_diags = torch.eye(4).logical_not()
            assert not torch.any(same_outputs[mask_out_diags]), (
                f"Module ensemble outputs should be different for {out_key}"
            )

    def test_reset_once(self):
        """Ensure we only call reset_parameters() once per ensemble member"""
        lin = nn.Linear(1, 1)
        lin.reset_parameters = unittest.mock.Mock()
        module = TensorDictModule(
            nn.Sequential(lin),
            in_keys=["a"],
            out_keys=["b"],
        )
        EnsembleModule(module, num_copies=2)
        assert lin.reset_parameters.call_count == 2, (
            f"Reset parameters called {lin.reset_parameters.call_count} times should be 2"
        )

    @pytest.mark.skipif(PYTORCH_TEST_FBCODE, reason="vmap now working in fbcode")
    def test_integer_buffer(self):
        # #3462: building an ensemble of a module with an integer buffer used to raise
        class Counter(nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = nn.Linear(3, 4)
                self.register_buffer("steps", torch.zeros((), dtype=torch.long))

            def forward(self, x):
                return self.lin(x) + self.steps

        torch.manual_seed(0)
        module = TensorDictModule(Counter(), in_keys=["x"], out_keys=["y"])
        ens = EnsembleModule(module, num_copies=3)
        steps = ens.params_td["module", "steps"]
        assert steps.dtype == torch.long
        assert steps.shape == (3,)
        assert not steps.requires_grad
        weight = ens.params_td["module", "lin", "weight"]
        assert weight.requires_grad
        assert (weight[0] != weight[1:]).any(dim=(-2, -1)).all()
        out = ens(TensorDict({"x": torch.randn(5, 3)}, batch_size=[5]))
        assert out["y"].shape == (3, 5, 4)
        out["y"].sum().backward()
        assert weight.grad is not None

    @pytest.mark.skipif(PYTORCH_TEST_FBCODE, reason="vmap now working in fbcode")
    @pytest.mark.parametrize("nested", [False, True])
    def test_float_buffer(self, nested):
        # #4013: a float buffer of the module became a parameter of the ensemble,
        # so an optimizer changed it.
        class Rescale(nn.Module):
            def __init__(self):
                super().__init__()
                weight, scale = nn.Parameter(torch.ones(2)), torch.full((2,), 10.0)
                if nested:
                    self.state = TensorDictParams(
                        TensorDict(weight=weight, scale=nn.Buffer(scale))
                    )
                else:
                    self.weight = weight
                    self.register_buffer("scale", scale)

            def forward(self, x):
                if nested:
                    return x * self.state["weight"] / self.state["scale"]
                return x * self.weight / self.scale

        module = TensorDictModule(Rescale(), in_keys=["x"], out_keys=["y"])
        ens = EnsembleModule(module, num_copies=2)
        params = ens.params_td
        prefix = "module.state." if nested else "module."
        assert [name for name, _ in params.named_parameters()] == [prefix + "weight"]
        assert [name for name, _ in params.named_buffers()] == [prefix + "scale"]
        assert not any("scale" in name for name, _ in ens.named_parameters())
        assert f"params_td.{prefix}scale" in ens.state_dict()

        optim = torch.optim.SGD(ens.parameters(), lr=1.0)
        ens(TensorDict(x=torch.ones(5, 2), batch_size=[5]))["y"].sum().backward()
        optim.step()
        assert (params.get_buffer(prefix + "scale") == 10).all()
        assert (params.get_parameter(prefix + "weight") != 1).all()

        # The buffer stays one through a pickle and a cast
        for other in (pickle.loads(pickle.dumps(params)), params.to(torch.double)):
            assert [name for name, _ in other.named_buffers()] == [prefix + "scale"]

    @pytest.mark.parametrize("requires_grad", [False, True])
    @pytest.mark.parametrize("swap", ["to_module", "functional_call"])
    def test_plain_tensor_parameters(self, swap, requires_grad):
        # #4013: a tensor that the module registers as a parameter is one in the
        # ensemble, also if it is a plain tensor, or tied to a buffer.
        class Net(nn.Linear):
            def __init__(self):
                super().__init__(2, 2)
                self.register_buffer("scale", torch.ones(2))
                self.register_buffer("scale_too", self.scale)
                self.register_buffer("row", self.weight[0])
                self.register_buffer("tied", self.bias)

            def forward(self):
                module = TensorDictModule(self, in_keys=["x"], out_keys=["y"])
                return EnsembleModule(module, num_copies=2).params_td

        net = Net()
        if swap == "to_module":
            values = TensorDict.from_module(net).data.clone()
            values.requires_grad_(requires_grad)
            with values.to_module(net):
                params = net()
        else:
            values = {
                name: param.detach().clone().requires_grad_(requires_grad)
                for name, param in net.named_parameters()
            }
            params = torch.func.functional_call(net, values)
        names = {name for name, _ in params.named_parameters()}
        assert {"module.weight", "module.bias"} <= names
        names = {name for name, _ in params.named_buffers()}
        assert {"module.scale", "module.scale_too", "module.row"} <= names

    def test_float_buffer_load_parameter(self):
        # #4013: a state dict of an ensemble whose buffers were parameters loads
        module = TensorDictModule(nn.BatchNorm1d(2), in_keys=["x"], out_keys=["y"])
        ens = EnsembleModule(module, num_copies=2)
        state_dict = {
            key: nn.Parameter(torch.full_like(value, 3.0))
            if value.is_floating_point()
            else value
            for key, value in ens.state_dict().items()
        }
        ens.load_state_dict(state_dict, strict=True)
        assert (ens.params_td["module", "running_mean"] == 3).all()
        names = [name for name, _ in ens.params_td.named_parameters()]
        assert names == ["module.weight", "module.bias"]

    @pytest.mark.skipif(PYTORCH_TEST_FBCODE, reason="vmap now working in fbcode")
    @pytest.mark.parametrize("expand_input", [True, False])
    def test_batch_norm(self, expand_input):
        # #4013: the running statistics required gradients, so the call raised
        module = TensorDictModule(nn.BatchNorm1d(2), in_keys=["x"], out_keys=["y"])
        ens = EnsembleModule(module, num_copies=3, expand_input=expand_input)
        norms = [nn.BatchNorm1d(2) for _ in range(3)]
        x = torch.randn(4, 2) if expand_input else torch.randn(3, 4, 2)
        data = TensorDict(x=x, batch_size=x.shape[:-1])
        xs = [x] * 3 if expand_input else x
        # train() updates the statistics of each copy, and eval() reads them
        for training in (True, False):
            ens.train(training)
            expected = torch.stack([m.train(training)(x) for m, x in zip(norms, xs)])
            torch.testing.assert_close(ens(data.copy())["y"], expected)
            stats = torch.stack([m.running_mean for m in norms])
            torch.testing.assert_close(ens.params_td["module", "running_mean"], stats)
        assert (module.module.running_mean == 0).all()

    @pytest.mark.skipif(PYTORCH_TEST_FBCODE, reason="vmap now working in fbcode")
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.cfloat])
    def test_trains_other_dtypes(self, dtype):
        # #4140: a bfloat16 or complex parameter became a buffer of the ensemble,
        # so an optimizer did not train it
        torch.manual_seed(0)
        net = nn.Sequential(nn.Linear(2, 3, dtype=dtype), nn.Linear(3, 1, dtype=dtype))
        net[0].register_buffer("scale", torch.ones(3, dtype=dtype))
        module = TensorDictModule(net, in_keys=["x"], out_keys=["y"])
        ens = EnsembleModule(module, num_copies=2)
        params = ens.params_td
        for method in ("named_parameters", "named_buffers"):
            names = [name for name, _ in getattr(params, method)()]
            assert names == [name for name, _ in getattr(module, method)()]
        before = params.data.clone()
        optim = torch.optim.SGD(ens.parameters(), lr=1.0)
        data = TensorDict(x=torch.ones(5, 2, dtype=dtype), batch_size=[5])
        ens(data)["y"].abs().sum().backward()
        optim.step()
        for name, param in params.named_parameters():
            key = tuple(name.split("."))
            assert param.dtype == dtype
            assert (param != before[key]).any(), name

        # The parameters stay parameters through a pickle and a deep copy
        for other in (pickle.loads(pickle.dumps(params)), copy.deepcopy(params)):
            assert all(param.requires_grad for param in other.parameters())
            assert len(list(other.parameters())) == 4

    def test_other_dtypes_load_buffers(self):
        # #4140: a state dict of an ensemble whose parameters were buffers loads
        net = nn.Linear(2, 3, dtype=torch.bfloat16)
        ens = EnsembleModule(TensorDictModule(net, ["x"], ["y"]), num_copies=2)
        state_dict = {
            key: nn.Buffer(torch.full_like(value, 3.0))
            for key, value in ens.state_dict().items()
        }
        assert list(state_dict) == [
            f"{prefix}.module.{name}"
            for prefix in ("module", "params_td")
            for name in ("weight", "bias")
        ]
        ens.load_state_dict(state_dict, strict=True)
        for param in ens.params_td.parameters():
            assert param.requires_grad
            assert (param == 3).all()
        assert not list(ens.params_td.buffers())

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.int8])
    def test_other_dtypes_frozen(self, dtype):
        # #4140: a frozen parameter of these dtypes is not trained
        net = nn.Linear(2, 3)
        frozen = nn.Parameter(torch.ones(3, dtype=dtype), requires_grad=False)
        net.register_parameter("frozen", frozen)
        ens = EnsembleModule(TensorDictModule(net, ["x"], ["y"]), num_copies=2)
        stacked = ens.params_td["module", "frozen"]
        assert not stacked.requires_grad
        assert stacked.dtype == dtype
        assert (stacked == 1).all()
        trained = [p for p in ens.params_td.parameters() if p.requires_grad]
        assert len(trained) == 2

    @pytest.mark.skipif(PYTORCH_TEST_FBCODE, reason="vmap now working in fbcode")
    @pytest.mark.parametrize(
        "change", ["freeze", "buffer", "integer", "delete", "lock", "memmap"]
    )
    def test_other_dtypes_reset_of_subclass(self, change):
        # #4140: what the reset of a subclass does to the bfloat16 parameters of a
        # layer holds, while the ones of the other layer train
        class Ensemble(EnsembleModule):
            def reset_parameters_recursive(self, parameters=None):
                result = super().reset_parameters_recursive(parameters)
                if parameters.ndim == 0:
                    return result
                key = ("module", "0", "bias")
                bias = parameters[key]
                if change == "freeze":
                    parameters[key] = nn.Parameter(bias, requires_grad=False)
                elif change == "buffer":
                    parameters[key] = nn.Buffer(bias)
                elif change == "integer":
                    parameters[key] = torch.ones_like(bias, dtype=torch.int8)
                elif change == "delete":
                    del parameters[key]
                elif change == "lock":
                    parameters.lock_()
                else:
                    parameters[key] = MemoryMappedTensor.from_tensor(bias.detach())
                return result

        dtype = torch.bfloat16
        net = nn.Sequential(nn.Linear(2, 3, dtype=dtype), nn.Linear(3, 1, dtype=dtype))
        params = Ensemble(TensorDictModule(net, ["x"], ["y"]), num_copies=2).params_td
        trained = {name for name, p in params.named_parameters() if p.requires_grad}
        expected = {"module.0.weight", "module.1.weight", "module.1.bias"}
        if change in ("lock", "memmap"):
            expected.add("module.0.bias")
        assert trained == expected
        assert (("module", "0", "bias") in params.keys(True)) == (change != "delete")

    @pytest.mark.parametrize("dtype", [torch.float, torch.bfloat16])
    def test_module_overrides_parameters(self, dtype):
        # #4140: parameters() of the module can return groups for an optimizer
        class Module(TensorDictModule):
            def parameters(self, recurse=True):
                return [{"params": list(super().parameters(recurse)), "lr": 0.1}]

        module = Module(nn.Linear(2, 3, dtype=dtype), ["x"], ["y"])
        params = EnsembleModule(module, num_copies=2).params_td
        names = [name for name, _ in params.named_parameters()]
        assert names == ["module.weight", "module.bias"]

    @pytest.mark.parametrize("dtype", [torch.float, torch.bfloat16])
    def test_module_overrides_named_modules(self, dtype):
        # #4140: an override without the argument remove_duplicate of nn.Module
        class Module(TensorDictModule):
            def named_modules(self, memo=None, prefix=""):
                return super().named_modules(memo, prefix)

            def named_buffers(self, prefix="", recurse=True):
                return iter(())

        module = Module(nn.Linear(2, 3, dtype=dtype), ["x"], ["y"])
        params = EnsembleModule(module, num_copies=2).params_td
        names = [name for name, _ in params.named_parameters()]
        assert names == ["module.weight", "module.bias"]

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.cfloat])
    def test_other_dtypes_parameter_as_buffer(self, dtype):
        # #4140: a parameter that the module registers as a buffer stays a buffer
        net = nn.Linear(2, 3, dtype=dtype)
        net.register_buffer("scale", nn.Parameter(torch.ones(3, dtype=dtype)))
        module = TensorDictModule(net, ["x"], ["y"])
        params = EnsembleModule(module, num_copies=2).params_td
        assert [name for name, _ in params.named_buffers()] == ["module.scale"]
        names = [name for name, _ in params.named_parameters()]
        assert names == ["module.weight", "module.bias"]

    def test_other_dtypes_get_post_hook(self):
        # #4140: a hook that returns plain tensors does not hide the parameters
        net = nn.Module()
        net.params = TensorDictParams(
            TensorDict(a=nn.Parameter(torch.ones(3, dtype=torch.bfloat16)))
        )
        net.params.register_get_post_hook(lambda td, value: value.data)
        module = TensorDictModule(net, ["x"], ["y"])
        params = EnsembleModule(module, num_copies=2).params_td
        names = [name for name, _ in params.named_parameters()]
        assert names == ["module.params.a"]

    def test_same_parameters_and_buffers_as_module(self):
        # #4013: also in the same order, which the state of an optimizer relies on
        net = nn.Sequential(nn.Linear(2, 3), nn.BatchNorm1d(3), nn.Linear(3, 1))
        module = TensorDictModule(net, in_keys=["x"], out_keys=["y"])
        params = EnsembleModule(module, num_copies=2).params_td
        for method in ("named_parameters", "named_buffers"):
            names = [name for name, _ in getattr(params, method)()]
            assert names == [name for name, _ in getattr(module, method)()]

    def test_reset_parameters_recursive_warning(self):
        """Ensure we warn about child modules other than self.module, but not about params_td"""
        module = TensorDictModule(nn.Linear(2, 3), in_keys=["a"], out_keys=["b"])
        ens = EnsembleModule(module, num_copies=2)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "error", message="EnsembleModule.reset_parameters_recursive"
            )
            ens.reset_parameters_recursive(ens.params_td)
        ens.extra = nn.Linear(1, 1)
        with pytest.warns(UserWarning, match="only resets parameters of self.module"):
            ens.reset_parameters_recursive(ens.params_td)

    @pytest.mark.parametrize("batch_size", [[4], [2, 3]])
    def test_reset_parameters_recursive_batch_size(self, batch_size):
        """Ensure the returned parameters keep the batch dims of the input"""
        module = TensorDictModule(nn.Linear(2, 3), in_keys=["a"], out_keys=["b"])
        ens = EnsembleModule(module, num_copies=2)
        params = TensorDict.from_module(module).expand(*batch_size).clone().detach()
        out = ens.reset_parameters_recursive(params)
        assert out.batch_size == params.batch_size
        assert (out == params).all()

    @pytest.mark.parametrize("batch_size", [[4], [2, 3], [2, 3, 2]])
    def test_reset_parameters_recursive_requires_grad(self, batch_size):
        """Ensure parameters that require grad are reset in place for any batch dims"""
        module = TensorDictModule(nn.Linear(2, 3), in_keys=["a"], out_keys=["b"])
        ens = EnsembleModule(module, num_copies=2)
        params = TensorDict.from_module(module).expand(*batch_size).clone()
        assert params["module", "weight"].requires_grad
        before = params.detach().clone()
        out = ens.reset_parameters_recursive(params)
        assert out.batch_size == params.batch_size
        assert (out == params).all()
        weight = params["module", "weight"].reshape(-1, 3, 2)
        assert (weight != before["module", "weight"].reshape(-1, 3, 2)).any()
        assert (weight[0] != weight[1:]).any(dim=(-2, -1)).all()


class _Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(5, 1)

    def forward(self, obs, action):
        return self.lin(torch.cat([obs, action], -1))

    def twice(self, obs, action):
        return 2 * self(obs, action)


@pytest.mark.skipif(PYTORCH_TEST_FBCODE, reason="vmap now working in fbcode")
class TestFunctionalVmap:
    @staticmethod
    def _critics(n=6):
        torch.manual_seed(0)
        critics = [_Critic() for _ in range(n)]
        return critics, TensorDict.from_modules(*critics, as_module=True)

    @pytest.mark.parametrize("loop", [False, True])
    @pytest.mark.parametrize("by_keyword", [False, True])
    @pytest.mark.parametrize("batch_size", [[], [6], [2, 3]])
    def test_matches_each_module(self, batch_size, by_keyword, loop):
        critics, params = self._critics()
        obs, action = torch.randn(8, 3), torch.randn(8, 2)
        expected = torch.stack([c(obs, action) for c in critics])
        if batch_size:
            params = params.reshape(batch_size)
            expected = expected.reshape(*batch_size, 8, 1)
        else:
            params, expected = params[0], expected[0]
        inputs = (
            {"kwargs": {"obs": obs, "action": action}}
            if by_keyword
            else {"args": (obs, action)}
        )
        out = functional_vmap(critics[0], params=params, loop=loop, **inputs)
        torch.testing.assert_close(out, expected)

    @pytest.mark.parametrize("loop", [False, True])
    @pytest.mark.parametrize(
        "batch_size,in_dim",
        [([6], 0), ([6], 1), ([2, 3], 0), ([2, 3], 1), ([2, 3], -3)],
    )
    def test_mapped_input(self, batch_size, in_dim, loop):
        """Set i reads slice i of a mapped input, at any dim, and shares the others."""
        critics, params = self._critics()
        obs, action = torch.randn(6, 8, 3), torch.randn(8, 2)
        expected = torch.stack([c(o, action) for c, o in zip(critics, obs)])
        obs = obs.reshape(*batch_size, 8, 3)
        if in_dim:
            obs = obs.movedim(tuple(range(len(batch_size))), (1, 2)[: len(batch_size)])
        out = functional_vmap(
            critics[0],
            params=params.reshape(batch_size),
            kwargs={"obs": obs, "action": action},
            in_dims={"obs": in_dim},
            loop=loop,
        )
        torch.testing.assert_close(out, expected.reshape(*batch_size, 8, 1))

    def test_module_with_params_argument(self):
        """A params argument of the module goes through kwargs without clashing."""

        class Scaled(nn.Linear):
            def forward(self, x, params):
                return super().forward(x) * params

        torch.manual_seed(0)
        mods = [Scaled(3, 1) for _ in range(3)]
        x, scale = torch.randn(4, 3), torch.tensor(2.0)
        out = functional_vmap(
            mods[0],
            params=TensorDict.from_modules(*mods),
            kwargs={"x": x, "params": scale},
        )
        torch.testing.assert_close(out, torch.stack([m(x, scale) for m in mods]))

    @pytest.mark.parametrize("loop", [False, True])
    @pytest.mark.parametrize("mapped", [False, True])
    def test_tensordict_module(self, mapped, loop):
        """Each set writes into its own copy of the input td, never the caller's."""
        torch.manual_seed(0)
        mods = [TensorDictModule(nn.Linear(3, 2), ["x"], ["y"]) for _ in range(3)]
        if mapped:
            td = TensorDict(x=torch.randn(3, 4, 3), batch_size=[3, 4])
            inputs = {"kwargs": {"tensordict": td}, "in_dims": {"tensordict": 0}}
            expected = [m(t)["y"] for m, t in zip(mods, td.clone().unbind(0))]
        else:
            td = TensorDict(x=torch.randn(4, 3), batch_size=[4])
            inputs = {"args": (td,)}
            expected = [m(td.clone())["y"] for m in mods]
        out = functional_vmap(
            mods[0], params=TensorDict.from_modules(*mods), loop=loop, **inputs
        )
        assert out.batch_size == (3, 4)
        torch.testing.assert_close(out["y"], torch.stack(expected))
        # A batched "y" left in td by vmap would make clone() raise.
        assert "y" not in td.clone().keys()

    def test_loop_tuple_output(self):
        torch.manual_seed(0)
        grus = [nn.GRU(3, 4, batch_first=True) for _ in range(6)]
        params = TensorDict.from_modules(*grus).reshape(2, 3)
        seq = torch.randn(2, 5, 3)
        out, hidden = functional_vmap(grus[0], params=params, args=(seq,), loop=True)
        expected_out, expected_hidden = grus[4](seq)
        torch.testing.assert_close(out[1, 1], expected_out)
        torch.testing.assert_close(hidden[1, 1], expected_hidden)
        with pytest.raises(RuntimeError, match="loop=True"):
            functional_vmap(grus[0], params=params, args=(seq,))

    def test_method(self):
        critics, params = self._critics()
        obs, action = torch.randn(8, 3), torch.randn(8, 2)
        out = functional_vmap(
            critics[0], params=params, args=(obs, action), method="twice"
        )
        torch.testing.assert_close(
            out, torch.stack([2 * c(obs, action) for c in critics])
        )

    def test_chunk_size_spans_batch_dims(self):
        calls = []

        class Counted(nn.Linear):
            def forward(self, x):
                calls.append(None)
                return super().forward(x)

        mods = [Counted(3, 1) for _ in range(6)]
        x = torch.randn(4, 3)
        out = functional_vmap(
            mods[0],
            params=TensorDict.from_modules(*mods).reshape(2, 3),
            args=(x,),
            chunk_size=2,
        )
        assert len(calls) == 3
        torch.testing.assert_close(
            out, torch.stack([m(x) for m in mods]).reshape(2, 3, 4, 1)
        )

    @pytest.mark.parametrize(
        "randomness,loop,same",
        [
            ("different", False, False),
            ("same", False, True),
            ("different", True, False),
        ],
    )
    def test_randomness(self, randomness, loop, same):
        net = nn.Sequential(nn.Linear(3, 3), nn.Dropout(0.5))
        out = functional_vmap(
            net,
            params=TensorDict.from_modules(net, net),
            args=(torch.ones(100, 3),),
            randomness=randomness,
            loop=loop,
        )
        assert torch.equal(out[0] == 0, out[1] == 0) is same

    def test_loop_gradients_match_vmap(self):
        critics, params = self._critics()
        obs, action = torch.randn(8, 3), torch.randn(8, 2)
        grads = []
        for loop in (False, True):
            p = params.detach().clone().requires_grad_()
            functional_vmap(
                critics[0], params=p.reshape(2, 3), args=(obs, action), loop=loop
            ).pow(2).sum().backward()
            grads.append(p.grad)
        torch.testing.assert_close(grads[0], grads[1])
        assert (grads[0] != 0).all()

    @pytest.mark.parametrize(
        "kwargs,error,match",
        [
            ({"in_dims": {"act": 0}}, KeyError, "not in kwargs"),
            ({"in_dims": {"obs": 0}, "batch_size": []}, ValueError, "batch dimension"),
            ({"in_dims": {"obs": 0}, "obs": (8, 3)}, ValueError, r"\(6,\) at that"),
            ({"in_dims": {"obs": 3}}, ValueError, r"in_dims\['obs'\]=3"),
            ({"in_dims": {"obs": -4}}, ValueError, r"in_dims\['obs'\]=-4"),
            (
                {"in_dims": {"obs": 0}, "obs": (6, 8, 3), "batch_size": [2, 3]},
                ValueError,
                r"\(2, 3\)",
            ),
            ({"loop": True, "randomness": "same"}, ValueError, "loop=True"),
        ],
    )
    def test_errors(self, kwargs, error, match):
        critics, params = self._critics()
        batch_size = kwargs.pop("batch_size", [6])
        params = params.reshape(batch_size) if batch_size else params[0]
        inputs = {
            "obs": torch.randn(kwargs.pop("obs", (6, 8, 3))),
            "action": torch.randn(8, 2),
        }
        with pytest.raises(error, match=match):
            functional_vmap(critics[0], params=params, kwargs=inputs, **kwargs)


class TestTensorDictParams:
    def test_masked_select(self):
        params = TensorDictParams(
            TensorDict(a=nn.Parameter(torch.zeros(3, 2)), batch_size=[3])
        )
        mask = torch.tensor([True, False, True])
        assert params.masked_select(mask).batch_size == torch.Size([2])
        with pytest.raises(NotImplementedError, match="masked_select"):
            params.masked_select(mask, inplace=True)
        assert params.batch_size == torch.Size([3])

    @pytest.mark.parametrize("variant", ["plain", "lock", "non_tensor"])
    def test_set__unexisting_nested(self, variant):
        # #3391: set_ wrote a nested key whose first entry is missing into a
        # temporary copy of the parameters, and lost the value without an
        # error: it raises the KeyError of any missing key, and creates nothing.
        td = TensorDict(
            a=torch.zeros(3),
            n=TensorDict(b=torch.zeros(3), batch_size=[3]),
            batch_size=[3],
        )
        if variant == "non_tensor":
            td["n", "s"] = NonTensorData("x", batch_size=[3])
        params = TensorDictParams(td, lock=variant == "lock")
        keys = set(params.keys(True))
        for key, entry in ((("module", "a"), "module"), (("n", "x", "y"), "x")):
            with pytest.raises(KeyError, match=f'key "{entry}" not found') as info:
                params.set_(key, torch.ones(3))
            # a locked TensorDictParams raised the lock RuntimeError
            assert isinstance(info.value, RuntimeError)
        assert set(params.keys(True)) == keys
        # an existing nested entry is written in place
        param = params["n", "b"]
        params.set_(("n", "b"), torch.ones(3))
        assert (param == 1).all()
        assert params["n", "b"] is param
        # set(inplace=True) still adds the entry, on an unlocked copy
        if variant != "lock":
            params.set(("module", "a"), torch.ones(3), inplace=True)
            assert (params["module", "a"] == 1).all()

    def test_set__leaves_non_tensor_unlocked(self):
        # #3391: set_ checks that the entries of a nested key exist, without
        # locking the temporary .data, whose non-tensor leaves are those of
        # the parameters: a non-tensor leaf stays writable after set_.
        td = TensorDict(
            a=torch.zeros(3),
            n=TensorDict(b=torch.zeros(3), batch_size=[3]),
            batch_size=[3],
        )
        td["n", "s"] = NonTensorData("x", batch_size=[3])
        params = TensorDictParams(td)
        params.set_("a", torch.ones(3))
        params.set_(("n", "b"), torch.ones(3))
        leaf = params["n"].get("s")
        assert not leaf.is_locked
        leaf.data = "y"
        assert params["n", "s"] == "y"

    @pytest.mark.parametrize("name", ["save", "dumps", "memmap", "memmap_like"])
    def test_save_family_signature(self, name):
        # #3320: memmap_like forwards every argument to the wrapped
        # tensordict, but declared only prefix, copy_existing and num_threads,
        # so pyright rejected the other keywords of the base class.
        base = inspect.signature(getattr(TensorDictBase, name)).parameters
        params = inspect.signature(getattr(TensorDictParams, name)).parameters
        assert [(p.name, p.kind, p.default) for p in params.values()] == [
            (p.name, p.kind, p.default) for p in base.values()
        ]

    def test_memmap_like_arguments(self, tmp_path):
        # #3320: the keywords of the base class reach the wrapped tensordict.
        params = TensorDictParams(
            TensorDict(a=nn.Parameter(torch.zeros(3)), batch_size=[3])
        )
        out = params.memmap_like(tmp_path / "a", False, num_threads=2)
        assert type(out) is TensorDict
        out = params.memmap_like(
            tmp_path / "b.tdz",
            existsok=False,
            return_early=False,
            share_non_tensor=False,
            robust_key=True,
            archive=True,
        )
        assert type(out) is TensorDict
        assert (tmp_path / "b.tdz").is_file()

    @pytest.mark.parametrize("filter_empty", [False, True])
    @pytest.mark.parametrize("lock", [False, True])
    @pytest.mark.parametrize("nested_params", [False, True])
    def test_capture_module_leaf_contracts(self, filter_empty, lock, nested_params):
        leaf = torch.ones(3, requires_grad=True)
        child = nn.Module()
        child.register_parameter("p", nn.Parameter(torch.ones(3)))
        child.register_buffer("b", torch.zeros(3))
        child.register_buffer("grad", leaf * 2)
        child.register_buffer("absent", None)
        module = nn.Module()
        module.left = module.right = child
        module.empty = nn.Identity()
        if nested_params:
            module.params = TensorDictParams(p=nn.Parameter(torch.ones(3))).lock_()
        captured = TensorDict.from_module(
            module, as_module=True, filter_empty=filter_empty, lock=lock
        )
        assert captured["left", "p"] is captured["right", "p"] is child.p
        if nested_params:
            assert captured["params"] is module.params
            assert module.params.is_locked is lock
        assert captured["left", "b"].data_ptr() == child.b.data_ptr()
        assert isinstance(captured["left", "b"], Buffer)
        assert captured["left", "grad"].grad_fn is child.grad.grad_fn
        captured["left", "grad"].sum().backward()
        torch.testing.assert_close(leaf.grad, torch.full_like(leaf, 2))
        assert ("empty" in captured.keys()) is (not filter_empty)
        assert "absent" not in captured["left"].keys()
        assert captured.is_locked is lock
        if not lock:
            captured["new_buffer"] = torch.ones(3)
            assert isinstance(captured["new_buffer"], Buffer)
            assert not isinstance(captured["new_buffer"], nn.Parameter)

    def _get_params(self):
        module = nn.Sequential(nn.Linear(3, 4), nn.Linear(4, 4))
        params = TensorDict.from_module(module)
        params.lock_()
        return params

    class CustomModule(nn.Module):
        def __init__(self, *params):
            super().__init__()
            if len(params) == 1:
                params = params[0]
                self.params = params
            else:
                for i, p in enumerate(params):
                    setattr(self, f"params{i}", p)

    def test_td_params(self):
        params = self._get_params()
        p = TensorDictParams(params)
        m = self.CustomModule(p)
        assert (
            TensorDict(dict(m.named_parameters()), [])
            == TensorDict({"params": params.flatten_keys(".")}, []).flatten_keys(".")
        ).all()

        assert not m.params.is_locked
        assert m.params._param_td.is_locked

        assert (
            m.params["0", "weight"] is not None
        )  # assess that param can be accessed via nested indexing

        # assert assignment
        m.params["other"] = torch.randn(3)
        assert isinstance(m.params["other"], nn.Parameter)
        assert m.params["other"].requires_grad

        # change that locking is unchanged
        assert not m.params.is_locked
        assert m.params._param_td.is_locked

        assert m.params.other.requires_grad
        del m.params["other"]

        assert m.params["0", "weight"].requires_grad
        assert (m.params == params).all()
        assert (params == m.params).all()

    def test_constructors(self):
        class MyModule(nn.Module):
            def __init__(self):
                super().__init__()
                self.register_parameter(
                    "param", nn.Parameter(torch.randn(3, requires_grad=True))
                )
                self.register_buffer("buf", torch.randn(3))
                self.register_buffer("buf_int", torch.randint(3, ()))

        td = TensorDict.from_module(MyModule())
        assert not isinstance(td, TensorDictParams)
        td = TensorDictParams(td)
        assert isinstance(td, TensorDictParams)
        assert isinstance(td["param"], nn.Parameter)
        assert isinstance(td["buf"], nn.Parameter)
        assert isinstance(td["buf_int"], Buffer)
        td = TensorDict.from_module(MyModule())
        assert not isinstance(td, TensorDictParams)
        td = TensorDictParams(td, no_convert=True)
        assert isinstance(td, TensorDictParams)
        assert isinstance(td["param"], nn.Parameter)
        assert isinstance(td["buf"], Buffer)
        assert isinstance(td["buf_int"], Buffer)

        td = TensorDict.from_module(MyModule(), as_module=True)
        assert isinstance(td, TensorDictParams)
        assert isinstance(td["param"], nn.Parameter)
        assert isinstance(td["buf"], Buffer)
        assert isinstance(td["buf_int"], Buffer)

        tdparams = TensorDictParams(a=0, b=1.0)
        assert isinstance(tdparams["a"], Buffer)
        assert isinstance(tdparams["b"], nn.Parameter)

        tdparams = TensorDictParams({"a": 0, "b": 1.0})
        assert isinstance(tdparams["a"], Buffer)
        assert isinstance(tdparams["b"], nn.Parameter)
        tdparams_copy = tdparams.copy()

        def assert_is_identical(a, b):
            assert a is b

        tdparams.apply(assert_is_identical, tdparams_copy, filter_empty=True)

    def test_td_params_cast(self):
        params = self._get_params()
        p = TensorDictParams(params)
        m = self.CustomModule(p)
        for dtype in ("half", "double", "float"):
            getattr(m, dtype)()
            for p in params.values(True, True):
                assert p.dtype == getattr(torch, dtype)

    def test_td_params_tying(self):
        params = self._get_params()
        p1 = TensorDictParams(params)
        p2 = TensorDictParams(params)
        m = self.CustomModule(p1, p2)
        for key in dict(m.named_parameters()).keys():
            assert key.startswith("params0")

    def test_td_params_post_hook(self):
        hook = lambda self, x: x.data
        td = TensorDict(
            {
                "a": {
                    "b": {"c": torch.zeros((), requires_grad=True)},
                    "d": torch.zeros((), requires_grad=True),
                },
                "e": torch.zeros((), requires_grad=True),
            },
            [],
        )
        param_td = TensorDictParams(td)
        param_td.register_get_post_hook(hook)
        assert all(p.requires_grad for p in td.values(True, True))
        assert all(not p.requires_grad for p in param_td.values(True, True))
        assert {p.data.data_ptr() for p in param_td.values(True, True)} == {
            p.data.data_ptr() for p in td.values(True, True)
        }
        assert not param_td["e"].requires_grad
        assert not param_td["a", "b", "c"].requires_grad
        assert not param_td.get("e").requires_grad
        assert not param_td.get(("a", "b", "c")).requires_grad

    @pytest.mark.parametrize("is_leaf", [is_leaf_nontensor, is_tensor_collection])
    def test_items_values_is_leaf(self, is_leaf):
        td = TensorDict(
            a=torch.ones(3),
            s=NonTensorData("hi"),
            sub=TensorDict(b=torch.ones(3), t=NonTensorData("x")),
        )
        param_td = TensorDictParams(td, no_convert=True)
        # items() and values() list the keys that keys() lists for is_leaf
        keys = list(param_td.keys(True, True, is_leaf=is_leaf))
        if is_leaf is is_leaf_nontensor:
            assert keys == ["a", "s", ("sub", "b"), ("sub", "t")]
        else:
            assert keys == ["s", ("sub", "t"), "sub"]
        expected = [param_td._param_td.get(key) for key in keys]
        items = list(param_td.items(True, True, is_leaf=is_leaf))
        assert [key for key, _ in items] == keys
        assert all(item is exp for (_, item), exp in zip(items, expected))
        values = list(param_td.values(True, True, is_leaf=is_leaf))
        assert len(values) == len(keys)
        assert all(value is exp for value, exp in zip(values, expected))
        assert [key for key, _ in param_td.non_tensor_items()] == ["s"]
        nested = [key for key, _ in param_td.non_tensor_items(include_nested=True)]
        assert nested == ["s", ("sub", "t")]

    def test_tdparams_clone(self):
        td = TensorDict(
            {
                "a": {
                    "b": {"c": nn.Parameter(torch.zeros((), requires_grad=True))},
                    "d": Buffer(torch.zeros((), requires_grad=False)),
                },
                "e": nn.Parameter(torch.zeros((), requires_grad=True)),
                "f": Buffer(torch.zeros((), requires_grad=False)),
            },
            [],
        )
        td = TensorDictParams(td, no_convert=True)
        tdclone = td.clone()
        assert type(tdclone) == type(td)  # noqa
        for key, val in tdclone.items(True, True):
            assert type(val) == type(td.get(key))  # noqa
            assert val.requires_grad == td.get(key).requires_grad
            assert val.data_ptr() != td.get(key).data_ptr()
            assert (val == td.get(key)).all()

    def test_tdparams_clone_tying(self):
        c = nn.Parameter(torch.zeros((), requires_grad=True))
        td = TensorDict(
            {
                "a": {
                    "b": {"c": c},
                },
                "c": c,
            },
            [],
        )
        td = TensorDictParams(td, no_convert=True)
        td_clone = td.clone()
        assert td_clone["c"] is td_clone["a", "b", "c"]

    @pytest.mark.parametrize("no_convert", [False, True])
    @pytest.mark.parametrize(
        "convert",
        [
            pytest.param(lambda p: p.to(torch.float64), id="float64"),
            pytest.param(lambda p: p.to(torch.bfloat16), id="bfloat16"),
            pytest.param(lambda p: p.to("meta"), id="meta"),
            pytest.param(lambda p: p.cpu(), id="cpu"),
            pytest.param(
                lambda p: p.cuda(),
                id="cuda",
                marks=pytest.mark.skipif(
                    not torch.cuda.is_available(), reason="CUDA is not available"
                ),
            ),
        ],
    )
    def test_to_keeps_params_and_buffers(self, convert, no_convert):
        params = TensorDictParams(
            TensorDict(
                weight=nn.Parameter(torch.ones(3)),
                frozen=nn.Parameter(torch.ones(3), requires_grad=False),
                running_mean=Buffer(torch.zeros(3)),
                nested=TensorDict(count=Buffer(torch.zeros((), dtype=torch.long))),
            ),
            no_convert=no_convert,
        )
        converted = convert(params)
        assert isinstance(converted, TensorDictParams)
        assert converted.no_convert is no_convert
        assert dict(converted.named_parameters()).keys() == {"weight", "frozen"}
        assert dict(converted.named_buffers()).keys() == {
            "running_mean",
            "nested.count",
        }
        assert converted["weight"].requires_grad
        assert not converted["frozen"].requires_grad
        assert not converted["running_mean"].requires_grad

    def test_to_keeps_buffer_graph(self):
        # A buffer that tracks gradients stays a buffer in the graph after to()
        weight = nn.Parameter(torch.ones(3))
        params = TensorDictParams(
            TensorDict(expanded=weight.expand(2, 3)), no_convert=True
        )
        converted = params.to(torch.float64)
        assert dict(converted.named_buffers()).keys() == {"expanded"}
        converted["expanded"].sum().backward()
        torch.testing.assert_close(weight.grad, torch.full_like(weight, 2))

    @pytest.mark.parametrize("with_batch", [False, True])
    def test_func_on_tdparams(self, with_batch):
        # tdparams isn't represented in a nested way, so we must check that calling to_module on it works ok
        net = nn.Sequential(
            nn.Linear(2, 2),
            nn.Sequential(
                nn.Linear(2, 2),
                nn.Dropout(),
                nn.BatchNorm1d(2),
                nn.Sequential(
                    nn.Tanh(),
                    nn.Linear(2, 2),
                ),
            ),
        )

        if with_batch:
            params = TensorDict.from_modules(net, net, as_module=True)
            params0 = params[0].expand(3).clone().apply(lambda x: x.data * 0)
        else:
            params = TensorDict.from_module(net, as_module=True)
            params0 = params.apply(lambda x: x.data * 0)

        assert (params0 == 0).all()
        with params0.to_module(params):
            assert (params == 0).all()
        assert not (params == 0).all()

        # Now with a module around it
        class MyModule(nn.Module):
            pass

        m = MyModule()
        m.params = params
        params_m = TensorDict.from_module(m, as_module=True)
        if with_batch:
            params_m0 = params_m.clone()
            params_m0["params"] = params_m0["params"][0].expand(3).clone()
        else:
            params_m0 = params_m
        params_m0 = params_m0.apply(lambda x: x.data * 0)
        assert (params_m0 == 0).all()
        assert not (params_m == 0).all()
        with params_m0.to_module(m):
            assert (params_m == 0).all()
        assert not (params_m == 0).all()

    def test_load_state_dict(self):
        net = nn.Sequential(
            nn.Linear(2, 2),
            nn.Sequential(
                nn.Linear(2, 2),
                nn.Dropout(),
                nn.BatchNorm1d(2),
                nn.Sequential(
                    nn.Tanh(),
                    nn.Linear(2, 2),
                ),
            ),
        )

        params = TensorDict.from_module(net, as_module=True)
        assert any(isinstance(p, nn.Parameter) for p in params.values(True, True))
        weakrefs = {weakref.ref(t) for t in params.values(True, True)}

        # Now with a module around it
        class MyModule(nn.Module):
            pass

        module = MyModule()
        module.model = MyModule()
        module.model.params = params
        sd = module.state_dict()
        sd = {
            key: val * 0 if isinstance(val, torch.Tensor) else val
            for key, val in sd.items()
        }
        module.load_state_dict(sd)
        assert (params == 0).all()
        assert any(isinstance(p, nn.Parameter) for p in params.values(True, True))
        assert weakrefs == {weakref.ref(t) for t in params.values(True, True)}

    def test_load_state_dict_missing_entries(self):
        # A checkpoint that lacks entries for the TensorDictParams prefix must
        # not raise: loading is a no-op for the missing submodule.
        with torch.random.fork_rng(devices=[]):
            params = TensorDict.from_module(nn.Linear(2, 2), as_module=True)

        class MyModule(nn.Module):
            pass

        module = MyModule()
        module.params = params
        before = params.detach().clone()
        # state_dict that has no key under the "params" prefix
        incompatible_keys = module.load_state_dict({}, strict=False)
        assert set(incompatible_keys.missing_keys) == {
            "params.bias",
            "params.weight",
        }
        assert (params == before).all()
        with pytest.raises(RuntimeError, match="Missing key"):
            module.load_state_dict({}, strict=True)

    @staticmethod
    def _parent(params):
        module = nn.Module()
        module.params = params
        return module

    def test_load_state_dict_partial(self):
        # #3425: strict=False loads the keys present and reports the others.
        module = self._parent(TensorDict.from_module(nn.Linear(2, 2), as_module=True))
        bias = module.params["bias"].detach().clone()
        result = module.load_state_dict(
            {"params.weight": torch.full((2, 2), 5.0), "params.extra": torch.ones(1)},
            strict=False,
        )
        assert result.missing_keys == ["params.bias"]
        assert result.unexpected_keys == ["params.extra"]
        assert (module.params["weight"] == 5).all()
        assert (module.params["bias"] == bias).all()

    def test_load_state_dict_missing_nested_key(self):
        # #3425: a missing nested key is reported, and raises with strict=True.
        net = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
        module = self._parent(TensorDict.from_module(net, as_module=True))
        sd = module.state_dict()
        del sd["params.0.bias"]
        with pytest.raises(RuntimeError, match='Missing key.*"params.0.bias"'):
            module.load_state_dict(sd, strict=True)
        result = module.load_state_dict(sd, strict=False)
        assert result.missing_keys == ["params.0.bias"]
        assert result.unexpected_keys == []
        sd["params.0.extra"] = torch.ones(1)
        result = module.load_state_dict(sd, strict=False)
        assert result.unexpected_keys == ["params.0.extra"]

    @pytest.mark.parametrize("locked", [True, False])
    def test_load_state_dict_assign(self, locked):
        # #3425: assign=True puts the tensors of the state dict in the leaves.
        inner = TensorDictParams(TensorDict(w=torch.zeros(2)))
        params = TensorDictParams(
            TensorDict(a=nn.Parameter(torch.zeros(3)), sub=inner, buf=torch.zeros(2)),
            no_convert=True,
        )
        if locked:
            params.lock_()
        else:
            params.unlock_()
        module = self._parent(params)
        sd = {
            "params.a": torch.ones(3, dtype=torch.float64),
            "params.sub.w": torch.ones(2),
            "params.buf": torch.ones(2),
        }
        module.load_state_dict(sd, assign=True)
        for key, ckpt in sd.items():
            leaf = params.get(tuple(key.split(".")[1:]))
            assert leaf.data_ptr() == ckpt.data_ptr()
        assert isinstance(params["a"], nn.Parameter)
        assert params["a"].requires_grad and params["a"].dtype == torch.float64
        assert not isinstance(params["buf"], nn.Parameter)
        assert params.is_locked is locked
        assert params._parameters["a"] is params["a"]
        assert params._parameters["sub.w"] is inner["w"]
        assert inner._parameters["w"] is inner["w"]
        assert set(dict(module.named_parameters())) == {"params.a", "params.sub.w"}

    @pytest.mark.parametrize(
        "device",
        [
            "meta",
            pytest.param(
                "cuda",
                marks=pytest.mark.skipif(
                    not torch.cuda.is_available(), reason="CUDA is not available"
                ),
            ),
        ],
    )
    def test_load_state_dict_assign_other_device(self, device):
        # #3510: assign=True from a checkpoint on another device keeps the
        # parameters registered as parameters, on the device of the tensordict.
        params = TensorDictParams(
            TensorDict(
                a=nn.Parameter(torch.zeros(3)),
                sub=TensorDict(b=nn.Parameter(torch.zeros(2))),
                buf=torch.zeros(2),
            ),
            no_convert=True,
        ).to(device)
        assert params.device.type == device
        module = self._parent(params)
        sd = {
            "params.a": torch.ones(3),
            "params.sub.b": nn.Parameter(torch.ones(2)),
            "params.buf": torch.ones(2),
        }
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            module.load_state_dict(sd, assign=True)
        assert set(dict(module.named_parameters())) == {"params.a", "params.sub.b"}
        assert set(dict(module.named_buffers())) == {"params.buf"}
        for key in ("a", ("sub", "b")):
            assert isinstance(params[key], nn.Parameter)
            assert params[key].requires_grad
        assert not isinstance(params["buf"], nn.Parameter)
        assert params._parameters["a"] is params["a"]
        assert params._parameters["sub.b"] is params["sub", "b"]
        assert params._buffers["buf"] is params["buf"]
        for leaf in params.values(True, True):
            assert leaf.device == params.device
            if device != "meta":
                assert (leaf == 1).all()
        # torch's "Did you mean to pass `assign=True`" warning does not fire.
        assert not [w for w in caught if "assign=True" in str(w.message)]

    @pytest.mark.parametrize(
        "device",
        [
            "meta",
            pytest.param(
                "cuda",
                marks=pytest.mark.skipif(
                    not torch.cuda.is_available(), reason="CUDA is not available"
                ),
            ),
        ],
    )
    @pytest.mark.parametrize(
        "ckpt",
        [
            pytest.param(lambda: nn.Parameter(torch.ones(3)), id="parameter"),
            pytest.param(lambda: torch.ones(3, requires_grad=True), id="requires_grad"),
        ],
    )
    def test_load_state_dict_assign_other_device_to_buffer(self, device, ckpt):
        # #3510: a buffer that gets a tensor from another device with
        # assign=True ends as a load from the same device does: a leaf, an
        # nn.Parameter registered as a parameter if the checkpoint holds one.
        def load(device):
            params = TensorDictParams(
                TensorDict(b=torch.zeros(3), device=device), no_convert=True
            )
            module = self._parent(params)
            module.load_state_dict({"params.b": ckpt()}, assign=True)
            leaf = params["b"]
            return (
                params,
                leaf,
                (
                    type(leaf),
                    leaf.requires_grad,
                    leaf.is_leaf,
                    set(dict(module.named_parameters())),
                    set(dict(module.named_buffers())),
                ),
            )

        params, leaf, result = load(device)
        assert result == load(None)[2]
        assert leaf.grad_fn is None
        assert leaf.device == params.device
        assert (params._parameters.get("b") is leaf) is isinstance(leaf, nn.Parameter)

    def test_load_state_dict_assign_no_device(self):
        # #3510: without a device on the tensordict, assign=True keeps the
        # device and the storage of the checkpoint, as torch does.
        params = TensorDictParams(TensorDict(a=torch.zeros(3, device="meta")))
        assert params.device is None
        module = self._parent(params)
        ckpt = torch.ones(3)
        module.load_state_dict({"params.a": ckpt}, assign=True)
        assert isinstance(params["a"], nn.Parameter)
        assert params["a"].data_ptr() == ckpt.data_ptr()
        assert set(dict(module.named_parameters())) == {"params.a"}

    def test_load_state_dict_assign_parameter_to_buffer(self):
        # #3425: as in torch, assign=True makes a buffer that gets an
        # nn.Parameter a parameter, and leaves the checkpoint tensor as it is.
        net = nn.BatchNorm1d(2)
        module = self._parent(TensorDict.from_module(net, as_module=True))
        sd = module.state_dict()
        ckpt = nn.Parameter(torch.ones(2))
        sd["params.running_mean"] = ckpt
        module.load_state_dict(sd, assign=True)
        assert ckpt.requires_grad
        assert module.params["running_mean"] is ckpt
        assert module.params._parameters["running_mean"] is ckpt

    def test_load_state_dict_pre_hook(self):
        # #3425: the load pre-hooks of the TensorDictParams run.
        module = self._parent(TensorDict.from_module(nn.Linear(2, 2), as_module=True))

        def rename(state_dict, prefix, *args):
            state_dict[prefix + "bias"] = state_dict.pop(prefix + "old_bias")

        module.params._register_load_state_dict_pre_hook(rename)
        module.load_state_dict(
            {
                "params.weight": torch.ones(2, 2),
                "params.old_bias": torch.full((2,), 3.0),
            }
        )
        assert (module.params["bias"] == 3).all()

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize("strict", [True, False])
    @pytest.mark.parametrize(
        "value", [7, 7.0, torch.tensor(7.0), torch.full((1,), 7.0)]
    )
    def test_load_state_dict_broadcast(self, value, strict, assign):
        # A number or a broadcastable tensor is written into the leaf in place.
        module = self._parent(TensorDict.from_module(nn.Linear(2, 2), as_module=True))
        bias = module.params["bias"]
        sd = {"params.weight": torch.ones(2, 2), "params.bias": value}
        module.load_state_dict(sd, strict=strict, assign=assign)
        assert module.params["bias"] is bias
        assert (bias == 7).all()
        assert (module.params["weight"] == 1).all()

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize("strict", [True, False])
    @pytest.mark.parametrize("value", [torch.ones(3), "x"])
    @pytest.mark.parametrize("error", [ValueError, RuntimeError])
    def test_load_state_dict_mismatch(self, error, value, strict, assign):
        # #3425: in a partial checkpoint too, a value of another size or a
        # non-tensor raises an error that is both a ValueError and a
        # RuntimeError.
        module = self._parent(TensorDict.from_module(nn.Linear(2, 2), as_module=True))
        with pytest.raises(error, match="Failed to update 'bias'"):
            module.load_state_dict({"params.bias": value}, strict=strict, assign=assign)

    def test_load_state_dict_dotted_and_non_tensor_keys(self):
        # #3425: a key with a literal dot and a non-tensor leaf load too.
        params = TensorDictParams(
            TensorDict({"a.b": torch.zeros(3), "c": torch.zeros(2), "s": "text"})
        )
        module = self._parent(params)
        sd = {key: torch.ones_like(val) for key, val in module.state_dict().items()}
        assert set(sd) == {"params.a.b", "params.c"}
        result = module.load_state_dict(sd)
        assert result.missing_keys == result.unexpected_keys == []
        assert (params["a.b"] == 1).all() and (params["c"] == 1).all()
        assert params["s"] == "text"

    @pytest.mark.parametrize("locked", [False, True])
    def test_load_state_dict_non_tensor_and_nested(self, locked):
        # #3534: a string at the root next to a nested tensordict raised an
        # AttributeError, and #3540: the strings kept their old values.
        td = TensorDict(x=torch.zeros(3), sub=TensorDict(y=torch.zeros(3)), s="old")
        td["sub"].set_non_tensor("t", "old")
        params = TensorDictParams(td)
        if locked:
            params.lock_()
        leaves = list(params.values(True, True))
        src = TensorDict(x=torch.ones(3), sub=TensorDict(y=torch.ones(3), t="new"))
        src.set_non_tensor("s", "new")
        assert params.load_state_dict(src.state_dict()) is params
        assert params["s"] == "new" and params["sub", "t"] == "new"
        assert (params["x"] == 1).all() and (params["sub", "y"] == 1).all()
        assert all(a is b for a, b in zip(leaves, params.values(True, True)))
        assert params.is_locked is locked

    def test_load_state_dict_non_tensor_raises_first(self):
        # #3534: a value of another shape raises before anything is written.
        td = TensorDict(x=torch.zeros(3), sub=TensorDict(y=torch.zeros(3)), s="old")
        params = TensorDictParams(td)
        src = TensorDict(x=torch.ones(3), sub=TensorDict(y=torch.ones(4)), s="new")
        with pytest.raises(RuntimeError, match="Failed to update 'y'"):
            params.load_state_dict(src.state_dict())
        assert params["s"] == "old" and (params["x"] == 0).all()

    @pytest.mark.parametrize("locked", [False, True])
    @pytest.mark.parametrize("strict", [False, True])
    def test_load_state_dict_non_tensor_other_keys(self, locked, strict):
        # #3534: a state dict whose keys are not those of the parameters
        # loads the tensors and keeps the strings, as before.
        td = TensorDict(
            w=torch.zeros(2), sub=TensorDict(v=torch.zeros(1), u="old", t="old")
        )
        params = TensorDictParams(td)
        if locked:
            params.lock_()
        src = TensorDict(w=torch.ones(2), sub=TensorDict(v=torch.ones(1), u="new"))
        src["sub"].set_non_tensor("zz", "new")
        params.load_state_dict(src.state_dict(), strict=strict)
        assert (params["w"] == 1).all() and (params["sub", "v"] == 1).all()
        assert params["sub", "u"] == "old" and params["sub", "t"] == "old"
        assert "zz" not in params["sub"].keys()

    def test_load_state_dict_tensorclass_as_tensordict(self):
        # since #4232, a state dict that holds a tensorclass with a string field
        # as a tensordict raised a KeyError. The tensors load, and the field
        # keeps its string.
        class Data(TensorClass):
            x: torch.Tensor
            s: str

        def make(value, text):
            data = Data(x=torch.full((3,), value), s=text, batch_size=[3])
            n = TensorDict(y=torch.full((3,), value), t=text, batch_size=[3])
            return TensorDictParams(
                TensorDict(d=data, n=n, batch_size=[3]), no_convert=True
            )

        params = make(0.0, "old")
        sd = make(1.0, "new").to_tensordict().state_dict()
        assert params.load_state_dict(sd) is params
        assert all((leaf == 1).all() for leaf in params.values(True, True))
        assert params["d"].s == "old" and params["n", "t"] == "new"

    @pytest.mark.parametrize("assign", [False, True])
    @pytest.mark.parametrize("strict", [False, True])
    def test_load_state_dict_tensorclass_as_tensordict_rows(self, strict, assign):
        # since #4277, the same state dict raised an AttributeError if the field
        # holds one string per row
        class Data(TensorClass):
            x: torch.Tensor
            s: str

        def make(value, text):
            data = Data(x=torch.full((2,), value), s=text, batch_size=[2])
            return TensorDictParams(TensorDict(d=data, batch_size=[2]), no_convert=True)

        params = make(0.0, NonTensorStack("a", "b"))
        sd = make(1.0, NonTensorStack("c", "d")).to_tensordict().state_dict()
        params.load_state_dict(sd, strict=strict, assign=assign)
        assert (params["d"].x == 1).all()
        assert params["d"].get("s").tolist() == ["a", "b"]

    @pytest.mark.parametrize("entry", [NonTensorData, MetaData, MetaData[str]])
    @pytest.mark.parametrize("source", ["shared", "unlocked"])
    def test_load_state_dict_shared_non_tensor(self, source, entry):
        # since #4232, the parameters took the multiprocessing wrapper of the
        # string from the state dict of a shared tensordict, and could not be
        # pickled. MetaData[str] raised a TypeError.
        def make(value, text):
            sub = TensorDict(v=torch.full((2,), value), t=entry(text))
            return TensorDict(w=torch.full((2,), value), s=entry(text), sub=sub)

        params = TensorDictParams(make(0.0, "old"))
        src = make(1.0, "new").share_memory_()
        if source == "unlocked":
            src.unlock_()
        params.load_state_dict(src.state_dict())
        for td in (params, pickle.loads(pickle.dumps(params))):
            assert all((leaf == 1).all() for leaf in td.values(True, True))
            assert td["s"] == td["sub", "t"] == "new"

    @pytest.mark.parametrize("entry", [NonTensorData, MetaData[str]])
    def test_load_state_dict_shared_non_tensor_into_shared(self, entry):
        # an entry of the parameters that is shared keeps taking the shared value
        # of the state dict, which it can update later. Since #4232, MetaData[str]
        # raised a TypeError.
        def make(value, text):
            sub = TensorDict(v=torch.full((2,), value), t=entry(text))
            return TensorDict(w=torch.full((2,), value), s=entry(text), sub=sub)

        params, src = TensorDictParams(make(0.0, "old")), make(1.0, "new")
        params.share_memory_()
        params.load_state_dict(src.share_memory_().state_dict())
        assert params["s"] == params["sub", "t"] == "new"
        params.update_({("sub", "t"): NonTensorData("later")})
        assert params["sub", "t"] == "later"

    @pytest.mark.parametrize(
        "value", ["new", "new" * 50, 3, 2.5, True, ["n"], {"n": 1}]
    )
    def test_load_state_dict_non_tensor_into_shared(self, value):
        # since #4232, a load of a value that is not shared, as from a file, into
        # parameters in shared memory raised after it wrote the tensors
        def make(fill, value):
            entry = NonTensorData(value, batch_size=[2])
            return TensorDict(w=torch.full((2,), fill), s=entry, batch_size=[2])

        old = make(0.0, type(value)())
        params = TensorDictParams(old, no_convert=True).share_memory_()
        params.load_state_dict(make(1.0, value).state_dict())
        assert (params["w"] == 1).all()
        assert params["s"] == value and type(params["s"]) is type(value)
        params.update_(make(2.0, type(value)()))
        assert params["s"] == type(value)()

    @pytest.mark.parametrize(
        "value",
        [None, b"n", (1, 2), 2**70, "a\0b", "x\ud800", [lambda: 1], {"f": lambda: 1}],
        ids=["None", "bytes", "tuple", "big int", "NUL", "surrogate", "list", "dict"],
    )
    def test_load_state_dict_unshareable_into_shared(self, value):
        # since #4232: shared memory can't hold these values as they are. The
        # tensors load, and the entry keeps its value
        def make(fill, value):
            entry = NonTensorData(value)
            return TensorDict(w=torch.full((2,), fill), s=entry, t=entry.clone())

        params = make(0.0, "old").set_non_tensor("t", "old")
        params = TensorDictParams(params, no_convert=True).share_memory_()
        params.load_state_dict(make(1.0, value).set_non_tensor("t", "new").state_dict())
        assert (params["w"] == 1).all()
        assert params["s"] == "old" and params["t"] == "new"

    @pytest.mark.parametrize("src_batch_size", [[], [3, 2]])
    def test_load_state_dict_non_tensor_keeps_batch_size(self, src_batch_size):
        # since #4232, a string took the batch size of the state dict, which did
        # not fit the tensordict that holds it
        def make(fill, value, batch_size):
            w = torch.full((3, 2), fill)
            return TensorDict(n=TensorDict(w=w, s=value, batch_size=batch_size))

        params = TensorDictParams(make(0.0, "old", [3]))
        params.load_state_dict(make(1.0, "new", src_batch_size).state_dict())
        assert params["n"].batch_size == params["n"].get("s").batch_size == (3,)
        assert (params["n"][0]["w"] == 1).all() and params["n"][0]["s"] == "new"
        assert (params.data == params.data.clone()).all()

    def test_load_state_dict_non_tensor_nested_file(self, tmp_path):
        # #3534: parameters that hold an h5 file take the path that cannot
        # write it, so they write nothing at all rather than part of the
        # state dict.
        pytest.importorskip("h5py")
        inner = PersistentTensorDict.from_dict(
            TensorDict(v=torch.zeros(1)), tmp_path / "inner.h5"
        )
        params = TensorDictParams(
            TensorDict(w=torch.zeros(2), h=inner, s="old"), no_convert=True
        )
        src = TensorDict(w=torch.ones(2), h=TensorDict(v=torch.ones(1)), s="new")
        try:
            params.load_state_dict(src.state_dict())
        except AttributeError:
            pass
        assert (params["w"] == 1).all() == (inner["v"] == 1).all()

    @staticmethod
    def _file_layout(layout, file):
        if layout == "root":
            return file
        if layout == "nested":
            return TensorDict(w=torch.zeros(2), sub=file)
        if layout == "deep":
            return TensorDict(w=torch.zeros(2), a=TensorDict(b=TensorDict(sub=file)))
        return TensorDict(w=torch.zeros(2), sub=TensorDictParams(file))

    @pytest.mark.parametrize("keys", ["same", "missing", "extra"])
    @pytest.mark.parametrize("layout", ["root", "nested", "deep", "params"])
    @pytest.mark.parametrize("backend", ["h5", "zarr"])
    def test_load_state_dict_writes_file(self, tmp_path, backend, layout, keys):
        # #4234: parameters that hold an h5 or zarr file loaded into copies of
        # it, and the file kept its values. The load gives what it gives in
        # memory.
        pytest.importorskip("h5py" if backend == "h5" else "zarr")
        filename = tmp_path / f"file.{backend}"
        content = TensorDict(v=torch.zeros(1), x=TensorDict(y=torch.zeros(3)))
        file = PersistentTensorDict.from_dict(
            content, filename=filename, backend=backend
        )
        params = TensorDictParams(self._file_layout(layout, file))
        dense = TensorDictParams(self._file_layout(layout, content.clone()))
        src = dense.data.apply(lambda x: x + 1)
        strict = keys == "same"
        if keys == "missing":
            src = src.exclude(
                ("x", "y"), ("sub", "x", "y"), ("a", "b", "sub", "x", "y")
            )
        state_dict = src.state_dict()
        if keys == "extra":
            # Keys that the file lacks are ignored, as in memory.
            prefix = {"root": (), "deep": ("a", "b", "sub")}.get(layout, ("sub",))
            src[prefix + ("extra",)] = torch.ones(1)
            src[prefix + ("x", "extra")] = torch.ones(1)
            state_dict = dict(src.flatten_keys(".").items())
        assert params.load_state_dict(state_dict, strict=strict) is params
        dense.load_state_dict(state_dict, strict=strict)
        assert (params.data == dense.data).all()
        file.close()
        reopened = PersistentTensorDict(filename=filename, backend=backend)
        expected = dense.data
        if layout != "root":
            expected = expected.get(("a", "b", "sub") if layout == "deep" else "sub")
        assert (reopened == expected).all()
        reopened.close()

    @pytest.mark.parametrize("layout", ["root", "nested"])
    def test_load_state_dict_read_only_file(self, tmp_path, layout):
        # #4234: a file opened read-only keeps its values, and the load
        # returns and warns nothing, as before.
        pytest.importorskip("h5py")
        filename = tmp_path / "file.h5"
        PersistentTensorDict.from_dict(
            TensorDict(v=torch.zeros(1)), filename=filename
        ).close()
        file = PersistentTensorDict(filename=filename, mode="r")
        params = TensorDictParams(self._file_layout(layout, file))
        src = params.data.apply(lambda x: x + 1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert params.load_state_dict(src.state_dict()) is params
        assert file["v"].tolist() == [0.0]
        file.close()

    @pytest.mark.parametrize("strict", [False, True])
    def test_load_state_dict_non_tensor_dotted_key(self, strict):
        # #3534: a key with a "." looks like a nested key in a flat state
        # dict: the load writes the value of that key or nothing.
        td = TensorDict({"a.b": torch.zeros(2), "a": TensorDict(c=torch.zeros(1))})
        td.set_non_tensor("s", "old")
        params = TensorDictParams(td)
        src = TensorDict({"a.b": torch.ones(2), "a": TensorDict(c=torch.ones(1))})
        src.set_non_tensor("s", "new")
        try:
            params.load_state_dict(src.state_dict(), strict=strict)
        except (AttributeError, RuntimeError):
            pass
        loaded = (params["a.b"] == 1).all()
        assert loaded or ((params["a", "c"] == 0).all() and params["s"] == "old")

    @staticmethod
    def _params_with_none(kind):
        params = TensorDictParams(TensorDict(a=torch.zeros(3)), no_convert=True)
        getattr(params, f"register_{kind}")("unused", None)
        return params

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize("strict", [True, False])
    @pytest.mark.parametrize("none_value", [False, True])
    @pytest.mark.parametrize("kind", ["buffer", "parameter"])
    def test_load_state_dict_none_buffer(self, kind, none_value, strict, assign):
        # #3541: as in nn.Module, a None buffer is not part of the state, and a
        # None value for it reads as missing.
        params = self._params_with_none(kind)
        module = self._parent(params)
        sd = {"params.a": torch.ones(3)}
        if none_value:
            sd["params.unused"] = None
        result = module.load_state_dict(sd, strict=strict, assign=assign)
        assert result.missing_keys == result.unexpected_keys == []
        assert (params["a"] == 1).all()
        assert (params["a"].data_ptr() == sd["params.a"].data_ptr()) is assign
        assert params._buffers["a"] is params["a"]
        assert "unused" in getattr(params, f"_{kind}s")
        assert params.unused is None

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize("strict", [True, False])
    def test_load_state_dict_none_buffer_unexpected(self, strict, assign):
        # #3541: as in nn.Module, a value for a None buffer is an unexpected key.
        params = self._params_with_none("buffer")
        module = self._parent(params)
        sd = {"params.a": torch.ones(3), "params.unused": torch.ones(1)}
        if strict:
            with pytest.raises(RuntimeError, match='Unexpected key.*"params.unused"'):
                module.load_state_dict(sd, strict=strict, assign=assign)
            return
        result = module.load_state_dict(sd, strict=strict, assign=assign)
        assert result.missing_keys == []
        assert result.unexpected_keys == ["params.unused"]
        assert (params["a"] == 1).all()
        assert params.unused is None

    def test_load_state_dict_none_buffer_nested(self):
        # #3541: assign=True keeps the None buffer of a nested TensorDictParams.
        inner = self._params_with_none("buffer")
        outer = TensorDictParams(TensorDict(b=torch.zeros(2)), no_convert=True)
        outer["sub"] = inner
        module = self._parent(outer)
        sd = {"params.b": torch.ones(2), "params.sub.a": torch.ones(3)}
        result = module.load_state_dict(sd, assign=True)
        assert result.missing_keys == result.unexpected_keys == []
        assert (outer["b"] == 1).all() and (inner["a"] == 1).all()
        assert outer["sub"] is inner
        assert "unused" in inner._buffers and inner.unused is None

    @staticmethod
    def _params_with_non_persistent(no_convert):
        params = TensorDictParams(TensorDict(a=torch.zeros(3)), no_convert=no_convert)
        params.register_buffer("np", torch.full((2,), 5.0), persistent=False)
        return params

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize("strict", [True, False])
    @pytest.mark.parametrize("value", ["absent", "tensor", "shape", "number"])
    @pytest.mark.parametrize("no_convert", [True, False])
    def test_load_state_dict_non_persistent_buffer(
        self, no_convert, value, strict, assign
    ):
        # #3546: a non-persistent buffer that is not a leaf is kept. A value
        # for it is an unexpected key, as in nn.Module, except a tensor of the
        # same shape with assign=False, which is dropped as before.
        params = self._params_with_non_persistent(no_convert)
        buffer = params.np
        module = self._parent(params)
        sd = {"params.a": torch.ones(3)}
        if value != "absent":
            sd["params.np"] = {
                "tensor": torch.ones(2),
                "shape": torch.ones(3),
                "number": 7.0,
            }[value]
        unexpected = value != "absent" and (assign or value != "tensor")
        if unexpected and strict:
            with pytest.raises(
                RuntimeError,
                match=r'Unexpected key\(s\) in state_dict: "params.np"\. $',
            ):
                module.load_state_dict(sd, strict=strict, assign=assign)
        else:
            result = module.load_state_dict(sd, strict=strict, assign=assign)
            assert result.missing_keys == []
            assert result.unexpected_keys == (["params.np"] if unexpected else [])
        assert (params["a"] == 1).all()
        assert (params["a"].data_ptr() == sd["params.a"].data_ptr()) is assign
        assert params._buffers["np"] is buffer
        assert (buffer == 5).all()
        assert "np" in params._non_persistent_buffers_set
        assert set(module.state_dict()) == {"params.a"}
        result = module.load_state_dict(module.state_dict(), assign=assign)
        assert result.missing_keys == result.unexpected_keys == []
        assert params._buffers["np"] is buffer

    @pytest.mark.parametrize("assign", [True, False])
    def test_load_state_dict_non_persistent_buffer_missing(self, assign):
        # #3546: with a missing key, strict=True reports both keys, as
        # nn.Module does.
        params = self._params_with_non_persistent(True)
        buffer = params.np
        module = self._parent(params)
        with pytest.raises(
            RuntimeError,
            match=r'Missing key\(s\) in state_dict: "params.a"\. \n\t'
            r'Unexpected key\(s\) in state_dict: "params.np"\. $',
        ):
            module.load_state_dict({"params.np": 7.0}, assign=assign)
        result = module.load_state_dict({"params.np": 7.0}, strict=False, assign=assign)
        assert result.missing_keys == ["params.a"]
        assert result.unexpected_keys == ["params.np"]
        assert params._buffers["np"] is buffer
        assert (buffer == 5).all()

    def test_load_state_dict_non_persistent_buffer_nested(self):
        # #3546: assign=True keeps the non-persistent buffer of a nested
        # TensorDictParams.
        inner = self._params_with_non_persistent(True)
        buffer = inner.np
        outer = TensorDictParams(TensorDict(b=torch.zeros(2)), no_convert=True)
        outer["sub"] = inner
        module = self._parent(outer)
        sd = {"params.b": torch.ones(2), "params.sub.a": torch.ones(3)}
        result = module.load_state_dict(sd, assign=True)
        assert result.missing_keys == result.unexpected_keys == []
        assert (outer["b"] == 1).all() and (inner["a"] == 1).all()
        assert outer["sub"] is inner
        assert inner._buffers["np"] is buffer

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize("named", [True, False])
    @pytest.mark.parametrize("no_convert", [True, False])
    def test_load_state_dict_non_persistent_name_set_as_leaf(
        self, no_convert, named, assign
    ):
        # #3546: a non-persistent name later set as a leaf still loads as a
        # leaf, and assign=True does not put the old buffer back.
        params = self._params_with_non_persistent(no_convert)
        params["np"] = torch.zeros(2)
        module = self._parent(params)
        assert set(module.state_dict()) == {"params.a", "params.np"}
        sd = {"params.a": torch.ones(3)}
        if named:
            sd["params.np"] = torch.ones(2)
        result = module.load_state_dict(sd, strict=False, assign=assign)
        # nn.Module skips the non-persistent name for a buffer, not for a
        # Parameter.
        missing = [] if named or no_convert else ["params.np"]
        assert result.missing_keys == missing
        assert result.unexpected_keys == []
        leaf = params["np"]
        assert isinstance(leaf, nn.Parameter) is not no_convert
        registered = params._buffers if no_convert else params._parameters
        assert registered["np"] is leaf
        if not named:
            assert (leaf == 0).all()
        elif assign:
            assert leaf.data_ptr() == sd["params.np"].data_ptr()
        elif not no_convert:
            assert (leaf == 1).all()

    @pytest.mark.parametrize("no_convert", [True, False])
    def test_load_state_dict_persistent_buffer_round_trip(self, no_convert):
        # #3546: a persistent buffer that is not a leaf is not in state_dict();
        # an assign=True round trip still returns, and a strict load after it
        # too.
        params = TensorDictParams(TensorDict(a=torch.zeros(3)), no_convert=no_convert)
        params.register_buffer("pb", torch.full((2,), 5.0))
        module = self._parent(params)
        assert set(module.state_dict()) == {"params.a"}
        result = module.load_state_dict(module.state_dict(), assign=True)
        assert result.missing_keys == result.unexpected_keys == []
        result = module.load_state_dict(module.state_dict())
        assert result.missing_keys == result.unexpected_keys == []

    @pytest.mark.parametrize(
        "swap",
        [
            False,
            pytest.param(
                True,
                marks=pytest.mark.xfail(
                    strict=True,
                    reason="#3613: with swap_module_params_on_conversion, detach() keeps the old tensors",
                ),
            ),
        ],
    )
    def test_load_state_dict_assign_locked(self, swap):
        # #3572: detach() and arithmetic on a locked TensorDictParams, called
        # before the load too, give the tensors that assign=True put in.
        params = TensorDictParams(TensorDict(w=torch.zeros(3)))
        module = self._parent(params)
        params.lock_()
        params.detach(), params + 0
        sd = {"params.w": torch.ones(3)}
        prev = torch.__future__.get_swap_module_params_on_conversion()
        torch.__future__.set_swap_module_params_on_conversion(swap)
        try:
            module.load_state_dict(sd, assign=True)
        finally:
            torch.__future__.set_swap_module_params_on_conversion(prev)
        assert params["w"].data_ptr() == sd["params.w"].data_ptr()
        assert params.detach()["w"].data_ptr() == sd["params.w"].data_ptr()
        assert ((params + 0)["w"] == 1).all()

    @pytest.mark.parametrize("locked", [False, True])
    @pytest.mark.parametrize("layout", ["flat", "nested", "nested_params"])
    @pytest.mark.parametrize("bad", ["int", "bool", "inference"])
    def test_load_state_dict_assign_raises(self, bad, layout, locked):
        # #3683: when an entry raises, the entries assigned before it are
        # registered: parameters() and the tensordict hold the same tensors,
        # the cached reads are current, and a later load reaches both.
        content = {"a": torch.zeros(2), "b": torch.zeros(2)}
        last = "b"
        if layout != "flat":
            sub = TensorDict(c=torch.zeros(2), d=torch.zeros(2))
            content["sub"] = TensorDictParams(sub) if layout == "nested_params" else sub
            last = "sub.d"
        params = TensorDictParams(TensorDict(content))
        module = self._parent(params)
        if locked:
            params.lock_()
        # cached on a locked tensordict
        params.detach(), params.flatten_keys()
        names = [name for name, _ in module.named_parameters()]
        state_dict = {name: torch.ones(2) for name in names}
        # a value that cannot become a parameter that requires grad
        if bad == "inference":
            with torch.inference_mode():
                state_dict["params." + last] = torch.ones(2)
        else:
            dtype = torch.int64 if bad == "int" else torch.bool
            state_dict["params." + last] = torch.ones(2, dtype=dtype)
        with pytest.raises(RuntimeError, match="require"):
            module.load_state_dict(state_dict, assign=True)

        def check(value):
            named = dict(module.named_parameters())
            assert list(named) == names
            flat = params.flatten_keys()
            for name in names:
                key = tuple(name.split(".")[1:])
                leaf = params.get(key)
                assert leaf is named[name], name
                assert flat[name[len("params.") :]] is leaf, name
                assert (params.detach().get(key) == leaf).all(), name
                if name != "params." + last:
                    assert (leaf == value).all(), name
            if layout == "nested_params":
                inner = params._param_td.get("sub")
                assert list(inner._parameters) == ["c", "d"]
                for key, leaf in inner._parameters.items():
                    assert leaf is inner.get(key)
            assert all(
                (val == named[name]).all() for name, val in module.state_dict().items()
            )

        check(1)
        # the entry that raised keeps its tensor
        assert (params.get(tuple(last.split("."))) == 0).all()
        module.load_state_dict({name: torch.full((2,), 2.0) for name in names})
        check(2)
        assert (params.get(tuple(last.split("."))) == 2).all()
        assert params.is_locked is locked

    @pytest.mark.parametrize("locked", [False, True])
    def test_load_state_dict_assign_raises_registered_buffer(self, locked):
        # #3683, #3774: a value for a buffer added with register_buffer loads
        # with the leaves. They are registered, and the buffer stays a buffer.
        params = TensorDictParams(TensorDict(a=torch.zeros(2), b=torch.zeros(2)))
        params.register_buffer("stats", torch.zeros(2))
        module = self._parent(params)
        if locked:
            params.lock_()
        params.detach()
        state_dict = {
            "params.a": torch.ones(2),
            "params.b": torch.ones(2),
            "params.stats": torch.ones(2),
        }
        module.load_state_dict(state_dict, assign=True)
        named = dict(module.named_parameters())
        assert list(named) == ["params.a", "params.b"]
        for key in ("a", "b"):
            assert params.get(key) is named["params." + key]
            assert (params.detach().get(key) == params.get(key)).all()
        assert [name for name, _ in module.named_buffers()] == ["params.stats"]
        assert (params.stats == 1).all()
        good = {"params.a": torch.full((2,), 2.0), "params.b": torch.full((2,), 2.0)}
        module.load_state_dict(good)
        assert (params["a"] == 2).all() and (params["b"] == 2).all()
        assert (params.detach()["a"] == 2).all()

    @pytest.mark.parametrize("leaves", [True, False])
    @pytest.mark.parametrize("locked", [False, True])
    def test_load_state_dict_assign_raises_first_entry(self, locked, leaves):
        # #3683: when the first entry raises, nothing was assigned, and the
        # module is as it was: the same tensors under the same names, with the
        # entries that register_buffer and register_parameter added. Without
        # leaves, the value for the added buffer loads instead (#3774).
        content = {"a": torch.zeros(2), "b": torch.zeros(2)} if leaves else {}
        params = TensorDictParams(TensorDict(content))
        params.register_buffer("stats", torch.zeros(2))
        params.register_buffer("scratch", torch.zeros(2), persistent=False)
        params.register_buffer("unused", None)
        params.register_parameter("unused_p", None)
        module = self._parent(params)
        if locked:
            params.lock_()
        detached = params.detach()
        parameters = list(params._parameters.items())
        buffers = list(params._buffers.items())
        if leaves:
            # an integer tensor cannot become a parameter that requires grad
            state_dict = {
                "params.a": torch.ones(2, dtype=torch.int64),
                "params.b": torch.ones(2),
            }
        else:
            state_dict = {"params.stats": torch.ones(2)}
        if leaves:
            with pytest.raises((KeyError, RuntimeError)):
                module.load_state_dict(state_dict, assign=True)
        else:
            module.load_state_dict(state_dict, assign=True)
            buffers[0] = ("stats", state_dict["params.stats"])
        for before, after in (
            (parameters, list(params._parameters.items())),
            (buffers, list(params._buffers.items())),
        ):
            assert [name for name, _ in before] == [name for name, _ in after]
            assert all(old is new for (_, old), (_, new) in zip(before, after))
        assert params._non_persistent_buffers_set == {"scratch"}
        assert all(params.get(key) is params._parameters[key] for key in content)
        assert (params.stats == (0 if leaves else 1)).all()
        if locked:
            assert params.detach() is detached

    @staticmethod
    def _registered_entries(module, leaves, kind, value):
        # The leaf a, then a buffer, a parameter and an attribute parameter
        # that are not leaves of the tensordict.
        if leaves:
            module.register_parameter("a", nn.Parameter(torch.zeros(3)))
        if kind == "buffer":
            module.register_buffer("x", value)
        elif kind == "parameter":
            module.register_parameter("x", nn.Parameter(value, requires_grad=False))
        else:
            module.x = nn.Parameter(value)

    @staticmethod
    def _loaded(module, state_dict):
        # What a load leaves in the module, to compare with a plain nn.Module.
        return [
            (name, type(val), val.requires_grad, val.tolist(), val.data_ptr() == ptr)
            for named in (module.named_parameters(), module.named_buffers())
            for name, val in named
            for ptr in [state_dict[name].data_ptr()]
        ]

    @pytest.mark.parametrize("value", ["tensor", "parameter"])
    @pytest.mark.parametrize("strict", [True, False])
    @pytest.mark.parametrize("locked", [False, True])
    @pytest.mark.parametrize("leaves", [True, False])
    @pytest.mark.parametrize("kind", ["buffer", "parameter", "attribute"])
    def test_load_state_dict_assign_registered_entry(
        self, kind, leaves, locked, strict, value
    ):
        # #3774: a value for an entry that register_buffer, register_parameter
        # or attribute assignment added loads with assign=True, as on a plain
        # nn.Module, with leaves and without: it used to raise KeyError.
        params = TensorDictParams(
            TensorDict(a=torch.zeros(3)) if leaves else TensorDict()
        )
        self._registered_entries(params, False, kind, torch.zeros(2))
        plain = nn.Module()
        self._registered_entries(plain, leaves, kind, torch.zeros(2))
        if locked:
            params.lock_()
        results = []
        for owner in (plain, params):
            state_dict = {"params.x": torch.full((2,), 9.0)}
            if leaves:
                state_dict["params.a"] = torch.full((3,), 2.0)
            if value == "parameter":
                state_dict = {k: nn.Parameter(v) for k, v in state_dict.items()}
            module = self._parent(owner)
            result = module.load_state_dict(state_dict, strict=strict, assign=True)
            assert result.missing_keys == result.unexpected_keys == []
            results.append(self._loaded(module, state_dict))
        assert results[1] == results[0]
        assert (params.x == 9).all()
        assert params.is_locked is locked
        if leaves:
            assert params.get("a") is params._parameters["a"]
            assert (params["a"] == 2).all()
        # The entry is kept: a second load sees it.
        result = module.load_state_dict(
            {k: v.detach() + 1 for k, v in state_dict.items()}, assign=True
        )
        assert result.missing_keys == result.unexpected_keys == []
        assert (params.x == 10).all()

    @pytest.mark.parametrize("strict", [True, False])
    def test_load_state_dict_assign_registered_entry_partial(self, strict):
        # #3774: without leaves, a value for one registered entry loads it and
        # keeps the other one, which is a missing key, as on a plain nn.Module.
        results = []
        for owner in (TensorDictParams(TensorDict()), nn.Module()):
            owner.register_buffer("x", torch.zeros(2))
            owner.register_parameter("w", nn.Parameter(torch.zeros(2)))
            module = self._parent(owner)
            state_dict = {"params.w": torch.full((2,), 4.0)}
            if strict:
                with pytest.raises(
                    RuntimeError,
                    match=r'Missing key\(s\) in state_dict: "params.x"\. $',
                ):
                    module.load_state_dict(state_dict, assign=True)
            else:
                result = module.load_state_dict(state_dict, strict=False, assign=True)
                assert result.missing_keys == ["params.x"]
                assert result.unexpected_keys == []
            results.append(
                [
                    (name, type(val), val.tolist())
                    for named in (module.named_parameters(), module.named_buffers())
                    for name, val in named
                ]
            )
        assert results[0] == results[1]
        assert results[0] == [
            ("params.w", nn.Parameter, [4.0, 4.0]),
            ("params.x", torch.Tensor, [0.0, 0.0]),
        ]

    @pytest.mark.parametrize("locked", [False, True])
    def test_load_state_dict_assign_raises_swap(self, locked):
        # With torch's swap_module_params_on_conversion flag, nn.Module swaps
        # the values in: an entry that raises is reported with the other
        # errors, and the tensordict and parameters() keep the same tensors.
        params = TensorDictParams(TensorDict(a=torch.zeros(2), b=torch.zeros(2)))
        module = self._parent(params)
        if locked:
            params.lock_()
        before = dict(module.named_parameters())
        state_dict = {
            "params.a": torch.ones(2),
            "params.b": torch.ones(2, dtype=torch.int64),
        }
        prev = torch.__future__.get_swap_module_params_on_conversion()
        torch.__future__.set_swap_module_params_on_conversion(True)
        try:
            with pytest.raises(RuntimeError, match="Error.s. in loading state_dict"):
                module.load_state_dict(state_dict, assign=True)
        finally:
            torch.__future__.set_swap_module_params_on_conversion(prev)
        named = dict(module.named_parameters())
        assert list(named) == ["params.a", "params.b"]
        for key in ("a", "b"):
            assert named["params." + key] is before["params." + key]
            assert params.get(key) is named["params." + key]
        assert (params["a"] == 1).all() and (params["b"] == 0).all()

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize("lock", [None, "lock_", "content", "parent"])
    def test_load_state_dict_locked_reads(self, lock, assign):
        # #3572: a locked tensordict caches reads such as detach() and the list
        # of its leaves. After assign=True, the reads of the TensorDictParams,
        # of its nested tensordicts and of a locked tensordict that holds it
        # give the assigned tensors. Unlocked (lock=None) or with assign=False,
        # they already did.
        params = TensorDictParams(
            TensorDict(
                w=torch.zeros(3),
                n=TensorDict(v=torch.zeros(2)),
                sub=TensorDictParams(TensorDict(u=torch.zeros(2))),
            ),
            lock=lock == "content",
        )
        module = self._parent(params)
        root = TensorDict(p=params) if lock == "parent" else params
        if lock in ("lock_", "parent"):
            root.lock_()
        tds = [root, params, params["n"], params["sub"]]
        for td in tds:
            # the reads that fill the caches of a locked tensordict
            td.detach(), td + 0, td.flatten_keys(), td.zero_grad()
            td.requires_grad_()
        sd = {key: torch.ones_like(val) for key, val in module.state_dict().items()}
        module.load_state_dict(sd, assign=assign)
        live = dict(module.named_parameters())
        assert set(live) == {"params.w", "params.n.v", "params.sub.u"}
        for name, param in live.items():
            assert (param.data_ptr() == sd[name].data_ptr()) is assign
            assert params.get(tuple(name.split(".")[1:])) is param
        pointers = {param.data_ptr() for param in live.values()}
        for td in tds:
            detached = td.detach()
            assert {leaf.data_ptr() for leaf in detached.values(True, True)} <= pointers
            assert (detached == 1).all()
            assert (td + 0 == 1).all()
            assert all(
                any(leaf is p for p in live.values())
                for leaf in td.flatten_keys().values()
            )
        # zero_grad and requires_grad_ reach the live parameters
        sum(param.sum() for param in live.values()).backward()
        params["n"].zero_grad()
        assert live["params.n.v"].grad is None
        assert live["params.w"].grad is not None
        root.zero_grad()
        assert all(param.grad is None for param in live.values())
        root.requires_grad_(False)
        assert not any(param.requires_grad for param in live.values())
        root.requires_grad_(True)
        # an optimizer step shows in the reads
        optim = torch.optim.SGD(module.parameters(), lr=1.0)
        sum(param.sum() for param in module.parameters()).backward()
        optim.step()
        for td in tds:
            assert (td.detach() == 0).all()
            assert (td + 0 == 0).all()

    @pytest.mark.parametrize(
        "layout,assign,swap",
        [
            ("as_module", True, False),
            ("as_module", False, False),
            ("content", True, False),
            ("content", False, False),
            ("unlocked", True, False),
            ("unlocked", False, False),
            ("unlocked", True, True),
        ]
        + [(layout, True, True) for layout in ("as_module", "content")],
    )
    def test_load_state_dict_vmap(self, layout, assign, swap):
        # #3572: a vmapped forward that ran before the load computes with the
        # loaded weights after it. A locked tensordict caches its view under
        # vmap: the TensorDictParams that from_modules(as_module=True) returns,
        # and the content of a TensorDictParams(td, lock=True). With
        # swap_module_params_on_conversion, the load of a locked one still
        # raises (#3613).
        nets = [nn.Linear(3, 1) for _ in range(2)]
        if layout == "as_module":
            params = TensorDict.from_modules(*nets, as_module=True)
        else:
            stacked = TensorDict(
                weight=torch.randn(2, 1, 3), bias=torch.randn(2, 1), batch_size=[2]
            )
            params = TensorDictParams(stacked, lock=layout == "content")
        assert params.is_locked is (layout == "as_module")
        assert params._param_td.is_locked is (layout != "unlocked")
        module = self._parent(params)

        def call(params, x):
            with params.to_module(nets[0]):
                return nets[0](x)

        forward = torch.vmap(call, (0, None))
        x = torch.ones(4, 3)
        assert forward(params, x).shape == (2, 4, 1)
        params.detach()
        sd = {key: torch.ones_like(val) for key, val in module.state_dict().items()}
        prev = torch.__future__.get_swap_module_params_on_conversion()
        torch.__future__.set_swap_module_params_on_conversion(swap)
        try:
            module.load_state_dict(sd, assign=assign)
        finally:
            torch.__future__.set_swap_module_params_on_conversion(prev)
        assert all((param == 1).all() for param in module.parameters())
        assert (forward(params, x) == 4).all()
        assert (params.detach() == 1).all()

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize("layout", ["as_module", "content", "locked_td", "holder"])
    def test_load_state_dict_swap_locked(self, layout, assign):
        # #3613: with swap_module_params_on_conversion, torch swaps each leaf
        # with the loaded tensor. The swap refuses a leaf that the cached view
        # under vmap of a locked tensordict refers to, and a cached detach()
        # kept the tensors from before the load. The layers are nested
        # tensordicts; "holder" is a locked tensordict that holds the
        # TensorDictParams.
        nets = [nn.Sequential(nn.Linear(3, 4), nn.Linear(4, 1)) for _ in range(2)]
        if layout == "as_module":
            params = TensorDict.from_modules(*nets, as_module=True)
        else:
            stacked = TensorDict(
                {
                    "0": {"weight": torch.zeros(2, 4, 3), "bias": torch.zeros(2, 4)},
                    "1": {"weight": torch.zeros(2, 1, 4), "bias": torch.zeros(2, 1)},
                },
                batch_size=[2],
            )
            if layout == "locked_td":
                stacked.lock_()
            params = TensorDictParams(stacked, lock=layout == "content")
        module = self._parent(params)
        root = params
        if layout == "holder":
            other = TensorDict(z=torch.zeros(2, 1), batch_size=[2])
            root = TensorDict(p=params, other=other, batch_size=[2]).lock_()
            outside = other.detach()
        assert params.is_locked is (layout in ("as_module", "holder"))
        assert params._param_td.is_locked

        def call(params, x):
            with params.to_module(nets[0]):
                return nets[0](x)

        forward = torch.vmap(call, (0, None))
        x = torch.ones(4, 3)
        assert forward(params, x).shape == (2, 4, 1)
        tds = [root, params, params["0"]]
        for td in tds:
            td.detach()
        before = dict(module.named_parameters())
        sd = {key: torch.ones_like(val) for key, val in module.state_dict().items()}
        prev = torch.__future__.get_swap_module_params_on_conversion()
        torch.__future__.set_swap_module_params_on_conversion(True)
        try:
            result = module.load_state_dict(sd, assign=assign)
        finally:
            torch.__future__.set_swap_module_params_on_conversion(prev)
        assert result.missing_keys == result.unexpected_keys == []
        live = dict(module.named_parameters())
        assert list(live) == list(before) and len(live) == 4
        for name, param in live.items():
            # the swap keeps each parameter and replaces its content
            assert param is before[name]
            assert (param == 1).all()
            assert (param.data_ptr() == sd[name].data_ptr()) is assign
            assert params.get(tuple(name.split(".")[1:])) is param
        assert (forward(params, x) == 17).all()
        pointers = {param.data_ptr() for param in live.values()}
        for td in tds:
            detached = td.detach()
            if td is root and layout == "holder":
                detached = detached["p"]
            assert {leaf.data_ptr() for leaf in detached.values(True, True)} <= pointers
            assert (detached == 1).all()
        if layout == "holder":
            # a tensordict outside the TensorDictParams keeps its cached read
            assert other.detach() is outside

    def test_load_state_dict_swap_locked_raises(self):
        # #3613: with swap_module_params_on_conversion and assign=True, an
        # entry that torch cannot swap is the only one that the error names,
        # and the entry before it is swapped: after a vmapped call on a locked
        # TensorDictParams as on one that was never locked.
        outcomes = []
        for lock in (False, True):
            params = TensorDictParams(
                TensorDict(a=torch.zeros(2, 3), b=torch.zeros(2, 3), batch_size=[2])
            )
            module = self._parent(params)
            if lock:
                params.lock_()
            torch.vmap(lambda td: td["a"].sum())(params)
            before = dict(module.named_parameters())
            sd = {
                "params.a": torch.ones(2, 3),
                "params.b": torch.ones(2, 3, dtype=torch.int64),
            }
            prev = torch.__future__.get_swap_module_params_on_conversion()
            torch.__future__.set_swap_module_params_on_conversion(True)
            try:
                with pytest.raises(
                    RuntimeError, match="Error.s. in loading state_dict"
                ) as err:
                    module.load_state_dict(sd, assign=True)
            finally:
                torch.__future__.set_swap_module_params_on_conversion(prev)
            named = dict(module.named_parameters())
            assert all(named[name] is param for name, param in before.items())
            assert all(params.get(name[7:]) is param for name, param in named.items())
            assert (params.detach() == params).all()
            outcomes.append(
                (
                    str(err.value),
                    params["a"].tolist(),
                    params["b"].tolist(),
                    params["a"].data_ptr() == sd["params.a"].data_ptr(),
                )
            )
        assert outcomes[0] == outcomes[1]
        message, a, b, assigned = outcomes[1]
        assert '"params.b"' in message and '"params.a"' not in message
        assert a == [[1.0] * 3] * 2 and b == [[0.0] * 3] * 2 and assigned

    @pytest.mark.parametrize("assign", [True, False])
    def test_load_state_dict_swap_locked_pre_hooks(self, assign):
        # #3613: with swap_module_params_on_conversion, a load that fails
        # because of a cached read of a locked TensorDictParams erases the
        # caches and loads once more. The pre-hooks of the TensorDictParams
        # run once per load, and stay registered.
        params = TensorDictParams(
            TensorDict(a=torch.zeros(2, 3), b=torch.zeros(2), batch_size=[2]),
            lock=True,
        )
        module = self._parent(params)
        calls = []
        params.register_load_state_dict_pre_hook(lambda *args: calls.append(args[2]))
        torch.vmap(lambda td: td["a"].sum() + td["b"].sum())(params)
        sd = {key: torch.ones_like(val) for key, val in module.state_dict().items()}
        prev = torch.__future__.get_swap_module_params_on_conversion()
        torch.__future__.set_swap_module_params_on_conversion(True)
        try:
            result = module.load_state_dict(sd, assign=assign)
            assert calls == ["params."]
            assert result.missing_keys == result.unexpected_keys == []
            assert (params == 1).all()
            assert (params["a"].data_ptr() == sd["params.a"].data_ptr()) is assign
            assert len(params._load_state_dict_pre_hooks) == 1
            module.load_state_dict(sd, assign=assign)
        finally:
            torch.__future__.set_swap_module_params_on_conversion(prev)
        assert calls == ["params.", "params."]

    @pytest.mark.parametrize("vmap", [False, True])
    @pytest.mark.parametrize("report", ["error", "missing", "unexpected"])
    def test_load_state_dict_swap_locked_hook_reports(self, report, vmap):
        # #3613: with swap_module_params_on_conversion, what a pre-hook of a
        # locked TensorDictParams reports stays, after a vmapped call too:
        # the load gives the result it gives with no vmapped call.
        params = TensorDictParams(
            TensorDict(a=torch.zeros(2, 3), b=torch.zeros(2), batch_size=[2]),
            lock=True,
        )
        module = self._parent(params)
        calls = []

        def hook(owner, state_dict, prefix, *args):
            *_, missing_keys, unexpected_keys, error_msgs = args
            calls.append(prefix)
            if report == "error":
                error_msgs.append("the hook rejects this load")
            elif report == "missing":
                missing_keys.append(prefix + "c")
            else:
                unexpected_keys.append(prefix + "c")

        params.register_load_state_dict_pre_hook(hook)
        if vmap:
            torch.vmap(lambda td: td["a"].sum() + td["b"].sum())(params)
        sd = {key: torch.ones_like(val) for key, val in module.state_dict().items()}
        prev = torch.__future__.get_swap_module_params_on_conversion()
        torch.__future__.set_swap_module_params_on_conversion(True)
        try:
            with pytest.raises(
                RuntimeError, match="Error.s. in loading state_dict"
            ) as err:
                module.load_state_dict(sd)
            if report != "error":
                result = module.load_state_dict(sd, strict=False)
        finally:
            torch.__future__.set_swap_module_params_on_conversion(prev)
        message = str(err.value)
        assert "While swapping" not in message
        expected = {
            "error": "the hook rejects this load",
            "missing": 'Missing key(s) in state_dict: "params.c"',
            "unexpected": 'Unexpected key(s) in state_dict: "params.c"',
        }[report]
        assert expected in message
        assert (params == 1).all()
        if report == "error":
            assert calls == ["params."]
            return
        assert calls == ["params.", "params."]
        assert result.missing_keys == (["params.c"] if report == "missing" else [])
        assert result.unexpected_keys == (
            ["params.c"] if report == "unexpected" else []
        )

    @pytest.mark.parametrize("vmap_params", [False, True])
    def test_load_state_dict_swap_leaf_holder(self, vmap_params):
        # #3613, not fixed: a locked tensordict outside the TensorDictParams
        # holds one of its leaves and ran a vmapped call. With
        # swap_module_params_on_conversion, torch refuses to swap that leaf:
        # a valid assign=True load raises for it alone and leaves the other
        # entries swapped. That is the state main leaves when only the holder
        # ran a vmapped call (vmap_params=False); the fix of #3613 gives the
        # same state when the TensorDictParams ran one too.
        params = TensorDictParams(
            TensorDict(
                w=torch.zeros(2, 3),
                n=TensorDict(v=torch.zeros(2, 3), batch_size=[2]),
                batch_size=[2],
            ),
            lock=True,
        )
        module = self._parent(params)
        holder = TensorDict(x=params["w"], batch_size=[2]).lock_()
        torch.vmap(lambda td: td["x"].sum())(holder)
        if vmap_params:
            torch.vmap(lambda td: td["w"].sum() + td["n", "v"].sum())(params)
        before = dict(module.named_parameters())
        sd = {key: torch.ones_like(val) for key, val in module.state_dict().items()}
        assert list(sd) == ["params.w", "params.n.v"]
        prev = torch.__future__.get_swap_module_params_on_conversion()
        torch.__future__.set_swap_module_params_on_conversion(True)
        try:
            with pytest.raises(
                RuntimeError, match="Error.s. in loading state_dict"
            ) as err:
                module.load_state_dict(sd, assign=True)
        finally:
            torch.__future__.set_swap_module_params_on_conversion(prev)
        message = str(err.value)
        assert '"params.w"' in message and '"params.n.v"' not in message
        named = dict(module.named_parameters())
        assert list(named) == list(before)
        assert all(named[name] is param for name, param in before.items())
        assert params.get("w") is named["params.w"]
        assert params.get(("n", "v")) is named["params.n.v"]
        # the held leaf keeps its values, the other entry is swapped
        assert (params["w"] == 0).all() and (holder["x"] == 0).all()
        assert (params["n", "v"] == 1).all()
        assert params["n", "v"].data_ptr() == sd["params.n.v"].data_ptr()

    @staticmethod
    def _swap_params(cached, cls=TensorDictParams, leaf=torch.Tensor):
        # A locked TensorDictParams with leaves w and n.v and, if cached, a
        # vmapped call that caches a view of its leaves.
        params = cls(
            TensorDict(
                w=torch.full((3,), 5.0).as_subclass(leaf),
                n=TensorDict(v=torch.full((3,), 2.0).as_subclass(leaf), batch_size=[3]),
                batch_size=[3],
            )
        ).lock_()
        if cached:
            torch.vmap(lambda td: td["n", "v"])(params)
        return params

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize("case", ["alias_later", "alias_earlier", "float64"])
    def test_load_state_dict_swap_alias(self, case, assign):
        # #3761: with swap_module_params_on_conversion, the load after a
        # vmapped call on a locked TensorDictParams gives the result of the
        # same load with nothing cached, also when a value of the state dict
        # is a view of a later leaf. The second load copied every entry again,
        # and read the view after the first load had written that leaf.
        results = []
        prev = torch.__future__.get_swap_module_params_on_conversion()
        torch.__future__.set_swap_module_params_on_conversion(True)
        try:
            for cached in (False, True):
                params = self._swap_params(cached)
                if case == "alias_later":
                    sd = {
                        "params.w": params["n", "v"].detach(),
                        "params.n.v": torch.full((3,), 21.0),
                    }
                elif case == "alias_earlier":
                    sd = {
                        "params.w": torch.full((3,), 21.0),
                        "params.n.v": params["w"].detach(),
                    }
                else:
                    sd = {
                        "params.w": torch.ones(3),
                        "params.n.v": torch.full((3,), 1.5, dtype=torch.float64),
                    }
                result = self._parent(params).load_state_dict(sd, assign=assign)
                assert result.missing_keys == result.unexpected_keys == []
                results.append(params)
        finally:
            torch.__future__.set_swap_module_params_on_conversion(prev)
        expected, params = results
        for key in ("w", ("n", "v")):
            assert params[key].dtype == expected[key].dtype
            assert (params[key] == expected[key]).all()
        if case == "alias_later" and not assign:
            assert (params["w"] == 2).all()

    @pytest.mark.parametrize("value", ["plain", "subclass"])
    @pytest.mark.parametrize("assign", [True, False])
    def test_load_state_dict_swap_loads_refused_again(self, assign, value):
        # #3761: after a refused swap of plain tensors, the second load reads
        # the refused entries alone: the extra state is loaded once. A refused
        # value with its own module_load (a tensor subclass) makes it load
        # every entry again, as on main.
        class Counted(TensorDictParams):
            def get_extra_state(self):
                return {}

            def set_extra_state(self, state):
                state["calls"] += 1

        class CountLoads(torch.Tensor):
            loads = 0

            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                if func is torch.Tensor.module_load:
                    cls.loads += 1
                with torch._C.DisableTorchFunctionSubclass():
                    return func(*args, **(kwargs or {}))

        params = self._swap_params(True, Counted)
        extra = {"calls": 0}
        sd = {
            "params.w": torch.ones(3).as_subclass(CountLoads)
            if value == "subclass"
            else torch.ones(3),
            "params.n.v": torch.ones(3),
            "params._extra_state": extra,
        }
        prev = torch.__future__.get_swap_module_params_on_conversion()
        torch.__future__.set_swap_module_params_on_conversion(True)
        try:
            self._parent(params).load_state_dict(sd, assign=assign)
        finally:
            torch.__future__.set_swap_module_params_on_conversion(prev)
        assert extra["calls"] == (1 if value == "plain" else 2)
        # w was refused, and a value with its own module_load is read again.
        assert CountLoads.loads == (2 if value == "subclass" else 0)
        assert (params["w"] == 1).all() and (params["n", "v"] == 1).all()

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize("case", ["value_new", "leaf_scaled"])
    def test_load_state_dict_swap_subclass(self, case, assign):
        # #3761: with swap_module_params_on_conversion, the load after a
        # vmapped call on a locked TensorDictParams gives the result of the
        # same load with nothing cached when a tensor subclass loads in its
        # own way: a value whose module_load returns a new tensor, or a leaf
        # whose module_load stores 2x the value.
        class NewTensor(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                with torch._C.DisableTorchFunctionSubclass():
                    if func is torch.Tensor.module_load:
                        return args[1].detach().clone()
                    return func(*args, **(kwargs or {}))

        class Scaled(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                if func is torch.Tensor.module_load:
                    with torch._C.DisableTorchFunctionSubclass():
                        self, other = args
                        if kwargs.get("assign"):
                            return (other * 2).detach().as_subclass(Scaled)
                        return self.copy_(other * 2).detach()
                return super().__torch_function__(func, types, args, kwargs)

        leaf = Scaled if case == "leaf_scaled" else torch.Tensor
        value = NewTensor if case == "value_new" else torch.Tensor
        results = []
        prev = torch.__future__.get_swap_module_params_on_conversion()
        torch.__future__.set_swap_module_params_on_conversion(True)
        try:
            for cached in (False, True):
                params = self._swap_params(cached, leaf=leaf)
                sd = {
                    "params.w": torch.ones(3).as_subclass(value),
                    "params.n.v": torch.full((3,), 3.0).as_subclass(value),
                }
                self._parent(params).load_state_dict(sd, assign=assign)
                results.append(params)
        finally:
            torch.__future__.set_swap_module_params_on_conversion(prev)
        expected, params = results
        scale = 2 if case == "leaf_scaled" else 1
        for key, loaded in (("w", 1), (("n", "v"), 3)):
            assert type(params[key]) is type(expected[key])
            assert (expected[key] == scale * loaded).all()
            assert (params[key] == expected[key]).all()

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize("case", ["scale", "add"])
    def test_load_state_dict_swap_param_method(self, case, assign):
        # #3761: with swap_module_params_on_conversion, the load after a
        # vmapped call on a locked TensorDictParams gives the result of the
        # same load with nothing cached when the leaves are an nn.Parameter
        # subclass that overrides module_load as a method (Parameter turns
        # __torch_function__ off): the transform is applied once.
        class ScaleParam(nn.Parameter):
            def module_load(self, other, assign=False):
                if assign:
                    return (other * 2).detach()
                return self.copy_(other * 2).detach()

        class AddParam(nn.Parameter):
            def module_load(self, other, assign=False):
                if assign:
                    return (other + 1).detach()
                return self.copy_(other + 1).detach()

        leaf = ScaleParam if case == "scale" else AddParam
        results = []
        prev = torch.__future__.get_swap_module_params_on_conversion()
        torch.__future__.set_swap_module_params_on_conversion(True)
        try:
            for cached in (False, True):
                params = TensorDictParams(
                    TensorDict(
                        w=leaf(torch.full((3,), 5.0)),
                        n=TensorDict(v=leaf(torch.full((3,), 2.0)), batch_size=[3]),
                        batch_size=[3],
                    )
                ).lock_()
                if cached:
                    torch.vmap(lambda td: td["n", "v"])(params)
                sd = {"params.w": torch.ones(3), "params.n.v": torch.full((3,), 3.0)}
                self._parent(params).load_state_dict(sd, assign=assign)
                results.append(params)
        finally:
            torch.__future__.set_swap_module_params_on_conversion(prev)
        expected, params = results
        for key, loaded in (("w", 1.0), (("n", "v"), 3.0)):
            value = loaded * 2 if case == "scale" else loaded + 1
            assert (expected[key] == value).all()
            assert (params[key] == expected[key]).all()

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize(
        "where,case",
        [
            ("key", "fresh"),
            ("key", "alias_later"),
            ("module", "fresh"),
            ("module", "alias_later"),
            ("two_keys", "fresh"),
        ],
    )
    def test_load_state_dict_swap_quoted_name(self, where, case, assign):
        # #3761: with swap_module_params_on_conversion, the load after a
        # vmapped call on a locked TensorDictParams gives the result of the
        # same load with nothing cached when a key of the tensordict, or the
        # name of the module that holds it, contains '", ', the text that
        # follows the key in torch's message. When the message of one key
        # starts as that of another (two_keys), every entry loads again.
        key = {
            "key": 'a", b',
            "module": "w",
            "two_keys": 'w", whose dimensions in the model are x',
        }[where]
        name = 'q", r' if where == "module" else "params"
        other = "w" if where == "two_keys" else "u"
        results = []
        prev = torch.__future__.get_swap_module_params_on_conversion()
        torch.__future__.set_swap_module_params_on_conversion(True)
        try:
            for cached in (False, True):
                params = TensorDictParams(
                    TensorDict(
                        {
                            key: torch.full((3,), 5.0),
                            "n": TensorDict(v=torch.full((3,), 2.0), batch_size=[3]),
                            other: torch.full((3,), 5.0),
                        },
                        batch_size=[3],
                    )
                ).lock_()
                if cached:
                    torch.vmap(lambda td: td["n", "v"])(params)
                module = nn.Module()
                module.add_module(name, params)
                if case == "fresh":
                    value = torch.full((3,), 7.0)
                else:
                    value = params["n", "v"].detach()
                sd = {
                    f"{name}.{key}": value,
                    f"{name}.n.v": torch.full((3,), 21.0),
                    f"{name}.{other}": torch.full((3,), 9.0),
                }
                result = module.load_state_dict(sd, assign=assign)
                assert result.missing_keys == result.unexpected_keys == []
                results.append(params)
        finally:
            torch.__future__.set_swap_module_params_on_conversion(prev)
        expected, params = results
        loaded = 7 if case == "fresh" else 2
        for k, v in ((key, loaded), (("n", "v"), 21), (other, 9)):
            assert (expected[k] == v).all()
            assert (params[k] == expected[k]).all()

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize("layout", ["inner_locked", "held"])
    def test_load_state_dict_swap_nested_locked_raises(self, layout, assign):
        # #3736, not fixed: with swap_module_params_on_conversion, the load
        # after a vmapped call on a locked tensordict in or around a
        # TensorDictParams whose content is not locked raises for the refused
        # swap.
        nested = TensorDict(v=torch.zeros(3), batch_size=[3])
        if layout == "inner_locked":
            inner = TensorDictParams(nested, lock=True)
            params = TensorDictParams(
                TensorDict(w=torch.zeros(3), n=inner, batch_size=[3])
            )
            reader = params
        else:
            params = TensorDictParams(
                TensorDict(w=torch.zeros(3), n=nested, batch_size=[3])
            )
            reader = TensorDict(n=params["n"], batch_size=[3]).lock_()
        assert not params._param_td.is_locked
        module = self._parent(params)
        torch.vmap(lambda td: td["n", "v"])(reader)
        sd = {"params.w": torch.ones(3), "params.n.v": torch.ones(3)}
        prev = torch.__future__.get_swap_module_params_on_conversion()
        torch.__future__.set_swap_module_params_on_conversion(True)
        try:
            with pytest.raises(
                RuntimeError, match="Error.s. in loading state_dict"
            ) as err:
                module.load_state_dict(sd, assign=assign)
        finally:
            torch.__future__.set_swap_module_params_on_conversion(prev)
        message = str(err.value)
        assert 'While swapping the parameter named "params.n.v"' in message
        assert "Expected use_count of t1" in message

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize("lock", [False, True])
    @pytest.mark.parametrize("root", [False, True])
    def test_load_state_dict_tensorclass(self, root, lock, assign):
        # #3572: with a tensorclass in the TensorDictParams, nested or as its
        # content, the load does not warn, and the cached reads give the
        # loaded tensors.
        data = InputTensorClass(a=torch.zeros(2), b=torch.zeros(2))
        params = TensorDictParams(data if root else TensorDict(t=data))
        module = self._parent(params)
        if lock:
            params.lock_()
        tc = params if root else params["t"]
        params.detach(), tc.detach()
        sd = {key: torch.ones_like(val) for key, val in module.state_dict().items()}
        assert len(sd) == 2
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            module.load_state_dict(sd, assign=assign)
        key = "params.a" if root else "params.t.a"
        assert (tc.get("a").data_ptr() == sd[key].data_ptr()) is assign
        assert all((leaf == 1).all() for leaf in params.detach().values(True, True))
        assert (tc.detach().get("b") == 1).all()

    @pytest.mark.parametrize("assign", [True, False])
    def test_load_state_dict_nested_holder(self, assign):
        # #3572: a locked tensordict that holds only a nested tensordict of a
        # TensorDictParams that was never locked.
        params = TensorDictParams(TensorDict(n=TensorDict(v=torch.zeros(2))))
        module = self._parent(params)
        holder = TensorDict(x=params["n"]).lock_()
        holder.detach()
        module.load_state_dict({"params.n.v": torch.ones(2)}, assign=assign)
        assert not params.is_locked
        assert (holder.detach()["x", "v"] == 1).all()

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize("lock", [True, False])
    def test_load_state_dict_freed(self, lock, assign):
        # #3572: the load keeps no reference to the TensorDictParams, which is
        # freed when its last reference is dropped, without the garbage
        # collector.
        enabled = gc.isenabled()
        gc.disable()
        try:
            params = TensorDictParams(
                TensorDict(w=torch.zeros(3), n=TensorDict(v=torch.zeros(2)))
            )
            module = self._parent(params)
            if lock:
                params.lock_()
            state_dict = {k: torch.ones_like(v) for k, v in module.state_dict().items()}
            module.load_state_dict(state_dict, assign=assign)
            ref = weakref.ref(params)
            del module, params
            assert ref() is None
        finally:
            if enabled:
                gc.enable()

    @staticmethod
    def _params_with_extra(kind, no_convert=False, leaves=True):
        # A buffer or a parameter that is registered and is not a leaf of the
        # tensordict: state_dict() does not write it.
        td = TensorDict(a=torch.zeros(3)) if leaves else TensorDict()
        params = TensorDictParams(td, no_convert=no_convert)
        value = torch.full((2,), 5.0)
        if kind == "buffer":
            params.register_buffer("extra", value)
            return params, params._buffers
        params.register_parameter("extra", nn.Parameter(value))
        return params, params._parameters

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize("strict", [True, False])
    @pytest.mark.parametrize("locked", [True, False])
    @pytest.mark.parametrize("no_convert", [True, False])
    @pytest.mark.parametrize("kind", ["buffer", "parameter"])
    def test_load_state_dict_not_a_leaf(self, kind, no_convert, locked, strict, assign):
        # #3652: a module loads its own state dict when the TensorDictParams
        # has a persistent buffer, or a parameter, that is not a leaf. The
        # state dict has no key for it: it is not reported as missing, and
        # assign=True keeps it.
        params, registry = self._params_with_extra(kind, no_convert)
        extra = registry["extra"]
        if locked:
            params.lock_()
        module = self._parent(params)
        sd = {k: v.detach() + 1 for k, v in module.state_dict().items()}
        assert set(sd) == {"params.a"}
        result = module.load_state_dict(sd, strict=strict, assign=assign)
        assert result.missing_keys == result.unexpected_keys == []
        assert (params["a"] == 1).all()
        assert (params["a"].data_ptr() == sd["params.a"].data_ptr()) is assign
        assert registry["extra"] is extra
        assert (extra == 5).all()
        named = (
            module.named_buffers() if kind == "buffer" else module.named_parameters()
        )
        assert dict(named)["params.extra"] is extra
        assert params.is_locked is locked
        assert set(module.state_dict()) == {"params.a"}
        # A second load of each kind sees the entry that the first one kept.
        for again in (True, False):
            result = module.load_state_dict(module.state_dict(), assign=again)
            assert result.missing_keys == result.unexpected_keys == []
            assert registry["extra"] is extra

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize("strict", [True, False])
    @pytest.mark.parametrize("kind", ["buffer", "parameter"])
    def test_load_state_dict_not_a_leaf_none_value(self, kind, strict, assign):
        # #3652: a None value reads as no key, here too.
        params, registry = self._params_with_extra(kind)
        extra = registry["extra"]
        module = self._parent(params)
        sd = {"params.a": torch.ones(3), "params.extra": None}
        result = module.load_state_dict(sd, strict=strict, assign=assign)
        assert result.missing_keys == result.unexpected_keys == []
        assert (params["a"] == 1).all()
        assert registry["extra"] is extra

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize("strict", [True, False])
    def test_load_state_dict_not_a_leaf_prefix(self, strict, assign):
        # #3652: under a longer prefix, next to a module with a buffer of the
        # same name, which is still reported as missing.
        params, registry = self._params_with_extra("buffer")
        extra = registry["extra"]
        root = nn.Module()
        root.child = self._parent(params)
        root.other = nn.Module()
        root.other.register_buffer("extra", torch.zeros(2))
        sd = {"child.params.a": torch.ones(3)}
        if strict:
            with pytest.raises(
                RuntimeError, match=r'Missing key\(s\) in state_dict: "other.extra"\. $'
            ):
                root.load_state_dict(sd, assign=assign)
        else:
            result = root.load_state_dict(sd, strict=False, assign=assign)
            assert result.missing_keys == ["other.extra"]
            assert result.unexpected_keys == []
        sd["other.extra"] = torch.ones(2)
        result = root.load_state_dict(sd, strict=strict, assign=assign)
        assert result.missing_keys == result.unexpected_keys == []
        assert (params["a"] == 1).all()
        assert registry["extra"] is extra
        assert (extra == 5).all()

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize("no_convert", [True, False])
    def test_load_state_dict_not_a_leaf_nested(self, no_convert, assign):
        # #3652: assign=True keeps the buffer and the parameter of a nested
        # TensorDictParams that are not leaves.
        inner, _ = self._params_with_extra("buffer", no_convert)
        inner.register_parameter("weight", nn.Parameter(torch.full((2,), 6.0)))
        buffer, weight = inner._buffers["extra"], inner._parameters["weight"]
        outer = TensorDictParams(TensorDict(b=torch.zeros(2)), no_convert=no_convert)
        outer["sub"] = inner
        module = self._parent(outer)
        sd = {"params.b": torch.ones(2), "params.sub.a": torch.ones(3)}
        result = module.load_state_dict(sd, assign=assign)
        assert result.missing_keys == result.unexpected_keys == []
        assert (outer["b"] == 1).all() and (inner["a"] == 1).all()
        assert outer["sub"] is inner
        assert inner._buffers["extra"] is buffer
        assert inner._parameters["weight"] is weight
        assert set(module.state_dict()) == set(sd)
        assert set(outer._parameters) | set(outer._buffers) == {"b", "sub.a"}

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize("strict", [True, False])
    def test_load_state_dict_not_a_leaf_with_other_buffers(self, strict, assign):
        # #3652: next to a None buffer and a non-persistent buffer, which
        # load as before: a value for either is an unexpected key.
        params, registry = self._params_with_extra("buffer", True)
        params.register_buffer("unused", None)
        params.register_buffer("np", torch.full((2,), 7.0), persistent=False)
        extra, np_buffer = registry["extra"], registry["np"]
        module = self._parent(params)
        sd = {"params.a": torch.ones(3)}
        result = module.load_state_dict(sd, strict=strict, assign=assign)
        assert result.missing_keys == result.unexpected_keys == []
        assert list(registry) == ["a", "extra", "unused", "np"]
        assert registry["extra"] is extra and registry["np"] is np_buffer
        assert registry["unused"] is None
        assert params._non_persistent_buffers_set == {"np"}
        sd.update({"params.unused": torch.ones(1), "params.np": 3.0})
        result = module.load_state_dict(sd, strict=False, assign=assign)
        assert result.missing_keys == []
        assert result.unexpected_keys == ["params.unused", "params.np"]
        assert registry["extra"] is extra and registry["np"] is np_buffer
        assert (extra == 5).all() and (np_buffer == 7).all()

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize("extra", [None, "non_persistent", "buffer", "parameter"])
    def test_load_state_dict_missing_leaf_still_reported(self, extra, assign):
        # #3652: a leaf with no key in the state dict is still a missing key,
        # a buffer as a parameter, with and without an entry that is not a
        # leaf.
        params = TensorDictParams(
            TensorDict(a=torch.zeros(3), n={"b": nn.Parameter(torch.zeros(2))}),
            no_convert=True,
        )
        if extra == "non_persistent":
            params.register_buffer("extra", torch.zeros(2), persistent=False)
        elif extra == "buffer":
            params.register_buffer("extra", torch.zeros(2))
        elif extra == "parameter":
            params.register_parameter("extra", nn.Parameter(torch.zeros(2)))
        module = self._parent(params)
        assert set(module.state_dict()) == {"params.a", "params.n.b"}
        for sd, missing in (
            ({"params.n.b": torch.ones(2)}, ["params.a"]),
            ({"params.a": torch.ones(3)}, ["params.n.b"]),
        ):
            names = ", ".join(f'"{key}"' for key in missing)
            with pytest.raises(
                RuntimeError, match=rf"Missing key\(s\) in state_dict: {names}\. $"
            ):
                module.load_state_dict(sd, assign=assign)
            result = module.load_state_dict(sd, strict=False, assign=assign)
            assert result.missing_keys == missing
            assert result.unexpected_keys == []

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize("leaves", [True, False])
    @pytest.mark.parametrize("kind", ["buffer", "parameter"])
    def test_load_state_dict_not_a_leaf_no_key(self, kind, leaves, assign):
        # #3652: a state dict with no key for the TensorDictParams (it has no
        # leaves, or the checkpoint lacks the module) loads as before. The
        # entry is a missing key, as in 0.15.4. Without leaves, assign=True
        # drops it, and so does not report it (#3728: with leaves it keeps it).
        params, registry = self._params_with_extra(kind, leaves=leaves)
        extra = registry["extra"]
        root = nn.Module()
        root.child = self._parent(params)
        root.other = nn.Linear(1, 1)
        sd = {"other.weight": torch.ones(1, 1), "other.bias": torch.ones(1)}
        missing = ["child.params.a"] * leaves + ["child.params.extra"] * (
            leaves or not assign
        )
        if missing:
            names = ", ".join(f'"{key}"' for key in missing)
            with pytest.raises(
                RuntimeError, match=rf"Missing key\(s\) in state_dict: {names}\. $"
            ):
                root.load_state_dict(sd, assign=assign)
        result = root.load_state_dict(sd, strict=False, assign=assign)
        assert result.missing_keys == missing
        assert result.unexpected_keys == []
        if assign and not leaves:
            assert "extra" not in registry
        else:
            assert registry["extra"] is extra

    @pytest.mark.parametrize("strict", [True, False])
    @pytest.mark.parametrize("locked", [True, False])
    @pytest.mark.parametrize("no_convert", [True, False])
    @pytest.mark.parametrize("kind", ["buffer", "parameter"])
    def test_load_state_dict_not_a_leaf_no_key_assign(
        self, kind, no_convert, locked, strict
    ):
        # #3728: a checkpoint with no key for a TensorDictParams that has
        # leaves, loaded with assign=True, keeps the entry registered after the
        # leaves and reports it as missing, as assign=False does and as 0.15.4
        # did.
        params, registry = self._params_with_extra(kind, no_convert)
        extra = registry["extra"]
        if locked:
            params.lock_()
        root = nn.Module()
        root.child = self._parent(params)
        root.other = nn.Linear(1, 1)
        sd = {"other.weight": torch.ones(1, 1), "other.bias": torch.ones(1)}
        missing = [
            f"child.params.{name}" for name in (*params._parameters, *params._buffers)
        ]
        assert sorted(missing) == ["child.params.a", "child.params.extra"]
        if strict:
            names = ", ".join(f'"{key}"' for key in missing)
            with pytest.raises(
                RuntimeError, match=rf"Missing key\(s\) in state_dict: {names}\. $"
            ):
                root.load_state_dict(sd, assign=True)
        else:
            result = root.load_state_dict(sd, strict=False, assign=True)
            assert result.missing_keys == missing
            assert result.unexpected_keys == []
        assert (root.other.weight == 1).all()
        assert registry["extra"] is extra
        assert list(registry)[-1] == "extra"
        assert (extra == 5).all()
        assert (params["a"] == 0).all()
        named = root.named_buffers() if kind == "buffer" else root.named_parameters()
        assert dict(named)["child.params.extra"] is extra
        assert params.is_locked is locked
        # The loads of the own state dict see the entry that this one kept.
        for again in (True, False):
            result = root.load_state_dict(root.state_dict(), assign=again)
            assert result.missing_keys == result.unexpected_keys == []
            assert registry["extra"] is extra

    @pytest.mark.parametrize("strict", [True, False])
    def test_load_state_dict_not_a_leaf_no_key_non_persistent_leaves(self, strict):
        # #3728: nn.Module reports no non-persistent leaf as missing, so with
        # only such leaves the kept entry is the one missing key. The strict
        # assign=True load now raises on it, as assign=False does and as 0.15.4
        # did: it used to return, having dropped the entry.
        params, registry = self._params_with_extra("buffer", no_convert=True)
        extra = registry["extra"]
        params.register_buffer("a", registry["a"], persistent=False)
        module = self._parent(params)
        if strict:
            with pytest.raises(
                RuntimeError,
                match=r'Missing key\(s\) in state_dict: "params.extra"\. $',
            ):
                module.load_state_dict({}, assign=True)
        else:
            result = module.load_state_dict({}, strict=False, assign=True)
            assert result.missing_keys == ["params.extra"]
            assert result.unexpected_keys == []
        assert list(registry) == ["a", "extra"]
        assert registry["extra"] is extra
        assert (extra == 5).all()
        assert params._non_persistent_buffers_set == {"a"}
        # The load of the own state dict sees the entry that this one kept.
        result = module.load_state_dict(module.state_dict(), assign=True)
        assert result.missing_keys == result.unexpected_keys == []
        assert registry["extra"] is extra

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize("where", ["outer", "inner", "both"])
    def test_load_state_dict_not_a_leaf_no_key_nested(self, where, assign):
        # #3728: with no key for the TensorDictParams, the entry of the outer
        # one is kept and reported as missing. A nested TensorDictParams is not
        # a submodule: its entry is not reported, and it was never dropped.
        inner = TensorDictParams(TensorDict(a=torch.zeros(3)))
        outer = TensorDictParams(TensorDict(b=torch.zeros(2)))
        outer["sub"] = inner
        entries = {}
        if where != "outer":
            inner.register_buffer("extra", torch.full((2,), 5.0))
            entries[inner] = inner._buffers["extra"]
        if where != "inner":
            outer.register_buffer("extra", torch.full((2,), 6.0))
            entries[outer] = outer._buffers["extra"]
        module = self._parent(outer)
        missing = ["params.b", "params.sub.a"]
        if where != "inner":
            missing.append("params.extra")
        result = module.load_state_dict({}, strict=False, assign=assign)
        assert result.missing_keys == missing
        assert result.unexpected_keys == []
        assert outer["sub"] is inner
        for owner, entry in entries.items():
            assert owner._buffers["extra"] is entry
        assert list(outer._parameters) == ["b", "sub.a"]
        assert list(inner._parameters) == ["a"]
        result = module.load_state_dict(module.state_dict(), assign=assign)
        assert result.missing_keys == result.unexpected_keys == []
        for owner, entry in entries.items():
            assert owner._buffers["extra"] is entry

    @pytest.mark.parametrize("assign", [False, True])
    def test_load_after_buffer_becomes_parameter(self, assign):
        # Moving a leaf out of the buffer registry shifts later registrations.
        params = TensorDictParams(
            TensorDict(a=torch.zeros(3), b=torch.ones(2)), no_convert=True
        )
        params.a = nn.Parameter(torch.ones(3))
        stats = torch.full((2,), 3.0)
        params.register_buffer("stats", stats)
        module = self._parent(params)
        state = module.state_dict()
        state["params.a"] = torch.full((3,), 2.0)
        module.load_state_dict(state, assign=assign)
        assert dict(module.named_buffers())["params.stats"] is stats
        torch.testing.assert_close(params.a, state["params.a"])

    @pytest.mark.parametrize("assign", [True, False])
    def test_load_state_dict_not_a_leaf_no_key_other_names(self, assign):
        # #3728: with no key for the TensorDictParams, the entry is kept and
        # reported as missing next to the names that load as before: a None
        # buffer and a non-persistent buffer are kept and are not reported,
        # and assign=True drops a name whose leaf is gone.
        td = TensorDict(a=torch.zeros(3), c=torch.zeros(1))
        params = TensorDictParams(td, no_convert=True)
        del td["c"]
        params.register_buffer("extra", torch.full((2,), 5.0))
        params.register_buffer("unused", None)
        params.register_buffer("np", torch.full((2,), 7.0), persistent=False)
        registry = params._buffers
        assert list(registry) == ["a", "c", "extra", "unused", "np"]
        extra, np_buffer = registry["extra"], registry["np"]
        module = self._parent(params)
        result = module.load_state_dict({}, strict=False, assign=assign)
        stale = [] if assign else ["c"]
        assert result.missing_keys == [
            f"params.{name}" for name in ("a", *stale, "extra")
        ]
        assert result.unexpected_keys == []
        assert list(registry) == ["a", *stale, "extra", "unused", "np"]
        assert registry["extra"] is extra and registry["np"] is np_buffer
        assert registry["unused"] is None
        assert params._non_persistent_buffers_set == {"np"}

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize("strict", [True, False])
    def test_load_state_dict_not_a_leaf_some_keys(self, strict, assign):
        # #3728: a state dict with a key for one leaf of the TensorDictParams
        # loads as before. The entry is kept and is not reported: the other
        # leaf is the missing key.
        params = TensorDictParams(TensorDict(a=torch.zeros(3), b=torch.zeros(2)))
        params.register_buffer("extra", torch.full((2,), 5.0))
        extra = params._buffers["extra"]
        module = self._parent(params)
        sd = {"params.b": torch.ones(2)}
        if strict:
            with pytest.raises(
                RuntimeError, match=r'Missing key\(s\) in state_dict: "params.a"\. $'
            ):
                module.load_state_dict(sd, assign=assign)
        else:
            result = module.load_state_dict(sd, strict=False, assign=assign)
            assert result.missing_keys == ["params.a"]
            assert result.unexpected_keys == []
        assert (params["a"] == 0).all() and (params["b"] == 1).all()
        assert list(params._buffers) == ["extra"]
        assert params._buffers["extra"] is extra

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize("kind", ["buffer", "parameter"])
    def test_load_state_dict_not_a_leaf_setattr(self, kind, assign):
        # #3652: an entry added by attribute assignment loads as one added by
        # register_buffer or register_parameter.
        params = TensorDictParams(TensorDict(a=torch.zeros(3)))
        value = torch.full((2,), 5.0)
        if kind == "buffer":
            params.extra = nn.Buffer(value)
            registry = params._buffers
        else:
            params.extra = nn.Parameter(value)
            registry = params._parameters
        extra = registry["extra"]
        module = self._parent(params)
        result = module.load_state_dict(module.state_dict(), assign=assign)
        assert result.missing_keys == result.unexpected_keys == []
        assert registry["extra"] is extra
        assert (extra == 5).all()

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize(
        "copy_fn",
        [
            TensorDictParams,
            copy.copy,
            lambda params: pickle.loads(pickle.dumps(params)),
        ],
        ids=["TensorDictParams", "copy", "pickle"],
    )
    @pytest.mark.parametrize("kind", ["buffer", "parameter"])
    def test_load_state_dict_not_a_leaf_copy(self, kind, copy_fn, assign):
        # #3652: the copies that keep the entry load too, and assign=True
        # keeps it in them.
        params = copy_fn(self._params_with_extra(kind)[0])
        registry = params._buffers if kind == "buffer" else params._parameters
        extra = registry["extra"]
        module = self._parent(params)
        result = module.load_state_dict(module.state_dict(), assign=assign)
        assert result.missing_keys == result.unexpected_keys == []
        assert registry["extra"] is extra
        assert (extra == 5).all()

    @pytest.mark.parametrize("how", ["del", "pop", "rename", "source"])
    def test_load_state_dict_stale_name(self, how):
        # #3652: a name stays registered when its leaf is deleted or renamed
        # through a nested handle, or in the source tensordict of
        # no_convert=True. It was registered as a leaf, not after the leaves,
        # so it loads as before: it is a missing key, and assign=True drops
        # it.
        td = TensorDict(
            a=torch.zeros(3),
            c=torch.zeros(1),
            n={"b": torch.zeros(2), "d": torch.zeros(1)},
        )
        params = TensorDictParams(td, no_convert=how == "source")
        module = self._parent(params)
        old = {key: value.clone() for key, value in module.state_dict().items()}
        stale, new = "n.b", []
        if how == "del":
            del params["n"]["b"]
        elif how == "pop":
            params["n"].pop("b")
        elif how == "rename":
            params["n"].rename_key_("b", "e")
            new = ["n.e"]
        else:
            del td["c"]
            stale = "c"
        registry = params._buffers if how == "source" else params._parameters
        assert stale in registry
        with pytest.raises(
            RuntimeError, match=rf'Missing key\(s\) in state_dict: "params.{stale}"'
        ):
            module.load_state_dict(module.state_dict())
        assert stale in registry
        result = module.load_state_dict(module.state_dict(), strict=False, assign=True)
        assert result.missing_keys == []
        assert result.unexpected_keys == [f"params.{key}" for key in new]
        leaves = [key for key in ("a", "c", "n.b", "n.d") if key != stale] + new
        assert list(registry) == leaves
        # An older checkpoint, which has the leaf.
        result = module.load_state_dict(old, strict=False, assign=True)
        assert result.missing_keys == [f"params.{key}" for key in new]
        assert result.unexpected_keys == [f"params.{stale}"]
        assert list(registry) == leaves

    @pytest.mark.parametrize("over", [False, True])
    @pytest.mark.parametrize("assign", [True, False])
    def test_load_state_dict_stale_name_and_entry(self, over, assign):
        # #3652: next to a name whose leaf is gone, an entry registered after
        # the leaves loads as in test_load_state_dict_not_a_leaf, and the
        # stale name loads as before, also when register_buffer is called
        # with that name: it keeps its place among the leaves.
        td = TensorDict(a=torch.zeros(3), c=torch.zeros(1))
        params = TensorDictParams(td, no_convert=True)
        del td["c"]
        assert list(params._buffers) == ["a", "c"]
        if over:
            params.register_buffer("c", torch.ones(1))
        params.register_buffer("extra", torch.full((2,), 5.0))
        extra = params._buffers["extra"]
        module = self._parent(params)
        result = module.load_state_dict(
            module.state_dict(), strict=False, assign=assign
        )
        assert result.missing_keys == ([] if assign else ["params.c"])
        assert result.unexpected_keys == []
        assert list(params._buffers) == (
            ["a", "extra"] if assign else ["a", "c", "extra"]
        )
        assert params._buffers["extra"] is extra

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize(
        "steps,kept",
        [
            # A write through the root drops the entry (#3547): unchanged.
            (["extra", "write"], []),
            (["extra", "del extra"], []),
            (["extra", "write", "other"], ["other"]),
            (["extra", "other", "del extra"], ["other"]),
            (["extra", "del extra", "other", "extra"], ["other", "extra"]),
            (["extra", "double"], ["extra"]),
            (["extra", "half"], ["extra"]),
        ],
        ids=lambda val: "-".join(val).replace(" ", "_") or "none",
    )
    def test_load_state_dict_not_a_leaf_order(self, steps, kept, assign):
        # #3652: the entries are the names registered after the leaves. The
        # ones that are still registered at the load are kept and are not
        # reported, in any order of registrations, deletions and writes.
        params = TensorDictParams(TensorDict(a=torch.zeros(3), n={"b": torch.zeros(2)}))
        module = self._parent(params)
        for step in steps:
            if step == "write":
                params["c"] = torch.zeros(1)
            elif step == "double":
                module.double()
            elif step == "half":
                module.half().float()
            elif step.startswith("del "):
                delattr(params, step[4:])
            else:
                params.register_buffer(step, torch.full((2,), 5.0))
        leaves = list(params.keys(True, True))
        entries = {name: params._buffers[name] for name in kept}
        assert list(params._buffers) == kept
        sd = {key: value.detach() + 1 for key, value in module.state_dict().items()}
        assert len(sd) == len(leaves)
        result = module.load_state_dict(sd, assign=assign)
        assert result.missing_keys == result.unexpected_keys == []
        assert list(params._buffers) == kept
        for name, entry in entries.items():
            assert params._buffers[name] is entry
            assert (entry == 5).all()
        for key in leaves:
            assert (params[key] == 1).all()

    def test_load_state_dict_not_a_leaf_no_leaves_two_loads(self):
        # #3652: a TensorDictParams with no leaves loads as before, whatever
        # the state dict has under its prefix: its own state dict has no key
        # to tell the entry by. assign=True drops the entry, so the strict
        # load of the own state dict returns afterwards.
        params, registry = self._params_with_extra("buffer", leaves=False)
        module = self._parent(params)
        with pytest.raises(
            RuntimeError, match=r'Missing key\(s\) in state_dict: "params.extra"'
        ):
            module.load_state_dict(module.state_dict())
        result = module.load_state_dict(
            {"params.bogus": torch.ones(1)}, strict=False, assign=False
        )
        assert result.missing_keys == ["params.extra"]
        assert result.unexpected_keys == ["params.bogus"]
        assert "extra" in registry
        result = module.load_state_dict(
            {"params.bogus": torch.ones(1)}, strict=False, assign=True
        )
        assert result.missing_keys == []
        assert result.unexpected_keys == ["params.bogus"]
        assert "extra" not in registry
        result = module.load_state_dict(module.state_dict())
        assert result.missing_keys == result.unexpected_keys == []

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize("strict", [True, False])
    @pytest.mark.parametrize("kind", ["buffer", "parameter"])
    def test_load_state_dict_not_a_leaf_swap(self, kind, strict, assign):
        # #3652: with swap_module_params_on_conversion, assign=True does not
        # register the leaves again, so the entry was never dropped: it was
        # reported as missing, as with assign=False. It loads as in
        # test_load_state_dict_not_a_leaf.
        params, registry = self._params_with_extra(kind)
        extra = registry["extra"]
        module = self._parent(params)
        sd = {k: v.detach() + 1 for k, v in module.state_dict().items()}
        assert set(sd) == {"params.a"}
        prev = torch.__future__.get_swap_module_params_on_conversion()
        torch.__future__.set_swap_module_params_on_conversion(True)
        try:
            result = module.load_state_dict(sd, strict=strict, assign=assign)
        finally:
            torch.__future__.set_swap_module_params_on_conversion(prev)
        assert result.missing_keys == result.unexpected_keys == []
        assert (params["a"] == 1).all()
        assert registry["extra"] is extra
        assert (extra == 5).all()

    def test_load_state_dict_stale_name_compiled_copy(self, monkeypatch):
        # #3652: under torch.compile, _new_unsafe registers the leaves of a
        # copy again, so the copy has counts of its own and keeps them. A leaf
        # that the counts of the source do not cover is then not an entry of
        # the copy, and its name loads as in test_load_state_dict_stale_name
        # once the leaf is gone. is_compiling is patched so that the copy
        # takes that branch without compiling.
        td = TensorDict(a=torch.zeros(3))
        params = TensorDictParams(td, no_convert="skip")
        td["c"] = torch.zeros(1)
        assert list(params._buffers) == ["a"]
        with monkeypatch.context() as patch:
            patch.setattr("tensordict.nn.params.is_compiling", lambda: True)
            copied = params.copy()
        assert list(copied._buffers) == ["a", "c"]
        del copied._param_td["c"]
        module = self._parent(copied)
        with pytest.raises(
            RuntimeError, match=r'Missing key\(s\) in state_dict: "params.c"'
        ):
            module.load_state_dict(module.state_dict())
        assert list(copied._buffers) == ["a", "c"]
        result = module.load_state_dict(module.state_dict(), strict=False, assign=True)
        assert result.missing_keys == result.unexpected_keys == []
        assert list(copied._buffers) == ["a"]

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize("strict", [True, False])
    @pytest.mark.parametrize("locked", [True, False])
    @pytest.mark.parametrize("no_convert", [True, False])
    @pytest.mark.parametrize("kind", ["buffer", "parameter"])
    def test_load_state_dict_not_a_leaf_no_record(
        self, kind, no_convert, locked, strict, assign
    ):
        # #3727: a module pickled by a release before #3706 has no record of
        # how many names the leaves took, and nothing else is missing from
        # it. Its first load counts the leaves, so it loads its own state
        # dict as in test_load_state_dict_not_a_leaf.
        td = TensorDict(a=torch.zeros(3), n={"b": torch.zeros(2)})
        params = TensorDictParams(td, no_convert=no_convert)
        value = torch.full((2,), 5.0)
        if kind == "buffer":
            params.register_buffer("extra", value)
        else:
            params.register_parameter("extra", nn.Parameter(value))
        if locked:
            params.lock_()
        del params.__dict__["_leaf_counts"]
        module = pickle.loads(pickle.dumps(self._parent(params)))
        params = module.params
        assert "_leaf_counts" not in params.__dict__
        registry = params._buffers if kind == "buffer" else params._parameters
        extra = registry["extra"]
        sd = {k: v.detach() + 1 for k, v in module.state_dict().items()}
        assert set(sd) == {"params.a", "params.n.b"}
        result = module.load_state_dict(sd, strict=strict, assign=assign)
        assert result.missing_keys == result.unexpected_keys == []
        assert (params["a"] == 1).all()
        assert (params["n", "b"] == 1).all()
        assert registry["extra"] is extra
        assert (extra == 5).all()
        assert params.is_locked is locked
        # A second load of each kind sees the entry that the first one kept.
        for again in (True, False):
            result = module.load_state_dict(module.state_dict(), assign=again)
            assert result.missing_keys == result.unexpected_keys == []
            assert registry["extra"] is extra

    @pytest.mark.parametrize("assign", [True, False])
    def test_load_state_dict_no_record_stale_last_name(self, assign):
        # #3727: without the record, a name whose leaf is gone and that comes
        # after the leaves loads as an entry, as in 0.15.4: this object
        # cannot be told from one with a buffer added through
        # register_buffer("c", ...), which has the same state. With the
        # record, test_load_state_dict_stale_name holds.
        td = TensorDict(a=torch.zeros(3), c=torch.zeros(1))
        params = TensorDictParams(td, no_convert=True)
        del td["c"]
        assert list(params._buffers) == ["a", "c"]
        stale = params._buffers["c"]
        del params.__dict__["_leaf_counts"]
        module = self._parent(params)
        result = module.load_state_dict(module.state_dict(), assign=assign)
        assert result.missing_keys == result.unexpected_keys == []
        assert list(params._buffers) == ["a", "c"]
        assert params._buffers["c"] is stale

    @pytest.mark.parametrize("assign", [True, False])
    @pytest.mark.parametrize(
        "how", ["first", "between", "dotted", "rename", "unregistered"]
    )
    def test_load_state_dict_no_record_other_order(self, how, assign):
        # #3727: without the record, when the registries do not start with
        # the names of the leaves, in order, there is nothing to tell an
        # entry by, and the load is the one of before: the name whose leaf is
        # gone and the entry are missing keys, and assign=True drops them.
        td = TensorDict(
            a=torch.zeros(3),
            c=torch.zeros(1),
            n={"b": torch.zeros(2), "d": torch.zeros(1)},
        )
        params = TensorDictParams(td, no_convert=True)
        stale, new = [], []
        if how == "first":
            del td["a"]
            stale = ["a"]
        elif how == "between":
            del td["c"]
            stale = ["c"]
        elif how == "dotted":
            del td["n", "b"]
            stale = ["n.b"]
        elif how == "rename":
            td["n"].rename_key_("d", "e")
            stale, new = ["n.d"], ["n.e"]
        else:
            td["z"] = torch.zeros(1)
            new = ["z"]
        params.register_buffer("extra", torch.full((2,), 5.0))
        names = ["a", "c", "n.b", "n.d", "extra"]
        assert list(params._buffers) == names
        leaves = [name for name in names[:-1] if name not in stale] + new
        assert list(params._leaf_keys()) == leaves
        del params.__dict__["_leaf_counts"]
        module = self._parent(params)
        result = module.load_state_dict(
            module.state_dict(), strict=False, assign=assign
        )
        if assign:
            assert result.missing_keys == []
            assert list(params._buffers) == leaves
        else:
            assert result.missing_keys == [f"params.{key}" for key in [*stale, "extra"]]
            assert result.unexpected_keys == [f"params.{key}" for key in new]
            assert list(params._buffers) == names

    @staticmethod
    def _direct_load_params(kind="nested", lock=None):
        # A parameter, a nested parameter, and a buffer, all zeros.
        sub = TensorDict(w=torch.zeros(2))
        if kind == "holder":
            sub = TensorDictParams(sub)
        elif kind == "tensorclass":
            sub = InputTensorClass(a=torch.zeros(2), b=torch.zeros(2))
        td = TensorDict(a=nn.Parameter(torch.zeros(3)), sub=sub, buf=torch.zeros(2))
        if kind == "no_convert":
            td["sub", "w"] = nn.Parameter(td["sub", "w"])
        params = TensorDictParams(
            td, no_convert=kind == "no_convert", lock=lock == "content"
        )
        if lock == "params":
            params.lock_()
        return params

    @staticmethod
    def _direct_load_state(params):
        # The state of params that a failed load must not change.
        return (
            [(k, id(v), v.tolist()) for k, v in params.items(True, True)],
            [(k, id(v)) for k, v in params.named_parameters()],
            [(k, id(v)) for k, v in params.named_buffers()],
        )

    @pytest.mark.parametrize("strict", [True, False])
    @pytest.mark.parametrize("lock", [None, "params", "content"])
    @pytest.mark.parametrize("kind", ["nested", "no_convert", "holder", "tensorclass"])
    @pytest.mark.parametrize(
        "form",
        [
            lambda td: dict(td.flatten_keys(".")),
            lambda td: {
                k if isinstance(k, tuple) else (k,): v for k, v in td.items(True, True)
            },
            lambda td: td.to_dict(),
            lambda td: td,
            lambda td: td.state_dict(),
            lambda td: td.state_dict(flatten=False),
            lambda td: TensorDictParams(td, no_convert=True),
            lambda td: TensorDictParams(td, no_convert=True).state_dict(),
        ],
        ids=[
            "dotted",
            "tuple",
            "dict",
            "tensordict",
            "tensordict_state_dict",
            "tensordict_state_dict_nested",
            "params",
            "params_state_dict",
        ],
    )
    def test_load_state_dict_assign_direct(self, form, kind, lock, strict):
        # #3651: called on the TensorDictParams, assign=True puts the tensors
        # of the state dict in the entries. It loaded nothing, and raised on a
        # locked TensorDictParams.
        params = self._direct_load_params(kind, lock)
        ckpt = TensorDict(params.detach().to_dict())
        ckpt = ckpt.apply(lambda x: torch.ones_like(x, dtype=torch.float64))
        module = self._parent(params)
        trained = {name for name, _ in params.named_parameters()}
        assert trained == ({"a"} if kind == "tensorclass" else {"a", "sub.w"}) | (
            set() if kind == "no_convert" else {"buf"}
        )
        # locked reads that the load must not leave stale
        params.detach(), params.data
        assert params.load_state_dict(form(ckpt), strict=strict, assign=True) is params
        leaves = dict(params.items(True, True))
        assert len(leaves) == (4 if kind == "tensorclass" else 3)
        for key, leaf in leaves.items():
            assert leaf.data_ptr() == ckpt[key].data_ptr()
            assert leaf.dtype == torch.float64
            assert params.detach().get(key).data_ptr() == leaf.data_ptr()
            assert params.data.get(key).data_ptr() == leaf.data_ptr()
            name = key if isinstance(key, str) else ".".join(key)
            is_param = name in trained
            assert isinstance(leaf, nn.Parameter) is leaf.requires_grad is is_param
            named = module.named_parameters() if is_param else module.named_buffers()
            assert dict(named)["params." + name] is leaf
        if kind == "holder":
            assert params["sub"]._parameters["w"] is params["sub", "w"]
        assert params.is_locked is (lock == "params")
        assert params._param_td.is_locked is (lock is not None)

    @pytest.mark.parametrize("strict", [True, False])
    @pytest.mark.parametrize(
        "value",
        [
            7,
            7.0,
            np.full(2, 7.0),
            torch.tensor(7.0),
            torch.full((1,), 7, dtype=torch.int32),
            torch.full((2,), 7),
        ],
        ids=["int", "float", "array", "0d", "broadcast", "integers"],
    )
    def test_load_state_dict_assign_direct_not_the_entry(self, value, strict):
        # #3651: a value that cannot be the entry itself loads as with
        # assign=False: the entry keeps its shape, dtype and requires_grad.
        for assign in (False, True):
            params = self._direct_load_params()
            sd = {"a": torch.ones(3), "sub": {"w": value}, "buf": torch.ones(2)}
            params.load_state_dict(sd, strict=strict, assign=assign)
            assert params["sub", "w"].tolist() == [7.0, 7.0]
            assert params["sub", "w"].dtype == torch.float32
            assert isinstance(params["sub", "w"], nn.Parameter)
            assert params._parameters["sub.w"] is params["sub", "w"]
            assert (params["a"].data_ptr() == sd["a"].data_ptr()) is assign

    @pytest.mark.parametrize(
        "value",
        [torch.full((1,), 7.0), torch.full((2,), 7), 7, np.full(2, 7.0)],
        ids=["broadcast", "int", "number", "array"],
    )
    def test_load_state_dict_assign_direct_from_meta(self, value):
        # #3651: these values load into a model on the meta device too, where
        # a copy into the entry would load nothing.
        params = TensorDictParams(TensorDict(w=torch.zeros(2, device="meta")))
        params.load_state_dict({"w": value}, assign=True)
        assert params["w"].tolist() == [7.0, 7.0]
        assert params["w"].dtype == torch.float32
        assert params._parameters["w"] is params["w"]

    @pytest.mark.parametrize("lock", [None, "params", "content"])
    def test_load_state_dict_assign_direct_memmap(self, lock, tmp_path):
        # #3651: a memory-mapped checkpoint loads: nn.Parameter refuses a
        # MemoryMappedTensor, and raised after the buffer was replaced.
        TensorDict(step=torch.ones(1, dtype=torch.long), w=torch.ones(2)).memmap(
            tmp_path
        )
        params = TensorDictParams(
            TensorDict(step=torch.zeros(1, dtype=torch.long), w=torch.zeros(2)),
            lock=lock == "content",
        )
        if lock == "params":
            params.lock_()
        ckpt = TensorDict.load_memmap(tmp_path)
        params.load_state_dict(ckpt, assign=True)
        assert (params == 1).all() and (params.data == 1).all()
        assert params["w"].data_ptr() == ckpt["w"].data_ptr()
        assert type(params["w"]) is nn.Parameter and params["w"].requires_grad
        assert params._parameters["w"] is params["w"]
        assert params._buffers["step"] is params["step"]

    @pytest.mark.parametrize("device", ["cpu", "meta"])
    @pytest.mark.parametrize("nested", [True, False])
    @pytest.mark.parametrize("kind", ["lazy", "h5"])
    def test_load_state_dict_assign_direct_new_tensors(
        self, kind, nested, device, tmp_path
    ):
        # #3651: a lazy stack and an h5 file make new tensors at every read.
        # Those of a nested one kept the dtype of the entry, and loaded nothing
        # into a model on the meta device.
        value = TensorDict(w=torch.arange(4.0, dtype=torch.float64).view(2, 2))
        value["x"] = TensorDict(y=value["w"] + 4)
        if kind == "lazy":
            value.batch_size = value["x"].batch_size = [2]
            ckpt = lazy_stack(list(value.unbind(0)))
        else:
            pytest.importorskip("h5py")
            ckpt = PersistentTensorDict.from_dict(value, tmp_path / "ckpt.h5")
        params = value.apply(lambda x: torch.zeros(2, 2, device=device))
        if nested:
            value, params, ckpt = (
                TensorDict(sub=value),
                TensorDict(sub=params),
                {"sub": ckpt},
            )
        params = TensorDictParams(params)
        params.load_state_dict(ckpt, assign=True)
        for key, leaf in params.items(True, True):
            assert leaf.dtype == torch.float64 and leaf.device.type == "cpu"
            assert leaf.tolist() == value[key].tolist()
            assert isinstance(leaf, nn.Parameter)

    @pytest.mark.parametrize("strict", [True, False])
    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize(
        "value",
        [
            7,
            np.full(2, 7.0),
            {"w": torch.full((2,), 7.0)},
            TensorDict(w=torch.full((2,), 7.0)),
            lazy_stack([TensorDict(w=torch.tensor(7.0)) for _ in range(2)]),
        ],
        ids=["number", "array", "dict", "tensordict", "lazy"],
    )
    @pytest.mark.parametrize("parents", [["net"], ["net", "other"]])
    @pytest.mark.parametrize("tensors", ["tuple", "dotted", "tensordict"])
    def test_load_state_dict_assign_direct_mixed(
        self, tensors, parents, value, reverse, strict
    ):
        # #3651: a tensor and another value under one parent. The tensors
        # replaced the whole parent, and the other value was lost.
        is_leaf = isinstance(value, (int, np.ndarray))
        step = torch.zeros(2) if is_leaf else TensorDict(w=torch.zeros(2))
        net = TensorDict(weight=torch.zeros(2), step=step, kept=torch.zeros(2))
        sd = {}
        for key in parents:
            sd[key, "step"] = value
            if tensors == "tensordict":
                sd[key] = TensorDict(weight=torch.ones(2))
            elif tensors == "dotted":
                sd[f"{key}.weight"] = torch.ones(2)
            else:
                sd[key, "weight"] = torch.ones(2)
        if reverse:
            sd = dict(reversed(sd.items()))
        for assign in (False, True):
            params = TensorDictParams(TensorDict({k: net.clone() for k in parents}))
            if strict:
                # A tuple key is not a key of the tensordict.
                state = self._direct_load_state(params)
                with pytest.raises(RuntimeError, match="key sets don't match"):
                    params.load_state_dict(sd, assign=assign)
                assert self._direct_load_state(params) == state
                continue
            params.load_state_dict(sd, strict=False, assign=assign)
            for key in parents:
                loaded = params[key, "step"] if is_leaf else params[key, "step", "w"]
                assert loaded.tolist() == [7.0, 7.0]
                assert params[key, "weight"].tolist() == [1.0, 1.0]
                assert params[key, "kept"].tolist() == [0.0, 0.0]

    @pytest.mark.parametrize("number_first", [True, False])
    def test_load_state_dict_assign_direct_twice(self, number_first):
        # #3651: of two values for one entry, assign=True keeps the one that
        # assign=False keeps.
        sd = [(("net", "w"), 7), ("net.w", torch.ones(2))]
        for assign in (False, True):
            params = TensorDictParams(TensorDict(net=TensorDict(w=torch.zeros(2))))
            params.load_state_dict(
                dict(sd if number_first else sd[::-1]), strict=False, assign=assign
            )
            assert params["net", "w"].tolist() == [1.0, 1.0]

    def test_load_state_dict_assign_direct_nested_missing(self):
        # #3651: strict does not look into a nested tensordict, as with
        # assign=False.
        for assign in (False, True):
            net = TensorDict(w=torch.zeros(2), x=torch.zeros(2))
            params = TensorDictParams(TensorDict(net=net))
            sd = {"net": TensorDict(w=torch.ones(2))}
            params.load_state_dict(sd, assign=assign)
            assert params["net", "w"].tolist() == [1.0, 1.0]
            assert params["net", "x"].tolist() == [0.0, 0.0]

    @pytest.mark.parametrize("kind", ["tensordict", "lazy"])
    def test_load_state_dict_assign_direct_keeps_state_dict(self, kind):
        # #3651: the load does not write into a tensordict of the state dict.
        params = TensorDictParams(TensorDict(sub=TensorDict(w=torch.zeros(2))))
        ckpt = TensorDict(w=torch.ones(2))
        if kind == "lazy":
            ckpt = lazy_stack([TensorDict(w=torch.ones(())) for _ in range(2)])
        sd = {"sub": ckpt, ("sub", "w"): 7}
        params.load_state_dict(sd, strict=False, assign=True)
        assert params["sub", "w"].tolist() == [7.0, 7.0]
        assert ckpt["w"].tolist() == [1.0, 1.0] and sd["sub"] is ckpt

    def test_load_state_dict_assign_direct_refused_parameter(self):
        # #3651: a tensor that nn.Parameter refuses raises before any entry
        # changes.
        class Refused(torch.Tensor):
            def detach(self):
                return super().detach().as_subclass(torch.Tensor)

        td = TensorDict(buf=torch.zeros(2, dtype=torch.long), w=torch.zeros(2))
        params = TensorDictParams(td)
        state = self._direct_load_state(params)
        sd = {"buf": torch.ones(2, dtype=torch.long)}
        sd["w"] = torch.ones(2).as_subclass(Refused)
        with pytest.raises(RuntimeError, match="Creating a Parameter"):
            params.load_state_dict(sd, assign=True)
        assert self._direct_load_state(params) == state

    def test_load_state_dict_assign_direct_inference_tensor(self):
        # #3651: torch refuses an inference tensor as a parameter that
        # requires grad.
        params = self._direct_load_params()
        with torch.inference_mode():
            sd = {"a": torch.ones(3), "sub.w": torch.ones(2), "buf": torch.ones(2)}
        params.load_state_dict(sd, assign=True)
        assert (params == 1).all()
        assert params["a"].requires_grad and not params["a"].is_inference()

    @pytest.mark.parametrize("lock", [None, "params", "content"])
    @pytest.mark.parametrize(
        "bad",
        [
            {"buf": None},
            {"buf": "a string"},
            {"buf": torch.ones(7)},
            {"a": 1.0, "buf": torch.ones(7)},
            {"sub": {"w": torch.ones(7)}},
            {"sub": {}},
            {"sub": {"w": torch.ones(2), "extra": torch.ones(2)}},
            {"extra": torch.ones(1)},
            {"missing": "a"},
            {"missing": "buf"},
        ],
        ids=[
            "none",
            "string",
            "shape",
            "broadcast_then_shape",
            "nested_shape",
            "nested_missing",
            "nested_extra",
            "extra",
            "missing_first",
            "missing_last",
        ],
    )
    def test_load_state_dict_assign_direct_raises(self, bad, lock):
        # #3651: a state dict that does not fit raises what assign=False
        # raises, before any entry changes.
        errors = []
        for assign in (False, True):
            params = self._direct_load_params(lock=lock)
            sd = {"a": torch.ones(3), "sub": {"w": torch.ones(2)}, "buf": torch.ones(2)}
            sd.update(bad)
            sd.pop(sd.pop("missing", None), None)
            state = self._direct_load_state(params)
            with pytest.raises(Exception) as err:
                params.load_state_dict(sd, assign=assign)
            errors.append(err.type)
            if assign:
                assert self._direct_load_state(params) == state
        assert errors[0] is errors[1]

    @pytest.mark.parametrize("assign", [False, True])
    def test_load_state_dict_assign_direct_subclass(self, assign):
        # a subclass that renames old keys, with the signature of nn.Module
        class Migrating(TensorDictParams):
            def _load_from_state_dict(
                self, state_dict, prefix, metadata, strict, missing, unexpected, errors
            ):
                if f"{prefix}old" in state_dict:
                    state_dict[f"{prefix}w"] = state_dict.pop(f"{prefix}old")
                super()._load_from_state_dict(
                    state_dict, prefix, metadata, strict, missing, unexpected, errors
                )

        params = Migrating(TensorDict(w=torch.zeros(2)))
        params.load_state_dict({"w": torch.ones(2)}, assign=assign)
        assert (params["w"] == 1).all()

    def test_load_state_dict_assign_direct_partial(self):
        # #3651: strict=False keeps the entries that the state dict lacks, and
        # ignores its other keys, as assign=False does.
        params = self._direct_load_params()
        params.register_buffer("registered", torch.zeros(1))
        params._param_td["late"] = torch.zeros(1)
        a, buf = params["a"], params["buf"]
        sd = {"sub.w": torch.ones(2), "sub.x": torch.ones(2), "y": torch.ones(2)}
        sd.update(registered=torch.ones(1), late=torch.ones(1))
        params.load_state_dict(sd, strict=False, assign=True)
        assert params["a"] is a and params["buf"] is buf
        assert params["sub", "w"].data_ptr() == sd["sub.w"].data_ptr()
        # An entry that the wrapped tensordict got on its own loads too.
        assert params["late"].data_ptr() == sd["late"].data_ptr()
        assert set(params.keys(True, True)) == {"a", ("sub", "w"), "buf", "late"}
        assert params._buffers["registered"].tolist() == [0.0]
        # Nothing to load: nothing changes.
        params = TensorDictParams(TensorDict())
        params.register_buffer("registered", torch.zeros(1))
        params.load_state_dict({}, assign=True)
        assert list(params._buffers) == ["registered"]

    def test_load_state_dict_assign_direct_parameter(self):
        # #3651: an nn.Parameter of the state dict becomes the entry, with the
        # requires_grad of the one it replaces.
        params = TensorDictParams(
            TensorDict(
                a=nn.Parameter(torch.zeros(3)),
                b=nn.Parameter(torch.zeros(2), requires_grad=False),
            )
        )
        sd = {"a": nn.Parameter(torch.ones(3)), "b": nn.Parameter(torch.ones(2))}
        params.load_state_dict(sd, assign=True)
        assert params["a"] is sd["a"] and params["b"] is sd["b"]
        assert params["a"].requires_grad and not params["b"].requires_grad

    def test_load_state_dict_assign_direct_locked_holder(self):
        # #3651: a locked tensordict that holds the TensorDictParams sees the
        # new tensors, and an optimizer built before the load keeps the old.
        params = self._direct_load_params()
        holder = TensorDict(x=params).lock_()
        holder.detach(), holder.data
        old = params["a"]
        optimizer = torch.optim.SGD(params.parameters(), lr=1.0)
        params.load_state_dict({"a": torch.ones(3)}, strict=False, assign=True)
        for view in (holder, holder.detach(), holder.data):
            assert (view["x", "a"] == 1).all()
        assert optimizer.param_groups[0]["params"][0] is old
        assert params["a"] is not old and (old == 0).all()

    @pytest.mark.parametrize("lock", [None, "params"])
    def test_load_state_dict_assign_direct_swap(self, lock):
        # #3651: the load does not depend on swap_module_params_on_conversion.
        params = self._direct_load_params(lock=lock)
        params.detach()
        sd = {"a": torch.ones(3), "sub.w": torch.ones(2), "buf": torch.ones(2)}
        prev = torch.__future__.get_swap_module_params_on_conversion()
        torch.__future__.set_swap_module_params_on_conversion(True)
        try:
            params.load_state_dict(sd, assign=True)
        finally:
            torch.__future__.set_swap_module_params_on_conversion(prev)
        assert params["a"].data_ptr() == sd["a"].data_ptr()
        assert (params.detach() == 1).all()

    @staticmethod
    def _apply_params(device=None):
        # A parameter, a nested parameter, a buffer, and a nested
        # TensorDictParams with a parameter and a buffer.
        return TensorDictParams(
            TensorDict(
                w=torch.randn(3),
                n={"b": torch.randn(2)},
                buf=torch.arange(2),
                sub=TensorDictParams(TensorDict(v=torch.randn(2), ib=torch.arange(3))),
                device=device,
            )
        )

    @staticmethod
    def _check_registered(params):
        registered = {**dict(params.named_parameters()), **dict(params.named_buffers())}
        leaves = {
            ".".join(key) if isinstance(key, tuple) else key: leaf
            for key, leaf in params.items(True, True)
        }
        assert registered.keys() == leaves.keys()
        for name, leaf in leaves.items():
            assert registered[name] is leaf, name

    @pytest.mark.parametrize("locked", [True, False])
    @pytest.mark.parametrize("op", ["to_empty", "meta", "overwrite"])
    def test_apply_replaced_leaves(self, op, locked):
        # #3440: when nn.Module._apply replaces the tensors (meta, to_empty,
        # overwrite_module_params_on_conversion), the leaves are the new
        # tensors that named_parameters() and named_buffers() return.
        if op == "to_empty":
            with torch.device("meta"):
                params = self._apply_params()
        else:
            params = self._apply_params()
        params.lock_() if locked else params.unlock_()
        module = self._parent(params)
        if op == "to_empty":
            module.to_empty(device="cpu")
            device, dtype = torch.device("cpu"), torch.float32
        elif op == "meta":
            module.to("meta")
            device, dtype = torch.device("meta"), torch.float32
        else:
            overwrite = torch.__future__.get_overwrite_module_params_on_conversion()
            torch.__future__.set_overwrite_module_params_on_conversion(True)
            try:
                module.double()
            finally:
                torch.__future__.set_overwrite_module_params_on_conversion(overwrite)
            device, dtype = torch.device("cpu"), torch.float64
        assert params.is_locked is locked
        for key in ("w", ("n", "b"), ("sub", "v")):
            assert isinstance(params[key], nn.Parameter)
            assert params[key].device == device and params[key].dtype == dtype
        for key in ("buf", ("sub", "ib")):
            assert params[key].device == device and params[key].dtype == torch.int64
        self._check_registered(params)
        self._check_registered(params["sub"])
        assert set(dict(module.named_parameters())) == {
            "params.w",
            "params.n.b",
            "params.sub.v",
        }

    def test_apply_replaced_leaves_td_device(self):
        # #3440: the new leaves are not cast to the former device of the
        # tensordict.
        params = self._apply_params(device="cpu")
        self._parent(params).to("meta")
        assert params.device == torch.device("meta")
        assert all(leaf.is_meta for leaf in params.values(True, True))
        self._check_registered(params)

    @pytest.mark.parametrize("swap", [True, False])
    @pytest.mark.parametrize("op", ["cpu", "double", "share_memory"])
    def test_apply_keeps_leaves(self, op, swap):
        # #3440: a conversion that does not replace the tensors keeps every
        # leaf object.
        params = self._apply_params()
        module = self._parent(params)
        leaves = dict(params.items(True, True))
        prev = torch.__future__.get_swap_module_params_on_conversion()
        torch.__future__.set_swap_module_params_on_conversion(swap)
        try:
            getattr(module, op)()
        finally:
            torch.__future__.set_swap_module_params_on_conversion(prev)
        assert set(params.keys(True, True)) == set(leaves)
        for key, leaf in params.items(True, True):
            assert leaf is leaves[key], key
        self._check_registered(params)
        self._check_registered(params["sub"])

    @pytest.mark.parametrize("lock", [None, "lock_", "parent", "both"])
    @pytest.mark.parametrize(
        "op",
        [
            "double",
            "to_dtype",
            "half",
            "float",
            "swap",
            "overwrite",
            "meta",
            "to_empty",
        ],
    )
    def test_apply_locked_reads(self, op, lock):
        # #3591: a locked tensordict caches reads such as detach() and dtype.
        # After a conversion, the reads of the TensorDictParams and of a locked
        # tensordict that holds it give the converted leaves. Unlocked
        # (lock=None), they already did.
        with torch.device("meta" if op == "to_empty" else "cpu"):
            params = TensorDictParams(
                TensorDict(
                    w=torch.zeros(3),
                    n={"b": torch.zeros(2)},
                    sub=TensorDictParams(TensorDict(v=torch.zeros(2))),
                )
            )
        if lock in ("lock_", "both"):
            params.lock_()
        parent = TensorDict(p=params)
        if lock in ("parent", "both"):
            parent.lock_()
        params.detach()
        params.dtype
        parent.detach()
        self._convert(self._parent(params), op)
        assert params.is_locked is (lock is not None)
        leaf = params["w"]
        assert params.dtype == leaf.dtype
        for td, prefix in ((params, ()), (parent, ("p",))):
            detached = td.detach()
            for key in (("w",), ("n", "b"), ("sub", "v")):
                leaf = params[key]
                got = detached[prefix + key]
                assert got.dtype == leaf.dtype and got.device == leaf.device, key
                if not leaf.is_meta:
                    assert got.data_ptr() == leaf.data_ptr(), key

    @pytest.mark.parametrize("lock", ["lock_", "parent"])
    @pytest.mark.parametrize("op", ["double", "to_dtype"])
    def test_apply_locked_reads_threads(self, op, lock, monkeypatch):
        # A thread that reads a locked TensorDictParams while another thread
        # converts its module does not leave the old parameters cached: the
        # conversion pauses inside nn.Module._apply, before it swaps any
        # parameter, while this thread reads.
        params = TensorDictParams(
            TensorDict(
                w=torch.zeros(3),
                n={"b": torch.zeros(2)},
                sub=TensorDictParams(TensorDict(v=torch.zeros(2))),
            )
        )
        if lock == "lock_":
            params.lock_()
        parent = TensorDict(p=params).lock_()
        module = self._parent(params)
        paused, resume = threading.Event(), threading.Event()
        get_swap = torch.__future__.get_swap_module_params_on_conversion

        def pause_once():
            if threading.current_thread() is thread and not paused.is_set():
                paused.set()
                resume.wait(10)
            return get_swap()

        monkeypatch.setattr(
            torch.__future__, "get_swap_module_params_on_conversion", pause_once
        )
        thread = threading.Thread(target=self._convert, args=(module, op))
        thread.start()
        try:
            assert paused.wait(10)
            assert params.detach()["w"].dtype == torch.float32
            assert params.dtype == torch.float32
            assert parent.detach()["p", "w"].dtype == torch.float32
        finally:
            resume.set()
            thread.join(10)
        assert not thread.is_alive()
        assert params["w"].dtype == torch.float64
        assert params.dtype == torch.float64
        for td, prefix in ((params, ()), (parent, ("p",))):
            detached = td.detach()
            for key in (("w",), ("n", "b"), ("sub", "v")):
                leaf = params[key]
                got = detached[prefix + key]
                assert got.dtype == leaf.dtype == torch.float64, key
                assert got.data_ptr() == leaf.data_ptr(), key

    def test_lock_shared_params_keeps_both_parents_threads(self):
        # Two threads that lock two roots sharing a TensorDictParams keep both
        # roots as lock parents of it. Thread A pauses right after it reads
        # the (still missing) parents of the params, and thread B locks the
        # other root then.
        class PausingDict(dict):
            def get(self, key, default=None):
                value = super().get(key, default)
                if (
                    key == "__lock_parents_weakrefs"
                    and threading.current_thread() is thread_a
                    and not paused.is_set()
                ):
                    paused.set()
                    assert resume.wait(30)
                return value

        params = TensorDictParams(TensorDict(w=torch.zeros(3)))
        roots = [TensorDict(p=params), TensorDict(p=params)]
        paused, resume = threading.Event(), threading.Event()
        errors = []

        def lock(root):
            try:
                root.lock_()
            except Exception as err:
                errors.append(err)
            finally:
                # also when the hook did not pause
                paused.set()

        thread_a = threading.Thread(target=lock, args=(roots[0],))
        thread_b = threading.Thread(target=lock, args=(roots[1],))
        object.__setattr__(params, "__dict__", PausingDict(params.__dict__))
        thread_a.start()
        try:
            assert paused.wait(30)
            thread_b.start()
            thread_b.join(30)
            assert not thread_b.is_alive()
        finally:
            resume.set()
            thread_a.join(30)
        assert not thread_a.is_alive()
        assert not errors
        parents = [ref() for ref in params._lock_parents_weakrefs]
        assert any(parent is roots[0] for parent in parents)
        assert any(parent is roots[1] for parent in parents)
        # neither root unlocks the params while the other root holds them
        for root in roots:
            with pytest.raises(RuntimeError, match="Cannot unlock a tensordict"):
                root.unlock_()
            assert root.is_locked
            assert params.is_locked

    @pytest.mark.parametrize("lock", ["lock_", "content", "parent"])
    @pytest.mark.parametrize(
        "op",
        [
            "double",
            "to_dtype",
            "to_device_dtype",
            "half",
            "float",
            "cpu",
            "swap",
            "overwrite",
        ],
    )
    def test_apply_keeps_lock(self, op, lock):
        # #3932: after a conversion, the content of a locked TensorDictParams
        # is still locked: a nested tensordict takes no new key, and an
        # in-place write to an existing key still works.
        params = TensorDictParams(
            TensorDict(w=torch.zeros(3), n={"b": torch.zeros(2)}),
            lock=lock == "content",
        )
        if lock == "lock_":
            params.lock_()
        elif lock == "parent":
            TensorDict(p=params).lock_()
        self._convert(self._parent(params), op)
        assert params._param_td.is_locked
        assert params["n"].is_locked
        with pytest.raises(RuntimeError, match="locked"):
            params["n"]["new"] = torch.ones(2)
        assert "new" not in params["n"].keys()
        with torch.no_grad():
            params.set(("n", "b"), torch.ones(2), inplace=True)
        assert (params["n", "b"] == 1).all()

    def _apply_params_with_none(self, none, nested, op):
        # _apply_params with a None buffer ("buffer"), a non-persistent None
        # buffer ("non_persistent"), a None parameter ("parameter") or neither
        # (None), on the nested TensorDictParams or on the top one.
        if op == "to_empty":
            with torch.device("meta"):
                params = self._apply_params()
        else:
            params = self._apply_params()
        holder = params["sub"] if nested else params
        if none == "parameter":
            holder.register_parameter("unused", None)
        elif none is not None:
            holder.register_buffer("unused", None, persistent=none == "buffer")
        return params

    @staticmethod
    def _convert(module, op):
        # A conversion that goes through nn.Module._apply. "swap" and
        # "overwrite" are a double() with that flag of torch.__future__ set.
        if op in ("swap", "overwrite"):
            name = f"{op}_module_params_on_conversion"
            prev = getattr(torch.__future__, f"get_{name}")()
            getattr(torch.__future__, f"set_{name}")(True)
            try:
                module.double()
            finally:
                getattr(torch.__future__, f"set_{name}")(prev)
        elif op == "to_dtype":
            module.to(torch.float64)
        elif op == "to_device_dtype":
            module.to("cpu", torch.float64)
        elif op == "meta":
            module.to("meta")
        elif op == "to_empty":
            module.to_empty(device="cpu")
        else:
            getattr(module, op)()

    @staticmethod
    def _registered(params):
        # The registered tensors, parameters first, in order.
        return [
            (name, type(val), val.dtype, val.device)
            for registry in (params._parameters, params._buffers)
            for name, val in registry.items()
            if val is not None
        ]

    # the conversions that keep the leaves, then the ones that replace them
    _CONVERSIONS = [
        "to_dtype",
        "to_device_dtype",
        "double",
        "float",
        "half",
        "cpu",
        "share_memory",
        "swap",
        "meta",
        "to_empty",
        "overwrite",
    ]
    # #3547: a conversion that replaces the leaves registers them again, and
    # the registrations that are not leaves are lost. The fix of #3726 keeps
    # the None buffers of the converted TensorDictParams only.
    _LOST_3547 = pytest.mark.xfail(
        strict=True,
        reason="#3547: a conversion that replaces the leaves drops the registrations that are not leaves",
    )

    @pytest.mark.parametrize("locked", [False, True])
    @pytest.mark.parametrize("none", ["buffer", "non_persistent"])
    @pytest.mark.parametrize(
        "op,nested",
        [
            *((op, False) for op in _CONVERSIONS),
            *((op, True) for op in _CONVERSIONS[:8]),
            pytest.param("meta", True, marks=_LOST_3547),
            pytest.param("to_empty", True, marks=_LOST_3547),
            pytest.param("overwrite", True, marks=_LOST_3547),
        ],
    )
    def test_apply_none_buffer(self, op, nested, none, locked):
        # #3726: a None buffer made module.to() and its siblings raise an
        # AttributeError. As in nn.Module, the conversion skips it and it stays
        # registered: the rest converts as it does without the None buffer.
        # On a nested TensorDictParams it never raised: it is kept as before,
        # unless the conversion replaces the leaves (#3547).
        params = self._apply_params_with_none(none, nested, op)
        ref = self._apply_params_with_none(None, nested, op)
        params.lock_() if locked else params.unlock_()
        ref.lock_() if locked else ref.unlock_()
        module, ref_module = self._parent(params), self._parent(ref)
        leaves = dict(params.items(True, True))
        values = {key: leaf.clone() for key, leaf in leaves.items()}
        self._convert(module, op)
        self._convert(ref_module, op)
        # a conversion puts a copy of the nested TensorDictParams in params
        holder = params["sub"] if nested else params
        ref_holder = ref["sub"] if nested else ref
        # the None buffer is registered under its name, after the leaves
        assert list(holder._buffers) == [*ref_holder._buffers, "unused"]
        assert holder._buffers["unused"] is None and holder.unused is None
        if not nested:
            # the copy of a nested TensorDictParams forgets the flag, as before
            non_persistent = {"unused"} if none == "non_persistent" else set()
            assert holder._non_persistent_buffers_set == non_persistent
        # the rest is what the module without the None buffer gives
        assert params.is_locked is locked
        assert self._registered(params) == self._registered(ref)
        assert self._registered(params["sub"]) == self._registered(ref["sub"])
        assert set(module.state_dict()) == set(ref_module.state_dict())
        assert params.device == ref.device
        self._check_registered(params)
        self._check_registered(params["sub"])
        if op in ("meta", "to_empty", "overwrite"):
            assert all(params[key] is not leaves[key] for key in ("w", ("sub", "v")))
        else:
            for key, leaf in params.items(True, True):
                assert leaf is leaves[key], key
        if op not in ("meta", "to_empty"):
            for key, leaf in params.items(True, True):
                assert (leaf == values[key].to(leaf.dtype)).all(), key
        result = module.load_state_dict(module.state_dict())
        assert result.missing_keys == result.unexpected_keys == []

    def test_apply_none_buffer_plain_module(self):
        # #3726: the script of the issue, next to a plain nn.Module.
        params = TensorDictParams(TensorDict(a=torch.zeros(3)))
        params.register_buffer("unused", None)
        plain = nn.Module()
        plain.a = nn.Parameter(torch.zeros(3))
        plain.register_buffer("unused", None)
        for module in (self._parent(params), plain):
            module.to(torch.float64)
        assert params["a"].dtype == plain.a.dtype == torch.float64
        assert list(params._buffers) == list(plain._buffers) == ["unused"]
        assert params.unused is None and plain.unused is None

    @pytest.mark.parametrize("none", ["buffer", "non_persistent", "parameter"])
    def test_none_registration_unchanged_calls(self, none):
        # #3726: these never reached the loop that raised, and work as before.
        params = self._apply_params_with_none(none, False, None)
        module = self._parent(params)
        leaves = dict(params.items(True, True))
        module.requires_grad_(False)
        assert not any(leaf.requires_grad for leaf in params.values(True, True))
        module.requires_grad_(True)
        module.zero_grad()
        assert "params.unused" not in module.state_dict()
        converted = params.to(torch.float64)
        assert all(leaf.dtype == torch.float64 for leaf in converted.values(True, True))
        assert all(params[key] is leaf for key, leaf in leaves.items())
        assert params.unused is None

    @pytest.mark.parametrize("target", [torch.float64, "meta"])
    def test_apply_none_over_leaf(self, target):
        # #3726: a None registered over the name of a leaf is not skipped: the
        # leaf is still in the tensordict, and skipping it would leave it
        # unconverted. The conversion raises as before.
        params = TensorDictParams(
            TensorDict(a=torch.zeros(3), b=torch.zeros(2)), no_convert=True
        )
        params.register_buffer("a", None)
        with pytest.raises(
            AttributeError, match="'NoneType' object has no attribute 'data'"
        ):
            self._parent(params).to(target)

    @pytest.mark.parametrize("target", [torch.float64, "meta"])
    @pytest.mark.parametrize(
        "no_convert,register",
        [
            (False, lambda p: p.register_parameter("a", None)),
            (False, lambda p: p.register_parameter("a", nn.Parameter(torch.ones(3)))),
            (True, lambda p: p.register_buffer("a", torch.ones(3))),
        ],
    )
    def test_apply_none_buffer_and_registration_over_leaf(
        self, no_convert, register, target
    ):
        # #3772: a None buffer next to a registration over the name of a leaf
        # that is not that leaf: skipping the None buffer would leave the leaf
        # unconverted. The conversion raises as before.
        params = TensorDictParams(
            TensorDict(a=torch.zeros(3), b=torch.zeros(2)), no_convert=no_convert
        )
        register(params)
        params.register_buffer("unused", None)
        with pytest.raises(
            AttributeError, match="'NoneType' object has no attribute 'data'"
        ):
            self._parent(params).to(target)

    @pytest.mark.parametrize("op", _CONVERSIONS[8:])
    def test_apply_none_buffer_and_parameter(self, op):
        # #3726: a None buffer next to a None parameter. A conversion that
        # replaces the leaves would lose the None parameter (#3547): it
        # raises as before.
        params = self._apply_params_with_none("parameter", False, op)
        params.register_buffer("unused_buffer", None)
        with pytest.raises(
            AttributeError, match="'NoneType' object has no attribute 'data'"
        ):
            self._convert(self._parent(params), op)

    def test_apply_none_buffer_and_registered_tensor(self):
        # #3726: a None buffer next to a tensor registered with
        # register_buffer, which is not a leaf: to("meta") raises as before
        # (#3547).
        params = self._apply_params_with_none("buffer", False, None)
        params.register_buffer("extra", torch.ones(2))
        with pytest.raises(
            AttributeError, match="'NoneType' object has no attribute 'data'"
        ):
            self._parent(params).to("meta")

    @pytest.mark.parametrize("target", [torch.float64, "meta"])
    def test_apply_none_buffer_top_and_nested(self, target):
        # #3726: a None buffer on the top TensorDictParams and on a nested
        # one. A conversion that replaces the leaves would lose the nested
        # one (#3547): every conversion raises as before.
        params = self._apply_params_with_none("buffer", True, None)
        params.register_buffer("unused", None)
        with pytest.raises(
            AttributeError, match="'NoneType' object has no attribute 'data'"
        ):
            self._parent(params).to(target)

    @pytest.mark.parametrize("target", [torch.float64, "meta"])
    @pytest.mark.parametrize("other", [None, "parameter"])
    def test_apply_none_buffer_nested_get_post_hook(self, other, target):
        # #3726: the check that a None buffer can be skipped reads the leaves
        # without the get_post_hooks of a nested TensorDictParams. Next to a
        # None parameter to("meta") raises as before and never calls the
        # hook; otherwise, the hook runs as often as without the None buffer.
        def make(none_buffer):
            params = self._apply_params()
            if none_buffer:
                params.register_buffer("unused", None)
            if other == "parameter":
                params.register_parameter("none_param", None)
            calls = []
            params["sub"].register_get_post_hook(lambda td, val: calls.append(1))
            return params, calls

        params, calls = make(True)
        if other == "parameter" and target == "meta":
            with pytest.raises(
                AttributeError, match="'NoneType' object has no attribute 'data'"
            ):
                self._parent(params).to(target)
            assert calls == []
            return
        ref, ref_calls = make(False)
        self._parent(params).to(target)
        self._parent(ref).to(target)
        assert len(calls) == len(ref_calls)
        assert "unused" in params._buffers and params._buffers["unused"] is None

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize(
        "op",
        [
            *_CONVERSIONS[:8],
            pytest.param("meta", marks=_LOST_3547),
            pytest.param("to_empty", marks=_LOST_3547),
            pytest.param("overwrite", marks=_LOST_3547),
        ],
    )
    def test_apply_none_parameter(self, op, nested):
        # #3726: a None parameter never raised: it converts as before.
        params = self._apply_params_with_none("parameter", nested, op)
        ref = self._apply_params_with_none(None, nested, op)
        module, ref_module = self._parent(params), self._parent(ref)
        self._convert(module, op)
        self._convert(ref_module, op)
        holder = params["sub"] if nested else params
        ref_holder = ref["sub"] if nested else ref
        assert self._registered(params) == self._registered(ref)
        assert self._registered(params["sub"]) == self._registered(ref["sub"])
        self._check_registered(params)
        self._check_registered(params["sub"])
        assert list(holder._parameters) == [*ref_holder._parameters, "unused"]
        assert holder.unused is None

    # registrations that are not leaves, on the TensorDictParams or on the
    # TensorDictParams nested in it
    _OTHERS = ["buffer", "non_persistent", "parameter", "none_parameter"]
    _NESTED_OTHERS = ["nested_buffer", "nested_none_buffer", "nested_parameter"]

    @staticmethod
    def _register_other(params, other):
        # Registers "other" as other says, and returns its registry.
        holder = params["sub"] if other.startswith("nested_") else params
        kind = other.removeprefix("nested_")
        value = torch.ones(2, device=params["w"].device)
        if kind == "parameter":
            holder.register_parameter("other", nn.Parameter(value))
        elif kind == "none_parameter":
            holder.register_parameter("other", None)
        elif kind == "none_buffer":
            holder.register_buffer("other", None)
        else:
            holder.register_buffer("other", value, persistent=kind == "buffer")
        return holder._parameters if "parameter" in kind else holder._buffers

    @pytest.mark.parametrize("locked", [False, True])
    @pytest.mark.parametrize("none", ["buffer", "non_persistent"])
    @pytest.mark.parametrize("other", _OTHERS)
    @pytest.mark.parametrize("op", _CONVERSIONS[:8])
    def test_apply_none_buffer_and_other(self, op, other, none, locked):
        # #3772: a None buffer next to a registration that is not a leaf made
        # every conversion raise an AttributeError after a part-way write. The
        # conversions that keep the leaves skip the None buffer: the rest is
        # what the module without the None buffer gives, and both stay
        # registered.
        params = self._apply_params_with_none(none, False, op)
        ref = self._apply_params_with_none(None, False, op)
        registry = self._register_other(params, other)
        ref_registry = self._register_other(ref, other)
        params.lock_() if locked else params.unlock_()
        ref.lock_() if locked else ref.unlock_()
        module, ref_module = self._parent(params), self._parent(ref)
        leaves = dict(params.items(True, True))
        registered = registry["other"]
        self._convert(module, op)
        self._convert(ref_module, op)
        assert params._buffers["unused"] is None and params.unused is None
        assert [name for name in params._buffers if name != "unused"] == list(
            ref._buffers
        )
        assert ("unused" in params._non_persistent_buffers_set) is (
            none == "non_persistent"
        )
        assert registry["other"] is registered
        assert [name for name in registry if name != "unused"] == list(ref_registry)
        assert params.is_locked is locked
        assert self._registered(params) == self._registered(ref)
        assert self._registered(params["sub"]) == self._registered(ref["sub"])
        assert set(module.state_dict()) == set(ref_module.state_dict())
        for key, leaf in params.items(True, True):
            assert leaf is leaves[key], key

    @pytest.mark.parametrize("other", _OTHERS)
    @pytest.mark.parametrize("op", ["meta", "to_empty", "overwrite"])
    def test_apply_none_buffer_and_other_replaced(self, op, other):
        # #3772: a conversion that replaces the leaves registers them again,
        # and would lose the registration that is not a leaf (#3547): it
        # raises as before.
        params = self._apply_params_with_none("buffer", False, op)
        self._register_other(params, other)
        with pytest.raises(
            AttributeError, match="'NoneType' object has no attribute 'data'"
        ):
            self._convert(self._parent(params), op)

    @pytest.mark.parametrize("other", _NESTED_OTHERS)
    @pytest.mark.parametrize("op", _CONVERSIONS)
    def test_apply_none_buffer_and_nested_other(self, op, other):
        # #3772: a registration that is not a leaf on a nested TensorDictParams
        # is not converted and not in state_dict(): next to a None buffer on
        # the top one, every conversion raises as before.
        params = self._apply_params_with_none("buffer", False, op)
        self._register_other(params, other)
        with pytest.raises(
            AttributeError, match="'NoneType' object has no attribute 'data'"
        ):
            self._convert(self._parent(params), op)

    @pytest.mark.parametrize("other", ["buffer", "none_parameter", "parameter"])
    def test_apply_none_buffer_and_other_overwrite_buffers(self, other):
        # #3772: with no_convert=True the leaves are buffers, which
        # overwrite_module_params_on_conversion keeps: the None buffer is
        # skipped next to a buffer or a None parameter. A parameter is
        # replaced, and would be lost (#3547): it raises as before.
        def make(none_buffer):
            params = TensorDictParams(
                TensorDict(w=torch.zeros(3), n={"b": torch.zeros(2)}),
                no_convert=True,
            )
            if none_buffer:
                params.register_buffer("unused", None)
            return params, self._register_other(params, other)

        params, registry = make(True)
        if other == "parameter":
            with pytest.raises(
                AttributeError, match="'NoneType' object has no attribute 'data'"
            ):
                self._convert(self._parent(params), "overwrite")
            return
        ref, _ = make(False)
        registered = registry["other"]
        self._convert(self._parent(params), "overwrite")
        self._convert(self._parent(ref), "overwrite")
        assert params._buffers["unused"] is None
        assert registry["other"] is registered
        assert self._registered(params) == self._registered(ref)
        assert params["w"].dtype == torch.float64

    def test_inplace_ops(self):
        td = TensorDict(
            {
                "a": {
                    "b": {"c": torch.zeros((), requires_grad=True)},
                    "d": torch.zeros((), requires_grad=True),
                },
                "e": torch.zeros((), requires_grad=True),
            },
            [],
        )
        param_td = TensorDictParams(td)
        param_td.copy_(param_td.data.apply(lambda x: x + 1))
        assert (param_td == 1).all()
        param_td.zero_()
        assert (param_td == 0).all()

    @staticmethod
    def _params(lock=False, no_convert=False):
        return TensorDictParams(
            TensorDict(
                a=torch.randn(4, 3),
                b=torch.arange(4),
                n=TensorDict(c=torch.randn(4, 3), batch_size=[4]),
                batch_size=[4],
            ),
            lock=lock,
            no_convert=no_convert,
        )

    _MASK = torch.tensor([True, False, True, False])

    # results that keep the lock of the wrapped tensordict (D7), and the
    # results that do not
    _LOCK_OPS = {
        "expand": (lambda p: p.expand(2, 4), True),
        "reshape": (lambda p: p.reshape(2, 2), True),
        "repeat_interleave": (lambda p: p.repeat_interleave(2, dim=0), True),
        "where": (lambda p: p.where(TestTensorDictParams._MASK, 0.0), True),
        "split": (lambda p: p.split([1, 3], 0), True),
        "chunk": (lambda p: p.chunk(2, 0), True),
        "repeat": (lambda p: p.repeat(2), True),
        "contiguous": (lambda p: p.contiguous(), False),
        "masked_fill": (
            lambda p: p.masked_fill(TestTensorDictParams._MASK, -1.0),
            False,
        ),
        "unbind": (lambda p: p.unbind(0), False),
        "eq": (lambda p: p == 0, False),
        "ne": (lambda p: p != p.data, False),
        "lt": (lambda p: p < 0, False),
        "any0": (lambda p: (p > 0).any(0), False),
    }

    @pytest.mark.parametrize("no_convert", [False, True])
    @pytest.mark.parametrize("lock", [False, True])
    @pytest.mark.parametrize("op", list(_LOCK_OPS))
    def test_lock_content_result_lock(self, op, lock, no_convert):
        # The results are TensorDicts with the values of the wrapped
        # tensordict; with lock=True, some keep its lock
        fn, keeps_lock = self._LOCK_OPS[op]
        params = self._params(lock=lock, no_convert=no_convert)
        expected = fn(params.data.clone())
        result = fn(params)
        results = result if isinstance(result, tuple) else (result,)
        for r in results:
            assert type(r) is TensorDict
            assert r.is_locked is (lock and keeps_lock)
        if op in ("eq", "ne", "lt", "any0"):
            # boolean results, which hold no gradient: their lock is checked
            # above
            assert all(v.dtype is torch.bool for v in result.values(True, True))
        else:
            grads = {
                key: v.requires_grad for r in results for key, v in r.items(True, True)
            }
            assert grads == {
                "a": not no_convert,
                ("n", "c"): not no_convert,
                "b": False,
            }
        torch.testing.assert_close(
            tuple(r.detach() for r in results),
            expected if isinstance(expected, tuple) else (expected,),
        )

    def test_split_chunk_lock_content(self):
        params = self._params(lock=True)
        for pieces in (params.split([1, 3], 0), params.chunk(2, 0)):
            assert all(type(p) is TensorDict and p.is_locked for p in pieces)
            assert all(
                p["a"].requires_grad and p["n", "c"].requires_grad for p in pieces
            )

    @pytest.mark.parametrize("lock", [False, True])
    def test_split_contiguous_keep_params(self, lock):
        params = self._params(lock=lock)
        contiguous = params.contiguous()
        assert type(contiguous) is TensorDict
        assert isinstance(contiguous["a"], nn.Parameter)
        assert contiguous["a"] is params["a"]
        assert params.contiguous(inplace=True) is params
        pieces = params.split(2, 0)
        assert len(pieces) == 2
        assert all(p["a"]._base is params["a"] for p in pieces)

    @pytest.mark.parametrize("root_locked", [False, True])
    @pytest.mark.parametrize("lock", [False, True])
    def test_inplace_ops_on_root_locked(self, lock, root_locked):
        params = self._params(lock=lock)
        if root_locked:
            params.lock_()
        a = params["a"]
        with torch.no_grad():
            assert params.detach_() is params
            assert params.masked_fill_(self._MASK, -1.0) is params
            assert (params["a"][0] == -1).all()
            assert params.copy_(params.data * 0) is params
            assert (params["a"] == 0).all()
            assert params.update_({"a": torch.ones(4, 3)}) is params
            assert params.zero_() is params
            assert params.share_memory_() is params
        assert params["a"] is a
        assert params.is_shared()
        assert isinstance(params["a"], nn.Parameter)
        assert sorted(dict(params.named_parameters())) == ["a", "n.c"]

    @staticmethod
    def _unlock_stack(structure):
        def p():
            return TensorDictParams(TensorDict(x=torch.zeros(3)))

        def d():
            return TensorDict(x=torch.zeros(3))

        if structure == "nested":
            return lazy_stack([lazy_stack([p(), p()]), lazy_stack([d(), d()])])
        return lazy_stack([p() if c == "P" else d() for c in structure])

    @pytest.mark.parametrize("structure", ["PP", "PD", "DP", "PPD", "nested"])
    def test_unlock_lazy_stack(self, structure):
        # #3889: a TensorDictParams member adds itself to the lock parents of
        # the members after it, and unlock_() of the stack raised "part of a
        # locked graph" on that member, leaving the stack locked
        stack = self._unlock_stack(structure).lock_()

        def nodes(td):
            if isinstance(td, (TensorDict, TensorDictParams)):
                return [td]
            return [td] + [n for m in td.tensordicts for n in nodes(m)]

        assert all(n.is_locked for n in nodes(stack))
        assert stack.unlock_() is stack
        assert not any(n.is_locked for n in nodes(stack))
        stack.set("y", torch.ones(stack.batch_size + (3,)))
        stack.lock_()
        with stack.unlock_():
            stack.set("z", torch.ones(stack.batch_size + (3,)))
        assert all(n.is_locked for n in nodes(stack))
        stack.unlock_()
        assert not any(n.is_locked for n in nodes(stack))
        assert "z" in stack.keys()

    @pytest.mark.parametrize("structure", ["PP", "PD", "PPD", "nested"])
    def test_unlock_lazy_stack_without_gc_collect(self, structure, monkeypatch):
        # #3889: unlock_() of a lazy stack whose only locked lock parents are
        # its own members ran a full gc.collect() before it found that out
        stack = self._unlock_stack(structure).lock_()
        calls = []
        monkeypatch.setattr(gc, "collect", lambda *args, **kwargs: calls.append(1))
        stack.unlock_()
        assert not stack.is_locked
        assert calls == []

    def test_unlock_lazy_stack_tensorclass_content_no_warning(self):
        # #3889: the dry run of a TensorDictParams over a tensorclass went
        # through the tensorclass fallback, which warns
        @tensorclass
        class TC:
            x: torch.Tensor

        params = TensorDictParams(TC(x=torch.zeros(3)), no_convert="skip")
        stack = lazy_stack([params, TensorDict(x=torch.zeros(3))]).lock_()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            stack.unlock_()
        assert not stack.is_locked

    @pytest.mark.parametrize("no_convert", [False, True])
    @pytest.mark.parametrize("structure", ["ND", "DND", "NN", "PN", "FN"])
    def test_unlock_lazy_stack_nested_tensorclass(self, structure, no_convert):
        # #3940: nested fields list the tensorclass's backing TensorDict as
        # their lock parent. It unlocks along with the stack.
        @tensorclass
        class Flat:
            x: torch.Tensor

        @tensorclass
        class Nested:
            inner: TensorDict
            child: Flat

        def member(kind):
            td = TensorDict(x=torch.zeros(3))
            if kind == "D":
                return td
            if kind == "N":
                td = Nested(inner=td, child=Flat(x=torch.zeros(3)))
            elif kind == "F":
                td = Flat(x=torch.zeros(3))
            return TensorDictParams(td, no_convert=no_convert)

        members = [member(kind) for kind in structure]
        stack = lazy_stack(members).lock_()
        nodes = [stack, *members]
        for kind, params in zip(structure, members):
            if kind == "N":
                tc = params._param_td
                nodes.extend([tc, tc.inner, tc.child])
        assert all(node.is_locked for node in nodes)
        assert stack.unlock_() is stack
        assert not any(node.is_locked for node in nodes)

    @pytest.mark.parametrize("held", ["params", "backing", "inner"])
    def test_unlock_lazy_stack_nested_tensorclass_held(self, held):
        @tensorclass
        class Nested:
            inner: TensorDict

        params = TensorDictParams(Nested(inner=TensorDict(x=torch.zeros(3))))
        tc = params._param_td
        other = TensorDict(x=torch.zeros(3))
        stack = lazy_stack([params, other]).lock_()
        shared = {"params": params, "backing": tc._tensordict, "inner": tc.inner}
        holder = TensorDict(c=shared[held]).lock_()
        nodes = [stack, params, other, tc, tc.inner]
        with pytest.raises(RuntimeError, match="part of a locked graph"):
            stack.unlock_()
        assert holder.is_locked and all(node.is_locked for node in nodes)
        del holder
        stack.unlock_()
        assert not any(node.is_locked for node in nodes)

    def test_unlock_lazy_stack_second_holder_raises(self):
        # #3889: a member that another locked tensordict also holds still
        # blocks unlock_() of the stack, which raises before it changes
        # anything
        stack = self._unlock_stack("PP").share_memory_().lock_()
        holder = TensorDict(b=stack.tensordicts[1]).lock_()
        with pytest.raises(RuntimeError, match="part of a locked graph"):
            stack.unlock_()
        assert stack.is_locked and holder.is_locked
        assert all(td.is_locked for td in stack.tensordicts)
        assert all(td.is_shared() for td in stack.tensordicts)

    def test_unlock_lazy_stack_content_held_raises(self):
        # #3889: the content of a TensorDictParams member that another locked
        # tensordict also holds still blocks unlock_() of the stack, which
        # raises before it changes anything
        content = TensorDict(x=torch.zeros(3))
        params = TensorDictParams(content, no_convert="skip")
        holder = TensorDict(c=content).lock_()
        stack = lazy_stack([params, TensorDict(x=torch.zeros(3))]).lock_()
        with pytest.raises(RuntimeError, match="part of a locked graph"):
            stack.unlock_()
        assert stack.is_locked and params.is_locked and content.is_locked
        with pytest.raises(RuntimeError, match="Cannot modify locked"):
            holder["c"]["y"] = torch.ones(3)
        # once the holder is gone, the stack unlocks
        del holder
        stack.unlock_()
        assert not stack.is_locked
        assert not params.is_locked and not content.is_locked

    def test_unlock_lazy_stack_compiled(self):
        # #3889: unlock_() graph-breaks under torch.compile, so the compiled
        # call raised "part of a locked graph" like the eager one
        torch._dynamo.reset()

        def unlock(td):
            td.unlock_()
            return td.is_locked

        compiled = torch.compile(unlock, backend="eager")
        for _ in range(2):
            stack = self._unlock_stack("PP").lock_()
            assert compiled(stack) is False
            assert not any(td.is_locked for td in stack.tensordicts)

    @pytest.mark.parametrize(
        "op",
        [
            lambda p: p.rename_key_("a", "z")._param_td.get("z"),
            lambda p: p.unbind(0)[1]["a"],
            lambda p: list(p)[1]["a"],
            lambda p: p.contiguous()["a"],
            lambda p: p.reshape(2, 2, inplace=True)._param_td.get("a"),
            lambda p: p.repeat_interleave(1, dim=0, inplace=True)._param_td.get("a"),
        ],
        ids=[
            "rename_key_",
            "unbind",
            "iter",
            "contiguous",
            "reshape",
            "repeat_interleave",
        ],
    )
    def test_get_post_hook_not_written(self, op):
        # the operations read the wrapped tensordict without the get hooks,
        # and the stored values stay unchanged
        params = self._params()
        a = params["a"].detach().clone()
        params.register_get_post_hook(lambda self, value: value + 100)
        result = op(params)
        assert (result < 50).all()
        stored = params._param_td.get("z" if "z" in params.keys() else "a")
        torch.testing.assert_close(stored.detach().reshape(4, 3), a)

    @pytest.mark.parametrize("key", ["a", ("n", "c")])
    def test_get_post_hook_get_at(self, key):
        # get_at runs the hooks on the indexed value, as main does; a hook
        # that is not elementwise shows where it runs
        params = self._params()
        params.register_get_post_hook(lambda self, value: value - value.mean())
        value = params._param_td.get(key)[0]
        torch.testing.assert_close(params.get_at(key, 0), value - value.mean())

    @pytest.mark.parametrize("lock", [False, True])
    def test_comparisons_reductions(self, lock):
        params = self._params(lock=lock)
        assert (params == params.data).all()
        assert not (params != params.data).any()
        assert ((params < 0) | (params >= 0)).all()
        assert not ((params < 0) ^ (params < 0)).any()
        assert (params <= params.data).all() and (params >= params.data).all()
        assert not (params > params.data).any()

    @pytest.mark.parametrize("no_convert", [False, True])
    @pytest.mark.parametrize("lock", [False, True])
    def test_update_registers_params(self, lock, no_convert):
        params = self._params(lock=lock, no_convert=no_convert)
        assert params.update({"q": torch.ones(4), ("n", "r"): torch.ones(4, 2)}) is (
            params
        )
        assert params._param_td.is_locked is lock
        if no_convert:
            assert sorted(dict(params.named_parameters())) == []
            assert sorted(dict(params.named_buffers())) == [
                "a",
                "b",
                "n.c",
                "n.r",
                "q",
            ]
        else:
            assert sorted(dict(params.named_parameters())) == ["a", "n.c", "n.r", "q"]
            assert sorted(dict(params.named_buffers())) == ["b"]
        a = params["a"]
        with torch.no_grad():
            assert params.update(params.data * 0, inplace=True) is params
        assert params["a"] is a
        assert (a == 0).all()

    @pytest.mark.parametrize("ignore_lock", [False, True])
    def test_update_ignore_lock_raises(self, ignore_lock):
        params = self._params(lock=True)
        names = sorted(dict(params.named_parameters()))
        with pytest.raises(
            TypeError, match="unexpected keyword argument 'ignore_lock'"
        ):
            params.update({"q": torch.ones(4)}, ignore_lock=ignore_lock)
        assert sorted(dict(params.named_parameters())) == names
        assert params._param_td.is_locked

    @pytest.mark.parametrize("dict_source", [False, True], ids=["td", "dict"])
    @pytest.mark.parametrize("lock", [False, True])
    def test_update_nested_source(self, lock, dict_source):
        # a nested entry of the source goes into the nested tensordict, also
        # with lock=True content, and the module registers the new leaves
        params = self._params(lock=lock)
        source = TensorDict(
            a=torch.ones(4, 3),
            n=TensorDict(c=torch.ones(4, 3), q=torch.ones(4, 2), batch_size=[4]),
            batch_size=[4],
        )
        if dict_source:
            source = source.to_dict()
        assert params.update(source) is params
        assert params._param_td.is_locked is lock
        registered = {**dict(params.named_parameters()), **dict(params.named_buffers())}
        entries = {
            ".".join(key) if isinstance(key, tuple) else key: value
            for key, value in params._param_td.items(True, True)
        }
        assert registered.keys() == entries.keys()
        assert all(registered[key] is entries[key] for key in entries)
        assert (params["n", "c"] == 1).all()

    def test_update_nested_content_locked(self):
        # only a nested tensordict of the content is locked: update() unlocks
        # it as well, and leaves the root unlocked
        params = self._params()
        params._param_td["n"].lock_()
        assert params.update({"n": {"q": torch.ones(4)}}) is params
        assert not params._param_td.is_locked
        assert (params["n", "q"] == 1).all()

    def test_update_root_locked(self):
        params = self._params().lock_()
        with pytest.raises(RuntimeError, match="locked"):
            params.update({"q": torch.ones(4)})
        with torch.no_grad():
            assert params.update(params.data * 0, inplace=True) is params
        assert (params.data == 0).all()

    @staticmethod
    def _locked_params(form):
        # #3899: the ways a TensorDictParams ends up locked. Returns the
        # params, the tensordict to write through and the key prefix there.
        content = TensorDict(w=torch.zeros(2), sub=TensorDict(v=torch.zeros(2)))
        if form == "as_module":
            module = nn.Module()
            module.w = nn.Parameter(torch.zeros(2))
            module.sub = nn.Module()
            module.sub.v = nn.Parameter(torch.zeros(2))
            params = TensorDict.from_module(module, as_module=True, lock=True)
            return params, params, ()
        params = TensorDictParams(content, lock=form in ("lock=True", "lock=True root"))
        if form.endswith("root"):
            return params, TensorDict(a=params).lock_(), ("a",)
        return params.lock_(), params, ()

    @staticmethod
    def _write_inplace(target, prefix, route, value):
        if route == "update":
            target.update(
                {(*prefix, "w"): value, (*prefix, "sub", "v"): value}, inplace=True
            )
        elif route == "update_nested":
            source = {"w": value, "sub": {"v": value}}
            if prefix:
                source = {"a": source}
            target.update(source, inplace=True)
        elif route == "set":
            target.set((*prefix, "w"), value, inplace=True)
            target.set((*prefix, "sub", "v"), value, inplace=True)
        else:
            target.set((*prefix, "w"), value, True)
            target.set((*prefix, "sub", "v"), value, True)

    _LOCKED_FORMS = ["lock_", "lock=True", "root", "lock=True root", "as_module"]
    _INPLACE_ROUTES = ["update", "update_nested", "set", "set_positional"]

    @pytest.mark.parametrize("route", _INPLACE_ROUTES)
    @pytest.mark.parametrize("form", _LOCKED_FORMS)
    def test_write_inplace_locked(self, form, route):
        # #3899: an in-place update or set of existing keys on a locked
        # TensorDictParams raised a lock error, where a locked TensorDict
        # writes them.
        params, target, prefix = self._locked_params(form)
        leaves = [params["w"], params["sub", "v"]]
        with torch.no_grad():
            self._write_inplace(target, prefix, route, torch.ones(2))
        assert params["w"] is leaves[0]
        assert params["sub", "v"] is leaves[1]
        assert all(isinstance(leaf, nn.Parameter) for leaf in leaves)
        assert all((leaf == 1).all() for leaf in leaves)
        assert params.is_locked and target.is_locked
        registered = dict(params.named_parameters())
        assert registered.keys() == {"w", "sub.v"}
        assert registered["w"] is leaves[0] and registered["sub.v"] is leaves[1]

    @pytest.mark.parametrize("form", ["root", "lock=True root"])
    def test_set__locked_root(self, form):
        # #3899: set_() through a locked root raised a lock error.
        params, target, prefix = self._locked_params(form)
        leaf = params["w"]
        with torch.no_grad():
            target.set_((*prefix, "w"), torch.ones(2))
        assert params["w"] is leaf
        assert (leaf == 1).all()

    @pytest.mark.parametrize("route", _INPLACE_ROUTES)
    @pytest.mark.parametrize("form", _LOCKED_FORMS)
    def test_write_inplace_locked_grad(self, form, route):
        # #3899: with grad on, torch refuses an in-place write into a
        # Parameter, as for a locked TensorDict, instead of the lock error.
        params, target, prefix = self._locked_params(form)
        twin = TensorDict(w=nn.Parameter(torch.zeros(2))).lock_()
        with pytest.raises(RuntimeError, match="Failed to update") as twin_error:
            twin.set("w", torch.ones(2), inplace=True)
        with pytest.raises(type(twin_error.value), match="Failed to update"):
            self._write_inplace(target, prefix, route, torch.ones(2))
        assert (params["w"] == 0).all()
        assert isinstance(params["w"], nn.Parameter)
        assert params.is_locked and target.is_locked

    @pytest.mark.parametrize("content", ["lock=True", "shared", "memmap"])
    def test_update_inplace_locked_new_nested_key(self, content):
        # #3899: with content locked beforehand, an in-place update of a
        # locked TensorDictParams added a new nested key, as a plain Tensor.
        # A locked TensorDict refuses it.
        td = TensorDict(w=torch.zeros(2), sub=TensorDict(v=torch.zeros(2)))
        if content == "shared":
            td.share_memory_()
        elif content == "memmap":
            td.memmap_()
        params = TensorDictParams(
            td, lock=content == "lock=True", no_convert=content == "memmap"
        ).lock_()
        with pytest.raises(RuntimeError, match="Cannot modify locked TensorDict"):
            params.update({"sub": {"z": torch.ones(2)}}, inplace=True)
        assert ("sub", "z") not in params.keys(True)
        assert params.is_locked

    @pytest.mark.parametrize("route", ["update", "set"])
    @pytest.mark.parametrize("form", ["lock_", "lock=True"])
    def test_write_inplace_locked_compiled(self, form, route):
        # #3899: a compiled in-place update or set on a locked
        # TensorDictParams raised a lock error. The write builds no
        # nn.Parameter, so it compiles without a graph break.
        params, _, _ = self._locked_params(form)
        leaf = params["w"]

        def fn(params, value):
            if route == "update":
                params.update({"w": value}, inplace=True)
            else:
                params.set("w", value, inplace=True)
            return params["w"] + 0

        with torch.no_grad():
            result = torch.compile(fn, backend="eager", fullgraph=True)(
                params, torch.ones(2)
            )
        assert (result == 1).all()
        assert params["w"] is leaf
        assert (leaf == 1).all()
        assert params.is_locked

    def test_update_update_batch_size(self):
        params = self._params()
        source = TensorDict(
            a=torch.zeros(5, 3),
            b=torch.zeros(5, dtype=torch.long),
            n=TensorDict(c=torch.zeros(5, 3), batch_size=[5]),
            batch_size=[5],
        )
        result = params.update(source, update_batch_size=True)
        assert result is params
        assert params.batch_size == (5,)
        assert isinstance(params["a"], nn.Parameter)
        assert params["a"].shape == (5, 3)

    def test_replace_does_not_modify_arg(self):
        # https://github.com/pytorch/tensordict/issues/2949
        params = TensorDictParams(TensorDict(a=nn.Parameter(torch.ones(3))))
        td = TensorDict(a=torch.zeros(3))
        td_replace = td.replace(params, b=torch.ones(3))
        assert set(params.keys()) == {"a"}
        assert [name for name, _ in params.named_parameters()] == ["a"]
        assert td_replace["a"] is params["a"]
        assert (td_replace["b"] == 1).all()

    @pytest.mark.parametrize("no_convert", [False, True])
    @pytest.mark.parametrize("lock", [False, True])
    def test_setitem(self, lock, no_convert):
        params = self._params(lock=lock, no_convert=no_convert)
        a = params["a"]
        params["q"] = torch.ones(4)
        params["n", "r"] = torch.ones(4, 2)
        params["a"] = torch.zeros(4, 3)
        expected = (
            (["b", "a", "n.c", "n.r", "q"], [])
            if no_convert
            else (["b"], ["a", "n.c", "n.r", "q"])
        )
        assert sorted(dict(params.named_buffers())) == sorted(expected[0])
        assert sorted(dict(params.named_parameters())) == sorted(expected[1])
        assert params["a"] is not a
        assert (params["a"] == 0).all()
        a = params["a"]
        with torch.no_grad():
            params[0] = params.data[1].clone() + 1
            params[1:3] = 0
            params[3] = {"a": torch.full((3,), 5.0)}
        assert params["a"] is a
        assert (a[0] == 1).all() and (a[1:3] == 0).all() and (a[3] == 5).all()
        assert params._param_td.is_locked is lock
        params.lock_()
        with pytest.raises(RuntimeError, match="locked"):
            params["z"] = torch.ones(4)
        with pytest.raises(RuntimeError, match="locked"):
            with torch.no_grad():
                params[0] = 0
        assert "z" not in params.keys()

    def test_setitem_self(self):
        # #2741: these wrote params into the tensordict that it wraps
        params = self._params()
        keys = set(params.keys(True))
        msg = r"Cannot set a tensordict inside itself \(key 'self'\)"
        with pytest.raises(ValueError, match=msg):
            params["self"] = params
        with pytest.raises(ValueError, match=msg):
            params.set("self", params)
        with pytest.raises(ValueError, match=msg):
            params.set("self", item=params)
        with pytest.raises(ValueError, match=msg):
            params.update({"self": params})
        assert set(params.keys(True)) == keys

    @pytest.mark.parametrize("no_convert", [False, True])
    @pytest.mark.parametrize("lock", [False, True])
    def test_del_(self, lock, no_convert):
        params = self._params(lock=lock, no_convert=no_convert)
        assert params.del_("a") is params
        assert params.del_(("n", "c")) is params
        assert list(params.keys(True)) == ["b", "n"]
        assert dict(params.named_parameters()) == {}
        assert list(dict(params.named_buffers())) == ["b"]
        assert params._param_td.is_locked is lock
        with pytest.raises(KeyError):
            params.del_("missing")
        with pytest.raises(KeyError):
            params.del_(())
        params.lock_()
        with pytest.raises(RuntimeError, match="locked"):
            params.del_("b")
        assert "b" in params.keys()

    @pytest.mark.parametrize("lock", [False, True])
    def test_iter_popitem_rename_key_get_at(self, lock):
        params = self._params(lock=lock)
        assert [td["b"] for td in params] == list(params["b"].unbind(0))
        assert all(type(td) is TensorDict for td in params)
        assert params.get_at(("n", "c"), 0).shape == (3,)
        assert params.get_at(("n", "c"), 0).requires_grad
        key, value = params.popitem()
        assert key == "n"
        assert type(value) is TensorDict
        assert sorted(dict(params.named_parameters())) == ["a"]
        assert params.rename_key_("a", "z") is params
        assert list(params.keys()) == ["b", "z"]
        assert sorted(dict(params.named_parameters())) == ["z"]
        assert params._param_td.is_locked is lock
        params.lock_()
        with pytest.raises(RuntimeError, match="locked"):
            params.rename_key_("z", "y")
        with pytest.raises(RuntimeError, match="locked"):
            params.popitem()

    @pytest.mark.parametrize("lock", [False, True])
    def test_new_unsafe_base_keywords(self, lock):
        # the keywords that the base code passes; a dict gives a TensorDict
        params = self._params()
        result = type(params)._new_unsafe(
            source={"a": torch.zeros(4)},
            batch_size=torch.Size([4]),
            device=None,
            names=None,
            lock=lock,
            is_shared=False,
            is_memmap=False,
        )
        assert type(result) is TensorDict
        assert result.batch_size == (4,)
        assert result.is_locked is lock
        with pytest.raises(TypeError, match="both parameters and source"):
            type(params)._new_unsafe(
                {"a": torch.zeros(4)}, source={"a": torch.zeros(4)}
            )

    @staticmethod
    def _params_non_tensor(lock):
        params = TensorDictParams(
            TensorDict(
                a=torch.ones(3), s=NonTensorData("old", batch_size=[3]), batch_size=[3]
            ),
            lock=lock,
        )
        params.set("ns", NonTensorStack("x", "y", "z"))
        return params

    @staticmethod
    def _non_tensor_source():
        return TensorDict(
            a=torch.zeros(3),
            s=NonTensorData("new", batch_size=[3]),
            ns=NonTensorStack("p", "q", "r"),
            batch_size=[3],
        )

    _NON_TENSOR_OPS = {
        "update_": lambda td, src: td.update_(src),
        "update_select": lambda td, src: td.update_(src.select("s")),
        "set_": lambda td, src: td.set_("s", src.get("s")),
        "copy_": lambda td, src: td.copy_(src),
    }

    @pytest.mark.parametrize("lock", [False, True])
    @pytest.mark.parametrize("op", list(_NON_TENSOR_OPS))
    def test_inplace_writes_non_tensor(self, op, lock):
        # #2263: the in-place methods write the non-tensor leaves, as on the
        # wrapped tensordict
        fn = self._NON_TENSOR_OPS[op]
        params = self._params_non_tensor(lock)
        with torch.no_grad():
            assert fn(params, self._non_tensor_source()) is params
        dense = self._params_non_tensor(lock)._param_td.clone()
        with torch.no_grad():
            fn(dense, self._non_tensor_source())
        assert dense["s"] == "new"
        assert params["s"] == "new"
        assert params.get("ns").tolist() == dense.get("ns").tolist()
        torch.testing.assert_close(params["a"].data, dense["a"])
        assert isinstance(params["a"], nn.Parameter)

    _NON_TENSOR_AT_OPS = {
        "set_at_": lambda td, src: td.set_at_("s", "new", 1),
        "set_at_slice": lambda td, src: td.set_at_("s", "new", slice(0, 2)),
        "set_at_stack": lambda td, src: td.set_at_("ns", "new", 1),
        "update_at_": lambda td, src: td.update_at_(src[1], 1),
    }

    @pytest.mark.parametrize("lock", [False, True])
    @pytest.mark.parametrize("op", list(_NON_TENSOR_AT_OPS))
    def test_inplace_at_writes_non_tensor(self, op, lock):
        # #2740: set_at_ and update_at_ write the non-tensor leaves at the
        # index, as on the wrapped tensordict
        fn = self._NON_TENSOR_AT_OPS[op]
        params = self._params_non_tensor(lock)
        with torch.no_grad():
            assert fn(params, self._non_tensor_source()) is params
        dense = self._params_non_tensor(lock)._param_td.clone()
        fn(dense, self._non_tensor_source())
        old = self._params_non_tensor(lock)
        written = [dense.get(key).tolist() for key in ("s", "ns")]
        assert written != [old.get(key).tolist() for key in ("s", "ns")]
        assert [params.get(key).tolist() for key in ("s", "ns")] == written
        torch.testing.assert_close(params["a"].data, dense["a"])
        assert isinstance(params["a"], nn.Parameter)
        assert params._param_td.is_locked is old._param_td.is_locked

    @pytest.mark.parametrize("op", ["set_at_", "update_at_"])
    def test_inplace_at_writes_non_tensor_nested_params(self, op):
        # #2740: a string in a TensorDictParams nested in a locked one
        params = TensorDictParams(
            TensorDict(
                a=torch.ones(3),
                m=TensorDictParams(
                    TensorDict(s="old", c=torch.ones(3), batch_size=[3])
                ),
                batch_size=[3],
            )
        ).lock_()
        src = TensorDict(
            a=torch.zeros(3),
            m=TensorDict(s="new", c=torch.zeros(3), batch_size=[3]),
            batch_size=[3],
        )
        with torch.no_grad():
            if op == "set_at_":
                params.set_at_(("m", "s"), "new", 1)
            else:
                params.update_at_(src[1], 1)
        assert params.get(("m", "s")).tolist() == ["old", "new", "old"]
        if op == "update_at_":
            assert params.get(("m", "c")).tolist() == [1.0, 0.0, 1.0]
        assert params.is_locked
        assert params.get("m").is_locked

    @pytest.mark.parametrize("op", ["to_cpu", "cpu", "to_double"])
    @pytest.mark.parametrize("write", ["set_at_", "update_at_"])
    def test_to_after_non_tensor_row_write(self, write, op):
        # #3504: to() and cpu() raised after set_at_ or update_at_ wrote a
        # string into some rows, which leaves a NonTensorStack in the params
        td = TensorDict(x=torch.zeros(3), i=torch.arange(3), batch_size=[3])
        td.set_non_tensor("s", "old")
        params = TensorDictParams(td)
        with torch.no_grad():
            if write == "set_at_":
                params.set_at_("s", "new", 0)
            else:
                src = TensorDict(
                    x=torch.ones(1), i=torch.ones(1, dtype=torch.long), batch_size=[1]
                )
                src.set("s", NonTensorStack("new"))
                params.update_at_(src, slice(0, 1))
        out = {
            "to_cpu": lambda: params.to("cpu"),
            "cpu": lambda: params.cpu(),
            "to_double": lambda: params.to(torch.float64),
        }[op]()
        assert type(out) is TensorDictParams
        assert out.get("s").tolist() == ["new", "old", "old"]
        assert isinstance(out["x"], nn.Parameter)
        assert [name for name, _ in out.named_parameters()] == ["x"]
        assert [name for name, _ in out.named_buffers()] == ["i"]

    @pytest.mark.parametrize(
        "write,expected",
        [
            ("set", ["a", "b", "c"]),
            ("setitem_key", ["a", "b", "c"]),
            ("update", ["a", "b", "c"]),
            ("setitem_index", ["zz", "old", "old"]),
            ("setitem_slice", ["p", "q", "old"]),
        ],
    )
    def test_to_after_non_tensor_stack_write(self, write, expected):
        # #3504: to() also raised after set, __setitem__ or update put a
        # NonTensorStack in the params
        td = TensorDict(x=torch.zeros(3), i=torch.arange(3), batch_size=[3])
        td.set_non_tensor("s", "old")
        params = TensorDictParams(td)
        with torch.no_grad():
            if write == "set":
                params.set("s", NonTensorStack("a", "b", "c"))
            elif write == "setitem_key":
                params["s"] = NonTensorStack("a", "b", "c")
            elif write == "update":
                params.update(
                    TensorDict(s=NonTensorStack("a", "b", "c"), batch_size=[3])
                )
            elif write == "setitem_index":
                params[0] = TensorDict(
                    x=torch.ones(()), i=torch.ones((), dtype=torch.long), s="zz"
                )
            else:
                params[0:2] = TensorDict(
                    x=torch.ones(2),
                    i=torch.ones(2, dtype=torch.long),
                    s=NonTensorStack("p", "q"),
                    batch_size=[2],
                )
        out = params.to(torch.float64)
        assert type(out) is TensorDictParams
        assert out.get("s").tolist() == expected
        assert isinstance(out["x"], nn.Parameter)
        assert out["x"].dtype == torch.float64
        assert [name for name, _ in out.named_parameters()] == ["x"]
        assert [name for name, _ in out.named_buffers()] == ["i"]

    def test_non_tensor_stack_constructor_raises(self):
        # #3504: the constructor still rejects a lazy stack, a NonTensorStack
        # included
        td = TensorDict(
            x=torch.zeros(2),
            l=lazy_stack(
                [TensorDict(y=torch.zeros(())), TensorDict(y=torch.zeros(()))]
            ),
            batch_size=[2],
        )
        with pytest.raises(RuntimeError, match="within a TensorDictParams"):
            TensorDictParams(td)
        td = TensorDict(
            x=torch.zeros(3), s=NonTensorStack("a", "b", "c"), batch_size=[3]
        )
        with pytest.raises(RuntimeError, match="within a TensorDictParams"):
            TensorDictParams(td)

    def test_data_update_non_tensor(self):
        # .data builds new non-tensor leaves, so plain td.data.update_() does
        # not write them
        td = TensorDict(
            a=torch.ones(3), s=NonTensorData("old", batch_size=[3]), batch_size=[3]
        )
        td.data.update_(self._non_tensor_source().select("a", "s"))
        assert td["s"] == "old"
        assert (td["a"] == 0).all()

    def test_overrides_take_base_arguments(self, monkeypatch):
        # #3323: these overrides declared fewer parameters than TensorDict
        # takes, and raised TypeError for the others.
        td = TensorDict(a=TensorDict(w=torch.zeros(4, 3)), batch_size=[4])
        params = TensorDictParams(td.clone().apply(nn.Parameter))
        for args, kwargs in [
            ((), {"is_leaf": None}),
            (("/", False, is_leaf_nontensor), {}),
        ]:
            out = params.flatten_keys(*args, **kwargs)
            expected = td.flatten_keys(*args, **kwargs)
            assert type(out) is TensorDict
            assert out.keys() == expected.keys()
            assert isinstance(out.get(next(iter(out.keys()))), nn.Parameter)
        out = params.cpu(non_blocking=False)
        assert type(out) is TensorDictParams
        assert out.device == td.cpu(non_blocking=False).device
        assert isinstance(out["a", "w"], nn.Parameter)
        calls = []

        def cuda(self, device=None, **kwargs):
            calls.append((device, kwargs))
            return self

        monkeypatch.setattr(TensorDict, "cuda", cuda)
        assert params.cuda(0, non_blocking=True) is params
        assert calls == [(0, {"non_blocking": True})]

    def test_map_memmap_inplace_raise_with_base_arguments(self, tmp_path):
        # #3323: map and memmap_ raise a RuntimeError on a TensorDictParams;
        # the keywords of the base class raised a TypeError instead.
        params = TensorDictParams(
            TensorDict(a=nn.Parameter(torch.zeros(4, 3)), batch_size=[4])
        )
        out = TensorDict(a=torch.zeros(4, 3), batch_size=[4])
        for kwargs in [{}, {"out": out}, {"index_with_generator": True}]:
            with pytest.raises(RuntimeError, match="Cannot call map on a"):
                params.map(lambda x: x + 1, 0, 1, **kwargs)
        with pytest.raises(RuntimeError, match="Cannot call map on a"):
            params.map(lambda x: x + 1, 0, 1, None, None, None, None, None, 1, None)
        for kwargs in [{}, {"existsok": True}, {"atomic": True}]:
            with pytest.raises(RuntimeError, match="Cannot build a memmap"):
                params.memmap_(tmp_path, **kwargs)
        with pytest.raises(RuntimeError, match="Cannot build a memmap"):
            params.memmap_(tmp_path, False, 2)
        assert not any(tmp_path.iterdir())

    def test_override_signatures_match_base(self):
        # #3323: every public override declares the parameters of
        # TensorDictBase, with the same names, kinds and defaults, unless it
        # forwards (*args, **kwargs).
        exempt = {
            # Built differently from a tensordict.
            "__init__",
            # Handled with the save family (#3320).
            "memmap_like",
        }
        passthrough = [
            ("self", inspect.Parameter.POSITIONAL_OR_KEYWORD),
            ("args", inspect.Parameter.VAR_POSITIONAL),
            ("kwargs", inspect.Parameter.VAR_KEYWORD),
        ]
        # map and memmap_ always raise a RuntimeError on a TensorDictParams,
        # and main accepts some parameters by position there that the base
        # takes by keyword only: compare their names and defaults, not kinds.
        any_kind = {"map", "memmap_"}
        checked, mismatched = [], []
        for name, attr in vars(TensorDictParams).items():
            base = getattr(TensorDictBase, name, None)
            if (name.startswith("_") and not name.startswith("__")) or name in exempt:
                continue
            if not inspect.isfunction(attr) or not inspect.isfunction(base):
                continue
            params = inspect.signature(attr).parameters.values()
            if [(p.name, p.kind) for p in params] == passthrough:
                continue
            checked.append(name)
            base_params = inspect.signature(base).parameters.values()
            if name in any_kind:
                if {p.name: p.default for p in params} != {
                    p.name: p.default for p in base_params
                }:
                    mismatched.append(name)
            elif [(p.name, p.kind, p.default) for p in params] != [
                (p.name, p.kind, p.default) for p in base_params
            ]:
                mismatched.append(name)
        assert {"flatten_keys", "set_", "repeat_interleave", "map"} <= set(checked)
        assert mismatched == []

    _FILE_INPLACE_CALLS = [
        ("set_at_", lambda p: p.set_at_("y", torch.tensor(1.0), 0), [1.0, 5.0, 5.0]),
        ("set_", lambda p: p.set_("y", torch.ones(3)), [1.0, 1.0, 1.0]),
        ("update_", lambda p: p.update_({"y": torch.ones(3)}), [1.0, 1.0, 1.0]),
        (
            "update_at_",
            lambda p: p.update_at_({"y": torch.tensor(1.0)}, 0),
            [1.0, 5.0, 5.0],
        ),
        ("fill_", lambda p: p.fill_("y", 1.0), [1.0, 1.0, 1.0]),
        ("zero_", lambda p: p.zero_(), [0.0, 0.0, 0.0]),
        ("apply_", lambda p: p.apply_(lambda t: t.add_(1)), [6.0, 6.0, 6.0]),
        (
            "copy_",
            lambda p: p.copy_(TensorDict(y=torch.ones(3), batch_size=[3])),
            [1.0, 1.0, 1.0],
        ),
    ]

    # #3743: the in-place methods of a TensorDictParams over an h5 or zarr
    # tensordict ran on an in-memory copy of the file and wrote nothing.
    @pytest.mark.parametrize("backend", ["h5", "zarr"])
    @pytest.mark.parametrize("no_convert", [True, False])
    @pytest.mark.parametrize(
        "call,expected",
        [
            pytest.param(call, expected, id=name)
            for name, call, expected in _FILE_INPLACE_CALLS
        ],
    )
    def test_inplace_writes_file(self, tmp_path, backend, no_convert, call, expected):
        pytest.importorskip("h5py" if backend == "h5" else "zarr")
        filename = tmp_path / f"file.{backend}"
        td = PersistentTensorDict.from_dict(
            TensorDict(y=torch.full((3,), 5.0), batch_size=[3]),
            filename=filename,
            backend=backend,
        )
        params = TensorDictParams(td, no_convert=no_convert)
        assert call(params) is params
        assert params["y"].tolist() == expected
        td.close()
        reopened = PersistentTensorDict(
            filename=filename, mode="r", backend=backend, batch_size=[3]
        )
        assert reopened["y"].tolist() == expected
        reopened.close()

    # #3743: on a file opened read-only, the in-place methods still write
    # nothing and warn nothing.
    @pytest.mark.parametrize(
        "call", [pytest.param(call, id=name) for name, call, _ in _FILE_INPLACE_CALLS]
    )
    def test_inplace_read_only_file(self, tmp_path, call):
        pytest.importorskip("h5py")
        filename = tmp_path / "file.h5"
        PersistentTensorDict.from_dict(
            TensorDict(y=torch.full((3,), 5.0), batch_size=[3]), filename=filename
        ).close()
        td = PersistentTensorDict(filename=filename, mode="r", batch_size=[3])
        params = TensorDictParams(td, no_convert=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert call(params) is params
        assert params["y"].tolist() == [5.0, 5.0, 5.0]
        assert td["y"].tolist() == [5.0, 5.0, 5.0]
        td.close()

    # #3743: set_at_ of a str entry on a zarr file writes the file, as before.
    @pytest.mark.parametrize("no_convert", [True, False])
    def test_set_at_str_zarr(self, tmp_path, no_convert):
        pytest.importorskip("zarr")
        filename = tmp_path / "file.zarr"
        td = PersistentTensorDict.from_dict(
            TensorDict(y=torch.zeros(3), s=["hello"] * 3, batch_size=[3]),
            filename=filename,
            backend="zarr",
        )
        params = TensorDictParams(td, no_convert=no_convert)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", "Replacing an array with another one", UserWarning
            )
            params.set_at_("s", "world", 0)
        td.close()
        reopened = PersistentTensorDict(
            filename=filename, mode="r", backend="zarr", batch_size=[3]
        )
        assert reopened["s"].tolist() == ["world", "hello", "hello"]
        assert reopened["y"].tolist() == [0.0, 0.0, 0.0]
        reopened.close()

    # #3743: over a TypedTensorDict over an in-memory lazy stack, the in-place
    # methods write into the members, as before, and add no entries.
    @pytest.mark.parametrize("no_convert", [True, False])
    @pytest.mark.parametrize(
        "call,expected",
        [
            pytest.param(call, expected, id=name)
            for name, call, expected in _FILE_INPLACE_CALLS
        ],
    )
    def test_inplace_typed_lazy_stack(self, no_convert, call, expected):
        class Typed(TypedTensorDict):
            y: torch.Tensor

        source = lazy_stack([TensorDict(y=torch.tensor(5.0)) for _ in range(3)])
        params = TensorDictParams(Typed.from_tensordict(source), no_convert=no_convert)
        assert call(params) is params
        assert list(params.keys(True, True)) == ["y"]
        assert source["y"].tolist() == expected

    # #3743: over a TypedTensorDict over a file or a lazy stack of files, or
    # a tensorclass over a file, the in-place methods return and warn
    # nothing, as before.
    @pytest.mark.parametrize("wrapper", ["typed", "typed_lazy", "tensorclass"])
    @pytest.mark.parametrize("no_convert", [True, False])
    @pytest.mark.parametrize(
        "call", [pytest.param(call, id=name) for name, call, _ in _FILE_INPLACE_CALLS]
    )
    def test_inplace_wrapped_file(self, tmp_path, wrapper, no_convert, call):
        pytest.importorskip("h5py")

        class Typed(TypedTensorDict):
            y: torch.Tensor

        @tensorclass
        class TC:
            y: torch.Tensor

        if wrapper == "typed_lazy":
            files = [
                PersistentTensorDict.from_dict(
                    TensorDict(y=torch.tensor(5.0)), filename=tmp_path / f"{i}.h5"
                )
                for i in range(3)
            ]
            source = Typed.from_tensordict(lazy_stack(files))
        else:
            files = [
                PersistentTensorDict.from_dict(
                    TensorDict(y=torch.full((3,), 5.0), batch_size=[3]),
                    filename=tmp_path / "file.h5",
                )
            ]
            if wrapper == "typed":
                source = Typed.from_tensordict(files[0])
            else:
                source = TC.from_tensordict(files[0])
        params = TensorDictParams(source, no_convert=no_convert)
        assert call(params) is params
        assert list(params.keys(True, True)) == ["y"]
        for file in files:
            assert list(file.keys(True, True)) == ["y"]
            file.close()

    @staticmethod
    def _holder_of_params(holder):
        def params():
            return TensorDictParams(TensorDict(x=torch.zeros(3)))

        if holder == "td":
            return TensorDict(a=torch.ones(2), p=params(), z=torch.ones(2))
        if holder == "nested":
            return TensorDict(
                a=torch.ones(2), n=TensorDict(b=torch.ones(1), p=params())
            )
        if holder == "lazy":
            return lazy_stack(
                [TensorDict(a=torch.ones(2), p=params()) for _ in range(2)]
            )
        if holder == "tensorclass":

            @tensorclass
            class TC:
                a: torch.Tensor
                p: TensorDictBase

            return TC(a=torch.ones(2), p=params())
        if holder == "typed":

            class Typed(TypedTensorDict):
                a: torch.Tensor
                p: TensorDictBase

            return Typed(a=torch.ones(2), p=params())
        net = nn.ModuleDict({"lin": nn.Linear(2, 2), "p": params()})
        return TensorDict.from_module(net, as_module=False)

    @pytest.mark.parametrize(
        "holder", ["td", "nested", "lazy", "tensorclass", "typed", "from_module"]
    )
    @pytest.mark.parametrize(
        "kwargs",
        [None, {}, {"num_threads": 2}, {"atomic": True}],
        ids=["no_path", "path", "num_threads", "atomic"],
    )
    def test_memmap_inplace_holder_raises(self, tmp_path, holder, kwargs):
        if kwargs == {"atomic": True} and sys.platform == "win32":
            pytest.skip("atomic=True is not supported on Windows")
        # #3896: memmap_() of a tensordict holding a TensorDictParams raised
        # an AttributeError part-way, with some leaves already mapped.
        td = self._holder_of_params(holder)

        def state():
            leaves = [(k, type(v)) for k, v in td.items(True, True)]
            return leaves, td.is_memmap(), td.is_locked, td.device

        before = state()
        with pytest.raises(
            RuntimeError, match="Cannot build a memmap TensorDict in-place"
        ):
            if kwargs is None:
                td.memmap_()
            else:
                td.memmap_(tmp_path / "out", **kwargs)
        assert state() == before
        assert before[1] is False
        assert not any(tmp_path.iterdir())

    def test_memmap_holder_siblings(self, tmp_path):
        # #3896: the calls that work on a tensordict holding a
        # TensorDictParams are unchanged.
        td = self._holder_of_params("td")
        out = td.memmap(tmp_path / "a")
        assert out.is_memmap() and type(out["p"]) is TensorDict
        out = td.memmap_like(tmp_path / "b")
        assert out.is_memmap() and type(out["p"]) is TensorDict
        assert not td.is_memmap()
        td.share_memory_()
        assert td.is_shared()
        assert type(td["p"]) is TensorDictParams
        assert type(td["p", "x"]) is nn.Parameter
        with pytest.raises(
            RuntimeError, match="memmap and shared memory are mutually exclusive"
        ):
            td.memmap_()
        net = nn.ModuleDict({"p": TensorDictParams(TensorDict(x=torch.zeros(3)))})
        with pytest.raises(
            RuntimeError, match="Cannot build a memmap TensorDict in-place"
        ):
            TensorDict.from_module(net, as_module=True).memmap_(tmp_path / "c")
        assert not (tmp_path / "c").exists()

        # A tensorclass or TypedTensorDict with its own _memmap_ is not walked.
        @tensorclass
        class OwnMemmap:
            p: TensorDictBase

            def _memmap_(self, *args, **kwargs):
                return self

        class TypedOwnMemmap(TypedTensorDict):
            p: TensorDictBase

            def _memmap_(self, *args, inplace=True, **kwargs):
                return self

        for cls in (OwnMemmap, TypedOwnMemmap):
            holder = cls(p=TensorDictParams(TensorDict(x=torch.zeros(3))))
            assert type(holder.memmap_(tmp_path / f"{cls.__name__}_top")) is cls
            holder = cls(p=TensorDictParams(TensorDict(x=torch.zeros(3))))
            outer = TensorDict(a=torch.ones(2), c=holder)
            assert outer.memmap_(tmp_path / cls.__name__) is outer
            assert outer.is_memmap() and type(outer["c"]) is cls

        # A _memmap_ set after the class was first seen is used from then on.
        class LaterOwnMemmap(TensorDict):
            pass

        TensorDict(c=LaterOwnMemmap(b=torch.ones(2))).memmap_()
        LaterOwnMemmap._memmap_ = OwnMemmap._memmap_
        outer = TensorDict(
            a=torch.ones(2),
            c=LaterOwnMemmap(p=TensorDictParams(TensorDict(x=torch.zeros(3)))),
        )
        assert outer.memmap_(tmp_path / "later") is outer
        assert type(outer["c"]) is LaterOwnMemmap

    @pytest.mark.timeout(30)
    def test_memmap_inplace_cycle_raises(self, tmp_path):
        # #3896: the check before the write visits each tensordict once, so
        # a tensordict that holds itself through another one raises at once
        # instead of growing the walk until it runs out of memory.
        def cycle(with_params=False):
            a = TensorDict(x=torch.ones(2))
            b = TensorDict(y=torch.ones(2))
            a["b"] = b
            b["a"] = a
            if with_params:
                b["p"] = TensorDictParams(TensorDict(z=torch.zeros(3)))
            return a

        # Without a TensorDictParams the walk passes and the write recurses
        # around the cycle. A low recursion limit makes Python raise long
        # before the C stack runs out, which crashed Python 3.10.
        old_limit = sys.getrecursionlimit()
        sys.setrecursionlimit(len(inspect.stack(0)) + 300)
        try:
            with pytest.raises(
                RuntimeError, match="Cannot build a memmap TensorDict in-place"
            ):
                cycle(with_params=True).memmap_()
            with pytest.raises((RecursionError, RuntimeError)):
                cycle().memmap_()
            with pytest.raises((RecursionError, RuntimeError)):
                cycle().memmap_(tmp_path)
        finally:
            sys.setrecursionlimit(old_limit)

    _TC_WARNING = "Starting with TensorDict 0.18, the default will change to making"

    @staticmethod
    def _with_tensorclass(where, leaf):
        # a tensordict with leaf in a tensorclass, and the dotted name of leaf
        tc = InputTensorClass(a=leaf, b=torch.arange(3))
        if where == "root":
            return tc, "a"
        if where == "entry":
            return TensorDict(x=torch.zeros(3), t=tc), "t.a"
        if where == "nested":
            return TensorDict(n=TensorDict(t=tc), x=torch.zeros(3)), "n.t.a"
        if where == "tensorclass":
            tc = InputTensorClass(a=torch.arange(3), b=tc)
            return TensorDict(t=tc), "t.b.a"
        tc = InputTensorClass(a=torch.arange(3), b=TensorDict(w=leaf))
        return TensorDict(t=tc), "t.b.w"

    # #3815: the constructor keeps the float tensors of a tensorclass as buffers
    # until TensorDict 0.18, and warns once
    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
    @pytest.mark.parametrize(
        "where", ["root", "entry", "nested", "tensorclass", "tensordict"]
    )
    def test_tensorclass_float_warns(self, where, dtype):
        leaf = torch.zeros(3, dtype=dtype)
        td, name = self._with_tensorclass(where, leaf)
        with pytest.warns(FutureWarning, match=self._TC_WARNING) as record:
            params = TensorDictParams(td)
        assert len(record) == 1
        assert record[0].filename == __file__
        assert f"here {name!r}, as buffers" in str(record[0].message)
        assert dict(params.named_buffers())[name] is leaf
        assert name not in dict(params.named_parameters())

    # #3815: both ways to be explicit that the warning names
    @pytest.mark.parametrize("kind", [nn.Parameter, nn.Buffer])
    @pytest.mark.parametrize(
        "where", ["root", "entry", "nested", "tensorclass", "tensordict"]
    )
    def test_tensorclass_float_explicit(self, where, kind):
        leaf = kind(torch.zeros(3))
        td, name = self._with_tensorclass(where, leaf)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            params = TensorDictParams(td)
        assert (dict(params.named_parameters()).get(name) is leaf) is (
            kind is nn.Parameter
        )
        assert (dict(params.named_buffers()).get(name) is leaf) is (kind is nn.Buffer)

    # #3815: no other construction warns
    def test_tensorclass_float_no_warning(self):
        def make():
            return self._with_tensorclass("nested", torch.zeros(3))[0]

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for no_convert in (True, "skip"):
                TensorDictParams(make(), no_convert=no_convert)
            for dtype in (torch.bfloat16, torch.complex64, torch.int64, torch.bool):
                leaf = torch.zeros(3, dtype=dtype)
                TensorDictParams(self._with_tensorclass("entry", leaf)[0])
            TensorDictParams(TensorDict(s=NonTensorData("a"), x=torch.zeros(3)))
            # a lazy stack holds no tensor that could become a parameter
            TensorDictParams(TensorDict(t=lazy_stack([make()["n", "t"]] * 2)))

            with pytest.warns(FutureWarning, match=self._TC_WARNING):
                params = TensorDictParams(make())
            params.clone(), params.copy(), params.apply(lambda x: x), params.data
            params.to(torch.float64), TensorDictParams(params), copy.deepcopy(params)
            TensorDictParams(TensorDict(p=params)), pickle.loads(pickle.dumps(params))
            TensorDict.from_module(nn.ModuleList([params]), as_module=True)
            assert params.n.no_convert is False
            assert TensorDictParams(TensorDict(p=params)).p.no_convert == "skip"
            params.load_state_dict(params.state_dict())
            # a write converts the tensors of a tensorclass
            params["n", "t"] = params["n", "t"]
            assert "n.t.a" in dict(params.named_parameters())

    # #3815: an attribute read of a nested tensordict that has such an entry
    def test_getattr_nested_entry_no_convert(self):
        params = TensorDictParams(TensorDict(cfg=TensorDict(no_convert=torch.ones(2))))
        assert type(params.cfg) is TensorDictParams
        assert params.cfg["no_convert"] is params["cfg", "no_convert"]
        assert hasattr(params, "cfg")

    # #3815: Dynamo can't trace a warning
    def test_tensorclass_float_compile(self):
        @torch.compile(backend="eager", fullgraph=True)
        def func(x):
            td = TensorDict(t=InputTensorClass(a=x + 1, b=x))
            return TensorDictParams(td)["t"].a * 2

        assert (func(torch.zeros(3)) == 2).all()

    # #3807: the constructor raised on memory-mapped float entries
    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
    @pytest.mark.parametrize("source", ["memmap", "memmap_", "load_memmap"])
    def test_memmap_float_entries(self, tmp_path, source, dtype):
        td = TensorDict(
            i=torch.arange(3),
            w=torch.zeros(3, dtype=dtype),
            nested=TensorDict(v=torch.zeros(2, dtype=dtype)),
        )
        twin = TensorDictParams(td.clone())
        td = td.memmap_(tmp_path) if source == "memmap_" else td.memmap(tmp_path)
        if source == "load_memmap":
            td = TensorDict.load_memmap(tmp_path)
        keys = ["w", ("nested", "v")]
        assert all(type(td[key]) is MemoryMappedTensor for key in keys)
        data_ptrs = [td[key].data_ptr() for key in keys]
        params = TensorDictParams(td)
        assert dict(params.named_parameters()).keys() == {"w", "nested.v"}
        for kind in ("named_parameters", "named_buffers"):
            names = [name for name, _ in getattr(params, kind)()]
            assert sorted(names) == sorted(name for name, _ in getattr(twin, kind)())
        for key, data_ptr in zip(keys, data_ptrs):
            assert type(params[key]) is nn.Parameter
            assert params[key].requires_grad
            assert params[key].dtype == dtype
            assert params[key].data_ptr() == data_ptr
            with torch.no_grad():
                params[key].add_(1)
        loaded = TensorDict.load_memmap(tmp_path)
        assert all((loaded[key] == 1).all() for key in keys)

    # #3807: the other memory-mapped entries stay buffers
    @pytest.mark.parametrize("no_convert", [False, True])
    def test_memmap_buffer_entries(self, tmp_path, no_convert):
        td = TensorDict(
            i=torch.arange(3),
            h=torch.zeros(3, dtype=torch.bfloat16),
            c=torch.zeros(3, dtype=torch.complex64),
        )
        if no_convert:
            td["w"] = torch.zeros(3)
        td = td.memmap(tmp_path)
        data_ptrs = {key: value.data_ptr() for key, value in td.items()}
        params = TensorDictParams(td, no_convert=no_convert)
        assert list(params.parameters()) == []
        assert {
            name: buffer.data_ptr() for name, buffer in params.named_buffers()
        } == data_ptrs

    # #3807, #3815: with a memory-mapped tensorclass, the same as in memory
    def test_memmap_tensorclass_float_warns(self, tmp_path):
        td, name = self._with_tensorclass("entry", torch.zeros(3))
        td = td.memmap(tmp_path)
        with pytest.warns(FutureWarning, match=self._TC_WARNING) as record:
            params = TensorDictParams(td)
        assert len(record) == 1
        assert [name for name, _ in params.named_parameters()] == ["x"]
        assert type(dict(params.named_buffers())[name]) is MemoryMappedTensor

    # #3807: next to float tensors that would stay buffers without a warning, a
    # memory-mapped float entry still raises
    @pytest.mark.parametrize("first", [True, False])
    @pytest.mark.parametrize("kind", ["lazy", "typed"])
    def test_memmap_float_unwarned_buffers_raises(self, tmp_path, kind, first):
        class Typed(TypedTensorDict):
            w: torch.Tensor

        if kind == "lazy":
            tc = InputTensorClass(a=torch.zeros(3), b=torch.arange(3))
            other = lazy_stack([tc, tc.clone()])
        else:
            other = Typed(w=torch.zeros(3))
        td = TensorDict({"t": other, "w": torch.zeros(3)})
        td = td.memmap(tmp_path).select(*(("t", "w") if first else ("w", "t")))
        assert list(td.keys()) == (["t", "w"] if first else ["w", "t"])
        with pytest.raises(RuntimeError, match="Creating a Parameter"):
            TensorDictParams(td)

    # #3807: memory-mapped float values written later still raise
    @pytest.mark.parametrize("method", ["__setitem__", "set", "update"])
    def test_memmap_float_write_raises(self, method):
        params = TensorDictParams(TensorDict(w=torch.zeros(3)))
        value = MemoryMappedTensor.from_tensor(torch.ones(3))
        args = ({"w": value},) if method == "update" else ("w", value)
        with pytest.raises(RuntimeError, match="Creating a Parameter"):
            getattr(params, method)(*args)
        assert (params["w"] == 0).all()


class TestCompositeDist:
    @pytest.mark.parametrize("aggregate", [False, True])
    @pytest.mark.parametrize("method", ["log_prob", "forward", "joint", "dist"])
    def test_log_prob_mode_threads(self, aggregate, method):
        # #3622: a log-probability computed in one thread does not change
        # composite_lp_aggregate() in another, nor undo its block.
        inside, release = threading.Event(), threading.Event()

        class SlowNormal(Normal):
            def log_prob(self, value):
                inside.set()
                release.wait(10)
                return super().log_prob(value)

        td = TensorDict(
            params=TensorDict(
                cont=TensorDict(
                    loc=torch.zeros(3), scale=torch.ones(3), batch_size=[3]
                ),
                batch_size=[3],
            ),
            cont=torch.zeros(3),
            batch_size=[3],
        )
        errors = []

        def call(module):
            # The block below changes the mode while the call runs: the
            # module may raise for that, as it does in one thread.
            try:
                if method == "dist":
                    module.get_dist(td).log_prob(td.copy())
                elif method == "log_prob":
                    module.log_prob(td.copy())
                else:
                    module(td.copy())
            except RuntimeError as err:
                errors.append(err)

        with set_composite_lp_aggregate(aggregate, thread_local=False):
            module = ProbabilisticTensorDictModule(
                in_keys=["params"],
                out_keys=["cont"],
                distribution_class=CompositeDistribution,
                distribution_kwargs={"distribution_map": {"cont": SlowNormal}},
                return_log_prob=method in ("forward", "joint"),
                default_interaction_type="random" if method == "joint" else "mode",
            )
            thread = threading.Thread(target=call, args=(module,))
            try:
                thread.start()
                assert inside.wait(10)
                assert composite_lp_aggregate() is aggregate
                with set_composite_lp_aggregate(not aggregate, thread_local=False):
                    release.set()
                    thread.join(10)
                    assert not thread.is_alive()
                    assert composite_lp_aggregate() is (not aggregate)
                assert composite_lp_aggregate() is aggregate
            finally:
                release.set()
                thread.join(10)
        assert not thread.is_alive()
        assert all("composite_lp_aggregate" in str(e) for e in errors), errors

    def test_const(self):
        params = TensorDict(
            {
                "cont": {"loc": torch.randn(3, 4), "scale": torch.rand(3, 4)},
                ("nested", "disc"): {"logits": torch.randn(3, 10)},
            },
            [3],
        )
        dist = CompositeDistribution(
            params,
            distribution_map={
                "cont": distributions.Normal,
                ("nested", "disc"): distributions.Categorical,
            },
        )
        assert dist.batch_shape == params.shape
        assert len(dist.dists) == 2
        assert "cont" in dist.dists
        assert ("nested", "disc") in dist.dists

    def test_sample(self):
        params = TensorDict(
            {
                "cont": {"loc": torch.randn(3, 4), "scale": torch.rand(3, 4)},
                ("nested", "disc"): {"logits": torch.randn(3, 10)},
            },
            [3],
        )
        dist = CompositeDistribution(
            params,
            distribution_map={
                "cont": distributions.Normal,
                ("nested", "disc"): distributions.Categorical,
            },
        )
        sample = dist.sample()
        assert sample.shape == params.shape
        sample = dist.sample((4,))
        assert sample.shape == torch.Size((4,) + params.shape)

    def test_set_composite_lp_aggregate(self):
        d = torch.distributions
        params = TensorDict(
            {
                "cont": {"loc": torch.randn(3, 4), "scale": torch.rand(3, 4)},
                ("nested", "disc"): {"logits": torch.randn(3, 10)},
            },
            [3],
        )
        dist = CompositeDistribution(
            params,
            distribution_map={"cont": d.Normal, ("nested", "disc"): d.Categorical},
        )
        sample = dist.sample((4,))
        with set_composite_lp_aggregate(False):
            lp = dist.log_prob(sample)
            assert isinstance(lp, TensorDict)

        with set_composite_lp_aggregate(True):
            lp = dist.log_prob(sample)
            assert isinstance(lp, torch.Tensor)

    @pytest.mark.parametrize("mode", [None, True, False])
    def test_set_composite_lp_aggregate_build_and_get(self, mode):
        d = torch.distributions
        dist_maker = functools.partial(
            CompositeDistribution,
            distribution_map={"cont": d.Normal, ("nested", "disc"): d.Categorical},
        )
        with set_composite_lp_aggregate(mode):
            p = ProbabilisticTensorDictModule(
                in_keys=["params"],
                out_keys=["cont", ("nested", "disc")],
                distribution_class=dist_maker,
                return_log_prob=True,
            )
            if composite_lp_aggregate(nowarn=True):
                with (
                    pytest.warns(DeprecationWarning)
                    if mode is None
                    else contextlib.nullcontext()
                ):
                    assert p.log_prob_key == "sample_log_prob"
            else:
                assert p.log_prob_keys == ["cont_log_prob", ("nested", "disc_log_prob")]

        if mode in (True,):
            with set_composite_lp_aggregate(True):
                assert p.out_keys == ["cont", ("nested", "disc"), "sample_log_prob"]
                assert p.log_prob_key == "sample_log_prob"
                assert p.log_prob_keys == ["sample_log_prob"]
            with set_composite_lp_aggregate(False):
                with pytest.raises(RuntimeError):
                    p.out_keys
                with pytest.raises(RuntimeError):
                    p.log_prob_key
                with pytest.raises(RuntimeError):
                    p.log_prob_keys
        else:
            with set_composite_lp_aggregate(False):
                assert p.out_keys == [
                    "cont",
                    ("nested", "disc"),
                    "cont_log_prob",
                    ("nested", "disc_log_prob"),
                ]
                with pytest.raises(RuntimeError):
                    p.log_prob_key
                assert p.log_prob_keys == ["cont_log_prob", ("nested", "disc_log_prob")]
            with set_composite_lp_aggregate(True):
                with pytest.raises(RuntimeError):
                    p.out_keys
                with pytest.raises(RuntimeError):
                    p.log_prob_key
                with pytest.raises(RuntimeError):
                    p.log_prob_keys

    @set_composite_lp_aggregate(False)
    def test_from_distributions(self):
        # Values are not used to build the dists
        params = TensorDict(
            {
                ("0", "loc"): None,
                ("1", "nested", "loc"): None,
                ("0", "scale"): None,
                ("1", "nested", "scale"): None,
            }
        )
        d0 = torch.distributions.Normal(0, 1)
        d1 = torch.distributions.Normal(torch.zeros(1, 2), torch.ones(1, 2))

        d = CompositeDistribution.from_distributions(
            params, {"0": d0, ("1", "nested"): d1}
        )
        s = d.sample()
        assert s["0"].shape == ()
        assert s["1", "nested"].shape == (1, 2)
        assert isinstance(s["0"], torch.Tensor)
        assert isinstance(s["1", "nested"], torch.Tensor)

    @pytest.mark.parametrize("constructor", ["init", "from_distributions"])
    def test_event_shape(self, constructor):
        # The sample's batch size is batch_shape: no dims are left for events.
        if constructor == "init":
            params = TensorDict(
                {
                    "cont": {"loc": torch.zeros(3, 4), "scale": torch.ones(3, 4)},
                    ("nested", "disc"): {"logits": torch.zeros(3, 10)},
                },
                [3],
            )
            dist = CompositeDistribution(
                params,
                distribution_map={
                    "cont": distributions.Normal,
                    ("nested", "disc"): distributions.Categorical,
                },
            )
        else:
            dist = CompositeDistribution.from_distributions(
                TensorDict(batch_size=[3]),
                {
                    "cont": distributions.Normal(torch.zeros(3, 4), torch.ones(3, 4)),
                    ("nested", "disc"): distributions.Categorical(
                        logits=torch.zeros(3, 10)
                    ),
                },
            )
        assert dist.event_shape == torch.Size([])
        assert dist.batch_shape + dist.event_shape == dist.sample().batch_size
        assert dist.sample((2,)).batch_size == torch.Size([2, 3])

    def test_sample_named(self):
        params = TensorDict(
            {
                "cont": {"loc": torch.randn(3, 4), "scale": torch.rand(3, 4)},
                ("nested", "disc"): {"logits": torch.randn(3, 10)},
            },
            [3],
        )
        dist = CompositeDistribution(
            params,
            distribution_map={
                "cont": distributions.Normal,
                ("nested", "disc"): distributions.Categorical,
            },
            name_map={
                "cont": ("sample", "cont"),
                (("nested",), "disc"): ("sample", "disc"),
            },
        )
        sample = dist.sample()
        assert sample.shape == params.shape
        sample = dist.sample((4,))
        assert sample.shape == torch.Size((4,) + params.shape)
        assert sample["sample", "cont"].shape == torch.Size((4, 3, 4))
        assert sample["sample", "disc"].shape == torch.Size((4, 3))

    def _dist_with_name_map(self, constructor, dist_name, name_map):
        # Params are stored under the unraveled name, which is what both
        # constructors look up. The distribution key itself may still be a
        # nested tuple that unravels to a different object.
        key = unravel_key(dist_name)
        if constructor == "init":
            params = TensorDict(
                {key: {"loc": torch.zeros(3), "scale": torch.ones(3)}},
                [3],
            )
            return CompositeDistribution(
                params,
                distribution_map={dist_name: distributions.Normal},
                name_map=name_map,
            )
        params = TensorDict({}, batch_size=[3])
        return CompositeDistribution.from_distributions(
            params,
            {dist_name: distributions.Normal(torch.zeros(3), torch.ones(3))},
            name_map=name_map,
        )

    @pytest.mark.parametrize("constructor", ["init", "from_distributions"])
    def test_name_map_tuple_key(self, constructor):
        # ("a",) unravels to "a". Looking the raw key up in name_map misses.
        dist_name = ("a",)
        assert unravel_key(dist_name) != dist_name
        dist = self._dist_with_name_map(constructor, dist_name, {dist_name: "b"})
        assert list(dist.dists) == ["b"], list(dist.dists)
        assert "b" in dist.sample().keys()
        assert "a" not in dist.sample().keys()

    @pytest.mark.parametrize("constructor", ["init", "from_distributions"])
    def test_name_map_nested_tuple_key(self, constructor):
        # (("nested",), "disc") unravels to ("nested", "disc"), not itself.
        dist_name = (("nested",), "disc")
        assert unravel_key(dist_name) != dist_name
        dist = self._dist_with_name_map(constructor, dist_name, {dist_name: "b"})
        assert list(dist.dists) == ["b"], list(dist.dists)
        sample = dist.sample()
        assert "b" in sample.keys()
        assert ("nested", "disc") not in sample.keys(True, True)

    @pytest.mark.parametrize("constructor", ["init", "from_distributions"])
    def test_name_map_string_key(self, constructor):
        dist = self._dist_with_name_map(constructor, "a", {"a": "b"})
        assert list(dist.dists) == ["b"], list(dist.dists)
        assert "b" in dist.sample().keys()
        assert "a" not in dist.sample().keys()

    @pytest.mark.parametrize("constructor", ["init", "from_distributions"])
    def test_name_map_unknown_key_ignored(self, constructor):
        # A name_map shared by several modules may name other distributions.
        dist = self._dist_with_name_map(
            constructor, "a", {"a": "b", "nope": "x", ("nope",): "y"}
        )
        assert list(dist.dists) == ["b"], list(dist.dists)

    @pytest.mark.parametrize("dist_name", ["a", ("a",), (("nested",), "disc")])
    @pytest.mark.parametrize("raw_key", [True, False])
    def test_extra_kwargs_unraveled_key(self, dist_name, raw_key):
        # extra_kwargs is looked up with the unraveled name, then with the key
        # as written in distribution_map.
        key = unravel_key(dist_name)
        params = TensorDict(
            {key: {"loc": torch.zeros(3), "scale": torch.ones(3)}},
            [3],
        )
        dist = CompositeDistribution(
            params,
            distribution_map={dist_name: distributions.Normal},
            extra_kwargs={dist_name if raw_key else key: {"validate_args": False}},
        )
        assert dist[key]._validate_args is False

    def test_rsample(self):
        params = TensorDict(
            {
                "cont": {
                    "loc": torch.randn(3, 4, requires_grad=True),
                    "scale": torch.rand(3, 4, requires_grad=True),
                },
                ("nested", "disc"): {"logits": torch.randn(3, 10, requires_grad=True)},
            },
            [3],
        )
        dist = CompositeDistribution(
            params,
            distribution_map={
                "cont": distributions.Normal,
                ("nested", "disc"): distributions.RelaxedOneHotCategorical,
            },
            extra_kwargs={("nested", "disc"): {"temperature": torch.tensor(1.0)}},
        )
        sample = dist.rsample()
        assert sample.shape == params.shape
        assert sample.requires_grad
        sample = dist.rsample((4,))
        assert sample.shape == torch.Size((4,) + params.shape)
        assert sample.requires_grad

    @pytest.mark.parametrize("method", ["sample", "rsample"])
    @pytest.mark.parametrize("shape", [[], [4], [4, 2]])
    def test_sample_list_shape(self, method, shape):
        # A list works as sample shape, as it does for torch distributions
        params = TensorDict(
            {
                "cont": {"loc": torch.randn(3, 4), "scale": torch.rand(3, 4)},
                ("nested", "cont"): {
                    "loc": torch.randn(3, 4),
                    "scale": torch.rand(3, 4),
                },
            },
            [3],
        )
        dist = CompositeDistribution(
            params,
            distribution_map={
                "cont": distributions.Normal,
                ("nested", "cont"): distributions.Normal,
            },
        )
        torch.manual_seed(0)
        sample = getattr(dist, method)(shape)
        torch.manual_seed(0)
        expected = getattr(dist, method)(tuple(shape))
        assert sample.batch_size == torch.Size(shape) + params.batch_size
        assert (sample == expected).all()

    @set_composite_lp_aggregate(True)
    def test_log_prob_legacy(self):
        params = TensorDict(
            {
                "cont": {
                    "loc": torch.randn(3, 4, requires_grad=True),
                    "scale": torch.rand(3, 4, requires_grad=True),
                },
                ("nested", "disc"): {"logits": torch.randn(3, 10, requires_grad=True)},
            },
            [3],
        )

        dist = CompositeDistribution(
            params,
            distribution_map={
                "cont": distributions.Normal,
                ("nested", "disc"): distributions.RelaxedOneHotCategorical,
            },
            extra_kwargs={("nested", "disc"): {"temperature": torch.tensor(1.0)}},
        )

        sample = dist.rsample((4,))
        lp = dist.log_prob(sample)
        assert isinstance(lp, torch.Tensor)
        assert lp.requires_grad

    @set_composite_lp_aggregate(False)
    def test_log_prob(self):
        params = TensorDict(
            {
                "cont": {
                    "loc": torch.randn(3, 4, requires_grad=True),
                    "scale": torch.rand(3, 4, requires_grad=True),
                },
                ("nested", "disc"): {"logits": torch.randn(3, 10, requires_grad=True)},
            },
            [3],
        )

        dist = CompositeDistribution(
            params,
            distribution_map={
                "cont": distributions.Normal,
                ("nested", "disc"): distributions.RelaxedOneHotCategorical,
            },
            extra_kwargs={("nested", "disc"): {"temperature": torch.tensor(1.0)}},
        )

        sample = dist.rsample((4,))
        lp = dist.log_prob(sample)
        assert isinstance(lp, TensorDict)
        assert lp.requires_grad

    @set_composite_lp_aggregate(False)
    @pytest.mark.parametrize("lock", [False, True])
    def test_log_prob_keeps_sample(self, lock):
        # #4096: log_prob deleted the nested tensordicts without entries of the
        # sample, and raised if the sample was locked
        params = TensorDict(
            action=TensorDict(loc=torch.zeros(2), scale=torch.ones(2)), batch_size=[2]
        )
        dist = CompositeDistribution(
            params, distribution_map={"action": distributions.Normal}
        )
        sample = TensorDict(
            action=torch.ones(2),
            info=TensorDict(extra=TensorDict(batch_size=[2]), batch_size=[2]),
            batch_size=[2],
        )
        if lock:
            sample.lock_()
        lp = dist.log_prob(sample)
        assert list(lp.keys(True)) == ["action_log_prob"]
        assert list(sample.keys(True)) == ["action", ("info", "extra"), "info"]

    @pytest.mark.parametrize("aggregate", [False, True])
    @pytest.mark.parametrize("method", ["sample", "rsample"])
    def test_sample_and_log_prob(self, aggregate, method):
        # The joint methods give the log-probability in the layout of log_prob
        params = TensorDict(
            {
                "cont": {"loc": torch.randn(3, 4), "scale": torch.rand(3, 4)},
                ("nested", "disc"): {"logits": torch.randn(3, 10)},
            },
            [3],
        )
        dist = CompositeDistribution(
            params,
            distribution_map={
                "cont": distributions.Normal,
                ("nested", "disc"): distributions.RelaxedOneHotCategorical,
            },
            extra_kwargs={("nested", "disc"): {"temperature": torch.tensor(1.0)}},
        )
        with set_composite_lp_aggregate(aggregate):
            torch.manual_seed(0)
            sample, lp = getattr(dist, f"{method}_and_log_prob")((2,))
            torch.manual_seed(0)
            expected_sample = getattr(dist, method)((2,))
            expected_lp = dist.log_prob(expected_sample)
        assert (sample == expected_sample).all()
        assert sample.batch_size == (2, 3)
        if aggregate:
            assert isinstance(lp, torch.Tensor)
        else:
            assert isinstance(lp, TensorDict)
            assert set(lp.keys(True, True)) == set(expected_lp.keys(True, True))
        torch.testing.assert_close(lp, expected_lp)

    @pytest.mark.parametrize("aggregate", [False, True])
    def test_prob_module_joint_sample_and_log_prob(self, aggregate):
        # Components with a joint method are scored with it, the others with
        # sample then log_prob
        loc = torch.tensor([[20.0, -20.0]])
        scale = torch.full_like(loc, 0.1)
        logits = torch.randn(1, 5)
        with set_composite_lp_aggregate(aggregate):
            module = ProbabilisticTensorDictModule(
                in_keys=["params"],
                out_keys=["act", ("nested", "disc")],
                distribution_class=CompositeDistribution,
                distribution_kwargs={
                    "distribution_map": {
                        "act": _TanhNormalJoint,
                        ("nested", "disc"): distributions.Categorical,
                    }
                },
                default_interaction_type="random",
                return_log_prob=True,
            )
            td = TensorDict(
                params={
                    "act": {"loc": loc, "scale": scale},
                    ("nested", "disc"): {"logits": logits},
                },
                batch_size=[1],
            )
            torch.manual_seed(0)
            td = module(td)
        torch.manual_seed(0)
        act, act_lp = _TanhNormalJoint(loc, scale).sample_and_log_prob()
        disc_dist = distributions.Categorical(logits=logits)
        disc = disc_dist.sample()
        disc_lp = disc_dist.log_prob(disc)
        assert act_lp.isfinite().all()
        assert (td["act"] == act).all()
        assert (td["nested", "disc"] == disc).all()
        torch.testing.assert_close(td["act_log_prob"], act_lp)
        torch.testing.assert_close(td["nested", "disc_log_prob"], disc_lp)
        if aggregate:
            torch.testing.assert_close(td["sample_log_prob"], act_lp.sum(-1) + disc_lp)
        else:
            assert "sample_log_prob" not in td

    @set_composite_lp_aggregate(True)
    def test_log_prob_composite_legacy(self):
        params = TensorDict(
            {
                "cont": {
                    "loc": torch.randn(3, 4, requires_grad=True),
                    "scale": torch.rand(3, 4, requires_grad=True),
                },
                ("nested", "disc"): {"logits": torch.randn(3, 10, requires_grad=True)},
            },
            [3],
        )
        dist = CompositeDistribution(
            params,
            distribution_map={
                "cont": distributions.Normal,
                ("nested", "disc"): distributions.RelaxedOneHotCategorical,
            },
            extra_kwargs={("nested", "disc"): {"temperature": torch.tensor(1.0)}},
        )
        sample = dist.rsample((4,))
        sample_lp = dist.log_prob_composite(sample)
        assert isinstance(sample_lp, TensorDict)

    @set_composite_lp_aggregate(False)
    def test_log_prob_composite(self):
        params = TensorDict(
            {
                "cont": {
                    "loc": torch.randn(3, 4, requires_grad=True),
                    "scale": torch.rand(3, 4, requires_grad=True),
                },
                ("nested", "disc"): {"logits": torch.randn(3, 10, requires_grad=True)},
            },
            [3],
        )
        dist = CompositeDistribution(
            params,
            distribution_map={
                "cont": distributions.Normal,
                ("nested", "disc"): distributions.RelaxedOneHotCategorical,
            },
            extra_kwargs={("nested", "disc"): {"temperature": torch.tensor(1.0)}},
        )
        sample = dist.rsample((4,))
        sample_lp = dist.log_prob_composite(sample)
        assert sample_lp.get("cont_log_prob").requires_grad
        assert sample_lp.get(("nested", "disc_log_prob")).requires_grad
        assert sample_lp is not sample
        assert "sample_log_prob" not in sample_lp.keys()

    @staticmethod
    def _log_prob_sample_dist(disc="disc", **kwargs):
        # a sample of two entries and its distribution
        params = TensorDict(
            {"cont": {"loc": torch.zeros(3, 4), "scale": torch.ones(3, 4)}},
            batch_size=[3],
        )
        params[disc] = TensorDict(logits=torch.zeros(3, 5), batch_size=[3])
        dist = CompositeDistribution(
            params,
            distribution_map={
                "cont": distributions.Normal,
                disc: distributions.Categorical,
            },
            **kwargs,
        )
        return dist.sample(), dist

    @set_composite_lp_aggregate(False)
    def test_log_prob_ignores_nested_tensordicts(self):
        # #3634: log_prob called about 40 functions for each nested tensordict
        # of the sample, although it reads only the entries of its distributions
        sample, dist = self._log_prob_sample_dist()
        batch = sample.copy()
        for i in range(5):
            batch[f"obs{i}", "sub", "leaf"] = torch.zeros(3)

        def n_calls(sample):
            calls = 0

            def count(frame, event, arg):
                nonlocal calls
                calls += event == "call"

            dist.log_prob(sample)
            profile = sys.getprofile()
            sys.setprofile(count)
            try:
                dist.log_prob(sample)
            finally:
                sys.setprofile(profile)
            return calls

        assert n_calls(batch) < n_calls(sample) + 50

    @set_composite_lp_aggregate(False)
    @pytest.mark.parametrize(
        "extra",
        [
            "none",
            "tensors",
            "nested",
            "empty",
            "nested_empty",
            "non_tensor",
            "non_tensor_stack",
            "nested_non_tensor",
            "parameter",
            "lazy_stack",
            "result_key_tensor",
            "result_key_non_tensor",
            "result_key_nested",
        ],
    )
    @pytest.mark.parametrize(
        "kind", ["plain", "names", "locked", "nested_name", "nested_sum", "lazy"]
    )
    def test_log_prob_entries_of_sample(self, kind, extra):
        # #3634: the shortcut returns what the general path does, which keeps
        # the non-tensor entries of the sample and their place
        sample, dist = self._log_prob_sample_dist(
            disc=("n", "disc") if kind == "nested_name" else "disc",
            log_prob_key=("n", "sum") if kind == "nested_sum" else None,
        )
        leaf = torch.zeros(3)
        nested = TensorDict(x=leaf, y={"z": leaf}, batch_size=[3])
        extras = {
            "none": {},
            "tensors": {"x": leaf, "y": leaf},
            "nested": {"x": nested, "n": nested},
            "empty": {"x": {}, "y": leaf},
            "nested_empty": {"x": {"y": {}, "z": leaf}},
            "non_tensor": {"x": "a string", "y": nested},
            "non_tensor_stack": {"x": NonTensorStack("a", "b", "c"), "y": nested},
            "nested_non_tensor": {"x": {"y": "a string", "z": leaf}},
            "parameter": {"x": nn.Parameter(leaf), "y": "a string"},
            "lazy_stack": {
                "x": lazy_stack([TensorDict(x=torch.zeros(i)) for i in range(3)])
            },
            "result_key_tensor": {"disc_log_prob": leaf, "cont_log_prob": leaf},
            "result_key_non_tensor": {"disc_log_prob": "a string", "x": "another"},
            "result_key_nested": {"disc_log_prob": nested, "x": nested},
        }[extra]
        # the extra entries come first and last
        sample = TensorDict(extras, batch_size=[3]).update(sample)
        sample["last"] = "last"
        if kind == "names":
            sample.names = ["time"]
        elif kind == "lazy":
            sample = lazy_stack(list(sample.unbind(0)))
        elif kind == "locked":
            sample.lock_()
        result = dist.log_prob_composite(sample, include_sum=True)

        log_probs = {}
        for name, d in dist.dists.items():
            key = (
                name + "_log_prob" if isinstance(name, str) else ("n", "disc_log_prob")
            )
            log_probs[key] = d.log_prob(sample.get(name))
        log_probs[dist.log_prob_key] = (
            log_probs["cont_log_prob"].sum(-1) + list(log_probs.values())[1]
        )
        expected = sample.empty(recurse=True).update(log_probs).filter_empty_()
        assert list(result.keys(True)) == list(expected.keys(True))
        for key, value in expected.items(True, True):
            torch.testing.assert_close(result[key], value)
        assert type(result) is type(expected)
        assert result.names == expected.names
        assert not result.is_locked
        assert result["last"] == expected["last"]
        if kind != "lazy":
            for key, value in expected.items():
                if isinstance(value, (NonTensorData, NonTensorStack)):
                    assert result.get(key) is value

    @set_composite_lp_aggregate(True)
    def test_entropy_legacy(self):
        params = TensorDict(
            {
                "cont": {
                    "loc": torch.randn(3, 4, requires_grad=True),
                    "scale": torch.rand(3, 4, requires_grad=True),
                },
                ("nested", "disc"): {"logits": torch.randn(3, 10, requires_grad=True)},
            },
            [3],
        )

        dist = CompositeDistribution(
            params,
            distribution_map={
                "cont": distributions.Normal,
                ("nested", "disc"): distributions.Categorical,
            },
        )
        ent = dist.entropy()
        assert ent.shape == params.shape == dist._batch_shape
        assert isinstance(ent, torch.Tensor)
        assert ent.requires_grad

    @set_composite_lp_aggregate(False)
    def test_entropy(self):
        params = TensorDict(
            {
                "cont": {
                    "loc": torch.randn(3, 4, requires_grad=True),
                    "scale": torch.rand(3, 4, requires_grad=True),
                },
                ("nested", "disc"): {"logits": torch.randn(3, 10, requires_grad=True)},
            },
            [3],
        )

        dist = CompositeDistribution(
            params,
            distribution_map={
                "cont": distributions.Normal,
                ("nested", "disc"): distributions.Categorical,
            },
        )
        ent = dist.entropy()
        assert ent.shape == params.shape == dist._batch_shape
        assert isinstance(ent, TensorDict)
        assert ent.requires_grad

    @set_composite_lp_aggregate(True)
    def test_entropy_composite_legacy(self):
        params = TensorDict(
            {
                "cont": {
                    "loc": torch.randn(3, 4, requires_grad=True),
                    "scale": torch.rand(3, 4, requires_grad=True),
                },
                ("nested", "disc"): {"logits": torch.randn(3, 10, requires_grad=True)},
            },
            [3],
        )
        dist = CompositeDistribution(
            params,
            distribution_map={
                "cont": distributions.Normal,
                ("nested", "disc"): distributions.Categorical,
            },
        )
        sample = dist.entropy()
        assert isinstance(sample, torch.Tensor)

    @set_composite_lp_aggregate(False)
    def test_entropy_composite(self):
        params = TensorDict(
            {
                "cont": {
                    "loc": torch.randn(3, 4, requires_grad=True),
                    "scale": torch.rand(3, 4, requires_grad=True),
                },
                ("nested", "disc"): {"logits": torch.randn(3, 10, requires_grad=True)},
            },
            [3],
        )
        dist = CompositeDistribution(
            params,
            distribution_map={
                "cont": distributions.Normal,
                ("nested", "disc"): distributions.Categorical,
            },
        )
        sample = dist.entropy()
        assert sample.shape == params.shape == dist._batch_shape
        assert sample.get("cont_entropy").requires_grad
        assert sample.get(("nested", "disc_entropy")).requires_grad
        assert "entropy" not in sample.keys()

    @pytest.mark.parametrize("lp_aggregate", [True, False])
    def test_entropy_truncated_normal(self, lp_aggregate):
        params = TensorDict(
            x=TensorDict(
                loc=torch.zeros(3),
                scale=torch.ones(3),
                a=-torch.ones(3),
                b=torch.ones(3),
                batch_size=[3],
            ),
            batch_size=[3],
        )
        dist = CompositeDistribution(params, distribution_map={"x": TruncatedNormal})
        expected = TruncatedNormal(
            torch.zeros(3), torch.ones(3), -torch.ones(3), torch.ones(3)
        ).entropy()
        with set_composite_lp_aggregate(lp_aggregate):
            ent = dist.entropy()
        if lp_aggregate:
            assert isinstance(ent, torch.Tensor)
            torch.testing.assert_close(ent, expected)
        else:
            assert isinstance(ent, TensorDict)
            torch.testing.assert_close(ent["x_entropy"], expected)

    def test_cdf(self):
        params = TensorDict(
            {
                "cont": {
                    "loc": torch.randn(3, 4, requires_grad=True),
                    "scale": torch.rand(3, 4, requires_grad=True),
                },
                ("nested", "cont"): {
                    "loc": torch.randn(3, 4, requires_grad=True),
                    "scale": torch.rand(3, 4, requires_grad=True),
                },
            },
            [3],
        )
        dist = CompositeDistribution(
            params,
            distribution_map={
                "cont": distributions.Normal,
                ("nested", "cont"): distributions.Normal,
            },
        )
        sample = dist.rsample((4,))
        sample = dist.cdf(sample)
        assert sample.get("cont_cdf").requires_grad
        assert sample.get(("nested", "cont_cdf")).requires_grad

    def test_icdf_without_cdf_entries(self):
        # Without <sample_name>_cdf entries, icdf computes the cdf of the samples
        params = TensorDict(
            {
                "cont": {"loc": torch.randn(3, 4), "scale": torch.rand(3, 4)},
                ("nested", "cont"): {
                    "loc": torch.randn(3, 4),
                    "scale": torch.rand(3, 4),
                },
            },
            [3],
        )
        dist = CompositeDistribution(
            params,
            distribution_map={
                "cont": distributions.Normal,
                ("nested", "cont"): distributions.Normal,
            },
        )
        sample = dist.sample((4,))
        expected = dist.icdf(dist.cdf(sample.clone()))
        result = dist.icdf(sample.clone())
        for key in ("cont_icdf", ("nested", "cont_icdf")):
            torch.testing.assert_close(result[key], expected[key])
        with pytest.raises(
            KeyError,
            match=r"Neither \('nested', 'cont'\) nor \('nested', 'cont_cdf'\)",
        ):
            dist.icdf(sample.exclude(("nested", "cont")))

    def test_icdf(self):
        # The cdf-icdf round trip loses float32 precision far in the tails, and
        # about 1% of unseeded draws land there and fail assert_close.
        torch.manual_seed(0)
        params = TensorDict(
            {
                "cont": {
                    "loc": torch.randn(3, 4, requires_grad=True),
                    "scale": torch.rand(3, 4, requires_grad=True),
                },
                ("nested", "cont"): {
                    "loc": torch.randn(3, 4, requires_grad=True),
                    "scale": torch.rand(3, 4, requires_grad=True),
                },
            },
            [3],
        )
        dist = CompositeDistribution(
            params,
            distribution_map={
                "cont": distributions.Normal,
                ("nested", "cont"): distributions.Normal,
            },
        )
        sample = dist.rsample((4,))
        sample = dist.cdf(sample)
        sample = dist.icdf(sample)
        assert sample.get("cont_icdf").requires_grad
        assert sample.get(("nested", "cont_icdf")).requires_grad
        torch.testing.assert_close(sample.get("cont"), sample.get("cont_icdf"))

    def test_deterministic_sample_independent(self):
        # Independent has no deterministic_sample: the base's one is used, as in
        # ProbabilisticTensorDictModule.
        params = TensorDict(
            {
                "delta": {"param": torch.randn(3, 4, 2)},
                ("nested", "logistic"): {
                    "loc": torch.randn(3, 4, 2),
                    "scale": torch.ones(3, 4, 2),
                },
            },
            [3],
        )
        dist = CompositeDistribution(
            params,
            distribution_map={
                "delta": lambda param: distributions.Independent(Delta(param), 1),
                ("nested", "logistic"): lambda loc, scale: distributions.Independent(
                    distributions.LogisticNormal(loc, scale), 1
                ),
            },
        )
        sample = dist.deterministic_sample
        assert sample.batch_size == params.batch_size
        torch.testing.assert_close(sample["delta"], params["delta", "param"])
        logistic = distributions.LogisticNormal(**params["nested", "logistic"])
        torch.testing.assert_close(
            sample["nested", "logistic"], logistic.deterministic_sample
        )

    @pytest.mark.parametrize("registered", [True, False])
    def test_deterministic_sample_no_fallback(self, registered):
        # TransformedDistribution has no deterministic_sample, mean or mode: the
        # error names it, and no warning announces a fallback (#2083). The
        # register maps it to MEAN; an unregistered subclass falls back on its
        # support.
        class _Transformed(distributions.TransformedDistribution):
            pass

        dist_cls = distributions.TransformedDistribution if registered else _Transformed
        params = TensorDict(
            x=TensorDict(loc=torch.zeros(3, 2), scale=torch.ones(3, 2)),
            batch_size=[3],
        )
        dist = CompositeDistribution(
            params,
            distribution_map={
                "x": lambda loc, scale: dist_cls(
                    distributions.Normal(loc, scale), [distributions.TanhTransform()]
                )
            },
        )
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "error", message="deterministic_sample wasn't found"
            )
            with pytest.raises(
                NotImplementedError,
                match=f"{dist_cls.__name__}'> has no deterministic_sample",
            ):
                dist.deterministic_sample

        # A fallback that works still warns.
        class _Normal(distributions.Normal):
            pass

        dist = CompositeDistribution(params, distribution_map={"x": _Normal})
        with pytest.warns(UserWarning, match="is falling back on mean"):
            sample = dist.deterministic_sample
        torch.testing.assert_close(sample["x"], params["x", "loc"])

    @pytest.mark.parametrize(
        "interaction", [InteractionType.MODE, InteractionType.MEAN]
    )
    @pytest.mark.parametrize("return_log_prob", [True, False])
    @pytest.mark.parametrize("map_names", [True, False])
    @set_composite_lp_aggregate(True)
    def test_prob_module_legacy(self, interaction, return_log_prob, map_names):
        params = TensorDict(
            {
                "params": {
                    "cont": {
                        "loc": torch.randn(3, 4, requires_grad=True),
                        "scale": torch.rand(3, 4, requires_grad=True),
                    },
                    ("nested", "cont"): {
                        "loc": torch.randn(3, 4, requires_grad=True),
                        "scale": torch.rand(3, 4, requires_grad=True),
                    },
                }
            },
            batch_size=(3,),
        )
        in_keys = ["params"]
        out_keys = ["cont", ("nested", "cont")]
        distribution_map = {
            "cont": distributions.Normal,
            ("nested", "cont"): distributions.Normal,
        }
        distribution_kwargs = {"distribution_map": distribution_map}
        if map_names:
            distribution_kwargs.update(
                {
                    "name_map": {
                        "cont": ("sample", "cont"),
                        ("nested", "cont"): ("sample", "nested", "cont"),
                    }
                }
            )
            out_keys = list(distribution_kwargs["name_map"].values())
        module = ProbabilisticTensorDictModule(
            in_keys=in_keys,
            out_keys=None,
            distribution_class=CompositeDistribution,
            distribution_kwargs=distribution_kwargs,
            default_interaction_type=interaction,
            return_log_prob=return_log_prob,
        )
        assert module.dist_sample_keys == out_keys
        assert module.dist_params_keys == in_keys
        if not return_log_prob:
            assert module.out_keys[-2:] == out_keys
        else:
            # loosely checks that the log-prob keys have been added
            assert module.out_keys[-2:] != out_keys

        assert module.log_prob_key == "sample_log_prob"
        assert module.log_prob_keys == ["sample_log_prob"]
        sample = module(params)

        key_logprob0 = ("sample", "cont_log_prob") if map_names else "cont_log_prob"
        key_logprob1 = (
            ("sample", "nested", "cont_log_prob")
            if map_names
            else ("nested", "cont_log_prob")
        )
        if return_log_prob:
            assert key_logprob0 in sample
            assert key_logprob1 in sample
            assert module.log_prob_key in sample, list(sample.keys(True, True))

        assert all(key in sample for key in module.out_keys)
        sample_clone = sample.clone()
        lp = module.log_prob(sample_clone)
        assert isinstance(lp, torch.Tensor)
        assert lp.shape == sample_clone.shape
        if return_log_prob:
            torch.testing.assert_close(
                lp,
                sample.get(key_logprob0).sum(-1) + sample.get(key_logprob1).sum(-1),
            )
        else:
            torch.testing.assert_close(
                lp,
                sample_clone.get(key_logprob0).sum(-1)
                + sample_clone.get(key_logprob1).sum(-1),
            )

    @pytest.mark.parametrize(
        "interaction", [InteractionType.MODE, InteractionType.MEAN]
    )
    @pytest.mark.parametrize("return_log_prob", [True, False])
    @pytest.mark.parametrize("map_names", [True, False])
    @set_composite_lp_aggregate(False)
    def test_prob_module(self, interaction, return_log_prob, map_names):
        params = TensorDict(
            {
                "params": {
                    "cont": {
                        "loc": torch.randn(3, 4, requires_grad=True),
                        "scale": torch.rand(3, 4, requires_grad=True),
                    },
                    ("nested", "cont"): {
                        "loc": torch.randn(3, 4, requires_grad=True),
                        "scale": torch.rand(3, 4, requires_grad=True),
                    },
                }
            },
            batch_size=(3,),
        )
        in_keys = ["params"]
        out_keys = ["cont", ("nested", "cont")]
        distribution_map = {
            "cont": distributions.Normal,
            ("nested", "cont"): distributions.Normal,
        }
        distribution_kwargs = {"distribution_map": distribution_map}
        if map_names:
            distribution_kwargs.update(
                {
                    "name_map": {
                        "cont": ("sample", "cont"),
                        ("nested", "cont"): ("sample", "nested", "cont"),
                    }
                }
            )
            out_keys = list(distribution_kwargs["name_map"].values())
        module = ProbabilisticTensorDictModule(
            in_keys=in_keys,
            out_keys=None,
            distribution_class=CompositeDistribution,
            distribution_kwargs=distribution_kwargs,
            default_interaction_type=interaction,
            return_log_prob=return_log_prob,
        )
        assert module.dist_sample_keys == out_keys
        assert module.dist_params_keys == in_keys
        if not return_log_prob:
            assert module.out_keys[-2:] == out_keys
        else:
            # loosely checks that the log-prob keys have been added
            assert module.out_keys[-2:] != out_keys

        sample = module(params)
        key_logprob0 = ("sample", "cont_log_prob") if map_names else "cont_log_prob"
        key_logprob1 = (
            ("sample", "nested", "cont_log_prob")
            if map_names
            else ("nested", "cont_log_prob")
        )
        assert module.log_prob_keys == [key_logprob0, key_logprob1]
        with pytest.raises(RuntimeError):
            module.log_prob_key
        if return_log_prob:
            assert key_logprob0 in sample
            assert key_logprob1 in sample
            assert "sample_log_prob" not in sample
        assert all(key in sample for key in module.out_keys)
        sample_clone = sample.clone()
        lp = module.log_prob(sample_clone)
        assert is_tensor_collection(lp)
        assert key_logprob0 in lp
        assert key_logprob1 in lp

    @pytest.mark.parametrize(
        "interaction", [InteractionType.MODE, InteractionType.RANDOM]
    )
    @pytest.mark.parametrize("nested_log_prob", [False, True])
    @set_composite_lp_aggregate(False)
    def test_prob_module_custom_log_prob_keys(self, interaction, nested_log_prob):
        params = TensorDict(
            {
                "a": {"loc": torch.zeros(3, 2), "scale": torch.ones(3, 2)},
                ("nested", "b"): {
                    "loc": torch.ones(3, 2),
                    "scale": torch.ones(3, 2),
                },
            },
            batch_size=[3],
        )
        sample_keys = ["a", ("nested", "b")]
        log_prob_keys = (
            [("scores", "a"), ("scores", "b")] if nested_log_prob else ["lp_a", "lp_b"]
        )
        module = ProbabilisticTensorDictModule(
            in_keys=["params"],
            distribution_class=CompositeDistribution,
            distribution_kwargs={
                "distribution_map": dict.fromkeys(sample_keys, distributions.Normal)
            },
            default_interaction_type=interaction,
            return_log_prob=True,
            log_prob_keys=log_prob_keys,
        )
        td = TensorDict(params=params, batch_size=[3])
        sample = module(td)
        assert all(key in sample for key in module.out_keys)
        assert "a_log_prob" not in sample
        assert ("nested", "b_log_prob") not in sample
        expected = module.log_prob(sample)
        for key in log_prob_keys:
            torch.testing.assert_close(sample[key], expected[key])

        # Dispatch must return the same declared outputs, including both scores.
        a, b, lp_a, lp_b = module(params=params)
        for key, value, log_prob in zip(sample_keys, (a, b), (lp_a, lp_b)):
            dist = distributions.Normal(**params[key])
            torch.testing.assert_close(log_prob, dist.log_prob(value))

    @pytest.mark.parametrize(
        "interaction", [InteractionType.MODE, InteractionType.RANDOM]
    )
    @pytest.mark.parametrize("partial", [False, True])
    @set_composite_lp_aggregate(False)
    def test_prob_module_swapped_log_prob_keys(self, interaction, partial):
        # Each custom key is the default key of the other sample.
        params = TensorDict(
            a={"loc": torch.zeros(3), "scale": torch.ones(3)},
            b={"loc": torch.zeros(3), "scale": torch.full((3,), 10.0)},
            batch_size=[3],
        )
        distribution_kwargs = {
            "distribution_map": {"a": distributions.Normal, "b": distributions.Normal}
        }
        if partial:
            # As TorchRL builds composites: the module does not see the map
            distribution_class = functools.partial(
                CompositeDistribution, **distribution_kwargs
            )
            distribution_kwargs = {}
        else:
            distribution_class = CompositeDistribution
        module = ProbabilisticTensorDictModule(
            in_keys=["params"],
            out_keys=["a", "b"],
            distribution_class=distribution_class,
            distribution_kwargs=distribution_kwargs,
            default_interaction_type=interaction,
            return_log_prob=True,
            log_prob_keys=["b_log_prob", "a_log_prob"],
        )
        sample = module(TensorDict(params=params, batch_size=[3]))
        lp = module.log_prob(sample)
        for out_key, lp_key in (("a", "b_log_prob"), ("b", "a_log_prob")):
            expected = distributions.Normal(**params[out_key]).log_prob(sample[out_key])
            torch.testing.assert_close(sample[lp_key], expected)
            torch.testing.assert_close(lp[lp_key], expected)
        assert set(lp.keys()) == {"a_log_prob", "b_log_prob"}

    @pytest.mark.parametrize("aggregate", [True, False])
    @pytest.mark.parametrize("partial", [False, True])
    def test_prob_module_log_prob_keys_next_to_samples(self, aggregate, partial):
        # The samples and their log-probabilities share the "act" sub-tensordict.
        distribution_kwargs = {
            "distribution_map": {"a": distributions.Normal, "b": distributions.Normal},
            "name_map": {"a": ("act", "a"), "b": ("act", "b")},
        }
        if partial:
            distribution_class = functools.partial(
                CompositeDistribution, **distribution_kwargs
            )
            distribution_kwargs = {}
        else:
            distribution_class = CompositeDistribution
        if aggregate:
            # One out key holds both samples
            out_keys = ["act"]
            lp_kwargs = {"log_prob_key": ("act", "sample_log_prob")}
        else:
            out_keys = [("act", "a"), ("act", "b")]
            lp_kwargs = {"log_prob_keys": [("act", "lp_a"), ("act", "lp_b")]}
        with set_composite_lp_aggregate(aggregate):
            module = ProbabilisticTensorDictModule(
                in_keys=["params"],
                out_keys=out_keys,
                distribution_class=distribution_class,
                distribution_kwargs=distribution_kwargs,
                default_interaction_type=InteractionType.MODE,
                return_log_prob=True,
                **lp_kwargs,
            )
            params = TensorDict(
                {k: {"loc": torch.zeros(3), "scale": torch.ones(3)} for k in "ab"},
                batch_size=[3],
            )
            sample = module(TensorDict(params=params, batch_size=[3]))
            lp = module.log_prob(sample)
        expected = {
            key: distributions.Normal(**params[key]).log_prob(sample["act", key])
            for key in "ab"
        }
        if aggregate:
            total = expected["a"] + expected["b"]
            torch.testing.assert_close(sample["act", "sample_log_prob"], total)
            torch.testing.assert_close(lp, total)
        else:
            for key in "ab":
                torch.testing.assert_close(sample["act", f"lp_{key}"], expected[key])
                torch.testing.assert_close(lp["act", f"lp_{key}"], expected[key])
        torch.testing.assert_close(sample["act", "a"], torch.zeros(3))

    @pytest.mark.parametrize("aggregate", [True, False])
    @pytest.mark.parametrize("where", ["equal", "inside", "parent"])
    def test_prob_module_log_prob_key_clashes_with_sample(self, aggregate, where):
        # A log-probability written there would overwrite the sample ("act", "a").
        clash = {"equal": ("act", "a"), "inside": ("act", "a", "lp"), "parent": "act"}[
            where
        ]
        distribution_kwargs = {
            "distribution_map": {"a": distributions.Normal, "b": distributions.Normal},
            "name_map": {"a": ("act", "a"), "b": ("act", "b")},
        }
        if aggregate:
            out_keys = ["act"]
            lp_kwargs = {"log_prob_key": clash}
        else:
            out_keys = [("act", "a"), ("act", "b")]
            lp_kwargs = {"log_prob_keys": [clash, ("act", "lp_b")]}

        def factory(*args, **kwargs):
            return CompositeDistribution(*args, **distribution_kwargs, **kwargs)

        with set_composite_lp_aggregate(aggregate):
            kwargs = {"in_keys": ["params"], "out_keys": out_keys, **lp_kwargs}
            with pytest.raises(ValueError, match=re.escape(repr(clash))):
                ProbabilisticTensorDictModule(
                    distribution_class=CompositeDistribution,
                    distribution_kwargs=distribution_kwargs,
                    return_log_prob=True,
                    **kwargs,
                )
            # Without return_log_prob, nothing is written at the key
            ProbabilisticTensorDictModule(
                distribution_class=CompositeDistribution,
                distribution_kwargs=distribution_kwargs,
                **kwargs,
            )
            # The sample keys of a partial or a factory are not known
            for distribution_class in (
                functools.partial(CompositeDistribution, **distribution_kwargs),
                factory,
            ):
                ProbabilisticTensorDictModule(
                    distribution_class=distribution_class,
                    return_log_prob=True,
                    **kwargs,
                )

    @set_composite_lp_aggregate(False)
    def test_prob_module_default_log_prob_key_inside_sample(self):
        # The default key ("dirich", "categ_log_prob") lies inside the sample
        # "dirich", and is not checked.
        kwargs = {
            "in_keys": ["params"],
            "out_keys": [("dirich", "categ")],
            "distribution_class": CompositeDistribution,
            "distribution_kwargs": {
                "distribution_map": {
                    "dirich": distributions.Dirichlet,
                    "categ": distributions.Categorical,
                }
            },
            "return_log_prob": True,
        }
        module = ProbabilisticTensorDictModule(**kwargs)
        assert module.log_prob_keys == [("dirich", "categ_log_prob")]
        ProbabilisticTensorDictModule(
            log_prob_keys=[("dirich", "categ_log_prob")], **kwargs
        )

    @pytest.mark.parametrize("lp_key", ["action", ("action", "lp")])
    def test_prob_module_single_dist_log_prob_key_clashes_with_sample(self, lp_key):
        with pytest.raises(ValueError, match=re.escape(repr(lp_key))):
            ProbabilisticTensorDictModule(
                in_keys=["loc", "scale"],
                out_keys=["action"],
                distribution_class=distributions.Normal,
                return_log_prob=True,
                log_prob_key=lp_key,
            )

    @pytest.mark.parametrize(
        "interaction", [InteractionType.MODE, InteractionType.MEAN]
    )
    @pytest.mark.parametrize("map_names", [True, False])
    @set_composite_lp_aggregate(True)
    def test_prob_module_nested_legacy(self, interaction, map_names):
        params = TensorDict(
            {
                "agents": TensorDict(
                    {
                        "params": {
                            "cont": {
                                "loc": torch.randn(3, 4, requires_grad=True),
                                "scale": torch.rand(3, 4, requires_grad=True),
                            },
                            ("nested", "cont"): {
                                "loc": torch.randn(3, 4, requires_grad=True),
                                "scale": torch.rand(3, 4, requires_grad=True),
                            },
                        }
                    },
                    batch_size=3,
                ),
                "done": torch.ones(1),
            }
        )
        in_keys = [("agents", "params")]
        out_keys = ["cont", ("nested", "cont")]
        distribution_map = {
            "cont": distributions.Normal,
            ("nested", "cont"): distributions.Normal,
        }
        distribution_kwargs = {
            "distribution_map": distribution_map,
            "log_prob_key": ("agents", "sample_log_prob"),
        }
        if map_names:
            distribution_kwargs.update(
                {
                    "name_map": {
                        "cont": ("sample", "agents", "cont"),
                        ("nested", "cont"): ("sample", "agents", "nested", "cont"),
                    }
                }
            )
            out_keys = list(distribution_kwargs["name_map"].values())
        module = ProbabilisticTensorDictModule(
            in_keys=in_keys,
            out_keys=None,
            distribution_class=CompositeDistribution,
            distribution_kwargs=distribution_kwargs,
            default_interaction_type=interaction,
            return_log_prob=True,
            log_prob_key=("agents", "sample_log_prob"),
        )
        # loosely checks that the log-prob keys have been added
        assert module.out_keys[-2:] != out_keys
        assert module.dist_sample_keys == out_keys
        assert module.dist_params_keys == in_keys

        sample = module(params)
        key_logprob0 = (
            ("sample", "agents", "cont_log_prob") if map_names else "cont_log_prob"
        )
        key_logprob1 = (
            ("sample", "agents", "nested", "cont_log_prob")
            if map_names
            else ("nested", "cont_log_prob")
        )
        assert key_logprob0 in sample
        assert key_logprob1 in sample
        assert all(key in sample for key in module.out_keys)

        lp = sample.get(module.log_prob_key)
        assert module.log_prob_key == ("agents", "sample_log_prob")
        assert isinstance(lp, torch.Tensor)
        torch.testing.assert_close(
            lp,
            sample.get(key_logprob0).sum(-1) + sample.get(key_logprob1).sum(-1),
        )

    @pytest.mark.parametrize(
        "interaction", [InteractionType.MODE, InteractionType.MEAN]
    )
    @pytest.mark.parametrize("map_names", [True, False])
    @set_composite_lp_aggregate(False)
    def test_prob_module_nested(self, interaction, map_names):
        params = TensorDict(
            {
                "agents": TensorDict(
                    {
                        "params": {
                            "cont": {
                                "loc": torch.randn(3, 4, requires_grad=True),
                                "scale": torch.rand(3, 4, requires_grad=True),
                            },
                            ("nested", "cont"): {
                                "loc": torch.randn(3, 4, requires_grad=True),
                                "scale": torch.rand(3, 4, requires_grad=True),
                            },
                        }
                    },
                    batch_size=3,
                ),
                "done": torch.ones(1),
            }
        )
        in_keys = [("agents", "params")]
        out_keys = ["cont", ("nested", "cont")]
        distribution_map = {
            "cont": distributions.Normal,
            ("nested", "cont"): distributions.Normal,
        }
        distribution_kwargs = {
            "distribution_map": distribution_map,
            "log_prob_key": ("agents", "sample_log_prob"),
        }
        if map_names:
            distribution_kwargs.update(
                {
                    "name_map": {
                        "cont": ("sample", "agents", "cont"),
                        ("nested", "cont"): ("sample", "agents", "nested", "cont"),
                    }
                }
            )
            out_keys = list(distribution_kwargs["name_map"].values())
        module = ProbabilisticTensorDictModule(
            in_keys=in_keys,
            out_keys=None,
            distribution_class=CompositeDistribution,
            distribution_kwargs=distribution_kwargs,
            default_interaction_type=interaction,
            return_log_prob=True,
        )
        # loosely checks that the log-prob keys have been added
        assert module.out_keys[-2:] != out_keys
        assert module.dist_sample_keys == out_keys
        assert module.dist_params_keys == in_keys

        sample = module(params)
        key_logprob0 = (
            ("sample", "agents", "cont_log_prob") if map_names else "cont_log_prob"
        )
        key_logprob1 = (
            ("sample", "agents", "nested", "cont_log_prob")
            if map_names
            else ("nested", "cont_log_prob")
        )
        assert key_logprob0 in sample
        assert key_logprob1 in sample
        assert all(key in sample for key in module.out_keys)

        lp = sample.select(*module.log_prob_keys)
        assert lp[key_logprob0] is not None
        assert lp[key_logprob1] is not None

    @pytest.mark.parametrize(
        "interaction", [InteractionType.MODE, InteractionType.MEAN]
    )
    @pytest.mark.parametrize("return_log_prob", [True, False])
    @pytest.mark.parametrize("ordereddict", [True, False])
    @set_composite_lp_aggregate(True)
    def test_prob_module_seq_legacy(self, interaction, return_log_prob, ordereddict):
        params = TensorDict(
            {
                "params": {
                    "cont": {
                        "loc": torch.randn(3, 4, requires_grad=True),
                        "scale": torch.rand(3, 4, requires_grad=True),
                    },
                    ("nested", "cont"): {
                        "loc": torch.randn(3, 4, requires_grad=True),
                        "scale": torch.rand(3, 4, requires_grad=True),
                    },
                }
            },
            batch_size=(3,),
        )
        in_keys = ["params"]
        out_keys = ["cont", ("nested", "cont")]
        distribution_map = {
            "cont": distributions.Normal,
            ("nested", "cont"): distributions.Normal,
        }
        backbone = TensorDictModule(lambda: None, in_keys=[], out_keys=[])
        args = [
            backbone,
            ProbabilisticTensorDictModule(
                in_keys=in_keys,
                out_keys=out_keys,
                distribution_class=CompositeDistribution,
                distribution_kwargs={"distribution_map": distribution_map},
                default_interaction_type=interaction,
                return_log_prob=return_log_prob,
            ),
        ]
        if ordereddict:
            args = [
                OrderedDict(
                    backbone=args[0],
                    proba=args[1],
                )
            ]
        module = ProbabilisticTensorDictSequential(*args)
        assert module.dist_sample_keys == out_keys
        assert module.dist_params_keys == in_keys
        sample = module(params)
        if return_log_prob:
            assert "cont_log_prob" in sample.keys()
            assert ("nested", "cont_log_prob") in sample.keys(True)
        sample_clone = sample.clone()

        dist = module.get_dist(sample_clone)
        assert isinstance(dist, CompositeDistribution)

        sample_clone = sample.clone()
        lp = module.log_prob(sample_clone)

        if return_log_prob:
            torch.testing.assert_close(
                lp,
                sample.get("cont_log_prob").sum(-1)
                + sample.get(("nested", "cont_log_prob")).sum(-1),
            )

    @pytest.mark.parametrize(
        "interaction", [InteractionType.MODE, InteractionType.MEAN]
    )
    @set_composite_lp_aggregate(True)
    def test_prob_module_seq_nested_legacy(self, interaction):
        params = TensorDict(
            {
                "agents": TensorDict(
                    {
                        "params": {
                            "cont": {
                                "loc": torch.randn(3, 4, requires_grad=True),
                                "scale": torch.rand(3, 4, requires_grad=True),
                            },
                            ("nested", "cont"): {
                                "loc": torch.randn(3, 4, requires_grad=True),
                                "scale": torch.rand(3, 4, requires_grad=True),
                            },
                        }
                    },
                    batch_size=3,
                ),
                "done": torch.ones(1),
            }
        )
        in_keys = [("agents", "params")]
        out_keys = ["cont", ("nested", "cont")]
        distribution_map = {
            "cont": distributions.Normal,
            ("nested", "cont"): distributions.Normal,
        }
        log_prob_key = ("agents", "sample_log_prob")
        backbone = TensorDictModule(lambda: None, in_keys=[], out_keys=[])
        module = ProbabilisticTensorDictSequential(
            backbone,
            ProbabilisticTensorDictModule(
                in_keys=in_keys,
                out_keys=out_keys,
                distribution_class=CompositeDistribution,
                distribution_kwargs={"distribution_map": distribution_map},
                default_interaction_type=interaction,
                return_log_prob=True,
                log_prob_key=log_prob_key,
            ),
        )
        assert module.dist_sample_keys == out_keys
        assert module.dist_params_keys == in_keys
        sample = module(params)
        assert "cont_log_prob" in sample.keys()
        assert ("nested", "cont_log_prob") in sample.keys(True)
        lp = sample[log_prob_key]
        torch.testing.assert_close(
            lp,
            sample.get("cont_log_prob").sum(-1)
            + sample.get(("nested", "cont_log_prob")).sum(-1),
        )

    @pytest.mark.parametrize(
        "interaction", [InteractionType.MODE, InteractionType.MEAN]
    )
    @set_composite_lp_aggregate(False)
    def test_prob_module_seq_nested(self, interaction):
        params = TensorDict(
            {
                "agents": TensorDict(
                    {
                        "params": {
                            "cont": {
                                "loc": torch.randn(3, 4, requires_grad=True),
                                "scale": torch.rand(3, 4, requires_grad=True),
                            },
                            ("nested", "cont"): {
                                "loc": torch.randn(3, 4, requires_grad=True),
                                "scale": torch.rand(3, 4, requires_grad=True),
                            },
                        }
                    },
                    batch_size=3,
                ),
                "done": torch.ones(1),
            }
        )
        in_keys = [("agents", "params")]
        out_keys = ["cont", ("nested", "cont")]
        distribution_map = {
            "cont": distributions.Normal,
            ("nested", "cont"): distributions.Normal,
        }
        log_prob_keys = ("cont_log_prob", ("nested", "cont_log_prob"))
        backbone = TensorDictModule(lambda: None, in_keys=[], out_keys=[])
        module = ProbabilisticTensorDictSequential(
            backbone,
            ProbabilisticTensorDictModule(
                in_keys=in_keys,
                out_keys=out_keys,
                distribution_class=CompositeDistribution,
                distribution_kwargs={"distribution_map": distribution_map},
                default_interaction_type=interaction,
                return_log_prob=True,
                log_prob_keys=log_prob_keys,
            ),
        )
        assert module.dist_sample_keys == out_keys
        assert module.dist_params_keys == in_keys
        sample = module(params)
        assert "cont_log_prob" in sample.keys()
        assert ("nested", "cont_log_prob") in sample.keys(True)

    # log_prob_keys require composite_lp_aggregate() to be False
    @pytest.mark.parametrize(
        "aggregate,custom_keys", [(True, False), (False, False), (False, True)]
    )
    @pytest.mark.parametrize("sample_keys", [["a"], ["a", "b"]])
    @pytest.mark.parametrize("partial", [False, True])
    def test_prob_module_seq_scores_preset_samples(
        self, aggregate, custom_keys, sample_keys, partial
    ):
        # The prefix writes the samples, so the last module only scores them.
        distribution_kwargs = {
            "distribution_map": dict.fromkeys(sample_keys, distributions.Normal)
        }
        if partial:
            distribution_class = functools.partial(
                CompositeDistribution, **distribution_kwargs
            )
            distribution_kwargs = {}
        else:
            distribution_class = CompositeDistribution
        with set_composite_lp_aggregate(aggregate):
            prob = ProbabilisticTensorDictModule(
                in_keys=["params"],
                out_keys=sample_keys,
                distribution_class=distribution_class,
                distribution_kwargs=distribution_kwargs,
                return_log_prob=True,
                log_prob_keys=[f"lp_{key}" for key in sample_keys]
                if custom_keys
                else None,
            )
            out_keys = [
                ("params", key, p) for key in sample_keys for p in ("loc", "scale")
            ]
            prefix = TensorDictModule(
                lambda x: (x, x.exp()) * len(sample_keys) + (x + 1,) * len(sample_keys),
                in_keys=["x"],
                out_keys=out_keys + sample_keys,
            )
            seq = ProbabilisticTensorDictSequential(prefix, prob)
            assert seq._requires_sample is False
            td = TensorDict(x=torch.zeros(3), batch_size=[3])
            expected = prob.log_prob(prefix(td.clone()))
            out = seq(td)
            for key in sample_keys:
                torch.testing.assert_close(out[key], torch.ones(3))
            if aggregate:
                torch.testing.assert_close(out[prob.log_prob_key], expected)
            else:
                assert set(expected.keys()) == set(prob.log_prob_keys)
                for key in prob.log_prob_keys:
                    torch.testing.assert_close(out[key], expected[key])

    @pytest.mark.parametrize("aggregate", [True, False])
    def test_prob_module_scores_preset_samples_under_out_key(self, aggregate):
        # The samples of both distributions are given under the one out key
        # "act", which _requires_sample=False scores as a whole.
        with set_composite_lp_aggregate(aggregate):
            prob = ProbabilisticTensorDictModule(
                in_keys=["params"],
                out_keys=["act"],
                distribution_class=CompositeDistribution,
                distribution_kwargs={
                    "distribution_map": {
                        "a": distributions.Normal,
                        "b": distributions.Normal,
                    }
                },
                return_log_prob=True,
            )
            params = TensorDict(
                a={"loc": torch.zeros(3), "scale": torch.ones(3)},
                b={"loc": torch.ones(3), "scale": torch.full((3,), 2.0)},
                batch_size=[3],
            )
            act = TensorDict(a=torch.ones(3), b=torch.zeros(3), batch_size=[3])
            out = prob(
                TensorDict(params=params, act=act, batch_size=[3]),
                _requires_sample=False,
            )
            expected = {
                key: distributions.Normal(**params[key]).log_prob(act[key])
                for key in "ab"
            }
            if aggregate:
                torch.testing.assert_close(
                    out["sample_log_prob"], expected["a"] + expected["b"]
                )
            else:
                # The entries of the composite land under "act_log_prob"
                for key in "ab":
                    torch.testing.assert_close(
                        out["act_log_prob", f"{key}_log_prob"], expected[key]
                    )
            assert (out["act"] == act).all()

    def test_partial_name_map_default_out_keys(self):
        # Without out_keys, a component that name_map leaves out is in out_keys (#2972)
        def make(name_map, out_keys=None):
            return ProbabilisticTensorDictModule(
                in_keys=["params"],
                out_keys=out_keys,
                distribution_class=CompositeDistribution,
                distribution_kwargs={
                    "distribution_map": {"a": Normal, "b": Normal},
                    "name_map": name_map,
                },
                return_log_prob=True,
            )

        with set_composite_lp_aggregate(False):
            with warnings.catch_warnings(record=True) as record:
                warnings.simplefilter("always")
                make({"a": "x", "b": "y"})
                make({("a",): "x", "b": "y"})
                make(None)
                assert make({"a": "x"}, out_keys=["x", "b"]).out_keys == [
                    "x",
                    "b",
                    "x_log_prob",
                    "b_log_prob",
                ]
                module = make({"a": "x"})
            assert not [w for w in record if issubclass(w.category, FutureWarning)]
            assert module.out_keys == ["x", "b", "x_log_prob", "b_log_prob"]
            normal = {"loc": torch.zeros(3), "scale": torch.ones(3)}
            out = module(TensorDict(params={"a": normal, "b": normal}))
            assert set(out.keys()) == {"params", *module.out_keys}


class TestAddStateIndependentNormalScale:
    def test_add_scale_basic(self, num_outputs=4):
        module = nn.Linear(3, num_outputs)
        module_normal = AddStateIndependentNormalScale(num_outputs)
        tensor = torch.randn(3)
        loc, scale = module_normal(module(tensor))
        assert loc.shape == (num_outputs,)
        assert scale.shape == (num_outputs,)
        assert (scale > 0).all()

    def test_add_scale_sequence(self, num_outputs=4):
        module = nn.LSTM(3, num_outputs)
        module_normal = AddStateIndependentNormalScale(num_outputs)
        tensor = torch.randn(4, 2, 3)
        loc, scale, others = module_normal(*module(tensor))
        assert loc.shape == (4, 2, num_outputs)
        assert scale.shape == (4, 2, num_outputs)
        assert (scale > 0).all()

    def test_add_scale_init_value(self, num_outputs=4):
        module = nn.Linear(3, num_outputs)
        init_value = 1.0
        module_normal = AddStateIndependentNormalScale(
            num_outputs,
            scale_mapping="relu",
            init_value=init_value,
        )
        tensor = torch.randn(3)
        loc, scale = module_normal(module(tensor))
        assert loc.shape == (num_outputs,)
        assert scale.shape == (num_outputs,)
        assert (scale == init_value).all()

    @pytest.mark.parametrize("loc_shape", [(), (4,), (3, 4)])
    def test_add_scale_scalar_shape(self, loc_shape):
        # The default scale is 0-dim and broadcasts to any loc
        module_normal = AddStateIndependentNormalScale(init_value=1.0)
        assert module_normal.state_independent_scale.shape == ()
        loc = torch.randn(loc_shape)
        out_loc, scale = module_normal(loc)
        assert out_loc is loc
        assert scale.shape == loc_shape
        torch.testing.assert_close(scale, torch.ones(loc_shape).exp())

    @pytest.mark.parametrize("loc_shape", [(5,), (3, 5), (4,)])
    def test_add_scale_shape_mismatch(self, loc_shape):
        module_normal = AddStateIndependentNormalScale((2, 4))
        with pytest.raises(RuntimeError, match="Last dimensions of loc"):
            module_normal(torch.randn(loc_shape))


class TestInvSoftplus:
    @pytest.mark.parametrize(
        "dtype, last_finite",
        [
            (torch.float16, 11.0859375),
            (torch.bfloat16, 88.5),
            (torch.float32, 88.72283172607422),
            (torch.float64, 709.782712893384),
        ],
    )
    def test_large_number(self, dtype, last_finite):
        # #3992: inv_softplus of a number returned inf where exp overflows in
        # the default dtype. The result rounds to the number there.
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(dtype)
        try:
            for bias in (last_finite, last_finite * 1.01, 1e3, 1000, 6e4):
                out = inv_softplus(bias)
                assert type(out) is float
                assert out == torch.tensor(bias, dtype=dtype).item()
            # below, the result is that of a tensor
            for bias in (-1.0, 0, 1, 5.5, 10.9, 0.99 * last_finite):
                x = torch.tensor(bias, dtype=dtype)
                assert inv_softplus(bias) == inv_softplus(x).item()
            assert inv_softplus(math.inf) == math.inf
            assert math.isnan(inv_softplus(math.nan))
            # the tensor of an np.float64 is float64 under any default dtype
            assert inv_softplus(np.float64(100.1)) == 100.1
        finally:
            torch.set_default_dtype(default_dtype)

    @pytest.mark.parametrize(
        "dtype, last_finite, first_overflow",
        [
            (torch.float16, 11.0859375, 11.09375),
            (torch.bfloat16, 88.5, 89.0),
            (torch.float32, 88.72283172607422, 88.72283935546875),
            (torch.float64, 709.782712893384, 709.7827128933841),
        ],
    )
    def test_large_tensor(self, dtype, last_finite, first_overflow):
        # #3992: the entries of a tensor whose exp overflows gave inf, with a
        # nan gradient
        large = [first_overflow, 1e3, 6e4]
        values = [-1.0, 0.0, 0.5, 3.0, last_finite, *large, math.inf, math.nan]
        x = torch.tensor(values, dtype=dtype, requires_grad=True)
        out = inv_softplus(x)
        (grad,) = torch.autograd.grad(out.sum(), x)
        # the other entries are computed as if alone, clamped ones included
        y = x.detach()[:5].requires_grad_()
        expected = y.expm1().clamp_min(1e-6).log()
        (expected_grad,) = torch.autograd.grad(expected.sum(), y)
        assert torch.equal(out[:5], expected)
        assert torch.equal(grad[:5], expected_grad)
        assert torch.equal(out[5:9], x[5:9])
        assert (grad[5:9] == 1).all()
        assert out[9].isnan() and grad[9].isnan()

    def test_large_numpy_scalar(self):
        # #3992: each keeps the precision of its own dtype
        assert inv_softplus(np.float64(1000.1)) == 1000.1
        assert inv_softplus(np.float32(100.1)) == np.float32(100.1)
        assert inv_softplus(np.int64(100)) == 100.0

    @pytest.mark.parametrize("dtype", [torch.bool, torch.int64, torch.uint16])
    def test_integer_tensor(self, dtype):
        x = torch.tensor([1, 100], dtype=dtype)
        expected = inv_softplus(x.to(torch.get_default_dtype()))
        out = inv_softplus(x)
        assert out.dtype == torch.get_default_dtype()
        assert torch.equal(out, expected)
        assert out.isfinite().all()

    @pytest.mark.parametrize("bias", ["100", "1e30"])
    def test_large_scale_mapping(self, bias):
        # #3992: a biased softplus with a large bias returned inf for any input
        key = f"biased_softplus_{bias}"
        expected = torch.full((4,), float(bias))
        torch.testing.assert_close(mappings(key)(torch.zeros(4)), expected)
        _, scale = NormalParamExtractor(scale_mapping=key)(torch.zeros(8))
        torch.testing.assert_close(scale, expected)
        module = AddStateIndependentNormalScale(4, scale_mapping=key)
        _, scale = module(torch.zeros(4))
        torch.testing.assert_close(scale, expected)


class TestStateDict:
    @pytest.mark.parametrize("detach", [True, False])
    def test_sd_params(self, detach):
        td = TensorDict({"1": 1, "2": 2, "3": {"3": 3}}, [])
        td = TensorDictParams(td)
        if detach:
            sd = td.detach().clone().zero_().state_dict()
        else:
            sd = td.state_dict()
            sd = tree_map(lambda t: t * 0 if isinstance(t, torch.Tensor) else t, sd)
        # do some op to create a graph
        td.apply(lambda x: x + 1)
        # load the data
        td.load_state_dict(sd)
        # check that data has been loaded
        assert (td == 0).all()

    def test_sd_module(self):
        td = TensorDict({"1": 1.0, "2": 2.0, "3": {"3": 3.0}}, [])
        td = TensorDictParams(td)
        module = nn.Linear(3, 4)
        module.td = td

        sd = module.state_dict()
        assert "td.1" in sd
        assert "td.3.3" in sd
        sd = {k: v * 0 if isinstance(v, torch.Tensor) else v for k, v in sd.items()}

        # load the data
        module.load_state_dict(sd)

        # check that data has been loaded
        assert (module.td == 0).all()
        for val in td.values(True, True):
            assert isinstance(val, nn.Parameter)


@pytest.mark.parametrize("as_module", [True, False])
class TestToModule:
    @property
    def _transformer(self):
        # we use transformer because it's deep, has buffers etc.
        return nn.Transformer(d_model=8, dim_feedforward=8).eval()

    @property
    def _module_shared(self):
        # a module with the same layer appearing twice
        l0 = nn.Linear(8, 9)
        l1 = nn.Linear(9, 8)
        return nn.Sequential(
            l0,
            l1,
            nn.Sequential(
                l0,
            ),
        )

    @property
    def _tuple_x(self):
        x = torch.randn(2, 2, 8)
        return (x, x)

    @property
    def _x(self):
        return (torch.randn(2, 2, 8),)

    def test_plain_tensor_to_module_preserves_module_state_by_default(self, as_module):
        module = nn.Linear(4, 2)
        module.weight.requires_grad_(False)
        params = TensorDict.from_module(module, as_module=as_module).data.detach()
        state_dict_keys = set(module.state_dict())

        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            params.to_module(module)

        assert set(module.state_dict()) == state_dict_keys
        assert isinstance(module.weight, nn.Parameter)
        assert isinstance(module.bias, nn.Parameter)
        assert module.weight.requires_grad is False
        assert module.bias.requires_grad is True
        torch.testing.assert_close(module.weight, params["weight"])
        torch.testing.assert_close(module.bias, params["bias"])

    def test_to_module_rejects_preserve_module_state_none(self, as_module):
        module = nn.Linear(4, 2)
        weight = module.weight
        params = TensorDict.from_module(module, as_module=as_module).data.clone()

        with pytest.raises(TypeError, match="preserve_module_state=None"):
            params.to_module(module, preserve_module_state=None)
        assert module.weight is weight

    @pytest.mark.parametrize("parameter_source", [False, True])
    def test_to_module_can_preserve_module_state(self, as_module, parameter_source):
        module = nn.Linear(4, 2)
        module.weight.requires_grad_(False)
        params = TensorDict.from_module(module, as_module=as_module).data.detach()
        if parameter_source:
            params["weight"] = nn.Parameter(params["weight"], requires_grad=True)
        state_dict_keys = set(module.state_dict())

        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            params.to_module(module, preserve_module_state=True)

        assert set(module.state_dict()) == state_dict_keys
        assert isinstance(module.weight, nn.Parameter)
        assert isinstance(module.bias, nn.Parameter)
        assert module.weight.requires_grad is False
        assert module.bias.requires_grad is True
        torch.testing.assert_close(module.weight, params["weight"])
        torch.testing.assert_close(module.bias, params["bias"])

    @pytest.mark.parametrize("source", ["computed", "leaf"])
    @pytest.mark.parametrize("custom_setattr", [False, True])
    def test_preserve_module_state_keeps_gradients(
        self, as_module, source, custom_setattr
    ):
        class MyLinear(nn.Linear):
            def __setattr__(self, key, value):
                return super().__setattr__(key, value)

        module = MyLinear(4, 2) if custom_setattr else nn.Linear(4, 2)
        weight, bias = module.weight, module.bias
        params = TensorDict.from_module(module, as_module=as_module)
        if source == "computed":
            params = params.apply(lambda p: p * 2)
            grad_targets = [weight, bias]
        else:
            params = params.data.clone().requires_grad_()
            grad_targets = [params["weight"], params["bias"]]
        state_dict_keys = set(module.state_dict())

        with params.to_module(module):
            assert set(module.state_dict()) == state_dict_keys
            assert set(dict(module.named_parameters())) == {"weight", "bias"}
            y = module(torch.randn(3, 4))
        y.sum().backward()

        assert module.weight is weight
        assert module.bias is bias
        for target in grad_targets:
            assert target.grad is not None

    def test_to_module_context_manager_keeps_parameter_buffer(self, as_module):
        # #3461 leaves a Parameter registered as a buffer as it was: it comes
        # back as a buffer when the block exits
        module = nn.Linear(3, 3)
        module.register_buffer("pe", nn.Parameter(torch.zeros(3), requires_grad=False))
        with TensorDict.from_module(module).to_module(module):
            pass
        assert [name for name, _ in module.named_buffers()] == ["pe"]
        assert [name for name, _ in module.named_parameters()] == ["weight", "bias"]

    @pytest.mark.parametrize("preserve_module_state", [True, False])
    def test_to_module_vmap_restores_parameters(self, as_module, preserve_module_state):
        # #3461: leaving the block under vmap gives the module back its own
        # parameters, which still require grad
        module = nn.Linear(3, 4)
        weight, bias = module.weight, module.bias
        params = TensorDict.from_modules(
            nn.Linear(3, 4), nn.Linear(3, 4), as_module=as_module
        )

        def call(p, x):
            with p.to_module(module, preserve_module_state=preserve_module_state):
                return module(x)

        torch.vmap(call, (0, None))(params, torch.randn(3))
        assert module.weight is weight
        assert module.bias is bias
        assert module.weight.requires_grad is True
        assert module.bias.requires_grad is True

    def test_to_module_context_manager_keeps_frozen_parameter(self, as_module):
        # #3461: tensors that require grad do not unfreeze a frozen weight
        # when the block exits
        module = nn.Linear(3, 4)
        module.weight.requires_grad_(False)
        weight, bias = module.weight, module.bias
        params = TensorDict.from_module(module, as_module=as_module)
        params = params.apply(lambda p: p.detach().requires_grad_() * 1)
        with params.to_module(module):
            module(torch.randn(3)).sum().backward()
        assert module.weight is weight
        assert module.bias is bias
        assert module.weight.requires_grad is False
        assert module.bias.requires_grad is True

    def test_to_module_context_manager_parameter_source_restores(self, as_module):
        # Parameters that require grad, swapped into a frozen layer, are
        # wrapped on entry and the originals come back on exit (unchanged by #3461)
        module = nn.Linear(3, 4)
        module.weight.requires_grad_(False)
        weight, bias = module.weight, module.bias
        params = TensorDictParams(
            TensorDict.from_module(module, as_module=as_module).data.clone()
        )
        with params.to_module(module):
            assert isinstance(module.weight, nn.Parameter)
            assert module.weight.requires_grad is False
            assert module.bias is params["bias"]
        assert module.weight is weight
        assert module.bias is bias
        assert module.weight.requires_grad is False
        assert module.bias.requires_grad is True

    @pytest.mark.parametrize("source", ["from_module", "clone", "detach", "params"])
    def test_to_module_state_dict_context_manager_keeps_frozen_parameter(
        self, as_module, source
    ):
        # A use_state_dict=True block leaves a frozen weight frozen (unchanged
        # by #3461)
        module = nn.Linear(3, 4)
        module.weight.requires_grad_(False)
        params = TensorDict.from_module(module, as_module=as_module)
        if source == "clone":
            params = params.clone()
        elif source == "detach":
            params = params.detach().clone()
        elif source == "params":
            params = TensorDictParams(params.data.clone())
        with params.to_module(module, use_state_dict=True):
            pass
        assert module.weight.requires_grad is False
        assert module.bias.requires_grad is True
        assert {name for name, _ in module.named_parameters()} == {"weight", "bias"}

    def test_to_module_nested_context_manager_keeps_parameter_slots(self, as_module):
        # Leaving an inner block gives back the outer block's tensors that
        # require grad as registered parameters (unchanged by #3461)
        module = nn.Linear(3, 4)
        outer = TensorDict.from_module(module).clone()
        inner = TensorDict.from_module(module, as_module=as_module).detach().clone()
        with outer.to_module(module):
            with inner.to_module(module):
                pass
            assert module.weight is outer["weight"]
            assert module.bias is outer["bias"]
            assert {name for name, _ in module.named_parameters()} == {
                "weight",
                "bias",
            }
            assert set(module.state_dict()) == {"weight", "bias"}

    def test_to_module_context_manager_keeps_nonleaf_parameter_slot(self, as_module):
        # A tensor that requires grad, written into a parameter slot for good,
        # is still registered there after a block (unchanged by #3461)
        module = nn.Linear(3, 4)
        weight = torch.randn(4, 3, requires_grad=True) * 1
        TensorDict(weight=weight).to_module(module)
        params = TensorDict.from_module(module, as_module=as_module).detach().clone()
        with params.to_module(module):
            pass
        assert module.weight is weight
        assert module._parameters["weight"] is weight
        assert {name for name, _ in module.named_parameters()} == {"weight", "bias"}

    def test_to_module_context_manager_restores_on_error(self, as_module):
        # The module gets its original parameters back also when the body raises
        module = nn.Linear(4, 2)
        weight, bias = module.weight, module.bias
        params = TensorDict.from_module(module, as_module=as_module)
        zeros = params.detach().clone().zero_()
        with pytest.raises(ValueError, match="error in the body"):
            with zeros.to_module(module) as swap:
                assert (module.weight == 0).all()
                raise ValueError("error in the body")
        assert module.weight is weight
        assert module.bias is bias
        assert not swap._last_op_queue

    def test_to_module_context_manager_keeps_source_leaves(self, as_module):
        # The with block does not leave the nn.Parameter wrappers it builds
        # for the module in the tensordict (#3115)
        module = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4))
        module[0].bias.requires_grad_(False)
        params = TensorDict.from_module(module, as_module=as_module)
        params = params.detach().clone()
        if not as_module:
            params["0", "bias"] = nn.Parameter(params["0", "bias"])
            params["1", "weight"].requires_grad_()
            params["1", "running_mean"] = nn.Parameter(
                params["1", "running_mean"], requires_grad=False
            )
        leaves = dict(params.items(include_nested=True, leaves_only=True))
        types = {key: type(leaf) for key, leaf in leaves.items()}
        requires_grad = {key: leaf.requires_grad for key, leaf in leaves.items()}
        with params.to_module(module):
            assert isinstance(module[0].weight, nn.Parameter)
            assert module[0].bias.requires_grad is False
            assert "running_mean" in module[1]._buffers
            module(torch.randn(2, 3))
        for key, leaf in params.items(include_nested=True, leaves_only=True):
            assert leaf is leaves[key], key
            assert type(leaf) is types[key], key
            assert leaf.requires_grad is requires_grad[key], key

        # A value that the block assigns is written back, even when it views
        # the storage of the leaf it replaces
        linear = nn.Linear(4, 4)
        flat = torch.randn(4, 8)
        params = TensorDict(weight=flat[:, :4], bias=torch.zeros(4))
        with params.to_module(linear):
            linear.weight = nn.Parameter(flat[:, 4:])
        assert (params["weight"] == flat[:, 4:]).all()
        with params.to_module(linear):
            linear.weight = nn.Parameter(params["weight"].t())
        assert (params["weight"] == flat[:, 4:].t()).all()

        # The wrapper of a leaf that requires grad is written back, so the
        # gradient that lands on it is not lost
        module = nn.Module()
        module.register_buffer("scale", torch.ones(3))
        params = TensorDict(scale=nn.Parameter(torch.ones(3)))
        with params.to_module(module):
            (module.scale * 2).sum().backward()
        assert params["scale"].grad is not None

        # The parameters that a lazy module materializes in the block still
        # land in the tensordict
        lazy = nn.LazyLinear(4)
        params = TensorDict.from_module(lazy, as_module=as_module)
        with params.to_module(lazy):
            lazy(torch.randn(2, 3))
        assert params["weight"].shape == (4, 3)
        assert not isinstance(params["weight"], nn.UninitializedParameter)

    def test_to_module_context_manager_shared_submodule(self, as_module):
        # A submodule used twice gets the tensors of its first entry; the
        # with block leaves the other entry with its own tensors (#3115)
        lin = nn.Linear(3, 3)
        module = nn.Sequential(lin, nn.ReLU(), lin)
        params = TensorDict.from_module(module, as_module=as_module)
        params = params.detach().clone()
        params["0"] = params["0"].apply(lambda x: torch.full_like(x, 1.0))
        params["2"] = params["2"].apply(lambda x: torch.full_like(x, 2.0))
        if not as_module:
            params["0", "weight"] = nn.Parameter(params["0", "weight"])
            params["2", "weight"] = nn.Parameter(params["2", "weight"])
        leaves = dict(params.items(include_nested=True, leaves_only=True))
        with params.to_module(module):
            assert (lin.weight == 1).all()
            module(torch.randn(2, 3)).sum().backward()
        for key, leaf in params.items(include_nested=True, leaves_only=True):
            assert leaf is leaves[key], key
        assert (params["2"] == 2).all()
        if not as_module:
            assert params["0", "weight"].grad is not None
            assert params["2", "weight"].grad is None

        # A value that the block assigns to the submodule is written back to
        # both entries
        weight = nn.Parameter(torch.zeros(3, 3))
        with params.to_module(module):
            lin.weight = weight
        assert params["0", "weight"] is weight
        assert params["2", "weight"] is weight

    def test_to_module_context_manager_keeps_source_locked(self, as_module):
        # The exit of the block unlocks the source only to write back the
        # tensors that the block replaced, so the source keeps its lock and
        # its shared-memory state, and a sub-tensordict of a locked
        # tensordict can be the source
        module = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2))
        weight = module[0].weight
        params = TensorDict.from_module(module, as_module=as_module)
        params = params.data.clone().share_memory_()
        assert params.is_locked
        with params["0"].to_module(module[0], preserve_module_state=False):
            assert module[0].weight is params["0", "weight"]
        assert module[0].weight is weight
        with params.to_module(module, preserve_module_state=False):
            assert module[1].weight is params["1", "weight"]
        assert params.is_locked
        assert params._is_shared
        # memo=None is accepted by the public to_module
        with params.to_module(module, memo=None, preserve_module_state=False):
            assert module[1].weight is params["1", "weight"]
        assert module[0].weight is weight

    @pytest.mark.parametrize("custom_setattr", [False, True])
    def test_to_module_from_load_memmap(self, as_module, custom_setattr, tmpdir):
        class MyLinear(nn.Linear):
            def __setattr__(self, key, value):
                return super().__setattr__(key, value)

        module = MyLinear(4, 2) if custom_setattr else nn.Linear(4, 2)
        module.weight.requires_grad_(False)
        TensorDict.from_module(module, as_module=as_module).memmap(tmpdir)
        params = TensorDict.load_memmap(tmpdir)
        state_dict_keys = set(module.state_dict())

        params.to_module(module)

        assert set(module.state_dict()) == state_dict_keys
        assert type(module.weight) is nn.Parameter
        assert type(module.bias) is nn.Parameter
        assert module.weight.requires_grad is False
        assert module.bias.requires_grad is True
        # the parameters share the memory-mapped storage
        assert module.weight.data_ptr() == params["weight"].data_ptr()
        assert module.bias.data_ptr() == params["bias"].data_ptr()

    def test_to_module_keeps_parameter_when_conversion_fails(self, as_module):
        class DetachToTensor(torch.Tensor):
            # detach() returns a plain Tensor, which nn.Parameter rejects
            __torch_function__ = torch._C._disabled_torch_function_impl

        module = nn.Linear(4, 2)
        weight = module.weight
        # TensorDictParams stores a plain Tensor, so only a TensorDict keeps
        # the subclass up to to_module
        params = TensorDict(weight=torch.zeros(2, 4).as_subclass(DetachToTensor))

        with pytest.raises(RuntimeError, match="Parameter"):
            params.to_module(module)

        assert module.weight is weight
        assert set(dict(module.named_parameters())) == {"weight", "bias"}

    def test_plain_tensor_to_module_can_keep_current_behavior(self, as_module):
        module = nn.Linear(4, 2)
        params = TensorDict.from_module(module, as_module=as_module).data.detach()

        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            params.to_module(module, preserve_module_state=False)

        assert "weight" not in module.state_dict()
        assert "bias" not in module.state_dict()
        assert not isinstance(module.weight, nn.Parameter)
        assert not isinstance(module.bias, nn.Parameter)

    @pytest.mark.parametrize("preserve_module_state", [True, False])
    def test_to_module_plain_tensor_into_parameter_slot(
        self, as_module, preserve_module_state
    ):
        # #3633: what a plain tensor or a Buffer becomes in a parameter slot,
        # and what the call returns
        module = nn.Linear(3, 4)
        module.bias.requires_grad_(False)
        weight, bias = module.weight, module.bias
        params = TensorDict(weight=torch.ones(4, 3), bias=torch.ones(4))
        if as_module:
            params = TensorDictParams(params, no_convert=True)
        swap = params.to_module(
            module, return_swap=True, preserve_module_state=preserve_module_state
        )
        assert swap.get("weight") is weight
        assert swap.get("bias") is bias
        if preserve_module_state:
            assert list(module._parameters) == ["weight", "bias"]
            assert type(module.weight) is nn.Parameter
            assert type(module.bias) is nn.Parameter
            assert module.weight.requires_grad is True
            assert module.bias.requires_grad is False
            assert set(module.state_dict()) == {"weight", "bias"}
        else:
            assert list(module._parameters) == []
            assert not isinstance(module.weight, nn.Parameter)
            assert not isinstance(module.bias, nn.Parameter)
            if not as_module:
                assert module.weight is params.get("weight")
                assert module.bias is params.get("bias")
            assert set(module.state_dict()) == set()
        # the module computes with the storage of the tensordict
        assert module.weight.data_ptr() == params.get("weight").data_ptr()
        assert module.bias.data_ptr() == params.get("bias").data_ptr()
        assert not isinstance(params.get("weight"), nn.Parameter)
        swap.to_module(module, preserve_module_state=preserve_module_state)
        assert module.weight is weight
        assert module.bias is bias
        assert list(module._parameters) == ["weight", "bias"]

    def test_to_module_plain_tensor_keeps_gradient_sources(self, as_module):
        # #3633: a plain tensor that requires grad and a vmap slice are
        # registered as they are in a parameter slot: a new nn.Parameter would
        # be a new leaf, which gradients and vmap do not reach
        module = nn.Linear(3, 4)
        weight, bias = module.weight, module.bias
        source = torch.ones(4, 3, requires_grad=True)
        with TensorDict(weight=source, bias=torch.ones(4)).to_module(module):
            assert module._parameters["weight"] is source
            assert type(module._parameters["bias"]) is nn.Parameter
            assert list(module._parameters) == ["weight", "bias"]
            module(torch.ones(3)).sum().backward()
        torch.testing.assert_close(source.grad, torch.ones(4, 3))
        assert weight.grad is None
        assert module.weight is weight and module.bias is bias

        stacked = TensorDict.from_modules(
            nn.Linear(3, 4), nn.Linear(3, 4), as_module=as_module
        ).data

        def call(p, x):
            with p.to_module(module):
                assert list(module._parameters) == ["weight", "bias"]
                for value in module._parameters.values():
                    assert torch._C._functorch.is_batchedtensor(value)
                    assert not isinstance(value, nn.Parameter)
                return module(x)

        x = torch.randn(3)
        result = torch.vmap(call, (0, None))(stacked, x)
        expected = torch.stack(
            [
                torch.nn.functional.linear(x, p.get("weight"), p.get("bias"))
                for p in stacked.unbind(0)
            ]
        )
        torch.testing.assert_close(result, expected)
        assert module.weight is weight and module.bias is bias

    @pytest.mark.parametrize("preserve_module_state", [True, False])
    def test_to_module_plain_tensor_matches_general_path(
        self, as_module, preserve_module_state
    ):
        # #3633: to_module has shortcuts for a Parameter, a plain tensor and a
        # Buffer. A global registration hook turns them off, and a hook that
        # returns None changes nothing else: for every kind of slot and of
        # leaf, both ways leave the module and the tensordict in the same state
        class Subclass(torch.Tensor):
            pass

        def tagged():
            value = torch.ones(3)
            value._is_param = True
            return value

        leaves = {
            "tensor": lambda: torch.ones(3),
            "view": lambda: torch.ones(6)[::2],
            "int_tensor": lambda: torch.ones(3, dtype=torch.int64),
            "grad_leaf": lambda: torch.ones(3, requires_grad=True),
            "computed": lambda: torch.ones(3, requires_grad=True) * 2,
            "buffer": lambda: Buffer(torch.ones(3)),
            "parameter": lambda: nn.Parameter(torch.ones(3)),
            "frozen_parameter": lambda: nn.Parameter(
                torch.ones(3), requires_grad=False
            ),
            "tagged": tagged,
            "subclass": lambda: torch.ones(3).as_subclass(Subclass),
            "memmap": lambda: tensordict.MemoryMappedTensor.from_tensor(torch.ones(3)),
        }

        def make_module(slot):
            module = nn.Module()
            if slot == "parameter":
                module.w = nn.Parameter(torch.zeros(3))
            elif slot == "frozen_parameter":
                module.w = nn.Parameter(torch.zeros(3), requires_grad=False)
            elif slot == "none_parameter":
                module.register_parameter("w", None)
            elif slot == "grad_tensor_in_parameter_slot":
                module.w = nn.Parameter(torch.zeros(3))
                TensorDict(w=torch.zeros(3, requires_grad=True)).to_module(module)
            elif slot == "buffer":
                module.register_buffer("w", torch.zeros(3))
            elif slot == "attribute":
                module.w = torch.zeros(3)
            # registered after w: a swap of w moves it behind
            module.other = nn.Parameter(torch.zeros(1))
            module.register_buffer("other_buffer", torch.zeros(1))
            return module

        slots = [
            "parameter",
            "frozen_parameter",
            "none_parameter",
            "grad_tensor_in_parameter_slot",
            "buffer",
            "attribute",
        ]

        def state(module, params, value, original):
            result = []
            for store in (module._parameters, module._buffers, module.__dict__):
                if "w" not in store:
                    result.append(None)
                    continue
                current = store["w"]
                result.append(
                    (
                        [key for key in store if key in ("w", "other", "other_buffer")],
                        type(current),
                        current is value,
                        current is original,
                        current is not None
                        and (
                            current.requires_grad,
                            current.is_leaf,
                            current.data_ptr() == value.data_ptr(),
                        ),
                    )
                )
            held = params.get("w")
            result.append((type(held), held is value, held.requires_grad))
            result.append(list(module.state_dict()))
            result.append([name for name, _ in module.named_parameters()])
            result.append(len(module._forward_pre_hooks))
            return result

        def run(slot, leaf, general):
            module = make_module(slot)
            original = module.w
            params = TensorDict(w=leaves[leaf]())
            if as_module:
                params = TensorDictParams(params, no_convert=True)
            value = params.get("w")
            handle = (
                torch.nn.modules.module.register_module_parameter_registration_hook(
                    lambda module, name, value: None
                )
                if general
                else contextlib.nullcontext()
            )
            result = []
            with handle:
                try:
                    with params.to_module(
                        module, preserve_module_state=preserve_module_state
                    ):
                        result.append(state(module, params, value, original))
                    result.append(state(module, params, value, original))
                    swap = params.to_module(
                        module,
                        return_swap=True,
                        preserve_module_state=preserve_module_state,
                    )
                    result.append(state(module, params, value, original))
                    result.append(swap.get("w", None) is original)
                except Exception as err:
                    result.append((type(err), str(err)))
                    result.append(module._parameters.get("w") is original)
            return result

        completed = 0
        for slot in slots:
            for leaf in leaves:
                fast = run(slot, leaf, general=False)
                general = run(slot, leaf, general=True)
                assert fast == general, (slot, leaf)
                completed += len(fast) == 4
        # most of the zoo runs to the end: the comparison is not of errors only
        assert completed >= 50, completed

    @pytest.mark.parametrize("return_swap", [False, True])
    def test_to_module_inplace_preserves_state(self, as_module, return_swap):
        module = nn.Linear(4, 2)
        params = TensorDict.from_module(module, as_module=as_module)
        params = params.data.clone()
        params.zero_()
        state_dict_keys = set(module.state_dict())
        weight = module.weight
        bias = module.bias

        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            params.to_module(module, inplace=True, return_swap=return_swap)

        assert set(module.state_dict()) == state_dict_keys
        assert module.weight is weight
        assert module.bias is bias
        assert (module.weight == 0).all()
        assert (module.bias == 0).all()

    # gh-3369: to_module(inplace=True) with a custom __setattr__
    @pytest.mark.parametrize("return_swap", [False, True])
    def test_to_module_inplace_custom_setattr(self, as_module, return_swap):
        class MyLinear(nn.Linear):
            def __setattr__(self, key, value):
                return super().__setattr__(key, value)

        module = MyLinear(4, 2)
        weight = module.weight
        bias = module.bias
        old_weight = weight.detach().clone()
        old_bias = bias.detach().clone()
        params = TensorDict.from_module(module, as_module=as_module)
        params = params.data.clone().zero_()

        swap = params.to_module(module, inplace=True, return_swap=return_swap)

        assert module.weight is weight
        assert module.bias is bias
        assert (module.weight == 0).all()
        assert (module.bias == 0).all()
        if return_swap:
            torch.testing.assert_close(swap["weight"].detach(), old_weight)
            torch.testing.assert_close(swap["bias"].detach(), old_bias)
        else:
            assert swap is None

    # gh-3369: to_module(inplace=True) with a custom __setattr__
    def test_to_module_inplace_custom_setattr_context_manager(self, as_module):
        class MyLinear(nn.Linear):
            def __setattr__(self, key, value):
                return super().__setattr__(key, value)

        module = MyLinear(4, 2)
        weight = module.weight
        old_weight = weight.detach().clone()
        params = TensorDict.from_module(module, as_module=as_module)
        params = params.data.clone().zero_()

        with params.to_module(module, inplace=True):
            assert module.weight is weight
            assert (module.weight == 0).all()

        assert module.weight is weight
        torch.testing.assert_close(module.weight.detach(), old_weight)

    def test_preserve_module_state_with_custom_setattr(self, as_module):
        class MyLinear(nn.Linear):
            def __setattr__(self, key, value):
                return super().__setattr__(key, value)

        module = MyLinear(4, 2)
        params = TensorDict.from_module(module, as_module=as_module).data.detach()
        state_dict_keys = set(module.state_dict())

        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            params.to_module(module, preserve_module_state=True)

        assert set(module.state_dict()) == state_dict_keys
        assert isinstance(module.weight, nn.Parameter)
        assert isinstance(module.bias, nn.Parameter)

    @pytest.mark.parametrize("tagged_tensor", [False, True])
    def test_preserve_module_state_keeps_buffers(self, as_module, tagged_tensor):
        module = nn.Module()
        module.register_buffer("buffer", torch.ones(3))
        value = nn.Parameter(torch.zeros(3))
        if tagged_tensor:
            value = torch.zeros(3)
            value._is_param = True
        params = TensorDict({"buffer": value}, [])

        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            params.to_module(module, preserve_module_state=True)

        assert "buffer" in module.state_dict()
        assert "buffer" in dict(module.named_buffers())
        assert "buffer" not in dict(module.named_parameters())
        assert not isinstance(module.buffer, nn.Parameter)
        torch.testing.assert_close(module.buffer, torch.zeros(3))

    @pytest.mark.parametrize("with_hook", [False, True])
    def test_partial_swap_registration_order(self, with_hook, as_module):
        module = nn.Module()
        module.a = nn.Parameter(torch.zeros(3))
        module.b = nn.Parameter(torch.zeros(3))
        module.register_buffer("c", torch.zeros(3))
        module.register_buffer("d", torch.zeros(3))
        original, original_buffer = module.a, module.c
        replacement = nn.Parameter(torch.ones(3))
        params = TensorDict(a=replacement, c=torch.ones(3))
        if as_module:
            params = TensorDictParams(params, no_convert=True)
        seen = []

        def hook(module, name, value):
            seen.append(value)

        handle = (
            torch.nn.modules.module.register_module_parameter_registration_hook(hook)
            if with_hook
            else contextlib.nullcontext()
        )
        with handle:
            with params.to_module(module):
                assert module.a is replacement
                assert list(module._parameters) == ["b", "a"]
                assert list(module._buffers) == ["d", "c"]
                module.a.sum().backward()
        assert module.a is original and module.c is original_buffer
        torch.testing.assert_close(replacement.grad, torch.ones(3))
        if with_hook:
            assert len(seen) == 2 and seen[0] is replacement and seen[1] is original

    @pytest.mark.parametrize(
        "module_name,input_name",
        [["_module_shared", "_x"], ["_transformer", "_tuple_x"]],
    )
    @pytest.mark.parametrize("inplace", [True, False])
    def test_static(self, module_name, input_name, as_module, inplace):
        torch.manual_seed(0)
        module = getattr(self, module_name)
        x = getattr(self, input_name)
        params = TensorDict.from_module(module, as_module=as_module)
        if inplace:
            params = params.clone()
        params0 = params.clone().zero_()
        y = module(*x)
        params0.to_module(module, inplace=inplace, preserve_module_state=False)
        y0 = module(*x)
        # check identities
        for k, p1, p2 in zip(
            params0.keys(True, True),
            TensorDict.from_module(module).values(True, True),
            params0.values(True, True),
        ):
            if inplace:
                assert p1 is not p2, k
            else:
                assert p1 is p2, k
        params.to_module(module, inplace=inplace, preserve_module_state=False)
        # check identities
        for p1, p2 in zip(
            TensorDict.from_module(module).values(True, True),
            params.values(True, True),
        ):
            if inplace:
                assert p1 is not p2
            else:
                assert p1 is p2
        y1 = module(*x)
        torch.testing.assert_close(y, y1)
        assert (y0 == 0).all()
        assert (y0 != y1).all()

    @pytest.mark.parametrize(
        "module_name,input_name",
        [["_module_shared", "_x"], ["_transformer", "_tuple_x"]],
    )
    @pytest.mark.parametrize("inplace", [True, False])
    def test_cm(self, module_name, input_name, as_module, inplace):
        torch.manual_seed(0)
        module = getattr(self, module_name)
        x = getattr(self, input_name)
        params = TensorDict.from_module(module, as_module=as_module)
        params0 = params.clone().zero_()
        y = module(*x)
        with params0.to_module(module, inplace=inplace, preserve_module_state=False):
            y0 = module(*x)
            if as_module:
                # if as_module=False, params0 is not made of parameters anymore
                assert (params0 == TensorDict.from_module(module)).all()

                # check identities
                for p1, p2 in zip(
                    TensorDict.from_module(module).values(True, True),
                    params0.values(True, True),
                ):
                    if inplace:
                        assert p1 is not p2
                    else:
                        assert p1 is p2

        y1 = module(*x)
        torch.testing.assert_close(y, y1)
        assert (y0 == 0).all()
        assert (y0 != y1).all()
        assert (TensorDict.from_module(module) == params).all()

    @pytest.mark.parametrize(
        "module_name,input_name",
        [["_module_shared", "_x"], ["_transformer", "_tuple_x"]],
    )
    def test_cm_meta(self, module_name, input_name, as_module):
        torch.manual_seed(0)
        module = getattr(self, module_name)
        x = getattr(self, input_name)
        params = TensorDict.from_module(module, as_module=as_module)
        params_meta = params.detach().to("meta")
        y = module(*x)
        with params_meta.to_module(module, preserve_module_state=False):
            module_meta = copy.deepcopy(module)
        y1 = module(*x)
        with params.to_module(module_meta, preserve_module_state=False):
            y2 = module_meta(*x)
        torch.testing.assert_close(y, y1)
        torch.testing.assert_close(y, y2)
        assert (TensorDict.from_module(module) == params).all()

    def test_params_detach(self, as_module):
        class MyLinear(nn.Linear):
            def __setattr__(self, key, value):
                return super().__setattr__(key, value)

        linear = MyLinear(3, 4)
        params = TensorDict.from_module(linear, as_module=as_module)
        # this will break if the parameters are not deleted before being set
        with params.detach().to_module(linear, preserve_module_state=False):
            linear(torch.randn(3))
        assert len(list(linear.parameters())) == 2
        assert (TensorDict.from_module(linear) == params).all()


class TestAsTDM:
    @pytest.mark.parametrize("in_keys", ["c", ["c"]])
    @pytest.mark.parametrize("out_keys", ["d", ["d"]])
    def test_module(self, in_keys, out_keys):
        class A:
            @as_tensordict_module(in_keys=in_keys, out_keys=out_keys)
            def func(self, c):
                return c + 1

        a = A()
        assert a.func(TensorDict(c=0))["d"] == 1

    def test_method_instances(self):
        # Each instance runs the method with its own self, and the decorated
        # method does not keep the first instance alive.
        class A:
            def __init__(self, k):
                self.k = k

            @as_tensordict_module(in_keys="c", out_keys="d")
            def func(self, c):
                return c * self.k

        a, b = A(2), A(10)
        assert a.func(TensorDict(c=1))["d"] == 2
        assert b.func(TensorDict(c=1))["d"] == 10
        assert a.func(c=torch.tensor(1)) == 2
        assert b.func(c=torch.tensor(1)) == 10
        a_ref = weakref.ref(a)
        del a
        assert a_ref() is None

    @pytest.mark.parametrize("in_keys", ["c", ["c"]])
    @pytest.mark.parametrize("out_keys", ["d", ["d"]])
    def test_free_func(self, in_keys, out_keys):
        @as_tensordict_module(in_keys=in_keys, out_keys=out_keys)
        def func(c):
            return c + 1

        assert func(TensorDict(c=0))["d"] == 1


class InputTensorClass(TensorClass):
    """Test input TensorClass with two tensor fields."""

    a: torch.Tensor
    b: torch.Tensor


class AddDiffResult(TensorClass):
    """Test output TensorClass for add/diff operations."""

    added: torch.Tensor
    substracted: torch.Tensor


class OutputTensorClass(TensorClass):
    """Test output TensorClass with nested structure."""

    input: InputTensorClass
    result: AddDiffResult


class AddDiffModule(TensorClassModuleBase[InputTensorClass, AddDiffResult]):
    """Test module that adds and subtracts two tensors."""

    def forward(self, x: InputTensorClass) -> AddDiffResult:
        return AddDiffResult(
            added=(x.a + x.b), substracted=(x.a - x.b), batch_size=x.batch_size
        )


# String annotations are what `from __future__ import annotations` produces.
class StringAnnotationInput(TensorClass):
    """Test input TensorClass with string and optional annotations."""

    a: "torch.Tensor"
    b: "torch.Tensor"
    mask: torch.Tensor | None = None


class StringAnnotationOutput(TensorClass):
    """Test output TensorClass with string annotations for nested fields."""

    input: "StringAnnotationInput"
    result: "AddDiffResult"


class StringAnnotationModule(
    TensorClassModuleBase[StringAnnotationInput, StringAnnotationOutput]
):
    """Test module whose input and output TensorClasses use string annotations."""

    def forward(self, x: StringAnnotationInput) -> StringAnnotationOutput:
        result = AddDiffResult(
            added=x.a + x.b, substracted=x.a - x.b, batch_size=x.batch_size
        )
        return StringAnnotationOutput(input=x, result=result, batch_size=x.batch_size)


class TestTensorClassModule(TensorClassModuleBase[InputTensorClass, OutputTensorClass]):
    """Test module with nested TensorClass output."""

    def __init__(self) -> None:
        super().__init__()
        self.add_diff = AddDiffModule()

    def forward(self, x: InputTensorClass) -> OutputTensorClass:
        return OutputTensorClass(
            input=x, result=self.add_diff(x), batch_size=x.batch_size
        )


class NestedInputModule(TensorClassModuleBase[OutputTensorClass, AddDiffResult]):
    """Test module that reads the fields of a nested TensorClass input."""

    def forward(self, x: OutputTensorClass) -> AddDiffResult:
        return AddDiffResult(
            added=x.input.a + x.result.added,
            substracted=x.input.b - x.result.substracted,
            batch_size=x.batch_size,
        )


class TestTensorClassModuleForward:
    """Tests for TensorClassModule forward pass."""

    def test_forward(self) -> None:
        """Test basic forward pass with TensorClass input."""
        module = TestTensorClassModule()
        value = InputTensorClass(a=10, b=5, batch_size=[])
        output = module.forward(value)
        assert isinstance(output, OutputTensorClass)
        assert output.result.added == 15
        assert output.result.substracted == 5

    def test_td_forward(self) -> None:
        """Test forward pass with TensorDict input via wrapper."""
        td_module = TestTensorClassModule().as_td_module()
        value = InputTensorClass(a=10, b=5, batch_size=[])
        td_output = td_module(value.to_tensordict())
        assert td_output["result", "added"] == 15
        assert td_output["result", "substracted"] == 5

    def test_td_forward_nested_input(self) -> None:
        """Test that the wrapper passes nested inputs to forward as TensorClasses."""
        td_module = NestedInputModule().as_td_module()
        value = TestTensorClassModule()(InputTensorClass(a=10, b=5, batch_size=[]))
        td_output = td_module(value.to_tensordict())
        assert td_output["added"] == 25
        assert td_output["substracted"] == 0

    @pytest.mark.parametrize("training", [True, False])
    def test_wrapper_training_mode(self, training: bool) -> None:
        """Test that the wrapper starts in the training mode of the module."""
        module = TestTensorClassModule().train(training)
        td_module = module.as_td_module()
        assert td_module.training is training
        assert module.training is training
        td_module = td_module.select_out_keys(("result", "added"))
        assert td_module.training is training

    def test_wrapper_keys(self) -> None:
        """Test that wrapper correctly extracts in_keys and out_keys."""
        module = TestTensorClassModule()
        td_module = module.as_td_module()
        assert set(td_module.in_keys) == {"a", "b"}
        assert set(td_module.out_keys) == {
            ("input", "a"),
            ("input", "b"),
            ("result", "added"),
            ("result", "substracted"),
        }

    def test_wrapper_keys_from_string_and_optional_annotations(self) -> None:
        """Test that wrapper keys are read from string and optional annotations."""
        td_module = StringAnnotationModule().as_td_module()
        assert set(td_module.in_keys) == {"a", "b", "mask"}
        assert set(td_module.out_keys) == {
            ("input", "a"),
            ("input", "b"),
            ("input", "mask"),
            ("result", "added"),
            ("result", "substracted"),
        }
        value = StringAnnotationInput(a=10, b=5, batch_size=[])
        td_output = td_module(value.to_tensordict())
        assert td_output["result", "added"] == 15
        assert td_output["result", "substracted"] == 5

    def test_td_forward_extra_keys(self) -> None:
        """Test that the wrapper ignores the entries that are not input fields."""
        td_module = TestTensorClassModule().as_td_module()
        td = TensorDict(a=10, b=5, other=0)
        td_output = td_module(td)
        assert td_output["result", "added"] == 15
        assert td_output["result", "substracted"] == 5
        assert set(td_output["input"].keys()) == {"a", "b"}
        assert set(td.keys()) == {"a", "b", "other"}

    def test_td_forward_in_sequence(self) -> None:
        """Test that the wrapper runs after another module in a TensorDictSequential."""
        seq = TensorDictSequential(
            TensorDictModule(lambda a: a + 1, in_keys=["a"], out_keys=["c"]),
            TestTensorClassModule().as_td_module(),
        )
        td_output = seq(TensorDict(a=10, b=5))
        assert td_output["result", "added"] == 15
        assert td_output["result", "substracted"] == 5
        assert set(td_output["input"].keys()) == {"a", "b"}

    def test_td_forward_tensordict_out(self) -> None:
        """Test that the wrapper writes into tensordict_out and takes no other argument (#2979)."""
        td_module = TestTensorClassModule().as_td_module()
        td = TensorDict(a=10, b=5)
        out = TensorDict()
        assert td_module(td, tensordict_out=out) is out
        assert out["result", "added"] == 15
        assert set(out.keys(True, True)) == set(td_module(td).keys(True, True))
        for args, kwargs in [((1,), {}), ((TensorDict(),), {}), ((), {"foo": 3})]:
            with pytest.raises(TypeError, match="forward()"):
                td_module(td, *args, **kwargs)
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            assert td_module(td)["result", "added"] == 15
            assert td_module(a=10, b=5)[0] == 10

    def test_td_forward_nested_input_extra_keys(self) -> None:
        """Test that the wrapper ignores the entries next to nested input fields."""
        value = TestTensorClassModule()(InputTensorClass(a=10, b=5, batch_size=[]))
        td = value.to_tensordict()
        td["other"] = torch.zeros(())
        td_output = NestedInputModule().as_td_module()(td)
        assert td_output["added"] == 25
        assert td_output["substracted"] == 0


@pytest.mark.skipif(not _has_onnx, reason="ONNX is not available")
class TestONNXExport:
    """Tests for ONNX export functionality."""

    def test_onnx_export_module(self, tmp_path: pathlib.Path) -> None:
        """Test ONNX export of TensorClassModule."""
        tc_module = TestTensorClassModule()
        tc_module.eval()
        tc_input = InputTensorClass(
            a=torch.tensor([10.0], dtype=torch.float),
            b=torch.tensor([5.0], dtype=torch.float),
            batch_size=[1],
        )
        torch_input = tc_input.to_tensordict().to_dict()

        td_module = tc_module.as_td_module().select_out_keys(
            ("result", "added"), ("result", "substracted")
        )
        output_names = [
            v if isinstance(v, str) else "_".join(v) for v in td_module.out_keys
        ]

        onnx_program = torch.onnx.export(
            model=td_module, kwargs=torch_input, output_names=output_names, dynamo=True
        )

        path = tmp_path / "file.onnx"
        onnx_program.save(str(path))

        import onnxruntime

        ort_session = onnxruntime.InferenceSession(
            path, providers=["CPUExecutionProvider"]
        )

        def to_numpy(tensor):
            return (
                tensor.detach().cpu().numpy()
                if tensor.requires_grad
                else tensor.cpu().numpy()
            )

        output_names = [output.name for output in ort_session.get_outputs()]

        onnxruntime_input = {k: to_numpy(v) for k, v in torch_input.items()}

        onnxruntime_outputs = ort_session.run(None, onnxruntime_input)
        onnxruntime_output_dict = dict(zip(output_names, onnxruntime_outputs))

        tc_outputs = tc_module(tc_input)

        torch.testing.assert_close(
            torch.as_tensor(onnxruntime_output_dict["result_added"]),
            tc_outputs.result.added,
        )
        torch.testing.assert_close(
            torch.as_tensor(onnxruntime_output_dict["result_substracted"]),
            tc_outputs.result.substracted,
        )


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_non_tensorclass_conversion_error(self) -> None:
        """Test that conversion to TensorDictModule fails for non-TensorClass types."""

        class BadModule(TensorClassModuleBase[torch.Tensor, torch.Tensor]):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + 1

        module = BadModule()
        with pytest.raises(
            ValueError,
            match="Only TensorClassModuleBase implementations with both input and output type as TensorClass",
        ):
            module.as_td_module()

    @pytest.mark.parametrize("subscript", ["none", "typevars"])
    def test_missing_type_arguments_conversion_error(self, subscript) -> None:
        """Test that conversion fails with a ValueError when the types are not set."""
        if subscript == "none":
            base = TensorClassModuleBase
        else:
            base = TensorClassModuleBase[InputClass, OutputClass]

        class UnsetModule(base):
            def forward(self, x):
                return x

        module = UnsetModule()
        with pytest.raises(ValueError, match="input/output types not set"):
            module.as_td_module()

    def test_field_named_fields(self) -> None:
        """Test that a field named ``fields`` is read as a key."""

        class FieldsInput(TensorClass):
            fields: torch.Tensor

        class FieldsModule(TensorClassModuleBase[FieldsInput, AddDiffResult]):
            def forward(self, x: FieldsInput) -> AddDiffResult:
                return AddDiffResult(
                    added=x.fields + 1, substracted=x.fields - 1, batch_size=[]
                )

        td_module = FieldsModule().as_td_module()
        assert td_module.in_keys == ["fields"]
        assert td_module(TensorDict(fields=torch.ones(())))["added"] == 2

    def test_batch_size_preservation(self) -> None:
        """Test that batch size is correctly preserved through forward pass."""
        module = AddDiffModule()
        batch_sizes = [[], [3], [2, 3], [1, 2, 3]]

        for batch_size in batch_sizes:
            if batch_size:
                input_tc = InputTensorClass(
                    a=torch.randn(*batch_size),
                    b=torch.randn(*batch_size),
                    batch_size=batch_size,
                )
            else:
                input_tc = InputTensorClass(
                    a=torch.randn(()),
                    b=torch.randn(()),
                    batch_size=batch_size,
                )
            output = module(input_tc)
            assert output.batch_size == torch.Size(batch_size)
            assert output.added.shape == torch.Size(batch_size)
            assert output.substracted.shape == torch.Size(batch_size)


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
