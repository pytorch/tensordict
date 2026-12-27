# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""``Packed`` entries, checked against the list of samples that a batch stands for.

An operation that selects, moves or joins elements runs twice: on the batch, and
on a tensor ``ids`` of the same batch size that numbers the samples. The result
must hold, element for element, the samples whose numbers the tensor then holds
(:func:`_assert_batch`). An operation on the values runs on the batch and on
each sample alone, where a plain tensordict takes the place of the ``Packed``
entry (:func:`_plain`).

Neither check indexes a ``Packed``: :func:`_flat` reads the rows and the counts,
and fails if they do not fit together.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import copy
import dataclasses
import functools
import importlib.util
import inspect
import itertools
import operator
import os
import pickle
import random
import re
import subprocess
import sys
import textwrap
import threading
import types
import warnings

import numpy as np
import pytest
import tensordict
import tensordict._td as td_module
import tensordict.base as td_base
import torch
from tensordict import (
    is_leaf_nontensor,
    is_tensor_collection,
    lazy_stack,
    LazyStackedTensorDict,
    MemoryMappedTensor,
    NonTensorData,
    Packed,
    PersistentTensorDict,
    TensorClass,
    TensorDict,
    TypedTensorDict,
    UnbatchedTensor,
)
from tensordict._packed import _Segments
from tensordict.base import _TD_HANDLED_FUNCTIONS, TensorDictBase
from tensordict.nn import (
    CompositeDistribution,
    ProbabilisticTensorDictModule,
    TensorDictModule,
    TensorDictParams,
)
from tensordict.utils import is_non_tensor
from torch import multiprocessing as mp, Tensor
from torch._dynamo.testing import CompileCounterWithBackend
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.autograd import gradcheck, gradgradcheck
from torch.utils import _pytree as pytree
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.data import DataLoader

_has_h5py = importlib.util.find_spec("h5py", None) is not None

pytestmark = [
    pytest.mark.filterwarnings("error"),
    pytest.mark.filterwarnings(
        "ignore:There is a performance drop because we have not yet implemented the batching rule"
    ),
    pytest.mark.filterwarnings("ignore:A destination should be provided"),
    # torch 2.11 imports its own deprecated code when it resets Dynamo on a GPU
    pytest.mark.filterwarnings("ignore:`torch.jit.script_method` is deprecated"),
    pytest.mark.filterwarnings("ignore:This DataLoader will create"),
    # a strict export names the line that sets base._PACKED
    pytest.mark.filterwarnings("ignore:While compiling, we found certain side effect"),
]

# What an operation that has no right result may raise
_ERRORS = (
    AttributeError,
    IndexError,
    KeyError,
    NotImplementedError,
    RuntimeError,
    TypeError,
    ValueError,
)

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is not available"
)


class Atoms(TensorClass):
    pos: Tensor  # [*batch, 3]
    kind: Tensor  # [*batch], integers
    fixed: Tensor  # [*batch], booleans


class Bonds(TensorClass):
    ends: Tensor  # [*batch, 2], atom numbers within the crystal


class Crystal(TensorClass):
    cell: Tensor  # [*batch, 3, 3]
    atoms: Packed[Atoms]
    bonds: Packed[Bonds]
    energy: Tensor  # [*batch]


class Residues(TensorClass):
    atoms: Packed[Atoms]
    charge: Tensor  # [*batch]


class Checked(TensorClass):
    atoms: Packed
    energy: Tensor  # [*batch]

    def __post_init__(self):
        assert self.atoms.batch_size == self.batch_size


class Protein(TensorClass):
    residues: Packed[Residues]
    energy: Tensor  # [*batch]


class Readings(TensorClass):
    values: Tensor  # each field hides the method of its name
    maximum: Tensor
    size: Tensor


class Shadow(TensorClass["shadow"]):  # allows a field with any name
    copy: Tensor
    split: Tensor
    clone: Tensor
    get: Tensor
    keys: Tensor
    update: Tensor
    where: Tensor
    empty: Tensor
    contiguous: Tensor
    to_tensordict: Tensor
    masked_fill_: Tensor
    is_locked: Tensor


# The numbers of atoms and bonds of the samples: two samples have as many atoms,
# two as many bonds, and some have none.
SIZES = ((3, 2), (5, 0), (0, 4), (2, 1), (3, 4), (1, 3))
SHAPES = ((6,), (2, 3), (3, 1, 2))
KINDS = ("tensorclass", "tensordict", "mixed", "nested", "row_dims", "proteins")


def _atoms(n, *row_dims):
    return Atoms(
        pos=torch.randn(n, *row_dims, 3),
        kind=torch.randint(0, 10**6, (n, *row_dims)),
        fixed=torch.rand(n, *row_dims) < 0.5,
        batch_size=[n, *row_dims],
    )


def _bonds(n, m):
    return Bonds(ends=torch.randint(0, max(n, 1), (m, 2)), batch_size=[m])


def _sample(kind, n, m):
    """One sample with ``n`` atoms and ``m`` bonds, of batch size ``[]``."""
    cell, energy = torch.randn(3, 3), torch.randn(())
    if kind == "tensorclass":
        return Crystal(
            cell=cell,
            atoms=Packed(_atoms(n)),
            bonds=Packed(_bonds(n, m)),
            energy=energy,
            batch_size=[],
        )
    if kind == "proteins":
        residues = Residues(
            atoms=Packed(_atoms(n * m), counts=[n] * m),
            charge=torch.randn(m),
            batch_size=[m],
        )
        return Protein(residues=Packed(residues), energy=energy, batch_size=[])
    if kind == "mixed":
        atoms, bonds = _atoms(n), _bonds(n, m)
    else:
        row_dims = (2,) if kind == "row_dims" else ()
        atoms = _atoms(n, *row_dims).to_tensordict()
        bonds = _bonds(n, m).to_tensordict()
    entries = {"atoms": Packed(atoms), "bonds": Packed(bonds)}
    if kind == "nested":
        entries = {"system": TensorDict({"inner": TensorDict(entries)})}
    return TensorDict({"cell": cell, **entries, "energy": energy})


def _samples(kind="tensorclass", sizes=SIZES):
    return [_sample(kind, n, m) for n, m in sizes]


def _batch(samples, shape=(-1,)):
    batch = torch.stack(samples)
    return batch if shape == (-1,) else batch.reshape(shape)


def _dense(value):
    """``value``, or its dense copy if it is a lazy stack, which does not join the rows of its entries."""
    lazy = getattr(value, "_tensordict", value)
    return value.contiguous() if isinstance(lazy, LazyStackedTensorDict) else value


def _under(key, entries):
    return {(key, *k): v for k, v in entries.items()}


def _flat(value, ndim=None):
    """The tensors of ``value`` with its first ``ndim`` dims as one, by key.

    The elements are in row-major order, so those of a batch are those of its
    samples, one after the other. Fails if the counts of a ``Packed`` entry do
    not describe its rows.
    """
    if ndim is None:
        ndim = value.batch_dims
    value = _dense(value)
    if isinstance(value, Packed):
        counts, rows = value.counts, value.rows
        assert counts.shape == value.batch_size
        flat = counts.reshape(-1).tolist()
        assert min(flat, default=0) >= 0
        assert sum(flat) == rows.batch_size[0]
        assert value.offsets.tolist() == [0, *itertools.accumulate(flat)]
        assert value.batch_index.tolist() == [
            i for i, count in enumerate(flat) for _ in range(count)
        ]
        for x in (counts, value.offsets, value.batch_index):
            assert x.dtype == torch.int64
        return {("counts",): _flat_dims(counts, ndim), **_under("rows", _flat(rows, 1))}
    if is_tensor_collection(value) and not is_non_tensor(value):
        out = {}
        for key, entry in value.items():
            # "rows" outside a Packed: those of a sample that _plain gives
            out.update(_under(key, _flat(entry, 1 if key == "rows" else ndim)))
        return out
    if not isinstance(value, Tensor):
        # Non-tensor data, as a number
        value = torch.tensor(hash(str(value.data))).expand(value.batch_size)
    return {(): _flat_dims(value, ndim)}


def _flat_dims(x, ndim):
    return x.detach().flatten(0, ndim - 1) if ndim else x.detach()[None]


def _assert_flat(got, flats, like=None):
    """Asserts that ``got`` holds the elements ``flats``, one after the other."""
    like = flats[0] if flats else like
    assert got.keys() == like.keys()
    for key, value in got.items():
        want = torch.cat([f[key] for f in flats]) if flats else like[key][:0]
        assert value.dtype == want.dtype, key
        if not torch.equal(value, want):
            torch.testing.assert_close(value, want, equal_nan=True, msg=str(key))


def _classes(td):
    return {
        key: type(value) for key, value in td.items(True) if is_tensor_collection(value)
    }


def _assert_batch(batch, samples, ids=None):
    """Asserts that ``batch`` holds ``samples[i]`` where the tensor ``ids`` holds ``i``."""
    if ids is None:
        ids = torch.arange(len(samples))
    assert batch.batch_size == ids.shape
    flats = [_flat(sample) for sample in samples]
    _assert_flat(_flat(batch), [flats[i] for i in ids.reshape(-1).tolist()], flats[0])
    assert type(batch) is type(samples[0])
    assert _classes(batch) == _classes(samples[0])


def _plain(value):
    """A sample as plain tensordicts, which know nothing of ``Packed``."""
    if isinstance(value, Packed):
        return TensorDict({"rows": _plain(value.rows)})
    if is_tensor_collection(value):
        nested = any(isinstance(entry, Packed) for entry in value.values())
        return TensorDict(
            {key: _plain(entry) for key, entry in value.items()},
            batch_size=[] if nested else value.batch_size,
        )
    return value.clone()


def _assert_values(batch, results, samples):
    """Asserts that ``batch`` holds ``results``, what an operation gave for the plain ``samples``."""
    got = _flat(batch)
    counts = {key: got.pop(key) for key in list(got) if key[-1] == "counts"}
    _assert_flat(got, [_flat(result) for result in results])
    for key, value in counts.items():
        assert value.equal(torch.cat([_flat(sample)[key] for sample in samples])), key
    assert {key[:-1] for key in counts} == {
        key[:i] for key in got for i, k in enumerate(key) if k == "rows"
    }


def _entry(td, name="atoms"):
    """The ``Packed`` entry ``name`` of ``td``, or the residues of a protein."""
    if "system" in td.keys():
        td = td["system", "inner"]
    return td.get("residues" if "residues" in td.keys() else name)


def _pos(td):
    """The positions of all atoms, however deep they are."""
    rows = _entry(td).rows
    while "pos" not in rows.keys():
        rows = _entry(rows).rows
    return rows.get("pos")


def _reordered(batch):
    """A batch with as many rows as ``batch``, and other counts."""
    return batch.reshape(-1).flip(0).reshape(batch.shape)


def _filled(sample, value):
    """The tensors of ``sample``, all equal to ``value``."""
    return {
        key: x if key[-1] == "counts" else torch.full_like(x, value)
        for key, x in _flat(sample).items()
    }


def _check_operation(op, samples, shape):
    """Compares ``op`` on a batch, and on its ``Packed`` entry, with ``op`` on the numbers of the samples."""
    batch, ids = _batch(samples, shape), torch.arange(len(samples)).reshape(shape)
    want = op(ids)
    many = not isinstance(want, Tensor)
    for td, members in (
        (batch, samples),
        (_entry(batch), [_entry(sample) for sample in samples]),
    ):
        got = op(td)
        assert not many or len(got) == len(want)
        for part, numbers in zip(got, want) if many else [(got, want)]:
            _assert_batch(part, members, numbers)
    _assert_batch(batch, samples, ids)


class _Calls(TorchDispatchMode):
    """Records the names of the torch operations that run."""

    def __init__(self):
        super().__init__()
        self.names = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.names.append(func.overloadpacket.__name__)
        return func(*args, **(kwargs or {}))


def _storage(x):
    return x.untyped_storage().data_ptr()


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


@pytest.fixture(params=KINDS)
def kind(request):
    return request.param


@pytest.fixture
def batch():
    # one object for all the threads of a test: clone it to write
    return _batch(_samples("tensordict"))


def _params(table):
    return pytest.mark.parametrize(
        "op", [pytest.param(op, id=name) for name, op in table.items()]
    )


_MASK = torch.tensor([True, False, True, True, False, True])
_ALL = slice(None)
_REPEATS = torch.tensor([1, 0, 2, 0, 0, 3])

_INDEX = {
    (6,): [
        0, -1, torch.tensor(2), _ALL, slice(1, 4), slice(-2, None), slice(4, 100), slice(3, 3),
        slice(None, None, 2), [4, 0, 4], [-1, 2], torch.tensor([4, 0, 4, 4]), torch.tensor([-1, 1]),
        torch.tensor([3], dtype=torch.int32), torch.tensor([], dtype=torch.int64),
        torch.tensor([[1, 2], [0, 1]]), _MASK, _MASK & False, _MASK.tolist(), range(1, 5, 2), None,
        True, False, Ellipsis, (Ellipsis, 3), (3, Ellipsis), (slice(1, 5),), (None, slice(1, 3)),
        (slice(1, 3), None), (None, torch.tensor([5, 1])), (_MASK, None),
    ],
    (2, 3): [
        1, slice(1, None), torch.tensor([1, 0, 1]), torch.tensor([False, True]), _MASK.reshape(2, 3),
        (1, 2), (0, -1), (0, slice(1, 3)), (_ALL, 1), (_ALL, slice(0, 2)), (_ALL, slice(None, None, 2)),
        (_ALL, torch.tensor([2, 0])), (_ALL, torch.tensor([True, False, True])),
        (torch.tensor([1, 0]), torch.tensor([2, 0])), (torch.tensor([[1], [0]]), torch.tensor([2, 0])),
        (1, [2, 0]), (Ellipsis, 0), (Ellipsis, torch.tensor([0, 0])), (None, 1), (_ALL, None, 1),
        (0, None, slice(1, None)),
    ],
    (3, 1, 2): [
        2, (_ALL, 0), (Ellipsis, 1), (1, 0, 1), (slice(1, 3), Ellipsis, 0),
        (torch.tensor([2, 0]), _ALL, torch.tensor([1, 0])), (torch.tensor([2, 0]), 0),
        (_ALL, 0, torch.tensor([1, 1, 0])), (_MASK.reshape(3, 1, 2),), (_MASK[:3].reshape(3, 1), 1),
        (0, None, Ellipsis),
    ],
}  # fmt: skip

# Operations with the same signature on a tensor and on a tensordict
_OPERATIONS = {
    (6,): {
        "view": lambda x: x.view(2, 3),
        "unflatten": lambda x: x.unflatten(0, (3, 2)),
        "expand": lambda x: x.expand(2, 6),
        "flip": lambda x: torch.flip(x, [0]),
        "roll": lambda x: x.roll(2, 0),
        "tile": lambda x: torch.tile(x, (2, 2)),
        "repeat": lambda x: x.repeat(2),
        "repeat_interleave": lambda x: x.repeat_interleave(_REPEATS, dim=0),
        "narrow": lambda x: x.narrow(0, 2, 3),
        "gather": lambda x: x.gather(0, torch.tensor([5, 0, 0])),
        "masked_select": lambda x: x.masked_select(_MASK),
        "broadcast_to": lambda x: torch.broadcast_to(x, (2, 6)),
        "cat": lambda x: torch.cat([x, x[:2]]),
        "cat_empty": lambda x: torch.cat([x[:0], x, x[:0]]),
        "stack": lambda x: torch.stack([x, x.flip(0)]),
        "stack_empty": lambda x: torch.stack([x[:0], x[:0]]),
        "split": lambda x: x.split([1, 0, 5]),
        "tensor_split": lambda x: torch.tensor_split(x, (1, 1, 4)),
        "iteration": list,
    },
    (2, 3): {
        "flatten": lambda x: x.flatten(0, 1),
        "transpose": lambda x: x.transpose(-1, 0),
        "movedim": lambda x: x.movedim(0, 1),
        "permute": lambda x: x.permute(1, 0),
        "unsqueeze": lambda x: x.unsqueeze(1),
        "expand": lambda x: x.unsqueeze(1).expand(2, 4, 3),
        "flip": lambda x: x.flip((0, 1)),
        "roll": lambda x: x.roll((1, 1), (0, 1)),
        "rot90": lambda x: torch.rot90(x, 3, (0, 1)),
        "repeat": lambda x: x.repeat(1, 2),
        "repeat_interleave": lambda x: x.repeat_interleave(2, dim=1),
        "gather": lambda x: x.gather(1, torch.tensor([[2, 2], [0, 1]])),
        "masked_select": lambda x: x.masked_select(_MASK.reshape(2, 3)),
        "cat": lambda x: torch.cat([x, x[:1]]),
        "cat_dim": lambda x: torch.cat([x[:, 1:], x], -1),
        "stack": lambda x: torch.stack([x, x.flip(0)], -2),
        "split": lambda x: x.split(2, -1),
        "chunk": lambda x: x.chunk(2, 1),
        "tensor_split": lambda x: x.tensor_split(2, 1),
        "unbind": lambda x: x.unbind(1),
    },
    (3, 1, 2): {
        "squeeze": lambda x: x.squeeze(1),
        "squeeze_all": lambda x: x.squeeze(),
        "permute": lambda x: x.permute(-1, -3, -2),
        "expand": lambda x: x.expand(-1, 2, -1),
        "flip": lambda x: x.flip((0, 2)),
        "cat_dim": lambda x: torch.cat([x, x.flip(0)], 1),
        "stack_last": lambda x: torch.stack([x, x.flip(2)], 3),
        "split_last": lambda x: x.split(1, 2),
    },
}


class TestAPI:
    @pytest.mark.parametrize("counts", [None, torch.tensor(3)], ids=str)
    def test_sample(self, counts):
        atoms = _atoms(3)
        packed = Packed(atoms, counts=counts)
        assert packed.rows is atoms
        assert packed.batch_size == packed.counts.shape == ()
        assert packed.counts == 3
        assert packed.offsets.tolist() == [0, 3]
        assert packed.batch_index.tolist() == [0, 0, 0]
        assert packed.counts.dtype == packed.offsets.dtype == torch.int64
        x = torch.randn(3)
        assert packed.per_row(x).equal(x.expand(3, 3))
        assert packed.per_row(x[0]).equal(x[0].expand(3))
        index = torch.tensor([[0, 2]] * 3)
        assert packed.global_index(index, packed).equal(index)

    @pytest.mark.parametrize(
        "counts",
        [
            [3, 0, 2, 1],
            ((3, 0), (2, 1)),
            [[[3], [0]], [[2], [1]]],
            torch.tensor([[3, 0], [2, 1]], dtype=torch.int32),
            torch.tensor([3, 0, 2, 1], dtype=torch.uint8),
        ],
        ids=str,
    )
    def test_counts(self, counts):
        packed = Packed(_atoms(6), counts=counts)
        shape = torch.as_tensor(counts).shape
        assert packed.batch_size == shape
        assert packed.counts.equal(torch.tensor([3, 0, 2, 1]).reshape(shape))
        assert packed.offsets.tolist() == [0, 3, 3, 5, 6]
        assert packed.batch_index.tolist() == [0, 0, 0, 2, 2, 3]
        for x in (packed.counts, packed.offsets, packed.batch_index):
            assert x.dtype == torch.int64

    @pytest.mark.parametrize("counts", [[], torch.zeros(0, 3, dtype=torch.int64)])
    def test_no_samples(self, counts):
        packed = Packed(_atoms(0), counts=counts)
        assert packed.batch_size == torch.as_tensor(counts).shape
        assert packed.offsets.tolist() == [0]
        assert packed.batch_index.shape == (0,)
        assert packed.counts.dtype == torch.int64

    @pytest.mark.parametrize(
        "counts,error,match",
        [
            ([3], ValueError, "add up"),
            ([3, 4], ValueError, "add up"),
            ([[1, 1], [1, 1]], ValueError, "add up"),
            ([], ValueError, "add up"),
            (5, ValueError, "add up"),
            (torch.tensor([7, 0]), ValueError, "add up"),
            ([7, -1], ValueError, "negative"),
            ([5.5, 0.5], (TypeError, ValueError), None),
            (torch.tensor([3.0, 3.0]), (TypeError, ValueError), None),
            ([True] * 6, TypeError, "integers"),
            (torch.ones(6, dtype=torch.bool), TypeError, "integers"),
        ],
        ids=str,
    )
    def test_wrong_counts(self, counts, error, match):
        with pytest.raises(error, match=match):
            Packed(_atoms(6), counts=counts)

    @pytest.mark.parametrize("rows", [torch.zeros(3, 2), [1, 2], {"a": 1}, None])
    def test_wrong_rows(self, rows):
        with pytest.raises(TypeError, match="TensorDict"):
            Packed(rows)

    def test_subclass(self):
        # its operations would return a Packed
        with pytest.raises(TypeError, match="tensorclass that holds the entry"):

            class Own(Packed):
                pass

    def test_wrong_calls(self):
        with pytest.raises(TypeError):
            Packed(_atoms(3), [1, 2])
        with pytest.raises(ValueError, match=r"batch_size=\[n\]"):
            Packed(TensorDict(a=torch.zeros(3)))

    @pytest.mark.parametrize("fields", [{}, {"a": torch.zeros(3, 0)}], ids=str)
    def test_rows_without_values(self, fields):
        packed = Packed(TensorDict(fields, batch_size=[3]), counts=[1, 2])
        assert packed[1].rows.batch_size == (2,)
        assert torch.cat([packed, packed]).counts.tolist() == [1, 2, 1, 2]
        assert packed[torch.tensor([1, 1])].rows.batch_size == (4,)

    def test_a_sample_makes_no_tensor(self):
        rows = TensorDict(x=torch.zeros(3), batch_size=[3])
        with _Calls() as calls:
            packed = Packed(rows)
            pickle.dumps(packed._segments)
            assert packed.batch_size == ()
        assert not calls.names

    def test_one_read_per_selection(self):
        # On a GPU, each number that the host reads waits for all the work before
        batch = _batch(_samples("tensordict"))
        for index in (torch.tensor([4, 0]), torch.tensor([[1], [2]])):
            with _Calls() as calls:
                batch[index]
            entries = 2  # atoms and bonds
            assert calls.names.count("_local_scalar_dense") == entries

    def test_counts_are_copied(self):
        counts = torch.tensor([1, 2])
        packed = Packed(TensorDict(x=torch.zeros(3), batch_size=[3]), counts=counts)
        counts.fill_(9)
        assert packed.counts.tolist() == [1, 2]
        assert packed.offsets.tolist() == [0, 1, 3]

    def test_properties_are_copies(self, batch):
        # The entry computes them once, and shares them with its copies and views
        batch = batch.clone()
        want = _flat(batch)
        for td in (batch, batch.clone(), batch[:], batch + 1, batch.unsqueeze(0)):
            for name in ("counts", "offsets", "batch_index"):
                getattr(td["atoms"], name).add_(1)
        _assert_flat(_flat(batch), [want])
        _assert_flat(_flat(batch[1:4].reshape(3, 1)), [_flat(batch[1:4])])

    def test_from_tensordict(self):
        # The annotation Packed[Atoms] gives the class of the rows
        class Optionals(TensorClass):
            residues: Packed[Residues] | None
            more: Packed[Residues] | None
            plain: Packed[TensorDict]

        for kind in ("tensorclass", "proteins"):
            samples = _samples(kind)
            for td in (_batch(samples).to_tensordict(), _batch(samples)._tensordict):
                for lock in (False, True):
                    td = td.lock_() if lock else td
                    before = _classes(td)
                    out = type(samples[0]).from_tensordict(td)
                    _assert_batch(out, samples)
                    assert out.is_locked == lock and _classes(td) == before
        residues = _batch(_samples("proteins")).residues.to_tensordict()
        other = Packed(residues.rows.select("charge"), counts=residues.counts)
        td = TensorDict(residues=residues, plain=other, batch_size=[6])
        out = Optionals.from_tensordict(td)
        assert type(out.residues.rows) is Residues and out.more is None
        assert type(out.residues.rows.atoms.rows) is Atoms
        assert type(out.plain.rows) is TensorDict
        # rows with fields that the class does not declare stay a tensordict
        residues.rows["new"] = residues.rows["charge"]
        assert type(Optionals.from_tensordict(td).residues.rows) is TensorDict

    def test_public_names(self):
        names = {n for n in dir(Packed) if not n.startswith("_")}
        assert names - set(dir(TensorDictBase)) == {
            "rows",
            "counts",
            "offsets",
            "batch_index",
            "per_row",
            "segment_reduce",
            "global_index",
        }
        assert "Packed" in tensordict.__all__
        assert "experimental" in Packed.__doc__
        assert re.search(r"\.pack\b", Packed.__doc__)
        assert "Packed" in TensorDictBase.pack.__doc__

    def test_entry(self, kind):
        batch = _batch(_samples(kind))
        entry = _entry(batch)
        assert type(entry) is Packed
        assert isinstance(entry, TensorDictBase)
        assert entry.batch_size == batch.batch_size == (6,)
        assert len(entry) == 6
        for value in (batch, entry, batch[0], batch[:0], batch.reshape(2, 3)):
            assert "Packed" in repr(value)

    @pytest.mark.parametrize("shape", SHAPES, ids=str)
    def test_per_row(self, shape):
        atoms = _batch(_samples(), shape).atoms
        for extra in ((), (2,), (0,), (3, 3)):
            x = torch.randn(*shape, *extra)
            want = x.reshape(6, *extra)[atoms.batch_index]
            assert atoms.per_row(x).equal(want)
            assert atoms.per_row(x > 0).equal(want > 0)

    @pytest.mark.parametrize("wrong", [(), (5,), (1,), (3, 2), (6,), (2,), (2, 1)])
    def test_per_row_of_another_shape(self, wrong):
        with pytest.raises(ValueError):
            _batch(_samples(), (2, 3)).atoms.per_row(torch.zeros(wrong))

    @pytest.mark.parametrize("shape", SHAPES, ids=str)
    def test_global_index(self, shape):
        # Atom numbers count within their crystal, so a selection leaves them right
        samples = _samples(sizes=((3, 2), (5, 0), (1, 4), (2, 1), (3, 4), (1, 3)))
        batch = _batch(samples, shape)
        for td, order in ((batch, samples), (_reordered(batch), samples[::-1])):
            ends = td.atoms.global_index(td.bonds.rows.ends, td.bonds)
            want = torch.cat([s.atoms.rows.pos[s.bonds.rows.ends] for s in order])
            assert td.atoms.rows.pos[ends].equal(want)
            first = td.atoms.global_index(td.bonds.rows.ends[:, 0], td.bonds)
            assert first.equal(ends[:, 0])

    def test_wrong_global_index(self):
        batch = _batch(_samples())
        with pytest.raises(ValueError, match="batch"):
            batch.atoms.global_index(batch.bonds.rows.ends, batch.bonds.reshape(2, 3))
        for n in (1, 13):
            with pytest.raises((RuntimeError, ValueError)):
                index = torch.zeros(n, 2, dtype=torch.int64)
                batch.atoms.global_index(index, batch.bonds)


class TestAssertClose:
    def test_counts(self, batch):
        assert tensordict.assert_close(batch, batch.clone())
        # the same rows, and other elements
        rows = batch["atoms"].rows
        other = batch.replace(atoms=Packed(rows, counts=batch["atoms"].counts.flip(0)))
        plain = TensorDict(rows=rows, batch_size=[])
        for a, b in (
            (batch, other),
            (batch["atoms"], other["atoms"]),
            (batch["atoms"], plain),
            (plain, batch["atoms"]),
        ):
            with pytest.raises(AssertionError, match="numbers of rows"):
                tensordict.assert_close(a, b)


class TestSegmentReduce:
    @pytest.mark.parametrize("reduce", ["sum", "mean", "max", "min"])
    @pytest.mark.parametrize(
        "dtype",
        [torch.float64, torch.float32, torch.int64, torch.uint8, torch.bool],
        ids=str,
    )
    @pytest.mark.parametrize("extra", [(), (2, 2), (0,)], ids=str)
    def test_values(self, reduce, dtype, extra):
        counts = [3, 5, 0, 2, 3, 1]
        packed = Packed(_atoms(14), counts=torch.tensor(counts).reshape(2, 3))
        scale = 2 if dtype is torch.bool else 250
        x = (torch.rand(14, *extra) * scale).to(dtype)
        out = packed.segment_reduce(x, reduce)
        assert out.shape == (2, 3, *extra)
        name = {"max": "amax", "min": "amin"}.get(reduce, reduce)
        if reduce == "mean" and not dtype.is_floating_point:
            x = x.to(torch.get_default_dtype())
        rows = [getattr(r, name)(0) for r in x.split(counts) if len(r)]
        filled = torch.tensor(counts) > 0
        out = out.reshape(6, *extra)
        # Compares the dtypes too: the sums of integers and booleans are int64
        torch.testing.assert_close(out[filled], torch.stack(rows))
        if reduce == "sum":
            empty = 0
        elif reduce == "mean":
            empty = float("nan")
        elif dtype is torch.bool:
            empty = reduce == "min"
        elif dtype.is_floating_point:
            empty = float("-inf" if reduce == "max" else "inf")
        else:
            info = torch.iinfo(dtype)
            empty = info.min if reduce == "max" else info.max
        assert out[2].allclose(torch.full_like(out[2], empty), equal_nan=True)

    @pytest.mark.parametrize("reduce", ["sum", "mean", "max", "min"])
    def test_shapes(self, reduce):
        name = {"max": "amax", "min": "amin"}.get(reduce, reduce)
        x = torch.randn(4, 2)
        out = Packed(_atoms(4)).segment_reduce(x, reduce)
        torch.testing.assert_close(out, getattr(x, name)(0))
        packed = Packed(_atoms(0), counts=torch.zeros(0, 2, dtype=torch.int64))
        assert packed.segment_reduce(torch.zeros(0, 3), reduce).shape == (0, 2, 3)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
    def test_half_precision(self, dtype):
        # A running sum of ones in bfloat16 stops at 256
        packed = Packed(TensorDict(batch_size=[2000]), counts=[500, 1500])
        ones = torch.ones(2000, dtype=dtype)
        assert packed.segment_reduce(ones).equal(torch.tensor([500, 1500], dtype=dtype))
        for reduce in ("mean", "max", "min"):
            assert packed.segment_reduce(ones, reduce).equal(ones[:2])
        # The sum does not fit in float16, and the mean does
        big = 30000 * ones
        assert packed.segment_reduce(big, "mean").equal(big[:2])

    @pytest.mark.parametrize("counts", [[600_000], [5, 600_000, 0] + [3] * 4000])
    def test_long_elements(self, counts):
        # A running sum in float32 is off by a percent
        n = sum(counts)
        packed = Packed(TensorDict(batch_size=[n]), counts=counts)
        x = torch.full((n,), 0.1)
        want = 0.1 * torch.tensor(counts, dtype=torch.float32)
        torch.testing.assert_close(packed.segment_reduce(x), want)
        # so is that of the backward pass of per_row
        values = torch.zeros(len(counts), requires_grad=True)
        (packed.per_row(values) * x).sum().backward()
        torch.testing.assert_close(values.grad, want)

    def test_reads_of_the_longest_element(self):
        # On a GPU, each number that the host reads waits for all the work before
        packed = Packed(TensorDict(batch_size=[5000]), counts=torch.tensor([4999, 1]))
        x = torch.ones(5000)
        for read_once in (False, True):
            with _Calls() as calls:
                packed.segment_reduce(x)
                packed.segment_reduce(x, "mean")
            assert calls.names.count("_local_scalar_dense") == (not read_once)

    def test_counts_of_a_subclass(self):
        class Subclass(Tensor):
            pass

        counts = torch.tensor([300_000] + [0] * 99).as_subclass(Subclass)
        packed = Packed(TensorDict(batch_size=[300_000]), counts=counts)
        x = torch.full((300_000,), 0.1)
        assert packed.segment_reduce(x)[0].item() == pytest.approx(30_000, rel=1e-6)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
    def test_per_row_in_half_precision(self, dtype):
        packed = Packed(TensorDict(batch_size=[2000]), counts=[500, 1500])
        values = torch.ones(2, dtype=dtype, requires_grad=True)
        out = packed.per_row(values)
        assert out.dtype is dtype
        out.sum().backward()
        assert values.grad.equal(torch.tensor([500, 1500], dtype=dtype))

    def test_default_dtype(self):
        packed = Packed(TensorDict(batch_size=[3]), counts=[1, 2])
        torch.set_default_dtype(torch.float64)
        try:
            out = packed.segment_reduce(torch.tensor([1, 2, 5]), "mean")
        finally:
            torch.set_default_dtype(torch.float32)
        assert out.equal(torch.tensor([1.0, 3.5], dtype=torch.float64))

    @pytest.mark.parametrize("reduce", ["max", "min"])
    def test_non_finite_values(self, reduce):
        packed = Packed(TensorDict(batch_size=[5]), counts=[2, 2, 1])
        inf, nan = float("inf"), float("nan")
        out = packed.segment_reduce(torch.tensor([-inf, -inf, inf, inf, nan]), reduce)
        assert out.allclose(torch.tensor([-inf, inf, nan]), equal_nan=True)

    def test_rows_of_rows(self):
        samples = _samples("proteins")
        residues = _batch(samples).residues
        atoms = residues.rows.atoms
        total = residues.segment_reduce(atoms.segment_reduce(atoms.rows.pos))
        want = [s.residues.rows.atoms.rows.pos.sum(0) for s in samples]
        torch.testing.assert_close(total, torch.stack(want))

    def test_wrong_calls(self):
        packed = Packed(_atoms(3), counts=[1, 2])
        for call in (packed.segment_reduce, packed.per_row):
            with pytest.raises(TypeError, match="Expected a tensor"):
                call(packed.rows)
        with pytest.raises(ValueError, match="reduce"):
            packed.segment_reduce(torch.zeros(3), "median")
        for wrong in ((), (1,), (2,), (4,), (2, 3)):
            with pytest.raises(ValueError, match="rows"):
                packed.segment_reduce(torch.zeros(wrong))


class TestStructure:
    @pytest.mark.parametrize(
        "shape,index",
        [(shape, index) for shape, indices in _INDEX.items() for index in indices],
        ids=str,
    )
    def test_index(self, shape, index):
        def op(x):
            if isinstance(x, Tensor) and isinstance(index, range):
                return x[list(index)]
            return x[index]

        for kind in KINDS:
            _check_operation(op, _samples(kind), shape)
        _check_operation(op, _samples(sizes=((0, 0),) * 6), shape)

    @pytest.mark.parametrize(
        "shape,op",
        [
            pytest.param(shape, op, id=f"{'x'.join(map(str, shape))}-{name}")
            for shape, ops in _OPERATIONS.items()
            for name, op in ops.items()
        ],
    )
    def test_operation(self, shape, op):
        for kind in KINDS:
            _check_operation(op, _samples(kind), shape)

    @pytest.mark.parametrize("sizes", [((3, 2),), ((0, 0),), ((0, 0),) * 2], ids=str)
    @pytest.mark.parametrize(
        "op",
        [
            lambda x: x[:0],
            lambda x: x[0],
            lambda x: x[torch.zeros(len(x), dtype=torch.bool)],
            lambda x: x[:0].reshape(0, 3).permute(1, 0),
            lambda x: x[:0].expand(2, 0),
            lambda x: torch.cat([x[:0], x[:0]]),
            lambda x: torch.cat([x, x]).reshape(2, -1),
            lambda x: x.flip(0),
            lambda x: x.split(1),
            lambda x: x[:0].split(2),
            lambda x: x[:0].unbind(0),
        ],
    )
    def test_few_samples(self, sizes, op):
        for kind in ("tensorclass", "nested", "proteins"):
            _check_operation(op, _samples(kind, sizes), (-1,))

    def test_wrong_arguments(self, batch):
        ones = torch.ones(5, dtype=torch.bool)
        for td in (batch, batch["atoms"]):
            # The entry has the batch dims of its parent, not those of its rows
            for index in (7, -7, [0, 6], torch.tensor([6]), ones, (0, 0)):
                with pytest.raises(IndexError):
                    td[index]
            for op in (
                lambda x: x.reshape(4),
                lambda x: x.view(2, 2),
                lambda x: x.expand(5),
                lambda x: x.split([1, 2]),
                lambda x: x.unflatten(0, (4, 2)),
            ):
                with pytest.raises(_ERRORS):
                    op(td)

    @pytest.mark.parametrize(
        "op",
        [
            lambda x: x[1],
            lambda x: x[np.int64(1)],
            lambda x: x[torch.tensor(1)],
            lambda x: x[None],
            lambda x: x[..., 2],
            lambda x: x.narrow(0, 1, 3),
            lambda x: x.reshape(2, 3)[1, 1],
            lambda x: x.reshape(2, 3)[0, 1:],
            lambda x: x.reshape(1, 6)[:, 2:4],
            lambda x: x.reshape(1, 6).split(2, 1)[1],
            lambda x: x.reshape(1, 6).unbind(1)[3],
            lambda x: x.reshape(1, 6).permute(1, 0),
            lambda x: x[1:4],
            lambda x: x[:],
            lambda x: x.reshape(2, 3)[-1],
            lambda x: x.reshape(2, 3)[:1],
            lambda x: x.split(2)[1],
            lambda x: x.chunk(3)[1],
            lambda x: x.unbind(0)[3],
            lambda x: list(x)[3],
            lambda x: x.reshape(2, 3),
            lambda x: x.view(3, 2).flatten(0, 1),
            lambda x: x.unsqueeze(0).squeeze(0),
        ],
    )
    def test_views(self, op):
        samples = _samples()
        batch = _batch(samples)
        op(batch).atoms.rows.pos.zero_()
        for i in op(torch.arange(6)).reshape(-1).tolist():
            samples[i].atoms.rows.pos.zero_()
        _assert_batch(batch, samples)

    def test_counts_with_gaps(self):
        # a view of the counts finds its elements by their place in memory
        samples = _samples()
        atoms = [s.atoms.rows for s in samples]
        counts = torch.tensor([[len(a), -1] for a in atoms])[:, 0].reshape(3, 2)
        packed = Packed(torch.cat(atoms), counts=counts.t().contiguous().t())
        for index in (1, (2, 1), slice(1, None), (0, slice(1, None))):
            ids = torch.arange(6).reshape(3, 2)[index]
            _assert_batch(packed[index], [s.atoms for s in samples], ids)

    @_params(
        {
            "step": lambda x: x[::2],
            "index": lambda x: x[torch.arange(6)],
            "list": lambda x: x[[0, 1]],
            "mask": lambda x: x[_MASK | True],
            "second_dim": lambda x: x.reshape(2, 3)[:, 1],
            "split_second_dim": lambda x: x.reshape(2, 3).split(2, 1)[0],
            "unbind_second_dim": lambda x: x.reshape(2, 3).unbind(1)[0],
            "permute": lambda x: x.reshape(2, 3).permute(1, 0),
            "expand": lambda x: x.expand(2, 6),
            "clone": lambda x: x.clone(),
            "cat": lambda x: torch.cat([x]),
            "stack": lambda x: torch.stack([x]),
        }
    )
    def test_copies(self, op):
        samples = _samples()
        batch = _batch(samples)
        op(batch).atoms.rows.pos.zero_()
        _assert_batch(batch, samples)

    @pytest.mark.parametrize(
        "op",
        [
            lambda x: x.reshape(2, 3),
            lambda x: x.view(3, 2),
            lambda x: x.unflatten(0, (2, 3)),
            lambda x: x.reshape(2, 3).flatten(0, 1),
            lambda x: x.unsqueeze(0).squeeze(0),
            lambda x: x.copy(),
            lambda x: x.clone(False),
        ],
    )
    def test_same_tensors_in_new_containers(self, op):
        samples = _samples("tensordict")
        batch = _batch(samples)
        out = op(batch)
        pos = batch["atoms"].rows["pos"]
        assert _storage(out["atoms"].rows["pos"]) == _storage(pos)
        out["atoms"].rows["new"] = torch.zeros(14)
        out["atoms"].rows["kind"] = torch.zeros(14)
        _assert_batch(batch, samples)

    def test_batch_size(self, batch):
        for size in ([3], [6, 1], []):
            with pytest.raises(RuntimeError):
                batch["atoms"].batch_size = size
        # The parent can drop batch dims, and its Packed entries stay valid
        before = _flat(batch["atoms"])
        for change in (
            lambda td: td.auto_batch_size_(1),
            lambda td: td.auto_batch_size_(0),
            lambda td: td.to(batch_size=[]),
            lambda td: setattr(td, "batch_size", []),
        ):
            td = batch.clone()
            change(td)
            _assert_flat(_flat(td["atoms"]), [before])

    @pytest.mark.parametrize("kind", ["tensorclass", "tensordict"])
    def test_squeeze(self, kind):
        sample = _sample(kind, 3, 2)
        batch = torch.stack([sample])
        for out in (batch.squeeze(), batch.squeeze(0), batch.reshape(1, 1).squeeze()):
            _assert_batch(out, [sample], torch.tensor(0))

    def test_group_by(self):
        samples = _samples("tensordict")
        batch = _batch(samples)
        batch["group"] = torch.tensor([1, 0, 1, 2, 0, 1])
        groups, parts = tensordict.group_by(batch, "group")
        for group, part in zip(groups, parts):
            ids = (batch["group"] == group).nonzero().squeeze(1)
            _assert_batch(part.exclude("group"), samples, ids)

    def test_flatten_a_sample(self):
        # flatten(-1, 0) needs entries without dims
        sample = _sample("tensordict", 3, 2).select("atoms", "energy")
        for td in (sample, sample["atoms"]):
            _assert_batch(td.flatten(0, -1), [td])
            with pytest.warns(FutureWarning, match="outside the batch dims"):
                _assert_batch(td.flatten(-1, 0), [td])

    @pytest.mark.parametrize(
        "op",
        [
            lambda td: td.unbind(0)[1],
            lambda td: list(td)[1],
            lambda td: td.split(1)[1],
            lambda td: td[1],
            lambda td: td[[1, 0]],
            lambda td: td.reshape(3, 2),
            lambda td: td.flip(0),
            lambda td: td.clone(),
        ],
    )
    def test_locks(self, op):
        # As a nested tensordict: the result, its entry and the rows
        batch = _batch(_samples("tensordict"))
        batch["nested"] = TensorDict(x=torch.zeros(6), batch_size=[6])
        for locked in (True, False):
            out = op(batch.lock_() if locked else batch.unlock_())
            assert out["atoms"].is_locked == out["nested"].is_locked == out.is_locked
            assert out["atoms"].rows.is_locked == out.is_locked

    @pytest.mark.parametrize("make", ["share_memory_", "memmap"])
    def test_locks_of_a_slice(self, make):
        # As a nested tensordict: a slice from the start is locked, with its rows
        sizes = ((0, 1), *SIZES)
        batch = _batch(_samples("tensordict", sizes))
        batch["nested"] = TensorDict(x=torch.zeros(7), batch_size=[7])
        batch = getattr(batch, make)()
        for index in (slice(0, 3), slice(1, 3), slice(2, 3), 0, 1, 2, _ALL, None):
            out = batch[index]
            nodes = [out, out["nested"], out["atoms"], out["atoms"].rows]
            assert len({node.is_locked for node in nodes}) == 1, index
            for name in ("is_shared", "is_memmap"):
                assert len({getattr(node, name)() for node in nodes[:3]}) == 1, index

    @_params(
        {
            "gather": lambda x: x.gather(0, torch.tensor([4, 0, 0, 3])),
            "repeat": lambda x: x.repeat(2),
            "repeat_interleave": lambda x: x.repeat_interleave(_REPEATS, 0),
            "masked_select": lambda x: x.masked_select(_MASK),
            "roll": lambda x: x.roll(2, 0),
            "reshape": lambda x: x.reshape(2, 3),
            "unflatten": lambda x: x.unflatten(0, (3, 2)),
        }
    )
    @pytest.mark.parametrize("kind", ["tensorclass", "row_dims", "nested", "proteins"])
    def test_in_place(self, op, kind):
        # The entry and its rows stay the same objects, as nested tensordicts do
        class InPlace:
            def __init__(self, td):
                self.td = td

            def __getattr__(self, name):
                return functools.partial(getattr(self.td, name), inplace=True)

        samples = _samples(kind)
        batch = _batch(samples)
        entry = _entry(batch)
        rows = entry.rows
        # a call that changes nothing, which a locked tensordict allows
        assert batch.lock_().flatten(0, -1, inplace=True) is batch
        batch.unlock_()
        assert op(InPlace(batch)) is batch
        _assert_batch(batch, samples, op(torch.arange(6)))
        assert _entry(batch) is entry and entry.rows is rows

    def test_random_chains(self):
        for seed in range(150):
            _random_chain(random.Random(seed))


def _random_index(rng, shape):
    n = shape[0]
    options = [
        slice(rng.randint(0, n), None),
        slice(None, rng.randint(0, n), rng.choice([None, 1, 2])),
        [rng.randrange(n) for _ in range(rng.randint(1, 4))] if n else slice(None),
        torch.tensor(
            [rng.randrange(n) for _ in range(rng.randint(0, 4 if n else 0))]
        ).long(),
        torch.rand(shape[: rng.randint(1, len(shape))]) < 0.6,
        Ellipsis,
        None,
    ]
    if n:
        options += [rng.randrange(-n, n)] * 2
    if len(shape) > 1:
        m = shape[1]
        second = [slice(None), slice(None, None, 2), torch.rand(m) < 0.5]
        if m:
            second.append(rng.randrange(m))
        options += [(rng.choice([slice(None), slice(0, 1)]), s) for s in second]
    return rng.choice(options)


def _random_step(rng, shape):
    """A name and an operation that a batch and a tensor of this shape both take."""
    ndim, dim = len(shape), rng.randrange(len(shape))
    n = shape[dim]
    k, sizes = rng.randint(1, max(n, 1)), rng.randint(0, n)
    index = _random_index(rng, shape)
    dims = rng.sample(range(ndim), ndim)
    new_dim = rng.randint(0, ndim)
    negative = dim - ndim if rng.random() < 0.5 else dim
    order = torch.tensor(rng.sample(range(n), n), dtype=torch.int64)
    numel = torch.Size(shape).numel()
    first = rng.choice([a for a in range(1, numel + 1) if numel % a == 0] or [0])
    steps = {
        "index": lambda x: x[index],
        "cat": lambda x: torch.cat([x, x.narrow(dim, 0, sizes)], negative),
        "stack": lambda x: torch.stack([x, x], new_dim),
        "split": lambda x: x.split(k, negative)[-1],
        "split_sizes": lambda x: x.split([sizes, n - sizes], dim)[1],
        "chunk": lambda x: x.chunk(2, dim)[0],
        "reshape": lambda x: x.reshape(first, -1) if numel else x.reshape(0, 2),
        "unsqueeze": lambda x: x.unsqueeze(new_dim),
        "squeeze": lambda x: x.squeeze(negative),
        "flatten": lambda x: x.flatten(0, -1),
        "permute": lambda x: x.permute(dims),
        "expand": lambda x: x.expand(2, *x.shape),
        "flip": lambda x: x.flip(dim),
        "roll": lambda x: x.roll(1, negative),
        "take": lambda x: x[(slice(None),) * dim + (order,)],
        "repeat_interleave": lambda x: x.repeat_interleave(2, dim=dim),
        "values": lambda x: _pickled(x),
    }
    name = rng.choice([*steps, "index", "index", "index"])
    return f"{name}{(index,) if name == 'index' else (dim, k, sizes, dims)}", steps[
        name
    ]


def _pickled(x):
    return x.clone() if isinstance(x, Tensor) else pickle.loads(pickle.dumps(x.copy()))


def _random_chain(rng):
    sizes = [
        (rng.choice([0, 1, 1, 2, 3, 7]), rng.choice([0, 1, 4]))
        for _ in range(rng.randint(1, 6))
    ]
    samples = _samples(rng.choice(KINDS), sizes)
    batch, ids = _batch(samples), torch.arange(len(sizes))
    trace = [str(sizes)]
    for _ in range(8):
        name, step = _random_step(rng, tuple(ids.shape))
        trace.append(name)
        ids = step(ids)
        try:
            batch = step(batch)
            _assert_batch(batch, samples, ids)
        except Exception as err:
            raise AssertionError(" -> ".join(trace)) from err
        if not 0 < ids.ndim < 5 or ids.numel() > 60:
            break


class _Form:
    """An argument of the walk with one value for the batch, one per sample, and one for the numbers."""

    def __init__(self, name, batch, sample, numbers):
        self.name, self.batch, self.sample, self.numbers = name, batch, sample, numbers

    def __repr__(self):
        return self.name


def _fill(args, method, *index):
    """``args`` with the value of each :class:`_Form` for the batch, for a sample, or for the numbers."""
    if isinstance(args, _Form):
        return getattr(args, method)(*index)
    if type(args) in (tuple, list):
        return type(args)(_fill(a, method, *index) for a in args)
    if type(args) is dict:
        return {k: _fill(v, method, *index) for k, v in args.items()}
    return args


class _Walk:
    """Calls a function on a batch, and compares the result, and the batch after the call, with two twins.

    The first twin is the same call on each sample alone, as a plain tensordict:
    the result for the batch must hold those results. The second is the same call
    on a tensordict with the numbers of the samples: the result must hold the
    samples whose numbers it then holds.
    """

    def __init__(self, shape, entry):
        torch.manual_seed(0)
        self.shape = shape
        # The walk on the entry has as many rows as elements, and as many features
        # and further row dims: an operand that lines up with the wrong dim raises
        # otherwise, and that passes.
        self.counts = (1, 2, 0, 1, 2, 0) if entry else (3, 5, 0, 2, 4, 1)
        self.row_dims = (6,) if entry else ()
        self.samples = [self._sample(n) for n in self.counts * 2]
        self.batch, same = (_batch(self.samples[i : i + 6], shape) for i in (0, 6))
        self.x = ("atoms", "rows", "x")
        if entry:  # call the function on the Packed itself, not on its parent
            self.samples = [s["atoms"] for s in self.samples]
            self.batch, same, self.x = self.batch["atoms"], same["atoms"], ("rows", "x")
        self.flats = [_flat(s) for s in self.samples]
        self.plain = [_plain(s) for s in self.samples]
        self.ids = TensorDict(id=torch.arange(6).reshape(shape), batch_size=shape)
        order = [1, 0, 2, 3, 5, 4]
        self.same = _Form(
            "<same counts>",
            same.clone,
            lambda i: self.plain[i + 6].clone(),
            lambda: self.ids + 6,
        )
        self.other = _Form(
            "<other counts>",
            lambda: same.reshape(-1)[order].reshape(shape),
            lambda i: self.plain[order[i] + 6].clone(),
            lambda: (self.ids + 6).reshape(-1)[order].reshape(shape),
        )

    def _sample(self, n):
        # the plain field first: a call that raises at the entry must not write it
        batch_size = [n, *self.row_dims]
        rows = {"x": torch.rand(batch_size) + 0.1, "v": torch.rand(*batch_size, 6)}
        rows = TensorDict(rows, batch_size=batch_size)
        return TensorDict(cell=torch.rand(3) + 0.1, atoms=Packed(rows))

    @classmethod
    @functools.lru_cache
    def cached(cls, shape, entry):
        return cls(shape, entry)

    def _each(self, name, x):
        shaped = x.reshape(self.shape)
        return _Form(name, lambda: shaped, lambda i: x[i], lambda: shaped)

    @functools.cached_property
    def calls(self):
        """The positional and the keyword arguments that the walk tries for each function."""
        same, other, x, shape = self.same, self.other, self.x, self.shape
        mask, scales = (
            self._each("<mask>", _MASK),
            self._each("<one each>", torch.rand(6)),
        )
        values = torch.rand(sum(self.counts), *self.row_dims)
        rows = _Form(
            "<one per row>",
            lambda: values,
            lambda i: values.split(self.counts)[i],
            lambda: None,
        )
        index = torch.tensor([1, 0, 1])
        last_dim = _Form(
            "<one for each index of the last dim>",
            lambda: index,
            lambda i: index[i % 3] if shape[-1] == 3 else index,
            lambda: index,
        )
        first = torch.arange(shape[0]) == 0
        positional = [
            (), (0,), (1,), (2,), (-1,), (0.5,), (same,), (other,), (last_dim,), (mask,), (scales,),
            (0, index), (1, (3, 1)), (0, 1), (2, 0), (0, 1, 1), ([1, 0],), ((2, 2),), (3, 2), ((3, -1),),
            ((2, *shape),), ("cell",), ("atoms",), ("atoms", "cell"), (x,), ("cell", "c"),
            (x, (*x[:-1], "y")), (x, rows), (x, 1.0), ("new", scales), (lambda t: t * 2,), (lambda t, u: t + u, same), (lambda t, u: t + u, other), (mask, 0.0),
            (mask, same), (mask, other), (mask, scales), (same, 0.5), (same, scales), (scales, 2.0), (scales, scales),
            (same, same), (torch.float64,),
            ("cpu",), ((same, same),), ([same, other],), (same, first), (other, 0), ("atoms", same, index),
            (0.2, 0.8), ({"cell": "c"},), ([1, shape[0] - 1],), (0, 0, 1), (2.0, same),
            (lambda name, t: t + len(name),), (".",),
        ]  # fmt: skip
        keyword = [
            ((), {"dim": 0}),
            ((), {"dim": -1, "keepdim": True}),
            ((same,), {"alpha": 2}),
            ((same,), {"inplace": True}),
            ((other,), {"inplace": True}),
            ((other,), {"update_batch_size": True}),
            ((2,), {"dim": 0}),
            (([0],), {"dims": [0]}),
            ((mask, 0.0), {"out": same}),
            ((), {"inplace": True}),
            ((), {"dtype": torch.float64}),
            ((), {"recurse": False}),
            ((), {"recurse": True}),
            ((x,), {"inplace": True}),
            ((lambda t: t + 1,), {"inplace": True}),
            ((lambda t: t + 1,), {"out": same}),
            ((same, same), {"value": 2.0}),
            ((), {"max": scales}),
            ((), {"min": 0.2, "max": scales}),
            ((scales,), {"max": scales}),
            (([same, same],), {"dim": 1}),
            (([same, same],), {"out": same}),
            ((x, (*x[:-1], "v")), {"out_key": "both"}),
        ]
        return [(args, {}) for args in positional] + keyword

    def fitting(self, signature):
        """The :attr:`calls` that fit ``signature``, also in place and with ``out``."""
        more = [{}]
        if "inplace" in signature.parameters:
            more.append({"inplace": True})
        if "out" in signature.parameters:
            more += [{"out": self.same}, {"out": self.other}]
        for args, kwargs in self.calls:
            for extra in more:
                try:
                    signature.bind(self.batch, *args, **{**kwargs, **extra})
                except TypeError:
                    continue
                yield args, {**kwargs, **extra}

    def judge(self, call, args, kwargs):
        """``None`` if the call raises, ``True`` if its result is right, else what is wrong."""
        batch = self.batch.clone()
        filled = _fill((args, kwargs), "batch")
        out = filled[1].get("out")
        before = None if out is None else _flat(out.clone())
        torch.manual_seed(1)
        try:
            result = _settled(call(batch, *filled[0], **filled[1]))
        except Exception:
            result = self  # raised
        try:
            batch = _settled(batch)
            if result is self:
                if out is not None and not _equal(_flat(out), before):
                    return "raises after it wrote a part of out"
                if _equal(_flat(batch), _flat(self.batch)):
                    return None
                # a call that raises half-way on plain entries too
                alone = self._alone(call, args, kwargs, raises=True)
                ids = self._ids(call, args, kwargs, raises=True)
                if self._holds(batch, [a[0] for a in alone]):
                    return None
                if self._ordered(batch, ids[0]):
                    return None
                return "raises after it changed a part of the batch"
            alone, ids = self._alone(call, args, kwargs), self._ids(call, args, kwargs)
            if not (
                _equal(_flat(batch), _flat(self.batch))
                or (alone and self._holds(batch, [a[0] for a in alone]))
                or (ids and self._ordered(batch, ids[0]))
            ):
                return "changes the batch, and not as it changes each sample"
            if alone and self._holds(result, [a[1] for a in alone]):
                return True
            if ids and self._ordered(result, ids[1]):
                return True
        except Exception as err:
            return (
                f"leaves or returns rows that do not fit: {type(err).__name__}: {err}"
            )
        return f"differs from both twins: {result}"

    def _alone(self, call, args, kwargs, raises=False):
        """Each sample after the call on it alone, and the result, or ``None`` if a call raises and none should."""
        out = []
        for i in range(6):
            sample = self.plain[i].clone()
            filled = _fill((args, kwargs), "sample", i)
            torch.manual_seed(1)
            try:
                result = _settled(call(sample, *filled[0], **filled[1]))
            except Exception:
                if not raises:
                    return None
                result = None
            out.append((_settled(sample), result))
        return out

    def _ids(self, call, args, kwargs, raises=False):
        """The numbers after the call on them, and the result, or ``None`` if the call raises and should not."""
        ids, filled = self.ids.clone(), _fill((args, kwargs), "numbers")
        try:
            return ids, _settled(call(ids, *filled[0], **filled[1]))
        except Exception:
            return (ids, None) if raises else None

    def _holds(self, result, alone):
        """Whether ``result`` holds the results of the samples, in their order."""
        if any(is_tensor_collection(a) != is_tensor_collection(result) for a in alone):
            return False
        if type(result) in (tuple, list):
            return all(len(a) == len(result) for a in alone) and all(
                self._holds(r, [a[k] for a in alone]) for k, r in enumerate(result)
            )
        if is_tensor_collection(result) and not isinstance(result, type):
            got, wants = _flat(result), [_flat(a) for a in alone]
            counts = {key: got.pop(key) for key in list(got) if key[-1] == "counts"}
            described = {key[:-1] for key in counts}
            if any(len({w[k].shape[1:] for w in wants if k in w}) != 1 for k in got):
                return False
            return (
                all(
                    key[: key.index("rows")] in described
                    for key in got
                    if "rows" in key
                )
                and all(c.tolist() == list(self.counts) for c in counts.values())
                and all(want.keys() == got.keys() for want in wants)
                and _equal(got, {k: torch.cat([w[k] for w in wants]) for k in got})
            )
        if isinstance(result, Tensor):
            if all(_equal({0: result}, {0: a}) for a in alone):
                return True
            if len({a.shape for a in alone}) > 1:
                rows = all(a.ndim and a.shape[1:] == alone[0].shape[1:] for a in alone)
                return rows and _equal({0: result}, {0: torch.cat(alone)})
            want = torch.stack(alone)
            return _equal({0: result}, {0: want.reshape(*self.shape, *want.shape[1:])})
        return all(type(a) is type(result) and a == result for a in alone)

    def _ordered(self, result, ids):
        """Whether ``result`` holds the samples with the numbers ``ids``."""
        if type(result) in (tuple, list):
            return (
                type(ids) is type(result)
                and 0 < len(ids) == len(result)
                and all(self._ordered(r, i) for r, i in zip(result, ids))
            )
        if not (is_tensor_collection(result) and is_tensor_collection(ids)):
            return False
        if result.batch_size != ids.batch_size or list(ids.keys()) != ["id"]:
            return False
        numbers = ids["id"].reshape(-1).tolist()
        if not set(numbers) <= set(range(12)):
            return False
        flats = [self.flats[int(i)] for i in numbers]
        want = {
            key: torch.cat([f[key] for f in flats]) if flats else like[:0]
            for key, like in self.flats[0].items()
        }
        return _equal(_flat(result, ids["id"].ndim), want)


def _settled(result):
    """``result`` as a value that later calls cannot change: no iterator, coroutine, or file."""
    if inspect.iscoroutine(result):
        return asyncio.run(result)
    if is_tensor_collection(result) and not isinstance(result, type):
        return result.clone() if result.is_memmap() else result
    if isinstance(result, tuple) and hasattr(result, "values"):  # torch.return_types
        return tuple(result)
    if hasattr(result, "__iter__") and not isinstance(
        result, (Tensor, str, type, dict, tuple, list)
    ):
        return list(result)
    return result


def _equal(got, want):
    return got.keys() == want.keys() and all(
        (x.shape, x.dtype, x.device)
        == (want[key].shape, want[key].dtype, want[key].device)
        and torch.allclose(x, want[key], equal_nan=True)
        for key, x in got.items()
    )


# Methods and functions whose result has no twin, by the reason
_NO_TWIN = {
    "the shape of the batch, not of a sample": "batch_size shape size batch_dims ndim ndimension "
    "dim numel names get_item_shape",
    "memory: sizes and addresses": "bytes param_count data_ptr",
    "a type, which is Packed": "entry_class",
    "random or uninitialized: test_new_values": "rand_like randn_like empty_like",
    "the argument is the new batch size: test_new_shapes": "new_zeros new_ones new_full "
    "new_empty",
    "over all rows: test_all_any": "all any",
    "builds a tensordict from its argument": "from_dict_instance",
    "changes the batch size alone: test_batch_size": "auto_batch_size_",
    "takes its argument as one value for the batch": "set_non_tensor",
    "a sample takes no value for one element: test_ternary": "addcmul addcmul_ "
    "addcdiv addcdiv_",
    "starts processes: TestWorkers": "map map_iter",
    "no arguments of the walk fit it: TestUnsupported": "to_mds",
}
_SKIPPED = {name for names in _NO_TWIN.values() for name in names.split()}


def _walked_methods():
    """The public methods and properties of all tensordicts, and the operators."""
    operators = "add sub mul truediv pow mod and or xor".split()
    dunders = {f"__{p}{name}__" for name in operators for p in ("", "r", "i")}
    dunders |= {f"__{name}__" for name in "neg abs invert eq ne lt le gt ge".split()}
    return [
        name
        for name in dir(TensorDictBase)
        if (not name.startswith("_") or name in dunders)
        and name not in _SKIPPED
        # a constructor takes no batch
        and not isinstance(
            inspect.getattr_static(TensorDictBase, name), (classmethod, staticmethod)
        )
    ]


_WALKED_FUNCTIONS = {
    f.__name__: f for f in _TD_HANDLED_FUNCTIONS if f.__name__ not in _SKIPPED
}


# What the walk only sees raise on a batch, by the reason. A new method that
# always raises fails until it is listed.
_RAISES = {
    "reduces the batch dims": "amax amin cummax cummin logsumexp max mean min nanmean "
    "nansum norm prod quantile softmax std sum var torch.l1_loss torch.mean "
    "torch.mse_loss torch.smooth_l1_loss torch.std torch.sum torch.var",
    "would lose the counts": "all_gather all_reduce arecv asend attrs broadcast "
    "cat_from_tensordict cat_tensors flatten_keys gather_and_stack init_remote irecv "
    "isend load_state_dict new_tensor numpy pack pad recv reduce send "
    "stack_from_tensordict stack_tensors state_dict to_csv to_dict to_h5 to_json "
    "to_namedtuple to_pandas to_parquet to_store to_struct_array to_zarr tolist",
    "pads nested tensors, not rows": "to_padded_tensor",
    "takes integers or booleans: TestValues.test_bitwise": "__and__ __invert__ __or__ "
    "__rand__ __ror__ __rxor__ __xor__ bitwise_and torch.bitwise_and",
    "writes at an index, which has no twin: TestWrite.test_write_at": "copy_at_ "
    "set_at_ update_at_",
    "reads or makes a file: TestSaveLoad": "load_ load_memmap_ make_memmap "
    "make_memmap_from_storage make_memmap_from_tensor memmap_refresh_",
    "needs a GPU": "cuda pin_memory pin_memory_ record_stream",
    "not for float32 tensors in torch, or not for a tensordict": "__rpow__ backward "
    "complex32 qint32 qint8 quint4x2 quint8 scatter torch.grad torch.where",
}
_ONLY_RAISES = {name for names in _RAISES.values() for name in names.split()}

# The functions of the module that take a tensordict, by the reason why the
# walk leaves them out
_NOT_WALKED = {
    "takes no tensordict": "from_csv from_h5 from_zarr from_json from_pandas "
    "from_parquet from_arrow from_struct_array from_module from_modules "
    "from_consolidated load load_memmap from_safetensors unpack_memmap "
    "is_memmap_archive refresh_archive_checksums unravel_key unravel_key_list "
    "unravel_key_to_tuple parse_tensor_dict_string is_inexact is_floating is_integer "
    "is_bool default_is_leaf is_leaf_nontensor get_defaults_to_none "
    "set_get_defaults_to_none capture_non_tensor_stack lazy_legacy list_to_stack "
    "get_printoptions tensorclass from_dataclass",
    "groups the elements by their values: TestStructure.test_group_by": "group_by",
    "about a type or equality": "is_tensor_collection is_non_tensor is_tensorclass "
    "assert_close assert_allclose_td",
    "takes a mask for each entry: TestUnsupported": "unpad_sequence",
    "of the class method of the same name": "from_any from_dict from_namedtuple "
    "from_tuple fromkeys from_pytree make_tensordict",
}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    "shape,entry", [((2, 3), False), ((6,), True)], ids=["batch", "entry"]
)
class TestEveryMethod:
    """Every public method gives the right result, or raises.

    The methods are found, not listed: a new one is tested on the day it is
    added. If this test fails for it, define what it does to a ``Packed`` entry,
    or make it raise there. If none of the arguments in :attr:`_Walk.calls` fit
    it, add some.
    """

    def _check(self, name, walk, signature, call):
        wrong, fits, works = [], False, False
        for args, kwargs in walk.fitting(signature):
            fits = True
            verdict = walk.judge(call, args, kwargs)
            works |= verdict is True
            if isinstance(verdict, str):
                wrong.append(f"{args} {kwargs}: {verdict}")
        assert fits, "no arguments in _Walk.calls fit: add some"
        assert not wrong, "\n".join(wrong)
        if walk.shape == (2, 3):
            assert works or name in _ONLY_RAISES, "every call raises: see _ONLY_RAISES"

    # Some methods take a path. A fixture runs before the threads of the CI job
    # that runs each test in several, which share the working directory
    @pytest.fixture
    def in_tmp_path(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)

    @pytest.mark.usefixtures("in_tmp_path")
    @pytest.mark.parametrize("name", _walked_methods())
    def test_method(self, shape, entry, name):
        walk, method = _Walk.cached(shape, entry), getattr(TensorDictBase, name)
        if callable(method):
            signature = inspect.signature(method)
            self._check(
                name, walk, signature, lambda td, *a, **k: getattr(td, name)(*a, **k)
            )
        else:
            verdict = walk.judge(lambda td: getattr(td, name), (), {})
            assert verdict in (None, True), verdict

    @pytest.mark.parametrize("name", _WALKED_FUNCTIONS)
    def test_torch_function(self, shape, entry, name):
        function = _WALKED_FUNCTIONS[name]
        signature = inspect.signature(_TD_HANDLED_FUNCTIONS[function])
        walk = _Walk.cached(shape, entry)
        self._check(f"torch.{name}", walk, signature, function)

    @pytest.mark.usefixtures("in_tmp_path")
    @pytest.mark.parametrize(
        "name",
        [
            name
            for name in tensordict.__all__
            if inspect.isroutine(getattr(tensordict, name))
            and name not in " ".join(_NOT_WALKED.values()).split()
        ],
    )
    def test_module_function(self, shape, entry, name):
        function, walk = getattr(tensordict, name), _Walk.cached(shape, entry)
        signature = inspect.signature(function)
        wrong = []
        for call in (function, lambda td, *a, **k: function([td], *a, **k)):
            for args, kwargs in walk.fitting(signature):
                verdict = walk.judge(call, args, kwargs)
                if isinstance(verdict, str):
                    wrong.append(f"{args} {kwargs}: {verdict}")
        assert not wrong, "\n".join(wrong)


# The walk over all methods covers the others on a plain tensordict. In place, or not.
_VALUES = {
    "add": lambda td: td + 1,
    "rdiv": lambda td: 1 / (td + 0.5),
    "invert": lambda td: ~td,
    "eq": lambda td: td == 1,
    "torch_exp": torch.exp,
    "zeros_like": torch.zeros_like,
    "data": lambda td: td.data,
    "deepcopy": copy.deepcopy,
    "to_dtype": lambda td: td.to(torch.float16),
    "to_device": lambda td: td.to("cpu"),
    "apply": lambda td: td.apply(lambda x: x.to(torch.complex64)),
    "named_apply": lambda td: td.named_apply(
        lambda name, x: x * len(name), nested_keys=True
    ),
    "iadd": lambda td: operator.iadd(td, 1),
    "zero_": lambda td: td.zero_(),
    "apply_": lambda td: td.apply_(lambda x: x.mul_(2)),
    "apply_inplace": lambda td: td.apply(lambda x: x * 2, inplace=True),
}
_BINARY = {
    "add": operator.add,
    "eq": operator.eq,
    "torch_minimum": torch.minimum,
    "lerp": lambda td, other: td.lerp(other, 0.25),
    "addcmul": lambda td, other: td.addcmul(other, other, value=0.5),
    "addcdiv_": lambda td, other: td.addcdiv_(other, other + 9),
    "apply": lambda td, other: td.apply(lambda x, y: x + 2 * y, other),
    "where": lambda td, other: td.where(_MASK, other),
    "iadd": operator.iadd,
    "mul_": lambda td, other: td.mul_(other),
    "apply_": lambda td, other: td.apply_(lambda x, y: x.copy_(y), other),
    "update_": lambda td, other: td.update_(other),
    "copy_": lambda td, other: td.copy_(other),
    "update": lambda td, other: td.update(other),
    "update_inplace": lambda td, other: td.update(other, inplace=True),
}


# A tensor with one value per element, in the place of each operand that takes one.
_EACH = {
    "mul": lambda td, x: td * x,
    "rsub": lambda td, x: x - td,
    "rdiv": lambda td, x: x / td,
    "pow": lambda td, x: td**x,
    "mod": lambda td, x: td % x,
    "add_alpha": lambda td, x: td.add(x, alpha=2),
    "maximum": lambda td, x: td.maximum(x),
    "torch_minimum": lambda td, x: torch.minimum(td, x),
    "gt": lambda td, x: td > x,
    "rlt": lambda td, x: x < td,
    "eq": lambda td, x: td == x,
    "and": lambda td, x: (td > 1) & (x > 1),
    "ror": lambda td, x: (x > 1) | (td > 1),
    "clamp": lambda td, x: td.clamp(x, x + 0.5),
    "clamp_max": lambda td, x: td.clamp(max=x),
    "lerp_end": lambda td, x: td.lerp(x, 0.5),
    "lerp_weight": lambda td, x: td.lerp(td * 2, x),
    "lerp_weight_keyword": lambda td, x: td.lerp(td * 2, weight=x),
    "where": lambda td, x: td.where(x > 1, 0.0),
    "where_other": lambda td, x: td.where(x > 1, td * 2),
    "masked_fill": lambda td, x: td.masked_fill(x > 1, 0.0),
    "mul_": lambda td, x: td.mul_(x),
    "pow_": lambda td, x: td.pow_(x),
    "clamp_min_": lambda td, x: td.clamp_min_(x),
    "lerp_": lambda td, x: td.lerp_(td * 2, x),
    "masked_fill_": lambda td, x: td.masked_fill_(x > 1, 0.0),
}


def _double(samples):
    return [s.to(torch.float64) for s in samples]


class TestValues:
    @_params(_EACH)
    @pytest.mark.parametrize("row_dims", [(), (1,), (3,), (3, 1)], ids=str)
    def test_one_value_each(self, op, row_dims):
        # 3 elements, 3 rows and 3 features: a value that lines up with the wrong
        # dim gives a wrong result, and no error
        samples = [
            TensorDict(
                energy=torch.rand(()) + 0.5,
                atoms=Packed(
                    TensorDict(
                        mass=torch.rand(n, *row_dims) + 0.5,
                        pos=torch.rand(n, *row_dims, 3) + 0.5,
                        batch_size=[n, *row_dims],
                    )
                ),
            )
            for n in (1, 0, 2)
        ]
        each = torch.tensor([0.8, 1.2, 1.4])
        want = [op(_plain(s), x) for s, x in zip(samples, each)]
        for shape in ((3,), (3, 1), (1, 3)):
            batch = op(_batch(samples, shape), each.reshape(shape))
            assert batch["atoms"].rows.batch_size == (3, *row_dims)
            _assert_values(batch, want, samples)

    def test_values_that_would_not_line_up(self):
        # torch lines them up with the last dims, which would mix the rows. There
        # are as many of them as elements, so that nothing else raises.
        rows = TensorDict(x=torch.rand(6), batch_size=[6])
        batch = TensorDict(energy=torch.rand(6), batch_size=[6])
        batch["atoms"] = Packed(rows, counts=[1, 2, 0, 1, 2, 0])
        each = torch.rand(6)
        for call in (
            lambda: batch.where(each > 0.5, each),
            lambda: torch.where(each > 0.5, batch, each),
            lambda: batch.clamp(min=each, max=each + 1),
            lambda: batch.clamp(0.0, max=each),
            lambda: batch.mod(other=each),
            lambda: batch.mul(other=each),
            lambda: (batch > 0.5).logical_and(other=each > 0.5),
            lambda: (batch > 0.5).bitwise_and(other=each > 0.5),
        ):
            with pytest.raises(NotImplementedError, match="last dims"):
                call()

    @_params(
        {
            "sub": lambda td, other: td - other,
            "rsub": lambda td, other: other - td,
            "sub_": lambda td, other: td.clone().sub_(other),
            "maximum": lambda td, other: td.maximum(other),
            "lerp": lambda td, other: td.lerp(other, 0.5),
            "clamp": lambda td, other: td.clamp(other, other + 1),
            "gt": lambda td, other: td > other,
        }
    )
    @pytest.mark.parametrize("lazy", [None, "td", "other"])
    def test_operands_that_broadcast(self, op, lazy):
        # The frames of a trajectory against its first frame
        first = _batch(_double(_samples("tensordict")))
        td = torch.stack([first, first * 2, first * 3])
        want = op(td, td[:1].expand(3, 6))
        if lazy == "td":
            td = lazy_stack(list(td.unbind(0)))
        others = [first, first[None]]
        if lazy == "other":
            others = [lazy_stack(list(first.unbind(0)))]
        for other in others:
            _assert_flat(_flat(op(td, other)), [_flat(want)])
        with pytest.raises(RuntimeError, match="numbers of rows"):
            op(td, _dense(first).flip(0))

    def test_a_sample_as_operand(self):
        # A trajectory of one crystal: its first frame has no batch dim
        first = _sample("tensordict", 4, 3).double()
        td = torch.stack([first, first * 2])
        _assert_batch(td - td[0], [first * 0, first])
        with pytest.raises(RuntimeError, match="numbers of rows"):
            _batch(_double(_samples("tensordict"))) - first

    def test_batch_sizes_that_differ(self):
        first = _batch(_double(_samples("tensordict")))
        td = torch.stack([first, first * 2])
        before = _flat(td.clone())
        for call in (
            lambda: td.where(_MASK.expand(2, 6), first),
            lambda: td.apply(torch.add, first),
            lambda: td.lerp_(first, 0.5),
            lambda: td.maximum_(first),
            lambda: td.update_(first),
            lambda: td.copy_(first),
        ):
            with pytest.raises(RuntimeError, match="batch sizes are the same"):
                call()
            _assert_flat(_flat(td), [before])

    @_params(_VALUES)
    @pytest.mark.parametrize("double", [True, False], ids=["double", "mixed_dtypes"])
    def test_unary(self, op, double, kind):
        samples = _double(_samples(kind)) if double else _samples(kind)
        batch = _batch(samples, (2, 3))
        try:
            want = [op(_plain(s)) for s in samples]
        except (RuntimeError, TypeError):  # not defined for floats
            with pytest.raises((RuntimeError, TypeError)):
                op(batch)
            return
        out = op(batch)
        assert out.batch_size == (2, 3)
        assert type(out) is type(batch)
        _assert_values(out, want, samples)
        if out is not batch:
            _assert_batch(batch, samples, torch.arange(6).reshape(2, 3))

    @_params({k: op for k, op in _BINARY.items() if k != "where"})
    def test_binary(self, op, kind):
        samples, others = _double(_samples(kind)), _double(_samples(kind))
        other = _batch(others)
        want = [op(_plain(s), _plain(o)) for s, o in zip(samples, others)]
        _assert_values(op(_batch(samples), other), want, samples)
        _assert_batch(other, others)

    @_params(_BINARY)
    @pytest.mark.parametrize(
        "kind,sizes,others",
        [
            # As many rows in both batches, so that no operation on the tensors fails
            ("tensorclass", SIZES, SIZES[::-1]),
            ("nested", ((3, 2), (5, 1)) * 3, ((3, 1), (5, 2)) * 3),
            ("proteins", ((2, 3), (4, 3)) * 3, ((4, 3), (2, 3)) * 3),
            ("tensordict", ((3, 2),) * 6, ((2, 2),) * 6),
        ],
        ids=["atoms", "bonds", "rows_of_rows", "total"],
    )
    def test_binary_with_other_counts(self, op, kind, sizes, others):
        batch = _batch(_double(_samples(kind, sizes)))
        other = _batch(_double(_samples(kind, others)))
        with pytest.raises(RuntimeError):
            op(batch, other)
        assert _flat(batch).keys() == _flat(other).keys()

    @pytest.mark.parametrize("dtype", [torch.bool, torch.int64], ids=str)
    @pytest.mark.parametrize("op", [operator.and_, operator.or_, operator.xor])
    def test_bitwise(self, op, dtype):
        x, mask = torch.tensor([1, 0, 1, 0, 1]).to(dtype), torch.tensor([1, 0, 1])
        rows = TensorDict(x=x, batch_size=[5])
        want = op(x, mask.to(dtype)[torch.tensor([0, 1, 1, 2, 2])])
        # as many rows as elements, too
        square = Packed(rows[:3], counts=[1, 2, 0])
        for entry, right in (
            (Packed(rows, counts=[1, 2, 2]), want),
            (square, op(x[:3], mask.to(dtype)[torch.tensor([0, 1, 1])])),
        ):
            batch = TensorDict(a=entry, batch_size=[3])
            lazy = lazy_stack(list(batch.unbind(0)))
            for other in (mask.to(dtype), mask.to(dtype).numpy()):
                if op is not operator.and_ and not isinstance(other, Tensor):
                    continue  # False for a plain tensordict, too
                pairs = [(batch, other), (batch.clone(), other)]
                if isinstance(other, Tensor):
                    pairs += [(other, batch), (lazy, other)]
                for a, b in pairs:
                    assert _dense(op(a, b))["a", "rows", "x"].equal(right)
                assert op(entry, other).rows["x"].equal(right)
            other = TensorDict(a=torch.ones_like(entry), batch_size=[3])
            assert op(batch, other)["a", "rows", "x"].equal(op(x[: len(right)], 1))
            with pytest.raises(RuntimeError, match="numbers of rows"):
                op(batch, other[torch.tensor([1, 0, 2])])
        named = TensorDict(a=square, batch_size=[3], names=["n"]).lock_()
        assert (named & mask.to(dtype)).names == ["n"]

    def test_arrays(self):
        rows = TensorDict(x=torch.arange(1.0, 5.0), batch_size=[4])
        batch = TensorDict(a=Packed(rows, counts=[[1], [3]]), batch_size=[2, 1])
        for value in ([[3.0]], [[3.0], [4.0]]):
            other = torch.tensor(value).expand(2, 1)
            want = rows["x"] % batch["a"].per_row(other)
            for td in (batch, batch["a"]):
                out = td % np.array(value)
                got = out.get("a", out).rows["x"]
                assert got.equal(want)

    def test_ternary(self):
        samples, others = _double(_samples()), _double(_samples())
        batch, other = _batch(samples), _batch(others)
        x = torch.rand(6, dtype=torch.float64) + 0.1
        want = [
            _plain(s) + _plain(o) * v for s, o, v in zip(samples, others, x.tolist())
        ]
        for out in (
            batch.addcmul(other, x),
            torch.addcmul(batch, x, other),
            batch.clone().addcmul_(other, x),
            batch.addcdiv(other, 1 / x),
            batch.clone().addcdiv_(other, 1 / x),
        ):
            _assert_values(out, want, samples)

    def test_nested_names(self):
        seen = []
        _batch(_samples("nested")).named_apply(
            lambda name, x: seen.append(name), nested_keys=True
        )
        assert ("system", "inner", "atoms", "rows", "pos") in seen
        assert len(seen) == len(set(seen)) == 6

    @pytest.mark.parametrize(
        "fn", [torch.rand_like, torch.randn_like, torch.empty_like]
    )
    def test_new_values(self, fn):
        batch = _batch(_double(_samples()))
        out = fn(batch)
        shapes = {key: x.shape for key, x in _flat(batch).items()}
        assert {key: x.shape for key, x in _flat(out).items()} == shapes
        assert out.atoms.counts.equal(batch.atoms.counts)

    @pytest.mark.parametrize("name", ["new_zeros", "new_ones", "new_full", "new_empty"])
    def test_new_shapes(self, name):
        args = ((6,), 1.0) if name == "new_full" else ((6,),)
        for batch in (_batch(_samples()), _batch(_samples("tensordict"))):
            with pytest.raises(NotImplementedError, match=rf"{name}\(\) would"):
                getattr(batch, name)(*args)

    def test_requires_grad(self):
        batch = _batch(_double(_samples()))
        assert batch.requires_grad_() is batch
        pos = batch.atoms.rows.pos
        (batch * batch).atoms.rows.pos.sum().backward()
        assert pos.grad.equal(2 * pos.detach())
        assert batch.grad.atoms.rows.pos.equal(pos.grad)
        assert batch.grad.atoms.counts.equal(batch.atoms.counts)
        assert not batch.detach().atoms.rows.pos.requires_grad
        assert not batch.data.atoms.rows.pos.requires_grad

    @pytest.mark.parametrize("shape", [(6,), (2, 3)], ids=str)
    def test_all_any(self, shape):
        batch = _batch(_samples(), shape)
        for name, i in itertools.product(("pos", "kind", "fixed"), (0, 4, 13)):
            ones, zeros = torch.ones_like(batch), torch.zeros_like(batch)
            assert ones.all() and ones.atoms.all()
            assert not zeros.any() and not zeros.atoms.any()
            ones.atoms.rows.get(name)[i] = 0
            zeros.atoms.rows.get(name)[i] = 1
            assert not ones.all() and not ones.atoms.all()
            assert zeros.any() and zeros.atoms.any()

    @pytest.mark.parametrize(
        "name",
        "sum mean prod nansum nanmean std var amax amin max min logsumexp softmax "
        "all any quantile norm".split(),
    )
    def test_reductions(self, name):
        args = {"quantile": (0.5, 0), "norm": ()}.get(name, (0,))
        batch = _batch(_double(_samples("tensordict")))
        for td in (batch, batch["atoms"]):
            with pytest.raises(NotImplementedError, match="segment_reduce"):
                getattr(td, name)(*args)
            if name in ("sum", "mean", "std", "var"):
                with pytest.raises(NotImplementedError, match="segment_reduce"):
                    getattr(torch, name)(td, 0)
                with pytest.raises(NotImplementedError, match="segment_reduce"):
                    getattr(td, name)()

    # What a batch of test_default holds: an ordinary entry "e", and an entry "a"
    # with these fields.
    _PARTS = {
        "nothing": {},
        "e": {"e": None},
        "a": {"a": "x"},
        "a without fields": {"a": ""},
        "a with another field": {"a": "y"},
        "e and a": {"e": None, "a": "xy"},
    }

    def _part(self, name, start):
        td, values = TensorDict(batch_size=[3]), torch.arange(3) % 2 + start
        for key, fields in self._PARTS[name].items():
            if fields is not None:
                rows = {field: values + i for i, field in enumerate(fields)}
                # as many rows as samples, so that the rows fit without counts
                rows = TensorDict(rows, batch_size=[3])
                td[key] = Packed(rows, counts=[1, 0, 2])
            else:
                td[key] = values
        return td

    @pytest.mark.parametrize("other", _PARTS)
    @pytest.mark.parametrize("mine", _PARTS)
    def test_default(self, mine, other):
        a, b, default = self._part(mine, 1), self._part(other, 2), torch.tensor(1)
        for op in (
            "add sub mul div pow maximum minimum clamp_max clamp_min bitwise_and "
            "logical_and"
        ).split():
            got = getattr(a, op)(b, default=default)
            assert all(type(x) is Packed for k, x in got.items() if k == "a"), op
            for x, y, z in zip(a.unbind(0), b.unbind(0), got.unbind(0)):
                want = getattr(_plain(x), op)(_plain(y), default=default)
                want = {key: x.tolist() for key, x in want.items(True, True)}
                assert {k: v.tolist() for k, v in _plain(z).items(True, True)} == want

    @pytest.mark.parametrize("swap", [False, True])
    def test_default_per_sample(self, swap):
        # it would line up with the rows, as one value for each
        a, b = self._part("e", 1), self._part("a", 2)
        a, b = (b, a) if swap else (a, b)
        with pytest.raises(NotImplementedError, match="without dims"):
            a.add(b, default=torch.arange(3))

    @pytest.mark.parametrize("missing", ["a", "x", "m", "inner", "e"])
    def test_default_names(self, missing):
        # what only b has takes the names of a, as an ordinary entry does
        def make(name):
            inner = TensorDict(z=torch.arange(2), batch_size=[2])
            rows = TensorDict(
                x=torch.arange(3),
                m=TensorDict(y=torch.arange(3)),
                inner=Packed(inner, counts=[2, 0, 0]),
                batch_size=[3],
                names=[name],
            )
            a = Packed(rows, counts=[1, 0, 2])
            return TensorDict(a=a, e=torch.arange(3), batch_size=[3], names=[name])

        a, b = make("mine"), make("other")
        del a[missing if missing in "ae" else ("a", "rows", missing)]
        got = a.add(b, default=torch.tensor(0))
        assert got.names == got["a"].names == ["mine"]
        rows = got["a"].rows
        assert rows.names == ["other" if missing == "a" else "mine"]
        assert rows["m"].names == rows["inner"].names == rows.names
        got, want = (dict(_plain(td).items(True, True)) for td in (got, b))
        assert got.keys() == want.keys()
        for key, value in want.items():
            assert got[key].equal(value if missing in key else 2 * value)

    def test_default_beside_a_lazy_stack(self):
        def sample(i):
            rows = TensorDict(y=torch.arange(i), batch_size=[i])
            return TensorDict(x=torch.tensor(i), p=Packed(rows))

        def make(stack):
            return TensorDict(n=stack([sample(1), sample(2)]), batch_size=[2])

        a, b, default = make(lazy_stack), make(torch.stack), torch.tensor(0)
        # the members of the stack do not pair with the dense entry of b
        with pytest.raises(RuntimeError, match="Cannot pair"):
            a.add(b, default=default)
        # an entry elsewhere is no obstacle
        n, p = a["n"].select("x"), b["n", "p"]
        a, b = (TensorDict(n=n, batch_size=[2]) for _ in range(2))
        b["p"] = p
        assert tensordict.assert_close(a.add(b, default=default)["p"], p)
        # nor do the samples of b, if a joins them
        b = lazy_stack([TensorDict(n=sample(i)) for i in (1, 2)])
        with pytest.raises(NotImplementedError, match="lazy stack"):
            make(lazy_stack).add(b, default="intersection")


class TestMask:
    @pytest.mark.parametrize("shape", [(6,), (2, 3)], ids=str)
    def test_where(self, shape, kind):
        samples, others = _samples(kind), _samples(kind)
        batch, other = _batch(samples, shape), _batch(others, shape)
        mask, ids = _MASK.reshape(shape), torch.arange(6).reshape(shape)
        want = torch.where(mask, ids, ids + 6)
        for out in (batch.where(mask, other), torch.where(mask, batch, other)):
            _assert_batch(out, samples + others, want)
        _assert_batch(batch, samples, ids)
        _assert_batch(other, others, ids)

    # The second: as many rows as elements, so that a mask over the batch fits the rows
    @pytest.mark.parametrize("sizes", [SIZES, ((2, 1), (0, 1), (1, 1)) * 2], ids=str)
    @pytest.mark.parametrize("shape", [(6,), (2, 3)], ids=str)
    def test_number(self, sizes, shape, kind):
        samples = _samples(kind, sizes)
        batch, mask = _batch(samples, shape), _MASK.reshape(shape)
        for td, members in (
            (batch, samples),
            (_entry(batch).clone(), [_entry(s) for s in samples]),
        ):
            flats = [_flat(s) if m else _filled(s, 1) for s, m in zip(members, _MASK)]
            promoted = [
                {
                    k: x if k[-1] == "counts" else torch.where(x == x, x, 1)
                    for k, x in f.items()
                }
                for f in flats
            ]
            _assert_flat(_flat(td.where(mask, 1)), promoted)
            _assert_flat(_flat(td.masked_fill(~mask, 1)), flats)
            _assert_batch(td, members, torch.arange(6).reshape(shape))
            assert td.masked_fill_(~mask, 1) is td
            _assert_flat(_flat(td), flats)


def _in_place_forms():
    """Batches in which ``x`` of element ``i`` and all its rows are ``i + 1``."""

    class Holder(TensorClass):
        atoms: Packed
        x: Tensor

    def sample(i):
        n, x = (2, 1, 3, 1)[i], torch.tensor(i + 1.0)
        rows = TensorDict(x=x.expand(n).clone(), batch_size=[n])
        return TensorDict(atoms=Packed(rows), x=x)

    def batch():
        return torch.stack([sample(i) for i in range(4)])

    def nested(td):
        return TensorDict(g=td, x=torch.arange(1.0, 5.0), batch_size=[4])

    return {
        "tensordict": batch,
        "tensorclass": lambda: Holder.from_tensordict(batch()),
        "2d": lambda: batch().reshape(2, 2),
        "locked": lambda: batch().lock_(),
        "nested": lambda: nested(batch()),
        "lazy": lambda: lazy_stack([sample(i) for i in range(4)]),
        "lazy_2d": lambda: lazy_stack(list(batch().reshape(2, 2).unbind(1)), 1),
        "lazy_nested": lambda: nested(lazy_stack([sample(i) for i in range(4)])),
    }


_FORMS = _in_place_forms()


def _in_step(td):
    """The value of each element, after a check that all its rows have it."""
    td = td.contiguous()
    x = td.get("x").reshape(-1)
    inner = td.get("g", td)
    atoms = inner.get("atoms")
    assert inner.get("x").reshape(-1).equal(x)
    assert atoms.batch_size == td.batch_size
    assert atoms.counts.reshape(-1).tolist() in (
        [2, 1, 3, 1],
        [1, 2, 1, 3],
        [3, 1, 2, 1],
    )
    assert atoms.rows["x"].equal(x.repeat_interleave(atoms.counts.reshape(-1)))
    return x.tolist()


def _each(td, *extra):
    return torch.arange(1.0, 5.0).reshape(*extra, *td.batch_size)


_IN_PLACE = {
    "number": lambda td: td.mul_(2.0),
    "tensor": lambda td: td.add_(_each(td)),
    "operator": lambda td: operator.imul(td, _each(td)),
    "zero": lambda td: td.zero_(),
    "apply_": lambda td: td.apply_(lambda x: x + 1),
    "apply_inplace": lambda td: td.apply(lambda x: x + 1, inplace=True),
    "apply_out": lambda td: td.apply(lambda x: x + 1, out=td),
    "where_out": lambda td: td.where(_each(td) > 2, td * 3, out=td),
    "masked_fill": lambda td: td.masked_fill_(_each(td) > 2, 9.0),
    "fill": lambda td: [td.fill_(key, 7.0) for key in td.keys()],
    "fill_leaf": lambda td: [
        td.fill_(key, 7.0) for key in list(td.keys(True, True, is_leaf=None))
    ],
    "index_number": lambda td: operator.setitem(td, 0, 5.0),
    "index": lambda td: operator.setitem(td, slice(0, 1), td[0:1] * 3),
    "mask": lambda td: operator.setitem(td, _each(td) > 2, td[_each(td) > 2] * 3),
    "update_": lambda td: td.update_(td * 2),
    "update": lambda td: td.update(td * 2),
    "copy_": lambda td: td.copy_(td * 2),
    "view_int": lambda td: td[0].mul_(5.0),
    "view_slice": lambda td: td[1:].mul_(5.0),
    "view_split": lambda td: [t.mul_(i + 2.0) for i, t in enumerate(td.split(1))],
    "view_unbind": lambda td: [t.mul_(i + 2.0) for i, t in enumerate(td.unbind(0))],
    "view_reshape": lambda td: td.reshape(-1).mul_(5.0),
    "view_unsqueeze": lambda td: td.unsqueeze(0).mul_(5.0),
    "roll": lambda td: td.roll(1, 0, inplace=True),
    "contiguous": lambda td: td.contiguous(inplace=True),
    "share": lambda td: td.share_memory_(),
    # a nested lazy stack expands to copies, also of tensors
    "expand": lambda td: "g" in td.keys() or td.expand(1, *td.batch_size).mul_(5.0),
    **{
        f"broadcast_{name}": lambda td, name=name: (
            "g" in td.keys() or getattr(td, name)(_each(td, 1))
        )
        for name in "add_ sub_ mul_ div_ pow_ maximum_ minimum_ clamp_min_ clamp_max_".split()
    },
    "broadcast_lerp_": lambda td: (
        "g" in td.keys() or td.lerp_(_each(td, 1), _each(td, 1))
    ),
}


@pytest.mark.parametrize("form", _FORMS)
class TestInPlace:
    @_params(_IN_PLACE)
    def test_in_step(self, op, form):
        # The rows get what the other entries get, or the call raises, and then
        # nothing has changed. Or it warns that a lazy stack stays as it was (#4178)
        td = _FORMS[form]()
        before = _in_step(td)
        try:
            op(td)
        except (NotImplementedError, RuntimeError, FutureWarning):
            assert _in_step(td) == before
        _in_step(td)

    @pytest.mark.parametrize("name", ["add_", "pow_", "maximum_", "clamp_max_"])
    def test_wider_operand(self, name, form):
        td = _FORMS[form]()
        parts = [td] if form.startswith("lazy") else [td, td.get("g", td).get("atoms")]
        for part in parts:
            with pytest.raises(RuntimeError):
                getattr(part, name)(torch.ones(3, *td.batch_size))
        assert _in_step(td) == [1, 2, 3, 4]

    @pytest.mark.parametrize(
        "name", ["add_", "maximum_", "minimum_", "clamp_max_", "clamp_min_"]
    )
    def test_other_counts_in_the_other_layout(self, name, form):
        # a lazy stack and a dense batch: nothing is written, not even "x"
        td = _FORMS[form]()
        other = (_FORMS[form]().contiguous() * 9).flip(0)
        if not form.startswith("lazy"):
            other = lazy_stack(list(other.unbind(0)))
        with pytest.raises(RuntimeError, match="numbers of rows|lazy stack"):
            getattr(td, name)(other)
        assert _in_step(td) == [1, 2, 3, 4]

    def test_works(self, form):
        td = _FORMS[form]()
        td.mul_(2.0).add_(_each(td))
        assert _in_step(td) == [3, 6, 9, 12]
        td[0] = 0.0
        assert 0 in _in_step(td)


def _writes_of(td, value):
    """The ways to write ``value``, of the batch size of ``td``."""
    whole = (slice(None),)
    writes = {
        "setitem": lambda: operator.setitem(td, whole[0], value),
        "setitem_index": lambda: operator.setitem(td, torch.arange(len(td)), value),
        "update": lambda: td.update(value),
        "update_inplace": lambda: td.update(value, inplace=True),
        "update_clone": lambda: td.update(value, clone=True),
        "update_dict": lambda: td.update(dict(value.items())),
        "update_": lambda: td.update_(value),
        "copy_": lambda: td.copy_(value),
        "update_at_": lambda: td.update_at_(value, slice(None)),
        "update_at_one": lambda: td.update_at_(value[0], 0),
        "copy_at_": lambda: td.copy_at_(value, slice(None), fast=False),
        "apply_": lambda: td.apply_(lambda _, new: new, value),
        "apply_inplace": lambda: td.apply(lambda _, new: new, value, inplace=True),
        "named_apply_inplace": lambda: td.named_apply(
            lambda _, __, new: new, value, inplace=True
        ),
    }
    if not tensordict.is_tensorclass(td):
        writes["update_keys"] = lambda: td.update_(value, keys_to_update=[*td.keys()])
    return writes


_WRITE_NAMES = [*_writes_of(TensorDict(batch_size=[1]), None)]


class TestRefusedWrites:
    """If a ``Packed`` entry of the value does not fit, nothing is written, in any entry."""

    FORMS = {
        "tensorclass": lambda td: Crystal.from_tensordict(td),
        "tensordict": lambda td: td,
        "lazy": lambda td: lazy_stack(list(td.unbind(0))),
        "nested": lambda td: TensorDict(g=td, first=td["energy"], batch_size=[6]),
    }

    @staticmethod
    def _value(change=None):
        value = _batch(_samples()).to_tensordict()
        if change is not None:
            change(value)
        return value

    @pytest.mark.parametrize("form", FORMS)
    @pytest.mark.parametrize("name", _WRITE_NAMES)
    def test_other_counts(self, form, name):
        # the bonds differ, which come after the cell and the atoms
        td = self.FORMS[form](self._value())
        other = self._value(
            lambda v: v.set("bonds", _reordered(v)["bonds"], inplace=False)
        )
        write = _writes_of(td, self.FORMS[form](other)).get(name)
        if write is None:
            pytest.skip("not for a tensorclass")
        before = _flat(td.contiguous().clone())
        with pytest.raises(RuntimeError):
            write()
        _assert_flat(_flat(td.contiguous()), [before])

    @pytest.mark.parametrize("form", ["tensordict", "lazy", "nested"])
    @pytest.mark.parametrize(
        "change",
        [
            lambda v: v.set("new", Packed(_atoms(6), counts=[1] * 6)),
            lambda v: v.set("bonds", torch.ones(6)),
            lambda v: v.set("bonds", TensorDict(ends=torch.ones(6), batch_size=[6])),
            lambda v: v.set("energy", v["atoms"]),
        ],
        ids=["new", "tensor", "tensordict", "packed_for_tensor"],
    )
    def test_other_kinds_at_an_index(self, form, change):
        td, value = (
            self.FORMS[form](self._value()),
            self.FORMS[form](self._value(change)),
        )
        before = _flat(td.contiguous().clone())
        for index in (slice(None), 0, torch.arange(6)):
            with pytest.raises((KeyError, RuntimeError)):
                td[index] = value[index]
            _assert_flat(_flat(td.contiguous()), [before])
            with pytest.raises((KeyError, RuntimeError)):
                td.update_at_(value[index], index)
            _assert_flat(_flat(td.contiguous()), [before])

    def test_keys_that_cannot_be_written(self):
        # the check leaves them to the write, whose errors are those of a
        # process without an entry
        packed = Packed(_atoms(3), counts=[1, 2])
        td = TensorDict(a=torch.zeros(2), batch_size=[2])
        with pytest.raises(KeyError, match="already present"):
            td.update({"b": torch.ones(2), ("a", "c"): torch.ones(2), "p": packed})
        assert td["b"].tolist() == [1, 1]
        with pytest.raises(KeyError, match="Only NestedKeys"):
            td.update({(): torch.ones(2), "p": packed})

    def test_update_with_what_is_no_key(self):
        # update_ takes it for every entry until 0.18, and update refuses it
        packed = Packed(TensorDict(x=torch.ones(3), batch_size=[3]), counts=[1, 2])
        td = TensorDict(a=torch.zeros(2), p=packed.clone(), batch_size=[2])
        value = TensorDict(a=torch.ones(2), p=packed.flip(0), batch_size=[2])
        with pytest.raises(RuntimeError, match="NestedKey"):
            td.update(value, keys_to_update=[3])
        with pytest.raises(RuntimeError, match="numbers of rows"):
            td.update_(value, keys_to_update=[3])
        assert td["a"].tolist() == [0, 0]
        value["p"] = packed * 2
        with pytest.warns(FutureWarning, match="is not a key"):
            td.update_(value, keys_to_update=[3])
        assert td["a"].tolist() == [1, 1]
        assert td["p", "rows", "x"].tolist() == [2, 2, 2]

    def test_dict_of_nested_tuples(self):
        td = TensorDict(g=self.FORMS["nested"](self._value()), batch_size=[6])
        other = self._value(
            lambda v: v.set("bonds", _reordered(v)["bonds"], inplace=False)
        )
        with pytest.raises(RuntimeError, match="numbers of rows"):
            td.update({(("g", "g"), "bonds"): other["bonds"]})

    def test_value_without_an_entry(self):
        # the entry refuses it, after the entries before it were written, as with
        # any other value that does not fit
        batch, tensor = self._value(), torch.ones(6)
        td = self.FORMS["nested"](batch)
        before = _flat(batch["bonds"].clone())
        for write in (
            lambda: td.update_({("g", "bonds"): tensor}),
            lambda: td.update_at_({("g", "bonds"): tensor}, slice(None)),
            lambda: batch.update({"bonds": {"ends": tensor}}),
            lambda: operator.setitem(batch, slice(0, 2), {"bonds": tensor[:2]}),
            lambda: operator.setitem(batch, 0, {"bonds": {}}),
            lambda: operator.setitem(batch, 0, {"bonds": {"ends": tensor[0]}}),
        ):
            with pytest.raises(_ERRORS):
                write()
            _assert_flat(_flat(batch["bonds"]), [before])

    @pytest.mark.parametrize("nested", [False, True])
    def test_new_entry_at_an_index(self, nested):
        td = TensorDict(x=torch.zeros(2), batch_size=[2])
        new = Packed(_atoms(3), counts=[1, 2])
        if nested:
            new = TensorDict(a=new, batch_size=[2])
        value = TensorDict(x=torch.ones(2), new=new, batch_size=[2])
        for write in (
            lambda: operator.setitem(td, slice(None), value),
            lambda: td.update_at_(value, slice(None)),
            lambda: td._get_sub_tensordict(torch.tensor([0, 1])).update(value),
        ):
            with pytest.raises(RuntimeError, match="at a new key"):
                write()
            assert list(td.keys()) == ["x"] and not td["x"].any()

    def test_new_tensor_at_an_index(self):
        batch = _batch(_samples("tensordict"))
        value = batch[1:3].clone().set("mass", torch.ones(2))
        batch[1:3] = value
        assert batch["mass"].tolist() == [0, 1, 1, 0, 0, 0]

    @pytest.mark.parametrize("lazy_value", [False, True])
    @pytest.mark.parametrize(
        "form", ["dense", "index_tensor", "mask", "lazy", "lazy_of_lazy"]
    )
    @pytest.mark.parametrize("name", _WRITE_NAMES)
    def test_sub_tensordict_writes(self, name, form, lazy_value):
        # A write of a view reaches the rows too, or changes nothing
        works = name.startswith(("update", "copy_")) and not name.startswith(
            ("update_at", "copy_at", "update_dict" if lazy_value else "update_at")
        )
        for fits in (True, False):
            batch = self._value().reshape(3, 2)
            value = batch[1:3].clone().zero_()
            want = [_flat(batch[:1]), _flat(value)]
            before = _flat(batch.clone())
            if not fits:  # the bonds come after the cell and the atoms
                bonds = value["bonds"].rows
                value["bonds"] = Packed(bonds, counts=[[len(bonds), 0], [0, 0]])
            td, index = batch, slice(1, 3)
            if form.startswith("lazy"):
                rows = [lazy_stack(list(row)) if "of" in form else row for row in batch]
                td = lazy_stack(rows)
            elif form != "dense":
                index = torch.tensor([1, 2] if form == "index_tensor" else [0, 1, 1])
                index = index if form == "index_tensor" else index.bool()
            if lazy_value:
                value = lazy_stack(list(value.unbind(1)), 1)
            view = td._get_sub_tensordict(index)
            if works and fits:
                _writes_of(view, value)[name]()
                _assert_flat(_flat(td.contiguous()), want)
                continue
            with pytest.raises((NotImplementedError, RuntimeError)):
                _writes_of(view, value)[name]()
            _assert_flat(_flat(td.contiguous()), [before])

    @pytest.mark.parametrize(
        "call",
        [
            lambda td, lazy: td.apply_(torch.add, lazy),
            lambda td, lazy: td.named_apply(lambda _, x, y: x + y, lazy, inplace=True),
            lambda td, lazy: td.lerp_(lazy, 0.5),
            lambda td, lazy: td.maximum_(lazy),
            lambda td, lazy: td.minimum_(lazy),
            lambda td, lazy: td.clamp_max_(lazy),
            lambda td, lazy: td.clamp_min_(lazy),
            lambda td, lazy: td.apply(torch.neg, out=lazy),
            lambda td, lazy: td.named_apply(lambda _, x: -x, out=lazy),
            lambda td, lazy: td.where(torch.arange(6) > 2, td, out=lazy),
        ],
        ids="apply_ named_apply_inplace lerp_ maximum_ minimum_ clamp_max_ clamp_min_ "
        "apply_out named_apply_out where_out".split(),
    )
    def test_dense_and_lazy(self, call):
        # What cannot read the entries of a lazy stack raises before it writes
        td = self._value().apply(lambda x: x.double().abs() + 1)
        lazy = lazy_stack([-td[0], *(td[i] * 2 for i in range(1, 6))])
        before = [_flat(td.clone())], [_flat(lazy.contiguous())]
        with pytest.raises(NotImplementedError, match="lazy stack"):
            call(td, lazy)
        _assert_flat(_flat(td), before[0])
        _assert_flat(_flat(lazy.contiguous()), before[1])

    @pytest.mark.parametrize(
        "keys", [None, [("n", "cell")], [("n", "atoms"), ("n", "cell")]], ids=str
    )
    @pytest.mark.parametrize("source", ["dense", "rows", "columns", "both"])
    @pytest.mark.parametrize("dest", ["dense", "rows", "columns", "both"])
    def test_update_of_nested_lazy_stacks(self, dest, source, keys):
        stacks = {
            "dense": lambda td: td.clone(),
            "rows": lambda td: lazy_stack(list(td.unbind(0))),
            "columns": lambda td: lazy_stack(list(td.unbind(1)), 1),
            "both": lambda td: lazy_stack([lazy_stack(list(row)) for row in td]),
        }
        batch = self._value().reshape(2, 3)
        new = batch.apply(lambda x: x.flip(-1))
        td = TensorDict(n=stacks[dest](batch.clone()), batch_size=[2])
        value = TensorDict(n=stacks[source](new), batch_size=[2])
        want = _flat(batch)
        names = [key[1] for key in keys] if keys else batch.keys()
        if source in ("dense", dest) or "atoms" not in names:
            td.update_(value, keys_to_update=keys)
            want.update({key: x for key, x in _flat(new).items() if key[0] in names})
        else:
            # the members would write into copies of the rows
            with pytest.raises(NotImplementedError, match="lazy stack"):
                td.update_(value, keys_to_update=keys)
        _assert_flat(_flat(td["n"].contiguous()), [want])

    @pytest.mark.parametrize("source", ["with_entry", "without", "other_keys"])
    @pytest.mark.parametrize("dest", ["with_entry", "without", "lazy"])
    @pytest.mark.parametrize(
        "name", ["update", "update_inplace", "update_", "update_at_", "setitem"]
    )
    def test_nested_lazy_value(self, name, dest, source):
        # It is not joined: a part of it was lost. The write goes from sample to
        # sample, or raises and leaves td["n"] as it is
        batch = self._value()
        zero = batch.clone().zero_()
        n = batch.clone() if dest != "without" else batch.select("energy").clone()
        if dest == "lazy":
            n = lazy_stack(list(n.unbind(0)))
        td = TensorDict(x=torch.zeros(6), n=n, batch_size=[6])
        new = list(zero.unbind(0))
        if source != "with_entry":
            new = [sample.select("energy") for sample in new]
        if source == "other_keys":
            new[1]["mass"] = torch.ones(())
        value = TensorDict(x=torch.ones(6), n=lazy_stack(new), batch_size=[6])
        update = name in ("update", "update_inplace")
        if dest != "lazy" and source == "with_entry" or update and dest == "with_entry":
            with pytest.raises(NotImplementedError, match="lazy stack.*contiguous"):
                _writes_of(td, value)[name]()
            _assert_flat(_flat(td["n"]), [_flat(n)])
            if source == "with_entry":
                assert td["x"].tolist() == [0] * 6
            return
        _writes_of(td, value)[name]()
        assert td["x"].tolist() == [1] * 6
        for i, sample in enumerate(td["n"].unbind(0)):
            assert sample["energy"] == 0
            if dest != "without":
                want = (zero if source == "with_entry" else batch)["atoms"][i]
                _assert_flat(_flat(sample["atoms"]), [_flat(want)])
            if source == "other_keys" and update:
                assert ("mass" in sample.keys()) == (i == 1)

    @pytest.mark.parametrize("index", [0, (0, slice(1, 3)), (_ALL, 1)], ids=str)
    @_params(
        {
            "setitem": operator.setitem,
            "update_at_": lambda td, index, value: td.update_at_(value, index),
            "view.update_": lambda td, index, value: td._get_sub_tensordict(
                index
            ).update_(value),
            "view.update": lambda td, index, value: td._get_sub_tensordict(
                index
            ).update(value),
        }
    )
    def test_nested_lazy_value_at_an_index(self, op, index, request):
        batch = self._value().reshape(2, 3)
        td = TensorDict(x=batch["energy"].clone(), n=batch, batch_size=[2, 3])
        value = td.clone().zero_()[index]
        value["n"] = lazy_stack(list(value["n"].unbind(0)))
        want, lazy = td.clone(), lazy_stack(list(td.clone().unbind(0)))
        # update() through a view would join the stack when it reaches it
        view_update = request.node.name.count("view.update-")
        if index == (_ALL, 1) and not view_update:
            want[index] = 0  # each member takes one of the value
            op(lazy, index, value)
        else:
            # it is refused before another entry is written
            with pytest.raises(NotImplementedError, match="lazy stack"):
                op(lazy, index, value)
        _assert_flat(_flat(lazy.contiguous()), [_flat(want)])

    def test_lazy_rows(self):
        # The rows cannot become a lazy stack, not even a part of them
        for inplace in (False, True):
            batch = self._value()
            before = _flat(batch["atoms"].clone())
            rows = lazy_stack(list((batch["atoms"].rows * 2).unbind(0)))
            with pytest.raises(NotImplementedError, match="lazy stack.*contiguous"):
                batch.update({"atoms": {"rows": rows}}, inplace=inplace)
            assert type(batch["atoms"].rows) is TensorDict
            _assert_flat(_flat(batch["atoms"]), [before])

    def test_strings_beside_an_entry(self):
        # The members of a lazy stack without entries are written as ever
        def make(value, other_keys=False):
            m = [TensorDict(q=torch.tensor(value)) for _ in range(3)]
            n = [TensorDict(x=torch.tensor(value)) for _ in range(3)]
            n[0]["y"] = torch.tensor(value)
            rows = TensorDict(z=torch.full((3,), value), batch_size=[3])
            td = TensorDict(m=lazy_stack(m), s=f"s{value}", batch_size=[3])
            td["a"] = Packed(rows, counts=[1, 0, 2])
            td["n"] = TensorDict(
                x=torch.full((3,), value), y=torch.full((3,), value), batch_size=[3]
            )
            if other_keys:
                td["n"] = lazy_stack(n)
            return td

        td = make(0.0)
        td.update_(make(1.0, other_keys=True))
        assert td["s"] == "s1.0"
        assert td["n", "x"].tolist() == td["m", "q"].tolist() == [1, 1, 1]
        assert td["a", "rows", "z"].tolist() == [1, 1, 1]

    @pytest.mark.parametrize("dim", [0, 1])
    @pytest.mark.parametrize("keys", [None, ["n"]], ids=str)
    def test_strings_in_a_nested_lazy_stack(self, keys, dim):
        # They are written after the tensors, and must not raise then
        def make(value, dim=None):
            rows = TensorDict(x=torch.full((8,), value), batch_size=[8])
            rows["tag"] = NonTensorData(f"rows{value}", batch_size=[8])
            n = TensorDict(p=Packed(rows, counts=[[1, 0, 2], [3, 1, 1]]), s=f"s{value}")
            n.batch_size = [2, 3]
            if dim is not None:
                n = lazy_stack(list(n.unbind(dim)), dim)
            return TensorDict(n=n, y=torch.full((2, 3), value), batch_size=[2, 3])

        td = make(0.0, dim)
        td.update_(make(1.0), keys_to_update=keys)
        assert td["y"].unique().tolist() == [1.0 if keys is None else 0.0]
        for member in td["n"].tensordicts:
            rows = member["p"].rows
            assert (rows["x"] == 1).all() and member["s"] == "s1.0"
            assert rows.get("tag").tolist() in ("rows1.0", ["rows1.0"] * len(rows))

    @_params(
        {
            "add": lambda td, other: td + other,
            "add_": lambda td, other: td.add_(other),
            "maximum": lambda td, other: td.maximum(other),
            "copy_": lambda td, other: td.copy_(other),
            "update_": lambda td, other: td.update_(other),
        }
    )
    def test_beside_lazy_stacks_along_other_dims(self, op):
        batch = _batch(_samples("tensordict"), (2, 3)).select("energy", "atoms")
        batch = batch.apply(lambda x: x.double())

        def make(batch, dim):
            n = TensorDict(x=batch["energy"].clone(), batch_size=[2, 3])
            n = lazy_stack(list(n.unbind(dim)), dim)
            return TensorDict(n=n, batch=batch.clone(), batch_size=[2, 3])

        got = op(make(batch, 0), make(batch * 3, 1)).contiguous()
        _assert_flat(_flat(got["batch"]), [_flat(op(batch.clone(), batch * 3))])
        assert got["n", "x"].equal(got["batch", "energy"])

    def test_view_of_a_view(self):
        batch = self._value()
        before = _flat(batch.clone())
        view = batch._get_sub_tensordict(slice(1, 5))._get_sub_tensordict(slice(0, 2))
        for name in ("update", "update_"):
            with pytest.raises(NotImplementedError, match="view"):
                getattr(view, name)(batch[1:3].clone().zero_())
            _assert_flat(_flat(batch), [before])

    def test_sub_tensordict(self):
        # It has no view of the rows, and works on the other entries
        batch = _batch(_samples("tensordict"))
        want = _flat(batch)
        view = batch._get_sub_tensordict(slice(1, 3))
        assert view["energy"].equal(batch["energy"][1:3])
        _assert_flat(_flat(view["atoms"]), [_flat(batch["atoms"][1:3])])
        pos = ("atoms", "rows", "pos")
        for call in (
            lambda: view[pos],
            lambda: view.zero_(),
            lambda: view.masked_fill_(torch.tensor([True, False]), 0.0),
            lambda: view.select("atoms").zero_(),
            lambda: view.select("atoms").add_(1),
            lambda: view.select("atoms").to_tensordict(),
            lambda: view.set_(pos, torch.zeros(5, 3)),
        ):
            with pytest.raises(NotImplementedError, match="Packed"):
                call()
            _assert_flat(_flat(batch), [want])
        view.update_({"atoms": batch["atoms"][1:3] * 0})
        written = (batch[pos] == 0).all(-1)
        element = batch["atoms"].batch_index
        assert written.equal((element == 1) | (element == 2))

    @pytest.mark.parametrize(
        "mapping",
        [collections.UserDict, collections.ChainMap, types.MappingProxyType],
    )
    def test_sub_tensordict_takes_any_mapping(self, mapping):
        # As a dict, once the process has an entry: also into a tensordict without
        # one, such as a slice of an HDF5 file
        Packed(_atoms(1))
        batch = _batch(_samples("tensordict"))
        plain = TensorDict(
            x=torch.zeros(4), n=TensorDict(y=torch.zeros(4)), batch_size=[4]
        )
        values = (
            {"x": torch.ones(2), "n": {"y": torch.ones(2)}},
            {"atoms": batch["atoms"][1:3] * 0, "energy": torch.zeros(2)},
        )
        for td, value in zip((plain, batch), values):
            want = td.clone()
            want._get_sub_tensordict(slice(1, 3)).update(value)
            td._get_sub_tensordict(slice(1, 3)).update(mapping(value))
            _assert_flat(_flat(td), [_flat(want)])

    def test_what_a_view_cannot_write(self):
        # An entry has no view, so its fields are not merged
        batch = self._value()
        want = _flat(batch.clone())
        rows, pos = {"pos": torch.zeros(5, 3)}, ("atoms", "rows", "pos")
        for value in ({"atoms": {"rows": rows}}, {"atoms": 0}, {pos: rows["pos"]}):
            for keys in (None, [pos], ["atoms"]):
                view = batch._get_sub_tensordict(slice(1, 3))
                with pytest.raises(RuntimeError, match="Expected a Packed entry"):
                    view.update(value, keys_to_update=keys)
                _assert_flat(_flat(batch), [want])

    def test_views_and_other_entries(self):
        # Only a key that selects an entry makes it raise
        batch = self._value()
        want, zero = _flat(batch.clone()), batch[1:3].clone().zero_()
        view = batch._get_sub_tensordict(slice(1, 3))
        view_of_view = batch._get_sub_tensordict(slice(0, 4))
        view_of_view = view_of_view._get_sub_tensordict(slice(1, 3))
        view.update_at_(zero[0], 0, keys_to_update=["energy"])
        want[("energy",)][1] = 0
        _assert_flat(_flat(batch), [want])
        view_of_view.update(zero, keys_to_update=["energy"])
        want[("energy",)][2] = 0
        _assert_flat(_flat(batch), [want])
        view_of_view.update_(zero, keys_to_update=["cell"])
        want[("cell",)][1:3] = 0
        _assert_flat(_flat(batch), [want])
        with pytest.raises(NotImplementedError, match="view of the rows"):
            view.update_at_(zero[0], 0, keys_to_update=["energy", "atoms"])
        _assert_flat(_flat(batch), [want])

    @_params(
        {
            "update_at_": lambda view, value: view.update_at_(value, slice(0, 1)),
            "update_at_keys": lambda view, value: view.update_at_(
                value, slice(0, 1), keys_to_update=[("n", "energy"), "x"]
            ),
            "setitem": lambda view, value: view.__setitem__(slice(0, 1), value),
            "set_at_": lambda view, value: [
                view.set_at_(key, value[key], slice(0, 1)) for key in ("n", "x")
            ],
            "view.update_": lambda view, value: view._get_sub_tensordict(
                slice(0, 1)
            ).update_(value, keys_to_update=[("n", "energy"), "x"]),
        }
    )
    @pytest.mark.parametrize(
        "indices",
        [
            (slice(1, 3),),
            (torch.tensor([1, 2]),),
            (torch.tensor([0, 1, 2]), slice(1, 3)),
        ],
        ids=str,
    )
    def test_index_of_a_view_beside_an_entry(self, op, indices):
        # The other entries of a tensordict that holds one are written
        batch = self._value()
        td = TensorDict(n=batch, x=batch["energy"].clone(), batch_size=[6])
        want = _flat(td.clone())
        want[("n", "energy")][1] = want[("x",)][1] = 9
        value = TensorDict(n=batch[:1].select("energy").clone(), batch_size=[1])
        value["x"] = value["n", "energy"] = torch.tensor([9.0])
        view = td
        for index in indices:
            view = view._get_sub_tensordict(index)
        op(view, value)
        _assert_flat(_flat(td), [want])

    def test_nested_tuple_key(self):
        # merges the fields, as a nested dict does
        def make(value, *fields):
            rows = {field: torch.full((3,), value) for field in fields}
            return Packed(TensorDict(rows, batch_size=[3]), counts=[1, 2])

        for new in ({("g", "a"): make(9.0, "p")}, {"g": {"a": make(9.0, "p")}}):
            for kwargs in ({}, {"inplace": True}):
                td = TensorDict(g=TensorDict(a=make(0.0, "p", "q"), batch_size=[2]))
                td.update(new, **kwargs)
                rows = td["g", "a"].rows
                assert (rows["p"] == 9).all() and (rows["q"] == 0).all()

    def test_index_none(self):
        # an index that adds a dim, and not the lack of one
        for td in (_batch(_samples("tensordict")), lazy_stack(_samples("tensordict"))):
            other = _batch(_samples("tensordict"))
            td[None] = other[None]
            _assert_flat(_flat(td), [_flat(other)])
            other = _batch(_samples("tensordict"))
            td.update_at_(other[None], None)
            _assert_flat(_flat(td), [_flat(other)])

    def test_out_of_where(self):
        batch = _batch(_samples("tensordict"))
        out = _reordered(batch).clone()
        want = _flat(out)
        with pytest.raises(RuntimeError, match="numbers of rows"):
            batch.where(_MASK, batch, out=out)
        _assert_flat(_flat(out), [want])

    def test_view_of_the_same_rows(self):
        batch = _batch(_samples("tensordict"))
        before = _flat(batch.clone())
        batch[1:3] = batch[1:3]
        _assert_flat(_flat(batch), [before])


_WRITES = [
    ((6,), index)
    for index in (
        0,
        -1,
        slice(1, 4),
        slice(None, None, 2),
        slice(3, 3),
        [4, 0],
        _MASK,
        ...,
    )
] + [
    ((2, 3), index)
    for index in (1, (0, 2), (_ALL, 1), (_ALL, [2, 0]), _MASK.reshape(2, 3))
]


class TestWrite:
    @pytest.mark.parametrize("shape,index", _WRITES, ids=str)
    def test_write(self, shape, index, kind):
        samples, others = _samples(kind), _samples(kind)
        ids = torch.arange(6).reshape(shape)
        batch, value = _batch(samples, shape), _batch(others, shape)[index]
        want = ids.clone()
        want[index] = ids[index] + 6
        pos = _pos(batch)
        batch[index] = value
        _assert_batch(batch, samples + others, want)
        _assert_batch(value, others, ids[index])
        for number in (0, 1.0, True):
            batch[index] = number
            flats = [
                _filled(s, number) if i > 5 else _flat(s)
                for i, s in zip(want.reshape(-1).tolist(), samples)
            ]
            _assert_flat(_flat(batch), flats)
        assert _pos(batch) is pos

    @pytest.mark.parametrize(
        "sizes",
        [((3, 4), (5, 0)), ((4, 2), (5, 0)), ((5, 2), (3, 0))],
        ids=["bonds", "atoms", "same_total"],
    )
    @pytest.mark.parametrize(
        "index", [slice(0, 2), [0, 1], torch.arange(6) < 2], ids=str
    )
    def test_other_counts(self, index, sizes, kind):
        # The first two samples have 3 and 5 atoms, and 2 and 0 bonds. Nothing is
        # written, not even the cell, which comes first.
        samples = _samples(kind)
        batch, value = _batch(samples), _batch(_samples(kind, sizes))
        with pytest.raises(RuntimeError, match=r"torch\.cat"):
            batch[index] = value
        _assert_batch(batch, samples)

    def test_entry_alone(self):
        samples, others = _samples(), _samples()
        atoms, other = _batch(samples).atoms, _batch(others).atoms
        atoms[1:4] = other[1:4]
        with pytest.raises(RuntimeError, match=r"torch\.cat"):
            atoms[0:2] = other[1:3]
        with pytest.raises(_ERRORS):  # not rows, and not one value per element
            atoms[:] = torch.zeros(14)
        members = [s.atoms for s in samples + others]
        _assert_batch(atoms, members, torch.tensor([0, 7, 8, 9, 4, 5]))
        # as many rows as elements, so that a tensor would fit
        packed = Packed(TensorDict(x=torch.zeros(3), batch_size=[3]), counts=[2, 0, 1])
        for value in (torch.ones(3), TensorDict(x=torch.ones(3), batch_size=[3])):
            with pytest.raises(RuntimeError, match="Packed"):
                packed[:] = value
        with pytest.raises(RuntimeError, match="lock"):
            packed.lock_().roll(1, 0, inplace=True)
        assert packed.rows["x"].tolist() == [0] * 3
        assert packed.counts.tolist() == [2, 0, 1]

    @pytest.mark.parametrize("sizes", [((3, 2),) * 4, ((3, 2), (3, 2), (1, 2), (3, 2))])
    def test_one_sample_to_many(self, sizes):
        samples = _samples(sizes=sizes)
        batch = _batch(samples[:3])
        if sizes[2] == sizes[3]:
            batch[1:] = samples[3]
            _assert_batch(batch, samples, torch.tensor([0, 3, 3]))
        else:
            with pytest.raises(RuntimeError, match=r"torch\.cat"):
                batch[1:] = samples[3]
            _assert_batch(batch, samples, torch.arange(3))

    @pytest.mark.parametrize("name", ["set_at_", "update_at_", "copy_at_"])
    @pytest.mark.parametrize("index", [slice(2, 5), 1, [1, 4], _MASK], ids=str)
    def test_write_at(self, name, index):
        samples, others = _samples("tensordict"), _samples("tensordict")
        batch, other, ids = _batch(samples), _batch(others), torch.arange(6)

        def write(source):
            if name == "set_at_":
                batch.set_at_("atoms", source["atoms"][index], index)
            else:
                kwargs = {"fast": False} if name == "copy_at_" else {}
                getattr(batch, name)(source[index].select("atoms"), index, **kwargs)

        with pytest.raises(RuntimeError):
            write(_reordered(other))
        _assert_batch(batch, samples)
        write(other)
        ids[index] += 6
        _assert_batch(batch["atoms"], [s["atoms"] for s in samples + others], ids)

    def test_random_writes(self):
        rng = random.Random(0)
        for _ in range(100):
            sizes = [
                (rng.choice([0, 1, 2, 3]), rng.choice([0, 1, 2])) for _ in range(4)
            ]
            shape, kind = rng.choice([(4,), (2, 2), (4, 1)]), rng.choice(KINDS)
            samples = _samples(kind, sizes) + _samples(kind, sizes)
            ids = torch.arange(4).reshape(shape)
            batch, index = _batch(samples[:4], shape), _random_index(rng, shape)
            if len(set(ids[index].reshape(-1).tolist())) < ids[index].numel():
                continue  # the order of two writes to one element is not defined
            source = ids + 4
            if rng.random() < 0.5:
                source = _reordered(source)
            want = ids.clone()
            want[index] = source[index]
            flats = [_flat(sample) for sample in samples]
            fits = all(
                x.equal(flats[j][key])
                for i, j in enumerate(want.reshape(-1).tolist())
                for key, x in flats[i].items()
                if key[-1] == "counts"
            )
            value = torch.stack(samples)[source][index]
            if fits:
                batch[index] = value
                _assert_batch(batch, samples, want)
            else:
                with pytest.raises(RuntimeError):
                    batch[index] = value
                _assert_batch(batch, samples, ids)


class TestKeys:
    def test_read(self, batch):
        rows = batch["atoms"].rows
        assert list(batch["atoms"].keys()) == ["rows"]
        assert set(batch.keys(True, True)) == {
            "cell",
            ("atoms", "rows", "pos"),
            ("atoms", "rows", "kind"),
            ("atoms", "rows", "fixed"),
            ("bonds", "rows", "ends"),
            "energy",
        }
        assert ("atoms", "rows") in batch.keys(True)
        assert ("atoms", "pos") not in batch.keys(True)
        assert batch["atoms", "rows"] is rows
        assert batch["atoms"]["rows", "pos"] is rows["pos"]
        assert batch.get(("atoms", "rows", "pos")) is rows["pos"]

    @pytest.mark.parametrize("leaves_only", [False, True])
    def test_keys_of_lazy_stacks(self, leaves_only):
        # A lazy stack does not read the entries of its members, but has their keys
        samples = _samples("tensordict")
        lazy = lazy_stack([lazy_stack(samples[:3]), lazy_stack(samples[3:])])
        nested = TensorDict(n=lazy, batch_size=[2])
        for td in (lazy, lazy.to_tensordict(), nested, nested.to_tensordict()):
            keys = td.keys(True, leaves_only)
            prefix = ("n",) if "n" in td.keys() else ()
            for key in _batch(samples).keys(True, True):
                key = prefix + (key if isinstance(key, tuple) else (key,))
                assert key in keys and (*key[:-1], "missing") not in keys
        assert set(lazy.keys(leaves_only=True)) == {"cell", "energy"}

    def test_field_of_the_rows(self, batch):
        batch = batch.clone()
        with pytest.raises(KeyError, match="rows"):
            batch["atoms", "pos"]
        with pytest.raises(KeyError, match="rows"):
            batch["atoms"]["pos"]
        atoms = _batch(_samples()).atoms
        with pytest.raises(AttributeError, match=r"\.rows"):
            atoms.pos
        with pytest.raises(AttributeError):
            atoms.missing
        before = _flat(batch)
        for key, value in ((("atoms", "pos"), torch.zeros(6)), (("atoms", "x"), 0)):
            with pytest.raises((KeyError, RuntimeError), match="rows"):
                batch[key] = value
        with pytest.raises((KeyError, RuntimeError)):
            batch["atoms"].update({"mass": torch.zeros(6)})
        _assert_flat(_flat(batch), [before])

    def test_set(self, batch):
        batch = batch.clone()
        mass = torch.arange(14.0)
        batch["atoms", "rows", "mass"] = mass
        assert batch["atoms"].rows["mass"] is mass
        batch.set(("atoms", "rows", "pos"), torch.zeros(14, 3))
        assert (batch["atoms"].rows["pos"] == 0).all()
        assert batch[1]["atoms", "rows", "mass"].tolist() == [3, 4, 5, 6, 7]
        with pytest.raises(RuntimeError):
            batch["atoms", "rows", "mass"] = torch.zeros(6)
        batch.set_non_tensor(("atoms", "rows", "source"), "a file")
        assert batch["atoms"].rows["source"] == "a file"
        with pytest.raises(KeyError, match="keeps its rows"):
            batch.set_non_tensor(("atoms", "rows"), "a file")
        with pytest.raises(TypeError, match="must be a tensordict"):
            batch["atoms", "rows"] = torch.zeros(14)

    @pytest.mark.parametrize("n", [14, 13, 15, 0])
    def test_set_rows(self, batch, n):
        batch = batch.clone()
        rows = _atoms(n).to_tensordict()
        for td, key in ((batch, ("atoms", "rows")), (batch["atoms"], "rows")):
            if n == 14:
                td.set(key, rows)
                assert batch["atoms"].rows["pos"].equal(rows["pos"])
            else:
                with pytest.raises((RuntimeError, ValueError)):
                    td.set(key, rows)
            assert batch["atoms"].counts.tolist() == [n for n, _ in SIZES]
            _flat(batch)

    @pytest.mark.parametrize("read", [True, False])
    def test_set_rows_of_a_sample(self, read):
        # The counts of a sample are made when they are first read
        sample = _sample("tensordict", 3, 2)
        assert not read or sample["atoms"].counts == 3
        with pytest.raises(RuntimeError, match="Expected 3 rows"):
            sample["atoms", "rows"] = _atoms(4)
        assert sample["atoms"].rows.batch_size == (3,)
        _flat(sample)

    def test_delete_and_rename(self, batch):
        batch = batch.clone()
        pos, kind = (batch["atoms"].rows[key] for key in ("pos", "kind"))
        del batch["atoms", "rows", "fixed"]
        assert batch.pop(("atoms", "rows", "kind")) is kind
        batch.rename_key_(("atoms", "rows", "pos"), ("atoms", "rows", "x"))
        assert list(batch["atoms"].rows.keys()) == ["x"]
        assert batch["atoms"].rows["x"] is pos
        batch.rename_key_("atoms", "particles")
        assert batch["particles"].counts.tolist() == [n for n, _ in SIZES]
        with pytest.raises((KeyError, NotImplementedError, RuntimeError)):
            batch.rename_key_(("particles", "rows", "x"), ("particles", "x"))
        del batch["particles"]
        assert set(batch.keys()) == {"cell", "bonds", "energy"}

    def test_select_exclude(self, batch):
        pos, before = ("atoms", "rows", "pos"), _flat(batch)
        out = batch.select(pos, "cell")
        assert set(out.keys(True, True)) == {pos, "cell"}
        assert out["atoms"].counts.equal(batch["atoms"].counts)
        _flat(out)
        out = batch.exclude(pos, "bonds", "energy")
        kept = {("atoms", "rows", "kind"), ("atoms", "rows", "fixed"), "cell"}
        assert set(out.keys(True, True)) == kept
        _flat(out)
        out = batch.select(("atoms", "rows"))
        _assert_flat(_flat(out["atoms"]), [_flat(batch["atoms"])])
        with pytest.raises(KeyError, match="keeps its rows"):
            batch.exclude(("atoms", "rows"))
        _assert_flat(_flat(batch), [before])

    def test_assign_entry(self, batch):
        # The way to change the numbers of rows
        batch = batch.clone()
        batch["atoms"] = _reordered(batch)["atoms"]
        batch.set("bonds", Packed(_bonds(1, 6), counts=[1] * 6))
        batch.update({"new": Packed(_atoms(6), counts=[1] * 6)})
        assert batch["atoms"].counts.tolist() == [n for n, _ in SIZES[::-1]]
        assert batch["bonds"].counts.tolist() == [1] * 6
        assert batch[2]["new"].rows.batch_size == (1,)
        for counts in ([14], [7, 7], None):
            with pytest.raises(RuntimeError):
                batch["atoms"] = Packed(_atoms(14), counts=counts)
        _flat(batch)
        batch["atoms"] = torch.zeros(6, 3)
        assert batch["atoms"].shape == (6, 3)
        batch = _batch(_samples())
        batch.atoms = Packed(_atoms(6), counts=[1] * 6)
        assert batch[3].atoms.rows.batch_size == (1,)

    def test_update(self, batch):
        batch = batch.clone()
        rows = TensorDict(pos=torch.zeros(14, 3), mass=torch.ones(14), batch_size=[14])
        kind = batch["atoms"].rows["kind"]
        batch.update({"atoms": Packed(rows, counts=[n for n, _ in SIZES])})
        assert batch["atoms"].rows["pos"].equal(rows["pos"])
        assert batch["atoms"].rows["mass"].equal(rows["mass"])
        assert batch["atoms"].rows["kind"] is kind

    @pytest.mark.parametrize(
        "kwargs", [{}, {"inplace": True}, {"update_batch_size": True}], ids=str
    )
    @pytest.mark.parametrize("counts", [[14, 0, 0, 0, 0, 0], [1] * 6], ids=str)
    def test_update_with_other_counts(self, batch, counts, kwargs):
        batch = batch.clone()
        before = _flat(batch["atoms"].clone())
        value = Packed(_atoms(sum(counts)).to_tensordict(), counts=counts)
        for source in ({"atoms": value}, TensorDict(atoms=value, batch_size=[6])):
            with pytest.raises(RuntimeError, match="(?i)assign"):
                batch.update(source, **kwargs)
            _assert_flat(_flat(batch["atoms"]), [before])

    @pytest.mark.parametrize(
        "mapping", [dict, collections.UserDict, types.MappingProxyType]
    )
    @_params(
        {
            "update": lambda td, value: td.update(value),
            "update_": lambda td, value: td.update_(value),
            "update_at_": lambda td, value: td.update_at_(value, slice(None)),
        }
    )
    def test_mapping_with_other_counts(self, batch, op, mapping):
        batch = batch.to_tensordict()
        before = _flat(batch.clone())
        value = mapping(
            {"cell": batch["cell"] * 2, "atoms": _reordered(batch)["atoms"]}
        )
        with pytest.raises(RuntimeError, match="numbers? of rows"):
            op(batch, value)
        _assert_flat(_flat(batch), [before])  # nor was cell written

    @pytest.mark.parametrize("form", ["dense", "lazy", "dict"])
    @_params(
        {
            "update": lambda td, value, **keys: td.update(value, **keys),
            "update_": lambda td, value, **keys: td.update_(value, **keys),
            "update_at_": lambda td, value, **keys: td.update_at_(
                value, slice(None), **keys
            ),
        }
    )
    def test_keys_beside_an_entry(self, op, form):
        # Only the entries that the keys select must have the same counts
        atoms, bonds = (("system", "inner", name) for name in ("atoms", "bonds"))
        batch = _batch(_samples("nested"))
        value = batch * 2
        value[atoms] = Packed(value[atoms].rows, counts=[14, 0, 0, 0, 0, 0])
        want = _flat(batch.clone())
        td = batch.clone()
        if form == "lazy":
            td, value = (
                lazy_stack(list(td.unbind(0))),
                lazy_stack(list(value.unbind(0))),
            )
        elif form == "dict":
            value = {
                "cell": value["cell"],
                "system": {"inner": value["system", "inner"]},
            }
        with pytest.raises(RuntimeError, match="numbers? of rows"):
            op(td, value, keys_to_update=["cell", (*atoms, "rows", "pos")])
        _assert_flat(_flat(_dense(td)), [want])  # nor was cell written
        op(td, value, keys_to_update=[bonds, "cell"])
        want = {
            key: x * 2 if "cell" in key or key[:3] == bonds and "rows" in key else x
            for key, x in want.items()
        }
        _assert_flat(_flat(_dense(td)), [want])

    @pytest.mark.parametrize("source", ["dense", "lazy", "nested_lazy", "dict"])
    @pytest.mark.parametrize("dest", ["dense", "lazy", "nested_lazy"])
    @pytest.mark.parametrize(
        "name", ["update", "update_inplace", "update_", "update_at_"]
    )
    def test_keys_as_without_an_entry(self, name, dest, source):
        # The other entries are written, or raise, as if there were no Packed one
        op = {
            "update": lambda td, value, keys: td.update(value, keys_to_update=keys),
            "update_inplace": lambda td, value, keys: td.update(
                value, inplace=True, keys_to_update=keys
            ),
            "update_": lambda td, value, keys: td.update_(value, keys_to_update=keys),
            "update_at_": lambda td, value, keys: td.update_at_(
                value, slice(None), keys_to_update=keys
            ),
        }[name]
        # but update() would make td["n"] a lazy stack, and so its entry
        refuses = name in ("update", "update_inplace") and dest == "dense"
        refuses = refuses and source == "nested_lazy"

        def make(form, value, counts, new=False, new_nodes=False):
            n = TensorDict(x=torch.arange(3.0) * value, y=torch.ones(3), batch_size=[3])
            td = TensorDict(e=torch.arange(3.0) * value, n=n, s=f"s{value}")
            td.batch_size = [3]
            if new:
                td["new"] = td["n", "new"] = torch.ones(3)
            if new_nodes:
                td["m"] = td["n", "m"] = TensorDict(u=torch.ones(3), v=torch.ones(3))
            if counts:
                rows = TensorDict(z=torch.ones(6) * value, batch_size=[6])
                for node in (td, td["n"], *([td["m"]] if new_nodes else [])):
                    node["a"] = Packed(rows, counts=counts)
            if form == "nested_lazy":
                td["n"] = lazy_stack(list(td["n"].unbind(0)))
            elif form == "lazy":
                td = lazy_stack(list(td.unbind(0)))
            return dict(td.items()) if form == "dict" else td

        def outcome(keys, *counts, **new):
            td = make(dest, 1, counts and counts[0])
            value = make(source, 2, counts and counts[1], new=True, **new)
            error = None
            try:
                with warnings.catch_warnings():
                    # a key and a key below it, until 0.17, and no key, until 0.18
                    warnings.simplefilter("ignore", FutureWarning)
                    op(td, value, keys)
            except Exception as err:
                error = type(err)
            if counts and dest == "dense":
                # nor does one become a part of a lazy stack, which cannot read it
                for key in ("a", ("n", "a")):
                    assert td[key].counts.tolist() == [1, 2, 3]
                    assert td[key].rows["z"].unique().numel() == 1
            leaves = td.contiguous().items(True, True, is_leaf=is_leaf_nontensor)
            leaves = {
                key: x.tolist() if isinstance(x, Tensor) else str(x)
                for key, x in leaves
                if "a" not in key
            }
            return error, leaves

        beside = [
            *(["e"], [("n", "x")], ["e", ("n", "x")], [("n", "y"), ("n", "x")], ["s"]),
            *(["zz"], [("n", "zz"), "e"], ["new"], [("n", "new")], ["e", ("n", "new")]),
            *(
                ["e", ("m", "u")],
                [("n", "m", "u")],
                ["e", ("a", "z"), ("a", "zz", "z")],
            ),
        ]
        for keys in beside:
            got = outcome(keys, [1, 2, 3], [3, 2, 1], new_nodes=True)
            if refuses and any(key[0] == "n" for key in keys if type(key) is tuple):
                assert got[0] is NotImplementedError, keys
            else:
                assert got == outcome(keys, new_nodes=True), keys
        if source in ("dense", "dict"):
            for keys in (["n"], ["n", ("n", "x")], [("n", "x"), "n"], [None], ["e", 3]):
                assert outcome(keys, [1, 2, 3], [1, 2, 3]) == outcome(keys), keys

    def test_keys_beside_an_entry_of_a_tensorclass(self):
        # Nothing builds a Checked without its atoms, which it needs
        batch = _batch(_samples("tensordict"))
        td = TensorDict(
            c=Checked(atoms=batch["atoms"], energy=batch["energy"], batch_size=[6]),
            batch_size=[6],
        )
        value = td.flip(0)
        for lazy in (False, True):
            for write in (td.update, td.update_):
                td["c"].energy = batch["energy"].clone()
                other = lazy_stack(list(value.unbind(0))) if lazy else value
                write(other, keys_to_update=[("c", "energy")])
                assert type(td["c"]) is Checked
                assert td["c"].energy.equal(batch["energy"].flip(0))
                assert td["c"].atoms.counts.equal(batch["atoms"].counts)

    @pytest.mark.parametrize("keys", [None, ["energy"], ["energy", "atoms"]], ids=str)
    def test_lazy_value_at_an_ellipsis(self, keys):
        # An index with an Ellipsis is read on the dims of each entry
        batch = _batch(_samples("tensordict"), (2, 3)).select("energy", "atoms")
        for index in ((..., 0), (..., slice(1, 3))):
            td, want = (lazy_stack(list(batch.clone().unbind(0))) for _ in range(2))
            value = batch.apply(lambda x: x.flip(-1))[index]
            want.update_at_(value, (slice(None), *index[1:]), keys_to_update=keys)
            value = lazy_stack(list(value.unbind(0)))
            td.update_at_(value, index, keys_to_update=keys)
            _assert_flat(_flat(td.contiguous()), [_flat(want.contiguous())])

    @pytest.mark.parametrize("form", ["dense", "lazy", "view", "view_of_lazy"])
    @pytest.mark.parametrize("name", ["update", "update_", "update_at_"])
    def test_fields_that_keys_select(self, name, form):
        # Only these fields of the rows are written
        if name == "update_at_" and form.startswith("view"):
            pytest.skip("not for a view")
        value = _batch(_samples("nested"))
        entry, args = ("system", "inner", "atoms"), (_ALL,) * (name == "update_at_")
        for keys in (
            [(*entry, "rows", "pos")],
            [(*entry, "rows", "pos"), (*entry, "rows", "kind"), ("energy",)],
            [(*entry, "rows")],
            [entry],
            [entry[:2]],
        ):
            root = td = value.apply(torch.zeros_like)
            if form.endswith("lazy"):
                root = td = lazy_stack(list(td.unbind(0)))
            if form.startswith("view"):
                td = td._get_sub_tensordict(_ALL)
            getattr(td, name)(value, *args, keys_to_update=keys)
            want = {
                key: x
                for key, x in _flat(value).items()
                if any(key[: len(k)] == k for k in keys)
            }
            want = {**_flat(value.apply(torch.zeros_like)), **want}
            _assert_flat(_flat(root.contiguous()), [want])

    @pytest.mark.parametrize("form", ["dense", "lazy"])
    def test_entries_that_the_destination_lacks(self, form):
        # update_ skips them, also when it writes the strings after the tensors.
        # Neither an entry with the name of the rows nor one with that of
        # another entry stands in for them, whatever its kind
        def make(value, *names):
            def packed(*counts):
                x = torch.full((sum(counts),), value)
                return Packed(TensorDict(x=x, batch_size=[len(x)]), counts=counts)

            plain = TensorDict(q=torch.full((2,), value), batch_size=[2])
            entries = {
                "rows": ("rows", plain),
                "n": ("n", TensorDict(p=packed(2, 2), batch_size=[2])),
                "p": ("p", packed(1, 2)),
                "plain p": ("p", plain),
                "string p": ("p", NonTensorData("text", batch_size=[2])),
            }
            td = TensorDict(t=torch.full((2,), value), s=f"s{value}", batch_size=[2])
            td.update(dict(entries[name] for name in names))
            return lazy_stack(list(td.unbind(0))) if form == "lazy" else td

        for present, given in (
            ((), ("p", "rows")),
            (("p",), ("n", "p")),
            (("rows",), ("n", "p", "rows")),
            ((), ("plain p", "n")),
            (("plain p",), ("plain p", "n")),
            ((), ("string p", "n")),
        ):
            td = make(1.0, *present)
            td.update_(make(5.0, *given))
            _assert_flat(_flat(_dense(td)), [_flat(_dense(make(5.0, *present)))])
            assert [s["s"] for s in td.unbind(0)] == ["s5.0"] * 2

    def test_default_of_apply(self):
        # It is for an entry that the other tensordict lacks, not for another kind
        batch = _batch(_samples("tensordict"))
        other = batch.select("cell")
        out = batch.apply(lambda x, y: x if y is None else y * 2, other, default=None)
        _assert_flat(_flat(out["atoms"]), [_flat(batch["atoms"])])
        other["atoms"] = TensorDict(pos=batch["cell"], batch_size=[6])
        for kwargs in ({}, {"default": None}):
            with pytest.raises(RuntimeError, match="got a TensorDict"):
                batch.apply(lambda x, y: x, other, **kwargs)

    def test_fields_of_a_plain_tensordict(self):
        # It is no Packed entry, although it has the key
        batch = _batch(_samples("tensordict"))
        rows = batch["atoms"].rows.clone().auto_batch_size_()
        td = TensorDict(atoms=TensorDict(rows=TensorDict(rows)))
        before = _flat(td.clone())
        for keys in (["atoms"], [("atoms", "rows", "pos")]):
            with pytest.raises(RuntimeError, match="got a TensorDict"):
                td.update_(batch.select("atoms") * 2, keys_to_update=keys)
            _assert_flat(_flat(td), [before])

    def test_whole_entry_with_a_new_field(self):
        # update_ writes the entries that a key selects, or raises
        def make(*fields):
            rows = {field: torch.full((3,), float(len(fields))) for field in fields}
            atoms = Packed(TensorDict(rows, batch_size=[3]), counts=[1, 2])
            td = TensorDict(atoms=atoms, batch_size=[2])
            return TensorDict(n=td, batch_size=[2])

        for keys in (["n"], [("n", "atoms")], [("n", "atoms", "rows")]):
            for lazy in (False, True):
                td, value = make("x"), make("x", "y")
                if lazy:
                    td, value = (lazy_stack(list(x.unbind(0))) for x in (td, value))
                with pytest.raises(KeyError, match="y"):
                    td.update_(value, keys_to_update=keys)

    def test_key_beside_an_entry_of_the_rows(self):
        # Residues of other sizes, in proteins with as many residues
        batch = _batch(_samples("proteins", ((2, 3), (1, 2)))).to_tensordict()
        value = _batch(_samples("proteins", ((1, 3), (3, 2)))).to_tensordict()
        charge, atoms = (("residues", "rows", key) for key in ("charge", "atoms"))
        want = _flat(batch.clone())
        with pytest.raises(RuntimeError, match="numbers? of rows"):
            batch.update_(value, keys_to_update=[charge, (*atoms, "rows", "pos")])
        _assert_flat(_flat(batch), [want])
        batch.update_(value, keys_to_update=[charge])
        _assert_flat(_flat(batch), [{**want, charge: value[charge]}])

    def test_keys_of_a_typed_tensordict(self):
        class Typed(TypedTensorDict):
            cell: Tensor
            atoms: Packed

        batch = _batch(_samples("tensordict")).select("cell", "atoms")
        td, value = (Typed.from_tensordict(x) for x in (batch.clone(), batch.flip(0)))
        with pytest.raises(RuntimeError, match="numbers? of rows"):
            td.update_(value, keys_to_update=["cell", "atoms"])
        assert td["cell"].equal(batch["cell"])
        td.update_(value, keys_to_update=["cell"])
        assert td["cell"].equal(batch["cell"].flip(0))
        assert td["atoms"].counts.equal(batch["atoms"].counts)

    @pytest.mark.parametrize("key", ["cell", "atoms", ("atoms", "rows", "pos")])
    def test_update_of_a_stack_from_its_own_members(self, key):
        # One member is written before another one reads it
        samples = _samples("tensordict", ((2, 1),) * 3)
        lazy = lazy_stack([s.clone() for s in samples])
        lazy.update_(lazy[torch.tensor([2, 0, 1])], keys_to_update=[key])
        for i, j in enumerate((2, 0, 1)):
            want = _flat(samples[i])
            key_ = key if isinstance(key, tuple) else (key,)
            want.update(
                {k: x for k, x in _flat(samples[j]).items() if k[: len(key_)] == key_}
            )
            _assert_flat(_flat(lazy[i]), [want])

    @pytest.mark.parametrize("lazy", [False, True])
    @pytest.mark.parametrize("flip", [False, True])
    def test_key_and_a_key_below_it(self, lazy, flip):
        # The first key selects the whole entry, as in update_ without an entry
        batch = _batch(_samples("nested"))
        want, value = _flat(batch.clone()), batch.apply(lambda x: x.flip(-1))
        td = lazy_stack(list(batch.unbind(0))) if lazy else batch
        for keys in (
            ["system", ("system", "inner", "atoms", "rows", "pos")],
            [("system", "inner"), ("system", "inner", "bonds")],
        ):
            td = td.clone()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)  # until 0.17
                td.update_(value, keys_to_update=keys[::-1] if flip else keys)
            new = {k: x for k, x in _flat(value).items() if k[0] == "system"}
            _assert_flat(_flat(_dense(td)), [{**want, **new}])

    @pytest.mark.parametrize("form", ["dense", "lazy", "view"])
    @pytest.mark.parametrize("inplace", [False, True])
    def test_update_writes_the_key_below(self, form, inplace):
        # update writes only the deeper of a key and a key below it: the entry of
        # other counts under the first key is not checked, and a field of the rows
        # that no key selects keeps its values
        def make(counts, value):
            n = sum(counts)
            rows = TensorDict(
                z=torch.full((n,), value), w=torch.full((n,), value), batch_size=[n]
            )
            nested = TensorDict(x=torch.full((3,), value), batch_size=[3])
            nested["a"] = Packed(rows, counts=counts)
            return TensorDict(x=torch.full((3,), value), n=nested, batch_size=[3])

        cases = (
            (["n", ("n", "x")], [3, 2, 1], ("n", "x")),
            ([("n", "a"), ("n", "a", "rows", "z")], [1, 2, 3], ("n", "a", "rows", "z")),
            ([("n", "a"), ("n", "a", "foo")], [3, 2, 1], None),
        )
        for keys, counts, written in cases:
            td, value = make([1, 2, 3], 1.0), make(counts, 2.0)
            if form == "lazy":
                td = lazy_stack(list(td.unbind(0)))
            dest = td._get_sub_tensordict(slice(None)) if form == "view" else td
            dest.update(value, keys_to_update=keys, inplace=inplace)
            td = _dense(td)
            assert td["n", "a"].counts.tolist() == [1, 2, 3]
            for key in (
                ("x",),
                ("n", "x"),
                ("n", "a", "rows", "z"),
                ("n", "a", "rows", "w"),
            ):
                want = 2.0 if key == written else 1.0
                assert td[key].eq(want).all(), (keys, key)

    def test_update_of_the_batch_size(self, batch):
        others = _samples("tensordict", ((1, 2), (4, 0)))
        for value in (_batch(others), lazy_stack(others)):
            td = batch.clone()
            td.update(value, update_batch_size=True)
            _assert_batch(td, others)

    @pytest.mark.parametrize("lazy", [False, True])
    def test_replace(self, lazy):
        samples = _samples("tensordict")
        batch = lazy_stack(samples) if lazy else _batch(samples)
        same = Packed(
            TensorDict(x=torch.zeros(14), batch_size=[14]), counts=[n for n, _ in SIZES]
        )
        other = Packed(_atoms(6), counts=[1] * 6)
        for new in (same, other):
            for out in (batch.replace(atoms=new), batch.replace({"atoms": new})):
                out = _dense(out)
                assert out["atoms"].counts.equal(new.counts)
                assert out["atoms"].rows.keys() == new.rows.keys()
                assert out["cell"].equal(batch["cell"])
        _assert_batch(batch.contiguous(), samples)

    def test_replace_in_a_tensorclass(self):
        batch, new = _batch(_samples()), Packed(_atoms(6), counts=[1] * 6)
        for out in (batch.replace(atoms=new), dataclasses.replace(batch, atoms=new)):
            assert type(out) is Crystal
            assert out.atoms.counts.tolist() == [1] * 6

    def test_assign_over_another_kind(self):
        # update merges tensordicts, and an entry has no counts to merge
        rows = TensorDict(x=torch.zeros(6), y=torch.zeros(6), batch_size=[6])
        new = Packed(rows.clone(), counts=[1] * 6)
        for old in (rows, torch.zeros(6)):
            td = TensorDict(a=old, batch_size=[6])
            for out in (td.replace({"a": new}), td.copy().update({"a": new})):
                assert type(out["a"]) is Packed
                assert list(out["a"].keys()) == ["rows"]
        batch = TensorDict(a=new, batch_size=[6])
        assert batch.update({"a": torch.ones(6)})["a"].equal(torch.ones(6))

    def test_replace_by_an_entry_without_fields(self):
        batch = _batch(_samples("tensordict"))
        new = Packed(TensorDict(batch_size=[6]), counts=[1] * 6)
        out = batch.replace(TensorDict(atoms=new, batch_size=[6]))
        assert out["atoms"].counts.tolist() == [1] * 6

    @pytest.mark.parametrize(
        "mapping",
        [
            collections.OrderedDict,
            functools.partial(collections.defaultdict, int),
            collections.UserDict,
            lambda value={}: types.MappingProxyType(value),
        ],
    )
    def test_other_mappings(self, mapping):
        batch, energy = _batch(_samples("tensordict")), torch.ones(6)
        assert batch.update(mapping({"energy": energy}))["energy"] is energy
        other = _reordered(batch)["atoms"]
        with pytest.raises(RuntimeError, match="numbers of rows"):
            batch.update(mapping({"atoms": other}))
        if isinstance(mapping(), dict):
            assert batch.replace(mapping({"energy": energy}))["energy"] is energy
            # and a tensordict without an entry, once there is one
            td = TensorDict(n=TensorDict(b=torch.zeros(1)))
            td.update({"n": mapping({"a": energy})})
            assert td["n", "a"].equal(energy)

    def test_values_that_are_no_tensordicts(self):
        class Odd:
            def __getattr__(self, name):
                raise ValueError(name)

        Packed(_atoms(1))
        for value, error in ((torch.ones(1), "items"), (3, "items"), (Odd(), "items")):
            with pytest.raises((AttributeError, TypeError, ValueError), match=error):
                TensorDict().update(value)
        # a stack without members has no entry on the path of a key
        LazyStackedTensorDict(stack_dim=0).set(("n", "rows"), torch.zeros(0))

    def test_update_from_a_dict(self):
        batch, pos = _batch(_samples()), torch.zeros(14, 3)
        for td in (batch, batch.to_tensordict()):
            td.update({"atoms": {"rows": {"pos": pos}}})
            assert td.get("atoms").rows.get("pos").equal(pos)
            before = _flat(td.clone())
            with pytest.raises(KeyError, match="rows"):
                td.update({"atoms": {"pos": pos}})
            _assert_flat(_flat(td), [before])

    def test_split_keys(self, batch):
        for key in (("atoms", "rows", "pos"), ("atoms", ("rows", "pos"))):
            with pytest.raises(NotImplementedError, match="select"):
                batch.split_keys([key])
        with pytest.raises(KeyError, match="Only NestedKeys"):
            batch.split_keys([1])
        first, rest = batch.split_keys(["atoms"])
        assert first["atoms"].counts.equal(batch["atoms"].counts)
        assert "atoms" not in rest.keys()

    def test_create_nested(self, batch):
        class Typed(TypedTensorDict):
            atoms: Packed

        pos, new = ("atoms", "rows", "pos"), ("atoms", "rows", "new")
        want = batch[pos]
        for td in (batch.clone(), Typed.from_tensordict(batch.select("atoms").clone())):
            td.create_nested(new)
            assert td[pos].equal(want) and td[new].batch_size == want.shape[:1]
            with pytest.raises(KeyError, match="rows"):
                td.create_nested(("atoms", "new"))
        td = batch.clone()
        with pytest.raises(NotImplementedError, match="view"):
            td._get_sub_tensordict(slice(0, 2)).create_nested(new)
        assert td[pos].equal(want)

    @pytest.mark.parametrize("inplace", [True, False, "empty"])
    def test_module(self, batch, inplace):
        pos, double = ("atoms", "rows", "pos"), ("atoms", "rows", "double")
        module = TensorDictModule(
            lambda x: 2 * x, in_keys=[pos], out_keys=[double], inplace=inplace
        )
        batch = batch.clone()
        kept = _flat(batch.clone())
        target = TensorDict(batch_size=[6])
        for out in (module(batch, tensordict_out=target), module(batch)):
            assert out["atoms"].counts.equal(batch["atoms"].counts)
            assert out[double].equal(2 * batch[pos])
            if out is not batch:
                assert list(out.keys(True, True)) == [double]
        assert target is not batch and (
            inplace is True or _flat(batch).keys() == kept.keys()
        )
        # an output with other counts does not get the rows
        other = _reordered(batch).select("atoms").clone()
        before = _flat(other.clone())
        with pytest.raises(RuntimeError, match="numbers of rows"):
            module(batch, tensordict_out=other)
        both = TensorDictModule(
            lambda x, e: (2 * e, 2 * x),
            in_keys=[pos, "energy"],
            out_keys=["twice", double],
        )
        with pytest.raises(RuntimeError, match="numbers of rows"):
            both(batch, tensordict_out=other)
        # nor does an output for another entry come before the error
        two = TensorDictModule(
            lambda x, y: (x, y),
            in_keys=[pos, ("bonds", "rows", "ends")],
            out_keys=[("atoms", "rows", "new"), ("bonds", "rows", "new")],
        )
        bonds = _reordered(batch).select("bonds").clone()
        with pytest.raises(RuntimeError, match="numbers of rows"):
            two(batch, tensordict_out=bonds)
        assert list(bonds.keys()) == ["bonds"]
        _assert_flat(_flat(other), [before])

    @pytest.mark.parametrize("flip", [False, True])
    def test_module_below_a_new_entry(self, flip):
        # The output lacks both entries that the first key passes through
        batch = _batch(_samples("proteins")).to_tensordict()
        rows = ("residues", "rows")
        keys = [(*rows, "atoms", "rows", "pos"), (*rows, "charge")]
        keys = keys[::-1] if flip else keys
        module = TensorDictModule(
            lambda x, y: (2 * x, 2 * y), in_keys=keys, out_keys=keys
        )
        out = module(batch, tensordict_out=TensorDict(batch_size=[6]))
        assert set(out.keys(True, True)) == set(keys)
        for key in keys:
            assert out[key].equal(2 * batch[key])
        for key in ("residues", (*rows, "atoms")):
            assert out[key].counts.equal(batch[key].counts)

    def test_module_replaces_the_parent(self):
        # The first output has no entry for the second one
        batch = _batch(_samples("nested"))
        pos = ("system", "inner", "atoms", "rows", "pos")
        module = TensorDictModule(
            lambda x: (TensorDict(new=torch.ones(6), batch_size=[6]), 2 * x),
            in_keys=[pos],
            out_keys=["system", pos],
        )
        for target in (TensorDict(batch_size=[6]), batch.clone()):
            out = module(batch, tensordict_out=target)["system"]
            assert out["new"].equal(torch.ones(6))
            assert out[pos[1:]].equal(2 * batch[pos])
            assert out["inner", "atoms"].counts.equal(batch[pos[:3]].counts)

    def test_module_with_other_counts(self, batch):
        # The first output replaces the entry that the second one goes into
        def fn(atoms):
            keep = atoms.rows.get("fixed")
            rows = atoms.rows[keep]
            counts = atoms.segment_reduce(keep)
            return Packed(rows, counts=counts), 2 * rows.get("pos")

        double = ("atoms", "rows", "double")
        for inplace in (True, False):
            module = TensorDictModule(
                fn, in_keys=["atoms"], out_keys=["atoms", double], inplace=inplace
            )
            target = TensorDict(batch_size=[6])
            for td in (batch, _reordered(batch)):  # the target is used twice
                for kwargs in ({}, {"tensordict_out": target}):
                    counts, double_pos = fn(td["atoms"])
                    out = module(td.clone(), **kwargs)
                    assert out["atoms"].counts.equal(counts.counts)
                    assert out[double].equal(double_pos)

    def test_distributions(self, batch):
        pos = ("atoms", "rows", "pos")
        module = ProbabilisticTensorDictModule(
            in_keys={"loc": pos},
            out_keys=[("atoms", "rows", "new")],
            distribution_class=torch.distributions.Normal,
            distribution_kwargs={"scale": 1.0},
            return_log_prob=True,
        )
        atoms = batch.select("atoms").clone()
        for target in (None, TensorDict(batch_size=[6]), atoms):
            out = module(batch.clone(), tensordict_out=target)
            assert out["atoms"].counts.equal(batch["atoms"].counts)
            assert out["atoms", "rows", "new"].shape == batch[pos].shape
            assert out["atoms", "rows", "new_log_prob"].shape == batch[pos].shape
        with pytest.raises(RuntimeError, match="numbers of rows"):
            module(batch.clone(), tensordict_out=_reordered(batch).clone())
        module.num_samples = torch.Size([2])
        with pytest.raises(NotImplementedError, match="Expand the batch"):
            module(batch.clone())
        # One value per atom would be added to one per crystal
        params = TensorDict(
            atoms=Packed(TensorDict(x=TensorDict(loc=torch.zeros(3)), batch_size=[3])),
            energy=TensorDict(loc=torch.zeros(())),
        )[None]
        dists = {
            key: functools.partial(torch.distributions.Normal, scale=1.0)
            for key in (("atoms", "rows", "x"), "energy")
        }
        with pytest.raises(NotImplementedError, match="segment_reduce"):
            CompositeDistribution(params, dists)
        built = {key: dist(params[key]["loc"]) for key, dist in dists.items()}
        with pytest.raises(NotImplementedError, match="segment_reduce"):
            CompositeDistribution.from_distributions(params, built)
        CompositeDistribution(params, {"energy": dists["energy"]})

    def test_merge(self, batch):
        out = tensordict.merge_tensordicts(
            batch.select("cell"), batch.select("atoms"), batch.select("bonds")
        )
        for name in ("atoms", "bonds"):
            _assert_flat(_flat(out[name]), [_flat(batch[name])])

    def test_filter_empty(self):
        td = TensorDict(
            a=Packed(TensorDict(batch_size=[3]), counts=[1, 2]),
            b=TensorDict(batch_size=[2]),
            batch_size=[2],
        )
        assert list(td.filter_empty_().keys()) == ["a"]

    def test_params(self):
        params = TensorDictParams(TensorDict(x=torch.zeros(2)))
        sample = _sample("tensordict", 2, 1)["bonds"]
        for write in (
            lambda: params.set("a", sample),
            lambda: operator.setitem(params, "a", sample),
            lambda: params.update({"a": sample}),
        ):
            with pytest.raises(NotImplementedError, match="TensorDictParams"):
                write()
        assert list(params.keys()) == ["x"]

    def test_rename_out_of_the_rows(self, batch):
        batch = batch.clone()
        pos, before = ("atoms", "rows", "pos"), _flat(batch.clone())
        for old, new in ((pos, "pos"), ("cell", (*pos[:2], "cell")), (pos[:2], "rows")):
            with pytest.raises((KeyError, RuntimeError)):
                batch.rename_key_(old, new)
            with pytest.raises((KeyError, RuntimeError)):
                batch.rename_keys({old: new})
            _assert_flat(_flat(batch), [before])
        out = batch.rename_keys({pos: (*pos[:2], "x"), "cell": "box"})
        assert out[(*pos[:2], "x")] is batch[pos]
        assert out["atoms"].counts.equal(batch["atoms"].counts)

    def test_rename_strings_without_a_scan(self, batch, monkeypatch):
        def fail(*args):
            raise AssertionError("a rename of two strings looked for an entry")

        td = TensorDict(x=torch.zeros(6), batch_size=[6])
        for name in ("_holds_packed", "_packed_above", "_check_packed_rename"):
            monkeypatch.setattr(td_base, name, fail)
        assert list(td.rename_key_("x", "y").keys()) == ["y"]

    @_params(
        {
            **_OPERATIONS[2, 3],
            "slice": lambda td: td[1:],
            "int": lambda td: td[0],
            "index": lambda td: td[:, torch.tensor([1, 0])],
            "clone": lambda td: td.clone(),
            "add": lambda td: td + 1,
            "rename": lambda td: td.rename("a", "b"),
            "pickle": lambda td: pickle.loads(pickle.dumps(td)),
        }
    )
    def test_names_of_dims(self, op):
        rows = TensorDict(x=torch.zeros(14), batch_size=[14])
        batch = TensorDict(
            packed=Packed(rows, counts=[[3, 5, 0], [2, 3, 1]]),
            nested=TensorDict(x=torch.zeros(2, 3), batch_size=[2, 3]),
            batch_size=[2, 3],
            names=["r", "s"],
        )
        parts = op(batch)
        for out in parts if isinstance(parts, (tuple, list)) else [parts]:
            assert out["packed"].names == out["nested"].names == out.names
            _flat(out)
        assert batch["packed"].names == ["r", "s"]


_STATES = {
    "locked": lambda td, path: td.lock_(),
    "shared": lambda td, path: td.share_memory_(),
    "memmap": lambda td, path: td.memmap_(path),
    "memmap_copy": lambda td, path: td.memmap(path),
    "memmap_anonymous": lambda td, path: td.memmap_(),
    "consolidated": lambda td, path: td.consolidate(),
}


class TestStates:
    @_params(_STATES)
    def test_state(self, op, kind, tmp_path):
        samples, others = _samples(kind), _samples(kind)
        batch, ids = (
            op(_batch(samples, (2, 3)), tmp_path),
            torch.arange(6).reshape(2, 3),
        )
        for td in (batch, _entry(batch), _entry(batch).rows):
            assert td.is_locked
        for name, move in {**_OPERATIONS[2, 3], "int": lambda x: x[1]}.items():
            if name in ("gather", "masked_select"):
                continue  # test_operation covers them
            got, want = move(batch), move(ids)
            if isinstance(want, Tensor):
                got, want = [got], [want]
            for part, numbers in zip(got, want, strict=True):
                _assert_batch(part, samples, numbers)
        _assert_values(batch * 2, [_plain(s) * 2 for s in samples], samples)
        batch[1] = _batch(others, (2, 3))[1]
        ids[1] += 6
        _assert_batch(batch, samples + others, ids)
        # A pickle holds the values of now, not those of the consolidation. No
        # tensordict in an anonymous memory map can be pickled.
        if op is not _STATES["memmap_anonymous"]:
            _assert_batch(pickle.loads(pickle.dumps(batch)), samples + others, ids)

    def test_data_setter(self, batch):
        batch = batch.clone()
        before = _flat(batch.clone())
        with pytest.raises(RuntimeError, match="numbers of rows"):
            batch.data = _reordered(batch).data
        _assert_flat(_flat(batch), [before])
        batch.data = (batch * 2).data
        assert _flat(batch)["atoms", "rows", "kind"].equal(
            before["atoms", "rows", "kind"] * 2
        )

    @_params(_OPERATIONS[(6,)])
    def test_results_keep_the_device(self, op):
        parts = op(_batch(_samples("tensordict")).to("cpu"))
        for out in parts if isinstance(parts, (tuple, list)) else [parts]:
            assert out["atoms"].device == out.device == torch.device("cpu")

    def test_shared_counts(self, batch):
        batch = batch.clone().share_memory_()
        assert batch["atoms"]._segments.counts.is_shared()

    @_params(
        {
            "clone": lambda td: td.clone(),
            "to_tensordict": lambda td: td.to_tensordict(),
            "deepcopy": copy.deepcopy,
        }
    )
    def test_copies_of_the_counts(self, op):
        # else a saved sample would hold the counts of the whole data set
        counts = torch.ones(1000, dtype=torch.int64)
        rows = TensorDict(x=torch.zeros(1000), batch_size=[1000])
        batch = TensorDict(p=Packed(rows, counts=counts), batch_size=[1000])
        for index in (3, slice(3, 5)):
            part = op(batch[index])
            assert part["p"].batch_index.tolist() in ([0], [0, 1])
            assert len(pickle.dumps(part)) < 3000
        # autograd cannot save what inference mode made
        with torch.inference_mode():
            batch = _batch(_samples("tensordict"))
        entry = op(batch)["atoms"]
        x = entry.rows["pos"].requires_grad_()
        entry.segment_reduce(x, "mean").nansum().backward()
        assert x.grad.shape == x.shape

    def test_copies_of_the_rows(self, batch):
        for out in (batch.to_tensordict(), batch.clone()):
            assert _storage(_pos(out)) != _storage(_pos(batch))
            _assert_flat(_flat(out), [_flat(batch)])

    def test_locked(self, batch):
        batch = batch.clone()
        batch.lock_()
        entry = batch["atoms"]
        for write in (
            lambda: entry.rows.set("new", torch.zeros(14)),
            lambda: batch.set(("atoms", "rows", "new"), torch.zeros(14)),
            lambda: batch.set("atoms", entry),
            lambda: entry.set("rows", entry.rows),
            lambda: entry.unlock_(),
        ):
            with pytest.raises(RuntimeError, match="lock"):
                write()
        for view in (batch.reshape(2, 3), batch.unsqueeze(0), batch[1:3]):
            locked = {
                view.is_locked,
                view["atoms"].is_locked,
                view["atoms"].rows.is_locked,
            }
            assert len(locked) == 1
        batch.unlock_()
        assert not entry.is_locked
        entry.rows["new"] = torch.zeros(14)

    @_params(_OPERATIONS[(6,)])
    def test_locked_entry_alone(self, op):
        entry = _batch(_samples("tensordict"))["atoms"].lock_()
        plain = TensorDict(x=torch.zeros(6), batch_size=[6]).lock_()
        outs = [op(entry), op(plain)]
        if not isinstance(outs[0], (tuple, list)):
            outs = [[out] for out in outs]
        for out, want in zip(*outs, strict=True):
            assert out.is_locked == want.is_locked == out.rows.is_locked

    def test_memory(self, batch):
        batch = batch.clone()
        consolidated = batch.consolidate()
        assert consolidated.is_consolidated()
        pos = consolidated["atoms"].rows["pos"]
        assert _storage(pos) == _storage(consolidated["cell"])
        shared = batch.share_memory_()
        for td in (shared, shared["atoms"], shared["atoms"].rows["pos"]):
            assert td.is_shared()

    def test_device(self, batch):
        meta = batch.to("meta")["atoms"]
        assert meta.counts.device.type == meta.rows["pos"].device.type == "meta"
        assert meta.counts.dtype == torch.int64
        assert meta.batch_size == (6,)
        moved = batch.to("cpu")
        assert moved["atoms"].device == moved.device == torch.device("cpu")
        assert moved.clear_device_()["atoms"].device is None
        for td in (
            batch.to(torch.float16),
            batch.half(),
            batch.bool(),
            batch.type(torch.int8),
        ):
            assert td["atoms"].counts.equal(batch["atoms"].counts)
            assert td["atoms"].counts.dtype == torch.int64


def _reload(save, load):
    """A round trip through the file ``path``."""

    def round_trip(td, path):
        save(td, path)
        return load(type(td), path)

    return round_trip


_SAVE_LOAD = {
    "memmap": _reload(lambda td, p: td.memmap(p), lambda cls, p: cls.load_memmap(p)),
    "memmap_": _reload(
        lambda td, p: td.clone().memmap_(p), lambda cls, p: tensordict.load_memmap(p)
    ),
    "memmap_threads": _reload(
        lambda td, p: td.memmap(p, num_threads=2), lambda cls, p: cls.load_memmap(p)
    ),
    "memmap_return_early": _reload(
        lambda td, p: td.memmap(p, num_threads=2, return_early=True).result(),
        lambda cls, p: cls.load_memmap(p),
    ),
    "memmap_atomic": _reload(
        lambda td, p: td.memmap(p, atomic=True), lambda cls, p: cls.load_memmap(p)
    ),
    "save": _reload(lambda td, p: td.save(p), lambda cls, p: cls.load(p)),
    "tensordict_save": _reload(
        lambda td, p: tensordict.save(td, p), lambda cls, p: tensordict.load(p)
    ),
    "archive": _reload(
        lambda td, p: td.save(p.with_suffix(".tdz")),
        lambda cls, p: tensordict.load(p.with_suffix(".tdz")),
    ),
    "archive_compressed": _reload(
        lambda td, p: td.save(p.with_suffix(".tdz"), compression="deflate"),
        lambda cls, p: tensordict.load(p.with_suffix(".tdz")),
    ),
    "load_device": _reload(
        lambda td, p: td.save(p), lambda cls, p: cls.load_memmap(p, device="cpu")
    ),
    "load_memmap_": _reload(
        lambda td, p: td.save(p),
        lambda cls, p: cls.load_memmap(p).clone().load_memmap_(p),
    ),
    "torch_save": _reload(torch.save, lambda cls, p: torch.load(p, weights_only=False)),
    "torch_save_consolidated": _reload(
        lambda td, p: torch.save(td.consolidate(), p),
        lambda cls, p: torch.load(p, weights_only=False),
    ),
    "pickle": lambda td, path: pickle.loads(pickle.dumps(td)),
    "pickle_consolidated": lambda td, path: pickle.loads(
        pickle.dumps(td.consolidate())
    ),
    "deepcopy": lambda td, path: copy.deepcopy(td),
    "deepcopy_consolidated": lambda td, path: copy.deepcopy(td.consolidate()),
    "consolidated_to_cpu": lambda td, path: td.consolidate().to("cpu"),
    "pickle_loaded": lambda td, path: pickle.loads(pickle.dumps(td.memmap(path))),
}


class _Copies(TorchDispatchMode):
    """Records how many values the largest new floating-point tensor holds."""

    largest = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        inputs = {
            _storage(x) for x in pytree.tree_leaves(args) if isinstance(x, Tensor)
        }
        if (
            isinstance(out, Tensor)
            and out.is_floating_point()
            and _storage(out) not in inputs
        ):
            self.largest = max(self.largest, out.numel())
        return out


class _CheckedRows(TensorClass):
    x: Tensor

    def __post_init__(self):
        if not self.x.isfinite().all():
            raise ValueError("Got values that are not finite.")


class TestSaveLoad:
    @_params(_SAVE_LOAD)
    def test_round_trip(self, op, tmp_path):
        for i, (kind, sizes, shape) in enumerate(
            [
                *((kind, SIZES, (2, 3)) for kind in KINDS),
                ("tensordict", ((0, 0),) * 3, (3,)),
                ("tensorclass", ((3, 2),), (1,)),
                ("tensorclass", ((3, 2),), ()),
            ]
        ):
            samples = _samples(kind, sizes)
            ids = torch.arange(len(sizes)).reshape(shape)
            batch = _batch(samples, shape)
            out = op(batch, tmp_path / f"batch{i}")
            for td in (out, batch):
                _assert_batch(td, samples, ids)
            if shape == (2, 3):
                for index in (1, slice(0, 1), (_ALL, [2, 0]), _MASK.reshape(shape)):
                    _assert_batch(out[index], samples, ids[index])

    @_params(_SAVE_LOAD)
    def test_entry_alone(self, op, tmp_path):
        samples = _samples()
        atoms = _batch(samples).atoms
        members = [s.atoms for s in samples]
        _assert_batch(op(atoms, tmp_path / "all"), members)
        _assert_batch(op(atoms[:0], tmp_path / "none"), members, torch.arange(0))

    def test_load_is_lazy(self, tmp_path):
        samples = _samples()
        _batch(samples).save(tmp_path)
        loaded = Crystal.load_memmap(tmp_path)
        assert isinstance(loaded.atoms.rows.pos, MemoryMappedTensor)
        with _Copies() as copies:
            out = loaded[torch.tensor([3, 5])]
        # 3 atoms with 3 coordinates, and two cells of 9 numbers
        assert copies.largest == 18
        _assert_batch(out, samples, torch.tensor([3, 5]))

    @pytest.mark.parametrize("nested", [False, True])
    def test_load_into_a_lazy_stack(self, nested, tmp_path):
        saved, other = (_batch(_samples("tensordict", x)) for x in (SIZES, SIZES[::-1]))
        out = lazy_stack(list(other.unbind(0)))
        if nested:
            saved, out = (TensorDict(n=td, batch_size=[6]) for td in (saved, out))
        saved.names, out.names = ["saved"], ["mine"]
        saved.memmap(tmp_path)
        assert out.load_memmap_(tmp_path) is out
        _assert_flat(_flat(out.contiguous()), [_flat(saved)])
        assert out.names == ["mine"]

    @pytest.mark.parametrize("swap", [False, True])
    @pytest.mark.parametrize("kind", ["tensordict", "tensorclass", "lazy stack"])
    def test_load_over_another_type(self, kind, swap, tmp_path):
        plain = TensorDict(energy=torch.ones(2), atoms=torch.ones(2), batch_size=[2])
        if kind == "tensorclass":
            plain = Crystal.from_tensordict(plain)
        elif kind == "lazy stack":
            plain = lazy_stack(list(plain.unbind(0)))
        saved, old = Packed(_atoms(3), counts=[1, 2]), plain
        if swap:
            saved, old = old, saved
        saved, old = (TensorDict(n=x, batch_size=[2]) for x in (saved, old))
        saved.memmap(tmp_path)
        out = old.clone()
        assert out.load_memmap_(tmp_path) is out
        assert type(out["n"]) is type(saved["n"])
        assert tensordict.assert_close(out, saved)
        # an entry cannot turn into one of another type itself
        out = old.clone()["n"]
        with pytest.raises((RuntimeError, ValueError)):
            out.load_memmap_(tmp_path / "n")
        assert tensordict.assert_close(out, old["n"])

    def test_load_what_does_not_fit(self, tmp_path):
        def make(counts):
            return Packed(_atoms(sum(counts)), counts=counts)

        TensorDict(batch_size=[2]).memmap(tmp_path / "empty")
        for name, old, saved in (
            ("other batch size", make([1, 2]), make([1, 1, 1])),
            ("locked", make([1, 2]).lock_(), make([2, 2])),
            ("empty", make([1, 2]), None),
        ):
            if saved is not None:
                saved.memmap(tmp_path / name)
                TensorDict(a=saved, batch_size=saved.batch_size).memmap(tmp_path / "td")
            before = old.clone()
            with pytest.raises(RuntimeError):
                old.load_memmap_(tmp_path / name)
            assert tensordict.assert_close(old, before)
            if saved is not None:
                td = TensorDict(a=old, batch_size=[2])
                td = td.lock_() if old.is_locked else td
                with pytest.raises(RuntimeError):
                    td.load_memmap_(tmp_path / "td")
                assert tensordict.assert_close(td["a"], before)
        # a lazy stack over a string
        samples = [TensorDict(a=TensorDict(b=make([n]))) for n in (1, 2)]
        lazy_stack(samples).memmap(tmp_path / "stack")
        with pytest.raises(RuntimeError, match="can't be loaded in place"):
            TensorDict(a="text", batch_size=[2]).load_memmap_(tmp_path / "stack")

    def test_load_of_other_counts_without_fields(self, tmp_path):
        def make(counts):
            rows = TensorDict(batch_size=[sum(counts)])
            return TensorDict(a=Packed(rows, counts=counts), batch_size=[len(counts)])

        lazy_stack(list(make([2, 1]).unbind(0))).memmap(tmp_path / "stack")
        make([0, 0, 0])["a"].memmap(tmp_path / "entry")
        for out, name in ((make([1, 2]), "stack"), (make([0, 0])["a"], "entry")):
            with pytest.raises(RuntimeError, match="can't be loaded in place"):
                out.load_memmap_(tmp_path / name)

    @_params(
        {
            "tensors": _atoms,
            "string": lambda n: TensorDict(s="text", batch_size=[n]),
            "no_fields": lambda n: TensorDict(batch_size=[n]),
        }
    )
    def test_load_of_a_save_that_stopped(self, op, tmp_path):
        old, new = (Packed(op(sum(c)), counts=c) for c in ([1, 2], [2, 3]))
        batch = TensorDict(a=old, batch_size=[2]).memmap(tmp_path)
        new.rows.memmap(tmp_path / "a" / "rows")  # but not the counts
        other = TensorDict(a=Packed(op(3), counts=[2, 1]), batch_size=[2])
        for load in (
            batch.memmap_refresh_,
            lambda: other.load_memmap_(tmp_path),
            lambda: TensorDict.load_memmap(tmp_path),
        ):
            with pytest.raises(RuntimeError, match="do not fit its rows"):
                load()
        for td, counts in ((batch, [1, 2]), (other, [2, 1])):
            assert td["a"].counts.tolist() == counts
            assert td["a"].rows.batch_size == (3,)
            assert all(x.shape[0] == 3 for x in td["a"].rows.values(True, True))

    @pytest.mark.parametrize("old", [(3, 5), (3,)], ids=str)
    @pytest.mark.parametrize("cls", [TensorDict, _CheckedRows])
    def test_load_of_rows_with_other_dims(self, cls, old, tmp_path):
        def make(shape):
            rows = cls(x=torch.ones(shape), batch_size=shape)
            return TensorDict(a=Packed(rows, counts=[1, 2]), batch_size=[2])

        saved = make((3, 2)).memmap(tmp_path)
        out = make(old).load_memmap_(tmp_path)
        assert out["a"].rows.batch_size == (3, 2)
        assert tensordict.assert_close(out, saved)

    @pytest.mark.parametrize("cls", [TensorDict, _CheckedRows, TensorDictParams])
    def test_load_reuses_the_rows(self, cls, tmp_path):
        # as it reuses a nested tensordict
        def make(x):
            rows = TensorDict(x=x, batch_size=[3])
            if cls is not TensorDict:
                rows = (
                    cls(rows) if cls is TensorDictParams else cls.from_tensordict(rows)
                )
            return TensorDict(a=Packed(rows, counts=[1, 2]), batch_size=[2])

        path = tmp_path / "td.tdz"
        make(torch.arange(3.0)).save(path)
        out = make(torch.zeros(3))
        rows = out["a"].rows
        out.load_memmap_(path)
        x = rows.get("x")
        assert out["a"].rows is rows and x.tolist() == [0, 1, 2]
        assert isinstance(x, torch.nn.Parameter) is (cls is TensorDictParams)

    @pytest.mark.parametrize("dim", [0, 1])
    @pytest.mark.parametrize("nested", [False, True])
    def test_load_of_a_dense_save_into_a_mapped_stack(self, dim, nested, tmp_path):
        def make():
            td = TensorDict(a=Packed(_atoms(3), counts=[1, 2]), batch_size=[2])
            stack = lazy_stack([td, td.clone()], dim)
            return TensorDict(g=stack, batch_size=[2, 2]) if nested else stack

        def files():
            paths = [path for path in sorted(saved.rglob("*")) if path.is_file()]
            return {path: path.read_bytes() for path in paths}

        saved, stack = tmp_path / "dense", make().memmap(tmp_path / "stack")
        make().contiguous().memmap(saved)
        before = files()
        with pytest.raises(RuntimeError):
            stack.load_memmap_(saved)
        assert files() == before
        # a stack with other entries can take the place of the save
        stack.update(make())
        stack.memmap_(saved)
        loaded = TensorDict.load_memmap(saved)
        assert type(loaded["g"] if nested else loaded) is LazyStackedTensorDict

    @pytest.mark.parametrize("num_threads", [0, 2])
    @pytest.mark.parametrize("lazy", [False, True])
    def test_save_that_raises_keeps_the_older_one(self, lazy, num_threads, tmp_path):
        # The rows are mapped to files of another save, which stops this one
        def make(entry):
            td = TensorDict(z=torch.zeros(2), a=entry, batch_size=[2])
            return lazy_stack(list(td.unbind(0))) if lazy else td

        def files():
            paths = [path for path in sorted(saved.rglob("*")) if path.is_file()]
            return {path: path.read_bytes() for path in paths}

        saved = tmp_path / "saved"
        make(Packed(_atoms(3), counts=[1, 2])).memmap(saved)
        before = files()
        entry = Packed(_atoms(3), counts=[1, 2]).memmap(tmp_path / "other")
        batch = make(entry)
        batch["z"] = torch.ones(2)  # it is written before the rows
        if lazy:
            batch.tensordicts[1]["a"] = entry[1]
        with pytest.raises(RuntimeError, match="already has a file associated"):
            batch.memmap(saved, num_threads=num_threads)
        assert files() == before

    @pytest.mark.parametrize("num_threads", [0, 2])
    @pytest.mark.parametrize("lazy", [False, True])
    def test_save_over_the_files_that_it_reads(self, lazy, num_threads, tmp_path):
        # The second entry is mapped to a file that the save of the first one
        # overwrites (#4190)
        def make(*entries):
            if lazy:
                return lazy_stack([TensorDict(a=x, batch_size=[2]) for x in entries])
            return TensorDict(dict(zip("ab", entries)), batch_size=[2])

        a, b = (Packed(_atoms(3), counts=counts) for counts in ([1, 2], [2, 1]))
        make(a, b).memmap(tmp_path)
        old = TensorDict.load_memmap(tmp_path)
        old = [td["a"] for td in old.tensordicts] if lazy else [old["a"], old["b"]]
        td = make(*old[::-1])
        td.memmap(tmp_path, copy_existing=True, num_threads=num_threads)
        assert tensordict.assert_close(TensorDict.load_memmap(tmp_path), make(b, a))

    @pytest.mark.parametrize("num_threads", [0, 2])
    def test_save_counts_over_a_file_that_it_reads(self, num_threads, tmp_path):
        # "b" is mapped to the file that the counts of "a" go to
        TensorDict(a=TensorDict(counts=torch.tensor([7, 8]))).memmap(tmp_path)
        old = TensorDict.load_memmap(tmp_path)["a", "counts"]
        td = TensorDict(a=Packed(_atoms(3), counts=[1, 2]), b=old, batch_size=[2])
        td.memmap(tmp_path, copy_existing=True, num_threads=num_threads)
        loaded = TensorDict.load_memmap(tmp_path)
        assert loaded["a"].counts.tolist() == [1, 2]
        assert loaded["b"].tolist() == [7, 8]

    @pytest.mark.parametrize("nested", [False, True])
    def test_stopped_save_into_a_new_folder_does_not_load(
        self, nested, monkeypatch, tmp_path
    ):
        # #4171: as for a TensorDict, the meta.json of a Packed entry at the top
        # of a threaded save into a new folder is written last
        opened, finish = threading.Event(), threading.Event()
        populate = td_module._populate_memmap

        def slow(**kwargs):
            tensor = populate(**kwargs)
            if not opened.is_set():
                opened.set()
                assert finish.wait(60)
            return tensor

        monkeypatch.setattr(td_module, "_populate_memmap", slow)
        # rows of a tensorclass wait for their own tensors
        rows = TensorDict(pos=torch.randn(5, 3), kind=torch.arange(5), batch_size=[5])
        batch = Packed(rows, counts=[2, 3])
        if nested:
            batch = TensorDict(a=batch, batch_size=[2])
        thread = threading.Thread(
            target=batch.memmap, args=(tmp_path,), kwargs={"num_threads": 2}
        )
        thread.start()
        try:
            assert opened.wait(60)
            # time for the other thread to write all that it can
            thread.join(0.3)
            assert thread.is_alive()
            with pytest.raises(FileNotFoundError):
                TensorDict.load_memmap(tmp_path)
        finally:
            finish.set()
            thread.join(60)
        assert tensordict.assert_close(TensorDict.load_memmap(tmp_path), batch)

    @pytest.mark.parametrize("method", ["memmap", "memmap_", "memmap_like"])
    def test_failed_save_into_a_new_folder_does_not_load(
        self, method, monkeypatch, tmp_path
    ):
        # #4171, as for a TensorDict
        def make():
            rows = TensorDict(
                pos=torch.randn(5, 3), kind=torch.arange(5), batch_size=[5]
            )
            return Packed(rows, counts=[2, 3])

        populate = td_module._populate_memmap

        def fail(*, key, **kwargs):
            # not a directory in the place of the file: memmap_like warns that
            # it grows the file if the directory is smaller, as on a tmpfs
            if key == "pos":
                raise OSError("cannot write")
            return populate(key=key, **kwargs)

        monkeypatch.setattr(td_module, "_populate_memmap", fail)
        with pytest.raises(OSError, match="cannot write"):
            getattr(make(), method)(tmp_path, num_threads=2)
        monkeypatch.setattr(td_module, "_populate_memmap", populate)
        with pytest.raises(FileNotFoundError):
            TensorDict.load_memmap(tmp_path)
        batch = make()
        batch.memmap(tmp_path, num_threads=2)
        assert tensordict.assert_close(TensorDict.load_memmap(tmp_path), batch)

    def test_load_into_a_class_that_checks_its_values(self, tmp_path):
        batch = TensorDict(
            a=Packed(_CheckedRows(torch.arange(3.0), batch_size=[3]), counts=[1, 2]),
            batch_size=[2],
        )
        mapped = batch.memmap(tmp_path)
        out = batch.clone().zero_().load_memmap_(tmp_path)
        for td in (out, mapped.memmap_refresh_()):
            assert tensordict.assert_close(td, batch)

    def test_read_only_load(self, tmp_path):
        saved = Packed(_atoms(3), counts=[1, 2])
        saved.memmap(tmp_path)
        loaded = TensorDict.load_memmap(tmp_path, mode="r")
        loaded.rows.zero_()
        loaded.memmap_()
        assert tensordict.assert_close(TensorDict.load_memmap(tmp_path), saved)

    @pytest.mark.parametrize("old", ["packed", "plain"])
    def test_load_keeps_the_names(self, old, tmp_path):
        def make(name, x):
            return TensorDict(a=x, batch_size=[2], names=[name])

        packed = Packed(_atoms(3), counts=[1, 2])
        make("saved", packed).memmap(tmp_path)
        td = make("mine", packed.clone() if old == "packed" else torch.zeros(2))
        stack = lazy_stack(list(td.unbind(0)))
        stack.names = ["mine"]
        assert stack.load_memmap_(tmp_path).names == ["mine"]
        if old == "packed":
            assert td.load_memmap_(tmp_path)["a"].names == ["mine"]

    def test_stack_mapped_elsewhere(self, tmp_path):
        # the stack raises before it changes a file of the batch that is there
        samples = [TensorDict(a=Packed(_atoms(n))) for n in (1, 2)]
        torch.stack(samples).memmap(tmp_path / "batch")
        stack = lazy_stack(
            [td.memmap_(tmp_path / str(i)) for i, td in enumerate(samples)]
        )
        with pytest.raises(RuntimeError, match="already has a file associated"):
            stack.memmap(tmp_path / "batch")
        loaded = TensorDict.load_memmap(tmp_path / "batch")
        assert tensordict.assert_close(loaded, torch.stack(samples))

    def test_memmap_like(self, batch, tmp_path):
        for out in (batch.memmap_like(tmp_path), TensorDict.load_memmap(tmp_path)):
            assert out["atoms"].counts.equal(batch["atoms"].counts)
            assert isinstance(out["atoms"].rows["pos"], MemoryMappedTensor)
            assert _flat(out).keys() == _flat(batch).keys()

    def test_writes_reach_the_file(self, tmp_path):
        samples, others = _samples("tensordict"), _samples("tensordict")
        batch = _batch(samples).memmap_(tmp_path)
        TensorDict.load_memmap(tmp_path)[1:3] = _batch(others)[1:3]
        ids = torch.tensor([0, 7, 8, 3, 4, 5])
        for td in (TensorDict.load_memmap(tmp_path), batch, batch.memmap_refresh_()):
            _assert_batch(td, samples + others, ids)

    @pytest.mark.parametrize(
        "op",
        [
            lambda batch, path: (
                _reordered(batch).memmap(path),
                batch.memmap_refresh_(),
            )[1],
            lambda batch, path: _reordered(batch).load_memmap_(path),
            lambda batch, path: (
                tensordict.append_memmap(path, batch),
                TensorDict.load_memmap(path)[6:],
            )[1],
        ],
        ids=["refresh", "load_memmap_", "append"],
    )
    def test_files_with_other_counts(self, op, tmp_path):
        # Right, or raises
        samples = _samples("tensordict")
        batch = _batch(samples).memmap_(tmp_path)
        try:
            out = op(batch, tmp_path)
        except _ERRORS as err:
            _flat(TensorDict.load_memmap(tmp_path))
            assert "append" not in str(err) or "torch.cat" in str(err)
            return
        ids = torch.arange(6)
        if out["cell"][0].equal(samples[5]["cell"]):
            ids = ids.flip(0)
        _assert_batch(out, samples, ids)

    def test_weights_only(self, tmp_path):
        samples = _samples("tensordict")
        torch.save(_batch(samples), tmp_path / "batch.pt")
        out = torch.load(tmp_path / "batch.pt", weights_only=True)
        _assert_batch(out, samples)

    @pytest.mark.parametrize(
        "counts", [[0, 1, 3], [3, 1, 3], [-1, 4, 3], [2, 1, 4]], ids=str
    )
    def test_damaged_counts(self, counts, tmp_path):
        rows = TensorDict(x=torch.arange(6), batch_size=[6])
        td = TensorDict(a=Packed(rows, counts=[2, 1, 3]), batch_size=[3])
        td.memmap(tmp_path / "map")
        np.array(counts).tofile(tmp_path / "map" / "a" / "counts.memmap")
        with pytest.raises(RuntimeError, match=re.escape(str(tmp_path / "map" / "a"))):
            TensorDict.load_memmap(tmp_path / "map")
        td.consolidate(filename=tmp_path / "file")
        data = (tmp_path / "file").read_bytes()
        assert data.count(b"[2, 1, 3]") == 1
        old, size = data.replace(b"[2, 1, 3]", str(counts).encode()), len(data)
        length = int.from_bytes(data[-8:], "little") + len(old) - size
        (tmp_path / "file").write_bytes(old[:-8] + length.to_bytes(8, "little"))
        with pytest.raises(RuntimeError, match="in consolidated metadata do not fit"):
            tensordict.from_consolidated(tmp_path / "file")

    def test_names_are_saved(self, tmp_path):
        rows = TensorDict(x=torch.arange(6), batch_size=[6])
        td = TensorDict(a=Packed(rows, counts=[2, 1, 3]), batch_size=[3], names=["n"])
        td.memmap(tmp_path / "map")
        leaves, spec = pytree.tree_flatten(td)
        td["a"].memmap(tmp_path / "entry")
        assert TensorDict.load_memmap(tmp_path / "entry").names == ["n"]
        for out in (
            TensorDict.load_memmap(tmp_path / "map"),
            pickle.loads(pickle.dumps(td.consolidate())),
            pytree.tree_unflatten(leaves, spec),
        ):
            assert out["a"].names == out.names == ["n"]

    def test_symlink(self, tmp_path):
        target = tmp_path / "target"
        target.mkdir()
        (tmp_path / "map" / "atoms").mkdir(parents=True)
        (tmp_path / "map" / "atoms" / "rows").symlink_to(target)
        with pytest.raises(RuntimeError, match="symlink"):
            _batch(_samples("tensordict")).memmap(tmp_path / "map")
        assert not list(target.iterdir())

    def test_caches_are_not_pickled(self, batch):
        size = len(pickle.dumps(batch))
        batch["atoms"].offsets, batch["atoms"].batch_index
        assert len(pickle.dumps(batch)) == size


_FRESH = {
    "from_consolidated": """
        out = tensordict.from_consolidated(path)["atoms"]
        assert out.counts.tolist() == [1, 3]
    """,
    "compiled": """
        def fn(x, counts):
            return Packed(TensorDict(x=x, batch_size=[4]), counts=counts)
        fn = torch.compile(fn, backend="eager")
        x = torch.arange(4.0)
        a, b = fn(x, torch.tensor([1, 3])), fn(x, torch.tensor([3, 1]))
        try:
            a + b
        except RuntimeError:
            pass
        else:
            raise AssertionError("rows of other elements were added")
    """,
}


@pytest.mark.parametrize("name", _FRESH)
def test_first_entry_of_a_process(name, tmp_path):
    rows = TensorDict(x=torch.arange(4.0), batch_size=[4])
    batch = TensorDict(atoms=Packed(rows, counts=[1, 3]), batch_size=[2])
    batch.consolidate(filename=tmp_path / "batch")
    code = "import sys, tensordict, torch\nfrom tensordict import Packed, TensorDict\n"
    code += "path = sys.argv[1]\n" + textwrap.dedent(_FRESH[name])
    subprocess.run([sys.executable, "-c", code, tmp_path / "batch"], check=True)


def test_consolidated_batch_without_elements(tmp_path):
    packed = Packed(_atoms(0), counts=torch.zeros(0, 3, dtype=torch.int64))
    TensorDict(a=packed, batch_size=[0, 3]).consolidate(filename=tmp_path / "batch")
    out = tensordict.from_consolidated(tmp_path / "batch")
    assert out["a"].batch_size == (0, 3)


def _double_values(td):
    return td.apply(lambda x: x * 2)


def _identity(x):
    return x


class TestWorkers:
    @pytest.mark.parametrize("num_workers", [0, 2])
    def test_data_loader(self, num_workers):
        samples = _samples()
        first, second = DataLoader(samples, batch_size=4, num_workers=num_workers)
        _assert_batch(first, samples, torch.arange(4))
        _assert_batch(second, samples, torch.arange(4, 6))

    def test_data_loader_over_a_batch(self):
        samples = _samples()
        loader = DataLoader(_batch(samples), batch_size=4, collate_fn=_identity)  # noqa: TOR401
        first, second = loader
        _assert_batch(first, samples, torch.arange(4))
        _assert_batch(second, samples, torch.arange(4, 6))

    @pytest.mark.skipif(sys.platform != "linux", reason="needs a fork")
    def test_fork_after_threads(self):
        # torch waits forever in a child for the threads of its parent
        code = """
            import os, signal, torch
            from tensordict import Packed, TensorDict
            rows = TensorDict(x=torch.arange(4.0), batch_size=[4])
            def make():
                return TensorDict(a=Packed(rows, counts=[1, 3]), batch_size=[2])
            batch, index = make(), torch.tensor([1, 0])
            torch.set_num_threads(4)
            torch.repeat_interleave(torch.arange(4), torch.tensor([1, 2, 3, 4]))
            torch.rand(500, 500).mm(torch.rand(500, 500))
            pid = os.fork()
            if pid == 0:
                signal.alarm(60)
                batch = make()
                batch["a"].per_row(torch.ones(2))
                batch["a"].segment_reduce(torch.ones(4), "max")
                batch[index] = batch[index]
                torch.stack([batch, batch], 1)
                os._exit(0)
            raise SystemExit(os.waitpid(pid, 0)[1] != 0)
        """
        env = {**os.environ, "OMP_NUM_THREADS": "4"}
        code = "import warnings; warnings.simplefilter('ignore')\n" + textwrap.dedent(
            code
        )
        subprocess.run([sys.executable, "-c", code], check=True, env=env)

    def test_queue(self):
        samples = _samples()
        queue = mp.get_context("spawn").SimpleQueue()
        for value, ids in (
            (samples[1], torch.tensor(1)),
            (_batch(samples), torch.arange(6)),
        ):
            queue.put(value)
            _assert_batch(queue.get(), samples, ids)

    @pytest.mark.parametrize("chunksize", [0, 4])
    @pytest.mark.parametrize("start_method", mp.get_all_start_methods()[:1])
    def test_map(self, chunksize, start_method):
        samples = _samples()
        out = _batch(samples).map(
            _double_values,
            num_workers=1,
            chunksize=chunksize,
            mp_start_method=start_method,
            generator=torch.Generator(),
        )
        _assert_values(out, [_plain(s) * 2 for s in samples], samples)

    @pytest.mark.parametrize("shared", [False, True])
    @pytest.mark.parametrize("dim", [0, 1])
    def test_map_out(self, dim, shared):
        batch = _batch(_samples("tensordict"), (2, 3)).select(
            "cell", ("atoms", "rows", "pos")
        )
        for chunksize in (0, 1):
            out = batch.clone().zero_()
            out = out.share_memory_() if shared else out
            kwargs = {"num_workers": 1, "chunksize": chunksize, "out": out}
            kwargs["mp_start_method"] = mp.get_all_start_methods()[0]
            kwargs["generator"] = torch.Generator()
            if dim == 0:
                batch.map(_double_values, dim, **kwargs)
                _assert_flat(_flat(out), [_flat(batch * 2)])
                continue
            # a part of the batch along this dim has a copy of the rows
            with pytest.raises(NotImplementedError, match="map"):
                batch.map(_double_values, dim, **kwargs)
            _assert_flat(_flat(out), [_flat(batch * 0)])


# Functions that write into a tensordict ``out``, each with ``td`` as its result
_INTO = {
    "stack": lambda td, out: torch.stack(list(td.unbind(0)), out=out),
    "stack_1": lambda td, out: torch.stack(list(td.unbind(1)), 1, out=out),
    "lazy_stack": lambda td, out: lazy_stack(list(td.unbind(0)), out=out),
    "cat": lambda td, out: torch.cat(td.split(1), out=out),
    "gather": lambda td, out: torch.gather(
        td, 0, torch.arange(2)[:, None].expand(2, 3), out=out
    ),
    "apply": lambda td, out: td.apply(torch.clone, out=out),
    "named_apply": lambda td, out: td.named_apply(lambda _, x: x.clone(), out=out),
    "where": lambda td, out: td.where(torch.ones(2, 3, dtype=torch.bool), td, out=out),
}


def test_apply_to_whole_rows():
    # is_leaf says what the function gets: here all the Atoms as one object
    batch, seen = _batch(_samples()), []

    def double(name, x):
        seen.append((name, type(x)))
        return x * 2

    out = batch.named_apply(double, is_leaf=lambda cls: cls in (Atoms, Bonds, Tensor))
    assert ("rows", Atoms) in seen and ("rows", Bonds) in seen
    _assert_flat(_flat(out), [_flat(batch * 2)])
    assert type(out.atoms) is Packed and type(out.atoms.rows) is Atoms


class TestStack:
    @pytest.mark.parametrize("name", _INTO)
    def test_out(self, kind, name):
        batch = _batch(_samples(kind), (2, 3))
        forms = [lambda td: td, _entry]
        if not tensordict.is_tensorclass(batch):
            forms.append(
                lambda td: TensorDict(x=torch.ones(2, 3), g=td, batch_size=[2, 3])
            )
        elif name == "lazy_stack":
            forms = forms[1:]  # no out= for tensorclasses
        for form in forms:
            td, out = form(batch), torch.zeros_like(form(batch))
            want, leaves = _flat(td), list(out.values(True, True))
            result = _INTO[name](td, out)
            for x in (result, out):
                _assert_flat(_flat(x), [want])
            if name not in ("apply", "named_apply", "where"):  # these replace leaves
                for old, new in zip(leaves, out.values(True, True)):
                    assert old.data_ptr() == new.data_ptr()
            # other counts: nothing is written, not even into the plain fields
            out = form(_reordered(batch)).clone()
            before = _flat(out.clone())
            with pytest.raises(RuntimeError, match="numbers of rows"):
                _INTO[name](td, out)
            _assert_flat(_flat(out), [before])

    def test_out_is_a_lazy_stack(self):
        samples = _samples("tensordict")
        for i, sample in enumerate(samples):
            sample["steps"] = torch.ones(i + 1)  # as a dense stack could not
        out = lazy_stack([torch.zeros_like(sample) for sample in samples])
        torch.stack(samples, out=out)
        for got, sample in zip(out.unbind(0), samples):
            _assert_flat(_flat(got), [_flat(sample)])
        # the first sample fits, and another one does not
        before = [_flat(sample) for sample in samples]
        others = [sample.clone().zero_() for sample in samples]
        others[4]["atoms"] = others[3]["atoms"]
        with pytest.raises(RuntimeError, match="numbers of rows"):
            torch.stack(others, out=out)
        for got, want in zip(out.unbind(0), before):
            _assert_flat(_flat(got), [want])

    def test_out_with_other_keys(self):
        # as for plain entries, stack skips the keys that only one side has
        samples = _samples("tensordict")
        out = _batch(samples).select("atoms", "energy").zero_()
        out["more"] = torch.ones(6)
        torch.stack(samples, out=out)
        assert out["more"].equal(torch.ones(6)) and "bonds" not in out.keys()
        want = _batch(samples).select("atoms", "energy")
        _assert_flat(_flat(out.exclude("more")), [_flat(want)])

    def test_functions(self, kind):
        samples = _samples(kind)
        for out in (
            type(samples[0]).stack(samples),
            TensorDict.maybe_dense_stack(samples),
            tensordict.collate(samples),
        ):
            _assert_batch(out, samples)

    def test_mixed_cat(self):
        entry = Packed(TensorDict(x=torch.zeros(3), batch_size=[3]), counts=[1, 2])
        other = TensorDict(rows=TensorDict(x=torch.zeros(2), batch_size=[2]))
        other.batch_size = [2]
        for pair in ([entry, other], [other, entry]):
            for kwargs in ({}, {"device": "cpu"}, {"out": other.clone()}):
                with pytest.raises((NotImplementedError, TypeError), match="Packed"):
                    tensordict._torch_func._cat(pair, 0, **kwargs)

    @pytest.mark.parametrize("fn", [torch.stack, torch.cat])
    def test_wrong_operands(self, fn):
        batch = _batch(_samples("tensordict", ((1, 1),) * 3))
        # An entry that is Packed in one operand only
        rows = batch["atoms"].rows
        for other in (TensorDict(rows=rows, batch_size=[3]), rows, torch.zeros(3, 3)):
            mixed = batch.copy()
            mixed["atoms"] = other
            for pair in ([batch, mixed], [mixed, batch]):
                with pytest.raises(_ERRORS):
                    fn(pair)
                with pytest.raises(_ERRORS):
                    fn([td["atoms"] for td in pair])
        # Rows with other fields
        more = batch.clone()
        more["atoms"].rows["mass"] = torch.zeros(3)
        with pytest.raises((KeyError, RuntimeError)):
            fn([batch, more])

    @pytest.mark.parametrize(
        "cls", [TensorDict, functools.partial(Crystal, bonds=None, energy=None)]
    )
    def test_unpacked_rows(self, cls):
        samples = [
            cls(cell=torch.eye(3), atoms=_atoms(n), batch_size=[]) for n in (2, 3)
        ]
        with pytest.raises(RuntimeError, match="to stack is incompatible") as err:
            torch.stack(samples)
        assert "atoms" in str(err.value)
        assert "tensordict.Packed" in str(err.value)


def _load_state(td):
    target = torch.zeros_like(td)
    target.load_state_dict(td.state_dict())
    return target


# Calls that raise, or that give the batch back
_LOSSY = {
    "to_dict": lambda td, path: TensorDict.from_dict(td.to_dict(), batch_size=[6]),
    "state_dict": lambda td, path: _load_state(td),
    "to_namedtuple": lambda td, path: TensorDict.from_namedtuple(td.to_namedtuple()),
    "to_pytree": lambda td, path: TensorDict.from_pytree(
        td.to_pytree(), batch_size=[6]
    ),
    "from_consolidated": lambda td, path: (
        td.consolidate(filename=path),
        tensordict.from_consolidated(path),
    )[1],
    "safetensors": lambda td, path: (
        tensordict.to_safetensors(td, path),
        tensordict.from_safetensors(path),
    )[1],
}
# Calls that raise, before they import the package that they need
_UNSUPPORTED = {
    "vmap": lambda td, path: torch.vmap(lambda x: x + 1)(td),
    "h5": lambda td, path: td.to_h5(path.with_suffix(".h5")),
    "h5_set": lambda td, path: PersistentTensorDict(
        filename=path.with_suffix(".h5"), mode="w", batch_size=[6]
    ).set("atoms", td.get("atoms", td)),
    "zarr": lambda td, path: td.to_zarr(path),
    "pandas": lambda td, path: td.to_pandas(separator="."),
    "csv": lambda td, path: td.to_csv(path, separator="."),
    "json": lambda td, path: td.to_json(path, separator="."),
    "parquet": lambda td, path: td.to_parquet(path, separator="."),
    "mds": lambda td, path: td.to_mds(out=str(path)),
    "load_state_dict": lambda td, path: td.load_state_dict(
        TensorDict(energy=torch.zeros(6), batch_size=[6]).state_dict()
    ),
    "to_struct_array": lambda td, path: td.to_struct_array(),
    "numpy": lambda td, path: td.numpy(),
    "tolist": lambda td, path: td.tolist(),
    "flatten_keys": lambda td, path: td.flatten_keys("."),
    "pack": lambda td, path: td.float().pack(),
    "params": lambda td, path: TensorDictParams(td.float()),
    "broadcast": lambda td, path: td.broadcast(0),
    "reduce": lambda td, path: td.reduce(0),
    "all_reduce": lambda td, path: td.all_reduce(),
    "all_gather": lambda td, path: td.all_gather(),
}


@pytest.fixture
def process_group():
    distributed = torch.distributed
    distributed.init_process_group(
        "gloo", store=distributed.HashStore(), rank=0, world_size=1
    )
    yield
    distributed.destroy_process_group()


_LAZY_OPS = {
    "clone": lambda td: td.clone(),
    "copy": copy.copy,
    "deepcopy": copy.deepcopy,
    "pickle": lambda td: pickle.loads(pickle.dumps(td)),
    "to": lambda td: td.to("cpu"),
    "detach": lambda td: td.detach(),
    "consolidate": lambda td: td.consolidate(),
    "slice": lambda td: td[1:4],
    "index": lambda td: td[torch.tensor([2, 0, 2])],
    "mask": lambda td: td[_MASK],
    "none": lambda td: td[None],
    "split": lambda td: td.split(4)[1],
    "unbind": lambda td: torch.stack(td.unbind(0)),
    "cat": lambda td: torch.cat([td, td]),
    "stack": lambda td: torch.stack([td, td], 1),
    "unsqueeze": lambda td: td.unsqueeze(1),
    "reshape": lambda td: td.reshape(2, 3),
    "permute": lambda td: td.reshape(2, 3).permute(1, 0),
    "expand": lambda td: td.expand(2, 6),
    "repeat_interleave": lambda td: td.repeat_interleave(2, 0),
    "number": lambda td: td * 2,
    "tensor": lambda td: td * torch.arange(6),
    "lazy": lambda td: td + td.clone(),
    "dense": lambda td: td + td.contiguous(),
    "reflected": lambda td: td.contiguous() + td,
    "eq": lambda td: td == td.clone(),
    "where": lambda td: td.where(_MASK, td * 2),
    "masked_fill": lambda td: td.masked_fill(_MASK, 0),
    "apply": lambda td: td.apply(lambda x: x + 1),
    "select": lambda td: td.select(("atoms", "rows", "pos"), "cell"),
    "exclude": lambda td: td.exclude(("atoms", "rows", "pos")),
    "nested": lambda td: TensorDict(g=td, batch_size=[6])[_MASK].contiguous()["g"],
}


# In place; with a key, the write takes the value of this key
_LAZY_WRITES = {
    "set": (lambda td, key, x: td.set(key, x, inplace=True), "atoms"),
    "set_": (lambda td, key, x: td.set_(key, x), "atoms"),
    "set_at_": (lambda td, key, x: td.set_at_(key, x, slice(None)), "atoms"),
    "update": (lambda td, x: td.update(x, inplace=True), None),
    "update_": (lambda td, x: td.update_(x), None),
    "copy_": (lambda td, x: td.copy_(x), None),
    "slice": (lambda td, x: operator.setitem(td, slice(None), x), None),
    "mask": (lambda td, x: operator.setitem(td, torch.ones(6).bool(), x), None),
    "index": (lambda td, x: operator.setitem(td, torch.arange(6), x), None),
    "update_at_": (lambda td, x: td.update_at_(x, slice(None)), None),
    "update dict": (lambda td, x: td.update(dict(x.contiguous().items())), None),
    "update_ dict": (lambda td, x: td.update_(dict(x.contiguous().items())), None),
    "update_at_ dict": (
        lambda td, x: td.update_at_(dict(x.contiguous().items()), slice(None)),
        None,
    ),
}


class TestLazyStack:
    """What a lazy stack does to each sample is right. It does not join their rows: reading an entry of all the samples raises."""

    @pytest.mark.parametrize("op", _LAZY_OPS.values(), ids=_LAZY_OPS)
    @pytest.mark.parametrize("kind", ["tensordict", "tensorclass"])
    def test_operation(self, op, kind):
        samples = [sample.exclude("fixed") for sample in _double(_samples(kind))]
        lazy, batch = lazy_stack(samples), _batch(samples)
        out, want = op(lazy), op(batch)
        assert out.batch_size == want.batch_size
        _assert_flat(_flat(out), [_flat(want)])
        assert _classes(_dense(out)) == _classes(want)

    @pytest.mark.parametrize("dim", [0, 1, -1])
    def test_dense(self, dim):
        samples = _samples("tensordict")
        batch, ids = _batch(samples, (2, 3)), torch.arange(6).reshape(2, 3)
        batch.names = ["x", "y"]
        lazy = lazy_stack([batch, batch.flip(0)], dim)
        want = torch.stack([ids, ids.flip(0)], dim)
        for stack in (lazy, lazy_stack([lazy, lazy])[0]):
            for out in (stack.contiguous(), stack.to_tensordict(), stack.densify()):
                _assert_batch(out, samples, want)
                assert out.names == torch.stack([batch, batch], dim).names
        nested = TensorDict(g=lazy, batch_size=lazy.batch_size)
        _assert_batch(nested.contiguous()["g"], samples, want)

    # A dim of the rows can have the name of a dim of the batch
    @pytest.mark.parametrize("rows_name", ["atom", "a"])
    def test_names(self, rows_name):
        def make(wrap=lambda td: td):
            rows = TensorDict(x=torch.arange(3), batch_size=[3], names=[rows_name])
            td = TensorDict(atoms=Packed(rows, counts=[1, 2]), batch_size=[2])
            return lazy_stack([wrap(td.clone()) for _ in range(2)])

        def nest(td):
            return TensorDict(g=lazy_stack(list(td.unbind(0))), batch_size=[2])

        for stack in (make(), lazy_stack([make(), make()]), make(nest)):
            names = ["a", "b", "c"][: stack.batch_dims]
            stack.names = names
            assert stack.names == stack.clone().names == stack.densify().names == names

    def test_keys(self):
        samples = _samples("tensordict")
        lazy, batch = lazy_stack(samples), _batch(samples)
        for args in ((), (True,), (True, True)):
            assert set(lazy.keys(*args)) == set(batch.keys(*args))
        assert ("atoms", "rows", "pos") in lazy.keys(True)
        assert "Packed" in repr(lazy)

    @pytest.mark.parametrize("nested", [False, True])
    def test_what_raises(self, nested):
        def make():
            lazy = lazy_stack(_samples("tensordict"))
            return TensorDict(g=lazy, batch_size=[6]) if nested else lazy

        entry = ("g", "atoms") if nested else ("atoms",)
        pos, new = (*entry, "rows", "pos"), (*entry, "rows", "new")
        td = make()
        want = _flat(td)
        for call in (
            lambda: td.get(entry),
            lambda: td.get(entry, None),
            lambda: td[pos],
            lambda: td.set(new, torch.zeros(14)),
            lambda: td.set(pos, torch.zeros(14, 3), inplace=True),
            lambda: td.set_at_(pos, 0.0, 0),
            lambda: td.set_non_tensor(new, "a"),
            lambda: td.fill_(entry, 1.0),
            lambda: td.to_dict(),
        ):
            with pytest.raises(NotImplementedError, match="contiguous|Packed"):
                call()
            _assert_flat(_flat(td), [want])
        for call in (
            lambda td: td.pop(pos),
            lambda td: td.del_(pos),
            lambda td: td.rename_key_(pos, new),
        ):
            td = make()
            want = _flat(td)
            try:
                call(td)
            except NotImplementedError:
                _assert_flat(_flat(td), [want])
            else:
                assert pos not in td.contiguous().keys(True)

    def test_members(self):
        entry = Packed(TensorDict(x=torch.zeros(3), batch_size=[3]), counts=[1, 2])
        plain = TensorDict(rows=TensorDict(x=torch.zeros(2)), batch_size=[2])
        empty = LazyStackedTensorDict(stack_dim=0)
        for call in (
            lambda: lazy_stack([entry, entry]),
            lambda: lazy_stack([plain, entry]),
            lambda: LazyStackedTensorDict(entry, stack_dim=0),
            lambda: empty.append(entry),
            lambda: empty.extend([entry]),
        ):
            with pytest.raises(NotImplementedError, match="torch.stack"):
                call()

    @pytest.mark.parametrize("name", _LAZY_WRITES)
    @pytest.mark.parametrize("nested", [False, True])
    def test_writes_of_other_counts(self, name, nested):
        # the last member differs, and the write reaches it last
        samples = _double(_samples("tensordict"))
        misfit = _double(_samples("tensordict", (*SIZES[:-1], SIZES[-2])))
        for others, fits in ((misfit, False), (_double(samples), True)):
            for lazy_value in (False, True):
                lazy, value = lazy_stack([s.clone() for s in samples]), _batch(others)
                before = _flat(lazy)
                if lazy_value:
                    value = lazy_stack(others)
                write, key = _LAZY_WRITES[name]
                if key and lazy_value or "dict" in name and nested:
                    continue  # reads the entry of the value
                td, path = lazy, key
                if nested:
                    td, path = TensorDict(g=lazy, batch_size=[6]), key and ("g", key)
                    value = value if key else TensorDict(g=value, batch_size=[6])
                args = (td, path, value[key]) if key else (td, value)
                if fits:
                    write(*args)
                    want = [
                        _flat(_batch(others).select(key) if key else _batch(others))
                    ]
                    _assert_flat(_flat(lazy.select(key) if key else lazy), want)
                else:
                    with pytest.raises(RuntimeError):
                        write(*args)
                    _assert_flat(_flat(lazy), [before])

    @pytest.mark.parametrize("name", ["update_", "copy_"])
    def test_value_without_a_batch_size(self, name):
        # as many rows in the batch as in each element: they must not go to each
        def rows(x, **kwargs):
            return Packed(TensorDict(x=torch.tensor(x), batch_size=[3]), **kwargs)

        lazy = lazy_stack([TensorDict(a=rows([0, 0, 0])) for _ in range(3)])
        value = TensorDict(a=rows([1, 2, 3], counts=[1, 1, 1]), batch_size=[])
        with pytest.raises(RuntimeError, match="batch size"):
            getattr(lazy, name)(value)
        assert not lazy.contiguous()["a", "rows", "x"].any()

    @pytest.mark.parametrize("dim", [0, 1])
    @pytest.mark.parametrize("sizes", [[3], [1, 3], [2, 1]], ids=str)
    @pytest.mark.parametrize("name", ["copy_", "update_"])
    def test_value_that_broadcasts(self, name, sizes, dim):
        # Rows do not broadcast as the other leaves do, not even if there are as
        # many of them as members in the stack
        counts = torch.tensor([[0, 1, 2]] * 2 if sizes[-1] == 3 else [[1] * 3] * 2)

        def make(value, counts):
            x = torch.arange(1.0, int(counts.sum()) + 1) * value
            atoms = Packed(TensorDict(x=x, batch_size=[len(x)]), counts=counts)
            e = torch.full(counts.shape, value)
            return TensorDict(atoms=atoms, e=e, batch_size=counts.shape)

        td = lazy_stack(list(make(0.0, counts).unbind(dim)), dim)
        value = make(1.0, counts[tuple(slice(0, n) for n in sizes)[-len(sizes) :]])
        if len(sizes) == 1:
            value = value[0]
        with pytest.raises(RuntimeError, match="batch size"):
            getattr(td, name)(value)
        assert not td.contiguous()["atoms", "rows", "x"].any() and not td["e"].any()
        # the other entries still broadcast, where torch would
        if sizes == [3] or dim == 0 and sizes == [1, 3]:
            getattr(td, name)(value.select("e"))
            assert td["e"].all()

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("lacks", [None, 0, -1])
    @pytest.mark.parametrize("n", [2, 3])
    # those of the members, others, one row for all, one row for the first member,
    # and a tensor in place of the entry
    @pytest.mark.parametrize("counts", [[1, 2], [2, 1], [1, 0], [1, 3], None], ids=str)
    def test_value_for_all_members(self, counts, n, lacks, nested):
        # update_ gives the leaves of such a value to each member. The rows are
        # none, also if a member, the first one too, lacks the entry
        def make(value, counts=(1, 2)):
            x = torch.full((sum(counts),), value)
            atoms = Packed(TensorDict(x=x, batch_size=[len(x)]), counts=counts)
            return TensorDict(e=torch.full((2,), value), atoms=atoms, batch_size=[2])

        members, value = [make(0.0) for _ in range(n)], make(1.0, counts or (1, 2))
        if lacks is not None:
            del members[lacks]["atoms"]
        if counts is None:
            value["atoms"] = torch.ones(2)
        td = lazy_stack(members)
        if nested:
            td = TensorDict(z=torch.zeros(()), n=td)
            value = TensorDict(z=torch.ones(()), n=value)
        with pytest.raises(RuntimeError, match="Packed entr"):
            td.update_(value)
        assert not any(x.any() for m in members for x in m.values(True, True))
        assert not nested or td["z"] == 0
        td.update_(value.exclude("atoms", ("n", "atoms")))
        assert all(member["e"].all() for member in members)
        rows = [m["atoms", "rows", "x"] for m in members if "atoms" in m.keys()]
        assert len(rows) == n - (lacks is not None) and not torch.cat(rows).any()

    @pytest.mark.parametrize("lazy_value", [False, True])
    def test_broadcast_beside_an_entry(self, lazy_value):
        # Without a key for the entry, the others broadcast as they do on their own
        rows = TensorDict(x=torch.zeros(4), batch_size=[4])
        td = TensorDict(e=torch.zeros(2, 1), batch_size=[2, 1])
        td["atoms"] = Packed(rows, counts=[[2], [2]])
        value = td + 1
        if lazy_value:
            value = lazy_stack(list(value.unbind(0)))
        td = lazy_stack([td.squeeze(1).clone() for _ in range(3)], 1)
        td.update_(value, keys_to_update=["e"])
        assert td["e"].all() and td.batch_size == (2, 3)
        assert not td.contiguous()["atoms", "rows", "x"].any()

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("lacks", [0, 2])
    @_params(
        {
            "update": lambda td, value: td.update(value),
            "update_inplace": lambda td, value: td.update(value, inplace=True),
            "update_keys": lambda td, value: td.update(
                value, keys_to_update=["energy"]
            ),
            "update_": lambda td, value: td.update_(value),
            "update_at_": lambda td, value: td.update_at_(value, _ALL),
            "setitem": lambda td, value: operator.setitem(td, _ALL, value),
            "copy_": lambda td, value: td.copy_(value),
            "view": lambda td, value: td._get_sub_tensordict(_ALL).update_(value),
            "add_": lambda td, value: td.add_(value),
            "densify": lambda td, value: value.densify(),
        }
    )
    def test_samples_with_other_keys(self, op, lacks, nested):
        # A joined copy would leave out what one of the samples lacks
        samples = _samples("tensordict")
        batch, key = _batch(samples), "atoms"
        if nested:
            samples = [TensorDict(n=s, energy=s["energy"]) for s in samples]
            batch, key = _batch(samples), ("n", "atoms")
        before, value = _flat(batch.clone()), [s.clone().zero_() for s in samples]
        del value[lacks][key]
        with pytest.raises(RuntimeError, match="only some"):
            op(batch, lazy_stack(value))
        _assert_flat(_flat(batch), [before])

    @pytest.mark.parametrize("index", [slice(1, None), slice(None, -1), slice(None)])
    def test_write_of_its_own_memory(self, index):
        # The value is read before the stack is written. Its samples are other
        # objects, and hold no tensor but those of the entry
        def sample(i):
            return TensorDict(
                a=Packed(TensorDict(x=torch.full((2,), i), batch_size=[2]))
            )

        stack, ids = lazy_stack([sample(i) for i in range(3)]), torch.arange(3)
        order = [1, 2, 0][: len(ids[index])] if index.start is None else [0, 1]
        stack[index] = lazy_stack([stack.tensordicts[i].copy() for i in order])
        ids[index] = torch.tensor(order)
        assert [td["a", "rows", "x"][0] for td in stack.tensordicts] == ids.tolist()

    def test_nested_lazy_stack_with_other_keys(self):
        # A dense copy leaves out what only some of its samples have, as without the
        # entry beside it. A write of the stack raises
        def make(packed):
            td = _batch(_samples("tensordict"))[:2]
            if not packed:
                td = td.select("energy")
            td["n"] = lazy_stack([TensorDict(x=torch.ones(1)) for _ in range(2)])
            td["n"].tensordicts[1]["y"] = torch.ones(1)
            return lazy_stack([td, td.clone()])

        for op in (lambda td: td.contiguous(), lambda td: td.to_tensordict()):
            want, got = op(make(packed=False)), op(make(packed=True))
            assert type(got["n"]) is type(want["n"])
            assert set(got["n"].keys()) == set(want["n"].keys())
        with pytest.raises(RuntimeError, match="only some of them have the key 'y'"):
            make(packed=True).contiguous().update_(make(packed=True))

    @pytest.mark.parametrize("op", ["update_", "copy_"])
    @pytest.mark.parametrize("holder", [0, 1])
    @pytest.mark.parametrize("counts", [[0, 2], [2, 0], [1, 1]])
    def test_entry_that_only_some_members_of_a_value_hold(self, op, holder, counts):
        # update_ writes an entry that only some members of a lazy stack in the
        # value hold into the rows of those members. The rows of a Packed entry are
        # not the elements of the batch, and a plain value of one member does not
        # say which rows it is for: it raises before anything is written
        td = TensorDict(
            x=torch.zeros(2),
            n=TensorDict(y=torch.zeros(2), batch_size=[2]),
            batch_size=[2],
        )
        rows = TensorDict(pos=torch.zeros(2, 3), batch_size=[2])
        td["n", "a"] = Packed(rows, counts=torch.tensor(counts))
        members = [TensorDict(y=torch.tensor(1.0)), TensorDict(y=torch.tensor(2.0))]
        members[holder]["a"] = TensorDict(rows=TensorDict(pos=torch.full((3,), 9.0)))
        value = TensorDict(x=torch.ones(2), n=lazy_stack(members), batch_size=[2])
        with pytest.raises(RuntimeError, match="only some members have the key"):
            getattr(td, op)(value)
        assert td["n", "a"].counts.tolist() == counts
        assert not td["n", "a"].rows["pos"].any()
        assert not td["n", "y"].any()
        assert not td["x"].any()

    @pytest.mark.parametrize("op", ["lerp", "addcmul"])
    def test_tensor_and_a_lazy_stack_of_batches_by_member(self, op):
        # lerp with a tensordict weight by keyword, and addcmul with a tensor of
        # the batch shape, give each member of a lazy stack of batches its result:
        # the line-up of main for a lazy stack does not read Packed entries
        def batch(v):
            b = TensorDict(e=torch.full((2, 2), v), batch_size=[2])
            rows = TensorDict(pos=torch.full((3, 2), v), batch_size=[3])
            b["a"] = Packed(rows, counts=torch.tensor([1, 2]))
            return b

        stack = lazy_stack([batch(1.0), batch(2.0)])
        other = lazy_stack([batch(3.0), batch(5.0)])
        if op == "lerp":
            t = torch.tensor(0.5)
            got = stack.lerp(t, weight=other)
            want = [m.lerp(t, weight=other[i]) for i, m in enumerate(stack.tensordicts)]
        else:
            t = torch.full((2, 2), 0.3)
            got = stack.addcmul(t, other)
            want = [m.addcmul(t[i], other[i]) for i, m in enumerate(stack.tensordicts)]
        for i in range(2):
            assert got[i]["a"].counts.tolist() == [1, 2]
            torch.testing.assert_close(
                got[i]["a"].rows["pos"], want[i]["a"].rows["pos"]
            )
            torch.testing.assert_close(got[i]["e"], want[i]["e"])

    def test_densify_keeps_the_name_of_the_stack_dim(self):
        td = lazy_stack(_samples())
        td.names = ["crystal"]
        assert td.densify().names == ["crystal"]

    def test_update_checks_the_parts_that_it_writes(self):
        # It splits a value that has the size of the stack along its dim, although
        # the value could not have the batch size of the stack
        rows = TensorDict(x=torch.zeros(4), batch_size=[4])
        entries = {"e": torch.zeros(2, 1), "atoms": Packed(rows, counts=[[1, 1]] * 2)}
        td = lazy_stack(list(TensorDict(entries, batch_size=[2]).unbind(0)))
        value = td.contiguous() + 1
        value["atoms"] = Packed(value["atoms"].rows, counts=[[1, 1], [2, 0]])
        with pytest.raises(RuntimeError, match="numbers of rows"):
            td.update(value, keys_to_update=["atoms"])
        assert not td.contiguous()["atoms", "rows", "x"].any()
        # It leaves out the members of a longer stack
        value = [*(td.contiguous() + 1).unbind(0), TensorDict(e=torch.ones(1))]
        td.update(lazy_stack(value))
        assert td.contiguous()["atoms", "rows", "x"].tolist() == [1] * 4
        value[1]["atoms"] = Packed(value[1]["atoms"].rows, counts=[2, 0])
        with pytest.raises(RuntimeError, match="numbers of rows"):
            td.update(lazy_stack(value) * 2)
        assert td.contiguous()["atoms", "rows", "x"].tolist() == [1] * 4

    def test_update_of_a_view_beside_an_entry(self):
        # The sizes of a nested tensordict only matter for what a key selects
        rows = TensorDict(x=torch.zeros(6), batch_size=[6])
        n = TensorDict(e=torch.zeros(2, 3), batch_size=[2, 3])
        n["atoms"] = Packed(rows, counts=torch.ones(2, 3, dtype=torch.int64))
        td = TensorDict(n=lazy_stack(list(n.unbind(1)), 1), batch_size=[2])
        atoms = Packed(rows + 1, counts=[3, 3])
        value = TensorDict(e=torch.ones(2, 3), atoms=atoms, batch_size=[2])
        view = td._get_sub_tensordict(_ALL)
        view.update(TensorDict(n=value, batch_size=[2]), keys_to_update=[("n", "e")])
        assert td["n", "e"].all()
        assert not td["n"].contiguous()["atoms", "rows", "x"].any()
        # nor do they for a nested tensordict without an entry
        td["top"] = Packed(rows, counts=[3, 3])
        for sample in td["n"].tensordicts:
            sample["z"] = torch.zeros(2, 4)
        value = TensorDict(z=torch.ones(2, 3, 4), batch_size=[2, 3, 4])
        view.update({"n": value, "top": Packed(rows + 2, counts=[3, 3])})
        assert td["n", "z"].all() and td["top", "rows", "x"].tolist() == [2] * 6

    def test_update_from_a_value_without_a_batch_size(self):
        # update gives it that of the stack, and checks the counts before it writes
        def make(value, *counts):
            rows = TensorDict(x=torch.full((sum(counts),), value))
            atoms = Packed(rows.auto_batch_size_(), counts=counts)
            return TensorDict(e=torch.full((2,), value), atoms=atoms)

        td = make(0.0, 1, 2).auto_batch_size_()
        lazy = lazy_stack(list(td.unbind(0)))
        with pytest.raises(RuntimeError, match="numbers of rows"):
            lazy.update(make(1.0, 1, 1))
        _assert_flat(_flat(lazy.contiguous()), [_flat(td)])
        lazy.update(make(1.0, 1, 2))
        assert lazy.contiguous()["atoms", "rows", "x"].tolist() == [1, 1, 1]

    @pytest.mark.parametrize("locked", [False, True])
    def test_writes(self, locked):
        # each of them after a read, which a locked stack could have cached
        value = _batch(_double(_samples("tensordict")))
        lazy_value = lazy_stack(list(value.unbind(0)))
        for write in (
            lambda td: operator.setitem(td, slice(None), value),
            lambda td: operator.setitem(td, slice(None), lazy_value),
            lambda td: td.update(value, inplace=True),
            lambda td: td.update_(value),
            lambda td: td.update_(lazy_value),
            lambda td: td.copy_(value),
            lambda td: td.update_at_(value, slice(None)),
        ):
            for form in ("lazy", "dense", "nested"):
                td = value * 0
                if form != "dense":
                    td = lazy_stack([part.clone() for part in td.unbind(0)])
                root = TensorDict(g=td, batch_size=[6]) if form == "nested" else td
                if locked:
                    root.lock_()
                assert not _flat(td)["energy",].any()
                write(td)
                _assert_flat(_flat(td), [_flat(value)])
                _assert_flat(_flat(root.contiguous().get("g", td)), [_flat(value)])

    # as many rows as elements too, so that the rows would fit the elements
    @pytest.mark.parametrize("sizes", [SIZES, ((0, 1), (2, 1), (1, 1)) * 2], ids=str)
    @pytest.mark.parametrize("name", ["update_", "copy_", "update"])
    def test_dense_into_a_nested_stack(self, name, sizes):
        def make(value):
            samples = _double(_samples("tensordict", sizes))
            batch = _batch(samples) * 0 + value
            return TensorDict(g=batch, batch_size=[6])

        td = make(1.0)
        td["g"] = lazy_stack(list(td["g"].unbind(0)))
        getattr(td, name)(make(5.0))
        _assert_flat(_flat(td), [_flat(make(5.0))])

    def test_rows_of_all_the_samples(self):
        # in a plain tensordict they would be split as if they were elements
        samples = _samples("tensordict", ((0, 1), (2, 1), (1, 1)))
        rows = {"atoms": {"rows": {"kind": torch.tensor([7, 8, 9])}}}
        for nested in (False, True):
            lazy = lazy_stack(samples)
            want = _flat(lazy)
            td = TensorDict(g=lazy, batch_size=[3]) if nested else lazy
            for name in ("update_", "copy_", "update"):
                with pytest.raises((RuntimeError, ValueError)):
                    getattr(td, name)({"g": rows} if nested else rows)
                _assert_flat(_flat(lazy), [want])

    @pytest.mark.parametrize("index", [slice(None), 1, [4, 0], _MASK], ids=str)
    def test_number(self, index):
        for value in (3, torch.tensor(3)):
            lazy = lazy_stack(_double(_samples("tensordict")).copy())
            batch = lazy.contiguous()
            batch[index] = 3
            try:
                lazy[index] = value
            except NotImplementedError:
                assert isinstance(value, Tensor)
            else:
                _assert_flat(_flat(lazy), [_flat(batch)])

    def test_replace_with_other_shapes(self):
        # no entry is read: these cannot be stacked
        def make():
            return lazy_stack([TensorDict(a=torch.ones(i)) for i in range(1, 3)])

        assert isinstance(make().replace(make()), LazyStackedTensorDict)


class TestUnsupported:
    @pytest.mark.parametrize("name", _LOSSY)
    def test_raises_or_keeps_the_counts(self, name, tmp_path):
        samples = _samples("tensordict")
        for td, members in (
            (_batch(samples), samples),
            (_batch(samples)["atoms"], [s["atoms"] for s in samples]),
        ):
            try:
                out = _LOSSY[name](td, tmp_path / "saved")
            except Exception as err:
                assert "Packed" in str(err)  # says why
                continue
            _assert_flat(_flat(out), [_flat(s) for s in members])

    @pytest.mark.parametrize("name", _UNSUPPORTED)
    def test_raises(self, name, tmp_path, process_group):
        if name == "h5_set" and not _has_h5py:
            pytest.skip("h5py not found")
        batch = _batch(_samples("tensordict")).select("atoms", "energy")
        before = _flat(batch.clone())
        for td in (batch, batch["atoms"]):
            with pytest.raises(Exception, match="Packed"):
                _UNSUPPORTED[name](td, tmp_path / "saved")
        _assert_flat(_flat(batch), [before])

    @pytest.mark.parametrize(
        "name,call,advice",
        [
            ("vmap", lambda td: torch.vmap(lambda x: x)(td), "rows"),
            ("norm()", lambda td: td.norm(), "segment_reduce"),
            ("amax()", lambda td: td.amax(0), "segment_reduce"),
            ("new_zeros()", lambda td: td.new_zeros(3), "rows"),
            ("sum(reduce=True)", lambda td: td.sum(reduce=True), "segment_reduce"),
            ("flatten_keys", lambda td: td.flatten_keys("."), "Exclude"),
            ("pad()", lambda td: tensordict.pad(td, [0, 1]), "torch.cat"),
            ("TensorDictParams", TensorDictParams, "Exclude"),
            ("cat_from", lambda td: td.cat_from_tensordict(), "Exclude"),
            ("stack_from", lambda td: td.stack_from_tensordict(), "Exclude"),
            ("to_csv()", lambda td: td.to_csv("x"), "td.save"),
            ("to_pandas()", lambda td: td.to_pandas(), "td.save"),
            (
                "Wrap its rows",
                lambda td: operator.setitem(
                    td, 0, td[0].to_tensordict().set("atoms", {})
                ),
                "Packed(rows",
            ),
            (
                "one sample",
                lambda td: TensorDict(a=Packed(td["atoms"].rows), batch_size=[6]),
                "counts=",
            ),
        ],
        ids=lambda x: x if isinstance(x, str) else "",
    )
    def test_messages(self, name, call, advice):
        batch = _batch(_samples("tensordict")).select("atoms", "energy").float()
        with pytest.raises(_ERRORS) as err:
            call(batch)
        message = str(err.value)
        assert name in message and advice in message and "Packed" in message
        assert "to_tensordict" not in message and "This operation" not in message
        assert ("segment_reduce" in message) == ("segment_reduce" in advice) or (
            name in ("vmap", "new_zeros()")
        )

    @pytest.mark.parametrize("option", ["pad_keys", "nested_keys"])
    def test_collate(self, option):
        samples = _samples("tensordict")
        for key in ("atoms", ("atoms", "rows"), ("atoms", "rows", "pos")):
            keys = {key: 0} if option == "pad_keys" else [key]
            with pytest.raises(NotImplementedError, match="joins their rows"):
                tensordict.collate(samples, **{option: keys})
        for i, sample in enumerate(samples):
            sample["steps"] = torch.ones(i + 1)
        keys = {"steps": 0} if option == "pad_keys" else ["steps"]
        out = tensordict.collate(samples, **{option: keys})
        _assert_batch(out.exclude("steps"), [s.exclude("steps") for s in samples])

    def test_pad_sequence(self):
        batch = _batch(_samples("tensordict"))
        for samples in (_samples("tensordict"), [batch, batch[:1]]):
            with pytest.raises(NotImplementedError, match="torch.stack"):
                tensordict.pad_sequence(samples)

    @pytest.mark.parametrize("kind", ["tensordict", "tensorclass"])
    def test_load_state_dict(self, kind):
        # raises before it loads the plain fields
        batch = _batch(_samples(kind))
        before = _flat(batch.clone())
        with pytest.raises(NotImplementedError, match="load_state_dict"):
            batch.load_state_dict({"cell": batch.get("cell") * 0}, strict=False)
        _assert_flat(_flat(batch), [before])

    def test_unpad_sequence(self):
        samples = _samples("tensordict")
        mask = torch.tensor([[True, True, False], [False, True, True]])
        out = tensordict.unpad_sequence(_batch(samples, (2, 3)), mask)
        _assert_batch(out.tensordicts[0], samples, torch.tensor([0, 1]))
        _assert_batch(out.tensordicts[1], samples, torch.tensor([4, 5]))
        # a padded field, not padded elements
        batch = _batch(samples[:2]).set("x", torch.ones(2, 3))
        with pytest.raises(NotImplementedError, match="unpad_sequence"):
            tensordict.unpad_sequence(batch, mask)


class TestPytree:
    def test_round_trip(self, kind):
        samples = _samples(kind)
        batch = _batch(samples, (2, 3))
        leaves, spec = pytree.tree_flatten(batch)
        assert len(leaves) == len([k for k in _flat(batch) if k[-1] != "counts"])
        out = pytree.tree_unflatten(leaves, spec)
        _assert_batch(out, samples, torch.arange(6).reshape(2, 3))
        doubled = pytree.tree_map(lambda x: x * 2, batch)
        _assert_values(doubled, [_plain(s) * 2 for s in samples], samples)

    def test_map_to_other_values(self):
        batch = _batch(_samples("tensordict"))
        shapes = pytree.tree_map(lambda x: x.shape, batch)
        assert shapes["atoms"].rows["pos"] == (14, 3)
        rows = batch["atoms"].rows
        with pytest.raises(RuntimeError, match="number of rows"):
            pytree.tree_map(
                lambda td: td[1:],
                batch["atoms"],
                is_leaf=rows.__eq__.__self__.__class__.__instancecheck__,
            )

    def test_specs_are_equal_by_value(self):
        samples, others = _double(_samples()), _double(_samples())
        batch, other = _batch(samples), _batch(others)
        spec = pytree.tree_structure(batch)
        assert spec == pytree.tree_structure(other)
        assert spec != pytree.tree_structure(_reordered(batch))
        assert spec != pytree.tree_structure(batch.reshape(2, 3))
        out = pytree.tree_map(torch.add, batch, other)
        want = [_plain(s) + _plain(o) for s, o in zip(samples, others)]
        _assert_values(out, want, samples)
        with pytest.raises(ValueError):
            pytree.tree_map(torch.add, batch, _reordered(batch))


class TestRows:
    @_params(
        {
            "zero_": lambda batch: batch.zero_(),
            "clamp": lambda batch: batch.clamp(0, 1),
            "consolidate": lambda batch: batch.consolidate(),
            "filter_non_tensor_data": lambda batch: batch.filter_non_tensor_data(),
            "empty": lambda batch: TensorDict(a=batch["a"].empty(), batch_size=[2]),
        }
    )
    def test_class_that_checks_its_values(self, op):
        # its __post_init__ does not run before it has its fields
        rows = _CheckedRows(torch.arange(3.0), batch_size=[3])
        out = op(TensorDict(a=Packed(rows, counts=[1, 2]), batch_size=[2]))
        assert type(out["a"].rows) is _CheckedRows
        assert out["a"].counts.tolist() == [1, 2]

    @_params(
        {
            "gather": lambda rows: rows.gather(0, torch.tensor([0, 1]), inplace=True),
            "repeat": lambda rows: rows.repeat_interleave(2, dim=0, inplace=True),
            "pad": lambda rows: tensordict.pad(rows, [0, 2], inplace=True),
            "update": lambda rows: rows.update(
                TensorDict(x=torch.ones(4), batch_size=[4]), update_batch_size=True
            ),
            "batch_size": lambda rows: setattr(rows, "batch_size", []),
        }
    )
    def test_change_of_their_number(self, op):
        rows = TensorDict(x=torch.arange(6.0), batch_size=[6])
        want = TensorDict(a=Packed(rows, counts=[1, 2, 3]), batch_size=[3])
        batch = want.clone()
        op(batch["a"].rows)
        assert "Packed" in repr(batch)
        for use in (
            lambda: batch[1:],
            lambda: batch[[2, 0]],
            lambda: batch["a"].counts,
            lambda: batch.flip(0),
            lambda: batch.split(1),
            lambda: want + batch,
            lambda: (batch * 2)[0],
            lambda: batch.memmap(),
            lambda: batch.update_(want),
            lambda: batch.__setitem__(0, want[0]),
            lambda: batch.__setitem__(0, 0),
        ):
            with pytest.raises(RuntimeError, match="changed the number of rows"):
                use()
        for join in (torch.stack, torch.cat):
            with pytest.raises((RuntimeError, IndexError)):
                join([want, batch])
        # assigning the rows, or the entry, repairs it
        batch["a", "rows"] = rows.clone()
        assert tensordict.assert_close(batch, want)
        op(batch["a"].rows)
        batch["a"] = want["a"]
        assert tensordict.assert_close(batch, want)

    """Rows that hold more than tensors."""

    COUNTS = (2, 0, 3, 4)

    def _non_tensor(self, i, n):
        rows = TensorDict(x=torch.arange(n) + 10 * i, batch_size=[n])
        return rows.set("extra", NonTensorData(f"tag{i}", batch_size=[n]))

    def _nested_strings(self, i, n):
        rows = TensorDict(x=torch.arange(n) + 10 * i, batch_size=[n])
        rows["sub"] = TensorDict(batch_size=[n])
        rows["sub", "extra"] = NonTensorData(f"tag{i}", batch_size=[n])
        return rows

    def _same_non_tensor(self, i, n):
        rows = TensorDict(x=torch.arange(n) + 10 * i, batch_size=[n])
        return rows.set("extra", NonTensorData("all", batch_size=[n]))

    VALUES = torch.arange(4.0)  # shared by all the samples

    def _unbatched(self, i, n):
        rows = TensorDict(x=torch.arange(n) + 10 * i, batch_size=[n])
        return rows.set("extra", UnbatchedTensor(self.VALUES))

    @staticmethod
    def _read(rows):
        n, extra = rows.batch_size[0], rows.get("extra", None)
        if "sub" in rows.keys():
            extra = rows["sub"].get("extra")
        if extra is not None and n:
            extra = extra.tolist()
            if isinstance(extra, str):
                extra = [extra] * n
        return rows["x"].tolist(), extra if n else None

    @pytest.mark.parametrize("make", ["non_tensor", "same_non_tensor", "unbatched"])
    def test_rows(self, make):
        samples = [
            TensorDict(atoms=Packed(getattr(self, f"_{make}")(i, n)))
            for i, n in enumerate(self.COUNTS)
        ]
        want = [self._read(s["atoms"].rows) for s in samples]
        batch = torch.stack(samples)
        for op in self._OPS:
            out = op(batch)
            ids = op(torch.arange(4))
            assert out.batch_size == ids.shape
            entry = out["atoms"]
            assert entry.counts.sum() == entry.rows.batch_size[0]
            got = [self._read(s["atoms"].rows) for s in out.reshape(-1).unbind(0)]
            assert got == [want[i] for i in ids.reshape(-1).tolist()]
        # the pieces of a locked batch: those of unbind are not locked
        batch.lock_()
        for parts, locked in ((batch.unbind(0), False), (batch.split(1), True)):
            assert [self._read(part["atoms"].rows) for part in parts] == want
            for part in parts:
                assert part.is_locked == part["atoms"].rows.is_locked == locked
        assert batch.is_locked and batch["atoms"].rows.is_locked

    def test_unbatched_values_that_differ(self):
        # as torch.stack of plain tensordicts
        samples = [TensorDict(p=Packed(self._unbatched(i, 2))) for i in range(2)]
        samples[1]["p", "rows", "extra"] = UnbatchedTensor(self.VALUES + 1)
        with pytest.warns(UserWarning, match="Only the first element's data"):
            batch = torch.stack(samples)
        assert batch["p", "rows", "extra"].data.equal(self.VALUES)

    def test_fields_named_after_methods(self):
        x = torch.arange(3.0)
        rows = Readings(values=x, maximum=x + 1, size=x + 2, batch_size=[3])
        td = TensorDict(a=Packed(rows, counts=[1, 2]), batch_size=[2])
        out = td.maximum(torch.tensor([5.0, 0.0]))["a"]
        assert type(out.rows) is Readings
        assert out.rows.get("values").tolist() == [5.0, 1.0, 2.0]
        assert out.rows.get("size").tolist() == [5.0, 3.0, 4.0]
        assert td[1]["a"].rows.get("maximum").tolist() == [2.0, 3.0]

    def test_shadow_class(self):
        fields = {name: torch.randn(9) for name in Shadow.__expected_keys__}
        plain = TensorDict(fields, batch_size=[9])
        ops = (
            *self._OPS,
            lambda x: x.reshape(2, 2).reshape(4),
            lambda x: x.split([1, 3])[1],
            lambda x: x.unbind(0)[2],
            lambda x: x.lock_().unbind(0)[3],
            lambda x: x.to_tensordict(),
            lambda x: x.contiguous(),
            lambda x: x.where(torch.tensor([True, False, True, False]), 0.0),
            lambda x: x.clone().masked_fill_(_MASK[:4], 0.0),
        )
        for op in ops:
            outs = [
                op(TensorDict(p=Packed(rows, counts=self.COUNTS), batch_size=[4]))
                for rows in (plain, Shadow(**fields, batch_size=[9]))
            ]
            counts = [out["p"].counts for out in outs]
            assert counts[0].equal(counts[1])
            for name in fields:
                assert outs[0]["p", "rows", name].equal(outs[1]["p", "rows", name])
        with pytest.raises(KeyError, match="use .'rows', 'copy'."):
            Packed(Shadow(**fields, batch_size=[9]))["copy"]

    @pytest.mark.parametrize("make", ["non_tensor", "nested_strings", "unbatched"])
    def test_roll_in_place(self, make):
        samples = [
            TensorDict(atoms=Packed(getattr(self, f"_{make}")(i, n)))
            for i, n in enumerate(self.COUNTS)
        ]
        want = [self._read(s["atoms"].rows) for s in samples]
        for args in ((1, 0), (1,), (-2, 0)):
            batch = torch.stack(samples)
            assert batch.roll(*args, inplace=True) is batch
            got = [self._read(s["atoms"].rows) for s in batch.unbind(0)]
            assert got == [want[i] for i in torch.arange(4).roll(*args).tolist()]
            assert [self._read(s["atoms"].rows) for s in samples] == want

    def test_lazy_stack(self):
        # One tensordict for each row, and none to tell the keys of no rows
        rows = lazy_stack([TensorDict(x=torch.tensor(float(i))) for i in range(3)])
        packed = Packed(rows.contiguous(), counts=[2, 1])
        typed = Readings.from_tensordict(TensorDict(values=torch.ones(3)))
        for lazy in (
            rows,
            TensorDict(a=TensorDict(b=rows, batch_size=[3]), batch_size=[3]),
            lazy_stack([typed] * 3),
        ):
            with pytest.raises(NotImplementedError, match="lazy stack"):
                Packed(lazy, counts=[2, 1])
            with pytest.raises(NotImplementedError, match="lazy stack"):
                packed.set("rows", lazy)
        assert packed.rows["x"].tolist() == [0, 1, 2]

    def test_locks_of_strings_in_shared_memory(self):
        # The slice starts at the first row, as the element before has none
        batch = torch.stack(
            [
                TensorDict(atoms=Packed(self._non_tensor(i, n)))
                for i, n in enumerate((0, 2, 1))
            ]
        ).share_memory_()
        part = batch[1:]
        assert not part.is_locked and not part["atoms"].rows.is_locked
        part["atoms", "rows", "new"] = torch.zeros(3)
        assert batch.is_locked and batch["atoms"].rows.is_locked
        assert self._read(part["atoms"].rows)[1] == ["tag1", "tag1", "tag2"]

    @pytest.mark.skipif(not _has_h5py, reason="h5py not found")
    @pytest.mark.parametrize("form", ["view", "view_of_view", "lazy"])
    def test_reads_of_a_file(self, tmp_path, monkeypatch, form):
        # The checks for an entry do not read a file, which holds none
        def file(name):
            nested = TensorDict(c=torch.zeros(4), batch_size=[4])
            td = TensorDict(a=torch.zeros(4), b=nested, s="text", batch_size=[4])
            return PersistentTensorDict.from_dict(td, tmp_path / f"{name}.h5")

        td = file("0") if form != "lazy" else lazy_stack([file("0"), file("1")])
        view = td._get_sub_tensordict(slice(0, 2))
        if form == "view_of_view":
            view = view._get_sub_tensordict(slice(0, 1))
        reads = []
        read = PersistentTensorDict._get_str

        def _get_str(self, key, *args, **kwargs):
            reads.append(key)
            return read(self, key, *args, **kwargs)

        monkeypatch.setattr(PersistentTensorDict, "_get_str", _get_str)
        for write in (lambda: view.update(view.clone()), lambda: view.replace(view)):
            found = []
            for packed in (Packed, None):
                monkeypatch.setattr(td_base, "_PACKED", packed)
                reads.clear()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # until 0.17, of the string
                    write()
                found.append([*reads])
            assert found[0] == found[1]

    @pytest.mark.skipif(not _has_h5py, reason="h5py not found")
    @_params(
        {
            "update": lambda file, value: file.update(value),
            "update_inplace": lambda file, value: file.update(value, inplace=True),
            "update_at_": lambda file, value: file.update_at_(value, slice(None)),
            "setitem": lambda file, value: operator.setitem(file, slice(None), value),
        }
    )
    @pytest.mark.parametrize("form", ["file", "nested", "member", "view"])
    def test_write_into_h5(self, op, form, tmp_path):
        # raises before it changes the file, which cannot hold the entry
        old = TensorDict(x=torch.zeros(2), batch_size=[2])
        file = PersistentTensorDict.from_dict(old, filename=tmp_path / "td.h5")
        value = old + 1
        value["a"] = Packed(_atoms(3), counts=[1, 2])
        td, keys = file, ["x"]
        if form == "nested":
            td, value = (TensorDict(f=x, batch_size=[2]) for x in (file, value))
            keys = [("f", "x")]
        elif form == "member":
            td, value = lazy_stack([old, file]), torch.stack([value, value])
        elif form == "view":
            td = file._get_sub_tensordict(slice(None))
        with pytest.raises(RuntimeError, match="a file or a store|view|new key"):
            op(td, value)
        assert set(file.keys()) == {"x"} and not file["x"].any()
        td.update(value, inplace=True, keys_to_update=keys)
        assert file["x"].all()

    @pytest.mark.skipif(not _has_h5py, reason="h5py not found")
    def test_write_beside_h5(self, tmp_path):
        # what does not write the entry into the file works
        old = TensorDict(x=torch.zeros(2), batch_size=[2])
        file = PersistentTensorDict.from_dict(old, filename=tmp_path / "td.h5")
        td = TensorDict(f=file, batch_size=[2])
        value = old + 1
        value["a"] = Packed(_atoms(3), counts=[1, 2])
        value = TensorDict(f=value, batch_size=[2])
        td.update(value, inplace=True, keys_to_update=["f", ("f", "x")])
        assert file["x"].all() and list(file.keys()) == ["x"]
        td.update(value, is_leaf=lambda cls: True)
        assert td["f", "a"].counts.tolist() == [1, 2]
        assert list(file.keys()) == ["x"]

    @pytest.mark.skipif(not _has_h5py, reason="h5py not found")
    def test_entry_as_the_value_for_h5(self, tmp_path):
        # one row per element fits the batch size, but the file cannot hold the counts
        value = Packed(_atoms(2), counts=[1, 1])
        file = PersistentTensorDict(
            filename=tmp_path / "td.h5", mode="w", batch_size=[2]
        )
        with pytest.raises(NotImplementedError, match="a file or a store"):
            file.update(value)
        assert not list(file.keys())
        # it can replace a nested file
        td = TensorDict(f=file, batch_size=[2])
        td.update({"f": value})
        assert td["f"].counts.tolist() == [1, 1]

    @pytest.mark.skipif(not _has_h5py, reason="h5py not found")
    def test_h5(self, tmp_path):
        # In-place operations would write into copies of the rows
        rows = TensorDict(x=torch.arange(9), batch_size=[9])
        file = PersistentTensorDict.from_dict(rows, filename=tmp_path / "rows.h5")
        nested = TensorDict(file=file, batch_size=[9])
        packed = Packed(file.to_tensordict())
        assert packed.rows["x"].equal(rows["x"])
        for stored in (file, nested):
            with pytest.raises(NotImplementedError, match="HDF5"):
                Packed(stored)
            with pytest.raises(NotImplementedError, match="HDF5"):
                packed.set("rows", stored)
        packed.rows["file"] = file
        with pytest.raises(NotImplementedError, match="HDF5"):
            TensorDict(p=packed).add_(1)
        assert packed.rows["x"].equal(rows["x"])

    _OPS = (
        lambda x: x.clone(),
        lambda x: x[1:],
        lambda x: x[torch.tensor([2, 0, 2])],
        lambda x: x[torch.tensor([True, False, True, False])],
        lambda x: torch.cat([x, x[:1]]),
        lambda x: torch.stack([x, x.flip(0)], 1),
        lambda x: x.reshape(2, 2),
        lambda x: x.reshape(2, 2).permute(1, 0),
    )


class TestGrad:
    COUNTS = (3, 0, 1, 2)

    def _packed(self, shape=(4,)):
        rows = TensorDict(x=torch.randn(6, 2, dtype=torch.float64), batch_size=[6])
        return Packed(rows, counts=torch.tensor(self.COUNTS).reshape(shape))

    @pytest.mark.parametrize("reduce", ["sum", "mean"])
    @pytest.mark.parametrize("shape", [(4,), (2, 2)], ids=str)
    def test_segment_reduce(self, reduce, shape):
        packed = self._packed(shape)
        x = packed.rows["x"].clone().requires_grad_()

        def fn(x):
            out = packed.segment_reduce(x**3, reduce)
            return out[packed.counts > 0]

        assert gradcheck(fn, x)
        assert gradgradcheck(fn, x)

    @pytest.mark.parametrize("reduce", ["max", "min"])
    def test_segment_max(self, reduce):
        packed = self._packed()
        x = packed.rows["x"].clone().requires_grad_()
        assert gradcheck(lambda x: packed.segment_reduce(x, reduce)[[0, 2, 3]], x)

    @pytest.mark.parametrize("reduce", ["max", "min"])
    def test_ties_with_the_fill(self, reduce):
        packed = Packed(TensorDict(batch_size=[3]), counts=[1, 0, 2])
        fill = -torch.inf if reduce == "max" else torch.inf
        x = torch.full((3,), fill, requires_grad=True)
        out = packed.segment_reduce(x, reduce)
        assert out.tolist() == [fill] * 3
        (grad,) = torch.autograd.grad(out.sum(), x)
        assert grad.tolist() == [1, 0.5, 0.5]

    @pytest.mark.parametrize("reduce", ["sum", "mean", "max", "min"])
    def test_many_addresses(self, reduce, monkeypatch):
        # What a GPU does for long segments, on the CPU
        def run():
            packed = self._packed()
            x = torch.arange(12.0, dtype=torch.float64).reshape(6, 2)
            x.requires_grad_()
            out = packed.segment_reduce(x**2, reduce)
            total = (packed.per_row(out.nan_to_num(0, 0, 0)) * x).sum()
            (first,) = torch.autograd.grad(total, x, create_graph=True)
            (second,) = torch.autograd.grad((first**2).sum(), x)
            return out.detach(), first.detach(), second

        want = run()
        monkeypatch.setattr(_Segments, "slots", 256)
        for got, right in zip(run(), want):
            torch.testing.assert_close(got, right, equal_nan=True)

    def test_per_row(self):
        packed = self._packed((2, 2))
        x = torch.randn(2, 2, 3, dtype=torch.float64, requires_grad=True)
        assert gradcheck(packed.per_row, x)
        assert gradgradcheck(lambda x: packed.per_row(x**3), x)

    @pytest.mark.parametrize(
        "op",
        [
            lambda b: b[1:],
            lambda b: b[torch.tensor([3, 0, 0])],
            lambda b: b.reshape(2, 2).permute(1, 0),
            lambda b: torch.cat([b, b[:2]]),
            lambda b: torch.stack([b, b], 1),
            lambda b: b.split([1, 3])[1],
            lambda b: b.expand(2, 4),
            lambda b: b * b,
            lambda b: b.clone(),
        ],
    )
    def test_through_operations(self, op):
        # Forces and stresses of a selection reach the rows of the batch
        packed = self._packed()

        def fn(x):
            batch = TensorDict(
                p=Packed(TensorDict(x=x, batch_size=[6]), counts=self.COUNTS),
                batch_size=[4],
            )
            out = op(batch)["p"]
            centered = out.rows["x"] - out.per_row(out.segment_reduce(out.rows["x"]))
            return out.segment_reduce(centered**2)

        x = packed.rows["x"].clone().requires_grad_()
        assert gradcheck(fn, x)
        assert gradgradcheck(fn, x)

    def test_through_samples(self):
        leaves = [torch.randn(n, 2, requires_grad=True) for n in (2, 3)]
        batch = torch.stack(
            [TensorDict(p=Packed(TensorDict(x=x, batch_size=[len(x)]))) for x in leaves]
        )
        weights = torch.tensor([2.0, 3.0])
        (
            batch["p"].segment_reduce(batch["p"].rows["x"]).sum(-1) * weights
        ).sum().backward()
        assert (leaves[0].grad == 2).all()
        assert (leaves[1].grad == 3).all()

    def test_after_inference_mode(self):
        # Autograd cannot save a tensor that inference mode made
        packed = self._packed()
        with torch.inference_mode():
            packed.offsets, packed.batch_index
            packed.segment_reduce(packed.rows["x"], "mean")
            made = self._packed()
        x = packed.rows["x"].clone().requires_grad_()
        packed.segment_reduce(
            packed.per_row(packed.segment_reduce(x)) * x
        ).sum().backward()
        assert x.grad.shape == (6, 2)
        values = torch.randn(4, requires_grad=True)
        packed.per_row(values).sum().backward()
        assert values.grad.tolist() == list(self.COUNTS)
        (want,) = torch.autograd.grad(packed.segment_reduce(x, "mean").sum(), x)
        (grad,) = torch.autograd.grad(made.segment_reduce(x, "mean").sum(), x)
        assert grad.equal(want)

    def test_one_transform_after_another(self):
        # What is computed in a transform must not keep its wrappers
        packed, w = self._packed(), torch.ones(2, dtype=torch.float64)

        def energy(x, w):
            return packed.segment_reduce((x * w).sin()).pow(2).sum()

        def loss(w):
            return torch.func.grad(energy)(packed.rows["x"], w).pow(2).sum()

        assert torch.func.grad(loss)(w).equal(torch.func.grad(loss)(w))
        assert _pickled(TensorDict(i=packed.batch_index))["i"].shape == (6,)

    @pytest.mark.parametrize("transform", ["grad", "vjp"])
    def test_batch_from_a_transform(self, transform):
        td = TensorDict(p=self._packed(), batch_size=[4])

        def fn(w):
            kept = td[torch.tensor([2, 0])]
            return (kept["p", "rows", "x"] * w).sum(), kept

        w = torch.ones(2, dtype=torch.float64)
        if transform == "grad":
            _, kept = torch.func.grad(fn, has_aux=True)(w)
        else:
            _, _, kept = torch.func.vjp(fn, w, has_aux=True)
        assert _pickled(kept)["p"].counts.tolist() == [1, 3]

    def test_after_fake_mode(self):
        packed = self._packed()
        with FakeTensorMode(allow_non_fake_inputs=True):
            packed.segment_reduce(packed.rows["x"])
        assert type(packed.segment_reduce(packed.rows["x"])) is Tensor


def _energy(batch, pos=None):
    """A model of a crystal: distances from the center, and lengths of the bonds."""
    atoms, bonds = batch.atoms, batch.bonds
    pos = atoms.rows.pos if pos is None else pos
    pos = (pos[:, :, None] * atoms.per_row(batch.cell)).sum(1)
    center = atoms.segment_reduce(pos, "mean")
    energy = atoms.segment_reduce(((pos - atoms.per_row(center)) ** 2).sum(-1))
    i, j = atoms.global_index(bonds.rows.ends, bonds).unbind(-1)
    return energy + bonds.segment_reduce(((pos[i] - pos[j]) ** 2).sum(-1))


_COMPILED = {
    "energy": _energy,
    "forces": lambda b: torch.func.grad(lambda x: _energy(b, x).sum())(
        b.atoms.rows.pos
    ),
    "arithmetic": lambda b: b * 2 + b,
    "apply": lambda b: b.apply(lambda x: x + 1),
    "to_dtype": lambda b: b.to(torch.float64),
    "slice": lambda b: b[1:3],
    "int": lambda b: b[1],
    "index": lambda b: b[torch.tensor([2, 0, 2])],
    "index_then_energy": lambda b: _energy(b[torch.tensor([2, 0])]),
    "unsqueeze_squeeze": lambda b: b.unsqueeze(0).squeeze(0),
    "permute": lambda b: b.reshape(2, 2).permute(1, 0),
    "flip": lambda b: b.flip(0),
    "stack": lambda b: torch.stack([b, b * 2]),
    "cat": lambda b: torch.cat([b, b], 0),
    "split": lambda b: b.split([1, 3])[1],
    "expand": lambda b: b.expand(2, 4),
    "where": lambda b: b.where(torch.tensor([True, False, True, False]), b * 2),
    "new_batch": lambda b: Crystal(
        cell=b.cell[0],
        atoms=Packed(b.atoms.rows * 2),
        bonds=Packed(b.bonds.rows),
        energy=b.energy[0],
        batch_size=[],
    ),
    "new_counts": lambda b: Packed(b.atoms.rows, counts=b.atoms.counts),
    "replace_field": lambda b: b.replace(
        energy=b.atoms.segment_reduce(b.atoms.rows.kind)
    ),
}

_COMPILE_SIZES = (
    ((3, 2), (5, 0), (1, 4), (2, 1)),
    ((6, 2), (1, 3), (2, 0), (9, 5)),
    ((7, 1), (7, 1), (3, 3), (2, 2)),
    ((2, 9), (2, 1), (2, 4), (30, 6)),
)


class TestCompile:
    def setup_method(self):
        torch._dynamo.reset()

    @_params(_COMPILED)
    def test_fullgraph(self, op):
        counter = CompileCounterWithBackend("eager")
        compiled = torch.compile(op, fullgraph=True, backend=counter)
        graphs = []
        for sizes in _COMPILE_SIZES:
            batch = _batch(_samples(sizes=sizes))
            out, want = compiled(batch), op(batch)
            graphs.append(len(counter.graphs))
            if isinstance(want, Tensor):
                torch.testing.assert_close(out, want)
                continue
            assert type(out) is type(want)
            assert out.batch_size == want.batch_size
            _assert_flat(_flat(out), [_flat(want)])
        # Other sizes compile once more at most, for a dynamic number of rows
        assert graphs[1:] == graphs[1:2] * 3

    @_params(
        {
            "rows": lambda td, value: td.update_at_(value[1:], slice(1, None)),
            "one_row": lambda td, value: td.update_at_(value[1], 1),
            "kept_row": lambda td, value: td.update_at_(
                lazy_stack([td[0], value[1]]), slice(None)
            ),
            "only_a_kept_row": lambda td, value: td.update_at_(td[0], 0),
            "stack_of_stacks": lambda td, value: lazy_stack([td]).update_at_(
                lazy_stack([value[1:]]), (slice(None), slice(1, None))
            ),
        }
    )
    def test_ordinary_update_at_compiles_as_without_an_entry(self, op, monkeypatch):
        # The check for an entry reads only what the write reads: neither the order
        # of the keys of the value, nor a row that keeps its place
        self._compiles_as_without_an_entry(
            op, lambda i: ("ab", ("ab", "ba")[i % 2]), monkeypatch
        )

    @_params(
        {
            "rows": lambda td, value: td.__setitem__(slice(1, None), value[1:]),
            "one_row": lambda td, value: td.__setitem__(1, value[1]),
            "kept_row": lambda td, value: td.__setitem__(
                slice(None), lazy_stack([td[0], value[1]])
            ),
            "only_a_kept_row": lambda td, value: td.__setitem__(0, td[0]),
            "stack_of_stacks": lambda td, value: lazy_stack([td]).__setitem__(
                slice(None), lazy_stack([lazy_stack([td[0], value[1]])])
            ),
        }
    )
    def test_ordinary_setitem_compiles_as_without_an_entry(self, op, monkeypatch):
        # As above, but this write goes through the keys of the value: neither the
        # order nor the number of those of the stack matters
        self._compiles_as_without_an_entry(
            op, lambda i: (("ab", "ba", "abc", "cab")[i], "ab"), monkeypatch
        )

    @_params(
        {
            "set": lambda td, value, n: td.__setitem__((0, slice(n)), value[0]),
            "set_all": lambda td, value, n: td.__setitem__(
                (slice(None), slice(n)), lazy_stack(value)
            ),
            "update_at_": lambda td, value, n: td.update_at_(
                lazy_stack(value), (slice(None), slice(0, n))
            ),
        }
    )
    @pytest.mark.parametrize("dynamic", [None, True])
    @pytest.mark.parametrize("entry", [False, True])
    def test_writes_at_a_size(self, op, dynamic, entry, monkeypatch):
        # Such as a buffer that fills up. The bounds of the slice must not become
        # constants, with an entry in the call or only in the process
        def make(n, x, entry):
            rows = TensorDict(x=torch.full((n,), x), batch_size=[n])
            if entry:
                rows = Packed(rows, counts=[1] * n)
            return TensorDict(a=rows, y=torch.full((n,), x), batch_size=[n])

        def write(td, value, x):
            op(td, value, x.shape[0])
            return x + 1

        def graphs(entry):
            torch._dynamo.reset()
            counter = CompileCounterWithBackend("eager")
            compiled = torch.compile(write, backend=counter, dynamic=dynamic)
            for n in range(2, 7):
                td, value = (
                    [make(m, x, entry) for _ in "ab"] for m, x in ((9, 0.0), (n, 1.0))
                )
                compiled(lazy_stack(td), value, torch.zeros(n))
                assert td[0]["y"].tolist() == [1] * n + [0] * (9 - n)
                assert not entry or td[0]["a", "rows", "x"].equal(td[0]["y"])
            return counter.frame_count

        Packed(_atoms(1))
        got = graphs(entry)
        monkeypatch.setattr(td_base, "_PACKED", None)
        assert got <= max(graphs(False), 2)

    @staticmethod
    def _compiles_as_without_an_entry(op, keys, monkeypatch):
        def write(td, value):
            op(td, value)
            return td[1]["a"] + 1

        def make(x, keys, size):
            rows = [{key: torch.full((2,), x) for key in keys} for _ in range(2)]
            rows[0]["b"] = torch.zeros(size)
            return lazy_stack([TensorDict(row) for row in rows])

        def graphs():
            torch._dynamo.reset()
            counter = CompileCounterWithBackend("eager")
            compiled = torch.compile(write, backend=counter, fullgraph=True)
            for i in range(4):
                args, copies = (
                    [make(x, k, n) for x, k, n in zip((0.0, 1.0), keys(i), (2 + i, 2))]
                    for _ in range(2)
                )
                assert compiled(*args).equal(write(*copies))
            return counter.frame_count

        Packed(_atoms(1))
        got = graphs()
        monkeypatch.setattr(td_base, "_PACKED", None)
        assert got == graphs()

    @_params(
        {"zero_": lambda batch: batch.zero_(), "clamp": lambda batch: batch.clamp(0, 1)}
    )
    def test_class_that_checks_its_shapes(self, op):
        # Compiled code cannot leave out its __post_init__, as empty() does
        class Rows(TensorClass):
            x: Tensor

            def __post_init__(self):
                if self.x.ndim != 1:
                    raise ValueError("Expected one value per row.")

        rows = Rows(torch.arange(3.0), batch_size=[3])
        batch = TensorDict(a=Packed(rows, counts=[1, 2]), batch_size=[2])
        out = torch.compile(op, backend="eager", fullgraph=True)(batch.clone())
        assert type(out["a"].rows) is Rows
        assert tensordict.assert_close(out, op(batch))

    def test_forces(self):
        # torch.compile has no double backward, except through torch.func.grad
        layer = torch.nn.Linear(3, 1)

        def loss(batch):
            atoms = batch.atoms

            def energy(pos):
                center = atoms.segment_reduce(pos, "mean").nan_to_num()
                return atoms.segment_reduce(layer(pos).pow(2)).sum() + center.sum()

            forces = -torch.func.grad(energy)(atoms.rows.pos)
            return atoms.segment_reduce(forces.pow(2).sum(-1)).sum()

        compiled = torch.compile(loss, fullgraph=True, backend="aot_eager")
        for sizes in _COMPILE_SIZES[:3]:
            batch = _batch(_samples(sizes=sizes))
            grads = [
                torch.autograd.grad(fn(batch), layer.weight) for fn in (compiled, loss)
            ]
            torch.testing.assert_close(*grads)

    def test_stack_of_samples(self):
        compiled = torch.compile(
            lambda *samples: _energy(torch.stack(list(samples))),
            fullgraph=True,
            backend="eager",
        )
        for sizes in _COMPILE_SIZES[:2]:
            samples = _samples(sizes=sizes)
            torch.testing.assert_close(compiled(*samples), _energy(_batch(samples)))

    def test_sample(self):
        compiled = torch.compile(_energy, fullgraph=True, backend="eager")
        for sample in _samples(sizes=_COMPILE_SIZES[0]):
            out = compiled(sample)
            assert out.shape == ()
            torch.testing.assert_close(out, _energy(sample))

    @_params(
        {
            "second_dim": lambda x: x[:, 0],
            "step": lambda x: x[::2],
            "unbind": lambda x: x.unbind(1)[1],
            "permute": lambda x: x.permute(1, 0),
        }
    )
    def test_index_of_the_result(self, op):
        # the counts of the result can have gaps, which an eager index must see
        samples, ids = _samples(), torch.arange(6).reshape(3, 2)
        out = torch.compile(op, backend="eager")(_batch(samples, (3, 2)))
        ids = op(ids)
        segments = out.atoms._segments
        assert segments.counts is segments.counts  # for threads: see _run_of
        for index in (0, 1, -1, slice(1, None), torch.tensor([1, 0])):
            _assert_batch(out[index], samples, ids[index])
        for part, i in zip(out.unbind(0), ids.unbind(0)):
            _assert_batch(part, samples, i)

    @_params(
        {
            "add": lambda a, b: a + b,
            "compare": lambda a, b: a > b,
            "lerp": lambda a, b: a.lerp(b, 0.5),
            "apply": lambda a, b: a.apply(torch.add, b),
            "where": lambda a, b: a.where(a["y"] > 0, b),
            "add_": lambda a, b: a.add_(b),
            "update": lambda a, b: a.update(b),
            "update_field": lambda a, b: a.update(
                b, keys_to_update=[("a", "rows", "x")]
            ),
            "update_rows": lambda a, b: (
                a["a"].update(b["a"], keys_to_update=["rows"]),
                a,
            )[1],
            "update_": lambda a, b: a.update_(b),
            "update_field_": lambda a, b: a.update_(
                b, keys_to_update=[("a", "rows", "x")]
            ),
            "update_at_": lambda a, b: a.update_at_(b[0], 0),
            "write": lambda a, b: a.__setitem__(slice(1, None), b[1:]) or a,
            "write_int": lambda a, b: a.__setitem__(0, b[0]) or a,
            "out": lambda a, b: torch.stack([a, a], out=torch.stack([b, b])),
        }
    )
    def test_other_counts(self, op):
        def make(*counts):
            n = sum(counts)
            rows = TensorDict(x=torch.arange(1.0, n + 1), batch_size=[n])
            return TensorDict(
                a=Packed(rows, counts=counts), y=torch.ones(3), batch_size=[3]
            )

        compiled = torch.compile(op, fullgraph=True, backend="aot_eager")
        # Each batch has six rows: only the counts tell them apart
        for counts in ((1, 2, 3), (3, 2, 1), (2, 1, 3), (1, 2, 3)):
            a, b = make(1, 2, 3), make(*counts)
            if counts == (1, 2, 3):
                want = _flat(op(a.clone(), b.clone()))
                _assert_flat(_flat(compiled(a, b)), [want])
                continue
            for call in (op, compiled):
                with pytest.raises(RuntimeError, match="numbers? of rows"):
                    call(a.clone(), b)

    @_params(
        {
            "write": lambda lazy, value: lazy.__setitem__(slice(None), value),
            "update_": lambda lazy, value: lazy.update_(value),
        }
    )
    def test_other_counts_in_a_lazy_stack(self, op):
        def make(*counts):
            n = sum(counts)
            rows = TensorDict(x=torch.arange(1.0, n + 1), batch_size=[n])
            return TensorDict(a=Packed(rows, counts=counts), batch_size=[len(counts)])

        compiled = torch.compile(op, fullgraph=True, backend="eager")
        for call in (op, compiled):
            lazy = lazy_stack([make(1, 2), make(3, 1)])
            call(lazy, lazy * 10)
            assert lazy[1]["a", "rows", "x"].tolist() == [10, 20, 30, 40]
            # The next value fits the first member only, which must not change
            with pytest.raises(RuntimeError, match="numbers? of rows"):
                call(lazy, lazy_stack([make(1, 2), make(1, 3)]))
            assert lazy[0]["a", "rows", "x"].tolist() == [10, 20, 30]

    @_params(
        {
            "write": lambda td, value: td.__setitem__(slice(0, 2), value),
            "update_at_": lambda td, value: td.update_at_(value, slice(0, 2)),
        }
    )
    @pytest.mark.parametrize("other", [torch.ones(()), "text"], ids=["tensor", "text"])
    def test_no_entry_beside_a_row_that_stays(self, op, other):
        # The write skips the first row, which is the stack's own. The second has
        # something else than an entry, and must not write its other fields
        def write(td, row):
            op(td, lazy_stack([td[0], row]))

        td = lazy_stack(
            [TensorDict(x=torch.zeros(()), a=Packed(_atoms(2))) for _ in range(2)]
        )
        for call in (write, torch.compile(write, backend="eager")):
            with pytest.raises((RuntimeError, AssertionError)):
                call(td, TensorDict(x=torch.ones(()), a=other))
            assert [sample["x"].item() for sample in td.tensordicts] == [0, 0]

    @_params(
        {
            "update": lambda td, other: td.update(other),
            "setitem": lambda td, other: td.__setitem__(slice(None), other),
        }
    )
    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("order", [[1, 2, 0], [2, 1, 0]])
    def test_write_its_own_samples(self, op, order, nested):
        # each sample is copied before it is written, with its entry
        def sample(i):
            rows = TensorDict(x=torch.full((2,), i), batch_size=[2])
            td = TensorDict(e=torch.tensor(i), a=Packed(rows))
            return TensorDict(n=td) if nested else td

        def reorder(stack):
            op(stack, lazy_stack([stack.tensordicts[i] for i in order]))

        stack = lazy_stack([sample(i) for i in range(3)])
        torch.compile(reorder, backend="eager", fullgraph=True)(stack)
        for i, td in zip(order, stack.tensordicts):
            td = td["n"] if nested else td
            assert td["e"] == i and td["a", "rows", "x"].tolist() == [i, i]

    @pytest.mark.parametrize("nested", [False, True])
    @pytest.mark.parametrize("writes", ["up", "down", "down up"])
    @pytest.mark.parametrize("fields", ["x xy xy", "x y xy", "xy x xy", "x x xy"])
    def test_shift_samples_whose_rows_lack_a_field(self, fields, writes, nested):
        # #4043: a sample got the tensor itself of a field that its rows lacked.
        # A later write changed it, or passed it on to the next sample.
        def make(seed):
            torch.manual_seed(seed)
            samples = []
            for names in fields.split():
                rows = TensorDict(
                    {name: torch.randn(3, 2) for name in names}, batch_size=[3]
                )
                td = TensorDict(
                    e=torch.randn(2), a=Packed(rows, counts=torch.tensor([2, 1]))
                )
                samples.append(TensorDict(n=td) if nested else td)
            return lazy_stack(samples)

        def shift(stack):
            for write in writes.split():
                if write == "up":
                    stack[1:] = stack[:-1]
                else:
                    stack[:-1] = stack[1:]

        def leaves(stack):
            return [dict(td.items(True, True)) for td in stack.tensordicts]

        compiled = torch.compile(shift, backend="eager", fullgraph=True)
        for seed in range(2):
            stack, expected = make(seed), make(seed)
            compiled(stack)
            shift(expected)
            got, want = leaves(stack), leaves(expected)
            assert [set(td) for td in got] == [set(td) for td in want]
            for td, expected_td in zip(got, want):
                for key, value in td.items():
                    torch.testing.assert_close(value, expected_td[key])
            # no two samples share a tensor, as without compile
            pointers = [value.data_ptr() for td in got for value in td.values()]
            assert len(set(pointers)) == len(pointers)

    @_params(
        {
            "lerp_": lambda a, b: a.lerp_(b, 0.5),
            "apply": lambda a, b: a.apply(torch.add, b),
            "where": lambda a, b: a.where(a["y"] > 0.5, b),
        }
    )
    def test_two_masks(self, op):
        # Compiled code cannot know that the two select as many elements
        def fn(batch, value, one, other):
            return op(batch[one], value[other])

        atoms = _batch(_samples("tensordict"))["atoms"].select(("rows", "pos"))
        # The entry comes first: a tensor would tell that the sizes are equal
        batch = TensorDict(atoms=atoms, y=torch.rand(6), batch_size=[6])
        compiled = torch.compile(fn, fullgraph=True, backend="eager")
        for mask in (_MASK, ~_MASK):
            args = batch, batch * 2, mask, mask.clone()
            _assert_flat(_flat(compiled(*args)), [_flat(fn(*args))])
        for call in (fn, compiled):
            with pytest.raises(RuntimeError):
                call(batch, batch, _MASK, ~_MASK)

    def test_keys_beside_an_entry(self):
        def make(counts, value):
            rows = TensorDict(x=torch.full([6], value), batch_size=[6])
            entries = {"a": Packed(rows, counts=counts), "y": torch.full([3], value)}
            td = TensorDict(entries, batch_size=[3])
            return td.set("n", td.clone())

        for method in (TensorDict.update, TensorDict.update_):
            compiled = torch.compile(method, fullgraph=True, backend="eager")
            for counts in ([1, 2, 3], [3, 2, 1]):
                for key in ("y", ("n", "y")):
                    td, value = make([1, 2, 3], 0.0), make(counts, 1.0)
                    # the value lacks the first key
                    compiled(td, value, keys_to_update=["missing", key])
                    written = {k for k, x in td.items(True, True) if x.sum() > 0}
                    assert written == {key}

    @pytest.mark.parametrize("lazy_value", [False, True])
    @_params(
        {
            "update": lambda td, value: td.update(value),
            "update_": lambda td, value: td.update_(value),
            "update_at_": lambda td, value: td.update_at_(value, slice(None)),
            "setitem": lambda td, value: td.__setitem__(slice(None), value),
            "update_keys": lambda td, value: td.update(
                value, keys_to_update=["cell", ("atoms", "rows", "pos")]
            ),
            "update_keys_": lambda td, value: td.update_(
                value, keys_to_update=["cell", ("atoms", "rows", "pos")]
            ),
        }
    )
    def test_writes_between_a_lazy_stack_and_a_batch(self, op, lazy_value):
        # Each member takes a piece, whose number of rows depends on the data: so
        # they need a graph break
        def make(batch, lazy):
            batch = batch.clone()
            batch["name"] = "a string"
            return lazy_stack(list(batch.unbind(0))) if lazy else batch

        batch = _batch(_samples("tensordict", ((3, 1), (1, 2), (2, 1))))
        compiled = torch.compile(op, backend="eager")
        for value in (batch.apply(lambda x: x.flip(-1)), batch.flip(0)):
            want, td = (make(batch, not lazy_value) for _ in range(2))
            if value["atoms"].counts.equal(batch["atoms"].counts):
                op(want, make(value, lazy_value))
                compiled(td, make(value, lazy_value))
                assert td["cell"].equal(value["cell"])
            else:
                # torch 2.11 fails to raise the error again after a graph break
                with pytest.raises((RuntimeError, AssertionError)):
                    compiled(td, make(value, lazy_value))
            _assert_flat(_flat(_dense(td)), [_flat(_dense(want))])

    @pytest.mark.parametrize("lazy", [False, True])
    @_params(
        {
            "update_at_": lambda td, value: td.update_at_(
                value, torch.tensor([2, 0]), keys_to_update=["cell", "energy"]
            ),
            "update": lambda td, value: td[:2].update(
                value, inplace=True, keys_to_update=["cell", "energy"]
            ),
        }
    )
    def test_lazy_value_with_another_entry(self, op, lazy):
        # No key selects the atoms, but the loop over the value reads them
        batch = _batch(_samples("tensordict", ((3, 1), (1, 2), (2, 1))))
        value = lazy_stack(list(batch.clone().zero_()[:2].unbind(0)))
        out = []
        for fn in (op, torch.compile(op, backend="eager")):
            td = batch.clone()
            if lazy:
                td = lazy_stack(list(td.unbind(0)))
            fn(td, value)
            out.append(_flat(_dense(td)))
        _assert_flat(out[1], [out[0]])
        assert not out[0][("energy",)].equal(batch["energy"])

    def test_nested_lazy_value(self):
        # update() raises as it does uncompiled, before it writes
        batch = _batch(_samples("tensordict"))
        compiled = torch.compile(lambda td, new: td.update(new), backend="eager")
        for n in (batch, batch.select("energy")):
            td = TensorDict(x=torch.zeros(6), n=n.clone(), batch_size=[6])
            new = TensorDict(x=torch.ones(6), batch_size=[6])
            new["n"] = lazy_stack(list(batch.clone().zero_().unbind(0)))
            with pytest.raises((NotImplementedError, AssertionError)):
                compiled(td, new)
            assert td["x"].tolist() == [0] * 6
            _assert_flat(_flat(td["n"]), [_flat(n)])

    def test_first_entry_of_the_process(self, monkeypatch):
        monkeypatch.setattr(td_base, "_PACKED", None)
        counter = CompileCounterWithBackend("eager")
        add = torch.compile(lambda td: td + td, fullgraph=True, backend=counter)
        td = TensorDict(x=torch.ones(3), batch_size=[3])

        def fn(x, *counts):
            a, b = (
                TensorDict(
                    a=Packed(TensorDict(x=x, batch_size=[6]), counts=c), batch_size=[3]
                )
                for c in counts
            )
            return (a + b)["a", "rows", "x"]

        # The checks start in the call that makes the entry
        compiled, x = torch.compile(fn, fullgraph=True, backend="eager"), torch.rand(6)
        counts = torch.tensor([1, 2, 3])
        add(td)
        with pytest.raises(RuntimeError, match="different numbers of rows"):
            compiled(x, counts, counts.flip(0))
        assert compiled(x, counts, counts.clone()).equal(2 * x)
        assert td_base._PACKED is Packed
        # Other code compiles once more for them
        for _ in range(3):
            assert add(td)["x"].equal(2 * td["x"])
        assert len(counter.graphs) == 2

    @_params(
        {
            "update_keys_": lambda lazy: lazy.clone().update_(
                lazy, keys_to_update=["a"]
            ),
            "update_at_keys": lambda lazy: lazy.clone().update_at_(
                lazy, slice(None), keys_to_update=["a"]
            ),
            "dense_update_keys_": lambda lazy: TensorDict(
                a=torch.zeros(2, 3), batch_size=[2, 3]
            ).update_(lazy, keys_to_update=["a"]),
            "replace": lambda lazy: lazy.clone().replace(lazy),
        }
    )
    def test_unused_entry_that_does_not_stack(self, op):
        Packed(
            TensorDict(batch_size=[1])
        )  # the checks are on, for ordinary entries too
        lazy = lazy_stack(
            [
                TensorDict(a=torch.ones(3), info=torch.ones(3, n), batch_size=[3])
                for n in (2, 5)
            ]
        )
        compiled = torch.compile(
            lambda lazy: op(lazy)["a"] + 1, fullgraph=True, backend="eager"
        )
        assert compiled(lazy).tolist() == [[2, 2, 2]] * 2

    def test_no_graph_for_unused_entries_of_a_lazy_stack(self):
        Packed(TensorDict(batch_size=[1]))
        counter = CompileCounterWithBackend("eager")
        compiled = torch.compile(
            lambda lazy, value: lazy.update_(value, keys_to_update=["a"])["a"] + 1,
            fullgraph=True,
            backend=counter,
        )
        value = TensorDict(a=torch.ones(1, 3), batch_size=[1, 3])
        for i in range(4):
            info = TensorDict({f"step{i}": torch.ones(3)}, batch_size=[3])
            td = TensorDict(a=torch.zeros(3), info=info, batch_size=[3])
            assert compiled(lazy_stack([td]), value).tolist() == [[2, 2, 2]]
        assert len(counter.graphs) == 1

    @_params(
        {
            "update": lambda td, value: td.update(value),
            "update_at_keys": lambda td, value: td.update_at_(
                value, slice(None), keys_to_update=["a"]
            ),
        }
    )
    def test_no_graph_for_unused_entries_of_a_lazy_value(self, op):
        # The write reads the entries of the stack, but not those below them
        Packed(TensorDict(batch_size=[1]))
        counter = CompileCounterWithBackend("eager")
        compiled = torch.compile(
            lambda td, value: op(td, value)["a"] + 1, fullgraph=True, backend=counter
        )
        for i in range(4):
            info = TensorDict({f"step{i}": torch.ones(3)}, batch_size=[3])
            value = TensorDict(a=torch.ones(3), info=info, batch_size=[3])
            td = TensorDict(a=torch.zeros(1, 3), batch_size=[1, 3])
            assert compiled(td, lazy_stack([value])).tolist() == [[2, 2, 2]]
        assert len(counter.graphs) == 1

    def test_transpose(self):
        # An index whose elements are not side by side failed with this backend
        batch = _batch(_samples("tensordict"), (2, 3))

        def fn(batch):
            return batch.transpose(0, 1).reshape(-1)

        compiled = torch.compile(fn, fullgraph=True, backend="aot_eager")
        _assert_flat(_flat(compiled(batch)), [_flat(fn(batch))])

    @pytest.mark.parametrize("packed", [None, Packed], ids=["never", "entry"])
    @_params(
        {
            "update": lambda td, value: td.update(value),
            "update_keys": lambda td, value: td.update(value, keys_to_update=["a"]),
            "update_at_keys": lambda td, value: td.update_at_(
                value, slice(None), keys_to_update=["a"]
            ),
            "replace": lambda td, value: td.replace(value),
            "replace_dict": lambda td, value: td.replace(dict(value.items())),
        }
    )
    def test_no_graph_for_unused_entries(self, op, packed, monkeypatch):
        # The checks must not read what op only moves
        monkeypatch.setattr(td_base, "_PACKED", packed)
        counter = CompileCounterWithBackend("eager")
        compiled = torch.compile(
            lambda td, value: op(td, value)["a"] + 1, fullgraph=True, backend=counter
        )
        for i in range(4):
            info = TensorDict({f"step{i}": torch.ones(3)}, batch_size=[3])
            value = TensorDict(a=torch.ones(3), info=info, batch_size=[3])
            out = compiled(TensorDict(a=torch.zeros(3), batch_size=[3]), value)
            assert out.tolist() == [2, 2, 2]
        assert len(counter.graphs) == 1

    def test_broadcast(self):
        def fn(batch):
            return batch - batch[0]

        compiled = torch.compile(fn, fullgraph=True, backend="aot_eager")
        for n in (3, 4):
            batch = _batch(_samples("tensordict", ((n, 2),) * 3)).select(
                "cell", ("atoms", "rows", "pos")
            )
            _assert_flat(_flat(compiled(batch)), [_flat(fn(batch))])

    @pytest.mark.parametrize("strict", [None, False, True])
    def test_given_counts(self, strict):
        class Module(torch.nn.Module):
            def forward(self, x, counts, others):
                a, b = (
                    Packed(TensorDict(x=x, batch_size=[6]), counts=c)
                    for c in (counts, others)
                )
                return (a + b).rows["x"]

        x, counts, module = torch.rand(6), torch.tensor([1, 2, 3]), Module()
        args = x, counts, counts.clone()
        if strict is None:
            compiled = torch.compile(module, fullgraph=True, backend="aot_eager")
        else:
            compiled = torch.export.export(module, args, strict=strict).module()
        assert compiled(*args).equal(2 * x)
        for call in (module, compiled):
            with pytest.raises(RuntimeError, match="different numbers of rows"):
                call(x, counts, counts.flip(0))
            for wrong in ([1, 2, 4], [-1, 4, 3]):
                with pytest.raises((RuntimeError, ValueError), match="counts"):
                    call(x, counts, torch.tensor(wrong))

    def test_mask(self):
        # The number of selected elements depends on the data
        def fn(batch, mask):
            return batch[mask].atoms.rows.pos * 2

        batch = _batch(_samples())
        out = torch.compile(fn, fullgraph=True, backend="eager")(batch, _MASK)
        assert out.equal(batch[_MASK].atoms.rows.pos * 2)

    def test_rows_of_rows(self):
        def fn(batch):
            residues = batch.residues
            atoms = residues.rows.atoms
            return residues.segment_reduce(atoms.segment_reduce(atoms.rows.pos))

        compiled = torch.compile(fn, fullgraph=True, backend="eager")
        for sizes in _COMPILE_SIZES[:2]:
            batch = _batch(_samples("proteins", sizes))
            torch.testing.assert_close(compiled(batch), fn(batch))

    @pytest.mark.parametrize(
        "op",
        [
            lambda td: td.sum(reduce=True),
            lambda td: tensordict.pad(td, [0, 1]),
            lambda td: td.flatten_keys("."),
            lambda td: td.cat_from_tensordict(),
            lambda td: td.copy().rename_key_(("atoms", "rows", "kind"), "kind"),
        ],
    )
    def test_refused(self, op):
        with pytest.raises(Exception, match="Packed"):
            torch.compile(op, backend="eager")(_batch(_samples("tensordict")))

    @pytest.mark.parametrize("index", [slice(0, 2), 1, torch.tensor([2, 0])], ids=str)
    def test_write(self, index):
        def fn(batch, value):
            batch[index] = value
            return batch

        compiled = torch.compile(fn, fullgraph=True, backend="eager")
        for sizes in _COMPILE_SIZES[:2]:
            pos = ("atoms", "rows", "pos")
            batch = _batch(_samples("tensordict", sizes)).select("cell", pos)
            value = batch[index] * 2
            want = _flat(fn(batch.clone(), value))
            _assert_flat(_flat(compiled(batch.clone(), value)), [want])

    def test_replace(self):
        batch, rows = _batch(_samples()), TensorDict(x=torch.zeros(14), batch_size=[14])
        fn = torch.compile(
            lambda td, new: td.replace(atoms=new), fullgraph=True, backend="eager"
        )
        for counts in (batch.atoms.counts, batch.atoms.counts.flip(0)):
            out = fn(batch, Packed(rows, counts=counts)).atoms
            assert list(out.rows.keys()) == ["x"]
            assert out.counts.equal(counts)

    def test_number_of_samples(self):
        # torch.stack leaves a list of the counts, whose length is no guard
        counter = CompileCounterWithBackend("eager")
        fn = torch.compile(lambda td: td.unsqueeze(0), fullgraph=True, backend=counter)
        for size in range(2, 9):
            fn(_batch(_samples(sizes=((2, 2),) * size)))
        assert len(counter.graphs) <= 2

    @pytest.mark.parametrize(
        "op",
        [
            lambda td: td[torch.tensor([2, 0])],
            lambda td: td[0],
            lambda td: td.flip(0),
            lambda td: torch.stack([td, td], 1),
            lambda td: td + td.clone(),
            lambda td: td.update({"a": td["a"] * 2}),
            lambda td: (out := td.clone()).__setitem__(slice(1), td[:1] * 2) or out,
        ],
        ids=["index", "int", "flip", "stack", "add", "update", "write"],
    )
    def test_export(self, op):
        class Module(torch.nn.Module):
            def forward(self, x, counts):
                rows = TensorDict(x=x, batch_size=[x.shape[0]])
                td = TensorDict(a=Packed(rows, counts=counts), batch_size=[3])
                return op(td)["a", "rows", "x"]

        args = torch.rand(6), torch.tensor([1, 2, 3])
        exported = torch.export.export(Module(), args).module()
        assert exported(*args).equal(Module()(*args))

    def test_graphs_of_a_sub_tensordict(self):
        # does not depend on the entries that the code does not use
        counter = CompileCounterWithBackend("eager")
        fn = torch.compile(lambda td: td._get_sub_tensordict(0)["b"], backend=counter)
        for shape in ((), (2,), (2, 2)):
            fn(TensorDict(a=torch.ones(4, *shape), b=torch.ones(4), batch_size=[4]))
        assert len(counter.graphs) == 1

    def test_as_many_graphs_as_plain_tensors(self):
        # torch compiles again for a size of 0 or 1
        class Plain(TensorClass):
            x: Tensor
            y: Tensor

        def graphs(fn, make):
            counter = CompileCounterWithBackend("eager")
            fn = torch.compile(fn, fullgraph=True, backend=counter)
            out = []
            for counts in ((3, 5), (4, 2, 2), (1, 0, 2), (2, 6), (7,), (1, 0)):
                x = TensorDict(x=torch.rand(sum(counts)), batch_size=[sum(counts)])
                fn(make(x, counts, torch.rand(len(counts))))
                out.append(len(counter.graphs))
            return out

        packed = graphs(
            lambda td: td * 2,
            lambda x, counts, y: TensorDict(
                a=Packed(x, counts=counts), y=y, batch_size=[len(counts)]
            ),
        )
        plain = graphs(
            lambda td: (td.x * 2, td.y * 2), lambda x, counts, y: Plain(x["x"], y)
        )
        assert packed == plain

    @pytest.mark.parametrize(
        "part", [lambda td: td[0], lambda td: td[:1], lambda td: td.split(1)[0]]
    )
    def test_parts_are_copies(self, part):
        # The class docstring says so. In eager mode they are views.
        def fn(batch):
            part(batch).zero_()
            return batch

        compiled = torch.compile(fn, fullgraph=True, backend="eager")
        for call, value in ((fn, 0), (compiled, 1)):
            batch = TensorDict(
                a=Packed(TensorDict(x=torch.ones(3), batch_size=[3]), counts=[1, 2]),
                batch_size=[2],
            )
            assert call(batch)["a", "rows", "x"].tolist() == [value, 1, 1]

    def test_class_of_the_same_name(self):
        cls = type("Packed", (TensorDict,), {})
        td = cls(x=torch.arange(3), batch_size=[3])
        index = torch.tensor([2, 0])
        fn = torch.compile(
            lambda td: td.gather(0, index), fullgraph=True, backend="eager"
        )
        assert fn(td)["x"].tolist() == [2, 0]

    def test_aot(self):
        batch = _batch(_samples(sizes=_COMPILE_SIZES[0]))
        out = torch.compile(_energy, fullgraph=True, backend="aot_eager")(batch)
        torch.testing.assert_close(out, _energy(batch))


@requires_cuda
class TestCUDA:
    # On average more than 1024 rows per element, so that sums use 256 addresses per element
    COUNTS = (3000, 0, 5000, 1, 256)

    def _packed(self, dtype=torch.float64, shape=(5,)):
        n = sum(self.COUNTS)
        rows = TensorDict(x=torch.randn(n, 3, dtype=dtype), batch_size=[n])
        return Packed(rows, counts=torch.tensor(self.COUNTS).reshape(shape))

    @pytest.mark.parametrize("reduce", ["sum", "mean", "max", "min"])
    @pytest.mark.parametrize(
        "dtype", [torch.float64, torch.float32, torch.int32, torch.bool], ids=str
    )
    def test_segment_reduce(self, reduce, dtype):
        packed = self._packed(shape=(5, 1))
        x = (packed.rows["x"] * 100).to(dtype)
        want = packed.segment_reduce(x, reduce)
        out = packed.to("cuda").segment_reduce(x.to("cuda"), reduce)
        assert out.device.type == "cuda"
        torch.testing.assert_close(
            out.cpu(), want, equal_nan=True, rtol=1e-4, atol=1e-2
        )

    @pytest.mark.parametrize("reduce", ["sum", "mean"])
    def test_gradients(self, reduce):
        packed = self._packed()
        grads = []
        for td in (packed, packed.to("cuda")):
            x = td.rows["x"].clone().requires_grad_()
            total = td.segment_reduce(x**2, reduce)
            loss = (td.per_row(total.nan_to_num()) * x).sum()
            (first,) = torch.autograd.grad(loss, x, create_graph=True)
            (second,) = torch.autograd.grad((first**2).sum(), x)
            grads.append((first.detach().cpu(), second.cpu()))
        torch.testing.assert_close(grads[0], grads[1])

    def test_per_row(self):
        packed = self._packed()
        x = torch.randn(5, 2, dtype=torch.float64)
        out = packed.to("cuda").per_row(x.to("cuda"))
        assert out.cpu().equal(packed.per_row(x))

    def test_compile(self):
        def fn(packed, x):
            total = packed.segment_reduce(packed.rows["x"] * packed.per_row(x))
            return total, packed.segment_reduce(packed.rows["x"], "mean")

        packed = self._packed().to("cuda")
        x = torch.randn(5, 1, dtype=torch.float64, device="cuda")
        compiled = torch.compile(fn, fullgraph=True, backend="eager")
        for td in (packed, packed[:4]):
            torch.testing.assert_close(
                compiled(td, x[: len(td)]), fn(td, x[: len(td)]), equal_nan=True
            )

    def test_moves(self, kind):
        samples = _samples(kind)
        batch = _batch(samples, (2, 3))
        moved = batch.to("cuda")
        entry = _entry(moved)
        assert entry.counts.device == entry.offsets.device == _pos(moved).device
        assert entry.batch_index.device.type == "cuda"
        ids = torch.arange(6).reshape(2, 3)
        for out in (
            moved,
            batch.cuda(),
            batch.consolidate().to("cuda"),
            batch.pin_memory().to("cuda", non_blocking=True),
        ):
            _assert_batch(out.cpu(), samples, ids)
        for name, op in _OPERATIONS[2, 3].items():
            if name in ("gather", "masked_select"):  # take a tensor on the device
                continue
            out, want = op(moved), op(ids)
            if isinstance(want, Tensor):
                out, want = [out], [want]
            for part, numbers in zip(out, want, strict=True):
                _assert_batch(part.cpu(), samples, numbers)

    def test_compiled_checks(self):
        # A message of 255 characters or more would make each of them raise
        def fn(a, b):
            out = a + b
            out[1] = a[1]
            return Packed(out["a"].rows, counts=b["a"].counts)

        a, b = (TensorDict(a=self._packed(), batch_size=[5]).cuda() for _ in range(2))
        torch._dynamo.reset()
        out = torch.compile(fn, fullgraph=True, backend="aot_eager")(a, b)
        _assert_flat(_flat(out), [_flat(fn(a, b))])

    @pytest.mark.parametrize("index_device", ["cpu", "cuda"])
    def test_index_devices(self, index_device):
        samples = _samples()
        batch = _batch(samples).to("cuda")
        for index in (torch.tensor([4, 0, 4]), _MASK):
            out = batch[index.to(index_device)]
            assert out.atoms.counts.device.type == "cuda"
            _assert_batch(out.cpu(), samples, torch.arange(6)[index])
            written = batch.clone()
            written[index.to(index_device)] = 0
            flats = [_flat(s) for s in samples]
            for i in torch.arange(6)[index].tolist():
                flats[i] = _filled(samples[i], 0)
            _assert_flat(_flat(written.cpu()), flats)

    def test_samples_on_the_gpu(self):
        samples = _samples()
        out = torch.stack([s.to("cuda") for s in samples])
        assert out.atoms.counts.device.type == "cuda"
        _assert_batch(out.cpu(), samples)

    def test_counts_on_another_device(self):
        packed = Packed(_atoms(3).to("cuda"), counts=torch.tensor([1, 2]))
        assert packed.counts.device.type == "cuda"
        packed = Packed(_atoms(3), counts=torch.tensor([1, 2], device="cuda"))
        assert packed.counts.device.type == "cpu"


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
