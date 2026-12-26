# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""``Packed``: an entry with a different number of rows for each element of the batch."""

from __future__ import annotations

import copyreg
import math
import sys
from collections.abc import Callable, Sequence
from itertools import accumulate, islice
from numbers import Number
from pathlib import Path
from typing import Any, Generic, Literal, TYPE_CHECKING, TypeVar

import torch
from tensordict import base
from tensordict._archive import _td_method
from tensordict._base.serialization import _is_saved_tensorclass
from tensordict._base.unsupported import _NoVmap
from tensordict._reductions import _reduce_td
from tensordict._td import (
    _NO_PACKED_MEMBERS,
    _NO_PACKED_VIEW,
    _SubTensorDict,
    _TensorDictKeysView,
    TensorDict,
)
from tensordict._td_memmap import _save_metadata, _TOP_LEVEL_SAVE
from tensordict._tensorcollection import TensorCollection
from tensordict.base import (
    _is_tensor_collection,
    _NoDefault,
    _register_tensor_class,
    NO_DEFAULT,
    TensorDictBase,
)
from tensordict.memmap import MemoryMappedTensor
from tensordict.utils import (
    _getitem_batch_size,
    _index_preserve_data_ptr,
    _is_tensorclass,
    _is_unbatched,
    _LOCK_ERROR,
    _maybe_correct_neg_dim,
    _unravel_key_to_tuple,
    _zip_strict,
    unravel_key,
)
from torch import Tensor
from torch._subclasses import FakeTensor
from torch.compiler import is_compiling
from torch.utils._pytree import MappingKey, register_pytree_node

if TYPE_CHECKING:
    from tensordict.tensorclass import TensorClass

# For a type checker, a TensorClass is no TensorCollection.
T = TypeVar("T", bound="TensorCollection | TensorClass")

# On a GPU, a sum over long segments makes thousands of threads add to one
# address. Each element then gets this many addresses, which are added up at the
# end: 5 to 15 times faster, and more accurate in float32.
_SLOTS = 256
_MIN_ROWS_FOR_SLOTS = 1024
# An element with this many rows is summed in float64. On a GPU, to find the
# longest element waits for the device, so only a large batch does it.
_LONG_SUM = {"cpu": 4096, "cuda": 262144}


def _known(condition: Any) -> bool:
    """``condition`` in compiled code, or ``False`` if it depends on the data, as the number of rows does after a selection."""
    # Imported here because the module imports SymPy, which takes long.
    from torch.fx.experimental.symbolic_shapes import guard_or_false

    return guard_or_false(condition)


def _same_sizes(sizes: torch.Size, others: torch.Size) -> bool:
    """Whether two batch sizes are equal. Compiled code takes one that depends on the data as equal, and checks that when it runs."""
    if not is_compiling() or len(sizes) != len(others):
        return sizes == others
    for size, other in zip(sizes, others):
        if _known(size != other):
            return False
        torch._check(size == other)
    return True


def _given(index: Any) -> bool:
    """Whether there is an index. In compiled code, ``index is not NO_DEFAULT`` makes constants of the bounds of a slice in a tuple, and others compile again."""
    return type(index) is not _NoDefault


def _without_transforms(x: Tensor) -> Tensor:
    """``x`` without the wrappers that ``torch.func.grad`` and ``jvp`` put around the tensors they see.

    An integer has no derivative, and a wrapper is of no use after its transform.
    """
    while torch._C._functorch.is_gradtrackingtensor(x):
        x = torch._C._functorch.get_unwrapped(x)
    return x


class _Segments:
    """The number of rows of each element of a batch, in row-major order.

    ``n``, the number of rows, is known on the host: every operation needs it for
    a shape. So is ``host``, the list of the counts, if it came without a wait for
    a GPU. A sample has no tensor of counts until its counts are read.
    """

    def __init__(self, n, counts=None, host=None, device=None):
        # Every entry has one, so the checks for these entries start here
        if base._PACKED is None:
            base._PACKED = Packed
        if counts is not None and not is_compiling():
            # an index leaves gaps, and _run_of needs the counts side by side
            counts = _without_transforms(counts).contiguous()
        self.n = n
        self.shape = torch.Size(()) if counts is None else counts.shape
        self.host = host
        self._counts = counts
        self._device = device if counts is None else counts.device
        self._cache = {}

    def __reduce__(self):
        counts = None if self._counts is None else self.counts
        return _Segments, (self.n, counts, self.host, self._device)

    def __eq__(self, other):
        if other is self:
            return True
        if other.shape != self.shape or other.n != self.n:
            return False
        if self.host is not None and other.host is not None:
            return self.host == other.host
        return torch.equal(self.counts, other.counts.to(self.counts.device))

    def _cached(self, name: str, compute: Callable[[], Tensor]) -> Tensor:
        if is_compiling():
            return compute()
        out = self._cache.get(name)
        if out is None:
            # autograd cannot save a tensor made in inference mode
            with torch.inference_mode(False):
                out = _without_transforms(compute())
            if not torch._C._len_torch_dispatch_stack():
                # else it can be a fake tensor, which would outlive its mode.
                # All threads get the same object: _run_of compares addresses.
                out = self._cache.setdefault(name, out)
        return out

    @property
    def counts(self) -> Tensor:
        counts = self._counts
        if counts is None:
            return self._cached(
                "counts",
                lambda: torch.full((), self.n, dtype=torch.int64, device=self._device),
            )
        if not is_compiling() and not counts.is_contiguous():
            # those of an index in compiled code
            return self._cached("counts", counts.contiguous)
        return counts

    @property
    def offsets(self) -> Tensor:
        def compute():
            flat = self.counts.reshape(-1)
            return torch.cat([flat.new_zeros(1), flat.cumsum(0)])

        return self._cached("offsets", compute)

    @property
    def starts(self) -> Tensor:
        return self.offsets[:-1].reshape(self.shape)

    @property
    def index(self) -> Tensor:
        return self._cached(
            "index",
            lambda: _element_of_rows(self.counts.reshape(-1), self.offsets[1:], self.n),
        )

    @property
    def slots(self) -> int:
        """The number of addresses that the rows of one element share in a sum."""
        if not self.counts.is_cuda:
            return 1
        few = self.n >= _MIN_ROWS_FOR_SLOTS * self.counts.numel()
        if is_compiling():
            few = _known(few)
        return _SLOTS if few else 1

    def sum_dtype(self, dtype: torch.dtype) -> torch.dtype:
        """The dtype for a running sum over an element of values of ``dtype``.

        In bfloat16, one of ones would stop at 256. In float32, one of millions of
        values would be off by percents, unless it is spread over slots.
        """
        long, limit = False, _LONG_SUM.get(self.counts.device.type)
        if limit is not None and self.slots == 1:
            if is_compiling():
                long = _known(self.n >= limit * self.counts.numel())
            elif self.n >= limit:
                long = self.longest >= limit
        return torch.promote_types(dtype, torch.float64 if long else torch.float32)

    @property
    def longest(self) -> int:
        """The number of rows of the largest element, or of an average one in fake tensors."""
        out = self._cache.get("longest")
        if out is None:
            if self.host is not None:
                out = max(self.host)
            else:
                out = self.counts.max()
                if isinstance(out, FakeTensor):
                    return self.n // self.counts.numel()
                out = int(out)  # waits for a GPU, once
            self._cache["longest"] = out
        return out

    @property
    def slot_index(self) -> Tensor:
        if self.slots == 1:
            return self.index

        def compute():
            rows = torch.arange(self.n, device=self.counts.device)
            return self.index * _SLOTS + rows % _SLOTS

        return self._cached("slot_index", compute)

    def tolist(self) -> list[int]:
        if self.host is None:
            self.host = self.counts.reshape(-1).tolist()
        return self.host

    def reshape(self, counts: Tensor) -> _Segments:
        """The same rows, for a batch of another shape in the same order."""
        if is_compiling():
            # it would guard on the list and on what the cache holds
            return _Segments(self.n, counts)
        out = _Segments(self.n, counts, host=self.host)
        out._cache = self._cache.copy()
        out._cache.pop("counts", None)
        return out

    def clone(self) -> _Segments:
        """The same rows, with counts that do not keep those of a larger batch alive."""
        return self if self._counts is None else self.reshape(self.counts.clone())

    def to(self, device) -> _Segments:
        device = torch.device(device)
        if self._device == device:
            return self
        counts = self._counts
        if counts is not None:
            counts = counts.to(device, non_blocking=device.type == "cuda")
        return _Segments(self.n, counts, host=self.host, device=device)


def _rows_device(rows) -> torch.device | None:
    if rows.device is not None:
        return rows.device
    first = next(iter(_td_method(rows, "values")(True, True)), None)
    # tree_map can give any values
    return getattr(first, "device", None)


def _moves_in_place(rows: Any) -> bool:
    """Whether the rows can be moved within their tensordicts: not those of a lazy stack, one of strings included."""
    rows = base._unwrap(rows)
    return not rows._lazy and all(
        _moves_in_place(value)
        for value in rows.values()
        if type(value) is not Tensor and _is_tensor_collection(type(value))
    )


def _names_or_none(names: list) -> list | None:
    return names if any(name is not None for name in names) else None


def _element_of_rows(counts: Tensor, ends: Tensor, n: int) -> Tensor:
    """The number of the element that each of ``n`` rows belongs to, for elements with these counts that end at these rows."""
    if type(counts) is Tensor and counts.is_cpu and not is_compiling():
        # repeat_interleave starts the threads of OpenMP for any size: after a
        # fork, it would wait for those of the parent forever
        return torch.bincount(ends, minlength=n + 1)[:n].cumsum(0)
    ids = torch.arange(counts.shape[0], device=counts.device)
    return torch.repeat_interleave(ids, counts, output_size=n)


def _row_index(starts: Tensor, counts: Tensor, n: int) -> Tensor:
    """The numbers of the ``n`` rows of elements with these first rows and counts."""
    flat = counts.reshape(-1)
    ends = flat.cumsum(0)
    shift = starts.reshape(-1) - (ends - flat)
    rows = torch.arange(n, device=flat.device)
    return rows + shift.index_select(0, _element_of_rows(flat, ends, n))


def _run_of(part: Tensor, whole: Tensor) -> slice | None:
    """The elements of ``whole`` that ``part`` holds, if it is a view of elements that follow one another, else ``None``."""
    if (
        is_compiling()
        or not part.is_contiguous()
        or not torch._C._is_alias_of(part, whole)
    ):
        return None
    n = part.numel()
    # the offset of an empty view can lie outside
    start = part.storage_offset() - whole.storage_offset() if n else 0
    return slice(start, start + n)


def _check_tensor(x: Any, holds: str) -> None:
    if not isinstance(x, Tensor):
        raise TypeError(f"Expected a tensor with {holds}, got a {type(x).__name__}.")


_NO_BATCH_DIMS = (
    "{} would mix the rows of different elements of a Packed entry, as the rows do not "
    "line up with the batch dims. Use segment_reduce() for one value per element, or "
    "work on the rows."
)
_RESIZED = (
    "The counts of a Packed entry add up to {}, and its rows have the batch size {}: an "
    "operation in place changed the number of rows. Build a new entry instead, "
    "Packed(rows, counts=counts)."
)
_NOT_SAVED = "The counts of the Packed entry in {} do not fit its rows: {}"
# Compiled code hands these three to a GPU, which takes at most 254 characters
_OTHER_COUNTS = (
    "The elements of the two Packed entries have different numbers of rows, so their "
    "rows do not pair up. To replace the rows and the counts, assign a new entry, "
    "Packed(rows, counts=counts), to the key or the field."
)
_WRONG_COUNTS = (
    "The counts of a Packed entry must add up to the number of rows, and none can be "
    "negative."
)
_NEW_BATCH = (
    "A write cannot change the number of rows of an element. Build a new batch "
    "instead, for example with torch.cat([batch[keep], new])."
)
_NO_BROADCAST = (
    "update_() gives each member of a lazy stack the leaves of a value that has not one "
    "part for each, and the rows of a Packed entry do not broadcast as leaves do. Give "
    "the value the batch size of the stack, for example with expand()."
)
_NOT_ROWS = (
    "Expected a number or a Packed entry to write into a Packed entry, got a {}. Wrap "
    "its rows, as in Packed(rows, counts=counts), or write into the rows."
)


def _called_method() -> str:
    """The name of the method that the user called, for an error raised below it."""
    name = "This operation"
    frame = None if is_compiling() else sys._getframe(1)
    while frame is not None and frame.f_globals["__name__"].startswith("tensordict."):
        # a method of a tensorclass runs in one that is called wrapped_func
        if not frame.f_code.co_name.startswith(("_", "<", "wrapped_")):
            name = f"{frame.f_code.co_name}()"
        frame = frame.f_back
    return name


class Packed(_NoVmap, TensorDictBase, Generic[T]):
    """An entry with a different number of rows for each sample of the batch, stored without padding.

    .. warning::
        ``Packed`` is experimental: its API can change in a minor release
        without a deprecation cycle.

    Use it for the atoms of crystals, the nodes and faces of meshes, the steps
    of time series, or the tokens of sequences. ``Packed(atoms)`` marks the
    atoms of one sample as rows. :func:`torch.stack` then puts the atoms of all
    the samples one after the other, and the batch knows which atoms belong to
    which sample. The batch size of the entry is that of the batch, so that
    indexing, :func:`torch.cat`, ``split``, ``to`` and ``save`` work on the
    batch as for any other entry, with one operation per field and no loop over
    the samples.

    The rows are an ordinary tensordict or tensorclass, :attr:`rows`, so a model
    computes on plain tensors. They can hold ``Packed`` entries themselves, but
    no lazy stack. A field is ``batch.atoms.rows.pos`` in a tensorclass, and
    ``td["atoms", "rows", "pos"]`` in a TensorDict. Arithmetic on the batch acts
    on every field of the rows, atom numbers included, and ``apply`` calls its
    function on the rows of all the samples at once. Reductions such as
    ``sum(0)`` raise: use :meth:`segment_reduce`. So do the operations that
    would lose the counts, such as ``to_dict``, ``to_h5`` and ``vmap``.

    Two operands must have the same number of rows in each sample, and so must
    a value and the samples that it is written to. Otherwise the operation
    raises. Code under :func:`torch.compile` raises too, when it runs. On a GPU,
    this is an assertion on the device: as after an index out of range, the
    process cannot use CUDA afterwards.

    Selecting samples that follow one another gives views of the rows, as an
    int, a slice with step 1, or ``split``, ``chunk`` and ``unbind`` along the
    first dimension do. So does ``reshape``. Every other selection, and the
    operations that move samples, copy the rows. An in-place operation on such
    a copy does not reach the rows of the batch, although it changes the tensors
    that torch gives a view of, as in ``batch[::2].zero_()`` or
    ``batch[:, 0].zero_()``. To write, use ``batch[::2] = 0``. For a separate
    copy, use ``clone()``.

    In compiled code, an index, ``split``, ``chunk`` and ``unbind`` can copy the
    rows too, so a write into ``batch[i]`` may not reach the batch: write
    ``batch[i] = value``. They also break the graph, as a boolean mask does for
    any tensor, unless you compile with ``fullgraph=True``.

    To change the counts, make a new batch with ``batch.replace(atoms=Packed(rows, counts=counts))``,
    or assign the entry: ``batch.atoms = ...`` in a tensorclass, ``td["atoms"] = ...``
    in a TensorDict. ``update`` merges the fields of an entry with equal counts.

    Args:
        rows (TensorDict or TensorClass): the rows, of one sample or of a whole
            batch. The first batch dimension runs over the rows.

    Keyword Args:
        counts (Tensor or nested sequence of int, optional): the number of rows
            of each sample. Its shape is the batch size of the entry. Defaults
            to ``None``: the rows belong to one sample, of batch size ``[]``.

    Raises:
        TypeError: if ``rows`` is not a tensordict or a tensorclass, or if the
            counts are not integers.
        ValueError: if ``rows`` has no batch dimension, or if the counts are
            negative or do not add up to the number of rows.
        NotImplementedError: if ``rows`` is or holds a lazy stack, or an open
            HDF5 file, zarr file or store.

    .. seealso:: :func:`~tensordict.pad_sequence` pads the samples to one length.
        :meth:`TensorDict.pack` joins the fields of a tensordict into the columns
        of one tensor.

    Examples:
        >>> import torch
        >>> from tensordict import Packed, TensorClass
        >>> class Atoms(TensorClass):
        ...     pos: torch.Tensor  # [atoms, 3]
        ...     mass: torch.Tensor  # [atoms]
        >>> class Bonds(TensorClass):
        ...     ends: torch.Tensor  # [bonds, 2], atom numbers within the crystal
        >>> class Crystal(TensorClass):
        ...     atoms: Packed[Atoms]  # a different number in each crystal
        ...     bonds: Packed[Bonds]
        ...     cell: torch.Tensor  # [*batch, 3, 3]
        >>> def chain(n):
        ...     atoms = Atoms(pos=torch.rand(n, 3), mass=torch.ones(n), batch_size=[n])
        ...     ends = torch.stack([torch.arange(n - 1), torch.arange(1, n)], -1)
        ...     bonds = Bonds(ends=ends, batch_size=[n - 1])
        ...     return Crystal(atoms=Packed(atoms), bonds=Packed(bonds), cell=torch.eye(3), batch_size=[])
        >>> batch = torch.stack([chain(n) for n in (3, 5, 2)])
        >>> batch.batch_size, batch.atoms.rows.batch_size, batch.atoms.counts
        (torch.Size([3]), torch.Size([10]), tensor([3, 5, 2]))
        >>> batch.atoms.segment_reduce(batch.atoms.rows.mass)
        tensor([3., 5., 2.])
        >>> batch.atoms.per_row(batch.cell).shape
        torch.Size([10, 3, 3])
        >>> batch[torch.tensor([2, 0])].atoms.counts
        tensor([2, 3])

        The bonds hold atom numbers within their crystal, so that selecting
        and joining crystals never renumbers them. ``global_index`` gives the
        atom numbers in ``batch.atoms.rows``:

        >>> ends = batch.atoms.global_index(batch.bonds.rows.ends, batch.bonds)
        >>> ends.tolist()
        [[0, 1], [1, 2], [3, 4], [4, 5], [5, 6], [6, 7], [8, 9]]
    """

    _no_vmap_hint = (
        "Call it on the rows, which is what per_row() and segment_reduce() are for."
    )
    # to_dict, state_dict, flatten_keys and unflatten_keys raise: the counts
    # are no entry, and would be lost
    _has_exclusive_keys = True
    _leaves_are_rows = True

    def __init_subclass__(cls, **kwargs):
        raise TypeError(
            "Packed cannot be subclassed, as its operations return a Packed. Define the "
            "methods on the class of the rows, or on the tensorclass that holds the entry."
        )

    def __init__(self, rows: T, *, counts: Tensor | Sequence | None = None):
        if not _is_tensor_collection(type(rows)) or isinstance(rows, type):
            hint = (
                "Packed(TensorDict(x=tensor, batch_size=[len(tensor)]))"
                if isinstance(rows, Tensor)
                else "Packed(TensorDict(fields, batch_size=[n]))"
            )
            raise TypeError(
                "The rows of a Packed entry must be a tensordict or a tensorclass whose "
                f"first batch dim runs over the rows, got {type(rows).__name__}. Wrap "
                f"them: {hint}."
            )
        if not rows.batch_dims:
            raise ValueError(
                "The rows of a Packed entry need a batch dim that runs over the rows, "
                f"got batch_size=[]. Pass it, as in {type(rows).__name__}(..., "
                "batch_size=[n])."
            )
        self._check_rows(rows)
        n, device = rows.batch_size[0], _rows_device(rows)
        if counts is None:
            segments = _Segments(n, host=[n], device=device)
        else:
            segments = self._parse_counts(counts, n, device)
        self._fill(rows, segments, rows.device, None)

    @staticmethod
    def _check_rows(rows: Any) -> None:
        """Raises if the tensordict ``rows``, or one in it, lies in a file or a store, or is a lazy stack."""
        rows = base._unwrap(rows)
        if rows._is_non_tensor:
            return  # one of strings may be a stack of them
        if rows._reads_return_copies:
            raise NotImplementedError(
                "The rows of a Packed entry cannot lie in an HDF5 or zarr file or in a "
                "store: writes in place would not reach them. Load them with "
                "to_tensordict(), or save the batch with memmap()."
            )
        if rows._members_as_lists() is not None:
            raise NotImplementedError(
                "The rows of a Packed entry cannot be or hold a lazy stack, which has "
                "one tensordict for each row. Join them with contiguous(), and wrap "
                "what differs in size in a Packed entry of the rows."
            )
        for part in rows.values():
            if type(part) is not Tensor and _is_tensor_collection(type(part)):
                Packed._check_rows(part)

    @staticmethod
    def _parse_counts(counts, n: int, device) -> _Segments:
        given = torch.as_tensor(counts)
        # not booleans either: a mask given by mistake would count 1 and 0 rows
        integers = not given.is_floating_point() and given.dtype is not torch.bool
        if not integers and given.numel() or given.is_complex():
            raise TypeError(f"The counts must be integers, got {given.dtype}.")
        # a copy: the offsets are computed once, and would not follow a change
        counts = given.to(torch.int64, copy=True)
        if is_compiling():
            # raises when the compiled code runs, which is when the values are known
            fit = (counts >= 0).all() & (counts.sum() == n)
            torch._assert_async(fit, _WRONG_COUNTS)
        else:
            low, total = torch.stack(
                [counts.min() if counts.numel() else counts.sum(), counts.sum()]
            ).tolist()
            if low < 0:
                raise ValueError("The counts must not be negative.")
            if total != n:
                raise ValueError(
                    f"The counts add up to {total}, and there are {n} rows."
                )
        if device is not None:
            counts = counts.to(device)
        return _Segments(n, counts)

    def _fill(self, rows, segments: _Segments, device, names) -> None:
        self._tensordict = {"rows": rows}
        self._segments = segments
        self._batch_size = segments.shape
        self._device = device
        self._td_dim_names = names

    def _make(self, rows, segments: _Segments, names=None, *, device=NO_DEFAULT):
        """An entry with these rows, which keeps the device of ``self``."""
        out = Packed.__new__(Packed)
        out._fill(
            rows, segments, self._device if device is NO_DEFAULT else device, names
        )
        return out

    def _checked_segments(self) -> _Segments:
        """The counts. Raises if an operation in place on the rows changed their number."""
        segments = self._segments
        if not is_compiling():
            size = base._unwrap(self.rows).batch_size
            if not size or size[0] != segments.n:
                raise RuntimeError(_RESIZED.format(segments.n, list(size)))
        return segments

    @property
    def rows(self) -> T:
        """The rows of all the elements, one after the other, with the batch size ``[n, ...]``.

        It is the tensordict or tensorclass that the entry holds, not a copy.
        """
        return self._tensordict["rows"]

    @property
    def counts(self) -> Tensor:
        """The number of rows of each element: an int64 tensor of the shape of the batch.

        It is a copy. To change the number of rows of an element, build a new
        entry.
        """
        return self._checked_segments().counts.clone()

    @property
    def offsets(self) -> Tensor:
        """The first row of each element, in row-major order, then the total number of rows, as a copy.

        If no element is empty, ``offsets[1:] - 1`` holds the last row of each one.
        """
        return self._checked_segments().offsets.clone()

    @property
    def batch_index(self) -> Tensor:
        """The element of each row, as an index into the flattened batch, as a copy."""
        return self._checked_segments().index.clone()

    def per_row(self, x: Tensor) -> Tensor:
        """Gives each row the value of its element: ``[*batch, ...]`` to ``[n, ...]``.

        For one batch dimension, the same as ``x[packed.batch_index]``, with a
        backward pass that stays fast on a GPU when a few elements have many
        rows.

        Args:
            x (Tensor): one value per element, of a shape that starts with the
                batch size.

        Returns:
            A new tensor of shape ``[n, ...]``.

        Raises:
            ValueError: if the shape of ``x`` does not start with the batch size.

        Examples:
            >>> import torch
            >>> from tensordict import Packed, TensorDict
            >>> packed = Packed(TensorDict(batch_size=[4]), counts=[1, 3])
            >>> packed.per_row(torch.tensor([10.0, 20.0]))
            tensor([10., 20., 20., 20.])
        """
        _check_tensor(x, "one value per element")
        segments = self._segments
        ndim = len(segments.shape)
        if x.shape[:ndim] != segments.shape:
            raise ValueError(
                "Expected one value per element, with a shape that starts with "
                f"{list(segments.shape)}, got {list(x.shape)}."
            )
        x, dtype = x.reshape(segments.counts.numel(), *x.shape[ndim:]), x.dtype
        if x.requires_grad:
            # the backward pass sums over the rows
            x = x.to(segments.sum_dtype(dtype))
        slots = segments.slots
        if slots > 1:
            x = x.unsqueeze(1).expand(-1, slots, *x.shape[1:]).flatten(0, 1)
        return x.index_select(0, segments.slot_index).to(dtype)

    def segment_reduce(
        self, x: Tensor, reduce: Literal["sum", "mean", "max", "min"] = "sum"
    ) -> Tensor:
        """Reduces the values of the rows to one per element: ``[n, ...]`` to ``[*batch, ...]``.

        Unlike those of :func:`torch.segment_reduce`, the sum and the mean have
        second derivatives, which training on forces needs. PyTorch has none
        through a compiled function: with :func:`torch.compile`, compute the
        forces inside that function, with :func:`torch.func.grad`.

        Args:
            x (Tensor): one value per row.
            reduce (str, optional): ``"sum"``, ``"mean"``, ``"max"`` or
                ``"min"``. The last two do not take complex values. Defaults to
                ``"sum"``.

        Returns:
            The reduced values. The sum of integers and booleans is int64, and
            their mean has the default float dtype; the other results have the
            dtype of ``x``. An element without rows gets 0 for the sum, NaN for
            the mean, and the lowest (highest) value of the dtype for the
            maximum (minimum).

        Raises:
            ValueError: if ``x`` does not have one value per row, or for another
                ``reduce``.

        Examples:
            >>> import torch
            >>> from tensordict import Packed, TensorDict
            >>> packed = Packed(TensorDict(batch_size=[4]), counts=[1, 3])
            >>> packed.segment_reduce(torch.tensor([1.0, 2.0, 3.0, 4.0]), "mean")
            tensor([1., 3.])
        """
        if reduce not in ("sum", "mean", "max", "min"):
            raise ValueError(f"reduce must be sum, mean, max or min, got {reduce!r}.")
        _check_tensor(x, "one value per row, such as a field of the rows")
        segments = self._segments
        if x.shape[:1] != (segments.n,):
            raise ValueError(
                f"Expected {segments.n} rows, got a tensor of shape {list(x.shape)}."
            )
        numel, slots = segments.counts.numel(), segments.slots
        shape = (numel * slots, *x.shape[1:])
        dtype = x.dtype
        inexact = dtype.is_floating_point or dtype.is_complex
        if reduce in ("sum", "mean"):
            if not inexact:
                x, dtype = x.to(torch.int64), torch.int64
            else:
                x = x.to(segments.sum_dtype(dtype))
            out = x.new_zeros(shape).index_add(0, segments.slot_index, x)
        else:
            if dtype is torch.bool:
                x, low, high = x.to(torch.uint8), 0, 1
            elif inexact:
                low, high = -math.inf, math.inf
            else:
                low, high = torch.iinfo(dtype).min, torch.iinfo(dtype).max
            fill = low if reduce == "max" else high
            # values equal to the fill would share their gradient with it, and
            # no value equals NaN
            by_nan = inexact and slots == 1
            out = x.new_full(shape, math.nan if by_nan else fill)
            # index_reduce would do, but warns that it is in beta
            index = segments.slot_index.reshape(-1, *[1] * (x.ndim - 1)).expand_as(x)
            out = out.scatter_reduce(0, index, x, f"a{reduce}", include_self=not by_nan)
            if by_nan:
                empty = segments.counts.reshape(-1, *[1] * (x.ndim - 1)) == 0
                out = out.masked_fill(empty, fill)
        if slots > 1:
            out = out.unflatten(0, (numel, slots))
            out = getattr(out, {"max": "amax", "min": "amin"}.get(reduce, "sum"))(1)
        if reduce == "mean":
            counts = segments.counts.reshape(-1, *[1] * (x.ndim - 1))
            # a new tensor, as autograd cannot save counts made in inference mode
            out = out / (counts.to(out.dtype) if inexact else counts)
            dtype = dtype if inexact else out.dtype
        return out.to(dtype).reshape(segments.shape + x.shape[1:])

    def global_index(self, index: Tensor, entry: Packed) -> Tensor:
        """Turns row numbers within an element into row numbers in :attr:`rows`.

        Args:
            index (Tensor): row numbers of this entry within their element, of
                shape ``[m, ...]``: one row per row of ``entry``, such as the
                two atoms of each bond. They start at 0. A number that is
                negative or too large for its element is not checked, and can
                give a row of another element.
            entry (Packed): the entry that ``index`` is a field of, with the
                same batch size.

        Returns:
            The row numbers in :attr:`rows`, of the shape of ``index``.

        Raises:
            ValueError: if the entries have different batch sizes, or if
                ``index`` does not have one row per row of ``entry``.

        Examples:
            >>> import torch
            >>> from tensordict import Packed, TensorDict
            >>> atoms = Packed(TensorDict(batch_size=[5]), counts=[2, 3])
            >>> ends = torch.tensor([[0, 1], [0, 1], [1, 2]])
            >>> bonds = Packed(TensorDict(ends=ends, batch_size=[3]), counts=[1, 2])
            >>> atoms.global_index(ends, bonds)
            tensor([[0, 1],
                    [2, 3],
                    [3, 4]])
        """
        if entry.batch_size != self.batch_size:
            raise ValueError(
                "Both entries must have the same batch size, got "
                f"{list(self.batch_size)} and {list(entry.batch_size)}."
            )
        if index.shape[:1] != (entry._segments.n,):
            raise ValueError(
                f"Expected one row per row of the entry, {entry._segments.n}, got an "
                f"index of shape {list(index.shape)}."
            )
        first = entry.per_row(self._checked_segments().starts)
        return index + first.reshape(-1, *[1] * (index.ndim - 1))

    def __getattr__(self, name):
        rows = self.__dict__.get("_tensordict", {}).get("rows")
        if (
            rows is not None
            and not name.startswith("_")
            and name in _td_method(rows, "keys")()
        ):
            raise AttributeError(
                f"{name!r} is a field of the rows: use .rows.{name}. The batch size of "
                f"this entry is {list(self._batch_size)}, and that of its rows "
                f"{list(rows.batch_size)}."
            )
        raise AttributeError(f"'Packed' object has no attribute {name!r}")

    # Override: adds the counts, if that needs no wait for a GPU.
    def _repr_parts(self):
        counts, parts = self._segments.counts, super()._repr_parts()
        counts = counts.tolist() if counts.is_cpu and counts.numel() < 9 else "..."
        return [*parts[:1], f"    counts={counts}", *parts[1:]]

    # Moving elements: an operation on the batch runs on the first row and the
    # count of each element, or on their numbers, and the rows follow.

    def _take(self, starts: Tensor, counts: Tensor, names=None) -> Packed:
        """The elements with these first rows and counts, with a copy of their rows."""
        n = counts.sum().item()
        rows = self.rows[_row_index(starts, counts, n)]
        return self._make(rows, _Segments(n, counts), names)

    def _rows_of(self, run: slice) -> slice:
        """The rows of these elements, which follow one another."""
        return slice(*self._segments.offsets[[run.start, run.stop]].tolist())

    def _view_of(self, run: slice, counts: Tensor, names=None) -> Packed:
        """These elements, which follow one another and have these counts, with views of their rows."""
        rows, host = self._rows_of(run), self._segments.host
        part = _Segments(
            rows.stop - rows.start, counts, host=None if host is None else host[run]
        )
        out = self._make(self.rows[rows], part, names)
        return out

    def _moved(self, fn: Callable[[Tensor], Tensor]) -> tuple[Tensor, slice | None]:
        """What ``fn`` makes of a tensor of the numbers of the elements, and the elements that it is a view of, if they follow one another."""
        n, device = self._batch_size.numel(), self._checked_segments().counts.device
        whole = torch.arange(n, device=device).reshape(self._batch_size)
        ids = fn(whole)
        # an index with gaps, as that of transpose(), fails with backend="aot_eager"
        return ids.contiguous(), _run_of(ids, whole)

    def _by_position(self, fn: Callable[[Tensor], Tensor], names=None) -> Packed:
        """Moves, repeats or selects elements as ``fn`` does with a tensor of their numbers.

        The rows are views if ``fn`` gives a view of numbers that follow one
        another, as it then does of the other entries of the batch.
        """
        (ids, run), flat = self._moved(fn), self._segments.counts.reshape(-1)
        if run is None:
            return self._locked_as(
                self._take(self._segments.offsets[ids], flat[ids], names)
            )
        out = self._view_of(run, flat[run].reshape(ids.shape), names)
        self._maybe_set_shared_attributes(out)
        return self._locked_as(out)

    def _reordered(self, counts: Tensor, names=None) -> Packed:
        """The same rows, in a new container, for a batch of another shape in the same order."""
        rows = _td_method(self.rows, "copy")()
        out = self._make(rows, self._segments.reshape(counts), names)
        self._maybe_set_shared_attributes(out)
        return self._locked_as(out)

    def _locked_as(self, out: Packed) -> Packed:
        return out.lock_() if self.is_locked else out

    # Override: gives views of the rows of elements that follow one another, as
    # for an int or a slice, if torch gives a view of the other entries.
    def _index_tensordict(
        self, index, new_batch_size=None, names=None, list_index=None
    ):
        names, whole = self._get_names_idx(index), self._checked_segments().counts
        counts = whole[index]
        run = _run_of(counts, whole)
        if run is None:
            return self._take(self._segments.starts[index], counts, names)
        out = self._view_of(run, counts, names)
        if _index_preserve_data_ptr(index):
            # the base marks and locks what starts at the first element
            self._maybe_set_shared_attributes(out, lock=True)
        elif (self._is_memmap or self._is_shared) and base._unwrap(out.rows).is_locked:
            # their rows start at the first one, if the elements before have none
            out = self._make(_td_method(out.rows, "copy")(), out._segments, names)
        return out

    def _parts(self, fn: Callable[[Tensor], tuple], dim: int, names) -> list[Packed]:
        """The pieces that ``fn`` gives of a tensor along ``dim``: views of the rows along the first dim."""
        segments = self._checked_segments()
        whole = segments.counts
        counts = fn(whole)
        if dim != 0 or is_compiling():
            out = []
            for start, count in _zip_strict(fn(segments.starts), counts):
                run = _run_of(count, whole)
                if run is None:
                    part = self._take(start, count, names)
                else:
                    part = self._view_of(run, count, names)
                    self._maybe_set_shared_attributes(part)
                out.append(part)
            return out
        host = iter(segments.tolist())
        hosts = [list(islice(host, c.numel())) for c in counts]
        split = _td_method(self.rows, "split")
        rows = split([sum(h) for h in hosts]) if hosts else ()
        out = [
            self._make(r, _Segments(r.batch_size[0], c, host=h), names)
            for r, c, h in _zip_strict(rows, counts, hosts)
        ]
        for part in out:
            self._maybe_set_shared_attributes(part)
        return out

    # Override: splits the counts, and the rows with them.
    def _split(self, split_sizes, dim):
        parts = self._parts(
            lambda x: x.split(split_sizes, dim), dim, self._maybe_names()
        )
        return tuple(map(self._locked_as, parts))

    # Override: as _split.
    def _unbind(self, dim):
        names = self._maybe_names()
        names = names and _names_or_none(names[:dim] + names[dim + 1 :])
        whole = self
        if self.is_locked:
            # the pieces are not locked, and those that split gives of locked rows are
            whole = self._with_rows(_td_method(self.rows, "copy")())
            self._maybe_set_shared_attributes(whole)
        return tuple(whole._parts(lambda x: x.unbind(dim), dim, names))

    # Override: concatenates the rows, and reorders them if the elements do not
    # follow one another.
    @classmethod
    def _join(cls, items, dim, op):
        first = items[0]
        for item in items:
            if not isinstance(item, Packed) or not isinstance(first, Packed):
                raise TypeError(
                    f"torch.{op.__name__} got a Packed entry and another value, "
                    f"{type(item).__name__}. Wrap the rows in tensordict.Packed in "
                    "every sample."
                )
        ndim = first.batch_dims + (op is torch.stack)
        dim = _maybe_correct_neg_dim(dim, None, ndim)
        parts = [item._segments for item in items]
        rows = torch.cat([item.rows for item in items], 0)
        n = rows.batch_size[0]
        if not is_compiling() and sum([part.n for part in parts]) != n:
            for item in items:
                item._checked_segments()  # raises for one of them
        if op is torch.stack and not is_compiling():
            # torch.cat keeps the first UnbatchedTensor, and torch.stack says so
            for key, value in _td_method(rows, "items")(True, True):
                if _is_unbatched(value):
                    values = [_td_method(item.rows, "get")(key) for item in items]
                    type(value)._stack_non_tensor(values)
        names = first._maybe_names()
        if op is torch.stack and names is not None:
            same = all(item._maybe_names() == names for item in items)
            names = [*names[:dim], None, *names[dim:]] if same else None
        device = first._device
        if any(item._device != device for item in items):
            device = None
        host = None
        # compiled code would guard on the values of the lists
        if dim == 0 and not is_compiling():
            if all(part.host is not None for part in parts):
                host = [count for part in parts for count in part.host]
        if host is not None and not first._batch_size:
            # samples: one tensor for all of them
            counts = torch.tensor(host, device=parts[0]._device)
        else:
            counts = op([part.counts for part in parts], dim)
        if dim == 0:
            segments = _Segments(n, counts, host=host)
            return first._make(rows, segments, names, device=device)
        shifts = accumulate((part.n for part in parts), initial=0)
        starts = op([part.starts + shift for part, shift in zip(parts, shifts)], dim)
        joined = first._make(rows, parts[0], device=device)
        return joined._take(starts, counts, names)

    # Override: joins the rows, then checks that they fit.
    def _stack_onto_(self, list_item, dim):
        return self.update_(torch.stack(list_item, dim))

    def _unsqueeze(self, dim):
        names = self._maybe_names()
        names = names and [*names[:dim], None, *names[dim:]]
        return self._reordered(self._segments.counts.unsqueeze(dim), names)

    def _squeeze(self, dim=None):
        dims = range(self.batch_dims) if dim is None else [dim]
        gone = [i for i in dims if self._batch_size[i] == 1]
        if not gone:
            return self
        names = self._maybe_names()
        names = names and [name for i, name in enumerate(names) if i not in gone]
        return self._reordered(self._segments.counts.squeeze(gone), names)

    def _view(self, shape):
        return self._reordered(self._segments.counts.reshape(shape))

    # Override: the rows stay where they are.
    def _reshape(self, shape, names, leaf_fn=None):
        return self._reordered(self._segments.counts.reshape(shape), names)

    def _transpose(self, dim0, dim1):
        dims = list(range(self.batch_dims))
        dims[dim0], dims[dim1] = dim1, dim0
        return self._permute(dims)

    def _permute(self, dims):
        dims = [*dims, *range(len(dims), self.batch_dims)]
        if dims == list(range(self.batch_dims)):
            return self
        names = self._maybe_names()
        names = names and [names[i] for i in dims]
        return self._by_position(lambda ids: ids.permute(dims), names)

    # Override: moves the elements with their rows, as the next ones do.
    def _batch_op(self, fn, batch_size, names, *, index=None):
        return self._by_position(fn, names)

    # Override: moves nothing if the number of elements stays, so that an in-place
    # operation on the result writes to these rows.
    def _expand(self, shape, names):
        if torch.Size(shape).numel() == self._batch_size.numel():
            return self._reordered(self._segments.counts.expand(shape), names)
        return self._by_position(lambda ids: ids.expand(shape), names)

    # Override: see _batch_op. The result is not locked, as that of other tensordicts.
    def _gather(self, dim, index, names):
        out = self._by_position(lambda ids: torch.gather(ids, dim, index), names)
        return out.unlock_()

    # Override: see _batch_op.
    def _repeat(self, *repeats):
        return self._by_position(lambda ids: ids.repeat(repeats), self._maybe_names())

    # Override: see _batch_op.
    def _repeat_interleave(self, repeats, dim, output_size):
        return self._by_position(
            lambda ids: ids.repeat_interleave(repeats, dim, output_size=output_size),
            self._maybe_names(),
        )

    # Override: ``leaf_fn`` moves the elements, so it gets their numbers.
    def _inplace_rebind_leaves(self, leaf_fn, nested_fn, new_batch_size=None):
        (ids, run), rows = self._moved(leaf_fn), self.rows
        flat = self._segments.counts.reshape(-1)
        stay = run == slice(0, flat.shape[0])
        if stay and ids.shape == self._batch_size:
            return self  # nothing changes, which a locked tensordict allows
        if self.is_locked:
            raise RuntimeError(_LOCK_ERROR)
        if stay:
            segments = self._segments.reshape(flat.reshape(ids.shape))
        elif not _moves_in_place(rows):
            out = self._take(self._segments.offsets[ids], flat[ids])
            rows, segments = out.rows, out._segments
        else:
            segments = _Segments(flat[ids].sum().item(), flat[ids])
            index = _row_index(self._segments.offsets[ids], segments.counts, segments.n)

            def move(td):
                if _is_tensorclass(type(td)):
                    td = td._tensordict
                shape = torch.Size([segments.n, *td.batch_size[1:]])
                td._inplace_rebind_leaves(lambda x: x[index], move, shape)

            move(rows)
        self._fill(rows, segments, self._device, self._td_dim_names)
        self._mark_consolidated_stale()
        return self

    # Operations on the values go to the rows, and keep the counts.

    def _with_rows(self, rows) -> Packed:
        return self._make(rows, self._segments, self._maybe_names())

    # Override: an operation that this class does not define ends here. It raises
    # rather than return rows without their counts.
    @classmethod
    def _new_unsafe(cls, *args, **kwargs):
        raise NotImplementedError(_NO_BATCH_DIMS.format(_called_method()))

    @classmethod
    def from_dict(cls, *args, **kwargs):
        """Raises: a dict of rows does not say which element each row belongs to."""
        raise NotImplementedError("Call Packed(rows, counts=counts) instead.")

    def _clone(self, recurse=False):
        if not recurse:
            return self._with_rows(self.rows._clone(recurse=False))
        rows = _td_method(self.rows, "clone")()
        return self._make(rows, self._segments.clone(), self._maybe_names())

    # Override: copies the rows and the counts.
    def _to_tensordict(self, *, retain_none):
        rows = _td_method(self.rows, "to_tensordict")(retain_none=retain_none)
        return self._make(rows, self._segments.clone(), self._maybe_names())

    # Override: keeps the counts.
    def _contiguous_outplace(self, canonical):
        rows = _td_method(self.rows, "contiguous")(canonical=canonical)
        return self._with_rows(rows)

    # Override: the elements stay where they are.
    def _contiguous_inplace(self, canonical):
        _td_method(self.rows, "contiguous")(canonical=canonical, inplace=True)
        return self

    # Override: ``fn`` acts on the rows. A batch size means that it acts on the
    # batch dims, which they do not have.
    def _apply_nest(
        self,
        fn,
        *others,
        batch_size=None,
        device=NO_DEFAULT,
        names=NO_DEFAULT,
        inplace=False,
        call_on_nested=False,
        prefix=(),
        out=None,
        **kwargs,
    ):
        if batch_size is not None:
            raise NotImplementedError(_NO_BATCH_DIMS.format(_called_method()))
        for other in others if out is None else [*others, out]:
            self._check_same_counts(other)
        kwargs.update(device=device, inplace=inplace)
        is_leaf = kwargs.get("is_leaf")
        if call_on_nested or is_leaf is not None and is_leaf(type(self.rows)):
            kwargs.update(names=names, prefix=prefix, out=out)
            result = super()._apply_nest(fn, *others, call_on_nested=True, **kwargs)
        else:
            # as the base does, but its empty(device=...) would end here again
            result = self.rows._apply_nest(
                fn,
                *[other.rows for other in others],
                prefix=(*prefix, "rows"),
                out=None if out is None else out.rows,
                **kwargs,
            )
            if result is not None and (inplace or out is not None):
                result = self if inplace else out
            elif result is not None:
                names = self._maybe_names() if names is NO_DEFAULT else names
                result = self._make(result, self._segments, names, device=device)
        if result is not None and device is not NO_DEFAULT and device is not None:
            result._segments = result._segments.to(device)
        return result

    def _check_same_counts(self, other: Any) -> None:
        """Raises unless ``other`` is a Packed entry with the counts of ``self``."""
        if not isinstance(other, Packed):
            raise RuntimeError(
                f"A Packed entry pairs up with another one, got a {type(other).__name__}."
            )
        if not _same_sizes(other._batch_size, self._batch_size):
            raise RuntimeError(
                "Two Packed entries pair up if their batch sizes are the same, got "
                f"{list(self._batch_size)} and {list(other._batch_size)}. Expand one first."
            )
        if other._checked_segments() is self._checked_segments():
            return
        if is_compiling():  # see _parse_counts
            same = other._segments.counts == self._segments.counts
            torch._assert_async(same.all(), _OTHER_COUNTS)
        elif other._segments != self._segments:
            raise RuntimeError(_OTHER_COUNTS)

    # Override: gives each row the value of its element.
    def _with_batch_tensors(self, op, others, *args, **kwargs):
        # a tensor lines up with the last batch dims of the rows
        dims = (-1, *[1] * (self.rows.batch_dims - 1))
        others = [
            x.reshape(dims) if isinstance(x, Tensor) and x.ndim else x
            for x in map(self._row_values, others)
        ]
        rows = _td_method(self.rows, op)(*others, *args, **kwargs)
        return self if rows is self.rows else self._with_rows(rows)

    def _row_values(self, other: Any) -> Any:
        """The operand of the rows for an operand of the batch."""
        if isinstance(other, Tensor) and other.ndim:
            shape = other.shape + (1,) * (self.batch_dims - other.ndim)
            return self.per_row(other.reshape(shape).expand(self._batch_size))
        if _is_tensor_collection(type(other)):
            self._check_same_counts(other)
            return other.rows
        return other

    # Override: broadcasts the batch dims, then compares the rows.
    def _compare(self, other, op, reflected_op, default):
        if not isinstance(other, (Packed, Tensor, Number)):
            return super()._compare(other, op, reflected_op, default)
        this = self
        if not isinstance(other, Number) and other.ndim and other.shape != self.shape:
            shape = torch.broadcast_shapes(self.shape, other.shape)
            this, other = self.expand(shape), other.expand(shape)
        return this._with_batch_tensors(op, (other,))

    # Override: the mask selects elements, so it goes to their rows.
    def _where(self, condition, other, *, out, pad, update_batch_size):
        if isinstance(other, Tensor) and other.ndim:
            raise NotImplementedError(
                "where() lines up a tensor with the last dims of each field, which are "
                "not those of the batch in the rows of a Packed entry. Pass a number "
                "or a tensordict."
            )
        mask, other = self._row_values(condition), self._row_values(other)
        out = None if out is None else self._row_values(out)
        where = _td_method(self.rows, "where")
        return self._with_rows(where(mask, other, out=out, pad=pad))

    # Override: as _where.
    def _masked_fill_(self, mask, value):
        _td_method(self.rows, "masked_fill_")(self._row_values(mask), value)
        return self

    # Override: a sum over the elements would add rows that do not pair up.
    def _cast_reduction(self, *, reduction_name, **kwargs):
        raise NotImplementedError(_NO_BATCH_DIMS.format(f"{reduction_name}()"))

    # Override: as _cast_reduction, for all(dim) and any(dim), which ask for it.
    def _reduced_names(self, dim):
        self._cast_reduction(reduction_name="all(dim) or any(dim)")

    # Writes at an index of the batch. The number of rows cannot change.

    def _at_index(self, index, value: Packed) -> tuple[Tensor, Packed]:
        """The counts at ``index``, and ``value`` expanded to them: raises if it has others."""
        counts = self._checked_segments().counts[index]
        if value._batch_size != counts.shape:
            try:
                value = value.expand(counts.shape)
            except RuntimeError as err:
                raise RuntimeError(
                    f"Cannot write a Packed entry of batch size {list(value._batch_size)} "
                    f"to elements of batch size {list(counts.shape)}."
                ) from err
        if is_compiling():  # see _parse_counts
            same = value._segments.counts == counts
            torch._assert_async(same.all(), _NEW_BATCH)
        elif value._segments != _Segments(value._segments.n, counts):
            raise RuntimeError(_NEW_BATCH)
        return counts, value

    # Override: writes the rows of the elements at ``index``.
    def _setitem_index(self, index, value):
        if isinstance(value, Packed):
            counts, value = self._at_index(index, value)
            # in compiled code, the number of rows that the value has is the one
            # that fits
            n, value = value._segments.n, value.rows
        elif not isinstance(value, Number) and (
            not isinstance(value, Tensor) or value.ndim
        ):
            raise RuntimeError(_NOT_ROWS.format(type(value).__name__))
        else:
            counts, n = self._segments.counts[index], None
        self.rows[self._row_numbers(index, counts, n)] = value

    def _row_numbers(self, index, counts: Tensor, n: int | None) -> slice | Tensor:
        """The index of the rows of the elements at ``index``, which have these counts and ``n`` rows."""
        run = _run_of(counts, self._checked_segments().counts)
        if run is not None:
            return self._rows_of(run)
        if n is None:
            n = counts.sum().item()  # ty: ignore[invalid-assignment]
        return _row_index(self._segments.starts[index], counts, n)

    def _set_at_tuple(self, key, value, idx, **kwargs):
        raise NotImplementedError(
            f"Cannot write at an index of {key} in a Packed entry: write to the batch, as "
            "in batch[index] = value, or to the rows."
        )

    _set_at_str = _set_at_tuple

    # Keys: the rows are the one entry, with their own batch size.

    def _check_key(self, key: str) -> None:
        if key != "rows":
            in_rows = key in _td_method(self.rows, "keys")()
            hint = f": use ('rows', {key!r})" if in_rows else ""
            raise KeyError(
                f"A Packed entry holds its fields in 'rows', and has no entry {key!r}{hint}."
            )

    def keys(
        self, include_nested=False, leaves_only=False, is_leaf=None, *, sort=False
    ):
        """The one key ``"rows"``, and the keys below it with ``include_nested=True``."""
        return _TensorDictKeysView(self, include_nested, leaves_only, is_leaf, sort)

    def entry_class(self, key):
        """The class of the entry at ``key``, as :meth:`TensorDict.entry_class`."""
        return type(self.get(key, NO_DEFAULT))

    def _get_str(self, key, default, **kwargs):
        for name in ("as_list", "as_nested_tensor", "as_padded_tensor"):
            if kwargs.get(name):
                raise NotImplementedError(
                    f"get(..., {name}=True) does not split the rows of a Packed entry. "
                    "Split a field with x.split(entry.counts.tolist()), or pad the rows "
                    "of the samples with pad_sequence."
                )
        if key == "rows":
            return self.rows
        if default is NO_DEFAULT:
            self._check_key(key)
        return default

    def _set_str(self, key, value, *, inplace, validated, ignore_lock=False, **kwargs):
        self._check_key(key)
        if not _is_tensor_collection(type(value)):
            raise TypeError(
                f"The rows of a Packed entry must be a tensordict, got a {type(value).__name__}."
            )
        self._check_rows(value)
        if value.batch_size[:1] != (self._segments.n,):
            raise RuntimeError(
                f"Expected {self._segments.n} rows, got a batch size of "
                f"{list(value.batch_size)}. To change the counts too, assign the entry."
            )
        if inplace is not False:
            _td_method(self.rows, "update")(value, inplace=True, **kwargs)
        elif self.is_locked and not ignore_lock:
            raise RuntimeError(_LOCK_ERROR)
        else:
            self._tensordict["rows"] = (
                value if self._device is None else value.to(self._device)
            )
            self._mark_consolidated_stale()
        return self

    def _set_tuple(self, key, value, **kwargs):
        if len(key) == 1:
            return self._set_str(key[0], value, **kwargs)
        self._below(key)._set_tuple(key[1:], value, **kwargs)
        return self

    def _below(self, key: tuple[str, ...]) -> T:
        """The rows, for a write at ``key``, which must run through them."""
        self._check_key(key[0])
        if len(key) == 1:
            raise KeyError("A Packed entry keeps its rows: write or delete the entry.")
        return self.rows

    # Override: writes into the rows.
    def _set_non_tensor(self, key, value):
        key = (key,) if isinstance(key, str) else key
        self._below(key)._set_non_tensor(key[1:], value)
        return self

    # Override: creates a tensordict in the rows.
    def _create_nested_tuple(self, key):
        self._below(key)._create_nested_tuple(key[1:])

    # Override: deletes in the rows.
    def _del(self, key):
        self._below(key).del_(key[1:])

    # Override: selects the fields of the rows, and keeps the counts.
    def _select(self, *keys, strict=True, **kwargs):
        keys = [(key,) if isinstance(key, str) else key for key in keys]
        for key in keys if strict else ():
            self._check_key(key[0])
        if ("rows",) in keys:
            fields = _td_method(self.rows, "keys")()
        else:
            fields = [key[1:] for key in keys if key[0] == "rows"]
        if not fields and not kwargs.get("inplace"):
            # empty() leaves out the __post_init__ of a class, which would see no
            # fields. Compiled code cannot, so it leaves out the class
            rows = self.rows
            if is_compiling() and hasattr(type(rows), "__post_init__"):
                rows = base._unwrap(rows)
            return self._with_rows(_td_method(rows, "empty")())
        rows = self.rows._select(*fields, strict=strict, **kwargs)
        return self if rows is self.rows else self._with_rows(rows)

    # Override: leaves out fields of the rows, and keeps the counts.
    def _exclude(self, *keys, **kwargs):
        keys = [(key,) if isinstance(key, str) else key for key in keys]
        if ("rows",) in keys:
            self._below(("rows",))
        fields = [unravel_key(key[1:]) for key in keys if key[0] == "rows"]
        rows = self.rows._exclude(*fields, **kwargs)
        return self if rows is self.rows else self._with_rows(rows)

    # Override: the batch size is the shape of the counts.
    def _batch_size_setter(self, new_batch_size):
        if torch.Size(new_batch_size) != self._batch_size:
            if not self._batch_size:
                raise RuntimeError(
                    "This Packed entry holds the rows of one sample, and the batch size "
                    f"is {list(new_batch_size)}: pass counts=, the number of rows of "
                    "each element, as in Packed(rows, counts=counts)."
                )
            raise RuntimeError(
                f"Cannot set the batch size of a Packed entry to {list(new_batch_size)}: it is "
                f"the shape of its counts, {list(self._batch_size)}. Reshape or index "
                "the tensordict instead."
            )

    # Override: the leaves do not start with the batch dims.
    def _check_batch_size(self, *, raise_exception=True):
        return self.rows._check_batch_size(raise_exception=raise_exception)

    # Override: the rows have the names of their own dims.
    def _rename_subtds(self, value):
        return

    # Memory and disk: the rows and the counts.

    # Override: shares the counts too.
    def _share_memory_(self):
        TensorDict._share_memory_(self)
        if self._segments.counts.is_cpu:
            self._segments.counts.share_memory_()

    # Override: records the counts, which are not an entry, as a file can hold them.
    def _reduce_get_metadata(self):
        counts = self._checked_segments().tolist()
        return {**super()._reduce_get_metadata(), "counts": counts}

    # Override: reads the counts from the metadata.
    @classmethod
    def _from_dict_validated(
        cls, input_dict, *, counts, batch_size, names, device, **kwargs
    ):
        rows = input_dict["rows"]
        flat = torch.tensor(counts, dtype=torch.int64)
        segments = cls._saved_segments(flat, batch_size, rows, "consolidated metadata")
        out = cls.__new__(cls)
        out._fill(rows, segments, device and rows.device, _names_or_none(names))
        return out

    @classmethod
    def _saved_segments(cls, flat: Tensor, shape, rows, where) -> _Segments:
        """The segments for the ``counts`` read from ``where``, a damaged file included."""
        try:
            if flat.numel() != torch.Size(shape).numel():
                raise ValueError(f"Got {flat.numel()} counts for {list(shape)}.")
            counts = flat.reshape(shape)
            return cls._parse_counts(counts, rows.batch_size[0], _rows_device(rows))
        except ValueError as err:
            raise RuntimeError(_NOT_SAVED.format(where, err)) from err

    # Override: writes the rows as a nested tensordict, and the counts beside them.
    def _memmap_(self, *, prefix, inplace, existsok, **kwargs):
        rows_prefix, segments = None, self._checked_segments()
        if prefix is not None:
            rows_prefix = Path(prefix) / "rows"
            if rows_prefix.is_symlink():
                raise RuntimeError(f"Refusing to write through symlink {rows_prefix}.")
        rows = self.rows._memmap_(
            prefix=rows_prefix, inplace=inplace, existsok=existsok, **kwargs
        )
        out = self if inplace else self._with_rows(rows)
        out._segments, out._device = segments.to("cpu"), torch.device("cpu")
        out._is_memmap, out._is_shared, out._is_locked = True, False, True
        out._memmap_prefix = prefix
        if inplace:
            self._mark_consolidated_stale()
        if prefix is not None:
            prefix = Path(prefix)
            MemoryMappedTensor.from_tensor(
                out._segments.counts,
                filename=prefix / "counts.memmap",
                existsok=existsok,
            )
            metadata = {"rows": {"type": type(self.rows).__name__}}
            save, executor = _TOP_LEVEL_SAVE.get(), kwargs.get("executor")
            if executor is not None and save is not None and save.new_folder == prefix:
                # As for a TensorDict, the meta.json of a new folder comes last:
                # a save that fails or is killed then does not load (#4171)
                futures = kwargs["futures"]
                save.last_metadata = out, prefix.absolute(), metadata
                future = executor.submit(save.write_if_interrupted, futures)
                save.last_job = future
                futures.append(future)
            else:
                _save_metadata(out, prefix, metadata)
        return out

    # Override: reads the counts into memory, and maps the rows.
    @classmethod
    def _load_memmap(cls, prefix, metadata, device=None, out=None, **kwargs):
        if not isinstance(out, cls) or out.batch_size != torch.Size(metadata["shape"]):
            out = None  # the loaded entry replaces one of another type or size
        elif out.is_locked:
            raise RuntimeError(_LOCK_ERROR)
        shape = {"shape": metadata["shape"], "dtype": "torch.int64"}
        counts = TensorDict._load_memmap(prefix, {"counts": shape}, **kwargs)["counts"]
        counts = counts.as_subclass(Tensor).clone()
        # the rows are read into those of ``out`` only if they have the same batch size,
        # in the files too: a save that stopped half-way can leave another one there
        into = None
        if out is not None and out.rows.batch_size[:1] == (int(counts.sum()),):
            saved = prefix / "rows"
            if _is_saved_tensorclass(saved):
                saved = saved / "_tensordict"
            if base._load_metadata(saved).get("shape") == list(out.rows.batch_size):
                into = out.rows
        rows = TensorDict.load_memmap(
            prefix / "rows", device=device, out=into, **kwargs
        )
        segments = cls._saved_segments(counts, metadata["shape"], rows, prefix)
        if out is None:
            out, names = cls.__new__(cls), metadata.get("_names")
        else:
            names = out._maybe_names()
        out._fill(rows, segments, rows.device, names)
        # not of files that take no writes, as for a TensorDict
        writes = isinstance(prefix, Path) and kwargs.get("mode") != "r"
        out._memmap_prefix = prefix if writes else None
        return out

    # The checks before an operation on a tensordict that can hold a Packed entry.
    # The base calls them on base._PACKED, which is this class once one exists.

    @staticmethod
    def _pairs(td, other, keys_to_update=None, index=NO_DEFAULT, broadcasts=False):
        """Yields ``(old, new, index, keys)`` for each key of ``other`` where one of the entries ``old`` of ``td`` and ``new`` of ``other`` is Packed; ``old`` is None if ``td`` lacks it.

        ``index``, if given, is the index of ``td`` that ``other`` goes to, and
        ``keys`` is what ``keys_to_update`` selects of the entry, or None for all
        of it. A lazy stack gives the pairs of each member, with the index of the
        member. Next to a dense tensordict, one that holds a Packed entry raises.
        ``broadcasts`` is that of ``_check_write``.
        """
        td, other = (x if isinstance(x, dict) else base._unwrap(x) for x in (td, other))
        if td is other:
            return
        if isinstance(td, Packed) or isinstance(other, Packed):
            yield td, other, index, keys_to_update
            return
        members = td._members_as_lists()
        if members is not None:
            if not base._holds_packed(other, keys_to_update) and (
                not base._holds_packed(td, keys_to_update)
            ):
                return  # what the keys select can broadcast as it does on its own
            if (
                broadcasts
                and not isinstance(other, dict)
                and other.batch_size[td.stack_dim : td.stack_dim + 1] != (len(members),)
            ):
                for member in members:
                    pairs = Packed._pairs(member, other, keys_to_update, index, True)
                    if any(old is not None for old, *_ in pairs):
                        raise RuntimeError(_NO_BROADCAST)
                return
            for member, piece, member_index in Packed._parts_of_members(
                td, members, other, index, keys_to_update
            ):
                yield from Packed._pairs(
                    member, piece, keys_to_update, member_index, broadcasts
                )
            return
        if td._reads_return_copies or td._is_non_tensor:
            return  # a file or a view holds no Packed entry
        if not isinstance(other, dict) and other._members_as_lists() is not None:
            if base._holds_packed(other, keys_to_update):
                raise NotImplementedError(_NO_PACKED_MEMBERS)
            return
        entries = td._tensordict if type(td) is TensorDict else None
        for name, new in other.items():
            key = (name,) if type(name) is str else _unravel_key_to_tuple(name)
            below = None
            if keys_to_update is not None:
                shared = [k for k in keys_to_update if k[: len(key)] == key[: len(k)]]
                if not shared:
                    continue
                if all(len(k) > len(key) for k in shared):
                    below = [k[len(key) :] for k in shared]
            try:
                if entries is None or len(key) != 1:
                    old = td._get_tuple(key, None)
                else:
                    old = entries.get(key[0])
            except (IndexError, base._KeyThroughLeafError):
                continue  # not a key of td: the write itself says so
            if type(new) is Tensor and (old is None or type(old) is Tensor):
                continue
            is_packed = isinstance(old, Packed) or isinstance(new, Packed)
            if old is None and _given(index) and _is_tensor_collection(type(new)):
                is_packed = base._holds_packed(new, below)
            if not is_packed and not (
                _is_tensor_collection(type(old))
                and (isinstance(new, dict) or _is_tensor_collection(type(new)))
            ):
                continue
            if is_packed:
                yield old, new, index, below
            else:
                yield from Packed._pairs(old, new, below, index, broadcasts)

    @staticmethod
    def _parts_of_members(td, members, other, index, keys_to_update):
        """Yields ``(member, piece, member_index)`` for what each member of the lazy stack ``td`` takes of ``other``: the same parts as the write gives them."""
        shape, dim = td.batch_size, td.stack_dim
        if _given(index):
            try:
                shape = _getitem_batch_size(shape, index)
            except ValueError:
                return  # a slice of a ragged dim: each member checks its piece
        if isinstance(other, dict):
            # only what can misfit, in a tensordict that the members share out
            other = {key: new for key, new in other.items() if base._holds_packed(new)}
            other = TensorDict(other, batch_size=shape)
        if _given(index):
            if other.batch_size != shape:
                try:
                    other = other.expand(shape)  # makes a nested lazy stack dense
                except RuntimeError:
                    if base._holds_packed(other, keys_to_update):
                        raise
                    return  # a view writes the other entries leaf by leaf
            for i, member_index, piece in td._split_value(index, other):
                yield members[i], piece, () if member_index is None else member_index
            return
        if getattr(other, "stack_dim", None) == dim:
            pieces = other.tensordicts  # a longer stack has more than update() reads
        else:
            if other.batch_size[dim : dim + 1] != (len(members),):
                other = other.copy()
                try:
                    other.batch_size = shape  # as update() does
                except RuntimeError:
                    return  # the write itself says that the sizes differ
            pieces = other.unbind(dim)
        for member, piece in zip(members, pieces):
            yield member, piece, index

    @staticmethod
    def _check_operands(td, others) -> None:
        """Raises if two operands have a different number of rows in an element.

        Also if one is a lazy stack next to a dense tensordict: the operation
        would raise when it reads the entry, after it wrote others in place.
        """
        for other in others:
            if not _is_tensor_collection(type(other)):
                continue
            for a, b, *_ in Packed._pairs(td, other):
                if _is_tensor_collection(type(a)) and _is_tensor_collection(type(b)):
                    a, b = (a, b) if isinstance(a, Packed) else (b, a)
                    a._check_same_counts(b)
                    Packed._check_operands(a.rows, (b.rows,))

    @staticmethod
    def _check_write(
        td,
        value,
        index=NO_DEFAULT,
        *,
        resizes=False,
        broadcasts=False,
        keys_to_update=None,
    ):
        """Raises if a Packed entry of ``value`` does not fit the entry of ``td`` that it would be written into.

        ``index`` is the index of the batch that the write goes to. Without it,
        the write is ``update`` or, with ``broadcasts``, ``update_``. A dense
        ``td`` then takes a value of another kind too: ``update`` replaces the
        entry, and ``update_`` skips it. With ``resizes``, an entry of another
        batch size replaces that of ``td``.
        """
        if (
            isinstance(td, _SubTensorDict)
            and (_given(index) or isinstance(td._source, _SubTensorDict))
            and base._holds_packed(value, keys_to_update)
        ):
            raise NotImplementedError(_NO_PACKED_VIEW)  # a view of a view
        if keys_to_update is not None:
            keys_to_update = [_unravel_key_to_tuple(key) for key in keys_to_update]
        elif not broadcasts and type(base._unwrap(td))._reads_return_copies is True:
            # raises before the first entry is written. update_ compares the shapes
            base._refuse_packed(value, "A write into a file or a store")
        # update_ would split the rows of a plain tensordict among the members
        splits = broadcasts and base._unwrap(td)._members_as_lists() is not None
        for old, new, at, keys in Packed._pairs(
            td, value, keys_to_update, index, broadcasts
        ):
            if isinstance(old, Packed) and isinstance(new, Packed):
                if keys is not None:
                    keys = [key[1:] for key in keys if key[:1] in ((), ("rows",))]
                    if not keys:
                        continue
                rows = NO_DEFAULT
                if _given(at):
                    counts, new = old._at_index(at, new)
                    if base._holds_packed(new.rows):
                        rows = old._row_numbers(at, counts, new._segments.n)
                elif not resizes or old._batch_size == new._batch_size:
                    old._check_same_counts(new)
                else:
                    continue
                Packed._check_write(old.rows, new.rows, rows, keys_to_update=keys)
            elif isinstance(old, Packed) and (splits or _given(at)):
                raise RuntimeError(_NOT_ROWS.format(type(new).__name__))
            elif _given(at):
                into = "at a new key" if old is None else f"into a {type(old).__name__}"
                raise RuntimeError(
                    f"Cannot write a Packed entry {into} at an index of the batch. "
                    "Assign the entry of the whole batch, as in batch[key] = packed."
                )


_register_tensor_class(Packed)
# Pickled as a TensorDict is: a consolidated entry as its storage and metadata.
copyreg.pickle(Packed, _reduce_td)
torch.serialization.add_safe_globals([Packed, _Segments])


def _flatten(packed: Packed) -> tuple[list, dict]:
    context = {"segments": packed._segments, "names": packed._maybe_names()}
    return [packed.rows], context


def _unflatten(values, context) -> Packed | None:
    (rows,) = values
    if rows is None:
        return None
    segments = context["segments"]
    if not _is_tensor_collection(type(rows)) or rows.batch_size[:1] != (segments.n,):
        raise RuntimeError(
            f"Expected {segments.n} rows to rebuild a Packed entry. Apply functions that "
            "change the number of rows to the rows."
        )
    out = Packed.__new__(Packed)
    device = _rows_device(rows)
    if device is not None:
        segments = segments.to(device)
    out._fill(rows, segments, rows.device, context["names"])
    return out


def _flatten_with_keys(packed: Packed):
    values, context = _flatten(packed)
    return [(MappingKey("rows"), values[0])], context


register_pytree_node(
    Packed, _flatten, _unflatten, flatten_with_keys_fn=_flatten_with_keys
)
