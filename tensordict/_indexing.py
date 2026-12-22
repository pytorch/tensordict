# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""How torch reads an index.

Torch indexes the entries of a tensordict, so what a tensordict computes from
an index without indexing a tensor, such as its batch size, must follow
torch's rules. This module reads an index as torch does, so that the rest of
the library does it in one place.

Torch reads the elements of an index from the first dim on:

* An int, or anything that torch reads as one (a NumPy integer, a 0-d integer
  tensor or ndarray), selects one position and removes its dim.
* A slice keeps its dim.
* ``None`` adds a dim of size 1.
* ``...`` stands for as many ``:`` as there are dims that the other elements
  do not use.
* The other elements are advanced indices. An integer tensor, ndarray, list or
  range uses one dim, a k-D boolean mask uses k dims, and a scalar bool uses
  none. The advanced indices broadcast together into one block of dims. The
  block takes the place of the first advanced index, unless a slice or
  ``None`` separates two advanced indices, in which case it goes first.
"""

from __future__ import annotations

from types import EllipsisType

import numpy as np
import torch
from torch.compiler import is_compiling, is_dynamo_compiling

# torch.jit.trace records the per-leaf conversion of a list index; a torch
# without TorchScript tracing has nothing to record.
try:
    from torch.jit import is_tracing as _is_jit_tracing
except ImportError:

    def _is_jit_tracing() -> bool:
        return False


# The kinds of index elements, see _read_element
_INT = 0
_SLICE = 1
_NONE = 2
_ELLIPSIS = 3
_INDEX = 4
_MASK = 5
_BOOL = 6


def _is_list_of_bools(index) -> bool:
    """Whether ``index`` is a non-empty list of bools (a boolean mask for torch).

    The bools may be Python or NumPy bools, or bool or uint8 tensors of one
    element, which torch reads as bools in a list (#3914).
    """
    return (
        isinstance(index, list)
        and bool(index)
        and all(
            isinstance(elt, (bool, np.bool_))
            or (
                # under torch.compile, an int, constant or input, must not
                # reach the tensor test: that test would add a guard to a
                # list of ints, and so would a test of its exact type
                not isinstance(elt, int)
                and isinstance(elt, torch.Tensor)
                and elt.dtype in (torch.bool, torch.uint8)
                and elt.numel() == 1
            )
            for elt in index
        )
    )


def _nested_list_to_tensor(index):
    """Converts a nested list index to a tensor, which is how torch reads it."""
    if isinstance(index, list) and index and isinstance(index[0], list):
        return torch.tensor(index)
    return index


def _as_tuple(index) -> tuple:
    """Return ``index`` as a tuple: tensordict reads a bare index as a 1-tuple.

    torch reads a bare nested list, or a list with a slice or a tensor in it,
    as a tuple of indices instead (deprecated).
    """
    return index if isinstance(index, tuple) else (index,)


def _entry_index(index):
    """Return ``index`` as tensordict reads it, for an entry indexed with it.

    tensordict reads a bare index as a 1-tuple, where torch reads a bare list
    as a tuple of indices (deprecated). It also rejects NumPy bool scalars, see
    :func:`_read_element`.
    """
    if isinstance(index, (int, slice, torch.Tensor)):
        # the most common indices, which need no change
        return index
    if isinstance(index, list):
        return (index,)
    for element in _as_tuple(index):
        _read_element(element)
    return index


def _read_element(element):
    """Read an element of an index as torch does.

    Returns ``(kind, num_dims, element)``, where ``num_dims`` is the number of
    dims that the element uses, and ``kind`` is one of:

    * ``_INT``: an int, or anything that torch reads as one;
    * ``_SLICE``, ``_NONE`` and ``_ELLIPSIS``;
    * ``_INDEX``: an integer tensor, ndarray, list or range with one or more
      dims;
    * ``_MASK``: a boolean mask with one or more dims;
    * ``_BOOL``: a scalar bool, which torch reads as a 0-d mask.

    The returned element is the given one, except that a tuple is read as a
    list, a list of bools or a nested list is returned as a tensor and a uint8
    tensor as a boolean mask, as torch reads them. A NumPy bool scalar raises
    an ``IndexError``, as in torch with NumPy 2.3 and later.
    """
    # The slice is read first, and Ellipsis by its type: under torch.compile,
    # an ``is`` test on a slice fixes the bounds that it holds.
    if isinstance(element, slice):
        return _SLICE, 1, element
    if element is None:
        return _NONE, 0, element
    if type(element) is EllipsisType:
        return _ELLIPSIS, 0, element
    if type(element) is int:
        # read first, so that the test for tuples below costs the ints nothing
        return _INT, 1, element
    if isinstance(element, bool):
        return _BOOL, 0, element
    if isinstance(element, np.bool_):
        # torch reads a NumPy bool as an int before NumPy 2.3, and rejects it
        # from NumPy 2.3 on: reject it with any NumPy
        raise IndexError(
            f"A NumPy bool scalar is not a valid index, got {element!r}. Use a "
            "Python bool or a boolean tensor instead."
        )
    if isinstance(element, range):
        return _INDEX, 1, element
    if isinstance(element, list):
        if _is_list_of_bools(element):
            element = torch.tensor(element)
        else:
            element = _nested_list_to_tensor(element)
            if isinstance(element, list):
                return _INDEX, 1, element
    if isinstance(element, torch.Tensor):
        if element.dtype == torch.uint8:
            # torch reads a uint8 tensor as a mask (deprecated)
            element = element.bool()
        is_mask = element.dtype == torch.bool
    elif isinstance(element, np.ndarray):
        is_mask = element.dtype == np.dtype("bool")
    elif isinstance(element, tuple):
        # torch reads a tuple in an index as a list, and the tuples in it as
        # lists
        return _read_element([list(e) if isinstance(e, tuple) else e for e in element])
    else:
        # an int, or anything else that torch reads as one
        return _INT, 1, element
    if is_mask:
        if element.ndim:
            return _MASK, element.ndim, element
        return _BOOL, 0, element
    if element.ndim:
        return _INDEX, 1, element
    # torch reads a 0-d integer index as an int
    return _INT, 1, element


def _is_new_dim_index(index) -> bool:
    """Whether ``index`` is ``None`` or a true scalar bool, which add a dim of size 1 and select all of it."""
    if index is None or index is True:
        return True
    return (
        isinstance(index, torch.Tensor)
        and index.shape == ()
        and index.dtype == torch.bool
        and bool(index)
    )


def _num_indexed_dims(index) -> int:
    """Number of dims that an element of an index uses."""
    return _read_element(index)[1]


def convert_ellipsis_to_idx(
    idx: tuple[int | Ellipsis] | Ellipsis, batch_size: list[int]
) -> tuple[int, ...]:
    """Replaces the ellipsis of an index with one ``slice(None)`` per dimension that it covers.

    Args:
        idx (tuple or Ellipsis): the index. Other indices are returned as is.
        batch_size (list of int): the shape that the index applies to.

    Returns:
        The index as a tuple without ellipsis.

    Examples:
        >>> from tensordict._indexing import convert_ellipsis_to_idx
        >>> convert_ellipsis_to_idx((..., 0), [1, 2, 3])
        (slice(None, None, None), slice(None, None, None), 0)
    """
    if idx is Ellipsis:
        idx = (idx,)
    elif not isinstance(idx, tuple):
        return idx
    return _expand_ellipsis(idx, len(batch_size))


def _expand_batch_ellipsis(idx, batch_size):
    """Replace the ``Ellipsis`` of ``idx`` by the batch dims that it stands for.

    ``idx`` is an ``Ellipsis`` or a tuple holding one, as ``td[idx] = value``
    gets it: the ``Ellipsis`` covers the batch dims only, not the feature dims
    of the entries that follow them. The trailing ``:`` after the first
    element are dropped, as they select the same elements, so that an index
    that only selects along dim 0 is still read as one. An empty batch gives
    ``()``, which a 0-d entry accepts.
    """
    idx = convert_ellipsis_to_idx(idx, batch_size)
    end = len(idx)
    while end > 1 and isinstance(idx[end - 1], slice) and idx[end - 1] == slice(None):
        end -= 1
    return idx[:end]


def _expand_ellipsis(index: tuple, ndim: int) -> tuple:
    """Replace the ``Ellipsis`` of ``index`` by the ``:`` that it stands for."""
    position = None
    for i, element in enumerate(index):
        if type(element) is EllipsisType:
            if position is not None:
                raise RuntimeError("An index can only have one ellipsis at most.")
            position = i
    if position is None:
        return index
    # the ellipsis covers the dims that the other index elements do not use
    ellipsis_length = ndim - sum(
        _num_indexed_dims(element)
        for element in index
        if type(element) is not EllipsisType
    )
    if ellipsis_length < 0:
        raise RuntimeError("Not enough dimensions in TensorDict for index provided.")
    return index[:position] + (slice(None),) * ellipsis_length + index[position + 1 :]


def _read_index(index, ndim, sizes=None):
    """Read ``index`` as torch does for a tensor with ``ndim`` dims.

    If the ``sizes`` of the dims are given, the index is checked against them
    as torch checks it: too many indices, ints out of range and masks of
    another shape raise the ``IndexError`` that torch raises. Index tensors
    are not read, so the values out of range that they may hold are not found.

    Returns ``(dims, advanced, position, rest)``:

    * ``dims`` describes the dims that the slices and ``None`` give, in order,
      as ``(input_dim, element)``: ``element`` is the slice of ``input_dim``,
      and ``input_dim`` and ``element`` are ``None`` for a dim that ``None``
      adds.
    * ``advanced`` has a ``(kind, element, input_dim, num_dims)`` for each
      advanced index, which uses the ``num_dims`` dims from ``input_dim``.
    * ``position`` is where the block of the advanced dims goes in ``dims``.
    * The input dims from ``rest`` on are not indexed, and follow ``dims``.
    """
    if not isinstance(index, tuple):
        index = (index,)
    given = index
    try:
        index = _expand_ellipsis(index, ndim)
    except RuntimeError:
        # too many indices for the dims, as torch says
        if (
            sizes is not None
            and sum(
                _num_indexed_dims(element)
                for element in given
                if element is not Ellipsis
            )
            > ndim
        ):
            _raise_index_error(
                sizes, given, f"too many indices for tensor of dimension {ndim}"
            )
        raise
    dims = []
    advanced = []
    position = None
    after_gap = separated = False
    dim = 0
    error = None
    for element in index:
        kind, num_dims, element = _read_element(element)
        if sizes is not None and error is None:
            # the conditions are checked here, and the message is only built
            # for an element that fails them
            if kind == _INT:
                # a ragged dim of a lazy stack has the size -1: its members
                # check the int
                if isinstance(element, (int, np.integer)) and not (
                    dim < ndim
                    and (sizes[dim] == -1 or -sizes[dim] <= element < sizes[dim])
                ):
                    error = _element_error(kind, element, dim, num_dims, sizes)
            elif kind == _MASK and element.shape != sizes[dim : dim + num_dims]:
                error = _element_error(kind, element, dim, num_dims, sizes)
        if kind == _INT:
            dim += 1
        elif kind == _SLICE:
            dims.append((dim, element))
            dim += 1
            after_gap = position is not None
        elif kind == _NONE:
            dims.append((None, None))
            after_gap = position is not None
        else:
            if position is None:
                position = len(dims)
            elif after_gap:
                separated = True
            advanced.append((kind, element, dim, num_dims))
            dim += num_dims
    if separated:
        position = 0
    if sizes is not None:
        # torch counts the indexed dims first
        if dim > ndim:
            error = f"too many indices for tensor of dimension {ndim}"
        if error is not None:
            _raise_index_error(sizes, given, error)
    return dims, advanced, position, dim


def _element_error(kind, element, dim, num_dims, sizes):
    """The error that torch finds in an element of an index that uses the dims from ``dim`` on, or ``None``."""
    if kind == _INT and isinstance(element, (int, np.integer)):
        if dim < len(sizes) and not -sizes[dim] <= element < sizes[dim]:
            return (
                f"index {element} is out of bounds for dimension {dim} with size "
                f"{sizes[dim]}"
            )
    elif kind == _MASK and element.shape != sizes[dim : dim + num_dims]:
        for i, (size, expected) in enumerate(zip(element.shape, sizes[dim:])):
            if size != expected:
                return (
                    f"The shape of the mask {list(element.shape)} at index {i} does "
                    f"not match the shape of the indexed tensor {list(sizes)} at "
                    f"index {dim + i}"
                )
    return None


def _raise_index_error(sizes, index, message):
    """Raise the ``IndexError`` that torch raises for ``index`` on a tensor of shape ``sizes``.

    Torch writes its message from the part of the tensor that it has indexed
    when it finds the error, so ``index`` is read on a tensor of that shape,
    which a single expanded element backs. ``message`` is used if that tensor
    does not give an ``IndexError``, which happens with index tensors on
    another device than the CPU.
    """
    try:
        torch.zeros(()).expand(sizes)[index]
    except IndexError:
        raise
    except RuntimeError:
        pass
    raise IndexError(message)


def _check_index_values(sizes, index):
    """Raise the ``IndexError`` that torch raises for ``index`` on a tensor of shape ``sizes``, if any.

    :func:`_getitem_batch_size` does not read the values of index tensors,
    lists and ranges, and accepts a float. Indexing a tensor of the batch
    shape finds them, so a tensordict that holds no tensor to index calls
    this. Index tensors on another device than the CPU are not checked.
    """
    try:
        torch.zeros(()).expand(sizes)[index]
    except RuntimeError:
        pass


def _getitem_batch_size(batch_size, index):
    """Given an input shape and an index, returns the size of the resulting indexed tensor.

    This function is aimed to be used when indexing is an
    expensive operation.

    Args:
        shape (torch.Size): Input shape
        items (index): Index of the hypothetical tensor

    Returns:
        Size of the resulting object (tensor or tensordict)

    Examples:
        >>> idx = (None, ..., None)
        >>> torch.zeros(4, 3, 2, 1)[idx].shape
        torch.Size([1, 4, 3, 2, 1, 1])
        >>> _getitem_batch_size([4, 3, 2, 1], idx)
        torch.Size([1, 4, 3, 2, 1, 1])
    """
    if not isinstance(index, tuple):
        if isinstance(index, int) and not isinstance(index, bool):
            if not batch_size or not -batch_size[0] <= index < batch_size[0]:
                _read_index(index, len(batch_size), batch_size)
            return batch_size[1:]
        if isinstance(index, slice) and index == slice(None):
            return batch_size
    elif index != ():
        first = type(index[0])
        if first is int and type(index[-1]) is int and len(index) <= len(batch_size):
            # A tuple of ints in range removes the dims that it indexes. Its
            # first and last elements are read first, so that the other tuples,
            # such as (int, slice) or the (tensor,) of td[tensor], skip the loop.
            for size, element in zip(batch_size, index):
                if type(element) is not int or not -size <= element < size:
                    break
            else:
                return torch.Size(batch_size[len(index) :])
        elif first is slice and len(index) == 1 and batch_size:
            # td[a:b], which __getitem__ passes as (slice,): _read_index reads
            # it as one slice of the first dim
            return torch.Size([_slice_length(index[0], batch_size[0]), *batch_size[1:]])
    dims, advanced, position, rest = _read_index(index, len(batch_size), batch_size)
    out = [
        1 if dim is None else _slice_length(element, batch_size[dim])
        for dim, element in dims
    ]
    out.extend(batch_size[rest:])
    if advanced:
        shapes = [_advanced_shape(kind, element) for kind, element, _, _ in advanced]
        if len(shapes) == 1:
            shape = shapes[0]
        else:
            try:
                shape = torch.broadcast_shapes(*shapes)
            except RuntimeError:
                _raise_index_error(
                    batch_size,
                    index,
                    "shape mismatch: indexing tensors could not be broadcast "
                    f"together with shapes {', '.join(str(list(s)) for s in shapes)}",
                )
        out[position:position] = shape
    return torch.Size(out)


def _ragged_getitem_batch_size(batch_size, index):
    """Like :func:`_getitem_batch_size`, for a batch size with ragged dims, of size ``-1``.

    A slice of a ragged dim gives a dim of size ``-1``: each member of the
    stack has its own length there.
    """
    dims, advanced, position, rest = _read_index(index, len(batch_size), batch_size)
    out = [
        1
        if dim is None
        else -1
        if batch_size[dim] == -1
        else _slice_length(element, batch_size[dim])
        for dim, element in dims
    ]
    out.extend(batch_size[rest:])
    if advanced:
        shapes = [_advanced_shape(kind, element) for kind, element, _, _ in advanced]
        try:
            shape = torch.broadcast_shapes(*shapes)
        except RuntimeError:
            _raise_index_error(
                batch_size,
                index,
                "shape mismatch: indexing tensors could not be broadcast "
                f"together with shapes {', '.join(str(list(s)) for s in shapes)}",
            )
        out[position:position] = shape
    return torch.Size(out)


def _slices_ragged_dim(batch_size, index):
    """Whether ``index``, made of ints and slices only, slices a ragged dim of ``batch_size``, of size ``-1``.

    For such an index, :func:`_getitem_batch_size` raises ``ValueError`` in
    eager mode, from ``slice.indices``. Under Dynamo, :func:`_slice_length`
    gives the slice the length 0 instead.
    """
    if not isinstance(index, tuple):
        if not isinstance(index, slice) or index == slice(None):
            # _getitem_batch_size returns the batch size of slice(None)
            return False
        index = (index,)
    return all(type(element) in (int, slice) for element in index) and any(
        type(element) is slice and size == -1
        for element, size in zip(index, batch_size)
    )


def _mask_to_indices(index, batch_size, device):
    """Turn the index ``(mask,)`` of ``td[mask]`` into the indices of the mask.

    A boolean mask is read (``nonzero``) once for the batch size and once per
    leaf it indexes, and each read is a device sync on CUDA: this reads it
    once. A CPU mask is kept unless ``device``, the device of the tensordict, is
    the CPU: CUDA leaves read a CPU mask without a sync, but not CPU indices.
    The caller checks that ``index`` is a 1-tuple holding a plain boolean
    ``torch.Tensor``, so that other indices pay nothing for this. A mask that
    does not match the leading batch dims, or a meta mask, is returned as it
    is, so that indexing raises the same errors.
    """
    mask = index[0]
    if mask.is_cpu:
        if device is None or device.type != "cpu":
            return index
    elif mask.is_meta:
        return index
    if not mask.ndim or mask.shape != batch_size[: mask.ndim]:
        return index
    if mask.ndim == 1:
        return (mask.nonzero().squeeze(-1),)
    return mask.nonzero(as_tuple=True)


# The shortest list of ints that td[list] turns into an index tensor. Building
# the tensor has a fixed cost (about 3.5 us with a CUDA build of torch, 0.4 us
# with a CPU build), which a shorter list does not always earn back when two
# or three leaves read it.
_LIST_INDEX_MIN_LEN = 64


def _list_to_indices(lst):
    """Turn the list ``lst`` of ``td[lst]`` into the index tensor that torch makes of it, or return ``None``.

    Torch reads a list of ints in an index as an int64 index tensor, and builds
    that tensor once per leaf it indexes: this builds it once. The caller
    checks that ``lst`` is a ``list`` of at least ``_LIST_INDEX_MIN_LEN``
    elements that starts with an ``int`` and that the first two entries are
    tensors on the CPU, so that the other calls pay next to nothing for this.
    Returns ``None``, and the leaves then take the list, when ``lst`` holds
    anything but plain ints (torch reads a bool, a nested list or a tensor in
    a list otherwise), when an int does not fit int64, so that indexing raises
    the same error, and under ``torch.jit.trace``, where ``torch.tensor``
    warns and the traced graph would change.
    """
    if _is_jit_tracing() or set(map(type, lst)) != {int}:
        return None
    try:
        # on the CPU, as the index torch makes, whatever the default device
        return torch.tensor(lst, device="cpu")
    except (ValueError, RuntimeError, OverflowError):
        return None


def _getitem_names(names, index):
    """Return the dim names that indexing a tensor with dim names ``names`` with ``index`` gives.

    A dim of the result keeps the name of the input dim that it comes from,
    if it comes from exactly one: the dim of a slice or a kept dim, or a dim of
    the advanced block along which only advanced indices that use the same
    single input dim vary. The other dims are unnamed: the dims that ``None``
    adds, and the advanced dims that come from several input dims, such as
    the dim of an N-D mask or of advanced indices that broadcast together.
    Names are unique, so an N-D index of one input dim names at most one dim
    of the block after it: the only one along which it varies.
    """
    dims, advanced, position, rest = _read_index(index, len(names))
    out = [None if dim is None else names[dim] for dim, _ in dims]
    out.extend(names[rest:])
    if advanced:
        out[position:position] = _block_names(names, advanced)
    return out


def _block_names(names, advanced):
    """Return the names of the dims of the advanced block, see :func:`_getitem_names`."""
    shapes = []
    for kind, element, first, num_dims in advanced:
        if kind == _BOOL:
            # a scalar bool uses no dim
            continue
        if kind == _MASK:
            # the number of selected elements, unknown without reading the mask
            shape = (None,)
        elif isinstance(element, (list, range)):
            shape = (len(element),)
        else:
            shape = tuple(element.shape)
        shapes.append((shape, range(first, first + num_dims)))
    ndim = max(_advanced_ndim(kind, element) for kind, element, _, _ in advanced)
    out = []
    for dim in range(-ndim, 0):
        # the input dims of the advanced indices that vary along this dim of
        # the block, or of all those that have it if none varies along it
        having = [(shape[dim], used) for shape, used in shapes if len(shape) >= -dim]
        varying = [used for size, used in having if size != 1]
        sources = set().union(*(varying or [used for _, used in having]))
        name = names[sources.pop()] if len(sources) == 1 else None
        out.append((name, bool(varying)))
    # a name that several dims of the block would take stays only on the one
    # along which its index varies, if there is exactly one
    return [
        name
        if name is None
        or [other for other, _ in out].count(name) == 1
        or (varies and [v for other, v in out if other == name].count(True) == 1)
        else None
        for name, varies in out
    ]


def _advanced_shape(kind, element):
    """The shape that an advanced index contributes to the advanced block."""
    if kind == _MASK:
        if is_compiling():
            # Each leaf counts the mask with nonzero, whose size fake tensors
            # cache on the mask: counting it the same way gives the batch size
            # and the leaves one symbol, where sum() would give another
            return (element.nonzero().shape[0],)
        return (int(element.sum()),)
    if kind == _BOOL:
        return (int(element),)
    if isinstance(element, (list, range)):
        return (len(element),)
    return element.shape


def _advanced_ndim(kind, element):
    """The number of dims that an advanced index contributes to the advanced block."""
    if kind in (_MASK, _BOOL) or isinstance(element, (list, range)):
        return 1
    return element.ndim


def _slice_length(index: slice, size: int) -> int:
    """The length of ``range(size)[index]``.

    ``slice.indices`` turns the bounds and ``size`` into ints, which fixes them
    under torch.compile, and the Dynamo of torch 2.11 and 2.12 does not trace
    it: a formula takes its place there, which keeps ``SymInt`` bounds
    symbolic.
    """
    if not is_dynamo_compiling():
        return len(range(*index.indices(size)))
    start, stop, step = index.start, index.stop, index.step
    if step is None:
        step = 1
    # slice.indices clips the bounds to [0, size] for a positive step, and to
    # [-1, size - 1] for a negative one
    lower, upper = (0, size) if step > 0 else (-1, size - 1)
    if start is None:
        start = lower if step > 0 else upper
    elif start < 0:
        start = start + size
    if stop is None:
        stop = upper if step > 0 else lower
    elif stop < 0:
        stop = stop + size
    # Builtin min and max: Dynamo calls torch.sym_min and torch.sym_max for
    # SymInts, and the Dynamo of torch 2.11 fails on torch.sym_max of two ints.
    start = min(max(start, lower), upper)
    stop = min(max(stop, lower), upper)
    if step < 0:
        start, stop, step = stop, start, -step
    return (max(stop - start, 0) + step - 1) // step
