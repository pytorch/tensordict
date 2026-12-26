# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import bisect
import functools
import math
import numbers
import operator
import os
import re
import textwrap
import warnings
import weakref
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from copy import copy, deepcopy
from itertools import islice, repeat, zip_longest
from pathlib import Path
from textwrap import indent
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    NamedTuple,
    overload,
    Sequence,
    Tuple,
    Type,
    TYPE_CHECKING,
)

import numpy as np
import tensordict.base as _td_base
import torch
from tensordict._archive import _td_method
from tensordict._deprecation import deprecated, warn_deprecated
from tensordict._indexing import (
    _advanced_ndim,
    _BOOL,
    _expand_ellipsis,
    _getitem_batch_size,
    _getitem_names,
    _INDEX,
    _INT,
    _MASK,
    _NONE,
    _ragged_getitem_batch_size,
    _read_element,
    _SLICE,
    _slices_ragged_dim,
)
from tensordict._td import (
    _nested_copies,
    _NO_PACKED_MEMBERS,
    _SubTensorDict,
    _TensorDictKeysView,
    TensorDict,
)
from tensordict._td_memmap import (
    _format_metadata,
    _LOAD_COMPLETED_SAVE,
    _TOP_LEVEL_SAVE,
)
from tensordict._tensorcollection import TensorCollection
from tensordict._unbatched import _unbatched_with_batch_size
from tensordict.base import (
    _copy_leaves,
    _default_is_leaf,
    _empty_misfit,
    _has_lazy_stack,
    _has_packed,
    _is_leaf_nontensor,
    _is_leaf_written,
    _is_nested_td,
    _is_packed,
    _is_tensor_collection,
    _keep,
    _KeyThroughLeafError,
    _load_metadata,
    _NESTED_TENSORS_AS_LISTS,
    _NESTED_TENSORS_AS_LISTS_NONTENSOR,
    _NestedReadsCopies,
    _on_copies,
    _packed_above,
    _READ_ONLY_CALL,
    _register_tensor_class,
    _rename_entries,
    _SELF_NESTING_ERROR,
    _SET_AT_CAST_TYPES,
    _set_at_each_key,
    _set_lazy_stack_type,
    _SET_MEMBERS_CALL,
    _SetMissingEntryError,
    _unwrap,
    _UPDATE_MEMBERS_CALL,
    _warn_names_length,
    _warn_read_only,
    _warn_set_at_cast,
    _warn_stack_dim_name_taken,
    _write_back_members,
    _Written,
    CompatibleType,
    is_tensor_collection,
    NO_DEFAULT,
    T,
    TensorDictBase,
)
from tensordict.memmap import _is_view, MemoryMappedTensor
from tensordict.persistent import PersistentTensorDict
from tensordict.utils import (
    _add_batch_dim,
    _as_context_manager,
    _assume_constant_result,
    _cache_while_locked,
    _canonicalize_tensor,
    _cast_scalar,
    _check_is_flatten,
    _check_is_unflatten,
    _convert_list_to_stack,
    _disable_compile,
    _encode_key_for_filesystem,
    _erase_cache_first,
    _GENERIC_NESTED_ERR,
    _has_minus_one,
    _infer_size_impl,
    _is_non_tensor,
    _is_tensorclass,
    _is_unbatched,
    _KEY_ERROR,
    _lock_blocked,
    _maybe_correct_neg_dim,
    _parse_to,
    _pass_through,
    _positional_non_blocking,
    _recursive_unbind_list,
    _remove_batch_dim,
    _REPR_OPTIONS,
    _shape,
    _SKIP_TENSORCLASS_POST_INIT,
    _td_fields,
    _unravel_key_to_tuple,
    _user_stacklevel,
    _warn_dim_past_batch_dims,
    _warn_lazy_shape_args,
    _warn_nested_key_in_flat_keys,
    _zip_strict,
    DeviceType,
    expand_right,
    ftdim,
    IndexType,
    is_non_tensor,
    is_tensorclass,
    list_to_stack,
    NestedKey,
)
from torch import Tensor
from torch.compiler import is_compiling, is_dynamo_compiling
from torch.nn.utils.rnn import pad_sequence

if TYPE_CHECKING:
    from typing_extensions import Self
else:
    Self = Any


def _first_entry_class(td: TensorDictBase, key: NestedKey) -> type:
    # PersistentTensorDict.entry_class reads the file's structure, not the
    # dataset (#3203)
    if type(td) is PersistentTensorDict:
        try:
            return td.entry_class(key)
        except KeyError:
            pass
    return type(td.get(key))


class _LazyStackedTensorDictKeysView(_TensorDictKeysView):
    tensordict: LazyStackedTensorDict

    def __len__(self) -> int:
        if self.include_nested or self.leaves_only:
            return super().__len__()
        return len(self._keys())

    def _keys(self) -> list[str]:
        result = self.tensordict._key_list()
        if self.is_leaf in (
            _NESTED_TENSORS_AS_LISTS,
            _NESTED_TENSORS_AS_LISTS_NONTENSOR,
        ):
            return [
                (key, str(i))
                for key in result
                for i in range(len(self.tensordict.tensordicts))
            ]
        return result

    def _entry_class(self, key: NestedKey) -> type:
        # entry_class() reads every member for non-tensor and tensorclass
        # entries. The default is_leaf rejects every tensor collection, so with
        # it the entry of the first member decides.
        try:
            if self.is_leaf is _default_is_leaf:
                data_type = _first_entry_class(self.tensordict.tensordicts[0], key)
                if _is_tensor_collection(data_type):
                    return LazyStackedTensorDict
                return data_type
            return self.tensordict.entry_class(key)
        except RuntimeError as err:
            # a stack in the first member does not read its Packed entries
            packed = str(err) == _NO_PACKED_MEMBERS
            if not packed and not str(err).startswith(_STACK_ERROR):
                raise
            # Both read the class with get(), which cannot stack the leaves of
            # a lazy stack on the path of the key when their shapes differ.
            # The first leaf then gives the class, as it does when the nested
            # keys are listed and in a one-level lazy stack (#3580). Any other
            # key keeps the stack error.
            td = self.tensordict
            for subkey in _unravel_key_to_tuple(key):
                while isinstance(td := _unwrap(td), LazyStackedTensorDict):
                    td = td.tensordicts[0]
                if not _is_tensor_collection(type(td)):
                    # the key goes through a leaf
                    raise
                td = td._get_str(subkey, None)
            if td is None or not packed and _is_tensor_collection(type(td)):
                # not a leaf
                raise
            return type(td)

    def _iter_leaves(self) -> Iterator[str]:
        for key in self._keys():
            if self.is_leaf(self._entry_class(key)):
                yield key

    def __contains__(self, item):
        item = _unravel_key_to_tuple(item)
        if item[0] in self.tensordict._key_list():
            if self.leaves_only:
                if len(item) == 1:
                    return self.is_leaf(self._entry_class(item[0]))
                # keys(include_nested=False) has no nested key
                if not self.include_nested:
                    return False
                # As in iteration: every member has the key, its path does not
                # go through a tensor or non-tensor data, and is_leaf tests the
                # class of the full key
                for tensordict in self.tensordict.tensordicts:
                    sub = tensordict
                    for i, key in enumerate(item[:-1]):
                        try:
                            sub = sub._get_str(key, None)
                        except NotImplementedError:
                            # a stack does not read the Packed entries of its
                            # members, but lists their keys
                            if item[i:] not in sub.keys(True, True, self.is_leaf):
                                return False
                            break
                        if not _is_tensor_collection(type(sub)) or is_non_tensor(sub):
                            return False
                    else:
                        if item[-1] not in sub.keys():
                            return False
                return self.is_leaf(self._entry_class(item))
            has_first_key = True
        else:
            has_first_key = False
        if not has_first_key or len(item) == 1:
            return has_first_key
        # otherwise take the long way
        for tensordict in self.tensordict.tensordicts:
            try:
                sub, subitem = tensordict._get_str(item[0], None), item[1:]
            except NotImplementedError:
                # a member that is a stack: see above
                sub, subitem = tensordict, item
            # As in TensorDict, a nested key that goes through a tensor is absent
            if not _is_tensor_collection(type(sub)):
                return False
            if subitem not in sub.keys(self.include_nested, self.leaves_only):
                return False
        if not self.include_nested:
            _warn_nested_key_in_flat_keys(item, self.tensordict)
        return True

    def __repr__(self):
        return f"{type(self).__name__}({tuple(self)})"

    def _iter(self) -> Iterator[str | tuple[str, ...]]:
        if self.include_nested and not is_compiling():
            return self._iter_nested()
        return super()._iter()

    def _iter_nested(self) -> Iterator[str | tuple[str, ...]]:
        # A generator, so that _iter_helper() reads the members when the
        # iteration starts
        yield from self._iter_helper(self.tensordict)

    def _iter_helper(
        self, tensordict: T, prefix: tuple | None = None
    ) -> Iterator[str | tuple[str, ...]]:
        # Yields the keys that _TensorDictKeysView._iter_helper() yields. For a
        # lazy stack of TensorDict instances, it reads the entries of the
        # members instead of building the lazy stack of every sub-tensordict,
        # which is most of the cost of listing nested keys.
        if is_compiling():
            return super()._iter_helper(tensordict, prefix)
        if (
            type(tensordict) is LazyStackedTensorDict
            # _key_list() and _get_str() cache their results while locked
            and not tensordict.is_locked
            and tensordict._hook_out is None
            and tensordict._hook_in is None
            and not tensordict._is_vmapped
            and tensordict.stack_dim >= 0
            and all(type(td) is TensorDict for td in tensordict.tensordicts)
        ):
            return self._iter_members(tensordict, (), tensordict.tensordicts, prefix)
        if (
            type(tensordict) is LazyStackedTensorDict
            and tensordict._hook_out is None
            and tensordict._hook_in is None
            and not tensordict._is_vmapped
            and tensordict.stack_dim >= 0
            and all(type(td) is PersistentTensorDict for td in tensordict.tensordicts)
        ):
            return self._iter_persistent(tensordict, prefix)
        view = _TensorDictKeysView(
            self.tensordict, self.include_nested, self.leaves_only, self.is_leaf
        )
        return view._iter_helper(tensordict, prefix)

    # The generic walk reads each HDF5 dataset to learn its type (#3203)
    def _iter_persistent(self, tensordict, prefix):
        for key in tensordict._key_list():
            try:
                classes = [td.entry_class(key) for td in tensordict.tensordicts]
            except KeyError:
                classes = None
            if classes is not None and all(cls is Tensor for cls in classes):
                if not self.leaves_only or self.is_leaf(Tensor):
                    yield key if prefix is None else prefix + (key,)
            else:
                value = tensordict._maybe_get_list(key)
                if value is not None:
                    yield from self._iter_entry(key, value, prefix)

    def _iter_members(
        self,
        root: LazyStackedTensorDict,
        chain: tuple[list[TensorDict], ...],
        tensordicts: list[TensorDict],
        prefix: tuple | None,
    ) -> Iterator[str | tuple[str, ...]]:
        # tensordicts are the members of the lazy stack that root._get_str()
        # returns along prefix, or of root if chain is empty. chain holds the
        # members of each lazy stack from root to this one, see _stack_chain.
        leaves_only = self.leaves_only
        is_leaf = self.is_leaf
        keys = _shared_keys(tensordicts) if chain else root._key_list()
        for key in keys:
            values = [td._tensordict.get(key) for td in tensordicts]
            # As in _maybe_get_list(), the first entry that is missing or a
            # tensor collection decides.
            for value in values:
                if type(value) is not Tensor and (
                    value is None or _is_tensor_collection(type(value))
                ):
                    break
            else:
                # _maybe_get_list() returns the list of entries
                cls = type(values[0])
                if cls is list:
                    yield from self._iter_entry(key, values, prefix)
                elif not leaves_only or is_leaf(cls):
                    yield key if prefix is None else prefix + (key,)
                continue
            if value is None:
                # _maybe_get_list() returns None
                continue
            full_key = (key,) if prefix is None else prefix + (key,)
            td0 = values[0]
            if (
                type(td0) is TensorDict
                and root.stack_dim <= len(td0.batch_size)
                and all(
                    type(td) is TensorDict
                    and td.device == td0.device
                    and len(td.batch_size) == len(td0.batch_size)
                    for td in values[1:]
                )
            ):
                # _get_str() would return a lazy stack of values without
                # raising (see _reset_batch_size), and _iter_helper() would
                # recurse into it
                yield from self._iter_members(root, chain + (values,), values, full_key)
                if not leaves_only or is_leaf(LazyStackedTensorDict):
                    yield key if prefix is None else full_key
            elif _is_packed(type(td0)):
                # the stack does not read it: the first member gives the keys
                yield from self._iter_entry(key, td0, prefix)
            else:
                value = _stack_chain(root, chain)._get_str(key, NO_DEFAULT)
                yield from self._iter_entry(key, value, prefix)

    def _iter_entry(
        self, key: str, value: Any, prefix: tuple | None
    ) -> Iterator[str | tuple[str, ...]]:
        # The loop body of _TensorDictKeysView._iter_helper, for one entry
        leaves_only = self.leaves_only
        is_leaf = self.is_leaf
        cls = type(value)
        if cls is Tensor:
            if not leaves_only or is_leaf is _default_is_leaf or is_leaf(cls):
                yield key if prefix is None else prefix + (key,)
            return
        full_key = (key,) if prefix is None else prefix + (key,)
        while cls is list:
            value = value[0]
            cls = type(value)
        if _is_tensor_collection(cls):
            if not _pass_through(value):
                yield from self._iter_helper(value, prefix=full_key)
        if not leaves_only or is_leaf(cls):
            yield key if prefix is None else full_key


@_assume_constant_result
def _promote_dtypes(dtypes: tuple[torch.dtype, ...]) -> torch.dtype | None:
    # torch.compile takes the result as a constant and does not trace the try
    try:
        return functools.reduce(torch.promote_types, dtypes)
    except RuntimeError:
        return None


def _padded_dtype(
    tensors: list[Tensor], padding_value: float | int | bool
) -> torch.dtype | None:
    # #3466: the dtype torch.stack gives, if torch can promote the dtypes and
    # the padding value is a real number in its range; otherwise None. Tensors
    # of other ndims or on other devices get None too, and keep the result or
    # error of the cast to the first dtype.
    ndim = tensors[0].ndim
    device = tensors[0].device
    if any(t.ndim != ndim or t.device != device for t in tensors):
        return None
    dtype = _promote_dtypes(tuple(t.dtype for t in tensors))
    if dtype is None or not isinstance(padding_value, (bool, int, float)):
        return None
    if dtype.is_floating_point or dtype.is_complex:
        if torch.finfo(dtype).max < abs(padding_value) < math.inf:
            return None
    else:
        info = torch.iinfo(dtype)
        # pad_sequence and F.pad take the padding value as a double
        if not info.min <= padding_value <= info.max or float(padding_value) > info.max:
            return None
    return dtype


def _pad_tensors(
    tensors: list[Tensor], padding_value: float | int | bool, padding_side: str
) -> Tensor:
    dtype = tensors[0].dtype
    mixed = False
    for t in tensors:
        if t.dtype is not dtype:
            mixed = True
            break
    if mixed:
        promoted = _padded_dtype(tensors, padding_value)
        if promoted is not None:
            dtype = promoted
            tensors = [t.to(dtype) for t in tensors]
    ndim = tensors[0].ndim
    trailing = tensors[0].shape[1:]
    # pad_sequence pads only dim 0: it copies every tensor into an output
    # shaped like the first one, which broadcasts the other dims where they
    # have size 1. Tensors of one ndim and dtype whose other dims differ skip
    # it; mixed dtypes that _padded_dtype cannot promote keep its cast to the
    # first dtype. The shape check comes first, so that tensors with equal
    # trailing dims pay one pass only; it reads the ndim first, as
    # pad_sequence reports tensors of other ndims.
    if not (
        ndim > 1
        and any(t.ndim != ndim or t.shape[1:] != trailing for t in tensors)
        and all(t.ndim == ndim and t.dtype == dtype for t in tensors)
    ):
        try:
            return pad_sequence(
                tensors,
                padding_value=padding_value,
                padding_side=padding_side,
                batch_first=True,
            )
        except RuntimeError:
            # pad_sequence needs the other dims to match or to broadcast. A
            # lazy stack of lazy stacks gets here with tensors that the inner
            # stacks have padded, or members can be ragged after dim 0: pad
            # every other dim to its largest size, then pad dim 0 as before.
            if ndim < 2 or any(t.ndim != ndim for t in tensors):
                raise
    max_shape = [max(sizes) for sizes in zip(*(t.shape[1:] for t in tensors))]
    padded = []
    for t in tensors:
        pad = []
        for size, max_size in zip(reversed(t.shape[1:]), reversed(max_shape)):
            pad += (
                [0, max_size - size]
                if padding_side == "right"
                else [max_size - size, 0]
            )
        padded.append(torch.nn.functional.pad(t, pad, value=padding_value))
    return pad_sequence(
        padded,
        padding_value=padding_value,
        padding_side=padding_side,
        batch_first=True,
    )


def _as_nested_tensor(tensors: list[Tensor], layout: torch.layout | None) -> Tensor:
    if layout is None:
        layout = torch.jagged
    try:
        return torch.nested.as_nested_tensor(tensors, layout=layout)
    except (RuntimeError, NotImplementedError) as err:
        if not any(t.is_nested for t in tensors):
            raise
        raise ValueError(
            "Cannot build a nested tensor from entries that are nested tensors "
            "themselves, as the inner stacks of a lazy stack of lazy stacks "
            "return: a nested tensor has a single nested level. Flatten the "
            "lazy stack with view(-1) first, or use as_padded_tensor=True."
        ) from err


def _shared_keys(tensordicts: list[TensorDict]) -> list[str]:
    # LazyStackedTensorDict._key_list() for members that are TensorDict
    # instances: the keys that every member has, in the order of the first one
    first = tensordicts[0]._tensordict.keys()
    for td in tensordicts[1:]:
        if td._tensordict.keys() != first:
            shared = set(first).intersection(
                *(td._tensordict.keys() for td in tensordicts[1:])
            )
            return [key for key in first if key in shared]
    return list(first)


def _nested_leaves(
    tensordicts: list, key: tuple, stack_dim: int, stack_dim_name: str | None
) -> list[Tensor] | None:
    # The leaves at key (two parts or more) of members that are TensorDict
    # instances down to a plain tensor, for _get_tuple to stack. None when the
    # general path, which builds a lazy stack of the sub-tensordicts at each
    # level, could give another result: another type at some level, or
    # sub-tensordicts that such a stack rejects (devices or numbers of batch
    # dims that differ, fewer batch dims than stack_dim) or warns about (names,
    # when the stack dim has a name).
    if not tensordicts or stack_dim < 0 or type(tensordicts[0]) is not TensorDict:
        # a negative stack_dim (from_dict keeps one outside the batch dims)
        # is normalized per sub-tensordict by the general path
        return None
    rest = key[1:]
    # member 0's sub-tensordicts, which the other members' are compared with
    value = tensordicts[0]._tensordict.get(key[0])
    subs = []
    for subkey in rest:
        if (
            type(value) is not TensorDict
            or len(value._batch_size) < stack_dim
            or (stack_dim_name is not None and value._td_dim_names is not None)
        ):
            return None
        subs.append(value)
        value = value._tensordict.get(subkey)
    if type(value) is not Tensor:
        return None
    leaves = [value]
    for td in islice(tensordicts, 1, None):
        if type(td) is not TensorDict:
            return None
        value = td._tensordict.get(key[0])
        for subkey, sub in zip(rest, subs):
            if (
                type(value) is not TensorDict
                or value._device != sub._device
                or len(value._batch_size) != len(sub._batch_size)
            ):
                return None
            value = value._tensordict.get(subkey)
        if type(value) is not Tensor:
            return None
        leaves.append(value)
    return leaves


def _is_grad_leaf(tensor: Tensor) -> bool:
    return tensor.requires_grad and tensor.is_leaf


def _copy_fails(dest: Tensor, source: Tensor) -> bool:
    if dest.shape == source.shape:
        return False
    try:
        return torch.broadcast_shapes(dest.shape, source.shape) != dest.shape
    except RuntimeError:
        return True


def _raise_if_missing(name, source, dest) -> None:
    if source is not None and dest is None:
        raise KeyError(f"The key {name} was not found in the dest tensordict.")


def _update_members(pairs, kwargs: dict) -> None:
    """Updates each member ``dest`` of a lazy stack with its ``source``, for each ``(dest, source)`` of ``pairs``.

    The members warn once in all that update writes an entry whole (#3360).
    """
    if kwargs["keys_to_update"] is None or is_dynamo_compiling():
        for dest, source in pairs:
            dest.update(source, **kwargs)
        return
    # a nested stack keeps the state of the outer one
    warned = getattr(_UPDATE_MEMBERS_CALL, "warned", None)
    if warned is None:
        _UPDATE_MEMBERS_CALL.warned = False
    try:
        for dest, source in pairs:
            dest.update(source, **kwargs)
    finally:
        if warned is None:
            _UPDATE_MEMBERS_CALL.warned = None


def _raise_if_update_fails(
    members: list[TensorDictBase],
    pieces: Sequence[TensorDictBase],
    plans: list,
    dests: list[Tensor],
    sources: list[Tensor],
    ends: list[int],
    non_blocking: bool,
    start: int = 0,
) -> None:
    """Raises the error that ``update_`` raises when it updates the ``members`` one at a time, before any member is written (#2776).

    ``dests`` and ``sources`` are the leaves that the ``plans`` pair, those
    of member ``i`` ending at ``ends[i]``. A member without a plan is
    written by its own ``update_``, before the planned ones are copied.
    ``torch._foreach_copy_`` checks the leaves that require grad before it
    copies, but the shapes only at each copy, after the copies before it.
    The shapes of the pairs before ``start`` are left to that copy.
    """
    grad = torch.is_grad_enabled()
    if [dest.shape for dest in dests[start:]] == [
        source.shape for source in sources[start:]
    ] and (not grad or None not in plans or not any(map(_is_grad_leaf, dests))):
        return
    first = next(
        (
            i
            for i, (dest, source) in enumerate(zip(dests, sources))
            if (grad and _is_grad_leaf(dest)) or _copy_fails(dest, source)
        ),
        None,
    )
    if first is None:
        return
    member = bisect.bisect_right(ends, first)
    # a member before it without a plan raises first where it lacks a key
    for td, piece, plan in zip(members[:member], pieces, plans):
        if (
            plan is None
            and type(td).update_ is TensorDictBase.update_
            and type(td)._update_ is TensorDictBase._update_
        ):
            piece._apply_nest(
                _raise_if_missing,
                td,
                nested_keys=True,
                default=None,
                filter_empty=True,
                named=True,
                is_leaf=_is_leaf_written,
            )
    # the copy of a member raises first at a leaf that requires grad
    if grad:
        for i in range(first + 1, ends[member]):
            if _is_grad_leaf(dests[i]):
                first = i
                break
    # copy_ raises before it writes, with the error of update_
    dests[first].copy_(sources[first], non_blocking=non_blocking)


def _stack_chain(
    root: LazyStackedTensorDict, chain: tuple[list[TensorDict], ...]
) -> LazyStackedTensorDict:
    # The lazy stack that _get_str() returns at the end of chain, built from
    # the entries in chain, which _iter_members read as _get_str() would have.
    # root has no hooks and is not vmapped (see
    # _LazyStackedTensorDictKeysView._iter_helper), so _get_str() only
    # changes the batch size of what lazy_stack() returns.
    node = root
    for tensordicts in chain:
        nested = LazyStackedTensorDict.lazy_stack(
            tensordicts, node.stack_dim, stack_dim_name=node._td_dim_name
        )
        nested._batch_size = (
            node._batch_size + nested.batch_size[len(node._batch_size) :]
        )
        node = nested
    return node


# How an index reaches the members of a lazy stack, see
# LazyStackedTensorDict._split_index
_MEMBER = 0  # an int indexes the stack dim
_STACK = 1  # a slice indexes the stack dim
_GATHER = 2  # an advanced index indexes the stack dim

# The start of the error of a stack of tensors of different shapes. TorchRL
# matches it with re.match: keep it at the start of the message.
_STACK_ERROR = "Failed to stack tensors within a tensordict"


# Under vmap over the stack dim (#3594, #3621), the hooked copy that vmap runs
# on records its vmap level in ``_vmap_mark``, and so does every stack that its
# stack-building methods return (and that theirs return): such a stack has the
# members' unbatched leaves, so vmap would put the whole batch in each row. The
# level's exit raises for it (nn/functional_modules.py). The callers test
# is_dynamo_compiling() before they read the mark, so that compiled calls get no
# guard on it. The mark is copied only while a functorch level at least as deep
# as the mark is active (the vmap that set it, a transform inside it, or a later
# one at the same depth), and pickles leave it out, so that a copy made after
# that vmap returns is not marked.
def _copy_vmap_mark(src, out):
    if (
        out is not src
        and type(out) is LazyStackedTensorDict
        and not out._is_vmapped
        and not is_compiling()
    ):
        level = torch._C._functorch.maybe_current_level()
        if level is not None and level >= src._vmap_mark:
            out._vmap_mark = src._vmap_mark


def _entry_shapes(td: TensorCollection) -> dict[tuple[str, ...], torch.Size | None]:
    """Returns the shapes of the leaves of the dense copy of ``td`` by key, without stacking them.

    The shape is ``None`` where the members of a nested lazy stack have
    leaves of different shapes, which stacking them raises for. The keys that
    only some members have are left out, as the dense copy leaves them out.
    """
    td = _unwrap(td)
    if isinstance(td, LazyStackedTensorDict) and not td._is_non_tensor:
        if not td.tensordicts:
            return {}
        first, *others = [_entry_shapes(member) for member in td.tensordicts]
        stack_dim = td.stack_dim
        return {
            key: None
            if shape is None or any(other[key] != shape for other in others)
            else torch.Size(
                (*shape[:stack_dim], len(td.tensordicts), *shape[stack_dim:])
            )
            for key, shape in first.items()
            if all(key in other for other in others)
        }
    shapes = {}
    for key, value in td.items():
        if _is_tensor_collection(type(value)) and not _is_non_tensor(type(value)):
            for subkey, shape in _entry_shapes(value).items():
                shapes[(key, *subkey)] = shape
        else:
            shapes[(key,)] = value.shape
    return shapes


class _SplitIndex(NamedTuple):
    """An index of a lazy stack, read as indices of its members.

    See :meth:`LazyStackedTensorDict._split_index`.
    """

    kind: int
    # a (member, member_index, positions) for each member that the index reaches
    parts: list
    # _STACK: the output dim of the stack dim. _GATHER: the first output dim of
    # the advanced block
    dim: int = 0
    # _STACK: whether the members' results keep the stack dim, with size 1
    keepdim: bool = False
    # _GATHER: the shape of the advanced block, and whether the members' results
    # have it as one dim
    shape: torch.Size = torch.Size(())
    block: bool = False


def _whole_or_index(index: tuple) -> tuple | None:
    """``None`` if ``index`` keeps all of a tensordict, else ``index``."""
    # The bounds are tested one by one: the Dynamo of torch 2.11 and 2.12 fixes
    # the bounds of a slice that it compares with slice(None).
    if all(
        isinstance(element, slice)
        and element.start is None
        and element.stop is None
        and element.step is None
        for element in index
    ):
        return None
    return index


def _unravel(flat, shape):
    """The positions in ``shape`` of the flat positions ``flat``, as ``torch.unravel_index`` gives."""
    out = []
    for size in reversed(shape):
        out.append(flat % size)
        flat = flat // size
    return tuple(reversed(out))


def _stack_block(items: list, shape: torch.Size, dim: int, names: list):
    """Lazily stack ``items``, the elements of a block of shape ``shape`` in flat order, as the dims from ``dim`` on."""
    if len(shape) > 1:
        step = len(items) // shape[0]
        items = [
            _stack_block(items[i * step : (i + 1) * step], shape[1:], dim, names[1:])
            for i in range(shape[0])
        ]
    return LazyStackedTensorDict.lazy_stack(items, dim, stack_dim_name=names[0])


def _collect_memory(data, memory: set, exporting: bool = False) -> None:
    """Add to ``memory`` the memory that the tensor collection ``data`` reads and writes.

    That is the storage of each strided tensor, read through the members of
    lazy stacks, and the object itself for anything else (non-tensor data,
    other layouts and backends). Empty storages are left out.

    The fake tensors that ``torch.export`` traces have no address, but the views
    of one tensor share its storage object: ``exporting`` adds that object.
    """
    if isinstance(data, TensorDict):
        for value in data._tensordict.values():
            if isinstance(value, Tensor) and value.layout is torch.strided:
                if exporting:
                    # torch.vmap and torch.func wrap the tensor that has it
                    while torch._C._functorch.is_functorch_wrapped_tensor(value):
                        value = torch._C._functorch.get_unwrapped(value)
                    ptr = value.untyped_storage()._cdata
                else:
                    ptr = value.untyped_storage().data_ptr()
                if ptr:
                    memory.add(ptr)
            else:
                _collect_memory(value, memory, exporting)
    elif isinstance(data, LazyStackedTensorDict):
        for td in data.tensordicts:
            _collect_memory(td, memory, exporting)
    elif is_tensorclass(data) and not is_non_tensor(data):
        _collect_memory(data._tensordict, memory, exporting)
    elif _is_packed(type(data)):
        _collect_memory(data.rows, memory, exporting)
    else:
        memory.add(id(data))


def _is_plain_td(td) -> bool:
    """Whether ``td`` is an exact TensorDict at every depth, with only tensor leaves, so that ``_get_tuple`` returns the stored leaf."""
    return type(td) is TensorDict and all(
        isinstance(value, Tensor) or _is_plain_td(value) for value in td.values()
    )


def _is_plain_leaf(tensor) -> bool:
    """Whether ``tensor`` is a plain strided tensor that an in-place copy writes, or is read from, without raising."""
    if not (
        type(tensor) is Tensor
        and tensor.layout is torch.strided
        and not tensor.is_nested
        and not tensor.is_quantized
        and not tensor.is_inference()
        and not (tensor.requires_grad and torch.is_grad_enabled())
    ):
        return False
    # no expanded or internally overlapping dims
    extent = 1
    for stride, size in sorted(
        (stride, size)
        for stride, size in zip(tensor.stride(), tensor.shape)
        if size > 1
    ):
        if stride < extent:
            return False
        extent += stride * (size - 1)
    return True


def _broadcasts(shape: torch.Size, other_shape: torch.Size) -> bool:
    try:
        torch.broadcast_shapes(shape, other_shape)
    except RuntimeError:
        return False
    return True


def _where_split_differs(td: TensorDictBase, ndim: int) -> bool:
    """Whether lazy where with a tensor ``other`` of ``ndim`` dims differs from TensorDict.where.

    The lazy stack splits ``other`` along the stack dim. The pieces line up
    with the leaves as in TensorDict.where, which aligns ``other`` with each
    leaf from the right, only for the leaves with ``ndim`` dims.
    """
    if isinstance(td, LazyStackedTensorDict):
        # This runs on every lazy where with a tensor `other`. The leaves of a
        # member have one dim less than those of the stack.
        dims = {ndim - 1}
        for member in td.tensordicts:
            if type(member) is TensorDict:
                try:
                    # a member of tensors only, checked without a Python loop
                    if not dims.issuperset(
                        map(Tensor.dim, member._tensordict.values())
                    ):
                        return True
                    continue
                except TypeError:
                    # a sub-tensordict or non-tensor data
                    pass
            if _where_split_differs(member, ndim - 1):
                return True
        return False
    for value in _td_method(td, "values")():
        if isinstance(value, Tensor):
            if value.ndim != ndim:
                return True
        elif (
            _is_tensor_collection(type(value))
            and not is_non_tensor(value)
            and _where_split_differs(value, ndim)
        ):
            return True
    return False


def _where_pad_missing(result: TensorDictBase, other: TensorDictBase, pad) -> None:
    """Adds the entries of ``other`` that ``result`` lacks, filled with ``pad``.

    TensorDict.where gives them pad where the condition does not select
    ``other``, so all of it when the condition selects ``result`` whole.
    Nothing is added where the batch sizes differ, or where ``other`` is a
    lazy stack and ``result`` is not, as without pad.
    """
    if result.batch_size != other.batch_size:
        # The entries of other would not fit the batch size of result
        return
    fields = type(result).__expected_keys__ if is_tensorclass(result) else None
    # Reading a leaf of a lazy stack stacks it, which fails when the members
    # have leaves of different shapes. A tensorclass may wrap a lazy stack
    lazy = result._tensordict if fields is not None else result
    if isinstance(lazy, LazyStackedTensorDict):
        if fields is not None:
            other = other.select(*fields, strict=False)
        for td, _other in zip(lazy.tensordicts, other.unbind(lazy.stack_dim)):
            _where_pad_missing(td, _other, pad)
        return
    if isinstance(
        other._tensordict if is_tensorclass(other) else other, LazyStackedTensorDict
    ):
        # A dense result could not hold leaves of different shapes
        return
    for key in other.keys():
        if fields is not None and key not in fields:
            # A tensorclass cannot hold it
            continue
        dest = result._get_str(key, default=None)
        if dest is not None and (
            not _is_tensor_collection(type(dest)) or is_non_tensor(dest)
        ):
            # result has this leaf
            continue
        value = other._get_str(key, default=None)
        if isinstance(value, Tensor):
            if dest is None:
                result._set_str(
                    key,
                    torch.full_like(value, pad),
                    inplace=False,
                    validated=True,
                    non_blocking=False,
                )
        elif _is_tensor_collection(type(value)) and not is_non_tensor(value):
            if dest is None:
                # keeps the batch size of the sub-tensordict of other
                dest = value.empty()
                _where_pad_missing(dest, value, pad)
                result._set_str(
                    key, dest, inplace=False, validated=True, non_blocking=False
                )
            else:
                _where_pad_missing(dest, value, pad)


def _where_selects_whole(td: LazyStackedTensorDict, condition: Tensor) -> bool:
    """Whether ``td.where`` with a tensordict ``other`` selects a member whole.

    At any depth of nesting, as ``LazyStackedTensorDict._where`` does for a
    member whose condition has one element: there it pads the member with the
    entries of ``other`` that it lacks.
    """
    if condition.ndim < td.ndim:
        condition = expand_right(condition, td.batch_size)
    for member, cond in zip(td.tensordicts, condition.unbind(td.stack_dim)):
        if cond.numel() <= 1 or (
            isinstance(member, LazyStackedTensorDict)
            and _where_selects_whole(member, cond)
        ):
            return True
    return False


def _broadcasts_to(shape: torch.Size, target: torch.Size) -> bool:
    """Whether ``shape`` broadcasts to ``target``, without growing it."""
    try:
        return torch.broadcast_shapes(shape, target) == target
    except (RuntimeError, ValueError):
        # ValueError: the batch size of a stack of members of different shapes
        # holds -1
        return False


def _fits_stack(
    stack_batch_size: torch.Size, stack_dim: int, batch_size: torch.Size
) -> bool:
    """Whether a member with batch size ``batch_size`` fits in a lazy stack.

    -1 in ``stack_batch_size`` marks a dim where the members of the stack
    differ: any size fits there.
    """
    if len(batch_size) != len(stack_batch_size) - 1:
        return False
    for i, size in enumerate(batch_size):
        stack_size = stack_batch_size[i + (i >= stack_dim)]
        if size != stack_size and stack_size != -1:
            return False
    return True


def _names_snapshot(td):
    # The members of a lazy stack may disagree on names, so that its names
    # getter raises: keep the stack dim name and each member's names.
    if isinstance(td, LazyStackedTensorDict) and td.tensordicts:
        return td._td_dim_name, [_names_snapshot(sub) for sub in td.tensordicts]
    return list(td.names)


def _restore_names(td, snapshot) -> None:
    if isinstance(td, LazyStackedTensorDict) and td.tensordicts:
        td._erase_cache()
        td._td_dim_name, sub_snapshots = snapshot
        for sub, sub_snapshot in zip(td.tensordicts, sub_snapshots):
            _restore_names(sub, sub_snapshot)
    else:
        td.names = snapshot


def _is_plain_tensor(tensor) -> bool:
    # A dense tensor that torch.stack stacks into a plain torch.Tensor.
    return (
        type(tensor) in (Tensor, torch.nn.Parameter, MemoryMappedTensor)
        and tensor.layout is torch.strided
        and not tensor.is_nested
        and not tensor.is_quantized
        and not torch._C._functorch.is_batchedtensor(tensor)
    )


def _reorders_members(sources, dests) -> bool:
    """Whether a source of ``sources`` is a member of ``dests`` at another position."""
    if len(sources) == len(dests) and all(map(operator.is_, sources, dests)):
        return False
    members = set(map(id, dests))
    if members.isdisjoint(map(id, sources)):
        return False
    return any(
        source is not dest and id(source) in members
        for source, dest in zip(sources, dests)
    )


def _reads_no_written_row(writes, own_keys: bool) -> bool:
    """Whether one entry of each row shows that no source is a dest of an earlier one of the ``(source, dest)`` writes.

    Dynamo traces each step of a loop: there is one per row here, and one per
    pair of rows in :func:`_overwrites_rows`. It cannot hash a tensordict, and
    compiles again if anything that was read changes, such as an ``id()`` or
    the order of keys. So this reads only what the writes read as well.
    """
    if not writes:
        return True
    sources, dests = zip(*writes)
    if {*map(type, [*sources, *dests])} != {TensorDict}:
        return False
    keyed, others = (dests, sources) if own_keys else (sources, dests)
    other = others[0]._tensordict
    # not next() of a generator: on torch 2.11, that reads the first entry of other
    for key, value in keyed[0]._tensordict.items():
        if key in other and type(value) is Tensor:
            break
    else:
        return False
    tensors = []
    for rows in (keyed, others):
        tensors.append([td._tensordict.get(key) for td in rows])
        if {*map(type, tensors[-1])} != {Tensor}:
            return False
    dest_tensors, source_tensors = tensors if own_keys else tensors[::-1]
    written = set()
    for source, dest in zip(source_tensors, dest_tensors):
        if source in written:
            return False
        written.add(dest)
    return True


def _adds_entry(dest, source) -> bool:
    """Whether writing ``source`` to ``dest`` adds an entry, which shares its tensor with that of ``source``."""
    dest, source = _unwrap(dest), _unwrap(source)
    if type(source) is LazyStackedTensorDict is type(dest):
        # not items(), which stacks the entries of the rows. A member written
        # to itself adds nothing: reading it would compile again for its keys
        return any(
            _adds_entry(d, s)
            for d, s in zip(dest.tensordicts, source.tensordicts)
            if s is not d
        )
    if type(source) is not TensorDict or type(dest) is not TensorDict:
        if _is_packed(type(source)) and _is_packed(type(dest)):
            # the rows of a Packed entry can lack a field
            return _adds_entry(dest.rows, source.rows)
        return False
    for key, value in source._tensordict.items():
        old = dest._tensordict.get(key)
        if old is None:
            return True
        if type(value) is not Tensor and _is_nested_td(value) and _is_nested_td(old):
            if _adds_entry(old, value):
                return True
    return False


def _overwrites_rows(sources, dests, own_keys: bool | None) -> bool:
    """Whether writing ``sources`` to ``dests``, one after another, reads a tensor that an earlier write changed.

    ``own_keys`` tells whose keys the write goes through: ``True`` for those of
    the ``dests``, as in ``update_at_`` with whole rows, ``False`` for those of
    the ``sources``, and ``None`` if it writes something else than the rows.
    """
    writes = [(s, d) for s, d in zip(sources, dests) if s is not d]
    only_kept = own_keys is not None and _reads_no_written_row(writes, own_keys)
    if only_kept and len(writes) == len(sources):
        return False
    is_leaf = _NESTED_TENSORS_AS_LISTS
    # from the last write to the first: the rows that a later step holds
    later = []
    for source, dest in zip(sources[::-1], dests[::-1]):
        if source is not dest and True in list(map(operator.is_, later, repeat(dest))):
            old = dict(dest.items(True, True, is_leaf=is_leaf))
            for key, new in source.items(True, True, is_leaf=is_leaf):
                # an entry that dest lacks is added, and changes no tensor
                if old.get(key, new) is not new:
                    return True
        if source is dest or not only_kept:
            later.append(source)
    return False


def _shares_new_entry(sources, dests) -> bool:
    """Whether writing ``sources`` to ``dests``, one after another, adds an entry, and one of the ``dests`` is written to another.

    A row gets the tensor itself of an entry that it lacks: a later write can
    change it, or pass the new entry on to another row (#4043).
    """
    writes = [(s, d) for s, d in zip(sources, dests) if s is not d]
    return any(_adds_entry(dest, source) for source, dest in writes) and any(
        True in list(map(operator.is_, dests, repeat(source))) for source, _ in writes
    )


def _whole_rows(td, value, index) -> list[tuple[TensorDictBase, TensorDictBase]] | None:
    """The ``(member, row)`` pairs of a write of ``value`` at ``index`` of the lazy stack ``td`` if it writes whole rows, else ``None``.

    A member that is a lazy stack too gives the pairs of its own rows.
    """
    if not (isinstance(td, LazyStackedTensorDict) and is_tensor_collection(value)):
        return None
    items = index if type(index) is tuple else (index,)
    # on torch 2.11, "if items" and "is Ellipsis" make constants of the bounds of a slice
    if len(items) and type(items[-1]) is type(Ellipsis):
        items = items[:-1]
    if len(items) > len(td.batch_size) or not all(
        [
            type(item) is slice or type(item) is int and -size <= item < size
            for item, size in zip(items, td.batch_size)
        ]
    ):
        return None  # a write at another index can take another route, or raises
    split, value = td._split_index(index), _unwrap(value)
    pieces = []
    if split.kind == _MEMBER:
        pieces = [value]
    elif isinstance(value, LazyStackedTensorDict) and value.stack_dim == split.dim:
        pieces = value.tensordicts
    if len(pieces) != len(split.parts):  # one row can be written into them all
        return None
    rows = []
    for (i, part, _), piece in zip(split.parts, pieces):
        member, piece = _unwrap(td.tensordicts[i]), _unwrap(piece)
        below = _whole_rows(member, piece, () if part is None else part)
        if below is None and part is not None:
            return None
        rows.extend([(member, piece)] if below is None else below)
    return rows


def _holds_plain_tensors(td) -> bool:
    """Whether Dynamo can clone the tensors of ``td`` and keep the types of all entries."""
    td = _unwrap(td)
    if isinstance(td, LazyStackedTensorDict):
        return all(_holds_plain_tensors(member) for member in td.tensordicts)
    return (type(td) is TensorDict or _is_packed(type(td))) and all(
        # the type of a Buffer is Tensor too
        not isinstance(value, torch.nn.Buffer)
        if type(value) is Tensor
        else _holds_plain_tensors(value)
        for value in td._tensordict.values()
    )


def _sources_as_read(sources, dests, is_leaf, update_batch_size):
    """``sources``, for an update whose step ``i`` writes ``sources[i]`` into ``dests[i]`` (#4064).

    If a step reads a member of ``dests`` that an earlier one has updated, as
    in ``td.update(td[[2, 1, 0]])``, the sources that the update changes are
    copied. The extra sources of a longer list are read last.
    """
    writers = {}
    stale = False
    for source, dest in zip_longest(sources, dests):
        if source is not dest:
            if id(source) in writers:
                stale = True
            writers[id(dest)] = source
    if not stale:
        return sources
    token = _SKIP_TENSORCLASS_POST_INIT.set(True)
    try:
        return [
            source
            if source is dest or id(source) not in writers
            else _copy_before_update(
                source, writers[id(source)], is_leaf, update_batch_size
            )
            for source, dest in zip_longest(sources, dests)
        ]
    finally:
        _SKIP_TENSORCLASS_POST_INIT.reset(token)


def _sources_as_read_compiled(sources, dests, is_leaf, update_batch_size):
    """As :func:`_sources_as_read`, in code that Dynamo compiles: with ``is``, as an ``id()`` would guard on each member."""
    updated = [None if source is dest else dest for source, dest in zip(sources, dests)]
    # one map() per distance between the two steps: Dynamo traces it faster
    # than a loop over the pairs
    if not any(
        True in list(map(operator.is_, sources[distance:], updated))
        for distance in range(1, len(sources))
    ):
        return sources
    result = []
    uncopied = []
    for source, own in zip_longest(sources, dests):
        if source is not own:
            for dest, written in zip(updated, sources):
                if source is dest:
                    source = _copy_before_update(
                        source, written, is_leaf, update_batch_size, uncopied
                    )
                    break
        result.append(source)
    # with a copy of only some entries, the update would mix two rows
    return sources if uncopied else result


def _creates_nested_path(td, key) -> bool:
    """Whether ``td``, or each member of a lazy stack, creates every level of ``key`` itself, and replaces nothing in a file.

    Files and ``TensorDictParams`` do not store the tensordict that ``set``
    gives them, so a lazy stack must hand them the whole key (#4123).
    """
    if type(td) is LazyStackedTensorDict:
        return all(_creates_nested_path(member, key) for member in td.tensordicts)
    # only a TensorDictParams has this attribute; importing the class here would
    # make create_nested on a stack of two tensorclasses 3% slower
    while "_param_td" in td.__dict__:
        td = td._param_td
    if type(td) is PersistentTensorDict:
        return td._only_adds_nested(key)
    return type(td) is TensorDict


def _unwrap_params(td) -> Any:
    """The tensordict behind a tensorclass, a ``TypedTensorDict``, or a ``TensorDictParams``, else ``td``."""
    td = _unwrap(td)
    params = getattr(td, "_param_td", None)
    return td if params is None else _unwrap_params(params)


def _copy_compiled(td, recurse, uncopied):
    """``td.copy()``, in code that Dynamo compiles, for :func:`_copy_before_update`.

    It keeps the non-tensor data as it is, as a copy would guard on its values,
    and runs no ``__post_init__``. With ``recurse=False``, it keeps the nested
    tensordicts and the members of a lazy stack too. Other kinds of tensordicts,
    which Dynamo cannot always copy, are added to the list ``uncopied``.
    """
    if type(td) is TensorDict:
        return td._new_unsafe(
            {
                key: _copy_compiled(value, True, uncopied)
                if recurse
                and _is_tensor_collection(type(value))
                and not _is_non_tensor(type(value))
                else value
                for key, value in td._tensordict.items()
            },
            batch_size=td.batch_size,
            device=td.device,
            names=td._maybe_names(),
        )
    if type(td) is LazyStackedTensorDict:
        members = td.tensordicts
        if not members:
            return td.copy()
        if recurse:
            members = [_copy_compiled(member, True, uncopied) for member in members]
        return LazyStackedTensorDict(
            *members, stack_dim=td.stack_dim, stack_dim_name=td._td_dim_name
        )
    if _is_tensorclass(type(td)) and not _is_non_tensor(type(td)):
        result = type(td).__new__(type(td))
        object.__setattr__(
            result, "_tensordict", _copy_compiled(td._tensordict, recurse, uncopied)
        )
        object.__setattr__(result, "_non_tensordict", dict(td._non_tensordict))
        return result
    if getattr(type(td), "_wrapped_attr", None) is not None:
        # a TypedTensorDict
        return type(td)._wrap_td(_copy_compiled(_unwrap(td), recurse, uncopied))
    if _is_packed(type(td)):
        return td._with_rows(_copy_compiled(td.rows, recurse, uncopied))
    uncopied.append(td)
    return td


def _copy_before_update(td, source, is_leaf, update_batch_size, uncopied=None):
    """A copy of ``td`` that ``td.update(source)`` does not change.

    The update merges the nested tensordicts that both have, and replaces the
    other entries. So the copy holds copies of those tensordicts, and the other
    entries as they are. In code that Dynamo compiles, ``uncopied`` is a list
    that gets the tensordicts that it cannot copy.
    """
    compiling = uncopied is not None
    if not compiling and td._reads_return_copies:
        # an update writes into the arrays of a file
        return td._fast_apply(lambda x: x)
    row, td, source = td, _unwrap_params(td), _unwrap_params(source)
    dim = getattr(td, "stack_dim", None)
    # update() pairs the members with those of a dense source too
    stacks = (
        isinstance(td, LazyStackedTensorDict)
        and source.shape[dim : dim + 1] == td.shape[dim : dim + 1]
    )
    dense = isinstance(td, TensorDict) and isinstance(source, TensorDict)
    # what follows replaces the members, or each nested tensordict
    if compiling:
        result = _copy_compiled(row, not (stacks or dense), uncopied)
        if uncopied:
            return result
    else:
        result = row.copy()
    copy = _unwrap_params(result)
    if stacks:
        copy.tensordicts = [
            _copy_before_update(member, other, is_leaf, update_batch_size, uncopied)
            for member, other in zip(td.tensordicts, source.unbind(dim))
        ]
    elif dense:
        for key, value in td._tensordict.items():
            if not _is_tensor_collection(type(value)):
                continue
            other = source._tensordict.get(key)
            if (
                other is not value
                and _is_tensor_collection(type(other))
                and (
                    not (is_leaf(type(value)) or is_leaf(type(other)))
                    # update_batch_size=True changes a leaf of another size in place
                    or (
                        update_batch_size
                        and type(value) is type(other)
                        and value.shape != other.shape
                    )
                )
            ):
                # update() does not hand is_leaf to the nested tensordicts
                value = _copy_before_update(
                    value, other, _is_leaf_nontensor, update_batch_size, uncopied
                )
            copy._tensordict[key] = value
    return result


def _stack_reordered_source(td):
    """``td``, a lazy stack, stacked into a ``TensorDict`` with one new tensor per key, or ``None``.

    ``None``, before stacking anything, where the stack could raise or give
    another value: unless the members are plain TensorDicts with the same
    keys and batch size, down to plain tensors that do not require grad and
    have the same shape, dtype and device. Under ``torch.compile`` an
    exception cannot be caught, so these are checked first.
    """
    tds = td.tensordicts
    if not tds or td.stack_dim > len(tds[0].batch_size):
        return None
    vals_by_key = _dense_stack_collect(tds)
    if vals_by_key is None or not _same_leaf_meta(vals_by_key):
        return None
    return _dense_stack_build(tds[0], vals_by_key, len(tds), td.stack_dim)


def _same_leaf_meta(vals_by_key) -> bool:
    # Whether the leaves that _dense_stack_collect gathered under each key
    # have the same shape, dtype and device.
    for vals in vals_by_key.values():
        if type(vals) is list:
            v0 = vals[0]
            for v in vals:
                if v.shape != v0.shape or v.dtype != v0.dtype or v.device != v0.device:
                    return False
        elif not _same_leaf_meta(vals[1]):
            return False
    return True


def _dense_stack_members(tds, dim):
    """Stacks lazy-stack members that are plain TensorDicts with the same entries.

    Returns ``None``, before stacking anything, if a member or a nested
    tensordict is not a plain TensorDict without names, if the members differ
    in keys, batch size or device, or if an entry is not a plain tensor that
    does not require grad.
    """
    if not tds or dim < 0 or dim > len(tds[0].batch_size) or is_compiling():
        # compiled code keeps the general path, its graphs and its guards; a
        # dim outside the batch dims (from_dict keeps one as it is) is
        # handled per sub-tensordict by the general path
        return None
    if not _dense_stack_first_ok(tds[0]):
        # most stacks that this path does not take stop at member 0, before
        # the other members are read
        return None
    vals_by_key = _dense_stack_collect(tds)
    if vals_by_key is None:
        return None
    try:
        return _dense_stack_build(tds[0], vals_by_key, len(tds), dim)
    except RuntimeError:
        # e.g. leaves of different shapes: the general path raises its error
        return None


def _dense_stack_first_ok(td) -> bool:
    # Whether td, member 0, holds only what _dense_stack_collect takes: plain
    # TensorDicts without names, down to plain tensors that do not require
    # grad. Its leaves must not be inference tensors either: outside inference
    # mode, torch.stack of inference tensors only returns a view, where the
    # clone of the general path does not; one other tensor among the inputs
    # is enough for torch.stack to return a non-view.
    if type(td) is not TensorDict or td._td_dim_names is not None:
        return False
    for value in td._tensordict.values():
        if type(value) is Tensor:
            if value.requires_grad or value.is_inference():
                return False
        elif not _dense_stack_first_ok(value):
            return False
    return True


def _dense_stack_collect(tds):
    td0 = tds[0]
    if type(td0) is not TensorDict or td0._td_dim_names is not None:
        return None
    device = td0._device
    batch_size = td0._batch_size
    d0 = td0._tensordict
    n = len(d0)
    dicts = []
    for td in tds:
        if (
            type(td) is not TensorDict
            or td._td_dim_names is not None
            or td._batch_size != batch_size
            or td._device != device
        ):
            return None
        d = td._tensordict
        if len(d) != n:
            return None
        dicts.append(d)
    out = {}
    for key, v0 in d0.items():
        vals = []
        for d in dicts:
            v = d.get(key)
            if type(v) is not type(v0):
                return None
            vals.append(v)
        if type(v0) is Tensor:
            # The general path clones the stacked leaf, which gives it a
            # CloneBackward0 grad_fn: keep that path for leaves with grad.
            for v in vals:
                if v.requires_grad:
                    return None
            out[key] = vals
        elif type(v0) is TensorDict:
            sub = _dense_stack_collect(vals)
            if sub is None:
                return None
            out[key] = (vals[0], sub)
        else:
            return None
    return out


def _dense_stack_build(td0, vals_by_key, n, dim):
    out = {}
    for key, vals in vals_by_key.items():
        if type(vals) is list:
            out[key] = torch.stack(vals, dim)
        else:
            out[key] = _dense_stack_build(vals[0], vals[1], n, dim)
    batch_size = td0._batch_size
    return TensorDict._new_unsafe(
        out,
        batch_size=torch.Size((*batch_size[:dim], n, *batch_size[dim:])),
        device=td0._device,
        nested=False,
    )


def _ragged_numel(td, is_compiling: bool) -> int | None:
    """The number of elements of the batch of ``td``, whose dims may be ragged.

    Returns ``None`` when they cannot be counted from the members: a ragged
    member that is not a lazy stack, or a stack vmapped over its stack dim.
    """
    batch_size = td.batch_size
    if not _has_minus_one(batch_size) if is_compiling else -1 not in batch_size:
        return batch_size.numel()
    if not isinstance(td, LazyStackedTensorDict) or td._is_vmapped:
        return None
    total = 0
    for member in td.tensordicts:
        member_numel = _ragged_numel(member, is_compiling)
        if member_numel is None:
            return None
        total += member_numel
    return total


def _refuse_packed_members(tds: Sequence[TensorDictBase]) -> None:
    """Raises for a ``Packed`` entry, which a lazy stack cannot hold as a member.

    The entries of its members end here too when the stack reads them: its
    generic code would take the rows for elements, and a joined copy for a view.
    Only called once such an entry exists.
    """
    if is_dynamo_compiling():
        found = any(map(_is_packed, set(map(type, tds))))
    else:
        found = _td_base._PACKED in map(type, tds)
    if found:
        raise NotImplementedError(_NO_PACKED_MEMBERS)


def _find_written_tensors(
    td, folder: str, tensors: list, robust: bool, copy_existing: bool, check: bool
) -> None:
    """Appends ``(folder, key, tensor)`` to ``tensors`` for each tensor that a save of ``td`` in ``folder`` writes, in its order.

    ``folder`` is an absolute path that ends with a separator. A tensor that is
    memory-mapped to another file raises if ``check=True`` and
    ``copy_existing=False`` (#4183). The save raises the same error, but after
    it has written the entries before that tensor.
    """
    args = (tensors, robust, copy_existing, check)
    if type(td)._memmap_ is TensorDict._memmap_:  # also a TensorDictParams
        for key, value in td.items():
            if isinstance(value, MemoryMappedTensor):
                name = _encode_key_for_filesystem(key, robust=robust)
                filename = f"{folder}{name}.memmap"
                if value._filename == filename:
                    if value._mode != "r" and not _is_view(value):
                        continue  # in its place already
                    if value._mode != "r" and not value.requires_grad:
                        # raises, unless the view has no elements (#3431)
                        MemoryMappedTensor.from_tensor(value, filename=filename)
                        continue
                elif (
                    not copy_existing
                    and value._filename is not None
                    # its data is copied
                    and not value.requires_grad
                    # another spelling of the same path is rare, and slower to compare
                    and Path(value._filename).absolute() != Path(filename)
                ):
                    if check:
                        MemoryMappedTensor.from_tensor(value, filename=filename)
                    continue  # the save raises
            elif _is_tensor_collection(type(value)):
                name = _encode_key_for_filesystem(key, robust=robust)
                _find_written_tensors(value, f"{folder}{name}{os.sep}", *args)
                continue
            tensors.append((folder, key, value))
    elif _is_tensorclass(type(td)):
        _find_written_tensors(td._tensordict, f"{folder}_tensordict{os.sep}", *args)
    elif type(td)._wrapped_attr is not None:  # a TypedTensorDict
        _find_written_tensors(getattr(td, type(td)._wrapped_attr), folder, *args)
    elif _is_packed(type(td)):
        _find_written_tensors(td.rows, f"{folder}rows{os.sep}", *args)
        tensors.append((folder, "counts", td._segments.counts))
    elif isinstance(td, LazyStackedTensorDict):
        for i, member in enumerate(td.tensordicts):
            _find_written_tensors(member, f"{folder}{i}{os.sep}", *args)
    elif isinstance(td, (_SubTensorDict, _CustomOpTensorDict)):  # a view
        _find_written_tensors(td._source, f"{folder}_source{os.sep}", *args)


def _raise_if_loaded_from_dense(td, root: Path) -> None:
    """Raises if a lazy stack in ``td`` took its Packed entries from a dense save in ``root``.

    ``load_memmap_()`` would put a lazy stack in the place of that save: the
    members can hold copies of the rows, which are mapped to no file elsewhere.
    """
    td = _unwrap(td)
    if not _has_packed(td):
        return
    if isinstance(td, LazyStackedTensorDict):
        folder, values = td._memmap_prefix, td.tensordicts
        if (
            folder is not None
            and folder.is_relative_to(root)
            and (folder / "meta.json").exists()
            and _load_metadata(folder)["_type"] != str(type(td))
        ):
            raise RuntimeError(
                f"The dense save in {str(folder)!r} is loaded, but a lazy stack can't be "
                "memory-mapped to its files. Call unlock_() before load_memmap_()."
            )
    elif isinstance(td, TensorDict):
        values = td._tensordict.values()
    else:
        return  # rows, which hold no lazy stack
    for value in values:
        if _is_tensor_collection(type(value)):
            _raise_if_loaded_from_dense(value, root)


class LazyStackedTensorDict(TensorDictBase):
    """A stack of tensordicts that keeps each input as a separate tensordict.

    :func:`torch.stack` and :func:`tensordict.stack` return a dense
    :class:`~tensordict.TensorDict`. They raise an error when the inputs have
    different keys, entry shapes or batch sizes. A lazy stack accepts these
    inputs: it keeps a list of the input tensordicts and stacks their entries
    only when you read them. Use it for data whose size changes from one
    sample to the next, such as text or episodes of different lengths.
    :ref:`stacking` explains when to use a dense or a lazy stack, and
    :ref:`choosing-a-container` compares the containers.

    Build a lazy stack with :func:`tensordict.lazy_stack` or
    ``LazyStackedTensorDict(*tds, stack_dim=dim)``. To get a dense
    :class:`~tensordict.TensorDict` when the inputs allow it and a lazy stack
    otherwise, use :func:`tensordict.maybe_dense_stack`.

        >>> import torch
        >>> from tensordict import LazyStackedTensorDict, TensorDict
        >>> tds = [TensorDict(a=torch.zeros(3)), TensorDict(a=torch.ones(4))]
        >>> td_stack = LazyStackedTensorDict(*tds, stack_dim=0)
        >>> td_stack.batch_size
        torch.Size([2])
        >>> td_stack[0] is tds[0]
        True
        >>> td_stack.get("a", as_padded_tensor=True)
        tensor([[0., 0., 0., 0.],
                [1., 1., 1., 1.]])

    A lazy stack behaves as follows:

    - Indexing along the stack dimension returns the input objects:
      ``td_stack[i] is tds[i]``. Indexing with a list, a tensor or a slice,
      :func:`torch.cat` and :meth:`repeat_interleave`, all along the stack
      dimension, return a lazy stack that holds the same input objects, so
      writes into its rows reach ``td_stack``. An input that the result
      holds twice is one tensordict, and a write into one of its rows writes
      the other. Call ``clone()`` on the result to get independent rows.
    - Reading a key (``td_stack["a"]``) stacks the entries into a new tensor.
      In-place changes to that tensor do not reach the inputs. Writes through
      the lazy stack (``td_stack["a"] = value``, :meth:`~tensordict.TensorDictBase.apply_`)
      do reach them.
    - If the entry shapes differ, ``td_stack["a"]`` raises an error. Pass
      ``as_nested_tensor``, ``as_padded_tensor`` or ``as_list`` to :meth:`get`
      to read the entries as a nested tensor, a padded tensor or a list.
      These arguments apply even when the shapes match.
    - :meth:`~tensordict.TensorDictBase.keys` lists only the keys that every
      input has. The printed lazy stack shows the other keys under
      ``exclusive_fields``.
    - The batch sizes of the inputs must have the same number of dimensions.
      If a dimension differs between inputs, it is ``-1`` in the stacked
      ``batch_size``. Use ``strict_shape=True`` to raise an error instead.
      An entry shape has ``-1`` in the same way for each dimension that
      differs between inputs.

    Args:
        *tensordicts (TensorDictBase): the tensordicts to stack.

    Keyword Args:
        stack_dim (int, optional): the dimension of the batch size along which the
            tensordicts are stacked. It must be between ``-td.ndim - 1`` and
            ``td.ndim``, where ``td`` is one of the inputs. Defaults to ``0``.
        hook_out (Callable, optional): a callable to execute after :meth:`~.get`.

            .. deprecated:: 0.15
                ``hook_out`` belongs to the :func:`~torch.vmap` support of lazy
                stacks and has no replacement. This argument will be removed
                in TensorDict 0.17.

        hook_in (Callable, optional): a callable to execute before :meth:`~.set`.

            .. deprecated:: 0.15
                ``hook_in`` belongs to the :func:`~torch.vmap` support of lazy
                stacks and has no replacement. This argument will be removed
                in TensorDict 0.17.

        batch_size (torch.Size or list of int, optional): if no tensordict is
            given, the batch size of the stacked tensordicts: the empty stack
            has a ``batch_size`` with ``0`` at ``stack_dim``. If tensordicts
            are given, it must equal the stacked batch size, or the
            constructor raises a ``RuntimeError``.
        device (torch.device, optional): the device of an empty stack. If
            tensordicts are given, the stack takes the device of the first
            one and ignores this argument. Defaults to ``None``.
        names (list of str, optional): the dimension names of an empty stack.
            If tensordicts are given, the names come from them, and this
            argument is ignored with a ``FutureWarning``. To name the dimensions
            of such a stack, pass ``stack_dim_name``, or set ``names`` on the
            stack. Starting with TensorDict 0.17, the default will change to
            applying these names to the stack.
        stack_dim_name (str, optional): the name of the stack dimension.
            Defaults to ``None``.
        strict_shape (bool, optional): if ``True``, the batch sizes of the
            inputs must be equal, or the constructor raises a
            ``RuntimeError``. Defaults to ``False``.

    Examples:
        >>> import torch
        >>> from tensordict import LazyStackedTensorDict, TensorDict
        >>> tds = [TensorDict(a=torch.zeros(3, 4), batch_size=[3]) for _ in range(10)]
        >>> td_stack = LazyStackedTensorDict.lazy_stack(tds, -1)
        >>> td_stack.shape
        torch.Size([3, 10])
        >>> td_stack.get("a").shape
        torch.Size([3, 10, 4])
        >>> td_stack[:, 0] is tds[0]
        True

        Inputs with different batch sizes give ``-1`` in the batch size:

        >>> td_stack = LazyStackedTensorDict(
        ...     TensorDict(a=torch.zeros(3), batch_size=[3]),
        ...     TensorDict(a=torch.zeros(4), batch_size=[4]),
        ... )
        >>> td_stack.batch_size
        torch.Size([2, -1])

        Inputs with different keys keep their own keys:

        >>> td_stack = LazyStackedTensorDict(
        ...     TensorDict(a=torch.zeros(3)), TensorDict(a=torch.zeros(3), b=torch.ones(2))
        ... )
        >>> list(td_stack.keys())
        ['a']
        >>> td_stack[1]["b"]
        tensor([1., 1.])

    .. note:: You can assign a list to a key of a lazy stack. The list must
        have the structure that ``tensor.tolist()`` returns: the length of
        its first level must equal the first dimension of the lazy stack,
        whether or not it is the stack dimension.

            >>> td = LazyStackedTensorDict(TensorDict(), TensorDict(), stack_dim=0)
            >>> td["a"] = [torch.ones(2), torch.zeros(1)]
            >>> assert td[1]["a"] == torch.zeros(1)
            >>> td["b"] = ["a string", "another string"]
            >>> assert td[1]["b"] == "another string"

    """

    _is_vmapped: bool = False
    _vmap_mark: int | None = None
    _device: torch.device | None = None

    @property
    @deprecated("LazyStackedTensorDict.hook_out", removal="0.17")
    def hook_out(self) -> Callable | None:
        """The callable that the lazy stack applies to the values it returns.

        .. deprecated:: 0.15
            ``hook_out`` belongs to the :func:`~torch.vmap` support of lazy
            stacks and has no replacement. This property will be removed in
            TensorDict 0.17.
        """
        return self._hook_out

    @hook_out.setter
    @deprecated("LazyStackedTensorDict.hook_out", removal="0.17")
    def hook_out(self, value: Callable | None) -> None:
        self._hook_out = value

    @property
    @deprecated("LazyStackedTensorDict.hook_in", removal="0.17")
    def hook_in(self) -> Callable | None:
        """The callable that the lazy stack applies to the values it writes.

        .. deprecated:: 0.15
            ``hook_in`` belongs to the :func:`~torch.vmap` support of lazy
            stacks and has no replacement. This property will be removed in
            TensorDict 0.17.
        """
        return self._hook_in

    @hook_in.setter
    @deprecated("LazyStackedTensorDict.hook_in", removal="0.17")
    def hook_in(self, value: Callable | None) -> None:
        self._hook_in = value

    # Override: reads the pickles of TensorDict 0.14 and earlier.
    def __setstate__(self, state: dict[str, Any]) -> None:
        # Pickles made with TensorDict 0.14 and earlier store the hooks under
        # their public names.
        if "hook_out" in state or "hook_in" in state:
            state = dict(state)
            state["_hook_out"] = state.pop("hook_out", None)
            state["_hook_in"] = state.pop("hook_in", None)
        super().__setstate__(state)

    # Override: dispatches the torch functions that lazy stacks implement.
    @classmethod
    def __torch_function__(
        cls,
        func: Callable,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Callable:
        from tensordict._torch_func import LAZY_TD_HANDLED_FUNCTIONS

        if func in LAZY_TD_HANDLED_FUNCTIONS:
            if kwargs is None:
                kwargs = {}
            if not all(issubclass(t, (Tensor, TensorDictBase)) for t in types):
                return NotImplemented
            return LAZY_TD_HANDLED_FUNCTIONS[func](*args, **kwargs)
        else:
            return super().__torch_function__(func, types, args, kwargs)

    _td_dim_name = None
    # The names of the batch dims of a stack without members, without the
    # stack dim. None if these dims have no names.
    _empty_stack_names = None
    _lazy = True
    _set_at_warns_cast = True
    _leaves_built_on_read = True
    _inplace_shape_ops_unsupported = True
    _flatten_lenient = True
    _get_ignores_kwargs = False

    def __init__(
        self,
        *tensordicts: T,
        stack_dim: int = 0,
        hook_out: callable | None = None,
        hook_in: callable | None = None,
        batch_size: Sequence[int] | None = None,
        device: torch.device | None = None,
        names: Sequence[str] | None = None,
        stack_dim_name: str | None = None,
        strict_shape: bool = False,
    ) -> None:
        self._is_locked = None

        # sanity check
        num_tds = len(tensordicts)
        batch_size = torch.Size(batch_size) if batch_size is not None else None
        if not num_tds:
            # create an empty tensor
            td0 = TensorDict(batch_size=batch_size, device=device, names=names)
            self._device = torch.device(device) if device is not None else None
            self._empty_stack_names = td0._maybe_names()
        else:
            td0 = tensordicts[0]
            if _td_base._PACKED is not None:
                _refuse_packed_members(tensordicts)
            device = td0.device
            if names is not None:
                warnings.warn(
                    "LazyStackedTensorDict(*tensordicts, names=...) ignores the "
                    "names when tensordicts are given. To name the dims, pass "
                    "stack_dim_name=, or set names on the stack. Starting with "
                    "TensorDict 0.17, the default will change to applying the "
                    "names to the stack.",
                    FutureWarning,
                    stacklevel=2,
                )
        if stack_dim < 0:
            ndim = td0.ndim
            try:
                stack_dim = _maybe_correct_neg_dim(stack_dim, ndim=ndim + 1, shape=None)
            except Exception:
                raise RuntimeError(
                    f"Couldn't infer stack dim from negative value, got stack_dim={stack_dim}"
                )
        self.stack_dim = stack_dim
        self._reset_batch_size(td0, tensordicts, device, num_tds, strict_shape)
        # With members, the stack dim can be at most their number of batch dims,
        # len(self.batch_size) - 1. An empty stack takes the batch size of the
        # members that append, insert or extend add, even if it was built with a
        # batch size, so it also accepts a stack dim of len(self.batch_size).
        max_stack_dim = len(self.batch_size) - 1 if num_tds else len(self.batch_size)
        if stack_dim > max_stack_dim:
            raise RuntimeError(
                f"Stack dim {stack_dim} is too big for batch size {self.batch_size}."
            )

        self.tensordicts: list[TensorDictBase] = list(tensordicts)
        if hook_out is not None:
            warn_deprecated("LazyStackedTensorDict(hook_out=...)", removal="0.17")
        if hook_in is not None:
            warn_deprecated("LazyStackedTensorDict(hook_in=...)", removal="0.17")
        self._hook_out = hook_out
        self._hook_in = hook_in
        if batch_size is not None and batch_size != self.batch_size and num_tds != 0:
            raise RuntimeError(
                f"batch_size does not match self.batch_size: {batch_size} vs {self.batch_size}."
            )
        if stack_dim_name is not None:
            self._td_dim_name = stack_dim_name
            # the stack has names only if its members share them
            if num_tds and td0._has_names():
                try:
                    taken = stack_dim_name in td0.names
                except ValueError:
                    # a lazy stack whose members disagree on names has none
                    taken = False
                if taken:
                    _warn_stack_dim_name_taken(stack_dim_name)

    def _new_impl(
        self,
        size: torch.Size,
        *,
        dtype: torch.dtype = None,
        device: DeviceType = NO_DEFAULT,
        requires_grad: bool = False,
        layout: torch.layout = torch.strided,
        funcname: str,
        empty_lazy: bool = False,
        **kwargs,
    ):
        # The tricky thing here is to figure out if (1) we want to return a lazy stack or
        #  a plain TD and (2) if it's a lazy stack, what to do if the ndim the user is asking for
        #  differs from the ndims of the lazy stack (ie, where should the lazy stack dim lie in the
        #  new td)? Currently, we use the same stack dim if possible, and only when empty_lazy is True.
        if not empty_lazy:
            return TensorDictBase._new_impl(
                self,
                size=size,
                dtype=dtype,
                device=device,
                requires_grad=requires_grad,
                layout=layout,
                funcname=funcname,
                empty_lazy=empty_lazy,
                **kwargs,
            )
        if isinstance(size, int):
            size = (size,)
        elif len(size) == 1 and not isinstance(size[0], int):
            size = size[0]

        ndim = self.ndim
        if device is not NO_DEFAULT:
            kwargs["device"] = device
        if len(size) > self.stack_dim:  # eg, stack_dim is 1 and size is (3, 4)
            sub_size = list(size)
            # TODO: consider starting from the end?
            stack_dim = self.stack_dim  # - self.ndim
            sub_size.pop(stack_dim)
            td = (
                self.tensordicts[0]
                .empty(recurse=True)
                .new_empty(sub_size, empty_lazy=empty_lazy)
            )
            # reproduce td as many times as needed
            return self._new_lazy_unsafe(
                *[td.copy() for _ in range(size[self.stack_dim])],
                stack_dim=self.stack_dim,
                _hook_out=self._hook_out,
                _hook_in=self._hook_in,
                stack_dim_name=self._td_dim_name,
            )

        names = self._maybe_names()
        if names:
            if len(size) > self.ndim:
                names = [None] * (len(size) - self.ndim) + list(names)
            elif self.ndim > len(size):
                names = names[-len(size) :]

        def func(tensor, size=size):
            feature_shape = tensor.shape[ndim:]
            size = torch.Size((*size, *feature_shape))
            kwargs_copy = kwargs
            if is_tensor_collection(tensor):
                kwargs_copy = dict(kwargs)
                kwargs_copy["empty_lazy"] = empty_lazy
            return getattr(tensor, funcname)(
                size,
                dtype=dtype,
                requires_grad=requires_grad,
                layout=layout,
                **kwargs_copy,
            )

        result = self._fast_apply(
            func,
            call_on_nested=True,
            device=device,
            batch_size=size,
            names=names,
        )
        return result

    @classmethod
    def _new_lazy_unsafe(
        cls,
        *tensordicts: T,
        stack_dim: int = 0,
        _hook_out: callable | None = None,
        _hook_in: callable | None = None,
        batch_size: Sequence[int] | None = None,
        device: torch.device | None = None,
        names: Sequence[str] | None = None,
        stack_dim_name: str | None = None,
    ) -> None:
        self = cls.__new__(cls)
        self._is_locked = None

        # sanity check
        num_tds = len(tensordicts)
        batch_size = torch.Size(batch_size) if batch_size is not None else None
        if not num_tds:
            # create an empty tensor
            td0 = TensorDict(batch_size=batch_size, device=device, names=names)
            self._device = torch.device(device) if device is not None else None
            self._empty_stack_names = td0._maybe_names()
        else:
            td0 = tensordicts[0]
            # device = td0.device
        _batch_size = td0.batch_size

        for td in tensordicts[1:]:
            _bs = td.batch_size
            if _bs != _batch_size:
                _batch_size = torch.Size(
                    [s if _bs[i] == s else -1 for i, s in enumerate(_batch_size)]
                )
        self.tensordicts: list[TensorDictBase] = list(tensordicts)
        self.stack_dim = stack_dim
        self._batch_size = self._compute_batch_size(_batch_size, stack_dim, num_tds)
        self._hook_out = _hook_out
        self._hook_in = _hook_in
        if stack_dim_name is not None:
            self._td_dim_name = stack_dim_name
        return self

    # These attributes should never be set
    # Override: the flag holds when the stack has members and it holds for
    # every member.
    @property
    def _is_shared(self):
        # A truth test, not bool(): the Dynamo of torch 2.11 cannot call bool()
        # on a list of tensordicts.
        if not self.tensordicts:
            return False
        return all(td._is_shared for td in self.tensordicts)

    # Override: the flag holds when the stack has members and it holds for
    # every member.
    @property
    def _is_memmap(self):
        if not self.tensordicts:
            return False
        return all(td._is_memmap for td in self.tensordicts)

    # Override: a ragged batch dim has the size -1, for which the product of
    # the batch size means nothing; the members count their own elements.
    def numel(self) -> int:
        batch_size = self._batch_size
        is_compiling = is_dynamo_compiling()
        if _has_minus_one(batch_size) if is_compiling else -1 in batch_size:
            numel = _ragged_numel(self, is_compiling)
            if numel is None:
                return max(1, batch_size.numel())
        else:
            numel = batch_size.numel()
        # bool() cannot be traced on an unbacked size
        return max(1, numel) if is_compiling else numel or 1

    @property
    @_cache_while_locked
    def _has_exclusive_keys(self):
        keys = None
        for td in self.tensordicts:
            _keys = set(td.keys(True, True))
            if keys is None:
                keys = _keys
            else:
                if keys != _keys:
                    return True
        else:
            return False

    def _reduce_get_metadata(self):
        metadata = {}
        metadata["stack_dim"] = self.stack_dim
        metadata["stack_dim_name"] = self._td_dim_name
        metadata["is_locked"] = self.is_locked
        return metadata

    @classmethod
    def from_dict(
        cls,
        input_dict: Dict[str, Dict[NestedKey, Any]] | List[Dict[NestedKey, Any]],
        *other,
        auto_batch_size: bool = False,
        batch_size=None,
        device=None,
        batch_dims=None,
        stack_dim_name=None,
        stack_dim=0,
        names: list[str] | None = None,
    ):
        """Builds a lazy stack from a list of dicts, one tensordict per dict.

        Each dict goes through :meth:`tensordict.TensorDict.from_dict`, then the
        results are stacked lazily, so the dicts can have different keys and
        entry shapes. A dict whose keys are ``"0"``, ``"1"``, ... is read as
        that list.

        Args:
            input_dict (list of dict, or dict of dict): the data of each
                stacked tensordict.
            *other: passed to :meth:`tensordict.TensorDict.from_dict`.

        Keyword Args:
            auto_batch_size (bool, optional): if ``True``, sets the batch size
                of each tensordict to the largest leading shape that all its
                entries share. Defaults to ``False``.
            batch_size (torch.Size or list of int, optional): the batch size of
                each stacked tensordict, without the stack dimension. Defaults
                to ``None``, which gives each tensordict the batch size ``[]``
                unless its batch size is set automatically.
            device (torch.device, str or int, optional): the device of each
                stacked tensordict. Defaults to ``None``, which keeps each leaf
                where it is.
            batch_dims (int, optional): with ``auto_batch_size``, the maximum
                number of batch dimensions of each tensordict. Defaults to
                ``None``.
            stack_dim_name (str, optional): the name of the stack dimension.
                Defaults to ``None``.
            stack_dim (int, optional): the stack dimension. Defaults to ``0``.
            names (list of str, optional): the names of the dimensions of the
                result, stack dimension included. Exclusive with
                ``stack_dim_name``. Without a ``batch_size``, only
                ``names[stack_dim]`` is used today and the members get no
                names. Starting with TensorDict 0.17, the default will change
                to giving the others to the members once their batch size is
                known (a :class:`FutureWarning` is emitted when this changes
                the result). Passing other entries whose number differs from
                the member batch dimensions is deprecated and will be removed
                in TensorDict 0.17 (a :class:`DeprecationWarning` is emitted);
                use ``stack_dim_name`` instead.

        Returns:
            A :class:`~tensordict.LazyStackedTensorDict`.

        Examples:
            >>> import torch
            >>> from tensordict import LazyStackedTensorDict
            >>> td = LazyStackedTensorDict.from_dict(
            ...     [{"a": torch.zeros(3)}, {"a": torch.zeros(4)}], stack_dim_name="t"
            ... )
            >>> td.batch_size, td.names
            (torch.Size([2]), ['t'])
            >>> td[1]["a"].shape
            torch.Size([4])

        """
        member_names = names
        if names is not None:
            if stack_dim_name is not None:
                raise ValueError("names and stack_dim_name are exclusive.")
            stack_dim_name = list(names).pop(stack_dim)
            # names includes the stack dimension: the members get the others
            if batch_size is not None and len(names) == len(batch_size) + 1:
                member_names = list(names)
                del member_names[stack_dim]
                # the stack inserts its dimension and name at stack_dim
                if stack_dim < 0:
                    stack_dim += len(names)

        tensordicts = [
            TensorDict.from_dict(
                (
                    input_dict[str(i)]
                    if isinstance(input_dict, Mapping)
                    else input_dict[i]
                ),
                *other,
                auto_batch_size=auto_batch_size,
                device=device,
                batch_dims=batch_dims,
                batch_size=batch_size,
                names=member_names,
            )
            for i in range(len(input_dict))
        ]
        if names is not None and stack_dim_name is not None and tensordicts:
            # the stack inserts stack_dim_name into the names of its members,
            # which must all match: it must not name one of their dims already
            stack_names = list(tensordicts[0].names)
            if stack_dim_name in stack_names:
                stack_names.insert(stack_dim % (len(stack_names) + 1), stack_dim_name)
                raise ValueError(f"Some dimension names are non-unique: {stack_names}.")
        if names is not None and batch_size is None:
            # TensorDict.from_dict dropped the names: say when that changes
            dropped = list(names)
            del dropped[stack_dim]
            if dropped or any(td.batch_dims for td in tensordicts):
                stacklevel = _user_stacklevel()
                if all(td.batch_dims == len(dropped) for td in tensordicts):
                    warnings.warn(
                        "LazyStackedTensorDict.from_dict without a batch_size "
                        "uses only names[stack_dim] and leaves the members "
                        "unnamed. Starting with TensorDict 0.17, the default "
                        "will change to giving the other entries of names, "
                        f"{dropped}, to the members once their batch size is "
                        "known.",
                        FutureWarning,
                        stacklevel=stacklevel,
                    )
                else:
                    warn_deprecated(
                        "LazyStackedTensorDict.from_dict with names whose "
                        "entries other than names[stack_dim] do not match the "
                        "member batch dimensions",
                        removal="0.17",
                        replacement="stack_dim_name",
                        stacklevel=stacklevel,
                    )

        if stack_dim < 0 and tensordicts:
            # count from the end of the stack's dims, as __init__ does
            ndim = tensordicts[0].batch_dims + 1
            if stack_dim >= -ndim:
                stack_dim += ndim
        return cls._new_lazy_unsafe(
            *tensordicts,
            stack_dim=stack_dim,
            stack_dim_name=stack_dim_name,
        )

    # Override: stacks one tensordict per element; batch_size is the members' (#1955).
    @classmethod
    def from_list(
        cls,
        input: list[Mapping],
        *,
        auto_batch_size: bool | None = None,
        batch_size: torch.Size | None = None,
        device: torch.device | None = None,
        batch_dims: int | None = None,
        names: list[str] | None = None,
        lazy: bool | None = None,
    ) -> Self:
        """Builds a lazy stack from a list of dicts, one tensordict per dict.

        Same as :meth:`from_dict` with a list, stacked along dimension ``0``.
        The dicts can have different keys and entry shapes.

        Args:
            input (list of dict): the data of each stacked tensordict.

        Keyword Args:
            auto_batch_size (bool, optional): if ``True``, sets the batch size
                of each tensordict to the largest leading shape that all its
                entries share. Defaults to ``None``, which turns it on when
                ``batch_dims`` is given.
            batch_size (torch.Size or list of int, optional): the batch size of
                each stacked tensordict, without the stack dimension. Defaults
                to ``None``, which gives each tensordict the batch size ``[]``
                unless its batch size is set automatically.
            device (torch.device, str or int, optional): the device of each
                stacked tensordict. Defaults to ``None``, which keeps each leaf
                where it is.
            batch_dims (int, optional): the maximum number of batch dimensions
                of each tensordict when the batch size is set automatically.
                Defaults to ``None``.
            names (list of str, optional): the names of the dimensions of the
                result, stack dimension first. See :meth:`from_dict`. Defaults
                to ``None``.
            lazy (bool, optional): ignored: the result is always a lazy stack.
                Defaults to ``None``.

        Examples:
            >>> import torch
            >>> from tensordict import LazyStackedTensorDict
            >>> td = LazyStackedTensorDict.from_list(
            ...     [{"a": torch.zeros(3)}, {"a": torch.zeros(4)}], auto_batch_size=True
            ... )
            >>> td.batch_size
            torch.Size([2, -1])

        """
        return cls.from_dict(
            input,
            auto_batch_size=auto_batch_size,
            batch_dims=batch_dims,
            batch_size=batch_size,
            device=device,
            names=names,
        )

    # Override: the device is the members' common device.
    @property
    def device(self) -> torch.device | None:
        # devices might have changed, so we check that they're all the same
        if self.tensordicts:
            device = self.tensordicts[0].device
            for td in self.tensordicts:
                if device != td.device:
                    return None
            return device
        return self._device

    @device.setter
    def device(self, value: DeviceType) -> None:
        if not self.tensordicts:
            self._device = torch.device(value) if value is not None else value
            return
        for t in self.tensordicts:
            t.device = value

    def _set_device(self, device: torch.device) -> Self:
        # The device property reads the members, or _device if there are none.
        self._device = device
        for td in self.tensordicts:
            td._set_device(device)
        return self

    # Override: the names come from the members and the stack dim.
    @TensorDictBase.names.getter
    @_cache_while_locked
    def names(self):
        if not self.tensordicts:
            names = self._empty_stack_names
            names = list(names) if names is not None else [None] * (self.ndim - 1)
            names.insert(self.stack_dim, self._td_dim_name)
            return names
        names = list(self.tensordicts[0].names)
        for td in self.tensordicts[1:]:
            if names != td.names:
                raise ValueError(
                    f"Not all dim names match, got {names} and {td.names}."
                )
        names.insert(self.stack_dim, self._td_dim_name)
        return names

    # Override: the names are stored on the members and the stack dim.
    def _set_names(self, names: Sequence[str] | None):
        # the names getter caches its result while the stack is locked
        self._erase_cache()
        if names is None:
            for td in self.tensordicts:
                td.names = None
            self._td_dim_name = None
            self._empty_stack_names = None
            return
        # An empty stack has no members, so any list that reaches the stack
        # dim is kept. With members, the stack dim name may not be one the
        # members use after the rename, as on a TensorDict: undo the rename
        # if it is, or if a rename_ fails. A name the members use only after
        # the rename was accepted before 0.15, so it warns until 0.17.
        names_list = list(names)
        stack_name = names_list.pop(self.stack_dim)
        taken = stack_name is not None and any(
            td._check_dim_name(stack_name) for td in self.tensordicts
        )
        member_dims = self.batch_dims - 1
        if (
            len(names_list) != member_dims
            and self.tensordicts
            and sum(n is None for n in names_list) == member_dims
        ):
            # each member would drop these names and warn: warn once
            _warn_names_length(list(names), self.batch_dims)
            names_list = [None] * member_dims
        previous_stack_name = self._td_dim_name
        previous_empty_names = self._empty_stack_names
        renamed = []
        self._td_dim_name = stack_name
        if not self.tensordicts:
            self._empty_stack_names = names_list
        try:
            for td in self.tensordicts:
                renamed.append((td, _names_snapshot(td)))
                td._set_names(names_list)
            # The rename gives the members names_list and keeps the names of
            # the dims their nested tensordicts add, so a name free before
            # the rename is taken after it only if it is in names_list.
            if taken:
                if stack_name in names_list or any(
                    td._check_dim_name(stack_name) for td in self.tensordicts
                ):
                    raise ValueError(
                        f"The dimension name {stack_name} is already taken."
                    )
            elif (
                self.tensordicts and stack_name is not None and stack_name in names_list
            ):
                _warn_stack_dim_name_taken(stack_name)
        except Exception:
            self._td_dim_name = previous_stack_name
            self._empty_stack_names = previous_empty_names
            # A member may be in the stack twice: its first snapshot is the
            # one taken before any rename, so restore it last.
            for td, snapshot in reversed(renamed):
                _restore_names(td, snapshot)
            raise

    def _rename_subtds(self, names):
        # remove the name of the stack dim
        names = list(names)
        del names[self.stack_dim]
        for td in self.tensordicts:
            td.names = names

    # Override: the names are stored on the members and the stack dim.
    def _has_names(self):
        if not self.tensordicts:
            return self._empty_stack_names is not None
        return all(td._has_names() for td in self.tensordicts)

    @property
    def _has_non_tensor(self):
        # TensorDictBase._has_non_tensor would stack every leaf, which is slow
        # and raises for heterogeneous shapes. A key of the stack is a key of
        # every member, so the first member is enough to know that the stack
        # has no non-tensor entry.
        if not self.tensordicts:
            return False
        return self.tensordicts[0]._has_non_tensor

    # Override: the names are stored on the members and the stack dim.
    def _erase_names(self):
        self._erase_cache()
        self._td_dim_name = None
        self._empty_stack_names = None
        for td in self.tensordicts:
            td._erase_names()

    # Override: gives -1 for the dims where the shapes of the members differ.
    def get_item_shape(self, key):
        """Returns the shape of an entry of the lazy stack, with ``-1`` where the members differ.

        The shape of a tensor entry is read from the members without stacking
        them. Other entries are read with :meth:`get`, which stacks them.

        Args:
            key (NestedKey): the key of the entry.

        Raises:
            KeyError: if the stack has no entry at ``key``, or only some of
                its members have one.

        Examples:
            >>> import torch
            >>> from tensordict import LazyStackedTensorDict, TensorDict
            >>> td = LazyStackedTensorDict(
            ...     TensorDict(a=torch.zeros(3)), TensorDict(a=torch.zeros(4))
            ... )
            >>> td.get_item_shape("a")
            torch.Size([2, -1])
        """
        leaf = self._plain_leaf(key)
        if leaf is not None:
            return leaf[0]
        try:
            item = self.get(key, NO_DEFAULT)
            return item.shape
        except RuntimeError as err:
            if re.match(
                _STACK_ERROR,
                str(err),
            ):
                shape = None
                for td in self.tensordicts:
                    if shape is None:
                        shape = list(td.get_item_shape(key))
                    else:
                        _shape = td.get_item_shape(key)
                        if len(shape) != len(_shape):
                            shape = [-1]
                            return torch.Size(shape)
                        shape = [
                            s1 if s1 == s2 else -1
                            for (s1, s2) in _zip_strict(shape, _shape)
                        ]
                shape.insert(self.stack_dim, len(self.tensordicts))
                return torch.Size(shape)
            else:
                raise err

    def _plain_leaf(self, key):
        """Returns the shape of entry ``key`` and the members' tensors, without stacking them.

        The shape is the one :meth:`get_item_shape` gives, with -1 for the
        dims where the members differ. Returns ``None`` if the entry is not a
        plain tensor in every member, or if a hook changes what :meth:`get`
        returns.
        """
        if (
            not isinstance(key, str)
            or not self.tensordicts
            or self._hook_out is not None
            or self._is_vmapped
        ):
            return None
        shapes, tensors = [], []
        for td in self.tensordicts:
            if isinstance(td, LazyStackedTensorDict):
                leaf = td._plain_leaf(key)
                if leaf is None:
                    return None
                shapes.append(leaf[0])
                tensors.extend(leaf[1])
                continue
            tensor = td._get_str(key, None)
            if not _is_plain_tensor(tensor):
                return None
            shapes.append(tensor.shape)
            tensors.append(tensor)
        shape = list(shapes[0])
        for other in shapes[1:]:
            if len(shape) != len(other):
                return torch.Size([-1]), tensors
            shape = [s1 if s1 == s2 else -1 for (s1, s2) in zip(shape, other)]
        shape.insert(self.stack_dim, len(self.tensordicts))
        return torch.Size(shape), tensors

    # Override: the members must agree.
    def is_shared(self) -> bool:
        are_shared = [td.is_shared() for td in self.tensordicts]
        are_shared = [value for value in are_shared if value is not None]
        if not len(are_shared):
            return False
        if any(are_shared) and not all(are_shared):
            raise RuntimeError(
                f"tensordicts shared status mismatch, got {sum(are_shared)} "
                f"shared tensordicts and "
                f"{len(are_shared) - sum(are_shared)} non shared tensordict "
            )
        return all(are_shared)

    # Override: the members must agree.
    def is_memmap(self) -> bool:
        are_memmap = [td.is_memmap() for td in self.tensordicts]
        if any(are_memmap) and not all(are_memmap):
            raise RuntimeError(
                f"tensordicts memmap status mismatch, got {sum(are_memmap)} "
                f"memmap tensordicts and "
                f"{len(are_memmap) - sum(are_memmap)} non memmap tensordict "
            )
        return bool(are_memmap) and are_memmap[0]

    def _reset_batch_size(
        self,
        td0: TensorDictBase,
        tensordicts: list[TensorDictBase],
        device: torch.device,
        num_tds: int,
        strict_shape: bool,
    ):
        _batch_size = td0.batch_size
        stack_dim = self.stack_dim

        # This runs for every member of every stack that is built. In eager mode,
        # a stack whose first member's type is exactly TensorDict takes the first
        # loop, which reads the batch size and the device of each member whose
        # type is exactly TensorDict from its attributes: they are what the two
        # properties return. The checks that follow the reads are the same in
        # both loops: keep them identical.
        if num_tds > 1:
            if type(td0) is TensorDict and not is_compiling():
                for td in tensordicts[1:]:
                    if type(td) is TensorDict:
                        _bs = td._batch_size
                        _device = td._device
                    else:
                        if not is_tensor_collection(td):
                            raise TypeError(
                                "Expected all inputs to be TensorDictBase instances but got "
                                f"{type(td)} instead."
                            )
                        _bs = td.batch_size
                        _device = td.device
                    if device != _device:
                        raise RuntimeError(
                            f"devices differ, got {device} and {_device}"
                        )
                    if _bs != _batch_size:
                        if strict_shape or len(_bs) != len(_batch_size):
                            raise RuntimeError(
                                f"batch sizes in tensordicts differs, LazyStackedTensorDict "
                                f"cannot be created. Got td[0].batch_size={_batch_size} "
                                f"and td[i].batch_size={_bs}. If the length match and you wish "
                                f"to stack these tensordicts, set strict_shape to False."
                            )
                        else:
                            _batch_size = torch.Size(
                                [
                                    s if _bs[i] == s else -1
                                    for i, s in enumerate(_batch_size)
                                ]
                            )
            else:
                for td in tensordicts[1:]:
                    if not is_tensor_collection(td):
                        raise TypeError(
                            "Expected all inputs to be TensorDictBase instances but got "
                            f"{type(td)} instead."
                        )
                    _bs = td.batch_size
                    _device = td.device
                    if device != _device:
                        raise RuntimeError(
                            f"devices differ, got {device} and {_device}"
                        )
                    if _bs != _batch_size:
                        if strict_shape or len(_bs) != len(_batch_size):
                            raise RuntimeError(
                                f"batch sizes in tensordicts differs, LazyStackedTensorDict "
                                f"cannot be created. Got td[0].batch_size={_batch_size} "
                                f"and td[i].batch_size={_bs}. If the length match and you wish "
                                f"to stack these tensordicts, set strict_shape to False."
                            )
                        else:
                            _batch_size = torch.Size(
                                [
                                    s if _bs[i] == s else -1
                                    for i, s in enumerate(_batch_size)
                                ]
                            )
        self._batch_size = self._compute_batch_size(_batch_size, stack_dim, num_tds)

    def _reset_member_batch_size(self) -> None:
        # the members may have changed their batch size, for instance through
        # update(..., update_batch_size=True)
        tensordicts = self.tensordicts
        if tensordicts:
            td0 = tensordicts[0]
            batch_size = td0.batch_size
            # a loop rather than all(): this runs on every such update
            for td in tensordicts:
                if td.batch_size != batch_size:
                    self._reset_batch_size(
                        td0, tensordicts, td0.device, len(tensordicts), False
                    )
                    break
            else:
                self._batch_size = self._compute_batch_size(
                    batch_size, self.stack_dim, len(tensordicts)
                )
            if self._is_vmapped:
                # the batch size of a vmapped stack leaves out the stack dim
                self._batch_size = torch.Size(
                    [s for i, s in enumerate(self._batch_size) if i != self.stack_dim]
                )

    @staticmethod
    def _compute_batch_size(
        batch_size: torch.Size, stack_dim: int, num_tds: int
    ) -> torch.Size:
        s = list(batch_size)
        s.insert(stack_dim, num_tds)
        return torch.Size(s)

    def _set_str(
        self,
        key: NestedKey,
        value: dict[str, CompatibleType] | CompatibleType,
        *,
        inplace: bool,
        validated: bool,
        ignore_lock: bool = False,
        non_blocking: bool = False,
    ) -> Self:
        try:
            inplace = self._convert_inplace(inplace, key)
        except KeyError as e:
            raise KeyError(
                "setting a value in-place on a stack of TensorDict is only "
                "permitted if all members of the stack have this key in "
                "their register."
            ) from e
        if inplace and _td_base._PACKED is not None:
            # before a member is written
            _td_base._check_packed_write(self, {key: value})
        assign_list = isinstance(value, list) and list_to_stack()
        if not validated:
            if assign_list:
                # Each member takes one tensor of a ragged tensor list, so
                # keep it a list rather than a NonTensorStack.
                value = _convert_list_to_stack(value, wrap_ragged=False)[0]
            if assign_list and isinstance(value, list):
                # The members validate the tensors when they need a device.
                validated = self.device is None
            else:
                value = self._validate_value(
                    value,
                    non_blocking=non_blocking,
                    check_shape=not assign_list,
                    key=key,
                )
                validated = True
        if self._is_vmapped:
            value = self._hook_in(value)
        if isinstance(value, list):
            if self.stack_dim == 0:
                values = list(value)
            else:
                values = _recursive_unbind_list(value, self.stack_dim)
        elif _is_unbatched(value):
            values = self._unbatched_member_values(value)
        else:
            values = value.unbind(self.stack_dim)
        for tensordict, item in _zip_strict(self.tensordicts, values):
            tensordict._set_str(
                key,
                item,
                inplace=inplace,
                validated=validated,
                ignore_lock=ignore_lock,
                non_blocking=non_blocking,
            )
        return self

    def _set_tuple(
        self,
        key: NestedKey,
        value: dict[str, CompatibleType] | CompatibleType,
        *,
        inplace: bool,
        validated: bool,
        non_blocking: bool = False,
    ) -> Self:
        if len(key) == 1:
            return self._set_str(
                key[0],
                value,
                inplace=inplace,
                validated=validated,
                non_blocking=non_blocking,
            )
        if "rows" in key and _packed_above(self, key):
            raise NotImplementedError(_NO_PACKED_MEMBERS)
        if inplace is not False and (_td_base._PACKED is not None):
            _td_base._check_packed_write(self, {key: value})
        # if inplace is not False:  # inplace could be None
        #     # we don't want to end up in the situation where one tensordict has
        #     # inplace=True and another one inplace=False because inplace was loose.
        #     # Worse could be writing with inplace=True up until some level then to
        #     # realize the key is missing in one td, raising an exception and having
        #     # messed up the data. Hence we must start by checking if the key
        #     # is present.
        #     has_key = key in self.keys(True)
        #     if inplace is True and not has_key:  # inplace could be None
        #         raise KeyError(
        #             TensorDictBase.KEY_ERROR.format(
        #                 key, type(self).__name__, sorted(self.keys())
        #             )
        #         )
        #     inplace = has_key
        if not validated:
            value = self._validate_value(value, non_blocking=non_blocking, key=key)
            validated = True
        if self._is_vmapped:
            value = self._hook_in(value)
        if _is_unbatched(value):
            values = self._unbatched_member_values(value)
        else:
            values = value.unbind(self.stack_dim)
        # set_ warns once, not once per member, if the members lack the first
        # entry of the key and create it
        outermost = (
            inplace is True
            and not is_dynamo_compiling()
            and getattr(_SET_MEMBERS_CALL, "warned", None) is None
        )
        if outermost:
            _SET_MEMBERS_CALL.warned = False
        try:
            for tensordict, item in _zip_strict(self.tensordicts, values):
                tensordict._set_tuple(
                    key,
                    item,
                    inplace=inplace,
                    validated=validated,
                    non_blocking=non_blocking,
                )
        finally:
            if outermost:
                _SET_MEMBERS_CALL.warned = None
        return self

    # Override: each member keeps or replaces its own entry on the path.
    def _create_nested_tuple(self, key):
        # A stack of plain TensorDicts, files, TensorDictParams, or such stacks
        # hands the key to each member, which keeps or replaces its own entry
        # at key[0]. Any other stack replaces each level: a NonTensorStack, or a
        # stack with a view of a file, or with a file that would lose an entry.
        # There, set() keeps what the file holds.
        if len(key) == 1 or not (
            self._hands_nested_key_to_members() or _creates_nested_path(self, key)
        ):
            return super()._create_nested_tuple(key)
        for td in self.tensordicts:
            td._create_nested_tuple(key)

    def _hands_nested_key_to_members(self) -> bool:
        return all(
            type(td) is TensorDict
            or (type(td) is LazyStackedTensorDict and td._hands_nested_key_to_members())
            for td in self.tensordicts
        )

    def _unbatched_member_values(self, value: Tensor) -> list[Tensor]:
        """The ``UnbatchedTensor`` ``value`` for each member, as ``unbind`` gives it.

        The stack dim does not apply to it: it belongs to the whole stack, so
        each member holds an alias of it with the batch size of the member.
        """
        return [
            _unbatched_with_batch_size(value, td.batch_size) for td in self.tensordicts
        ]

    def _split_index(self, index: IndexType) -> _SplitIndex:
        """Read ``index`` as indices of the members of the stack that it reaches.

        The members are indexed as torch would index the dense stack. The
        element of the index that indexes the stack dim decides how:

        * An int selects one member (``_MEMBER``). Torch applies ints first,
          so the member takes the rest of the index.
        * A slice selects members, which take the rest of the index
          (``_STACK``). Their results are stacked along ``dim``, the output dim
          of the stack dim. If advanced indices are on both sides of the
          slice, it is replaced by ``None`` (``keepdim``): without a slice or
          ``None`` between them, the advanced indices would no longer be
          separated.
        * An advanced index makes the stack dim a dim of the advanced block,
          of shape ``shape``, which takes the output dims from ``dim`` on
          (``_GATHER``). Each element of the block may come from a different
          member: ``positions`` lists the flat positions of the block that come
          from the member. If other advanced indices use dims (``block``), the
          member takes their values at these positions, and ``True`` in place
          of the advanced index of the stack dim. ``True`` uses no dim and
          keeps the advanced indices where they are, so the result of the
          member has the block as one dim, at ``dim``. Otherwise, the member
          takes the slices, ints and ``None`` of the index, and its result is
          the element at each of its positions.

        ``parts`` has a ``(member, member_index, positions)`` for each member
        that the index reaches. ``member_index`` is ``None`` if it keeps the
        whole member.
        """
        if not isinstance(index, tuple):
            index = (index,)
        index = _expand_ellipsis(index, self.batch_dims)
        elements = []  # (kind, element, first dim used)
        dim = 0
        position = None  # of the element that indexes the stack dim
        for element in index:
            kind, num_dims, element = _read_element(element)
            if dim <= self.stack_dim < dim + num_dims:
                position = len(elements)
            elements.append((kind, element, dim))
            dim += num_dims
        if dim > self.batch_dims:
            raise IndexError(
                f"too many indices for a tensordict with batch size {self.batch_size}"
            )
        # torch checks that a mask has the shape of the dims it indexes, which
        # the members cannot do once the mask is read as indices
        for kind, element, first in elements:
            if kind != _MASK:
                continue
            for i, size in enumerate(element.shape):
                if size != self.batch_size[first + i]:
                    raise IndexError(
                        f"The shape of the mask {list(element.shape)} at index {i} "
                        "does not match the shape of the indexed tensor "
                        f"{list(self.batch_size)} at index {first + i}"
                    )
        if position is None:
            # the index does not reach the stack dim
            elements.extend(
                (_SLICE, slice(None), d) for d in range(dim, self.stack_dim + 1)
            )
            position = len(elements) - 1
        kind, element, first = elements[position]
        num_members = len(self.tensordicts)
        if kind == _INT:
            if isinstance(element, ftdim.Dim):
                raise ValueError(
                    "Cannot index a lazy stacked tensordict along the stack dimension with "
                    "a first-class dimension index. Consider consolidating the tensordict first "
                    "using `tensordict.contiguous()`."
                )
            try:
                member = operator.index(element)
            except TypeError:
                raise TypeError(f"Invalid index type: {type(element)}.") from None
            if not -num_members <= member < num_members:
                raise IndexError(
                    f"index {member} is out of bounds for the stack dim of size {num_members}"
                )
            member_index = tuple(
                element for i, (_, element, _) in enumerate(elements) if i != position
            )
            # Under torch.compile, Dynamo reads the arguments of a class call
            # as constants if it can, which fixes the SymInt bounds of the
            # slices of the member index: the parts are added after the split
            # is made.
            split = _SplitIndex(_MEMBER, [])
            split.parts.append(
                (member % num_members, _whole_or_index(member_index), None)
            )
            return split
        advanced = [i for i, (kind, _, _) in enumerate(elements) if kind >= _INDEX]
        separated = bool(advanced) and any(
            kind in (_SLICE, _NONE)
            for kind, _, _ in elements[advanced[0] + 1 : advanced[-1]]
        )
        if kind == _SLICE:
            # the slices and None before the stack dim give one output dim each
            dim = sum(kind in (_SLICE, _NONE) for kind, _, _ in elements[:position])
            keepdim = False
            if advanced:
                if separated or advanced[0] < position:
                    dim += max(
                        _advanced_ndim(kind, element)
                        for kind, element, _ in (elements[i] for i in advanced)
                    )
                keepdim = advanced[0] < position < advanced[-1]
            member_index = _whole_or_index(
                tuple(element for _, element, _ in elements[:position])
                + ((None,) if keepdim else ())
                + tuple(element for _, element, _ in elements[position + 1 :])
            )
            # the parts are added after the split is made, as for _MEMBER, and
            # with a loop: before Python 3.12 a list comprehension runs in a
            # frame of its own, and Dynamo reads the member index it closes
            # over as a constant
            split = _SplitIndex(_STACK, [], dim=dim, keepdim=keepdim)
            parts = split.parts
            for member in range(num_members)[element]:
                parts.append((member, member_index, None))
            return split
        # The advanced indices as integer indices, one for each dim they use.
        # A scalar bool is a mask of one dim, of size 1 or 0, that uses no dim.
        components = {}
        for i in advanced:
            kind, element, _ = elements[i]
            if kind == _MASK:
                components[i] = torch.as_tensor(element).nonzero().unbind(-1)
            elif kind == _BOOL:
                components[i] = (torch.zeros(int(element), dtype=torch.long),)
            else:
                components[i] = (torch.as_tensor(element),)
        shapes = [component.shape for i in advanced for component in components[i]]
        shape = shapes[0] if len(shapes) == 1 else torch.broadcast_shapes(*shapes)
        stack_component = components[position][self.stack_dim - first]
        # the flat positions of the block that come from each member
        positions = {}
        # In eager code a list or range of ints is read as it is, which is
        # faster than tolist(). Under torch.compile it goes through tolist(),
        # which breaks the graph: compiled in one graph, a write of a list
        # read of the same stack skipped the memory check of _split_value and
        # wrote the wrong rows (#3927). A list of one item keeps tolist().
        members = None
        stack_element = elements[position][1]
        is_list = type(stack_element) is list or type(stack_element) is range
        if is_list and len(stack_element) != 1 and not is_dynamo_compiling():
            members = [*stack_element]
            for member in members:
                if type(member) is not int:
                    members = None
                    break
            # a str elsewhere in the index is read as an int: such an index
            # keeps tolist() too
            for kind, element, _ in elements:
                if kind == _INT and isinstance(element, (tuple, str)):
                    members = None
                    break
        if members is None:
            members = stack_component.expand(shape).reshape(-1).tolist()
        else:
            # the list is 1-d and not of length 1, so it spans the last dim of
            # the block and repeats over the others
            if len(shape) > 1:
                members = members * shape[:-1].numel()
        for flat_position, member in enumerate(members):
            if not -num_members <= member < num_members:
                raise IndexError(
                    f"index {member} is out of bounds for the stack dim of size "
                    f"{num_members}"
                )
            positions.setdefault(member % num_members, []).append(flat_position)
        # whether an advanced index uses another dim than the stack dim
        block = any(
            elements[i][0] != _BOOL and (i != position or len(components[i]) > 1)
            for i in advanced
        )
        dim = (
            0
            if separated
            else sum(kind in (_SLICE, _NONE) for kind, _, _ in elements[: advanced[0]])
        )
        if not block:
            member_index = _whole_or_index(
                tuple(element for kind, element, _ in elements if kind < _INDEX)
            )
            parts = [
                (member, member_index, member_positions)
                for member, member_positions in positions.items()
            ]
            return _SplitIndex(_GATHER, parts, dim=dim, shape=shape)
        flat_components = {
            i: [component.expand(shape).reshape(-1) for component in components[i]]
            for i in advanced
        }
        parts = []
        for member, member_positions in positions.items():
            where = torch.tensor(member_positions)
            member_index = []
            for i, (kind, element, first) in enumerate(elements):
                if kind < _INDEX or kind == _BOOL:
                    member_index.append(element)
                    continue
                for d, component in enumerate(flat_components[i], first):
                    member_index.append(
                        True if d == self.stack_dim else component[where]
                    )
            parts.append((member, tuple(member_index), member_positions))
        return _SplitIndex(_GATHER, parts, dim=dim, shape=shape, block=True)

    def _split_value(
        self,
        index: IndexType,
        value,
        keys_to_update=None,
        *,
        own_keys: bool | None = None,
    ):
        """Yield the ``(member, member_index, piece)`` that writing ``value`` at ``index`` writes, as ``member[member_index] = piece``.

        ``value`` has the batch dims of the result of ``index``. See
        :meth:`_split_index`. If only the entries of ``keys_to_update`` are
        written, code that Dynamo traces does not copy the value. For
        ``own_keys``, see :func:`_overwrites_rows`.
        """
        split = self._split_index(index)
        rows = None
        if (
            len(split.parts) > 1
            and is_tensor_collection(value)
            and not is_dynamo_compiling()
        ):
            # The pieces are written one member after another. If the value
            # shares memory with these members, as a read of this stack does,
            # a later piece would be read after an earlier one overwrote it.
            exporting = is_compiling()
            destination = set()
            source = set()
            try:
                for member, _, _ in split.parts:
                    _collect_memory(self.tensordicts[member], destination, exporting)
                _collect_memory(value, source, exporting)
            except RuntimeError:
                # The tensors of torch.vmap and torch.func, and wrapper
                # subclasses such as DTensor, have no address, so any of them
                # may share memory (#4048). Unlike clone(), this copy keeps the
                # gradient of a nested TensorDictParams.
                value = value._fast_apply(torch.clone)
            else:
                if not destination.isdisjoint(source):
                    value = value.clone()
        elif (
            split.kind == _STACK
            and is_dynamo_compiling()
            and keys_to_update is None
            and isinstance(value, LazyStackedTensorDict)
            and value.stack_dim == split.dim
        ):
            # Dynamo cannot trace the storage of a tensor, but it knows which
            # members a slice of this stack holds. Not clone(): on torch 2.11,
            # it cannot trace the copy of non-tensor data.
            sources = value.tensordicts
            dests = [self.tensordicts[i] for i, _, _ in split.parts]
            if _overwrites_rows(
                sources,
                dests,
                # at an index of the rows, the same for all parts, update_at_
                # goes through the keys of the value
                own_keys and all(part is None for _, part, _ in split.parts[:1]),
            ):
                if _holds_plain_tensors(value):
                    value = value._fast_apply(torch.clone)
            elif (
                own_keys is False
                and _shares_new_entry(sources, dests)
                and _holds_plain_tensors(value)
            ):
                # a row that is written to itself stays: a write can raise,
                # as for a leaf that requires grad
                rows = [
                    source if source is dest else source._fast_apply(torch.clone)
                    for source, dest in zip(sources, dests)
                ]
        if split.kind == _MEMBER:
            ((member, member_index, _),) = split.parts
            yield member, member_index, value
        elif split.kind == _STACK:
            for (member, member_index, _), piece in _zip_strict(
                split.parts, rows or value.unbind(split.dim)
            ):
                if split.keepdim:
                    piece = piece.unsqueeze(split.dim)
                yield member, member_index, piece
        else:
            if not split.block and len(split.shape) == 1:
                pieces = value.unbind(split.dim)
            for member, member_index, positions in split.parts:
                if split.block:
                    where = _unravel(torch.tensor(positions), split.shape)
                    piece = value[(slice(None),) * split.dim + where]
                elif len(split.shape) == 1:
                    # the last write to the member wins, as in torch
                    piece = pieces[positions[-1]]
                else:
                    where = _unravel(positions[-1], split.shape)
                    piece = value[(slice(None),) * split.dim + where]
                yield member, member_index, piece

    def _empty_getitem_result(self, index: IndexType, stack_dim: int) -> TensorDictBase:
        """Build the result of an index that selects no element along the stack dim.

        A lazy stack of such a selection would have no members, and so no keys,
        and the operations that read the structure of a stack from its members
        fail on it. The result is instead what the index gives on a dense copy
        of the stack: a tensordict with the keys, batch size and names of a
        dense result. No data is copied: the index is applied to the first
        member, repeated along the stack dim with ``expand``. Only the keys
        that all members share are kept, as in :meth:`to_tensordict`, and
        members that differ in shape give the shapes of the first member.
        ``torch.cat`` with sibling lazy stacks still returns a lazy stack.

        A non-tensor stack, or a stack without members, gives a lazy stack
        without members. ``_new_lazy_unsafe`` re-inserts the stack dim into the
        batch size it is given, so it must receive the constituents' batch size
        (the result's batch size with ``stack_dim`` removed), not the result's.
        """
        if self.tensordicts and not is_non_tensor(self):
            td = self.tensordicts[0]
            if self._has_exclusive_keys:
                td = td.select(*self.keys(True))
            td = td.unsqueeze(self.stack_dim)
            if self._td_dim_name is not None:
                names = td.names
                names[self.stack_dim] = self._td_dim_name
                td.names = names
            shape = list(td.batch_size)
            shape[self.stack_dim] = len(self.tensordicts)
            return td.expand(shape)[index]
        batch_size = _getitem_batch_size(self.batch_size, index)
        constituent_batch_size = torch.Size(
            tuple(batch_size[:stack_dim]) + tuple(batch_size[stack_dim + 1 :])
        )
        names = self.names
        if names is not None and len(names) == len(batch_size):
            names = names[:stack_dim] + names[stack_dim + 1 :]
            if not any(name is not None for name in names):
                names = None
        else:
            names = None
        return self._new_lazy_unsafe(
            stack_dim=stack_dim,
            device=self.device,
            names=names,
            batch_size=constituent_batch_size,
        )

    def _set_at_str(
        self,
        key,
        value,
        index,
        *,
        validated,
        non_blocking: bool,
        warn_cast: bool = True,
    ):
        if not self._is_vmapped and self._ellipsis_covers_entry_dims(key, index):
            # torch reads the index on the entry, where the Ellipsis also
            # covers the dims after the batch dims: write through the stacked
            # entry, as a tensordict writes to its entry
            entry = self._get_str(key, NO_DEFAULT)
            entry[index] = value
            self._set_str(
                key, entry, inplace=True, validated=True, non_blocking=non_blocking
            )
            return self
        if not validated and not self._is_vmapped and isinstance(value, numbers.Number):
            # each member writes a Python scalar in the dtype of its entry, as
            # torch does. A non-tensor entry casts it to a tensor: only the
            # first member warns, once for the whole stack.
            self._set_at_members(
                key,
                value,
                index,
                validated=False,
                non_blocking=non_blocking,
                warn_cast=warn_cast,
            )
            return self
        converted = False
        original = None
        if not validated:
            original = value
            converted = not is_tensor_collection(value)
            value = self._validate_value(
                value, check_shape=False, non_blocking=non_blocking
            )
            validated = True
        if self._is_vmapped:
            value = self._hook_in(value)
        # give the value the batch dims of the result of the index, to which
        # it broadcasts
        ragged = False
        try:
            batch_size = _getitem_batch_size(self.batch_size, index)
            if (
                is_dynamo_compiling()
                and _has_minus_one(self.batch_size)
                and _slices_ragged_dim(self.batch_size, index)
                # a tensordict-like value keeps the path it takes on main
                and not is_tensor_collection(value)
            ):
                # the ValueError that slice.indices raises in eager mode
                raise ValueError("length should not be negative")
        except ValueError as err:
            if not _has_minus_one(self.batch_size) or (
                # the members may skip the non-tensor leaves of a tensordict
                not converted and is_tensor_collection(value) and value._has_non_tensor
            ):
                raise
            # a slice of a ragged dim: each member checks its own piece
            ragged = True
            ragged_error = err
            batch_size = _ragged_getitem_batch_size(self.batch_size, index)
        if is_tensor_collection(value):
            if converted and is_tensorclass(value) and is_non_tensor(value):
                # the data was converted to a NonTensorData with the batch
                # size of self: give it the batch size of the index, which
                # expand cannot reach from there. A sliced ragged dim gets
                # size 1, which each member expands to its own rows.
                if ragged:
                    batch_size = [1 if size == -1 else size for size in batch_size]
                value = value.empty(batch_size=batch_size)
            elif value.batch_size[: len(batch_size)] != batch_size:
                # expand cannot add a leading dim of size -1
                if (
                    ragged
                    and -1 in batch_size[: max(0, len(batch_size) - value.batch_dims)]
                ):
                    raise ragged_error
                value = value.expand(batch_size)
            if _td_base._PACKED is not None:
                _td_base._check_packed_write(self, {key: value}, index)
        else:
            entry, entry_batch_dims = self._member_entry(key)
            if entry is None:
                raise KeyError(
                    _KEY_ERROR.format(key, type(self).__name__, sorted(self.keys()))
                )
            if is_tensor_collection(entry) and not is_non_tensor(entry):
                # the value is written to each entry of the nested tensordicts
                if (
                    warn_cast
                    and isinstance(original, _SET_AT_CAST_TYPES)
                    and entry._has_non_tensor
                    and not (self._is_shared or self._is_memmap)
                ):
                    _warn_set_at_cast(None, original)
                self._get_str(key, NO_DEFAULT)[index] = value
                return self
            if (
                warn_cast
                and getattr(type(entry), "_is_non_tensor", False)
                and isinstance(original, _SET_AT_CAST_TYPES)
                # shared and memmap members refuse the write
                and not (self._is_shared or self._is_memmap)
            ):
                _warn_set_at_cast(key, original)
            feature_ndim = entry.ndim
            if not _is_unbatched(entry):
                feature_ndim -= entry_batch_dims
            if value.numel() == 1 or value.ndim <= feature_ndim or is_non_tensor(entry):
                # The value is the same for every element, so each member
                # writes it as it is, as torch does. torch casts a value of one
                # element to the dtype of the entry, but not an expanded one.
                # A non-tensor entry holds the whole value in each element, as
                # in a tensordict.
                self._set_at_members(
                    key, value, index, validated=validated, non_blocking=non_blocking
                )
                return self
            ndim = len(batch_size) + feature_ndim
            # torch ignores the leading dims of size 1 of a value
            while value.ndim > ndim and value.shape[0] == 1:
                value = value.squeeze(0)
            value = value[(None,) * (ndim - value.ndim)]
            value = value.expand((*batch_size, *value.shape[len(batch_size) :]))
        for member, member_index, piece in self._split_value(index, value):
            self.tensordicts[member]._set_at_str(
                key,
                piece,
                () if member_index is None else member_index,
                validated=validated,
                non_blocking=non_blocking,
            )
        return self

    def _ellipsis_covers_entry_dims(self, key: str, index: IndexType) -> bool:
        """Whether an Ellipsis of ``index`` covers dims of the tensor entry ``key`` after the batch dims.

        Torch reads the Ellipsis on the whole entry, so if other elements come
        after it, it covers the dims of the entry that follow the batch dims.
        """
        if not isinstance(index, tuple) or not any(
            element is Ellipsis for element in index[:-1]
        ):
            return False
        entry, entry_batch_dims = self._member_entry(key)
        return (
            isinstance(entry, Tensor)
            and not _is_unbatched(entry)
            and entry.ndim > entry_batch_dims
        )

    def _set_at_members(
        self, key, value, index, *, validated, non_blocking: bool, warn_cast=False
    ):
        """Write ``value``, the same for every element, at ``index`` of each member that the index reaches.

        With ``warn_cast``, the first member may warn of a cast to a tensor in
        a non-tensor entry, and the others do not.
        """
        for member, member_index, _ in self._split_index(index).parts:
            td = self.tensordicts[member]
            member_index = () if member_index is None else member_index
            # the members of a NonTensorStack are NonTensorData tensorclasses,
            # which do not have the attribute
            if getattr(type(td), "_set_at_warns_cast", False):
                td._set_at_str(
                    key,
                    value,
                    member_index,
                    validated=validated,
                    non_blocking=non_blocking,
                    warn_cast=warn_cast,
                )
                warn_cast = False
            else:
                td._set_at_str(
                    key,
                    value,
                    member_index,
                    validated=validated,
                    non_blocking=non_blocking,
                )

    def _member_entry(self, key: str):
        """The entry ``key`` of the first member that has it and the batch dims of that member, or ``(None, None)``."""
        for td in self.tensordicts:
            if isinstance(td, LazyStackedTensorDict):
                entry, batch_dims = td._member_entry(key)
            else:
                entry, batch_dims = td._get_str(key, None), td.batch_dims
            if entry is not None:
                return entry, batch_dims
        return None, None

    def _set_at_tuple(self, key, value, idx, *, validated, non_blocking: bool):
        if len(key) == 1:
            return self._set_at_str(
                key[0], value, idx, validated=validated, non_blocking=non_blocking
            )
        if "rows" in key and _packed_above(self, key):
            raise NotImplementedError(_NO_PACKED_MEMBERS)
        # write through a lazy stack of the tensordicts that hold the entry
        tds = []
        for td in self.tensordicts:
            tds.append(td.get(key[:-1]))
        td = LazyStackedTensorDict(*tds, stack_dim=self.stack_dim)
        td._hook_out = self._hook_out
        td._hook_in = self._hook_in
        if self._is_vmapped:
            if not validated:
                value = self._validate_value(
                    value, check_shape=False, non_blocking=non_blocking
                )
                validated = True
            value = self._hook_in(value)
        # otherwise the value is validated where it is written, which keeps a
        # Python scalar for the members to cast to the dtype of their entry
        td._set_at_str(
            key[-1], value, idx, validated=validated, non_blocking=non_blocking
        )
        return self

    def _legacy_unsqueeze(self, dim: int) -> Self:
        if dim < 0:
            dim = self.batch_dims + dim + 1

        if (dim > self.batch_dims) or (dim < 0):
            raise RuntimeError(
                f"unsqueezing is allowed for dims comprised between "
                f"`-td.batch_dims` and `td.batch_dims` only. Got "
                f"dim={dim} with a batch size of {self.batch_size}."
            )
        if dim <= self.stack_dim:
            stack_dim = self.stack_dim + 1
        else:
            dim = dim - 1
            stack_dim = self.stack_dim
        return type(self)(
            *(tensordict.unsqueeze(dim) for tensordict in self.tensordicts),
            stack_dim=stack_dim,
            stack_dim_name=self._td_dim_name,
        )

    def _legacy_squeeze(self, dim: int | None = None) -> Self:
        """Squeezes all tensors for a dimension comprised in between `-td.batch_dims+1` and `td.batch_dims-1` and returns them in a new tensordict.

        Args:
            dim (Optional[int]): dimension along which to squeeze. If dim is None, all singleton dimensions will be squeezed. dim is None by default.

        """
        if dim is None:
            size = self.size()
            if len(self.size()) == 1 or size.count(1) == 0:
                return self
            first_singleton_dim = size.index(1)
            return self.squeeze(first_singleton_dim).squeeze()

        if dim < 0:
            dim = self.batch_dims + dim

        if self.batch_dims and (dim >= self.batch_dims or dim < 0):
            raise RuntimeError(
                f"squeezing is allowed for dims comprised between 0 and "
                f"td.batch_dims only. Got dim={dim} and batch_size"
                f"={self.batch_size}."
            )

        if dim >= self.batch_dims or self.batch_size[dim] != 1:
            return self
        if dim == self.stack_dim:
            return self.tensordicts[0]
        elif dim < self.stack_dim:
            stack_dim = self.stack_dim - 1
        else:
            dim = dim - 1
            stack_dim = self.stack_dim
        return type(self)(
            *(tensordict.squeeze(dim) for tensordict in self.tensordicts),
            stack_dim=stack_dim,
            stack_dim_name=self._td_dim_name,
        )

    def _unbind(self, dim: int) -> tuple[TensorCollection, ...]:
        if dim == self.stack_dim:
            return tuple(self.tensordicts)
        else:
            # return a stack of unbound tensordicts
            out = []
            new_dim = dim if dim < self.stack_dim else dim - 1
            new_stack_dim = (
                self.stack_dim if dim > self.stack_dim else self.stack_dim - 1
            )
            for td in self.tensordicts:
                out.append(td._unbind(new_dim))
            return tuple(
                self.lazy_stack(vals, new_stack_dim) for vals in _zip_strict(*out)
            )

    # Override: writes into each stacked tensordict, without a dense stack.
    def _stack_onto_(
        self,
        list_item: list[CompatibleType],
        dim: int,
    ) -> Self:
        if dim == self.stack_dim:
            if _has_packed(self):
                # before a member is written: the next one may not fit
                for source, tensordict_dest in _zip_strict(list_item, self.tensordicts):
                    _td_base._check_packed_write(
                        tensordict_dest, source, broadcasts=True
                    )
            for source, tensordict_dest in _zip_strict(list_item, self.tensordicts):
                tensordict_dest.update_(source)
        else:
            for i, td in enumerate(list_item):
                idx = (slice(None),) * dim + (i,)
                self.update_at_(td, idx)
        return self

    def _maybe_get_list(self, key):
        vals = []
        for td in self.tensordicts:
            if isinstance(td, LazyStackedTensorDict):
                val = td._maybe_get_list(key)
            else:
                val = td._get_str(key, None)
                if _is_tensor_collection(type(val)) and not _is_packed(type(val)):
                    return self._get_str(key, NO_DEFAULT)
                elif val is None:
                    return None
            vals.append(val)
        return vals

    # Override: stacks the leaves of the members directly, without building
    # the lazy sub-stacks and cloning the stacked leaves.
    def _to_tensordict(self, *, retain_none: bool | None) -> TensorDictBase:
        if self._hook_out is None and not self._is_vmapped:
            out = _dense_stack_members(self.tensordicts, self.stack_dim)
            # a sub-stack of a stack with a negative stack_dim can have a
            # batch size that its members and stack dim do not give
            if out is not None and out._batch_size == self._batch_size:
                return out
        out = self._dense_if_packed(
            lambda td: td.to_tensordict(retain_none=retain_none),
            self.tensordicts and self.tensordicts[0],
        )
        if out is not None:
            return out
        return TensorDictBase._to_tensordict(self, retain_none=retain_none)

    def _dense_if_packed(
        self, dense: Callable, like: Any, names: Sequence[str] | None = None
    ) -> Any:
        """The dense stack of the ``dense`` members if ``like`` holds ``Packed`` entries, which the stack does not join when it reads them, else ``None``.

        ``like`` is the first member for a result with the keys that all the
        members share, and else the stack. Without ``names``, the result has those
        of the stack if its members have names. Raises if the members have
        different keys.
        """
        if not _has_packed(like):
            return None
        # where() can give members of a tensorclass and plain ones
        members = [_unwrap(dense(td)) for td in self.tensordicts]
        _td_base._check_same_keys(members)
        out = torch.stack(members, self.stack_dim)
        names = names or self._maybe_names()
        if names != out._maybe_names():
            out._set_names(names)
        return out

    # Override: see _dense_if_packed.
    def _contiguous_outplace(self, canonical: bool) -> Self:
        if _td_base._PACKED is not None:
            out = self._dense_if_packed(
                lambda td: td.contiguous(), self.tensordicts and self.tensordicts[0]
            )
            if out is not None:
                return out
        return TensorDictBase._contiguous_outplace(self, canonical)

    @_cache_while_locked
    def _get_str(
        self,
        key: NestedKey,
        default: Any = NO_DEFAULT,
        *,
        as_list: bool = False,
        as_padded_tensor: bool = False,
        as_nested_tensor: bool = False,
        padding_side: str = "right",
        layout: torch.layout = None,
        padding_value: float | int | bool = 0.0,
    ) -> CompatibleType:
        # we can handle the case where the key is a tuple of length 1
        tensordicts = self.tensordicts
        tensors = []
        # The first members that are TensorDict instances and hold the key as
        # a plain tensor are read from their dicts: their _get_str would
        # return that leaf. The general path below reads the members that
        # are left, and stacks. Member 0 first: most keys that do not
        # qualify stop there.
        if tensordicts:
            first = tensordicts[0]
            if (
                type(first) is TensorDict
                and key in first._tensordict
                and type(first._tensordict[key]) is Tensor
                and as_list is False
                and as_padded_tensor is False
                and as_nested_tensor is False
                and self._hook_out is None
                and not is_compiling()
                and type(self) is LazyStackedTensorDict
                and self._hook_in is None
                and not self._is_vmapped
            ):
                for td in tensordicts:
                    if type(td) is not TensorDict:
                        break
                    leaf = td._tensordict.get(key)
                    if type(leaf) is not Tensor:
                        if leaf is None and default is None:
                            # The member's _get_str(key, None) returns None here,
                            # and the loop below returns it at once.
                            return default
                        break
                    tensors.append(leaf)
                else:
                    # every member was read: nothing is left for the loop below
                    tensordicts = ()
                if tensordicts:
                    tensordicts = islice(tensordicts, len(tensors), None)
        for td in tensordicts:
            # tensors.append(td._get_str(key, default=default))
            tensors.append(
                td._get_str(
                    key,
                    default=default,
                    as_list=as_list,
                    as_padded_tensor=as_padded_tensor,
                    as_nested_tensor=as_nested_tensor,
                    padding_side=padding_side,
                    layout=layout,
                    padding_value=padding_value,
                )
            )
            if (
                tensors[-1] is default
                and not isinstance(default, torch.Tensor)
                and not is_tensor_collection(default)
            ):
                # then we consider this default as non-stackable and return prematurly
                return default
        if as_list:
            # Only return as list if all items are plain tensors or non-tensor values
            # If they are TensorDicts/tensor collections, we need to stack them properly
            if all(
                isinstance(item, torch.Tensor) or not is_tensor_collection(item)
                for item in tensors
            ):
                return tensors
            # Otherwise, pass to lazy_stack to handle nested structures
        if as_nested_tensor:
            # If all collected items are plain tensors, convert directly to nested tensor
            if all(isinstance(item, torch.Tensor) for item in tensors):
                return _as_nested_tensor(tensors, layout)
            # Otherwise, pass to lazy_stack to handle nested structures
        if as_padded_tensor:
            # If all collected items are plain tensors, convert directly to padded tensor
            if all(isinstance(item, torch.Tensor) for item in tensors):
                return _pad_tensors(tensors, padding_value, padding_side)
            # Otherwise, pass to lazy_stack to handle nested structures
        try:
            out = self.lazy_stack(
                tensors,
                self.stack_dim,
                stack_dim_name=self._td_dim_name,
                as_list=as_list,
                as_padded_tensor=as_padded_tensor,
                as_nested_tensor=as_nested_tensor,
                padding_side=padding_side,
                layout=layout,
                padding_value=padding_value,
            )
            if _is_tensor_collection(type(out)):
                if isinstance(out, LazyStackedTensorDict):
                    # then it's a LazyStackedTD
                    out._hook_out = self._hook_out
                    out._hook_in = self._hook_in
                    out._is_vmapped = self._is_vmapped
                    incr = 0 if not self._is_vmapped else 1
                    out._batch_size = (
                        self._batch_size
                        + out.batch_size[(len(self._batch_size) + incr) :]
                    )
                elif is_tensorclass(out):
                    # then it's a tensorclass
                    out._tensordict._hook_out = self._hook_out
                    out._tensordict._hook_in = self._hook_in
                    out._tensordict._is_vmapped = self._is_vmapped
                    incr = 0 if not self._is_vmapped else 1
                    out._tensordict._batch_size = (
                        self._batch_size
                        + out._tensordict.batch_size[(len(self._batch_size) + incr) :]
                    )
                else:
                    raise RuntimeError
            elif _is_unbatched(out):
                out = _unbatched_with_batch_size(out, self.batch_size)
                if self._hook_out is not None:
                    out = self._hook_out(out)
            elif self._hook_out is not None:
                out = self._hook_out(out)
            return out
        except RuntimeError as err:
            if "stack expects each tensor to be equal size" in str(err):
                shapes = {_shape(tensor) for tensor in tensors}
                raise RuntimeError(
                    f"Found more than one unique shape in the tensors to be "
                    f"stacked ({shapes}). This is likely due to a modification "
                    f"of one of the stacked TensorDicts, where a key has been "
                    f"updated/created with an uncompatible shape. If the entries "
                    f"are intended to have a different shape, use "
                    f"get(key, as_nested_tensor=True) instead."
                )
            elif str(err).startswith(_STACK_ERROR):
                shapes = list(dict.fromkeys(_shape(tensor) for tensor in tensors))
                raise RuntimeError(
                    f"{_STACK_ERROR} under the key {key!r}: their shapes are "
                    f"{shapes}. To read them, pass as_padded_tensor=True, "
                    "as_nested_tensor=True or as_list=True to get()."
                ) from err
            else:
                raise err

    def _get_tuple(self, key, default, **kwargs):
        # a subclass may read the first key with its own _get_str
        if len(key) > 1 and not kwargs and type(self) is LazyStackedTensorDict:
            # A nested leaf: stack the members' leaves, without building a
            # lazy stack per key level. The general path ends in this call.
            # Member 0 first: most keys that do not qualify stop there.
            tensordicts = self.tensordicts
            value = tensordicts[0] if tensordicts else None
            for subkey in key:
                if type(value) is not TensorDict:
                    break
                value = value._tensordict.get(subkey)
            else:
                if (
                    type(value) is Tensor
                    and self._hook_out is None
                    and not self._is_vmapped
                ):
                    leaves = _nested_leaves(
                        tensordicts, key, self.stack_dim, self._td_dim_name
                    )
                    if leaves is not None:
                        try:
                            return torch.stack(leaves, self.stack_dim)
                        except RuntimeError:
                            # e.g. leaves of different shapes: the general
                            # path raises its error
                            pass
        first = self._get_str(key[0], None, **kwargs)
        if first is None:
            return self._default_get(key[0], default)
        if len(key) == 1:
            return first
        # getattr, not a try/except AttributeError: torch.compile breaks the
        # graph on a missing method of a tensor made in the graph
        get_tuple = getattr(first, "_get_tuple", None)
        if get_tuple is None:
            rest = key[1] if len(key) == 2 else key[1:]
            raise _KeyThroughLeafError(
                f"{key[0]!r} is a {type(first).__name__}, not a tensordict, "
                f"so it has no entry {rest!r}."
            )
        return get_tuple(key[1:], default=default, **kwargs)

    # Override: the constructor that TensorDictBase.lazy_stack calls; its
    # signature differs (items, keyword-only device and stack_dim_name).
    @classmethod
    def lazy_stack(
        cls,
        items: Sequence[TensorDictBase],
        dim: int = 0,
        *,
        device: DeviceType | None = None,
        out: T | None = None,
        stack_dim_name: str | None = None,
        strict_shape: bool = False,
        as_list: bool = False,
        as_padded_tensor: bool = False,
        as_nested_tensor: bool = False,
        padding_side: str = "right",
        layout: torch.layout | None = None,
        padding_value: float | int | bool = 0.0,
    ) -> Self:
        """Stacks tensordicts into a lazy stack.

        The result keeps each input as a separate tensordict, so the inputs
        can have different keys, entry shapes and batch sizes. See
        :class:`~tensordict.LazyStackedTensorDict` for the behavior of the
        result, and :ref:`stacking` for the choice between a dense and a lazy
        stack.

        If ``items`` holds tensorclass instances of one class, the result is
        an instance of that class that holds a lazy stack. If ``items`` holds
        tensors, they are stacked with :func:`torch.stack`, unless one of
        ``as_list``, ``as_padded_tensor`` or ``as_nested_tensor`` is set.
        These arguments, ``layout``, ``padding_side`` and ``padding_value``
        apply only to a list of tensors. To read padded or nested entries from
        a lazy stack of tensordicts, pass them to :meth:`get` instead.

        Args:
            items (Sequence of TensorDictBase): the tensordicts to stack. It
                must not be empty, or a ``RuntimeError`` is raised.
            dim (int, optional): the dimension along which to stack. Defaults
                to ``0``. A ``dim`` below ``-batch_dims - 1`` warns and wraps
                around once more (and raises if it is still out of range).
                Starting with TensorDict 0.17, the default will change to
                raising an ``IndexError``, as for a tensor.

        Keyword Args:
            device (torch.device, optional): not used: the stack takes the
                device of the first item.
            out (TensorDictBase, optional): a lazy stack to write the data
                into. Its batch size must be the stacked batch size. Defaults
                to ``None``.
            stack_dim_name (str, optional): the name of the stack dimension.
                Defaults to ``None``.
            strict_shape (bool, optional): if ``True``, the batch sizes of the
                items must be equal, or a ``RuntimeError`` is raised.
                Defaults to ``False``.
            as_list (bool, optional): tensors only. If ``True``, the tensors
                are returned as a list.
                Exclusive with ``as_padded_tensor`` and ``as_nested_tensor``.
                Defaults to ``False``.
            as_padded_tensor (bool, optional): tensors only. If ``True``, the
                tensors are padded to the largest shape and stacked into one tensor: each
                dim is padded to its largest size. ``padding_value`` sets the
                padding value and ``padding_side`` sets the side of every
                padded dim.
                Exclusive with ``as_list`` and ``as_nested_tensor``.
                Defaults to ``False``.
            as_nested_tensor (bool, optional): tensors only. If ``True``, the
                tensors are returned as a nested tensor (:mod:`torch.nested`). ``layout``
                sets its layout. Tensors that are nested tensors themselves
                raise a ``ValueError``, as a nested tensor has a single nested
                level.
                Exclusive with ``as_list`` and ``as_padded_tensor``.
                Defaults to ``False``.
            layout (torch.layout, optional): the layout of the nested tensor
                when ``as_nested_tensor=True``: ``torch.jagged`` or
                ``torch.strided``. Defaults to ``torch.jagged``.
            padding_side (str, optional): the side to pad with
                ``as_padded_tensor``: ``"left"`` or ``"right"``. Defaults to
                ``"right"``.
            padding_value (float, int or bool, optional): the padding value
                with ``as_padded_tensor``. Defaults to ``0.0``.

        Returns:
            A :class:`~tensordict.LazyStackedTensorDict`, or a tensorclass
            instance if ``items`` holds tensorclass instances.

        Examples:
            >>> import torch
            >>> from tensordict import LazyStackedTensorDict, TensorDict
            >>> td_stack = LazyStackedTensorDict.lazy_stack(
            ...     [TensorDict(a=torch.zeros(3)), TensorDict(a=torch.zeros(4))]
            ... )
            >>> type(td_stack).__name__
            'LazyStackedTensorDict'
            >>> td_stack.get("a", as_list=True)
            [tensor([0., 0., 0.]), tensor([0., 0., 0., 0.])]

        """
        if not items:
            raise RuntimeError("items cannot be empty")

        if all(isinstance(item, torch.Tensor) for item in items):
            # This must be implemented here and not in _get_str because we want to leverage this check
            special_return = sum((as_list, as_padded_tensor, as_nested_tensor))
            if special_return > 1:
                raise TypeError(
                    "as_list, as_padded_tensor and as_nested_tensor are exclusive."
                )
            elif special_return:
                if as_padded_tensor:
                    return _pad_tensors(items, padding_value, padding_side)
                if as_nested_tensor:
                    return _as_nested_tensor(items, layout)
                if as_list:
                    return items
            if _is_unbatched(items[0]):
                return type(items[0])._stack_non_tensor(items, dim)
            try:
                return torch.stack(items, dim=dim, out=out)
            except RuntimeError as err:
                raise RuntimeError(
                    f"{_STACK_ERROR}. To stack tensors of different shapes, pass "
                    "as_padded_tensor=True, as_nested_tensor=True or as_list=True. "
                    "Check the TensorDict.lazy_stack documentation!"
                ) from err
        if all(is_non_tensor(tensordict) for tensordict in items):
            return items[0]._stack_non_tensor(items, dim=dim)
        if all(
            is_tensorclass(item) and type(item) == type(items[0])  # noqa: E721
            for item in items
        ):
            lazy_stack = cls.lazy_stack(
                [item._tensordict for item in items],
                dim=dim,
                out=out,
                stack_dim_name=stack_dim_name,
            )
            # we take the first non_tensordict by convention
            return type(items[0])._from_tensordict(
                tensordict=lazy_stack, non_tensordict=items[0]._non_tensordict
            )

        batch_size = items[0].batch_size
        if dim < 0:
            dim = len(batch_size) + dim + 1
            if dim < 0:
                _warn_dim_past_batch_dims("lazy_stack")

        if strict_shape:
            for td in items[1:]:
                if td.batch_size != items[0].batch_size:
                    raise RuntimeError(
                        "stacking tensordicts requires them to have congruent batch sizes, "
                        f"got td1.batch_size={td.batch_size} and td2.batch_size="
                        f"{items[0].batch_size}"
                    )

        if out is None:
            # We need to handle tensordicts with exclusive keys and tensordicts with
            # mismatching shapes.
            # The first case is handled within _check_keys which fails if keys
            # don't match exactly.
            # The second requires a check over the tensor shapes.
            return LazyStackedTensorDict(
                *items,
                stack_dim=dim,
                stack_dim_name=stack_dim_name,
                strict_shape=strict_shape,
                device=device,
            )
        else:
            batch_size = list(batch_size)
            batch_size.insert(dim, len(items))
            batch_size = torch.Size(batch_size)

            if out.batch_size != batch_size:
                raise RuntimeError(
                    "out.batch_size and stacked batch size must match, "
                    f"got out.batch_size={out.batch_size} and batch_size"
                    f"={batch_size}"
                )

            try:
                out._stack_onto_(items, dim)
            except KeyError as err:
                raise err
        return out

    # Override: the constructor that TensorDictBase.maybe_dense_stack calls;
    # it takes out and strict positionally.
    @classmethod
    def maybe_dense_stack(
        cls,
        items: Sequence[TensorDictBase],
        dim: int = 0,
        out: T | None = None,
        strict: bool = False,
    ) -> Self:
        """Stacks tensordicts densely if possible, or into a lazy stack otherwise.

        Use this function when the inputs usually match, but can differ. If
        every item has the same keys and the same entry shapes, the result is
        the dense stack that :func:`torch.stack` returns. Otherwise, the result
        is the lazy stack that :meth:`lazy_stack` returns. See :ref:`stacking`.

        Args:
            items (Sequence of TensorDictBase or tensorclass instances): the
                tensordicts to stack.
            dim (int, optional): the new dimension. Defaults to ``0``. A
                ``dim`` outside ``[-batch_dims - 1, batch_dims]`` warns, and
                is used on the dims of the leaves. Starting with TensorDict
                0.17, the default will change to raising an ``IndexError``,
                as for a tensor.
            out (TensorDictBase, optional): a tensordict to write the result
                into. Defaults to ``None``.
            strict (bool, optional): used only with ``out``. If ``True``,
                ``out`` must have the same keys as the items, or a
                ``RuntimeError`` is raised. Defaults to ``False``.

        Returns:
            A :class:`~tensordict.TensorDict` (or the tensorclass of the
            items) if the items can be stacked densely, a
            :class:`~tensordict.LazyStackedTensorDict` otherwise.

        Examples:
            >>> from tensordict import LazyStackedTensorDict, TensorDict
            >>> td0 = TensorDict({"a": 0}, [])
            >>> td1 = TensorDict({"b": 0}, [])
            >>> out = LazyStackedTensorDict.maybe_dense_stack([td0, td0])  # same keys: dense stack
            >>> assert type(out) is TensorDict and out.shape == (2,)
            >>> out = LazyStackedTensorDict.maybe_dense_stack([td0, td1])  # different keys: lazy stack
            >>> assert isinstance(out, LazyStackedTensorDict) and out.shape == (2,)
        """
        from ._torch_func import _stack

        return _stack(items, dim=dim, out=out, strict=strict, maybe_dense_stack=True)

    @_cache_while_locked
    def _add_batch_dim(self, *, in_dim, vmap_level):
        if self.is_memmap():
            td = LazyStackedTensorDict.lazy_stack(
                [td.cpu()._as_tensor(warn=False) for td in self.tensordicts], 0
            )
        else:
            td = self
        if in_dim < 0:
            in_dim = self.ndim + in_dim
        if in_dim == self.stack_dim:
            result = self._cached_add_batch_dims(
                td, in_dim=in_dim, vmap_level=vmap_level
            )
        else:
            if in_dim < td.stack_dim:
                # then we'll stack along a dim before
                stack_dim = td.stack_dim - 1
            else:
                in_dim = in_dim - 1
                stack_dim = td.stack_dim

            def addbatchdim(_arg):
                if _is_tensor_collection(type(_arg)):
                    return _arg._add_batch_dim(in_dim=in_dim, vmap_level=vmap_level)
                return _add_batch_dim(_arg, in_dim, vmap_level)

            tds = [
                td._fast_apply(
                    addbatchdim,
                    batch_size=[b for i, b in enumerate(td.batch_size) if i != in_dim],
                    names=(
                        [name for i, name in enumerate(td.names) if i != in_dim]
                        if self._has_names()
                        else None
                    ),
                )
                for td in td.tensordicts
            ]
            result = LazyStackedTensorDict(*tds, stack_dim=stack_dim)
        if self.is_locked:
            result.lock_()
        return result

    @classmethod
    def _cached_add_batch_dims(cls, td, in_dim, vmap_level):
        # we return a stack with hook_out, and hack the batch_size and names
        # Per se it is still a LazyStack but the stacking dim is "hidden" from
        # the outside
        out = td.copy()

        def hook_out(tensor, in_dim=in_dim, vmap_level=vmap_level):
            if _is_tensor_collection(type(tensor)):
                return tensor._add_batch_dim(in_dim=in_dim, vmap_level=vmap_level)
            return _add_batch_dim(tensor, in_dim, vmap_level)

        n = len(td.tensordicts)

        def hook_in(
            tensor,
            out_dim=in_dim,
            batch_size=n,
            vmap_level=vmap_level,
        ):
            if _is_tensor_collection(type(tensor)):
                return tensor._remove_batch_dim(vmap_level, batch_size, out_dim)
            return _remove_batch_dim(tensor, vmap_level, batch_size, out_dim)

        out._hook_out = hook_out
        out._hook_in = hook_in
        out._is_vmapped = True
        if not is_compiling():
            out._vmap_mark = vmap_level
        out._batch_size = torch.Size(
            [dim for i, dim in enumerate(out._batch_size) if i != out.stack_dim]
        )
        return out

    @_cache_while_locked
    def _remove_batch_dim(self, vmap_level, batch_size, out_dim):
        if self._hook_out is not None:
            # this is the hacked version. We just need to remove the hook_out and
            # reset a proper batch size
            result = LazyStackedTensorDict(
                *self.tensordicts,
                stack_dim=out_dim,
            )
            # return self._cache_remove_batch_dim(vmap_level=vmap_level, batch_size=batch_size, out_dim=out_dim)
        else:
            # we must call _remove_batch_dim on all tensordicts
            # batch_size: size of the batch when we unhide it.
            # out_dim: dimension where the output will be found
            new_batch_size = list(self.batch_size)
            new_batch_size.insert(out_dim, batch_size)
            new_names = list(self.names)
            new_names.insert(out_dim, None)
            # rebuild the lazy stack
            # the stack dim is the same if the out_dim is past it, but it
            # must be incremented by one otherwise.
            # In the first case, the out_dim must be decremented by one
            if out_dim > self.stack_dim:
                stack_dim = self.stack_dim
                out_dim = out_dim - 1
            else:
                stack_dim = self.stack_dim + 1
            result = LazyStackedTensorDict(
                *[
                    td._remove_batch_dim(
                        vmap_level=vmap_level, batch_size=batch_size, out_dim=out_dim
                    )
                    for td in self.tensordicts
                ],
                stack_dim=stack_dim,
            )
        if self.is_locked:
            result.lock_()
        return result

    @_cache_while_locked
    def _maybe_remove_batch_dim(self, funcname, vmap_level, batch_size, out_dim):
        if self._hook_out is not None:
            # this is the hacked version. We just need to remove the hook_out and
            # reset a proper batch size
            result = LazyStackedTensorDict(
                *self.tensordicts,
                stack_dim=out_dim,
            )
            # return self._cache_remove_batch_dim(vmap_level=vmap_level, batch_size=batch_size, out_dim=out_dim)
        else:
            # we must call _remove_batch_dim on all tensordicts
            # batch_size: size of the batch when we unhide it.
            # out_dim: dimension where the output will be found
            new_batch_size = list(self.batch_size)
            new_batch_size.insert(out_dim, batch_size)
            new_names = list(self.names)
            new_names.insert(out_dim, None)
            # rebuild the lazy stack
            # the stack dim is the same if the out_dim is past it, but it
            # must be incremented by one otherwise.
            # In the first case, the out_dim must be decremented by one
            if out_dim > self.stack_dim:
                stack_dim = self.stack_dim
                out_dim = out_dim - 1
            else:
                stack_dim = self.stack_dim + 1
            result = LazyStackedTensorDict(
                *[
                    td._maybe_remove_batch_dim(
                        funcname,
                        vmap_level=vmap_level,
                        batch_size=batch_size,
                        out_dim=out_dim,
                    )
                    for td in self.tensordicts
                ],
                stack_dim=stack_dim,
            )
        if self.is_locked:
            result.lock_()
        return result

    @deprecated(
        "LazyStackedTensorDict.get_nestedtensor()",
        removal="0.17",
        replacement="get(key, as_nested_tensor=True)",
    )
    def get_nestedtensor(
        self,
        key: NestedKey,
        default: Any = NO_DEFAULT,
        *,
        layout: torch.layout | None = None,
    ) -> CompatibleType:
        """Returns an entry of the lazy stack as a nested tensor.

        .. deprecated:: 0.15
            This method will be removed in TensorDict 0.17. Use
            ``get(key, as_nested_tensor=True)`` instead. It differs in three
            ways: it builds a ``torch.jagged`` nested tensor unless you pass
            ``layout=torch.strided``, whereas this method builds a
            ``torch.strided`` one by default; when a tensor ``default`` is
            given and some tensordicts lack ``key``, it returns ``default``
            itself, whereas this method uses ``default`` as the value of the
            tensordicts that lack ``key``; and when the stack dim is not 0, it
            nests the tensors along the stack dim and puts that dim first,
            whereas this method raises.

        Args:
            key (NestedKey): the entry to nest.
            default (Any, optional): the value for the tensordicts that lack
                ``key``. If it is a tensor, it is nested with the entries of
                the other tensordicts. Otherwise, it is returned as is.
                Without a default, a missing key raises a ``KeyError``.

        Keyword Args:
            layout (torch.layout, optional): the layout of the nested tensor.
                Defaults to ``None``, which builds a ``torch.strided`` one.

        Examples:
            >>> import torch
            >>> from tensordict import LazyStackedTensorDict, TensorDict
            >>> td0 = TensorDict({"a": torch.zeros(4), "b": torch.zeros(4)}, [])
            >>> td1 = TensorDict({"a": torch.ones(5)}, [])
            >>> td = LazyStackedTensorDict.lazy_stack([td0, td1], 0)
            >>> a = td.get_nestedtensor("a")
            >>> # using a tensor as default uses this default to build the nested tensor
            >>> b = td.get_nestedtensor("b", default=torch.ones(4))
            >>> assert (b[1] == 1).all()
            >>> # using anything else as default returns the default
            >>> b2 = td.get_nestedtensor("b", None)
            >>> assert b2 is None

        """
        return self._get_nestedtensor(key, default, layout=layout)

    def _get_nestedtensor(
        self,
        key: NestedKey,
        default: Any = NO_DEFAULT,
        *,
        layout: torch.layout | None = None,
    ) -> CompatibleType:
        # disallow getting nested tensor if the stacking dimension is not 0
        if self.stack_dim != 0:
            raise RuntimeError(
                "Because nested tensors can only be stacked along their first "
                "dimension, LazyStackedTensorDict.get_nestedtensor can only be called "
                "when the stack_dim is 0."
            )

        # we can handle the case where the key is a tuple of length 1
        key = _unravel_key_to_tuple(key)
        subkey = key[0]
        if len(key) > 1:
            tensordict = self.get(subkey, default)
            if tensordict is default:
                return default
            return tensordict._get_nestedtensor(key[1:], default=default, layout=layout)
        tensors = [td.get(subkey, default=default) for td in self.tensordicts]
        if not isinstance(default, torch.Tensor) and any(
            tensor is default for tensor in tensors
        ):
            # we don't stack but return the default
            return default
        return torch.nested.nested_tensor(tensors, layout=layout)

    # Override: stack the entries of the members, padding the exclusive keys.
    def _densify(self, layout: torch.layout) -> TensorDictBase:
        try:
            names = self.names
        except ValueError:
            if self._has_names():
                raise
            # Only some of the stacked tensordicts have names. As in
            # contiguous(), the dims are left unnamed, but the name of the
            # stack dim is kept, which contiguous() drops.
            names = None
            if self._td_dim_name is not None:
                names = [None] * self.batch_dims
                names[self.stack_dim] = self._td_dim_name
        out = self._dense_if_packed(lambda td: td.densify(layout=layout), self, names)
        if out is not None:
            return out
        result = TensorDict._new_unsafe(
            batch_size=self.batch_size, device=self.device, names=names
        )
        for key in self._exclusive_keys():
            list_of_entries = [
                td._get_str(key, default=None) for td in self.tensordicts
            ]
            is_tensor = all(
                isinstance(item, torch.Tensor) or item is None
                for item in list_of_entries
            )
            if is_tensor:
                shapes = {
                    tensor.shape if tensor is not None else None
                    for tensor in list_of_entries
                }
                if None in shapes:
                    # There must be at least one non-None value
                    a_shape = None
                    while a_shape is None:
                        a_shape = shapes.pop()
                    if not a_shape:
                        raise RuntimeError(
                            f"Cannot densify a tensordict with values with empty shape and exclusive keys: got shape {a_shape}."
                        )
                    # zero rows: the first dim after the batch dims of the
                    # members is empty, the feature dims are kept (#3215)
                    rows = self.batch_dims - 1
                    if len(a_shape) > rows and all(
                        shape is None or shape[rows + 1 :] == a_shape[rows + 1 :]
                        for shape in shapes
                    ):
                        none_shape = a_shape[:rows] + (0,) + a_shape[rows + 1 :]
                    else:
                        none_shape = a_shape[:-1] + (0,)
                    for tensor in list_of_entries:
                        if tensor is not None:
                            a_tensor = tensor
                            break
                    # each empty entry has the batch size of the member it
                    # stands in for (#3219), unless that member is a lazy
                    # stack with a ragged batch dim
                    kept = min(rows, len(a_shape) - 1)
                    list_of_entries = [
                        tensor
                        if tensor is not None
                        else a_tensor.new_zeros(
                            none_shape
                            if _has_minus_one(td.batch_size[:kept])
                            else td.batch_size[:kept] + none_shape[kept:]
                        )
                        for td, tensor in zip(self.tensordicts, list_of_entries)
                    ]
                    shapes.update(tensor.shape for tensor in list_of_entries)
                if len(shapes) == 1:
                    tensor = torch.stack(list_of_entries, self.stack_dim)
                else:
                    if self.stack_dim == 0:
                        if (
                            # Dynamo cannot trace warnings.warn
                            not is_dynamo_compiling()
                            and torch.is_grad_enabled()
                            and any(entry.requires_grad for entry in list_of_entries)
                            # torch has no autograd for complex nested tensors
                            and list_of_entries[0].is_floating_point()
                        ):
                            warnings.warn(
                                "densify() drops the gradient history of the entry "
                                f"{key!r}, because its shapes differ. Starting with "
                                "TensorDict 0.18, the default will change to keeping "
                                "it, as for an entry whose shapes match. If the entry "
                                "needs no gradient, detach it in each sample before "
                                "you stack them, to silence this warning. To keep its "
                                "gradient now, densify stack.exclude(key), and set "
                                "the entry to stack.get(key, as_nested_tensor=True, "
                                "layout=layout), where key is its full key.",
                                FutureWarning,
                                stacklevel=_user_stacklevel(),
                            )
                        tensor = torch.nested.nested_tensor(
                            list_of_entries, layout=layout
                        )
                    else:
                        raise NotImplementedError(
                            f"stack_dim is {self.stack_dim} but not 0. Densify canot be done."
                        )
            else:
                tensor = self._get_str(key, None)
                if tensor is not None:
                    tensor = tensor.densify(layout=layout)
                else:
                    from tensordict import NonTensorData

                    tensor = NonTensorData(None)
            result._set_str(key, tensor, validated=True, inplace=False)
        return result

    # Override: a lazy stack of the members' empty tensordicts.
    def _empty(self, recurse, batch_size, device, names):
        # names=None keeps the names of the stack and of its members
        name = self._td_dim_name
        warning = None
        if batch_size is not None:
            given = batch_size
            if type(batch_size) is not torch.Size:
                batch_size = torch.Size(batch_size)
            if self._is_non_tensor:
                # the members of a NonTensorStack must stay non-tensors: only
                # new leading dims give a TensorDict
                stack_end = self.stack_dim
            else:
                # also a batch size that ends before the stack dim
                stack_end = self.stack_dim + 1
            if batch_size[:stack_end] != self._batch_size[:stack_end]:
                # the members cannot give the leading dims or the stack dim:
                # the result is a TensorDict. Before 0.15, the members got the
                # batch size without the stack dim when the dims before it were
                # equal (a list never compared equal to them): until 0.17, keep
                # that result where the TensorDict cannot be built, or would get
                # invalid names (empty() warns of these, #2711).
                stack_dim = self.stack_dim
                members_before = (
                    not stack_dim or given[:stack_dim] == self._batch_size[:stack_dim]
                )
                source = self
                problem = None
                if (
                    members_before
                    and names is not None
                    and len(names) != len(batch_size)
                ):
                    problem = "names"
                elif recurse:
                    # a TensorDict with the sub-tensordicts of self
                    source = self._empty(True, None, NO_DEFAULT, None).to_tensordict()
                    misfit = (
                        _empty_misfit(source, batch_size) if members_before else None
                    )
                    if misfit is not None:
                        key, _ = misfit
                        problem = (
                            f"cannot give that batch size to the entry {key!r}, whose "
                            "batch size does not start with it",
                            "a RuntimeError, as TensorDict.empty does",
                        )
                if problem is None:
                    return TensorDict.empty(
                        source,
                        recurse=recurse,
                        batch_size=batch_size,
                        device=device if device is not NO_DEFAULT else self.device,
                        names=names if names is not None else NO_DEFAULT,
                    )
                if problem != "names":
                    warning = (
                        "LazyStackedTensorDict.empty with recurse=True and a new "
                        f"batch size {problem[0]}, and "
                        "returns the empty stack of its members, which keeps the "
                        "size of the stack dim. Starting with TensorDict 0.17, the "
                        f"default will change to raising {problem[1]}."
                    )
        names_kwarg = {}
        if names is not None:
            name = names[self.stack_dim] if len(names) > self.stack_dim else None
            names_kwarg["names"] = [
                name for i, name in enumerate(names) if i != self.stack_dim
            ]
        if batch_size is not None:
            batch_size = torch.Size(
                [b for i, b in enumerate(batch_size) if i != self.stack_dim]
            )
        result = type(self)(
            *[
                td.empty(
                    recurse=recurse, batch_size=batch_size, device=device, **names_kwarg
                )
                for td in self.tensordicts
            ],
            stack_dim=self.stack_dim,
            stack_dim_name=name,
        )
        if warning is not None:
            # once the result exists: a call that raises, as before 0.15, warns not
            warnings.warn(warning, FutureWarning, stacklevel=_user_stacklevel())
        if not is_dynamo_compiling() and self._vmap_mark is not None:
            _copy_vmap_mark(self, result)
        return result

    def _clone(self, recurse: bool = True) -> Self:
        if not self.tensordicts:
            # a stack without members cannot read its batch size from them
            batch_size = list(self.batch_size)
            del batch_size[self.stack_dim]
            return type(self)(
                stack_dim=self.stack_dim,
                batch_size=batch_size,
                device=self.device,
                names=self._empty_stack_names,
                stack_dim_name=self._td_dim_name,
            )
        if recurse:
            # This could be optimized using copy but we must be careful with
            # metadata (_is_shared etc)
            result = type(self)(
                *[td._clone() for td in self.tensordicts],
                stack_dim=self.stack_dim,
                stack_dim_name=self._td_dim_name,
            )
        else:
            result = type(self)(
                *[td._clone(recurse=False) for td in self.tensordicts],
                stack_dim=self.stack_dim,
                stack_dim_name=self._td_dim_name,
            )
        if not is_dynamo_compiling() and self._vmap_mark is not None:
            _copy_vmap_mark(self, result)
        return result

    # Override: the batch size of a lazy stack follows its members.
    def _to(
        self,
        device,
        dtype,
        non_blocking,
        convert_to_format,
        batch_size,
        non_blocking_pin,
        num_threads,
        inplace,
        args,
        kwargs,
    ):
        if batch_size is not None:
            raise TypeError("Cannot pass batch-size to a LazyStackedTensorDict.")
        return super()._to(
            device,
            dtype,
            non_blocking,
            convert_to_format,
            batch_size,
            non_blocking_pin,
            num_threads,
            inplace,
            args,
            kwargs,
        )

    def keys(  # ty: ignore[invalid-method-override]  # Mapping.keys takes extra filters
        self,
        include_nested: bool = False,
        leaves_only: bool = False,
        is_leaf: Callable[[Type], bool] | None = None,
        *,
        sort: bool = False,
    ) -> _LazyStackedTensorDictKeysView:
        keys = _LazyStackedTensorDictKeysView(
            self,
            include_nested=include_nested,
            leaves_only=leaves_only,
            is_leaf=is_leaf,
            sort=sort,
        )
        return keys

    # Override: the traversals walk each member.
    def _members_as_lists(self) -> list[TensorDictBase]:
        return self.tensordicts

    @deprecated(
        "LazyStackedTensorDict.valid_keys()", removal="0.17", replacement="keys()"
    )
    def valid_keys(
        self,
        include_nested: bool = False,
        leaves_only: bool = False,
        is_leaf: Callable[[Type], bool] | None = None,
        *,
        sort: bool = False,
    ) -> _LazyStackedTensorDictKeysView:
        """Returns the keys of the lazy stack, like :meth:`keys`.

        .. deprecated:: 0.15
            Use :meth:`keys` instead, which takes the same arguments. Will be
            removed in TensorDict 0.17.
        """
        return LazyStackedTensorDict.keys(
            self,
            include_nested=include_nested,
            leaves_only=leaves_only,
            is_leaf=is_leaf,
            sort=sort,
        )

    # Override: stacks the non-tensor leaves that every member holds.
    def non_tensor_items(self, include_nested: bool = False):
        """Returns the non-tensor leaves as ``(key, value)`` pairs, each stacked across the members.

        Only the keys that every member holds are listed. If
        ``include_nested`` is ``True``, the nested tensordicts are searched as
        well.
        """
        items = self.tensordicts[0].non_tensor_items(include_nested=include_nested)
        if not items:
            return ()
        # Only the keys that the stack lists, which every member holds. The
        # members of a NonTensorStack list their fields, which keys() omits.
        keys = set(self._key_list())
        result = []
        for key, val0 in items:
            nested = not isinstance(key, str)
            if (key[0] if nested else key) not in keys:
                continue
            vals = [td.get(key) for td in self.tensordicts[1:]]
            # A nested key that a member lacks. keys(include_nested=True) would
            # leave it out too, but listing it costs more than this call.
            if nested and any(val is None for val in vals):
                continue
            result.append((key, torch.stack([val0, *vals], self.stack_dim)))
        return tuple(result)

    @_cache_while_locked
    def _key_list(self):
        if not self.tensordicts:
            return []
        if all(type(td) is TensorDict for td in self.tensordicts):
            return _shared_keys(self.tensordicts)
        # dict.fromkeys lists the keys once: list() would call len() on the
        # keys view, which lists the keys of a lazy stack again.
        first_keys = dict.fromkeys(self.tensordicts[0].keys())
        keys = set(first_keys)
        for td in self.tensordicts[1:]:
            keys = keys.intersection(td.keys())
        # Keep the insertion order of the first tensordict, as a dense
        # tensordict and _iter_items_lazystack (keys(include_nested=True)) do,
        # so that keys(), values() and items() agree.
        return [key for key in first_keys if key in keys]

    def entry_class(self, key: NestedKey) -> type:
        data_type = _first_entry_class(self.tensordicts[0], key)
        if not _is_tensor_collection(data_type):
            return data_type
        if data_type is TensorDict:
            return LazyStackedTensorDict
        non_tensor = getattr(data_type, "_is_non_tensor", False)
        if non_tensor or getattr(data_type, "_is_tensorclass", False):
            return self._entry_class_exact(key, data_type, non_tensor)
        return LazyStackedTensorDict

    def _entry_class_exact(
        self, key: NestedKey, data_type: type, non_tensor: bool
    ) -> type:
        # The class that get() builds with lazy_stack(): non-tensor data and
        # tensorclasses keep their type only if every member holds one. Kept
        # out of entry_class() so that its generators' closure cells do not
        # slow down the tensor path.
        if isinstance(key, str):
            entries = (
                td._tensordict.get(key)
                if type(td) is TensorDict
                else td._get_str(key, None)
                for td in self.tensordicts[1:]
            )
        else:
            entries = (td.get(key, None) for td in self.tensordicts[1:])
        if non_tensor:
            if all(
                type(entry) is data_type or is_non_tensor(entry) for entry in entries
            ):
                from tensordict.tensorclass import NonTensorStack

                return NonTensorStack
        elif all(type(entry) is data_type for entry in entries):
            return data_type
        return LazyStackedTensorDict

    def _storage_is_read_only(self) -> bool:
        # a TypedTensorDict or a sub-tensordict over this stack writes back
        # through the members, such as rows of a file opened read-only
        return any(td._storage_is_read_only() for td in self.tensordicts)

    # Override: the in-place methods change the leaves of the members, which
    # are copies where a member reads copies, such as an h5 file.
    @property
    def _reads_return_copies(self) -> bool:
        return any(td._reads_return_copies for td in self.tensordicts)

    # Override: where a member reads copies, each member zeros itself, so that
    # a file member writes zeros without reading its data, as one file does
    # (_fills_without_reading). A read-only member is left unchanged, with one
    # warning for the call, as in the other in-place methods of a stack.
    def zero_(self) -> Self:
        if not self._reads_return_copies:
            return self._zero_()
        running = getattr(_READ_ONLY_CALL, "running", False)
        _READ_ONLY_CALL.running = True
        try:
            for td in self.tensordicts:
                # a nested stack skips its own read-only members
                if isinstance(td, LazyStackedTensorDict) or not (
                    td._storage_is_read_only()
                ):
                    td.zero_()
        finally:
            _READ_ONLY_CALL.running = running
        if self._storage_is_read_only():
            _warn_read_only("zero_")
        return self

    # Override: the base implementation reads the leaves of the stack under
    # keys such as ("0", "a"), which it cannot write back. The method runs on
    # a stack in which each member that reads copies is replaced by a copy of
    # its leaves, so that the arguments are split over the members as on any
    # stack, and each such member writes its leaves back.
    def _inplace_on_copies(self, method: Callable, *args, **kwargs) -> Self:
        # the public name of a hook such as _zero_
        name = method.__name__.lstrip("_")
        written = _Written(name, (*args, *kwargs.values()))
        copies = self._stack_of_copies(written)
        result = method(copies, *args, **kwargs)
        if result is not copies:
            # broadcasting self returns a new tensordict and writes nothing
            return result
        _write_back_members(written, name)
        return self

    # Override: a member holds tensordicts that read copies, such as a
    # TensorDict that holds an h5 file: the method runs on the stack of
    # copies, as where the members read copies (#2775).
    def _inplace_on_nested_copies(self, method: Callable, *args, **kwargs) -> Self:
        return LazyStackedTensorDict._inplace_on_copies(self, method, *args, **kwargs)

    def _stack_of_copies(self, written: list) -> LazyStackedTensorDict:
        """The stack with each member that reads copies replaced by a copy of its leaves.

        A member that holds such tensordicts, such as h5 files, is replaced by
        a copy in which they are (``TensorDict._tree_of_copies``), and so is a
        sub-tensordict of a tensordict that holds them, such as a lazy stack
        (``_SubTensorDict._tree_of_copies``). Called by
        ``_inplace_on_copies``. Appends each such member and its copy to
        ``written``, for the member to write the copy back.
        """
        members = []
        for i, td in enumerate(self.tensordicts):
            if isinstance(td, LazyStackedTensorDict):
                stays = td._is_non_tensor
            else:
                # a TypedTensorDict over a lazy stack of files changes them as before
                stays = _is_non_tensor(type(td)) or (
                    td._reads_return_copies and _has_lazy_stack(td)
                )
            written.path.append(i)
            members.append(td if stays else _nested_copies(td, written, in_stack=True))
            written.path.pop()
        return self._new_lazy_unsafe(*members, stack_dim=self.stack_dim)

    # Override: applies fn to each member in place, which is faster than
    # apply(inplace=True) and accepts the keyword arguments of TensorDict.apply.
    def _apply_(self, fn: Callable, *others, **kwargs) -> None:
        kwargs.pop("propagate_lock", None)
        _td_base._check_packed_operands(self, others)
        others = (other.unbind(self.stack_dim) for other in others)
        for td, *_others in _zip_strict(self.tensordicts, *others):
            td._fast_apply(fn, *_others, inplace=True, propagate_lock=True, **kwargs)

    def _multithread_apply_nest(self, *args, **kwargs):
        if kwargs.get("batch_size") is not None:
            raise RuntimeError(
                f"batch_size cannot be specified for {type(self).__name__}._multithread_apply_nest."
            )
        return super()._multithread_apply_nest(*args, **kwargs)

    def _multithread_apply_flat(
        self,
        fn: Callable,
        *others: T,
        call_on_nested: bool = False,
        default: Any = NO_DEFAULT,
        named: bool = False,
        nested_keys: bool = False,
        prefix: tuple = (),
        is_leaf: Callable[[Type], bool] | None = None,
        executor: ThreadPoolExecutor,
        futures: List[Future],
        local_futures: List,
    ) -> None:
        others = (other.unbind(self.stack_dim) for other in others)
        if (
            call_on_nested
            and named
            and is_leaf
            in (_NESTED_TENSORS_AS_LISTS, _NESTED_TENSORS_AS_LISTS_NONTENSOR)
        ):
            # When calling on nested with name and the name includes the TD index, we
            # want to call the function on each td.
            # If we were not keeping track of the TD's index, names would be the same for all
            # tds and there's a risk that values would collide.
            # nested_keys is irrelevant when named + call_on_nested are both true.
            for i, (td, *oth) in enumerate(_zip_strict(self.tensordicts, *others)):
                key = prefix + (str(i),)
                if len(key) == 1:
                    key = key[0]
                futures.append(executor.submit(fn, key, td, *oth))
                local_futures.append(futures[-1])
        else:
            for i, (td, *oth) in enumerate(_zip_strict(self.tensordicts, *others)):
                local_futures.append([])
                td._multithread_apply_flat(
                    fn,
                    *oth,
                    call_on_nested=call_on_nested,
                    default=default,
                    named=named,
                    nested_keys=nested_keys,
                    prefix=(
                        prefix + (str(i),)
                        if is_leaf
                        in (
                            _NESTED_TENSORS_AS_LISTS,
                            _NESTED_TENSORS_AS_LISTS_NONTENSOR,
                        )
                        else prefix
                    ),
                    is_leaf=is_leaf,
                    executor=executor,
                    futures=futures,
                    local_futures=local_futures[-1],
                )

    def _apply_out_tensordicts(
        self, out: TensorDictBase
    ) -> list[TensorDictBase] | None:
        """The members of ``out`` that the members of ``self`` write their results into.

        Returns ``None`` if ``out`` is stacked along another dimension: its
        members are then other slices than those of ``self``, so the caller
        computes the result without ``out`` and writes it with ``out.update``.
        """
        if not isinstance(out, LazyStackedTensorDict):
            raise ValueError(
                "out must be a LazyStackedTensorDict instance in lazy_stack.apply(..., out=out)."
            )
        if out.stack_dim != self.stack_dim:
            return None
        return out.tensordicts

    def _multithread_rebuild(
        self,
        *,
        # We know batch_size is None, this has been checked earlier
        batch_size: Sequence[int] | None = None,
        device: torch.device | None = NO_DEFAULT,
        names: Sequence[str] | None = NO_DEFAULT,
        inplace: bool = False,
        checked: bool = False,
        out: TensorDictBase | None = None,
        filter_empty: bool = False,
        executor: ThreadPoolExecutor,
        futures: List[Future],
        local_futures: List,
        **constructor_kwargs,
    ) -> None:
        if inplace and any(
            arg for arg in (batch_size, device, names, constructor_kwargs)
        ):
            raise ValueError(
                "Cannot pass other arguments to LazyStackedTensorDict.apply when inplace=True."
            )
        if out is not None:
            out_tensordicts = self._apply_out_tensordicts(out)
            if out_tensordicts is None and not inplace:
                result = self._multithread_rebuild(
                    batch_size=batch_size,
                    device=device,
                    names=names,
                    inplace=inplace,
                    checked=checked,
                    filter_empty=filter_empty,
                    executor=executor,
                    futures=futures,
                    local_futures=local_futures,
                    **constructor_kwargs,
                )
                if result is not None:
                    out.update(result)
                if names is not NO_DEFAULT:
                    out.names = names
                return out
            out = out_tensordicts
        results = []
        for i, (td, local_future) in enumerate(
            _zip_strict(self.tensordicts, local_futures)
        ):
            local_out = out[i] if out is not None else None
            # Each local_future points to a list of futures for a single tensordict
            local_out = td._multithread_rebuild(
                batch_size=batch_size,
                device=device,
                names=names,
                inplace=inplace,
                checked=checked,
                out=local_out,
                filter_empty=filter_empty,
                executor=executor,
                futures=futures,
                local_futures=local_future,
            )
            results.append(local_out)
        if filter_empty and all(r is None for r in results):
            return
        if not inplace:
            # A member with no result becomes an empty member, as with filter_empty=False
            results = [
                td.empty(device=device) if r is None else r
                for td, r in zip(self.tensordicts, results)
            ]
            out = type(self)(
                *results,
                stack_dim=self.stack_dim,
                stack_dim_name=self._td_dim_name,
            )
        else:
            out = self
        if names is not NO_DEFAULT:
            out.names = names
        return out

    def _apply_nest(
        self,
        fn: Callable,
        *others: T,
        batch_size: Sequence[int] | None = None,
        device: torch.device | None = NO_DEFAULT,
        names: Sequence[str] | None = NO_DEFAULT,
        inplace: bool = False,
        checked: bool = False,
        call_on_nested: bool = False,
        default: Any = NO_DEFAULT,
        named: bool = False,
        nested_keys: bool = False,
        prefix: tuple = (),
        filter_empty: bool | None = None,
        is_leaf: Callable | None = None,
        out: TensorDictBase | None = None,
        call_on_unbatched: bool = False,
        **constructor_kwargs,
    ) -> Self | None:
        if inplace and any(
            arg for arg in (batch_size, device, names, constructor_kwargs)
        ):
            raise ValueError(
                "Cannot pass other arguments to LazyStackedTensorDict.apply when inplace=True. Got args "
                f"batch_size={batch_size}, device={device}, names={names}, constructor_kwargs={constructor_kwargs}"
            )
        if out is not None:
            out_td = out
            if (
                not isinstance(out, LazyStackedTensorDict)
                and is_tensorclass(out)
                and getattr(out, "_tensordict", None) is self
            ):
                # The in-place walk of a lazy stack of tensorclasses: out is
                # the tensorclass over this stack
                out_td = out._tensordict
            out_tensordicts = self._apply_out_tensordicts(out_td)
            if out_tensordicts is None and not inplace:
                result = self._apply_nest(
                    fn,
                    *others,
                    batch_size=batch_size,
                    device=device,
                    names=names,
                    inplace=inplace,
                    checked=checked,
                    call_on_nested=call_on_nested,
                    default=default,
                    named=named,
                    nested_keys=nested_keys,
                    prefix=prefix,
                    filter_empty=filter_empty,
                    is_leaf=is_leaf,
                    call_on_unbatched=call_on_unbatched,
                    **constructor_kwargs,
                )
                if result is not None:
                    out.update(result)
                if names is not NO_DEFAULT:
                    out.names = names
                return out
            out = out_tensordicts
        elif batch_size is not None:
            # any op that modifies the batch-size will result in a regular TensorDict
            batch_size = torch.Size(batch_size)
            if names is None or names is NO_DEFAULT:
                # keep the names only if they still fit the batch dims
                out_names = (
                    self._maybe_names() if len(batch_size) == self.batch_dims else None
                )
            else:
                out_names = names
            out = TensorDict._new_unsafe(
                {},
                batch_size=batch_size,
                device=device if device is not NO_DEFAULT else self.device,
                names=out_names,
            )
            return TensorDict._apply_nest(
                self,
                fn,
                *others,
                batch_size=batch_size,
                device=device,
                names=names,
                checked=checked,
                call_on_nested=call_on_nested,
                default=default,
                named=named,
                nested_keys=nested_keys,
                prefix=prefix,
                inplace=inplace,
                filter_empty=filter_empty,
                is_leaf=is_leaf,
                out=out,
                call_on_unbatched=call_on_unbatched,
                **constructor_kwargs,
            )

        others = (other.unbind(self.stack_dim) for other in others)
        if (
            call_on_nested
            and named
            and is_leaf
            in (_NESTED_TENSORS_AS_LISTS, _NESTED_TENSORS_AS_LISTS_NONTENSOR)
        ):
            # When calling on nested with name and the name includes the TD index, we
            # want to call the function on each td.
            # If we were not keeping track of the TD's index, names would be the same for all
            # tds and there's a risk that values would collide.
            # nested_keys is irrelevant when named + call_on_nested are both true.
            results = []
            for i, (td, *oth) in enumerate(_zip_strict(self.tensordicts, *others)):
                key = prefix + (str(i),)
                if len(key) == 1:
                    key = key[0]
                results.append(fn(key, td, *oth))
        else:
            results = [
                td._apply_nest(
                    fn,
                    *oth,
                    checked=checked,
                    device=device,
                    call_on_nested=call_on_nested,
                    default=default,
                    named=named,
                    nested_keys=nested_keys,
                    prefix=(
                        prefix + (str(i),)
                        if is_leaf
                        in (
                            _NESTED_TENSORS_AS_LISTS,
                            _NESTED_TENSORS_AS_LISTS_NONTENSOR,
                        )
                        else prefix
                    ),
                    inplace=inplace,
                    filter_empty=filter_empty,
                    is_leaf=is_leaf,
                    out=out[i] if out is not None else None,
                )
                for i, (td, *oth) in enumerate(_zip_strict(self.tensordicts, *others))
            ]
        if all(r is None for r in results) and filter_empty in (None, True):
            return
        if not inplace:
            if not results or any(r is not None for r in results):
                if filter_empty in (None, True):
                    # A member with no result becomes an empty member, as with
                    # filter_empty=False
                    results = [
                        td.empty(device=device) if r is None else r
                        for td, r in zip(self.tensordicts, results)
                    ]
                # a stack built into the members of out= is not marked
                mark = out is None and not is_dynamo_compiling()
                try:
                    out = type(self)(
                        *results,
                        stack_dim=self.stack_dim,
                        stack_dim_name=self._td_dim_name,
                    )
                except Exception as e:
                    raise RuntimeError(
                        f"Failed to reconstruct the lazy stack of tensordicts with class: {type(self)}. "
                        f"One common issue is that the outputs of apply are a mix of None and non-None "
                        f"values. Check that the outputs of apply() are all None or all non-None. "
                        f"Otherwise, please report this bug on tensordict github."
                    ) from e
                if mark and self._vmap_mark is not None:
                    _copy_vmap_mark(self, out)
            else:
                out = None
        else:
            out = self
        if names is not NO_DEFAULT:
            out.names = names
        return out

    # Override: flattens each member, so that each one keeps its own values
    # (an UnbatchedTensor included) and the result shares the leaves, as with
    # a TensorDict (#2869). A stack with a ``hook_out`` (or under vmap) reads
    # its leaves through the hook, so it keeps the generic route.
    def _flatten_keys_outplace(self, separator, is_leaf):
        if (
            self._is_non_tensor
            or not self.tensordicts
            or self._hook_out is not None
            or self._is_vmapped
        ):
            return super()._flatten_keys_outplace(separator, is_leaf)
        tensordicts = [
            td._flatten_keys_outplace(separator, is_leaf) for td in self.tensordicts
        ]
        return self._new_lazy_unsafe(
            *tensordicts, stack_dim=self.stack_dim, stack_dim_name=self._td_dim_name
        )

    # Override: selects in each member, so a heterogeneous stack stays heterogeneous.
    def _select(
        self,
        *keys: NestedKey,
        inplace: bool = False,
        strict: bool = False,
        set_shared: bool = True,
    ) -> LazyStackedTensorDict:
        # the following implementation keeps the hidden keys in the tensordicts
        tensordicts = [
            td._select(*keys, inplace=inplace, strict=strict, set_shared=set_shared)
            for td in self.tensordicts
        ]
        if inplace:
            return self
        result = self._new_lazy_unsafe(
            *tensordicts, stack_dim=self.stack_dim, stack_dim_name=self._td_dim_name
        )
        if not is_dynamo_compiling() and self._vmap_mark is not None:
            _copy_vmap_mark(self, result)
        return result

    # Override: excludes in each member, so a heterogeneous stack stays heterogeneous.
    def _exclude(
        self, *keys: NestedKey, inplace: bool = False, set_shared: bool = True
    ) -> LazyStackedTensorDict:
        tensordicts = [
            tensordict._exclude(*keys, inplace=inplace, set_shared=set_shared)
            for tensordict in self.tensordicts
        ]
        if inplace:
            self.tensordicts = tensordicts
            return self
        result = type(self)(
            *tensordicts, stack_dim=self.stack_dim, stack_dim_name=self._td_dim_name
        )
        if not is_dynamo_compiling() and self._vmap_mark is not None:
            _copy_vmap_mark(self, result)
        return result

    # Override: writes the part of the value that falls in each member into it,
    # so a new key goes only into the members that the index touches.
    def _setitem_index(self, index: IndexType, value: Any) -> None:
        if is_tensor_collection(value) or isinstance(value, dict):
            try:
                indexed_bs = _getitem_batch_size(self.batch_size, index)
            except ValueError as err:
                # a slice of a ragged dim, in eager mode only: under Dynamo,
                # _slice_length gives it the length 0
                if -1 not in self.batch_size or is_non_tensor(self):
                    raise
                plan = self._ragged_setitem_plan(index, value)
                if plan is None:
                    raise
                try:
                    for member, member_index, piece in plan:
                        self._setitem_member(member, member_index, piece)
                except Exception as write_error:
                    raise err from write_error
                return
            if isinstance(value, dict):
                value = TensorDict._new_unsafe(
                    value, batch_size=indexed_bs, device=self.device
                )
            if value.batch_size != indexed_bs:
                # try to expand
                try:
                    value = value.expand(indexed_bs)
                except RuntimeError as err:
                    raise RuntimeError(
                        f"indexed destination TensorDict batch size is {indexed_bs} "
                        f"(batch_size = {self.batch_size}, index={index}), "
                        f"which differs from the source batch size {value.batch_size}"
                    ) from err
            if _td_base._PACKED is not None:
                _td_base._check_packed_write(self, value, index, own_keys=False)
            for member, member_index, piece in self._split_value(
                index, value, own_keys=False
            ):
                if member_index is None:
                    self.tensordicts[member].update(piece, inplace=True)
                else:
                    self._setitem_member(member, member_index, piece)
        elif is_compiling() and self._mask_covers_stack_dim(index, value):
            # _split_index reads the mask into the positions of each member
            # with tolist(), which Dynamo cannot trace. A value that is the same
            # for every element needs no positions: each member takes its
            # slice of the mask, over all its batch dims (a 0-dim mask would
            # be read as a new dim).
            mask = index[0] if isinstance(index, tuple) else index
            mask = mask.reshape(
                mask.shape + (1,) * (self.batch_dims - mask.ndim)
            ).expand(self.batch_size)
            for member, td in enumerate(self.tensordicts):
                td[mask.select(self.stack_dim, member)] = value
        else:
            _set_at_each_key(self, value, index)

    def _ragged_setitem_plan(self, index: IndexType, value: Any) -> list | None:
        """The ``(member, member_index, piece)`` writes of ``value`` at an ``index`` that slices a ragged dim, for :meth:`_setitem_index`.

        Each member takes its piece as ``member[member_index] = piece``, as a
        stack without a ragged dim writes a part of a member. ``None`` keeps
        the error of the indexed batch size, with nothing written: for a
        dict, a whole member, a locked member, a piece without the rows of
        its member, a tensor leaf of the member that does not take the leaf
        of the piece, and an ``UnbatchedTensor`` leaf or destination. An
        error while writing (a leaf that requires grad) keeps what the
        members wrote before it, as a stack without a ragged dim does.
        """
        if not is_tensor_collection(value):
            return None
        try:
            indexed_bs = _ragged_getitem_batch_size(self.batch_size, index)
            lead = len(indexed_bs) - value.batch_dims
            if lead < 0 or -1 in indexed_bs[:lead]:
                return None
            # the value gives the size of each ragged dim
            target = indexed_bs[:lead] + torch.Size(
                value_size if size == -1 else size
                for size, value_size in zip(indexed_bs[lead:], value.batch_size)
            )
            if value.batch_size != target:
                # expand would turn a NonTensorData into a NonTensorStack
                if value._has_non_tensor:
                    return None
                value = value.expand(target)
            plan = list(self._split_value(index, value))
            for member, member_index, piece in plan:
                td = self.tensordicts[member]
                # a locked member would write its keys, then raise on a new one
                if member_index is None or td.is_locked:
                    return None
                td = td[member_index]
                if piece.batch_size != td.batch_size:
                    return None
                for key, leaf in piece.items(True, True, is_leaf=_is_leaf_nontensor):
                    dest = td._get_tuple(_unravel_key_to_tuple(key), None)
                    if _is_unbatched(leaf) or _is_unbatched(dest):
                        return None
                    if isinstance(dest, Tensor) and isinstance(leaf, Tensor):
                        # the shape check of the write, on the meta device
                        torch.empty(dest.shape, device="meta")[...] = torch.empty(
                            leaf.shape, device="meta"
                        )
        except Exception:
            return None
        return plan

    def _mask_covers_stack_dim(self, index: IndexType, value: Any) -> bool:
        """Whether ``index`` is a boolean mask of the leading batch dims, the stack dim included, ``value`` a number or a 0-dim tensor, and the members share their keys."""
        if isinstance(index, tuple) and len(index) == 1:
            index = index[0]
        return (
            not is_non_tensor(self)
            and isinstance(index, Tensor)
            and index.dtype is torch.bool
            and self.stack_dim < index.ndim <= self.batch_dims
            and self.batch_dims > 1
            and index.shape == self.batch_size[: index.ndim]
            and (
                isinstance(value, numbers.Number)
                or (isinstance(value, Tensor) and not value.ndim)
            )
            # A member writes all its keys; the stack writes only the shared ones
            and not self._has_exclusive_keys
        )

    def _setitem_member(self, member: int, member_index: IndexType, piece) -> None:
        """Write ``piece`` at ``member_index`` of the member at position ``member``, for :meth:`__setitem__`."""
        self.tensordicts[member][member_index] = piece

    # Override: a tensordict is in the stack if it is one of the members.
    def _contains_tensordict(self, item: Any) -> bool:
        if isinstance(item, TensorDictBase):
            return any(item is td for td in self.tensordicts)
        return super()._contains_tensordict(item)

    @overload
    def __getitem__(self, index: str | tuple[str, ...]) -> Any: ...

    @overload
    def __getitem__(self, index: IndexType) -> TensorDictBase: ...

    # Override: indexes the members, so the result is a lazy stack sharing their storage.
    def __getitem__(self, index: IndexType) -> Self | Tensor | TensorCollection | Any:
        if isinstance(index, (tuple, str)):
            index_key = _unravel_key_to_tuple(index)
            if index_key:
                leaf = self._get_tuple(index_key, NO_DEFAULT)
                if is_non_tensor(leaf):
                    # Only lazy stacks of non tensors are actually tensordict instances
                    if isinstance(leaf, TensorDictBase):
                        return leaf.tolist(as_linked_list=True)
                    return leaf.data
                return leaf
        split = self._split_index(index)
        if split.kind == _MEMBER:
            ((member, member_index, _),) = split.parts
            result = self.tensordicts[member]
            return result if member_index is None else result[member_index]
        # test the length, not the truth value: under torch.compile, the truth
        # value of the parts fixes the SymInt bounds of the slices they hold
        if len(split.parts) == 0:
            # e.g. an empty slice or mask along the stack dim. The result has a
            # dim of size 0 at the stack dim, or in the advanced block.
            empty_dim = split.dim
            if split.kind == _GATHER:
                empty_dim += split.shape.index(0)
            return self._empty_getitem_result(index, empty_dim)
        if split.kind == _STACK:
            items = []
            for member, member_index, _ in split.parts:
                item = self.tensordicts[member]
                if member_index is not None:
                    item = item[member_index]
                    if split.keepdim:
                        item = item.squeeze(split.dim)
                items.append(item)
            result = LazyStackedTensorDict.lazy_stack(
                items, split.dim, stack_dim_name=self._td_dim_name
            )
        else:
            items = [None] * split.shape.numel()
            for member, member_index, positions in split.parts:
                item = self.tensordicts[member]
                if member_index is not None:
                    item = item[member_index]
                if split.block:
                    for position, element in _zip_strict(
                        positions, item.unbind(split.dim)
                    ):
                        items[position] = element
                else:
                    for position in positions:
                        items[position] = item
            if self._td_dim_name is not None or self._has_names():
                names = _getitem_names(self.names, index)
                names = names[split.dim : split.dim + len(split.shape)]
            else:
                names = [None] * len(split.shape)
            result = _stack_block(items, split.shape, split.dim, names)
        if self.is_locked:
            result.lock_()
        return result

    __getitems__ = __getitem__

    # Override: compares each member, so that members with different shapes
    # work, and stacks the results lazily.
    def _compare(self, other, op, reflected_op, default):
        if is_tensorclass(other):
            return getattr(other, reflected_op)(self)
        if isinstance(other, (dict,)):
            # we may want to broadcast it instead
            other = TensorDict._from_dict_impl(other, batch_size=self.batch_size)
        if _is_tensor_collection(type(other)):
            self_expand = self
            if other.batch_size != self.batch_size:
                # Broadcast the batch sizes, as TensorDict comparisons do
                try:
                    shape = torch.broadcast_shapes(self.batch_size, other.batch_size)
                except RuntimeError as err:
                    raise RuntimeError(
                        f"Could not compare tensordicts with shapes {self.shape} and {other.shape}"
                    ) from err
                if other.batch_size != shape:
                    other = other.expand(shape)
                if self.batch_size != shape:
                    self_expand = self.expand(shape)
                    if not isinstance(self_expand, LazyStackedTensorDict):
                        # expand returns a dense TensorDict when it can
                        return getattr(self_expand, op)(other)
            out = []
            for td0, td1 in _zip_strict(
                self_expand.tensordicts, other.unbind(self_expand.stack_dim)
            ):
                out.append(getattr(td0, op)(td1))
            result = LazyStackedTensorDict.lazy_stack(out, self_expand.stack_dim)
            if not is_dynamo_compiling() and self._vmap_mark is not None:
                _copy_vmap_mark(self, result)
            return result
        if isinstance(other, (numbers.Number, Tensor)):
            if (
                isinstance(other, Tensor)
                and other.ndim
                and _broadcasts_to(other.shape, self.batch_size)
            ):
                # Each member gets its slice, as each row of a TensorDict does
                others = other.expand(self.batch_size).unbind(self.stack_dim)
                out = [
                    getattr(td, op)(_other)
                    for td, _other in _zip_strict(self.tensordicts, others)
                ]
            else:
                # A number, a 0-dim tensor or a tensor that only broadcasts
                # against the members goes whole to each member
                out = [getattr(td, op)(other) for td in self.tensordicts]
            result = LazyStackedTensorDict.lazy_stack(out, self.stack_dim)
            if not is_dynamo_compiling() and self._vmap_mark is not None:
                _copy_vmap_mark(self, result)
            return result
        if op not in ("__eq__", "__ne__"):
            raise ValueError(f"Incompatible value {type(other)} for op {op}.")
        return default

    def _cast_reduction(
        self,
        *,
        reduction_name,
        dim=NO_DEFAULT,
        keepdim=NO_DEFAULT,
        tuple_ok=True,
        further_reduce: bool,
        **kwargs,
    ):
        if dim is None and not keepdim:
            # dim=None reduces over all the elements, as an omitted dim does
            dim = NO_DEFAULT
        if further_reduce and (dim is NO_DEFAULT or dim is None or dim == "feature"):
            # Options for a tensordict result, which torch doesn't take
            for key in ("values_only", "call_on_nested", "batch_size"):
                kwargs.pop(key, None)
            if dim is NO_DEFAULT:
                # It is not very memory-efficient to do this, but it's the easiest to cover all use cases
                agglomerate = [
                    val.contiguous().flatten() for val in self._values_list(True, True)
                ]
                agglomerate = torch.cat(agglomerate, dim=-1)
                return getattr(torch, reduction_name)(agglomerate, **kwargs)
            elif dim == "feature":

                def proc_val(val):
                    val = val.contiguous()
                    if val.ndim > self.ndim:
                        val = val.flatten(self.ndim, -1)
                    else:
                        val = val.unsqueeze(-1)
                    return val

                agglomerate = [
                    proc_val(val)
                    for val in self.values(
                        True,
                        True,
                    )
                ]
                dim = -1
                cat_dim = -1
                keepdim = False
            else:
                # dim=None reduces all dims, including the new one the leaves
                # are stacked on
                agglomerate = [
                    val.contiguous().unsqueeze(self.stack_dim)
                    for val in self.values(True, True)
                ]
                cat_dim = self.stack_dim
            if keepdim is not NO_DEFAULT:
                kwargs["keepdim"] = keepdim
            agglomerate = torch.cat(agglomerate, dim=cat_dim)
            return getattr(torch, reduction_name)(agglomerate, dim=dim, **kwargs)

        # Reduce a dense copy, also for reduce=True with an int or tuple dim
        try:
            td: TensorDict = self.to_tensordict()
        except Exception:
            raise RuntimeError(
                f"{reduction_name} requires this object to be cast to a regular TensorDict. "
                f"If you need {type(self).__name__} to support {reduction_name}, help us by filing an issue"
                f" on github!"
            )
        return td._cast_reduction(
            reduction_name=reduction_name,
            dim=dim,
            keepdim=keepdim,
            tuple_ok=tuple_ok,
            further_reduce=further_reduce,
            **kwargs,
        )

    # Override: all()/any() without a dim combine the members, which need not
    # stack into dense tensors.
    def _reduction_parts(self):
        return self.tensordicts

    # Override: the members do not have the stack dim, and a softmax along the
    # stack dim mixes the members.
    def _softmax(self, dim: int, dtype: torch.dtype | None) -> Self:
        if not self.tensordicts or self._is_vmapped or self._is_non_tensor:
            # Under vmap over the stack dim, the batch size has no stack dim.
            return super()._softmax(dim, dtype)
        if dim != self.stack_dim:
            member_dim = dim if dim < self.stack_dim else dim - 1
            return type(self)(
                *[td._softmax(member_dim, dtype) for td in self.tensordicts],
                stack_dim=self.stack_dim,
                stack_dim_name=self._td_dim_name,
            )
        if any(shape is None for shape in _entry_shapes(self).values()):
            # TODO(#2359): members whose entries have different shapes cannot
            # be stacked; they keep the previous result, which normalises the
            # leaves of each member along the dim ``dim`` of the leaf.
            return self._fast_apply(lambda x: torch.softmax(x, dim=dim, dtype=dtype))
        # Along the stack dim, softmax the stacked entries and give each
        # member its slice.
        values = self.to_tensordict()._softmax(dim, dtype)

        def softmax(x, value):
            if value is None:
                # An entry that only some members have is not in the dense
                # copy: its leaves get what TensorDictBase._softmax gives them.
                return torch.softmax(x, dim=dim, dtype=dtype)
            # a copy, so that each member owns its entries
            return value.clone(memory_format=torch.contiguous_format)

        return self._fast_apply(softmax, values, default=None)

    # Override: the members may have different names.
    def _reduced_names(self, dim):
        try:
            names = self._maybe_names()
        except (IndexError, ValueError):
            # a stack without members, or members with different names
            return None
        if names is None:
            return None
        names = [name for i, name in enumerate(names) if i != dim]
        # the stack dim may have the name of a member dim
        named = [name for name in names if name is not None]
        if len(set(named)) != len(named):
            return None
        return names

    def _send(
        self,
        dst: int | None,
        _tag: int = -1,
        pseudo_rand: bool = False,
        group: "torch.distributed.ProcessGroup" | None = None,
        group_dst: int | None = None,
    ) -> int:
        for td in self.tensordicts:
            _tag = td._send(
                dst,
                _tag=_tag,
                pseudo_rand=pseudo_rand,
                group=group,
                group_dst=group_dst,
            )
        return _tag

    def _isend(
        self,
        dst: int | None,
        _tag: int = -1,
        _futures: list[torch.Future] | None = None,
        pseudo_rand: bool = False,
        group: "torch.distributed.ProcessGroup" | None = None,
        return_early: bool = False,
        group_dst: int | None = None,
    ) -> int | list[torch.Future]:
        if _futures is None:
            is_root = True
            _futures = []
        else:
            is_root = False
        for td in self.tensordicts:
            _tag = td._isend(
                dst,
                _tag=_tag,
                pseudo_rand=pseudo_rand,
                _futures=_futures,
                group=group,
                group_dst=group_dst,
            )
        if is_root and not return_early:
            for _future in _futures:
                _future.wait()
        elif is_root and return_early:
            return _futures
        return _tag

    def _recv(
        self,
        src: int | None,
        _tag: int = -1,
        pseudo_rand: bool = False,
        group: "torch.distributed.ProcessGroup" | None = None,
        group_src: int | None = None,
    ) -> int:
        for td in self.tensordicts:
            _tag = td._recv(
                src,
                _tag=_tag,
                pseudo_rand=pseudo_rand,
                group=group,
                group_src=group_src,
            )
        return _tag

    def _irecv(
        self,
        src: int | None,
        return_premature: bool = False,
        _tag: int = -1,
        _future_list: list[torch.Future] | None = None,
        pseudo_rand: bool = False,
        group: "torch.distributed.ProcessGroup" | None = None,
        group_src: int | None = None,
    ) -> tuple[int, list[torch.Future]] | list[torch.Future] | None:
        root = False
        if _future_list is None:
            _future_list = []
            root = True
        for td in self.tensordicts:
            _tag, _future_list = td._irecv(
                src=src,
                return_premature=return_premature,
                _tag=_tag,
                _future_list=_future_list,
                pseudo_rand=pseudo_rand,
                group=group,
                group_src=group_src,
            )

        if not root:
            return _tag, _future_list
        elif return_premature:
            return _future_list
        else:
            for future in _future_list:
                future.wait()
            return

    # Override: issues the collectives of a dense tensordict with the same
    # keys and shapes, one per key on the stacked leaf. That leaf is a copy, so
    # rank dst, the only rank where the result is defined, writes it back into
    # the members: with async_op, in a callback once that reduction completes;
    # in sync mode, at the root after the last collective, so that a failing
    # write-back cannot stop the collectives of rank dst.
    def _reduce(
        self,
        dst,
        op=None,
        async_op=False,
        return_premature=False,
        _future_list=None,
        group=None,
        _bucketed=False,
    ):
        from torch import distributed as dist

        if op is None:
            op = dist.ReduceOp.SUM
        root = False
        if _future_list is None:
            _future_list = []
            root = True
        is_dst = dist.get_rank() == dst

        def write_back(key, value):
            # Like dist.reduce into a dense leaf that requires grad. no_grad is
            # per thread, and the callback can run on a thread of the backend.
            with torch.no_grad():
                self._set_str(
                    key, value, inplace=True, validated=True, ignore_lock=True
                )

        for key in self.sorted_keys:
            value = self._get_str(key, NO_DEFAULT)
            if _is_tensor_collection(type(value)):
                _future_list = value._reduce(
                    dst=dst,
                    op=op,
                    async_op=async_op,
                    _future_list=_future_list,
                    group=group,
                    _bucketed=_bucketed,
                )
                continue
            elif not isinstance(value, Tensor):
                raise NotImplementedError(f"Type {type(value)} is not supported.")
            if _bucketed:
                write = functools.partial(write_back, key, value) if is_dst else None
                _future_list.append((value, write))
                continue
            work = dist.reduce(value, dst=dst, op=op, async_op=async_op, group=group)
            if is_dst and async_op:
                work = work.get_future().then(
                    lambda _, key=key, value=value: write_back(key, value)
                )
            elif is_dst:
                work = functools.partial(write_back, key, value)
            _future_list.append(work)
        if not root:
            return _future_list
        elif async_op and return_premature:
            return _future_list
        self._finish_reduce(_future_list, async_op)

    # Override: deletes the entry of each member that has it.
    def _del(self, key: tuple[str, ...]) -> None:
        if not key:
            raise KeyError(_GENERIC_NESTED_ERR.format(key))
        is_nested = len(key) > 1
        is_deleted = False
        for td in self.tensordicts:
            # Not all sub-tensordicts need to have the entry, but one must
            # have it (or an error is thrown). A tensordict that appears twice
            # in the stack no longer has the entry the second time (no id()
            # check: under torch.compile it guards on the id of every member).
            if key[0] in td.keys():
                if is_nested:
                    # For nested keys, check the full path exists
                    if key in td.keys(True):
                        td.del_(key)
                        is_deleted = True
                else:
                    td.del_(key)
                    is_deleted = True
        if not is_deleted:
            # a path through an entry that is not a tensordict raises
            # ValueError, as in TensorDict
            keys = self.keys(True)
            for i in range(1, len(key)):
                prefix = key[:i]
                if prefix not in keys:
                    break
                entry_class = self.entry_class(prefix)
                if not _is_tensor_collection(entry_class):
                    rest = key[i] if len(key) == i + 1 else key[i:]
                    raise ValueError(
                        f"{key[i - 1]!r} is a {entry_class.__name__}, not a "
                        f"tensordict, so it has no entry {rest!r}."
                    )
            raise KeyError(
                f"Key {key[0] if len(key) == 1 else key} not found in any of the "
                "stacked tensordicts."
            )

    # Override: with a default, a key three or more levels deep that
    # keys(True) does not hold returns the default without reading it.
    def pop(self, key: NestedKey, default: Any = NO_DEFAULT) -> CompatibleType:
        if default is not NO_DEFAULT:
            key_tuple = _unravel_key_to_tuple(key)
            if len(key_tuple) > 2 and key_tuple not in self.keys(True):
                return default
        return super().pop(key, default)

    # Override: shares each member.
    def _share_memory_(self) -> None:
        for td in self.tensordicts:
            td.share_memory_()
        self.lock_()

    # Override: detaches each member.
    def _detach_(self) -> None:
        for td in self.tensordicts:
            td.detach_()

    def _memmap_(
        self,
        *,
        prefix: str | None = None,
        copy_existing: bool = False,
        executor=None,
        futures=None,
        inplace=True,
        like=False,
        share_non_tensor,
        robust_key: bool = True,
        existsok,
    ) -> Self:
        if prefix is not None:
            save = _TOP_LEVEL_SAVE.get()
            n = len(self.tensordicts)
            # A save over a longer stack leaves its extra members on disk: the
            # load then reads only n members, once the save is complete (#3579).
            num_members = (
                {"num_members": n, "save_id": save.lazy_stack_id()}
                if save is not None and os.path.exists(os.path.join(prefix, str(n)))
                else {}
            )
            prefix = Path(prefix)

            def save_metadata(prefix=prefix, self=self):
                prefix = Path(prefix)
                if not prefix.exists():
                    os.makedirs(prefix, exist_ok=True)
                with open(prefix / "meta.json", "wb") as f:
                    from tensordict._utils_key_json import json_dumps

                    json_str = json_dumps(
                        {
                            "_type": str(type(self)),
                            **_format_metadata(type(self)),
                            "stack_dim": self.stack_dim,
                            "stack_dim_name": self._td_dim_name,
                            **num_members,
                        }
                    )
                    # Ensure we write bytes to the binary file
                    if isinstance(json_str, str):
                        f.write(json_str.encode("utf-8"))
                    else:
                        f.write(json_str)

            if executor is None:
                save_metadata()
            else:
                futures.append(executor.submit(save_metadata))

        results = []
        for i, td in enumerate(self.tensordicts):
            results.append(
                td._memmap_(
                    prefix=(prefix / str(i)) if prefix is not None else None,
                    copy_existing=copy_existing,
                    executor=executor,
                    futures=futures,
                    inplace=inplace,
                    like=like,
                    share_non_tensor=share_non_tensor,
                    existsok=existsok,
                    robust_key=robust_key,
                )
            )
        if not inplace:
            stacked = LazyStackedTensorDict.lazy_stack(
                results, dim=self.stack_dim, stack_dim_name=self._td_dim_name
            )
            try:
                stacked._device = torch.device("cpu")
            except AttributeError:
                # #3921: lazy_stack wraps members of one tensorclass in that class,
                # whose __setattr__ refuses _device; keep a lazy stack of the
                # members, as memmap_() does.
                stacked = LazyStackedTensorDict(
                    *results, stack_dim=self.stack_dim, stack_dim_name=self._td_dim_name
                )
                stacked._device = torch.device("cpu")
            results = stacked
            if executor is not None:
                save = _TOP_LEVEL_SAVE.get()
                if save is not None:
                    # #3909: its lock cache is erased once the keys are in order
                    save.key_orders.append((results, ()))
        else:
            results = self
            # The leaves leave the consolidated storage
            self._mark_consolidated_stale()
            results._device = torch.device("cpu")
        return results

    @classmethod
    def _load_memmap(
        cls,
        prefix: str,
        metadata: dict,
        device: torch.device | None = None,
        *,
        out=None,
        robust_key: bool = True,
        allow_pickle: bool | None = None,
        mode: str | None = None,
        **kwargs,
    ) -> LazyStackedTensorDict:
        tensordicts = []
        i = 0
        stack_dim = metadata["stack_dim"]
        # A save over a longer stack leaves its extra members on disk (#3579).
        num_members = metadata.get("num_members")
        save_id = _LOAD_COMPLETED_SAVE.get()
        if (
            not save_id
            or metadata.get("save_id") != save_id
            or type(num_members) is not int
        ):
            num_members = None

        def is_saved(i):
            return (num_members is None or i < num_members) and (
                prefix / str(i)
            ).exists()

        if out is not None:
            out = out.unbind(stack_dim)
            num_saved = 0
            while is_saved(num_saved):
                num_saved += 1
            if num_saved != len(out):
                raise ValueError(
                    f"Cannot load {num_saved} stacked tensordicts into a stack "
                    f"of {len(out)} tensordicts."
                )
        while is_saved(i):
            tensordicts.append(
                TensorDict.load_memmap(
                    prefix / str(i),
                    device=device,
                    **kwargs,
                    non_blocking=True,
                    out=out[i] if out is not None else None,
                    robust_key=robust_key,
                    allow_pickle=allow_pickle,
                    mode=mode,
                )
            )
            i += 1
        result = cls(*tensordicts, stack_dim=stack_dim, **kwargs)
        # Set after construction: a subclass's __init__ may not take
        # stack_dim_name.
        stack_dim_name = metadata.get("stack_dim_name")
        if stack_dim_name is not None:
            result._td_dim_name = stack_dim_name
        return result

    # Override: expand each member, which keeps the stack lazy when the
    # expanded members differ. The names come from the members and the stack
    # dim name, so ``names`` is not used.
    def _expand(self, shape: torch.Size, names: list | None) -> TensorDictBase:
        # We need to reprod the elements if shape is (1,)
        if shape[self.stack_dim - self.ndim] != len(self.tensordicts):
            # expand has checked that the stack dim has size 1
            tds = [
                self.tensordicts[0].copy()
                for _ in range(shape[self.stack_dim - self.ndim])
            ]
        else:
            tds = self.tensordicts
        stack_dim = len(shape) + self.stack_dim - self.ndimension()
        new_shape_tensordicts = [v for i, v in enumerate(shape) if i != stack_dim]
        tensordicts = [td.expand(new_shape_tensordicts) for td in tds]
        result = LazyStackedTensorDict.maybe_dense_stack(tensordicts, dim=stack_dim)
        if self._td_dim_name is not None:
            # maybe_dense_stack leaves the stack dim unnamed
            if isinstance(result, LazyStackedTensorDict):
                # a stack of lazy stacks can come back stacked along another dim
                if result.stack_dim == stack_dim:
                    result._td_dim_name = self._td_dim_name
            elif isinstance(result, TensorDict):
                result_names = result.names
                result_names[stack_dim] = self._td_dim_name
                try:
                    result.names = result_names
                except (IndexError, ValueError):
                    # it holds a lazy stack whose members have different
                    # names, which can't be renamed: leave the dim unnamed
                    pass
        return result

    # Override: updates each member, which keeps exclusive keys and vmapped stacks working.
    def _update_entries(
        self,
        input_dict_or_td: dict[str, CompatibleType] | T,
        *,
        clone: bool,
        inplace: bool,
        non_blocking: bool,
        keys_to_update: list[NestedKey] | None,
        is_leaf: Callable[[Type], bool],
        update_batch_size: bool,
        ignore_lock: bool,
    ) -> Self:
        # We iterate over the tensordicts rather than iterating over the keys,
        # which requires stacking and unbinding but is also not robust to missing keys.
        if isinstance(input_dict_or_td, dict):
            if not clone and keys_to_update is None:
                # each member would hold itself, which a member does not see
                # for a nested key
                for key, value in input_dict_or_td.items():
                    if value is self:
                        raise ValueError(_SELF_NESTING_ERROR.format(key))
            self._check_tuple_keys(input_dict_or_td)
            input_dict_or_td = TensorDict._from_dict_impl(
                input_dict_or_td, batch_size=self.batch_size
            )
        kwargs = {
            "clone": clone,
            "inplace": inplace,
            "keys_to_update": keys_to_update,
            "non_blocking": non_blocking,
            "is_leaf": is_leaf,
            "update_batch_size": update_batch_size,
            "ignore_lock": ignore_lock,
        }

        if (
            isinstance(input_dict_or_td, LazyStackedTensorDict)
            and input_dict_or_td.stack_dim == self.stack_dim
        ):
            n = len(self.tensordicts)
            sources = input_dict_or_td.tensordicts
            if len(sources) != n and update_batch_size:
                if len(sources) > n:
                    # the extra members of the source are appended (#2206), after
                    # the checks of TensorDictBase._update_entries for a source of
                    # another batch size
                    if inplace:
                        raise RuntimeError(
                            "Source and destination tensor collection shapes mismatch, but "
                            "update was called with inplace=True, which cannot be achieved."
                        )
                    if keys_to_update is not None:
                        raise RuntimeError(
                            "Updating tensordicts of different batch-size with keys_to_update "
                            "is currently not supported."
                        )
                keys_source = set(input_dict_or_td.keys(True))
                keys_dest = set(self.keys(True))
                if not keys_dest.issubset(keys_source):
                    raise RuntimeError(
                        "Some keys of the dest tensordict are not present in the source "
                        "during update with mismatching batch-size. "
                        f"batch_size of source={input_dict_or_td.batch_size}, batch_size of dest={self.batch_size}, "
                        f"keys in dest but not in source: {{{keys_dest - keys_source}}}."
                    )
                if len(sources) < n:
                    hook_out, hook_in = self._hook_out, self._hook_in
                    self.__init__(
                        *sources,
                        stack_dim=self.stack_dim,
                        stack_dim_name=self._td_dim_name,
                    )
                    self._hook_out, self._hook_in = hook_out, hook_in
                    return self
            elif len(sources) < n:
                raise ValueError(
                    "cannot update stacked tensordicts with different shapes when update_batch_size=False."
                )
            # In place, the tensors would have to be copied too, as update_() does.
            if len(sources) > 1 and not inplace:
                as_read = (
                    _sources_as_read_compiled
                    if is_dynamo_compiling()
                    else _sources_as_read
                )
                sources = as_read(
                    sources if update_batch_size else sources[:n],
                    self.tensordicts,
                    is_leaf,
                    update_batch_size,
                )
            _update_members(zip(self.tensordicts, sources), kwargs)
            if update_batch_size:
                self._reset_member_batch_size()
            if len(sources) > n and update_batch_size:
                self.extend([td.copy() for td in sources[n:]])
            # without update_batch_size, the extra members of a longer source
            # are left out
            return self

        if self._hook_in is not None:
            self_upd = self._hook_in(self)
            input_dict_or_td = self._hook_in(input_dict_or_td)
        else:
            self_upd = self
        # Then we can decompose the tensordict along its stack dim
        if input_dict_or_td.ndim <= self_upd.stack_dim or input_dict_or_td.batch_size[
            self_upd.stack_dim
        ] != len(self_upd.tensordicts):
            # We receive a tensordict with a different batch-size than self.
            # If update_batch_size is True, we can just convert the input tensordict to a lazy stack and update.
            # This will change self, most likely removing a bunch of sub-tensordicts but we're good because the
            # user is interested in modifying the batch-size.
            # If update_batch_size is False, we need to try to change the batch-size of the input tensordict.
            # That can only be done in restricted cases, so we raise an error if the batch-size of self (which must
            # remain unchanged) is incompatible with the content of the input tensordict.
            if update_batch_size:
                return self.update(
                    input_dict_or_td.to_lazystack(self.stack_dim), **kwargs
                )
            # if the batch-size does not permit unbinding, let's first try to reset the batch-size.
            input_dict_or_td = input_dict_or_td.copy()
            batch_size = self_upd.batch_size
            if self_upd._hook_out is not None:
                batch_size = list(batch_size)
                batch_size.insert(self_upd.stack_dim, len(self_upd.tensordicts))
            try:
                input_dict_or_td.batch_size = batch_size
            except RuntimeError as err:
                raise ValueError(
                    "cannot update stacked tensordicts with different shapes."
                ) from err
        _update_members(
            _zip_strict(
                self_upd.tensordicts, input_dict_or_td.unbind(self_upd.stack_dim)
            ),
            kwargs,
        )
        if update_batch_size:
            self_upd._reset_member_batch_size()
        if self._hook_out is not None:
            self_upd = self._hook_out(self_upd)
        else:
            self_upd = self
        return self_upd

    def _check_tuple_keys(self, source: dict) -> None:
        """Raises as a TensorDict does for a tuple key of ``source`` that goes through a tensor of a member.

        ``TensorDict.from_dict`` would turn such a key into a sub-tensordict
        that replaces the tensor.
        """
        for key in source:
            key = _unravel_key_to_tuple(key)
            if len(key) < 2:
                continue
            for node in self.tensordicts:
                for subkey in key[:-1]:
                    entry = node._get_str(subkey, None)
                    if entry is None:
                        break
                    if not _is_tensor_collection(type(entry)):
                        raise KeyError(
                            f"The entry {subkey} is already present in tensordict {node}."
                        )
                    node = entry

    # Override: splits the source along the stack dim and updates each member.
    # The leaves that the members copy on the fast route of update_ are paired
    # and checked first, so that a part of the source that a member rejects
    # raises before any member is written (#2776).
    def _update_(
        self,
        input_dict_or_td: dict[str, CompatibleType] | T,
        *,
        clone: bool,
        non_blocking: bool,
        keys_to_update: list[tuple[str, ...]] | None,
    ) -> Self:
        if not is_tensor_collection(input_dict_or_td):
            input_dict_or_td = TensorDict.from_dict(
                input_dict_or_td, batch_dims=self.batch_dims
            )
        if (
            # tensordicts skip the checks below: Dynamo answers isinstance
            # from the type it guards, and adds no guard
            not isinstance(input_dict_or_td, TensorDictBase)
            and getattr(type(input_dict_or_td), "_is_tensorclass", False)
        ):
            # a read of a lazy stack of tensorclasses holds the members in its
            # tensordict: write it as update_ on the tensorclass does (#3822).
            # Code that Dynamo compiles is left as is: the check of the
            # members would guard on their identity.
            inner = input_dict_or_td._tensordict
            if (
                isinstance(inner, LazyStackedTensorDict)
                and not is_dynamo_compiling()
                and _reorders_members(inner.tensordicts, self.tensordicts)
            ):
                input_dict_or_td = inner
        if _td_base._PACKED is not None and _td_base._holds_packed(
            self, keys_to_update
        ):
            # before a member is written, and also for a value without such an entry
            _td_base._PACKED._check_write(
                self, input_dict_or_td, keys_to_update=keys_to_update, broadcasts=True
            )
        reorders = isinstance(
            input_dict_or_td, LazyStackedTensorDict
        ) and _reorders_members(input_dict_or_td.tensordicts, self.tensordicts)
        pieces = self._update_pieces(input_dict_or_td)
        stacked = None
        if reorders and is_compiling():
            # Inductor writes stale values where the copies read clones of
            # the other destinations (#3518): read the pieces from one new
            # tensor per key instead, where stacking cannot raise
            stacked = _stack_reordered_source(input_dict_or_td)
        if stacked is not None:
            stacked_pieces = self._update_pieces(stacked)
            if len(pieces) == len(input_dict_or_td.tensordicts) and all(
                map(operator.is_, pieces, input_dict_or_td.tensordicts)
            ):
                # as below, a member that is its own piece is written from
                # itself, as before
                stacked_pieces = [
                    dest if piece is dest else new
                    for piece, new, dest in zip(
                        pieces, stacked_pieces, self.tensordicts
                    )
                ]
            pieces = stacked_pieces
        elif reorders:
            # The members are written one after another. A source that holds
            # the members in another order, as a read of this stack such as
            # td[perm] does, would give a later member a value that an
            # earlier one overwrote (#3444): copy the pieces first. A member
            # that is its own piece is not copied, so that it is written as
            # before. Only the tensors are copied: the non-tensor data is
            # written by reference, as for other sources.
            if len(pieces) == len(input_dict_or_td.tensordicts) and all(
                map(operator.is_, pieces, input_dict_or_td.tensordicts)
            ):
                pieces = [
                    piece if piece is dest else piece.apply(lambda x: x.clone())
                    for piece, dest in zip(pieces, self.tensordicts)
                ]
            else:
                pieces = self._update_pieces(
                    input_dict_or_td.apply(lambda x: x.clone())
                )
        if keys_to_update is None:
            plans = self._member_plans(pieces, non_blocking)
        else:
            plans = [None] * len(pieces)
        dests, sources, ends = [], [], []
        for plan in plans:
            if plan is not None:
                dests += plan[0]
                sources += plan[1]
            ends.append(len(dests))
        # a copy into the first member, unless it is a lazy stack, raises
        # before the other members are written: their pairs are checked first
        start = 0
        if (
            None not in plans
            and plans
            and not isinstance(self.tensordicts[0], LazyStackedTensorDict)
        ):
            start = ends[0]
        _raise_if_update_fails(
            self.tensordicts, pieces, plans, dests, sources, ends, non_blocking, start
        )
        # the members on other routes are written first: one that raises
        # leaves the planned members unchanged
        for td_dest, td_source, plan in _zip_strict(self.tensordicts, pieces, plans):
            if plan is None:
                td_dest.update_(
                    td_source,
                    clone=clone,
                    non_blocking=non_blocking,
                    keys_to_update=keys_to_update,
                )
        if dests:
            try:
                _copy_leaves(dests, sources, non_blocking)
            except RuntimeError:
                # the copy checks the leaves that require grad before the
                # shapes of the first member: raise as update_ of that
                # member does where both fail
                _raise_if_update_fails(
                    self.tensordicts, pieces, plans, dests, sources, ends, non_blocking
                )
                raise
        for plan in plans:
            if plan is not None and plan[2] is not None:
                plan[2]()
        return self

    # Override: joins the plans of the members.
    def _update_plan(
        self, input_dict_or_td: TensorDictBase, *, non_blocking: bool
    ) -> tuple[list[Tensor], list[Tensor], Callable[[], None] | None] | None:
        """The plans of the members, joined; ``None`` where a member takes another route of ``update_``.

        Called by the ``_update_`` of a lazy stack that stacks ``self``,
        which then calls ``update_`` on ``self`` for a ``None``.
        """
        plans = self._member_plans(self._update_pieces(input_dict_or_td), non_blocking)
        if any(plan is None for plan in plans):
            return None
        finishes = [plan[2] for plan in plans if plan[2] is not None]

        def finish():
            for member_finish in finishes:
                member_finish()

        return (
            [dest for plan in plans for dest in plan[0]],
            [source for plan in plans for source in plan[1]],
            finish if finishes else None,
        )

    def _member_plans(
        self, pieces: Sequence[TensorDictBase], non_blocking: bool
    ) -> list:
        """The plan of the update of each member by its part of the source, as ``TensorDictBase._update_plan`` returns it.

        ``None`` for a member that ``update_`` writes on another route: one
        whose class has its own ``update_`` or ``_update_``, such as a
        ``TensorDictParams``, or that holds a tensordict that reads copies,
        such as an h5 file, or whose leaves match none of its part.
        """
        plans = []
        for td, piece in _zip_strict(self.tensordicts, pieces):
            plan = None
            if type(td).update_ is TensorDictBase.update_ and type(td)._update_ in (
                TensorDictBase._update_,
                LazyStackedTensorDict._update_,
            ):
                try:
                    plan = td._update_plan(piece, non_blocking=non_blocking)
                except _NestedReadsCopies:
                    if (
                        type(td)._inplace_on_nested_copies
                        is TensorDictBase._inplace_on_nested_copies
                        # a TypedTensorDict over a file
                        or type(td)._wrapped_attr is not None
                        and td._reads_return_copies
                    ):
                        # a file, which update_ writes on its fast route
                        # too, once it has raised so
                        plan = _on_copies(
                            td._update_plan, piece, non_blocking=non_blocking
                        )
            plans.append(plan)
        return plans

    def _update_pieces(self, source: TensorDictBase) -> Sequence[TensorDictBase]:
        """The part of ``source`` that ``update_`` writes into each member."""
        stack_dim = self.stack_dim
        if source.batch_dims > stack_dim and source.batch_size[stack_dim] == len(
            self.tensordicts
        ):
            return source.unbind(stack_dim)
        return [self._broadcast_piece(source, i) for i in range(len(self.tensordicts))]

    def _broadcast_piece(self, source: T, i: int) -> TensorDictBase:
        """The part of ``source`` that :meth:`update_` writes into member ``i``, for a source that cannot be split along the stack dim.

        Each leaf of ``source`` broadcasts to the leaf of ``self``, as in
        ``TensorDict.update_``: it is indexed at ``i`` along the stack dim if
        it has that dim, and goes whole to each member otherwise. An
        ``UnbatchedTensor`` leaf of the members has no batch dims: where the
        stack dim cannot face the dim found that way, it faces the dim of
        ``value`` before the shape of the leaf, as for a stack along dim 0.
        """
        member = self.tensordicts[i]
        piece = {}
        for key, value in source.items(True, True, is_leaf=_is_leaf_nontensor):
            if isinstance(value, Tensor):
                dest = member._get_tuple(_unravel_key_to_tuple(key), None)
                if isinstance(dest, Tensor):
                    # the dim of value that the stack dim of self faces when
                    # the shapes are aligned on the right, as torch does
                    dim = self.stack_dim + value.ndim - dest.ndim - 1
                    if (
                        dim >= 0
                        and value.shape[dim] not in (len(self.tensordicts), 1)
                        and _is_unbatched(dest)
                    ):
                        # an unbatched leaf has no batch dims
                        dim = value.ndim - dest.ndim - 1
                    if dim >= 0:
                        if value.shape[dim] == len(self.tensordicts):
                            value = value.select(dim, i)
                        elif value.shape[dim] == 1:
                            value = value.select(dim, 0)
                        else:
                            raise ValueError(
                                "cannot update stacked tensordicts with different shapes."
                            )
            piece[key] = value
        return TensorDict(piece, batch_size=[])

    # Override: splits the index and the source over the members.
    def _update_at_(
        self,
        input_dict_or_td: dict[str, CompatibleType] | T,
        idx: IndexType,
        *,
        clone: bool,
        non_blocking: bool,
        keys_to_update: list[tuple[str, ...]] | None,
    ) -> Self:
        if isinstance(idx, tuple) and any(element is Ellipsis for element in idx[:-1]):
            # each entry reads the Ellipsis on its own dims, as in set_at_
            if _td_base._PACKED is not None:
                input_dict_or_td = _td_base._join_packed(input_dict_or_td)
            return TensorDictBase._update_at_(
                self,
                input_dict_or_td,
                idx,
                clone=clone,
                non_blocking=non_blocking,
                keys_to_update=keys_to_update,
            )
        ragged_error = None
        dynamo_batch_size = None
        try:
            indexed_bs = _getitem_batch_size(self.batch_size, idx)
            if (
                is_dynamo_compiling()
                and _has_minus_one(self.batch_size)
                and _slices_ragged_dim(self.batch_size, idx)
            ):
                # the ValueError that slice.indices raises in eager mode. A
                # value that the ragged branch rejects keeps the batch size
                # that Dynamo gives instead.
                dynamo_batch_size = indexed_bs
                raise ValueError("length should not be negative")
        except ValueError as err:
            if (
                not _has_minus_one(self.batch_size)
                or not _is_tensor_collection(type(input_dict_or_td))
                # the members may skip the non-tensor leaves of the value
                or input_dict_or_td._has_non_tensor
            ):
                if dynamo_batch_size is None:
                    raise
            else:
                # a slice of a ragged dim: each member checks its own piece
                ragged_error = err
                indexed_bs = _ragged_getitem_batch_size(self.batch_size, idx)
        if not _is_tensor_collection(type(input_dict_or_td)):
            input_dict_or_td = TensorDict._from_dict_impl(
                input_dict_or_td, batch_size=indexed_bs
            )
        elif input_dict_or_td.batch_size != indexed_bs:
            lead = len(indexed_bs) - input_dict_or_td.batch_dims
            expanded = None
            if (
                ragged_error is None
                and lead > 0
                and -1 in indexed_bs[:lead]
                and not is_dynamo_compiling()
            ):
                # the index keeps a ragged dim that the value lacks, which
                # expand cannot add: each member broadcasts the value. Under
                # Dynamo, such a value keeps the path below.
                try:
                    expanded = input_dict_or_td.expand(indexed_bs)
                except RuntimeError as expand_error:
                    value = input_dict_or_td
                    if is_tensorclass(value):
                        if is_non_tensor(value) or value._non_tensordict:
                            raise
                        # A tensor-only tensorclass has the same writable
                        # leaves as its backing tensordict (#3561).
                        value = value._tensordict
                    return self._update_at_ragged_broadcast(
                        value,
                        idx,
                        indexed_bs,
                        lead,
                        expand_error,
                        non_blocking=non_blocking,
                        keys_to_update=keys_to_update,
                    )
            if ragged_error is not None and lead >= 0:
                # each member broadcasts the value over a sliced ragged dim
                # that the value lacks or has with size 1. A member does not
                # broadcast a nested tensordict of the value, and it would
                # write the other leaves before it raises, so such a value
                # still raises.
                value_bs = (1,) * lead + tuple(input_dict_or_td.batch_size)
                if any(
                    size == -1 and value_size == 1
                    for size, value_size in zip(indexed_bs, value_bs)
                ) and any(
                    _is_tensor_collection(type(value))
                    for value in _td_method(input_dict_or_td, "values")()
                ):
                    if dynamo_batch_size is not None:
                        # under Dynamo, keep main's path for such a value
                        indexed_bs = dynamo_batch_size
                    else:
                        # expand the piece of each member to the rows it selects,
                        # as a stack without a ragged dim expands the value, and
                        # check every piece before any member is written
                        if not isinstance(input_dict_or_td, TensorDictBase):
                            raise ragged_error
                        return self._update_at_ragged_broadcast(
                            input_dict_or_td,
                            idx,
                            indexed_bs,
                            lead,
                            ragged_error,
                            non_blocking=non_blocking,
                            keys_to_update=keys_to_update,
                        )
                elif -1 in indexed_bs[:lead]:
                    # expand cannot add a leading dim of size -1: a ragged
                    # dim that the value does not have gets size 1
                    indexed_bs = torch.Size(
                        1 if size == -1 and dim < lead else size
                        for dim, size in enumerate(indexed_bs)
                    )
            # a value for one element may have leading dims of size 1, as
            # in TensorDict.update_at_
            while (
                not indexed_bs
                and input_dict_or_td.batch_dims
                and input_dict_or_td.batch_size[0] == 1
            ):
                input_dict_or_td = input_dict_or_td.squeeze(0)
            if expanded is None:
                input_dict_or_td = input_dict_or_td.expand(indexed_bs)
            else:
                # the expand above did not raise: nothing changed since
                input_dict_or_td = expanded
        # the members of a NonTensorStack take no keys_to_update
        kwargs = {} if keys_to_update is None else {"keys_to_update": keys_to_update}
        for member, member_index, piece in self._split_value(
            idx, input_dict_or_td, keys_to_update, own_keys=True
        ):
            self.tensordicts[member].update_at_(
                piece,
                () if member_index is None else member_index,
                non_blocking=non_blocking,
                **kwargs,
            )
        return self

    def _update_at_ragged_broadcast(
        self,
        value: TensorDictBase,
        idx: IndexType,
        indexed_bs: torch.Size,
        lead: int,
        ragged_error: Exception,
        *,
        non_blocking: bool,
        keys_to_update: list[tuple[str, ...]] | None,
    ) -> Self:
        """Writes a value that a ragged dim broadcasts into each member, for :meth:`_update_at_`.

        Each member's piece is expanded to the rows the member selects. The
        write goes ahead only for exact TensorDict members and plain tensor
        leaves that are known to take it; otherwise ``ragged_error`` is raised
        before any member is written.
        """

        def selected(key):
            return keys_to_update is None or any(
                key[: len(k)] == k for k in keys_to_update
            )

        try:
            if not (
                _is_plain_td(value) and all(_is_plain_td(td) for td in self.tensordicts)
            ):
                raise ragged_error
            for key, leaf in value.items(True, True):
                if selected(_unravel_key_to_tuple(key)) and not _is_plain_leaf(leaf):
                    raise ragged_error
            # the members are written one after another, so a value leaf that
            # reads a member's memory could be overwritten before it is read.
            # A storage check cannot see every such leaf (from_numpy or
            # frombuffer make a storage of their own over the same memory).
            # A ragged dim gets size 1, which each piece expands.
            value = value.clone().expand(
                torch.Size(
                    1 if size == -1 and dim < lead else size
                    for dim, size in enumerate(indexed_bs)
                )
            )
            plan = []
            # the destination leaves, by identity
            dests = {}
            for member, member_index, piece in self._split_value(idx, value):
                td = self.tensordicts[member]
                member_index = () if member_index is None else member_index
                rows = _getitem_batch_size(td.batch_size, member_index)
                if piece.batch_size != rows:
                    piece = piece.expand(rows)
                for key, entry in piece.items(True, False):
                    key = _unravel_key_to_tuple(key)
                    if isinstance(entry, Tensor):
                        continue
                    # an existing sub-tensordict of the batch size of the
                    # entry, so that no key is created and no check raises.
                    # Every one is checked, selected or not: with
                    # keys_to_update, update_ still walks the others
                    dest = td._get_tuple(key, None)
                    if not (
                        type(dest) is TensorDict
                        and dest[member_index].batch_size == entry.batch_size
                    ):
                        raise ragged_error
                for key, leaf in piece.items(True, True):
                    key = _unravel_key_to_tuple(key)
                    if not selected(key):
                        continue
                    dest = td._get_tuple(key, None)
                    # write only where the write is known not to raise after
                    # it has written the members before this one
                    if not (
                        _is_plain_leaf(dest)
                        and type(leaf) is Tensor
                        and leaf.dtype == dest.dtype
                        and leaf.device == dest.device
                    ):
                        raise ragged_error
                    dests[id(dest)] = dest
                    # indexing the entry checks the index against it
                    shape = dest[member_index].shape
                    if torch.broadcast_shapes(leaf.shape, shape) != shape:
                        raise ragged_error
                plan.append((td, member_index, piece))
            # distinct destination leaves must not share memory: compare the
            # byte ranges of their storages. Empty tensors write nothing, and
            # can all have data_ptr 0.
            ranges = sorted(
                (storage.data_ptr(), storage.data_ptr() + storage.nbytes())
                for storage in (
                    dest.untyped_storage() for dest in dests.values() if dest.numel()
                )
            )
            if any(start < end for (_, end), (start, _) in zip(ranges, ranges[1:])):
                raise ragged_error
        except Exception:
            raise ragged_error from None
        kwargs = {} if keys_to_update is None else {"keys_to_update": keys_to_update}
        for td, member_index, piece in plan:
            td.update_at_(piece, member_index, non_blocking=non_blocking, **kwargs)
        return self

    def _innermost_tensordicts(self) -> list[TensorDictBase]:
        """The members of the stack, with the members of its nested lazy stacks in their place."""
        tds = []
        for td in self.tensordicts:
            if isinstance(td, LazyStackedTensorDict):
                tds.extend(td._innermost_tensordicts())
            else:
                tds.append(td)
        return tds

    def _rename_keys(self, pairs, *, strict, prune_root):
        """Renames the keys in each member of a copy of the stack.

        With ``strict=True``, every member must hold every source. A
        sub-tensordict is removed only if the move empties it in every member,
        so that no member loses a key that the others keep.
        """
        out = self._fast_apply(_keep, is_leaf=_is_leaf_nontensor)
        _rename_entries(
            out._innermost_tensordicts(), pairs, strict=strict, prune_root=prune_root
        )
        return out

    # Override: renames in each member, once per member; the members check
    # their lock and the keys.
    def rename_key_(
        self, old_key: NestedKey, new_key: NestedKey, safe: bool = False
    ) -> Self:
        old = _unravel_key_to_tuple(old_key)
        new = _unravel_key_to_tuple(new_key)
        # a new key inside the old one moves with the entry: safe does not
        # raise for it, and the old key is still there after the rename
        inside = len(new) > len(old) and new[: len(old)] == old
        # Check every tensordict before any renames the key, so that a call
        # that raises leaves the stack unchanged: a tensordict that cannot
        # rename it raises before it changes anything.
        tds = []
        for td in self._innermost_tensordicts():
            keys = td.keys(include_nested=True)
            if (
                td.is_locked
                or not (old and new)
                or old not in keys
                or (safe and not inside and new in keys)
            ):
                td.rename_key_(old_key, new_key, safe=safe)
            else:
                tds.append((td, keys))
        for i, (td, keys) in enumerate(tds):
            # A tensordict that is in the stack more than once is renamed the
            # first time. It is found with `is`, not id(): torch.compile
            # guards on the id of each member and would recompile for every
            # new stack.
            if (old in keys and not inside) or not any(
                td is other for other, _ in islice(tds, i)
            ):
                td.rename_key_(old_key, new_key, safe=safe)
        return self

    # Override: where runs on each member, so that members with different
    # shapes work, and the result is a lazy stack.
    def _where(self, condition, other, *, out, pad, update_batch_size):
        if condition.ndim < self.ndim:
            condition = expand_right(condition, self.batch_size)
        condition = condition.unbind(self.stack_dim)
        # A 0-dim tensor goes whole to each member, as a scalar does
        if _is_tensor_collection(type(other)) or (
            isinstance(other, Tensor)
            and other.ndim > 0
            and other.shape[: self.stack_dim] == self.shape[: self.stack_dim]
        ):
            if (
                isinstance(other, Tensor)
                and (
                    other.ndim <= self.stack_dim
                    or other.shape[self.stack_dim] != self.shape[self.stack_dim]
                )
                and _broadcasts(other.shape, self.shape)
            ):
                # A tensor that does not broadcast against the batch fails
                # below as it does on TensorDict
                raise ValueError(
                    "A tensor `other` in LazyStackedTensorDict.where must be 0-dim "
                    "or start with the batch shape up to the stack dim, "
                    f"{self.shape[: self.stack_dim + 1]}, got shape {other.shape}. "
                    f"Expand it to the batch shape {self.shape} first."
                )
            other_tensor = other if isinstance(other, Tensor) else None
            other = other.unbind(self.stack_dim)

            def where(td, cond, other, pad):
                if cond.numel() > 1 or isinstance(other, Tensor):
                    return td.where(cond, other, pad=pad)
                # The condition selects a whole member. Copy its tensors so the
                # result shares no memory with the inputs (clone would also
                # deep-copy non-tensor data)
                chosen, other = (td, other) if cond else (other, td)
                result = chosen.apply(torch.clone, filter_empty=False)
                if pad is not None:
                    _where_pad_missing(result, other, pad)
                return result

            result = LazyStackedTensorDict.lazy_stack(
                [
                    where(td, cond, _other, pad=pad)
                    for td, cond, _other in _zip_strict(
                        self.tensordicts, condition, other
                    )
                ],
                self.stack_dim,
                stack_dim_name=self._td_dim_name,
            )
            # once the result exists: a call that raises does not warn
            if (
                other_tensor is not None
                and not is_compiling()
                and _where_split_differs(self, other_tensor.ndim)
            ):
                warnings.warn(
                    "LazyStackedTensorDict.where splits a tensor `other` along "
                    "the stack dim and gives each member its piece, which "
                    "differs from TensorDict.where for the leaves that do not "
                    "have as many dims as `other`. "
                    "Starting with TensorDict 0.17, the default will change to "
                    "broadcasting like TensorDict.where, which aligns `other` with "
                    "each leaf from the right. To keep the current result, add "
                    "size-1 dims to `other` after its stack dim until it has the "
                    "dims of the leaves, or pass a tensordict.",
                    FutureWarning,
                    stacklevel=_user_stacklevel(),
                )
        else:
            result = LazyStackedTensorDict.lazy_stack(
                [
                    td.where(cond, other, pad=pad)
                    for td, cond in _zip_strict(self.tensordicts, condition)
                ],
                self.stack_dim,
                stack_dim_name=self._td_dim_name,
            )
        # We should not pass out to stack because this will overwrite the tensors in-place, but
        # we don't want that
        if out is not None:
            out.update(result, update_batch_size=update_batch_size)
            return out
        return result

    # Override: each member is filled with its slice of the mask, so that
    # members with different shapes work.
    def _masked_fill_(self, mask: Tensor, value: float | bool) -> Self:
        if mask.ndim < self.batch_dims:
            # a mask of the leading dims, which may not include the stack dim
            mask = expand_right(mask, self.batch_size)
        mask_unbind = mask.unbind(dim=self.stack_dim)
        for _mask, td in _zip_strict(mask_unbind, self.tensordicts):
            td.masked_fill_(_mask, value)
        return self

    # Override: each member returns its own filled copy, so that a member
    # whose clone cannot be filled in place (TensorDictParams) works.
    def _masked_fill(self, mask: Tensor, value: float | bool) -> Self:
        if not self.tensordicts:
            return super()._masked_fill(mask, value)
        if mask.ndim < self.batch_dims:
            mask = expand_right(mask, self.batch_size)
        return self._new_lazy_unsafe(
            *[
                td.masked_fill(_mask, value)
                for _mask, td in _zip_strict(
                    mask.unbind(dim=self.stack_dim), self.tensordicts
                )
            ],
            stack_dim=self.stack_dim,
            stack_dim_name=self._td_dim_name,
        )

    @_lock_blocked
    def insert(self, index: int, tensordict: T) -> None:
        """Inserts a tensordict into the lazy stack at ``index``, like :meth:`list.insert`.

        The lazy stack is changed in place and its batch size grows by one
        along the stack dimension. The new tensordict is stored as is, not
        copied.

        Args:
            index (int): the position of the new tensordict along the stack
                dimension.
            tensordict (TensorDictBase): the tensordict to insert. It must have
                the device of the other members and as many batch dimensions.
                Its sizes must match theirs, except where the batch size of
                the lazy stack is ``-1``.

        Raises:
            TypeError: if ``tensordict`` is not a tensordict.
            ValueError: if the device of ``tensordict`` differs from that of
                the members, or if its batch size does not fit the lazy stack.
            RuntimeError: if the lazy stack is locked.

        Examples:
            >>> import torch
            >>> from tensordict import LazyStackedTensorDict, TensorDict
            >>> td = LazyStackedTensorDict(TensorDict(a=torch.zeros(3)))
            >>> td.insert(0, TensorDict(a=torch.ones(3)))
            >>> td.batch_size
            torch.Size([2])
            >>> td[0]["a"]
            tensor([1., 1., 1.])
        """
        if not isinstance(tensordict, TensorDictBase):
            raise TypeError(
                "Expected new value to be TensorDictBase instance but got "
                f"{type(tensordict)} instead."
            )
        if _td_base._PACKED is not None:
            _refuse_packed_members([tensordict])
        if self.tensordicts:
            batch_size = self.tensordicts[0].batch_size
            device = self.tensordicts[0].device

            _batch_size = tensordict.batch_size
            _device = tensordict.device

            if device != _device:
                raise ValueError(
                    f"Devices differ: stack has device={device}, new value has "
                    f"device={_device}."
                )
            if _batch_size != batch_size and not _fits_stack(
                self._batch_size, self.stack_dim, _batch_size
            ):
                raise ValueError(
                    f"Batch sizes in tensordicts differs: stack has "
                    f"batch_size={batch_size}, new_value has batch_size={_batch_size}."
                )
            if _has_minus_one(self._batch_size):
                # keep the dims where the members differ
                batch_size = [
                    s for i, s in enumerate(self._batch_size) if i != self.stack_dim
                ]
        else:
            batch_size = tensordict.batch_size

        self.tensordicts.insert(index, tensordict)

        N = len(self.tensordicts)
        self._batch_size = self._compute_batch_size(batch_size, self.stack_dim, N)
        if not is_dynamo_compiling() and hasattr(self, "_consolidated"):
            # The new members are not in the consolidated storage. Mark this
            # record and the records it links to, as _mark_consolidated_stale()
            # does, without its walk over every member's lock parents.
            consolidated = self._consolidated
            while consolidated is not None:
                consolidated["stale"] = True
                consolidated = consolidated.get("parent")

    @_lock_blocked
    def append(self, tensordict: T) -> None:
        """Appends a tensordict to the lazy stack, like :meth:`list.append`.

        Same as :meth:`insert` at the end of the stack.

        Args:
            tensordict (TensorDictBase): the tensordict to append. It must have
                the device of the other members and as many batch dimensions.
                Its sizes must match theirs, except where the batch size of
                the lazy stack is ``-1``.
        """
        self.insert(len(self.tensordicts), tensordict)

    @_lock_blocked
    def extend(self, tensordict: list[T] | T) -> None:
        """Appends several tensordicts to the lazy stack, like :meth:`list.extend`.

        Args:
            tensordict (list of TensorDictBase or TensorDictBase): the
                tensordicts to append. A tensordict is unbound along the stack
                dimension and its parts are appended.
        """
        if _is_tensor_collection(type(tensordict)):
            tensordict = tensordict.unbind(self.stack_dim)
        # a generator would otherwise be used up by the type check
        tensordict = list(tensordict)
        if not tensordict:
            return
        if any(not isinstance(tensordict, TensorDictBase) for tensordict in tensordict):
            raise TypeError(
                "Expected new value to be TensorDictBase instance but got "
                f"{[type(tensordict) for tensordict in tensordict]} instead."
            )
        if _td_base._PACKED is not None:
            _refuse_packed_members(tensordict)
        # an empty stack checks the new members against the first one
        td0 = self.tensordicts[0] if self.tensordicts else tensordict[0]
        batch_size = td0.batch_size
        device = td0.device

        for _td in tensordict:
            _batch_size = _td.batch_size
            _device = _td.device

            if device != _device:
                raise ValueError(
                    f"Devices differ: stack has device={device}, new value has "
                    f"device={_device}."
                )
            if _batch_size != batch_size and not (
                self.tensordicts
                and _fits_stack(self._batch_size, self.stack_dim, _batch_size)
            ):
                raise ValueError(
                    f"Batch sizes in tensordicts differs: stack has "
                    f"batch_size={batch_size}, new_value has batch_size={_batch_size}."
                )
        if self.tensordicts and _has_minus_one(self._batch_size):
            # keep the dims where the members differ
            batch_size = [
                s for i, s in enumerate(self._batch_size) if i != self.stack_dim
            ]

        self.tensordicts.extend(tensordict)

        N = len(self.tensordicts)
        self._batch_size = self._compute_batch_size(batch_size, self.stack_dim, N)
        if not is_dynamo_compiling() and hasattr(self, "_consolidated"):
            # The new members are not in the consolidated storage. Mark this
            # record and the records it links to, as _mark_consolidated_stale()
            # does, without its walk over every member's lock parents.
            consolidated = self._consolidated
            while consolidated is not None:
                consolidated["stale"] = True
                consolidated = consolidated.get("parent")

    # Override: a stack is locked when all its members are.
    @TensorDictBase.is_locked.getter
    def is_locked(self) -> bool:
        if self._is_locked is not None:
            # if tensordicts have been locked through this Lazy stack, then we can
            # trust this lazy stack to contain the info.
            # In all other cases we must check
            return self._is_locked
        # If any of the tensordicts is not locked, we assume that the lazy stack
        # is not locked either. Caching is then disabled and
        for td in self.tensordicts:
            if not td.is_locked:
                return False
        else:
            if not self.tensordicts:
                return False
            # In this case, all tensordicts were locked before the lazy stack
            # was created and they were not locked through the lazy stack.
            # This means we cannot cache the value because this lazy stack
            # if not part of the graph. We don't want it to be part of the graph
            # because this object being locked is only a side-effect.
            # Calling self.lock_() here could however speed things up.
            return True

    @property
    def _lock_parents_weakrefs(self):
        """Weakrefs of all tensordicts that need to be unlocked for this to be unlocked."""
        if is_dynamo_compiling():
            # Dynamo cannot compare two weakrefs and breaks the graph on the
            # filter below. With nested graph breaks, the code after that
            # break got the objects that the weakrefs point to. So weakrefs
            # are only filtered outside Dynamo, and when there are none the
            # empty list stays in the graph.
            for tensordict in self.tensordicts:
                if tensordict._lock_parents_weakrefs:
                    return self._lock_parents_weakrefs_eager()
            return []
        _lock_parents_weakrefs = []
        for tensordict in self.tensordicts:
            _lock_parents_weakrefs = (
                _lock_parents_weakrefs + tensordict._lock_parents_weakrefs
            )
        _lock_parents_weakrefs = [
            item for item in _lock_parents_weakrefs if item is not weakref.ref(self)
        ]
        return _lock_parents_weakrefs

    @_lock_parents_weakrefs.setter
    def _lock_parents_weakrefs(self, value: list):
        # The members keep the parents, and unlock_() clears them there
        pass

    @_disable_compile
    def _lock_parents_weakrefs_eager(self):
        """Returns ``_lock_parents_weakrefs`` outside of ``torch.compile``."""
        return self._lock_parents_weakrefs

    # Override: walks the members; a stack keeps no parent list of its own.
    def _propagate_lock(self, lock_parents_weakrefs=None, *, is_compiling):
        """Registers the parent tensordict that handles the lock."""
        if not is_compiling:
            self._erase_late_cache()
        self._is_locked = True
        if not is_compiling:
            is_root = lock_parents_weakrefs is None
            if is_root:
                lock_parents_weakrefs = []

            lock_parents_weakrefs = copy(lock_parents_weakrefs) + [weakref.ref(self)]
        for dest in self.tensordicts:
            dest._propagate_lock(lock_parents_weakrefs, is_compiling=is_compiling)

    # Override: resets _is_locked to None, so that the members decide again.
    @_erase_cache_first
    def _propagate_unlock(self):
        # we can't set _is_locked to False because after it's unlocked, anything
        # can happen to a child tensordict.
        self._is_locked = None
        # Remove consolidated metadata when unlocking to prevent silent errors,
        # as TensorDictBase._propagate_unlock does
        if hasattr(self, "_consolidated"):
            try:
                delattr(self, "_consolidated")
            except AttributeError:
                # another thread that unlocks another parent of self has
                # removed it since the check; any other AttributeError is
                # raised as before
                if hasattr(self, "_consolidated"):
                    raise
        sub_tds = defaultdict()
        for child in self.tensordicts:
            # we want to make sure that if the same child is present twice in the
            # stack we won't iterate multiple times over it
            sub_tds[id(child)] = child._propagate_unlock() + [child]
        sub_tds = [item for value in sub_tds.values() for item in value]
        return sub_tds

    # Override: mirrors _propagate_unlock, which walks the members.
    def _unlock_dry_run(self, unlocked: dict, checked: list) -> bool:
        if type(self)._propagate_unlock is not LazyStackedTensorDict._propagate_unlock:
            return False
        for child in self.tensordicts:
            node = child._tensordict if _is_tensorclass(type(child)) else child
            if id(node) not in unlocked:
                unlocked[id(node)] = node
                if not node._unlock_dry_run(unlocked, checked):
                    return False
            checked.append(node)
        return True

    # Override: adds the exclusive fields and the stack dim.
    def _repr_parts(self) -> list[str]:
        fields = _td_fields(self)
        parts = [
            indent(f"fields={{{fields}}}", 4 * " "),
            indent(f"exclusive_fields={{{self._repr_exclusive_fields()}}}", 4 * " "),
        ]
        if _REPR_OPTIONS["show_batch_size"]:
            parts.append(indent(f"batch_size={self.batch_size}", 4 * " "))
        if _REPR_OPTIONS["show_device"]:
            parts.append(indent(f"device={self.device}", 4 * " "))
        if _REPR_OPTIONS["show_is_shared"]:
            parts.append(indent(f"is_shared={self.is_shared()}", 4 * " "))
        parts.append(indent(f"stack_dim={self.stack_dim}", 4 * " "))
        return parts

    def _exclusive_keys(self):
        return {key for td in self.tensordicts for key in td.keys()}

    def _repr_exclusive_fields(self):
        keys = set(self.keys())
        exclusive_keys = [
            _td_fields(td, [k for k in td.keys() if k not in keys])
            for td in self.tensordicts
        ]
        exclusive_key_str = ",\n".join(
            [
                indent(f"{i} ->{line}", 4 * " ")
                for i, line in enumerate(exclusive_keys)
                if line != "\n"
            ]
        )

        return "\n" + exclusive_key_str

    def _view(self, shape: torch.Size) -> Self:
        has_neg_dim = any(dim < 0 for dim in shape)
        if not self.batch_size.numel():
            # With no elements, the flatten and unflatten checks match shapes
            # they cannot regroup, and regrouping can lose the keys. Keep the
            # regrouped stack only for a -1-free shape it gets right;
            # otherwise reshape a dense copy, which has the shared keys. A
            # NonTensorStack takes the same path: it is its own contiguous(),
            # whose reshape gives torch's shape.
            shape = torch.Size(_infer_size_impl(shape, 0))
            if shape == self.batch_size:
                return self
            result = None if has_neg_dim else self._regroup_empty(shape)
            if result is None:
                return self._reshape_dense(shape)
            return result
        if has_neg_dim:
            # Not numel(): on a ragged stack it counts the rows of the
            # members, while _regroup compares with the batch size product.
            shape = _infer_size_impl(shape, max(1, self.batch_size.numel()))
        shape = torch.Size(shape)
        result = self._regroup(shape)
        if result is not None:
            return result
        raise RuntimeError(
            "Cannot call `view` on a lazy stacked tensordict. Call `reshape` instead."
        )

    def _regroup(self, shape: torch.Size) -> Self | None:
        # A stack of batch size ``shape`` made of the members, or None if
        # ``shape`` does more than flatten or unflatten dims.
        is_flatten, (i, j) = _check_is_flatten(
            shape, self.batch_size, return_flatten_dim=True
        )
        if is_flatten:
            # we need to get a flat representation of all the elements from dim i to j, starting from j
            tds = [self]
            for _ in range(i, j + 1):
                # for k in range(j, i-1, -1):
                # unbind along k
                tds = [_td for local_td in tds for _td in local_td.unbind(i)]
            # the dim along which to stack is the first, ie, i
            tds = self._new_lazy_unsafe(*tds, stack_dim=i)
            if self.is_locked:
                return tds.lock_()
            return tds

        is_unflatten, (i, j) = _check_is_unflatten(
            shape, self.batch_size, return_flatten_dim=True
        )
        if is_unflatten:
            # we are going to organize our list of (A*B*C) elements in a nested list of (A * (B * (C))) elements
            tds = self
            for k in range(i, j):
                tds = self._new_lazy_unsafe(
                    *list(tds.chunk(shape[k], dim=k)), stack_dim=k
                )
            # An empty range (i > j) means that the new shape removes dims,
            # starting at dim i. They have size 1 unless the stack has no
            # elements. If they all have size 1, unbind them: like the
            # flatten branch, and unlike squeeze, unbind works on every
            # member type.
            n_removed = self.batch_dims - len(shape)
            if (
                n_removed > 0
                and self.batch_size[i : i + n_removed].count(1) == n_removed
            ):
                for _ in range(n_removed):
                    (tds,) = tds.unbind(i)
            if self.is_locked:
                return tds.lock_()
            return tds
        return None

    # Override: regroup the members when the new shape only flattens or
    # unflattens dims, which keeps the stack lazy.
    def _reshape(
        self,
        shape: torch.Size,
        names: list | None,
        leaf_fn: Callable[[Tensor], Tensor] | None = None,
    ) -> Self:
        if not self.batch_size.numel():
            # Unlike view, also reshape a dense copy when regrouping leaves no
            # members, which lose the device and the lock.
            result = self._regroup_empty(shape)
            if result is not None and (
                not isinstance(result, LazyStackedTensorDict) or result.tensordicts
            ):
                return result
            if shape == self.batch_size:
                # an identity unflatten
                return self
            return self._reshape_dense(shape)
        result = self._regroup(shape)
        if result is None:
            if shape == self.batch_size:
                # an identity unflatten of a multi-dim stack: return self, as
                # reshape and view do
                return self
            result = TensorDictBase._reshape(self, shape, names)
            if names is None and result._has_names():
                # the lazy _fast_apply keeps the names of self, which are
                # those of other dims
                result._erase_names()
        return result

    def _regroup_empty(self, shape: torch.Size) -> TensorDictBase | None:
        # _regroup for a stack with no elements, where the flatten and
        # unflatten checks match shapes that regrouping gets wrong and
        # regrouping can lose the keys: None unless the result has ``shape``
        # and the keys of self.
        try:
            result = self._regroup(shape)
        except ValueError:
            # chunk(0) in the unflatten branch
            return None
        if (
            result is not None
            and result.batch_size == shape
            and set(result.keys()) == set(self.keys())
        ):
            return result
        return None

    def _reshape_dense(self, shape: torch.Size) -> TensorDictBase:
        # A dense copy of self reshaped to ``shape``, with the lock of self
        result = self.contiguous().reshape(shape)
        if self.is_locked:
            result.lock_()
        return result

    def _transpose(self, dim0, dim1):
        if self._is_vmapped:
            raise RuntimeError("cannot call transpose within vmap.")
        if dim0 == self.stack_dim:
            # we know dim0 and dim1 are sorted so dim1 comes after dim0
            # example: shape = [5, 4, 3, 2, 1], stack_dim=1, dim0=1, dim1=4
            # resulting shape: [5, 1, 3, 2, 4]
            if dim1 == dim0 + 1:
                result = type(self)(
                    *self.tensordicts, stack_dim=dim1, stack_dim_name=self._td_dim_name
                )
            else:
                # Each member moves its dim dim1 - 1 to dim0. For adjacent dims
                # that is a transpose, which is cheaper than movedim.
                if dim1 - 1 == dim0 + 1:
                    members = (td.transpose(dim0, dim1 - 1) for td in self.tensordicts)
                else:
                    members = (td.movedim(dim1 - 1, dim0) for td in self.tensordicts)
                result = type(self)(
                    *members,
                    stack_dim=dim1,
                    stack_dim_name=self._td_dim_name,
                )
        elif dim1 == self.stack_dim:
            # example: shape = [5, 4, 3, 2, 1], stack_dim=3, dim0=1, dim1=3
            # resulting shape: [5, 2, 3, 4, 1]
            if dim0 + 1 == dim1:
                result = type(self)(
                    *self.tensordicts, stack_dim=dim0, stack_dim_name=self._td_dim_name
                )
            else:
                # Each member moves its dim dim0 to dim1 - 1. For adjacent dims
                # that is a transpose, which is cheaper than movedim.
                if dim1 - 1 == dim0 + 1:
                    members = (td.transpose(dim0, dim1 - 1) for td in self.tensordicts)
                else:
                    members = (td.movedim(dim0, dim1 - 1) for td in self.tensordicts)
                result = type(self)(
                    *members,
                    stack_dim=dim0,
                    stack_dim_name=self._td_dim_name,
                )
        else:
            dim0 = dim0 if dim0 < self.stack_dim else dim0 - 1
            dim1 = dim1 if dim1 < self.stack_dim else dim1 - 1
            result = type(self)(
                *(td.transpose(dim0, dim1) for td in self.tensordicts),
                stack_dim=self.stack_dim,
                stack_dim_name=self._td_dim_name,
            )
        return result

    def _repeat(self, *repeats: int) -> TensorDictBase:
        repeats = list(repeats)
        r_dim = repeats.pop(self.stack_dim)
        tds = [td.repeat(*repeats) for td in self.tensordicts]
        tds = [td for _ in range(r_dim) for td in tds]
        result = type(self)(
            *tds,
            stack_dim=self.stack_dim,
            stack_dim_name=self._td_dim_name,
        )
        result._hook_in = self._hook_in
        result._hook_out = self._hook_out
        return result

    # Override: repeat the members along the stack dim, and call each member
    # along the other dims, which keeps the stack lazy.
    def _repeat_interleave(
        self,
        repeats: torch.Tensor | int,
        dim: int,
        output_size: int | None,
    ) -> TensorDictBase:
        if dim == self.stack_dim:
            num_members = len(self.tensordicts)
            if isinstance(repeats, int):
                repeats: list[int] = [repeats] * num_members
            elif (
                isinstance(repeats, torch.Tensor)
                and repeats.ndim <= 1
                and repeats.numel() == 1
                and repeats.dtype in (torch.int32, torch.int64)
            ):
                # torch broadcasts a 0-d or one-element repeats to the size of dim
                repeats = [repeats.tolist()] if repeats.ndim == 0 else repeats.tolist()
                repeats = repeats * num_members
            elif (
                not isinstance(repeats, torch.Tensor)
                and isinstance(repeats, np.integer)
                and not isinstance(repeats, np.timedelta64)
                and operator.index(repeats) != 0
            ):
                # torch reads a NumPy integer as an int. A count of 0 keeps
                # its TypeError: the stack would keep no members, and with
                # them no inner batch dims or keys.
                repeats = [operator.index(repeats)] * num_members
            else:
                repeats = repeats.tolist()
                if len(repeats) != num_members:
                    raise RuntimeError(
                        "repeats must have the same size as input along dim, but "
                        f"got repeats.size(0) = {len(repeats)} and "
                        f"input.size({dim}) = {num_members}"
                    )
            if repeats and min(repeats) < 0:
                raise RuntimeError("repeats can not be negative")
            new_list_of_tds = [
                t for t, r in zip(self.tensordicts, repeats) for _ in range(r)
            ]
            result = type(self)(
                *new_list_of_tds,
                stack_dim=self.stack_dim,
                stack_dim_name=self._td_dim_name,
            )
        else:
            dim = dim if dim < self.stack_dim else dim - 1
            result = type(self)(
                *(
                    td.repeat_interleave(
                        repeats=repeats, dim=dim, output_size=output_size
                    )
                    for td in self.tensordicts
                ),
                stack_dim=self.stack_dim,
                stack_dim_name=self._td_dim_name,
            )
        result._hook_in = self._hook_in
        result._hook_out = self._hook_out
        return result

    def _permute(self, dims_list: list[int]):
        ndim = self.batch_dims
        # TensorDict._permute raises for these dims
        invalid = any(dim < 0 or dim >= ndim for dim in dims_list) or sorted(
            dims_list
        ) != list(range(len(dims_list)))
        # find the new stack dim, as np.argsort(dims_list)[self.stack_dim]: a
        # Python int, which torch.compile traces
        stack_dim = sorted(range(len(dims_list)), key=dims_list.__getitem__)[
            self.stack_dim
        ]
        # remove that dim from the dims_list
        dims_list = [
            d if d < self.stack_dim else d - 1 for d in dims_list if d != self.stack_dim
        ]
        result = LazyStackedTensorDict.lazy_stack(
            [td.permute(dims_list) for td in self.tensordicts],
            stack_dim,
            stack_dim_name=self._td_dim_name,
        )
        if invalid:
            _warn_lazy_shape_args(
                "permute", "dims that are not a permutation of its batch dims"
            )
        return result

    def _squeeze(self, dim=None):
        if dim is not None:
            if dim == self.stack_dim:
                return self.tensordicts[0]
            if dim > self.stack_dim:
                dim = dim - 1
                stack_dim = self.stack_dim
            else:
                stack_dim = self.stack_dim - 1
            result = LazyStackedTensorDict.lazy_stack(
                [td.squeeze(dim) for td in self.tensordicts],
                stack_dim,
                stack_dim_name=self._td_dim_name,
            )
        else:
            result = self
            for dim in range(self.batch_dims - 1, -1, -1):
                if self.batch_size[dim] == 1:
                    result = result.squeeze(dim)
        return result

    def _unsqueeze(self, dim: int):
        if dim > self.stack_dim:
            dim = dim - 1
            stack_dim = self.stack_dim
        else:
            stack_dim = self.stack_dim + 1
        result = LazyStackedTensorDict.lazy_stack(
            [td.unsqueeze(dim) for td in self.tensordicts],
            stack_dim,
            stack_dim_name=self._td_dim_name,
        )
        return result

    # Override: slice the list of members along the stack dim, and split each
    # member along the other dims, which keeps the stack lazy.
    def _split(self, split_sizes: list[int], dim: int) -> tuple[TensorDictBase, ...]:
        if dim == self.stack_dim:

            def iter_across_tds():
                start = 0
                negative = False
                for s in split_sizes:
                    if s == 0:
                        batch_size = list(self._batch_size)
                        batch_size.pop(self.stack_dim)
                        yield LazyStackedTensorDict(
                            batch_size=batch_size,
                            device=self.device,
                            stack_dim=self.stack_dim,
                        )
                        continue
                    if s < 0:
                        negative = True
                    stop = start + s
                    yield self._new_lazy_unsafe(
                        *self.tensordicts[slice(start, stop)],
                        stack_dim=self.stack_dim,
                        stack_dim_name=self._td_dim_name,
                    )
                    start = stop
                if negative or start != len(self.tensordicts):
                    # stacklevel 4: skip this generator, _split and split
                    warnings.warn(
                        "LazyStackedTensorDict.split got sizes along the stack "
                        "dim that are negative or do not add up to the stack "
                        "size. Today the "
                        "pieces miss members or have a wrong batch size. Starting "
                        "with TensorDict 0.17, the default will change to raising "
                        "a RuntimeError, as TensorDict.split and torch.split do.",
                        FutureWarning,
                        stacklevel=4,
                    )

            return tuple(iter_across_tds())
        tds = []
        split_dim = dim if dim < self.stack_dim else dim - 1
        for td in self.tensordicts:
            tds.append(td.split(split_sizes, split_dim))
        return tuple(
            self._new_lazy_unsafe(
                *tds, stack_dim=self.stack_dim, stack_dim_name=self._td_dim_name
            )
            for tds in _zip_strict(*tds)
        )


class _CustomOpTensorDict(TensorDictBase):
    """Encodes lazy operations on tensors contained in a TensorDict."""

    _lazy = True
    _masking_on_dense_copy = True
    _inplace_shape_ops_unsupported = True

    def __init__(
        self,
        source: T,
        custom_op: str,
        inv_op: str | None = None,
        custom_op_kwargs: dict | None = None,
        inv_op_kwargs: dict | None = None,
        batch_size: Sequence[int] | None = None,
    ) -> None:

        if not isinstance(source, TensorDictBase):
            raise TypeError(
                f"Expected source to be a TensorDictBase isntance, "
                f"but got {type(source)} instead."
            )
        self._source = source
        self.custom_op = custom_op
        self.inv_op = inv_op
        self.custom_op_kwargs = custom_op_kwargs if custom_op_kwargs is not None else {}
        self.inv_op_kwargs = inv_op_kwargs if inv_op_kwargs is not None else {}
        self._batch_size = None
        if batch_size is not None and batch_size != self.batch_size:
            raise RuntimeError("batch_size does not match self.batch_size.")

    # These attributes should never be set
    @property
    @_cache_while_locked
    def _is_shared(self):
        return self._source._is_shared

    @property
    @_cache_while_locked
    def _is_memmap(self):
        return self._source._is_memmap

    def is_empty(self) -> bool:
        return self._source.is_empty()

    def is_memmap(self) -> bool:
        return self._source.is_memmap()

    def is_shared(self) -> bool:
        return self._source.is_shared()

    def _update_custom_op_kwargs(self, source_tensor: Tensor) -> dict[str, Any]:
        """Allows for a transformation to be customized for a certain shape, device or dtype.

        By default, this is a no-op on self.custom_op_kwargs

        Args:
            source_tensor: corresponding Tensor

        Returns:
            a dictionary with the kwargs of the operation to execute
            for the tensor

        """
        return self.custom_op_kwargs

    def _update_inv_op_kwargs(self, source_tensor: Tensor) -> dict[str, Any]:
        """Allows for an inverse transformation to be customized for a certain shape, device or dtype.

        By default, this is a no-op on self.inv_op_kwargs

        Args:
            source_tensor: corresponding tensor

        Returns:
            a dictionary with the kwargs of the operation to execute for
            the tensor

        """
        return self.inv_op_kwargs

    def entry_class(self, key: NestedKey) -> type:
        return type(self._source.get(key))

    @classmethod
    def from_dict(
        cls, input_dict, batch_size=None, device=None, batch_dims=None, names=None
    ):
        raise NotImplementedError(f"from_dict not implemented for {cls.__name__}.")

    # Override: the device is the source's.
    @property
    def device(self) -> torch.device | None:
        return self._source.device

    @device.setter
    def device(self, value: DeviceType) -> None:
        self._source.device = value

    # Override: the batch size is computed from the source on first read.
    @TensorDictBase.batch_size.getter
    def batch_size(self) -> torch.Size:
        if self._batch_size is None:
            self._batch_size = getattr(
                torch.zeros(self._source.batch_size, device="meta"), self.custom_op
            )(**self.custom_op_kwargs).shape
        return self._batch_size

    # Override: the names are the source's.
    def _has_names(self):
        return self._source._has_names()

    # Override: a lazy view cannot modify the names of its source.
    def _set_names(self, names: Sequence[str] | None):
        if names is None:
            names = [None] * self.batch_dims
        if names[: self.batch_dims] == self.names:
            return
        raise RuntimeError(
            "Names of a lazy tensordict cannot be modified. Call to_tensordict() first."
        )

    # Override: a lazy view cannot erase the names of its source.
    def _erase_names(self):
        raise RuntimeError(
            f"Cannot erase names of a {type(self).__name__}. "
            f"Erase source TensorDict's names instead."
        )

    def _rename_subtds(self, names):
        for key in self.keys():
            if _is_tensor_collection(self.entry_class(key)):
                raise RuntimeError(
                    "Cannot rename dimensions of a lazy TensorDict with "
                    "nested collections. Convert the instance to a regular "
                    "tensordict by using the `to_tensordict()` method first."
                )

    def _get_str(self, key, default, **kwargs):
        tensor = self._source._get_str(key, default, **kwargs)
        if tensor is default:
            return tensor
        return self._transform_value(tensor)

    def _get_tuple(self, key, default, **kwargs):
        tensor = self._source._get_tuple(key, default, **kwargs)
        if tensor is default:
            return tensor
        return self._transform_value(tensor)

    def _transform_value(self, item):
        if _is_unbatched(item):
            return _unbatched_with_batch_size(item, self.batch_size)
        return _td_method(item, self.custom_op)(**self._update_custom_op_kwargs(item))

    def _set_str(
        self,
        key,
        value,
        *,
        inplace: bool,
        validated: bool,
        ignore_lock: bool = False,
        non_blocking: bool = False,
    ):
        if not validated:
            value = self._validate_value(
                value, check_shape=True, non_blocking=non_blocking
            )
            validated = True
        value = _td_method(value, self.inv_op)(**self._update_inv_op_kwargs(value))
        self._source._set_str(
            key,
            value,
            inplace=inplace,
            validated=validated,
            ignore_lock=ignore_lock,
            non_blocking=non_blocking,
        )
        return self

    def _set_tuple(
        self, key, value, *, inplace: bool, validated: bool, non_blocking: bool
    ):
        if len(key) == 1:
            return self._set_str(
                key[0],
                value,
                inplace=inplace,
                validated=validated,
                non_blocking=non_blocking,
            )
        source = self._source._get_str(key[0], None)
        if source is None:
            if inplace is True:
                raise _SetMissingEntryError(
                    _KEY_ERROR.format(key[0], type(self).__name__, sorted(self.keys()))
                )
            source = self._source._create_nested_str(key[0])
        nested = type(self)(
            source,
            custom_op=self.custom_op,
            inv_op=self.inv_op,
            custom_op_kwargs=self._update_custom_op_kwargs(source),
            inv_op_kwargs=self._update_inv_op_kwargs(source),
        )
        nested._set_tuple(
            key[1:],
            value,
            inplace=inplace,
            validated=validated,
            non_blocking=non_blocking,
        )
        return self

    def _set_at_str(self, key, value, idx, *, validated, non_blocking: bool):
        transformed_tensor, original_tensor = (
            self._get_str(key, NO_DEFAULT),
            self._source._get_str(key, NO_DEFAULT),
        )
        if transformed_tensor.data_ptr() != original_tensor.data_ptr():
            raise RuntimeError(
                f"{self} original tensor and transformed_in do not point to the "
                f"same storage. Setting values in place is not currently "
                f"supported in this setting, consider calling "
                f"`td.clone()` before `td.set_at_(...)`"
            )
        transformed_tensor[idx] = value
        return self

    def _set_at_tuple(self, key, value, idx, *, validated, non_blocking: bool):
        transformed_tensor, original_tensor = (
            self._get_tuple(key, NO_DEFAULT),
            self._source._get_tuple(key, NO_DEFAULT),
        )
        if transformed_tensor.data_ptr() != original_tensor.data_ptr():
            raise RuntimeError(
                f"{self} original tensor and transformed_in do not point to the "
                f"same storage. Setting values in place is not currently "
                f"supported in this setting, consider calling "
                f"`td.clone()` before `td.set_at_(...)`"
            )
        if not validated:
            value = self._validate_value(
                _cast_scalar(value, transformed_tensor),
                check_shape=False,
                non_blocking=non_blocking,
            )

        transformed_tensor[idx] = value
        return self

    def _stack_onto_(
        self,
        list_item: list[CompatibleType],
        dim: int,
    ) -> Self:
        raise RuntimeError(
            f"stacking tensordicts is not allowed for type {type(self).__name__}"
            f"consider calling 'to_tensordict()` first"
        )

    def __repr__(self) -> str:
        custom_op_kwargs_str = ", ".join(
            [f"{key}={value}" for key, value in self.custom_op_kwargs.items()]
        )
        indented_source = textwrap.indent(f"source={self._source}", "\t")
        return (
            f"{type(self).__name__}(\n{indented_source}, "
            f"\n\top={self.custom_op}({custom_op_kwargs_str}))"
        )

    # @_cache_while_locked
    def keys(  # ty: ignore[invalid-method-override]  # Mapping.keys takes extra filters
        self,
        include_nested: bool = False,
        leaves_only: bool = False,
        is_leaf: Callable[[Type], bool] | None = None,
        *,
        sort: bool = False,
    ) -> _TensorDictKeysView:
        return self._source.keys(
            include_nested=include_nested,
            leaves_only=leaves_only,
            is_leaf=is_leaf,
            sort=sort,
        )

    # Override: keeps the None fields of tensorclasses (retain_none=True).
    def _select(
        self,
        *keys: NestedKey,
        inplace: bool = False,
        strict: bool = True,
        set_shared: bool = True,
    ) -> _CustomOpTensorDict:
        if inplace:
            raise RuntimeError("Cannot call select inplace on a lazy tensordict.")
        return self.to_tensordict(retain_none=True)._select(
            *keys, inplace=False, strict=strict, set_shared=set_shared
        )

    def _clone(self, recurse: bool = True) -> Self:
        """Clones the Lazy TensorDict.

        Args:
            recurse (bool, optional): if ``True`` (default), a regular
                :class:`~.tensordict.TensorDict` instance will be returned.
                Otherwise, another :class:`~.tensordict.SubTensorDict` with identical content
                will be returned.
        """
        if not recurse:
            return type(self)(
                source=self._source.clone(False),
                custom_op=self.custom_op,
                inv_op=self.inv_op,
                custom_op_kwargs=self.custom_op_kwargs,
                inv_op_kwargs=self.inv_op_kwargs,
                batch_size=self.batch_size,
            )
        return self.to_tensordict()

    def contiguous(self, *, canonical: bool = False, inplace: bool = False) -> Self:
        if inplace:
            raise NotImplementedError(
                "contiguous(inplace=True) is not supported on _CustomOpTensorDict "
                "(views over another tensordict). Call .to_tensordict() first or "
                "use inplace=False."
            )
        if canonical:

            def contiguous(x):
                return _canonicalize_tensor(x.contiguous())

        else:

            def contiguous(x):
                return x.contiguous()

        return self._fast_apply(contiguous, propagate_lock=True)

    # Override: the source checks its lock and the keys, and renames.
    def rename_key_(
        self, old_key: NestedKey, new_key: NestedKey, safe: bool = False
    ) -> _CustomOpTensorDict:
        self._source.rename_key_(old_key, new_key, safe=safe)
        return self

    @_lock_blocked
    def del_(self, key: NestedKey) -> _CustomOpTensorDict:
        self._source = self._source.del_(key)
        return self

    def to(self, *args, **kwargs) -> Self:
        positional = "non_blocking" not in kwargs
        non_blocking = kwargs.pop("non_blocking", None)
        (
            device,
            dtype,
            _,
            convert_to_format,
            batch_size,
            pin_memory,
            num_threads,
            inplace,
        ) = _parse_to(*args, **kwargs)
        if positional and len(args) > 1:
            non_blocking = _positional_non_blocking(args)
        if inplace:
            raise TypeError(f"Cannot use inplace=True with {type(self).__name__}.to().")

        if batch_size is not None:
            raise TypeError(f"Cannot pass batch-size to {type(self).__name__}.to().")
        result = self

        if device is not None and dtype is None and device == self.device:
            return result

        td = self._source.to(*args, non_blocking=non_blocking, **kwargs)
        self_copy = copy(self)
        self_copy._source = td
        return self_copy

    def pin_memory(
        self, *, num_threads: int | str = 0, inplace: bool = False
    ) -> _CustomOpTensorDict:
        _source = self._source.pin_memory(num_threads=num_threads, inplace=inplace)
        if not inplace:
            return type(self)(
                source=_source,
                custom_op=self.custom_op,
                inv_op=self.inv_op,
                custom_op_kwargs=self.custom_op_kwargs,
                inv_op_kwargs=self.inv_op_kwargs,
                batch_size=self.batch_size,
            )
        return self

    # Override: pops from the source and transforms the value.
    @_lock_blocked
    def popitem(self) -> Tuple[NestedKey, CompatibleType]:
        key, val = self._source.popitem()
        return key, self._transform_value(val)

    def detach_(self) -> _CustomOpTensorDict:
        self._source.detach_()
        return self

    # Override: the mask goes through the inverse op and fills the source.
    def masked_fill_(self, mask: Tensor, value: float | bool) -> _CustomOpTensorDict:
        for key, item in self.items():
            val = self._source.get(key)
            mask_exp = expand_right(
                mask, list(mask.shape) + list(val.shape[self._source.batch_dims :])
            )
            mask_proc_inv = getattr(mask_exp, self.inv_op)(
                **self._update_inv_op_kwargs(item)
            )
            val[mask_proc_inv] = value
            self._source.set(key, val)
        return self

    def _memmap_(
        self,
        *,
        prefix: str | None,
        copy_existing: bool,
        executor,
        futures,
        inplace,
        like,
        share_non_tensor,
        existsok,
        robust_key,
    ) -> Self:
        def save_metadata(data: TensorDictBase, filepath, metadata=None):
            if metadata is None:
                metadata = {}
            metadata.update(
                {
                    "shape": list(data.shape),
                    "device": str(data.device),
                    "_type": str(type(data)),
                    "custom_op": data.custom_op,
                    "inv_op": data.inv_op,
                    "custom_op_kwargs": data.custom_op_kwargs,
                    "inv_op_kwargs": data.inv_op_kwargs,
                }
            )
            for name, value in _format_metadata(type(data)).items():
                metadata.setdefault(name, value)
            with open(filepath, "wb") as json_metadata:
                from tensordict._utils_key_json import json_dumps

                json_str = json_dumps(metadata)
                # Ensure we write bytes to the binary file
                if isinstance(json_str, str):
                    json_metadata.write(json_str.encode("utf-8"))
                else:
                    json_metadata.write(json_str)

        if prefix is not None:
            prefix = Path(prefix)
            if not prefix.exists():
                os.makedirs(prefix, exist_ok=True)
            metadata = {}

        dest_source = self._source._memmap_(
            prefix=None if prefix is None else prefix / "_source",
            copy_existing=copy_existing,
            executor=executor,
            futures=futures,
            inplace=inplace,
            like=like,
            share_non_tensor=share_non_tensor,
            existsok=existsok,
            robust_key=robust_key,
        )
        if not inplace:
            dest = type(self)(
                dest_source,
                custom_op=self.custom_op,
                inv_op=self.inv_op,
                custom_op_kwargs=self.custom_op_kwargs,
                inv_op_kwargs=self.inv_op_kwargs,
                batch_size=self.batch_size,
            )
            if executor is not None:
                save = _TOP_LEVEL_SAVE.get()
                if save is not None:
                    # #3909: its lock cache is erased once the keys are in order
                    save.key_orders.append((dest, ()))
        else:
            dest = self

        if prefix is not None:
            if executor is None:
                save_metadata(
                    dest,
                    prefix / "meta.json",
                    metadata=metadata,
                )
            else:
                futures.append(
                    executor.submit(save_metadata, dest, prefix / "meta.json", metadata)
                )
        return dest

    @classmethod
    def _load_memmap(cls, prefix: str, metadata: dict, **kwargs) -> _CustomOpTensorDict:
        custom_op = metadata.pop("custom_op")
        inv_op = metadata.pop("inv_op")
        custom_op_kwargs = metadata.pop("custom_op_kwargs")
        inv_op_kwargs = metadata.pop("inv_op_kwargs")

        # Saved lazy views may only dispatch shape operations, in either direction.
        allowed_kwargs = {
            "squeeze": {"dim"},
            "unsqueeze": {"dim"},
            "view": {"size"},
            "transpose": {"dim0", "dim1"},
            "permute": {"dims"},
        }
        for name, op, op_kwargs in (
            ("custom_op", custom_op, custom_op_kwargs),
            ("inv_op", inv_op, inv_op_kwargs),
        ):
            error = f"Invalid saved view operation in {name} or {name}_kwargs."
            if not isinstance(op_kwargs, dict):
                raise ValueError(error)
            if name == "inv_op" and op is None:
                continue
            if not isinstance(op, str) or op not in allowed_kwargs:
                raise ValueError(error)
            if set(op_kwargs) != allowed_kwargs[op] and not (
                op == "squeeze" and not op_kwargs
            ):
                raise ValueError(error)
            for key, value in op_kwargs.items():
                if key in ("size", "dims") or (
                    op == "squeeze" and isinstance(value, (list, tuple))
                ):
                    values = value
                else:
                    values = (value,)
                if not isinstance(values, (list, tuple)) or any(
                    type(dim) is not int for dim in values
                ):
                    raise ValueError(error)

        source = TensorDict.load_memmap(prefix / "_source", **kwargs, non_blocking=True)

        return cls(
            source,
            custom_op=custom_op,
            inv_op=inv_op,
            custom_op_kwargs=custom_op_kwargs,
            inv_op_kwargs=inv_op_kwargs,
        )

    def make_memmap(
        self,
        key: NestedKey,
        shape: torch.Size | torch.Tensor,
        *,
        dtype: torch.dtype | None = None,
    ) -> MemoryMappedTensor:
        raise RuntimeError(
            "Making a memory-mapped tensor after instantiation isn't currently allowed for lazy tensordicts."
            "If this feature is required, open an issue on GitHub to trigger a discussion on the topic!"
        )

    def make_memmap_from_storage(
        self,
        key: NestedKey,
        storage: torch.UntypedStorage,
        shape: torch.Size | torch.Tensor,
        *,
        dtype: torch.dtype | None = None,
    ) -> MemoryMappedTensor:
        raise RuntimeError(
            "Making a memory-mapped tensor after instantiation isn't currently allowed for lazy tensordicts."
            "If this feature is required, open an issue on GitHub to trigger a discussion on the topic!"
        )

    def make_memmap_from_tensor(
        self, key: NestedKey, tensor: torch.Tensor, *, copy_data: bool = True
    ) -> MemoryMappedTensor:
        raise RuntimeError(
            "Making a memory-mapped tensor after instantiation isn't currently allowed for lazy tensordicts."
            "If this feature is required, open an issue on GitHub to trigger a discussion on the topic!"
        )

    def share_memory_(self) -> _CustomOpTensorDict:
        self._source.share_memory_()
        self.lock_()
        return self

    @property
    def _td_dim_names(self):
        # we also want for _td_dim_names to be accurate
        if self._source._td_dim_names is None:
            return None
        return self.names

    @TensorDictBase.is_locked.getter
    def is_locked(self) -> bool:
        return self._source.is_locked

    @_as_context_manager("is_locked")
    def lock_(self) -> Self:
        self._source.lock_()
        return self

    @_erase_cache_first
    @_as_context_manager("is_locked")
    def unlock_(self) -> Self:
        self._source.unlock_()
        return self

    @_erase_cache_first
    def _propagate_lock(self, lock_ids, *, is_compiling):
        return self._source._propagate_lock(lock_ids, is_compiling=is_compiling)

    @_erase_cache_first
    def _propagate_unlock(self):
        return self._source._propagate_unlock()

    @property
    def sorted_keys(self):
        return self._source.sorted_keys

    def _view(self, *args, **kwargs):
        raise RuntimeError(
            "Cannot call `view` on a lazy tensordict. Call `reshape` instead."
        )

    def _transpose(self, dim0, dim1):
        raise RuntimeError(
            "Cannot call `transpose` on a lazy tensordict. Make it dense before calling this method by calling `to_tensordict`."
        )

    def _permute(
        self,
        *args,
        **kwargs,
    ):
        raise RuntimeError(
            "Cannot call `permute` on a lazy tensordict. Make it dense before calling this method by calling `to_tensordict`."
        )

    def _squeeze(self, dim=None):
        raise RuntimeError(
            "Cannot call `squeeze` on a lazy tensordict. Make it dense before calling this method by calling `to_tensordict`."
        )

    def _unsqueeze(self, dim: int):
        raise RuntimeError(
            "Cannot call `unsqueeze` on a lazy tensordict. Make it dense before calling this method by calling `to_tensordict`."
        )

    # Override: reduces a dense copy, which is faster than reading each
    # entry through the view.
    _cast_reduction = _SubTensorDict._cast_reduction

    _add_batch_dim = TensorDict._add_batch_dim

    _maybe_remove_batch_dim = TensorDict._maybe_remove_batch_dim
    _remove_batch_dim = TensorDict._remove_batch_dim


class _UnsqueezedTensorDict(_CustomOpTensorDict):
    """A lazy view on an unsqueezed TensorDict.

    When calling `tensordict.unsqueeze(dim)`, a lazy view of this operation is
    returned such that the following code snippet works without raising an
    exception::

        assert tensordict.unsqueeze(dim).squeeze(dim) is tensordict

    Examples:
        >>> from tensordict import TensorDict, set_lazy_legacy
        >>> import torch
        >>> td = TensorDict({'a': torch.randn(3, 4)}, batch_size=[3])
        >>> with set_lazy_legacy(True):
        ...     td_unsqueeze = td.unsqueeze(-1)
        ...     print(td_unsqueeze.shape)
        ...     print(td_unsqueeze.squeeze(-1) is td)
        torch.Size([3, 1])
        True
    """

    def _legacy_squeeze(self, dim: int | None = None) -> Self:
        if dim is not None and dim < 0:
            dim = self.batch_dims + dim
        if dim == self.custom_op_kwargs.get("dim"):
            return self._source
        return super()._legacy_squeeze(dim)

    def _stack_onto_(
        self,
        list_item: list[CompatibleType],
        dim: int,
    ) -> Self:
        unsqueezed_dim = self.custom_op_kwargs["dim"]
        diff_to_apply = 1 if dim < unsqueezed_dim else 0
        list_item_unsqueeze = [
            item.squeeze(unsqueezed_dim - diff_to_apply) for item in list_item
        ]
        return self._source._stack_onto_(list_item_unsqueeze, dim)

    # Override: the names come from the source.
    @TensorDictBase.names.getter
    def names(self):
        names = list(self._source.names)
        dim = self.custom_op_kwargs.get("dim")
        names.insert(dim, None)
        return names


class _SqueezedTensorDict(_CustomOpTensorDict):
    """A lazy view on a squeezed TensorDict.

    See the `UnsqueezedTensorDict` class documentation for more information.

    """

    def _legacy_unsqueeze(self, dim: int) -> Self:
        if dim < 0:
            dim = self.batch_dims + dim + 1
        inv_op_dim = self.inv_op_kwargs.get("dim")
        if inv_op_dim < 0:
            inv_op_dim = self.batch_dims + inv_op_dim + 1
        if dim == inv_op_dim:
            return self._source
        return super()._legacy_unsqueeze(dim)

    def _stack_onto_(
        self,
        list_item: list[CompatibleType],
        dim: int,
    ) -> Self:
        squeezed_dim = self.custom_op_kwargs["dim"]
        # dim=0, squeezed_dim=2, [3, 4, 5] [3, 4, 1, 5] [[4, 5], [4, 5], [4, 5]] => unsq 1
        # dim=1, squeezed_dim=2, [3, 4, 5] [3, 4, 1, 5] [[3, 5], [3, 5], [3, 5], [3, 4]] => unsq 1
        # dim=2, squeezed_dim=2, [3, 4, 5] [3, 4, 1, 5] [[3, 4], [3, 4], ...] => unsq 2
        diff_to_apply = 1 if dim < squeezed_dim else 0
        list_item_unsqueeze = [
            item.unsqueeze(squeezed_dim - diff_to_apply) for item in list_item
        ]
        return self._source._stack_onto_(list_item_unsqueeze, dim)

    # Override: the names come from the source.
    @TensorDictBase.names.getter
    def names(self):
        names = list(self._source.names)
        dim = self.custom_op_kwargs["dim"]
        if self._source.batch_size[dim] == 1:
            del names[dim]
        return names


class _ViewedTensorDict(_CustomOpTensorDict):
    def _update_custom_op_kwargs(self, source_tensor: Tensor) -> dict[str, Any]:
        new_dim_list = list(self.custom_op_kwargs.get("size"))
        new_dim_list += list(source_tensor.shape[self._source.batch_dims :])
        new_dim = torch.Size(new_dim_list)
        new_dict = deepcopy(self.custom_op_kwargs)
        new_dict.update({"size": new_dim})
        return new_dict

    def _update_inv_op_kwargs(self, tensor: Tensor) -> dict:
        size = list(self.inv_op_kwargs.get("size"))
        size += list(_shape(tensor)[self.batch_dims :])
        new_dim = torch.Size(size)
        new_dict = deepcopy(self.inv_op_kwargs)
        new_dict.update({"size": new_dim})
        return new_dict

    def _legacy_view(
        self, *shape: int, size: list | tuple | torch.Size | None = None
    ) -> Self:
        if len(shape) == 0 and size is not None:
            return self._legacy_view(*size)
        elif len(shape) == 1 and isinstance(shape[0], (list, tuple, torch.Size)):
            return self._legacy_view(*shape[0])
        elif not isinstance(shape, torch.Size):
            shape = _infer_size_impl(shape, self.batch_size.numel())
            shape = torch.Size(shape)
        if shape == self._source.batch_size:
            return self._source
        return super()._legacy_view(*shape)

    # Override: a view has no dim names.
    @TensorDictBase.names.getter
    def names(self):
        return [None] * self.ndim


class _TransposedTensorDict(_CustomOpTensorDict):
    """A lazy view on a TensorDict with two batch dimensions transposed.

    When calling `tensordict.permute(dims_list, dim)`, a lazy view of this operation is
    returned such that the following code snippet works without raising an
    exception::

        assert tensordict.transpose(dims_list, dim).transpose(dims_list, dim) is tensordict

    """

    def _legacy_transpose(self, dim0, dim1) -> Self:
        if dim0 < 0:
            dim0 = self.ndim + dim0
        if dim1 < 0:
            dim1 = self.ndim + dim1
        if any((dim0 < 0, dim1 < 0)):
            raise ValueError(
                "The provided dimensions are incompatible with the tensordict batch-size."
            )
        if dim0 == dim1:
            return self
        dims = (self.inv_op_kwargs.get("dim0"), self.inv_op_kwargs.get("dim1"))
        if dim0 in dims and dim1 in dims:
            return self._source
        return super()._legacy_transpose(dim0, dim1)

    def add_missing_dims(
        self, num_dims: int, batch_dims: tuple[int, ...]
    ) -> tuple[int, ...]:
        dim_diff = num_dims - len(batch_dims)
        all_dims = list(range(num_dims))
        for i, x in enumerate(batch_dims):
            if x < 0:
                x = x - dim_diff
            all_dims[i] = x
        return tuple(all_dims)

    def _update_custom_op_kwargs(self, source_tensor: Tensor) -> dict[str, Any]:
        return self.custom_op_kwargs

    def _update_inv_op_kwargs(self, tensor: Tensor) -> dict[str, Any]:
        return self.custom_op_kwargs

    def _stack_onto_(
        self,
        list_item: list[CompatibleType],
        dim: int,
    ) -> Self:
        trsp = self.custom_op_kwargs["dim0"], self.custom_op_kwargs["dim1"]
        if dim == trsp[0]:
            dim = trsp[1]
        elif dim == trsp[1]:
            dim = trsp[0]

        list_permuted_items = []
        for item in list_item:
            list_permuted_items.append(item.transpose(*trsp))
        self._source._stack_onto_(list_permuted_items, dim)
        return self

    # Override: the names come from the source.
    @TensorDictBase.names.getter
    def names(self):
        names = list(self._source.names)
        dim0 = self.custom_op_kwargs["dim0"]
        dim1 = self.custom_op_kwargs["dim1"]
        names = [
            names[dim0] if i == dim1 else names[dim1] if i == dim0 else name
            for i, name in enumerate(names)
        ]
        return names


class _PermutedTensorDict(_CustomOpTensorDict):
    """A lazy view on a TensorDict with the batch dimensions permuted.

    When calling `tensordict.permute(dims_list, dim)`, a lazy view of this operation is
    returned such that the following code snippet works without raising an
    exception::

        assert tensordict.permute(dims_list, dim).permute(dims_list, dim) is tensordict

    Examples:
        >>> from tensordict import TensorDict, set_lazy_legacy
        >>> import torch
        >>> td = TensorDict({'a': torch.randn(4, 5, 6, 9)}, batch_size=[4, 5, 6])
        >>> with set_lazy_legacy(True):
        ...     td_permute = td.permute(dims=(2, 1, 0))
        ...     print(td_permute.shape)
        ...     print(td_permute.permute(dims=(2, 1, 0)) is td)
        torch.Size([6, 5, 4])
        True

    """

    def _legacy_permute(
        self,
        *dims_list: int,
        dims: Sequence[int] | None = None,
    ) -> Self:
        if len(dims_list) == 0:
            dims_list = dims
        elif len(dims_list) == 1 and not isinstance(dims_list[0], int):
            dims_list = dims_list[0]
        if len(dims_list) != len(self.shape):
            raise RuntimeError(
                f"number of dims don't match in permute (got {len(dims_list)}, expected {len(self.shape)}"
            )
        if not len(dims_list) and not self.batch_dims:
            return self
        if list(dims_list) == list(range(self.batch_dims)):
            return self
        if sorted(range(len(dims_list)), key=dims_list.__getitem__) == list(
            self.inv_op_kwargs.get("dims")
        ):
            return self._source
        return super()._legacy_permute(*dims_list)

    def add_missing_dims(
        self, num_dims: int, batch_dims: tuple[int, ...]
    ) -> tuple[int, ...]:
        # Adds the feature dimensions to the permute dims
        dim_diff = num_dims - len(batch_dims)
        all_dims = list(range(num_dims))
        for i, x in enumerate(batch_dims):
            if x < 0:
                x = x - dim_diff
            all_dims[i] = x
        return tuple(all_dims)

    def _update_custom_op_kwargs(self, source_tensor: Tensor) -> dict[str, Any]:
        new_dims = self.add_missing_dims(
            len(source_tensor.shape), self.custom_op_kwargs["dims"]
        )
        kwargs = dict(self.custom_op_kwargs)
        kwargs.update({"dims": new_dims})
        return kwargs

    def _update_inv_op_kwargs(self, tensor: Tensor) -> dict[str, Any]:
        new_dims = self.add_missing_dims(
            self._source.batch_dims + len(_shape(tensor)[self.batch_dims :]),
            self.custom_op_kwargs["dims"],
        )
        kwargs = deepcopy(self.custom_op_kwargs)
        kwargs.update({"dims": tuple(np.argsort(new_dims))})
        return kwargs

    def _stack_onto_(
        self,
        list_item: list[CompatibleType],
        dim: int,
    ) -> Self:
        permute_dims = self.custom_op_kwargs["dims"]
        inv_permute_dims = np.argsort(permute_dims)
        new_dim = [i for i, v in enumerate(inv_permute_dims) if v == dim][0]
        inv_permute_dims = [p for p in inv_permute_dims if p != dim]
        inv_permute_dims = np.argsort(np.argsort(inv_permute_dims))

        list_permuted_items = []
        for item in list_item:
            # tolist(): Python ints, since permute takes a single non-int
            # argument to be a list of dims
            perm = inv_permute_dims.tolist() + list(
                range(self.batch_dims - 1, item.ndimension())
            )
            list_permuted_items.append(item.permute(*perm))
        self._source._stack_onto_(list_permuted_items, new_dim)
        return self

    # Override: the names come from the source.
    @TensorDictBase.names.getter
    def names(self):
        names = list(self._source.names)
        return [names[i] for i in self.custom_op_kwargs["dims"]]


def _iter_items_lazystack(
    tensordict: LazyStackedTensorDict,
) -> Iterator[tuple[str, CompatibleType]]:
    # The keys of every member, as keys() lists them: a sub-tensordict that
    # only some members have cannot be stacked.
    for key in tensordict._key_list():
        values = tensordict._maybe_get_list(key)
        if values is not None:
            yield key, values


_set_lazy_stack_type(LazyStackedTensorDict)
_register_tensor_class(LazyStackedTensorDict)
_register_tensor_class(_CustomOpTensorDict)
_register_tensor_class(_PermutedTensorDict)
_register_tensor_class(_SqueezedTensorDict)
_register_tensor_class(_UnsqueezedTensorDict)
_register_tensor_class(_TransposedTensorDict)
_register_tensor_class(_ViewedTensorDict)
