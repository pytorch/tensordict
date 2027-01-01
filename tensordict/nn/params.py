# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import builtins
import collections
import functools
import inspect
import warnings
import weakref
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from copy import copy
from functools import wraps
from itertools import islice
from pathlib import Path
from typing import (
    Any,
    Callable,
    cast,
    Iterator,
    List,
    OrderedDict,
    Sequence,
    Type,
    TYPE_CHECKING,
)

import torch
from tensordict._archive import _td_method
from tensordict._lazy import LazyStackedTensorDict
from tensordict._nestedkey import NestedKey
from tensordict._td import _SubTensorDict, TensorDict
from tensordict._tensorcollection import TensorCollection
from tensordict._torch_func import TD_HANDLED_FUNCTIONS
from tensordict.base import (
    _default_is_leaf,
    _is_leaf_nontensor,
    _is_tensor_collection,
    _NESTED_TENSORS_AS_LISTS,
    _NESTED_TENSORS_AS_LISTS_NONTENSOR,
    _new_parameter,
    _refuse_packed,
    _register_tensor_class,
    _SELF_NESTING_ERROR,
    _SetMissingEntryError,
    _unwrap_tensorclass,
    BEST_ATTEMPT_INPLACE,
    CompatibleType,
    NO_DEFAULT,
    T,
    TensorDictBase,
)
from tensordict.memmap import MemoryMappedTensor
from tensordict.persistent import _same_leaf_value, PersistentTensorDict
from tensordict.store import TensorDictStore
from tensordict.tensorclass import (
    _from_shared_nontensor,
    _new_shared_value,
    _SHARED_VALUE_TYPES,
)
from tensordict.utils import (
    _BufferLegacy,
    _erase_cache_first,
    _is_non_tensor,
    _is_tensorclass,
    _KEY_ERROR,
    _lock_blocked,
    _LOCK_ERROR,
    _unravel_key_to_tuple,
    _user_stacklevel,
    _zip_strict,
    ftdim,
    IndexType,
    is_batchedtensor,
    is_non_tensor,
    KEY_SEPARATOR,
)
from torch import multiprocessing as mp, nn, Tensor
from torch.compiler import is_compiling, is_dynamo_compiling
from torch.nn.parameter import Buffer, Parameter
from torch.utils._pytree import tree_map

if TYPE_CHECKING:
    from typing_extensions import Self
else:
    Self = Any

__all__ = ["TensorDictParams"]


def _apply_leaves(data, fn, *others):
    # ``others`` have the same structure as ``data``: ``fn`` receives their
    # matching leaves after the leaf of ``data``.
    if isinstance(data, TensorDict):
        with data.unlock_():
            for key, val in list(data.items()):
                other_vals = [other._get_str(key, NO_DEFAULT) for other in others]
                data._set_str(
                    key,
                    _apply_leaves(val, fn, *other_vals),
                    validated=True,
                    inplace=False,
                    non_blocking=False,
                )
        return data
    elif isinstance(data, LazyStackedTensorDict):
        if fn is _wrap_like and is_non_tensor(data):
            # Row writes (set_at_, update_at_, __setitem__ by index), set and
            # update can leave a NonTensorStack in _param_td: it holds no
            # tensor to wrap (#3504)
            return fn(data, *others)
        # this is currently not implemented as the registration of params will only work
        # with plain TensorDict. The solution will be using pytree to get each independent
        # leaf
        raise RuntimeError(
            "Using a LazyStackedTensorDict within a TensorDictParams isn't permitted."
        )
    elif isinstance(data, _SubTensorDict):
        raise RuntimeError(
            "Using a _SubTensorDict within a TensorDictParams isn't permitted."
        )
    else:
        return fn(data, *others)


def _get_args_dict(signature, args, kwargs):
    bound_arguments = signature.bind(*args, **kwargs)
    bound_arguments.apply_defaults()

    args_dict = dict(bound_arguments.arguments)
    return args_dict


def _maybe_make_param(tensor):
    if isinstance(tensor, (Tensor, ftdim.Tensor)) and not isinstance(
        tensor, (nn.Parameter, Buffer, _BufferLegacy)
    ):
        if tensor.dtype in (torch.float, torch.double, torch.half):
            tensor = nn.Parameter(tensor)
        elif not is_batchedtensor(tensor):
            # convert all non-parameters to buffers
            # dataptr = tensor.data.data_ptr()
            tensor = Buffer(tensor)
        else:
            # We want to keep the grad_fn of tensors, e.g. param.expand(10) should point to the original param
            tensor = _BufferLegacy(tensor)
    return tensor


def _maybe_make_param_or_buffer(tensor):
    if isinstance(tensor, (Tensor, ftdim.Tensor)) and not isinstance(
        tensor, (nn.Parameter, Buffer)
    ):
        if not tensor.requires_grad and not is_batchedtensor(tensor):
            # convert all non-parameters to buffers
            # dataptr = tensor.data.data_ptr()
            tensor = Buffer(tensor)
        else:
            # We want to keep the grad_fn of tensors, e.g. param.expand(10) should point to the original param
            tensor = _BufferLegacy(tensor)

        # assert tensor.data.data_ptr() == dataptr
    return tensor


def _is_plain_float(value):
    # Whether _maybe_make_param makes a parameter of value.
    return (
        isinstance(value, (Tensor, ftdim.Tensor))
        and not isinstance(value, (nn.Parameter, Buffer, _BufferLegacy))
        and value.dtype in (torch.float, torch.double, torch.half)
    )


def _plain_float_names(data, name=""):
    # The names of the float tensors that the constructor converts, or would
    # convert if it reached into tensorclasses as it does into nested
    # tensordicts. The tensors that a lazy stack, a file or a
    # TypedTensorDict gives can't become parameters.
    if _is_tensorclass(type(data)):
        data = data._tensordict
    if isinstance(data, TensorDict):
        for key, value in data.items():
            yield from _plain_float_names(value, f"{name}.{key}" if name else key)
    elif _is_plain_float(data):
        yield name


def _wrap_like(tensor, orig):
    # to(), cpu() and cuda() return plain tensors for the leaves they convert:
    # wrap each like the leaf it replaces. Parameters stay parameters with the
    # same requires_grad (a parameter with an integer or boolean dtype after
    # the call becomes a buffer) and buffers stay buffers.
    if tensor is orig:
        return tensor
    if isinstance(orig, nn.Parameter) and (
        tensor.is_floating_point() or tensor.is_complex()
    ):
        return nn.Parameter(tensor, requires_grad=orig.requires_grad)
    return _maybe_make_param_or_buffer(tensor)


# Override: the methods decorated with _unlock_and_set, _get_post_hook,
# _fallback, _fallback_property, _carry_over and _apply_on_data forward to
# _param_td, so that results keep their nn.Parameters.
class _unlock_and_set:
    # temporarily unlocks the nested tensordict to execute a function
    if TYPE_CHECKING:
        # __new__ returns the wrapped method. Type checkers read an instance of
        # this class instead, and would reject every call of the method.
        def __get__(self, instance: Any, owner: Any = None) -> Any: ...

    def __new__(cls, *args, **kwargs):
        if len(args) and callable(args[0]):
            return cls(**kwargs)(args[0])
        return super().__new__(cls)

    def __init__(self, **only_for_kwargs):
        self.only_for_kwargs = only_for_kwargs

    def __call__(self, func):
        name = func.__name__
        # p["x"] = p would write p into the tensordict that p wraps. The name,
        # not a second flag: Dynamo guards each closure value that a call reads.
        check_self = name if name in ("__setitem__", "set") else None
        # writes that a locked content takes in place, as a locked TensorDict
        writes = name in ("set", "_set_str", "_set_tuple")
        # computed once: building it on every call cost more with each parameter
        signature = inspect.signature(func) if self.only_for_kwargs else None

        @wraps(func)
        def new_func(_self, *args, **kwargs):  # type: ignore[misc]
            if self.only_for_kwargs:
                # Dynamo can't bind a Signature built outside the traced
                # code (its parameters are a mappingproxy): build it there.
                sig = inspect.signature(func) if is_dynamo_compiling() else signature
                arg_dict = _get_args_dict(sig, (_self, *args), kwargs)
                for kwarg, exp_value in self.only_for_kwargs.items():
                    cur_val = arg_dict.get(kwarg, NO_DEFAULT)
                    if cur_val != exp_value:
                        # escape
                        meth = getattr(_self._param_td, name)
                        out = meth(*args, **kwargs)
                        return out
            for value in (*args, *kwargs.values()):
                _refuse_packed(value, "TensorDictParams")
            locked = _self.is_locked
            if check_self:
                if check_self == "set" and locked:
                    # set(key, item, inplace) takes inplace positionally too,
                    # which @_lock_blocked does not read
                    inplace = args[2] if len(args) > 2 else kwargs.get("inplace", False)
                    if not inplace and not kwargs.get("ignore_lock", False):
                        raise RuntimeError(_LOCK_ERROR)
                value = args[1] if len(args) > 1 else kwargs.get("item")
                if value is _self:
                    key = args[0] if args else kwargs.get("key")
                    raise ValueError(_SELF_NESTING_ERROR.format(key))
            if locked and writes:
                if check_self != "set":
                    inplace = kwargs.get("inplace", False)
                if (
                    (inplace is True or inplace is BEST_ATTEMPT_INPLACE)
                    and _self._param_td.is_locked
                    and not kwargs.get("ignore_lock", False)
                ):
                    # An in-place write: the locked content writes an existing
                    # entry and refuses a new one, as a locked TensorDict does.
                    # The value is only copied, so it is not made a Parameter,
                    # which would not compile (#2791).
                    out = getattr(_self._param_td, name)(*args, **kwargs)
                    if out is _self._param_td:
                        return _self
                    return out
            if not _self.no_convert:
                args = tree_map(_maybe_make_param, args)
                kwargs = tree_map(_maybe_make_param, kwargs)
            else:
                args = tree_map(_maybe_make_param_or_buffer, args)
                kwargs = tree_map(_maybe_make_param_or_buffer, kwargs)
            if locked:
                # if the root (TensorDictParams) is locked, we still want to raise an exception
                raise RuntimeError(_LOCK_ERROR)
            with (
                _self._param_td.unlock_()
                if _self._param_td.is_locked
                else nullcontext()
            ):
                meth = getattr(_self._param_td, name)
                out = meth(*args, **kwargs)
            _self._reset_params()
            if out is _self._param_td:
                return _self
            return out

        return new_func


# items() and values() iterate over the wrapped tensordict with its default rule
# for these is_leaf values. The internal calls pass the two markers to read lazy
# stacks per member; TensorDictParams reads them stacked.
_DEFAULT_TRAVERSAL = (
    None,
    _default_is_leaf,
    _NESTED_TENSORS_AS_LISTS,
    _NESTED_TENSORS_AS_LISTS_NONTENSOR,
)


def _get_post_hook(func):
    @wraps(func)
    def new_func(self, *args, **kwargs):  # type: ignore[misc]
        out = func(self, *args, **kwargs)
        return self._apply_get_post_hook(out)

    return new_func


def _fallback(func):
    """Calls the method on the nested tensordict."""
    name = func.__name__

    @wraps(func)
    def new_func(self, *args, **kwargs):  # type: ignore[misc]
        out = getattr(self._param_td, name)(*args, **kwargs)
        if out is self._param_td:
            # if the output does not change, return the wrapper
            return self
        return out

    return new_func


def _fallback_property(func):
    name = func.__name__

    @wraps(func)
    def new_func(self):  # type: ignore[misc]
        out = getattr(self._param_td, name)
        if out is self._param_td:
            return self
        return out

    def setter(self, value):  # type: ignore[misc]
        return getattr(type(self._param_td), name).fset(self._param_td, value)

    return property(new_func, setter)


def _carry_over(func):
    name = func.__name__

    @wraps(func)
    def new_func(self, *args, **kwargs):  # type: ignore[misc]
        out = getattr(self._param_td, name)(*args, **kwargs)
        if out is self._param_td:
            return self
        if not isinstance(out, TensorDictParams):
            out = TensorDictParams(out, no_convert="skip")
            out.no_convert = self.no_convert
        return out

    return new_func


def _apply_on_data(func):
    @wraps(func)
    def new_func(self, *args, **kwargs):  # type: ignore[misc]
        data = self.data
        getattr(data, func.__name__)(*args, **kwargs)
        if self._param_td._reads_return_copies:
            _write_back_data(self._param_td, data, func.__name__)
        return self

    return new_func


def _write_back_data(param_td, data, name):
    # data holds copies of a file or a store: write its tensor leaves back
    # after the method ran on it. Other types that read copies, such as a
    # lazy stack or a wrapper of a file, are left as they are.
    if (
        type(param_td) in (PersistentTensorDict, TensorDictStore)
        and not param_td._storage_is_read_only()
    ):
        param_td._write_back(*data._items_list(True, True), name)


def _write_back_files(param_td, data, name):
    # As _write_back_data, also for the files and stores that param_td holds
    # in nested TensorDicts or TensorDictParams, whose copies data holds under
    # the same keys (#4234). Only the tensordicts are visited.
    if type(param_td) is TensorDict:
        # data is a TensorDict too
        for key, value in param_td._tensordict.items():
            cls = type(value)
            if cls is TensorDict:
                _write_back_files(value, data._tensordict[key], name)
            elif (
                cls is not Parameter
                and cls is not Tensor
                and _is_tensor_collection(cls)
            ):
                if isinstance(value, TensorDictParams):
                    value = value._param_td
                _write_back_files(value, data._tensordict[key], name)
    elif param_td._reads_return_copies:
        # With strict=False, data may hold keys that the file lacks: they
        # are left out, as in memory.
        data = data.select(*param_td.keys(True, True), strict=False)
        _write_back_data(param_td, data, name)


def _data_and_non_tensor(value):
    return value if is_non_tensor(value) else value.data


def _set_replaced_non_tensor(param_td, data):
    # set_at_ and update_at_ replace a non-tensor leaf of data with a stack
    # instead of writing into it: put the new leaf in param_td (#2740).
    for key, value in data.items(True, True, is_leaf=_is_leaf_nontensor):
        if not is_non_tensor(value):
            continue
        old = param_td.get(key)
        if value is old:
            continue
        key = _unravel_key_to_tuple(key)
        parent = param_td._get_tuple(key[:-1], NO_DEFAULT) if len(key) > 1 else param_td
        if isinstance(parent, TensorDictParams):
            # Its _set_str ignores ignore_lock: write into the tensordict it wraps.
            parent = parent._param_td
        if not is_compiling() and not _same_leaf_value(
            {"old": old, "new": value}, ("old",), ("new",)
        ):
            # a lock parent can hold the consolidated record (#4410)
            _unwrap_tensorclass(parent)._mark_consolidated_stale()
        parent._set_str(
            key[-1],
            value,
            inplace=False,
            validated=True,
            ignore_lock=True,
            non_blocking=False,
        )


def _flat_state_dict_keys(state_dict, metadata):
    # The "."-joined keys of a flat state dict, each with its kind: a leaf,
    # a non-tensor entry, or a tensordict (the last two are in metadata only).
    keys = {(key, "leaf") for key in state_dict}
    for key, meta in metadata.items():
        if key and isinstance(meta, dict) and "batch_size" in meta:
            keys.add((key, "non_tensor" if "_non_tensor" in meta else "node"))
    return keys


def _flat_keys(td):
    # The keys of td as _flat_state_dict_keys gives those of its state dict,
    # or None if a "." in a key would make two keys look alike, or if a
    # tensordict in td reads copies (an h5 file, a store), which a load into
    # td would not write.
    if _reads_copies(td):
        return None
    keys = set()
    for key, value in td.items(True, False, is_leaf=_is_leaf_nontensor):
        key = _unravel_key_to_tuple(key)
        if "." in key[-1]:
            return None
        if is_non_tensor(value):
            kind = "non_tensor"
        elif _is_tensor_collection(type(value)):
            if _reads_copies(value):
                return None
            kind = "node"
        else:
            kind = "leaf"
        keys.add((".".join(key), kind))
    return keys


def _fit_shared_values(state_dict, metadata, td):
    # The state dict of shared data holds the multiprocessing wrappers of its
    # non-tensor values: give the entries of td that are not shared the values.
    # An entry in shared memory refuses a value that is not: give it one that is,
    # or else leave it as it is.
    fitted = None
    for key, dest in td.items(True, True, is_leaf=_is_leaf_nontensor):
        if not _is_non_tensor(type(dest)):
            continue
        key = ".".join(_unravel_key_to_tuple(key))
        meta = metadata.get(key)
        values = meta.get("_non_tensor") if isinstance(meta, dict) else None
        if not isinstance(values, dict) or "data" not in values:
            continue
        value = values["data"]
        if isinstance(value, _SHARED_VALUE_TYPES) is dest._is_shared:
            continue
        if fitted is None:
            fitted = dict(metadata)
        if dest._is_shared:
            value = _new_shared_value(dest, value)
            if value is NO_DEFAULT:
                del fitted[key]
                continue
        else:
            value = _from_shared_nontensor(value)
        fitted[key] = {**meta, "_non_tensor": {**values, "data": value}}
    if fitted is None:
        return state_dict
    state_dict = collections.OrderedDict(state_dict)
    state_dict._metadata = fitted
    return state_dict


def _reads_copies(td):
    if isinstance(td, TensorDictParams):
        td = td._param_td
    return getattr(td, "_reads_return_copies", False)


def _raise_if_entry_missing(td, key):
    # set_ runs on .data, a copy, where it would create a missing entry of a
    # nested key and lose the value: raise the KeyError of set_ for it (#3391).
    key = _unravel_key_to_tuple(key)
    for part in key[:-1]:
        entry = td._get_str(part, None)
        if entry is None:
            raise _SetMissingEntryError(
                _KEY_ERROR.format(part, type(td).__name__, sorted(td.keys()))
            )
        if not _is_tensor_collection(type(entry)):
            return
        td = entry


def _read_state_dict(state_dict, values):
    # A copy of a state dict, whose leaves are appended to values. Each nested
    # tensordict becomes a dict, which load_state_dict(assign=True) merges into
    # the entry, as assign=False does, where it would replace the entry by a
    # tensordict. It is read once: a lazy stack, or a tensordict in a file, makes
    # new tensors at every read.
    state_dict = copy(state_dict)
    for key, value in list(state_dict.items()):
        if isinstance(value, dict):
            state_dict[key] = _read_state_dict(value, values)
        elif _is_tensor_collection(type(value)):
            leaves = dict(value.items(True, True))
            values.extend(leaves.values())
            state_dict[key] = TensorDict(leaves).to_dict()
        else:
            values.append(value)
    return state_dict


def _node_at(root, path, nodes, owners):
    # The tensordict at path under root, for load_state_dict(assign=True),
    # walked from the deepest tensordict on the path that nodes holds: one
    # _get_str per tensordict, not one per leaf and level. nodes keeps each
    # tensordict by its path, and owners the TensorDictParams among them.
    depth = len(path)
    node = None
    while depth and node is None:
        depth -= 1
        node = nodes.get(path[:depth])
    if node is None:
        node = nodes[()] = root
    for i in range(depth, len(path)):
        node = node._get_str(path[i], NO_DEFAULT)
        if isinstance(node, TensorDictParams):
            owners.add(node)
        nodes[path[: i + 1]] = node
    return node


def _erase_locked_caches(root):
    # Erases the cached reads of root, of the tensordicts that its lock
    # reaches, and of the locked tensordicts that hold them.
    tds = [root]
    while tds:
        td = tds.pop()
        # The same checks as in TensorDictParams._load_from_state_dict.
        plain = type(td) is TensorDict
        if not plain and not isinstance(td, TensorDictBase):
            td = td._tensordict
        if td._cache is not None:
            td._erase_cache()
        if td.is_locked:
            for ref in td._lock_parents_weakrefs:
                holder = ref()
                if holder is not None and holder._cache is not None:
                    holder._erase_cache()
        if plain:
            # What _lock_sub_tensordicts() returns, without a call for each
            # parameter and buffer (a Buffer is a plain Tensor).
            for value in td._tensordict.values():
                cls = type(value)
                if (
                    cls is not Parameter
                    and cls is not Tensor
                    and _is_tensor_collection(cls)
                ):
                    tds.append(value)
        elif not isinstance(td, TensorDictParams):
            tds.extend(td._lock_sub_tensordicts())
        else:
            tds.append(td._param_td)


def _apply_on_data_and_non_tensor(func):
    # As _apply_on_data, on a .data that holds the non-tensor leaves of the
    # wrapped tensordict, which .data rebuilds: the writes reach them (#2263).
    replaces_leaves = func.__name__ in ("set_at_", "update_at_")
    writes_existing = func.__name__ == "set_"

    @wraps(func)
    def new_func(self, *args, **kwargs):  # type: ignore[misc]
        if writes_existing:
            _raise_if_entry_missing(self._param_td, args[0] if args else kwargs["key"])
        has_non_tensor = self._param_td._has_non_tensor
        if has_non_tensor:
            data = self._param_td._fast_apply(
                _data_and_non_tensor, is_leaf=_is_leaf_nontensor, propagate_lock=True
            )
        else:
            data = self.data
        getattr(data, func.__name__)(*args, **kwargs)
        if has_non_tensor and replaces_leaves:
            _set_replaced_non_tensor(self._param_td, data)
        if self._param_td._reads_return_copies:
            _write_back_data(self._param_td, data, func.__name__)
        return self

    return new_func


class TensorDictParams(TensorDictBase, nn.Module):  # type: ignore[override,misc,attr-defined]
    r"""A TensorDict whose entries are registered as the parameters and buffers of an :class:`~torch.nn.Module`.

    Use it to keep a TensorDict of parameters on a module, for example the
    stacked weights of an ensemble or a copy of the weights for a target
    network. A plain TensorDict attribute is not seen by ``module.parameters()``,
    ``module.state_dict()`` or ``module.to()``. A TensorDictParams attribute is
    seen by all three, so an optimizer can train its entries.

    A TensorDictParams behaves like the TensorDict that it wraps. You can index
    it, set entries, and call :meth:`~tensordict.TensorDictBase.to_module` to
    load the values into a module. :meth:`named_parameters` names each entry
    by its nested key joined with ``"."``, for example ``"0.weight"``, as
    :class:`~torch.nn.Module` does.

    When you set an entry, float16, float32 and float64 tensors become
    :class:`~torch.nn.Parameter`. Tensors of all other dtypes (including
    bfloat16, complex and bool) become buffers. An optimizer built from
    ``parameters()`` therefore does not see bfloat16 entries. Pass
    ``no_convert=True`` to register all tensors as buffers.

    :meth:`update` with a nested dict or a nested tensordict of plain
    tensors under an existing key, such as ``params.update({"n": {"b": t}})``
    where ``params["n"]`` exists, skips this conversion: these values become
    buffers, and leave ``parameters()``. Values that are already parameters
    stay parameters. Pass the nested keys as tuples instead, for example
    ``params.update(dict(other.items(True, True)))``, or write into the
    existing entries with :meth:`update_`.

    .. warning:: TensorDictParams wraps the TensorDict that you pass,
        without a copy, and turns its leaves into parameters and
        buffers in place. It registers the leaves that are present at
        construction. If you later add or replace an entry of the
        original TensorDict, indexing the TensorDictParams shows the
        new value, but :meth:`.parameters` and :meth:`~.buffers` keep
        the old one. Write through the TensorDictParams, or pass
        ``lock=True``.
        The entries of a tensordict that
        :meth:`~tensordict.TensorDictBase.load_memmap` reads from a directory
        stay on its files, so an optimizer step writes to them. Pass
        ``mode="r"`` to ``load_memmap`` to leave the files as they are.

    .. warning:: A TensorDictParams reads its entries from the
        tensordict that it wraps, not from the ``_parameters`` and
        ``_buffers`` of the module. The tools that swap the parameters
        of a module by writing ``_parameters`` therefore do not reach it,
        and silently use the stored values:
        :func:`torch.func.functional_call` (and :func:`torch.func.grad`
        through it), :func:`torch.export.export`, which captures the
        top-level entries that the forward reads by key (``params["w"]``)
        as constants, and FSDP2
        (:func:`torch.distributed.fsdp.fully_shard`), where the forward
        reads the original entries, so the sharded parameters get no
        gradient and the optimizer does not train them. To call a module
        with other values for its entries, use
        :meth:`~tensordict.TensorDictBase.from_module` and
        :meth:`~tensordict.TensorDictBase.to_module`:
        ``with new_params.to_module(module): module(x)``.

    Args:
        parameters (TensorDictBase or dict, optional): the tensordict to wrap.
            A ``dict`` is wrapped in a :class:`~tensordict.TensorDict` first.
            Exclusive with ``**kwargs``. Defaults to ``None``.

    Keyword Args:
        no_convert (bool, optional): if ``True``, tensors that are not
            parameters or buffers become :class:`~torch.nn.Buffer` instances.
            If ``False``, float16, float32 and float64 tensors become
            :class:`~torch.nn.Parameter`, and tensors of all other dtypes
            become buffers. Tensors that already are parameters or buffers
            stay as they are. Defaults to ``False``.
            The constructor keeps the float16, float32 and float64 tensors
            inside a tensorclass as buffers, and emits a ``FutureWarning``.
            Starting with TensorDict 0.18, the default will change to making
            them parameters. Wrap each in :class:`~torch.nn.Parameter` to
            train it now, or in :class:`~torch.nn.Buffer` to keep it a buffer.
        lock (bool, optional): if ``True``, locks the wrapped tensordict (see
            :ref:`keys-locking`), so that entries can no longer be added to it
            or removed from it directly. Writes through the TensorDictParams
            still work. Defaults to ``False``.
        **kwargs: the entries of the tensordict, as ``key=value`` pairs, when
            ``parameters`` is not given. Exclusive with ``parameters``.

    Examples:
        >>> import torch
        >>> from torch import nn
        >>> from tensordict import TensorDict
        >>> from tensordict.nn import TensorDictParams
        >>> module = nn.Sequential(nn.Linear(3, 4), nn.Linear(4, 4))
        >>> params = TensorDict.from_module(module)
        >>> _ = params.lock_()
        >>> p = TensorDictParams(params)
        >>> print(p)
        TensorDictParams(params=TensorDict(batch_size=[], fields={
            0: {bias: f32[4], weight: f32[4,3]},
            1: {bias: f32[4], weight: f32[4,4]}}))
        >>> class CustomModule(nn.Module):
        ...     def __init__(self, params):
        ...         super().__init__()
        ...         self.params = params
        >>> m = CustomModule(p)
        >>> [name for name, _ in m.named_parameters()]
        ['params.0.weight', 'params.0.bias', 'params.1.weight', 'params.1.bias']
        >>> # The wrapper supports assignment, and values are converted to Parameters
        >>> m.params['other'] = torch.randn(3)
        >>> isinstance(m.params['other'], nn.Parameter)
        True
        >>> # A bfloat16 entry becomes a buffer
        >>> m.params['half'] = torch.zeros(3, dtype=torch.bfloat16)
        >>> [name for name, _ in m.named_buffers()]
        ['params.half']

    """

    if TYPE_CHECKING:
        # The comparisons return a TensorDict, not the Self of the
        # TensorDictBase declarations (#3305).
        def __eq__(self, other: object) -> TensorDict: ...  # type: ignore[override]

        def __ne__(self, other: object) -> TensorDict: ...  # type: ignore[override]

        # save, dumps and memmap return a TensorDict, as memmap_like below
        # does (#3320).
        def save(  # type: ignore[override]
            self,
            prefix: str | Path | None = None,
            copy_existing: bool = False,
            *,
            num_threads: int = 0,
            return_early: bool = False,
            share_non_tensor: bool = False,
            robust_key: bool | None = True,
            archive: bool | None = None,
            compression: str | int | None = None,
            atomic: bool = False,
        ) -> TensorDict: ...

        def dumps(  # type: ignore[override]
            self,
            prefix: str | Path | None = None,
            copy_existing: bool = False,
            *,
            num_threads: int = 0,
            return_early: bool = False,
            share_non_tensor: bool = False,
            robust_key: bool | None = True,
            archive: bool | None = None,
            compression: str | int | None = None,
            atomic: bool = False,
        ) -> TensorDict: ...

        def memmap(  # type: ignore[override]
            self,
            prefix: str | Path | None = None,
            copy_existing: bool = False,
            *,
            num_threads: int = 0,
            return_early: bool = False,
            share_non_tensor: bool = False,
            existsok: bool = True,
            robust_key: bool | None = True,
            archive: bool | None = None,
            compression: str | int | None = None,
            atomic: bool = False,
        ) -> TensorDict: ...

    def __init__(
        self,
        parameters: TensorDictBase | dict | None = None,
        *,
        no_convert=False,
        lock: bool = False,
        **kwargs,
    ):
        compiling = is_compiling()
        if compiling:
            # Dynamo does not trace the explicit nn.Module.__init__(self) call,
            # but traces it through super(). TensorCollection.__init__ is
            # skipped because it refuses direct instantiation.
            super(TensorCollection, self).__init__()
        else:
            nn.Module.__init__(self)
        if parameters is None:
            parameters = kwargs
        elif kwargs:
            raise TypeError(
                f"parameters cannot be passed along with extra keyword arguments, but got {kwargs.keys()} extra args."
            )

        _refuse_packed(parameters, "TensorDictParams")
        params = None
        buffers = None
        copied = None
        if isinstance(parameters, dict):
            parameters = TensorDict(parameters)
        elif isinstance(parameters, TensorDictParams):
            params = dict(parameters._parameters)
            buffers = dict(parameters._buffers)
            copied = parameters
            parameters = parameters._param_td.copy().lock_()
            no_convert = "skip"

        self.no_convert = no_convert
        if no_convert != "skip":
            if not no_convert:
                func = _maybe_make_param
            else:
                func = _maybe_make_param_or_buffer
            if no_convert is not False or compiling:
                self._param_td = _apply_leaves(parameters, lambda x: func(x))
            else:
                has_tensorclass = False
                view_memmap = None

                def convert(x):
                    nonlocal has_tensorclass, view_memmap
                    cls = type(x)
                    if cls is not Parameter and cls is not Tensor:
                        if cls is MemoryMappedTensor:
                            if view_memmap is None and _is_plain_float(x):
                                # nn.Parameter rejects a MemoryMappedTensor: use
                                # a plain view of the same storage (#3807), but
                                # not if other float tensors would stay buffers
                                # without the warning below.
                                view_memmap = sum(
                                    map(_is_plain_float, parameters.values(True, True))
                                ) == len([*_plain_float_names(parameters)])
                            if view_memmap and _is_plain_float(x):
                                x = x.as_subclass(Tensor)
                        elif getattr(cls, "_is_tensorclass", False):
                            has_tensorclass |= not cls._is_non_tensor
                    return func(x)

                self._param_td = _apply_leaves(parameters, convert)
                if has_tensorclass:
                    name = next(_plain_float_names(self._param_td), None)
                    if name is not None:
                        warnings.warn(
                            "TensorDictParams keeps the float tensors inside a "
                            f"tensorclass, here {name!r}, as buffers: "
                            "parameters() leaves them out, so an optimizer does "
                            "not train them. Starting with TensorDict 0.18, the "
                            "default will change to making them parameters, as "
                            "in a nested TensorDict. Wrap each tensor in "
                            "nn.Parameter to train it now, or in nn.Buffer to "
                            "keep it a buffer.",
                            FutureWarning,
                            stacklevel=_user_stacklevel(),
                        )
        else:
            self._param_td = parameters

        self._lock_content = lock
        if lock:
            self._param_td.lock_()
        self._reset_params(params=params, buffers=buffers)
        if copied is not None:
            self._copy_leaf_counts(copied)
        self._is_locked = False
        self._get_post_hook = []

    @classmethod
    def _new_unsafe(
        cls,
        parameters: TensorDictBase | dict | None = None,
        *,
        source: TensorDictBase | dict | None = None,
        no_convert=None,
        lock: bool = False,
        params: dict | None = None,
        buffers: dict | None = None,
        **kwargs,
    ):
        # ``source`` is the name that the base code uses for ``parameters``
        if source is not None:
            if parameters is not None:
                raise TypeError(
                    "TensorDictParams._new_unsafe() got both parameters and source."
                )
            parameters = source
        if parameters is None:
            parameters = kwargs

        if isinstance(parameters, dict):
            if no_convert is None:
                # Then _new_unsafe is called from somewhere that doesn't know
                #  that it's a TDParams and we return a TensorDict (eg, torch.gather)
                return TensorDict._new_unsafe(parameters, lock=lock, **kwargs)
            parameters = TensorDict._new_unsafe(parameters, **kwargs)
        if is_compiling():
            return TensorDictParams(parameters, no_convert="skip", lock=lock)
        if isinstance(parameters, TensorDictParams):
            if kwargs:
                raise TypeError(
                    f"parameters cannot be passed along with extra keyword arguments, but got {kwargs.keys()} extra args."
                )
            params = dict(parameters._parameters)
            buffers = dict(parameters._buffers)
            copied = parameters
            parameters = parameters._param_td
            no_convert = "skip"
        else:
            copied = None

        self = TensorDictParams.__new__(cls)
        nn.Module.__init__(self)

        self._param_td = parameters
        self.no_convert = no_convert
        if no_convert != "skip":
            raise RuntimeError("_new_unsafe requires no_convert to be set to 'skip'")
        self._lock_content = lock
        if lock:
            self._param_td.lock_()
        self._reset_params(params=params, buffers=buffers)
        if copied is not None:
            self._copy_leaf_counts(copied)
        self._is_locked = False
        self._get_post_hook = []
        return self

    def register_get_post_hook(self, hook):
        """Registers a hook that is called after each read of a leaf.

        Args:
            hook (Callable): called as ``hook(tensordict_params, value)``
                after each read of a leaf. If it returns a value other than
                ``None``, that value replaces the one read.
        """
        if not callable(hook):
            raise ValueError("Hooks must be callables.")
        self._get_post_hook.append(hook)

    def _apply_get_post_hook(self, val):
        if not _is_tensor_collection(type(val)):
            for hook in self._get_post_hook:
                new_val = hook(self, val)
                if new_val is not None:
                    val = new_val
        return val

    def _copy_leaf_counts(self, other: TensorDictParams) -> None:
        # For a copy that keeps the parameters and buffers of other, in order.
        # A copy that registered its own leaves (_new_unsafe under
        # torch.compile) has its own counts already.
        if self.__dict__.get("_leaf_counts") is None:
            self.__dict__["_leaf_counts"] = other.__dict__.get("_leaf_counts")

    # builtins.set: in the class body, set is TensorDictParams.set
    def _added_names(self) -> builtins.set[str] | None:
        # The names that register_parameter, register_buffer and attribute
        # assignment added since _reset_params registered the leaves. The
        # registries keep insertion order and _reset_params fills them with
        # the leaves first, so these names come after the recorded counts.
        # nn.Module refuses a dotted name: one that is in a registry was put
        # there for a leaf, or by a direct write.
        counts = self.__dict__.get("_leaf_counts", False)
        if counts is False:
            # No record at all: unpickled from a release that kept none.
            counts = self.__dict__["_leaf_counts"] = self._count_leaves()
        if counts is None:
            return None
        n_params, n_buffers = counts
        if len(self._parameters) <= n_params and len(self._buffers) <= n_buffers:
            return None
        # A non-persistent buffer has no key in a state dict, and the load
        # keeps it already: leave it out, so that the load takes the plain path.
        non_persistent = self._non_persistent_buffers_set
        # Assigning a Parameter to a leaf buffer moves its registration
        # to the end of _parameters. Its leaf stays in the tensordict, and
        # the first buffer added afterwards now lies inside the old count.
        added = set()
        for name in islice(self._parameters, n_params, None):
            if "." in name:
                continue
            if n_buffers and name in self._param_td.keys():
                n_buffers -= 1
            else:
                added.add(name)
        added.update(
            name
            for name in islice(self._buffers, n_buffers, None)
            if "." not in name and name not in non_persistent
        )
        return added or None

    def _count_leaves(self) -> tuple[int, int] | None:
        # The counts that _reset_params would record now, if each registry
        # still starts with the names of the leaves, in the order that it
        # gives them. Otherwise a leaf is not registered, or a name among
        # those of the leaves has lost its leaf: there are no counts to tell
        # the names registered later by.
        param_keys = []
        buffer_keys = []
        for key, value in self._param_td.items(True, True):
            if isinstance(key, tuple):
                key = ".".join(key)
            if isinstance(value, nn.Parameter):
                param_keys.append(key)
            else:
                buffer_keys.append(key)
        if (
            list(islice(self._parameters, len(param_keys))) == param_keys
            and list(islice(self._buffers, len(buffer_keys))) == buffer_keys
        ):
            return len(param_keys), len(buffer_keys)
        return None

    def _reset_params(self, params: dict | None = None, buffers: dict | None = None):
        parameters = self._param_td

        self._parameters.clear()
        self._buffers.clear()

        if (params is not None) ^ (buffers is not None):
            raise RuntimeError("both params and buffers must either be None or not.")
        elif params is None:
            param_keys = []
            params = []
            buffer_keys = []
            buffers = []
            for key, value in parameters.items(True, True):
                # flatten key
                if isinstance(key, tuple):
                    key = ".".join(key)
                if isinstance(value, nn.Parameter):
                    param_keys.append(key)
                    params.append(value)
                else:
                    buffer_keys.append(key)
                    buffers.append(value)

            self._parameters.update(dict(_zip_strict(param_keys, params)))
            self._buffers.update(dict(_zip_strict(buffer_keys, buffers)))
            # What is registered from here on comes after the leaves: see
            # _added_names. A plain dict write: setting an attribute of an
            # nn.Module costs more.
            self.__dict__["_leaf_counts"] = (len(self._parameters), len(self._buffers))
        else:
            self._parameters.update(params)
            self._buffers.update(buffers)
            # A copied registry: the caller copies the counts of its source.
            self.__dict__["_leaf_counts"] = None

    @classmethod
    def __torch_function__(
        cls,
        func: Callable,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Callable:
        if kwargs is None:
            kwargs = {}
        if func not in _TDPARAM_HANDLED_FUNCTIONS or not all(
            issubclass(t, (Tensor, ftdim.Tensor, TensorDictBase)) for t in types
        ):
            from torch._ops import HigherOrderOperator

            if isinstance(func, HigherOrderOperator):
                with torch._C.DisableTorchFunctionSubclass():
                    return func(*args, **kwargs)
            return NotImplemented
        return _TDPARAM_HANDLED_FUNCTIONS[func](*args, **kwargs)

    # Override: perf. Through the base front and _set_tuple, a key write is
    # 10-25% slower.
    @_lock_blocked
    @_unlock_and_set
    def __setitem__(  # type: ignore[misc]
        self,
        index: IndexType,
        value: Any,
    ) -> None: ...

    # Not @_lock_blocked: _unlock_and_set makes its check.
    @_unlock_and_set
    def set(
        self,
        key: NestedKey,
        item: CompatibleType,
        inplace: bool = False,
        *,
        non_blocking: bool = False,
    ) -> TensorDictBase: ...

    # Override: the base runs with _param_td unlocked, so that a lock=True
    # content takes nested entries, and the parameters are registered again
    # afterwards, since the base writes nested entries into the nested
    # tensordicts directly.
    @_lock_blocked
    def update(
        self,
        input_dict_or_td: Mapping[Any, Any] | TensorDictBase | None = None,
        clone: bool = False,
        inplace: bool = False,
        *,
        non_blocking: bool = False,
        keys_to_update: Sequence[NestedKey] | None = None,
        is_leaf: Callable[[Type], bool] | None = None,
        update_batch_size: bool = False,
        **kwargs,
    ) -> TensorDictBase:
        # inplace first: an update that is not in place reads no lock flag
        if inplace and self._is_locked and self._param_td.is_locked:
            # The content is part of the locked graph and cannot be unlocked:
            # write in place through it, as a locked TensorDict does. The
            # entries stay the same tensors, so they need no new registration.
            TensorDictBase.update(
                self,
                input_dict_or_td,
                clone=clone,
                inplace=inplace,
                keys_to_update=keys_to_update,
                non_blocking=non_blocking,
                is_leaf=is_leaf,
                update_batch_size=update_batch_size,
                **kwargs,
            )
            return self
        # Not ``with self._param_td.unlock_()``: Dynamo cannot enter a
        # tensordict passed into the compiled region as a context manager.
        relock = self._param_td.is_locked
        self._param_td.unlock_()
        try:
            TensorDictBase.update(
                self,
                input_dict_or_td,
                clone=clone,
                inplace=inplace,
                keys_to_update=keys_to_update,
                non_blocking=non_blocking,
                is_leaf=is_leaf,
                update_batch_size=update_batch_size,
                **kwargs,
            )
            self._reset_params()
        finally:
            if relock:
                self._param_td.lock_()
        return self

    @_lock_blocked
    @_unlock_and_set
    def pop(self, key: NestedKey, default: Any = NO_DEFAULT) -> CompatibleType: ...

    # Override: the base would read the entry through the get hooks and write
    # the hooked value.
    @_lock_blocked
    @_unlock_and_set
    def rename_key_(
        self, old_key: NestedKey, new_key: NestedKey, safe: bool = False
    ) -> TensorDictBase: ...

    def map(
        self,
        fn: Callable,
        dim: int = 0,
        num_workers: int | None = None,
        chunksize: int | None = None,
        num_chunks: int | None = None,
        pool: mp.Pool = None,
        generator: torch.Generator | None = None,
        max_tasks_per_child: int | None = None,
        worker_threads: int = 1,
        mp_start_method: str | None = None,
        *,
        out: TensorCollection | None = None,
        index_with_generator: bool = False,
        pbar: bool = False,
    ):
        raise RuntimeError(
            "Cannot call map on a TensorDictParams object. Convert it "
            "to a detached tensordict first (through ``tensordict.data`` or ``tensordict.to_tensordict()``) and call "
            "map in a second time."
        )

    @_unlock_and_set(inplace=True)
    def apply(
        self,
        fn: Callable,
        *others: TensorDictBase,
        batch_size: Sequence[int] | None = None,
        device: torch.device | None = NO_DEFAULT,
        names: Sequence[str] | None = NO_DEFAULT,
        inplace: bool = False,
        default: Any = NO_DEFAULT,
        filter_empty: bool | None = None,
        propagate_lock: bool = False,
        call_on_nested: bool = False,
        is_leaf: Callable[[type], bool] | None = None,
        out: TensorDictBase | None = None,
        **constructor_kwargs,
    ) -> TensorDictBase | None: ...

    @_unlock_and_set(inplace=True)
    def named_apply(
        self,
        fn: Callable,
        *others: TensorDictBase,
        nested_keys: bool = False,
        batch_size: Sequence[int] | None = None,
        device: torch.device | None = NO_DEFAULT,
        names: Sequence[str] | None = NO_DEFAULT,
        inplace: bool = False,
        default: Any = NO_DEFAULT,
        filter_empty: bool | None = None,
        propagate_lock: bool = False,
        call_on_nested: bool = False,
        is_leaf: Callable[[type], bool] | None = None,
        out: TensorDictBase | None = None,
        **constructor_kwargs,
    ) -> TensorDictBase | None: ...

    @_unlock_and_set(inplace=True)
    def _apply_nest(*args, **kwargs): ...

    @_fallback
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
    ) -> None: ...

    @_fallback
    def _multithread_rebuild(
        self,
        *,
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
    ) -> None: ...

    @_get_post_hook
    @_fallback
    def get(self, key: NestedKey, *args, **kwargs) -> CompatibleType: ...

    @_get_post_hook
    @_fallback
    def __getitem__(
        self, index: IndexType
    ) -> Self | Tensor | TensorCollection | Any: ...

    @_fallback
    def _set_device(self, device: torch.device) -> Self: ...  # type: ignore[misc]

    @_fallback
    def _set_names(self, names: Sequence[str] | None) -> None: ...

    @_fallback
    def auto_device_(self) -> Self: ...

    __getitems__ = __getitem__

    def to(self, *args, **kwargs) -> TensorDictBase:
        params = self._param_td.to(*args, **kwargs)
        if params is self._param_td:
            return self
        return self._from_converted(params)

    def cpu(self, **kwargs):
        params = self._param_td.cpu(**kwargs)
        if params is self._param_td:
            return self
        return self._from_converted(params)

    def cuda(self, device: int | str | torch.device | None = None, **kwargs):
        params = self._param_td.cuda(device=device, **kwargs)
        if params is self._param_td:
            return self
        return self._from_converted(params)

    def _from_converted(self, params: TensorDictBase) -> TensorDictParams:
        # Wraps what to(), cpu() or cuda() returned for self._param_td, keeping
        # the parameters and buffers of self and its no_convert.
        params = _apply_leaves(params, _wrap_like, self._param_td)
        out = TensorDictParams(params, no_convert="skip")
        out.no_convert = self.no_convert
        return out

    def _clone(self, recurse: bool = True) -> TensorDictBase:
        """Clones the TensorDictParams.

        .. warning::
            The effect of this call is different from a regular torch.Tensor.clone call
            in that it will create a TensorDictParams instance with a new copy of the
            parameters and buffers __detached__ from the current graph. For a
            regular clone (ie, cloning leaf parameters onto a new tensor that
            is part of the graph), simply call::

                params.apply(torch.clone)

        .. note::
            If a parameter is duplicated in the tree, ``clone`` will preserve this
            identity (ie, parameter tying is preserved).

        See :meth:`tensordict.TensorDictBase.clone` for more info on the clone
        method.

        """
        if not recurse:
            out = TensorDictParams._new_unsafe(
                self._param_td._clone(False),
                no_convert="skip",
                params=dict(self._parameters),
                buffers=dict(self._buffers),
            )
            out._copy_leaf_counts(self)
            return out

        memo = {}

        def _clone(tensor, memo=memo):
            result = memo.get(tensor)
            if result is not None:
                return result

            if isinstance(tensor, nn.Parameter):
                result = nn.Parameter(
                    tensor.data.clone(), requires_grad=tensor.requires_grad
                )
            else:
                result = Buffer(tensor.data.clone())
            memo[tensor] = result
            return result

        return TensorDictParams(self._param_td.apply(_clone), no_convert="skip")

    # Override: TensorDict._chunk is faster than the generic split
    @_fallback
    def _chunk(self, chunks: int, dim: int) -> tuple[TensorDictBase, ...]: ...

    # Override: the base would read the entries through the get hooks.
    @_fallback
    def _unbind(self, dim: int) -> tuple[TensorDictBase, ...]: ...

    @classmethod
    def from_dict(cls, *args, **kwargs):
        td = TensorDict.from_dict(*args, **kwargs)
        return TensorDictParams(td)

    @_fallback
    def to_tensordict(self, *, retain_none: bool | None = None): ...

    @_fallback
    def to_h5(
        self,
        filename,
        **kwargs,
    ): ...

    @_fallback
    def to_zarr(
        self,
        filename,
        *,
        allow_pickle: bool | None = None,
        **kwargs,
    ): ...

    def __hash__(self):
        return hash((id(self), id(self.__dict__.get("_param_td"))))

    @_fallback
    def _compare(self, other, op, reflected_op, default): ...

    def __getattr__(self, item: str) -> Any:
        if not item.startswith("_"):
            try:
                return getattr(self.__dict__["_param_td"], item)
            except AttributeError:
                try:
                    return super().__getattr__(item)
                except AttributeError as e:
                    # During some state-dict loads, we may encounter cases where pytorch does a getattr
                    #  with the module name
                    if item in self.keys():
                        # None converts as False does, but does not warn: the
                        # constructor of self has.
                        out = TensorDictParams(self[item], no_convert=None)
                        if out.__dict__["no_convert"] is None:
                            # not setattr: an entry can have this name
                            out.__dict__["no_convert"] = False
                        return out
                    raise e
        else:
            return super().__getattr__(item)

    @_fallback
    def _change_batch_size(self, *args, **kwargs): ...

    @_fallback
    def _erase_names(self, *args, **kwargs): ...

    @_get_post_hook
    @_fallback
    def _get_str(self, *args, **kwargs): ...

    @_get_post_hook
    @_fallback
    def _get_tuple(self, *args, **kwargs): ...

    @_get_post_hook
    @_fallback
    def _get_at_str(self, key, idx, default, **kwargs): ...

    # Override: the get hooks run on the indexed value, as get_at reads it;
    # the base would run them on the whole entry.
    @_get_post_hook
    @_fallback
    def _get_at_tuple(self, key, idx, default, **kwargs): ...

    @_fallback
    def _add_batch_dim(self, *args, **kwargs): ...

    @_fallback
    def _convert_to_tensordict(self, *args, **kwargs): ...

    @_fallback
    def _get_names_idx(self, *args, **kwargs): ...

    @_fallback
    def _index_tensordict(self, *args, **kwargs): ...

    @_fallback
    def _remove_batch_dim(self, *args, **kwargs): ...

    @_fallback
    def _maybe_remove_batch_dim(self, *args, **kwargs): ...

    @_fallback
    def _has_names(self, *args, **kwargs): ...

    @_unlock_and_set
    def _rename_subtds(self, *args, **kwargs): ...

    @_unlock_and_set
    def _set_at_str(self, *args, **kwargs): ...

    @_fallback
    def _set_at_tuple(self, *args, **kwargs): ...

    @_unlock_and_set
    def _set_str(self, *args, **kwargs): ...

    @_unlock_and_set
    def _set_tuple(self, *args, **kwargs): ...

    @_unlock_and_set
    def _create_nested_str(self, *args, **kwargs): ...

    @_fallback_property
    def batch_size(self) -> torch.Size: ...

    # Override: the base would read the entries through the get hooks.
    @_fallback
    def contiguous(self, *args, **kwargs): ...

    # Override: perf, the base front and a _del hook take 13% longer.
    @_lock_blocked
    @_unlock_and_set
    def del_(self, *args, **kwargs): ...

    # Override: forwards to _param_td so that results keep their nn.Parameters.
    @_fallback
    def _detach_(self): ...

    @_fallback_property
    def device(self): ...

    @_fallback
    def entry_class(self, *args, **kwargs): ...

    # Override: forwards to _param_td.
    @_fallback
    def is_contiguous(self, *args, **kwargs): ...

    @_fallback
    def keys(self, *args, **kwargs): ...

    # Override: the base fills a clone in place, which a leaf parameter refuses.
    @_fallback
    def masked_fill(self, *args, **kwargs): ...

    @_fallback
    def _masked_fill_(self, mask, value): ...

    def memmap_(
        self,
        prefix: str | Path | None = None,
        copy_existing: bool = False,
        num_threads: int = 0,
        *,
        return_early: bool = False,
        share_non_tensor: bool = False,
        existsok: bool = True,
        robust_key: bool | None = True,
        atomic: bool = False,
    ) -> TensorDictBase:
        raise RuntimeError(
            "Cannot build a memmap TensorDict in-place. Use memmap or memmap_like instead."
        )

    _memmap_ = TensorDict._memmap_

    @_fallback_property
    def names(self): ...

    # Override: forwards to _param_td; in-place pinning would replace the parameters.
    def pin_memory(self, *args, **kwargs):
        if kwargs.get("inplace", False):
            raise RuntimeError(
                f"Cannot pin_memory in-place with {type(self).__name__}."
            )
        return _fallback(self.pin_memory)(self, *args, **kwargs)

    @_unlock_and_set
    def _select(self, *args, **kwargs): ...

    # Override: renames in _param_td. The result is a TensorDict, as for select and
    # exclude: building a TensorDictParams, an nn.Module, does not compile.
    @_fallback
    def _rename_keys(self, pairs, *, strict, prune_root):
        """Renames the keys of a copy of _param_td."""

    # Override: shares the parameters of _param_td in place.
    @_fallback
    def _share_memory_(self): ...

    # Override: setting the flag does not lock the parameters.
    @TensorDictBase.is_locked.setter
    def is_locked(self, value):
        self._is_locked = bool(value)

    # Override: the flag lives on _param_td.
    @_fallback_property
    def is_shared(self) -> bool: ...

    # Override: the flag lives on _param_td.
    @_fallback_property
    def is_memmap(self) -> bool: ...

    # Override: the flag lives on _param_td.
    @property
    def _is_shared(self) -> bool:
        return self._param_td._is_shared

    # Override: the flag lives on _param_td.
    @property
    def _is_memmap(self) -> bool:
        return self._param_td._is_memmap

    @_fallback_property
    def shape(self) -> torch.Size: ...

    # Override: locks _param_td only if it is not locked already.
    def _propagate_lock(self, _lock_parents_weakrefs=None, *, is_compiling):
        """Registers the parent tensordict that handles the lock."""
        if not is_compiling:
            self._erase_late_cache()
        self._is_locked = True
        if not is_compiling:
            if _lock_parents_weakrefs is None:
                _lock_parents_weakrefs = []
            # Extend one list in place, as _propagate_lock_dense does: of two
            # threads that lock two parents of self, each keeps the parents
            # that the other adds
            d = self.__dict__
            existing = d.get("__lock_parents_weakrefs")
            if existing is None:
                existing = d.setdefault("__lock_parents_weakrefs", [])
                if existing is None:
                    # a None stored by an unpickled state, as the getter reads it
                    existing = d["__lock_parents_weakrefs"] = []
            existing += _lock_parents_weakrefs
            _lock_parents_weakrefs.append(weakref.ref(self))
        # we don't want to double-lock the _param_td attrbute which is locked by default
        if not self._param_td.is_locked:
            self._param_td._propagate_lock(
                _lock_parents_weakrefs, is_compiling=is_compiling
            )

    # Override: unlocks _param_td only if the parameters' lock is not kept.
    @_erase_cache_first
    def _propagate_unlock(self):
        # if we end up here, we can clear the graph associated with this td
        self._is_locked = False

        if not self._lock_content:
            return self._param_td._propagate_unlock()
        return []

    # Override: mirrors _propagate_unlock, which skips a kept content lock.
    def _unlock_dry_run(self, unlocked: dict, checked: list) -> bool:
        if type(self)._propagate_unlock is not TensorDictParams._propagate_unlock:
            return False
        if self._lock_content:
            return True
        param_td = self._param_td
        if _is_tensorclass(type(param_td)):
            # Nested fields refer to the backing TensorDict as their lock parent.
            param_td = param_td._tensordict
        checked.append(param_td)
        if id(param_td) in unlocked:
            return True
        unlocked[id(param_td)] = param_td
        return param_td._unlock_dry_run(unlocked, checked)

    @property
    def data(self) -> Self:
        return self._param_td._data()

    @property
    def grad(self):
        return self._param_td._grad()

    @_unlock_and_set(inplace=True)
    def flatten_keys(
        self,
        separator: str = KEY_SEPARATOR,
        inplace: bool = False,
        is_leaf: Callable[[Type], bool] | None = None,
    ) -> TensorDictBase: ...

    @_unlock_and_set(inplace=True)
    def unflatten_keys(
        self, separator: str = KEY_SEPARATOR, inplace: bool = False
    ) -> TensorDictBase: ...

    @_unlock_and_set(inplace=True)
    def _exclude(
        self, *keys: NestedKey, inplace: bool = False, set_shared: bool = True
    ) -> TensorDictBase: ...

    @_carry_over
    def from_dict_instance(
        self,
        input_dict,
        *,
        auto_batch_size: bool | None = None,
        batch_size=None,
        device=None,
        batch_dims=None,
        names=None,
    ): ...

    @_fallback
    def _transpose(self, dim0, dim1): ...

    @_fallback
    def _where(
        self,
        condition: Tensor,
        other: Tensor | TensorDictBase,
        *,
        out: TensorDictBase | None = None,
        pad: int | bool = None,
        update_batch_size: bool = False,
    ): ...

    @_fallback
    def _permute(
        self,
        *dims_list: int,
        dims: list[int] | None = None,
    ) -> TensorDictBase: ...

    @_fallback
    def _squeeze(self, dim: int | None = None) -> TensorDictBase: ...

    @_fallback
    def _unsqueeze(self, dim: int) -> TensorDictBase: ...

    @_fallback
    def _cast_reduction(self, **kwargs): ...

    # Override: the base reads the entries through the get hooks for a dim.
    @_fallback
    def all(self, dim: int | None = None) -> bool | TensorDictBase: ...

    # Override: as all.
    @_fallback
    def any(self, dim: int | None = None) -> bool | TensorDictBase: ...

    @_fallback
    def _expand(self, shape, names): ...

    def masked_select(self, mask: Tensor, *, inplace: bool = False) -> Self:
        if inplace:
            # the masked leaves would no longer be registered parameters
            raise NotImplementedError(
                "masked_select(inplace=True) is not supported on "
                "TensorDictParams; use inplace=False."
            )
        return self._param_td.masked_select(mask)

    @_fallback
    def memmap_like(  # type: ignore[override]
        self,
        prefix: str | Path | None = None,
        copy_existing: bool = False,
        *,
        existsok: bool = True,
        num_threads: int = 0,
        return_early: bool = False,
        share_non_tensor: bool = False,
        robust_key: bool | None = True,
        archive: bool | None = None,
    ) -> TensorDict: ...

    # Override: with inplace=True, the base would rewrite the leaves read
    # through the get hooks.
    @_fallback
    def reshape(self, *args, **kwargs): ...

    # Override: as reshape.
    @_fallback
    def repeat_interleave(
        self,
        repeats: torch.Tensor | int,
        dim: int | None = None,
        *,
        output_size: int | None = None,
        inplace: bool = False,
    ): ...

    @_fallback
    def _repeat(self, *repeats: int): ...

    @_fallback
    def _split(self, split_sizes, dim): ...

    @_fallback
    def _to_module(
        self,
        module,
        *,
        inplace: bool = False,
        return_swap: bool = True,
        swap_dest=None,
        memo=None,
        use_state_dict: bool = False,
        non_blocking: bool = False,
        preserve_module_state: bool = True,
    ): ...

    @_fallback
    def _view(self, *args, **kwargs): ...

    @_unlock_and_set
    def create_nested(self, key): ...

    # Override: the wrapped tensordict creates every level of the path, also for
    # a lazy stack that holds this instance (#4123)
    def _create_nested_tuple(self, key):
        self.create_nested(key)

    def __repr__(self):
        return f"TensorDictParams(params={self._param_td})"

    def values(
        self,
        include_nested: bool = False,
        leaves_only: bool = False,
        is_leaf: Callable[[Type], bool] | None = None,
        *,
        sort: bool = False,
    ) -> Iterator[CompatibleType]:
        if leaves_only and is_leaf not in _DEFAULT_TRAVERSAL:
            for _, v in self._leaves_from_keys(include_nested, is_leaf, sort):
                yield v
            return
        if is_leaf is None:
            is_leaf = _default_is_leaf
        # a field of a tensorclass can hide the method, and can hold a callable
        td = self._param_td
        if callable(getattr(type(td), "values", None)):
            values = td.values
        else:
            values = _td_method(td, "values")
        for v in values(include_nested, leaves_only, sort=sort):
            if not is_leaf(type(v)):
                yield v
                continue
            yield self._apply_get_post_hook(v)

    def _leaves_from_keys(self, include_nested, is_leaf, sort):
        # The leaves that keys() lists for is_leaf, with their values. The keys
        # view only recurses into tensor collections, while the fast path of
        # TensorDict.items calls items() on any value that is_leaf rejects, and
        # raises for a tensor.
        param_td = self._param_td
        for key in param_td.keys(include_nested, True, is_leaf=is_leaf, sort=sort):
            if isinstance(key, str):
                val = param_td._get_str(key, NO_DEFAULT)
            else:
                val = param_td._get_tuple(key, NO_DEFAULT)
            yield key, self._apply_get_post_hook(val)

    def state_dict(self, destination=None, prefix="", keep_vars=False, flatten=True):
        # flatten must be True by default to comply with module's state-dict API
        # since we want all params to be visible at root
        return self._param_td.state_dict(
            destination=destination,
            prefix=prefix,
            keep_vars=keep_vars,
            flatten=flatten,
        )

    def load_state_dict(
        self,
        state_dict: OrderedDict[str, Any],
        strict=True,
        assign=False,
        from_flatten=None,
    ) -> Self:
        """Loads a state dict into the parameters and buffers, and returns ``self``.

        Takes the state dicts that :meth:`~tensordict.TensorDictBase.load_state_dict`
        takes. A call that raises because of the keys or the shapes of the
        state dict changes nothing if ``assign=True``.

        Args:
            state_dict (OrderedDict): the state dict to load.
            strict (bool, optional): if ``True``, a state dict whose keys are
                not those of the tensordict raises a ``RuntimeError``. If
                ``False``, the entries that the state dict does not have are
                kept, and its other keys are ignored (they raise a
                ``RuntimeError`` if the parameters are locked). Defaults to
                ``True``.
            assign (bool, optional): if ``False``, the values are copied in
                place into the parameters and buffers. If ``True``, the
                tensors of the state dict replace them, with their dtype and
                device (but on the device of the tensordict, if it has one),
                as in :meth:`torch.nn.Module.load_state_dict`. A tensor that
                replaces a parameter becomes a parameter with the same
                ``requires_grad``. A number, a tensor to broadcast, or an
                integer tensor for a parameter that requires grad cannot be
                the entry itself: it is copied into a new tensor with the
                shape and the dtype of the entry. The entries are always
                replaced, so build an optimizer after the call: one built
                before keeps the old parameters, even with
                :func:`torch.__future__.set_swap_module_params_on_conversion`.
                The entries share the memory of the tensors of the state dict:
                training after loading a memory-mapped checkpoint writes into
                its files, which ``assign=False`` leaves alone. Defaults to
                ``False``.
            from_flatten (bool, optional): see
                :meth:`~tensordict.TensorDictBase.load_state_dict`.

        Returns:
            ``self``.

        Examples:
            >>> import torch
            >>> from tensordict import TensorDict
            >>> from tensordict.nn import TensorDictParams
            >>> params = TensorDictParams(TensorDict(w=torch.zeros(2)))
            >>> weight = torch.ones(2, dtype=torch.float64)
            >>> _ = params.load_state_dict({"w": weight}, assign=True)
            >>> params["w"]
            Parameter containing:
            tensor([1., 1.], dtype=torch.float64, requires_grad=True)
        """
        _metadata = getattr(state_dict, "_metadata", None)
        has_non_tensor = False
        if not assign and from_flatten is not False and _metadata is not None:
            # A loop, not any(): every load that has _metadata runs it.
            for meta in _metadata.values():
                if isinstance(meta, dict) and "_non_tensor" in meta:
                    has_non_tensor = True
                    break
        if has_non_tensor and _flat_state_dict_keys(
            state_dict, _metadata
        ) == _flat_keys(self._param_td):
            # A flat state dict with the keys of the parameters, non-tensor
            # entries included, which only its _metadata holds:
            # TensorDict.load_state_dict reads it as it is (#3534). Load into a
            # copy without values first, to raise before anything is written,
            # then into a tensordict of the parameters and of the non-tensor
            # entries themselves (#3540). The keys match, so strict has nothing
            # left to check, but a tensorclass would refuse its own string field
            # when the state dict holds it as an entry of a tensordict.
            empty = self.data._fast_apply(
                lambda x: torch.empty_like(x, device="meta"), propagate_lock=True
            )
            cast(TensorDictBase, empty).load_state_dict(
                state_dict, strict=False, from_flatten=from_flatten
            )
            data = cast(
                TensorDictBase,
                self._param_td._fast_apply(
                    _data_and_non_tensor,
                    is_leaf=_is_leaf_nontensor,
                    propagate_lock=True,
                ),
            )
            # The parameters keep their batch sizes: the load gives those of the
            # state dict to data, and so to the non-tensor entries.
            entries: list[tuple[Any, torch.Size]] = [
                (value, value.batch_size)
                for value in data.values(True, True, is_leaf=_is_leaf_nontensor)
                if _is_non_tensor(type(value))
            ]
            data.load_state_dict(
                _fit_shared_values(state_dict, _metadata, data),
                strict=False,
                from_flatten=from_flatten,
            )
            for value, batch_size in entries:
                value.batch_size = batch_size
            return self

        state_dict_tensors = {}
        state_dict = dict(state_dict)
        for k, v in list(state_dict.items()):
            if isinstance(v, torch.Tensor):
                del state_dict[k]
                state_dict_tensors[k] = v
        state_dict_tensors = dict(
            TensorDict(state_dict_tensors, []).unflatten_keys(".")
        )
        state_dict.update(state_dict_tensors)
        state_dict = collections.OrderedDict(state_dict)
        if _metadata is not None:
            state_dict._metadata = _metadata
        if assign:
            self._assign_state_dict(state_dict, strict, from_flatten)
            return self
        # load_state_dict returns the copy of the parameters that it loads.
        data = self.data.load_state_dict(
            state_dict, strict=strict, assign=assign, from_flatten=from_flatten
        )
        _write_back_files(self._param_td, data, "load_state_dict")
        return self

    def _assign_state_dict(self, state_dict, strict, from_flatten):
        # Raise what assign=False raises before anything is written: load into
        # a copy without values.
        # _fast_apply() returns a tensordict here, though its hint allows None.
        empty = self.data._fast_apply(
            lambda x: torch.empty_like(x, device="meta"), propagate_lock=True
        )
        cast(TensorDictBase, empty).load_state_dict(
            state_dict, strict=strict, from_flatten=from_flatten
        )
        # Load into a tensordict of the entries, which reads every form of state
        # dict. It has no device, so that the tensors stay as they are. The keys
        # were checked above, and strict would refuse a nested tensordict that
        # assign=False takes, now that it is a dict.
        data = cast(TensorDictBase, self.data._fast_apply(lambda x: x, device=None))
        entries: dict[NestedKey, Any] = dict(data.items(True, True))
        # A list, which keeps the tensors, and so their ids, alive.
        values: list[Any] = []
        data.load_state_dict(
            _read_state_dict(state_dict, values),
            strict=False,
            assign=True,
            from_flatten=from_flatten,
        )
        loaded: dict[NestedKey, Any] = dict(data.items(True, True))
        ids = {id(value) for value in values}
        leaves = self._leaves_without_hooks(self._param_td, [])
        assigned = {}
        for name, key in self._leaf_keys().items():
            dest = entries[key]
            val = loaded.get(key, dest)
            if val is dest:
                continue
            is_tensor = id(val) in ids
            if not (
                is_tensor
                and val.shape == dest.shape
                and (
                    not leaves[name].requires_grad
                    or (val.is_floating_point() or val.is_complex())
                    and not val.is_inference()
                )
            ):
                # A number, a tensor to broadcast, or one that can't require
                # grad: copy it into a new tensor like the entry. A number has no
                # device of its own, but an entry on meta could not hold it.
                device = val.device if is_tensor or dest.is_meta else dest.device
                val = torch.empty_like(dest, device=device).copy_(val.detach())
            if isinstance(leaves[name], nn.Parameter) and not isinstance(
                val, nn.Parameter
            ):
                # Here, and not in the loop that writes: it can raise.
                val = _new_parameter(val, requires_grad=leaves[name].requires_grad)
            assigned[name] = val
        if assigned:
            # Not through self: a subclass can override the method with torch's
            # signature, without assign_only.
            TensorDictParams._load_from_state_dict(
                self, assigned, "", {}, strict, [], [], [], assign_only=True
            )

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
        *,
        assign_only=False,
    ):
        # assign_only: only replace the leaves that state_dict names, whether
        # they are registered or not, for load_state_dict(assign=True), which
        # has checked the values.
        # Override: the leaves are registered under dotted names ("0.weight"),
        # which the base reads as submodules: it reports them as unexpected
        # keys, and its assign=True path cannot set them.
        # As in the base, None entries are not part of the state.
        names = {**self._parameters, **self._buffers}
        if assign_only:
            names = self._leaves_without_hooks(self._param_td, [])
        local_state = {name: dest for name, dest in names.items() if dest is not None}
        keys = None
        # The names that register_parameter and register_buffer added.
        # state_dict() writes the leaves only: it has no key for these entries,
        # unless a leaf has their name. They load as any other entry when the
        # state dict has no value under the prefix (as in 0.15.4), and when
        # there is no leaf: the state dict then has no key to tell it by.
        # entries: the ones that assign=True keeps. It drops them when there
        # is no leaf, unless it assigns one of them.
        registered = entries = added_names = self._added_names()
        if registered:
            if not any(True for _ in self._param_td.keys(True, True)):
                registered = entries = None
            elif not any(
                val is not None and key.startswith(prefix)
                for key, val in state_dict.items()
            ):
                registered = None
        # The keys of non-persistent buffers that are not leaves, where the
        # leaf lookup below would raise: the base reports them as unexpected.
        unexpected = set()
        # Where the base rejects an entry, keep the previous behaviour: None
        # reads as a missing key, and a number or a tensor of another shape
        # is written in place (broadcast, or _InplaceWriteError).
        for name, dest in names.items():
            val = state_dict.get(prefix + name, dest)
            if dest is None:
                # The base reports a value as an unexpected key.
                if val is not None or prefix + name not in state_dict:
                    continue
            elif isinstance(val, Tensor) and val.shape == dest.shape:
                continue
            if keys is None:
                keys = self._leaf_keys()
                # data is a TensorDict, though the property's hint says Self
                data = cast(TensorDictBase, self.data)
                state_dict = dict(state_dict)
            if val is None:
                del state_dict[prefix + name]
            elif name not in keys and name in self._non_persistent_buffers_set:
                # The base reports it as an unexpected key.
                unexpected.add(prefix + name)
                continue
            else:
                data.set(keys[name], val, inplace=True)
                state_dict[prefix + name] = dest
        # The tensordicts above the assigned leaves, by path.
        nodes = {}
        if assign_only or (
            local_metadata.get("assign_to_params_buffers", False)
            and not torch.__future__.get_swap_module_params_on_conversion()
        ):
            local_metadata = {**local_metadata, "assign_to_params_buffers": False}
            if keys is None:
                keys = self._leaf_keys()
                state_dict = dict(state_dict)
            # The TensorDictParams on the path of each leaf register it again.
            owners = {self}
            # Whether to register the leaves again: once the loop ends, and
            # also when an entry raises after another one was assigned.
            register = False
            try:
                for name, dest in local_state.items():
                    val = state_dict.get(prefix + name)
                    if val is None or val is dest:
                        continue
                    if name not in keys and name in self._non_persistent_buffers_set:
                        unexpected.add(prefix + name)
                        continue
                    if name not in keys and added_names and name in added_names:
                        # Not a leaf: assign it as nn.Module does, and keep
                        # the names that it keeps.
                        if isinstance(dest, nn.Parameter):
                            if isinstance(val, nn.Parameter):
                                val.requires_grad_(dest.requires_grad)
                            else:
                                val = nn.Parameter(
                                    val, requires_grad=dest.requires_grad
                                )
                        setattr(self, name, val)
                        state_dict[prefix + name] = val
                        entries = added_names
                        continue
                    key = _unravel_key_to_tuple(keys[name])
                    path = key[:-1]
                    parent = nodes.get(path)
                    if parent is None:
                        parent = _node_at(self, path, nodes, owners)
                    if isinstance(parent, TensorDictParams):
                        parent = parent._param_td
                    # Cast before wrapping: the cast of a Parameter is a plain
                    # tensor, which would be registered as a buffer. Detach it so
                    # that it is a leaf, and keep its type and requires_grad as a
                    # load from the same device does.
                    if parent.device is not None and val.device != parent.device:
                        is_param = isinstance(val, nn.Parameter)
                        requires_grad = val.requires_grad
                        val = val.detach().to(parent.device)
                        if is_param:
                            val = nn.Parameter(val, requires_grad=requires_grad)
                        else:
                            val.requires_grad_(requires_grad)
                    if isinstance(dest, nn.Parameter):
                        if isinstance(val, nn.Parameter):
                            val.requires_grad_(dest.requires_grad)
                        else:
                            val = nn.Parameter(val, requires_grad=dest.requires_grad)
                    # The base's copy_ of a tensor into itself is a no-op.
                    state_dict[prefix + name] = val
                    parent._set_str(
                        key[-1],
                        val,
                        inplace=False,
                        # The shapes match: only a device may need a cast.
                        validated=val.device == dest.device,
                        ignore_lock=True,
                        non_blocking=False,
                    )
                    register = True
                register = True
            finally:
                if register:
                    for owner in owners:
                        # _reset_params only registers the leaves of _param_td: keep
                        # the None entries, the non-persistent buffers that are not
                        # leaves, and the registered names that are not leaves.
                        kept = owner._non_persistent_buffers_set
                        added = entries if owner is self else owner._added_names()
                        if added:
                            kept = kept | added
                        if kept:
                            kept = kept.difference(
                                keys if owner is self else owner._leaf_keys()
                            )
                        if added:
                            params = {
                                k: v
                                for k, v in owner._parameters.items()
                                if v is None or (k in added and k in kept)
                            }
                        else:
                            params = {
                                k: v for k, v in owner._parameters.items() if v is None
                            }
                        buffers = {
                            k: v
                            for k, v in owner._buffers.items()
                            if v is None or k in kept
                        }
                        owner._reset_params()
                        owner._parameters.update(params)
                        owner._buffers.update(buffers)
                    # A locked tensordict caches some of its reads, such as detach(),
                    # its view under vmap and the list of its leaves: erase them in
                    # the tensordicts above an assigned leaf, and in the locked
                    # tensordicts that hold those.
                    for td in nodes.values():
                        while True:
                            # Most of them are TensorDicts, which need neither check.
                            plain = type(td) is TensorDict
                            if not plain and not isinstance(td, TensorDictBase):
                                # A tensorclass: the cache is in the tensordict it
                                # wraps.
                                td = td._tensordict
                            # An empty cache is left alone: a tensordict below another
                            # one lists the same parents again, and setting an attribute
                            # of a TensorDictParams, an nn.Module, costs more than the
                            # check.
                            if td._cache is not None:
                                td._erase_cache()
                            if td.is_locked:
                                for ref in td._lock_parents_weakrefs:
                                    holder = ref()
                                    if holder is not None and holder._cache is not None:
                                        holder._erase_cache()
                            if plain or not isinstance(td, TensorDictParams):
                                break
                            td = td._param_td
        if assign_only:
            return
        n = len(unexpected_keys)
        n_missing = len(missing_keys)
        n_errors = len(error_msgs)
        # The base now copies each entry into the (assigned) leaf, and reports
        # missing and unexpected keys.
        nn.Module._load_from_state_dict(
            self,
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        if (
            len(error_msgs) > n_errors
            and torch.__future__.get_swap_module_params_on_conversion()
            and self._param_td.is_locked
        ):
            # The base swaps the content of each leaf with the loaded tensor,
            # which torch refuses while something else refers to the leaf, as
            # the cached view under vmap of a locked tensordict does. Erase the
            # caches that the lock reaches, load the refused entries once more
            # without the pre-hooks, which ran already, and drop the refusals
            # that the second load does not repeat. All else stays as the first
            # load left it.
            head = f'While swapping the parameter named "{prefix}'
            refused = [
                i
                for i in range(n_errors, len(error_msgs))
                if error_msgs[i].startswith(head)
                and (
                    "Expected use_count of t1" in error_msgs[i]
                    or "It is not possible to get the gradient edge" in error_msgs[i]
                )
            ]
            if refused:
                _erase_locked_caches(self)
                # A message belongs to the key that starts it in torch's text.
                # If no key or more than one key starts a message, load every
                # entry again.
                leads = {
                    f'{head}{name}", whose dimensions in the model are ': key
                    for name in local_state
                    if (key := prefix + name) in state_dict
                }
                sizes = {len(lead) for lead in leads}
                # With assign=False, torch's own module_load copied each entry
                # of the leaf's shape into the leaf before torch refused the
                # swap, and a value that shares storage with a leaf may have
                # changed since: load the leaf into itself, a no-op copy. A
                # leaf or value whose module_load is not torch's own (a tensor
                # subclass) may load otherwise: load every entry again, as
                # main does, since a later leaf that shares storage with it
                # was written after it.
                copied = not local_metadata.get("assign_to_params_buffers", False)
                retry = {}
                for i in refused:
                    msg = error_msgs[i]
                    found = [leads[msg[:n]] for n in sizes if msg[:n] in leads]
                    if len(found) != 1:
                        retry = state_dict
                        break
                    key = found[0]
                    val = state_dict[key]
                    dest = local_state[key[len(prefix) :]]
                    plain = (
                        isinstance(val, Tensor)
                        and type(dest).module_load is Tensor.module_load
                        and not torch.overrides.has_torch_function_variadic(dest, val)
                    )
                    if copied and plain and val.shape == dest.shape:
                        val = dest
                    elif copied or not plain:
                        # a module_load of a tensor subclass may write into
                        # the leaf whatever assign says
                        retry = state_dict
                        break
                    retry[key] = val
                again = []
                hooks = self._load_state_dict_pre_hooks
                saved = hooks.copy()
                hooks.clear()
                try:
                    nn.Module._load_from_state_dict(
                        self, retry, prefix, local_metadata, strict, [], [], again
                    )
                finally:
                    hooks.update(saved)
                # A refusal and its repeat share their text up to the first '", '.
                again = {msg.split('", ', 1)[0] for msg in again}
                for i in reversed(refused):
                    if error_msgs[i].split('", ', 1)[0] not in again:
                        del error_msgs[i]
        unexpected_keys[n:] = [
            key
            for key in unexpected_keys[n:]
            if key in unexpected or key[len(prefix) :] not in local_state
        ]
        if registered and len(missing_keys) > n_missing:
            # A registered name that is not a leaf has no key to miss.
            param_td = self._param_td
            missing_keys[n_missing:] = [
                key
                for key in missing_keys[n_missing:]
                if (name := key[len(prefix) :]) not in registered
                or (
                    (leaf := param_td._get_str(name, None)) is not None
                    and _default_is_leaf(type(leaf))
                )
            ]

    def _leaf_keys(self) -> dict[str, NestedKey]:
        # Maps each registered name to the key of its leaf in _param_td.
        return {
            ".".join(key) if isinstance(key, tuple) else key: key
            for key in self._param_td.keys(True, True)
        }

    @staticmethod
    def _leaves_without_hooks(param_td, nested: list) -> dict:
        # The leaves of param_td by dotted name, as items(True, True) gives
        # them, read without the get_post_hooks of the nested TensorDictParams:
        # each one is entered through its _param_td, and appended to nested.
        leaves = {}
        stack = [("", param_td)]
        while stack:
            prefix, td = stack.pop()
            for key, val in td.items():
                if isinstance(val, TensorDictParams):
                    nested.append(val)
                    val = val._param_td
                if _default_is_leaf(type(val)):
                    leaves[prefix + key] = val
                else:
                    stack.append((f"{prefix}{key}.", val))
        return leaves

    def _kept_registrations(self, leaves: dict, params: dict, buffers: dict) -> bool:
        # True when nn.Module._apply kept each parameter of params and each
        # buffer of buffers, or gave a buffer whose .data can be set, so that
        # _apply replaces none of them, and each name of params and buffers
        # that leaves has registers that leaf.
        for name, val in params.items():
            if self._parameters[name] is not val:
                return False
        for name, val in buffers.items():
            new = self._buffers[name]
            if val is not None and not (
                new is val or torch._has_compatible_shallow_copy_type(val, new)
            ):
                return False
        return all(
            leaves[name] is val
            for name, val in (*params.items(), *buffers.items())
            if name in leaves
        )

    @staticmethod
    def _registers_leaves_only(
        leaves: dict, params: dict, buffers: dict, none_buffers: bool = False
    ) -> bool:
        # True when each name of params and buffers registers the leaf of
        # leaves with that name or, with none_buffers, is a None buffer whose
        # name no leaf has. _reset_params registers the leaves only (#3547).
        for name, val in (*params.items(), *buffers.items()):
            if name in leaves:
                if val is not leaves[name]:
                    return False
            elif not (none_buffers and val is None and name in buffers):
                return False
        return True

    def items(
        self,
        include_nested: bool = False,
        leaves_only: bool = False,
        is_leaf: Callable[[Type], bool] | None = None,
        *,
        sort: bool = False,
    ) -> Iterator[CompatibleType]:
        if leaves_only and is_leaf not in _DEFAULT_TRAVERSAL:
            yield from self._leaves_from_keys(include_nested, is_leaf, sort)
            return
        if is_leaf is None:
            is_leaf = _default_is_leaf
        for k, v in self._param_td.items(include_nested, leaves_only, sort=sort):
            if not is_leaf(type(v)):
                yield k, v
                continue
            yield k, self._apply_get_post_hook(v)

    @_apply_on_data
    def zero_(self) -> Self: ...

    @_apply_on_data
    def fill_(self, key: NestedKey, value: float | bool) -> Self: ...

    @_apply_on_data_and_non_tensor
    def set_at_(
        self,
        key: NestedKey,
        value: CompatibleType,
        index: IndexType,
        *,
        non_blocking: bool = False,
    ) -> Self: ...

    @_apply_on_data_and_non_tensor
    def set_(
        self,
        key: NestedKey,
        item: CompatibleType,
        *,
        non_blocking: bool = False,
    ) -> Self: ...

    @_apply_on_data
    def _stack_onto_(
        self,
        list_item: list[CompatibleType],
        dim: int,
    ) -> Self: ...

    @_apply_on_data
    def _stack_onto_at_(
        self,
        list_item: list[CompatibleType],
        dim: int,
        idx: IndexType,
    ) -> Self: ...

    @_apply_on_data_and_non_tensor
    def update_(
        self,
        input_dict_or_td: dict[str, CompatibleType] | T | None = None,
        clone: bool = False,
        *,
        non_blocking: bool = False,
        keys_to_update: Sequence[NestedKey] | None = None,
        **kwargs,
    ) -> T: ...

    @_apply_on_data_and_non_tensor
    def update_at_(
        self,
        input_dict_or_td: dict[str, CompatibleType] | T,
        idx: IndexType,
        clone: bool = False,
        *,
        non_blocking: bool = False,
        keys_to_update: Sequence[NestedKey] | None = None,
    ) -> T: ...

    @_apply_on_data
    def apply_(self, fn: Callable, *others, **kwargs) -> Self: ...

    def _erase_apply_caches(self):
        self._param_td._erase_cache()
        # A locked tensordict caches reads such as detach() and dtype: erase
        # them here and in the locked tensordicts that hold self (#3591).
        if self._cache is not None:
            self._erase_cache()
        if self.is_locked:
            for ref in self._lock_parents_weakrefs:
                holder = ref()
                if holder is not None and holder._cache is not None:
                    holder._erase_cache()

    def _apply(self, fn, recurse=True):
        self._erase_apply_caches()
        param_td = self._param_td
        self._param_td = param_td.copy()
        # Keep a list of buffers to update .data only
        bufs = dict(self._buffers)
        params = dict(self._parameters)
        out: TensorDictBase = super()._apply(fn, recurse=recurse)
        replaced = {}
        skip_none = None
        for key, val in bufs.items():
            if val is None:
                if skip_none is None:
                    # register_buffer(name, None): nn.Module._apply skips it
                    # too. Only if no other registration can be lost below:
                    # they are all leaves, or the conversion kept them all.
                    nested = []
                    leaves = self._leaves_without_hooks(param_td, nested)
                    skip_none = (
                        self._registers_leaves_only(
                            leaves, params, bufs, none_buffers=True
                        )
                        # #3772: or nothing is replaced and registered again
                        or self._kept_registrations(leaves, params, bufs)
                    ) and all(
                        sub._registers_leaves_only(
                            sub._leaves_without_hooks(sub._param_td, []),
                            sub._parameters,
                            sub._buffers,
                        )
                        for sub in nested
                    )
                if skip_none:
                    continue
            new = self._buffers[key]
            if new is not val and not torch._has_compatible_shallow_copy_type(val, new):
                # .data cannot be set across these tensor types (meta and
                # to_empty): keep the new buffer.
                replaced[key] = new
                continue
            val.data = new.data
            self._buffers[key] = val
        # nn.Module._apply replaces a parameter with a new one when the tensor
        # types are incompatible (meta), or with
        # overwrite_module_params_on_conversion: put it into _param_td too.
        for key, val in params.items():
            new = self._parameters[key]
            if new is not val:
                replaced[key] = new
        if replaced:
            keys = self._leaf_keys()
            # As in _load_from_state_dict: the TensorDictParams on the path of
            # each leaf register it again.
            owners = {self}
            for key, new in replaced.items():
                if key not in keys:
                    # a registration that no leaf has any more (a leaf deleted
                    # or renamed after registration): nothing to write back
                    continue
                *path, last = _unravel_key_to_tuple(keys[key])
                parent = self
                for part in path:
                    parent = parent._get_str(part, NO_DEFAULT)
                    if isinstance(parent, TensorDictParams):
                        owners.add(parent)
                if isinstance(parent, TensorDictParams):
                    parent = parent._param_td
                # validated: the device of the tensordict is updated below.
                parent._set_str(
                    last,
                    new,
                    inplace=False,
                    validated=True,
                    ignore_lock=True,
                    non_blocking=False,
                )
            # _reset_params registers the leaves only: keep the None buffers of self
            none_buffers = {k: v for k, v in self._buffers.items() if v is None}
            for owner in owners:
                owner._reset_params()
            self._buffers.update(none_buffers)
        # Check device and shape
        cbs = out._check_batch_size(raise_exception=False)
        if not cbs:
            out.auto_batch_size_()
        cd = out._check_device(raise_exception=False)
        if not cd:
            out.auto_device_()
        if param_td.is_locked:
            # copy() above does not carry the lock: without it, module.to(...)
            # or .double() would let the nested tensordicts take new keys.
            self._param_td.lock_()
        # A read in another thread while the parameters were swapped may have
        # cached the old ones: erase the caches again.
        self._erase_apply_caches()
        return out


_TDPARAM_HANDLED_FUNCTIONS = copy(TD_HANDLED_FUNCTIONS)


def _implements_for_tdparam(torch_function: Callable) -> Callable[[Callable], Callable]:
    """Register a torch function override for TensorDictParams."""

    @functools.wraps(torch_function)
    def decorator(func: Callable) -> Callable:
        _TDPARAM_HANDLED_FUNCTIONS[torch_function] = func
        return func

    return decorator


@_implements_for_tdparam(torch.empty_like)
def _empty_like(td: TensorDictBase, *args, **kwargs) -> TensorDictBase:
    return td.apply(
        lambda x: torch.empty_like(x, *args, **kwargs),
        device=kwargs.pop("device", NO_DEFAULT),
    )


_register_tensor_class(TensorDictParams)
