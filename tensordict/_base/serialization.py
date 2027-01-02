# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""TensorDict's own storage formats: memory-mapping, saving, loading, consolidation and state dicts of :class:`~tensordict.TensorDictBase`.

The methods live on a mixin that ``tensordict.base`` imports before it
defines ``TensorDictBase``, so this module imports the helpers it needs from
``tensordict.base`` without needing the class itself. A method that uses
``TensorDictBase`` at run time imports it locally. The comment above the
mixin imports in ``tensordict/base.py`` gives the other rules.
"""

from __future__ import annotations

import bisect
import collections
import concurrent.futures
import contextvars
import itertools
import json
import os.path
import shutil
import sys
import tempfile
import warnings
import weakref
from concurrent.futures import wait
from copy import copy
from pathlib import Path
from typing import Any, Iterator, OrderedDict, TYPE_CHECKING

import torch
from tensordict._archive import (
    _ArchivePath,
    _make_archive_like,
    _save_as_archive,
    _td_method,
    is_memmap_archive,
    TENSORDICT_ARCHIVE_SUFFIX,
)
from tensordict._base.unsupported import _NoShapeOps
from tensordict._nestedkey import NestedKey
from tensordict._td_memmap import (
    _class_id,
    _complete_save,
    _finish_threaded_save,
    _LOAD_COMPLETED_SAVE,
    _memmap_top_level,
)
from tensordict.base import (
    _default_is_leaf,
    _get_state_dict_metadata,
    _is_leaf_nontensor,
    _is_packed,
    _is_tensor_collection,
    _load_metadata,
    _NESTED_TENSORS_AS_LISTS_NONTENSOR,
    _raise_on_exclusive_keys,
    _refuse_packed,
    _sync_cuda_transfer,
    _unflatten_state_dict,
    is_compiling,
    is_dynamo_compiling,
    is_tensor_collection,
    NO_DEFAULT,
    Self,
)
from tensordict.memmap import _raise_if_jagged, MemoryMappedTensor
from tensordict.utils import (
    _disable_compile,
    _DTYPE_TO_STR_DTYPE,
    _encode_key_for_filesystem,
    _get_robust_key_setting_with_warning,
    _get_shared_executor,
    _is_non_tensor,
    _is_safe_legacy_key,
    _is_tensorclass,
    _is_unbatched,
    _pass_through_cls,
    _prefix_last_key,
    _rebuild_njt_from_njt,
    _unravel_key_to_tuple,
    _user_stacklevel,
    _zip_strict,
    TensorDictFuture,
    unravel_key,
)
from torch._utils import _get_available_device_type, _get_device_module

if TYPE_CHECKING:
    from tensordict.base import TensorDictBase


def _is_saved_tensorclass(prefix: Path) -> bool:
    """Returns True if the ``meta.json`` in ``prefix`` is that of a tensorclass."""
    import tensordict

    if not (prefix / "meta.json").exists():
        return False
    type_name = _load_metadata(prefix).get("_type")
    return any(
        str(cls) == type_name and _is_tensorclass(cls)
        for cls in tensordict.base._ACCEPTED_CLASSES
    )


# The classes of the lazy views, which unsqueeze, permute and other shape
# operations returned in tensordict 0.3 to 0.16, and the "_type" of their saves.
_SAVED_VIEW_NAMES = frozenset(
    f"_{op}TensorDict"
    for op in (
        "CustomOp",
        "Unsqueezed",
        "Squeezed",
        "Viewed",
        "Transposed",
        "Permuted",
    )
)
_SAVED_VIEW_TYPES = frozenset(
    f"<class 'tensordict._lazy.{name}'>" for name in _SAVED_VIEW_NAMES
)

# Only shape operations run: the operation is read from a file.
_SAVED_VIEW_KWARGS = {
    "squeeze": {"dim"},
    "unsqueeze": {"dim"},
    "view": {"size"},
    "transpose": {"dim0", "dim1"},
    "permute": {"dims"},
}


# The load_memmap that runs, as [whether it warned about a lazy view], so that it
# warns once: a lazy stack holds a view of each member. A pickle warns at each view.
_SAVED_VIEW_LOAD: contextvars.ContextVar[list[bool] | None] = contextvars.ContextVar(
    "_SAVED_VIEW_LOAD", default=None
)


_VALUES_LAYOUTS = (
    torch.jagged,
    torch.sparse_csr,
    torch.sparse_csc,
    torch.sparse_bsr,
    torch.sparse_bsc,
)


def _storages(td) -> Iterator[int]:
    """Yields the address of the storage of each tensor leaf of ``td`` that has one.

    It walks into the members of lazy stacks, whose ``values()`` are stacked copies.
    """
    from tensordict._lazy import LazyStackedTensorDict

    if isinstance(td, LazyStackedTensorDict):
        for member in td.tensordicts:
            yield from _storages(member)
        return
    for value in td.values():
        if is_tensor_collection(value):
            yield from _storages(value)
        elif isinstance(value, torch.Tensor):
            # sparse and jagged tensors have no storage of their own, but their values do
            if value.layout is torch.sparse_coo:
                value = value._values()
            elif value.layout in _VALUES_LAYOUTS:
                value = value.values()
            elif value.layout is not torch.strided:
                # nothing to compare, such as mkldnn
                continue
            try:
                yield value.untyped_storage().data_ptr()
            except RuntimeError:
                # a wrapper subclass (MaskedTensor, TwoTensor) has no storage
                continue


def _shares_storage(result, source) -> bool:
    """Whether every tensor leaf of ``result`` is in the storage of a leaf of ``source``."""
    storages = set(_storages(source))
    return all(storage in storages for storage in _storages(result))


class _SavedView:
    """Loads the save or the pickle of a lazy view as the shape operation applied to its source.

    ``tensordict._lazy`` gives the names of the removed view classes, which
    pickles name, to this class.
    """

    @staticmethod
    def _with_views(source) -> tuple[TensorDictBase, bool]:
        """Returns ``source`` as a tensordict with shape operations, and whether writes to it still reach ``source``."""
        from tensordict._lazy import LazyStackedTensorDict
        from tensordict._td import _SubTensorDict

        if isinstance(source, LazyStackedTensorDict):
            members = [_SavedView._with_views(td) for td in source.tensordicts]
            if all(td is old for (td, _), old in zip(members, source.tensordicts)):
                return source, True
            result = source._new_lazy_unsafe(
                *(td for td, _ in members),
                stack_dim=source.stack_dim,
                stack_dim_name=source._td_dim_name,
            )
            if source.is_locked:
                result.lock_()
            return result, all(reaches for _, reaches in members)
        if isinstance(source, _SubTensorDict):
            parent, reaches = _SavedView._with_views(source._source)
            result = parent[source.idx]
            # an index that is not basic copies
            return result, reaches and _shares_storage(result, parent)
        if isinstance(source, _NoShapeOps):
            return source.to_tensordict(), False
        return source, True

    @staticmethod
    def _apply_at_read(source, view, what: str, err: Exception) -> TensorDictBase:
        """Applies the op that ``view`` failed to apply to ``source`` as the lazy view did: to each entry, at its read."""

        def error(get, *args):
            try:
                return view(get(*args))[2], None
            except Exception as err:
                return None, err

        # an op that fails without entries is invalid for the tensordict
        if error(source.select)[1] is not None:
            raise err
        # the lazy view read the stacked entries of a lazy stack, which it
        # cannot regroup for some leaves (MaskedTensor), and then applied the op
        try:
            dense = source.to_tensordict()
        except Exception:
            dense = source
        if set(dense.keys(True, True)) != set(source.keys(True, True)):
            dense = source
        if dense is not source:
            result, _ = error(lambda: dense)
            if result is not None:
                return result
        for key in source.keys(True, True):
            # the lazy view read the entry as a dense stack, then applied the op
            _, cause = error(lambda k: source.select(k).to_tensordict(), key)
            if cause is not None:
                raise RuntimeError(
                    f"This {what} holds a lazy view of a {type(source).__name__}, "
                    f"which TensorDict 0.17 removed. torch cannot apply the view to "
                    f"the entry {key!r}. Load the {what} with TensorDict 0.16 and "
                    f"save the entries that you need, or the source of the view (its "
                    f"_source attribute)."
                ) from cause
        raise err

    @staticmethod
    def _apply(
        source: TensorDictBase, op: str, op_kwargs: dict, what: str
    ) -> TensorDictBase:
        source_type = type(source).__name__
        locked = source.is_locked

        def view(td):
            td, reaches = _SavedView._with_views(td)
            if op == "view":
                # copies the leaves of a permuted source, which torch.Tensor.view rejects
                return td, reaches, td.reshape(op_kwargs["size"])
            return td, reaches, getattr(td, op)(**op_kwargs)

        try:
            source, reaches, result = view(source)
        except Exception as err:
            result = _SavedView._apply_at_read(source, view, what, err)
            reaches = False
        # the lazy view had the lock of its source, which an index or a copy drops
        if locked and not result.is_locked:
            result.lock_()
        load = _SAVED_VIEW_LOAD.get()
        if not (reaches and _shares_storage(result, source)) and not (load and load[0]):
            if load is not None:
                load[0] = True
            warnings.warn(
                f"This {what} holds a lazy view of a {source_type}, which TensorDict "
                f"0.17 removed. It loads as a copy in memory, so writes to it do not "
                f"reach the {source_type}.",
                UserWarning,
                stacklevel=_user_stacklevel(),
            )
        return result

    def __setstate__(self, state: dict) -> None:
        result = self._apply(
            state["_source"], state["custom_op"], state["custom_op_kwargs"], "pickle"
        )
        # self becomes the result, as if the result had been pickled
        self.__class__ = type(result)  # ty: ignore[invalid-assignment]
        self.__setstate__(result.__getstate__())

    @staticmethod
    def _load_memmap(
        prefix: Path, metadata: dict, device=None, out=None, **kwargs
    ) -> Any:
        from tensordict._td import TensorDict

        op = metadata["custom_op"]
        op_kwargs = metadata["custom_op_kwargs"]
        if (
            not isinstance(op, str)
            or op not in _SAVED_VIEW_KWARGS
            or not isinstance(op_kwargs, dict)
            or (set(op_kwargs) != _SAVED_VIEW_KWARGS[op])
            and not (op == "squeeze" and not op_kwargs)
            or any(
                not isinstance(value, list)
                or any(type(dim) is not int for dim in value)
                if key in ("size", "dims")
                else type(value) is not int
                for key, value in op_kwargs.items()
            )
        ):
            raise ValueError(
                "Invalid saved view operation in custom_op or custom_op_kwargs."
            )
        if out is not None and out.device is not None:
            device = out.device
        source = TensorDict.load_memmap(
            prefix / "_source", device=device, non_blocking=True, **kwargs
        )
        result = _SavedView._apply(source, op, op_kwargs, "save")
        if out is None:
            return result
        # as TensorDict._load_memmap: out keeps its identity, not its leaves
        for key in set(out.keys()).difference(result.keys()):
            out.del_(key)
        for key, value in result.items():
            out._set_str(key, value, inplace=False, validated=False)
        return out


# Windows cannot rename a directory that holds open (memory-mapped) files.
_IS_WINDOWS = sys.platform == "win32"
# torch.from_file writes a zero at the first byte of a file that it grows,
# except on macOS and Windows (#3697). Only on Linux, where the fix was
# tested, does consolidate() grow the file before torch maps it.
_IS_LINUX = sys.platform.startswith("linux")


def _memmap_atomically(prefix: Path | None, write, *, existsok: bool):
    """Calls ``write`` on a new sibling directory of ``prefix``, then moves it to ``prefix``.

    ``write(path)`` writes the tensordict to ``path`` and returns the result.
    An existing directory at ``prefix`` is replaced only once the new one is
    complete, and the result is rebased onto the files at ``prefix``.
    """
    if _IS_WINDOWS:
        raise NotImplementedError("atomic=True is not supported on Windows.")
    if prefix is None:
        raise ValueError("atomic=True needs a prefix to write the directory to.")
    prefix = Path(prefix)
    # Follow a symlink, so that the directory it points to is replaced.
    target = prefix.resolve()
    if target.exists():
        if not target.is_dir():
            raise NotADirectoryError(f"{prefix} exists and is not a directory.")
        if any(target.iterdir()):
            if not existsok:
                raise RuntimeError(f"{prefix} is not empty and existsok=False.")
            if not (target / "meta.json").exists():
                # Do not delete a directory that is not a saved tensordict.
                raise RuntimeError(
                    f"Refusing to replace {prefix} with atomic=True: it is not "
                    f"empty and holds no saved tensordict (no meta.json)."
                )
    target.parent.mkdir(parents=True, exist_ok=True)
    # A sibling is on the same file system, so a rename moves it into place.
    work = Path(tempfile.mkdtemp(prefix=".tdtmp-", dir=target.parent))
    new, old = work / "new", work / "old"
    try:
        new.mkdir()
        result = write(new)
        if target.exists():
            shutil.copymode(target, new)
            os.rename(target, old)
            try:
                os.rename(new, target)
            except BaseException:
                os.rename(old, target)
                raise
        else:
            os.rename(new, target)
    finally:
        # Keep the old directory if it could not be moved back.
        if target.exists() or not old.exists():
            shutil.rmtree(work, ignore_errors=True)
    _rebase_memmap_paths(result, new, prefix)
    return result


def _rebase_memmap_paths(data, old: Path, new: Path) -> None:
    """Points the files and directories of ``data`` under ``old`` to the same paths under ``new``."""
    from tensordict._lazy import LazyStackedTensorDict
    from tensordict._td import TensorDict
    from tensordict.base import _unwrap
    from tensordict.tensorclass import NonTensorDataBase, NonTensorStack

    def rebase(path):
        if path is not None and Path(path).is_relative_to(old):
            return new / Path(path).relative_to(old)
        return path

    nodes = [data]
    while nodes:
        node = nodes.pop()
        if isinstance(node, MemoryMappedTensor):
            filename = node._filename
            if filename is not None and Path(filename).is_relative_to(old):
                node._filename = str(new.absolute() / Path(filename).relative_to(old))
            continue
        if not is_tensor_collection(node):
            continue
        # Non-tensor leaves write their meta.json back to these paths.
        if isinstance(node, NonTensorDataBase) and node._metadata:
            if "memmap_prefix" in node._metadata:
                node._metadata["memmap_prefix"] = rebase(
                    node._metadata["memmap_prefix"]
                )
        elif isinstance(node, NonTensorStack) and "_path_to_memmap" in node.__dict__:
            node.__dict__["_path_to_memmap"] = rebase(node.__dict__["_path_to_memmap"])
        node = _unwrap(node)
        if isinstance(node, LazyStackedTensorDict):
            nodes.extend(node.tensordicts)
        elif isinstance(node, TensorDict) or _is_packed(type(node)):
            node._memmap_prefix = rebase(node._memmap_prefix)
            nodes.extend(node._tensordict.values())


# How the check of memmap_ walks a type, memoized per type with the
# _memmap_ it was computed from, so that a class whose _memmap_ changes is
# looked at again (#3896). The kinds from _WALK_ENTRIES on are containers.
# The types of kind _WALK_STOP that have no _memmap_ or are tensors, whose
# kind cannot change, are kept in a set instead, so the walk skips these
# entries at once.
_MEMMAP_WALK_KIND: dict[type, tuple[int, object]] = {}
_MEMMAP_WALK_LEAVES: set[type] = set()
# TensorDict and LazyStackedTensorDict themselves, set at import: the walk
# gives them their kind without the memo, so a _memmap_ assigned to these two
# classes after import is not seen.
_WALK_EXACT_TD: type | None = None
_WALK_EXACT_LAZY: type | None = None
(
    _WALK_STOP,
    _WALK_REFUSED,
    _WALK_ENTRIES,
    _WALK_MEMBERS,
    _WALK_TENSORDICT,
    _WALK_SOURCE,
) = range(6)


def _memmap_walk_kind(cls: type) -> int:
    """Returns how ``memmap_`` checks an entry of type ``cls`` before it writes (#3896).

    A ``TensorDictParams``, which refuses an in-place memmap, gives
    ``_WALK_REFUSED``. A container whose in-place ``_memmap_`` maps its
    entries gives where these entries are. Other types, and classes that
    define their own ``_memmap_``, are not walked.
    """
    # Imported here: these modules import this one.
    from tensordict._lazy import LazyStackedTensorDict
    from tensordict._td import TensorDict
    from tensordict.nn.params import TensorDictParams
    from tensordict.tensorclass import _memmap_ as _tensorclass_memmap_
    from tensordict.typedtensordict import TypedTensorDict

    if issubclass(cls, torch.Tensor):
        kind = _WALK_STOP
    elif issubclass(cls, TensorDictParams) and cls._memmap_ is TensorDict._memmap_:
        kind = _WALK_REFUSED
    elif issubclass(cls, TensorDict) and cls._memmap_ is TensorDict._memmap_:
        kind = _WALK_ENTRIES
    elif _is_packed(cls):
        kind = _WALK_ENTRIES
    elif (
        issubclass(cls, LazyStackedTensorDict)
        and cls._memmap_ is LazyStackedTensorDict._memmap_
    ):
        kind = _WALK_MEMBERS
    elif issubclass(cls, TypedTensorDict) and cls._memmap_ is TypedTensorDict._memmap_:
        kind = _WALK_SOURCE
    elif _is_tensorclass(cls) and cls._memmap_ is _tensorclass_memmap_:
        kind = _WALK_TENSORDICT
    else:
        kind = _WALK_STOP
    try:
        memmap_impl = cls._memmap_
    except AttributeError:  # a tensor, or another type with no _memmap_
        memmap_impl = None
    # Not in both: the walk can have queued more entries of this type before it
    # was in the set, and reads the _memmap_ of a type that is in the dict
    if kind == _WALK_STOP and (memmap_impl is None or issubclass(cls, torch.Tensor)):
        _MEMMAP_WALK_LEAVES.add(cls)
    else:
        _MEMMAP_WALK_KIND[cls] = (kind, memmap_impl)
    return kind


def _seed_memmap_walk_kinds() -> None:
    """Memoizes the built-in types, so that ``memmap_`` checks them with no call."""
    from tensordict._lazy import LazyStackedTensorDict
    from tensordict._td import TensorDict
    from tensordict._unbatched import UnbatchedTensor
    from tensordict.nn.params import TensorDictParams
    from tensordict.persistent import PersistentTensorDict
    from tensordict.store import LazyStackedTensorDictStore, TensorDictStore
    from tensordict.tensorclass import MetaData, NonTensorData, NonTensorStack
    from tensordict.typedtensordict import TypedTensorDict

    global _WALK_EXACT_TD, _WALK_EXACT_LAZY
    _WALK_EXACT_TD = TensorDict
    _WALK_EXACT_LAZY = LazyStackedTensorDict
    for cls in (
        torch.Tensor,
        torch.nn.Parameter,
        MemoryMappedTensor,
        UnbatchedTensor,
        TensorDict,
        LazyStackedTensorDict,
        NonTensorData,
        MetaData,
        NonTensorStack,
        TensorDictParams,
        TypedTensorDict,
        PersistentTensorDict,
        TensorDictStore,
        LazyStackedTensorDictStore,
    ):
        _memmap_walk_kind(cls)


def _memmap_raises_before_writing(td) -> bool:
    """Whether ``td._memmap_(inplace=True)`` raises before it writes a file.

    A tensordict in shared memory, or with an ``UnbatchedTensor`` entry,
    raises its own error first: :meth:`memmap_` keeps it.
    """
    from tensordict._td import TensorDict
    from tensordict.typedtensordict import TypedTensorDict

    while isinstance(td, TypedTensorDict):
        td = td._source
    if not isinstance(td, TensorDict) or type(td)._memmap_ is not TensorDict._memmap_:
        return False
    return td._is_shared or any(_is_unbatched(value) for value in td.values())


def _memmap_like_stand_in(key: NestedKey, x: torch.Tensor) -> torch.Tensor:
    """Returns a leaf that ``memmap_like`` can pass to ``_memmap_(like=True)`` without copying values."""
    _raise_if_jagged(x, key)
    if x.is_nested:
        # A nested tensor has no ``shape`` to expand to. ``_memmap_(like=True)``
        # reads only its nested sizes and dtype, so the leaf itself works as a
        # stand-in. Dropping the MemoryMappedTensor subclass makes
        # ``MemoryMappedTensor.from_tensor`` allocate a new file instead of
        # reusing an existing memory-mapped one.
        return x.as_subclass(torch.Tensor)
    return torch.empty((), device=x.device, dtype=x.dtype).expand(x.shape)


def _members(td) -> list:
    """Returns the tensordicts that hold the entries of ``td``: the members of a lazy stack, at any depth, or ``td``.

    The keys of ``td`` are the keys that every member has, in the order of
    the first one, and the class of an entry of the first member tells a leaf
    from a level, as in ``keys(include_nested=True)``. Unlike
    ``LazyStackedTensorDict.entry_class`` and nested key iteration, which get
    the entries of the members (#3203), the keys and ``entry_class`` of a
    member read no data from a file.
    """
    from tensordict._lazy import LazyStackedTensorDict
    from tensordict.base import _unwrap

    td = _unwrap(td)
    if isinstance(td, LazyStackedTensorDict):
        return [member for sub in td.tensordicts for member in _members(sub)]
    return [td]


def _writes_state_dict_metadata(td, key: tuple[str, ...]) -> bool:
    """Returns ``False`` for a non-tensor field of a tensorclass, which ``state_dict`` stores in the ``_metadata`` of the tensorclass."""
    parent = td.get(key[:-1]) if len(key) > 1 else td
    return not (
        _is_tensorclass(type(parent))
        and _is_non_tensor(_members(parent)[0].entry_class(key[-1]))
    )


def _valueless_level_metadata(td, key: tuple[str, ...]) -> dict | None:
    """Returns the ``_metadata`` entry that ``state_dict`` writes for the level ``key`` of ``td`` (``()`` for ``td``), or ``None`` if the level holds a tensor or non-tensor data."""
    level = td.get(key) if key else td
    if _is_non_tensor(type(level)):
        return None
    for _ in level.keys(True, True, is_leaf=_is_leaf_nontensor):
        return None
    return level.state_dict(flatten=False)._metadata[""]


def _flat_state_dict_entries(td, key: str):
    """Yields the nested key of ``key`` and of each entry below it, with ``True`` for a leaf.

    The entries below ``key`` come in the order of ``keys(include_nested=True)``.
    No value is read.
    """
    members = _members(td)
    cls = members[0].entry_class(key)
    yield (key,), _default_is_leaf(cls)
    if _default_is_leaf(cls) or _is_non_tensor(cls):
        return
    yield from _nested_state_dict_entries(members, key, ())


def _nested_state_dict_entries(members: list, key: str, prefix: tuple[str, ...]):
    # The entries below key of the tensordicts members: their shared keys,
    # each after the entries below it, as keys(include_nested=True) lists them
    from tensordict._td import TensorDict

    members = [sub for td in members for sub in _members(td._get_str(key, NO_DEFAULT))]
    prefix = prefix + (key,)
    first = members[0]
    if len(members) == 1 and type(first) is TensorDict:
        # Faster than a call to entry_class() per entry
        classes = ((subkey, type(value)) for subkey, value in first._tensordict.items())
    else:
        keys = first.keys()
        if len(members) > 1:
            shared = set(keys).intersection(*(td.keys() for td in members[1:]))
            keys = [subkey for subkey in keys if subkey in shared]
        classes = ((subkey, first.entry_class(subkey)) for subkey in keys)
    for subkey, cls in classes:
        if cls is torch.Tensor:
            yield prefix + (subkey,), True
            continue
        if _is_tensor_collection(cls) and not _pass_through_cls(cls):
            yield from _nested_state_dict_entries(members, subkey, prefix)
        yield prefix + (subkey,), _default_is_leaf(cls)


def _check_flat_state_dict_keys(td, prefix: str) -> None:
    """Raises a ``KeyError`` if two entries of ``td`` get the same key in a flat state dict.

    The flat key of an entry starts with its first key, followed by ``"."``
    or nothing, so the entries of two first keys can only collide if one
    starts with the other followed by ``"."``. Only the entries of such keys
    are compared. A ``""`` key is the other case: when ``prefix`` does not
    end with ``"."``, a ``""`` level gets the ``_metadata`` key of ``td``.
    The check reads keys and entry classes only, no values: it lists the
    entries of a lazy stack from its members (see :func:`_members`), so that
    a lazy stack of files reads no data (#3204).
    """
    # iter() skips the len() of the key view, which is slow
    keys = sorted(iter(td.keys()))
    root_collides = keys[:1] == [""] and not prefix.endswith(".")
    # If a key starts with another key followed by ".", the key after that
    # one in sorted order starts with it too. This test runs in C, so the
    # dotted keys that collide with nothing, as in
    # TensorDict(module.state_dict()), cost little.
    if not root_collides and not any(map(str.startswith, keys[1:], keys)):
        return
    key_set = set(keys)
    involved = set()
    for key in keys:
        i = key.find(".")
        while i >= 0:
            if key[:i] in key_set:
                involved.update((key[:i], key))
            i = key.find(".", i + 1)
    if root_collides:
        involved.add("")
    if not involved:
        return
    seen_leaves = {}
    # A "" key gets the _metadata key of td itself, written under the key ()
    seen_nodes = {prefix: ()} if root_collides else {}
    entries = (
        entry
        for top in td.keys()
        if top in involved and _writes_state_dict_metadata(td, (top,))
        for entry in _flat_state_dict_entries(td, top)
    )
    # As in state_dict, the leaves are the entries that are not tensor
    # collections; the other entries are levels with a _metadata key.
    for key, is_leaf in entries:
        seen = seen_leaves if is_leaf else seen_nodes
        flat_key = prefix + ".".join(key)
        other = seen.setdefault(flat_key, key)
        if other is key:
            continue
        if seen is seen_nodes:
            if not _writes_state_dict_metadata(td, key):
                continue
            if other and not _writes_state_dict_metadata(td, other):
                seen[flat_key] = key
                continue
            # Two levels without values and with the same metadata write the
            # same flat state dict (#3331)
            metadata = _valueless_level_metadata(td, other)
            if metadata is not None and metadata == _valueless_level_metadata(td, key):
                continue
        conflicts = [k[0] if len(k) == 1 else k for k in (other, key)]
        raise KeyError(
            f"Flattening keys in tensordict causes keys {conflicts} to collide "
            f"in the flat state dict key {flat_key!r}. Use state_dict(flatten=False) "
            "to keep them apart."
        )


def _build_non_tensor_stack(
    values: list, ndim: int, device: torch.device | None
) -> TensorDictBase:
    """The ``NonTensorStack`` with ``ndim`` batch dims whose ``tolist()`` is ``values``."""
    from tensordict.tensorclass import (
        _from_shared_nontensor,
        _SHARED_VALUE_TYPES,
        NonTensorData,
        NonTensorStack,
    )

    if ndim > 1:
        members = [_build_non_tensor_stack(item, ndim - 1, device) for item in values]
    else:
        members = [
            NonTensorData(
                # a stack that was shared and then unlocked lists wrappers
                data=_from_shared_nontensor(item)
                if isinstance(item, _SHARED_VALUE_TYPES)
                else item,
                device=device,
            )
            for item in values
        ]
    return NonTensorStack(*members)


def _load_non_tensor_stack(
    td: TensorDictBase, key: str, metadata: dict[str, Any], assign: bool
) -> None:
    """Writes the ``NonTensorStack`` that ``state_dict`` stored as ``metadata`` under ``key`` of ``td``, for ``load_state_dict``."""
    stack = _build_non_tensor_stack(
        metadata["_non_tensor_stack"], len(metadata["batch_size"]), td.device
    )
    try:
        td.set(key, stack, inplace=not assign)
    except (RuntimeError, ValueError):
        dest = td.get(key, None)
        if assign or td._is_shared or td._is_memmap or not _is_non_tensor(type(dest)):
            raise
        # A NonTensorData holds one value for all its elements: put the stack in
        # its place, also in a locked tensordict, as set_at_ does.
        if td.is_locked:
            stack.lock_()
        if not is_compiling():
            # a lock parent can hold the consolidated record (#4375)
            td._mark_consolidated_stale(non_tensor=True)
        td._set_str(key, stack, inplace=False, validated=False, ignore_lock=True)


class _SavedFolder(weakref.ref):
    """A weakref to the tensordict of a tensorclass loaded from ``folder``."""

    __slots__ = ("folder", "key")


def _forget_saved_folder(ref: _SavedFolder) -> None:
    if _SAVED_FOLDERS.get(ref.key) is ref:
        _SAVED_FOLDERS.pop(ref.key, None)


# The folder that a tensorclass was loaded from, by the id() of its tensordict:
# kept out of both objects, so that no call of either sees it (#4174)
_SAVED_FOLDERS: dict[int, _SavedFolder] = {}


def _record_saved_folder(td, folder) -> None:
    ref = _SavedFolder(td, _forget_saved_folder)
    ref.folder, ref.key = folder, id(td)
    _SAVED_FOLDERS[ref.key] = ref


# The data of a non-tensor entry that memmap_() without a path saves into the
# folder: plain values, by exact type, which map no file
_PLAIN_DATA_TYPES = frozenset({str, bytes, int, float, bool, complex, type(None)})


def _maps_files(kept: list) -> bool:
    """Whether each ``(filename, address)`` of ``kept`` maps the file that is at ``filename`` now (Linux only)."""
    try:
        with open("/proc/self/maps") as maps:
            lines = [line.split(maxsplit=5) for line in maps]
        starts = [int(fields[0].split("-")[0], 16) for fields in lines]
        for filename, address in kept:
            fields = lines[bisect.bisect_right(starts, address) - 1]
            start, end = (int(x, 16) for x in fields[0].split("-"))
            major, minor = (int(x, 16) for x in fields[3].split(":"))
            st = os.stat(filename)
            if not start <= address < end or (
                os.makedev(major, minor),
                int(fields[4]),
            ) != (st.st_dev, st.st_ino):
                return False
    except Exception:  # no /proc (macOS, Windows), or a file is gone
        return False
    return True


def _saved_folder(td, copy_existing: bool, return_early: bool):
    """The directory that memmap_() writes to without a path."""
    prefix = td._memmap_prefix
    if copy_existing or return_early or not _is_tensorclass(type(td)):
        return prefix
    # #4174: a tensorclass loaded from a folder keeps its tensors in
    # folder/_tensordict, its _memmap_prefix. A save there raises if a tensor
    # is mapped to a file of the folder: save into the folder, as
    # memmap_(folder) does, if each such tensor maps the file at its path
    inner = td._tensordict
    ref = _SAVED_FOLDERS.get(id(inner))
    if ref is None or ref() is not inner:
        return prefix
    folder = ref.folder
    if prefix != folder / "_tensordict":
        return prefix
    files = os.path.join(os.path.abspath(prefix), "")
    # main's route writes into this folder: a tensor mapped there may be in
    # its place already
    second = os.path.join(files, "_tensordict", "")
    # Imported here: these modules import this one.
    from tensordict._td import TensorDict
    from tensordict.tensorclass import NonTensorStack

    # Only TensorDicts, tensorclasses over one, and non-tensor entries of
    # plain values, opened leaf by leaf; any other container (a lazy stack,
    # a view, a subclass) takes main's route
    kept = []
    nodes = [td]
    for value in nodes:
        cls = type(value)
        if isinstance(value, torch.Tensor):
            if (
                isinstance(value, MemoryMappedTensor)
                and value._filename is not None
                and not value.requires_grad
            ):
                filename = os.path.abspath(value._filename)
                if filename.startswith(files) and not filename.startswith(second):
                    kept.append((filename, value.untyped_storage().data_ptr()))
        elif cls is TensorDict:
            nodes += value._tensordict.values()
        elif cls is NonTensorStack:
            nodes += value.tensordicts
        elif not _is_tensorclass(cls) or type(value._tensordict) is not TensorDict:
            return prefix
        elif not cls._is_non_tensor:
            nodes.append(value._tensordict)
        elif value._tensordict._tensordict or any(
            type(data) not in _PLAIN_DATA_TYPES
            for key, data in value._non_tensordict.items()
            if key != "_metadata"
        ):  # a non-tensor entry whose data can map a file
            return prefix
    if kept and _maps_files(kept):
        return folder
    return prefix


class _Serialization:
    """TensorDict's own storage formats: memory-mapping, saving, loading, consolidation and state dicts."""

    # Serialization functionality
    def state_dict(
        self,
        destination=None,
        prefix="",
        keep_vars=False,
        flatten=True,
    ) -> OrderedDict[str, Any]:
        """Returns the leaves of the tensordict in an ``OrderedDict``, as :meth:`torch.nn.Module.state_dict` does.

        The state dict is flat by default: the key of a nested leaf joins its
        keys with ``"."`` (``"n.b"`` for ``("n", "b")``), following
        :meth:`torch.nn.Module.state_dict`. With ``flatten=False``, each
        nested tensordict becomes a nested ``OrderedDict``. Read it back with
        :meth:`~.load_state_dict`.

        The batch size and device of each level are stored in a
        ``_metadata`` attribute of the result, as in
        :meth:`torch.nn.Module.state_dict`. In a flat state dict, they are
        stored under the ``"."``-joined key of the level (``""`` for the root,
        ``"n"`` for the nested tensordict ``"n"``). In a nested state dict,
        each nested ``OrderedDict`` has its own ``_metadata``.

        Non-tensor values are stored in ``_metadata`` too, and are not keys of
        the state dict. A :class:`~tensordict.NonTensorStack` entry, which
        holds one value per batch element, stores the list of its values
        (since TensorDict 0.17), and :meth:`~.load_state_dict` writes them. To
        keep the values of the destination, exclude such entries before
        calling ``state_dict()``, and load with ``strict=False``.

        Args:
            destination (OrderedDict, optional): an ``OrderedDict`` to write the
                entries into, and to return. A plain ``dict`` raises an
                ``AttributeError``. Defaults to ``None``, which creates a new
                ``OrderedDict``.
            prefix (str, optional): a string prepended to every key. Defaults
                to ``""``.
            keep_vars (bool, optional): if ``False``, the tensors are detached
                from autograd. If ``True``, the tensors of the tensordict are
                returned unchanged. Defaults to ``False``.
            flatten (bool, optional): if ``True``, nested keys are joined with
                ``"."``. If ``False``, nested tensordicts become nested
                ``OrderedDict`` instances. Defaults to ``True``.

        Raises:
            KeyError: if ``flatten=True`` and two entries get the same key, as
                a dotted key ``"a.b"`` and a nested key ``("a", "b")`` do. The
                key of a level in ``_metadata`` counts too. Use
                ``flatten=False`` to keep such entries apart.

        Returns:
            ``destination``, or a new ``OrderedDict``.

        Examples:
            >>> from tensordict import TensorDict
            >>> data = TensorDict({"1": 1, "2": 2, "3": {"3": 3}}, [])
            >>> sd = data.state_dict()
            >>> print(dict(sd))
            {'1': tensor(1), '2': tensor(2), '3.3': tensor(3)}
            >>> print(dict(sd._metadata))
            {'': {'batch_size': torch.Size([]), 'device': None}, '3': {'batch_size': torch.Size([]), 'device': None}}

        """
        if self._has_exclusive_keys:
            _raise_on_exclusive_keys(self, "state_dict")
        if destination is None:
            destination = collections.OrderedDict()
            destination._metadata = collections.OrderedDict()
        elif not hasattr(destination, "_metadata"):
            destination._metadata = collections.OrderedDict()

        metadata_key = prefix[:-1] if prefix.endswith(".") else prefix
        destination._metadata[metadata_key] = {
            "batch_size": self.batch_size,
            "device": self.device,
        }
        if self._is_non_tensor and (values := self.tolist()):
            # a NonTensorStack has no keys: its values are part of the metadata
            destination._metadata[metadata_key]["_non_tensor_stack"] = values

        dotted = False
        for key, item in self.items():
            if "." in key:
                dotted = True
            if not _is_tensor_collection(type(item)):
                if not keep_vars:
                    destination[prefix + key] = item.detach()
                else:
                    destination[prefix + key] = item
                continue
            if flatten:
                item.state_dict(
                    destination=destination,
                    prefix=prefix + key + ".",
                    keep_vars=keep_vars,
                    flatten=True,
                )
            else:
                destination[prefix + key] = item.state_dict(
                    keep_vars=keep_vars, flatten=False
                )
        if flatten and (dotted or (not prefix.endswith(".") and "" in self.keys())):
            _check_flat_state_dict_keys(self, prefix)
        return destination

    def load_state_dict(
        self,
        state_dict: OrderedDict[str, Any],
        strict=True,
        assign=False,
        from_flatten=None,
    ) -> Self:
        """Loads a state dict, as :meth:`~.state_dict` returns it, into the tensordict, and returns ``self``.

        Reads the flat format (the default of :meth:`~.state_dict`), the
        nested format (``flatten=False``), and the legacy format, with
        ``"__batch_size"`` and ``"__device"`` keys. The batch size of the
        tensordict is set to the one stored in the state dict, if any.

        Args:
            state_dict (OrderedDict): the state dict to load.
            strict (bool, optional): if ``True``, a state dict whose keys are
                not those of the tensordict raises a ``RuntimeError`` (empty
                nested tensordicts excepted). If ``False``, the keys of the
                state dict are written and the other entries of the
                tensordict are kept. Defaults to ``True``.
            assign (bool, optional): if ``False``, the values are copied in
                place into the existing tensors, which keep their storage,
                dtype and device. If ``True``, the tensors of the state dict
                replace them. Defaults to ``False``.
            from_flatten (bool, optional): if ``True``, the state dict is read
                as flat, with ``"."``-joined keys. If ``False``, as nested.
                Defaults to ``None``, which reads it as flat if it has a
                ``_metadata`` attribute and its keys differ from those of the
                tensordict.

        Returns:
            ``self``.

        Raises:
            RuntimeError: if ``strict=True`` and the keys do not match, or if
                the state dict was saved on another device than that of the
                tensordict.

        Examples:
            >>> from tensordict import TensorDict
            >>> data = TensorDict({"1": 1, "2": 2, "3": {"3": 3}}, [])
            >>> data_zeroed = TensorDict({"1": 0, "2": 0, "3": {"3": 0}}, [])
            >>> sd = data.state_dict()
            >>> _ = data_zeroed.load_state_dict(sd)
            >>> print(data_zeroed["3", "3"])
            tensor(3)

        """
        _refuse_packed(self, "load_state_dict")
        if from_flatten is None:
            _metadata = _get_state_dict_metadata(state_dict)
            if _metadata is not None:
                sd_keys = set(state_dict.keys())
                self_keys = set(self.keys())
                from_flatten = sd_keys != self_keys or (
                    # the values of a NonTensorStack that self does not have
                    # are in no key: only a flat state dict has them here.
                    # Unflattening would split a dotted key of self (#3133).
                    # Compiled code can't load them and would add an empty
                    # tensordict, so it leaves the entry out, as 0.16 did.
                    not is_compiling()
                    # perf: skip the any() below, False when "" is the only
                    # level, as for a tensordict without nested entries
                    and (len(_metadata) > 1 or "" not in _metadata)
                    and any(
                        level
                        and isinstance(level_metadata, dict)
                        and "_non_tensor_stack" in level_metadata
                        for level, level_metadata in _metadata.items()
                    )
                    and not any("." in key for key in sd_keys)
                    # TensorDictParams passes a state dict that it unflattened
                    and not any(
                        isinstance(item, dict) or _is_tensor_collection(type(item))
                        for item in state_dict.values()
                    )
                )
            else:
                from_flatten = False

        if from_flatten:
            nested_sd = _unflatten_state_dict(state_dict)
            return self.load_state_dict(
                nested_sd, strict=strict, assign=assign, from_flatten=False
            )

        # Read _metadata before copy (copy may not preserve custom attributes)
        _metadata = _get_state_dict_metadata(state_dict)

        if is_compiling():
            state_dict = type(state_dict)(state_dict)
        else:
            state_dict = copy(state_dict)

        if _metadata is not None:
            local_metadata = _metadata.get("", {})
            batch_size = local_metadata.get("batch_size", self.batch_size)
            device = local_metadata.get("device")
        elif "__batch_size" in state_dict:
            # Legacy format: metadata stored as sentinel keys
            batch_size = state_dict.pop("__batch_size")
            device = state_dict.pop("__device", None)
        else:
            # No metadata (e.g., plain dict from nn.Module pipeline) — keep current
            batch_size = self.batch_size
            device = self.device

        if strict and set(state_dict.keys()) != set(self.keys()):
            set_sd = set(state_dict.keys())
            set_td = set(self.keys())

            def _is_empty_dict(sd, key=None):
                if key is not None:
                    if not isinstance(sd[key], dict):
                        return False
                    return _is_empty_dict(sd[key])
                for key, item in sd.items():
                    # Skip legacy sentinel keys if present in nested dicts
                    if key in ("__batch_size", "__device"):
                        continue
                    if isinstance(item, dict):
                        if not _is_empty_dict(item):
                            return False
                        continue
                    return False
                else:
                    return True

            def check_is_empty(target, key):
                item = target.get(key)
                if not is_tensor_collection(item) or not item.is_empty():
                    return False
                return True

            if not all(check_is_empty(self, key) for key in set_td - set_sd) or not all(
                _is_empty_dict(state_dict, key) for key in set_sd - set_td
            ):
                raise RuntimeError(
                    "Cannot load state-dict because the key sets don't match: got "
                    f"state_dict extra keys \n{set_sd - set_td}\n and tensordict extra keys\n{set_td - set_sd}\n"
                )

        self.batch_size = batch_size
        if device is not None and self.device is not None and device != self.device:
            raise RuntimeError("Loading data from another device is not yet supported.")

        if (
            self._is_non_tensor
            and _metadata is not None
            and "_non_tensor_stack" in local_metadata
        ):
            self.update_(
                _build_non_tensor_stack(
                    local_metadata["_non_tensor_stack"], len(batch_size), self.device
                )
            )
            return self
        if (
            self._is_non_tensor
            and _metadata is not None
            and "data" in local_metadata.get("_non_tensor", ())
        ):
            # the state of a NonTensorData: one value for all the elements
            from tensordict.tensorclass import _from_shared_nontensor, NonTensorData

            self.update_(
                NonTensorData(
                    # the state dict of shared data holds its wrapper
                    _from_shared_nontensor(local_metadata["_non_tensor"]["data"]),
                    batch_size=batch_size,
                    device=self.device,
                )
            )
            return self

        for key, item in state_dict.items():
            if isinstance(item, dict):
                item_metadata = (_get_state_dict_metadata(item) or {}).get("", {})
                if "_non_tensor_stack" in item_metadata:
                    _load_non_tensor_stack(self, key, item_metadata, assign)
                    continue
                dest = self.get(key, None)
                if dest is None:
                    dest = self.empty()
                dest.load_state_dict(item, assign=assign, strict=strict)
                if (
                    dest._is_shared
                    and _is_non_tensor(type(dest))
                    and _is_tensorclass(type(dest))
                ):
                    # set() refuses a value that is not shared
                    dest._share_loaded_value()
                self.set(
                    key,
                    dest,
                    inplace=not assign,
                )
            else:
                retry = False
                try:
                    self.set(key, item, inplace=not assign)
                except RuntimeError:
                    # A leaf that requires grad (a parameter of from_module)
                    # refuses the in-place copy under autograd, before
                    # anything is written: copy into it without autograd, as
                    # nn.Module does. Only the dict of a TensorDict is read,
                    # as other tensordicts would read from disk or stack.
                    leaves = getattr(self, "_tensordict", None)
                    if (
                        assign
                        or not torch.is_grad_enabled()
                        or not isinstance(leaves, dict)
                        or not _is_leaf_requiring_grad(leaves.get(key))
                    ):
                        raise
                    retry = True
                if retry:
                    with torch.no_grad():
                        self.set(key, item, inplace=True)
        return self

    def is_memmap(self) -> bool:
        """Whether the tensordict is memory-mapped.

        ``True`` for the tensordict of :meth:`~.memmap_`, and for the results
        of :meth:`~.memmap` and :meth:`~.memmap_like` written to a directory or
        to anonymous memory (not to an archive).

        A memory-mapped tensordict is locked (see :ref:`keys-locking`), and
        unlocking it makes ``is_memmap`` return ``False``. A tensordict built
        from memory-mapped tensors, or returned by :meth:`~.load_memmap`, is
        not memory-mapped in this sense: a new entry would not be.

        Examples:
            >>> import torch
            >>> from tensordict import TensorDict
            >>> td = TensorDict(a=torch.zeros(3))
            >>> td.is_memmap(), td.memmap().is_memmap()
            (False, True)
        """
        return self._is_memmap

    # Generic method to get a class metadata
    def _reduce_get_metadata(self):
        return {
            "device": str(self.device) if self.device is not None else None,
            "names": self.names,
            "batch_size": list(self.batch_size),
            "is_locked": self._is_locked,
        }

    def _reduce_vals_and_metadata(self, *, dtype=NO_DEFAULT, requires_metadata):
        """Returns a nested dictionary of metadata, a flat Dict[NestedKey, Tensor] containing tensor data, a list of tensor sizes, whether the leaves need padding, and the keys of the quantized leaves."""
        from tensordict.base import TensorDictBase

        if dtype is NO_DEFAULT:
            dtype = self.dtype
        need_padding = dtype is None
        # If the dtype is not unique (self.dtype is None) then we need the metadata
        # because we need a custom unpickler
        requires_metadata = requires_metadata | need_padding

        if requires_metadata:
            # metadata is nested
            cls = type(self)
            from tensordict._reductions import CLS_MAP

            if cls.__name__ in CLS_MAP:
                cls = cls.__name__
            else:
                pass
            metadata_dict = {
                "cls": cls,
                "non_tensors": {},
                "leaves": {},
                "cls_metadata": self._reduce_get_metadata(),
            }
        else:
            metadata_dict = None

        # flat_key_values is flat
        flat_key_values = {}

        flat_size = []
        start = 0
        # keys of the quantized leaves, which consolidate() rejects
        quantized = []

        def add_single_value(
            value, key, metadata_dict, dtype, shape, flat_size, ragged_idx=None
        ):
            nonlocal start
            element_size = value.element_size()
            n = element_size * value.numel()
            if need_padding:
                # #3946: view(dtype) needs the byte offset to be a multiple
                # of the element size, which is 16 for complex128. Zero-fill
                # the gap as part of the preceding leaf's copy.
                if element_size > 8:
                    gap = -start % element_size
                    if gap:
                        flat_size[-1] += gap
                        start += gap
                pad = n % 8
                if pad != 0:
                    pad = 8 - pad
            else:
                pad = 0
            flat_size.append(sum([n, pad]))
            # Using sum to tell dynamo to use sym_sum
            stop = sum([start, flat_size[-1]])
            if requires_metadata:
                leaf_metadata = [
                    _DTYPE_TO_STR_DTYPE[dtype],
                    list(shape),
                    start,
                    stop,
                    pad,
                ]
                if ragged_idx is not None:
                    leaf_metadata.append(ragged_idx)
                metadata_dict["leaves"][key] = tuple(leaf_metadata)
            start = stop

        def assign(
            key,
            value,
            track_key=(),
            metadata_dict=metadata_dict,
            flat_size=flat_size,
        ):
            total_key = key if isinstance(key, tuple) else (key,)
            total_key = track_key + total_key
            cls = type(value)
            if issubclass(cls, torch.Tensor):
                pass
            # We want to skip NonTensorStacks
            elif _is_non_tensor(cls) and not issubclass(cls, TensorDictBase):
                if requires_metadata:
                    metadata_dict["non_tensors"][key] = (
                        value.data,
                        list(value.batch_size),
                        str(value.device) if value.device is not None else None,
                    )
                return
            elif _is_tensor_collection(cls):
                metadata_dict_key = None
                if requires_metadata:
                    from tensordict._reductions import CLS_MAP

                    if cls.__name__ in CLS_MAP:
                        cls = cls.__name__
                    else:
                        pass
                    metadata_dict_key = metadata_dict[key] = {
                        "cls": cls,
                        "non_tensors": {},
                        "leaves": {},
                        "cls_metadata": value._reduce_get_metadata(),
                    }

                def local_assign(*t):
                    return assign(
                        *t,
                        track_key=total_key,
                        metadata_dict=metadata_dict_key,
                        flat_size=flat_size,
                    )

                # Visit a tensorclass through its tensordict: the tensorclass
                # wrapper would rebuild the (empty) result as an instance and
                # run __post_init__ on it.
                if _is_tensorclass(type(value)):
                    value = value._tensordict
                value._fast_apply(
                    local_assign,
                    named=True,
                    nested_keys=True,
                    call_on_nested=True,
                    is_leaf=_NESTED_TENSORS_AS_LISTS_NONTENSOR,
                )
                return
            # Tensors: DTensor, nested and then regular
            if hasattr(value, "full_tensor"):
                raise NotImplementedError("DTensor is not supported yet")
            if _is_unbatched(value):
                # the leaf would be rebuilt as a plain tensor
                raise NotImplementedError(
                    f"UnbatchedTensor entries cannot be consolidated yet, but "
                    f"{unravel_key(total_key)!r} is one."
                )
            if getattr(value, "is_nested", False):
                if value.layout is torch.jagged:
                    # Get the values
                    values = value._values
                    if values.is_quantized:
                        quantized.append(total_key)
                    shape = [v if isinstance(v, int) else -1 for v in values.shape]
                    # Get the offsets
                    offsets = value._offsets
                    # Get the lengths
                    lengths = value._lengths

                    # Now we're saving the two tensors
                    # We will rely on the fact that the writing order is preserved in python dict
                    # (since python 3.7). Later, we will read the NJT then the NJT offset in that order
                    # to do the allocation.
                    flat_key_values[_prefix_last_key(total_key, "<NJT>")] = value
                    flat_key_values[_prefix_last_key(total_key, "<NJT_VALUES>")] = (
                        values
                    )
                    add_single_value(
                        values,
                        _prefix_last_key(key, "<NJT_VALUES>"),
                        metadata_dict,
                        values.dtype,
                        shape,
                        flat_size,
                    )
                    # Insert the empty NJT entry only after the values have
                    # aligned their start against the preceding leaf.
                    flat_size.insert(-1, 0)
                    # Lengths
                    if lengths is not None:
                        flat_key_values[
                            _prefix_last_key(total_key, "<NJT_LENGTHS>")
                        ] = lengths
                        add_single_value(
                            lengths,
                            _prefix_last_key(key, "<NJT_LENGTHS>"),
                            metadata_dict,
                            lengths.dtype,
                            lengths.shape,
                            flat_size,
                        )
                    # Offsets
                    flat_key_values[_prefix_last_key(total_key, "<NJT_OFFSETS>")] = (
                        offsets
                    )
                    add_single_value(
                        offsets,
                        _prefix_last_key(key, "<NJT_OFFSETS>"),
                        metadata_dict,
                        offsets.dtype,
                        offsets.shape,
                        flat_size,
                        ragged_idx=value._ragged_idx,
                    )

                else:
                    raise NotImplementedError(
                        "NST is not supported, please use layout=torch.jagged when building the nested tensor."
                    )
                return
            if value.is_quantized:
                quantized.append(total_key)
            flat_key_values[total_key] = value
            add_single_value(
                value,
                key,
                metadata_dict,
                value.dtype,
                value.shape,
                flat_size,
            )

        self._fast_apply(
            assign,
            named=True,
            call_on_nested=True,
            nested_keys=True,
            is_leaf=_NESTED_TENSORS_AS_LISTS_NONTENSOR,
            filter_empty=True,
        )
        if not is_compiling():
            # assign calls itself, so it is in a reference cycle with its
            # closure, which holds flat_key_values: break the cycle, or the
            # leaves would stay alive until the garbage collector runs. Not
            # under torch.compile, which cannot always trace this del.
            del assign
        return metadata_dict, flat_key_values, flat_size, need_padding, quantized

    def consolidate(
        self,
        filename: Path | str | None = None,
        *,
        num_threads=0,
        device: torch.device | None = None,
        non_blocking: bool = False,
        inplace: bool = False,
        return_early: bool = False,
        use_buffer: bool = False,
        share_memory: bool = False,
        pin_memory: bool = False,
        metadata: bool = False,
    ) -> None:
        """Copies all the leaves into one contiguous storage, and returns a tensordict of views of it.

        A consolidated tensordict pickles and moves between devices faster,
        because its leaves are one block of memory: :meth:`~.to`,
        :mod:`pickle`, :meth:`~.send` and :meth:`~.broadcast` move that block
        in one copy. The result is locked (see :ref:`keys-locking`): you can
        write into its leaves in place, but you cannot add or remove entries.
        :func:`torch.save` saves the result, but not a tensordict made from
        its views that is not consolidated and has leaves of more than one
        dtype (an index, a ``select``, an unlocked copy): call ``clone()`` or
        ``consolidate()`` on it first
        (see :ref:`Consolidated files <saving-torch-save-views>`).

        If the tensordict is already consolidated, a ``device`` other than
        the one of its storage, and ``share_memory=True`` with a storage that
        is not in shared memory, are honored as for a tensordict that is not
        consolidated (since TensorDict 0.17): the call returns a new
        consolidated tensordict, or with ``inplace=True`` consolidates it in
        place, which raises if it is locked. Otherwise ``self`` is returned
        and the other arguments are ignored, except ``pin_memory=True``: a
        storage on the CPU that is not pinned is then copied into a pinned
        one, and a new tensordict is returned, unless ``filename``,
        ``inplace=True``, ``return_early=True`` with ``num_threads > 1`` or a
        ``device`` other than the CPU is given, or no accelerator is
        available. A ``filename`` other than its own
        file writes nothing and emits a :class:`UserWarning`:
        ``td.contiguous().consolidate(filename=other)`` writes a new file.

        Args:
            filename (str or Path, optional): a file to use as the storage. The
                leaves are views into a memory map of the file, and the
                metadata is written after them, so that
                :meth:`~.from_consolidated` can read the file back. With
                ``use_buffer=False``, an existing file that is not empty is
                replaced by a new file, and the tensordicts that map the old
                file keep their data; its disk space is freed once none of
                them maps it. If it cannot be replaced, as in a directory
                that is not writable, or on Windows while the file is open
                (for example mapped by a tensordict), the file is written in
                place. Without a buffer, the tensordicts that map it then see
                the new bytes, and a larger file keeps its size, with the
                metadata at its end. For ``use_buffer=True``, see
                ``use_buffer``. Defaults to ``None``, which keeps the storage
                in memory.

        Keyword Args:
            num_threads (int, optional): the number of threads that copy the
                leaves into the storage, by chunks of about equal size. When
                ``filename`` is given, ``return_early=False`` and all the
                leaves are on the CPU, one copy is faster and ``num_threads``
                is ignored. Defaults to ``0``, which copies in the calling
                thread.
            device (torch.device, str or int, optional): the device of the
                storage. Exclusive with ``filename``, unless it is ``"cpu"``.
                Defaults to ``None``, which uses the device of the tensordict,
                or the CPU if it has none.
            non_blocking (bool, optional): if ``True``, copies between devices
                can run asynchronously with respect to the host. Defaults to
                ``False``.
            inplace (bool, optional): if ``True``, the leaves of the tensordict
                are replaced by the views, and ``self`` is returned. Defaults
                to ``False``.
            return_early (bool, optional): if ``True`` and ``num_threads > 1``,
                returns a :class:`~tensordict.utils.TensorDictFuture` at once,
                while the threads copy the leaves: ``future.result()`` waits
                for them and returns the tensordict. Not supported with
                ``use_buffer=True`` or ``non_blocking=True``. Defaults to
                ``False``.
            use_buffer (bool, optional): if ``True`` and ``filename`` is given,
                the leaves are copied into a buffer in shared memory, which is
                written to the file at the end. This can be faster on a remote
                file system (for example NFS). In-place writes into the leaves
                then do not reach the file. A save smaller than the existing
                file replaces it by a new one, as with ``use_buffer=False``
                (see ``filename``), unless the file's owner bits lack read or
                write. Any other save, or one that cannot replace the file,
                truncates the file before it writes it, so a tensordict or
                process that maps the file may fault while the save runs,
                and after it if the save shrank the file; after a save that
                does not shrink the file, whether the tensordicts that map it
                read the new data depends on the platform. Defaults to
                ``False``.
            share_memory (bool, optional): if ``True``, the storage is placed
                in shared memory. Defaults to ``False``.
            pin_memory (bool, optional): if ``True``, the storage is placed in
                pinned memory. Defaults to ``False``.
            metadata (bool, optional): if ``True``, the structure of the
                tensordict is stored with the storage, which changes how the
                result is pickled; :meth:`~.send` and :meth:`~.init_remote` use
                it. It is always stored when ``filename`` is given. Defaults to
                ``False``.

        Returns:
            A consolidated tensordict, ``self`` if ``inplace=True``, or a
            :class:`~tensordict.utils.TensorDictFuture` of it if
            ``return_early=True`` and ``num_threads > 1``.

        .. note::
            The file written with ``filename`` holds the batch sizes and names
            at the time of the call. Setting ``batch_size`` or ``names`` on the
            result later does not change the file: call
            ``consolidate(filename=filename)`` again on the result to write
            them. Likewise, a pickle of the result is rebuilt from metadata
            recorded here: setting the batch size of a nested tensordict, as in
            ``td["nested"].batch_size = ...``, may not update it until
            ``consolidate()`` is called again.

        Examples:
            >>> import pickle
            >>> import torch
            >>> from tensordict import TensorDict
            >>> data = TensorDict({"a": torch.zeros(()), "b": {"c": torch.zeros(())}})
            >>> data_consolidated = data.consolidate()
            >>> # All the leaves share one storage.
            >>> assert torch.tensor([
            ...     v.untyped_storage().data_ptr() for v in data_consolidated.values(True, True)
            ... ]).unique().numel() == 1
            >>> data_consolidated.is_consolidated(), data_consolidated.is_locked
            (True, True)
            >>> # A consolidated tensordict pickles as one buffer.
            >>> restored = pickle.loads(pickle.dumps(data_consolidated))
            >>> (restored == data).all()
            True

        """
        if filename is not None and torch.compiler.is_dynamo_compiling():
            # Compiled, writing a file goes wrong in several ways (#3717,
            # #3768): run the whole call eagerly.
            return _consolidate_eager(
                self,
                filename,
                num_threads=num_threads,
                device=device,
                non_blocking=non_blocking,
                inplace=inplace,
                return_early=return_early,
                use_buffer=use_buffer,
                share_memory=share_memory,
                pin_memory=pin_memory,
                metadata=metadata,
            )
        if (
            self.is_consolidated()
            # the recorded strings are old: only if no metadata is written
            or (inplace and filename is None and self._storage_has_tensors())
        ) and not (
            # A storage that is not pinned is copied into a pinned one, as for
            # a tensordict that is not consolidated. Without an accelerator
            # there is no pinned memory, and self is returned as before. With
            # return_early, a tensorclass would come back as a TensorDict.
            pin_memory
            and filename is None
            and not inplace
            and not (return_early and (num_threads or 0) > 1)
            and (device is None or torch.device(device).type == "cpu")
            and self._consolidated["storage"].device.type == "cpu"
            and torch.accelerator.is_available()
            and not self._consolidated["storage"].is_pinned()
        ):
            self._update_consolidated_metadata()
            consolidated = self._consolidated
            storage = consolidated["storage"]
            # A new device, or shared memory, is honored as for a tensordict
            # that is not consolidated
            moves = (
                share_memory
                and filename is None
                and storage.device.type == "cpu"
                and not storage.is_shared()
            )
            if device is not None and not moves:
                try:
                    target = torch.device(device)
                except (RuntimeError, TypeError):
                    # An invalid device is ignored, as before
                    target = storage.device
                moves = target.type != storage.device.type or (
                    target.type != "cpu"
                    and target.index is not None
                    and target.index != storage.device.index
                )
            if not moves:
                if (
                    filename is not None
                    and consolidated.get("filename") == Path(filename).resolve()
                    and consolidated["file_id"] == _file_id(filename)
                ):
                    _write_consolidated_metadata(
                        filename,
                        consolidated["metadata"],
                        data_size=consolidated["storage"].numel(),
                    )
                    consolidated["file_id"] = _file_id(filename)
                elif filename is not None:
                    if consolidated.get("filename") is None:
                        reason = (
                            "it has no file of its own to rewrite (it was "
                            "consolidated in memory or loaded with "
                            "from_consolidated)"
                        )
                    else:
                        reason = "only the file it was consolidated into is rewritten"
                    warnings.warn(
                        f"consolidate(filename={str(filename)!r}) writes nothing: "
                        f"the tensordict is already consolidated, and {reason}. "
                        "Call td.contiguous().consolidate(filename=...) to write a "
                        "new file.",
                        UserWarning,
                        stacklevel=_user_stacklevel(),
                    )
                return self

        (
            metadata_dict,
            flat_dict,
            flat_size,
            need_padding,
            quantized,
        ) = self._reduce_vals_and_metadata(
            requires_metadata=filename is not None or metadata, dtype=None
        )
        filesize = sum(flat_size)
        device = torch.device(device) if device is not None else None
        # the size of the file at filename if it is written in place
        inplace_filesize = 0
        inplace_file_id = None
        if filename is None:
            storage = torch.empty(
                filesize,
                dtype=torch.uint8,
                device=device if device else self.device,
                pin_memory=pin_memory,
            )
            if share_memory and not (
                device is not None and device.type == "cuda"
            ):  # cuda device is always shared
                storage.share_memory_()
        else:
            # Represent the json metadata as a tensor
            metadata_json = _consolidated_metadata_json(metadata_dict)
            json_size = len(metadata_json)
            # #3920: trailing spaces, which json reads past, make the file
            # size a multiple of 16 bytes, the largest element size. The
            # leaves view the whole file, and torch.save stores the size of
            # their storage as a whole number of elements.
            metadata_json += b" " * (-(filesize + len(metadata_json) + 8) % 16)
            metadata_dict_json = torch.as_tensor(
                bytearray(metadata_json), dtype=torch.uint8
            )
            len_metadata = torch.tensor(
                [metadata_dict_json.numel()], dtype=torch.int64
            ).view(torch.uint8)

            if device not in (torch.device("cpu"), None):
                raise RuntimeError(
                    "device and filename are mutually exclusive arguments."
                )
            suffix = len_metadata.numel() + metadata_dict_json.numel()
            if not use_buffer:
                if quantized:
                    # raised here too, before the file is replaced
                    raise NotImplementedError(
                        f"Quantized tensors cannot be consolidated yet, but "
                        f"{unravel_key(quantized[0])!r} is one. Store its "
                        f"int_repr() or dequantize() instead."
                    )
                if is_compiling():
                    # a call with a filename that Dynamo compiles runs
                    # eagerly (#3717) and does not get here; other tracing
                    # writes the file as before, without reading its size
                    _replace_existing_file(filename)
                else:
                    inplace_filesize = _replace_existing_file(filename)
                    if (
                        inplace_filesize > filesize + json_size + 8
                        and 0
                        < _consolidated_metadata_size(filename)
                        < metadata_dict_json.numel()
                    ):
                        # The file keeps its size, with the metadata at its
                        # end. With the padding, the metadata would start
                        # before the old metadata did, and overwrite more of
                        # the old leaves, which a tensordict may still map.
                        metadata_dict_json = metadata_dict_json[:json_size]
                        len_metadata = torch.tensor(
                            [json_size], dtype=torch.int64
                        ).view(torch.uint8)
                        # the result still maps a multiple of 16 bytes
                        if filesize + suffix > inplace_filesize:
                            suffix -= 16
                    if _IS_LINUX and 0 < inplace_filesize < filesize + suffix:
                        # #3697: torch.from_file writes a zero at the first byte
                        # of a file that it has to grow, and the source can be a
                        # view of that byte. On Linux the file gets its final size
                        # first, under the name that torch gets; other systems let
                        # torch grow it.
                        try:
                            # the flags that torch opens the file with, so a
                            # file that torch cannot open is not grown first
                            fd = os.open(
                                str(filename).encode(), os.O_RDWR | os.O_CREAT, 0o600
                            )
                            try:
                                if os.fstat(fd).st_size < filesize + suffix:
                                    os.ftruncate(fd, filesize + suffix)
                            finally:
                                os.close(fd)
                        except (OSError, ValueError):
                            pass
                total_storage = torch.from_file(
                    str(filename),
                    size=filesize + suffix,
                    dtype=torch.uint8,
                    shared=True,
                    # needed when device ctx differs
                    device=torch.device("cpu"),
                )
                if inplace_filesize:
                    # the file that a source leaf may map, identified once
                    inplace_file_id = _file_id(filename)
            else:
                total_storage = MemoryMappedTensor.empty(
                    shape=(filesize + suffix,),
                    dtype=torch.uint8,
                )

            if not inplace_filesize:
                total_storage[-8:] = len_metadata
                total_storage[-8 - metadata_dict_json.numel() : -8] = metadata_dict_json
            storage = total_storage[:-suffix]
            if use_buffer:
                # the anonymous memory map of a MemoryMappedTensor cannot be pickled
                storage = storage.as_subclass(torch.Tensor)

        use_threads = (num_threads or 0) > 1 and (return_early or len(flat_dict) > 1)
        if use_threads:
            # torch 2.11 loses offsets if the graph breaks in the loop below
            offsets = torch.tensor([0] + flat_size).cumsum(0).tolist()
        else:
            offsets = [0, *itertools.accumulate(flat_size)]

        def view_old_as_new(v, oldv):
            v = v.view(oldv.dtype)
            if v.numel() > oldv.numel():
                return v[: oldv.numel()].view(oldv.shape)
            return v.view(oldv.shape)

        if num_threads is None:
            num_threads = 0

        if return_early and num_threads > 1:
            if use_buffer:
                raise NotImplementedError(
                    "return_early=True is not supported with use_buffer=True in `consolidate`: "
                    "the buffer must be written to the file once the copies are done."
                )
            if non_blocking:
                raise NotImplementedError(
                    "return_early=True is not supported with non_blocking=True in `consolidate`: "
                    "the storage cannot be synchronized once the copies are done."
                )
        if quantized and storage.device.type != "meta":
            # torch ends the process when the bytes of a quantized tensor are
            # copied (no bytes are copied into a meta storage)
            raise NotImplementedError(
                f"Quantized tensors cannot be consolidated yet, but "
                f"{unravel_key(quantized[0])!r} is one. Store its int_repr() "
                f"or dequantize() instead."
            )
        if use_threads and filename is not None and not return_early:
            # Concurrent writes into a freshly created memory-mapped file are
            # dominated by page-fault and writeback contention and measure
            # 2x-4x slower than a single fused copy on local filesystems.
            # Threads only pay off there when they can overlap device
            # transfers. With return_early=True threading is about freeing the
            # main thread rather than raw speed, so it is kept in that case.
            use_threads = any(v.device != storage.device for v in flat_dict.values())
        consolidate_futures = None
        if use_threads:
            values = list(flat_dict.values())

            if all(v.device == storage.device for v in values):
                # Prepare the flat uint8 views on the main thread: this work
                # is cheap but GIL-bound, so running it inside the workers
                # only adds contention. The workers then execute one fused,
                # GIL-releasing copy per chunk.
                # flat_views[idx] holds the pieces that make up leaf idx in
                # the storage: its bytes and, if it needs any, its padding
                flat_views = []
                for idx, v in enumerate(values):
                    if v.is_nested:
                        flat_views.append(())
                        continue
                    stride = v.stride()
                    # reshape(-1) may return a view that is not stride-1,
                    # e.g. for x[:, :1], which cannot be viewed as bytes.
                    # With a filename or return_early, a leaf with a storage
                    # offset is copied first, as a leaf that needs padding
                    # is below, and as a leaf that may map a file that is
                    # written in place.
                    if (
                        (stride and stride[-1] != 1)
                        or (
                            v.storage_offset()
                            and (filename is not None or return_early or is_compiling())
                        )
                        or not v.is_contiguous()
                        or (
                            inplace_filesize
                            and _may_map_file(v, inplace_file_id, inplace_filesize)
                        )
                    ):
                        v = v.clone(memory_format=torch.contiguous_format)
                    try:
                        flat_view = v.reshape(-1).view(torch.uint8)
                    except RuntimeError:
                        # a conjugate or negative view cannot be viewed as bytes
                        if not (v.is_conj() or v.is_neg()):
                            raise
                        v = v.resolve_conj().resolve_neg()
                        flat_view = v.reshape(-1).view(torch.uint8)
                    pad = offsets[idx + 1] - offsets[idx] - flat_view.numel()
                    if not pad:
                        flat_views.append((flat_view,))
                    elif filename is not None or return_early or is_compiling():
                        # A leaf can be a view of the file that is being
                        # written. If that file could not be replaced, it
                        # changes during the copies: this copy of the leaf
                        # is made before. With return_early, it is made
                        # before the caller gets the leaf back and can write
                        # to it. Compiled calls keep their graph.
                        flat_views.append(
                            (torch.cat([flat_view, flat_view.new_zeros(pad)]),)
                        )
                    else:
                        # the padding is its own piece: concatenating it to
                        # the leaf would copy the leaf a second time
                        flat_views.append((flat_view, flat_view.new_zeros(pad)))

                def _copy_chunk(start_idx, stop_idx):
                    """Copies values[start_idx:stop_idx] into their storage slices."""
                    items = [
                        piece
                        for pieces in flat_views[start_idx:stop_idx]
                        for piece in pieces
                    ]
                    if items:
                        torch.cat(
                            items, out=storage[offsets[start_idx] : offsets[stop_idx]]
                        )

            else:
                if inplace_filesize:
                    # #3672: the workers read the leaves while the file is
                    # written, and with return_early while its metadata is.
                    # A CPU leaf that may map a file that is written in
                    # place is copied here, before they start.
                    values = [
                        v.clone(memory_format=torch.contiguous_format)
                        if not v.is_nested
                        and v.device == storage.device
                        and _may_map_file(v, inplace_file_id, inplace_filesize)
                        else v
                        for v in values
                    ]

                def _copy_chunk(start_idx, stop_idx):
                    """Copies values[start_idx:stop_idx] into their storage slices.

                    Each leaf is copied individually so that the device
                    transfers run from this worker thread.
                    """
                    for idx in range(start_idx, stop_idx):
                        v = values[idx]
                        if v.is_nested:
                            continue
                        flat_view = v.contiguous().view(-1)
                        if flat_view.stride(-1) != 1:
                            # a one-element leaf such as x[:, 0] of a (1, 5)
                            # tensor counts as contiguous and keeps its stride
                            flat_view = flat_view.clone(
                                memory_format=torch.contiguous_format
                            )
                        try:
                            flat_view = flat_view.view(torch.uint8)
                        except RuntimeError:
                            # a conjugate or negative view cannot be viewed as bytes
                            if not (flat_view.is_conj() or flat_view.is_neg()):
                                raise
                            flat_view = (
                                flat_view.resolve_conj().resolve_neg().view(torch.uint8)
                            )
                        start, stop = offsets[idx], offsets[idx + 1]
                        pad = stop - start - flat_view.numel()
                        storage[start : stop - pad].copy_(
                            flat_view, non_blocking=non_blocking
                        )
                        if pad:
                            storage[stop - pad : stop].zero_()

            # split the leaves in contiguous chunks of roughly equal byte size
            # and run one fused copy per chunk: per-leaf tasks are dominated
            # by task and per-copy overhead when the leaves are small
            target_bytes = max(1, -(-filesize // num_threads))
            chunks = []
            chunk_start = 0
            for idx in range(1, len(values) + 1):
                if (
                    idx == len(values)
                    or offsets[idx] - offsets[chunk_start] >= target_bytes
                ):
                    if idx > chunk_start:
                        chunks.append((chunk_start, idx))
                    chunk_start = idx
            executor = _get_shared_executor(num_threads)
            futures = [
                executor.submit(_copy_chunk, start_idx, stop_idx)
                for start_idx, stop_idx in chunks
            ]
            if return_early:
                # the result construction below only manipulates storage
                # views and metadata, so it can proceed while the copies are
                # still running
                consolidate_futures = futures
            else:
                wait(futures)
                # re-raise the first error of the workers
                for future in futures:
                    future.result()
                if non_blocking and (device is None or device.type != "cuda"):
                    # sync if needed
                    self._sync_all()
        else:

            def _view_and_pad(tensor, size):
                result = tensor.reshape(-1).view(torch.uint8)
                pad = size - result.numel() if need_padding else 0
                if pad and (filename is not None or is_compiling()):
                    # A leaf can be a view of the file that is being
                    # written. If that file could not be replaced, it
                    # changes during the final copy: this copy of the
                    # leaf is made before. Compiled calls keep their
                    # graph.
                    result = torch.cat([result, result.new_zeros(pad)])
                    pad = 0
                return result, pad

            items = []
            for v, size in _zip_strict(flat_dict.values(), flat_size):
                if v.is_nested:
                    continue
                if v.device != storage.device:
                    v = v.to(storage.device, non_blocking=non_blocking)
                stride = v.stride()
                if is_compiling():
                    if not v.is_contiguous():
                        v = v.clone(memory_format=torch.contiguous_format)
                elif (
                    (stride and stride[-1] != 1)
                    # with a filename, a leaf with a storage offset is copied
                    # first, as a leaf that needs padding is below, and as a
                    # leaf that may map a file that is written in place
                    or (filename is not None and v.storage_offset())
                    or not v.is_contiguous()
                    or (
                        inplace_filesize
                        and _may_map_file(v, inplace_file_id, inplace_filesize)
                    )
                ):
                    v = v.clone(memory_format=torch.contiguous_format)
                try:
                    v, pad = _view_and_pad(v, size)
                except RuntimeError:
                    # a conjugate or negative view cannot be viewed as bytes
                    if not (v.is_conj() or v.is_neg()):
                        raise
                    v, pad = _view_and_pad(v.resolve_conj().resolve_neg(), size)
                items.append(v)
                if pad:
                    # the padding is its own item: concatenating it to the
                    # leaf first would copy the leaf a second time
                    items.append(v.new_zeros(pad))
            if non_blocking and (device is None or device.type != "cuda"):
                # sync if needed
                self._sync_all()
            if items:
                torch.cat(items, out=storage)
        if inplace_filesize:
            # #3672: a file that could not be replaced is written in place,
            # and the source can be a view of it. Its metadata is written
            # once the leaves of the source are read: they were copied above,
            # or before the workers started. It goes at the end of the file,
            # where from_consolidated reads it: a larger file keeps its size.
            file_id = _file_id(filename)
            footer = total_storage
            if file_id is not None and file_id[2] > footer.numel():
                footer = torch.from_file(
                    str(filename),
                    size=file_id[2],
                    dtype=torch.uint8,
                    shared=True,
                    # needed when device ctx differs
                    device=torch.device("cpu"),
                )
            footer[-8:] = len_metadata
            footer[-8 - metadata_dict_json.numel() : -8] = metadata_dict_json
        for v, (k, oldv) in _zip_strict(
            storage.split(flat_size), list(flat_dict.items())
        ):
            if not k[-1].startswith("<"):
                flat_dict[k] = view_old_as_new(v, oldv)
            elif k[-1].startswith("<NJT>"):
                # NJT/NT always comes before offsets/shapes
                nt = oldv
                nt_lengths = None
                del flat_dict[k]
            elif k[-1].startswith("<NJT_VALUES>"):
                nt_vaues = view_old_as_new(v, oldv)
                del flat_dict[k]
            elif k[-1].startswith("<NJT_LENGTHS>"):
                nt_lengths = view_old_as_new(v, oldv)
                del flat_dict[k]
            elif k[-1].startswith("<NJT_OFFSETS>"):
                newk = k[:-1] + (k[-1].replace("<NJT_OFFSETS>", ""),)
                nt_offsets = view_old_as_new(v, oldv)
                del flat_dict[k]

                val = _rebuild_njt_from_njt(
                    nt, values=nt_vaues, offsets=nt_offsets, lengths=nt_lengths
                )

                flat_dict[newk] = val

                # delete the nested value to make sure that if there was an
                # ordering mismatch we wouldn't be looking at the value key of
                # another nested tensor.
                del nt, nt_vaues, nt_offsets, nt_lengths
            else:
                flat_dict[k] = view_old_as_new(v, oldv)

        def assign_val(key, val):
            if isinstance(key, str):
                key = (key,)
            if not inplace and _is_non_tensor(type(val)):
                # Locking the result must not lock wrappers owned by the source.
                # Keep the payload shared, as with a shallow TensorDict clone.
                val = val.clone(recurse=False)
            return flat_dict.get(key, val)

        if filename is None:
            device = self.device
        elif not inplace:
            device = torch.device("cpu")
        elif self.device is not None and self.device != torch.device("cpu"):
            self.clear_device_()
            device = None
        else:
            device = self.device
        if consolidate_futures is None or is_compiling():
            result = self._fast_apply(
                assign_val,
                named=True,
                nested_keys=True,
                is_leaf=_NESTED_TENSORS_AS_LISTS_NONTENSOR,
                out=self if inplace else None,
                device=device,
            )
        else:
            try:
                result = self._fast_apply(
                    assign_val,
                    named=True,
                    nested_keys=True,
                    is_leaf=_NESTED_TENSORS_AS_LISTS_NONTENSOR,
                    out=self if inplace else None,
                    device=device,
                )
            except Exception:
                # #3863: let the copies already given to the threads finish
                # before the error leaves, as with return_early=False
                wait(consolidate_futures)
                raise
        result._consolidated = {"storage": storage, "metadata": metadata_dict}
        # Lock the consolidated TensorDict to prevent modifications that could break consolidation
        result.lock_()
        if filename is not None:
            if use_buffer:
                # #3699: open(..., "w+b") truncates the file under the
                # tensordicts and processes that map it, and after a save
                # that shrinks it their next read past the new end is a bus
                # error: replace the file first, unless the caller could not
                # write or read the replacement, which has the old mode
                buffer = total_storage._handler.buffer
                try:
                    old = os.stat(filename)
                except OSError:
                    old = None
                if (
                    old is not None
                    and len(buffer) < old.st_size
                    and old.st_mode & 0o600 == 0o600
                ):
                    _replace_existing_file(filename)
                with open(filename, "w+b") as f:
                    f.write(buffer)
            result._consolidated["filename"] = Path(filename).resolve()
            result._consolidated["file_id"] = (
                file_id if inplace_filesize else _file_id(filename)
            )
            if not use_buffer:
                # #3950: the storage maps the file (see _reduce_td)
                result._consolidated["from_file"] = True
        if consolidate_futures is not None:
            return TensorDictFuture(consolidate_futures, result)
        return result

    @classmethod
    def from_consolidated(cls, filename):
        """Reconstructs a tensordict from a file written by ``consolidate(filename=...)``.

        The result is consolidated: its leaves are views into one
        copy-on-write memory map of the file, so in-place writes into them do
        not reach the file. It is not locked. The batch sizes and names are as
        they were when the file was written. Same as
        :func:`~tensordict.from_consolidated`.

        Args:
            filename (str or Path): the file to read.

        Examples:
            >>> import tempfile
            >>> import torch
            >>> from tensordict import TensorDict
            >>> td = TensorDict(a=torch.zeros(3), b={"c": torch.ones(3)}, batch_size=[3])
            >>> with tempfile.TemporaryDirectory() as path:
            ...     _ = td.consolidate(filename=f"{path}/td.bin")
            ...     loaded = TensorDict.from_consolidated(f"{path}/td.bin")
            ...     print(loaded["b", "c"], loaded.is_consolidated())
            tensor([1., 1., 1.]) True
        """
        size = os.path.getsize(filename)
        if size % 16:
            # #3920: consolidate() pads its files to 16 bytes; for other
            # files, such as those of older versions, map the data alone.
            loaded = _consolidated_data_region(filename)
            if loaded is not None:
                from tensordict._reductions import (
                    _rebuild_tensordict_files_consolidated,
                )

                return _rebuild_tensordict_files_consolidated(*loaded, from_file=True)
            # the file may have changed: map it as it is now
            size = os.path.getsize(filename)
        file = torch.from_file(
            str(filename),
            dtype=torch.uint8,
            size=size,
            # needed when device ctx differs
            device=torch.device("cpu"),
        )
        metadata_size = file[-8:].clone().view(torch.int64)
        metadata = file[-metadata_size - 8 : -8]
        metadata = json.loads(bytes(metadata.tolist()))

        from tensordict._reductions import _rebuild_tensordict_files_consolidated

        return _rebuild_tensordict_files_consolidated(
            metadata, file[: -metadata_size - 8], from_file=True
        )

    def is_consolidated(self):
        """Whether the leaves of the tensordict are views into one storage made by :meth:`~.consolidate`.

        Becomes ``False`` after :meth:`~.unlock_`, for a lazy stack as for a
        :class:`~tensordict.TensorDict`, since its entries can then be
        replaced, and when the storage no longer matches the content: after
        :meth:`~.memmap_` moves the leaves out of it, after an in-place write
        into a non-tensor entry, or after an entry is replaced, added or
        deleted in an unpickled copy (which is not locked). In-place writes
        into the tensor leaves keep it ``True``. Call :meth:`~.consolidate`
        to build a new consolidated copy.

        Examples:
            >>> import torch
            >>> from tensordict import TensorDict
            >>> td = TensorDict(a=torch.zeros(3))
            >>> td.is_consolidated(), td.consolidate().is_consolidated()
            (False, True)
        """
        return hasattr(self, "_consolidated") and not self._consolidated.get(
            "stale", False
        )

    def _storage_has_tensors(self) -> bool:
        """Whether only non-tensor entries were written since ``consolidate()``, one value per row."""
        return getattr(self, "_consolidated", {}).get("stale") == "non_tensor"

    def _mark_consolidated_stale(self, *, non_tensor: bool = False):
        """Marks the consolidated state of self and of its lock parents as stale.

        With ``non_tensor``, a write per row changed a non-tensor entry only.
        """
        for td in (self, *(ref() for ref in self._lock_parents_weakrefs)):
            consolidated = getattr(td, "_consolidated", None)
            # An unpickled copy is not locked: "parent" links each level to
            # the consolidated state of the tensordict that holds it.
            while consolidated is not None:
                if not (non_tensor and consolidated.get("stale")):
                    consolidated["stale"] = "non_tensor" if non_tensor else True
                consolidated = consolidated.get("parent")

    def _mark_consolidated_stale_if_changed(self, old, new):
        """Marks the consolidated state of the lock parents as stale if the non-tensor entry ``new``, which replaces ``old`` in self, holds other values (#4410)."""
        for ref in self._lock_parents_weakrefs:
            parent = ref()
            if parent is not None and parent.is_consolidated():
                break
        else:
            return
        from tensordict.persistent import _exactly_equal
        from tensordict.tensorclass import _check_equal, _own_values

        try:
            old, new = _own_values(old), _own_values(new)
            try:
                old, new = old.data, new.data
            except (AttributeError, IndexError):
                # a stack whose rows differ has no data
                old, new = old.tolist(), new.tolist()
            same = type(old) is type(new) and (
                _check_equal(old, new) or _exactly_equal(old, new)
            )
        except Exception:
            # values that can't be compared, such as a dict of sparse tensors,
            # are not known to be equal
            same = False
        if not same:
            self._mark_consolidated_stale(non_tensor=True)

    def _update_consolidated_metadata(self) -> None:
        # pickle, torch.save and send rebuild a consolidated tensordict from
        # the metadata of consolidate(): write the current batch sizes and
        # names into it
        consolidated = getattr(self, "_consolidated", None)
        if consolidated is None or consolidated.get("metadata") is None:
            return
        _update_consolidated_metadata(self, consolidated["metadata"])

    def memmap_(
        self,
        prefix: str | Path | None = None,
        copy_existing: bool = False,
        *,
        num_threads: int = 0,
        return_early: bool = False,
        share_non_tensor: bool = False,
        existsok: bool = True,
        robust_key: bool | None = True,
        atomic: bool = False,
    ) -> Self:
        """Writes every leaf to a memory-mapped file in place, and returns ``self``.

        Writes the same files as :meth:`~.memmap`, then replaces each leaf of
        the tensordict with its :class:`~tensordict.MemoryMappedTensor`, so the
        ``data_ptr()`` of every leaf changes. The device of the tensordict
        becomes ``"cpu"``. See :ref:`saving`.

        The tensordict is then locked (see :ref:`keys-locking`): you can write
        into its leaves in place, but you cannot add, remove or replace an
        entry. Once it is unlocked, :meth:`~.is_memmap` returns ``False``.

        Two tensordicts can share a string or another non-tensor entry, as
        after ``other = td.select("name")``. If both are saved in place, a
        later write to it reaches only the directory of the second save,
        without an error. Use ``td.select("name").clone()`` to avoid this.

        An entry named ``"shape"``, ``"device"`` or ``"_type"``, at any depth,
        is not restored by :meth:`~.load_memmap`, and writing it to a
        directory warns (see :meth:`~.memmap`).

        A view of a memory-mapped tensordict that does not start at the first
        row, such as ``td[1:]``, or that skips values, such as ``td[::2]``,
        cannot be written back to the directory that it maps: this raises an
        error before a file is written. Save a copy instead, such as
        ``td[1:].clone()``. Or pass ``copy_existing=True`` and write to another
        directory, or pass ``atomic=True`` too, which writes a new directory
        first (not on Windows). If the tensordict was loaded with
        ``mode="r"``, such a view is written back, but a transpose can leave
        wrong data in the directory, without an error, unless you pass
        ``atomic=True``.

        Args:
            prefix (str or Path, optional): the directory to write to.
                Defaults to ``None``, which writes into the directory of the
                tensordict if it is already memory-mapped there, and otherwise
                into anonymous shared memory, which has no file name and lasts
                as long as the process.
            copy_existing (bool, optional): if ``False``, a leaf that is
                already a memory-mapped tensor with a file at another path
                raises a ``RuntimeError``, so that data on disk is not
                duplicated by accident. If ``True``, the file is copied to the
                new path. Defaults to ``False``.

        Keyword Args:
            num_threads (int, optional): the number of threads that write the
                files. ``0`` and ``1`` write them one after the other in the
                calling thread. Threads help with a few large leaves and slow
                down many small ones. Defaults to ``0``.
            return_early (bool, optional): if ``True`` and ``num_threads > 1``,
                returns a :class:`~tensordict.utils.TensorDictFuture` at once,
                while the threads write the files: ``future.result()`` waits
                for them and returns the tensordict. Defaults to ``False``.
            share_non_tensor (bool, optional): if ``True``, non-tensor data is
                shared between the processes of the node, so that an in-place
                write of a non-tensor entry in one process is seen by the
                others. Many non-tensor leaves (for example a large stack of
                non-tensor data) can use up the memory. Keep a reference to the
                tensordict in the process that made it while other processes use
                it. Once it is freed, they can read or change the non-tensor
                values of another tensordict. Defaults to ``False``.
            existsok (bool, optional): if ``False``, a file that already exists
                at the path of a leaf raises a ``RuntimeError``. If ``True``,
                it is overwritten. Defaults to ``True``.
            robust_key (bool, optional): if ``True``, keys are percent-encoded
                in file and directory names (``"a/b"`` is written to
                ``a%2Fb.memmap``), so that every file stays inside ``prefix``.
                If ``False``, keys are used as file names unchanged, as in the
                legacy layout: do not use it with keys you do not trust.
                ``None`` is the same as ``True``. Defaults to ``True``.
            atomic (bool, optional): if ``True``, the files are written to a
                new directory next to ``prefix``, which is then renamed to
                ``prefix``, so that an error or a crash during the write
                leaves ``prefix`` as it was. The new directory is removed if
                the write fails (but not after a crash). An existing directory
                at ``prefix`` is replaced as a whole once the new one is
                complete, so files that the tensordict does not write are
                removed: it must be empty or hold a saved tensordict (a
                ``meta.json`` file). Readers see the old or the new directory,
                except for the short time between two renames, during which
                ``prefix`` is missing. The write needs about twice the disk
                space of the tensordict while it runs, and a leaf that is
                already memory-mapped to a file is copied, which needs
                ``copy_existing=True``. The files are not synced to the disk,
                so this guards against a killed process, not against a power
                failure. If the write fails, the leaves already converted map
                deleted files, so a retry needs ``copy_existing=True``. Not
                supported with ``return_early=True``, nor on Windows, where a
                directory that holds open files cannot be renamed. Defaults
                to ``False``.

        Returns:
            ``self``, or a :class:`~tensordict.utils.TensorDictFuture` of it if
            ``return_early=True`` and ``num_threads > 1``.

        Raises:
            RuntimeError: if a leaf already has a file elsewhere and
                ``copy_existing=False``, if a file exists and
                ``existsok=False``, if the tensordict is in shared memory
                (see :meth:`~.share_memory_`), or if it is a
                :class:`~tensordict.PersistentTensorDict`, a
                :class:`~tensordict.store.TensorDictStore`, a
                :class:`~tensordict.store.LazyStackedTensorDictStore` or one of
                their elements. Use :meth:`~.memmap` to make a memory-mapped
                copy of those. With ``atomic=True``, also if ``prefix`` is a
                non-empty directory and ``existsok=False``, or if it holds no
                saved tensordict.
            NotADirectoryError: if ``atomic=True`` and ``prefix`` is a file.
            ValueError: if ``atomic=True`` and there is no directory to write
                to.
            NotImplementedError: if ``return_early=True`` with
                ``atomic=True``, or ``atomic=True`` on Windows.

        Examples:
            >>> import tempfile
            >>> import torch
            >>> from tensordict import TensorDict
            >>> td = TensorDict(obs=torch.zeros(3, 4), batch_size=[3])
            >>> with tempfile.TemporaryDirectory() as path:
            ...     out = td.memmap_(path)
            ...     print(out is td, td.is_memmap(), td.is_locked)
            ...     print(type(td["obs"]).__name__)
            True True True
            MemoryMappedTensor
        """
        if self._memmap_inplace_unsupported:
            raise RuntimeError(
                "Converting a sub-tensordict values to memmap cannot be done."
            )
        prefix = (
            Path(prefix)
            if prefix is not None
            else _saved_folder(self, copy_existing, return_early and num_threads > 1)
        )
        if atomic:
            if return_early:
                raise NotImplementedError(
                    "return_early is not supported with atomic=True."
                )
            return _memmap_atomically(
                prefix,
                lambda path: self.memmap_(
                    path,
                    copy_existing=copy_existing,
                    num_threads=num_threads,
                    share_non_tensor=share_non_tensor,
                    existsok=existsok,
                    robust_key=robust_key,
                ),
                existsok=existsok,
            )
        nodes = []
        if not is_dynamo_compiling():
            # #3896: a TensorDictParams at any depth refuses an in-place
            # memmap before anything is written. Once the types are
            # memoized, the walk makes no call per leaf.
            walk_kind = _MEMMAP_WALK_KIND
            leaves = _MEMMAP_WALK_LEAVES
            exact_td = _WALK_EXACT_TD
            exact_lazy = _WALK_EXACT_LAZY
            nodes = [self]
            seen = {}
            for node in nodes:
                cls = type(node)
                if cls is exact_td:
                    kind = _WALK_ENTRIES
                elif cls is exact_lazy:
                    kind = _WALK_MEMBERS
                elif cls in walk_kind:
                    kind, memmap_impl = walk_kind[cls]
                    if memmap_impl is not cls._memmap_:
                        kind = _memmap_walk_kind(cls)
                else:
                    kind = _memmap_walk_kind(cls)
                if kind >= _WALK_ENTRIES:
                    # A tensordict can hold itself through another one:
                    # expand each container once.
                    node_id = id(node)
                    if node_id in seen:
                        continue
                    seen[node_id] = None
                if kind == _WALK_ENTRIES:
                    for value in node._tensordict.values():
                        if type(value) not in leaves:
                            nodes += (value,)
                elif kind == _WALK_MEMBERS:
                    nodes += node.tensordicts
                elif kind == _WALK_TENSORDICT:
                    nodes += (node._tensordict,)
                elif kind == _WALK_SOURCE:
                    nodes += (node._source,)
                elif kind == _WALK_REFUSED:
                    if _memmap_raises_before_writing(self):
                        break
                    raise RuntimeError(
                        "Cannot build a memmap TensorDict in-place. Use memmap "
                        "or memmap_like instead."
                    )
            if prefix is None:
                # The leaves can leave their folder (#4405), and the caches
                # still hold its files: keep the writes that reach them
                nodes = []
        if num_threads > 1:
            executor = _get_shared_executor(num_threads)
            futures = []
            try:
                result, save = _memmap_top_level(
                    self,
                    prefix,
                    return_early=return_early,
                    copy_existing=copy_existing,
                    executor=executor,
                    futures=futures,
                    inplace=True,
                    like=False,
                    share_non_tensor=share_non_tensor,
                    existsok=existsok,
                    robust_key=robust_key,
                )
            except Exception:
                # #3863: let the writes already given to the threads
                # finish before the error leaves, as num_threads=0 has
                # made them
                concurrent.futures.wait(futures)
                raise
            if not return_early:
                _finish_threaded_save(save, futures, nodes)
                return result
            future = TensorDictFuture(futures, result)
            future._on_result = lambda: _complete_save(save, nodes)
            return future
        result, save = _memmap_top_level(
            self,
            prefix,
            copy_existing=copy_existing,
            inplace=True,
            futures=None,
            executor=None,
            like=False,
            share_non_tensor=share_non_tensor,
            existsok=existsok,
            robust_key=robust_key,
        )
        _complete_save(save, nodes)
        return _td_method(result, "lock_")()

    def save(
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
    ) -> Self:
        """Saves the tensordict to disk, and returns a memory-mapped copy of it.

        ``save`` (and its alias ``dumps``) calls :meth:`~.memmap` with
        ``existsok=True``. :meth:`~.memmap` documents the arguments in full.
        The tensordict is not changed. Read the files back with :meth:`~.load`.
        See :ref:`saving`.

        An entry named ``"shape"``, ``"device"`` or ``"_type"``, at any depth,
        is not restored by :meth:`~.load`, and saving it warns (see
        :meth:`~.memmap`).

        Args:
            prefix (str or Path, optional): the directory where the tensordict
                is written, one file per leaf. If ``prefix`` ends with
                ``".tdz"`` or ``archive=True``, a single archive file is
                written instead. Defaults to ``None``, which writes into the
                directory of the tensordict if it is already memory-mapped
                there, and otherwise into anonymous shared memory, which has no
                file name and lasts as long as the process.
            copy_existing (bool, optional): if ``False``, a leaf that is
                already a memory-mapped tensor with a file at another path
                raises a ``RuntimeError``. If ``True``, the file is copied to
                the new path. Defaults to ``False``.

        Keyword Args:
            num_threads (int, optional): the number of threads that write the
                files. Defaults to ``0``, which writes them in the calling
                thread.
            return_early (bool, optional): if ``True`` and ``num_threads > 1``,
                returns a :class:`~tensordict.utils.TensorDictFuture` while
                the threads write the files. Defaults to ``False``.
            share_non_tensor (bool, optional): if ``True``, non-tensor data is
                shared between the processes of the node. Keep a reference to
                the result while other processes use it (see
                :meth:`~.memmap`). Defaults to ``False``.
            robust_key (bool, optional): if ``True``, keys are percent-encoded
                in file names, so that every file stays inside ``prefix``.
                Defaults to ``True``.
            archive (bool, optional): if ``True``, writes a single archive
                file. Defaults to ``None``, which writes an archive if
                ``prefix`` ends with ``".tdz"``.
            compression (str or int, optional): the compression of the
                archive entries. Defaults to ``None``, which stores them
                uncompressed.
            atomic (bool, optional): if ``True``, the directory is written
                next to ``prefix`` and then renamed to it, so that an error or
                a crash during the write leaves ``prefix`` as it was. Not
                supported on Windows for a directory. An archive is always
                written this way.
                :meth:`~.memmap` gives the details. Defaults to ``False``.

        Returns:
            A new memory-mapped tensordict, as :meth:`~.memmap` returns.

        Examples:
            >>> import tempfile
            >>> import torch
            >>> from tensordict import TensorDict
            >>> td = TensorDict(a=torch.zeros(3), nested=TensorDict(b=torch.ones(3), batch_size=[3]), batch_size=[3])
            >>> with tempfile.TemporaryDirectory() as path:
            ...     _ = td.save(path)
            ...     loaded = TensorDict.load(path)
            ...     print((loaded == td).all())
            True
        """
        return _td_method(self, "memmap")(
            prefix=prefix,
            copy_existing=copy_existing,
            num_threads=num_threads,
            return_early=return_early,
            share_non_tensor=share_non_tensor,
            robust_key=robust_key,
            archive=archive,
            compression=compression,
            atomic=atomic,
        )

    dumps = save

    def memmap(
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
    ) -> Self:
        """Writes every leaf to a memory-mapped file and returns a new tensordict of them.

        The tensordict is not changed: the result holds new
        :class:`~tensordict.MemoryMappedTensor` leaves. Each leaf is written to
        ``<prefix>/<key>.memmap``, each nested tensordict to a subdirectory,
        and each level has a ``meta.json`` file. Read the files back with
        :meth:`~.load_memmap`. :meth:`~.save` and :meth:`~.dumps` call this
        method, and :meth:`~.memmap_` writes in place. See :ref:`saving`.

        The result is locked (see :ref:`keys-locking`): you can write into its
        leaves in place, but you cannot add, remove or replace an entry. Once
        it is unlocked, :meth:`~.is_memmap` returns ``False``.

        Args:
            prefix (str or Path, optional): the directory to write to. If it
                ends with ``".tdz"``, a single archive file is written instead
                (see ``archive``). Defaults to ``None``, which writes into the
                directory of the tensordict if it is already memory-mapped
                there, and otherwise into anonymous shared memory, which has no
                file name and lasts as long as the process.
            copy_existing (bool, optional): if ``False``, a leaf that is
                already a memory-mapped tensor with a file at another path
                raises a ``RuntimeError``, so that data on disk is not
                duplicated by accident. If ``True``, the file is copied to the
                new path. Defaults to ``False``.

        Keyword Args:
            num_threads (int, optional): the number of threads that write the
                files. ``0`` and ``1`` write them one after the other in the
                calling thread. Threads help with a few large leaves and slow
                down many small ones. Defaults to ``0``.
            return_early (bool, optional): if ``True`` and ``num_threads > 1``,
                returns a :class:`~tensordict.utils.TensorDictFuture` at once,
                while the threads write the files: ``future.result()`` waits
                for them and returns the tensordict. Not supported for an
                archive. Defaults to ``False``.
            share_non_tensor (bool, optional): if ``True``, non-tensor data is
                shared between the processes of the node, so that an in-place
                write of a non-tensor entry in one process is seen by the
                others. Many non-tensor leaves (for example a large stack of
                non-tensor data) can use up the memory. Keep a reference to the
                result in the process that made it while other processes use it.
                Once it is freed, they can read or change the non-tensor values
                of another tensordict. Defaults to ``False``.
            existsok (bool, optional): if ``False``, a file that already exists
                at the path of a leaf (or at the archive path) raises a
                ``RuntimeError``. If ``True``, it is overwritten. Defaults to
                ``True``.
            robust_key (bool, optional): if ``True``, keys are percent-encoded
                in file and directory names (``"a/b"`` is written to
                ``a%2Fb.memmap``), so that every file stays inside ``prefix``.
                If ``False``, keys are used as file names unchanged, as in the
                legacy layout: do not use it with keys you do not trust.
                ``None`` is the same as ``True``. Defaults to ``True``.
            archive (bool, optional): if ``True``, ``prefix`` is a file, and
                the tensordict is written to it as an archive: a zip file
                whose entries are the files of the directory layout, with
                uncompressed and aligned tensor payloads. Defaults to ``None``,
                which writes an archive if ``prefix`` ends with ``".tdz"``.
            compression (str or int, optional): the compression of the archive
                entries: ``"stored"``, ``"deflate"``, ``"bzip2"``, ``"lzma"``,
                or a :mod:`zipfile` constant. A compressed leaf is
                decompressed in memory when it is loaded, instead of being
                memory-mapped. Only valid for an archive. Defaults to ``None``,
                which stores the entries uncompressed.
            atomic (bool, optional): if ``True``, the files are written to a
                new directory next to ``prefix``, which is then renamed to
                ``prefix``, so that an error or a crash during the write
                leaves ``prefix`` as it was. The new directory is removed if
                the write fails (but not after a crash). An existing directory
                at ``prefix`` is replaced as a whole once the new one is
                complete, so files that the tensordict does not write are
                removed: it must be empty or hold a saved tensordict (a
                ``meta.json`` file). Readers see the old or the new directory,
                except for the short time between two renames, during which
                ``prefix`` is missing. The write needs about twice the disk
                space of the tensordict while it runs, and a leaf that is
                already memory-mapped to a file is copied, which needs
                ``copy_existing=True``. The files are not synced to the disk,
                so this guards against a killed process, not against a power
                failure. Not supported with ``return_early=True``, nor for a
                directory on Windows, where a directory that holds open files
                cannot be renamed. An archive is always written this way.
                Defaults to ``False``.

        Returns:
            A new memory-mapped tensordict, or a
            :class:`~tensordict.utils.TensorDictFuture` of it if
            ``return_early=True`` and ``num_threads > 1``.

        Raises:
            RuntimeError: if a leaf already has a file elsewhere and
                ``copy_existing=False``, if a file exists and
                ``existsok=False``, or with ``atomic=True``, if ``prefix`` is
                a non-empty directory and ``existsok=False``, or if it holds
                no saved tensordict.
            NotADirectoryError: if ``atomic=True`` and ``prefix`` is a file.
            ValueError: if ``compression`` is given without an archive, or if
                an archive or ``atomic=True`` is requested without ``prefix``.
            NotImplementedError: if ``return_early=True`` for an archive or
                with ``atomic=True``, or ``atomic=True`` for a directory on
                Windows.

        .. note::
            For an archive, the result is ``load_memmap(prefix)``, wrapped
            in the class of a :class:`~tensordict.TypedTensorDict` (and of its
            nested ``TypedTensorDict`` and ``TensorDict`` fields, as for a
            directory): its leaves are views into one
            copy-on-write mapping of the file, so in-place writes do not
            reach the file, and it is not locked. Archives are
            written in one pass, so ``num_threads`` does not speed them up. An
            existing archive is replaced by a new file: a symlink is followed,
            but other hard links keep the old content.
            :func:`~tensordict.pack_memmap` and
            :func:`~tensordict.unpack_memmap` convert between archives and
            directories.

        .. note::
            ``meta.json`` uses the names ``"shape"``, ``"device"`` and
            ``"_type"`` for the batch size, the device and the type of each
            level, so :meth:`~.load_memmap` does not restore an entry with
            one of these names, at any depth. Saving such an entry warns.
            For a directory, the tensordict returned here still holds the
            entry, but an archive, which is read back, does not. Rename the
            entry before saving to keep it.

        .. note::
            A view of a memory-mapped tensordict that does not start at the
            first row, such as ``td[1:]``, or that skips values, such as
            ``td[::2]``, cannot be written back to the directory that it maps:
            this raises an error before a file is written. Save a copy
            instead, such as ``td[1:].clone()``. Or pass
            ``copy_existing=True`` and write to another directory, or pass
            ``atomic=True`` too, which writes a new directory first (not on
            Windows). If the tensordict was loaded with ``mode="r"``, such a
            view is written back, but a transpose can leave wrong data in the
            directory, without an error, unless you pass ``atomic=True``.

        Examples:
            >>> import os
            >>> import tempfile
            >>> import torch
            >>> from tensordict import TensorDict
            >>> td = TensorDict(
            ...     obs=torch.zeros(3, 4),
            ...     next=TensorDict(reward=torch.ones(3, 1), batch_size=[3]),
            ...     batch_size=[3],
            ... )
            >>> with tempfile.TemporaryDirectory() as path:
            ...     mm = td.memmap(path)
            ...     print(type(mm["obs"]).__name__, mm.is_locked)
            ...     print(sorted(os.listdir(path)))
            MemoryMappedTensor True
            ['meta.json', 'next', 'obs.memmap']
        """
        from tensordict.base import TensorDictBase

        if archive is None:
            archive = (
                prefix is not None and Path(prefix).suffix == TENSORDICT_ARCHIVE_SUFFIX
            )
        if archive:
            if prefix is None:
                raise ValueError("A path is required to write a memmap archive.")
            if return_early:
                raise NotImplementedError(
                    "return_early is not supported when writing a memmap archive."
                )
            _save_as_archive(
                self,
                prefix,
                num_threads=num_threads,
                compression=compression,
                copy_existing=copy_existing,
                share_non_tensor=share_non_tensor,
                existsok=existsok,
                robust_key=robust_key,
            )
            # dispatch on the class recorded in the archive metadata rather
            # than type(self): some views (e.g. sub-tensordicts) are saved as
            # a different class than the one they are created from.
            # This archive was created by this process from the in-memory
            # object, so reloading its arbitrary non-tensor fields is trusted.
            return self._wrap_archive_result(
                TensorDictBase.load_memmap(prefix, allow_pickle=True)
            )
        if compression is not None:
            raise ValueError(
                "compression is only supported when writing a memmap archive "
                "(pass archive=True or use a '.tdz' prefix)."
            )
        prefix = Path(prefix) if prefix is not None else self._memmap_prefix
        if atomic:
            if return_early:
                raise NotImplementedError(
                    "return_early is not supported with atomic=True."
                )
            return _memmap_atomically(
                prefix,
                lambda path: _td_method(self, "memmap")(
                    path,
                    copy_existing=copy_existing,
                    num_threads=num_threads,
                    share_non_tensor=share_non_tensor,
                    existsok=existsok,
                    robust_key=robust_key,
                ),
                existsok=existsok,
            )

        if num_threads > 1:
            executor = _get_shared_executor(num_threads)
            futures = []
            try:
                result, save = _memmap_top_level(
                    self,
                    prefix,
                    return_early=return_early,
                    copy_existing=copy_existing,
                    executor=executor,
                    futures=futures,
                    inplace=False,
                    like=False,
                    share_non_tensor=share_non_tensor,
                    existsok=existsok,
                    robust_key=robust_key,
                )
            except Exception:
                # #3863: let the writes already given to the threads
                # finish before the error leaves, as num_threads=0 has
                # made them
                concurrent.futures.wait(futures)
                raise
            if not return_early:
                _finish_threaded_save(save, futures)
                return result
            future = TensorDictFuture(futures, result)
            future._on_result = lambda: _complete_save(save)
            return future

        result, save = _memmap_top_level(
            self,
            prefix,
            copy_existing=copy_existing,
            inplace=False,
            executor=None,
            like=False,
            futures=None,
            share_non_tensor=share_non_tensor,
            existsok=existsok,
            robust_key=robust_key,
        )
        _complete_save(save)
        # circular import: _td imports base
        from tensordict._td import _view_root

        source = _view_root(result)
        if source is not result and not source.is_locked:
            # the memory-mapped copy of a file is not locked, and a view of an
            # unlocked tensordict cannot be
            source.lock_()
        return _td_method(result, "lock_")()

    def memmap_like(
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
    ) -> Self:
        """Creates a memory-mapped tensordict with the same keys, shapes and dtypes, without copying the values.

        Use it to preallocate a large buffer on disk, then fill it with
        :meth:`~.update_` or by indexing: :meth:`~.memmap` would write every
        value first. New files are filled with zeros. A file that already
        exists at the path of a leaf (with ``existsok=True``) is mapped as it
        is and keeps its content, which lets you reopen a buffer, or its
        start with a smaller leaf. If the file is smaller than the leaf, the
        call raises a ``RuntimeError`` (since TensorDict 0.17). A file
        written with another dtype or
        shape is not detected otherwise, and its bytes are read as the new
        dtype. An archive (``".tdz"``) is always
        rebuilt with zeros. The tensordict is not changed. See
        :ref:`saving`.

        The result is locked (see :ref:`keys-locking`): you can write into its
        leaves in place, but you cannot add, remove or replace an entry. Once
        it is unlocked, :meth:`~.is_memmap` returns ``False``.

        Args:
            prefix (str or Path, optional): the directory to write to. If it
                ends with ``".tdz"``, a single archive file is written instead
                (see ``archive``). Defaults to ``None``, which allocates the
                leaves in anonymous shared memory, which has no file name and
                lasts as long as the process.
            copy_existing (bool, optional): accepted for symmetry with
                :meth:`~.memmap`. It has no effect, since no value is copied.
                Defaults to ``False``.

        Keyword Args:
            existsok (bool, optional): if ``False``, a file that already exists
                at the path of a leaf (or at the archive path) raises a
                ``RuntimeError``. If ``True``, it is reused. Defaults to
                ``True``.
            num_threads (int, optional): the number of threads that create the
                files. ``0`` and ``1`` create them one after the other in the
                calling thread. Defaults to ``0``.
            return_early (bool, optional): if ``True`` and ``num_threads > 1``,
                returns a :class:`~tensordict.utils.TensorDictFuture` at once,
                while the threads create the files: ``future.result()`` waits
                for them and returns the tensordict. Not supported for an
                archive. Defaults to ``False``.
            share_non_tensor (bool, optional): if ``True``, non-tensor data is
                shared between the processes of the node, so that an in-place
                write of a non-tensor entry in one process is seen by the
                others. Many non-tensor leaves (for example a large stack of
                non-tensor data) can use up the memory. Keep a reference to the
                result in the process that made it while other processes use it.
                Once it is freed, they can read or change the non-tensor values
                of another tensordict. Defaults to ``False``.
            robust_key (bool, optional): if ``True``, keys are percent-encoded
                in file and directory names (``"a/b"`` is written to
                ``a%2Fb.memmap``), so that every file stays inside ``prefix``.
                If ``False``, keys are used as file names unchanged, as in the
                legacy layout: do not use it with keys you do not trust.
                ``None`` is the same as ``True``. Defaults to ``True``.
            archive (bool, optional): if ``True``, ``prefix`` is a file, and a
                zero-filled archive is created there and loaded back with
                ``load_memmap(prefix, mode="r+")`` (wrapped in the class of a
                :class:`~tensordict.TypedTensorDict`, as for a directory), so
                that in-place writes into the result reach the archive. Nested
                tensors are not supported.
                Defaults to ``None``, which creates an archive if ``prefix``
                ends with ``".tdz"``.

        Returns:
            A new memory-mapped tensordict, or a
            :class:`~tensordict.utils.TensorDictFuture` of it if
            ``return_early=True`` and ``num_threads > 1``.

        .. note::
            For an archive, the result is not locked, and in-place writes do
            not update the CRC-32 checksums of the zip entries. Call
            :func:`~tensordict.refresh_archive_checksums` before you give the
            archive to a tool that checks them, such as ``unzip``.

        Examples:
            >>> import torch
            >>> from tensordict import TensorDict
            >>> td = TensorDict({
            ...     "a": torch.zeros((3, 64, 64), dtype=torch.uint8),
            ...     "b": torch.zeros(1, dtype=torch.int64),
            ... }, batch_size=[]).expand(1_000)  # expand does not allocate new memory
            >>> import tempfile
            >>> with tempfile.TemporaryDirectory() as path:
            ...     buffer = td.memmap_like(path)
            ...     print(buffer.is_memmap(), buffer["a"].shape)
            True torch.Size([1000, 3, 64, 64])

        """
        from tensordict.base import TensorDictBase

        if archive is None:
            archive = (
                prefix is not None and Path(prefix).suffix == TENSORDICT_ARCHIVE_SUFFIX
            )
        if archive:
            if prefix is None:
                raise ValueError("A path is required to write a memmap archive.")
            if return_early:
                raise NotImplementedError(
                    "return_early is not supported when writing a memmap archive."
                )
            _make_archive_like(
                self,
                prefix,
                num_threads=num_threads,
                copy_existing=copy_existing,
                share_non_tensor=share_non_tensor,
                existsok=existsok,
                robust_key=robust_key,
            )
            # This archive was created by this process from the in-memory
            # object, so reloading its arbitrary non-tensor fields is trusted.
            return self._wrap_archive_result(
                TensorDictBase.load_memmap(prefix, mode="r+", allow_pickle=True)
            )
        # Without a prefix, the result lives in new anonymous memory: falling
        # back to self._memmap_prefix would reopen the source's files.
        if prefix is not None:
            prefix = Path(prefix)
        if num_threads > 1:
            executor = _get_shared_executor(num_threads)
            futures = []

            # we create an empty copy of self
            # This is because calling MMapTensor.from_tensor(mmap_tensor) does nothing
            # if both are in filesystem
            input = _td_method(self, "apply")(
                _memmap_like_stand_in, named=True, nested_keys=True
            )
            try:
                result, save = _memmap_top_level(
                    input,
                    prefix,
                    return_early=return_early,
                    copy_existing=copy_existing,
                    executor=executor,
                    futures=futures,
                    inplace=False,
                    like=True,
                    share_non_tensor=share_non_tensor,
                    existsok=existsok,
                    robust_key=robust_key,
                )
            except Exception:
                # #3863: let the writes already given to the threads
                # finish before the error leaves, as num_threads=0 has
                # made them
                concurrent.futures.wait(futures)
                raise
            if not return_early:
                _finish_threaded_save(save, futures)
                return result
            future = TensorDictFuture(futures, result)
            future._on_result = lambda: _complete_save(save)
            return future

        input = _td_method(self, "apply")(
            _memmap_like_stand_in, named=True, nested_keys=True
        )
        result, save = _memmap_top_level(
            input,
            prefix,
            copy_existing=copy_existing,
            inplace=False,
            like=True,
            executor=None,
            futures=None,
            share_non_tensor=share_non_tensor,
            existsok=existsok,
            robust_key=robust_key,
        )
        _complete_save(save)
        return _td_method(result, "lock_")()

    def _wrap_archive_result(self, result: TensorDictBase) -> TensorDictBase:
        """Gives the result of an archive write the classes that a directory write returns (#3324).

        :meth:`memmap` and :meth:`memmap_like` call it after they wrote a
        ``.tdz`` archive and reloaded it with ``load_memmap``, which returns
        the class recorded in the archive. ``result`` is that reloaded
        tensordict, backed by the archive. A class whose directory write keeps
        its own class wraps ``result`` in it, without copying data, and
        returns it; the default returns ``result`` unchanged.
        """
        return result

    @classmethod
    def load(cls, prefix: str | Path, *args, **kwargs) -> Self:
        """Loads a tensordict that :meth:`~.save` or :meth:`~.memmap` wrote to disk.

        ``load`` calls :meth:`~.load_memmap`, which documents the other
        arguments, such as ``device``, ``mode``, ``subpath`` and
        ``allow_pickle``. The leaves of the result read the files lazily. See
        :ref:`saving`.

        Args:
            prefix (str or Path): the directory, or the archive file, to read.
            *args: passed to :meth:`~.load_memmap`.
            **kwargs: passed to :meth:`~.load_memmap`.

        Examples:
            >>> import tempfile
            >>> import torch
            >>> from tensordict import TensorDict
            >>> td = TensorDict(a=torch.arange(3), batch_size=[3])
            >>> with tempfile.TemporaryDirectory() as path:
            ...     _ = td.save(path)
            ...     loaded = TensorDict.load(path)
            ...     print(loaded["a"], loaded.batch_size)
            MemoryMappedTensor([0, 1, 2]) torch.Size([3])
        """
        return cls.load_memmap(prefix, *args, **kwargs)

    @classmethod
    def load_memmap(
        cls,
        prefix: str | Path,
        device: torch.device | None = None,
        non_blocking: bool = False,
        *,
        out: TensorDictBase | None = None,
        robust_key: bool | None = True,
        subpath: NestedKey | None = None,
        mode: str | None = None,
        num_threads: int = 0,
        allow_pickle: bool | None = None,
    ) -> Self:
        """Loads a tensordict that :meth:`~.memmap` or :meth:`~.save` wrote, from a directory or an archive.

        The leaves of the result read the files lazily: from a directory, each
        leaf is a :class:`~tensordict.MemoryMappedTensor` of its file, and from
        an archive, each leaf is a view into one memory map of the archive.
        Only the pages of the leaves that you use are read from disk. The
        result has the class that was saved (a tensorclass is loaded as that
        tensorclass), and it is not locked. :meth:`~.load` is this method. See
        :ref:`saving`.

        Args:
            prefix (str or Path): the directory to read, or an archive file
                written by ``save(..., archive=True)``, by a ``".tdz"`` prefix,
                or by :func:`~tensordict.pack_memmap`.
            device (torch.device, str or int, optional): the device of the
                result. The leaves are copied to it, which reads the files,
                unless it is the CPU.
                With ``"meta"``, no file is read: the leaves are meta tensors,
                which show the structure and size of the data. Defaults to
                ``None``, which keeps the leaves on the CPU, memory-mapped.
            non_blocking (bool, optional): if ``True``, does not synchronize
                the device after the copies to ``device``. Defaults to
                ``False``.

        Keyword Args:
            out (TensorDictBase, optional): a tensordict to load the data into.
                Its nested tensordicts are reused, but its leaves are replaced
                by the loaded tensors, so their storage is not reused. Its keys
                that are not in the saved data are removed. If ``out`` has a
                device, the data is loaded on it, and another ``device`` raises
                a ``ValueError``. To write the data into the storage of
                ``out``, use
                ``out.update_(TensorDict.load_memmap(prefix, device=device))``.
                A saved lazy stack is returned as a new lazy stack, and only
                the rows that ``out`` holds as tensordicts are loaded in place.
                Defaults to ``None``.
            robust_key (bool, optional): if ``True``, reads the
                percent-encoded file names that :meth:`~.memmap` writes by
                default, and falls back to the legacy names of keys that are
                safe file names. If ``False``, reads the legacy layout only.
                ``None`` is the same as ``True``. Defaults to ``True``.
            subpath (NestedKey or str, optional): the nested tensordict to
                load, as a nested key (``("module", "0")``) or as a
                ``"/"``-separated path (``"module/0"``). Only that subtree is
                read, from a directory or an archive. A nested key reaches the
                entries of a saved tensorclass as ``obj.get(key)`` does.
                Defaults to ``None``, which loads the whole tensordict.
            mode (str, optional): how the files are mapped. With ``"r"``, the
                mapping is copy-on-write: in-place writes into the leaves stay
                in the memory of this process, and the files do not change.
                For a directory, a pickled copy (a :mod:`multiprocessing`
                queue, a spawned worker) or a :func:`torch.save` of the result
                reads the files, without these writes: send or save
                ``clone()`` to keep them. With ``"r+"``, in-place writes
                reach the files, and a file that the process cannot
                write raises a ``PermissionError``. Defaults to ``None``, which
                maps an archive as with ``"r"``, and each file of a directory
                as with ``"r+"`` if the process can write it, and as with
                ``"r"`` otherwise. See the note below.
            num_threads (int, optional): the number of threads that decompress
                the leaves of a compressed archive. It has no effect on an
                uncompressed archive or a directory. Defaults to ``0``, which
                decompresses them one after the other.
            allow_pickle (bool, optional): whether non-tensor data saved with
                :mod:`pickle` may be loaded. Pickle can run arbitrary code: pass
                ``True`` only for data you trust, and ``False`` for other data,
                which raises a ``RuntimeError`` on pickled data. Defaults to
                ``None``, which raises as ``False`` does (until TensorDict
                0.16, it loaded pickled data with a ``FutureWarning``). Data
                saved without pickle loads with any value.

        Returns:
            The loaded tensordict, or ``out`` if it is given.

        Raises:
            ValueError: if ``prefix`` is a file that is not an archive, if
                ``subpath`` names no saved tensordict, or if ``mode`` is not
                ``None``, ``"r"`` or ``"r+"``.

        .. note::
            Load with ``mode="r"`` data that you only read: on some network
            file systems (for example Lustre), page faults on a shared
            writable mapping take write locks, so readers on different nodes
            block each other. On Linux, a copy-on-write mapping counts against
            the memory commit limit, so a file larger than RAM plus swap can
            fail to map with ``"r"``. With ``"r"``, :meth:`~.memmap_` without a
            prefix does not write back to ``prefix``.

        .. note::
            Only tensors are mapped: an in-place write of a string or another
            non-tensor entry stays in memory, whatever the ``mode``. To write
            these entries to the files of a directory too, load with the
            default ``mode``, and call ``memmap_(prefix)`` on the result. For
            an archive, save it again.

        .. note::
            An archive opened with ``mode="r+"`` must have uncompressed,
            aligned payloads (as written by tensordict without
            ``compression``) and no nested tensor. In-place writes do not
            update the CRC-32 checksums of its entries: ``load_memmap`` does
            not check them, but call
            :func:`~tensordict.refresh_archive_checksums` before you give the
            archive to a tool that does, such as ``unzip``.

        Examples:
            >>> import tempfile
            >>> import torch
            >>> from tensordict import TensorDict
            >>> td = TensorDict(a=torch.zeros(3), nested=TensorDict(b=torch.ones(3)))
            >>> with tempfile.TemporaryDirectory() as path:
            ...     _ = td.memmap(path)
            ...     loaded = TensorDict.load_memmap(path)
            ...     print((loaded == td).all(), type(loaded["a"]).__name__)
            ...     # load one nested tensordict
            ...     print(TensorDict.load_memmap(path, subpath="nested")["b"])
            ...     # read the structure without reading the data
            ...     print(TensorDict.load_memmap(path, device="meta")["a"].device)
            True MemoryMappedTensor
            MemoryMappedTensor([1., 1., 1.])
            meta

            With a ``FakeTensorMode`` active, the leaves are fake tensors and
            no file is read:

            >>> from torch._subclasses import FakeTensorMode
            >>> with tempfile.TemporaryDirectory() as path:
            ...     _ = td.memmap(path)
            ...     with FakeTensorMode():
            ...         print(type(TensorDict.load_memmap(path)["a"]).__name__)
            FakeTensor

        """
        if mode not in (None, "r", "r+"):
            raise ValueError(f"mode must be 'r', 'r+' or None, got {mode!r}.")
        if allow_pickle is not None and not isinstance(allow_pickle, bool):
            raise TypeError("allow_pickle must be a bool or None.")
        metadata = None
        if not isinstance(prefix, _ArchivePath):
            # nested (recursive) calls pass _ArchivePath instances directly
            prefix = Path(prefix)
            if subpath is None:
                # The common case is a directory: read its metadata first and
                # look for an archive file only if that fails. This saves a
                # stat per (nested) tensordict, a metadata-server round trip
                # on network file systems.
                try:
                    metadata = _load_metadata(prefix)
                except OSError:
                    pass
            if metadata is None and prefix.is_file():
                if not is_memmap_archive(prefix):
                    raise ValueError(
                        f"{prefix} is a file but not a memory-mapped tensordict "
                        f"archive (expected a zip file with a top-level meta.json "
                        f"entry)."
                    )
                prefix = _ArchivePath.root(prefix, writable=mode == "r+")
        if subpath is not None:
            if isinstance(subpath, str):
                # "/"-separated path form
                subpath = tuple(part for part in subpath.split("/") if part)
            else:
                # NestedKey form: normalize arbitrary nesting, e.g.
                # ("module", ("0", "sub")) -> ("module", "0", "sub")
                subpath = _unravel_key_to_tuple(subpath)
                if not subpath:
                    raise ValueError(
                        "subpath must be a string path or a (nested) tuple of strings."
                    )
            for part in subpath:
                effective_robust_key = _get_robust_key_setting_with_warning(
                    part, robust_key
                )
                safe_part = _encode_key_for_filesystem(
                    part, robust=effective_robust_key
                )
                if (
                    part != "_tensordict"
                    and not (prefix / safe_part).exists()
                    and (prefix / "_tensordict" / "meta.json").exists()
                    and _is_saved_tensorclass(prefix)
                ):
                    # A tensorclass saves its content under _tensordict:
                    # resolve the nested key as tensorclass.get(key) does.
                    prefix = prefix / "_tensordict"
                candidate = prefix / safe_part
                if (
                    effective_robust_key
                    and not (candidate / "meta.json").exists()
                    and _is_safe_legacy_key(part, is_collection=True)
                ):
                    legacy_candidate = prefix / part
                    if (legacy_candidate / "meta.json").exists():
                        candidate = legacy_candidate
                prefix = candidate
            if not (prefix / "meta.json").exists():
                raise ValueError(
                    f"No tensordict found under subpath {'/'.join(subpath)!r} "
                    f"(missing meta.json in {prefix})."
                )
        if num_threads > 1 and isinstance(prefix, _ArchivePath):
            # Defer decompression until a leaf is actually materialized so
            # meta-device and FakeTensor loads remain metadata-only.
            prefix.reader.schedule_compressed_prefetch(prefix.at, num_threads)

        if metadata is None:
            metadata = _load_metadata(prefix)
        type_name = metadata["_type"]
        # The identifier of the class, written since format version 1. Prefer
        # it to _type, which names the private module of built-in classes.
        class_id = metadata.get("_class")
        if device is not None:
            device = torch.device(device)
        current_definition = False
        if type_name in _SAVED_VIEW_TYPES:
            other_cls = _SavedView
        elif type_name != str(cls) and class_id != _class_id(cls):
            import tensordict

            accepted_classes = tensordict.base._ACCEPTED_CLASSES
            other_cls = None
            if class_id is not None:
                other_cls = next(
                    (c for c in accepted_classes if _class_id(c) == class_id), None
                )
            if other_cls is None:
                other_cls = next(
                    (c for c in accepted_classes if str(c) == type_name), None
                )
            # A name defined more than once matches any of its definitions:
            # the default tensorclass loader picks the current one if the
            # loaded fields fit it. (The tensorclass decorator shadows the
            # tensordict.tensorclass module attribute.)
            current_definition = (
                out is None
                and other_cls is not None
                and (other_cls.__module__, other_cls.__qualname__)
                in tensordict.base._REDEFINED_CLASSES
                and getattr(other_cls._load_memmap, "__func__", None)
                is sys.modules["tensordict.tensorclass"]._load_memmap
            )
            if other_cls is None:
                # The saved name includes the module, which differs when the
                # class was saved from __main__ (a script or a notebook): use
                # the class load_memmap is called on if its qualname matches.
                # The module and the qualname cannot be told apart in general,
                # but __main__ is never a package and no module path contains
                # "<locals>".
                saved_name = type_name.removeprefix("<class '").removesuffix("'>")
                saved_module = saved_name.removesuffix(f".{cls.__qualname__}")
                if (
                    saved_module == saved_name
                    or saved_module.startswith("__main__.")
                    or "<locals>" in saved_module
                ):
                    raise RuntimeError(
                        f"Could not find the class {saved_name} saved in "
                        f"{prefix}. Import the module that defines it, or call "
                        f"{saved_name.rpartition('.')[2]}.load_memmap() instead "
                        f"of {cls.__qualname__}.load_memmap()."
                    )
                other_cls = cls
        else:
            other_cls = cls
        load_kwargs = {
            "device": device,
            "out": out,
            "robust_key": robust_key,
        }
        if current_definition:
            load_kwargs["current_definition"] = True
        # Avoid changing the default call contract of third-party registered
        # tensor collection loaders. They only see the new private keywords
        # when the caller explicitly selects a pickle policy, or a mode for
        # the files of a directory (an archive is mapped once, above).
        if allow_pickle is not None:
            load_kwargs["allow_pickle"] = allow_pickle
        if mode is not None and not isinstance(prefix, _ArchivePath):
            load_kwargs["mode"] = mode
        token = None
        if _LOAD_COMPLETED_SAVE.get() is None and not _is_tensorclass(other_cls):
            # The top-level meta.json, which records the save whose lazy
            # stacks are complete (#3579). That of a tensorclass is in
            # _tensordict, which is loaded next.
            completed_save = metadata.get("_completed_save")
            token = _LOAD_COMPLETED_SAVE.set(
                completed_save if isinstance(completed_save, str) else ""
            )
            view_token = _SAVED_VIEW_LOAD.set([False])
        try:
            out = other_cls._load_memmap(prefix, metadata, **load_kwargs)
        finally:
            if token is not None:
                _LOAD_COMPLETED_SAVE.reset(token)
                _SAVED_VIEW_LOAD.reset(view_token)
        if (
            not non_blocking
            and device is not None
            and device.type not in ("meta", "cuda")
        ):
            out._sync_all()
        return out

    @classmethod
    def _load_memmap(
        cls,
        prefix: Path,
        metadata: dict,
        device: torch.device | None = None,
        out=None,
        *,
        robust_key,
        allow_pickle: bool | None = None,
        mode: str | None = None,
    ):
        # A class that has no memmap layout of its own (a store, a
        # PersistentTensorDict, TensorDictParams) loads a TensorDict.
        from tensordict._td import TensorDict

        return TensorDict._load_memmap(
            prefix,
            metadata,
            device,
            out,
            robust_key=robust_key,
            allow_pickle=allow_pickle,
            mode=mode,
        )

    def load_memmap_(
        self,
        prefix: str | Path,
        robust_key: bool | None = True,
        *,
        allow_pickle: bool | None = None,
        mode: str | None = None,
    ):
        """Loads a saved tensordict into the tensordict, and returns ``self``.

        Calls :meth:`~.load_memmap` with ``out=self``. The tensordict and its
        nested tensordicts are reused, but each leaf is replaced by the loaded
        tensor, so its storage is not reused. Keys that are not in the saved
        data are removed. To write the data into the existing storage, use
        ``td.update_(TensorDict.load_memmap(prefix, device=td.device))``
        instead.

        If the tensordict is memory-mapped, it is unlocked for the load, then
        memory-mapped again into the loaded directory, which locks it. If the
        data has no directory (an archive, or ``mode="r"``), the tensordict
        stays unlocked and is no longer memory-mapped.

        Args:
            prefix (str or Path): the directory, or the ``".tdz"`` archive
                file, to read.
            robust_key (bool, optional): the key encoding used when the data
                was saved. See :meth:`~.memmap`. Defaults to ``True``.

        Keyword Args:
            allow_pickle (bool, optional): whether non-tensor data saved with
                :mod:`pickle` may be loaded. Pickle can run arbitrary code: pass
                ``True`` only for data you trust. Defaults to ``None``, which
                raises a ``RuntimeError`` on pickled data, as ``False`` does.
                See :meth:`~.load_memmap`.
            mode (str, optional): how the files are mapped: ``"r"``, ``"r+"``
                or ``None``. See :meth:`~.load_memmap`. Defaults to ``None``.

        Raises:
            RuntimeError: if the files of a dense save are loaded into a lazy
                stack, and the tensordict that is or holds it is memory-mapped.
                The data is loaded and the saved files do not change, but the
                tensordict is left unlocked.
                Call :meth:`~.unlock_` before the load to avoid the error.
            RuntimeError: if a lazy stack was saved, and the tensordict does
                not hold its rows, as a lazy stack along the same dim does.
                The saved files do not change. A memory-mapped tensordict is
                unlocked, and no longer memory-mapped, but :meth:`~.memmap_`
                without a prefix still saves its old entries into its own
                directory.

        Examples:
            >>> import tempfile
            >>> import torch
            >>> from tensordict import TensorDict
            >>> with tempfile.TemporaryDirectory() as path:
            ...     _ = TensorDict(a=torch.ones(3)).save(path)
            ...     td = TensorDict(a=torch.zeros(3), b=torch.zeros(3))
            ...     out = td.load_memmap_(path)
            ...     print(out is td, list(td.keys()), td["a"])
            True ['a'] MemoryMappedTensor([1., 1., 1.])
        """
        is_memmap = self.is_memmap()
        if is_memmap:
            self.unlock_()
        loaded = self.load_memmap(
            prefix=prefix,
            device=self.device,
            out=self,
            robust_key=robust_key,
            allow_pickle=allow_pickle,
            mode=mode,
        )
        if loaded is not self:
            from tensordict.tensorclass import _holds_loaded

            if not _holds_loaded(self, loaded):
                # #4128: memmap_() would save the old entries over the loaded ones
                raise RuntimeError(
                    f"The {type(loaded).__name__} saved in {os.fspath(prefix)!r} can't "
                    f"be loaded in place into this {type(self).__name__}. "
                    "TensorDict.load_memmap(path) returns the saved data."
                )
        # Without a directory (archive, lazy stack, mode="r"), memmap_() would
        # copy every leaf into memory: leave the tensordict unlocked instead.
        if is_memmap and self._memmap_prefix is not None:
            from tensordict._lazy import _raise_if_loaded_from_dense

            _raise_if_loaded_from_dense(self, self._memmap_prefix)
            self.memmap_()
        return self

    def memmap_refresh_(self, *, allow_pickle: bool | None = None):
        """Reloads the tensordict from its :attr:`~.saved_path`, and returns ``self``.

        Use it when another process has changed the files: added or removed
        entries, or written non-tensor data. It calls :meth:`~.load_memmap_`
        on :attr:`~.saved_path`, then memory-maps the tensordict there again.

        Keyword Args:
            allow_pickle (bool, optional): whether non-tensor data saved with
                :mod:`pickle` may be loaded. See :meth:`~.load_memmap`.
                Defaults to ``None``.

        Raises:
            RuntimeError: if the tensordict is not memory-mapped in a
                directory, for example a tensordict returned by
                :meth:`~.load_memmap` (for which :meth:`~.is_memmap` returns
                ``False``) or by ``memmap()`` without a prefix. Also if a lazy
                stack was saved there since, as in :meth:`~.load_memmap_`.

        Examples:
            >>> import tempfile
            >>> import torch
            >>> from tensordict import TensorDict
            >>> with tempfile.TemporaryDirectory() as path:
            ...     td = TensorDict(a=torch.zeros(3)).memmap(path)
            ...     _ = TensorDict(a=torch.ones(3), b=torch.ones(3)).memmap(path)
            ...     _ = td.memmap_refresh_()
            ...     print(sorted(td.keys()), td["a"])
            ['a', 'b'] MemoryMappedTensor([1., 1., 1.])
        """
        if not self.is_memmap() or self._memmap_prefix is None:
            raise RuntimeError(
                "Cannot refresh a TensorDict that is not memory mapped or has no path associated."
            )
        return self.load_memmap_(
            prefix=self.saved_path,
            allow_pickle=allow_pickle,
        )

    def _to_consolidated(
        self, *, device, pin_memory, num_threads, non_blocking, inplace
    ):
        if num_threads is None:
            # unspecified num_threads should mean 0
            num_threads = 0
        consolidated = self._consolidated
        storage = consolidated["storage"]
        if pin_memory:
            storage = storage.pin_memory()
        storage_cast = storage.to(device, non_blocking=True)
        untyped_storage = storage_cast.untyped_storage()

        def set_(x):
            if x.is_nested:
                from torch._subclasses.fake_tensor import FakeTensor
                from torch._subclasses.functional_tensor import FunctionalTensor
                from torch.nested._internal.nested_tensor import (
                    _tensor_symint_registry,
                    NestedTensor,
                )
                from torch.nested._internal.ops import extract_kwargs

                if x.layout != torch.jagged:
                    raise RuntimeError(
                        "to(device) with nested tensors that do not have a jagged layout is not implemented yet. "
                        "Please raise an issue on GitHub."
                    )
                kwargs = extract_kwargs(x)
                values = x._values
                lengths = x._lengths
                offsets = x._offsets
                kwargs["offsets"] = set_(offsets)
                if lengths is not None:
                    kwargs["lengths"] = set_(lengths)
                    ragged_source = lengths
                else:
                    ragged_source = offsets
                new_thing = kwargs.get("lengths", kwargs.get("offsets"))
                if isinstance(new_thing, (FakeTensor, FunctionalTensor)):
                    from torch._subclasses.functional_tensor import (
                        mb_unwrap_functional_tensor,
                    )

                    # Temporary hack until we have the union find
                    tgt = mb_unwrap_functional_tensor(new_thing)
                    src = mb_unwrap_functional_tensor(ragged_source)
                    tgt.nested_int_memo = src.nested_int_memo
                elif new_thing is not None:
                    _tensor_symint_registry[new_thing] = _tensor_symint_registry[
                        ragged_source
                    ]

                return NestedTensor(
                    set_(values),
                    **kwargs,
                )
            storage_offset = x.storage_offset()
            stride = x.stride()
            return x.new_empty(0, device=device).set_(
                untyped_storage,
                size=x.shape,
                stride=stride,
                storage_offset=storage_offset,
            )

        if inplace:
            # A consolidated tensordict is locked. Every leaf moves to the new
            # storage, so the keys and the consolidation stay intact: unlock
            # it for the move, and lock it again below.
            self.unlock_()
            out = self
        else:
            out = None

        result = self._fast_apply(
            set_,
            device=torch.device(device),
            num_threads=num_threads,
            out=out,
            checked=True,
        )
        if not is_compiling():
            # set_ calls itself, so it is in a reference cycle with its
            # closure, which holds the new storage: break the cycle, or the
            # storage would outlive the result until the garbage collector
            # runs. Not under torch.compile, which cannot always trace this del.
            del set_
        if inplace:
            # A lazy stack returns a new stack of its rebound tensordicts
            result = self
        result._consolidated = {"storage": storage_cast}
        if "stale" in consolidated:
            # the strings in the metadata are old
            result._consolidated["stale"] = consolidated["stale"]
        if "metadata" in consolidated:
            # faster than deepcopy
            def copy_dict(d):
                return {
                    k: v if not isinstance(v, dict) else copy_dict(v)
                    for k, v in d.items()
                }

            result._consolidated["metadata"] = copy_dict(consolidated["metadata"])
            if not is_compiling():
                # copy_dict calls itself too
                del copy_dict
        # Ensure the result remains locked to maintain consolidated state integrity
        result.lock_()
        if non_blocking in (False, None):
            # meta tensors hold no data, so the meta device needs no sync either
            if device.type not in ("cpu", "meta") and non_blocking is False:
                # sending to non-cpu device force sync
                non_cpu_device = device
            elif storage.device.type not in ("cpu", "meta"):
                # sending from non-cpu device: need sync unless intentionally not asked for
                non_cpu_device = storage.device.type
            else:
                non_cpu_device = None
            if non_cpu_device is not None:
                device_type = _get_available_device_type()
                device_module = _get_device_module(device_type)
                if device_type == "cuda" and hasattr(device_module, "current_stream"):
                    stream = device_module.current_stream(non_cpu_device)
                    _sync_cuda_transfer(stream)
                elif device_type == "tpu":
                    # torch.tpu.current_stream raises if it is called from outside
                    # of torch
                    torch.accelerator.current_stream(non_cpu_device).synchronize()
                elif hasattr(device_module, "current_stream"):
                    device_module.current_stream(non_cpu_device).synchronize()
                else:
                    # Some device modules, such as torch.mps, don't have current_stream attr
                    device_module.synchronize()

        return result


def _consolidated_metadata_json(metadata: dict) -> bytes:
    """Encodes the metadata of a consolidated tensordict as the json bytes of its file."""
    try:
        metadata_json = json.dumps(_tensorclass_names_in_metadata(metadata))
    except TypeError as e:
        raise RuntimeError(
            "Failed to convert the metadata to json. "
            "This is usually due to a nested class that is unaccounted for by the serializer, "
            "such as custom TensorClass. "
            "If you encounter this error, please file an issue on github."
        ) from e
    return metadata_json.encode("utf-8")


@_disable_compile
def _consolidate_eager(td, filename, **kwargs):
    """Runs ``consolidate(filename, **kwargs)`` on ``td`` outside of ``torch.compile``.

    It calls ``_Serialization.consolidate`` rather than ``td.consolidate``, so a
    subclass whose ``consolidate`` calls ``super()`` does not run twice.
    """
    return _Serialization.consolidate(td, filename, **kwargs)


def _tensorclass_names_in_metadata(metadata: dict) -> dict:
    """Returns a copy of consolidated ``metadata`` that records each tensorclass type as ``str(cls)``, as ``meta.json`` does."""
    result = dict(metadata)
    cls = result["cls"]
    if isinstance(cls, type) and (_is_tensorclass(cls) or _is_packed(cls)):
        result["cls"] = str(cls)
    for key, value in metadata.items():
        if key not in ("cls_metadata", "non_tensors", "leaves") and isinstance(
            value, dict
        ):
            result[key] = _tensorclass_names_in_metadata(value)
    return result


def _file_id(filename) -> tuple[int, int, int] | None:
    """Identifies the file at ``filename``, or returns ``None`` if there is none.

    A consolidated tensordict only rewrites the metadata of the file it was
    written to: the path may since name another file, or no file at all.
    """
    try:
        stat = os.stat(filename)
    except OSError:
        return None
    return stat.st_dev, stat.st_ino, stat.st_size


# #3920: a folder whose entry N opens the file of descriptor N, if the platform
# has one. Not on Windows, where "/dev/fd" would be an ordinary folder.
_FD_DIR = (
    None
    if os.name == "nt"
    else next((d for d in ("/proc/self/fd", "/dev/fd") if os.path.isdir(d)), None)
)


def _consolidated_data_region(filename) -> tuple[dict, torch.Tensor] | None:
    """Reads the metadata of a consolidated file and maps its data region alone.

    torch.save stores the size of a leaf's storage as a whole number of
    elements, so the leaves of a file whose size is not a multiple of 16
    bytes must not view a map of the whole file (#3920).

    The footer is read from the open file and the data region is mapped
    through its descriptor, so both come from one file even if the path is
    replaced meanwhile. On Windows, which has no such path but where an open
    file cannot be replaced, the path is mapped and checked again. Elsewhere
    without such a path, the path could name another file by the time it is
    mapped, so ``None`` is returned at once.

    Returns ``None``, for the caller to map the whole file as before and
    raise its errors, if the file cannot be read, its footer is not valid, or
    the path stops naming the file that was opened.
    """
    if _FD_DIR is None and os.name != "nt":
        return None
    filename = str(filename)
    try:
        stat = os.stat(filename)
        file_id = stat.st_dev, stat.st_ino, stat.st_size
        with open(filename, "rb") as f:
            fstat = os.fstat(f.fileno())
            if (fstat.st_dev, fstat.st_ino, fstat.st_size) != file_id:
                return None
            if stat.st_size < 8:
                return None
            f.seek(stat.st_size - 8)
            metadata_size = int.from_bytes(f.read(8), sys.byteorder, signed=True)
            if not 0 <= metadata_size <= stat.st_size - 8:
                return None
            data_size = stat.st_size - 8 - metadata_size
            if data_size:
                # The map ends in the footer, at a multiple of 16 bytes: a file
                # written in place over a larger one has a gap of any size
                # between its leaves and its footer.
                data = torch.from_file(
                    filename if _FD_DIR is None else f"{_FD_DIR}/{f.fileno()}",
                    dtype=torch.uint8,
                    size=data_size + -data_size % 16,
                    device=torch.device("cpu"),
                )[:data_size]
            else:
                # shared, as a view of a file map is
                data = torch.empty(
                    0, dtype=torch.uint8, device=torch.device("cpu")
                ).share_memory_()
            if _FD_DIR is None and _file_id(filename) != file_id:
                return None
            f.seek(data_size)
            metadata = json.loads(f.read(metadata_size))
    except (OSError, RuntimeError, ValueError):
        # UnicodeDecodeError and JSONDecodeError are ValueErrors
        return None
    return metadata, data


def _replace_existing_file(filename) -> int:
    """Puts an empty file at ``filename`` if the file there is not empty.

    Returns the size of the file that is still there and will be written in
    place, and 0 if the file at ``filename`` is new, replaced or empty.

    ``torch.from_file`` does not shrink a file, so the footer written at the
    end of the map would not be at the end of a larger file. A new file also
    leaves the old one intact for the tensordicts that map it: a source that
    views it is read intact, and an older result cannot write its metadata
    over the new file, whose id differs (#3197). A symlink
    keeps pointing at the new file. If the file cannot be replaced, for
    example on Windows while it is open, it is written in place as before.
    A file the caller cannot write is left as it is, so that writing to it
    fails as before instead of replacing it.
    """
    try:
        size = os.path.getsize(filename)
    except OSError:
        return 0
    try:
        if not size or not os.access(filename, os.W_OK):
            return size
        target = os.path.realpath(filename)
        # A sibling is on the same file system, so a rename moves it into place.
        fd, tmp = tempfile.mkstemp(prefix=".tdtmp-", dir=os.path.dirname(target))
    except OSError:
        return size
    os.close(fd)
    try:
        shutil.copymode(target, tmp)
        os.replace(tmp, target)
    except OSError:
        os.unlink(tmp)
        return size
    return 0


def _may_map_file(
    tensor: torch.Tensor, file_id: tuple[int, int, int] | None, filesize: int
) -> bool:
    """Whether the CPU ``tensor`` may be a map of the file ``file_id``, of ``filesize`` bytes.

    ``file_id`` is what :func:`_file_id` returns for the file, or ``None``.
    The storage of a file map cannot be resized and is no larger than the
    file. A :class:`~tensordict.MemoryMappedTensor` of another file is not
    one: as :func:`os.path.samefile` does, its file is compared by device and
    inode, with one ``os.stat`` per leaf.
    """
    try:
        storage = tensor.untyped_storage()
    except NotImplementedError:
        # a sparse tensor or a torch.func wrapper has no storage to look at:
        # it is read where it is, as before
        return False
    if storage.resizable() or storage.nbytes() > filesize:
        return False
    mapped = getattr(tensor, "_filename", None)
    if mapped is not None and file_id is not None:
        try:
            stat = os.stat(mapped)
        except OSError:
            pass
        else:
            return (stat.st_dev, stat.st_ino) == file_id[:2]
    return True


def _consolidated_metadata_size(filename) -> int:
    """Reads the size of the metadata from the last 8 bytes of a consolidated file.

    Returns 0 if the file cannot be read, and any number for another kind of file.
    """
    try:
        with open(filename, "rb", buffering=0) as f:
            f.seek(-8, os.SEEK_END)
            return int.from_bytes(f.read(8), sys.byteorder, signed=True)
    except OSError:
        return 0


def _write_consolidated_metadata(filename, metadata: dict, data_size: int) -> None:
    """Rewrites the metadata that follows the ``data_size`` bytes of leaves in a consolidated file."""
    metadata_json = _consolidated_metadata_json(metadata)
    # Pad a shorter json with spaces rather than shrink the file, which the
    # tensordict maps
    metadata_json = metadata_json.ljust(os.path.getsize(filename) - data_size - 8)
    len_metadata = torch.tensor([len(metadata_json)], dtype=torch.int64)
    with open(filename, "r+b") as f:
        f.seek(data_size)
        f.write(metadata_json)
        f.write(len_metadata.view(torch.uint8).numpy().tobytes())


def _update_consolidated_metadata(td, metadata: dict) -> None:
    """Writes the batch sizes and names of ``td``'s tree into its consolidated ``metadata``, in place."""
    cls_metadata = metadata["cls_metadata"]
    if "stack_dim" in cls_metadata:
        # a lazy stack records its members under "0", "1", ...
        cls_metadata["stack_dim_name"] = td._td_dim_name

        def get(key):
            return td.tensordicts[int(key)]

    else:
        cls_metadata["batch_size"] = list(td.batch_size)
        cls_metadata["names"] = td.names

        def get(key):
            return td._get_str(key, NO_DEFAULT)

    non_tensors = metadata["non_tensors"]
    for key, (data, _, device) in list(non_tensors.items()):
        non_tensors[key] = (data, list(get(key).batch_size), device)
    for key, value in metadata.items():
        if key in ("cls_metadata", "non_tensors", "leaves") or not isinstance(
            value, dict
        ):
            continue
        _update_consolidated_metadata(get(key), value)


def _is_leaf_requiring_grad(value) -> bool:
    return isinstance(value, torch.Tensor) and value.requires_grad and value.is_leaf
