# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Persistent tensordicts (H5, zarr and others)."""

from __future__ import annotations

import importlib
import json
import math
import os
import pickle
import tempfile
import warnings
import weakref
from collections import defaultdict
from collections.abc import MutableMapping
from functools import cache
from itertools import chain
from numbers import Number
from pathlib import Path
from typing import Any, Callable, overload, Type, TYPE_CHECKING

import numpy as np
import tensordict.base as _td_base
import torch
from tensordict._base.unsupported import (
    _NoSelectExclude,
    _NoSetNonTensor,
    _NoShapeOps,
    _NoVmap,
)
from tensordict._indexing import convert_ellipsis_to_idx
from tensordict._td import (
    _TensorDictKeysView,
    _unravel_key_to_tuple,
    NO_DEFAULT,
    TensorDict,
)
from tensordict._td_memmap import (
    _format_metadata,
    _TOP_LEVEL_SAVE,
    _warn_if_reserved_entry_name,
)
from tensordict._tensorcollection import TensorCollection
from tensordict.base import (
    _default_is_leaf,
    _InplaceWriteError,
    _is_leaf_nontensor,
    _normalize_from_dict_args,
    _refuse_packed,
    _register_tensor_class,
    _unwrap,
    _unwrap_params,
    BEST_ATTEMPT_INPLACE,
    is_tensor_collection,
    T,
    TensorDictBase,
)
from tensordict.memmap import MemoryMappedTensor
from tensordict.utils import (
    _as_context_manager,
    _cache_while_locked,
    _getitem_batch_size,
    _is_unbatched,
    _LOCK_ERROR,
    _NUMPY_TO_TORCH_DTYPE_DICT,
    _pass_through,
    _TORCH_TO_NUMPY_DTYPE_DICT,
    _UNBATCHED_SAVE,
    _user_stacklevel,
    _warn_unbatched_saved_as_plain,
    expand_right,
    IndexType,
    is_non_tensor,
    KEY_SEPARATOR,
    NestedKey,
    unravel_key,
)
from torch import Tensor
from torch.utils.data import get_worker_info

_has_h5 = importlib.util.find_spec("h5py", None) is not None
_has_zarr = importlib.util.find_spec("zarr", None) is not None

if TYPE_CHECKING:
    from typing_extensions import Self
else:
    Self = Any

__all__ = ["PersistentTensorDict"]


class _Visitor:
    def __init__(self, fun=None):
        self.elts = []
        self.fun = fun

    def __call__(self, name):
        self.elts.append(name)

    def __iter__(self):
        if self.fun is None:
            yield from self.elts
        else:
            for elt in self.elts:
                yield self.fun(elt)


class _PersistentTDKeysView(_TensorDictKeysView):
    def _iter(self):
        td = self.tensordict
        if self.include_nested:
            visitor = (
                unravel_key(tuple(key.split("/")))
                for key in td._backend.walk_keys(td.file)
            )
        else:
            visitor = td._backend.keys(td.file)
        for key in visitor:
            if self._accepts(key, td._get_metadata(key)):
                yield key

    def _accepts(self, key, metadata) -> bool:
        if metadata.get("non_tensor"):
            # For consistency with tensordict where currently a non-tensor is stored in a
            # tensorclass and hence can be seen as a nested tensordict
            # that situation should be clarified
            return self.is_leaf is _is_leaf_nontensor or not self.leaves_only
        if metadata.get("array"):
            return True
        return not self.leaves_only and (
            not isinstance(key, tuple) or self.include_nested
        )

    def __contains__(self, key):
        key = unravel_key(key)
        key_tuple = _unravel_key_to_tuple(key)
        if len(key_tuple) > 1 and not self.include_nested:
            return False
        # "/" is the storage path separator and "", "." and ".." are resolved as
        # paths by the storage library: such keys cannot be stored entries
        if any("/" in subkey or subkey in ("", ".", "..") for subkey in key_tuple):
            return False
        try:
            metadata = self.tensordict._get_metadata(key)
        except (KeyError, ValueError):
            return False
        return self._accepts(key, metadata)


# The largest block that _H5Backend.write_full allocates, unless one row of
# the dataset is larger.
_WRITE_FULL_BLOCK_BYTES = 64 << 20


class _PersistentBackend:
    """Internal adapter encapsulating the storage dialect of a :class:`PersistentTensorDict`.

    Each backend translates the generic node/group operations used by
    :class:`PersistentTensorDict` into calls of the underlying storage library
    (h5py, zarr, ...). All TensorDict semantics (locking, nesting, batch-size
    handling) live in :class:`PersistentTensorDict`; only I/O specifics live here.
    """

    name: str
    # set while from_dict writes data with a known batch size: groups then get
    # their metadata when they are created
    metadata_on_create = False
    # Pickles made before the zarr read policy get the default, which rejects
    # pickled values.
    allow_pickle: bool | None = None
    # what the storage library raises for a missing key
    missing_errors: tuple[type[Exception], ...] = (KeyError,)
    # set by from_h5, whose h5 files restore their stored batch sizes and
    # names (#3263): an h5 file opened otherwise keeps those of the call
    restores_metadata = False
    # set by from_h5 without a batch_size, which read every group before 0.17:
    # lock_() then reads the groups, so that it locks them all
    lock_reads_groups = False

    def __init__(self, locking=None):
        self.locking = locking

    @staticmethod
    def available() -> bool:
        raise NotImplementedError

    def check_available(self) -> None:
        raise NotImplementedError

    def path(self, key: tuple[str, ...], *, new: bool = False) -> str:
        """The path of ``key`` in the file. ``new`` says that the call may create the entry."""
        return "/".join(key)

    # -- file / group lifecycle
    def open_file(self, filename, mode):
        raise NotImplementedError

    def open_new_file(self, filename, metadata: dict | None = None):
        raise NotImplementedError

    def new_temp_filename(self) -> str:
        """A new path for a clone that was given no destination."""
        tmpfile = tempfile.NamedTemporaryFile(delete=False)
        tmpfile.close()  # Close file handle before the backend opens it
        return tmpfile.name

    def close(self, file) -> None:
        raise NotImplementedError

    # -- node classification
    def is_array(self, node) -> bool:
        raise NotImplementedError

    def is_non_tensor(self, node) -> bool:
        raise NotImplementedError

    def is_non_tensor_meta(self, node) -> bool:
        raise NotImplementedError

    def node_dtype(self, node):
        raise NotImplementedError

    # -- reads
    def read_full(self, node):
        raise NotImplementedError

    def read_non_tensor(self, node):
        raise NotImplementedError

    def read_at(self, node, idx, device):
        raise NotImplementedError

    # -- writes
    def write_at(self, node, idx, value) -> None:
        raise NotImplementedError

    def write_masked(self, node, mask, value) -> None:
        raise NotImplementedError

    def write_full(self, node, value) -> None:
        """Writes the scalar ``value`` into every element of the array ``node``."""
        raise NotImplementedError

    def is_read_only(self, file) -> bool:
        raise NotImplementedError

    def check_storable(self, value, kwargs=None) -> None:
        """Raises if a new array, made with the options ``kwargs``, cannot hold ``value``, before an old one is deleted for it (#3848)."""

    def try_create_dataset(
        self, file, key, value, kwargs, *, replaced: bool = False
    ) -> bool:
        """Creates the array ``key`` with ``value``, or returns ``False`` if ``key`` exists.

        ``replaced`` says that the caller has just deleted ``key``.
        """
        raise NotImplementedError

    def copy_dataset(self, dest_file, key, src_node, kwargs) -> None:
        raise NotImplementedError

    def create_group(self, file, key, metadata: dict | None = None) -> None:
        raise NotImplementedError

    def encode_non_tensor(self, value):
        raise NotImplementedError

    def write_strings(self, file, key, value) -> bool:
        """Writes ``value`` into the string array ``key`` that another tool wrote, if it can.

        Called only after the in-place write of a whole non-tensor entry
        raised. Returns whether it wrote.
        """
        return False

    def encode_non_tensor_stack(self, values, shape, kwargs):
        raise NotImplementedError

    def read_non_tensor_stack(self, node):
        raise NotImplementedError

    def non_tensor_stack_shape(self, node):
        """The shape of the NonTensorStack that ``node`` holds, or ``None`` if it holds no stack."""
        shape = node.attrs.get(_STACK_ATTR)
        return None if shape is None else torch.Size(shape)

    def wrote_non_tensor(self, node) -> bool:
        """Whether ``node`` holds a non-tensor entry that tensordict wrote, and not another tool."""
        return _STACK_ATTR in node.attrs

    def foreign_strings(self, node) -> bool:
        """Whether ``node`` is an array of strings that another tool wrote."""
        raise NotImplementedError

    def holds_rows(self, node, batch_size) -> bool:
        """Whether the unmarked non-tensor ``node`` has one element per row of ``batch_size``."""
        return bool(batch_size) and node.shape[: len(batch_size)] == tuple(batch_size)

    # -- structure
    def keys(self, file):
        raise NotImplementedError

    def groups(self, file):
        """Yields the ``(name, group)`` pairs of the direct children of ``file`` that are groups."""
        for name in self.keys(file):
            node = file[name]
            if not self.is_array(node):
                yield name, node

    def walk_keys(self, file):
        raise NotImplementedError

    def contains(self, file, key) -> bool:
        raise NotImplementedError

    def delete(self, file, key) -> None:
        raise NotImplementedError

    def move(self, file, old_key, new_key) -> None:
        raise NotImplementedError

    # -- pickling
    def getstate(self, file) -> dict:
        raise NotImplementedError

    def setstate(self, state):
        raise NotImplementedError

    # -- optional tensordict metadata persisted alongside the data
    def read_attrs_metadata(self, group) -> dict | None:
        return None

    def write_attrs_metadata(self, group, metadata: dict) -> None:
        return None

    def finalize(self, file) -> None:
        """Hook called when a bulk write to the store is complete."""
        return None


# marks the h5 string datasets that tensordict wrote
_H5_STR_ATTR = "__tensordict_str__"
# marks the h5 datasets of a Python int, float, bool or complex that tensordict
# wrote (#4246): an attribute with no value, which h5py creates fastest
_H5_NUMBER_ATTR = "__tensordict_number__"
# the type of the NumPy scalar that h5 reads for each marked Python number
_H5_NUMBER_KINDS = {
    np.bool_: "bool",
    np.int64: "int",
    np.float64: "float",
    np.complex128: "complex",
}
# the (file name, dataset name) pairs of the marked numbers that have warned in
# this process. A set's add and lookup are thread-safe on CPython, also on
# free-threaded builds: two threads may both warn, which is harmless.
_H5_NUMBER_WARNED: set[tuple[bytes, bytes]] = set()
# the lengths of the bytes in an h5 dataset if one of them ends in a NUL character,
# which h5py drops: an int, or an array of one length per value (#4089)
_H5_LENGTHS_ATTR = "__tensordict_lengths__"
# marks the arrays that hold the elements of a NonTensorStack, with its shape
_STACK_ATTR = "__tensordict_stack__"
# the batch size and names of an h5 group, as a JSON string (#3263)
_H5_METADATA_ATTR = "__tensordict__"


class _NonTensorStackArray:
    """The elements of a NonTensorStack, to be written as one array."""

    __slots__ = ("array", "shape")

    def __init__(self, array, shape):
        self.array = array
        self.shape = shape


def _all_of_type(values, ndim, *types) -> bool:
    """Whether every element of the ``ndim``-deep nested list ``values`` is exactly of one of the ``types``."""
    if ndim == 1:
        return set(map(type, values)).issubset(types)
    return all(_all_of_type(value, ndim - 1, *types) for value in values)


def _plain_strings(values, ndim):
    """The ``ndim``-deep nested list ``values``, with the text of a ``str`` subclass as a plain ``str``."""
    if isinstance(values, str):
        return str.__str__(values)
    if ndim:
        return [_plain_strings(value, ndim - 1) for value in values]
    return values


def _is_utf8(string) -> bool:
    """Whether UTF-8 can hold ``string``: it cannot hold a lone surrogate, such as U+DCFF."""
    try:
        string.encode()
    except UnicodeEncodeError:
        return False
    return True


def _is_str_list(values, ndim) -> bool:
    """Whether ``values`` is an ``ndim``-deep nested list whose elements are all exactly ``str``."""
    if ndim == 0:
        return type(values) is str
    return isinstance(values, list) and all(
        _is_str_list(value, ndim - 1) for value in values
    )


def _leading_value(stack):
    """The value that the elements of ``stack`` hold up to the end of its first inner stack, or ``NO_DEFAULT`` if they differ.

    A value that comes before an inner stack is not compared with it. A
    ``MetaData`` ends the search, so that a stack of them always has a value.
    """
    from tensordict.tensorclass import NonTensorData, NonTensorStack

    rows = stack.tensordicts
    n = next(
        (i for i, td in enumerate(rows) if not isinstance(td, NonTensorData)),
        len(rows),
    )
    if n:
        lead = stack if n == len(rows) else NonTensorStack(*rows[:n])
        value = getattr(lead, "data", NO_DEFAULT)
        if lead is stack or value is NO_DEFAULT:
            return value
    inner = rows[n]
    inner = _leading_value(inner) if isinstance(inner, NonTensorStack) else inner.data
    return value if n and inner is not NO_DEFAULT else inner


def _is_metadata_stack(value) -> bool:
    """Whether the first element of the stack ``value`` that is not a ``NonTensorData`` is a ``MetaData``.

    Such a stack is written as a list, even if its values are equal: a file
    can turn a single value into another one, such as a tuple into an array.
    It does not write at an index or over another tool's array.
    """
    from tensordict.tensorclass import MetaData, NonTensorData, NonTensorStack

    while isinstance(value, NonTensorStack):
        value = next(
            (td for td in value.tensordicts if not isinstance(td, NonTensorData)), None
        )
        if isinstance(value, MetaData):
            return True
    return False


def _is_number(value: str, dtype) -> bool:
    """Whether numpy reads the string ``value`` as a number of the numeric ``dtype``."""
    if dtype.kind not in ("i", "u", "f", "c"):
        return False
    try:
        np.array(value, dtype=dtype)
    except (ValueError, OverflowError):
        return False
    return True


def _string_array(value, ndim):
    """``value`` as a numpy array of ``str``, or ``None`` if it holds anything else."""
    if isinstance(value, list):
        if not _is_str_list(value, ndim):
            # numpy may raise on other elements, such as tensors that require grad
            return None
        try:
            value = np.array(value, dtype=object)
        except ValueError:
            # arrays of different shapes
            return None
    if isinstance(value, np.ndarray) and (
        value.dtype.kind in ("T", "U")
        or (value.dtype.kind == "O" and all(type(item) is str for item in value.flat))
    ):
        return value
    return None


def _is_bytes_list(values, ndim) -> bool:
    """Whether ``values`` is an ``ndim``-deep nested list whose elements are all exactly ``bytes``."""
    if ndim == 0:
        return type(values) is bytes
    return isinstance(values, list) and all(
        _is_bytes_list(value, ndim - 1) for value in values
    )


def _bytes_array(value, ndim):
    """``value`` as a numpy array of ``bytes``, or ``None`` if it holds anything else."""
    if isinstance(value, list):
        if not _is_bytes_list(value, ndim):
            return None
        try:
            value = np.array(value, dtype=object)
        except ValueError:
            # arrays of different shapes
            return None
    if type(value) is np.ndarray and (
        value.dtype.kind == "S"
        or (value.dtype.kind == "O" and all(type(item) is bytes for item in value.flat))
    ):
        return value
    return None


def _reopen(open_with, mode, filename):
    """Opens ``filename`` for a copy, whose original was opened with ``mode``; ``open_with`` opens it in a given mode.

    ``"w"`` empties a file that exists, and ``"w-"`` and ``"x"`` refuse it: a
    copy opens the file with ``"r+"`` instead, which keeps what it holds
    (#3606). When ``"r+"`` cannot open the file, ``"w-"`` and ``"x"`` decide
    what happens, as they always did. ``"w"`` then creates the file only if
    nothing is there: else the error of ``"r+"`` is raised, as a copy must not
    delete data (#4444).
    """
    if mode in ("w", "w-", "x"):
        try:
            return open_with("r+")
        except FileNotFoundError:
            # also raised for a zarr folder that holds entries but no root
            # metadata
            pass
        except Exception as err:
            # for "w-" and "x", not in this handler: what ``mode`` raises must
            # not be chained to this error
            if mode == "w":
                if filename is not None and len(err.args) < 2:
                    # such as h5py's "file signature not found"
                    err.args = (f"{err} (file: {filename})",)
                # the frames of the traceback would keep the failed open alive
                raise err.with_traceback(None)
        path = filename if isinstance(filename, bytes) else str(filename)
        # "w-" refuses a link to a missing file, which "w" creates
        if mode == "w" and (os.path.exists(path) or not os.path.islink(path)):
            try:
                return open_with("w-")
            except (OSError, ValueError) as err:
                # h5py and zarr have other errors than FileExistsError for a
                # file that another thread has just made
                if not isinstance(err, FileExistsError) and "exists" not in str(err):
                    raise
            # something is there
            return open_with("r+")
    return open_with(mode)


def _zarr_place(store) -> tuple[str, ...]:
    """The folder or the dict of ``store``, in parts. Two stores with data in common agree in the parts that both have."""
    from zarr.storage import LocalStore, StorePath, WrapperStore

    path = ""
    if isinstance(store, StorePath):
        store, path = store.store, store.path
    while isinstance(store, WrapperStore):
        store = store._store
    store = getattr(store, "_store_dict", store)  # of a MemoryStore
    if isinstance(store, dict):
        return Path(str(id(store)), path).parts
    # a zip file, and a store that fsspec opens, have a path. An FSMap of
    # fsspec, which is a mapping, has a root
    name = "root" if isinstance(store, (LocalStore, MutableMapping)) else "path"
    scheme, _, root = str(getattr(store, name, store)).rpartition("://")
    scheme = getattr(getattr(store, "fs", None), "protocol", scheme)
    if scheme not in ("", "file", "local", ("file", "local")):
        # a remote store: a relative path, which no local folder has
        return Path("remote", root.strip("/"), path).parts
    return Path(os.path.realpath(Path(root, path))).parts


def _changes_source(td, filename) -> bool:
    """Whether a save to the zarr store ``filename`` deletes, or adds to, what it still has to read from ``td`` (#4446)."""
    from zarr.core.sync import sync
    from zarr.storage import StorePath

    target, source = _zarr_place(filename), _zarr_place(td.file.store_path)
    if target[: len(source)] != source[: len(target)]:
        return False
    below = target[len(source) :]
    if below:
        if td.file.metadata.consolidated_metadata is None:
            # td lists what stands in the store now, so also a new group in one
            # of its own: the save would copy it into itself, without end
            if isinstance(filename, StorePath):
                return True  # zarr also makes the groups above it
            below = below[:-1]
        return "/".join(below) in td.file
    return not sync(td.file.store_path.is_empty())  # deleted before


def _cached_nested(nested):
    """Yields the tensordicts of the cache ``nested`` and of the caches below it."""
    for td in nested.values():
        yield td
        yield from _cached_nested(td._nested_tensordicts)


@cache
def _h5_null_space():
    """The h5 dataspace of an attribute with no value."""
    import h5py

    return h5py.h5s.create(h5py.h5s.NULL)


@cache
def _h5_number_dtype(dtype, kind):
    """The opaque h5 dtype of a Python number of type ``kind``, read as ``dtype``, with its mark."""
    import h5py

    return np.dtype(h5py.opaque_dtype(dtype), metadata={_H5_NUMBER_ATTR: kind})


class _H5Backend(_PersistentBackend):
    """h5py storage dialect."""

    name = "h5"
    # #4116: on Python 3.10 and 3.11, h5py can garble the text of an error, or
    # raise a UnicodeDecodeError instead of it (h5py/h5py#3070)
    missing_errors = (KeyError, UnicodeDecodeError)

    @staticmethod
    def available() -> bool:
        return _has_h5

    def check_available(self) -> None:
        if not _has_h5:
            raise ModuleNotFoundError("Could not load h5py.")

    def path(self, key, *, new=False):
        path = "/".join(key)
        if "\x00" in path:
            # HDF5 ends a path at its first NUL character: this one would lead
            # to another entry (#4090)
            if new:
                raise ValueError(
                    f"Cannot write the key {key[0] if len(key) == 1 else key!r}: "
                    "h5 keys cannot hold a NUL character."
                )
            raise KeyError(path)
        return path

    def open_file(self, filename, mode):
        import h5py

        return h5py.File(filename, mode, locking=self.locking)

    def open_new_file(self, filename, metadata=None):
        import h5py

        return h5py.File(filename, "w", locking=self.locking)

    def close(self, file) -> None:
        if not hasattr(file, "close"):
            # the group of a nested tensordict: only its file has a close()
            try:
                file = file.file
            except ValueError:
                # the file is already closed
                return
        file.close()

    def is_array(self, node) -> bool:
        import h5py

        return isinstance(node, h5py.Dataset)

    def is_non_tensor(self, node) -> bool:
        return _is_non_tensor_h5(node)

    def is_non_tensor_meta(self, node) -> bool:
        return node.dtype not in _NUMPY_TO_TORCH_DTYPE_DICT

    def node_dtype(self, node):
        return node.dtype

    def read_full(self, node):
        return node[()]

    def read_non_tensor(self, node):
        value = node[()]
        if isinstance(value, bytes) and self._has_attr(node, _H5_STR_ATTR):
            # a str that tensordict wrote, which h5py stores as UTF-8
            return value.decode()
        if isinstance(value, np.generic) and self._has_attr(node, _H5_NUMBER_ATTR):
            import h5py

            # warns once per file and dataset
            where = (h5py.h5f.get_name(node.id), h5py.h5i.get_name(node.id))
            if where not in _H5_NUMBER_WARNED:
                _H5_NUMBER_WARNED.add(where)
                # h5py reads attributes slowly: read the mark only for another type
                if type(value) in _H5_NUMBER_KINDS:
                    kind = _H5_NUMBER_KINDS[type(value)]
                else:
                    # the type that the conversion in the warning gives
                    kind = type(value.item()).__name__
                warnings.warn(
                    f"The h5 backend of PersistentTensorDict reads the {kind} "
                    f"{node.name!r}, which tensordict wrote, as numpy."
                    f"{type(value).__name__}. Starting with TensorDict 0.18, the "
                    f"default will change to reading it as {kind}, as the other "
                    "backends do. To support both, convert only NumPy scalars: "
                    "`value.item() if isinstance(value, np.generic) else value`.",
                    FutureWarning,
                    stacklevel=_user_stacklevel(),
                )
        if (
            isinstance(value, bytes)
            # np.bytes_ is a fixed-width value: one of full length is complete
            and (type(value) is bytes or len(value) < node.dtype.itemsize)
            and self._has_attr(node, _H5_LENGTHS_ATTR)
        ):
            # as bytes: a pickle of an np.bytes_ drops these characters again
            return value.ljust(node.attrs[_H5_LENGTHS_ATTR], b"\0")
        return value

    @staticmethod
    def _has_attr(node, name) -> bool:
        """The same as ``name in node.attrs``, but faster."""
        import h5py

        return h5py.h5a.exists(node.id, name.encode())

    def non_tensor_stack_shape(self, node):
        # most entries are no stack: h5py is slow to look up a missing attribute
        if self._has_attr(node, _STACK_ATTR):
            return super().non_tensor_stack_shape(node)
        return None

    @staticmethod
    def _add_lengths(array, values):
        """``array``, with the lengths of the bytes ``values`` in its dtype if one ends in a NUL character."""
        # the last characters only: a comparison would copy large values
        if b"\0" not in [value[-1:] for value in values]:
            return array
        lengths = np.array([len(value) for value in values])
        if (lengths == array.dtype.itemsize).all():
            lengths = array.dtype.itemsize
        else:
            lengths = lengths.astype(np.min_scalar_type(array.dtype.itemsize))
            # an attribute holds less than 64 KiB
            if lengths.nbytes > 64_000:
                raise ValueError(
                    "h5 cannot keep the NUL characters at the end of bytes in a list "
                    f"of {len(values)} values of different lengths: it is too long. "
                    "Use zarr, or a TensorDict saved with memmap."
                )
        return array.astype(np.dtype(array.dtype, metadata={_H5_LENGTHS_ATTR: lengths}))

    def _write_lengths(self, node, value) -> None:
        """Writes the lengths that ``value``, just written to ``node``, carries, or removes old ones."""
        metadata = value.dtype.metadata if isinstance(value, np.ndarray) else None
        lengths = (metadata or {}).get(_H5_LENGTHS_ATTR)
        if lengths is None:
            if self._has_attr(node, _H5_LENGTHS_ATTR):
                del node.attrs[_H5_LENGTHS_ATTR]
        elif value.shape == node.shape:
            # not one value for each element of an array
            node.attrs[_H5_LENGTHS_ATTR] = lengths

    def read_at(self, node, idx, device):
        try:
            return torch.as_tensor(node[idx], device=device)
        except TypeError as err:
            if "Boolean indexing array has incompatible shape" in str(err):
                # Known bug in h5py: cannot broadcast boolean mask on the right as
                # done in np and torch. Therefore we put a performance warning
                # and convert to torch tensor first.
                warnings.warn(
                    "Indexing an h5py.Dataset object with a boolean mask "
                    "that needs broadcasting does not work directly. "
                    "tensordict will cast the entire array in memory and index it using the mask. "
                    "This is suboptimal and may lead to performance issue."
                )
                return torch.as_tensor(np.asarray(node), device=device)[idx]
            else:
                raise err

    def write_at(self, node, idx, value) -> None:
        if type(value) is np.ndarray and value.size == 0:
            self._check_empty_fits(node, idx, value)
        elif isinstance(value, str):
            self._check_str_fits(node, idx, value)
        try:
            node[idx] = value
        except TypeError as err:
            if "Boolean indexing array has incompatible shape" in str(err):
                # Known bug in h5py: cannot broadcast boolean mask on the right as
                # done in np and torch. Therefore we put a performance warning
                # and convert to torch tensor first.
                warnings.warn(
                    "Indexing an h5py.Dataset object with a boolean mask "
                    "that needs broadcasting does not work directly. "
                    "tensordict will cast the entire array in memory and index it using the mask. "
                    "This is suboptimal and may lead to performance issue."
                )
                if not isinstance(idx, tuple):
                    idx = (idx,)
                # h5py writes any value of the right size into the points that
                # the expanded mask selects: give it the selection's shape
                shape = np.broadcast_to(np.empty((), dtype=bool), node.shape)[idx].shape
                value = torch.as_tensor(value)
                if value.ndim > len(shape):
                    # as in torch and numpy, drop leading dims of size 1
                    value = value.reshape(value.shape[value.ndim - len(shape) :])
                value = value.broadcast_to(shape)
                idx = tuple(
                    (
                        expand_right(torch.as_tensor(_idx), node.shape).numpy()
                        if _idx.dtype == np.dtype("bool")
                        else _idx
                    )
                    for _idx in idx
                )
                node[idx] = torch.as_tensor(value)
            else:
                raise err
        if isinstance(value, str) or (
            type(value) is np.ndarray and value.dtype.kind == "S"
        ):
            self._write_lengths(node, value)
            if not isinstance(value, str) and self._has_attr(node, _H5_STR_ATTR):
                # bytes over a str that tensordict wrote read back as bytes
                del node.attrs[_H5_STR_ATTR]
        if isinstance(value, str) or (
            # the dtype of a non-tensor value carries metadata
            type(value) is np.ndarray and value.dtype.metadata
        ):
            self._write_number_mark(node, value)

    def _write_number_mark(self, node, value) -> None:
        """Marks ``node`` if ``value``, just written to it, is a Python number, or removes an old mark."""
        metadata = value.dtype.metadata if isinstance(value, np.ndarray) else None
        kind = (metadata or {}).get(_H5_NUMBER_ATTR)
        marked = self._has_attr(node, _H5_NUMBER_ATTR)
        if kind is not None and value.shape == node.shape:
            if not marked:
                self._mark_number(node)
        elif marked:
            import h5py

            h5py.h5a.delete(node.id, _H5_NUMBER_ATTR.encode())

    @staticmethod
    def _mark_number(node) -> None:
        """Adds the number mark to ``node``, which has none, through h5py's fast low-level API."""
        import h5py

        h5py.h5a.create(
            node.id, _H5_NUMBER_ATTR.encode(), h5py.h5t.STD_U8LE, _h5_null_space()
        )

    @staticmethod
    def _check_empty_fits(node, idx, value) -> None:
        """Raises as h5py does when an empty ``value`` does not fit ``node[idx]``.

        For an index of integers and slices, h5py accepts an empty value with
        extra leading dimensions of size 0 or 1 for a selection that is not
        empty, and reads past its buffer: that crashes the process on a
        string dataset and writes garbage into the others (#3923). Other
        values and indices go to h5py as before.

        Such a value has all its zeros among the extra dimensions, and the
        index keeps no more dimensions than the value has after them. These
        tests read nothing from the file, so they come first: most writes
        that work, such as an empty value into an empty slice, return before
        the dataset's shape is read.
        """
        shape = value.shape
        # the extra dimensions hold the last 0, and are of size 0 or 1
        last = len(shape) - shape[::-1].index(0)
        if max(shape[:last]) > 1:
            return
        items = idx if isinstance(idx, tuple) else (idx,)
        kept = ints = 0
        ellipsis = False
        try:
            for item in items:
                if item is Ellipsis:
                    if ellipsis:
                        return
                    ellipsis = True
                elif isinstance(item, slice):
                    start, stop, step = item.start, item.stop, item.step
                    if step is not None and not step > 0:
                        return
                    # empty whatever the size, such as [4:4], [:0] or [-2:-3]
                    if stop is not None and (
                        0 <= stop <= (0 if start is None else start)
                        or (start is not None and start < 0 and stop <= start)
                    ):
                        return
                    kept += 1
                elif (
                    isinstance(item, (int, np.integer)) and not isinstance(item, bool)
                ) or (
                    isinstance(item, np.ndarray)
                    and item.ndim == 0
                    and item.dtype.kind in "iu"
                ):
                    ints += 1
                else:
                    return
        except Exception:
            return
        if kept > len(shape) - last:
            return
        import h5py

        dtype = node.dtype
        base = h5py.check_vlen_dtype(dtype)
        if base is not None and base not in (str, bytes):
            # an element of a ragged dataset takes an empty array
            return
        if dtype.subdtype is not None:
            # h5py checks the value against an array-dtype element itself
            return
        dims = node.shape
        if (
            not dims
            or 0 in dims
            or len(shape) <= len(dims) - ints
            or len(items) - ellipsis > len(dims)
        ):
            return
        # the shape of the selection, as numpy indexing gives it
        target = []
        dim = 0
        try:
            for item in items:
                if item is Ellipsis:
                    fill = len(dims) - len(items) + 1
                    target.extend(dims[dim : dim + fill])
                    dim += fill
                elif isinstance(item, slice):
                    target.append(len(range(*item.indices(dims[dim]))))
                    dim += 1
                elif -dims[dim] <= item < dims[dim]:
                    dim += 1
                else:
                    return
        except Exception:
            return
        target = (*target, *dims[dim:])
        lead = len(shape) - len(target)
        if (
            lead > 0
            and 0 not in target
            and 0 in shape[:lead]
            and all(size <= 1 for size in shape[:lead])
            and all(
                size in (1, count)
                for size, count in zip(shape[lead:], target, strict=True)
            )
        ):
            raise TypeError(f"Can't broadcast {value.shape} -> {target}")

    @staticmethod
    def _check_str_fits(node, idx, value) -> None:
        """Raises if ``value`` is longer than the fixed length of the strings in ``node``.

        numpy, which converts it for h5py, cuts such a string without an error
        (#4120). What an entry of any length would drop, such as the NUL
        characters at the end, does not count. A write that h5py refuses for
        another reason, or that selects nothing, goes to h5py as before.
        """
        # perf: node.dtype takes h5py's lock once more
        dtype = getattr(node.id, "dtype", None)
        if dtype is None:
            # a group
            return
        text = value.rstrip("\0")
        if dtype.kind == "S":
            size, unit = dtype.itemsize, "bytes"
            length = len(text if text.isascii() else text.encode(errors="replace"))
            if length < size:
                return
            import h5py

            # the bytes that tensordict wrote have no padding
            if not h5py.check_opaque_dtype(dtype):
                padding = node.id.get_type().get_strpad()
                if padding != h5py.h5t.STR_NULLPAD:
                    # HDF5 ends the string at its first NUL character
                    text = text.partition("\0")[0]
                if padding == h5py.h5t.STR_NULLTERM:
                    # as in C, HDF5 keeps the last byte for a NUL character
                    size -= 1
                elif padding == h5py.h5t.STR_SPACEPAD:
                    text = text.rstrip(" ")
                length = len(text.encode(errors="replace"))
            if length > size:
                # raises as h5py does for a string that it cannot encode
                encoding = h5py.check_string_dtype(dtype).encoding
                value.encode(encoding if type(value) is str else "ascii")
        elif dtype.kind == "U":
            size, unit = dtype.itemsize // 4, "characters"
            length = len(text)
        else:
            return
        if length <= size:
            return
        try:
            # HDF5 cannot convert a number to a string: this writes nothing,
            # but raises an OSError if h5py accepts the index
            node[idx] = np.zeros((), dtype=np.int8)
        except OSError:
            if node.file.mode == "r":
                return
            try:
                # an array without data: the selection can be larger than memory
                empty = np.broadcast_to(np.empty((), dtype=bool), node.shape)
                selected = empty[idx].size
            except Exception:
                selected = 0
            if not selected:
                # h5py knows more indices than numpy, and reads False as 0
                try:
                    selected = node[idx].size
                except Exception:
                    # the write itself raises it
                    return
            if selected:
                raise ValueError(
                    f"Cannot write a string of {length} {unit} in place into "
                    f"{node.name!r}, which holds strings of at most {size} {unit}. "
                    "To store it, replace the whole entry with set(key, value). "
                    "For a column, value must hold all rows."
                ) from None
        except Exception:
            # the write itself raises it
            pass

    def write_masked(self, node, mask, value) -> None:
        node[mask] = value

    def write_full(self, node, value) -> None:
        # h5py writes a broadcast scalar much more slowly than a full array:
        # write blocks of rows of at most _WRITE_FULL_BLOCK_BYTES (or one row,
        # if a row is larger), so that a dataset larger than memory can be
        # filled too
        if not node.shape:
            node[()] = value
            return
        if np.ndim(value):
            # not a scalar: h5py broadcasts it into the whole dataset, as before
            node[:] = value
            return
        # cast as h5py casts a scalar: a complex value raises for a real dataset
        value = np.asarray(value, dtype=node.dtype)
        if not node.size:
            return
        row_bytes = node.dtype.itemsize * math.prod(node.shape[1:])
        rows = min(node.shape[0], max(1, _WRITE_FULL_BLOCK_BYTES // max(row_bytes, 1)))
        block = np.full((rows, *node.shape[1:]), value, dtype=node.dtype)
        for start in range(0, node.shape[0], rows):
            stop = min(start + rows, node.shape[0])
            node[start:stop] = block[: stop - start]

    def check_storable(self, value, kwargs=None) -> None:
        if isinstance(value, str):
            # a subclass can override encode(): check the text to be written
            value = str.__str__(value)
            # h5py raises only after it created the dataset
            text = value.encode()
            if "\x00" in value and not (
                kwargs
                and "dtype" in kwargs
                # a type of fixed size keeps a NUL that is not at the end
                and (dtype := np.dtype(kwargs["dtype"])).kind == "S"
                and dtype.itemsize
                # value, not text: h5py lets NumPy convert it, only from ASCII
                and np.array(value, dtype=dtype).item() == text
            ):
                raise ValueError(
                    "h5 strings cannot hold a NUL character. Use zarr, or a "
                    "TensorDict saved with memmap."
                )

    @staticmethod
    def _create_dataset(file, key, value, kwargs):
        try:
            return file.create_dataset(key, data=value, **kwargs)
        except TypeError as err:
            # h5py refuses these options for a dataset without dims (#4119)
            if not str(err).startswith("Scalar datasets"):
                raise
        refused = (
            "chunks",
            "compression",
            "compression_opts",
            "shuffle",
            "fletcher32",
            "scaleoffset",
            "maxshape",
        )
        kwargs = {name: kwargs[name] for name in kwargs if name not in refused}
        # name it last: a value that does not fit the other options leaves no
        # entry, and an old one stays. HDF5 cannot link it across files: make it
        # in the group of the entry, which can lie behind an external link
        parent, _, name = key.rpartition("/")
        if parent:
            file, key = file.require_group(parent), name
        node = file.create_dataset(None, data=value, **kwargs)
        try:
            file[key] = node
        except OSError as err:
            # create_dataset raises a ValueError for a name that is taken
            raise ValueError(str(err)) from err
        return node

    def try_create_dataset(
        self, file, key, value, kwargs, *, replaced: bool = False
    ) -> bool:
        stack_shape = None
        if isinstance(value, _NonTensorStackArray):
            value, stack_shape = value.array, value.shape
        elif isinstance(value, str) and "dtype" not in kwargs:
            # #4132: h5py cannot store a subclass, such as np.str_, but converts it
            # to a dtype. Not str(value): an enum member and other classes give
            # another text
            value = str.__str__(value)
        try:
            node = self._create_dataset(file, key, value, kwargs)
            if isinstance(value, str):
                # marks the strings that tensordict wrote, to read them as str
                node.attrs[_H5_STR_ATTR] = True
            else:
                if stack_shape is not None:
                    node.attrs[_STACK_ATTR] = list(stack_shape)
                if _H5_LENGTHS_ATTR in (value.dtype.metadata or ()):
                    self._write_lengths(node, value)
                if _H5_NUMBER_ATTR in (value.dtype.metadata or ()):
                    self._mark_number(node)
            return True
        except (ValueError, OSError) as err:
            if "name already exists" in str(err):
                return False
            if (
                type(err) in (ValueError, UnicodeDecodeError)
                and not replaced
                and key in file
            ):
                # #4116: the text can be garbled. Ask again: any other error
                # must not replace the entry. If h5py made the array and then
                # failed to write its data, this says that the name exists too:
                # the caller deletes it, and the next call raises the error
                try:
                    self._create_dataset(file, key, value, kwargs)
                except ValueError as again:
                    if "name already exists" in str(again):
                        return False
            # e.g. a closed or read-only file: the write cannot be made
            raise

    def copy_dataset(self, dest_file, key, src_node, kwargs) -> None:
        node = self._create_dataset(dest_file, key, src_node, kwargs)
        for attr in (_H5_STR_ATTR, _STACK_ATTR, _H5_LENGTHS_ATTR, _H5_NUMBER_ATTR):
            if attr in src_node.attrs:
                node.attrs[attr] = src_node.attrs[attr]

    def create_group(self, file, key, metadata=None) -> None:
        file.create_group(key)

    def write_attrs_metadata(self, group, metadata: dict) -> None:
        try:
            group.attrs[_H5_METADATA_ATTR] = json.dumps(metadata)
        except Exception:
            # best effort, as with zarr
            pass

    def read_attrs_metadata(self, group) -> dict | None:
        """The metadata that :meth:`write_attrs_metadata` stored on ``group``, or ``None``."""
        if not self.restores_metadata:
            return None
        try:
            if not self._has_attr(group, _H5_METADATA_ATTR):
                # an older or a foreign file: h5py is slow to raise for a
                # missing attribute
                return None
            metadata = json.loads(group.attrs[_H5_METADATA_ATTR])
        except Exception:
            # not ours
            return None
        if not isinstance(metadata, dict):
            return None
        batch_size = metadata.get("batch_size")
        names = metadata.get("names")
        if batch_size is not None and not (
            isinstance(batch_size, list)
            and all(isinstance(size, int) and size >= 0 for size in batch_size)
        ):
            return None
        if names is not None and not (
            isinstance(names, list)
            and all(name is None or isinstance(name, str) for name in names)
        ):
            return None
        return metadata

    def write_strings(self, file, key, value) -> bool:
        # #3823: h5py cannot write the opaque payload of encode_non_tensor
        # into a string dataset that h5py wrote, but writes the strings
        try:
            data = value.data
        except AttributeError:
            # a stack of different values
            return False
        if type(data) not in (bytes, np.bytes_) and not (
            type(data) is np.ndarray and data.dtype.kind in ("S", "O")
        ):
            return False
        import h5py

        node = file.get(key)
        if not isinstance(node, h5py.Dataset) or node.file.mode != "r+":
            return False
        info = h5py.check_string_dtype(node.dtype)
        if (
            info is None
            or h5py.check_opaque_dtype(node.dtype)
            or np.shape(data) != node.shape
            or _H5_STR_ATTR in node.attrs
            or _STACK_ATTR in node.attrs
        ):
            # not a string dataset that another tool wrote, or not all of it
            return False
        if info.length is None:
            # variable length: only an object array of str or of bytes that
            # h5py writes without an error
            if type(data) is not np.ndarray or data.dtype.kind != "O":
                return False
            if all(type(item) is str for item in data.flat):
                encoding = "ascii" if info.encoding == "ascii" else "utf-8"
                if not all(
                    item.encode(encoding, "replace").decode(encoding) == item
                    for item in data.flat
                ):
                    # h5py cannot encode it
                    return False
                nul = "\x00"
            elif all(type(item) is bytes for item in data.flat):
                nul = b"\x00"
            else:
                return False
            if any(nul in item for item in data.flat):
                # h5 strings cannot hold it
                return False
        else:
            # fixed width: only bytes that fit, never truncated, and an
            # array only in the dataset's encoding, as h5py writes them
            dtype = np.asarray(data).dtype
            if (
                dtype.kind != "S"
                or dtype.itemsize > node.dtype.itemsize
                or (
                    type(data) is np.ndarray
                    and h5py.check_string_dtype(dtype).encoding != info.encoding
                )
            ):
                return False
        node[()] = data
        if isinstance(data, bytes) and data.endswith(b"\0"):
            data = self.encode_non_tensor(data)
        self._write_lengths(node, data)
        return True

    def encode_non_tensor(self, value):
        if isinstance(value, str):
            return value
        import h5py

        out = np.array(value)
        if type(value) in (int, float, bool, complex):
            # marks the dataset, to read it as a Python value in 0.18 (#4246)
            return out.astype(_h5_number_dtype(out.dtype, type(value).__name__))
        out = out.astype(h5py.opaque_dtype(out.dtype))
        return self._add_lengths(out, [value]) if isinstance(value, bytes) else out

    def encode_non_tensor_stack(self, values, shape, kwargs):
        import h5py

        if _all_of_type(values, len(shape), str):
            array = np.array(values, dtype=h5py.string_dtype())
            if array.ndim != len(shape):
                # h5py would raise after it created the dataset
                raise TypeError(
                    "Cannot write a NonTensorStack of str to h5 if its inner stacks "
                    "have different lengths. Pad them, or save a TensorDict with "
                    "memmap."
                )
            self.check_storable("".join(array.ravel()))
        elif any(
            _all_of_type(values, len(shape), *types)
            # a file gives a value as bytes or np.bytes_ (see read_non_tensor)
            for types in ((bytes, np.bytes_), (bool,), (int,), (float,))
        ):
            # the opaque encoding keeps these values and their type
            array = self.encode_non_tensor(values)
            if array.dtype.kind == "S":
                values = np.array(values, dtype=object).ravel().tolist()
                array = self._add_lengths(array, values)
        else:
            # #4132: with options, h5py can refuse the strings after the old entry
            # is deleted
            if not kwargs:
                strings = _plain_strings(values, len(shape))
                if _all_of_type(strings, len(shape), str):
                    return self.encode_non_tensor_stack(strings, shape, kwargs)
            raise TypeError(
                "Cannot write a NonTensorStack to h5 unless its elements are all "
                "str, bytes, bool, int or float, of a single type. Use zarr, or a "
                "TensorDict saved with memmap, for other values."
            )
        return _NonTensorStackArray(array, shape)

    def read_non_tensor_stack(self, node):
        import h5py

        string_info = h5py.check_string_dtype(node.dtype)
        if string_info is not None and string_info.length is None:
            # the variable-length strings written for a stack of str
            return node.asstr()[()].tolist()
        value = node[()]
        if value.dtype.kind == "S" and self._has_attr(node, _H5_LENGTHS_ATTR):
            lengths = np.broadcast_to(node.attrs[_H5_LENGTHS_ATTR], value.size)
            # numpy's void dtype keeps the NUL characters at the end
            items = value.ravel().view(f"V{value.dtype.itemsize}").tolist()
            items = [item[:n] for item, n in zip(items, lengths.tolist())]
            value = np.array(items, dtype=object).reshape(value.shape)
        return value.tolist()

    def holds_rows(self, node, batch_size) -> bool:
        import h5py

        # an opaque node holds a single value that tensordict wrote
        return not h5py.check_opaque_dtype(node.dtype) and super().holds_rows(
            node, batch_size
        )

    def wrote_non_tensor(self, node) -> bool:
        import h5py

        return (
            _H5_STR_ATTR in node.attrs
            or super().wrote_non_tensor(node)
            or h5py.check_opaque_dtype(node.dtype)
        )

    def foreign_strings(self, node) -> bool:
        import h5py

        return h5py.check_string_dtype(
            node.dtype
        ) is not None and not self.wrote_non_tensor(node)

    def keys(self, file):
        return file.keys()

    def walk_keys(self, file):
        visitor = _Visitor()
        file.visit(visitor)
        yield from visitor

    def contains(self, file, key) -> bool:
        return key in file

    def delete(self, file, key) -> None:
        try:
            del file[key]
        except UnicodeDecodeError as err:
            # #4116
            if not file or key in file:
                raise
            raise KeyError(f"key {key} not found in {file}") from err

    def move(self, file, old_key, new_key) -> None:
        try:
            file.move(old_key, new_key)
        except ValueError as err:
            # h5py raises ValueError for a missing source too; an existing
            # destination is reported first, as in _ZarrBackend.move
            if old_key not in file and new_key not in file:
                raise KeyError(f"key {old_key} not found in TensorDict.") from err
            raise KeyError(f"key {new_key} already present in TensorDict.") from err

    def is_read_only(self, file) -> bool:
        return file.file.mode == "r"

    def getstate(self, file) -> dict:
        return {"filename": file.file.filename, "group_name": file.name}

    def setstate(self, state):
        import h5py

        file = _reopen(
            lambda mode: h5py.File(state["filename"], mode=mode, locking=self.locking),
            state["mode"],
            state["filename"],
        )
        if state["group_name"] != "/":
            file = file[state["group_name"]]
        return file


class _ZarrNonTensorPayload:
    """Serialized non-tensor payload to be written as a 1D uint8 zarr array."""

    __slots__ = ("payload", "encoding", "raw")

    def __init__(self, payload: bytes, encoding: str, raw: Any = None):
        self.payload = payload
        self.encoding = encoding
        # the value that was pickled, if it was
        self.raw = raw


_ZARR_NON_TENSOR_ATTR = "__tensordict_non_tensor__"
_ZARR_METADATA_ATTR = "__tensordict__"


class _ZarrBackend(_PersistentBackend):
    """zarr (>= 3.1.1) storage dialect.

    Tensors are stored as zarr arrays (one chunk per leaf and no compressor
    unless specified otherwise through the ``PersistentTensorDict`` kwargs),
    nested tensordicts as zarr groups. Non-tensor entries are stored as 1D
    ``uint8`` arrays holding a JSON or pickle payload, marked with a
    ``"__tensordict_non_tensor__"`` attribute. The tensordict batch size (and
    dimension names) are persisted in a ``"__tensordict__"`` group attribute.
    """

    name = "zarr"

    def __init__(self, locking=None):
        super().__init__(locking=locking)
        # whether the store carries consolidated metadata (None = unknown yet)
        self._store_consolidated = None

    @staticmethod
    def available() -> bool:
        return _has_zarr

    def check_available(self) -> None:
        if not _has_zarr:
            raise ModuleNotFoundError(
                "Could not load zarr. Install it with `pip install 'zarr>=3.1.1'`."
            )
        import zarr

        # zarr 3 depends on packaging, zarr 2 may not: check the major first
        too_old = int(zarr.__version__.split(".")[0]) < 3
        if not too_old:
            from packaging.version import Version

            too_old = Version(zarr.__version__) < Version("3.1.1")
        if too_old:
            raise ImportError(
                f"tensordict's zarr backend requires zarr>=3.1.1, got zarr=={zarr.__version__}. "
                "Upgrade with `pip install 'zarr>=3.1.1'`."
            )

    @staticmethod
    def _zarr_mode(mode):
        # h5py's "x" spelling maps onto zarr's "w-"
        return "w-" if mode == "x" else mode

    def open_file(self, filename, mode):
        # zarr 2 has no use_consolidated: name the version needed (#3298)
        self.check_available()
        import zarr

        if isinstance(filename, Path):
            filename = str(filename)
        mode = self._zarr_mode(mode)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if mode == "r":
                # read-only: use consolidated metadata when present so that
                # key listing and metadata reads don't hit the store per node
                return zarr.open_group(filename, mode=mode)
            # writable: consolidated metadata would go stale on mutation
            return zarr.open_group(filename, mode=mode, use_consolidated=False)

    def new_temp_filename(self) -> str:
        # A zarr store is a directory: it can't be made where
        # NamedTemporaryFile has already created a regular file.
        return os.path.join(tempfile.mkdtemp(), "clone.zarr")

    def open_new_file(self, filename, metadata=None):
        self.check_available()
        import zarr

        if isinstance(filename, Path):
            filename = str(filename)
        self._store_consolidated = False
        return zarr.open_group(
            filename,
            mode="w",
            use_consolidated=False,
            attributes=_zarr_metadata_attributes(metadata),
        )

    def finalize(self, file) -> None:
        """Consolidates the store metadata once a bulk write is complete."""
        import zarr

        if not getattr(file.store, "supports_deletes", True):
            # append-only stores (e.g. ZipStore): rewriting metadata appends
            # duplicate entries, and their metadata reads are cheap anyway
            return
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            zarr.consolidate_metadata(file.store)
        self._store_consolidated = True

    def _after_structural_change(self, file) -> None:
        # keep on-disk consolidated metadata (if any) in sync with the change
        if self._store_consolidated is None:
            import zarr

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self._store_consolidated = (
                        zarr.open_group(
                            file.store, mode="r"
                        ).metadata.consolidated_metadata
                        is not None
                    )
            except Exception:
                self._store_consolidated = False
        if self._store_consolidated:
            self.finalize(file)

    def close(self, file) -> None:
        store_close = getattr(file.store, "close", None)
        if store_close is not None:
            store_close()

    def is_array(self, node) -> bool:
        import zarr

        return isinstance(node, zarr.Array)

    def holds_rows(self, node, batch_size) -> bool:
        # a marked node holds the bytes of a single value
        return self._non_tensor_marker(node) is None and super().holds_rows(
            node, batch_size
        )

    def wrote_non_tensor(self, node) -> bool:
        return self._non_tensor_marker(node) is not None or super().wrote_non_tensor(
            node
        )

    def foreign_strings(self, node) -> bool:
        # the native string columns of write_at
        kind = self.node_dtype(node).kind
        if kind == "O":
            from zarr.core.dtype import VariableLengthBytes

            # a variable-length bytes column, as in _is_bytes_column
            if isinstance(getattr(node.metadata, "dtype", None), VariableLengthBytes):
                return False
        return kind in ("T", "U", "O") and not self.wrote_non_tensor(node)

    def _non_tensor_marker(self, node):
        try:
            return node.attrs.get(_ZARR_NON_TENSOR_ATTR)
        except Exception:
            return None

    def is_non_tensor(self, node) -> bool:
        if self._non_tensor_marker(node) is not None:
            return True
        return self.node_dtype(node) not in _NUMPY_TO_TORCH_DTYPE_DICT

    def is_non_tensor_meta(self, node) -> bool:
        return self.is_non_tensor(node)

    def node_dtype(self, node):
        return np.dtype(node.dtype)

    def _is_bytes_column(self, node) -> bool:
        """Whether zarr typed ``node`` as fixed-width or variable-length bytes, with at least one dimension."""
        if node.ndim == 0:
            # a value can reach a 0-d write already reduced to the first
            # element of a stack
            return False
        kind = self.node_dtype(node).kind
        if kind == "S":
            return True
        if kind != "O":
            return False
        from zarr.core.dtype import VariableLengthBytes

        # a variable-length string column is also of kind "O" with numpy 1
        return isinstance(getattr(node.metadata, "dtype", None), VariableLengthBytes)

    def read_full(self, node):
        return node[...]

    def read_non_tensor(self, node):
        marker = self._non_tensor_marker(node)
        if marker is None:
            # foreign zarr store: return the raw payload
            return node[()]
        encoding = marker.get("encoding") if isinstance(marker, dict) else None
        if encoding == "json":
            return json.loads(node[...].tobytes().decode("utf-8"))
        if encoding != "pickle":
            raise ValueError(f"Unknown zarr non-tensor encoding: {encoding!r}.")
        if not self.allow_pickle:
            raise RuntimeError(
                "Refusing to load pickled non-tensor data from a zarr TensorDict. "
                "Pickle can execute arbitrary code. Pass allow_pickle=True only "
                "when the saved data is trusted. "
                f"Refused node: {node.name!r}"
            )
        return pickle.loads(node[...].tobytes())

    @staticmethod
    def _normalize_index(idx):
        if isinstance(idx, tuple) and len(idx) == 0:
            return Ellipsis
        return idx

    @staticmethod
    def _as_dim0_bool_mask(idx):
        """Returns a 1D boolean mask over dim 0 if idx is one, else None."""
        if isinstance(idx, tuple):
            if len(idx) != 1:
                return None
            idx = idx[0]
        if (
            isinstance(idx, np.ndarray)
            and idx.dtype == np.dtype("bool")
            and idx.ndim == 1
        ):
            return idx
        return None

    def read_at(self, node, idx, device):
        idx = self._normalize_index(idx)
        try:
            return torch.as_tensor(node[idx], device=device)
        except (TypeError, IndexError, ValueError) as err:
            mask = self._as_dim0_bool_mask(idx)
            if mask is not None:
                return torch.as_tensor(node.oindex[mask], device=device)
            warnings.warn(
                "Indexing a zarr.Array with this index type is not supported "
                "out-of-core. tensordict will load the entire array in memory "
                "and index it. This is suboptimal and may lead to performance issues."
            )
            try:
                return torch.as_tensor(node[...], device=device)[idx]
            except Exception:
                raise err

    @staticmethod
    def _selection_shape(node, idx):
        """The shape of ``node[idx]``, or ``None`` for an index torch cannot apply."""
        try:
            return tuple(_getitem_batch_size(torch.Size(node.shape), idx))
        except Exception:
            return None

    @classmethod
    def _check_fits(cls, node, idx, value):
        """Raises if ``value`` does not fit ``node[idx]``.

        Returns the shape of ``value`` without the leading 1s that the write
        drops, or ``None`` if the selection's shape is unknown.
        """
        # zarr cuts a value that is larger than the selection to fit it,
        # where numpy, h5py and torch raise.
        target = cls._selection_shape(node, idx)
        if target is None:
            # an index torch cannot apply: the write below handles it
            return None
        shape = value_shape = tuple(getattr(value, "shape", ()))
        while len(shape) > len(target) and shape[0] == 1:
            shape = shape[1:]
        try:
            fits = np.broadcast_shapes(shape, target) == target
        except ValueError:
            fits = False
        if not fits:
            raise RuntimeError(
                f"Cannot write a value of shape {value_shape} into a "
                f"selection of shape {target}."
            )
        return shape

    @classmethod
    def _copy_int_arrays(cls, idx):
        """``idx`` with an int64 copy of each array of integers in it.

        But not of uint64, whose large values int64 cannot hold.
        """
        if isinstance(idx, tuple):
            return tuple(cls._copy_int_arrays(item) for item in idx)
        if (
            isinstance(idx, np.ndarray)
            and idx.dtype.kind in "iu"
            and np.can_cast(idx.dtype, np.int64)
        ):
            return idx.astype(np.int64)
        return idx

    def write_at(self, node, idx, value) -> None:
        original_idx = self._normalize_index(idx)
        # zarr before 3.4 adds the length of the dim to the negative entries of
        # an index array, in place and in the dtype of the array: it gets int64
        # copies (#4126)
        idx = self._copy_int_arrays(original_idx)
        strings = None
        if (
            isinstance(value, _ZarrNonTensorPayload)
            and (kind := self.node_dtype(node).kind) in ("T", "U", "O")
            and self._non_tensor_marker(node) is None
        ):
            # A native string column stores the text directly.
            raw_value = (
                json.loads(value.payload) if value.encoding == "json" else value.raw
            )
            if isinstance(raw_value, str):
                value = raw_value
            elif idx is Ellipsis:
                # a whole column of strings (#3816)
                strings = _string_array(raw_value, node.ndim)
                if strings is not None and strings.ndim == node.ndim:
                    if (
                        strings.flags.f_contiguous
                        and not strings.flags.c_contiguous
                        and kind != "U"
                    ):
                        # zarr before 3.3 can write a Fortran-ordered str
                        # array into a variable-length column in memory
                        # order (#3874)
                        strings = np.asanyarray(strings, order="C")
                    value = strings
                strings = None
            if (
                isinstance(value, _ZarrNonTensorPayload)
                and isinstance(raw_value, np.ndarray)
                and not self._is_bytes_column(node)
            ):
                # an array of strings at an index, or of another number of
                # dimensions than the column (#3851); an empty selection
                # keeps the value as it is
                target = self._selection_shape(node, idx)
                if target is not None and 0 not in target:
                    strings = _string_array(raw_value, node.ndim)
                    if strings is not None:
                        value = strings
        if (
            isinstance(value, _ZarrNonTensorPayload)
            and idx is Ellipsis
            and self._is_bytes_column(node)
            and self._non_tensor_marker(node) is None
        ):
            # a whole column of bytes (#3830)
            raw_value = (
                json.loads(value.payload) if value.encoding == "json" else value.raw
            )
            data = _bytes_array(raw_value, node.ndim)
            if data is not None and data.ndim == node.ndim:
                if (
                    data.flags.f_contiguous
                    and not data.flags.c_contiguous
                    and kind != "S"
                ):
                    # the same for bytes (#3874); the first test of this
                    # method set kind to the column's
                    data = np.ascontiguousarray(data)
                value = data
        if (
            isinstance(value, _ZarrNonTensorPayload)
            and (dtype := self.node_dtype(node)).kind in ("b", "S", "T", "U", "O", "V")
            and self._non_tensor_marker(node) is None
            and not node.read_only
        ):
            # zarr would store the str() of the payload object, or True in a
            # bool column (#3851)
            raw_value = (
                json.loads(value.payload) if value.encoding == "json" else value.raw
            )
            if (dtype.kind == "b" and isinstance(raw_value, (bool, np.bool_))) or (
                dtype.kind == "S"
                and isinstance(raw_value, bytes)
                # not cut, and no NUL dropped at its end
                and np.array(raw_value, dtype=dtype).item() == raw_value
            ):
                value = raw_value
            else:
                try:
                    size = np.broadcast_to(False, node.shape)[idx].size
                except IndexError:
                    size = None
                if not size:
                    # zarr selects elements with some indices that numpy
                    # refuses, such as a mask and a list, or calls empty
                    try:
                        if not (size := np.size(node[idx])):
                            return
                    except (TypeError, IndexError, ValueError):
                        if size is None:
                            raise
                if size:
                    kind = type(raw_value).__name__
                    if isinstance(raw_value, np.ndarray):
                        kind = f"{kind} ({raw_value.dtype})"
                    cut = ""
                    if dtype.kind == "S" and isinstance(raw_value, bytes):
                        cut = np.array(raw_value, dtype=dtype).item()
                        cut = f", which would store {cut!r}"
                    raise TypeError(
                        f"Cannot write a value of type {kind} in place into the "
                        f"zarr array {node.name!r} of dtype {dtype}{cut}. To replace "
                        "the whole entry, set it with inplace=False."
                    )
                # numpy selects nothing with an index that zarr refuses: the
                # write below raises for it, or stores nothing
                value = np.zeros((), dtype=dtype)
        shape = self._check_fits(node, idx, value)
        if (
            # perf: the bytes of a non-tensor value are 1D uint8, most entries not.
            # A group, which holds a tensordict, has no ndim
            getattr(node, "ndim", None) == 1
            and node.dtype == np.uint8
            and not isinstance(value, _ZarrNonTensorPayload)
            and self._non_tensor_marker(node) is not None
            and not node.read_only
        ):
            # a number or a tensor in these bytes makes the entry unreadable
            # (#4328, #4397)
            try:
                selected = np.broadcast_to(False, node.shape)[original_idx].size
            except IndexError:
                # the write below raises for the index
                selected = 0
            if selected:
                raise _InplaceWriteError(
                    "Cannot write a tensor or a number in place into the zarr array "
                    f"{node.name!r}, which holds a non-tensor value. To replace the "
                    "whole entry, set it with inplace=False, or set a NonTensorData."
                )
        if strings is not None:
            # zarr writes the str() of an array of shape (1,) into a single
            # element: drop the leading 1s, as the write would (#3851); zarr
            # 3.1.x writes a str array that is not C-ordered out of order
            value = np.ascontiguousarray(strings).reshape(shape)
            if value.ndim == 0:
                # zarr 3.1.x takes a str, not a 0-d array, at an int index
                value = value.item()
        try:
            node[idx] = value
        except (TypeError, IndexError, ValueError) as err:
            mask = self._as_dim0_bool_mask(idx)
            if mask is not None:
                node.oindex[mask] = value
                return
            warnings.warn(
                "Indexing a zarr.Array with this index type is not supported "
                "out-of-core. tensordict will load the entire array in memory, "
                "index it and write it back. This is suboptimal and may lead to "
                "performance issues."
            )
            try:
                full = node[...]
                full[original_idx] = value
                node[...] = full
            except Exception:
                raise err

    def write_masked(self, node, mask, value) -> None:
        node[mask] = value

    def write_full(self, node, value) -> None:
        node[...] = value

    def _parent_and_name(self, file, key):
        if "/" in key:
            path, name = key.rsplit("/", 1)
            return file.require_group(path), name
        return file, key

    @staticmethod
    def _array_dtype(value, kwargs):
        # #4314: the dtype option is the dtype of each new array, as in h5py.
        # HDF5 converts each kind of number only into these kinds
        target = kwargs.get("dtype")
        if target is None:
            return value.dtype
        target = np.dtype(target)
        casts = {"b": "biuf", "i": "biuf", "u": "biuf", "f": "iuf", "c": "c"}
        if target.kind not in casts.get(value.dtype.kind, ""):
            raise TypeError(
                f"Cannot store values of dtype {value.dtype} in a zarr array of "
                f"dtype {target}, the dtype option."
            )
        if target.kind in "iu" and value.size:
            # NumPy would wrap a number that the integers cannot hold. Python
            # compares ints and floats exactly, and NaN fails both tests
            data, info = value[...], np.iinfo(target.str)
            low, high = data.min().item(), data.max().item()
            if not (info.min - 1 < low and high < info.max + 1):
                raise TypeError(
                    f"Cannot store values from {low} to {high} in a zarr array "
                    f"of dtype {target}, the dtype option."
                )
        return target

    def _create_kwargs(self, shape, kwargs):
        create_kwargs = dict(kwargs)
        create_kwargs.pop("dtype", None)
        if "compressors" not in create_kwargs:
            create_kwargs["compressors"] = None
        chunks = create_kwargs.pop("chunks", None)
        if len(shape):
            if chunks is None:
                # one chunk per leaf by default: this is the checkpoint-friendly
                # layout (single read per tensor); pass chunks=... for datasets
                chunks = shape
            else:
                # a single chunks spec applies to every leaf regardless of rank:
                # it constrains the leading dimensions, trailing ones stay whole
                if isinstance(chunks, int):
                    chunks = (chunks,)
                chunks = tuple(chunks)[: len(shape)]
                chunks = chunks + tuple(shape[len(chunks) :])
            create_kwargs["chunks"] = tuple(max(1, int(c)) for c in chunks)
        return create_kwargs

    def try_create_dataset(
        self, file, key, value, kwargs, *, replaced: bool = False
    ) -> bool:
        from zarr.errors import ContainsArrayError, ContainsGroupError

        attributes = {}
        if isinstance(value, _NonTensorStackArray):
            attributes[_STACK_ATTR] = list(value.shape)
            value = value.array
        if isinstance(value, _ZarrNonTensorPayload):
            # payloads are small metadata blobs: always use the default layout.
            # The marker is set with the array so that its zarr.json is written
            # once: an append-only store (e.g. ZipStore) cannot replace an entry
            kwargs = {
                "attributes": {
                    **attributes,
                    _ZARR_NON_TENSOR_ATTR: {"encoding": value.encoding},
                }
            }
            value = np.frombuffer(value.payload, dtype=np.uint8)
            dtype = value.dtype
        else:
            value = np.asarray(value)
            dtype = self._array_dtype(value, kwargs)
            if attributes:
                # the strings of a stack, in zarr's variable-length
                # string type: an element can then be replaced by a longer string
                attributes = {**(kwargs.get("attributes") or {}), **attributes}
                kwargs = {**kwargs, "attributes": attributes}
                dtype = str
        parent, name = self._parent_and_name(file, key)
        try:
            array = parent.create_array(
                name,
                shape=value.shape,
                dtype=dtype,
                **self._create_kwargs(value.shape, kwargs),
            )
        except (ContainsArrayError, ContainsGroupError):
            return False
        if value.size:
            array[...] = value
        self._after_structural_change(file)
        return True

    def copy_dataset(self, dest_file, key, src_node, kwargs) -> None:
        parent, name = self._parent_and_name(dest_file, key)
        # the source attributes take precedence over user-passed ones
        attributes = {**(kwargs.get("attributes") or {}), **src_node.attrs}
        dtype = src_node.metadata.dtype
        # a payload keeps its bytes, as try_create_dataset writes them
        if kwargs.get("dtype") is not None and not self._non_tensor_marker(src_node):
            dtype = self._array_dtype(src_node, kwargs)
        array = parent.create_array(
            name,
            shape=src_node.shape,
            # NumPy 1.x exposes variable-length strings as ambiguous object dtype.
            dtype=dtype,
            **self._create_kwargs(src_node.shape, {**kwargs, "attributes": attributes}),
        )
        if src_node.size:
            array[...] = src_node[...]

    def create_group(self, file, key, metadata=None) -> None:
        # the metadata is written with the group so that its zarr.json is
        # written once: an append-only store (e.g. ZipStore) cannot replace it
        self._check_parents(file, key)
        file.create_group(key, attributes=_zarr_metadata_attributes(metadata))
        self._after_structural_change(file)

    def encode_non_tensor(self, value):
        try:
            payload = json.dumps(value)
            if json.loads(payload) == value:
                return _ZarrNonTensorPayload(payload.encode("utf-8"), "json")
        except (TypeError, ValueError):
            pass
        return _ZarrNonTensorPayload(pickle.dumps(value), "pickle", value)

    def encode_non_tensor_stack(self, values, shape, kwargs):
        if _all_of_type(values, len(shape), str):
            array = np.array(values)
            strings = values
            for _ in shape[1:]:
                strings = chain.from_iterable(strings)
            text = "".join(strings)
            # as JSON: a string with a lone surrogate, which zarr cannot encode
            # (#3848), and one that ends in NUL, because numpy drops it there
            if _is_utf8(text) and ("\x00" not in text or array.tolist() == values):
                return _NonTensorStackArray(array, shape)
        return _NonTensorStackArray(self.encode_non_tensor(values), shape)

    def read_non_tensor_stack(self, node):
        if self._non_tensor_marker(node) is not None:
            return self.read_non_tensor(node)
        return node[...].tolist()

    # zarr lists the members of a group in the order in which their reads
    # complete, unless the listing comes from consolidated metadata: sort them
    # by name at each level, as h5py lists them, so that keys() and values()
    # give one order
    @staticmethod
    def _consolidated(file) -> bool:
        metadata = getattr(file, "metadata", None)
        return getattr(metadata, "consolidated_metadata", None) is not None

    def keys(self, file):
        if self._consolidated(file):
            return file.keys()
        return sorted(file.keys())

    def groups(self, file):
        # one listing, instead of a lookup of each member
        if self._consolidated(file):
            return file.groups()
        return sorted(file.groups(), key=lambda item: item[0])

    def walk_keys(self, file):
        names = (name for name, _ in file.members(max_depth=None))
        if not self._consolidated(file):
            names = sorted(names, key=lambda name: name.split("/"))
        yield from names

    def contains(self, file, key) -> bool:
        return key in file

    def delete(self, file, key) -> None:
        del file[key]
        self._after_structural_change(file)

    def move(self, file, old_key, new_key) -> None:
        if self.contains(file, new_key):
            raise KeyError(f"key {new_key} already present in TensorDict.")
        if not old_key.strip("/\\") and not file.read_only:
            # #4294: the path names the group itself, which the copy below
            # would copy into its own child, then delete. zarr raises first
            # where it finds no node, as before, else h5py's error:
            file[old_key]
            raise KeyError(f"key {old_key} not found in TensorDict.")
        try:
            file.move(old_key, new_key)
            self._after_structural_change(file)
            return
        except NotImplementedError:
            pass
        # zarr-python does not implement Group.move yet: copy then delete.
        node = file[old_key]
        # the copy of an array raises if the node right above it is an array
        above = self.is_array(node) and new_key.rpartition("/")[0]
        if "\\" in new_key and not (above and self.is_array(file.get(above))):
            above = ""  # zarr reads a backslash as "/": check each part
        self._check_parents(file, above or new_key, old_key)
        self._copy_node(file, new_key, node)
        self.delete(file, old_key)

    def _check_parents(self, file, path, sibling="") -> None:
        # zarr 3.1.1 and 3.1.2 create a node below an array, which hides it (#4457)
        path, sibling = (p.replace("\\", "/").rstrip("/") for p in (path, sibling))
        while "/" in path and not file.read_only:
            path = path.rpartition("/")[0]
            if sibling.startswith(f"{path}/"):
                return  # a node that exists is already there
            if self.is_array(file.get(path)):
                raise ValueError(f"Cannot write below {path}: it is an array.")

    def _copy_node(self, file, new_key, node) -> None:
        if self.is_array(node):
            parent, name = self._parent_and_name(file, new_key)
            array = parent.create_array(
                name,
                shape=node.shape,
                dtype=node.metadata.dtype,
                chunks=node.chunks,
                attributes=dict(node.attrs),
            )
            if node.size:
                array[...] = node[...]
        else:
            group = file.require_group(new_key)
            attrs = dict(node.attrs)
            if attrs:
                group.attrs.update(attrs)
            for subkey in node.keys():
                self._copy_node(file, f"{new_key}/{subkey}", node[subkey])

    def is_read_only(self, file) -> bool:
        return file.read_only

    def getstate(self, file) -> dict:
        # zarr v3 groups (and their stores) are natively picklable
        return {"zarr_group": file}

    def setstate(self, state):
        return state.pop("zarr_group")

    def read_attrs_metadata(self, group) -> dict | None:
        try:
            metadata = group.attrs.get(_ZARR_METADATA_ATTR)
        except Exception:
            return None
        if metadata is None:
            return None
        return dict(metadata)

    def write_attrs_metadata(self, group, metadata: dict) -> None:
        try:
            if group.attrs.get(_ZARR_METADATA_ATTR) == metadata:
                # written when the group was created
                return
            group.attrs[_ZARR_METADATA_ATTR] = metadata
        except Exception:
            # best effort: read-only stores cannot persist metadata
            pass


def _zarr_metadata_attributes(metadata: dict | None) -> dict | None:
    if metadata is None:
        return None
    return {_ZARR_METADATA_ATTR: metadata}


def _attrs_metadata(batch_size, names) -> dict:
    """The batch size and names that a group persists in its attributes."""
    metadata = {"batch_size": list(batch_size), "version": 1}
    if names is not None:
        metadata["names"] = list(names)
    return metadata


_BACKENDS: dict[str, Type[_PersistentBackend]] = {
    "h5": _H5Backend,
    "zarr": _ZarrBackend,
}


def _leaves(value) -> list:
    """The tensors and non-tensor data in ``value``, or ``[value]`` for a leaf."""
    if is_tensor_collection(value) and not is_non_tensor(value):
        return list(value.values(True, True, is_leaf=_is_leaf_nontensor))
    return [value]


def _holds_mask_tensor(element) -> bool:
    """Whether a tuple or list in an index holds a bool or uint8 tensor or NumPy array, at any depth."""
    for e in element:
        if isinstance(e, (tuple, list)):
            if _holds_mask_tensor(e):
                return True
        elif isinstance(e, torch.Tensor) and e.dtype in (torch.bool, torch.uint8):
            return True
        elif isinstance(e, np.ndarray) and e.dtype in (np.bool_, np.uint8):
            return True
    return False


class PersistentTensorDict(
    _NoShapeOps, _NoVmap, _NoSetNonTensor, _NoSelectExclude, TensorDictBase
):
    """A tensordict whose entries live in an HDF5 file or a Zarr store.

    The HDF5 backend (``backend="h5"``) needs ``h5py``. The Zarr backend
    (``backend="zarr"``) needs ``zarr>=3.1.1``. Each read of an entry loads it
    from the file into a new tensor, so ``ptd["a"] is ptd["a"]`` is
    ``False``, and in-place changes to the tensor that you read do not reach
    the file. Writes (``ptd["a"] = value``) go to the file, and so do the
    in-place methods of the tensordict, such as ``ptd.add_(1)`` and
    ``ptd.update_(other)``.

    Use it to read or write existing HDF5 or Zarr data. To keep tensordict
    data on disk for fast reloads, use :meth:`~tensordict.TensorDictBase.memmap`
    instead. :ref:`storage` compares the storage backends, and
    :ref:`choosing-a-container` compares the containers.

    Open a file with :meth:`from_h5` or :meth:`from_zarr`. Create one from
    data with :meth:`from_dict`. Call :meth:`close` when you are done: the
    file stays open when the object goes out of scope. To load every entry
    into memory, call :meth:`~tensordict.TensorDictBase.to_tensordict`.

    Like other :class:`~tensordict.TensorDictBase` subclasses,
    :class:`PersistentTensorDict` has a ``device`` attribute. This does not
    mean that the data is stored on that device: the entries are cast to it
    when they are read.

    With the h5 backend, a string that tensordict wrote, which it marks with
    an attribute, comes back as ``str`` (since TensorDict 0.17, as with the
    other backends). Strings that other tools wrote come back as ``bytes``.

    With the h5 backend, a Python ``int``, ``float``, ``bool`` or ``complex``
    comes back as a NumPy scalar, such as ``numpy.int64``. Starting with
    TensorDict 0.18, the default will change to the Python value for the
    numbers that tensordict wrote, which it marks with an attribute; reading
    one as a NumPy scalar warns until then. Stored NumPy scalars, and numbers
    that other tools or older versions wrote, stay NumPy scalars.

    Keyword Args:
        batch_size (torch.Size or list of int, optional): the batch size of the
            tensordict: the leading dimensions that all its entries share.
            Defaults to ``None``, which gives ``[]``.
        filename (str, optional): the path to the h5 file or zarr store (for the
            zarr backend, a ``zarr.abc.store.Store`` instance is also accepted).
            Exclusive with ``group``. Defaults to ``None``.
        group (h5py.Group or zarr.Group, optional): an open file or group
            that holds the data. Exclusive with ``filename``. Defaults to
            ``None``.
        mode (str, optional): how the file is opened, as in :class:`h5py.File`:
            ``"r"`` (read only), ``"r+"`` (read and write, the file must
            exist), ``"w"`` (create, or truncate an existing file), ``"w-"``
            or ``"x"`` (create, fail if the file exists), ``"a"`` (read and
            write, create the file if needed). Defaults to ``"r"``.
        backend (str, optional): the storage backend, ``"h5"`` (requires
            ``h5py``) or ``"zarr"`` (requires ``zarr>=3.1.1``). Defaults to
            ``"h5"``.
        device (torch.device, str or int, optional): the device that the
            entries are cast to when they are read. Defaults to ``None``: the
            entries are read on CPU and ``ptd.device`` is ``None``.
        validate_batch_size (bool, optional): if ``True``, the constructor
            checks the batch size against the shapes of the stored arrays,
            which reads the metadata of the whole store. Defaults to ``True``.
        non_tensor_as_stack (bool, optional): if ``True``, a non-tensor array
            that tensordict did not write, such as a string column written by
            another tool, reads as a
            :class:`~tensordict.NonTensorStack` of its rows when its leading
            dims equal the batch size, so that indexing the tensordict selects
            its rows. Otherwise it reads as one
            :class:`~tensordict.NonTensorData` that holds the whole array.
            Defaults to ``False``.
        allow_pickle (bool, optional): with the zarr backend, whether
            pickled non-tensor entries can be read. Pickle can run arbitrary
            code: pass ``True`` only for trusted data. ``False`` raises
            before decoding a pickle. Defaults to ``None``, which raises as
            ``False`` does (since TensorDict 0.17). Tensor and JSON entries,
            and the h5 backend, are not affected.
        **kwargs: passed to :meth:`h5py.Group.create_dataset` (h5 backend) or
            :meth:`zarr.Group.create_array` (zarr backend) when an entry is
            written. With the zarr backend, arrays are stored as a single
            chunk without compression by default; pass ``chunks=...`` or
            ``compressors=...`` to change it.

    Examples:
        >>> import os
        >>> import tempfile
        >>> import torch
        >>> from tensordict import PersistentTensorDict
        >>> with tempfile.TemporaryDirectory() as tmpdir:
        ...     path = os.path.join(tmpdir, "data.h5")
        ...     data = PersistentTensorDict(filename=path, batch_size=[3], mode="w")
        ...     data["a", "b"] = torch.zeros(3, 4)
        ...     data["a", "b"] += 1
        ...     print(type(data["a"]).__name__, data["a", "b"][0])
        ...     data.close()
        PersistentTensorDict tensor([1., 1., 1., 1.])

    """

    _td_dim_names = None
    _masking_on_dense_copy = True
    _to_writes_back_in_place = True
    _rename_key_lenient = True
    LOCKING = None
    # each read loads the entry from the file into a new tensor
    _reads_return_copies = True
    _leaves_built_on_read = True
    _pin_memory_unsupported = True
    _storage_holds_no_gradients = True
    _copy_shares_storage = True
    _fills_without_reading = True
    # td[key] = value writes into an existing array of the file
    _setitem_key_inplace = BEST_ATTEMPT_INPLACE
    # _change_batch_size raises, so an in-place shape method that changes the
    # batch size raises before it rewrites the datasets
    _inplace_batch_size_change = False
    # an open file cannot be sent to the workers of map
    _map_on_dense_copies = True
    # for the pickles made before non_tensor_as_stack
    _non_tensor_as_stack = False
    # (weakref to the tensordict that caches this one, key in it), or None
    _nested_parent = None

    if TYPE_CHECKING:
        # save, dumps, memmap and memmap_like return a TensorDict (#3320).
        def save(  # type: ignore[override]  # ty: ignore[invalid-method-override]  # returns a TensorDict (#3320)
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

        def dumps(  # type: ignore[override]  # ty: ignore[invalid-method-override]  # returns a TensorDict (#3320)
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

        def memmap(  # type: ignore[override]  # ty: ignore[invalid-method-override]  # returns a TensorDict (#3320)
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

        def memmap_like(  # type: ignore[override]  # ty: ignore[invalid-method-override]  # returns a TensorDict (#3320)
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

    def __init__(
        self,
        *,
        batch_size=None,
        filename=None,
        group=None,
        mode="r",
        backend="h5",
        device=None,
        validate_batch_size: bool = True,
        non_tensor_as_stack: bool = False,
        allow_pickle: bool | None = None,
        **kwargs,
    ):
        if allow_pickle is not None and not isinstance(allow_pickle, bool):
            raise TypeError("allow_pickle must be a bool or None.")
        if batch_size is None:
            batch_size = torch.Size(())
        _td_base._FILES_OPENED = True
        self._lock_id = set()
        backend_cls = _BACKENDS.get(backend)
        if backend_cls is None:
            raise NotImplementedError(
                f"Unknown backend {backend!r}. Supported backends are {sorted(_BACKENDS)}."
            )
        self.backend = backend
        self._backend = backend_cls(locking=self.LOCKING)
        self._backend.allow_pickle = allow_pickle
        self._backend.check_available()

        self.filename = filename
        self.mode = mode
        if filename is not None and group is None:
            self.file = self._backend.open_file(filename, mode)
        elif group is not None:
            self.file = group
        else:
            raise RuntimeError(
                f"Either group or filename must be provided, and not both. Got group={group} and filename={filename}."
            )
        self._batch_size = torch.Size(batch_size)
        self._device = torch.device(device) if device is not None else None
        self._is_shared = False
        self._is_memmap = False
        self._dataset_kwargs = kwargs

        # we use this to allow nested tensordicts to have a different batch-size
        self._nested_tensordicts = {}
        self._pin_mem = False
        self._non_tensor_as_stack = non_tensor_as_stack

        # this must be kept last
        if validate_batch_size:
            self._check_batch_size(self._batch_size)

    @classmethod
    def _open_h5(
        cls,
        filename,
        *,
        mode="r",
        batch_size: torch.Size | None = None,
        non_tensor_as_stack: bool = False,
        auto_batch_size: bool = False,
    ):
        """Opens an h5 file; the public :meth:`~.from_h5` calls it.

        The batch sizes and names are restored as by :meth:`~._open_zarr`.
        With ``auto_batch_size``, a stored root batch size that does not fit
        the entries is inferred instead, as before 0.17.
        """
        out = cls(
            filename=filename,
            mode=mode,
            batch_size=batch_size,
            non_tensor_as_stack=non_tensor_as_stack,
            validate_batch_size=False,
        )
        # before the check of the batch size, which reads the nested groups
        out._backend.restores_metadata = True
        if batch_size is None:
            out._backend.lock_reads_groups = True
            try:
                out._restore_batch_size(
                    infer_unfit=auto_batch_size, resized=auto_batch_size
                )
            except ValueError as err:
                # since #4290, such as for an array that another tool added
                raise ValueError(
                    f"{err} The file stores this batch size. Pass "
                    "auto_batch_size=True to infer the batch size from the "
                    "entries, as TensorDict 0.16 did."
                ) from err
        else:
            out._check_batch_size(out._batch_size)
        return out

    @classmethod
    def _open_zarr(
        cls,
        filename,
        *,
        mode="r",
        batch_size: torch.Size | None = None,
        non_tensor_as_stack: bool = False,
        allow_pickle: bool | None = None,
        auto_batch_size: bool = False,
    ):
        """Opens a zarr store; the public :meth:`~.from_zarr` calls it.

        Without ``batch_size``, the batch size (and the dimension names) are
        read from the ``"__tensordict__"`` attribute that :meth:`~.from_dict`
        and :meth:`~tensordict.TensorDictBase.to_zarr` write, or else each
        nested tensordict gets the largest batch size that its entries share.
        """
        out = cls(
            filename=filename,
            mode=mode,
            batch_size=batch_size,
            backend="zarr",
            non_tensor_as_stack=non_tensor_as_stack,
            allow_pickle=allow_pickle,
        )
        if batch_size is None:
            out._restore_batch_size(resized=auto_batch_size)
        return out

    def _restore_batch_size(
        self, infer_unfit: bool = False, resized: bool = False
    ) -> None:
        """Sets the batch size and names stored in the attributes of the root, or else the largest batch size of the entries.

        Each nested tensordict gets its stored batch size when it is read (see
        :meth:`~._make_nested`). A stored batch size that does not fit the
        entries raises, or with ``infer_unfit`` is inferred. ``resized`` says
        that :meth:`~.auto_batch_size_` follows.
        """
        metadata = self._backend.read_attrs_metadata(self.file) or {}
        batch_size = metadata.get("batch_size")
        if batch_size is not None:
            batch_size = torch.Size(batch_size)
            # the check caches the nested tensordicts: one without a stored
            # batch size takes the root's, unless auto_batch_size_ follows
            old_batch_size = self._batch_size
            if not resized:
                self._batch_size = batch_size
            try:
                self._check_batch_size(batch_size)
            except ValueError:
                self._batch_size = old_batch_size
                if not infer_unfit:
                    raise
                # such as an UnbatchedTensor, saved as a plain array
                batch_size = None
        if batch_size is not None:
            self._batch_size = batch_size
            names = metadata.get("names")
            if names:
                self.names = names
        else:
            # a file written by another program or an older tensordict, or a
            # stored batch size that from_h5(auto_batch_size=True) infers
            _set_max_batch_size(self)

    @classmethod
    def from_dict(
        cls,
        input_dict,
        filename,
        *,
        auto_batch_size: bool = False,
        batch_size=None,
        device=None,
        backend: str = "h5",
        batch_dims: int | None = None,
        allow_pickle: bool | None = None,
        **kwargs,
    ):
        """Writes a dict or a tensordict to a new HDF5 file or Zarr store and returns it opened.

        The file is created, or truncated if it exists, and the result is open
        for reading and writing. An input that reads from the zarr store at
        ``filename`` is read into memory first, so it must fit there. If such a
        save is interrupted, the data that it has not written yet is lost.

        Args:
            input_dict (dict or TensorDictBase): the data to write.
            filename (str or Path): the path of the h5 file or zarr store.

        Keyword Args:
            auto_batch_size (bool, optional): not used. The batch size comes
                from ``batch_size``, or from the input as described there,
                whatever the value of this argument
                (`#2247 <https://github.com/pytorch/tensordict/issues/2247>`_).
                Defaults to ``False``.
            batch_size (torch.Size or list of int, optional): the batch size of
                the result. Defaults to ``None``: a tensordict input keeps its
                batch size, and a dict input gets the largest leading shape
                that all its entries share.
            device (torch.device, str or int, optional): the device that the
                entries are cast to when they are read. Defaults to ``None``,
                which reads them on the CPU.
            backend (str, optional): the storage backend, ``"h5"`` or
                ``"zarr"``. Defaults to ``"h5"``.
            batch_dims (int, optional): for a dict input without
                ``batch_size``, the number of leading dimensions of the
                inferred batch size. Exclusive with ``batch_size``. Defaults to
                ``None``.
            allow_pickle (bool, optional): with the zarr backend, whether the
                returned tensordict can read pickled non-tensor entries.
                ``False`` raises on them. Defaults to ``None``, which reads
                them, as ``True`` does, since they were written by this call.
                Reopening the store uses the policy of the new call.
            **kwargs: passed to :meth:`h5py.Group.create_dataset` (h5 backend)
                or :meth:`zarr.Group.create_array` (zarr backend).

        Returns:
            A :class:`PersistentTensorDict` instance linked to the newly created file.

        Examples:
            >>> import os
            >>> import tempfile
            >>> import torch
            >>> from tensordict import PersistentTensorDict
            >>> with tempfile.TemporaryDirectory() as tmpdir:
            ...     ptd = PersistentTensorDict.from_dict(
            ...         {"a": torch.zeros(3, 4), "b": {"c": torch.ones(3)}},
            ...         os.path.join(tmpdir, "data.h5"),
            ...     )
            ...     print(ptd.batch_size, ptd["b", "c"])
            ...     ptd.close()
            torch.Size([3]) tensor([1., 1., 1.])

        """
        return cls._from_dict(
            input_dict,
            filename,
            batch_size=_normalize_from_dict_args(
                input_dict, batch_size=batch_size, batch_dims=batch_dims
            ),
            device=device,
            backend=backend,
            batch_dims=batch_dims,
            allow_pickle=allow_pickle,
            **kwargs,
        )

    @classmethod
    def _from_dict(
        cls,
        input_dict,
        filename,
        *,
        batch_size=None,
        device=None,
        backend: str = "h5",
        names=None,
        batch_dims=None,
        allow_pickle: bool | None = None,
        **kwargs,
    ):
        _refuse_packed(input_dict, f"Writing a {backend} file")
        if allow_pickle is not None and not isinstance(allow_pickle, bool):
            raise TypeError("allow_pickle must be a bool or None.")
        # Only this writer truncates the store and knows all its values.
        if backend == "zarr" and allow_pickle is None:
            allow_pickle = True
        # from_dict, which also sets the dimension names before writing the
        # metadata, so that a store that cannot replace an entry gets it once
        backend_cls = _BACKENDS.get(backend)
        if backend_cls is None:
            raise NotImplementedError(
                f"Unknown backend {backend!r}. Supported backends are {sorted(_BACKENDS)}."
            )
        _has_batch_size = True
        if batch_size is None:
            if is_tensor_collection(input_dict):
                batch_size = input_dict.batch_size
            else:
                _has_batch_size = False
                batch_size = torch.Size([])
        metadata = None
        if _has_batch_size:
            metadata = _attrs_metadata(batch_size, _source_names(input_dict, names))
        source = values = input_dict
        if not is_tensor_collection(source):
            source = TensorDict(source, batch_size=batch_size)
        opener = backend_cls(locking=cls.LOCKING)
        if backend == "h5":
            # raises before an existing file is emptied (#4090)
            for key in _nul_keys(source):
                opener.path(key, new=True)
        if (
            backend == "zarr"
            and _td_base._FILES_OPENED
            and any(_changes_source(td, filename) for td in _zarr_files_in(source))
        ):
            source = values = source.to_tensordict()
        file = opener.open_new_file(filename, metadata)

        # let's make a tensordict first
        out = cls(
            group=file,
            batch_size=batch_size,
            device=device,
            backend=backend,
            allow_pickle=allow_pickle,
            **kwargs,
        )
        out._backend.metadata_on_create = _has_batch_size
        # one UnbatchedTensor warning per save, however many leaves (#3264)
        outer = getattr(_UNBATCHED_SAVE, "warned", None)
        if outer is None:
            _UNBATCHED_SAVE.warned = False
        try:
            out.update(source)
        finally:
            if outer is None:
                _UNBATCHED_SAVE.warned = None
        out._backend.metadata_on_create = False
        if not _has_batch_size:
            _set_max_batch_size(out)
            if batch_dims is not None:
                out.auto_batch_size_(batch_dims=batch_dims)
        if names is None:
            names = _source_names(input_dict)
            # a batch size with other dims than the source drops them
            if names is not None and len(names) != out.batch_dims:
                names = None
        if names is not None:
            out.names = names
        out._write_attrs_metadata()
        out._backend.finalize(out.file)
        # checked once the file is written, so that a call that fails in the
        # storage library keeps its error
        collision = _path_collision(values, backend)
        if collision is not None:
            out.close()
            raise ValueError(collision)
        return out

    def _write_attrs_metadata(self):
        """Persists batch size and names in the storage attributes (best effort)."""
        metadata = _attrs_metadata(self.batch_size, self._td_dim_names)
        self._backend.write_attrs_metadata(self.file, metadata)
        for td in self._nested_tensordicts.values():
            td._write_attrs_metadata()

    def _write_attrs_metadata_into(self, group):
        """Writes the batch size and names of each group of ``self`` on the same group of ``group``, a copy of the file.

        Walks the direct children, which have the batch sizes that
        ``self[key]`` returns. The cache can also hold entries under a nested
        key with a batch size that is not their own (#3263), and so can the
        copy of it that a clone makes (#3409). Creates the groups of
        ``group`` that hold no leaf (#3412).
        """
        metadata = _attrs_metadata(self.batch_size, self._td_dim_names)
        self._backend.write_attrs_metadata(group, metadata)
        for name, node in self._backend.groups(self.file):
            nested = self._process_array((name,), node)
            try:
                nested_group = group[name]
            except self._backend.missing_errors:
                # an empty group has no leaf to copy (#3412)
                metadata = _attrs_metadata(nested.batch_size, nested._td_dim_names)
                self._backend.create_group(group, name, metadata)
                nested_group = group[name]
            nested._write_attrs_metadata_into(nested_group)

    def _nested_batch_size_from_attrs(self, group):
        """Batch size persisted in a nested group's metadata, or ``None``."""
        metadata = self._backend.read_attrs_metadata(group)
        if metadata is not None and metadata.get("batch_size") is not None:
            return torch.Size(metadata["batch_size"])
        return None

    def _make_nested(self, key, group):
        """Builds (and caches the backend of) a nested PersistentTensorDict."""
        nested_batch_size = self._nested_batch_size_from_attrs(group)
        out = PersistentTensorDict(
            group=group,
            batch_size=(
                nested_batch_size if nested_batch_size is not None else self.batch_size
            ),
            device=self.device,
            backend=self.backend,
            # a persisted batch size was already validated at write time
            validate_batch_size=nested_batch_size is None,
            non_tensor_as_stack=self._non_tensor_as_stack,
            allow_pickle=self._backend.allow_pickle,
            **self._dataset_kwargs,
        )
        # threads that read one group get one tensordict: the one that lock_()
        # locks
        out = self._nested_tensordicts.setdefault(key, out)
        # share the backend instance so per-store state (e.g. the consolidated
        # metadata flag of the zarr backend) is tracked once per store
        out._backend = self._backend
        out._nested_parent = (weakref.ref(self), key)
        return out

    def _link_nested(self):
        """Records ``self`` as the parent of its cached nested tensordicts."""
        for key, td in self._nested_tensordicts.items():
            td._nested_parent = (weakref.ref(self), key)

    def close(self):
        """Closes the file or store of the tensordict.

        The file is not closed when the tensordict goes out of scope. After
        ``close()``, reading an entry raises a ``KeyError``. Writing one to
        an HDF5 file raises; whether a zarr store still accepts writes depends
        on the store (a local directory store does). ``close()`` of a nested
        tensordict closes the whole file or store.
        """
        self._backend.close(self.file)

    def _process_key(self, key, *, new: bool = False) -> str:
        return self._backend.path(_unravel_key_to_tuple(key), new=new)

    def _check_batch_size(self, batch_size) -> None:
        if not len(batch_size):
            # an empty batch size cannot mismatch any array
            return
        for key, metadata in self._items_metadata(
            include_nested=True, leaves_only=True
        ):
            if not metadata.get("array"):
                continue
            size = metadata["shape"]
            if torch.Size(size[: len(batch_size)]) != batch_size:
                # metadata alone cannot tell opaque-encoded non-tensor payloads
                # apart from genuine arrays (h5); fetch the node to double check
                array = self._get_array(key)
                if self._backend.is_non_tensor(array):
                    continue
                raise ValueError(
                    f"batch size and array size mismatch: array.shape={tuple(size)}, batch_size={batch_size}, array {array.name!r}."
                )

    def _get_array(self, key, default=NO_DEFAULT):
        try:
            key = self._process_key(key)
            array = self.file[key]
            return array
        except self._backend.missing_errors:
            if default is not NO_DEFAULT:
                return default
            # name the file, not the tensordict: its repr can read the file
            raise KeyError(f"key {key} not found in PersistentTensorDict {self.file}")

    def _process_array(self, key, array):
        if self._backend.is_array(array):
            if self.device is not None:
                device = self.device
            else:
                device = torch.device("cpu")
            # we convert to an array first to avoid "Creating a tensor from a list of numpy.ndarrays is extremely slow."
            if not self._backend.is_non_tensor(array):
                array = self._backend.read_full(array)
                out = torch.as_tensor(array, device=device)
                if self._pin_mem:
                    out = out.pin_memory()
            else:
                from tensordict.tensorclass import NonTensorData, NonTensorStack

                stack_shape = self._backend.non_tensor_stack_shape(array)
                if stack_shape is not None:
                    out = NonTensorStack._from_list(
                        self._backend.read_non_tensor_stack(array),
                        device=device,
                        ndim=len(stack_shape),
                    )
                elif (rows := self._non_tensor_rows(key, array)) is not None:
                    # one element per row, decoded as a NonTensorData would be
                    out = NonTensorStack._from_list(
                        self._backend.read_non_tensor(array).tolist(),
                        device=device,
                        ndim=len(rows),
                    )
                else:
                    array = self._backend.read_non_tensor(array)
                    # the batch size of the tensordict that holds the entry
                    out = NonTensorData(
                        data=array,
                        device=device,
                        batch_size=self._nested_owner(key).batch_size,
                    )
            return out
        elif len(key) > 1:
            # the group is read through the tensordicts that hold it, which
            # give it its batch size and names, as chained indexing does (#3410)
            return self._nested_owner(key)._process_array(key[-1:], array)
        else:
            out = self._nested_tensordicts.get(key)
            if out is None:
                out = self._make_nested(key, array)
            return out

    def _nested_owner(self, key):
        """The tensordict that holds the existing entry at ``key``, as chained indexing reads it."""
        owner = self
        for subkey in key[:-1]:
            # the cache saves a lookup in the file for each level
            nested = owner._nested_tensordicts.get((subkey,))
            owner = nested if nested is not None else owner._get_str(subkey, NO_DEFAULT)
        return owner

    def _non_tensor_rows(self, key, array):
        """The batch size of the rows that the unmarked non-tensor ``array`` reads as, or ``None``."""
        if not self._non_tensor_as_stack:
            return None
        # the rows are those of the tensordict that holds the entry
        owner = self
        for subkey in _unravel_key_to_tuple(key)[:-1]:
            owner = owner._get_str(subkey, NO_DEFAULT)
        if self._backend.holds_rows(array, owner.batch_size):
            return owner.batch_size
        return None

    @_cache_while_locked
    def _get_str(self, key: NestedKey, default, **kwargs):
        key = _unravel_key_to_tuple(key)
        array = self._get_array(key, default)
        if array is default:
            return array
        return self._process_array(key, array)

    _get_tuple = _get_str

    def _read_array_at(self, array, idx):
        """Reads ``array[idx]``, loading only the required part of the array when possible.

        Only indices that the storage library reads with the same semantics as
        torch, and efficiently, are delegated to it. Other indices are read in
        full and indexed in memory.
        """
        if self.device is not None:
            device = self.device
        else:
            device = torch.device("cpu")
        out = None
        if _is_basic_index(idx):
            try:
                out = self._backend.read_at(array, idx, device)
            except (TypeError, ValueError, IndexError, OSError):
                # e.g. out of bounds: torch raises the error below
                pass
        elif len(array.shape):
            span = _index_span(idx, array.shape[0])
            if span is not None:
                # Read the rows between the first and last selected ones as a
                # slice: point selection is slow in h5py and requires sorted,
                # unique indices.
                start, stop, local_idx = span
                out = self._backend.read_at(array, slice(start, stop), device)
                out = out[local_idx.to(out.device)]
        if out is None:
            out = torch.as_tensor(self._backend.read_full(array), device=device)[idx]
        if self._pin_mem:
            return out.pin_memory()
        return out

    def _get_at_str(self, key, idx, default, **kwargs):
        array = self._get_array(key, default)
        if array is default:
            return default
        if self._backend.is_array(array):
            if not self._backend.is_non_tensor(array):
                return self._read_array_at(array, idx)
            # a locked td indexes the stack that _get_str caches instead
            if not self.is_locked:
                out = self._read_non_tensor_rows_at(key, array, idx)
                if out is not None:
                    return out
        return super()._get_at_str(key, idx, default, **kwargs)

    _get_at_tuple = _get_at_str

    def _read_non_tensor_rows_at(self, key, array, idx):
        """Reads ``idx`` of a non-tensor ``array`` read as rows, or returns ``None``.

        Only the indexed rows are read, so that the cost does not grow with
        the length of the array. ``None`` is returned for an array that is not
        read as rows, and for an index that is not supported here.
        """
        if self._backend.non_tensor_stack_shape(array) is not None:
            return None
        rows = self._non_tensor_rows(key, array)
        if rows is None:
            return None
        try:
            if _is_basic_index(idx):
                items = idx if isinstance(idx, tuple) else (idx,)
                # an Ellipsis would reach the dimensions after the rows
                if Ellipsis in items or len(items) > len(rows):
                    return None
                values = array[idx]
            else:
                span = _index_span(idx, rows[0])
                if span is None:
                    return None
                start, stop, local_idx = span
                values = np.asarray(array[start:stop])[local_idx.numpy()]
        except (TypeError, ValueError, IndexError, OSError):
            # e.g. out of bounds: the full read below raises as torch does
            return None
        from tensordict.tensorclass import NonTensorData, NonTensorStack

        device = self.device if self.device is not None else torch.device("cpu")
        shape = np.shape(values)
        ndim = len(shape) - (array.ndim - len(rows))
        if not math.prod(shape[:ndim]):
            # no row: leave the empty stack to the full read
            return None
        values = values.tolist() if hasattr(values, "tolist") else values
        if not ndim:
            return NonTensorData(data=values, device=device, batch_size=torch.Size([]))
        return NonTensorStack._from_list(values, device=device, ndim=ndim)

    def _get_metadata(self, key):
        """Gets the metadata for an entry.

        This method avoids creating a tensor from scratch, and just reads the metadata of the array.
        """
        array = self._get_array(key)
        if self._backend.is_array(array) and not self._backend.is_non_tensor_meta(
            array
        ):
            shape = torch.Size(array.shape)
            return {
                "dtype": _NUMPY_TO_TORCH_DTYPE_DICT[self._backend.node_dtype(array)],
                "shape": shape,
                "dim": len(shape),
                "array": True,
            }
        elif self._backend.is_array(array):
            stack_shape = self._backend.non_tensor_stack_shape(array)
            if stack_shape is not None:
                # a stack has a shape, which counts towards the batch size
                return {
                    "non_tensor": True,
                    "shape": stack_shape,
                    "dim": len(stack_shape),
                }
            return {"non_tensor": True}
        else:
            val = self.get(key)
            shape = val.shape
            return {
                "dtype": None,
                "shape": shape,
                "dim": len(shape),
                "array": False,
            }

    @classmethod
    def _process_index(cls, idx, array=None):
        if isinstance(idx, tuple):
            return tuple(
                # torch reads a tuple inside the index as a list (#3632). One
                # that holds bool or uint8 tensors or arrays is converted as a
                # whole, as its list is, so that h5py and zarr read it as they
                # read its list: converted element by element, 0-d bool
                # tensors would reach them as separate 0-d arrays, and NumPy
                # masks as a nested tuple that zarr reads as a mask
                cls._process_index(list(_idx), array)
                if isinstance(_idx, tuple) and _holds_mask_tensor(_idx)
                # numpy reads the lists in the other tuples as its rows: they
                # stay lists
                else tuple(
                    i if isinstance(i, list) else cls._process_index(i, array)
                    for i in _idx
                )
                if isinstance(_idx, tuple)
                else cls._process_index(_idx, array)
                for _idx in idx
            )
        if isinstance(idx, torch.Tensor):
            return idx.cpu().detach().numpy()
        if isinstance(idx, (range, list)):
            return np.asarray(idx)
        return idx

    @overload
    def __getitem__(self, item: str | tuple[str, ...]) -> Any: ...

    @overload
    def __getitem__(self, item: IndexType) -> TensorDictBase: ...

    # Override: an index gives a writable view of the file.
    def __getitem__(self, item: IndexType) -> Self | Tensor | TensorCollection | Any:
        if isinstance(item, str) or (
            isinstance(item, tuple) and _unravel_key_to_tuple(item)
        ):
            result = self.get(item, default=NO_DEFAULT)
            if is_non_tensor(result):
                result_data = getattr(result, "data", NO_DEFAULT)
                if result_data is NO_DEFAULT:
                    return result.tolist(as_linked_list=True)
                return result_data
            return result
        if isinstance(item, list):
            # convert to tensor
            item = torch.tensor(item)
        return self._get_sub_tensordict(item)

    # Override: a view of the file, as an index gives, except in a DataLoader
    # worker.
    def __getitems__(self, indices: IndexType) -> TensorDictBase:
        sub_td = self[indices]
        if get_worker_info() is None or not is_tensor_collection(sub_td):
            return sub_td
        # In a DataLoader worker, read the rows here: the lazy view pickles as
        # the file name, so the main process would read every batch (#3218).
        return _read_rows(sub_td)

    # Override: writes through a sub-tensordict of the file, and a number into
    # the tensor entries only.
    def _setitem_index(self, index: IndexType, value: Any) -> None:
        if isinstance(index, list):
            # convert to tensor
            index = torch.tensor(index)
        sub_td = self._get_sub_tensordict(index)
        if isinstance(value, Number):
            # write the scalar into every tensor entry, in the dtype of the
            # entry and expanded to the indexed shape, which h5py needs for an
            # index tensor. As in a TensorDictStore, the non-tensor entries are
            # left as they are.
            entries = {}
            for key, metadata in self._items_metadata(
                include_nested=True, leaves_only=True
            ):
                # with h5, the leaves include non-tensor entries stored as numbers
                if self.entry_class(key) is torch.Tensor:
                    shape = sub_td.batch_size + metadata["shape"][self.batch_dims :]
                    entries[key] = torch.as_tensor(
                        value, dtype=metadata["dtype"]
                    ).expand(shape)
            # cast first: a scalar that a dtype cannot hold raises before any write
            for key, item in entries.items():
                sub_td.set_(key, item)
            return
        err_set_batch_size = None
        if not isinstance(value, TensorDictBase):
            value = TensorDict.from_dict(value, batch_size=[])
            # try to assign the current shape. If that does not work, we can
            # try to expand
            try:
                value.batch_size = sub_td.batch_size
            except RuntimeError as err0:
                err_set_batch_size = err0
        if value.shape != sub_td.shape:
            try:
                value = value.expand(sub_td.shape)
            except RuntimeError as err:
                if err_set_batch_size is not None:
                    raise err from err_set_batch_size
                raise RuntimeError(
                    f"Cannot broadcast the tensordict {value} to the shape of the indexed persistent tensordict {self}[{index}]."
                ) from err
        sub_td.update(value, inplace=True)

    # @_cache_while_locked
    def keys(  # ty: ignore[invalid-method-override]  # tensordict's own keys view, not a KeysView
        self,
        include_nested: bool = False,
        leaves_only: bool = False,
        is_leaf: Callable[[Type], bool] | None = None,
        *,
        sort: bool = False,
    ) -> _PersistentTDKeysView:
        if is_leaf not in (None, _default_is_leaf, _is_leaf_nontensor):
            raise ValueError(
                f"is_leaf {is_leaf} is not supported within tensordicts of type {type(self).__name__}."
            )
        return _PersistentTDKeysView(
            tensordict=self,
            include_nested=include_nested,
            leaves_only=leaves_only,
            is_leaf=is_leaf,
            sort=sort,
        )

    def _items_metadata(self, include_nested=False, leaves_only=False):
        """Iterates over the metadata of the PersistentTensorDict."""
        for key in self.keys(include_nested, leaves_only):
            yield (key, self._get_metadata(key))

    # Override: the batch size changes only through the batch_size setter,
    # which checks it against the file.
    def _change_batch_size(self, value):
        raise NotImplementedError

    # Override: checks the batch size against the file; if it does not fit,
    # keeps the old one and raises, like TensorDict. The names are padded with
    # None or cut to the new batch dims, as TensorDict does (#3413).
    @TensorDictBase.batch_size.setter
    def batch_size(self, value):
        _batch_size = self._batch_size
        try:
            self._batch_size = torch.Size(value)
            self._check_batch_size(self._batch_size)
        except ValueError as err:
            self._batch_size = _batch_size
            raise RuntimeError(str(err)) from err
        names = self._td_dim_names
        ndim = len(self._batch_size)
        if names is not None and len(names) != ndim:
            self._erase_names()
            self._set_names(list(names[:ndim]) + [None] * (ndim - len(names)))

    # Override: renames the cached sub-tensordicts. A nested name that clashes
    # with the new names, at any depth, raises before any is renamed, as on
    # TensorDict.
    def _rename_subtds(self, names):
        for item, td_names in self._subtd_renames(names):
            item.rename_(*td_names)

    def _subtd_renames(self, names) -> list:
        """The cached sub-tensordicts and their new names; raises for a name clash at any depth."""
        if names is None:
            names = [None] * self.ndim
        renames = []
        for key, item in self._nested_tensordicts.items():
            if is_tensor_collection(item):
                td_names = list(names) + list(item.names)[self.ndim :]
                if any(n is not None and n in names for n in td_names[self.ndim :]):
                    raise ValueError(
                        f"Some dimension names are non-unique: {td_names} "
                        f"for the nested tensordict at key {key}."
                    )
                if (
                    item.batch_dims < self.ndim
                    and sum(n is None for n in td_names) == item.batch_dims
                ):
                    # a group that reopens with fewer batch dims (a zip
                    # store) drops these names: drop them without the
                    # ValueError for a list of the wrong length
                    td_names = [None] * item.batch_dims
                if isinstance(item, PersistentTensorDict):
                    # checks the groups below it
                    item._subtd_renames(td_names)
                renames.append((item, td_names))
        return renames

    # Override: deletes the node in the file.
    def _del(self, key: tuple[str, ...], *, _check_path: bool = True) -> None:
        path = self._process_key(key)
        # h5py raises a KeyError for a missing key, zarr does not
        missing = self.backend == "zarr" and not self._backend.contains(self.file, path)
        if (
            _check_path
            and "" in path.split("/")
            # a part with a name ("n/", "/a") deletes what h5py's path rules
            # name, as before: only an empty or all-slash part is refused
            and (not key or any(not part.strip("/") for part in key))
            # h5py raises for a missing entry, and for the root or "."
            and (
                self.backend == "zarr"
                or (
                    path.rstrip("/").rpartition("/")[2] not in ("", ".")
                    and self._backend.contains(self.file, path)
                )
            )
            and not self._storage_is_read_only()
        ):
            # #4273: with an empty part, the path names the group itself ("")
            # or another entry (("n", "") is "n/"): raise before the file
            # deletes it
            if not path:
                raise ValueError(
                    f"Cannot delete the key {key[0] if len(key) == 1 else key!r}: "
                    "an empty key names the group itself."
                )
            raise KeyError(
                f"key {key[0] if len(key) == 1 else key!r} not found in "
                f"{type(self).__name__}."
            )
        # zarr raises its read-only error first
        self._backend.delete(self.file, path)
        # a sub-tensordict read before keeps the deleted group: drop it, so that
        # a new entry at this key gets a fresh one
        self._forget_nested(key)
        if missing:
            raise KeyError(
                f"key {key[0] if len(key) == 1 else key!r} not found in "
                f"{type(self).__name__}."
            )

    # Override: a TensorDict skeleton, built without reading the tensors: only
    # the sub-tensordicts and the non-tensor entries are read.
    def _empty(self, recurse, batch_size, device, names):
        keep = names is None and self._td_dim_names is not None
        if keep and batch_size is not None:
            # names=None keeps the names only for as many dims: a shape op or a
            # reduction passes it with a new number of dims to drop them
            try:
                keep = len(batch_size) == len(self._batch_size)
            except TypeError:
                # an int batch size
                keep = len(self._batch_size) == 1
        out = TensorDict(
            {},
            device=self.device if device is NO_DEFAULT else device,
            batch_size=self.batch_size if batch_size is None else batch_size,
            names=self.names if keep else names,
        )
        if recurse:
            if keep and batch_size is not None:
                # each group gets the new batch size: give it the names of out,
                # as the names setter of a TensorDict does
                names = out.names
            for key in self.keys():
                if self.entry_class(key) is torch.Tensor:
                    continue
                val = self._get_str(key, NO_DEFAULT)
                if is_tensor_collection(val):
                    out._set_str(
                        key,
                        val.empty(
                            recurse=True,
                            batch_size=batch_size,
                            device=device,
                            names=names,
                        ),
                        inplace=False,
                        validated=True,
                        non_blocking=False,
                    )
        return out

    # Override: names=None reaches _empty as "keep the names", which are those
    # of other dims after a reshape. The result has no names, as for a TensorDict.
    def _reshape(self, shape, names, leaf_fn=None):
        if names is None and self._td_dim_names is not None:
            names = [None] * len(shape)
        return super()._reshape(shape, names, leaf_fn)

    # Override: walk the cached sub-tensordicts, without reading the file.
    def _lock_sub_tensordicts(self):
        return list(self._nested_tensordicts.values())

    # Override: reads the groups first, so that the lock reaches them all. The
    # objects of a closed h5 file are false.
    def _propagate_lock(self, lock_parents_weakrefs=None, *, is_compiling):
        if self._backend.lock_reads_groups and not is_compiling and self.file:
            for name, group in self._backend.groups(self.file):
                self._process_array((name,), group)
        super()._propagate_lock(lock_parents_weakrefs, is_compiling=is_compiling)

    def _storage_is_read_only(self) -> bool:
        return self._backend.is_read_only(self.file)

    def _write_back_to(self, result: TensorDictBase) -> None:
        """Writes the dense copy of a ``with self.to(...)`` block back into the file, on exit.

        ``result`` is the copy that ``to()`` returned, as the block left it.
        The caller has checked that it is not ``self`` and that the file is
        writable. A copy on ``meta`` holds no data: nothing is written.
        Otherwise each leaf that the file and ``result`` both have, with the
        same shape, is written into its dataset in place: the file casts it
        to the dtype of the dataset, keeps its layout (compression, chunks),
        and reads nothing. The other entries of ``result`` (new keys, entries
        whose shape the block changed, a group it replaced with a tensor) go
        through ``update()``, which replaces or creates them without looking
        them up in the file; a tensor replaced with a tensordict makes it
        raise, as on a ``TensorDict``. As on a ``TensorDict``, the non-tensor
        entries that the file has stay unchanged.
        """
        if result.device is not None and result.device.type == "meta":
            return
        keys = set(self.keys(True, True, is_leaf=_is_leaf_nontensor))
        keys &= set(result.keys(True, True, is_leaf=_is_leaf_nontensor))
        for key, value in result.items(True, True):
            if key not in keys:
                continue
            if self._get_metadata(key).get("shape") == value.shape:
                self.set_(key, value)
            else:
                # the block changed its shape: update() replaces it
                keys.discard(key)
        self.update(result.exclude(*keys))

    def entry_class(self, key: NestedKey) -> type:
        # Inspects the node only: no data is read from storage.
        array = self._get_array(key)
        if not self._backend.is_array(array):
            return PersistentTensorDict
        if self._backend.is_non_tensor(array):
            from tensordict.tensorclass import NonTensorData, NonTensorStack

            if (
                self._backend.non_tensor_stack_shape(array) is not None
                or self._non_tensor_rows(key, array) is not None
            ):
                return NonTensorStack
            return NonTensorData
        return torch.Tensor

    # Override: inspects the nodes only, where TensorDictBase reads each entry.
    @property
    def _has_non_tensor(self):
        return any(
            self.entry_class(key) is not torch.Tensor
            for key in self.keys(True, True, is_leaf=_is_leaf_nontensor)
        )

    # Override: the file reads give copies, so the fill is written to the
    # arrays directly, without reading them.
    def _masked_fill_(self, mask, value):
        for key in self.keys(include_nested=True, leaves_only=True):
            array = self._get_array(key)
            self._backend.write_masked(
                array, expand_right(mask, array.shape).cpu().numpy(), value
            )
        return self

    def _memmap_(  # ty: ignore[invalid-method-override]  # returns a TensorDict, as memmap does (#3320)
        self,
        *,
        prefix: str | Path | None,
        copy_existing: bool,
        executor,
        futures,
        inplace,
        like,
        share_non_tensor,
        existsok,
        robust_key,
    ) -> TensorDict:
        if inplace:
            raise RuntimeError(
                "Cannot build a memmap TensorDict in-place from a PersistentTensorDict. "
                "Use `td.memmap()` instead."
            )

        # re-implements this to make it faster using the meta-data
        def save_metadata(data: TensorDictBase, filepath, metadata=None):
            if metadata is None:
                metadata = {}
            metadata.update(
                {
                    "shape": list(data.shape),
                    "device": str(data.device),
                    "_type": str(type(self)),
                }
            )
            for name, value in _format_metadata(type(self)).items():
                metadata.setdefault(name, value)
            with open(filepath, "wb") as json_metadata:
                json_metadata.write(json.dumps(metadata).encode("utf-8"))

        if prefix is not None:
            prefix = Path(prefix)
            if not prefix.exists():
                os.makedirs(prefix, exist_ok=True)
            metadata = {}
        if not self.keys():
            raise Exception(
                "memmap_like() must be called when the TensorDict is (partially) "
                "populated. Set a tensor first."
            )
        dest = TensorDict(
            {},
            batch_size=self.batch_size,
            names=self.names if self._has_names() else None,
            device=torch.device("cpu"),
        )
        dest._is_memmap = True
        for key, value in self._items_metadata():
            if prefix is not None:
                _warn_if_reserved_entry_name(key)
            # an h5 enum has a torch dtype in the metadata but reads as a
            # non-tensor
            if not value.get("array") or self._backend.is_non_tensor(
                self._get_array(key)
            ):
                value = self._get_str(key, default=NO_DEFAULT)
                dest._set_str(
                    key,
                    value._memmap_(
                        prefix=prefix / key if prefix is not None else None,
                        executor=executor,
                        like=like,
                        copy_existing=copy_existing,
                        futures=futures,
                        inplace=inplace,
                        share_non_tensor=share_non_tensor,
                        existsok=existsok,
                        robust_key=robust_key,
                    ),
                    inplace=False,
                    validated=True,
                    non_blocking=False,
                )
                if prefix is not None:
                    metadata[key] = {
                        "type": type(value).__name__,
                    }
                continue
            else:
                value = self._get_str(key, default=NO_DEFAULT)
                if prefix is not None:
                    metadata[key] = {
                        "dtype": str(value.dtype),
                        "shape": list(value.shape),
                        "device": str(value.device),
                    }

                def _populate(
                    tensordict=dest, key=key, value=value, prefix=prefix, like=like
                ):
                    val = MemoryMappedTensor.from_tensor(
                        value,
                        filename=(
                            str(prefix / f"{key}.memmap")
                            if prefix is not None
                            else None
                        ),
                        copy_data=not like,
                        copy_existing=copy_existing,
                        existsok=existsok,
                    )
                    tensordict._set_str(
                        key,
                        val,
                        inplace=False,
                        validated=True,
                        non_blocking=False,
                    )

                if executor is None:
                    _populate()
                else:
                    futures.append(executor.submit(_populate))

        if prefix is not None:
            if executor is None:
                save_metadata(dest, prefix / "meta.json", metadata)
            else:
                futures.append(
                    executor.submit(save_metadata, dest, prefix / "meta.json", metadata)
                )
        if executor is not None:
            save = _TOP_LEVEL_SAVE.get()
            if save is not None:
                # #3909: the threads insert the leaves in the order they finish
                save.key_orders.append((dest, list(self.keys())))
        return dest

    def _popped_value(self, value):
        # Override: a zarr group reads from the store: copy it before deleting it
        if (
            self.backend == "zarr"
            and not self.is_locked
            and isinstance(value, PersistentTensorDict)
        ):
            return value.to_tensordict()
        return value

    # Override: moves the node in the file, without reading the data.
    def _rename_key(self, old_key: NestedKey, new_key: NestedKey) -> None:
        old = _unravel_key_to_tuple(old_key)
        new = _unravel_key_to_tuple(new_key)
        old_path = self._process_key(old)
        new_path = self._process_key(new, new=True)
        # with "/" in a key part, or a part that is "" or ".", one path can be the
        # other, or lie in it, although the keys do not show it (#4331)
        parts = new_parts = []
        overlap = False
        keys = old + new
        # zarr reads a backslash as "/"
        slash = "/" if self.backend == "h5" else ("/", "\\")
        if "" in keys or "." in keys or not set(slash).isdisjoint("".join(keys)):
            parts, new_parts = self._path_parts(old_path), self._path_parts(new_path)
            overlap = all(a == b for a, b in zip(parts, new_parts))

        def check_delete(loses):
            # raise before the delete of new_path: the entry would go with it, or
            # the move after it would fail. h5 cannot move a path that ends in
            # ".", and zarr cannot write an array at one that ends in "/"
            if self.backend == "h5":
                loses = loses or old_path.rstrip("/").rpartition("/")[2] == "."
            elif new_path.endswith("/"):
                loses = loses or self._backend.is_array(self._get_array(old))
            if loses and not self._storage_is_read_only():
                raise KeyError(f"key {new_path} already present in TensorDict.")

        if (
            old
            and new
            and all(old)
            and all(new)
            # neither key lies under the other
            and old[: len(new)] != new
            and new[: len(old)] != old
            # #4294: a key with an empty part names another entry, or on zarr
            # the group itself (h5py raises for it): the move below raises
            and (
                all(part.strip("/") for part in new)
                or not (self.backend == "zarr" or new_path.strip("/"))
                # a read-only file raises its error from the delete, as before
                or self._storage_is_read_only()
            )
            and self._backend.contains(self.file, new_path)
            and self._backend.contains(self.file, old_path)
        ):
            check_delete(overlap)
            # the backends refuse to move onto an existing node (rename_key_
            # has checked safe): overwrite it, as TensorDict does
            self._backend.delete(self.file, new_path)
            self._forget_nested(new)
        if (
            new
            and len(old) > len(new)
            and old[: len(new)] == new
            and self._backend.contains(self.file, old_path)
        ):
            # a path without a name is the group itself, and a name beside one
            # that ends in "/" would be inside it
            check_delete(not new_path or new_path.endswith(slash))
            # the entry replaces the key that holds it, as in TensorDict: move
            # it out of that key before the key is deleted
            moved_path = new_path + "_"
            while self._backend.contains(self.file, moved_path):
                moved_path += "_"
            self._backend.move(self.file, old_path, moved_path)
            self._backend.delete(self.file, new_path)
            self._forget_nested(new)
            old_path = moved_path
        if (
            old
            and len(new) > len(old)
            and new[: len(old)] == old
            # the name beside a group that ends in "/" is inside it: the next
            # branch raises. The backends refuse it for an array
            and (
                not old_path.endswith(slash)
                or self._backend.is_array(self._get_array(old, None))
            )
        ):
            # the backends cannot move a node inside itself: move it aside
            # first, as TensorDict pops the entry before it sets it
            moved_path = old_path + "_"
            while self._backend.contains(self.file, moved_path):
                moved_path += "_"
            self._backend.move(self.file, old_path, moved_path)
            self._forget_nested(old)
            old_path = moved_path
        elif (
            overlap
            and 0 < len(parts) < len(new_parts)
            and self._backend.contains(self.file, old_path)
            and not self._backend.is_array(self._get_array(old))
            and not self._storage_is_read_only()
        ):
            # h5 would lose the group, and the copy of zarr never ends
            raise KeyError(
                f"Cannot move the key {old_path} into itself, to {new_path}."
            )
        self._backend.move(self.file, old_path, new_path)
        if old:
            self._forget_nested(old)

    def _path_parts(self, path: str) -> list[str]:
        """The names on ``path``, from the root of an h5 file, or from this group on zarr."""
        if self.backend == "zarr":
            path = path.replace("\\", "/")
        elif not path.startswith("/"):
            path = f"{self.file.name}/{path}"
        return [part for part in path.split("/") if part not in ("", ".")]

    def _forget_nested(self, key: tuple) -> None:
        """Drops the cached nested tensordicts at or under ``key``, whose node has moved or gone.

        The tensordicts that hold this one cache their own copies of these
        nodes (#3181): they are dropped from the outermost one down.
        """
        td = self
        while td._nested_parent is not None:
            parent = td._nested_parent[0]()
            if parent is None:
                break
            key = td._nested_parent[1] + key
            td = parent
        td._drop_nested(key)

    def _drop_nested(self, key: tuple) -> None:
        for cached in list(self._nested_tensordicts):
            if cached[: len(key)] == key:
                del self._nested_tensordicts[cached]
            elif key[: len(cached)] == cached:
                self._nested_tensordicts[cached]._drop_nested(key[len(cached) :])

    # Override: writes the arrays without reading them.
    def _fill_(self, key: tuple[str, ...], value: float | bool) -> None:
        md = self._get_metadata(key)
        if md.get("array"):
            self._backend.write_full(self._get_array(key), value)
        else:
            nested = self.get(key)
            for subkey in nested.keys():
                nested._fill_((subkey,), value)

    def _create_nested_str(self, key):
        # The existing entry is replaced. On a read-only file, create_group
        # raises the ValueError it raised before entries were replaced (a
        # delete first would raise a KeyError instead).
        path = self._process_key(key, new=True)
        if not self._storage_is_read_only() and self._backend.contains(self.file, path):
            if error := self._empty_part_write_error((key,)):
                # #4293: the path names the group itself or another entry
                raise ValueError(error)
            # #4273: create_nested replaces the entry as on main; only del_
            # and pop refuse an empty key part
            self._del((key,), _check_path=False)
        self._backend.create_group(self.file, path)
        target_td = self._get_str(key, default=NO_DEFAULT)
        return target_td

    def _empty_part_write_error(self, key: tuple, node=None) -> str | None:
        """The error of a write at ``key`` that would replace data the key does not name, or ``None`` (#4293).

        zarr reads a path without its empty parts: a key that is empty, or has
        a part that is empty or holds only slashes, names the group itself or
        another entry. Called where the write would delete or overwrite an
        existing entry, with its ``node`` if read.
        """
        if (
            self.backend != "zarr"
            or (key and all(part.strip("/") for part in key))
            or self._storage_is_read_only()
        ):
            return None
        path = self._process_key(key, new=True)
        if node is None:
            # the node that zarr reads at the path, without its empty parts:
            # the consolidated metadata of a group opened on its own does not
            # list ""
            name = "/".join(part for part in path.split("/") if part)
            try:
                node = self.file[name] if name else self.file
            except self._backend.missing_errors:
                return None
        if not self._backend.is_array(node) and not any(self._backend.keys(node)):
            # an empty group loses nothing
            return None
        return f"Cannot write the key {key[0] if len(key) == 1 else key!r}: " + (
            "an empty key part names another entry."
            if "/".join(key).strip("/")
            else "an empty key names the group itself."
        )

    # Override: an existing group on the path keeps its entries.
    def _create_nested_tuple(self, key):
        # raises before a group of the path is created (#4090)
        self._process_key(key, new=True)
        if self._storage_is_read_only():
            # a read-only file raises from creating the first level, as
            # before, and keeps its cached sub-tensordicts
            self._create_nested_str(key[0])
            return
        if len(key) > 1:
            group = self._get_array(key[0], None)
            if group is not None and not self._backend.is_array(group):
                cached = self._nested_tensordicts.get((key[0],))
                if cached is not None and cached.is_locked:
                    # a locked sub-tensordict is not written into: creating
                    # the group raises for the existing name, as before
                    self._backend.create_group(self.file, key[0])
                if (
                    len(key) == 2
                    and not key[0].strip("/")
                    and key[1].strip("/")
                    and (error := self._empty_part_write_error(key))
                ):
                    # #4293: the group that key[0] names is this one: creating
                    # key[1] there would replace an entry of this group
                    raise ValueError(error)
                # a sub-tensordict read before under this key would keep a
                # replaced group
                self._forget_nested(key)
                td = self._get_str(key[0], NO_DEFAULT)
            else:
                self._forget_nested(key)
                td = self._create_nested_str(key[0])
            td._create_nested_tuple(key[1:])
        else:
            self._forget_nested(key)
            self._create_nested_str(key[0])

    def _only_adds_nested(self, key: tuple) -> bool:
        """Whether ``_create_nested_tuple(key)`` replaces nothing in the file, and writes into nothing locked."""
        # a part such as "/a" is a path: h5 reads it from the root of the file,
        # so it can lead to an entry outside of the levels checked here
        if self.is_locked or any("/" in part or part == "." for part in key):
            return False
        node = self._get_array(key[0], None)
        if node is None:
            # a soft link that leads nowhere is an entry too
            return not self._contains_str(key[0])
        if len(key) == 1 or self._backend.is_array(node):
            return False
        return self._get_str(key[0], NO_DEFAULT)._only_adds_nested(key[1:])

    # Override: one to_tensordict() read, outside the cache that the base
    # keeps while locked: a locked file would keep a copy of its data, and
    # later calls would miss writes from other processes. inplace=True raises.
    @_as_context_manager()
    def flatten_keys(
        self,
        separator: str = KEY_SEPARATOR,
        inplace: bool = False,
        is_leaf: Callable[[Type], bool] | None = None,
    ) -> T:
        """Returns an in-memory copy where the nested keys are joined by ``separator``.

        The entries are first loaded with
        :meth:`~tensordict.TensorDictBase.to_tensordict`, so the result is a
        :class:`~tensordict.TensorDict` and the file is not changed. See
        :meth:`~tensordict.TensorDictBase.flatten_keys`.

        Args:
            separator (str, optional): the separator between the parts of a
                nested key. Defaults to ``"."``.
            inplace (bool, optional): must be ``False``: ``True`` raises a
                ``ValueError``. Defaults to ``False``.
            is_leaf (Callable, optional): see
                :meth:`~tensordict.TensorDictBase.flatten_keys`. Defaults to
                ``None``.
        """
        if inplace:
            raise ValueError(
                "Cannot call flatten_keys in_place with a PersistentTensorDict."
            )
        return self.to_tensordict().flatten_keys(separator=separator, is_leaf=is_leaf)

    # Override: one to_tensordict() read, outside the cache that the base
    # keeps while locked: a locked file would keep a copy of its data, and
    # later calls would miss writes from other processes. inplace=True raises.
    @_as_context_manager()
    def unflatten_keys(
        self, separator: str = KEY_SEPARATOR, inplace: bool = False
    ) -> T:
        if inplace:
            raise ValueError(
                "Cannot call unflatten_keys in_place with a PersistentTensorDict."
            )
        return self.to_tensordict().unflatten_keys(separator=separator)

    # Override: changes the device without reading the file, and rejects the
    # in-place and pinned copies, which the file cannot hold.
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
        if inplace:
            raise TypeError(f"Cannot use inplace=True with {type(self).__name__}.to().")
        if non_blocking_pin:
            raise RuntimeError(
                f"Cannot use non_blocking_pin=True {type(self).__name__}.to(). Call "
                f"`to_tensordict()` before executing this code."
            )
        if (
            device is not None
            and dtype is None
            and convert_to_format is None
            and device != self.device
        ):
            result = self.clone(False)
            result._device = device
            for key, nested in list(result._nested_tensordicts.items()):
                result._nested_tensordicts[key] = nested.to(device)
            result._link_nested()
            if batch_size is not None:
                result.batch_size = batch_size
            return result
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

    def _to_numpy(self, value, key: NestedKey, *, inplace: bool = False, idx=None):
        # The leaves of a file never require gradients, and asking would
        # read every one of them (#3731). A subclass may read them otherwise,
        # so it is still asked.
        if (
            type(value) is not PersistentTensorDict
            # perf: False for non-tensor data, but a stack asks every element
            and not is_non_tensor(value)
            and getattr(value, "requires_grad", False)
        ):
            raise RuntimeError("Cannot set a tensor that has requires_grad=True.")
        if isinstance(value, torch.Tensor):
            if _is_unbatched(value):
                # the file has no place for the class (#3264)
                _warn_unbatched_saved_as_plain()
            try:
                out = value.cpu().detach().numpy()
            except (TypeError, RuntimeError) as err:
                # name the entry instead of torch's bare error (#3265)
                full_key = tuple(
                    p for p in self.file.name.split("/") if p
                ) + _unravel_key_to_tuple(key)
                text = str(err)
                if value.is_nested:
                    text = (
                        f"{text.rstrip('.')}. h5 and zarr can't store nested "
                        "tensors: pad the entry first, for example with "
                        "torch.nested.to_padded_tensor, or save with torch.save."
                    )
                elif value.dtype not in _TORCH_TO_NUMPY_DTYPE_DICT:
                    text = (
                        f"{text.rstrip('.')}. h5 and zarr hold numpy dtypes "
                        "only: convert the entry first to a dtype numpy has "
                        "(for example float32 or complex64), or save with "
                        "memmap or torch.save."
                    )
                where = "h5 file" if self._backend.name == "h5" else "zarr store"
                raise type(err)(
                    f"Cannot write the entry {full_key} to the {where}: {text}"
                ) from err
        elif isinstance(value, dict):
            out = TensorDict(value, [])
        elif is_non_tensor(value):
            data = (
                NO_DEFAULT
                if _is_metadata_stack(value)
                else getattr(value, "data", NO_DEFAULT)
            )
            if inplace and data is NO_DEFAULT:
                # At an index, _set raises: it does not write a stack there
                data = (
                    self._first_value_in_place(value, key)
                    if idx is None
                    else NO_DEFAULT
                )
            if data is NO_DEFAULT:
                # a stack of different values, or with a MetaData: write one per
                # element
                values = value.tolist()
                out = self._backend.encode_non_tensor_stack(
                    values, value.batch_size, self._dataset_kwargs
                )
            else:
                out = self._backend.encode_non_tensor(data)
        elif is_tensor_collection(value):
            out = value
        elif isinstance(value, (np.ndarray,)):
            out = value
        else:
            raise NotImplementedError(
                f"Cannot set values of type {value} in a PersistentTensorDict."
            )
        return out

    def _first_value_in_place(self, stack, key):
        """The value to write in place at ``key`` for a ``stack`` of different values or with a ``MetaData``, or ``NO_DEFAULT`` for the stack itself (#3840).

        A stack replaces an entry that tensordict wrote. Over datetimes, only a
        nested stack of strings does. A stack replaces any other node too if it
        has no :func:`_leading_value` (#3837). If it has one, it raises: as
        ``TensorDict.set_`` does over an array that would take that value, and
        as the write of that value does over the rest.
        """
        first = _leading_value(stack)
        if first is NO_DEFAULT or self._storage_is_read_only():
            return first
        key = _unravel_key_to_tuple(key)
        node = self.file[self._process_key(key)]
        if not self._backend.is_array(node):
            return first
        dtype = self._backend.node_dtype(node)
        datetimes = dtype.kind in ("m", "M")
        # h5 holds the datetimes of any tool in the dtype of our own entries
        if self._backend.wrote_non_tensor(node) and (
            not datetimes
            or (
                isinstance(first, str)
                and type(stack.tensordicts[0]) is type(stack)
                and not _is_metadata_stack(stack)
            )
        ):
            return NO_DEFAULT
        if (
            datetimes
            or self._backend.foreign_strings(node)
            # these take values of any type
            or dtype.kind in ("b", "S", "V")
            or (isinstance(first, str) and _is_number(first, dtype))
        ):
            raise _InplaceWriteError(
                f"Failed to update '{key[-1]}' in tensordict {self}"
            )
        return first

    def _set(
        self,
        key: NestedKey,
        value: Any,
        *,
        inplace: bool = False,
        idx=None,
        validated: bool = False,
        ignore_lock: bool = False,
        non_blocking: bool = False,
    ) -> PersistentTensorDict:
        _refuse_packed(value, "A PersistentTensorDict")
        if not validated:
            value = self._validate_value(value, check_shape=idx is None, key=key)
        non_tensor = is_non_tensor(value)
        original = value
        try:
            value = self._to_numpy(value, key, inplace=inplace, idx=idx)
        except TypeError:
            # #3823: a string dataset that h5py wrote takes the strings
            if not (
                non_tensor
                and inplace
                and idx is None
                and self._backend.write_strings(
                    self.file, self._process_key(_unravel_key_to_tuple(key)), original
                )
            ):
                raise
            self._erase_owner_cache(_unravel_key_to_tuple(key), keep_groups=True)
            return self
        if not inplace:
            if idx is not None:
                raise RuntimeError("Cannot pass an index to _set when inplace=False.")
            elif self.is_locked and not ignore_lock:
                raise RuntimeError(_LOCK_ERROR)
        # shortcut set if we're placing a tensordict
        key = _unravel_key_to_tuple(key)
        first_key, subkey = key[0], key[1:]
        if is_tensor_collection(value):
            # raises before a group of the path is created (#4090)
            self._process_key(key, new=not inplace)
            # #3741: set_at_ checks and adds keys as a TensorDict does at an
            # int index, or a tuple of ints within the batch dims. A read-only
            # file and any other index (the file may refuse it after a new
            # entry is made) keep the old path.
            items = idx if type(idx) is tuple else (idx,)
            add_keys = (
                not self._storage_is_read_only()
                and len(items) <= self.batch_dims
                and all(type(i) is int for i in items)
            )
            target_td = self._get_str(first_key, default=None)
            if target_td is None:
                if add_keys and any(
                    True for _ in value.keys(True, True, is_leaf=_is_leaf_nontensor)
                ):
                    # #3741: the write needs the key, as on a TensorDict:
                    # raise before the group is created
                    self._get_str(first_key, default=NO_DEFAULT)
                metadata = None
                if self._backend.metadata_on_create:
                    metadata = _attrs_metadata(value.batch_size, _source_names(value))
                self._backend.create_group(self.file, first_key, metadata)
                target_td = self._get_str(first_key, default=NO_DEFAULT)
                target_td.batch_size = value.batch_size
                if value._has_names():
                    target_td.names = value.names
            elif not is_tensor_collection(target_td):
                raise RuntimeError(
                    f"cannot set a tensor collection in place of a non-tensor collection in {type(self).__name__}. "
                    f"Got self.get({first_key})={target_td} and value={value}."
                )
            if idx is None:
                if len(subkey):
                    target_td.set(subkey, value, inplace=inplace)
                else:
                    target_td.update(value, inplace=inplace)
            else:
                if len(subkey):
                    target_td.set_at_(subkey, value, idx)
                else:
                    if isinstance(idx, tuple) and any(
                        item is Ellipsis for item in idx[:-1]
                    ):
                        # Resolve batch axes before writing individual leaves.
                        idx = convert_ellipsis_to_idx(idx, target_td.batch_size)
                    # #3741: a key that target_td lacks is added, as
                    # target_td[idx] = value does, if the new entries hold
                    # tensors. A string is not written at an index yet, and
                    # update_at_ sends an empty index to update_.
                    new = {}
                    if add_keys:
                        keys = target_td.keys()
                        new = {
                            k: _leaves(value.get(k))
                            for k in value.keys()
                            if k not in keys
                        }
                    if (
                        any(new.values())
                        and not (isinstance(idx, tuple) and not idx)
                        and not any(map(is_non_tensor, chain(*new.values())))
                    ):
                        subtd = target_td._get_sub_tensordict(idx)
                        for k in value.keys():
                            if k in new:
                                # an empty sub-tensordict too, with the batch
                                # size that a TensorDict gives it
                                subtd.set(k, value.get(k), inplace=True)
                            else:
                                target_td.update_at_({k: value.get(k)}, idx)
                    else:
                        target_td.update_at_(value, idx=idx)

            return self

        if inplace:
            # a group in the path may be locked without self (#3989)
            written = key if self._is_locked or len(key) > 1 else None
            # could be called before but will go under further refactoring of set
            parts = key
            key = self._process_key(key)
            array = self.file[key]
            if (
                self.backend == "zarr"
                and self._backend.is_array(array)
                and (error := self._empty_part_write_error(parts, array))
            ):
                # #4293: zarr reads the path without its empty parts: the
                # write would go into another entry
                raise ValueError(error)
            # a write into a dataset leaves the groups as they are
            keep_groups = written is not None and self._backend.is_array(array)
            stack = non_tensor and (
                isinstance(value, _NonTensorStackArray)
                or self._backend.non_tensor_stack_shape(array) is not None
            )
            if stack and idx is not None:
                raise RuntimeError(
                    f"Cannot write {key!r} in place: a {type(self).__name__} "
                    "writes a stack of different non-tensor values as a whole. "
                    "Set the entry with inplace=False instead."
                )
            elif stack or (
                idx is None
                and isinstance(value, _ZarrNonTensorPayload)
                and self._backend._non_tensor_marker(array) is not None
            ):
                # a stack, or a zarr payload over a payload, is written as a
                # whole: replace the array
                self._backend.check_storable(value, self._dataset_kwargs)
                # drop the open handle first: HDF5 frees a deleted dataset
                # only once its last reference is closed (#4133)
                array = None
                self._backend.delete(self.file, key)
                self._backend.try_create_dataset(
                    self.file, key, value, self._dataset_kwargs, replaced=True
                )
            elif idx is None:
                try:
                    self._backend.write_at(array, (), value)
                except (OSError, UnicodeDecodeError):  # #4116
                    # #3823: a string dataset that h5py wrote takes the strings
                    if not (
                        non_tensor
                        and self._backend.write_strings(self.file, key, original)
                    ):
                        raise
            else:
                idx = self._process_index(idx, array)
                self._backend.write_at(array, idx, value)
            if written is not None:
                self._erase_owner_cache(written, keep_groups)
        else:
            if (
                not first_key
                and len(key) > 1
                and key[-1].strip("/")
                and self.backend == "h5"
                and not self._storage_is_read_only()
            ):
                # #4293: h5 writes ("", "b") or ("", "n", "b") from the root of
                # the file ("/b", "/n/b"), then raises for the group "": raise
                # first
                self._get_tuple(key[:1], default=NO_DEFAULT)
            parts = key
            key = self._process_key(key, new=True)
            self._backend.check_storable(value, self._dataset_kwargs)
            if not self._backend.try_create_dataset(
                self.file, key, value, self._dataset_kwargs
            ):
                if error := self._empty_part_write_error(parts):
                    # #4293: zarr reads the path without its empty parts: it
                    # names the group itself or another entry
                    raise ValueError(error)
                warnings.warn(
                    "Replacing an array with another one is inefficient. "
                    "Consider using different names or populating in-place using `inplace=True`."
                )
                self._backend.delete(self.file, key)
                self._backend.try_create_dataset(
                    self.file, key, value, self._dataset_kwargs, replaced=True
                )
            # If we have a nested key, let's make sure we have the corresponding TD registered
            if subkey:
                self._get_tuple((first_key, *subkey[:-1]), default=NO_DEFAULT)
        return self

    def _erase_owner_cache(self, key: tuple, keep_groups: bool) -> None:
        """Erases the lock caches that hold copies of the leaf at ``key``, after a write into it.

        The group that holds the leaf, and the locked tensordicts that hold
        the group, cache copies of what the file held (#3989). With
        ``keep_groups``, the groups that the files among them looked up while
        locked stay cached: the next nested write needs them.
        """
        owner = self._nested_owner(key)
        if not owner._is_locked:
            return
        kept = []
        if keep_groups:
            parents = owner.__dict__.get("__lock_parents_weakrefs") or ()
            for td in (owner, *(ref() for ref in parents)):
                cache = td._cache if isinstance(td, PersistentTensorDict) else None
                if cache and (found := cache.get("_get_str")):
                    # a copy: another thread can add to the cache meanwhile
                    groups = {
                        k: v
                        for k, v in found.copy().items()
                        if isinstance(v, PersistentTensorDict)
                    }
                    if groups:
                        kept.append((td, groups))
        owner._erase_cache_and_parents()
        for td, groups in kept:
            td._cache = defaultdict(dict, _get_str=groups)

    # Override: asks the file, without listing the keys.
    def _contains_str(self, key):
        try:
            path = self._process_key(key)
        except KeyError:
            return False
        return self._backend.contains(self.file, path)

    def _set_str(
        self,
        key: str,
        value: Any,
        *,
        inplace: bool,
        validated: bool,
        ignore_lock: bool = False,
        non_blocking: bool = False,
    ):
        inplace = self._convert_inplace(inplace, key)
        return self._set(
            key,
            value,
            inplace=inplace,
            validated=validated,
            ignore_lock=ignore_lock,
            non_blocking=non_blocking,
        )

    def _set_tuple(self, key, value, *, inplace, validated, non_blocking):
        key = _unravel_key_to_tuple(key)
        if len(key) == 1:
            return self._set_str(
                key[0],
                value,
                inplace=inplace,
                validated=validated,
                non_blocking=non_blocking,
            )
        elif key[0] in self.keys():
            td = self._get_str(key[0], NO_DEFAULT)
            if not is_tensor_collection(td):
                # a key that goes through a leaf: same error as TensorDict
                raise KeyError(
                    f"The entry {key[0]} is already present in tensordict {self}."
                )
            td._set_tuple(
                key[1:],
                value,
                inplace=inplace,
                validated=validated,
                non_blocking=non_blocking,
            )
            return self
        # the path in the file, which a KeyError shows
        inplace = self._convert_inplace(inplace, "/".join(key))
        return self._set(
            key, value, inplace=inplace, validated=validated, non_blocking=non_blocking
        )

    def _set_at_str(self, key, value, idx, *, validated, non_blocking):
        return self._set(
            key,
            value,
            inplace=True,
            idx=idx,
            validated=validated,
            non_blocking=non_blocking,
        )

    def _set_at_tuple(self, key, value, idx, *, validated, non_blocking):
        return self._set(
            key,
            value,
            inplace=True,
            idx=idx,
            validated=validated,
            non_blocking=non_blocking,
        )

    def _set_metadata(self, orig_metadata_container: PersistentTensorDict):
        for key, td in orig_metadata_container._nested_tensordicts.items():
            array = self._get_array(key)
            self._nested_tensordicts[key] = PersistentTensorDict(
                group=array,
                batch_size=td.batch_size,
                device=td.device,
                backend=self.backend,
                non_tensor_as_stack=self._non_tensor_as_stack,
                allow_pickle=self._backend.allow_pickle,
                **self._dataset_kwargs,
            )
            self._nested_tensordicts[key]._backend = self._backend
            self._nested_tensordicts[key].names = td._td_dim_names
            self._nested_tensordicts[key]._set_metadata(td)
        self._link_nested()

    def _clone(self, recurse: bool = True, newfile=None) -> PersistentTensorDict:
        if recurse:
            # this should clone the data to a new location indicated by newfile
            if newfile is None:
                warnings.warn(
                    "A destination should be provided when cloning a "
                    "PersistentTensorDict. A temporary file will be used "
                    "instead. Use `recurse=False` to keep track of the original data "
                    "with a new PersistentTensorDict instance."
                )
                newfile = self._backend.new_temp_filename()
            if self.backend == "zarr" and _changes_source(self, newfile):
                return self._clone(newfile={})._clone(newfile=newfile)
            f_dest = self._backend.open_new_file(newfile)
            f_src = self.file
            # is_leaf=_is_leaf_nontensor ensures non-tensor entries are copied too
            for key in self.keys(
                include_nested=True, leaves_only=True, is_leaf=_is_leaf_nontensor
            ):
                key = self._process_key(key)
                self._backend.copy_dataset(
                    f_dest, key, f_src[key], self._dataset_kwargs
                )
            # create a non-recursive copy and update the file
            # this way, we can keep the batch-size of every nested tensordict
            clone = self.clone(False)
            clone.file = f_dest
            clone.filename = newfile
            clone._pin_mem = False
            names = self._td_dim_names
            if names is not None:
                names = list(names)
            clone.names = names
            clone._nested_tensordicts = {}
            # before _set_metadata, which needs the empty groups (#3412)
            self._write_attrs_metadata_into(f_dest)
            clone._set_metadata(self)
            clone._backend.finalize(clone.file)
            return clone
        else:
            # we need to keep the batch-size of nested tds, which we do manually
            nested_tds = {
                key: td.clone(False) for key, td in self._nested_tensordicts.items()
            }
            filename = self.filename
            file = self.file if filename is None else None
            clone = _reopen(
                lambda mode: PersistentTensorDict(
                    filename=filename,
                    group=file,
                    mode=mode,
                    backend=self.backend,
                    device=self.device,
                    batch_size=self.batch_size,
                    non_tensor_as_stack=self._non_tensor_as_stack,
                    allow_pickle=self._backend.allow_pickle,
                    **self._dataset_kwargs,
                ),
                self.mode,
                filename,
            )
            clone.mode = self.mode
            clone._backend.restores_metadata = self._backend.restores_metadata
            clone._backend.lock_reads_groups = self._backend.lock_reads_groups
            clone._nested_tensordicts = nested_tds
            clone._link_nested()
            clone._pin_mem = False
            clone.names = self._td_dim_names
            return clone

    # Override: replaces the open file with what its backend can pickle.
    def __getstate__(self):
        state = self.__dict__.copy()
        backend_state = self._backend.getstate(state["file"])
        state["file"] = None
        state.update(backend_state)
        # a weakref cannot be pickled: the parent links its children back
        state["_nested_parent"] = None
        state["__lock_parents_weakrefs"] = None
        # as TensorDictBase.__getstate__ does: the last op can hold weakrefs,
        # and the cache is rebuilt on demand (gh-2920)
        state["_last_op"] = None
        state["_cache"] = None
        state.pop("_cache_views", None)
        # the records of the with blocks that self is in hold weakrefs too,
        # and the copy is in no block
        state.pop("_last_op_queue", None)
        return state

    # Override: reopens the file, and reads the pickles of earlier releases.
    def __setstate__(self, state):
        _td_base._FILES_OPENED = True
        if "_backend" not in state:
            # TensorDict 0.13 and earlier had only the h5 backend (#4440)
            state["backend"] = "h5"
            state["_backend"] = _H5Backend(locking=self.LOCKING)
        backend = state["_backend"]
        try:
            state["file"] = backend.setstate(state)
        except (OSError, UnicodeDecodeError):  # #4116
            if not (
                isinstance(backend, _H5Backend)
                and state["mode"] in ("a", "r+")
                and state["_nested_tensordicts"]
            ):
                raise
            # The cached nested tensordicts were loaded first, and each one
            # opened the file read-only: HDF5 then refuses to open it for
            # writing (#3678). As before pickling, they share the root's file,
            # each with the group that it holds: a group can have been renamed
            # since it was cached.
            cached = [
                (td.file.name, td)
                for td in _cached_nested(state["_nested_tensordicts"])
            ]
            if any(td.file.file.filename != state["filename"] for _, td in cached):
                # one behind an external link holds another file: as before
                raise
            for _, td in cached:
                td.file.file.close()
            try:
                file = backend.setstate(state)
            except Exception:
                file = None
            if file is None or backend.is_array(file):
                # they were not the cause, or the root's group is now a
                # dataset: the error of the first open, as before
                if file is not None:
                    file.file.close()
                raise
            state["file"] = file
            for name, td in cached:
                td.file = file.file[name]
        if state.pop("group_name", "/") != "/":
            # As before pickling: clone(False) opens a filename at the root of the
            # file, and uses the open group if there is none (#4012)
            state["filename"] = None
        # Pickles made with TensorDict 0.14 and earlier store the dataset
        # options under "kwargs".
        if "kwargs" in state:
            state["_dataset_kwargs"] = state.pop("kwargs")
        self.__dict__.update(state)
        self._link_nested()
        if self._is_locked:
            # this can cause avoidable overhead, as we will be locking the leaves
            # then locking their parent, and the parent of the parent, every
            # time re-locking tensordicts that have already been locked.
            # To avoid this, we should lock only at the root, but it isn't easy
            # to spot what the root is...
            self._is_locked = False
            self.lock_()


_register_tensor_class(PersistentTensorDict)


def _set_max_batch_size(source: PersistentTensorDict):
    """Updates a tensordict with its maximium batch size."""
    tensor_data = list(source._items_metadata())
    for key, val in tensor_data:
        if not val.get("non_tensor", None) and not val.get("array", None):
            _set_max_batch_size(source.get(key, None))

    batch_size = []
    if not tensor_data:  # when source is empty
        source.batch_size = batch_size
        return

    curr_dim = 0
    # We need to reload this list because the value have changed
    tensor_data = list(source._items_metadata())
    tensor_keys, tensor_data = zip(*tensor_data)
    # Filter out the non-tensor data, except the stacks, which have a shape
    tensor_data = [
        data for data in tensor_data if not data.get("non_tensor") or "shape" in data
    ]
    while True:
        # a group of non-tensor entries only has no batch dims (#3411)
        if tensor_data and tensor_data[0]["dim"] > curr_dim:
            curr_dim_size = tensor_data[0]["shape"][curr_dim]
        else:
            source.batch_size = batch_size
            return
        for tensor in tensor_data[1:]:
            if tensor["dim"] <= curr_dim or tensor["shape"][curr_dim] != curr_dim_size:
                source.batch_size = batch_size
                return
        batch_size.append(curr_dim_size)
        curr_dim += 1


def _nul_keys(td: TensorDictBase) -> list[tuple[str, ...]]:
    """The nested keys of ``td`` that end in a part with a NUL character. No file or store is read."""
    td = _unwrap(td)
    if isinstance(td, TensorDict):
        result = []
        for key, value in td._tensordict.items():
            if "\0" in key:
                result.append((key,))
            elif is_tensor_collection(value) and not _pass_through(value):
                result.extend((key, *nested) for nested in _nul_keys(value))
        return result
    from tensordict._lazy import LazyStackedTensorDict

    if isinstance(td, LazyStackedTensorDict):
        # a stack has the keys that all its members have
        return [
            key
            for first in td.tensordicts[:1]
            for key in _nul_keys(first)
            if all(key in _nul_keys(member) for member in td.tensordicts[1:])
        ]
    for name in ("_source", "_param_td"):  # a view, a TensorDictParams
        if hasattr(td, name):
            return _nul_keys(getattr(td, name))
    # h5 and zarr in a local folder can't hold such a key; other stores raise
    # at the write
    return []


def _zarr_files_in(td: TensorDictBase) -> list[PersistentTensorDict]:
    """The zarr tensordicts that ``td`` is, is a view of, or holds, each once. No file is read."""
    files, seen, todo = {}, {}, [td]
    while todo:
        td = todo.pop()
        if id(td) in seen:
            # held twice, or a tensordict that holds itself
            continue
        seen[id(td)] = td
        if type(td) is not TensorDict:
            td = _unwrap_params(td)
        if isinstance(td, TensorDict):
            held = td._tensordict.values()
        elif isinstance(td, PersistentTensorDict):
            if td.backend == "zarr":
                files[id(td)] = td
            continue
        else:  # a lazy stack or a view
            held = getattr(td, "tensordicts", None) or [getattr(td, "_source", None)]
        for value in held:
            cls = type(value)
            # the tests of the class only save time
            if cls is not Tensor and (
                cls is TensorDict
                or (is_tensor_collection(value) and not _pass_through(value))
            ):
                todo.append(value)
    return list(files.values())


def _leaf_keys(value, prefix=()):
    """Yields the nested key of each leaf of a dict or a tensordict, as a tuple."""
    if is_tensor_collection(value):
        # keys only: items() of a lazy stack would stack every leaf
        for key in value.keys(True, True, is_leaf=_is_leaf_nontensor):
            yield prefix + (key if isinstance(key, tuple) else (key,))
        return
    for key, item in value.items():
        key = prefix + (key if isinstance(key, tuple) else (key,))
        if isinstance(item, dict) or (
            is_tensor_collection(item) and not is_non_tensor(item)
        ):
            yield from _leaf_keys(item, key)
        else:
            yield key


def _leaf_value(value, key: tuple):
    """The value of the leaf ``key`` that :func:`_leaf_keys` yields for ``value``."""
    if is_tensor_collection(value):
        return value.get(key)
    for name, item in value.items():
        name = name if isinstance(name, tuple) else (name,)
        if key[: len(name)] != name:
            continue
        rest = key[len(name) :]
        if not rest:
            return item
        if isinstance(item, dict) or (
            is_tensor_collection(item) and not is_non_tensor(item)
        ):
            return _leaf_value(item, rest)
    raise KeyError(key)


def _exactly_equal(first, second) -> bool:
    """Whether two values are known to be equal, NaN matching NaN (#3511).

    Only plain values are compared: tensors, NumPy arrays and scalars, Python
    numbers, strings, bytes and None, and plain lists, tuples and dicts of
    them, each of the same type at every level. Any other value, such as a
    set, a masked array or a subclass, whose ``==`` may ignore part of its
    state, is not known to be equal.
    """
    if isinstance(first, torch.Tensor) and isinstance(second, torch.Tensor):
        if (first.shape, first.dtype, first.device) != (
            second.shape,
            second.dtype,
            second.device,
        ):
            return False
        if torch.equal(first, second):
            return True
        if first.is_complex():
            first, second = torch.view_as_real(first), torch.view_as_real(second)
        return first.is_floating_point() and bool(
            torch.allclose(first, second, rtol=0, atol=0, equal_nan=True)
        )
    cls = type(first)
    if cls is not type(second):
        return False
    if cls is np.ndarray:
        if (first.dtype, first.shape) != (second.dtype, second.shape):
            return False
        kind = first.dtype.kind
        if kind == "O":
            return _exactly_equal(first.tolist(), second.tolist())
        if kind == "c":
            return _exactly_equal(first.real, second.real) and _exactly_equal(
                first.imag, second.imag
            )
        if kind == "f":
            return bool(np.array_equal(first, second, equal_nan=True))
        return kind in "biuSUMm" and bool(np.array_equal(first, second))
    if cls is float or isinstance(first, np.floating):
        return bool(first == second or (first != first and second != second))
    if cls is complex or isinstance(first, np.complexfloating):
        return _exactly_equal(first.real, second.real) and _exactly_equal(
            first.imag, second.imag
        )
    if cls is list or cls is tuple:
        return len(first) == len(second) and all(
            _exactly_equal(x, y) for x, y in zip(first, second)
        )
    if cls is dict:
        return first.keys() == second.keys() and all(
            _exactly_equal(first[key], second[key]) for key in first
        )
    if cls in (bool, int, str, bytes, type(None)) or isinstance(
        first, (np.integer, np.bool_, np.str_, np.bytes_, np.datetime64, np.timedelta64)
    ):
        same = first == second
        return isinstance(same, (bool, np.bool_)) and bool(same)
    return False


def _same_leaf_value(input_dict, key0: tuple, key1: tuple) -> bool:
    """Whether the leaves ``key0`` and ``key1`` hold the same value (#3435)."""
    try:
        first = _leaf_value(input_dict, key0)
        second = _leaf_value(input_dict, key1)
        if first is second:
            return True
        if is_non_tensor(first) and is_non_tensor(second):
            first, second = first.tolist(), second.tolist()
            try:
                # the check of #3478: pairs that it accepts keep returning
                if bool(first == second):
                    return True
            except Exception:
                pass
        return _exactly_equal(first, second)
    except Exception:
        # values that can't be compared are not known to be equal
        return False


def _path_collision(input_dict, backend) -> str | None:
    """Describes an entry that replaces another one in the file, if any (#3435).

    "/" separates the groups of h5 and zarr, so the key ``"c/d"`` is written
    where the nested key ``("c", "d")`` is. A leaf written where an earlier
    leaf's group is replaces that group; the opposite order raises in the
    storage library already, and is left to it.
    """
    if not (is_tensor_collection(input_dict) or isinstance(input_dict, dict)):
        return None
    keys = list(_leaf_keys(input_dict))
    if not any(
        isinstance(part, str) and "/" in part for key in keys for part in key
    ) or not all(isinstance(part, str) for key in keys for part in key):
        # no "/" in the keys, or keys that the writer rejects itself
        return None
    paths = {}
    for idx, key in enumerate(keys):
        path = tuple(part for subkey in key for part in subkey.split("/") if part)
        if path in paths:
            if _same_leaf_value(input_dict, paths[path][1], key):
                # Both entries hold the same value, as after
                # td.update(td.flatten_keys("/")): the file keeps it, under
                # the nested key that "/" stands for.
                continue
            return (
                f"The entries {paths[path][1]} and {key} were both written "
                f"at {'/'.join(path)!r} in the {backend} file, and the second "
                "replaced the first: '/' separates groups there. Rename one "
                "of them."
            )
        paths[path] = (idx, key)
    for path, (idx, key) in paths.items():
        for i in range(1, len(path)):
            prefix = paths.get(path[:i])
            if prefix is not None and prefix[0] > idx:
                return (
                    f"The entry {prefix[1]} was written at "
                    f"{'/'.join(path[:i])!r} in the {backend} file, and "
                    f"replaced the group that holds {key}: '/' separates "
                    "groups there. Rename one of them."
                )
    return None


def _source_names(value, names=None):
    """The names that a group written from ``value`` is expected to persist."""
    if names is None and is_tensor_collection(value) and value._has_names():
        names = value.names
    return names


def _read_rows(sub_td: TensorDictBase) -> TensorDict:
    """Reads an index of a PersistentTensorDict into a TensorDict.

    Gives what ``sub_td.to_tensordict()`` gives, without copying the tensors
    that were just read from the file.
    """
    return TensorDict(
        {
            key: (
                _read_rows(value)
                if is_tensor_collection(value) and not is_non_tensor(value)
                else value
            )
            for key, value in sub_td.items(is_leaf=_is_leaf_nontensor)
        },
        device=sub_td.device,
        batch_size=sub_td.batch_size,
        names=sub_td._maybe_names(),
    )


def _is_non_tensor_h5(val):
    import h5py

    dt = val.dtype
    if (
        h5py.check_string_dtype(dt)
        or h5py.check_vlen_dtype(dt)
        or h5py.check_enum_dtype(dt)
        or h5py.check_opaque_dtype(dt)
    ):
        return True
    return False


def _is_int(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _is_basic_index(idx) -> bool:
    """Whether ``idx`` only holds integers, positive-step slices and at most one Ellipsis.

    Storage libraries read such indices as hyperslabs, with the same result as torch.
    """
    items = idx if isinstance(idx, tuple) else (idx,)
    num_ellipsis = 0
    for item in items:
        if item is Ellipsis:
            num_ellipsis += 1
        elif isinstance(item, slice):
            if not all(
                bound is None or _is_int(bound)
                for bound in (item.start, item.stop, item.step)
            ):
                return False
            if item.step is not None and item.step <= 0:
                return False
        elif not _is_int(item):
            return False
    return num_ellipsis <= 1


def _index_span(idx, size: int) -> tuple[int, int, Tensor] | None:
    """Returns ``(start, stop, local_idx)`` such that ``array[start:stop][local_idx]`` equals ``array[idx]``.

    Only 1-D integer indices and 1-D boolean masks along the first dimension are
    supported; ``None`` is returned for any other index, or an out-of-bounds one.
    """
    if isinstance(idx, tuple) and len(idx) == 1:
        # sub-tensordicts store their index as a tuple
        idx = idx[0]
    if isinstance(idx, (list, range)):
        try:
            idx = torch.as_tensor(idx)
        except (TypeError, ValueError, RuntimeError):
            return None
    elif isinstance(idx, np.ndarray):
        idx = torch.from_numpy(idx)
    elif not isinstance(idx, Tensor):
        return None
    if idx.ndim != 1 or not idx.numel():
        return None
    if idx.dtype is torch.bool:
        if idx.shape[0] != size:
            return None
        idx = idx.nonzero().squeeze(-1)
        if not idx.numel():
            return None
    elif idx.is_floating_point() or idx.is_complex() or idx.dtype is torch.uint8:
        # uint8 tensors are masks for torch
        return None
    idx = idx.to(device="cpu", dtype=torch.long)
    if idx.min() < -size or idx.max() >= size:
        return None
    idx = torch.where(idx < 0, idx + size, idx)
    start = int(idx.min())
    stop = int(idx.max()) + 1
    return start, stop, idx - start
