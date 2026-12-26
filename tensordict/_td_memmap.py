# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import concurrent.futures
import contextlib
import contextvars
import functools
import json
import os
import threading
import uuid
import warnings
from pathlib import Path

import torch
from tensordict._tensorcollection import TensorCollection
from tensordict._utils_key_json import _encode_key_for_filesystem
from tensordict.memmap import _is_view, _raise_if_jagged, MemoryMappedTensor
from tensordict.utils import _shape

__all__ = [
    "_format_metadata",
    "_memmap_filename",
    "_populate_empty",
    "_populate_memmap",
    "_populate_storage",
    "_save_metadata",
    "_update_metadata",
    "_warn_if_existing_file_smaller",
]


# The version of the layout that memmap writes. A meta.json without a
# "_format_version" entry was written before the format had a version: version 0.
_FORMAT_VERSION = 1

# The entries of meta.json that _save_metadata writes over the entry of a key
# with the same name, which load_memmap then does not restore (#3455).
_RESERVED_ENTRY_NAMES = frozenset(("shape", "device", "_type"))

# A lazy stack saved over a longer one leaves the extra member directories on
# disk (#3579). A lazy stack of n members that finds a member directory n left
# by an earlier save writes the id of the top-level save and n into its
# meta.json; the top-level save, once it has returned, then records its id in
# the top-level meta.json under "_completed_save". A load reads the number of
# members of a stack only if the stack was written by that save, and otherwise
# counts the member directories.
_TOP_LEVEL_SAVE: contextvars.ContextVar[_TopLevelSave | None] = contextvars.ContextVar(
    "_TOP_LEVEL_SAVE", default=None
)
# The completed save id of the top-level meta.json of the running load, "" if
# it has none, or None outside of a load.
_LOAD_COMPLETED_SAVE: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "_LOAD_COMPLETED_SAVE", default=None
)


class _TopLevelSave:
    """State shared across a top-level memmap save.

    ``save_id`` is created when a lazy stack finds stale members (#3579), and
    ``metadata_file`` is the top-level meta.json that then records it.
    ``inplace_futures`` maps ``id(td)`` to ``(td, futures)`` for each
    :class:`~tensordict.TensorDict` whose leaf writes were queued in place, so
    a later visit to the same object waits for those writes before reading its
    leaves again (#3905).
    ``key_orders`` lists the tensordicts that a threaded out-of-place save
    fills, with the keys of their sources, and the tensordicts it builds around
    them, with no keys: the threads insert the leaves in the order they finish,
    and :func:`_complete_save` puts the keys back in order and erases the lock
    caches (#3909).
    ``copies`` comes from :func:`_copy_overwritten`.
    ``new_folder`` is the folder of the top-level TensorDict of a blocking
    threaded save, if it has no meta.json yet. ``last_metadata`` holds what
    :meth:`write_last` writes there once all else is written, and ``last_job``
    is the job that writes it if the save is ``interrupted`` (#4171).
    """

    __slots__ = (
        "save_id",
        "metadata_file",
        "inplace_futures",
        "key_orders",
        "copies",
        "new_folder",
        "last_metadata",
        "last_job",
        "interrupted",
    )

    def __init__(self, *, track_inplace: bool = False, copies: dict | None = None):
        self.save_id: str | None = None
        self.metadata_file: Path | None = None
        self.inplace_futures: (
            dict[int, tuple[object, list[concurrent.futures.Future]]] | None
        ) = {} if track_inplace else None
        self.key_orders = []
        self.copies = copies
        self.new_folder: Path | None = None
        self.last_metadata: tuple[TensorCollection, Path, dict] | None = None
        self.last_job: concurrent.futures.Future | None = None
        self.interrupted = False

    def lazy_stack_id(self) -> str:
        if self.save_id is None:
            self.save_id = uuid.uuid4().hex
        return self.save_id

    def wait_inplace(self, td) -> None:
        if self.inplace_futures is None:
            return
        prev = self.inplace_futures.get(id(td))
        if prev is not None:
            concurrent.futures.wait(prev[1])

    def record_inplace(self, td, futures: list) -> None:
        if self.inplace_futures is not None and futures:
            self.inplace_futures[id(td)] = (td, futures)

    def write_last(self) -> None:
        """Writes the meta.json of ``new_folder``."""
        last = self.last_metadata
        if last is not None:
            # after an interrupt, the next save can write the file at this moment
            _save_metadata(*last, in_place=not self.interrupted)
            self.last_metadata = None

    def finish(self, futures: list) -> None:
        """Waits for the ``futures``, raises their first error, and writes the meta.json of ``new_folder``."""
        concurrent.futures.wait(futures)
        for future in futures:
            future.result()
        self.write_last()

    def write_if_interrupted(self, futures: list) -> None:
        """The job for the meta.json of ``new_folder``: the threads complete an interrupted save in which none of the ``futures`` failed."""
        if self.interrupted and not any(
            future.done() and future.exception() is not None for future in futures
        ):
            self.write_last()

    def interrupt(self, futures: list) -> None:
        """Leaves the meta.json of ``new_folder`` to its job, or writes it here if the job has had its turn."""
        self.interrupted = True
        if self.last_job is not None and (
            self.last_job.running() or self.last_job.done()
        ):
            with contextlib.suppress(Exception):
                self.write_if_interrupted(futures)


def _tensordict_folder(td, prefix) -> Path:
    """Returns the folder of the top-level tensordict of a save of ``td`` to ``prefix``."""
    from .typedtensordict import TypedTensorDict
    from .utils import _is_tensorclass

    while isinstance(td, TypedTensorDict):
        td = td._source
    # The meta.json of a tensorclass lists its non-tensor fields.
    return Path(prefix, "_tensordict" if _is_tensorclass(type(td)) else "")


def _source_file(value) -> str | None:
    """Returns the file that ``value`` is memory-mapped to, or ``None``."""
    if isinstance(value, MemoryMappedTensor):
        return value._filename
    try:
        # also names the file of a view, or after detach()
        return value.untyped_storage().filename
    except Exception:  # a sparse tensor, for example, has no storage
        return None


def _copy_overwritten(
    tensors, prefix: str, robust: bool, ordered: bool
) -> dict[Path, torch.Tensor]:
    """Copies the tensors that a save would read from a file that it has overwritten (#4190).

    ``tensors`` comes from ``_find_written_tensors``, called with ``prefix``.
    Returns the copies by the file that each is saved in. Threads write in any
    order: pass ``ordered=False``.
    """
    sources = [_source_file(value) for _, _, value in tensors]
    if not any(sources):
        return {}
    names = [
        f"{folder[len(prefix) :]}{_encode_key_for_filesystem(key, robust=robust)}.memmap"
        for folder, key, _ in tensors
    ]
    written = {}
    for i, name in enumerate(names):
        written.setdefault(name, i)
    depth = 1 + max(name.count(os.sep) for name in written)
    real_prefix = None
    is_prefix = functools.cache(functools.partial(_is_same_folder, prefix))
    copies = {}
    for i, source in enumerate(sources):
        if not source:
            continue
        # Without links below prefix, the path of a file that the save
        # overwrites is a spelling of prefix, and then a name of written.
        start, starts = len(source) + 1, []
        for _ in range(min(depth, 1 + source.count(os.sep))):
            start = source.rfind(os.sep, 0, start - 1) + 1
            if source[start:] in written:
                starts.append(start)
        for start in starts:
            first = written[source[start:]]
            value = tensors[i][2]
            # a view of its own file overwrites values before it reads them (#3431)
            if _is_view(value) if first == i else first < i or not ordered:
                if real_prefix is None:
                    real_prefix = os.path.join(os.path.realpath(prefix), "")
                # Ask the file system once per older save, not for each folder
                # in it: these are not links, so their names have to match.
                if real_prefix.endswith(source[starts[-1] : start]) and is_prefix(
                    source[:start]
                ):
                    copies[Path(prefix + names[i])] = value.detach().clone()
                    break
    return copies


def _is_same_folder(folder: str, other: str) -> bool:
    """Returns whether two paths name one folder that exists. An empty path names the working directory."""
    try:
        return os.path.samefile(folder or os.curdir, other or os.curdir)
    except (OSError, ValueError):
        return False


def _memmap_top_level(td, prefix, *, return_early: bool = False, **kwargs):
    """Calls ``td._memmap_`` for a top-level save, and returns its result and its save.

    Pass the save to :func:`_complete_save` once the files are written.
    """
    copies = None
    if prefix is not None and not kwargs["like"]:
        from tensordict._lazy import _find_written_tensors

        # before a file of an earlier save changes
        folder = str(prefix.absolute())
        if not folder.endswith(os.sep):  # it does at the root
            folder += os.sep
        robust = kwargs["robust_key"] or kwargs["robust_key"] is None
        # with robust_key=False, a key can name a file outside of prefix, and
        # with return_early=True, the future raises the error
        check = robust and not return_early
        tensors = []
        _find_written_tensors(
            td, folder, tensors, robust, kwargs["copy_existing"], check
        )
        if len(tensors) > 1 or (
            tensors and _source_file(tensors[0][2]) and _is_view(tensors[0][2])
        ):
            copies = _copy_overwritten(
                tensors, folder, robust, kwargs["executor"] is None
            )
        del tensors  # memmap_() frees each tensor once it is written
    track_inplace = bool(kwargs.get("inplace")) and kwargs.get("executor") is not None
    save = (
        _TopLevelSave(track_inplace=track_inplace, copies=copies)
        if prefix is not None or kwargs.get("executor") is not None
        else None
    )
    # At the end of a program, Python waits for the pool, but not for a daemon thread
    blocking = not (return_early or threading.current_thread().daemon)
    if save is not None and blocking and None not in (prefix, kwargs.get("executor")):
        folder = _tensordict_folder(td, prefix)
        if not os.path.lexists(os.path.join(folder, "meta.json")):
            save.new_folder = folder
    token = _TOP_LEVEL_SAVE.set(save)
    try:
        result = td._memmap_(prefix=prefix, **kwargs)
    except BaseException:
        if save is not None:
            save.interrupt(kwargs.get("futures"))
        raise
    finally:
        _TOP_LEVEL_SAVE.reset(token)
        if save is not None:
            save.inplace_futures = None
    if save is not None and save.save_id is not None:
        # Found here, so that a future that completes the save does not keep td.
        # absolute: the working directory can change before a future completes
        # the save (#4018)
        save.metadata_file = (_tensordict_folder(td, prefix) / "meta.json").absolute()
    return result, save


def _finish_threaded_save(save, futures: list) -> None:
    """Waits for the ``futures`` of a save, raises their first error, and completes the save.

    It writes the meta.json of a new folder last: a save that fails or is
    killed then does not load without its missing data (#4171).
    """
    try:
        save.finish(futures)
    except BaseException:
        save.interrupt(futures)
        raise
    _complete_save(save)


def _complete_save(save) -> None:
    """Completes a top-level save once its files are written.

    Puts the keys that a threaded save filled back in the order of their
    sources, erases the lock caches of the tensordicts it built, and records
    in the top-level meta.json that ``save`` wrote its lazy stacks.
    """
    if save is None:
        return
    for dest, keys in save.key_orders:
        if keys:
            entries = dest._tensordict
            for key in keys:
                if key in entries:
                    entries[key] = entries.pop(key)
        if dest._cache is not None:
            # a cache built while the leaves were written keeps their order
            dest._erase_cache()
    if save.save_id is None:
        return
    with open(save.metadata_file, "r+b") as f:
        metadata = json.loads(f.read())
        if isinstance(metadata.get("_completed_save"), dict):
            # the entry of a key with this name
            return
        metadata["_completed_save"] = save.save_id
        from tensordict._utils_key_json import json_dumps

        json_str = json_dumps(metadata)
        if isinstance(json_str, str):
            json_str = json_str.encode("utf-8")
        f.seek(0)
        f.write(json_str)
        f.truncate()


def _class_id(cls: type) -> str:
    """Returns the identifier of ``cls`` that a meta.json stores under ``"_class"``.

    The identifier is ``"module:qualname"``, with the public ``tensordict``
    module for the classes that ``tensordict`` exports, so that it does not
    depend on the private module that defines them.
    """
    import tensordict

    module = cls.__module__
    if getattr(tensordict, cls.__qualname__, None) is cls:
        module = "tensordict"
    return f"{module}:{cls.__qualname__}"


def _format_metadata(cls: type) -> dict:
    """Returns the format version and the class identifier of a meta.json for ``cls``."""
    return {"_format_version": _FORMAT_VERSION, "_class": _class_id(cls)}


def _open_in_place(path, flags: int) -> int:
    """An ``opener`` for ``open(path, "wb")`` that does not empty the file first."""
    return os.open(path, flags & ~os.O_TRUNC, 0o666)


def _save_metadata(
    data: TensorCollection, prefix: Path, metadata=None, *, in_place: bool = False
) -> None:
    """Saves the metadata of a memmap tensordict on disk.

    With ``in_place=True``, a process that reads the file while another one
    writes the same metadata never finds it empty.
    """
    filepath = prefix / "meta.json"
    if metadata is None:
        metadata = {}
    metadata.update(
        {
            "shape": list(data.shape),
            "device": str(data.device),
            "_type": str(type(data)),
        }
    )
    # Keep the entry of a key named like a format entry: the file then reads
    # as version 0, or by _type.
    for name, value in _format_metadata(type(data)).items():
        metadata.setdefault(name, value)
    # The dim names, if any (#3262). A key named "_names" keeps its entry (a
    # dict), and the loader only reads a list.
    if not isinstance(metadata.get("_names"), dict):
        if data._has_names():
            metadata["_names"] = list(data.names)
        else:
            metadata.pop("_names", None)
    opener = _open_in_place if in_place else None
    with open(filepath, "wb", opener=opener) as json_metadata:
        from tensordict._utils_key_json import json_dumps

        json_str = json_dumps(metadata)
        # Ensure we write bytes to the binary file.
        if isinstance(json_str, str):
            json_metadata.write(json_str.encode("utf-8"))
        else:
            json_metadata.write(json_str)
        if in_place:
            json_metadata.truncate()


def _memmap_filename(prefix, key, robust_key) -> str | None:
    """Returns the path of the file that holds the leaf ``key`` under ``prefix``."""
    from .utils import _encode_key_for_filesystem, _get_robust_key_setting_with_warning

    if prefix is None:
        return None
    effective_robust_key = _get_robust_key_setting_with_warning(key, robust_key)
    safe_key = _encode_key_for_filesystem(key, robust=effective_robust_key)
    return str(prefix / f"{safe_key}.memmap")


def _warn_if_existing_file_smaller(value, key, filename) -> None:
    """Warns that ``memmap_like`` will grow an existing file smaller than ``value``.

    Call it on the thread of the user's call, before the file is mapped. A
    warning emitted in an executor thread is not seen by the caller's
    ``warnings.catch_warnings`` on free-threaded builds, and its stacklevel
    would point at the thread pool (#2968).
    """
    from .utils import _user_stacklevel

    if os.path.islink(filename):
        # Mapping through a symlink raises anyway.
        return
    try:
        file_size = os.path.getsize(filename)
    except OSError:
        return
    # The size MemoryMappedTensor.from_tensor maps for this leaf.
    if value.is_nested:
        numel = int(_shape(value, nested_shape=True).prod(-1).sum())
    else:
        numel = value.numel()
    nbytes = value.dtype.itemsize * numel
    if file_size < nbytes:
        warnings.warn(
            f"memmap_like grew the existing file {filename} from "
            f"{file_size} to {nbytes} bytes for the leaf {key!r} of dtype "
            f"{value.dtype}, so the leaf mixes the old values and zeros. "
            "Starting with TensorDict 0.17, the default will change to "
            "raising a RuntimeError when an existing file is smaller than "
            "the leaf. Remove the file, or use a new prefix, to get a "
            "file filled with zeros.",
            FutureWarning,
            stacklevel=_user_stacklevel(),
        )


def _populate_memmap(
    *,
    dest,
    value,
    key,
    copy_existing,
    prefix,
    like,
    existsok,
    robust_key,
    warn_existing_size=True,
):
    """Populates ``dest`` with a memory-mapped copy of ``value``.

    With ``like=True`` and ``warn_existing_size=True`` (as in ``memmap_like``),
    an existing file smaller than the leaf is grown and mapped with a
    FutureWarning (#2968). A caller that runs this in an executor passes
    ``warn_existing_size=False`` and calls
    :func:`_warn_if_existing_file_smaller` itself first.
    """
    _raise_if_jagged(value, key)
    filename = _memmap_filename(prefix, key, robust_key)
    if value.is_nested:
        shape = _shape(value, nested_shape=True)
        if prefix is not None and filename is not None:
            shape_filename = Path(filename)
            shape_filename = shape_filename.with_suffix(".shape.memmap")
            MemoryMappedTensor.from_tensor(
                shape,
                filename=shape_filename,
                copy_existing=copy_existing,
                existsok=existsok,
                copy_data=True,
            )
    else:
        shape = None
    if like and warn_existing_size and existsok and filename is not None:
        _warn_if_existing_file_smaller(value, key, filename)
    memmap_tensor = MemoryMappedTensor.from_tensor(
        value.data if value.requires_grad else value,
        filename=filename,
        copy_existing=copy_existing,
        copy_data=not like,
        shape=shape,
        existsok=existsok,
    )
    dest._tensordict[key] = memmap_tensor
    return memmap_tensor


def _write_nested_shape(filename: str, shape: torch.Tensor) -> None:
    """Writes ``shape``, the nested shape of the leaf stored in ``filename``, to the ``.shape.memmap`` file beside it."""
    MemoryMappedTensor.from_tensor(
        shape,
        filename=Path(filename).with_suffix(".shape.memmap"),
        existsok=True,
        copy_data=True,
    )


def _populate_empty(
    *,
    dest,
    key,
    shape,
    dtype,
    prefix,
    robust_key,
):
    """Populates ``dest`` with an empty memory-mapped tensor."""
    filename = _memmap_filename(prefix, key, robust_key)
    if isinstance(shape, torch.Tensor) and prefix is not None:
        _write_nested_shape(filename, shape)
    memmap_tensor = MemoryMappedTensor.empty(
        shape=shape,
        dtype=dtype,
        filename=filename,
        existsok=True,
    )
    dest._tensordict[key] = memmap_tensor
    return memmap_tensor


def _populate_storage(
    *,
    dest,
    key,
    shape,
    dtype,
    prefix,
    storage,
    robust_key,
):
    """Populates ``dest`` with a memory-mapped tensor backed by ``storage``."""
    filename = _memmap_filename(prefix, key, robust_key)
    if isinstance(shape, torch.Tensor) and prefix is not None:
        _write_nested_shape(filename, shape)
    memmap_tensor = MemoryMappedTensor.from_storage(
        storage=storage,
        shape=shape,
        dtype=dtype,
        filename=filename,
    )
    dest._tensordict[key] = memmap_tensor
    return memmap_tensor


def _warn_if_reserved_entry_name(key) -> None:
    """Warns that the entry ``key`` is not loaded back, if meta.json uses its name (#3455).

    Call it on the thread of the user's call, as for
    :func:`_warn_if_existing_file_smaller`.
    """
    if key in _RESERVED_ENTRY_NAMES:
        from .utils import _user_stacklevel

        warnings.warn(
            f"The entry {key!r} is saved, but load_memmap will not restore it: "
            "meta.json uses the names 'shape', 'device' and '_type' for the "
            "batch size, device and type of the tensordict that holds the "
            "entry. Rename the entry before saving to keep it.",
            UserWarning,
            stacklevel=_user_stacklevel(),
        )


def _update_metadata(*, metadata, key, value, is_collection):
    """Records the metadata of a leaf or of a nested tensordict in ``metadata[key]``."""
    _warn_if_reserved_entry_name(key)
    if not is_collection:
        metadata[key] = {
            "device": str(value.device),
            "shape": (
                list(value.shape)
                if not value.is_nested
                else list(_shape(value, nested_shape=True).shape)
            ),
            "dtype": str(value.dtype),
            "is_nested": value.is_nested,
        }
    else:
        metadata[key] = {
            "type": type(value).__name__,
        }
