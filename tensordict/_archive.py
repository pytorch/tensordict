# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Zip-archive backend for memory-mapped tensordicts.

A memmap archive is a standard zip file whose entries mirror the memmap
directory layout byte-for-byte (``meta.json`` per level, one ``*.memmap``
file per leaf).  Tensor payloads are STORED (uncompressed) and aligned to
64 bytes so that the whole archive can be memory-mapped once and every
leaf exposed as a zero-copy view into the mapping -- the same mechanism
:meth:`~tensordict.TensorDictBase.consolidate` uses for its single-file
format, and the same trick ``torch.save`` relies on for ``mmap=True``.

Because the entry tree *is* the directory tree, ``unzip archive.tdz``
produces a directory that :meth:`~tensordict.TensorDictBase.load_memmap`
accepts, and ``zip -0 -r`` over an existing memmap directory produces a
loadable archive (unaligned entries silently fall back to a copying read).
"""

from __future__ import annotations

import functools
import io
import json
import os
import posixpath
import shutil
import struct
import tempfile
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from tensordict._utils_key_json import _encode_key_for_filesystem
from tensordict.memmap import (
    _nested_shape,
    _raise_if_jagged,
    MemoryMappedTensor,
)
from tensordict.utils import (
    _is_tensorclass,
    _is_unbatched,
    _SKIP_TENSORCLASS_POST_INIT,
    _warn_unbatched_saved_as_plain,
    _zip_strict,
)
from torch import Tensor

# Suffix that triggers archive mode by default in ``save``/``memmap``.
TENSORDICT_ARCHIVE_SUFFIX = ".tdz"

# Payload alignment for STORED tensor entries. 64 bytes matches
# ``torch.save``'s default storage alignment and is a multiple of every
# tensor itemsize, so mmap'ed slices can always be viewed as their dtype.
_ALIGNMENT = 64

# Id of the zip "extra" block used to pad local headers to the alignment
# boundary. Spells b"td" in little-endian.
_PAD_EXTRA_ID = 0x6474

# struct format of the fixed part of a zip local file header.
_LOCAL_HEADER_FMT = "<4s5H3I2H"
_LOCAL_HEADER_SIZE = struct.calcsize(_LOCAL_HEADER_FMT)
_LOCAL_HEADER_SIG = b"PK\x03\x04"
# Size of the zip64 extra block appended to the local header by
# ``zipfile`` when an entry is opened with ``force_zip64=True``.
_ZIP64_LOCAL_EXTRA_SIZE = 20

_COMPRESSION_ALIASES = {
    None: zipfile.ZIP_STORED,
    "stored": zipfile.ZIP_STORED,
    "deflate": zipfile.ZIP_DEFLATED,
    "deflated": zipfile.ZIP_DEFLATED,
    "bzip2": zipfile.ZIP_BZIP2,
    "lzma": zipfile.ZIP_LZMA,
}

_COPY_CHUNK_SIZE = 16 * 1024 * 1024


def _resolve_compression(compression: str | int | None) -> int:
    if isinstance(compression, int):
        return compression
    try:
        return _COMPRESSION_ALIASES[
            compression.lower() if isinstance(compression, str) else compression
        ]
    except KeyError:
        raise ValueError(
            f"Unknown compression {compression!r}. Expected one of "
            f"{sorted(k for k in _COMPRESSION_ALIASES if isinstance(k, str))} "
            f"or a zipfile compression constant."
        ) from None


def is_memmap_archive(path: str | Path) -> bool:
    """Whether ``path`` is a memory-mapped tensordict archive.

    An archive is a zip file with a top-level ``meta.json`` entry, as
    written by :func:`pack_memmap` or by
    :meth:`~tensordict.TensorDictBase.save` with a ``".tdz"`` path. A
    directory, a missing path or another file gives ``False``.

    Args:
        path (str or Path): the path to check.

    Examples:
        >>> import tempfile
        >>> from pathlib import Path
        >>> import torch
        >>> from tensordict import TensorDict, is_memmap_archive
        >>> td = TensorDict(a=torch.zeros(3))
        >>> with tempfile.TemporaryDirectory() as path:
        ...     _ = td.save(Path(path) / "td.tdz")
        ...     _ = td.save(Path(path) / "td")
        ...     print(is_memmap_archive(Path(path) / "td.tdz"), is_memmap_archive(Path(path) / "td"))
        True False
    """
    path = Path(path)
    if not path.is_file() or not zipfile.is_zipfile(path):
        return False
    with zipfile.ZipFile(path) as zf:
        return "meta.json" in zf.namelist()


def _iter_memmap_dir(prefix: Path):
    """Yields the files of a memmap directory in a deterministic order.

    ``meta.json`` comes first at every level so that metadata sits ahead of
    the payload it describes within each subtree.
    """
    entries = sorted(prefix.iterdir(), key=lambda p: p.name)
    files = [p for p in entries if p.is_file()]
    dirs = [p for p in entries if p.is_dir()]
    yield from (p for p in files if p.name == "meta.json")
    yield from (p for p in files if p.name != "meta.json")
    for d in dirs:
        yield from _iter_memmap_dir(d)


def _padding_extra(header_offset: int, name_len: int, alignment: int) -> bytes:
    """Builds a zip extra block padding the payload to ``alignment`` bytes.

    The payload of a STORED entry starts at
    ``header_offset + 30 + name_len + len(extra)`` where ``extra`` is the
    local-header extra field: our padding block (``4 + n`` bytes) followed
    by the 20-byte zip64 block that ``zipfile`` appends under
    ``force_zip64=True``.
    """
    payload_start = (
        header_offset + _LOCAL_HEADER_SIZE + name_len + 4 + _ZIP64_LOCAL_EXTRA_SIZE
    )
    pad = -payload_start % alignment
    return struct.pack("<HH", _PAD_EXTRA_ID, pad) + b"\x00" * pad


def _file_chunks(path: Path):
    """Yields the content of a file in bounded chunks."""
    with open(path, "rb") as f:
        while True:
            chunk = f.read(_COPY_CHUNK_SIZE)
            if not chunk:
                return
            yield chunk


def _tensor_chunks(tensor: torch.Tensor):
    """Yields the raw bytes of a tensor in bounded chunks."""
    if tensor.requires_grad:
        tensor = tensor.data
    tensor = tensor.resolve_conj().resolve_neg()
    if tensor.device.type != "cpu":
        tensor = tensor.cpu()
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    tensor = tensor.view(-1)
    if tensor.stride(-1) != 1:
        # A tensor with one element counts as contiguous whatever its stride,
        # and view(torch.uint8) needs a stride of 1 (#2541)
        tensor = tensor.clone(memory_format=torch.contiguous_format)
    array = tensor.view(torch.uint8).numpy()
    view = memoryview(array)
    for i in range(0, len(view), _COPY_CHUNK_SIZE):
        yield view[i : i + _COPY_CHUNK_SIZE]


def _write_entry(
    zf: zipfile.ZipFile,
    arcname: str,
    chunks,
    size: int,
    *,
    compress_type: int,
    compresslevel: int | None,
    align: bool,
) -> None:
    zinfo = zipfile.ZipInfo(arcname, date_time=time.localtime()[:6])
    zinfo.compress_type = compress_type
    zinfo.file_size = size
    zinfo.external_attr = 0o644 << 16
    if compresslevel is not None:
        zinfo._compresslevel = compresslevel
    align = align and compress_type == zipfile.ZIP_STORED
    if align:
        name_len = len(zinfo.filename.encode("utf-8"))
        zinfo.extra = _padding_extra(zf.start_dir, name_len, _ALIGNMENT)
    with zf.open(zinfo, "w", force_zip64=True) as dst:
        if align and zf.fp.tell() % _ALIGNMENT:
            raise RuntimeError(
                "Failed to align the archive entry payload. This indicates a "
                "change in the zipfile local header layout; please file an "
                "issue on the tensordict repository."
            )
        for chunk in chunks:
            dst.write(chunk)


def pack_memmap(
    prefix: str | Path,
    archive_path: str | Path,
    *,
    compression: str | int | None = None,
    compresslevel: int | None = None,
) -> Path:
    """Packs a memory-mapped tensordict directory into a single-file zip archive.

    The entries of the archive are the files of the directory, so
    :func:`unpack_memmap` (or ``unzip``) gives the directory back. Tensor
    payloads are stored uncompressed by default and aligned to 64 bytes, so
    that :meth:`~tensordict.TensorDictBase.load_memmap` can memory-map the
    archive and make each leaf a view into the mapping, without a copy.
    ``td.save("x.tdz")`` writes the same archive from a tensordict.

    Args:
        prefix (str or Path): a directory written by
            :meth:`~tensordict.TensorDictBase.memmap` or a similar method.
        archive_path (str or Path): the archive to create, outside
            ``prefix``. An existing file is replaced by a new file, which
            needs write access to the file and to its directory: a symlink is
            followed, but other hard links keep the old content.

    Keyword Args:
        compression (str or int, optional): the compression of the tensor
            payloads: ``"stored"``, ``"deflate"``, ``"bzip2"``, ``"lzma"``, or
            a :mod:`zipfile` constant. A compressed archive is smaller, but its
            leaves are decompressed in memory when they are loaded, instead of
            being memory-mapped. Defaults to ``None``, which stores them
            uncompressed.
        compresslevel (int, optional): the compression level, passed to
            :mod:`zipfile`. Defaults to ``None``, which uses the default
            level of the compression method.

    Returns:
        The path of the archive, as a :class:`~pathlib.Path`.

    Raises:
        ValueError: if ``prefix`` has no ``meta.json`` file, or if
            ``archive_path`` is inside ``prefix`` or is one of its files.

    Examples:
        >>> import tempfile
        >>> from pathlib import Path
        >>> import torch
        >>> from tensordict import TensorDict, pack_memmap
        >>> td = TensorDict(a=torch.zeros(3), b=TensorDict(c=torch.ones(3, 2)))
        >>> with tempfile.TemporaryDirectory() as path:
        ...     _ = td.memmap(Path(path) / "saved")
        ...     archive = pack_memmap(Path(path) / "saved", Path(path) / "saved.tdz")
        ...     print(archive.name, (TensorDict.load_memmap(archive) == td).all())
        saved.tdz True
    """
    prefix = Path(prefix)
    archive_path = Path(archive_path)
    if not (prefix / "meta.json").exists():
        raise ValueError(
            f"{prefix} does not look like a memory-mapped tensordict directory "
            f"(no meta.json found)."
        )
    _pack_dir(
        prefix, archive_path, compression=compression, compresslevel=compresslevel
    )
    return archive_path


def _pack_dir(
    prefix: Path,
    archive_path: Path,
    *,
    compression: str | int | None,
    compresslevel: int | None = None,
    file_to_source: dict | None = None,
) -> None:
    """Streams a memmap directory into a zip archive.

    ``file_to_source`` optionally maps staging file paths to in-memory
    tensors: the entry bytes are then streamed from the tensor rather than
    from the (possibly empty) staging file. This is what lets the direct
    writer stage metadata-only (sparse) directories.
    """
    # List the source files before creating the archive.
    # A directory symlink can make the output reachable from the source.
    files = list(_iter_memmap_dir(prefix))
    if archive_path.resolve().is_relative_to(prefix.resolve()) or (
        archive_path.exists() and any(path.samefile(archive_path) for path in files)
    ):
        raise ValueError(
            f"The archive path {archive_path} must be outside the source directory "
            f"{prefix} and must not alias a source file."
        )
    compress_type = _resolve_compression(compression)
    # Write to a temporary file and then replace the destination. Tensors
    # mapped from an existing archive at the same path stay readable while
    # their bytes are streamed. Symlinks are followed so that the file they
    # point to is updated.
    target = archive_path.resolve()
    # os.replace only needs a writable directory. Refuse to replace an
    # existing archive that the user cannot write, as an in-place write would.
    if target.exists() and not os.access(target, os.W_OK):
        raise PermissionError(
            f"Cannot overwrite {archive_path}: the file is not writable."
        )
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".tdz-") as tmp_dir:
        # Reuse the target name: a longer name could exceed the filename limit.
        tmp_archive = Path(tmp_dir) / target.name
        with zipfile.ZipFile(tmp_archive, "w", allowZip64=True) as zf:
            for filepath in files:
                arcname = filepath.relative_to(prefix).as_posix()
                align = filepath.suffix == ".memmap"
                entry_compression = compress_type if align else zipfile.ZIP_STORED
                source = (
                    file_to_source.get(filepath.resolve())
                    if file_to_source is not None
                    else None
                )
                if source is not None:
                    chunks = _tensor_chunks(source)
                    size = source.numel() * source.element_size()
                    if size != filepath.stat().st_size:
                        raise RuntimeError(
                            f"Mismatch between the source tensor of entry "
                            f"{arcname!r} ({size} bytes) and its staged layout "
                            f"({filepath.stat().st_size} bytes). This is an "
                            f"internal error; please file an issue on the "
                            f"tensordict repository."
                        )
                else:
                    chunks = _file_chunks(filepath)
                    size = filepath.stat().st_size
                _write_entry(
                    zf,
                    arcname,
                    chunks,
                    size,
                    compress_type=entry_compression,
                    compresslevel=compresslevel,
                    align=align,
                )
        if target.exists():
            shutil.copymode(target, tmp_archive)
        os.replace(tmp_archive, target)


def unpack_memmap(archive_path: str | Path, prefix: str | Path) -> Path:
    """Extracts a memory-mapped tensordict archive into a directory.

    The inverse of :func:`pack_memmap`, and the same as ``unzip``: the
    directory has one file per leaf, which
    :meth:`~tensordict.TensorDictBase.load_memmap` reads. Existing files in
    ``prefix`` are overwritten.

    Args:
        archive_path (str or Path): an archive written by :func:`pack_memmap`
            or by :meth:`~tensordict.TensorDictBase.save`.
        prefix (str or Path): the directory to extract into. It is created if
            it does not exist.

    Returns:
        The path of the directory, as a :class:`~pathlib.Path`.

    Raises:
        ValueError: if ``archive_path`` is not an archive (see
            :func:`is_memmap_archive`).

    Examples:
        >>> import tempfile
        >>> from pathlib import Path
        >>> import torch
        >>> from tensordict import TensorDict, unpack_memmap
        >>> td = TensorDict(a=torch.zeros(3))
        >>> with tempfile.TemporaryDirectory() as path:
        ...     _ = td.save(Path(path) / "td.tdz")
        ...     directory = unpack_memmap(Path(path) / "td.tdz", Path(path) / "td")
        ...     print(sorted(p.name for p in directory.iterdir()))
        ['a.memmap', 'meta.json']
    """
    archive_path = Path(archive_path)
    prefix = Path(prefix)
    if not is_memmap_archive(archive_path):
        raise ValueError(f"{archive_path} is not a memory-mapped tensordict archive.")
    with zipfile.ZipFile(archive_path) as zf:
        zf.extractall(prefix)
    return prefix


def refresh_archive_checksums(archive_path: str | Path) -> Path:
    """Recomputes the CRC-32 checksums of a memory-mapped archive after in-place writes.

    A tensordict loaded with ``TensorDict.load_memmap(path, mode="r+")``, or
    created by ``memmap_like`` with a ``".tdz"`` path, writes into the
    archive without updating the CRC-32 checksum that the zip format stores
    for each entry. :meth:`~tensordict.TensorDictBase.load_memmap` does not
    check the checksums of uncompressed leaves, so call this function only
    before you give the archive to a tool that checks them, such as
    ``unzip``, :mod:`zipfile` or :func:`unpack_memmap`. The archive is
    changed in place.

    Args:
        archive_path (str or Path): the archive to update.

    Returns:
        The path of the archive, as a :class:`~pathlib.Path`.

    Raises:
        ValueError: if ``archive_path`` is not an archive (see
            :func:`is_memmap_archive`).

    Examples:
        >>> import tempfile
        >>> import zipfile
        >>> from pathlib import Path
        >>> import torch
        >>> from tensordict import TensorDict, refresh_archive_checksums
        >>> with tempfile.TemporaryDirectory() as path:
        ...     archive = Path(path) / "td.tdz"
        ...     _ = TensorDict(a=torch.zeros(3)).save(archive)
        ...     _ = TensorDict.load_memmap(archive, mode="r+")["a"].add_(1)
        ...     print(zipfile.ZipFile(archive).testzip())  # the first bad entry
        ...     _ = refresh_archive_checksums(archive)
        ...     print(zipfile.ZipFile(archive).testzip())
        a.memmap
        None
    """
    archive_path = Path(archive_path)
    if not is_memmap_archive(archive_path):
        raise ValueError(f"{archive_path} is not a memory-mapped tensordict archive.")
    with zipfile.ZipFile(archive_path) as zf:
        infos = zf.infolist()
        start_dir = zf.start_dir
    new_crcs = {}
    with open(archive_path, "r+b") as f:
        for info in infos:
            if info.filename.endswith("/"):
                continue
            f.seek(info.header_offset)
            header = f.read(_LOCAL_HEADER_SIZE)
            if header[:4] != _LOCAL_HEADER_SIG:
                raise RuntimeError(
                    f"Corrupted local header for entry {info.filename!r} in "
                    f"{archive_path}."
                )
            name_len, extra_len = struct.unpack_from("<2H", header, 26)
            payload_offset = (
                info.header_offset + _LOCAL_HEADER_SIZE + name_len + extra_len
            )
            if info.compress_type == zipfile.ZIP_STORED:
                f.seek(payload_offset)
                crc = 0
                remaining = info.file_size
                while remaining:
                    chunk = f.read(min(remaining, _COPY_CHUNK_SIZE))
                    if not chunk:
                        raise RuntimeError(
                            f"Truncated payload for entry {info.filename!r} "
                            f"in {archive_path}."
                        )
                    crc = zlib.crc32(chunk, crc)
                    remaining -= len(chunk)
            else:
                # compressed entries cannot have been modified in place
                crc = info.CRC
            new_crcs[info.filename] = crc
            if not info.flag_bits & 0x8:
                # CRC field of the local file header
                f.seek(info.header_offset + 14)
                f.write(struct.pack("<I", crc))
            else:
                # CRC lives in the data descriptor after the payload,
                # optionally preceded by a signature
                f.seek(payload_offset + info.compress_size)
                descriptor_offset = f.tell()
                if f.read(4) == b"PK\x07\x08":
                    descriptor_offset += 4
                f.seek(descriptor_offset)
                f.write(struct.pack("<I", crc))
        # patch the central directory records
        pos = start_dir
        for _ in range(len(infos)):
            f.seek(pos)
            record = f.read(46)
            if record[:4] != b"PK\x01\x02":
                raise RuntimeError(
                    f"Corrupted central directory record in {archive_path}."
                )
            name_len, extra_len, comment_len = struct.unpack_from("<3H", record, 28)
            (flag_bits,) = struct.unpack_from("<H", record, 8)
            # mirror zipfile's name decoding (utf-8 flag vs legacy cp437)
            name = f.read(name_len).decode("utf-8" if flag_bits & 0x800 else "cp437")
            crc = new_crcs.get(name)
            if crc is not None:
                f.seek(pos + 16)
                f.write(struct.pack("<I", crc))
            pos += 46 + name_len + extra_len + comment_len
    return archive_path


class _ArchiveEntry:
    __slots__ = ("offset", "size", "compress_type", "compress_size")

    def __init__(self, offset: int, size: int, compress_type: int, compress_size: int):
        self.offset = offset
        self.size = size
        self.compress_type = compress_type
        self.compress_size = compress_size


class _ArchiveReader:
    """Index over a memmap archive plus a lazily-created mmap of the file.

    The reader parses the zip central directory once, resolves the payload
    offset of every entry (by reading each local header) and exposes leaves
    as zero-copy views into a single memory-mapped ``uint8`` tensor.

    With ``writable=True`` the file is mapped shared: in-place writes to the
    leaves propagate to the archive (see ``mode="r+"`` in
    :meth:`~tensordict.TensorDictBase.load_memmap`).
    """

    def __init__(self, path: str | Path, *, writable: bool = False):
        self.path = Path(path)
        self.writable = writable
        if writable and not os.access(self.path, os.W_OK):
            raise PermissionError(
                f"Cannot open {self.path} with mode='r+': the file is not writable."
            )
        self._zf = zipfile.ZipFile(self.path)
        self.entries: dict[str, _ArchiveEntry] = {}
        self.dirs: set[str] = {""}
        self.children: dict[str, set[str]] = {"": set()}
        self._storage = None
        self._decompressed: dict[str, bytes] = {}
        self._prefetch_request: tuple[str, int] | None = None
        with open(self.path, "rb") as f:
            for info in self._zf.infolist():
                if info.flag_bits & 0x1:
                    raise RuntimeError(
                        f"Cannot load encrypted archive entry {info.filename!r}."
                    )
                name = info.filename
                if name.endswith("/"):
                    self._register_dir(name.rstrip("/"))
                    continue
                f.seek(info.header_offset)
                header = f.read(_LOCAL_HEADER_SIZE)
                if len(header) != _LOCAL_HEADER_SIZE or header[:4] != _LOCAL_HEADER_SIG:
                    raise RuntimeError(
                        f"Corrupted local header for entry {name!r} in {self.path}."
                    )
                name_len, extra_len = struct.unpack_from("<2H", header, 26)
                local_name = f.read(name_len)
                (flags,) = struct.unpack_from("<H", header, 6)
                encoding = "utf-8" if flags & 0x800 else "cp437"
                if local_name.decode(encoding) != info.orig_filename:
                    raise zipfile.BadZipFile(
                        f"File name in directory {info.orig_filename!r} and "
                        f"header {local_name!r} differ."
                    )
                payload_offset = (
                    info.header_offset + _LOCAL_HEADER_SIZE + name_len + extra_len
                )
                self.entries[name] = _ArchiveEntry(
                    payload_offset,
                    info.file_size,
                    info.compress_type,
                    info.compress_size,
                )
                parent = posixpath.dirname(name)
                self._register_dir(parent)
                self.children[parent].add(posixpath.basename(name))

    def _register_dir(self, name: str) -> None:
        while name not in self.dirs:
            self.dirs.add(name)
            self.children.setdefault(name, set())
            parent = posixpath.dirname(name)
            self.children.setdefault(parent, set()).add(posixpath.basename(name))
            name = parent

    @property
    def storage(self) -> torch.Tensor:
        # A single mapping of the whole archive. Slicing it is free; pages
        # are only read from disk when a leaf is accessed. By default the
        # mapping is private (MAP_PRIVATE): writes are allowed but
        # copy-on-write, they do not reach the file (which would invalidate
        # the archive checksums). With writable=True the mapping is shared
        # and writes propagate to the file; see refresh_archive_checksums.
        if self._storage is None:
            self._storage = torch.from_file(
                str(self.path),
                dtype=torch.uint8,
                size=os.path.getsize(self.path),
                shared=self.writable,
                # needed when device ctx differs
                device=torch.device("cpu"),
            )
        return self._storage

    def read_bytes(self, name: str) -> bytes:
        return self._zf.read(name)

    def schedule_compressed_prefetch(self, scope: str, num_threads: int) -> None:
        """Schedules the parallel decompression of ``scope``, run when the first compressed leaf is read."""
        self._prefetch_request = (scope, num_threads)

    def _run_scheduled_prefetch(self) -> None:
        request = self._prefetch_request
        self._prefetch_request = None
        if request is not None:
            self.prefetch_compressed(*request)

    def _inflate(self, name: str, archive: np.ndarray) -> bytes:
        entry = self.entries[name]
        # Slice the array, not a memoryview: memoryview slices share an export
        # count that is not thread-safe on free-threaded Python (#3226).
        raw = archive[entry.offset : entry.offset + entry.compress_size]
        inflater = zlib.decompressobj(wbits=-15)
        error = f"Invalid deflated payload for entry {name!r} in {self.path}."
        try:
            # One extra byte detects oversized streams and keeps the limit
            # positive for empty entries: zlib treats max_length=0 as unbounded.
            data = inflater.decompress(raw, max_length=entry.size + 1)
        except zlib.error as exc:
            raise zipfile.BadZipFile(error) from exc
        if len(data) != entry.size or not inflater.eof or inflater.unused_data:
            raise zipfile.BadZipFile(error)
        if zlib.crc32(data) != self._zf.getinfo(name).CRC:
            raise zipfile.BadZipFile(f"Bad CRC-32 for file {name!r}")
        return data

    def prefetch_compressed(self, scope: str, num_threads: int) -> None:
        """Decompresses deflated tensor entries under ``scope`` in parallel.

        Raw inflate releases the GIL, so this scales nearly linearly with
        ``num_threads``. Results are cached and consumed (freed) by
        :meth:`flat_view`. Entries using other compression methods keep the
        sequential :mod:`zipfile` path.
        """
        prefix = f"{scope}/" if scope else ""
        names = [
            name
            for name, entry in self.entries.items()
            if name.startswith(prefix)
            and name.endswith(".memmap")
            and entry.compress_type == zipfile.ZIP_DEFLATED
        ]
        if len(names) < 2 or num_threads < 2:
            return
        archive = self.storage.numpy()

        def inflate(name):
            return name, self._inflate(name, archive)

        with ThreadPoolExecutor(num_threads) as executor:
            for name, data in executor.map(inflate, names):
                self._decompressed[name] = data

    def flat_view(self, name: str, dtype: torch.dtype) -> torch.Tensor:
        """Returns the payload of ``name`` as a flat tensor of ``dtype``.

        Zero-copy whenever the entry is STORED and its payload offset is
        compatible with the dtype alignment; falls back to reading a copy in
        memory otherwise (e.g. compressed entries or archives written
        without alignment by external zip tools).
        """
        entry = self.entries[name]
        if entry.compress_type != zipfile.ZIP_STORED:
            if self.writable:
                raise RuntimeError(
                    f"Cannot open {self.path} with mode='r+': entry {name!r} "
                    f"is compressed, so in-place writes cannot propagate to "
                    f"the file. Re-save the archive without compression to "
                    f"make it writable."
                )
            self._run_scheduled_prefetch()
            data = self._decompressed.pop(name, None)
            if data is None:
                if entry.compress_type == zipfile.ZIP_DEFLATED:
                    data = self._inflate(name, self.storage.numpy())
                else:
                    data = self.read_bytes(name)
            if not data:
                return torch.empty(0, dtype=dtype)
            return torch.frombuffer(bytearray(data), dtype=torch.uint8).view(dtype)
        flat = self.storage[entry.offset : entry.offset + entry.size]
        if entry.offset % dtype.itemsize:
            if self.writable:
                raise RuntimeError(
                    f"Cannot open {self.path} with mode='r+': the payload of "
                    f"entry {name!r} is not aligned (the archive was likely "
                    f"written by an external zip tool), so it must be copied "
                    f"and in-place writes cannot propagate to the file. "
                    f"Re-save the archive with tensordict to make it "
                    f"writable."
                )
            # Foreign archive without aligned payloads: viewing would fail,
            # copy into fresh (offset-0) storage instead.
            flat = flat.clone()
        return flat.view(dtype)

    def leaf_tensor(
        self, name: str, dtype: torch.dtype, shape: torch.Size | torch.Tensor
    ) -> torch.Tensor:
        """Builds the tensor stored at entry ``name``.

        ``shape`` may be a nested-size tensor, in which case a (jagged)
        nested-tensor view is returned, mirroring
        :meth:`~tensordict.MemoryMappedTensor.from_filename`.
        """
        if isinstance(shape, torch.Tensor):
            shape = _nested_shape(shape)
            if name not in self.entries and not shape.prod(-1).any():
                # a nested tensor without values has no entry (#4134)
                return torch._nested_view_from_buffer(
                    torch.empty(0, dtype=dtype, device="cpu"),
                    shape,
                    *torch._nested_compute_contiguous_strides_offsets(shape),
                )
        flat = self.flat_view(name, dtype)
        if isinstance(shape, torch.Tensor):
            if self.writable:
                raise RuntimeError(
                    f"Cannot open {self.path} with mode='r+': entry {name!r} "
                    f"is a nested tensor, which must be materialized in "
                    f"memory when loading from an archive, so in-place "
                    f"writes cannot propagate to the file."
                )
            numel = shape.prod(-1).sum().int()
            # _nested_view_from_buffer addresses the *storage* of the buffer
            # from its base, ignoring the view offset, so the buffer must own
            # its storage: nested leaves are materialized rather than viewed.
            return torch._nested_view_from_buffer(
                flat[:numel].clone(),
                shape,
                *torch._nested_compute_contiguous_strides_offsets(shape),
            )
        return flat.view(torch.Size(shape))


class _ArchivePath:
    """A :class:`~pathlib.Path`-like view inside a memmap archive.

    Implements the subset of the ``Path`` API used by the memmap loaders
    (``/``, ``exists``, ``is_dir``, ``is_file``, ``iterdir``, ``open``,
    ``with_suffix``, ``name``, ``parts``), so the recursive
    ``_load_memmap`` implementations can traverse an archive exactly as
    they traverse a directory tree.
    """

    __slots__ = ("reader", "at")

    def __init__(self, reader: _ArchiveReader, at: str = ""):
        self.reader = reader
        self.at = at

    @classmethod
    def root(cls, path: str | Path, *, writable: bool = False) -> _ArchivePath:
        return cls(_ArchiveReader(path, writable=writable))

    def __truediv__(self, other) -> _ArchivePath:
        other = str(other)
        return _ArchivePath(self.reader, f"{self.at}/{other}" if self.at else other)

    def exists(self) -> bool:
        return self.at in self.reader.entries or self.at in self.reader.dirs

    def is_file(self) -> bool:
        return self.at in self.reader.entries

    def is_dir(self) -> bool:
        return self.at in self.reader.dirs

    def iterdir(self):
        for child in sorted(self.reader.children.get(self.at, ())):
            yield self / child

    def open(self, mode: str = "rb"):
        if mode not in ("rb", "r"):
            raise ValueError(
                f"Archived tensordicts are read-only, cannot open {self} "
                f"with mode {mode!r}."
            )
        data = self.reader.read_bytes(self.at)
        return io.BytesIO(data) if "b" in mode else io.StringIO(data.decode("utf-8"))

    def with_suffix(self, suffix: str) -> _ArchivePath:
        return _ArchivePath(
            self.reader, str(PurePosixPath(self.at).with_suffix(suffix))
        )

    @property
    def name(self) -> str:
        return posixpath.basename(self.at)

    @property
    def parts(self) -> tuple[str, ...]:
        return (
            (str(self.reader.path), *self.at.split("/"))
            if self.at
            else (str(self.reader.path),)
        )

    def __str__(self) -> str:
        return f"{self.reader.path}::{self.at}"

    def __repr__(self) -> str:
        return f"_ArchivePath({str(self)!r})"

    def __eq__(self, other) -> bool:
        return (
            isinstance(other, _ArchivePath)
            and self.reader is other.reader
            and self.at == other.at
        )

    def __hash__(self):
        return hash((id(self.reader), self.at))


def _file_size(path) -> int | None:
    """Returns the size of the file at ``path``, or ``None`` if ``path.exists()`` is False.

    It makes the one ``stat`` call that ``path.exists()`` makes. An archive
    entry that exists has size 0: its size is not checked.
    """
    if isinstance(path, _ArchivePath):
        return 0 if path.exists() else None
    try:
        return os.stat(path).st_size
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        # path.exists() raises or returns False, as it does for these errors
        return os.stat(path).st_size if path.exists() else None


def _empty_nested_sizes(path, shape: torch.Size) -> torch.Tensor | None:
    """Returns the shapes of the elements of a nested tensor without values.

    ``path`` is the file that holds them, and ``shape`` their shape. Returns
    ``None`` if the tensor has values, or if the save does not tell.
    """
    data = b""
    try:
        if shape.numel():
            with path.open("rb") as f:
                data = f.read(8 * shape.numel())
        sizes = np.frombuffer(data, dtype=np.int64).reshape(shape)
    except Exception:
        # no file, one that cannot be read, or one too short for the shape
        return None
    # reshape takes a -1
    if sizes.shape != shape or sizes.ndim != 2 or (sizes.min(1, initial=1) != 0).any():
        return None
    # a copy on the CPU, whatever the default device
    return torch.tensor(sizes, device="cpu")


def _memmap_tensor_from_path(
    path,
    *,
    dtype: torch.dtype,
    shape: torch.Size | torch.Tensor,
    mode: str | None = None,
    size: int | None = None,
) -> torch.Tensor:
    """Loads a memmap leaf from either a real file or an archive entry.

    Real files yield :class:`~tensordict.MemoryMappedTensor` instances
    backed by their own file, mapped according to ``mode``; archive entries
    yield zero-copy views into the shared mapping of the archive. ``size`` is
    the size of the file, if known: a file shorter than ``shape`` needs is
    then refused before it is mapped.
    """
    if isinstance(path, _ArchivePath):
        return path.reader.leaf_tensor(path.at, dtype, shape)
    return MemoryMappedTensor._map_file(str(path), dtype, shape, mode=mode, size=size)


def _check_archive_target(archive_path: Path, existsok: bool) -> None:
    if archive_path.is_dir():
        raise ValueError(
            f"Cannot write an archive at {archive_path}: it is an existing directory."
        )
    if archive_path.exists() and not existsok:
        raise RuntimeError(
            f"A file already exists at {archive_path}, cannot save the "
            f"tensordict there. Set existsok=True to overwrite."
        )
    archive_path.parent.mkdir(parents=True, exist_ok=True)


def _td_method(td, name: str):
    """Returns ``getattr(td, name)``, or the method that a field of that name hides.

    A field of a tensorclass hides the method that it is named after (#3676,
    #3695). Library code that calls a method on what can be a nested
    tensorclass gets it here, if a field can have its name. Code that runs for
    each leaf tests for a Tensor first, which saves this call.
    """
    cls = type(td)
    if (
        # Tensors first: Dynamo cannot tell whether a method of Tensor is callable
        isinstance(td, Tensor)
        # the class, not the instance: the field can hold a callable
        or callable(getattr(cls, name, None))
        or not _is_tensorclass(cls)
        or name not in cls.__expected_keys__
    ):
        return getattr(td, name)
    # circular import: tensorclass imports base, which imports this module
    from tensordict.tensorclass import TensorClass

    # TensorClass holds the method that every tensorclass gets under that name,
    # and it works on a class that is only decorated too
    return functools.partial(getattr(TensorClass, name), td)


def _write_archive_from_td(
    td,
    archive_path: Path,
    *,
    like: bool,
    num_threads: int = 0,
    compression: str | int | None = None,
    copy_existing: bool = False,
    share_non_tensor: bool = False,
    robust_key: bool | None = True,
) -> Path:
    """Writes ``td`` to an archive through a metadata-only staging directory.

    ``memmap_like`` stages the directory structure (``meta.json`` files and
    empty, sparse ``*.memmap`` files), which yields the exact archive layout
    without writing any tensor data. Tensor bytes are then streamed straight
    from ``td`` into the zip -- a single data pass. With ``like=True`` the
    (zero) staging bytes themselves are streamed, producing a preallocated
    writable archive.

    With ``like=False``, tensordicts containing nested-tensor leaves fall
    back to full staging via ``memmap``: :func:`_tensor_chunks` cannot
    stream a nested tensor's bytes, since it flattens with ``view(-1)``.
    """
    # circular import: base imports this module
    from tensordict.base import _NESTED_TENSORS_AS_LISTS

    values = _td_method(td, "values")
    leaves = list(values(True, True, is_leaf=_NESTED_TENSORS_AS_LISTS))
    if any(_is_unbatched(value) for value in leaves):
        # meta.json has no place for the class (#3264)
        _warn_unbatched_saved_as_plain()
    has_nested = any(getattr(v, "is_nested", False) for v in leaves)
    if like and has_nested:
        # memmap_like reloads the archive with load_memmap(mode="r+"), which
        # cannot map a nested tensor: fail before anything is written
        key, value = next(
            (key, value)
            for key, value in _td_method(td, "items")(
                True, True, is_leaf=_NESTED_TENSORS_AS_LISTS
            )
            if getattr(value, "is_nested", False)
        )
        _raise_if_jagged(value, key)
        raise NotImplementedError(
            f"memmap_like does not support nested tensors in archive mode "
            f"(key {key!r} is a nested tensor). Pass a directory prefix instead."
        )
    staging = tempfile.mkdtemp(dir=archive_path.parent, prefix=f".{archive_path.name}.")
    try:
        file_to_source = None
        if like or not has_nested:
            # The staging is written sequentially on purpose: it only holds
            # metadata and empty (sparse) payloads, and with num_threads > 1
            # the staged tensordict's insertion order would follow thread
            # completion order, breaking the positional pairing between
            # `leaves` and the staged leaves below.
            # With like=False the staged leaves are placeholders until
            # _pack_dir streams the data in: do not run tensorclass
            # __post_init__ on them. It runs on the real data when the
            # archive is loaded.
            token = None if like else _SKIP_TENSORCLASS_POST_INIT.set(True)
            try:
                td_stage = _td_method(td, "memmap_like")(
                    prefix=staging,
                    copy_existing=copy_existing,
                    share_non_tensor=share_non_tensor,
                    robust_key=robust_key,
                    existsok=True,
                )
            finally:
                if token is not None:
                    _SKIP_TENSORCLASS_POST_INIT.reset(token)
            if not like:
                staged_leaves = _td_method(td_stage, "values")(
                    True, True, is_leaf=_NESTED_TENSORS_AS_LISTS
                )
                file_to_source = {}
                for source, staged in _zip_strict(leaves, staged_leaves):
                    filename = getattr(staged, "filename", None)
                    if filename is not None:
                        file_to_source[Path(filename).resolve()] = source
        else:
            # nested tensors cannot be streamed by _tensor_chunks: fall back
            # to writing the data to the staging directory
            _td_method(td, "memmap")(
                prefix=staging,
                copy_existing=copy_existing,
                num_threads=num_threads,
                share_non_tensor=share_non_tensor,
                robust_key=robust_key,
            )
        _pack_dir(
            Path(staging),
            archive_path,
            compression=compression,
            file_to_source=file_to_source,
        )
        return archive_path
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _holds_shadow_tensorclass(value) -> bool:
    """Whether ``value`` is or holds a shadow tensorclass.

    The walk goes through the inner tensordicts, so that it calls no method
    that a shadow field could hide. A tensor collection of another type
    counts as one.
    """
    # circular import: base imports this module
    from tensordict._lazy import LazyStackedTensorDict
    from tensordict._td import TensorDict
    from tensordict.base import TensorDictBase

    cls = type(value)
    if _is_tensorclass(cls):
        return cls._shadow or _holds_shadow_tensorclass(value._tensordict)
    if cls is TensorDict:
        return any(map(_holds_shadow_tensorclass, value._tensordict.values()))
    if isinstance(value, LazyStackedTensorDict):
        return any(map(_holds_shadow_tensorclass, value.tensordicts))
    return isinstance(value, TensorDictBase)


def _has_new_names(td, prefix: Path) -> bool:
    """Whether a memory-mapped TensorDict has dim names that its ``meta.json`` lacks.

    Names set after ``memmap()`` are not written to the directory, so a pack
    of it would lose them. The directory is still packed for a tree with a
    shadow tensorclass, whose fields can hide the methods read here, and for a
    key that a save with ``robust_key=False`` names another way.
    """
    if _holds_shadow_tensorclass(td):
        return False
    with open(prefix / "meta.json", "rb") as f:
        stored = json.loads(f.read()).get("_names")
    names = list(td.names) if td._has_names() else None
    # a key named "_names" keeps its entry there (a dict)
    if stored == names or isinstance(stored, dict):
        return False
    return all(
        _encode_key_for_filesystem(part) == part
        for key in td.keys(include_nested=True)
        for part in ((key,) if isinstance(key, str) else key)
    )


def _save_as_archive(
    td,
    archive_path: str | Path,
    *,
    num_threads: int = 0,
    compression: str | int | None = None,
    copy_existing: bool = False,
    share_non_tensor: bool = False,
    existsok: bool = True,
    robust_key: bool | None = True,
) -> Path:
    """Writes ``td`` to a single-file memmap archive.

    If ``td`` is already memory-mapped on disk, its directory is packed
    directly, unless it is a tensorclass that holds no shadow tensorclass,
    whose directory lacks the class, or it has dim names that its directory
    lacks. Otherwise the tensordict is written
    through a metadata-only staging directory next to ``archive_path`` (see
    :func:`_write_archive_from_td`): tensor bytes are streamed from memory
    into the zip in a single pass.
    """
    archive_path = Path(archive_path)
    _check_archive_target(archive_path, existsok)
    saved_prefix = getattr(td, "_memmap_prefix", None)
    is_memmap = td.is_memmap
    # A field named ``is_memmap`` of a shadow tensorclass hides the method
    # (#3693): ask its tensordict. As in _td_method, only for a tensorclass of
    # its own.
    hidden = not callable(is_memmap) and "_is_tensorclass" in vars(type(td))
    if hidden:
        is_memmap = td._tensordict.is_memmap
    if (
        is_memmap()
        and isinstance(saved_prefix, Path)
        and (saved_prefix / "meta.json").exists()
    ):
        # The prefix of a memory-mapped tensorclass is the ``_tensordict``
        # subdirectory of its save: packing it leaves out the ``meta.json``
        # that records the class, one level up, so the object is written
        # instead. A tree with a shadow tensorclass is still packed: its fields
        # can hide the methods that the writer calls. The exception is a shadow
        # tensorclass whose field hides ``is_memmap``, which is written (#3693).
        if not hidden and (
            not _is_tensorclass(type(td)) or _holds_shadow_tensorclass(td)
        ):
            if not _has_new_names(td, saved_prefix):
                return pack_memmap(saved_prefix, archive_path, compression=compression)
        # Like the pack, copy the files of the leaves whatever
        # ``copy_existing`` says.
        copy_existing = True
    return _write_archive_from_td(
        td,
        archive_path,
        like=False,
        num_threads=num_threads,
        compression=compression,
        copy_existing=copy_existing,
        share_non_tensor=share_non_tensor,
        robust_key=robust_key,
    )


def _make_archive_like(
    td,
    archive_path: str | Path,
    *,
    num_threads: int = 0,
    copy_existing: bool = False,
    share_non_tensor: bool = False,
    existsok: bool = True,
    robust_key: bool | None = True,
) -> Path:
    """Preallocates a writable, zero-filled memmap archive shaped like ``td``."""
    archive_path = Path(archive_path)
    _check_archive_target(archive_path, existsok)
    return _write_archive_from_td(
        td,
        archive_path,
        like=True,
        num_threads=num_threads,
        copy_existing=copy_existing,
        share_non_tensor=share_non_tensor,
        robust_key=robust_key,
    )
