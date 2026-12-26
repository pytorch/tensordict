# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import mmap
import operator
import os
import re
import sys
import tempfile
from multiprocessing import reduction, util
from pathlib import Path
from typing import Any, overload, TYPE_CHECKING

import numpy as np
import torch
from tensordict._deprecation import deprecated
from tensordict._indexing import _expand_ellipsis, _INT, _NONE, _read_element, _SLICE
from tensordict.utils import (
    _maybe_correct_neg_dim,
    _shape,
    _zip_strict,
    IndexType,
)
from torch.compiler import is_compiling

if TYPE_CHECKING:
    from typing_extensions import Self
else:
    Self = Any

__all__ = ["MemoryMappedTensor"]


def _prepare_memmap_file(
    filename: Path | str, *, existsok: bool, reserve: bool = True
) -> None:
    """Validate a memmap path and atomically reserve it when needed."""
    if not reserve:
        if Path(filename).is_symlink():
            raise RuntimeError(
                f"Refusing to write memory-mapped tensor through symlink {filename}."
            )
        if not existsok and os.path.lexists(filename):
            raise RuntimeError(f"The file {filename} already exists.")
        return
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(os.fspath(filename), flags, 0o666)
    except FileExistsError:
        if Path(filename).is_symlink():
            raise RuntimeError(
                f"Refusing to write memory-mapped tensor through symlink {filename}."
            )
        if not existsok:
            raise RuntimeError(f"The file {filename} already exists.")
    except FileNotFoundError as err:
        raise RuntimeError(f"{err.strerror}: {filename}") from err
    else:
        os.close(fd)


def _index_elements(index, ndim: int) -> list:
    """Read an index that makes a view of a tensor with ``ndim`` dims.

    Returns its elements: ints as ints, and the Ellipsis and the dims that the
    index leaves out as ``slice(None)``. Raises a ``ValueError`` for an index
    that makes a copy.
    """
    if isinstance(index, list) and any(
        element is None
        or element is Ellipsis
        or isinstance(element, (slice, torch.Tensor))
        for element in index
    ):
        # torch reads such a list as a tuple (deprecated)
        index = tuple(index)
    elif not isinstance(index, tuple):
        index = (index,)
    elements = []
    for element in _expand_ellipsis(index, ndim):
        kind, _, element = _read_element(element)
        if kind == _INT:
            element = operator.index(element)
        elif kind not in (_SLICE, _NONE):
            raise ValueError(f"The index {element!r} makes a copy, not a view.")
        elements.append(element)
    return elements + [slice(None)] * (ndim - sum(e is not None for e in elements))


def _compose_index(shape, first, second) -> tuple:
    """Return one index that selects ``t[first][second]`` from a tensor ``t``.

    ``first`` and ``second`` are indices that make views (ints, slices, None and
    Ellipsis). ``shape`` is the shape of ``t``, or its nested shapes if ``t`` is
    a nested tensor. Raises a ``ValueError`` if no index selects that view.
    """
    nested = isinstance(shape, torch.Tensor)
    # the sizes of the dims of t, None for those of a nested tensor
    sizes = [None] * (shape.shape[1] + 1) if nested else list(shape)
    # t[first], as one entry per element of first: an int selects a dim of t, a
    # range keeps part of one, slice(None) keeps one of unknown size, and None
    # adds a dim of size 1
    view = []
    dim = 0
    for element in _index_elements(first, len(sizes)):
        if element is None:
            view.append(None)
            continue
        if isinstance(element, int):
            view.append(element)
            if nested and dim == 0:
                # the other dims have the sizes of the tensor that it selects
                sizes[1:] = shape[element].tolist()
        elif sizes[dim] is not None:
            view.append(range(sizes[dim])[element])
        elif element == slice(None):
            view.append(element)
        else:
            raise ValueError("Torch slices no dim of a nested tensor.")
        dim += 1
    # t[first][second], in the same form
    out = []
    pos = 0
    n_dims = sum(not isinstance(entry, int) for entry in view)
    for element in _index_elements(second, n_dims):
        # the ints go first: nested tensors take no None at dim 0
        while pos < len(view) and isinstance(view[pos], int):
            out.append(view[pos])
            pos += 1
        if element is None:
            out.append(None)
            continue
        entry = view[pos]
        pos += 1
        if isinstance(entry, range):
            out.append(entry[element])
        elif entry is not None:
            out.append(element)
        elif isinstance(element, slice):
            # a dim that None added, which an int removes
            if not range(1)[element]:
                raise ValueError(
                    "No index selects a view that slices a dim that None added "
                    "to length 0."
                )
            out.append(None)
    out.extend(view[pos:])
    index = [
        slice(entry.start, entry.stop, entry.step)
        if isinstance(entry, range)
        else entry
        for entry in out
    ]
    if nested and index[0] == slice(None):
        # nested tensors take an Ellipsis, but no slice, for the dims they keep
        end = next((i for i, entry in enumerate(index) if entry != slice(None)), None)
        index[:end] = [Ellipsis]
    return tuple(index)


def _nested_shape(shape):
    """Returns ``shape``, the shapes of the elements of a nested tensor, in a form that torch can take.

    Without rows, torch crashes (pytorch/pytorch#210755), unless there are no
    columns either: it then returns early.
    """
    size = shape.shape
    if len(size) < 2 or size[0] or not size[1]:
        return shape
    return shape.new_zeros(0, 0)


def _raise_if_jagged(tensor: torch.Tensor, key: str | None = None) -> None:
    """Raise a clear error for a jagged nested tensor, which memmap cannot store."""
    if tensor.is_nested and tensor.layout == torch.jagged:
        where = "" if key is None else f" (key {key!r})"
        raise NotImplementedError(
            f"memmap does not support nested tensors with the torch.jagged layout{where}. "
            "Convert it to the torch.strided layout first, for example with "
            "LazyStackedTensorDict.densify(layout=torch.strided), or with "
            "torch.nested.nested_tensor(list(tensor.unbind()), layout=torch.strided) "
            "for a tensor that is already jagged."
        )


def _is_view(tensor: torch.Tensor) -> bool:
    """Returns whether the storage of ``tensor`` does not start with its values in order, as for ``mmap[1:]``."""
    return bool(tensor.storage_offset()) or not tensor.is_contiguous()


class MemoryMappedTensor(torch.Tensor):
    """A CPU tensor whose storage is a file on disk, or anonymous shared memory when no filename is given.

    Use it to share a tensor between processes, or to work with data that is
    larger than RAM: the operating system reads from the file only the pages
    that you access. When a MemoryMappedTensor is sent through a
    multiprocessing queue or an RPC call, only its file or shared-memory
    reference is sent, not the data. :meth:`~tensordict.TensorDictBase.memmap`
    turns every leaf of a tensordict into a MemoryMappedTensor. See
    :ref:`saving` and :ref:`data-loading`.

    Build one with a class method rather than with the constructor:

    - :meth:`from_tensor` copies a tensor;
    - :meth:`empty`, :meth:`zeros`, :meth:`ones` and :meth:`full` make a new
      tensor of a given shape, and :meth:`empty_like`, :meth:`zeros_like`,
      :meth:`ones_like` and :meth:`full_like` one with the shape and dtype of
      another tensor;
    - :meth:`from_filename` maps an existing file, and :meth:`from_storage`
      wraps an existing storage.

    The methods that write new data take a ``filename``: with one, the data
    is in that file; without one, it is in anonymous shared memory, and
    :attr:`filename` raises an error. Indexing a MemoryMappedTensor, :meth:`unbind`,
    :meth:`chunk` and :meth:`split` give MemoryMappedTensors on the same
    storage. Other operations (``x + 1``, for example) give a regular
    :class:`torch.Tensor`.

    A MemoryMappedTensor has these constraints:

    - It must be on CPU, and it cannot require gradients.
    - With RPC, every node must have read access to the file path. If it
      does not, the result of sending the tensor is undefined.

    .. warning::
        A caller that supplies ``filename`` must control its parent directory.
        Existing symbolic links are rejected, but path-based memory mapping
        cannot prevent another process with directory write access from
        replacing a path after it has been validated.

    The ``handler`` argument is internal.

    Args:
        source (torch.Tensor, torch.TypedStorage, torch.UntypedStorage or str):
            the data. A str is the name of an existing file, mapped as
            :meth:`from_filename` does with ``dtype``, ``shape`` and
            ``index``. With ``filename``, the tensor is copied to that file,
            as :meth:`from_tensor` does. A storage is passed to
            :meth:`from_storage` with the other arguments. A tensor without
            ``filename`` is wrapped as it is: the result shares its memory but
            has no file or shared-memory handle, so it cannot be pickled.

    Keyword Args:
        dtype (torch.dtype, optional): with a str ``source``, the dtype of
            the data in the file (required). With a storage, the dtype of the
            tensor, as in :meth:`from_storage`. Not accepted with the
            ``filename`` keyword. Defaults to ``None``.
        shape (torch.Size, optional): the shape of the result, as in
            :meth:`from_filename`, :meth:`from_tensor` or :meth:`from_storage`;
            required with a str ``source``. Ignored for a tensor without
            ``filename``. Defaults to ``None``, which keeps the shape of
            ``source``.
        index (index, optional): an index applied to the result, as in
            ``tensor[index]``. With a str or storage ``source``, ``shape`` is
            the shape of the data before ``index`` is applied. Defaults to
            ``None``.
        device (torch.device, str or int, optional): ``None`` or ``"cpu"``;
            another device raises a ``ValueError``. Defaults to ``None``.
        filename (str or Path, optional): the file to copy ``source`` to.
            Defaults to ``None``.

    Examples:
        >>> import os
        >>> import tempfile
        >>> import torch
        >>> from tensordict import MemoryMappedTensor
        >>> with tempfile.TemporaryDirectory() as tmpdir:
        ...     filename = os.path.join(tmpdir, "x.memmap")
        ...     x = MemoryMappedTensor.from_tensor(torch.arange(4.0), filename=filename)
        ...     x[0] = 10.0  # writes to the file
        ...     print(MemoryMappedTensor.from_filename(filename, dtype=torch.float32, shape=(4,)))
        MemoryMappedTensor([10.,  1.,  2.,  3.])

        Without a filename, the data is in anonymous shared memory:

        >>> z = MemoryMappedTensor.zeros(2, 3)
        >>> z.shape, z.dtype
        (torch.Size([2, 3]), torch.float32)
        >>> type(z[0]).__name__, type(z + 1).__name__
        ('MemoryMappedTensor', 'Tensor')
    """

    _filename: str | Path = None
    _handler: _FileHandler = None
    _mode: str | None = None
    _index: Any
    # the indices that made this tensor from the one that its file or handler
    # holds, as nested pairs: (the chain of the parent, the last index)
    _index_chain: tuple = ()
    _parent_shape: torch.Size

    def __new__(
        cls,
        source,
        *,
        dtype=None,
        shape=None,
        index=None,
        device=None,
        handler=None,
        filename=None,
    ):
        if device is not None and torch.device(device).type != "cpu":
            raise ValueError(f"{cls} device must be cpu!")
        if isinstance(source, str):
            if filename is not None:
                raise TypeError("Duplicated filename argument.")
            if dtype is None or shape is None:
                raise TypeError("dtype and shape are required to map a file.")
            return cls.from_filename(source, dtype, shape, index)
        if filename is not None:
            if dtype is not None:
                raise TypeError("Cannot pass new dtype if source is provided.")
            result = cls.from_tensor(
                torch.as_tensor(source),
                filename=filename,
                shape=shape,
            )
            if index is not None:
                return result[index]
            return result
        elif isinstance(source, torch.StorageBase):
            return cls.from_storage(
                source,
                dtype=dtype,
                shape=shape,
                index=index,
                device=device,
                handler=handler,
                filename=filename,
            )
        elif handler is not None:
            return cls._from_handler(
                handler,
                dtype,
                shape,
                index,
            )
        result = super().__new__(cls, source)
        if index is not None:
            return result[index]
        return result

    def __init__(
        self,
        source,
        *,
        handler=None,
        dtype=None,
        shape=None,
        index=None,
        device=None,
        filename=None,
    ): ...

    __torch_function__ = torch._C._disabled_torch_function_impl

    @classmethod
    def from_tensor(
        cls,
        input,
        *,
        filename: Path | str = None,
        existsok: bool = False,
        copy_existing: bool = False,
        copy_data: bool = True,
        shape: torch.Size | None = None,
    ):
        """Returns a MemoryMappedTensor with a copy of the content of ``input``.

        If ``input`` is a MemoryMappedTensor, it is returned unchanged in two
        cases: ``filename`` is ``None`` and ``input`` has no file, or
        ``filename`` is the file of ``input`` (and ``input`` was not opened
        with ``mode="r"``). A file-backed ``input`` with ``filename=None`` is
        copied to anonymous shared memory. In all other cases, a new
        :class:`MemoryMappedTensor` is produced.

        Args:
            input (torch.Tensor): the tensor to copy. A nested tensor must
                have the ``torch.strided`` layout.

        Keyword Args:
            filename (str or Path, optional): the file to write the data to.
                Defaults to ``None``, which keeps the data in anonymous shared
                memory.
            existsok (bool, optional): if ``True``, an existing file at
                ``filename`` is overwritten. If ``False``, it raises an error.
                Defaults to ``False``.
            copy_existing (bool, optional): if ``True``, a MemoryMappedTensor
                with a file can be copied to another file. If ``False``, this
                raises an error, so that data is not duplicated on disk by
                mistake. Defaults to ``False``.
            copy_data (bool, optional): if ``False``, the result has the
                shape and dtype of ``input`` but its content is not written.
                Defaults to ``True``.
            shape (torch.Size or torch.Tensor, optional): the shape of the
                result, when it differs from that of ``input``; ``input`` is
                broadcast to it. For a nested tensor, a tensor with the shape
                of each element, one per row. Defaults to ``None``, which keeps
                the shape of ``input``.

        Returns:
            A MemoryMappedTensor, which is ``input`` itself in the two cases
            above.

        Raises:
            RuntimeError: if ``input`` requires gradients, if ``input`` has
                a file, ``filename`` is another file and ``copy_existing`` is
                ``False``, if ``filename`` is the file of ``input`` but does
                not start with its values, as for ``mmap[1:]``, or if
                ``filename`` exists and ``existsok`` is ``False``.
            TypeError: if ``input`` is a NumPy array.

        Examples:
            >>> import os
            >>> import tempfile
            >>> import torch
            >>> from tensordict import MemoryMappedTensor
            >>> with tempfile.TemporaryDirectory() as tmpdir:
            ...     filename = os.path.join(tmpdir, "tensor.memmap")
            ...     mmap = MemoryMappedTensor.from_tensor(torch.arange(3.0), filename=filename)
            ...     print(mmap)
            ...     print(MemoryMappedTensor.from_tensor(mmap, filename=filename) is mmap)
            MemoryMappedTensor([0., 1., 2.])
            True
        """
        if isinstance(input, MemoryMappedTensor):
            if (filename is None and input._filename is None) or (
                input._filename is not None
                and filename is not None
                and Path(filename).absolute() == Path(input.filename).absolute()
                # a copy-on-write mapping can hold writes that its file lacks
                and input._mode != "r"
            ):
                # either location was not specified, or memmap is already in the
                # correct location, so just return the MemmapTensor unmodified
                if filename is not None and copy_data:
                    if _is_view(input) and input.numel():  # #3431
                        raise RuntimeError(
                            "Cannot save a view of a memory-mapped tensor, such as "
                            f"mmap[1:], over its own file ({filename}): the file would "
                            "load with other values. Save it to another directory with "
                            "copy_existing=True. Or save a copy, for example "
                            "td[1:].clone().memmap(path), which also changes the "
                            "tensordicts that read this file."
                        )
                return input
            elif not copy_existing and (
                input._filename is not None
                and filename is not None
                and Path(filename).absolute() != Path(input.filename).absolute()
            ):
                raise RuntimeError(
                    f"A filename was provided but the tensor already has a file associated "
                    f"({input.filename}). "
                    f"To copy the tensor onto the new location, pass copy_existing=True."
                )
        elif isinstance(input, np.ndarray):
            raise TypeError(
                "Convert input to torch.Tensor before calling MemoryMappedTensor.from_tensor."
            )
        if input.requires_grad:
            raise RuntimeError(
                "MemoryMappedTensor.from_tensor is incompatible with tensor.requires_grad."
            )
        _raise_if_jagged(input)
        if input.is_nested and copy_data:
            # the storage is copied as it is, so it must hold the values in order
            input = input.contiguous()
        if shape is None:
            shape = _shape(input, nested_shape=True)
        if isinstance(shape, torch.Tensor):
            shape = _nested_shape(shape)
            shape_numel = shape.prod(-1).sum()
            if copy_data and not shape_numel and input.numel():
                raise RuntimeError(
                    f"shape has no values, but the input has {input.numel()}."
                )
        elif isinstance(shape, torch.Size):
            shape_numel = shape.numel()
        else:
            shape_numel = torch.Size(shape).numel()
        if input.is_quantized and shape_numel:
            # torch cannot map a quantized dtype: torch.frombuffer ends the
            # process on a view of the result, and torch.from_file raises for
            # the QuantizedCPU backend (#3759). A quantized tensor with no
            # elements keeps the error of the empty mapping.
            raise NotImplementedError(
                "MemoryMappedTensor.from_tensor does not support a quantized "
                f"tensor (got {input.dtype}). Map its integer data instead, "
                "with input.int_repr(), and re-quantize from the mapped data."
            )
        if filename is None:
            if isinstance(shape, torch.Tensor):
                # mmap cannot map 0 bytes: without values, map one element
                handler = _FileHandler(input.dtype.itemsize * (shape_numel or 1))
                offsets_strides = torch._nested_compute_contiguous_strides_offsets(
                    shape
                )
                result = torch.frombuffer(memoryview(handler.buffer), dtype=input.dtype)
                if copy_data and shape_numel:
                    result.untyped_storage().copy_(input.untyped_storage())
                result = torch._nested_view_from_buffer(
                    result,
                    shape,
                    *offsets_strides,
                )
            else:
                # torch.frombuffer crashes on a quantized dtype of 1 element
                if shape_numel or input.is_quantized:
                    handler = _FileHandler(input.dtype.itemsize * shape_numel)
                    result = torch.frombuffer(
                        memoryview(handler.buffer), dtype=input.dtype
                    )
                else:
                    # mmap cannot map 0 bytes: a tensor with no elements maps one
                    # element and views none of it
                    handler = _FileHandler(input.dtype.itemsize)
                    try:
                        result = torch.frombuffer(
                            memoryview(handler.buffer), dtype=input.dtype
                        )[:0]
                        if copy_data:
                            result.view(shape).copy_(input)
                        else:
                            result.view(shape)
                    except Exception:
                        # an invalid call raises what mapping 0 bytes raises
                        _FileHandler(0)
                        raise
                result = result.view(shape)
            result = cls(result)
        else:
            handler = None
            _prepare_memmap_file(filename, existsok=existsok, reserve=bool(shape_numel))
            result = torch.from_file(
                str(filename),
                shared=True,
                dtype=input.dtype,
                size=shape_numel,
                # needed when device ctx differs
                device=torch.device("cpu"),
            )
            if isinstance(shape, torch.Tensor):
                offsets_strides = torch._nested_compute_contiguous_strides_offsets(
                    shape
                )
                if copy_data and shape_numel:
                    result.untyped_storage().copy_(input.untyped_storage())
                result = torch._nested_view_from_buffer(
                    result,
                    shape,
                    *offsets_strides,
                )
            else:
                result = result.view(shape)
            result = cls(result)
        result._handler = handler
        result.filename = filename
        result._index = None
        result._parent_shape = shape
        if copy_data:
            if hasattr(input, "full_tensor"):
                # for DTensors, cheaper than importing DTensor every time
                input = input.full_tensor()
            if not result.is_nested:
                result.copy_(input)
        return result

    @classmethod
    def from_storage(
        cls,
        storage,
        *,
        shape: torch.Size | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        index: IndexType | None = None,
        filename: Path | str = None,
        handler: _handler = None,
    ):
        """Returns a MemoryMappedTensor that views an existing storage.

        The data is not copied: writes to the result change the storage. If
        the storage was mapped from a file (for example with
        :meth:`torch.UntypedStorage.from_file`), the result keeps that file
        and can be pickled; other storages give a tensor that cannot be
        pickled.

        Args:
            storage (torch.UntypedStorage or torch.TypedStorage): the storage
                to view.

        Keyword Args:
            shape (torch.Size or torch.Tensor, optional): the shape of the
                result. A tensor gives a nested tensor with one shape per
                row. Defaults to ``None``, which gives a 1-D tensor.
            dtype (torch.dtype, optional): the dtype to read the storage
                with. Defaults to ``None``, which reads an untyped storage as
                ``torch.int64`` and accepts a typed storage only if its dtype
                is the default dtype (:func:`torch.get_default_dtype`). Pass
                ``dtype`` to read another dtype.
            device (torch.device, str or int, optional): ``None`` or ``"cpu"``.
                Defaults to ``None``.
            index (index, optional): an index applied to the result. Defaults
                to ``None``.
            filename (str or Path, optional): the file of the storage, if it
                has one and does not record it. Defaults to ``None``.
            handler: internal.

        Raises:
            RuntimeError: if the storage has a file and ``filename`` names
                another one.

        Examples:
            >>> import os
            >>> import tempfile
            >>> import torch
            >>> from tensordict import MemoryMappedTensor
            >>> with tempfile.TemporaryDirectory() as tmpdir:
            ...     filename = os.path.join(tmpdir, "x.memmap")
            ...     _ = MemoryMappedTensor.from_tensor(torch.arange(6.0), filename=filename)
            ...     storage = torch.UntypedStorage.from_file(filename, shared=True, nbytes=24)
            ...     x = MemoryMappedTensor.from_storage(storage, dtype=torch.float32, shape=(2, 3))
            ...     print(x, x.filename == filename)
            MemoryMappedTensor([[0., 1., 2.],
                                [3., 4., 5.]]) True
        """
        if getattr(storage, "filename", None) is not None:
            if filename is None:
                filename = storage.filename
            elif str(storage.filename) != str(filename):
                raise RuntimeError(
                    "Providing a storage with an associated filename that differs from the filename argument is not permitted unless filename=None. "
                    f"Got filename={str(filename)}, storage.filename={str(storage.filename)}"
                )
        tensor = torch.tensor(storage, dtype=dtype, device=device)
        if shape is not None:
            if isinstance(shape, torch.Tensor):
                shape = _nested_shape(shape)
                offsets_strides = torch._nested_compute_contiguous_strides_offsets(
                    shape
                )
                tensor = torch._nested_view_from_buffer(
                    tensor,
                    shape,
                    *offsets_strides,
                )
            else:
                tensor = tensor.view(shape)

        tensor = cls(tensor)
        if filename is not None:
            tensor.filename = filename
        elif handler is not None:
            tensor._handler = handler
        if getattr(storage, "filename", None) is not None:
            # Pickling reads these to map the file again, as for from_tensor.
            # Other storages have no file to map, even when a filename is
            # given, so they still cannot be pickled.
            tensor._index = None
            tensor._parent_shape = (
                shape if isinstance(shape, torch.Tensor) else tensor.shape
            )
        if index is not None:
            return tensor[index]
        return tensor

    @property
    def filename(self):
        """The absolute path of the file that holds the data.

        Raises a ``RuntimeError`` if the data is in anonymous shared memory.
        """
        filename = self._filename
        if filename is None:
            raise RuntimeError("The MemoryMappedTensor has no file associated.")
        return filename

    @filename.setter
    def filename(self, value):
        if value is None and self._filename is None:
            return
        value = str(Path(value).absolute())
        if self._filename is not None and value != self._filename:
            raise RuntimeError(
                "the MemoryMappedTensor has already a filename associated."
            )
        self._filename = value

    @classmethod
    def empty_like(cls, input, *, filename=None):
        """Returns an uninitialized MemoryMappedTensor with the shape and dtype of ``input``.

        Args:
            input (torch.Tensor): the tensor whose shape and dtype the result
                takes.

        Keyword Args:
            filename (str or Path, optional): the file to write the data to.
                It must not exist. Defaults to ``None``, which keeps the data
                in anonymous shared memory.

        Examples:
            >>> import torch
            >>> from tensordict import MemoryMappedTensor
            >>> x = MemoryMappedTensor.empty_like(torch.zeros(2, 3, dtype=torch.int64))
            >>> x.shape, x.dtype
            (torch.Size([2, 3]), torch.int64)
        """
        return cls.from_tensor(
            torch.zeros((), dtype=input.dtype, device=input.device).expand_as(input),
            filename=filename,
            copy_data=False,
        )

    @classmethod
    def full_like(cls, input, fill_value, *, filename=None):
        """Returns a MemoryMappedTensor filled with ``fill_value``, with the shape and dtype of ``input``.

        Args:
            input (torch.Tensor): the tensor whose shape and dtype the result
                takes.
            fill_value (number or bool): the value of every element.

        Keyword Args:
            filename (str or Path, optional): the file to write the data to.
                It must not exist. Defaults to ``None``, which keeps the data
                in anonymous shared memory.

        Examples:
            >>> import torch
            >>> from tensordict import MemoryMappedTensor
            >>> MemoryMappedTensor.full_like(torch.zeros(3, dtype=torch.int64), 7)
            MemoryMappedTensor([7, 7, 7])
        """
        return cls.from_tensor(
            torch.zeros((), dtype=input.dtype, device=input.device).expand_as(input),
            filename=filename,
            copy_data=False,
        ).fill_(fill_value)

    @classmethod
    def zeros_like(cls, input, *, filename=None):
        """Returns a MemoryMappedTensor filled with zeros, with the shape and dtype of ``input``.

        Args:
            input (torch.Tensor): the tensor whose shape and dtype the result
                takes.

        Keyword Args:
            filename (str or Path, optional): the file to write the data to.
                It must not exist. Defaults to ``None``, which keeps the data
                in anonymous shared memory.

        Examples:
            >>> import torch
            >>> from tensordict import MemoryMappedTensor
            >>> MemoryMappedTensor.zeros_like(torch.ones(3))
            MemoryMappedTensor([0., 0., 0.])
        """
        return cls.from_tensor(
            torch.zeros((), dtype=input.dtype, device=input.device).expand_as(input),
            filename=filename,
            copy_data=False,
        ).fill_(0.0)

    @classmethod
    def ones_like(cls, input, *, filename=None):
        """Returns a MemoryMappedTensor filled with ones, with the shape and dtype of ``input``.

        Args:
            input (torch.Tensor): the tensor whose shape and dtype the result
                takes.

        Keyword Args:
            filename (str or Path, optional): the file to write the data to.
                It must not exist. Defaults to ``None``, which keeps the data
                in anonymous shared memory.

        Examples:
            >>> import torch
            >>> from tensordict import MemoryMappedTensor
            >>> MemoryMappedTensor.ones_like(torch.zeros(3))
            MemoryMappedTensor([1., 1., 1.])
        """
        return cls.from_tensor(
            torch.ones((), dtype=input.dtype, device=input.device).expand_as(input),
            filename=filename,
            copy_data=False,
        ).fill_(1.0)

    @classmethod
    @overload
    def ones(
        cls, *size, dtype=None, device=None, filename=None, existsok: bool = False
    ): ...

    @classmethod
    @overload
    def ones(
        cls, shape, *, dtype=None, device=None, filename=None, existsok: bool = False
    ): ...

    @classmethod
    def ones(cls, *args, **kwargs):
        """Returns a MemoryMappedTensor of the given shape filled with ones.

        Args:
            *size (int, sequence of int, torch.Size or torch.Tensor): the
                shape, as ints (``2, 3``) or as one sequence (``(2, 3)``). It
                can also be passed as the ``shape`` keyword. A 2-D tensor gives
                a nested tensor, with the shape of each element in one row.

        Keyword Args:
            dtype (torch.dtype, optional): the dtype of the tensor. Defaults to
                ``None``, which uses the default dtype
                (:func:`torch.get_default_dtype`).
            device (torch.device, str or int, optional): ``None`` or
                ``"cpu"``; another device raises a ``RuntimeError``. Defaults
                to ``None``.
            filename (str or Path, optional): the file to write the data to.
                Defaults to ``None``, which keeps the data in anonymous shared
                memory.
            existsok (bool, optional): if ``True``, an existing file at
                ``filename`` is overwritten. If ``False``, it raises a
                ``RuntimeError``. Defaults to ``False``.

        Examples:
            >>> from tensordict import MemoryMappedTensor
            >>> MemoryMappedTensor.ones(2, 3)
            MemoryMappedTensor([[1., 1., 1.],
                                [1., 1., 1.]])
        """
        shape, device, dtype, _, filename = _proc_args_const(*args, **kwargs)
        existsok = kwargs.pop("existsok", False)
        if device is not None:
            device = torch.device(device)
            if device.type != "cpu":
                raise RuntimeError("Only CPU tensors are supported.")
        result = torch.ones((), dtype=dtype, device=device)
        if isinstance(shape, torch.Tensor):
            return cls.empty(
                shape,
                device=device,
                dtype=dtype,
                filename=filename,
                existsok=existsok,
            ).fill_(1)
        if shape:
            if isinstance(shape[0], (list, tuple)) and len(shape) == 1:
                shape = torch.Size(shape[0])
            else:
                shape = torch.Size(shape)
            result = result.expand(shape)
        return cls.from_tensor(
            result,
            filename=filename,
            existsok=existsok,
        )

    @classmethod
    @overload
    def zeros(
        cls, *size, dtype=None, device=None, filename=None, existsok: bool = False
    ): ...

    @classmethod
    @overload
    def zeros(
        cls, shape, *, dtype=None, device=None, filename=None, existsok: bool = False
    ): ...

    @classmethod
    def zeros(cls, *args, **kwargs):
        """Returns a MemoryMappedTensor of the given shape filled with zeros.

        Args:
            *size (int, sequence of int, torch.Size or torch.Tensor): the
                shape, as ints (``2, 3``) or as one sequence (``(2, 3)``). It
                can also be passed as the ``shape`` keyword. A 2-D tensor gives
                a nested tensor, with the shape of each element in one row.

        Keyword Args:
            dtype (torch.dtype, optional): the dtype of the tensor. Defaults to
                ``None``, which uses the default dtype
                (:func:`torch.get_default_dtype`).
            device (torch.device, str or int, optional): ``None`` or
                ``"cpu"``; another device raises a ``RuntimeError``. Defaults
                to ``None``.
            filename (str or Path, optional): the file to write the data to.
                Defaults to ``None``, which keeps the data in anonymous shared
                memory.
            existsok (bool, optional): if ``True``, an existing file at
                ``filename`` is overwritten. If ``False``, it raises a
                ``RuntimeError``. Defaults to ``False``.

        Examples:
            >>> from tensordict import MemoryMappedTensor
            >>> MemoryMappedTensor.zeros(2, 3)
            MemoryMappedTensor([[0., 0., 0.],
                                [0., 0., 0.]])
        """
        shape, device, dtype, _, filename = _proc_args_const(*args, **kwargs)
        existsok = kwargs.pop("existsok", False)
        if device is not None:
            device = torch.device(device)
            if device.type != "cpu":
                raise RuntimeError("Only CPU tensors are supported.")
        if isinstance(shape, torch.Tensor):
            return cls.empty(
                shape,
                device=device,
                dtype=dtype,
                filename=filename,
                existsok=existsok,
            ).fill_(0)
        result = torch.zeros((), dtype=dtype, device=device)
        if shape:
            if isinstance(shape[0], (list, tuple)) and len(shape) == 1:
                shape = torch.Size(shape[0])
            else:
                shape = torch.Size(shape)
            result = result.expand(shape)
        result = cls.from_tensor(
            result,
            filename=filename,
            existsok=existsok,
        )
        return result

    @classmethod
    @overload
    def empty(
        cls, *size, dtype=None, device=None, filename=None, existsok: bool = False
    ): ...

    @classmethod
    @overload
    def empty(
        cls, shape, *, dtype=None, device=None, filename=None, existsok: bool = False
    ): ...

    @classmethod
    def empty(cls, *args, **kwargs):
        """Returns an uninitialized MemoryMappedTensor of the given shape.

        Args:
            *size (int, sequence of int, torch.Size or torch.Tensor): the
                shape, as ints (``2, 3``) or as one sequence (``(2, 3)``). It
                can also be passed as the ``shape`` keyword. A 2-D tensor gives
                a nested tensor, with the shape of each element in one row.

        Keyword Args:
            dtype (torch.dtype, optional): the dtype of the tensor. Defaults to
                ``None``, which uses the default dtype
                (:func:`torch.get_default_dtype`).
            device (torch.device, str or int, optional): ``None`` or
                ``"cpu"``; another device raises a ``RuntimeError``. Defaults
                to ``None``.
            filename (str or Path, optional): the file to write the data to.
                Defaults to ``None``, which keeps the data in anonymous shared
                memory.
            existsok (bool, optional): if ``True``, an existing file at
                ``filename`` is overwritten. If ``False``, it raises a
                ``RuntimeError``. Defaults to ``False``.

        Examples:
            >>> import os
            >>> import tempfile
            >>> import torch
            >>> from tensordict import MemoryMappedTensor
            >>> with tempfile.TemporaryDirectory() as tmpdir:
            ...     filename = os.path.join(tmpdir, "x.memmap")
            ...     x = MemoryMappedTensor.empty((2, 3), dtype=torch.int64, filename=filename)
            ...     print(x.shape, os.path.getsize(filename))
            torch.Size([2, 3]) 48
        """
        shape, device, dtype, _, filename = _proc_args_const(*args, **kwargs)
        if device is not None:
            device = torch.device(device)
            if device.type != "cpu":
                raise RuntimeError("Only CPU tensors are supported.")
        result = torch.zeros((), dtype=dtype, device=device)
        dtype = result.dtype
        if isinstance(shape, torch.Tensor):
            # nested tensor
            shape = _nested_shape(shape)
            shape_numel = shape.prod(-1).sum()
            existsok = kwargs.pop("existsok", False)

            if filename is None:
                handler = _FileHandler(dtype.itemsize * (shape_numel or 1))

                # buffer
                offsets_strides = torch._nested_compute_contiguous_strides_offsets(
                    shape
                )
                result = torch.frombuffer(memoryview(handler.buffer), dtype=dtype)
                result = torch._nested_view_from_buffer(
                    result,
                    shape,
                    *offsets_strides,
                )
                result = cls(result)
                result._handler = handler
                return result
            else:
                _prepare_memmap_file(
                    filename, existsok=existsok, reserve=bool(shape_numel)
                )
                result = torch.from_file(
                    str(filename),
                    shared=True,
                    dtype=dtype,
                    size=shape_numel,
                    # needed when device ctx differs
                    device=torch.device("cpu"),
                )
                offsets_strides = torch._nested_compute_contiguous_strides_offsets(
                    shape
                )
                result = torch._nested_view_from_buffer(
                    result,
                    shape,
                    *offsets_strides,
                )
                result = cls(result)
                result.filename = filename
                return result

        if shape:
            if isinstance(shape[0], (list, tuple)) and len(shape) == 1:
                shape = torch.Size(shape[0])
            else:
                shape = torch.Size(shape)
            result = result.expand(shape)
        result = cls.from_tensor(
            result,
            filename=filename,
            copy_data=False,
            existsok=kwargs.pop("existsok", False),
        )
        return result

    @classmethod
    @overload
    def full(
        cls,
        *size,
        fill_value,
        dtype=None,
        device=None,
        filename=None,
        existsok: bool = False,
    ): ...

    @classmethod
    @overload
    def full(
        cls,
        shape,
        *,
        fill_value,
        dtype=None,
        device=None,
        filename=None,
        existsok: bool = False,
    ): ...

    @classmethod
    def full(cls, *args, **kwargs):
        """Returns a MemoryMappedTensor of the given shape filled with ``fill_value``.

        Args:
            *size (int, sequence of int or torch.Size): the shape, as ints
                (``2, 3``) or as one sequence (``(2, 3)``). It can also be
                passed as the ``shape`` keyword.

        Keyword Args:
            fill_value (number or bool): the value of every element.
            dtype (torch.dtype, optional): the dtype of the tensor. Defaults to
                ``None``, which uses the default dtype
                (:func:`torch.get_default_dtype`).
            device (torch.device, str or int, optional): ``None`` or
                ``"cpu"``; another device raises a ``RuntimeError``. Defaults
                to ``None``.
            filename (str or Path, optional): the file to write the data to.
                Defaults to ``None``, which keeps the data in anonymous shared
                memory.
            existsok (bool, optional): if ``True``, an existing file at
                ``filename`` is overwritten. If ``False``, it raises a
                ``RuntimeError``. Defaults to ``False``.

        Examples:
            >>> import torch
            >>> from tensordict import MemoryMappedTensor
            >>> MemoryMappedTensor.full(3, fill_value=2, dtype=torch.int64)
            MemoryMappedTensor([2, 2, 2])
        """
        shape, device, dtype, fill_value, filename = _proc_args_const(*args, **kwargs)
        if device is not None:
            device = torch.device(device)
            if device.type != "cpu":
                raise RuntimeError("Only CPU tensors are supported.")
        result = torch.zeros((), dtype=dtype, device=device).fill_(fill_value)
        if shape:
            if isinstance(shape[0], (list, tuple)) and len(shape) == 1:
                shape = torch.Size(shape[0])
            else:
                shape = torch.Size(shape)
            result = result.expand(shape)
        return cls.from_tensor(
            result, filename=filename, existsok=kwargs.pop("existsok", False)
        )

    @classmethod
    def from_filename(cls, filename, dtype, shape, index=None, mode: str | None = None):
        """Returns a MemoryMappedTensor that maps an existing file.

        The file holds raw data with no header, so the dtype and the shape
        must be given. :meth:`~tensordict.TensorDictBase.memmap` records them
        in the ``meta.json`` file of the directory it writes.

        Args:
            filename (str or Path): the path to the file.
            dtype (torch.dtype): the dtype of the data.
            shape (torch.Size, sequence of int or torch.Tensor): the shape of
                the tensor. A 2-D tensor gives a nested tensor, with the shape
                of each element in one row.
            index (index, optional): an index applied to the result, as in
                ``tensor[index]``. Defaults to ``None``.
            mode (str, optional): ``"r"`` maps the file copy-on-write:
                in-place writes stay in the memory of this process, and a
                pickled copy reads the file, without them. ``"r+"`` maps it
                shared: in-place writes reach the file, and a
                :class:`PermissionError` is raised if the file is not
                writable. Defaults to ``None``, which maps the file shared if
                it is writable and copy-on-write otherwise.

        Raises:
            ValueError: if ``mode`` is not ``None``, ``"r"`` or ``"r+"``.
            PermissionError: if ``mode="r+"`` and the file is not writable.

        Examples:
            >>> import os
            >>> import tempfile
            >>> import torch
            >>> from tensordict import MemoryMappedTensor
            >>> with tempfile.TemporaryDirectory() as tmpdir:
            ...     filename = os.path.join(tmpdir, "x.memmap")
            ...     _ = MemoryMappedTensor.from_tensor(torch.arange(6), filename=filename)
            ...     x = MemoryMappedTensor.from_filename(filename, torch.int64, (2, 3), mode="r")
            ...     x[0, 0] = 100  # copy-on-write: the file is unchanged
            ...     print(MemoryMappedTensor.from_filename(filename, torch.int64, (2, 3)))
            MemoryMappedTensor([[0, 1, 2],
                                [3, 4, 5]])
        """
        return cls._map_file(filename, dtype, shape, index, mode)

    @classmethod
    def _map_file(cls, filename, dtype, shape, index=None, mode=None, *, size=None):
        """Maps a file for :meth:`from_filename`, which documents the arguments.

        ``size`` is the size of the file in bytes, where the caller knows it. A
        shared mapping would fill a file that is too short with zeros (#3597):
        with ``size``, such a file raises the error that a read-only file
        raises, and stays as it is.
        """
        if mode not in (None, "r", "r+"):
            raise ValueError(f"mode must be 'r', 'r+' or None, got {mode!r}.")
        writable = mode != "r" and _is_writable(filename)
        if mode == "r+" and not writable:
            raise PermissionError(
                f"Cannot open {filename} with mode='r+': the file is not writable."
            )

        nested = isinstance(shape, torch.Tensor)
        if nested:
            shape = _nested_shape(shape)
            # raises for an invalid shape, before the mapping changes the file
            strides_offsets = torch._nested_compute_contiguous_strides_offsets(shape)
            numel = int(shape.prod(-1).sum())
            if numel >= 2**31:
                raise RuntimeError(
                    f"A nested tensor with {numel} values cannot be memory-mapped: "
                    "torch computes the offsets of its rows in 32 bits."
                )
        else:
            shape = torch.Size(shape)
            numel = shape.numel()
        if writable and size is not None and size < numel * dtype.itemsize:
            raise RuntimeError(
                f"file <{filename}> size <{size}> is smaller than the required "
                f"mapping size <{numel * dtype.itemsize}>"
            )
        tensor = torch.from_file(
            str(filename),
            shared=writable,
            dtype=dtype,
            size=numel,
            # needed when device ctx differs
            device=torch.device("cpu"),
        )
        if nested:
            tensor = torch._nested_view_from_buffer(tensor, shape, *strides_offsets)
        else:
            tensor = tensor.view(shape)

        if index is not None:
            tensor = tensor[index]
        out = cls(tensor)
        out.filename = filename
        out._handler = None
        out._mode = mode
        out._index = index
        out._index_chain = () if index is None else ((), index)
        out._parent_shape = shape
        return out

    @classmethod
    @deprecated("MemoryMappedTensor.from_handler()", removal="0.17")
    def from_handler(cls, handler, dtype, shape, index=None):
        """Rebuilds a MemoryMappedTensor from a shared-memory handler.

        .. deprecated:: 0.15
            This method will be removed in TensorDict 0.17. The handler is
            private, and the method has no replacement.

        Args:
            handler: the shared-memory handler of the data.
            dtype (torch.dtype): the dtype of the data.
            shape (torch.Size or torch.Tensor): the shape of the tensor, or
                a 2-D tensor with the shape of each element of a nested
                tensor.
            index (index, optional): an index applied to the result.
                Defaults to ``None``.

        """
        # Pickles made with TensorDict 0.14 and earlier call this method.
        return cls._from_handler(handler, dtype, shape, index)

    @classmethod
    def _from_handler(cls, handler, dtype, shape, index=None):
        out = torch.frombuffer(memoryview(handler.buffer), dtype=dtype)
        if isinstance(shape, torch.Tensor):
            shape = _nested_shape(shape)
            offsets_strides = torch._nested_compute_contiguous_strides_offsets(shape)
            out = torch._nested_view_from_buffer(
                out,
                shape,
                *offsets_strides,
            )
        else:
            shape = torch.Size(shape)
            if 0 in shape and out.numel() == 1:
                # the handler of a tensor with no elements maps one element
                try:
                    empty = torch.reshape(out[:0], shape)
                    if index is not None:
                        empty[index]
                    out = out[:0]
                except Exception:
                    # an invalid shape or index raises as one element does
                    pass
            out = torch.reshape(out, shape)

        if index is not None:
            out = out[index]
        out = cls(out)
        out.filename = None
        out._handler = handler
        out._index = index
        out._index_chain = () if index is None else ((), index)
        out._parent_shape = shape
        return out

    def __setstate__(self, state):
        if "filename" in state:
            self.__dict__ = type(self).from_filename(**state).__dict__
        else:
            self.__dict__ = type(self)._from_handler(**state).__dict__

    def __getstate__(self):
        if getattr(self, "_handler", None) is not None:
            shape, index = self._pickle_args()
            return {
                "handler": self._handler,
                "dtype": self.dtype,
                "shape": list(shape),
                "index": index,
            }
        elif getattr(self, "_filename", None) is not None:
            shape, index = self._pickle_args()
            return {
                "filename": self._filename,
                "dtype": self.dtype,
                "shape": shape,
                "index": index,
                "mode": self._mode,
            }
        else:
            raise RuntimeError("Could not find handler or filename.")

    def __reduce_ex__(self, protocol):
        return self.__reduce__()

    def __reduce__(self):
        if getattr(self, "_handler", None) is not None:
            return type(self)._from_handler, (
                self._handler,
                self.dtype,
                *self._pickle_args(),
            )
        elif getattr(self, "_filename", None) is not None:
            args = (self._filename, self.dtype, *self._pickle_args())
            if self._mode is not None:
                # Only when set, so that earlier versions can load other pickles.
                args += (self._mode,)
            return type(self).from_filename, args
        else:
            raise RuntimeError("Could not find handler or filename.")

    def _pickle_args(self):
        # The shape of the tensor that the file or handler holds, and one index
        # that selects this tensor from it, so that earlier versions can load
        # the pickle too
        if not self._index_chain:
            return self._parent_shape, None
        indices = []
        chain = self._index_chain
        while chain:
            chain, item = chain
            indices.append(item)
        index, *items = reversed(indices)
        if index is None:
            # from_filename and _from_handler read None as no index
            index = (None,)
        if not items:
            return self._parent_shape, index
        if not self.is_nested and not self.numel():
            # A view of a view with no elements has no memory to share, and
            # maybe no index selects it (if a slice empties a dim that None
            # added): pickle an empty tensor of its shape
            if self._handler is None:
                return self.shape, None
            # _from_handler views all the elements of the handler
            numel = self._handler.size // self.element_size()
            return torch.Size([numel]), torch.empty(self.shape, dtype=torch.long)
        try:
            for item in items:
                index = _compose_index(self._parent_shape, index, item)
        except (IndexError, TypeError, ValueError):
            # No index selects this view, for instance after an index that
            # copies: pickle the last index, as earlier versions did
            return self._parent_shape, self._index
        return self._parent_shape, index

    @property
    @deprecated("MemoryMappedTensor.index", removal="0.17")
    def index(self) -> Any:
        """The index of this tensor in the tensor that it was built from.

        .. deprecated:: 0.15
            This is internal to pickling and has no replacement. This
            property will be removed in TensorDict 0.17.
        """
        return self._index

    @property
    @deprecated("MemoryMappedTensor.parent_shape", removal="0.17")
    def parent_shape(self) -> torch.Size:
        """The shape of the tensor that this tensor was built from.

        .. deprecated:: 0.15
            This is internal to pickling and has no replacement. This
            property will be removed in TensorDict 0.17.
        """
        return self._parent_shape

    def __getitem__(self, item: IndexType) -> Self | torch.Tensor:
        try:
            out = super().__getitem__(item)
        except ValueError as err:
            if "is unbound" in str(err):
                raise ValueError(
                    "Using first class dimension indices with MemoryMappedTensor "
                    "isn't supported at the moment."
                ) from err
            raise
        try:
            out_storage = out.untyped_storage()
        except NotImplementedError as err:
            if re.search("Cannot access storage of BatchedTensorImpl", str(err)):
                raise ValueError(
                    "Using first class dimension indices with MemoryMappedTensor "
                    "isn't supported at the moment."
                ) from err
            raise
        if out_storage.data_ptr() == self.untyped_storage().data_ptr():
            out = self._index_wrap(out, item)
        return out

    def _index_wrap(self, tensor, item, check=False):
        if check:
            if tensor.untyped_storage().data_ptr() == self.untyped_storage().data_ptr():
                return self._index_wrap(tensor, item)
            return tensor
        tensor = MemoryMappedTensor(tensor)
        tensor._handler = getattr(self, "_handler", None)
        filename = getattr(self, "_filename", None)
        if filename is not None:
            # Already what the filename setter stores: skip its pathlib call
            tensor._filename = filename
        tensor._mode = self._mode
        tensor._index = item
        tensor._index_chain = (self._index_chain, item)
        tensor._parent_shape = getattr(self, "_parent_shape", None)
        return tensor

    def unbind(self, dim):
        """Removes a dimension and returns the slices along it, as :meth:`torch.Tensor.unbind` does.

        The slices are MemoryMappedTensors on the same storage, so they keep
        the file and can be pickled. Under :func:`torch.compile`, they are
        regular tensors. Unlike :meth:`torch.Tensor.unbind`, ``dim`` has no
        default.
        """
        if is_compiling():
            # Dynamo cannot rebuild a MemoryMappedTensor or compare storage
            # pointers: here and in chunk and split, return plain tensors, as
            # compiled indexing does.
            return super().unbind(dim)
        out = super().unbind(dim)
        if dim < 0:
            dim = self.ndim + dim
        index_base = (slice(None),) * dim
        return tuple(
            self._index_wrap(_out, index_base + (i,)) for i, _out in enumerate(out)
        )

    def chunk(self, chunks, dim=0):
        """Splits the tensor into ``chunks`` views, as :meth:`torch.Tensor.chunk` does.

        The chunks are MemoryMappedTensors on the same storage, so they keep
        the file and can be pickled. Under :func:`torch.compile`, they are
        regular tensors.
        """
        if is_compiling():
            return super().chunk(chunks, dim)
        dim = _maybe_correct_neg_dim(dim, self.shape)
        out = super().chunk(chunks, dim)
        slices = []
        i = 0
        for chunk in out:
            slices.append(
                tuple(slice(None) for _ in range(dim))
                + (slice(i, i + chunk.shape[dim]),)
            )
            i += chunk.shape[dim]
        return tuple(
            self._index_wrap(chunk, _slice, check=True)
            for chunk, _slice in _zip_strict(out, slices)
        )

    def split(self, split_size, dim=0):
        """Splits the tensor into views of ``split_size``, as :meth:`torch.Tensor.split` does.

        The parts are MemoryMappedTensors on the same storage, so they keep
        the file and can be pickled. Under :func:`torch.compile`, they are
        regular tensors.
        """
        if is_compiling():
            return super().split(split_size, dim)
        dim = _maybe_correct_neg_dim(dim, self.shape)
        out = super().split(split_size, dim)
        slices = []
        i = 0
        for chunk in out:
            slices.append(
                tuple(slice(None) for _ in range(dim))
                + (slice(i, i + chunk.shape[dim]),)
            )
            i += chunk.shape[dim]
        return tuple(
            self._index_wrap(split, _slice, check=True)
            for split, _slice in _zip_strict(out, slices)
        )


#####################
# File handler
# borrowed from mp.heap

if sys.platform == "win32":
    import _winapi

    class _FileHandler:
        _rand = tempfile._RandomNameSequence()

        def __init__(self, size):
            self.size = size
            for _ in range(100):
                name = "pym-%d-%s" % (os.getpid(), next(self._rand))
                buf = mmap.mmap(-1, size, tagname=name)
                if _winapi.GetLastError() == 0:
                    break
                # We have reopened a preexisting mmap.
                buf.close()
            else:
                raise FileExistsError("Cannot find name for new mmap")
            self.name = name
            self.buffer = buf
            self._state = (self.size, self.name)

        def __getstate__(self):
            from multiprocessing.context import assert_spawning

            assert_spawning(self)
            return self._state

        def __setstate__(self, state):
            self.size, self.name = self._state = state
            # Reopen existing mmap
            self.buffer = mmap.mmap(-1, self.size, tagname=self.name)

else:

    class _FileHandler:
        if sys.platform == "linux":
            _dir_candidates = ["/dev/shm"]
        else:
            _dir_candidates = []

        def __init__(self, size, fd=-1):
            self.size = size
            self.fd = fd
            if fd == -1:
                self.fd, name = tempfile.mkstemp(
                    prefix="pym-%d-" % os.getpid(), dir=self._choose_dir(size)
                )
                os.unlink(name)
                util.Finalize(self, os.close, (self.fd,))
                os.ftruncate(self.fd, size)
            else:
                # A descriptor received from another process (_rebuild_handler)
                # belongs to this handler too. The buffer keeps its own
                # duplicate, so the mapping does not need this one.
                util.Finalize(self, os.close, (self.fd,))
            self.buffer = mmap.mmap(self.fd, self.size)

        def _choose_dir(self, size):
            # Choose a non-storage backed directory if possible,
            # to improve performance
            for d in self._dir_candidates:
                st = os.statvfs(d)
                if st.f_bavail * st.f_frsize >= size:  # enough free space?
                    return d
            return util.get_temp_dir()

    def _reduce_handler(handler):
        if handler.fd == -1:
            raise ValueError(
                "Handler is unpicklable because forking was enabled when it was created"
            )
        return _rebuild_handler, (handler.size, reduction.DupFd(handler.fd))

    def _rebuild_handler(size, dupfd):
        detached = dupfd.detach()
        return _FileHandler(size, detached)

    reduction.register(_FileHandler, _reduce_handler)


def _reduce_memmap(memmap_tensor):
    return memmap_tensor.__reduce__()


reduction.register(MemoryMappedTensor, _reduce_memmap)


def _proc_args_const(*args, **kwargs):
    if len(args) > 0:
        # then the first (or the N first) args are the shape
        if len(args) == 1 and isinstance(args[0], torch.Tensor):
            shape = args[0]
        elif len(args) == 1 and not isinstance(args[0], int):
            shape = torch.Size(args[0])
        else:
            shape = torch.Size(args)
    else:
        # we should have a "shape" keyword arg
        shape = kwargs.pop("shape", None)
        if shape is None:
            raise TypeError("Could not find the shape argument in the arguments.")
        if not isinstance(shape, torch.Tensor):
            shape = torch.Size(shape)
    return (
        shape,
        kwargs.pop("device", None),
        kwargs.pop("dtype", None),
        kwargs.pop("fill_value", None),
        kwargs.pop("filename", None),
    )


def _is_writable(file_path):
    file_path = str(file_path)
    if os.access(file_path, os.W_OK):
        return True
    # Assume that a missing file can be written in the directory
    return not os.path.exists(file_path)
