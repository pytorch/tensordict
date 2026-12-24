# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import hashlib
import math
import pickle
import warnings

import torch
from torch.utils._python_dispatch import is_traceable_wrapper_subclass


def _has_wrapper_subclass_vmap_fix():
    """Check if MetaConverter handles wrapper subclass storage correctly.

    pytorch/pytorch#176977 fixes a cross-device storage error when
    _make_wrapper_subclass tensors are used as non-batched vmap inputs
    inside torch.compile. Without this fix, the MetaConverter's storage
    memo incorrectly reuses placeholder storages from wrapper subclasses,
    leading to a "cuda:0 vs meta" device mismatch.

    The fix wraps the storage memo block with
    ``if not t.is_traceable_wrapper_subclass:`` before ``s = t.storage``.
    We detect this specific pattern in the source code.
    """
    try:
        import inspect
        import re

        from torch._subclasses.meta_utils import MetaConverter

        src = inspect.getsource(MetaConverter.meta_tensor)
        return bool(
            re.search(
                r"not\s+t\.is_traceable_wrapper_subclass.*\n\s+s = t\.storage", src
            )
        )
    except Exception:
        return False


_HAS_WRAPPER_SUBCLASS_FIX = _has_wrapper_subclass_vmap_fix()


def _cache_key_data(tensor: torch.Tensor):
    """Return the data that the AOTAutograd cache key of ``tensor`` hashes.

    Collects what torch's default key reads, so that a wrapper subclass
    payload keeps its inner tensors and metadata in the key. Mirrors
    ``AOTAutogradCachePickler._stable_hash_for_cache_value`` and
    ``_default_stable_hash_for_caching`` in
    ``torch/_functorch/_aot_autograd/autograd_cache.py``.
    """
    # Importing this module at the top would add a few tenths of a second to
    # ``import tensordict`` (about 3 s after a bare ``import torch``); the
    # AOTAutograd cache, the only caller, has imported it already.
    from torch._inductor.codecache import extract_tensor_metadata_for_cache_key

    if hasattr(tensor, "_stable_hash_for_caching"):
        return tensor._stable_hash_for_caching()
    if is_traceable_wrapper_subclass(tensor):
        inner_names, metadata = tensor.__tensor_flatten__()
        return (
            tensor.shape,
            tensor.requires_grad,
            metadata,
            [_cache_key_data(getattr(tensor, name)) for name in inner_names],
        )
    return extract_tensor_metadata_for_cache_key(tensor)


def _find_batch_size(value):
    """Returns the first batch size of an ``UnbatchedTensor`` in ``value``, also inside dicts, lists and tuples."""
    if isinstance(value, _UnbatchedTensorMixin):
        batch_size = getattr(value, "_batch_size", None)
        if batch_size is not None:
            return batch_size
    elif isinstance(value, dict):
        for item in value.values():
            batch_size = _find_batch_size(item)
            if batch_size is not None:
                return batch_size
    elif isinstance(value, (list, tuple)):
        for item in value:
            batch_size = _find_batch_size(item)
            if batch_size is not None:
                return batch_size
    return None


def _payloads(x, cls: type):
    """Returns ``x`` with the payload in place of each instance of ``cls``, also inside lists and tuples."""
    if isinstance(x, cls):
        return x._data
    if isinstance(x, (list, tuple)):
        return type(x)(_payloads(a, cls) for a in x)
    return x


def _unbatched_with_batch_size(tensor, batch_size):
    """Return an alias of the ``UnbatchedTensor`` ``tensor`` with ``batch_size``.

    Callers use this function rather than a method: Dynamo does not inline the
    methods of the wrapper subclass, so a method would set the batch size on
    the fake tensor, and Dynamo cannot read back a batch size such as
    ``s0 // 2`` from there. Dynamo inlines this function and records the write.
    """
    out = torch.ops.aten.alias.default(tensor)
    out.batch_size = batch_size
    return out


class _UnbatchedTensorMixin:
    """Shared Python protocol delegations for ``UnbatchedTensor`` variants."""

    def _base_tensor(self):
        raise NotImplementedError

    @property
    def batch_size(self) -> torch.Size:
        batch_size = getattr(self, "_batch_size", None)
        if batch_size is None:
            return torch.Size()
        return batch_size

    @batch_size.setter
    def batch_size(self, batch_size) -> None:
        self._batch_size = torch.Size(batch_size)

    def copy(self):
        # Alias the payload without converting to a plain Tensor, which Dynamo
        # cannot trace for the __torch_function__ fallback inside vmap.
        out = torch.ops.aten.alias.default(self)
        batch_size = getattr(self, "_batch_size", None)
        if batch_size is not None:
            out.batch_size = batch_size
        return out

    def _add_batch_dim(self, *, in_dim: int, vmap_level: int):
        batch_size = list(self.batch_size)
        if in_dim < 0 and batch_size:
            in_dim %= len(batch_size)
        out = self.copy()
        out.batch_size = batch_size[:in_dim] + batch_size[in_dim + 1 :]
        return out

    def _remove_batch_dim(self, vmap_level: int, batch_size: int, out_dim: int):
        return self._maybe_remove_batch_dim(
            vmap_level=vmap_level, batch_size=batch_size, out_dim=out_dim
        )

    def _maybe_remove_batch_dim(
        self,
        funcname=None,
        *,
        vmap_level: int,
        batch_size: int,
        out_dim: int | None,
    ):
        if out_dim is None:
            return self
        current_batch_size = list(self.batch_size)
        if out_dim < 0:
            out_dim %= len(current_batch_size) + 1
        current_batch_size.insert(out_dim, batch_size)
        out = self.copy()
        out.batch_size = current_batch_size
        return out

    @staticmethod
    def _batch_size_from_args(args, kwargs=None):
        batch_size = _find_batch_size(args)
        if batch_size is None and kwargs is not None:
            batch_size = _find_batch_size(kwargs)
        return batch_size

    @classmethod
    def _wrap_result(cls, result, batch_size):
        def _wrap(tensor):
            out = cls(tensor)
            if batch_size is not None:
                out.batch_size = batch_size
            return out

        if isinstance(result, torch.Tensor):
            return _wrap(result)
        if isinstance(result, (tuple, list)):
            return type(result)(
                _wrap(item) if isinstance(item, torch.Tensor) else item
                for item in result
            )
        return result

    def __str__(self):
        return str(self._base_tensor())

    def __format__(self, format_spec):
        return self._base_tensor().__format__(format_spec)

    def __bool__(self):
        return bool(self._base_tensor())

    def __int__(self):
        return int(self._base_tensor())

    def __float__(self):
        return float(self._base_tensor())

    def __complex__(self):
        return complex(self._base_tensor())

    def __index__(self):
        return self._base_tensor().__index__()

    def __round__(self, ndigits=None):
        if ndigits is None:
            return round(self._base_tensor())
        return round(self._base_tensor(), ndigits)

    def __trunc__(self):
        return math.trunc(self._base_tensor())

    def __floor__(self):
        return math.floor(self._base_tensor())

    def __ceil__(self):
        return math.ceil(self._base_tensor())

    def __array__(self, dtype=None):
        return self._base_tensor().__array__(dtype)

    def item(self):
        return self._base_tensor().item()

    def numpy(self, *, force=False):
        return self._base_tensor().numpy(force=force)

    def tolist(self):
        return self._base_tensor().tolist()


if _HAS_WRAPPER_SUBCLASS_FIX:
    # Fast path: _make_wrapper_subclass + __torch_dispatch__
    # Zero Dynamo overhead — no DisableTorchFunctionSubclass context manager
    # or as_subclass() calls appear in the FX graph.

    class UnbatchedTensor(_UnbatchedTensorMixin, torch.Tensor):
        """A tensor entry that has no batch dimensions and that batch operations leave unchanged.

        .. warning::
            ``UnbatchedTensor`` is experimental: its API can change in a minor
            release without a deprecation cycle.

        Use it for an entry that belongs to the whole batch and does not have
        the batch dimensions: a lookup table, the parameters of a model, a
        mask shared by every element. A plain tensor entry must have a shape
        that starts with the batch size. An :class:`UnbatchedTensor` can have
        any shape. See :ref:`unbatched-tensor`.

        In a tensordict, the shape operations of the tensordict (indexing,
        ``reshape``, ``unsqueeze``, ``squeeze``, ``transpose``...) return the
        unbatched entry with its data and shape unchanged. Other operations
        (arithmetic, ``clone``, ``to``...) apply to it as to any tensor, and
        return an :class:`UnbatchedTensor`. It is a :class:`torch.Tensor`
        subclass, so ``td["a"]`` can be used as a tensor.

        An :class:`UnbatchedTensor` has these constraints:

        - Indexed assignment (``td[:, :2] = other``) leaves an unbatched entry
          unchanged if ``other`` does not have that key. If ``other`` has it
          with a payload of the same shape, the payload is written whole,
          whatever the index, because the whole batch shares it.
        - :meth:`~tensordict.TensorDictBase.auto_batch_size_` ignores
          unbatched entries: the batch size comes from the other entries.

        Args:
            data (torch.Tensor or array-like): the payload. Data that is not a
                tensor is converted with :func:`torch.as_tensor`.
            batch_size (torch.Size or list of int, optional): the batch size
                of the tensordict that holds the tensor, read by
                :func:`torch.vmap`. A tensordict sets it when the tensor is
                stored, so you rarely pass it. It does not change the shape
                of the payload. Defaults to ``None``, which gives ``[]``.

        Examples:
            >>> import torch
            >>> from tensordict import TensorDict, UnbatchedTensor
            >>> td = TensorDict(
            ...     a=UnbatchedTensor(torch.zeros(3, 4)), b=torch.zeros(2, 3), batch_size=[2]
            ... )
            >>> td[0]["a"].shape
            torch.Size([3, 4])
            >>> td_reshaped = td.reshape(1, 2)
            >>> td_reshaped["a"].shape
            torch.Size([3, 4])
            >>> td_reshaped["a"].data_ptr() == td["a"].data_ptr()
            True
            >>> isinstance(td["a"], torch.Tensor)
            True

        """

        _pass_through = True

        __torch_function__ = torch._C._disabled_torch_function_impl  # ty: ignore[invalid-method-override]  # torch's subclass protocol

        @staticmethod
        def __new__(cls, data, batch_size=None):
            if isinstance(data, cls):
                if batch_size is not None:
                    return _unbatched_with_batch_size(data, batch_size)
                return data
            if not isinstance(data, torch.Tensor):
                data = torch.as_tensor(data)
            kwargs = {}
            if data.layout == torch.strided:
                kwargs["strides"] = data.stride()
                kwargs["storage_offset"] = data.storage_offset()
            r = torch.Tensor._make_wrapper_subclass(
                cls,
                data.shape,
                dtype=data.dtype,
                layout=data.layout,
                device=data.device,
                requires_grad=data.requires_grad,
                **kwargs,
            )
            r._data = data
            if batch_size is not None:
                r.batch_size = batch_size
            return r

        def _base_tensor(self):
            return self._data

        def __tensor_flatten__(self):
            return ["_data"], {"batch_size": getattr(self, "_batch_size", None)}

        @classmethod
        def __tensor_unflatten__(
            cls, inner_tensors, metadata, outer_size, outer_stride
        ):
            batch_size = None if metadata is None else metadata.get("batch_size")
            return cls(inner_tensors["_data"], batch_size=batch_size)

        def _stable_hash_for_caching(self) -> str:
            """Return the AOTAutograd cache key of this tensor.

            Hashes what torch's default key for wrapper subclasses reads
            through ``__tensor_flatten__`` (the outer shape, ``requires_grad``,
            the batch size and ``_data``); torch warns when a wrapper subclass
            does not define this method.
            """
            cache_data = (
                self.shape,
                self.requires_grad,
                getattr(self, "_batch_size", None),
                _cache_key_data(self._data),
            )
            return hashlib.blake2b(pickle.dumps(cache_data), digest_size=16).hexdigest()

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):  # ty: ignore[invalid-method-override]  # torch's subclass protocol
            if kwargs is None:
                kwargs = {}
            batch_size = cls._batch_size_from_args(args, kwargs)

            result = func(*_payloads(args, cls), **_payloads(kwargs, cls))

            return cls._wrap_result(result, batch_size)

        def data_ptr(self):
            """Returns the address of the first element of the payload, as :meth:`torch.Tensor.data_ptr`."""
            return self._data.data_ptr()

        def untyped_storage(self):
            """Returns the storage of the payload, as :meth:`torch.Tensor.untyped_storage`."""
            return self._data.untyped_storage()

        def __repr__(self):
            return f"UnbatchedTensor({self._data!r})"

        def __reduce_ex__(self, protocol):
            return (UnbatchedTensor, (self._data, self.batch_size))

        @classmethod
        def _stack_non_tensor(
            cls, list_of_non_tensor, dim: int = 0, raise_if_non_unique=False
        ):
            first = list_of_non_tensor[0]
            ptr = first.data_ptr()
            if any(other.data_ptr() != ptr for other in list_of_non_tensor[1:]):
                warnings.warn(
                    "Stacking UnbatchedTensors with different data storage. "
                    "Only the first element's data will be kept. "
                    "UnbatchedTensor is shape-invariant; if you need different data "
                    "per batch element, consider using a regular tensor.",
                    stacklevel=2,
                )
            batch_size = list(first.batch_size)
            if dim < 0:
                dim += len(batch_size) + 1
            batch_size.insert(dim, len(list_of_non_tensor))
            return _unbatched_with_batch_size(first, batch_size)

else:
    # Safe fallback: _make_subclass + __torch_function__
    # Works on all PyTorch versions but emits extra FX graph nodes
    # (DisableTorchFunctionSubclass enter/exit + as_subclass) under Dynamo.

    class UnbatchedTensor(_UnbatchedTensorMixin, torch.Tensor):  # type: ignore[no-redef]
        """A tensor entry that has no batch dimensions and that batch operations leave unchanged.

        .. warning::
            ``UnbatchedTensor`` is experimental: its API can change in a minor
            release without a deprecation cycle.

        Use it for an entry that belongs to the whole batch and does not have
        the batch dimensions: a lookup table, the parameters of a model, a
        mask shared by every element. A plain tensor entry must have a shape
        that starts with the batch size. An :class:`UnbatchedTensor` can have
        any shape. See :ref:`unbatched-tensor`.

        In a tensordict, the shape operations of the tensordict (indexing,
        ``reshape``, ``unsqueeze``, ``squeeze``, ``transpose``...) return the
        unbatched entry with its data and shape unchanged. Other operations
        (arithmetic, ``clone``, ``to``...) apply to it as to any tensor, and
        return an :class:`UnbatchedTensor`. It is a :class:`torch.Tensor`
        subclass, so ``td["a"]`` can be used as a tensor.

        An :class:`UnbatchedTensor` has these constraints:

        - Indexed assignment (``td[:, :2] = other``) leaves an unbatched entry
          unchanged if ``other`` does not have that key. If ``other`` has it
          with a payload of the same shape, the payload is written whole,
          whatever the index, because the whole batch shares it.
        - :meth:`~tensordict.TensorDictBase.auto_batch_size_` ignores
          unbatched entries: the batch size comes from the other entries.

        Args:
            data (torch.Tensor or array-like): the payload. Data that is not a
                tensor is converted with :func:`torch.as_tensor`.
            batch_size (torch.Size or list of int, optional): the batch size
                of the tensordict that holds the tensor, read by
                :func:`torch.vmap`. A tensordict sets it when the tensor is
                stored, so you rarely pass it. It does not change the shape
                of the payload. Defaults to ``None``, which gives ``[]``.

        Examples:
            >>> import torch
            >>> from tensordict import TensorDict, UnbatchedTensor
            >>> td = TensorDict(
            ...     a=UnbatchedTensor(torch.zeros(3, 4)), b=torch.zeros(2, 3), batch_size=[2]
            ... )
            >>> td[0]["a"].shape
            torch.Size([3, 4])
            >>> td_reshaped = td.reshape(1, 2)
            >>> td_reshaped["a"].shape
            torch.Size([3, 4])
            >>> td_reshaped["a"].data_ptr() == td["a"].data_ptr()
            True
            >>> isinstance(td["a"], torch.Tensor)
            True

        """

        _pass_through = True

        @staticmethod
        def __new__(cls, data, batch_size=None):
            if isinstance(data, cls):
                if batch_size is not None:
                    return _unbatched_with_batch_size(data, batch_size)
                return data
            if not isinstance(data, torch.Tensor):
                data = torch.as_tensor(data)
            out = torch.Tensor._make_subclass(cls, data)
            if batch_size is not None:
                out.batch_size = batch_size
            return out

        def _base_tensor(self):
            with torch._C.DisableTorchFunctionSubclass():
                return self.as_subclass(torch.Tensor)

        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            if kwargs is None:
                kwargs = {}
            batch_size = cls._batch_size_from_args(args, kwargs)
            with torch._C.DisableTorchFunctionSubclass():
                result = func(*args, **kwargs)
                # Rewrapping a view's base creates an endless chain of views.
                # Gradients are rewrapped below, so they stay unbatched.
                if func == torch.Tensor._base.__get__:
                    return result
                # An int, returned before the type tests: the Dynamo of torch
                # 2.11 cannot type-check it, and a graph break inside this
                # block recurses without end.
                if func == torch.Tensor.data_ptr:
                    return result
                if isinstance(result, torch.Tensor):
                    out = result.as_subclass(cls)
                    if batch_size is not None:
                        out.batch_size = batch_size
                    return out
                if isinstance(result, (tuple, list)):
                    result_out = []
                    for item in result:
                        if isinstance(item, torch.Tensor):
                            item = item.as_subclass(cls)
                            if batch_size is not None:
                                item.batch_size = batch_size
                        result_out.append(item)
                    return type(result)(result_out)
                return result

        def __repr__(self):
            with torch._C.DisableTorchFunctionSubclass():
                tensor_repr = repr(self.as_subclass(torch.Tensor))
            return f"UnbatchedTensor({tensor_repr})"

        def __reduce_ex__(self, protocol):
            return (UnbatchedTensor, (self.as_subclass(torch.Tensor), self.batch_size))

        @classmethod
        def _stack_non_tensor(
            cls, list_of_non_tensor, dim: int = 0, raise_if_non_unique=False
        ):
            first = list_of_non_tensor[0]
            # Compare identities before data pointers: the Dynamo of torch 2.11
            # and 2.12 cannot trace data_ptr() on this subclass or compare its
            # results, and torch.stack([td, td]) passes the same entry twice.
            others = [other for other in list_of_non_tensor[1:] if other is not first]
            ptr = first.data_ptr() if others else None
            if any(other.data_ptr() != ptr for other in others):
                warnings.warn(
                    "Stacking UnbatchedTensors with different data storage. "
                    "Only the first element's data will be kept. "
                    "UnbatchedTensor is shape-invariant; if you need different data "
                    "per batch element, consider using a regular tensor.",
                    stacklevel=2,
                )
            batch_size = list(first.batch_size)
            if dim < 0:
                dim += len(batch_size) + 1
            batch_size.insert(dim, len(list_of_non_tensor))
            return _unbatched_with_batch_size(first, batch_size)
