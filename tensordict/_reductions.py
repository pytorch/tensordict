# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
from __future__ import annotations

import copyreg
import weakref
from multiprocessing import reduction
from multiprocessing.context import get_spawning_popen

import tensordict.base as _td_base
import torch
from tensordict._lazy import LazyStackedTensorDict
from tensordict._td import TensorDict
from tensordict.tensorclass import _SharedState, NonTensorData, NonTensorStack
from tensordict.utils import _is_tensorclass, _LockedSchema, _STR_DTYPE_TO_DTYPE
from torch.compiler import is_compiling
from torch.multiprocessing import get_sharing_strategy

CLS_MAP = {
    "TensorDict": TensorDict,
    "LazyStackedTensorDict": LazyStackedTensorDict,
    "NonTensorData": NonTensorData,
    "NonTensorStack": NonTensorStack,
}


def _consolidated_cls(name: str) -> type:
    """Returns the class that consolidated metadata names, by its key in ``CLS_MAP`` or, for a tensorclass, by ``str(cls)``."""
    cls = CLS_MAP.get(name)
    if cls is not None:
        return cls
    # Look the tensorclass up among the defined ones, as load_memmap does,
    # rather than import a module that the file names.
    for cls in _td_base._ACCEPTED_CLASSES:
        if str(cls) == name and (_is_tensorclass(cls) or _td_base._is_packed(cls)):
            return cls
    saved_name = name.removeprefix("<class '").removesuffix("'>")
    raise RuntimeError(
        f"Could not find the class {saved_name} of a consolidated tensordict. "
        "Import the module that defines it, or define it, before loading the file."
    )


def _consolidated_storage_device(metadata: dict) -> str | None:
    """Returns the one device that a consolidated ``metadata`` records for the members of a lazy stack, or ``None``."""
    device = None
    for key, value in metadata.items():
        if key in ("cls_metadata", "non_tensors", "leaves") or not isinstance(
            value, dict
        ):
            continue
        cls_metadata = value["cls_metadata"]
        if "device" in cls_metadata:
            member = cls_metadata["device"]
        else:
            member = _consolidated_storage_device(value)
        if member is None or (device is not None and member != device):
            return None
        device = member
    return device


def _rebuild_tensordict_files_consolidated(
    metadata,
    storage,
    from_file=False,
):
    # The leaves are views of the storage, which consolidate() and to(device)
    # put on the device recorded for the tensordict (for a lazy stack, for its
    # members). A storage on another device, from torch.load(map_location=...)
    # or a receive into another device, holds the leaves there: each recorded
    # device equal to that one becomes the storage's. Other devices, such as
    # that of a non-tensor entry of a tensordict with no device, stay.
    remap = {}
    cls_metadata = metadata["cls_metadata"]
    if "device" in cls_metadata:
        old_device = cls_metadata["device"]
    else:
        # a lazy stack records no device: its members do
        old_device = _consolidated_storage_device(metadata)
    if old_device is not None:
        storage_device_str = str(storage.device)
        if old_device != storage_device_str:
            storage_device = storage.device
            parsed = torch.device(old_device)
            # A CPU storage reports no index: an index counts only on both sides
            if parsed.type != storage_device.type or (
                parsed.index is not None
                and storage_device.index is not None
                and parsed.index != storage_device.index
            ):
                remap[old_device] = storage_device_str

    def from_metadata(metadata=metadata, prefix=None, parent=None):
        consolidated = {"storage": storage, "metadata": metadata}
        if from_file:
            # from_consolidated: the storage maps the file (see _reduce_td)
            consolidated["from_file"] = True
        if parent is not None:
            # A write to this sub-tensordict makes the parent's state stale too
            consolidated["parent"] = parent
        metadata = dict(metadata)
        non_tensor = metadata.pop("non_tensors")
        leaves = metadata.pop("leaves")
        cls = metadata.pop("cls")
        cls_metadata = dict(metadata.pop("cls_metadata"))
        is_locked = cls_metadata.pop("is_locked", False)
        if remap:
            if "device" in cls_metadata:
                device = cls_metadata["device"]
                cls_metadata["device"] = remap.get(device, device)
            non_tensor = {
                key: (data, batch_size, remap.get(device, device))
                for (key, (data, batch_size, device)) in non_tensor.items()
            }

        d = {
            key: NonTensorData(
                data,
                batch_size=batch_size,
                device=torch.device(device) if device is not None else None,
            )
            for (key, (data, batch_size, device)) in non_tensor.items()
        }
        for key, leaf_metadata in leaves.items():
            ragged_idx = None
            if len(leaf_metadata) == 5:
                dtype, local_shape, start, stop, pad = leaf_metadata
            else:
                dtype, local_shape, start, stop, pad, ragged_idx = leaf_metadata
            dtype = _STR_DTYPE_TO_DTYPE[dtype]
            local_shape = torch.Size(local_shape)
            value = storage[start:stop].view(dtype)
            if pad:
                value = value[: local_shape.numel()]
            value = value.view(local_shape)
            if key.startswith("<NJT>"):
                raise RuntimeError
            elif key.startswith("<NJT_VALUES>"):
                nested_values = value
                nested_lengths = None
                continue
            elif key.startswith("<NJT_LENGTHS>"):
                nested_lengths = value
                continue
            elif key.startswith("<NJT_OFFSETS>"):
                from torch.nested._internal.nested_tensor import NestedTensor

                offsets = value
                nested_kwargs = {"offsets": offsets, "lengths": nested_lengths}
                if ragged_idx is not None:
                    nested_kwargs["_ragged_idx"] = ragged_idx
                value = NestedTensor(nested_values, **nested_kwargs)
                key = key.replace("<NJT_OFFSETS>", "")
            d[key] = value
        for k, v in metadata.items():
            # Each remaining key is a tuple pointing to a sub-tensordict
            d[k] = from_metadata(
                v,
                prefix=prefix + (k,) if prefix is not None else (k,),
                parent=consolidated,
            )
        if isinstance(cls, str):
            cls = _consolidated_cls(cls)
            if (
                cls.__module__,
                cls.__qualname__,
            ) in _td_base._REDEFINED_CLASSES and not is_compiling():
                cls = _td_base._current_definition(cls, d.keys())
        is_tc = _is_tensorclass(cls)
        if is_tc:
            # Hold the class, as in memory, so that a pickle of the result
            # names it by reference rather than by a string to look up
            consolidated["metadata"]["cls"] = cls
        result = cls._from_dict_validated(d, **cls_metadata)
        if is_locked:
            result = result.lock_()
        holder = result._tensordict if is_tc else result
        holder._consolidated = consolidated
        if non_tensor:
            # The entries of an unlocked copy have no lock parents: link each
            # one to the tensordict that holds its record, so that a write
            # through the entry (entry.data = ..., update_) marks that record
            # stale (see _mark_consolidated_holder_stale in tensorclass.py).
            # A weak reference, so that an entry does not keep the storage.
            holder_ref = weakref.ref(holder)
            for key in non_tensor:
                d[key].__dict__["_consolidated_holder"] = holder_ref
        return result

    result = from_metadata()
    if not is_compiling():
        # from_metadata calls itself, so it is in a reference cycle with its
        # closure, which holds the storage: break the cycle, or the storage
        # would outlive the result until the garbage collector runs. Not under
        # torch.compile, which cannot always trace this del.
        del from_metadata
    return result


def _make_td(cls, state):
    td = cls.__new__(cls)
    td.__setstate__(state)
    return td


def _reduce_td(data: TensorDict, shared: bool = False):
    consolidated = getattr(data, "_consolidated", None)
    if consolidated and consolidated.get("stale", False):
        # memmap_() or a non-tensor write made the consolidated state stale:
        # consolidate again so that the pickle stays self-contained. Not for the
        # arguments of a process that starts now: it would outlive the new
        # storage, and it can share the memory of the entries (#4375). A
        # torch.save in the __getstate__ of an argument is not shared. With the
        # file_system strategy, a full mark sends a copy of the tensors.
        consolidated = (
            None
            if shared
            and get_spawning_popen() is not None
            and (
                consolidated["stale"] == "non_tensor"
                or get_sharing_strategy() == "file_descriptor"
            )
            else data.consolidate(metadata=True)._consolidated
        )
    if consolidated and consolidated["metadata"] is not None:
        storage = consolidated["storage"]
        if (
            shared
            and consolidated.get("from_file")
            and get_sharing_strategy() == "file_descriptor"
            and get_spawning_popen() is None
            and storage.untyped_storage()._share_fd_cpu_()[0] < 0
        ):
            # #3950: torch cannot send a storage mapped with torch.from_file
            # by its descriptor, which is -1: send a copy, which torch shares
            # as an in-memory one. Not for the arguments of a spawned process,
            # which the copy would not outlive.
            storage = storage.clone()
        storge_metadata = consolidated["metadata"]
        return (
            _rebuild_tensordict_files_consolidated,
            (storge_metadata, storage),
        )

    return (
        _make_td,
        (
            type(data),
            data.__getstate__(),
        ),
    )


def _reduce_td_shared(data: TensorDict):
    # The reduction of multiprocessing queues, pipes and ForkingPickler
    return _reduce_td(data, shared=True)


reduction.register(TensorDict, _reduce_td_shared)

copyreg.pickle(TensorDict, _reduce_td)

reduction.register(LazyStackedTensorDict, _reduce_td_shared)

copyreg.pickle(LazyStackedTensorDict, _reduce_td)

# between processes, a state dict keeps the shared objects, which a file can't hold
reduction.register(_SharedState, lambda state: (_SharedState, (dict(state),)))

# torch.load(weights_only=True) only rebuilds allowlisted globals. Allowlist the
# ones that the pickle of a tensordict references. None of them imports a module
# named in the pickle, opens files or unpickles nested data. User tensorclasses,
# MemoryMappedTensor and the types of other non-tensor values (e.g. NumPy arrays)
# stay unlisted.
torch.serialization.add_safe_globals(
    [
        _make_td,
        _rebuild_tensordict_files_consolidated,
        TensorDict,
        LazyStackedTensorDict,
        NonTensorData,
        NonTensorStack,
        _LockedSchema,
        # The results of max(dim=...), min(dim=...), cummax and cummin
        torch.return_types.max,
        torch.return_types.min,
        torch.return_types.cummax,
        torch.return_types.cummin,
        # Pickles from tensordict<=0.4, where this was a dict subclass
        (dict, "tensordict.utils._StringOnlyDict"),
    ]
)
