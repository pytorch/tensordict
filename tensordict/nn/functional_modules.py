# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import os
from typing import Any, Callable

import torch
import torch.utils._pytree
from tensordict._archive import _td_method
from tensordict._deprecation import deprecated, warn_deprecated_env_var
from tensordict._lazy import LazyStackedTensorDict
from tensordict._pytree import PYTREE_REGISTERED_LAZY_TDS, PYTREE_REGISTERED_TDS
from tensordict.base import is_tensor_collection
from tensordict.utils import _is_unbatched, _strtobool
from torch import nn
from torch.compiler import is_compiling
from torch.nn.modules.module import _global_parameter_registration_hooks
from torch.utils._pytree import SUPPORTED_NODES

__all__ = []

__base__setattr__ = nn.Module.__setattr__


def _register_params(self, name, param):
    """A simplified version of register_param where checks are skipped."""
    for hook in _global_parameter_registration_hooks.values():
        output = hook(self, name, param)
        if output is not None:
            param = output
    self._parameters[name] = param


@deprecated("tensordict.nn.functional_modules.set_tensor()", removal="0.17")
def set_tensor(module: "torch.nn.Module", name: str, tensor: torch.Tensor) -> None:
    """Sets ``tensor`` as the attribute ``name`` of ``module``: a parameter, a buffer, or a plain attribute.

    .. deprecated:: 0.15
        This function will be removed in TensorDict 0.17. It has no replacement.
    """
    if name in module._parameters:
        del module._parameters[name]  # type: ignore[assignment]
    was_buffer = name in module._buffers
    if was_buffer:
        del module._buffers[name]
    if isinstance(tensor, nn.Parameter):
        module.__dict__.pop(name, None)
        # module.register_parameter(name, tensor)
        _register_params(module, name, tensor)
    elif was_buffer and isinstance(tensor, Tensor):
        module._buffers[name] = tensor
    else:
        module.__dict__[name] = tensor


@deprecated("tensordict.nn.functional_modules.set_tensor_dict()", removal="0.17")
def set_tensor_dict(module_dict, module, name: str, tensor: torch.Tensor) -> None:
    """Sets ``tensor`` as the attribute ``name`` of a module, given the ``__dict__`` of the module.

    .. deprecated:: 0.15
        This function will be removed in TensorDict 0.17. It has no replacement.
    """
    if name in module_dict["_parameters"]:
        del module_dict["_parameters"][name]  # type: ignore[assignment]
    was_buffer = name in module_dict["_buffers"]
    if was_buffer:
        del module_dict["_buffers"][name]
    if isinstance(tensor, nn.Parameter):
        module_dict.pop(name, None)
        # module.register_parameter(name, tensor)
        for hook in _global_parameter_registration_hooks.values():
            output = hook(module, name, tensor)
            if output is not None:
                tensor = output
        module_dict["_parameters"][name] = tensor
    elif was_buffer and isinstance(tensor, Tensor):
        module_dict["_buffers"][name] = tensor
    else:
        module_dict[name] = tensor


import torch._functorch.vmap as vmap_src  # @manual=fbcode//caffe2:torch
from torch._functorch.vmap import (  # @manual=fbcode//caffe2:torch
    _add_batch_dim,
    _broadcast_to_and_flatten,
    _get_name,
    _maybe_remove_batch_dim,
    Tensor,
    tree_flatten,
    tree_unflatten,
)


class _exclude_td_from_pytree:
    def __init__(self):
        self.tdnodes = {}

    def __enter__(self):
        for tdtype in PYTREE_REGISTERED_TDS + PYTREE_REGISTERED_LAZY_TDS:
            node = SUPPORTED_NODES.pop(tdtype, None)
            if node is None:
                continue
            self.tdnodes[tdtype] = node

    def __exit__(self, exc_type, exc_val, exc_tb):
        for tdtype, node in self.tdnodes.items():
            SUPPORTED_NODES[tdtype] = node

    def set(self):
        self.__enter__()

    def unset(self):
        self.__exit__(None, None, None)


if not _strtobool(os.getenv("PYTORCH_TENSORDICT_IMPORT_VMAP", "False")):
    # Monkey-patches

    def _is_tensordict_vmap_leaf(arg: Any) -> bool:
        return is_tensor_collection(arg) or _is_unbatched(arg)

    def _vmap_dim(arg: Any) -> int:
        if _is_unbatched(arg):
            return len(arg.batch_size)
        return arg.dim()

    def _vmap_size(arg: Any, dim: int) -> int:
        if _is_unbatched(arg):
            return arg.batch_size[dim]
        return _td_method(arg, "size")(dim)

    def _validate_tensordict_vmap_batch_size(
        flat_in_dims: list[int | None],
        flat_args: list[Any],
        size: Callable[[Any, int], int] = _vmap_size,
    ) -> int:
        batch_sizes = [
            size(arg, in_dim)
            for in_dim, arg in zip(flat_in_dims, flat_args)
            if in_dim is not None
        ]
        if len(batch_sizes) == 0:
            raise ValueError("vmap: Expected at least one Tensor to vmap over")
        if batch_sizes and any(size != batch_sizes[0] for size in batch_sizes):
            raise ValueError(
                f"vmap: Expected all tensors to have the same size in the mapped "
                f"dimension, got sizes {batch_sizes} for the mapped dimension"
            )
        return batch_sizes[0]

    def _process_batched_inputs(
        in_dims: int | tuple[int, ...], args: Any, func: Callable
    ) -> tuple[Any, ...]:
        if not isinstance(in_dims, int) and not isinstance(in_dims, tuple):
            raise ValueError(
                f"""vmap({_get_name(func)}, in_dims={in_dims}, ...)(<inputs>):
expected `in_dims` to be int or a (potentially nested) tuple
matching the structure of inputs, got: {type(in_dims)}."""
            )
        if len(args) == 0:
            raise ValueError(
                f"""vmap({_get_name(func)})(<inputs>): got no inputs. Maybe you forgot to add
inputs, or you are trying to vmap over a function with no inputs.
The latter is unsupported."""
            )

        # we want to escape TensorDicts as they take care of adding the batch dimension
        flat_args, args_spec = tree_flatten(args, is_leaf=_is_tensordict_vmap_leaf)
        flat_in_dims = _broadcast_to_and_flatten(in_dims, args_spec)
        if flat_in_dims is None:
            raise ValueError(
                f"""vmap({_get_name(func)}, in_dims={in_dims}, ...)(<inputs>):
    in_dims is not compatible with the structure of `inputs`.
    in_dims has structure {tree_flatten(in_dims)[1]} but inputs
    has structure {args_spec}."""
            )

        for i, (arg, in_dim) in enumerate(zip(flat_args, flat_in_dims)):
            if not isinstance(in_dim, int) and in_dim is not None:
                raise ValueError(
                    f"""vmap({_get_name(func)}, in_dims={in_dims}, ...)(<inputs>):
Got in_dim={in_dim} for an input but in_dim must be either
an integer dimension or None."""
                )
            if (
                isinstance(in_dim, int)
                and not isinstance(arg, Tensor)
                and not is_tensor_collection(arg)
            ):
                raise ValueError(
                    f"""vmap({_get_name(func)}, in_dims={in_dims}, ...)(<inputs>):
Got in_dim={in_dim} for an input but the input is of type
{type(arg)}. We cannot vmap over non-Tensor arguments,
please use None as the respective in_dim"""
                )
            if (
                in_dim is not None
                and is_tensor_collection(arg)
                and (in_dim >= _vmap_dim(arg) or in_dim < -_vmap_dim(arg))
            ):
                # TensorDict with insufficient batch dims (e.g. batch_size=[]
                # but tensors have dims). This occurs when tree_unflatten
                # creates a TD from transformed tensors (e.g. jacrev basis).
                # Infer batch_size from contained tensor shapes.
                td_shapes = [
                    v.shape
                    for v in _td_method(arg, "values")()
                    if isinstance(v, Tensor)
                ]
                needed_dims = (in_dim + 1) if in_dim >= 0 else (-in_dim)
                if td_shapes:
                    td_min_dims = min(len(s) for s in td_shapes)
                    max_prefix = min(td_min_dims, needed_dims)
                    common_dims = 0
                    for j in range(max_prefix):
                        if all(s[j] == td_shapes[0][j] for s in td_shapes):
                            common_dims = j + 1
                        else:
                            break
                    if common_dims >= needed_dims:
                        new_batch_size = torch.Size(td_shapes[0][:common_dims])
                        arg = arg.clone(False)
                        arg._change_batch_size(new_batch_size)
                        flat_args[i] = arg
            if in_dim is not None and (
                in_dim < -_vmap_dim(arg) or in_dim >= _vmap_dim(arg)
            ):
                raise ValueError(
                    f"""vmap({_get_name(func)}, in_dims={in_dims}, ...)(<inputs>):
Got in_dim={in_dim} for some input, but that input is a Tensor
of dimensionality {_vmap_dim(arg)} so expected in_dim to satisfy
-{_vmap_dim(arg)} <= in_dim < {_vmap_dim(arg)}."""
                )
            if in_dim is not None and in_dim < 0:
                flat_in_dims[i] = in_dim % _vmap_dim(arg)

        return (
            _validate_tensordict_vmap_batch_size(flat_in_dims, flat_args),
            flat_in_dims,
            flat_args,
            args_spec,
        )

    vmap_src._process_batched_inputs = _process_batched_inputs

    def _validate_chunk_batch_size(
        flat_in_dims: list[int | None], flat_args: list[Any]
    ) -> int:
        # torch calls this for each chunk, with chunk_size. As torch does, it asks
        # for the size of the data: tensor_split splits the data of an
        # UnbatchedTensor, but not its batch size, which _vmap_size reads.
        return _validate_tensordict_vmap_batch_size(
            flat_in_dims, flat_args, lambda arg, dim: _td_method(arg, "size")(dim)
        )

    vmap_src._validate_and_get_batch_size = _validate_chunk_batch_size  # ty: ignore[invalid-assignment]  # as the others here

    def _create_batched_inputs(
        flat_in_dims: list[int], flat_args: list[Any], vmap_level: int, args_spec
    ) -> Any:
        # See NOTE [Ignored _remove_batch_dim, _add_batch_dim]
        # If tensordict, we remove the dim at batch_size[in_dim] such that the TensorDict can accept
        # the batched tensors. This will be added in _unwrap_batched

        batched_inputs = []
        for in_dim, arg in zip(flat_in_dims, flat_args):
            if in_dim is None:
                if is_tensor_collection(arg):
                    # this may be a perf bottleneck and could benefit from caching
                    # arg = cache(arg.clone)(False)
                    arg = arg.clone(False)

                batched_input = arg
            else:
                if is_tensor_collection(arg):
                    batched_input = arg._add_batch_dim(
                        in_dim=in_dim, vmap_level=vmap_level
                    )
                elif _is_unbatched(arg):
                    batched_input = arg._add_batch_dim(
                        in_dim=in_dim, vmap_level=vmap_level
                    )
                else:
                    batched_input = _add_batch_dim(arg, in_dim, vmap_level)
            batched_inputs.append(batched_input)
        return tree_unflatten(batched_inputs, args_spec)

    vmap_src._create_batched_inputs = _create_batched_inputs

    def _batched_at(td, vmap_level):
        # reads the members' own values: values(True, True) on a lazy stack
        # would stack every leaf
        if type(td) is LazyStackedTensorDict:
            return any(_batched_at(member, vmap_level) for member in td.tensordicts)
        for value in _td_method(td, "values")():
            if isinstance(value, Tensor):
                if torch._C._functorch.maybe_get_level(value) >= vmap_level:
                    return True
            elif is_tensor_collection(value) and _batched_at(value, vmap_level):
                return True
        return False

    def _unwrap_batched(
        batched_outputs: Any,
        out_dims: int | tuple[int, ...],
        vmap_level: int,
        batch_size: int,
        func: Callable,
    ) -> Any:
        flat_batched_outputs, output_spec = tree_flatten(
            batched_outputs, is_leaf=_is_tensordict_vmap_leaf
        )

        def incompatible_error():
            raise ValueError(
                f"vmap({_get_name(func)}, ..., out_dims={out_dims})(<inputs>): "
                f"out_dims is not compatible with the structure of `outputs`. "
                f"out_dims has structure {tree_flatten(out_dims)[1]} but outputs "
                f"has structure {output_spec}."
            )

        if (
            isinstance(batched_outputs, torch.Tensor)
            or is_tensor_collection(batched_outputs)
            or _is_unbatched(batched_outputs)
        ):
            # Some weird edge case requires us to spell out the following
            # see test_out_dims_edge_case
            if isinstance(out_dims, int):
                flat_out_dims = [out_dims]
            elif isinstance(out_dims, tuple) and len(out_dims) == 1:
                flat_out_dims = out_dims
            elif out_dims is None:
                flat_out_dims = [out_dims]
            else:
                incompatible_error()
        else:
            flat_out_dims = _broadcast_to_and_flatten(out_dims, output_spec)
            if flat_out_dims is None:
                incompatible_error()
        flat_outputs = []
        for batched_output, out_dim in zip(flat_batched_outputs, flat_out_dims):
            # #3594, #3621: a stack built by the stack-building methods of the
            # lazy stack that this level runs over (copy, clone, select,
            # exclude, empty, arithmetic, apply, comparisons) holds the whole
            # batch, not one row
            if (
                type(batched_output) is LazyStackedTensorDict
                and batched_output._vmap_mark == vmap_level
                and not batched_output._is_vmapped
                and out_dim is not None
                # one member: the whole batch is the row
                and batch_size > 1
                and not is_compiling()
                and not _batched_at(batched_output, vmap_level)
            ):
                raise RuntimeError(
                    f"vmap({_get_name(func)}): the function returns a lazy stack "
                    "that holds the whole batch in each row, built by copy(), "
                    "clone(), select(), arithmetic, apply() or a similar method "
                    "of the lazy stack that vmap runs over. Call to_tensordict() "
                    "on the lazy stack before vmap."
                )
            if _is_unbatched(batched_output):
                out = batched_output._maybe_remove_batch_dim(
                    _get_name(func),
                    vmap_level=vmap_level,
                    batch_size=batch_size,
                    out_dim=out_dim,
                )
            elif not is_tensor_collection(batched_output):
                out = _maybe_remove_batch_dim(
                    _get_name(func), batched_output, vmap_level, batch_size, out_dim
                )
            else:
                out = batched_output._maybe_remove_batch_dim(
                    _get_name(func),
                    vmap_level=vmap_level,
                    batch_size=batch_size,
                    out_dim=out_dim,
                )
            flat_outputs.append(out)
        return tree_unflatten(flat_outputs, output_spec)

    vmap_src._unwrap_batched = _unwrap_batched


if _strtobool(os.environ.get("EXCLUDE_TD_FROM_PYTREE", "0")):
    # Removing tensordicts from the pytree registry breaks torch.export,
    # torch.func and tree_map on them (pytorch/tensordict#2076), and
    # CudaGraphModule no longer needs it (pytorch/tensordict#2312).
    warn_deprecated_env_var(
        "EXCLUDE_TD_FROM_PYTREE",
        os.environ["EXCLUDE_TD_FROM_PYTREE"],
        removal="0.17",
    )
    _exclude_td_from_pytree().set()
