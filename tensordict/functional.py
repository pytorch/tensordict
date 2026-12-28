# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Sequence

import torch
from tensordict._lazy import _as_nested_tensor, LazyStackedTensorDict
from tensordict._td import TensorDict
from tensordict.base import (
    _add_packed_above,
    _check_packed_above,
    _has_packed,
    _is_leaf_nontensor,
    _is_tensor_collection,
    _refuse_packed,
    CompatibleType,
    NestedKey,
    T,
    TensorDictBase,
)
from tensordict.tensorclass import NonTensorData, NonTensorStack
from tensordict.utils import (
    _check_keys,
    _is_unbatched,
    _shape,
    _SKIP_TENSORCLASS_POST_INIT,
    DeviceType,
    is_non_tensor,
    is_tensorclass,
    unravel_key,
)
from torch.compiler import is_compiling, is_dynamo_compiling
from torch.utils.data import default_collate

__all__ = [
    "collate",
    "dense_stack_tds",
    "group_by",
    "make_tensordict",
    "merge_tensordicts",
    "pad",
    "pad_sequence",
    "unpad_sequence",
]


def pad(
    tensordict: T,
    pad_size: Sequence[int],
    value: float = 0.0,
    inplace: bool = False,
    safe: bool = True,
) -> T:
    """Pads all tensors in a tensordict along the batch dimensions with a constant value.

    Use it to grow the batch dimensions of one tensordict, for example to
    bring samples to a common size before you stack them. To pad and stack a
    list of tensordicts in one call, use :func:`~tensordict.pad_sequence`
    (see :ref:`stacking`).

    Args:
        tensordict (TensorDictBase or tensorclass instance): the tensordict to
            pad.
        pad_size (sequence of int): the padding before and after each batch
            dimension, starting from the first one (unlike
            :func:`torch.nn.functional.pad`, which starts from the last):
            ``(dim0_before, dim0_after, dim1_before, dim1_after, ...)``. Its
            length must be even and at most twice the number of batch
            dimensions, or a ``RuntimeError`` is raised.
        value (float, optional): the value of the padded elements. Non-tensor
            entries hold ``None`` there instead. Defaults to ``0.0``.
        inplace (bool, optional): if ``True``, the tensordict keeps its
            identity and keys, its leaves are replaced one by one with padded
            tensors, and the call returns it. A lazy stack pads each of its
            tensordicts in place and grows along the stack dimension with new
            tensordicts filled with ``value``. A negative side along its
            stack dimension drops its tensordicts on that side, unpadded,
            when the stack is not locked, the crop takes no more tensordicts
            than the stack has and leaves at least one, and ``safe`` is
            ``True``. When the pad also changes another dimension, the crop
            also needs a call that is not compiled, one of the stack's own
            tensordicts to stay, and every tensordict in the stack to be
            exactly a :class:`~tensordict.TensorDict` that holds only
            tensors. A tensordict that the lazy stack passed to ``pad`` holds
            at several places is padded once, when ``safe`` is ``True``, no
            side along the stack dimension is negative or the stack is
            cropped, every tensordict in the stack is exactly a
            :class:`~tensordict.TensorDict` that holds only tensors,
            ``NonTensorData``, and unbatched entries, and the call is not
            compiled. See :ref:`inplace-conventions`. Defaults to ``False``.
        safe (bool, optional): if ``True``, checks that every leaf can be
            padded before anything is changed, so that a bad ``pad_size``
            raises before an in-place pad changes some of the leaves. Set it
            to ``False`` to skip the check when the inputs are known to be
            valid. ``safe=False`` also keeps the tensordicts that a negative
            side along a lazy stack's stack dimension would drop, and pads a
            tensordict that a lazy stack holds at several places once per
            place, as the calls ``pad`` makes on nested tensordicts do.
            Defaults to ``True``.

    Returns:
        The padded tensordict. When ``inplace=True`` this is the same object as
        the input; otherwise a new tensordict, or a new tensorclass of the
        same type for a tensorclass input.

    .. note::
        With ``inplace=False``, a lazy stack gives a
        :class:`~tensordict.TensorDict`. If the stacked tensordicts have no
        names, it has no names either, even when the stack dimension has a
        name (from ``stack_dim_name`` or the ``names`` setter). To keep that
        name, name the dimension of the result again with
        :meth:`~tensordict.TensorDict.refine_names`.

    Examples:
        >>> from tensordict import TensorDict, pad
        >>> import torch
        >>> td = TensorDict({'a': torch.ones(3, 4, 1),
        ...     'b': torch.ones(3, 4, 1, 1)}, batch_size=[3, 4])
        >>> dim0_left, dim0_right, dim1_left, dim1_right = [0, 1, 0, 2]
        >>> padded_td = pad(td, [dim0_left, dim0_right, dim1_left, dim1_right], value=0.0)
        >>> print(padded_td.batch_size)
        torch.Size([4, 6])
        >>> print(padded_td.get("a").shape)
        torch.Size([4, 6, 1])
        >>> print(padded_td.get("b").shape)
        torch.Size([4, 6, 1, 1])

    """
    _refuse_packed(
        tensordict, "pad()", "Join the batch with other samples, with torch.cat."
    )
    if len(pad_size) > 2 * len(tensordict.batch_size):
        raise RuntimeError(
            "The length of pad_size must be <= 2 * the number of batch dimensions"
        )

    if len(pad_size) % 2:
        raise RuntimeError("pad_size must have an even number of dimensions")

    # perf: a dense tensordict padded out of place runs the checks of
    # _pad_preflight in the loop below, leaf by leaf and in the same order,
    # rather than in a walk of the tree before it. Nothing is written to the
    # input, so the first failing check raises the same error.
    check = safe and not inplace and type(tensordict) is TensorDict
    if safe and not check:
        _pad_preflight(tensordict, pad_size, inplace=inplace)

    if is_non_tensor(tensordict):
        # NonTensorStack is a LazyStackedTensorDict subclass: dispatch before
        # the lazy-stack branch so non-tensor values are preserved.
        return _pad_non_tensor(tensordict, pad_size, inplace=inplace)

    if not inplace and is_tensorclass(tensordict):
        # Pad the wrapped tensordict and rebuild the tensorclass around the
        # result. The bound ``pad`` method is skipped: a tensorclass may
        # override it with another signature.
        return tensordict._from_tensordict(
            pad(tensordict._tensordict, pad_size, value, safe=False),
            dict(tensordict._non_tensordict),
            safe=False,
        )

    if inplace and isinstance(tensordict, LazyStackedTensorDict):
        # The internal calls of pad (the loop over a lazy stack's members, and
        # the loop over a tensordict's entries) pass safe=False, so only a
        # stack that the caller pads with safe=True crops, or pads a
        # tensordict it holds at several places once: a choice made stack by
        # stack could leave a tree broken in another way.
        return _pad_lazy_stack_inplace(tensordict, pad_size, value, safe)

    new_batch_size = list(tensordict.batch_size)
    for i in range(len(pad_size)):
        new_batch_size[i // 2] += pad_size[i]

    reverse_pad = list(pad_size[::-1])
    for i in range(0, len(reverse_pad), 2):
        reverse_pad[i], reverse_pad[i + 1] = reverse_pad[i + 1], reverse_pad[i]

    if inplace:
        out = tensordict
    else:
        try:
            names = tensordict._maybe_names()
        except (IndexError, ValueError):
            # A lazy stack without members, or whose members have different
            # names: leave the dims unnamed.
            names = None
        out = TensorDict._new_unsafe(
            {},
            torch.Size(new_batch_size),
            device=tensordict.device,
            names=names,
        )

    # Snapshot keys so mid-iteration rebinds on `out is tensordict` don't
    # invalidate the iterator under inplace=True.
    keys = list(tensordict.keys())
    try:
        for key in keys:
            tensor = tensordict._get_str(key, default=None)
            if tensor is None:
                continue

            if _is_unbatched(tensor):
                if not inplace:
                    out._set_str(key, tensor, validated=True, inplace=False)
                continue

            if is_non_tensor(tensor):
                if check:
                    _pad_preflight(tensor, pad_size, prefix=(key,))
                if not tensor.batch_size:
                    # Unbatched non-tensor metadata: not indexed along the batch
                    # dims, so padding leaves it untouched.
                    if not inplace:
                        out._set_str(key, tensor, validated=True, inplace=False)
                    continue
                if inplace and isinstance(tensor, NonTensorStack):
                    _pad_non_tensor(tensor, pad_size, inplace=True)
                    continue
                padded = _pad_non_tensor(tensor, pad_size, inplace=False)
                del tensor
                out._set_str(key, padded, validated=True, inplace=False)
                continue

            if _is_tensor_collection(type(tensor)):
                nested_check = check and type(tensor) is TensorDict
                if check and not nested_check:
                    _pad_preflight(
                        tensor._tensordict if is_tensorclass(tensor) else tensor,
                        pad_size,
                        prefix=(key,),
                    )
                padded = pad(
                    tensor, pad_size, value, inplace=inplace, safe=nested_check
                )
                if not inplace:
                    out._set_str(key, padded, validated=True, inplace=False)
                continue

            shape = _shape(tensor)
            cur_pad = reverse_pad
            if len(pad_size) < len(shape) * 2:
                cur_pad = [0] * (len(shape) * 2 - len(pad_size)) + reverse_pad
            if check:
                _pad_check_leaf(key, shape, pad_size, cur_pad)

            padded = torch.nn.functional.pad(tensor, cur_pad, value=value)
            # Drop the local ref to the old tensor before rebinding the dict
            # entry: with no other refs, the _set_str overwrite drops the old
            # storage's refcount to 0 and the allocator can reuse the block
            # for the next leaf's pad.
            del tensor
            out._set_str(key, padded, validated=True, inplace=False)
    except Exception:
        if check:
            # The loop can fail before any check does, for example in the
            # pad of a nested lazy stack, whose checks skip its stack dim:
            # raise the error of the first failing check, if one fails, as
            # the walk before the loop would have, without the loop's error
            # as its context.
            try:
                _pad_preflight(tensordict, pad_size)
            except Exception as err:
                err.__context__ = None
                raise
        raise

    if inplace:
        # Leaves now all match new_batch_size; flip the dict's advertised
        # size via the low-level path so we skip the redundant shape check
        # in `_batch_size_setter`.
        out._change_batch_size(torch.Size(new_batch_size))

    return out


def _pad_preflight(
    tensordict: TensorDictBase,
    pad_size: Sequence[int],
    inplace: bool = False,
    prefix: tuple = (),
) -> None:
    """Validate that ``pad(tensordict, pad_size, ...)`` would succeed for every leaf without mutating anything.

    Walks the tensordict recursively (including ``LazyStackedTensorDict``
    constituents) and checks the per-leaf preconditions of
    ``torch.nn.functional.pad``: that each leaf has enough dimensions for the
    requested ``pad_size`` and that the resulting size on every padded dim is
    non-negative. Catches the realistic user-error class of failures before
    ``inplace=True`` has rebound any leaf.

    With ``inplace=True``, a tensordict whose batch size would change but
    cannot change in place (a file, a sub-tensordict, a ``TypedTensorDict``
    over a lazy stack) raises too, at the top or nested: padding it, or a
    tensordict that holds it, would raise or break it after the earlier
    leaves were padded. A sub-tensordict at the top raises its own error on
    the first write, and a lazy stack pads in place on its own.
    """
    resizes = inplace and any(
        pad_size[i] + pad_size[i + 1] for i in range(0, len(pad_size), 2)
    )
    if resizes and not tensordict._inplace_batch_size_change:
        raise NotImplementedError(
            "pad(inplace=True) changes the batch size, which a "
            f"{type(tensordict).__name__}"
            + (
                f" at key {prefix[0] if len(prefix) == 1 else prefix!r}"
                if prefix
                else ""
            )
            + " cannot do in place. Use inplace=False instead."
        )
    if is_non_tensor(tensordict):
        shape = tensordict.batch_size
        if not shape:
            return
        if len(pad_size) > 2 * len(shape):
            raise RuntimeError(
                f"pad_size of length {len(pad_size)} is too long for non-tensor "
                f"value with batch size {tuple(shape)}."
            )
        for i in range(len(pad_size) // 2):
            left, right = pad_size[2 * i], pad_size[2 * i + 1]
            if shape[i] + left + right < 0:
                raise RuntimeError(
                    f"Pad ({left}, {right}) on dim {i} of non-tensor value "
                    f"(size {shape[i]}) would produce a negative output size."
                )
        return

    if isinstance(tensordict, LazyStackedTensorDict):
        stack_dim = tensordict.stack_dim
        pairs = [
            (pad_size[2 * i], pad_size[2 * i + 1]) for i in range(len(pad_size) // 2)
        ]
        if stack_dim < len(pairs):
            non_stack_pairs = pairs[:stack_dim] + pairs[stack_dim + 1 :]
        else:
            non_stack_pairs = pairs
        constituent_pad_size: list[int] = [p for pair in non_stack_pairs for p in pair]
        if constituent_pad_size and any(p != 0 for p in constituent_pad_size):
            for td_i in tensordict.tensordicts:
                _pad_preflight(td_i, constituent_pad_size, inplace=inplace)
        return

    reverse_pad = list(pad_size[::-1])
    for i in range(0, len(reverse_pad), 2):
        reverse_pad[i], reverse_pad[i + 1] = reverse_pad[i + 1], reverse_pad[i]

    for key in tensordict.keys():
        tensor = tensordict._get_str(key, default=None)
        if tensor is None or _is_unbatched(tensor):
            continue
        if _is_tensor_collection(type(tensor)):
            if is_tensorclass(tensor) and not is_non_tensor(tensor):
                tensor = tensor._tensordict
            nested_key = prefix + (key,)
            if (
                resizes
                # a sub-tensordict holds sub-tensordicts: it raises on its own
                and not tensordict._lazy
                and tensor._lazy
                and not isinstance(tensor, LazyStackedTensorDict)
            ):
                raise NotImplementedError(
                    f"pad(inplace=True) changes the batch size, which a "
                    f"{type(tensor).__name__} at key "
                    f"{nested_key[0] if len(nested_key) == 1 else nested_key!r} "
                    "cannot do in place. Use inplace=False instead."
                )
            _pad_preflight(tensor, pad_size, inplace=inplace, prefix=nested_key)
            continue
        shape = _shape(tensor)
        cur_pad = reverse_pad
        if len(pad_size) < len(shape) * 2:
            cur_pad = [0] * (len(shape) * 2 - len(pad_size)) + reverse_pad
        _pad_check_leaf(key, shape, pad_size, cur_pad)


def _pad_check_leaf(
    key: str, shape: torch.Size, pad_size: Sequence[int], cur_pad: list[int]
) -> None:
    """Raise if ``F.pad`` of the leaf at ``key`` with widths ``cur_pad`` would fail."""
    if len(pad_size) > 2 * len(shape):
        raise RuntimeError(
            f"pad_size of length {len(pad_size)} is too long for leaf "
            f"{key!r} with shape {tuple(shape)}."
        )
    for i in range(0, len(cur_pad), 2):
        dim = len(shape) - 1 - (i // 2)
        left, right = cur_pad[i], cur_pad[i + 1]
        if shape[dim] + left + right < 0:
            raise RuntimeError(
                f"Pad ({left}, {right}) on dim {dim} of leaf {key!r} "
                f"(size {shape[dim]}) would produce a negative output size."
            )


def _pad_non_tensor(
    tensordict: TensorDictBase,
    pad_size: Sequence[int],
    *,
    inplace: bool = False,
) -> TensorDictBase:
    """Pad a ``NonTensorData`` / ``NonTensorStack`` along its leading batch dims.

    Non-tensor values cannot be filled with a numeric constant: the valid
    positions keep their original values and every pad slot holds a
    ``NonTensorData`` whose data is ``None``. Negative pad sizes crop, like
    :func:`torch.nn.functional.pad`.
    """
    pairs = [(pad_size[2 * i], pad_size[2 * i + 1]) for i in range(len(pad_size) // 2)]
    if all(left == 0 and right == 0 for left, right in pairs):
        return tensordict
    member_names = None
    if inplace and isinstance(tensordict, NonTensorStack):
        # the names that the members share, read before the pad swaps them
        try:
            for td in tensordict.tensordicts:
                if member_names is None:
                    member_names = td.names
                elif td.names != member_names:
                    member_names = None
                    break
        except (IndexError, ValueError):
            member_names = None
        if member_names is not None:
            # members that use a name twice (deprecated) are left as on main
            named = [name for name in member_names if name is not None]
            if len(set(named)) != len(named):
                member_names = None
    result = _pad_non_tensor_rec(tensordict, pairs)
    try:
        names = tensordict._maybe_names()
        if names is not None:
            # the pad slots are unnamed: give the whole result the input's names
            result.names = names
    except (IndexError, ValueError):
        # A stack without members, or names that differ between its members
        # or are used twice: leave the names as they are.
        pass
    if not inplace:
        return result
    if not isinstance(tensordict, NonTensorStack):
        raise RuntimeError(
            "pad(..., inplace=True) cannot preserve the identity of a "
            "NonTensorData input since the padded result is a NonTensorStack. "
            "Use inplace=False instead."
        )
    if tensordict.stack_dim == 0:
        new_tensordicts = result.tensordicts
    else:
        new_tensordicts = result.unbind(tensordict.stack_dim)
    tensordict.tensordicts[:] = new_tensordicts
    tensordict._change_batch_size(result.batch_size)
    if member_names is not None:
        # The new members may be unnamed: give them the names of the members
        # they replace, as an in-place pad of a dense tensordict keeps its
        # names. Members that already have them are left as they are.
        for td in tensordict.tensordicts:
            try:
                td_names = td.names
            except (IndexError, ValueError):
                # a new member may hold new, unnamed members itself
                td_names = None
            if td_names != member_names:
                try:
                    td.names = member_names
                except (IndexError, ValueError):
                    pass
    return tensordict


def _pad_non_tensor_rec(
    tensordict: TensorDictBase, pairs: list[tuple[int, int]]
) -> NonTensorStack:
    left, right = pairs[0]
    rest = pairs[1:]
    elements = list(tensordict.unbind(0))
    if rest and any(p != 0 for pair in rest for p in pair):
        elements = [_pad_non_tensor_rec(element, rest) for element in elements]
    if left < 0:
        elements = elements[-left:]
        left = 0
    if right < 0:
        elements = elements[: len(elements) + right]
        right = 0
    inner_shape = list(tensordict.batch_size[1:])
    for dim, (inner_left, inner_right) in enumerate(rest):
        inner_shape[dim] += inner_left + inner_right
    device = tensordict.device
    items = (
        [
            NonTensorData(data=None, batch_size=inner_shape, device=device)
            for _ in range(left)
        ]
        + elements
        + [
            NonTensorData(data=None, batch_size=inner_shape, device=device)
            for _ in range(right)
        ]
    )
    if not items:
        raise RuntimeError(
            "Padding a non-tensor value to a zero-sized batch dimension is not "
            "supported: a NonTensorStack cannot be empty."
        )
    return NonTensorStack(*items, stack_dim=0)


def _pad_filler_like(template: TensorDictBase, value: float) -> TensorDictBase:
    """Build a pad-slot constituent shaped like ``template``.

    Tensor leaves are filled with ``value``; non-tensor leaves hold ``None``
    (a non-tensor value cannot be filled with a numeric constant).
    """
    if is_non_tensor(template):
        return NonTensorData(
            data=None, batch_size=template.batch_size, device=template.device
        )
    filler = template.apply(lambda t: torch.full_like(t, value))
    for key in template.keys(True, True, is_leaf=_is_leaf_nontensor):
        leaf = template.get(key)
        if is_non_tensor(leaf):
            filler.set(
                key,
                NonTensorData(
                    data=None, batch_size=leaf.batch_size, device=leaf.device
                ),
            )
    return filler


def _with_batch_size(
    template: TensorDictBase, batch_size: Sequence[int]
) -> TensorDictBase:
    """Give a tensordict without leaves the batch size ``batch_size``.

    The sub-tensordicts get it too, followed by their own extra dims. The
    number of elements may change, which a reshape would not allow.
    """
    batch_dims = template.batch_dims
    return template._fast_apply(
        lambda nested: _with_batch_size(
            nested, (*batch_size, *nested.batch_size[batch_dims:])
        ),
        batch_size=batch_size,
        call_on_nested=True,
    )


def _pad_lazy_stack_inplace(
    tensordict: LazyStackedTensorDict,
    pad_size: Sequence[int],
    value: float,
    direct: bool,
) -> LazyStackedTensorDict:
    """In-place pad for a LazyStackedTensorDict.

    Pads each constituent along the non-stack dimensions in place, then grows
    the stack dimension by appending/prepending zero-filled copies of the edge
    constituents, or drops the edge constituents for a negative side. The
    lazy stack's identity is preserved.

    ``direct`` is true only for the stack that the caller pads with
    ``safe=True``: :func:`pad` passes its ``safe``, which its own recursive
    calls set to ``False``. It gates two things. With ``direct=True``, a
    negative side along the stack dim drops the members on that side,
    unpadded, if the stack is not locked, keeps at least one member, and
    the crop is not larger than it (with a pad of another dim, also if not
    compiling, one original member stays, and every member is a
    ``TensorDict`` that holds only tensors); and a pad of another dim, with
    no negative side along the stack dim or with the crop, pads a member
    that the stack holds at several places once, when not compiling and
    when every member is a ``TensorDict`` whose entries the pad replaces
    (tensors, ``NonTensorData``, unbatched entries). With ``direct=False``,
    every member stays and is padded once per place. ``direct`` has no
    default, as a default adds a guard to every compiled pad.
    """
    stack_dim = tensordict.stack_dim
    pairs = [(pad_size[2 * i], pad_size[2 * i + 1]) for i in range(len(pad_size) // 2)]

    if stack_dim < len(pairs):
        left, right = pairs[stack_dim]
        non_stack_pairs = pairs[:stack_dim] + pairs[stack_dim + 1 :]
    else:
        left, right = 0, 0
        non_stack_pairs = pairs

    constituent_pad_size: list[int] = [p for pair in non_stack_pairs for p in pair]

    # A negative side along the stack dim crops the members on that side.
    # Only unlocked stacks that keep at least one member, with a crop no
    # larger than the stack, are cropped: every other input is left as it
    # was. With a pad of another dim, the call must not be compiled, every
    # member must be a TensorDict that holds only tensors, so that the pad
    # below reaches each kept tensor once, and one of the original members
    # must stay, as the new members copy the shape of a padded edge member.
    pads_other_dims = any(constituent_pad_size)
    crops = (
        direct
        and (left < 0 or right < 0)
        and (
            not pads_other_dims
            or (
                not is_compiling()
                and all(
                    type(td_i) is TensorDict
                    and all(
                        isinstance(v, torch.Tensor) for v in td_i._tensordict.values()
                    )
                    for td_i in tensordict.tensordicts
                )
            )
        )
        and not tensordict.is_locked
        and len(tensordict.tensordicts) + left + right > 0
        and len(tensordict.tensordicts) + min(left, 0) + min(right, 0)
        >= (1 if pads_other_dims else 0)
    )

    if pads_other_dims:
        members = tensordict.tensordicts
        if crops:
            # Crop first: the members that the crop drops are not padded.
            members = members[max(-left, 0) : len(members) + min(right, 0)]
        # A stack can hold a tensordict at several places (stack[[0, 0]],
        # lazy_stack([td] * 2)): pad it once. Only for the stack the caller
        # pads, with no negative side along the stack dim unless it crops
        # (#3862), not under torch.compile, where id() would guard on every
        # member, and only for flat members: a nested tensordict, lazy stack
        # or NonTensorStack is padded in place, and two members could share
        # it.
        if (
            direct
            and (crops or (left >= 0 and right >= 0))
            and not is_dynamo_compiling()
            and len(set(map(id, members))) < len(members)
        ):
            distinct = list({id(td_i): td_i for td_i in members}.values())
            if all(
                type(td_i) is TensorDict
                and all(
                    type(v) is NonTensorData or not _is_tensor_collection(type(v))
                    for v in td_i._tensordict.values()
                )
                for td_i in distinct
            ):
                members = distinct
        for td_i in members:
            pad(td_i, constituent_pad_size, value, inplace=True, safe=False)

    if (left > 0 or right > 0) and not tensordict.tensordicts:
        raise RuntimeError(
            "Cannot pad along the stack dimension of an empty LazyStackedTensorDict: "
            "no template constituent is available to fill the new slots."
        )

    if right > 0:
        template = tensordict.tensordicts[-1]
        new_pads = [_pad_filler_like(template, value) for _ in range(right)]
        tensordict.tensordicts.extend(new_pads)
    if left > 0:
        template = tensordict.tensordicts[0]
        new_pads = [_pad_filler_like(template, value) for _ in range(left)]
        tensordict.tensordicts[:0] = new_pads

    new_batch_size = list(tensordict.batch_size)
    for i, (l, r) in enumerate(pairs):
        new_batch_size[i] += l + r
    # Built before the crop, so that a pad size that torch.Size rejects raises
    # before any member is dropped, as on main.
    new_batch_size = torch.Size(new_batch_size)
    if crops:
        # A side is either padded or cropped, so each crop drops only original
        # members.
        if left < 0:
            del tensordict.tensordicts[:-left]
        if right < 0:
            del tensordict.tensordicts[len(tensordict.tensordicts) + right :]
    tensordict._change_batch_size(new_batch_size)
    if (
        (((left > 0 or right > 0) and left >= 0 and right >= 0) or crops)
        and not is_dynamo_compiling()
        and hasattr(tensordict, "_consolidated")
    ):
        # The new members are not in the consolidated storage, or it still
        # holds the cropped ones: mark it stale, as memmap_() does, so that a
        # pickle or a move to another device holds the stack as it is now.
        # Mark this record and the records it links to, as
        # _mark_consolidated_stale() does, without its walk over every
        # member's lock parents.
        consolidated = tensordict._consolidated
        while consolidated is not None:
            consolidated["stale"] = True
            consolidated = consolidated.get("parent")
    return tensordict


def collate(
    batch: Any,
    *,
    pad_keys: Mapping[NestedKey, float] | None = None,
    nested_keys: Sequence[NestedKey] | None = None,
    mask_key: NestedKey | None = None,
) -> Any:
    """Collates a list of samples into a batch, for :class:`~torch.utils.data.DataLoader`.

    Pass it as ``collate_fn`` when the samples are tensordicts or
    tensorclasses, or tuples or dicts that hold them, such as
    ``(td, label)`` pairs. The default ``collate_fn`` of a ``DataLoader``
    stacks tensordicts and tensorclasses the same way; pass this function
    for the keyword arguments below (see :ref:`data-loading`).

    The samples are collated by the type of the first one:

    - tensordicts and tensorclasses go through
      :meth:`~tensordict.LazyStackedTensorDict.maybe_dense_stack`: the batch
      is a dense stack if the samples have the same keys and entry shapes,
      and a :class:`~tensordict.LazyStackedTensorDict` otherwise. A
      tensorclass keeps its type.
    - tensors go through :func:`torch.stack`.
    - mappings give a ``dict`` and tuples a tuple (a namedtuple keeps its
      type), with each entry collated across the samples.
    - anything else goes through :func:`torch.utils.data.default_collate`.

    The keyword arguments batch variable-length entries of the tensordicts
    and tensorclasses in the batch. Pass them with
    :func:`functools.partial` to get a ``collate_fn``. The entries they do
    not name are collated as above.

    Args:
        batch (list): the samples of one batch. Anything other than a
            non-empty list is returned as is, for example the tensordict
            that a batch sampler reads in one index operation.

    Keyword Args:
        pad_keys (Mapping[NestedKey, float], optional): the entries to pad,
            each mapped to its padding value. They are padded along their
            first dimension to the longest sample and stacked, as
            :func:`~tensordict.pad_sequence` does. Defaults to ``None``.
        nested_keys (sequence of NestedKey, optional): the entries to stack
            into nested tensors with the ``torch.jagged`` layout, whose first
            dimension is ragged. The other entries must then stack densely:
            name every entry that varies in length in ``pad_keys`` or
            ``nested_keys``. Defaults to ``None``.
        mask_key (NestedKey, optional): where to store the masks of the
            ``pad_keys`` entries: a tensordict with an entry for each of them
            that is ``True`` at the valid positions, as
            :func:`~tensordict.pad_sequence` builds with ``return_mask``. It
            must not be an entry of the samples. A tensorclass needs a field
            of that name. Requires ``pad_keys``. Defaults to ``None``, for no
            masks.

    With ``pad_keys``, the samples must have an empty batch size. These
    options do not support :class:`~tensordict.PersistentTensorDict` (h5)
    samples: call :meth:`~tensordict.TensorDictBase.to_tensordict` first.

    Returns:
        The collated batch.

    Raises:
        KeyError: if a sample has no entry for a key of ``pad_keys`` or
            ``nested_keys``.
        ValueError: if ``mask_key`` is given without ``pad_keys`` or names
            an entry of a sample, if a key is in both ``pad_keys`` and
            ``nested_keys``, if ``pad_keys`` is given for samples with batch
            dimensions, or if ``nested_keys`` is given and the other entries
            do not stack densely.

    Examples:
        >>> import torch
        >>> from torch.utils.data import DataLoader
        >>> from tensordict import TensorDict, collate
        >>> samples = [(TensorDict(x=torch.randn(3)), i) for i in range(10)]
        >>> td, label = next(iter(DataLoader(samples, batch_size=4, collate_fn=collate)))
        >>> td.batch_size, label
        (torch.Size([4]), tensor([0, 1, 2, 3]))
        >>> clouds = [TensorDict(points=torch.randn(n, 3)) for n in (5, 2, 7, 3)]
        >>> batch = next(iter(DataLoader(clouds, batch_size=4, collate_fn=collate)))
        >>> type(batch).__name__, batch.batch_size
        ('LazyStackedTensorDict', torch.Size([4]))

    Pad the token ids with the pad id of a tokenizer and the labels with
    ``-100``, keep a mask of the valid tokens, and stack the point clouds as
    jagged nested tensors:

        >>> from functools import partial
        >>> samples = [
        ...     TensorDict(
        ...         ids=torch.ones(n, dtype=torch.long),
        ...         labels=torch.ones(n, dtype=torch.long),
        ...         points=torch.randn(n + 1, 3),
        ...         score=torch.tensor(float(n)),
        ...     )
        ...     for n in (2, 3)
        ... ]
        >>> collate_fn = partial(
        ...     collate,
        ...     pad_keys={"ids": 7, "labels": -100},
        ...     nested_keys=["points"],
        ...     mask_key="mask",
        ... )
        >>> batch = next(iter(DataLoader(samples, batch_size=2, collate_fn=collate_fn)))
        >>> batch["ids"]
        tensor([[1, 1, 7],
                [1, 1, 1]])
        >>> batch["mask", "ids"]
        tensor([[ True,  True, False],
                [ True,  True,  True]])
        >>> batch["points"].is_nested, batch["score"]
        (True, tensor([2., 3.]))
    """
    if not isinstance(batch, list) or not batch:
        return batch
    first = batch[0]
    if _is_tensor_collection(type(first)):
        if pad_keys is None and nested_keys is None and mask_key is None:
            return LazyStackedTensorDict.maybe_dense_stack(batch)
        return _collate_keys(batch, pad_keys, nested_keys, mask_key)
    if isinstance(first, torch.Tensor):
        return torch.stack(batch)
    options = {"pad_keys": pad_keys, "nested_keys": nested_keys, "mask_key": mask_key}
    if isinstance(first, Mapping):
        return {
            key: collate([sample[key] for sample in batch], **options) for key in first
        }
    if isinstance(first, tuple):
        items = (collate(list(entries), **options) for entries in zip(*batch))
        if hasattr(first, "_fields"):
            return type(first)(*items)
        return tuple(items)
    return default_collate(batch)


def _collate_keys(
    batch: list,
    pad_keys: Mapping[NestedKey, float] | None,
    nested_keys: Sequence[NestedKey] | None,
    mask_key: NestedKey | None,
) -> Any:
    """Collates tensor collections, padding or nesting the named entries."""
    pad_keys = {unravel_key(key): value for key, value in (pad_keys or {}).items()}
    nested_keys = [unravel_key(key) for key in nested_keys or ()]
    if mask_key is not None and not pad_keys:
        raise ValueError("collate got a mask_key but no pad_keys to mask.")
    both = [key for key in nested_keys if key in pad_keys]
    if both:
        raise ValueError(
            f"collate got the keys {both} in both pad_keys and nested_keys."
        )
    if pad_keys and batch[0].batch_dims:
        raise ValueError(
            "collate(pad_keys=...) pads the first dim of each entry, which is a "
            f"batch dim of these samples (batch_size={batch[0].batch_size}). "
            "Give the samples an empty batch size, or call pad_sequence."
        )
    if (pad_keys or nested_keys) and _has_packed(batch[0]):
        _refuse_packed(
            batch[0].select(*pad_keys, *nested_keys, strict=False),
            "collate() with pad_keys or nested_keys",
            "Leave them out: collate() joins their rows without padding.",
        )
    if mask_key is not None:
        mask_key = unravel_key(mask_key)
    for sample in batch:
        keys = sample.keys(include_nested=True)
        for key in (*pad_keys, *nested_keys):
            if key not in keys:
                raise KeyError(f"collate got the key {key!r}, which a sample lacks.")
        if mask_key is not None and mask_key in keys:
            raise ValueError(
                f"collate got mask_key={mask_key!r}, which is an entry of a sample."
            )
    out = LazyStackedTensorDict.maybe_dense_stack(
        [sample.exclude(*pad_keys, *nested_keys) for sample in batch]
    )
    if nested_keys and isinstance(
        out._tensordict if is_tensorclass(out) else out, LazyStackedTensorDict
    ):
        raise ValueError(
            f"collate got nested_keys={nested_keys}, but the other entries of the "
            "samples differ in shape, so they stack lazily and the nested tensors "
            "could not be read back. Name the entries that vary in length in "
            "pad_keys or nested_keys."
        )
    if pad_keys:
        padded = pad_sequence(
            [
                (sample._tensordict if is_tensorclass(sample) else sample).select(
                    *pad_keys
                )
                for sample in batch
            ],
            padding_value=pad_keys,
            return_mask=False if mask_key is None else mask_key,
        )
        for key in pad_keys:
            out.set(key, padded.get(key))
        if mask_key is not None:
            out.set(mask_key, padded.get(mask_key))
    for key in nested_keys:
        out.set(key, _as_nested_tensor([sample.get(key) for sample in batch], None))
    return out


def pad_sequence(
    list_of_tensordicts: Sequence[T],
    pad_dim: int = 0,
    padding_value: float | Mapping[NestedKey, float] = 0.0,
    out: T | None = None,
    return_mask: bool | NestedKey = False,
    padding_side: str = "right",
) -> T:
    """Pads tensordicts to a common size along one dimension and stacks them densely.

    Use it to batch samples whose entries differ in size along one
    dimension, such as sequences of different lengths. Every entry is padded
    along ``pad_dim`` to the largest size among the inputs, then the inputs
    are stacked along a new first dimension. The inputs must have the same
    keys, and the entry shapes must match in every dimension other than
    ``pad_dim``. To keep the inputs unpadded, use
    :func:`~tensordict.lazy_stack` instead (see :ref:`stacking`).

    Args:
        list_of_tensordicts (list of TensorDictBase or tensorclass instances):
            the tensordicts to pad and stack.
        pad_dim (int, optional): the dimension of the entries to pad, counted
            from the first dimension of each entry (batch dimensions
            included). If it is a batch dimension, the batch size of the
            result is padded too. A negative ``pad_dim`` counts from the last
            dimension of each entry. If it lands on a batch dimension of some
            entries and on another dimension of others, the batch size is not
            padded, and, unless ``out`` is given, no entry may be longer along
            it than the batch of the first sample. Defaults to ``0``.
        padding_value (float or Mapping[NestedKey, float], optional): the
            value of the padded elements. A mapping gives the value of each
            entry by its key (``"a"`` or ``("a", "b")``), and the entries it
            does not name are padded with ``0``. A key of the mapping that
            names no entry of the inputs raises a ``KeyError``. The masks are
            always padded with ``False``. When ``pad_dim`` is a batch
            dimension, non-tensor entries hold ``None`` there instead, as with
            :func:`~tensordict.pad`. Defaults to ``0.0``.
        out (TensorDictBase, optional): a tensordict to write the result
            into. Defaults to ``None``.
        return_mask (bool or NestedKey, optional): if ``True``, the result has
            a ``"masks"`` entry. If ``return_mask`` is a nested key (a string
            or a tuple of strings), the masks are stored under that key. The
            masks entry is a tensordict with the structure of the stacked
            tensordict. Each of its entries is the mask of the valid values.
            If ``pad_dim`` is a batch dimension, the mask has the output's
            batch size. Otherwise, its shape is the output's batch size
            followed by the padded length, regardless of the feature
            dimension's position. Tensorclass inputs raise a
            ``RuntimeError``, and inputs that already hold an entry at the
            masks key raise a ``ValueError``. Use
            :func:`~tensordict.unpad_sequence` to turn
            the result back into the variable-length samples. Defaults to
            ``False``.
        padding_side (str, optional): ``"right"`` puts the padding after the
            data along ``pad_dim``, ``"left"`` puts it before, as
            ``get(key, as_padded_tensor=True, padding_side=...)`` does on a
            lazy stack. The masks mark the data positions on either side.
            Defaults to ``"right"``.

    Returns:
        A :class:`~tensordict.TensorDict` (or the tensorclass of the inputs)
        with batch size ``[len(list_of_tensordicts), *batch_size]``.

    Raises:
        RuntimeError: if ``list_of_tensordicts`` is empty, if the entry
            shapes differ in a dimension other than ``pad_dim``, or if
            ``return_mask`` is set for tensorclass inputs.
        KeyError: if ``padding_value`` is a mapping with a key that names no
            entry of the inputs.
        ValueError: if ``padding_side`` is neither ``"left"`` nor ``"right"``,
            or if a negative ``pad_dim`` lands on a batch dimension of some
            entries and on another dimension of others, and, with no ``out``,
            an entry is longer along it than the batch of the first sample.
        IndexError: if ``pad_dim`` is out of range for an entry.

    Examples:
        >>> import torch
        >>> from tensordict import TensorDict, pad_sequence
        >>> list_td = [
        ...     TensorDict({"a": torch.zeros((3, 8)), "b": torch.zeros((6, 8))}, batch_size=[]),
        ...     TensorDict({"a": torch.zeros((5, 8)), "b": torch.zeros((6, 8))}, batch_size=[]),
        ...     ]
        >>> padded_td = pad_sequence(list_td, return_mask=True)
        >>> padded_td["a"].shape, padded_td["b"].shape
        (torch.Size([2, 5, 8]), torch.Size([2, 6, 8]))
        >>> padded_td["masks", "a"].sum(-1)
        tensor([3, 5])

    A mapping pads each entry with its own value, for example the token ids
    with the pad id of a tokenizer and the labels with ``-100``:

        >>> samples = [
        ...     TensorDict(ids=torch.ones(n, dtype=torch.long), labels=torch.ones(n, dtype=torch.long))
        ...     for n in (2, 3)
        ... ]
        >>> padded = pad_sequence(samples, padding_value={"ids": 7, "labels": -100})
        >>> padded["ids"]
        tensor([[1, 1, 7],
                [1, 1, 1]])
        >>> padded["labels"]
        tensor([[   1,    1, -100],
                [   1,    1,    1]])
    """
    if not len(list_of_tensordicts):
        raise RuntimeError("list_of_tensordicts cannot be empty")
    _refuse_packed(
        list_of_tensordicts[0],
        "pad_sequence()",
        "Stack the samples with torch.stack, which joins the rows without padding.",
    )
    if padding_side not in ("left", "right"):
        raise ValueError(
            f"padding_side must be 'left' or 'right', got {padding_side!r}."
        )

    if return_mask and is_tensorclass(list_of_tensordicts[0]):
        raise RuntimeError(
            "Expected 'return_mask=False' when list_of_tensordicts contains "
            "tensorclasses, but got 'return_mask=True'. If you want masks, "
            "plase convert the tensorclasses to TensorDicts first."
        )

    if not isinstance(return_mask, bool):
        masks_key = unravel_key(return_mask)
        return_mask = True
    else:
        masks_key = "masks"
    if return_mask:
        # the masks would overwrite or mix with that entry (#3313)
        for td in list_of_tensordicts:
            if masks_key in td.keys(include_nested=True):
                raise ValueError(
                    f"pad_sequence would write its masks under {masks_key!r}, "
                    "which is an entry of the input tensordicts. Pass another "
                    "key as return_mask."
                )

    # check that all tensordict match
    update_batch_size = True
    max_seq_length = float("-inf")
    keys = _check_keys(list_of_tensordicts, leaves_only=True, include_nested=True)
    padding_values = None
    if isinstance(padding_value, Mapping):
        padding_values = {unravel_key(k): v for k, v in padding_value.items()}
        missing = [k for k in padding_values if k not in keys]
        if missing:
            raise KeyError(
                f"padding_value has keys {missing} that name no entry of the "
                f"tensordicts, whose entries are {sorted(keys, key=str)}."
            )
        padding_value = 0.0
    list_of_dicts = [{} for _ in range(len(list_of_tensordicts))]
    if return_mask:
        mask_keys = {key: unravel_key((masks_key, key)) for key in keys}
        # The mask of a sample is a view of this value: only the padded mask,
        # which is a copy, needs memory
        valid = torch.ones((), dtype=torch.bool)
    mask_pad_dims = {}
    # The batch dims that pad_dim lands on, counted in each entry
    leaf_batch_pad_dims = set()
    old_batch_size = list(list_of_tensordicts[0].batch_size)
    # An entry longer than the first sample's batch along a batch dim of it
    longer_entry = None
    for i, td in enumerate(list_of_tensordicts):
        if is_tensorclass(td):
            td = td._tensordict
        batch_size = td.batch_size

        for key in keys:
            item = td.get(key)
            list_of_dicts[i][key] = item
            if is_non_tensor(item):
                continue
            tensor_shape = item.shape

            if len(tensor_shape) == 0:
                raise RuntimeError("Cannot pad scalars")

            pos_pad_dim = pad_dim if pad_dim >= 0 else len(tensor_shape) + pad_dim
            if pos_pad_dim < 0:
                raise IndexError(
                    f"pad_dim={pad_dim} is out of range for the entry {key!r} "
                    f"of shape {tuple(tensor_shape)}."
                )

            # track the maximum sequence length to update batch_size accordingly
            if tensor_shape[pos_pad_dim] > max_seq_length:
                max_seq_length = tensor_shape[pos_pad_dim]

            # The mask should always contain the batch_size of the TensorDict
            mask_shape = batch_size

            # if the pad_dim is past the batch_size of the TensorDict, we need to add the new dimension to the mask
            if pos_pad_dim >= len(batch_size):
                mask_shape += torch.Size([tensor_shape[pos_pad_dim]])
                update_batch_size = False
            else:
                leaf_batch_pad_dims.add(pos_pad_dim)
            if (
                pos_pad_dim < len(old_batch_size)
                and tensor_shape[pos_pad_dim] > old_batch_size[pos_pad_dim]
            ):
                longer_entry = (key, pos_pad_dim)

            if return_mask:
                mask_key = mask_keys[key]
                mask_pad_dims[mask_key] = min(pos_pad_dim, len(batch_size))
                list_of_dicts[i][mask_key] = valid.expand(mask_shape)

    # Each mask key once, in the order of its first sample
    keys = list(keys) + list(mask_pad_dims)

    if leaf_batch_pad_dims and (len(leaf_batch_pad_dims) > 1 or not update_batch_size):
        # pad_dim lands on a batch dim of some entries and on another dim of
        # others, so the batch cannot be padded. That is fine if no entry is
        # longer than the first sample's batch along a batch dim.
        if pad_dim < 0 and longer_entry is not None and out is None:
            raise ValueError(
                f"pad_dim={pad_dim} counts from the last dim of each entry and "
                f"lands on batch dims {sorted(leaf_batch_pad_dims)}"
                + ("" if update_batch_size else " and on feature dims")
                + " of the entries, so the batch cannot be padded along it, "
                f"but the entry {longer_entry[0]!r} is longer than the batch "
                f"of the first sample along dim {longer_entry[1]}."
            )
        update_batch_size = False
    # The batch dim set to max_seq_length, if any: non-tensor entries are
    # padded along it too.
    batch_pad_dim = None
    if update_batch_size and len(old_batch_size) > 0:
        if max_seq_length == float("-inf"):
            # No tensor leaf: pad the non-tensor entries to the longest batch
            max_seq_length = max(td.batch_size[pad_dim] for td in list_of_tensordicts)
            batch_pad_dim = pad_dim % len(old_batch_size)
        else:
            (batch_pad_dim,) = leaf_batch_pad_dims
        old_batch_size[batch_pad_dim] = max_seq_length
    shape = [
        len(list_of_tensordicts),
    ] + old_batch_size

    if out is None:
        # The shell is filled in place below: tensorclass __post_init__ does
        # not run on it. Dynamo cannot set a ContextVar, so compiled code
        # still runs it.
        token = None if is_compiling() else _SKIP_TENSORCLASS_POST_INIT.set(True)
        try:
            out = _with_batch_size(
                list_of_tensordicts[0].empty(recurse=True), torch.Size(shape)
            )
        finally:
            if token is not None:
                _SKIP_TENSORCLASS_POST_INIT.reset(token)

    for key in keys:
        try:
            item0 = list_of_dicts[0][key]
            if _is_unbatched(item0):
                out.set(key, item0)
                continue
            items = [d[key] for d in list_of_dicts]
            if is_non_tensor(item0):
                if batch_pad_dim is not None and out.batch_dims > batch_pad_dim + 1:
                    # Pad the entries that are shorter than out along that
                    # dim, as pad does: original values, then None.
                    length = out.batch_size[batch_pad_dim + 1]
                    items = [
                        _pad_non_tensor(
                            item,
                            [0, 0] * batch_pad_dim
                            + (
                                [0, length - item.batch_size[batch_pad_dim]]
                                if padding_side == "right"
                                else [length - item.batch_size[batch_pad_dim], 0]
                            ),
                        )
                        if item.batch_size[batch_pad_dim] < length
                        else item
                        for item in items
                    ]
                out.set(key, TensorDict.lazy_stack(items))
                continue
            tensor_shape = item0.shape
            if key in mask_pad_dims:
                pos_pad_dim = mask_pad_dims[key]
            else:
                pos_pad_dim = pad_dim if pad_dim >= 0 else len(tensor_shape) + pad_dim
            if pos_pad_dim:
                items = [item.transpose(0, pos_pad_dim) for item in items]
            out.set(
                key,
                torch.nn.utils.rnn.pad_sequence(
                    items,
                    batch_first=True,
                    padding_value=False
                    if key in mask_pad_dims
                    else padding_value
                    if padding_values is None
                    else padding_values.get(key, padding_value),
                    padding_side=padding_side,
                ).transpose(1, pos_pad_dim + 1),
                inplace=True,
            )
        except Exception as err:
            raise RuntimeError(f"pad_sequence failed for key {key}") from err
    return out


def unpad_sequence(
    padded: TensorDictBase,
    mask: TensorDictBase | torch.Tensor | None = None,
    *,
    pad_dim: int = 0,
) -> LazyStackedTensorDict:
    """Splits a padded batch back into its variable-length samples.

    The inverse of :func:`~tensordict.pad_sequence` with
    ``return_mask=True``: each row of ``padded`` keeps, in every entry, the
    positions that the mask marks along ``pad_dim``. These must form one
    contiguous run per row, as the masks of :func:`~tensordict.pad_sequence`
    do. Left and right padding are both read from the mask. Non-tensor
    entries are kept as they are, except when ``pad_dim`` is a batch
    dimension: then they lose their pad slots too.

    The lengths are read on the host (``.tolist()``), which synchronizes
    with the device: this is meant for post-processing, not for compiled
    hot paths.

    Args:
        padded (TensorDictBase): the padded batch, with the samples along its
            first dimension.
        mask (TensorDictBase or torch.Tensor, optional): the valid positions.
            A tensordict holds one mask per entry, laid out as the masks of
            :func:`~tensordict.pad_sequence`. A boolean tensor of shape
            ``[len(padded), max_len]`` is used for every entry. If ``None``,
            the masks are read from the ``"masks"`` entry of ``padded``, and
            the result has no ``"masks"`` entry. When ``mask`` is given,
            every entry of ``padded`` is unpadded. Defaults to ``None``.

    Keyword Args:
        pad_dim (int, optional): the ``pad_dim`` given to
            :func:`~tensordict.pad_sequence`, counted from the first
            dimension of each sample's entries. Defaults to ``0``.

    Returns:
        A :class:`~tensordict.LazyStackedTensorDict` that stacks the samples
        along its first dimension. Each sample has the batch size of the
        original sample, and its entries are views of ``padded``.

    Raises:
        ValueError: if ``padded`` has no batch dimension, if ``mask`` is
            ``None`` and ``padded`` has no ``"masks"`` entry, if a tensor
            mask does not have shape ``[len(padded), max_len]``, or if the
            marked positions of a row are not contiguous.
        KeyError: if a mask tensordict has no mask for an entry of
            ``padded``.

    Examples:
        >>> import torch
        >>> from tensordict import TensorDict, pad_sequence, unpad_sequence
        >>> list_td = [
        ...     TensorDict({"a": torch.arange(3), "b": torch.zeros(3, 2)}, batch_size=[3]),
        ...     TensorDict({"a": torch.arange(5), "b": torch.ones(5, 2)}, batch_size=[5]),
        ... ]
        >>> padded = pad_sequence(list_td, return_mask=True, padding_side="left")
        >>> padded["a"]
        tensor([[0, 0, 0, 1, 2],
                [0, 1, 2, 3, 4]])
        >>> samples = unpad_sequence(padded)
        >>> samples[0]["a"]
        tensor([0, 1, 2])
        >>> [sample.batch_size for sample in samples.tensordicts]
        [torch.Size([3]), torch.Size([5])]
    """
    if not padded.batch_dims:
        raise ValueError(
            "unpad_sequence needs the samples along the first batch dimension "
            "of padded, which has none."
        )
    if mask is None:
        if "masks" not in padded.keys():
            raise ValueError(
                "unpad_sequence needs a mask: pass mask=..., or pad with "
                "pad_sequence(..., return_mask=True)."
            )
        mask = padded.get("masks")
        padded = padded.exclude("masks")
    elif isinstance(mask, torch.Tensor) and (
        mask.ndim != 2 or mask.shape[0] != padded.batch_size[0]
    ):
        raise ValueError(
            "A tensor mask must have shape [len(padded), max_len], got "
            f"{tuple(mask.shape)}."
        )
    # Batch dims of each sample
    batch_dims = padded.batch_dims - 1

    def bounds(key, pos_pad_dim, max_len):
        # The starts and lengths of the data along pad_dim, one per sample
        if isinstance(mask, torch.Tensor):
            if mask.shape[-1] != max_len:
                raise ValueError(
                    "A tensor mask must have shape [len(padded), max_len] = "
                    f"[{mask.shape[0]}, {max_len}], got {tuple(mask.shape)}."
                )
            m = mask
        else:
            # The masks of pad_sequence hold the batch dims, and the padded
            # dim after them if it is not a batch dim.
            m = mask.get(key, None)
            if m is None:
                raise KeyError(f"The mask has no entry for key {key!r} of padded.")
            m = m.movedim(min(pos_pad_dim, batch_dims) + 1, -1)
            if m.ndim > 2:
                m = m.flatten(1, -2).any(1)
        if m.shape[-1] == 0:
            # Every sample is empty along pad_dim
            return [0] * m.shape[0], [0] * m.shape[0]
        m = m.to(torch.uint8)
        # First and last marked positions and their count, in one sync
        starts, ends, lengths = torch.stack(
            (m.argmax(-1), m.shape[-1] - 1 - m.flip(-1).argmax(-1), m.sum(-1))
        ).tolist()
        if any(
            n and end - start + 1 != n for start, end, n in zip(starts, ends, lengths)
        ):
            raise ValueError(
                f"The mask{'' if key is None else f' of key {key!r}'} marks "
                "positions that are not "
                "contiguous in some row: unpad_sequence keeps one contiguous "
                "run per row."
            )
        return starts, lengths

    pad_dims = {}
    for key in padded.keys(True, True, is_leaf=_is_leaf_nontensor):
        item = padded.get(key)
        if is_non_tensor(item):
            continue
        pad_dims[key] = pad_dim if pad_dim >= 0 else item.ndim - 1 + pad_dim
    if batch_dims > 0 and all(pos < batch_dims for pos in pad_dims.values()):
        # The batch was padded too: slicing it unpads every entry
        batch_pad_dim = next(iter(pad_dims.values()), pad_dim % batch_dims)
        starts, lengths = bounds(
            next(iter(pad_dims), None),
            batch_pad_dim,
            padded.batch_size[batch_pad_dim + 1],
        )
        samples = [
            padded[i][(slice(None),) * batch_pad_dim + (slice(start, start + n),)]
            for i, (start, n) in enumerate(zip(starts, lengths))
        ]
    else:
        _refuse_packed(padded, "unpad_sequence()")
        key_bounds = {
            key: bounds(key, pos, padded.get(key).shape[pos + 1])
            for key, pos in pad_dims.items()
        }
        samples = []
        for i in range(padded.batch_size[0]):
            sample = padded[i]
            unpadded = {}
            for key, (starts, lengths) in key_bounds.items():
                item = sample.get(key)
                pos_pad_dim = pad_dims[key]
                if starts[i] != 0 or lengths[i] != item.shape[pos_pad_dim]:
                    unpadded[key] = item.narrow(pos_pad_dim, starts[i], lengths[i])
            if unpadded:
                # A new tensordict: the members of a lazy stack stay as they are
                sample = sample.exclude(*unpadded)
                for key, item in unpadded.items():
                    sample.set(key, item)
            samples.append(sample)
    return LazyStackedTensorDict(*samples, stack_dim=0)


def group_by(
    tensordict: T, key: NestedKey
) -> tuple[torch.Tensor | list[Any], tuple[T, ...]]:
    """Splits a tensordict into groups of rows that share the value of an entry.

    The rows are taken along the first batch dimension. ``groups[i]`` holds
    the rows whose entry ``key`` equals ``values[i]``, in their original
    order, as ``tensordict[tensordict[key] == values[i]]`` would for a
    one-dimensional entry. An entry with more dimensions than one value per
    row is compared row by row, as :func:`torch.unique` with ``dim=0`` does.

    The rows are gathered once and split into views of the gathered
    tensordict, instead of indexing it with one mask per group.

    The number of groups depends on the data, and the group sizes are read
    on the host (``.tolist()``), which synchronizes with the device: this
    function is meant for eager mode, not for compiled code.

    Args:
        tensordict (TensorDictBase or tensorclass instance): the tensordict to
            split. It needs at least one batch dimension.
        key (NestedKey): the entry to group the rows by. A tensor entry, or a
            non-tensor entry (for example a
            :class:`~tensordict.NonTensorStack` of strings) whose values are
            hashable and can be sorted.

    Returns:
        A ``(values, groups)`` tuple. ``values`` holds the sorted unique values
        of the entry: a tensor for a tensor entry, a list for a non-tensor
        entry (of tuples if each row holds several values). ``groups`` is a
        tuple of tensordicts of the type of ``tensordict``, one per value, in
        the same order.

    Raises:
        ValueError: if ``tensordict`` has no batch dimension.
        KeyError: if ``tensordict`` has no entry ``key``.
        TypeError: if the entry is a tensordict, or a non-tensor entry whose
            values cannot be hashed or sorted.

    Examples:
        >>> import torch
        >>> from tensordict import TensorDict, group_by
        >>> td = TensorDict(
        ...     uid=torch.tensor([2, 0, 2, 1, 0]),
        ...     reward=torch.arange(5.0),
        ...     batch_size=[5],
        ... )
        >>> values, groups = group_by(td, "uid")
        >>> values
        tensor([0, 1, 2])
        >>> [group["reward"] for group in groups]
        [tensor([1., 4.]), tensor([3.]), tensor([0., 2.])]
    """
    if not tensordict.batch_dims:
        raise ValueError(
            "group_by groups the rows along the first batch dimension of the "
            "tensordict, which has none."
        )
    # A tensorclass returns the content of its non-tensor entries, not the entries
    source = tensordict._tensordict if is_tensorclass(tensordict) else tensordict
    entry = source.get(key, None)
    if entry is None:
        raise KeyError(f"group_by: the tensordict has no entry {key!r}.")
    if is_non_tensor(entry):

        def as_hashable(row):
            return tuple(map(as_hashable, row)) if isinstance(row, list) else row

        rows = [as_hashable(row) for row in entry.tolist()]
        try:
            values = sorted(set(rows))
        except TypeError as err:
            raise TypeError(
                f"group_by: the values of the non-tensor entry {key!r} must be "
                "hashable and sortable."
            ) from err
        positions = {value: i for i, value in enumerate(values)}
        inverse = torch.tensor([positions[row] for row in rows], dtype=torch.long)
        counts = torch.bincount(inverse, minlength=len(values))
    elif isinstance(entry, torch.Tensor) and not _is_tensor_collection(type(entry)):
        values, inverse, counts = torch.unique(
            entry,
            sorted=True,
            return_inverse=True,
            return_counts=True,
            dim=0 if entry.ndim > 1 else None,
        )
    else:
        raise TypeError(
            f"group_by needs a tensor or non-tensor entry, but {key!r} holds a "
            f"{type(entry).__name__}."
        )
    order = torch.argsort(inverse, stable=True)
    groups = tensordict[order].split(counts.tolist(), dim=0)
    return values, tuple(groups)


def merge_tensordicts(
    *tensordicts: T,
    callback_exist: (
        Callable[[Any], Any] | Dict[NestedKey, Callable[[Any], Any]] | None
    ) = None,
) -> T:
    """Merges the entries of several tensordicts into a new tensordict.

    The result has the batch size of the first tensordict and every key of
    every input. The values are not copied. For a key that several inputs
    hold, the value comes from the first input that holds it, unless
    ``callback_exist`` combines them.

    Args:
        *tensordicts (TensorDictBase): the tensordicts to merge, at least two,
            or a ``RuntimeError`` is raised.

    Keyword Args:
        callback_exist (Callable or dict of NestedKey to Callable, optional):
            a function called as ``callback_exist(*values)`` for a leaf that
            every input holds; its result becomes the value of the leaf. A
            dict gives a function per key (``"a"`` or ``("a", "b")``), and
            the keys it lacks take the first value. Leaves that only some
            inputs hold, and non-tensor entries, always take the first value.
            Defaults to ``None``, which takes the first value for every key.

    Examples:
        >>> import torch
        >>> from tensordict import merge_tensordicts, TensorDict
        >>> td0 = TensorDict({"a": {"b0": 0}, "common": 0})
        >>> td1 = TensorDict({"a": {"b1": 1}, "f": 1, "common": 1})
        >>> td2 = TensorDict({"a": {"b2": 2}, "common": 2})
        >>> td = merge_tensordicts(td0, td1, td2)
        >>> list(td.keys(include_nested=True, leaves_only=True, sort=True))
        [('a', 'b0'), ('a', 'b1'), ('a', 'b2'), 'common', 'f']
        >>> td["common"]
        tensor(0)
        >>> td = merge_tensordicts(td0, td1, td2, callback_exist=lambda *v: torch.stack(v))
        >>> td["common"]
        tensor([0, 1, 2])

    """
    if len(tensordicts) < 2:
        raise RuntimeError(
            f"at least 2 tensordicts must be provided, got {len(tensordicts)}"
        )

    out = tensordicts[0].empty(recurse=True)
    key_list = set()
    # The keys of the non-tensor entries of the other tensordicts, which are
    # added at the end, with the tensordicts that hold them
    non_tensor = {}
    current = None

    def func(name, *vals):
        nonlocal key_list
        if type(vals[0]) is not torch.Tensor and is_non_tensor(vals[0]):
            if current is not tensordicts[0]:
                owners = non_tensor.setdefault(name, [])
                if not owners or owners[-1] is not current:
                    owners.append(current)
            return
        if name in key_list:
            return
        key_list.add(name)
        cb = (
            callback_exist
            if not isinstance(callback_exist, Mapping)
            else callback_exist.get(name)
        )
        if _check_packed_above(out, current, (name,)):
            _add_packed_above(out, current, name)
        if cb is not None and all(val is not None for val in vals):
            out.set(name, cb(*vals))
            return
        for val in vals:
            if val is not None:
                out.set(name, val)
                return

    for i in range(len(tensordicts)):
        if i > 0:
            tds = tensordicts[i + 1 :] + tensordicts[:i]
        else:
            tds = tensordicts[1:]
        current = tensordicts[i]
        tensordicts[i]._fast_apply(
            func,
            *tds,
            named=True,
            nested_keys=True,
            filter_empty=True,
            default=None,
            is_leaf=_is_leaf_nontensor,
        )
    # out has the non-tensor entries of tensordicts[0] (from empty()). Add those
    # of the others where nothing is on their path in out yet, so that the first
    # one wins and the entries set above stay. Lazy stacks (no entry for a key
    # that only some members hold) and tensorclasses (only their fields) in out
    # are left as they are.
    for name, owners in non_tensor.items():
        node, first = out, tensordicts[0]
        for subkey in (name,) if isinstance(name, str) else name:
            if is_tensorclass(node) or isinstance(node, LazyStackedTensorDict):
                break
            parent, node = node, node._get_str(subkey, None)
            if _is_tensor_collection(type(first)):
                first = first._get_str(subkey, None)
            else:
                first = None
            if node is not None and node is first:
                # An entry of tensordicts[0] that empty() does not copy (all but
                # an exact TensorDict): do not write into it
                break
            if node is None or _is_leaf_nontensor(type(node)):
                break
        if node is None:
            for td in owners:
                # For a lazy stack, get() stacks the values of the members
                val = td.get(name, None)
                if val is not None:
                    try:
                        # As before, leave out a value that out cannot take
                        # (a stack of another batch size, other dim names)
                        val = parent._validate_value(val, check_shape=True)
                    except (RuntimeError, ValueError):
                        break
                    out.set(name, val)
                    break
    return out


def dense_stack_tds(
    td_list: Sequence[TensorDictBase] | LazyStackedTensorDict,
    dim: int | None = None,
) -> T:
    """Stacks a list of tensordicts, or the tensordicts of a lazy stack, densely if possible.

    Use it to turn a :class:`~tensordict.LazyStackedTensorDict` into a dense
    :class:`~tensordict.TensorDict` when its tensordicts have the same keys
    and entry shapes. It is useful when the tensordicts are lazy stacks
    themselves, or hold lazy stacks among their nested entries: then
    ``lazy_stack(td_list).to_tensordict()`` is not possible. This function
    calls :func:`~tensordict.maybe_dense_stack`. So if the tensordicts have
    different keys or entry shapes at the top level, the result is a
    :class:`~tensordict.LazyStackedTensorDict`. See :ref:`stacking`.

    Args:
        td_list (list of TensorDictBase, or LazyStackedTensorDict): the
            tensordicts to stack. A :class:`~tensordict.TensorDict` is
            returned unchanged.
        dim (int, optional): the dimension to stack them along. Required if
            ``td_list`` is a list: without it, a ``ValueError`` is raised.
            Ignored if ``td_list`` is a
            :class:`~tensordict.LazyStackedTensorDict`, whose ``stack_dim`` is
            used. Defaults to ``None``.

    Returns:
        A :class:`~tensordict.TensorDict` (or the class of the stacked
        tensordicts) if they can be stacked densely, a
        :class:`~tensordict.LazyStackedTensorDict` otherwise.

    Examples:
        >>> import torch
        >>> from tensordict import TensorDict, lazy_stack
        >>> from tensordict import assert_allclose_td, dense_stack_tds
        >>> td0 = TensorDict({"a": torch.zeros(3)})
        >>> td1 = TensorDict({"a": torch.zeros(4), "b": torch.zeros(2)})
        >>> td_lazy = lazy_stack([td0, td1], dim=0)
        >>> td_container = TensorDict({"lazy": td_lazy})
        >>> td_container_clone = td_container.clone()
        >>> td_stack = lazy_stack([td_container, td_container_clone], dim=0)
        >>> td_dense = dense_stack_tds(td_stack)  # uses the stack_dim of td_stack
        >>> type(td_dense).__name__, td_dense.batch_size
        ('TensorDict', torch.Size([2]))

        The nested lazy stack is now stacked along its dimension ``1``, and
        each of its tensordicts keeps its own keys:

        >>> td_dense["lazy"].stack_dim
        1
        >>> td_dense["lazy"][:, 1]["b"].shape
        torch.Size([2, 2])

        Passing the list of tensordicts and ``dim`` gives the same result:

        >>> assert_allclose_td(td_dense, dense_stack_tds([td_container, td_container_clone], dim=0))
        True

    """
    if isinstance(td_list, LazyStackedTensorDict):
        dim = td_list.stack_dim
        td_list = td_list.tensordicts
    elif isinstance(td_list, TensorDict):
        # then it is already dense
        return td_list
    elif dim is None:
        raise ValueError(
            "If a list of tensordicts is provided, stack_dim must not be None"
        )
    shape = list(td_list[0].shape)
    shape.insert(dim, len(td_list))

    return TensorDict.maybe_dense_stack(td_list, dim=dim)


def make_tensordict(
    input_dict: dict[str, CompatibleType] | None = None,
    batch_size: Sequence[int] | torch.Size | int | None = None,
    device: DeviceType | None = None,
    auto_batch_size: bool | None = None,
    **kwargs: CompatibleType,  # source
) -> TensorDict:
    """Returns a tensordict built from a dict or from keyword arguments.

    Same as :meth:`tensordict.TensorDict.from_dict`. Nested dicts become
    nested tensordicts. With ``auto_batch_size=True``, each nested tensordict
    gets the largest batch size that its own entries share, which starts with
    the batch size of its parent.

    Args:
        input_dict (dict or TensorDictBase, optional): the entries. Its
            entries are added to those of ``**kwargs`` and replace them on a
            shared key. Defaults to ``None``.
        batch_size (torch.Size, list of int or int, optional): the batch size
            of the result: the leading dimensions that all its entries share.
            Defaults to ``None``, which gives ``[]`` unless
            ``auto_batch_size`` is ``True``.
        device (torch.device, str or int, optional): the device of the
            result. Leaves on another device are moved to it. Defaults to
            ``None``, which leaves each leaf where it is.
        auto_batch_size (bool, optional): if ``True`` and ``batch_size`` is
            not given, sets the batch size to the largest leading shape that
            all the entries share. Defaults to ``None``, which does not.
        **kwargs: the entries, as keyword arguments.

    Examples:
        >>> import torch
        >>> from tensordict import make_tensordict
        >>> td = make_tensordict(a=torch.zeros(3, 4), b=torch.zeros(3))
        >>> td.batch_size
        torch.Size([])
        >>> td = make_tensordict(
        ...     {"a": torch.zeros(3), "b": {"c": torch.zeros(3, 4)}}, auto_batch_size=True
        ... )
        >>> td.batch_size, td["b"].batch_size
        (torch.Size([3]), torch.Size([3, 4]))
    """
    if input_dict is not None:
        kwargs.update(input_dict)
    return TensorDict.from_dict(
        kwargs, batch_size=batch_size, device=device, auto_batch_size=auto_batch_size
    )
