# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import os
from typing import Any

from torch.utils._contextlib import _DecoratorContextManager

__all__ = [
    "_REPR_OPTIONS",
    "capture_non_tensor_stack",
    "get_printoptions",
    "lazy_legacy",
    "list_to_stack",
    "set_capture_non_tensor_stack",
    "set_lazy_legacy",
    "set_list_to_stack",
    "set_printoptions",
]


_TRUE_VALUES = ("y", "yes", "t", "true", "on", "1")
_FALSE_VALUES = ("n", "no", "f", "false", "off", "0")


def _strtobool(val: str) -> bool:
    val = val.lower()
    if val in _TRUE_VALUES:
        return True
    if val in _FALSE_VALUES:
        return False
    raise ValueError(f"invalid truth value {val!r}")


_REPR_OPTIONS = {
    "show_batch_size": True,
    "show_device": True,
    "show_is_shared": True,
    "show_shape": True,
    "show_field_device": True,
    "show_dtype": True,
    "show_field_is_shared": True,
    "show_grad": False,
    "show_is_contiguous": False,
    "show_is_view": False,
    "show_storage_size": False,
    "plain": False,
    "sort_keys": "alphabetical",
    "compact": True,
    "html": True,
}

_REPR_OPTIONS_KEYS = frozenset(_REPR_OPTIONS)

# The options that the compact form ignores: passing one without ``compact``
# turns the compact form off (#3240).
_DETAILED_ONLY_OPTIONS = frozenset(
    {
        "show_is_shared",
        "show_shape",
        "show_field_device",
        "show_field_is_shared",
        "show_grad",
        "show_is_contiguous",
        "show_is_view",
        "show_storage_size",
        "plain",
    }
)

_VERBOSE_FALSE_OVERRIDES = {
    "show_device": False,
    "show_is_shared": False,
    "show_field_device": False,
    "show_dtype": False,
    "show_field_is_shared": False,
}


class set_printoptions(_DecoratorContextManager):
    """Sets the options that control what the repr of a tensordict shows.

    Use it as a context manager or a decorator to change the options for a
    block of code; the previous options come back at the end of the block.
    Call ``set_printoptions(...).set()`` to change them for the rest of the
    program. The options that are not passed keep their current value.
    :ref:`printing` describes every option with examples, and
    :func:`~tensordict.get_printoptions` returns the current values.

    Keyword Args:
        verbose (bool, optional): if ``False``, hides the device, dtype and
            ``is_shared`` attributes, unless a keyword argument sets them.
            Defaults to ``True``.
        **kwargs: the options to set: ``show_batch_size``, ``show_device``,
            ``show_is_shared``, ``show_shape``, ``show_field_device``,
            ``show_dtype``, ``show_field_is_shared``, ``show_grad``,
            ``show_is_contiguous``, ``show_is_view``, ``show_storage_size``,
            ``plain``, ``sort_keys``, ``compact`` and ``html``. ``compact=True``,
            the default, prints each entry as its dtype and its feature
            dimensions (``f32[3]``); ``compact=False`` prints each entry as a
            ``Tensor(...)`` line with its full shape, device, dtype and
            ``is_shared``. The options that only the detailed form uses
            (``show_is_shared``, ``show_shape``, ``show_field_device``,
            ``show_field_is_shared``, ``show_grad``, ``show_is_contiguous``,
            ``show_is_view``, ``show_storage_size`` and ``plain``) also set
            ``compact=False`` when ``compact`` is not passed; with an
            explicit ``compact=True``, the compact form ignores them.
            Neither form reads tensor data to print it (:ref:`printing` lists
            the exceptions, such as ``plain=True``, which prints statistics
            of the values). The detailed form prints the value of each
            non-tensor entry (``NonTensorData``, ``NonTensorStack``), so it
            reads the non-tensor entries of an h5 or zarr file
            (:class:`~tensordict.PersistentTensorDict`).
            ``html=False`` turns off the HTML display of notebooks; with
            ``compact=False``, a notebook shows the detailed text instead of
            the HTML tree.

    Raises:
        TypeError: if an option is unknown.

    Examples:
        >>> import torch
        >>> from tensordict import TensorDict, set_printoptions
        >>> td = TensorDict(a=torch.zeros(3), batch_size=[3])
        >>> print(td)
        TensorDict(batch_size=[3], fields={a: f32[]})
        >>> with set_printoptions(compact=False, verbose=False):
        ...     print(td)
        TensorDict(
            fields={
                a: Tensor(shape=torch.Size([3]))},
            batch_size=torch.Size([3]))

    """

    def __init__(self, *, verbose: bool = True, **kwargs) -> None:
        super().__init__()
        unknown = set(kwargs) - _REPR_OPTIONS_KEYS
        if unknown:
            raise TypeError(
                f"Unknown printoptions: {unknown}. Valid options: {sorted(_REPR_OPTIONS_KEYS)}"
            )
        if "compact" not in kwargs and not _DETAILED_ONLY_OPTIONS.isdisjoint(kwargs):
            kwargs["compact"] = False
        if not verbose:
            merged = dict(_VERBOSE_FALSE_OVERRIDES)
            merged.update(kwargs)
            kwargs = merged
        self._kwargs = kwargs

    def clone(self) -> set_printoptions:
        # Copy the resolved options instead of passing them to __init__ again:
        # the verbose=False defaults in them would turn compact off.
        new = type(self).__new__(type(self))
        new._kwargs = dict(self._kwargs)
        return new

    def __enter__(self) -> None:
        self.set()

    def set(self) -> None:
        """Applies the options for the rest of the program."""
        self._old = dict(_REPR_OPTIONS)
        _REPR_OPTIONS.update(self._kwargs)

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        _REPR_OPTIONS.update(self._old)


def get_printoptions() -> dict:
    """Returns the current print options of tensordicts as a dict.

    The keys are the options of :class:`~tensordict.set_printoptions`. See
    :ref:`printing`.

    Examples:
        >>> from tensordict import get_printoptions
        >>> get_printoptions()["show_dtype"]
        True

    """
    return dict(_REPR_OPTIONS)


def _check_env_mode(name: str, removed: tuple[str, ...], message: str) -> None:
    # Raises at import if the environment variable asks for a removed mode
    value = os.environ.get(name)
    if value is not None and value.lower() in removed:
        raise ValueError(f"{name}={value}: {message}")


_LAZY_LEGACY_REMOVED = (
    "TensorDict 0.17 removed the legacy lazy mode. Shape operations such as "
    "unsqueeze and permute always return a tensordict, and torch.stack stacks "
    "densely: use lazy_stack to build a lazy stack."
)
_CAPTURE_NONTENSOR_STACK_REMOVED = (
    "TensorDict 0.17 removed the capture of identical non-tensor data. Use "
    "NonTensorStack.data to get the single value of a stack of identical values."
)
_LIST_TO_STACK_REMOVED = (
    "TensorDict 0.17 always stores a list as a stack. Use "
    "td.set_non_tensor(key, value) to store it as one value."
)

_check_env_mode("LAZY_LEGACY_OP", _TRUE_VALUES, _LAZY_LEGACY_REMOVED)
_check_env_mode(
    "CAPTURE_NONTENSOR_STACK", _TRUE_VALUES, _CAPTURE_NONTENSOR_STACK_REMOVED
)
_check_env_mode("LIST_TO_STACK", _FALSE_VALUES, _LIST_TO_STACK_REMOVED)
_check_env_mode(
    "TD_GET_DEFAULTS_TO_NONE",
    _FALSE_VALUES,
    "TensorDict 0.17 removed this variable: get() returns None for a missing key. "
    "Use td[key] to raise a KeyError.",
)


class _OnlyMode(_DecoratorContextManager):
    # The setter of an option that has one mode left, so that it does nothing

    def __init__(self, mode: bool) -> None:
        super().__init__()
        self.mode = mode

    def clone(self) -> _OnlyMode:
        return type(self)(self.mode)

    def __enter__(self) -> None:
        pass

    def set(self) -> None:
        """Does nothing."""

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        pass


class set_lazy_legacy(_OnlyMode):
    """Does nothing: TensorDict 0.17 removed the legacy lazy mode.

    Shape operations such as :meth:`~tensordict.TensorDictBase.unsqueeze` and
    :meth:`~tensordict.TensorDictBase.permute` always return a tensordict, and
    :func:`torch.stack` stacks densely. ``set_lazy_legacy(False)`` stays valid as
    a context manager, a decorator, and with ``.set()``, for code that runs with
    older versions too. Use :func:`~tensordict.lazy_stack` to build a lazy stack.

    Args:
        mode (bool): must be ``False``.

    Raises:
        ValueError: if ``mode`` is ``True``.
    """

    def __init__(self, mode: bool) -> None:
        if mode:
            raise ValueError(f"set_lazy_legacy(True): {_LAZY_LEGACY_REMOVED}")
        super().__init__(mode)


def lazy_legacy(allow_none=False):
    """Returns ``False``: TensorDict 0.17 removed the legacy lazy mode.

    See :class:`~tensordict.set_lazy_legacy`.

    Args:
        allow_none (bool, optional): ignored. Defaults to ``False``.

    Examples:
        >>> from tensordict import lazy_legacy
        >>> lazy_legacy()
        False
    """
    return False


class set_capture_non_tensor_stack(_OnlyMode):
    """Does nothing: a stack of identical non-tensor data is always a stack.

    :func:`torch.stack` of :class:`~tensordict.NonTensorData` returns a
    :class:`~tensordict.NonTensorStack`, even when all the values are equal.
    TensorDict 0.17 removed the mode that gave a single
    :class:`~tensordict.NonTensorData`. ``set_capture_non_tensor_stack(False)`` stays valid as a
    context manager, a decorator, and with ``.set()``, for code that runs with
    older versions too. Use :attr:`NonTensorStack.data
    <tensordict.NonTensorStack.data>` to get the single value of a stack of
    identical values.

    Args:
        mode (bool): must be ``False``.

    Raises:
        ValueError: if ``mode`` is ``True``.

    Examples:
        >>> import torch
        >>> from tensordict import NonTensorData
        >>> stack = torch.stack([NonTensorData("a"), NonTensorData("a")])
        >>> type(stack).__name__, stack.data
        ('NonTensorStack', 'a')
    """

    def __init__(self, mode: bool) -> None:
        if mode:
            raise ValueError(
                f"set_capture_non_tensor_stack(True): {_CAPTURE_NONTENSOR_STACK_REMOVED}"
            )
        super().__init__(mode)


def capture_non_tensor_stack(allow_none=False):
    """Returns ``False``: stacking identical non-tensor data gives a stack, not one value.

    See :class:`~tensordict.set_capture_non_tensor_stack`.

    Args:
        allow_none (bool, optional): ignored. Defaults to ``False``.

    Examples:
        >>> from tensordict import capture_non_tensor_stack
        >>> capture_non_tensor_stack()
        False
    """
    return False


class set_list_to_stack(_OnlyMode):
    """Does nothing: a list assigned to a key is always stored as a stack.

    ``td[key] = ["a", "b"]`` stores a :class:`~tensordict.NonTensorStack` with
    one value per element along the first batch dimension. TensorDict 0.17
    removed the mode that stored the list as one value.
    ``set_list_to_stack(True)`` stays valid as a context manager, a decorator,
    and with ``.set()``, for code that runs with older versions too. Use
    :meth:`td.set_non_tensor(key, value) <tensordict.TensorDictBase.set_non_tensor>`
    to store a list as one value.

    Args:
        mode (bool): must be ``True``.

    Raises:
        ValueError: if ``mode`` is ``False``.

    Examples:
        >>> from tensordict import TensorDict
        >>> td = TensorDict(batch_size=[2])
        >>> td["x"] = ["a", "b"]
        >>> type(td.get("x")).__name__, td["x"]
        ('NonTensorStack', LinkedList(['a', 'b']))
    """

    def __init__(self, mode: bool) -> None:
        if not mode:
            raise ValueError(f"set_list_to_stack(False): {_LIST_TO_STACK_REMOVED}")
        super().__init__(mode)


def list_to_stack(allow_none=False):
    """Returns ``True``: assigning a list to a key stores a :class:`~tensordict.NonTensorStack`.

    See :class:`~tensordict.set_list_to_stack`.

    Args:
        allow_none (bool, optional): ignored. Defaults to ``False``.

    Examples:
        >>> from tensordict import list_to_stack
        >>> list_to_stack()
        True
    """
    return True


for _name in __all__:
    _obj = globals()[_name]
    if hasattr(_obj, "__module__"):
        _obj.__module__ = "tensordict.utils"
