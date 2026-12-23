# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import functools
import inspect
import os
from enum import Enum
from typing import Any, Callable

import torch
from tensordict._deprecation import deprecated_attributes
from tensordict._nestedkey import NestedKey
from tensordict.utils import (
    _ContextManager,
    _IN_THREAD,
    _KEEPS_MODE,
    _MAX_OPEN_BLOCKS,
    _ModeManager,
    _PROCESS_WIDE,
    _strtobool,
    _UNSET_MODE,
    unravel_key_list,
)
from torch import nn
from torch.compiler import is_compiling, is_dynamo_compiling
from torch.utils._contextlib import _DecoratorContextManager

_dispatch_tdnn_modules = _ContextManager(
    default=_strtobool(os.environ.get("DISPATCH_TDNN_MODULES", "True"))
)

__all__ = [
    "mappings",
    "inv_softplus",
    "biased_softplus",
    "expln",
    "add_custom_mapping",
    "set_skip_existing",
    "skip_existing",
    "composite_lp_aggregate",
    "set_composite_lp_aggregate",
]

_skip_existing = _ModeManager(
    default=False, what="skip-existing mode", setter="set_skip_existing"
)


# The largest whole number whose exp is finite in each dtype
_EXP_LIMIT = {
    torch.float16: 11,
    torch.bfloat16: 88,
    torch.float32: 88,
    torch.float64: 709,
}


def inv_softplus(bias: float | torch.Tensor) -> float | torch.Tensor:
    """Returns the input of the softplus function that gives ``bias``: ``log(exp(bias) - 1)``.

    ``exp(bias) - 1`` is clamped to ``1e-6`` or more, so that the result is
    finite for ``bias <= 0``.

    Args:
        bias (float or torch.Tensor): the output of the softplus function.

    Returns:
        A float for a float input, else a tensor.

    Examples:
        >>> import torch
        >>> from tensordict.nn import inv_softplus
        >>> inv_softplus(torch.tensor([1.0, 2.0]))
        tensor([0.5413, 1.8546])
        >>> torch.nn.functional.softplus(inv_softplus(torch.tensor([1.0, 2.0])))
        tensor([1., 2.])
    """
    is_tensor = True
    if not isinstance(bias, torch.Tensor):
        is_tensor = False
        number, bias = bias, torch.tensor(bias)
        # type(), not isinstance(): an np.float64 is a float, but its tensor is
        # float64 under any default dtype
        if type(number) in (int, float):
            dtype = torch.get_default_dtype()
            if number >= _EXP_LIMIT[dtype]:
                # exp(bias) can overflow, and log(exp(bias) - 1) rounds to bias (#3992)
                return bias.to(dtype).item()
            return bias.expm1().clamp_min(1e-6).log().item()
    if not (bias.is_floating_point() or bias.is_complex()):
        bias = bias.to(torch.get_default_dtype())
    # The same for the entries of a tensor. The 0 in their place gives them a
    # finite log, whose gradient torch.where drops: it would be nan
    large = bias.expm1().isinf()
    small = bias.masked_fill(large, 0)
    out = torch.where(large, bias, small.expm1().clamp_min(1e-6).log())
    if not is_tensor and out.numel() == 1:
        return out.item()
    return out


class biased_softplus(nn.Module):
    """A softplus shifted so that it returns ``bias`` for a zero input and stays above ``min_val``.

    The module computes ``softplus(x + inv_softplus(bias - min_val)) + min_val``.
    :func:`mappings` returns it for the keys ``"biased_softplus_{bias}"``
    and ``"biased_softplus_{bias}_{min_val}"``.

    Args:
        bias (float): the output for a zero input.
        min_val (float, optional): the lower bound of the output. Defaults to ``0.01``.

    Examples:
        >>> import torch
        >>> from tensordict.nn import biased_softplus
        >>> f = biased_softplus(1.0)
        >>> f(torch.zeros(2))
        tensor([1., 1.])
    """

    def __init__(self, bias: float, min_val: float = 0.01) -> None:
        super().__init__()
        self.bias = inv_softplus(bias - min_val)
        self.min_val = min_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.softplus(x + self.bias) + self.min_val


def expln(x):
    """Maps real numbers to positive numbers: ``exp(x)`` for ``x <= 0``, ``log1p(x) + 1`` for ``x > 0``.

    The function is smooth, and grows like a logarithm for large inputs. It
    comes from Rückstieß et al., "State-Dependent Exploration for Policy
    Gradient Methods" (ECML 2008,
    https://people.idsia.ch/~juergen/ecml2008rueckstiess.pdf).
    :func:`~tensordict.nn.mappings` returns it for ``"expln"``.

    Args:
        x (torch.Tensor): the input.

    Returns:
        A new tensor with the shape of ``x``.

    Examples:
        >>> import torch
        >>> from tensordict.nn.utils import expln
        >>> expln(torch.tensor([-1.0, 0.0, 1.0]))
        tensor([0.3679, 1.0000, 1.6931])
    """
    out = torch.empty_like(x)
    idx_neg = x <= 0
    out[idx_neg] = x[idx_neg].exp()
    out[~idx_neg] = x[~idx_neg].log1p() + 1
    return out


_MAPPINGS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "softplus": torch.nn.functional.softplus,
    "exp": torch.exp,
    "relu": torch.relu,
    "biased_softplus": biased_softplus(1.0),
    "none": lambda x: x,
    "expln": expln,
}


def mappings(key: str) -> Callable:
    """Returns the function named by ``key``, which maps a tensor elementwise, for example to positive values.

    Modules such as :class:`~tensordict.nn.NormalParamExtractor` use it to
    turn the output of a network into a scale. All the functions except
    ``"none"`` (the identity) map real numbers to non-negative numbers.
    ``"relu"`` can return 0, the others return positive numbers.

    Args:
        key (str): one of ``"softplus"``, ``"exp"``, ``"relu"``,
            ``"expln"`` (see :func:`~tensordict.nn.utils.expln`),
            ``"biased_softplus"`` (a :class:`biased_softplus` with
            ``bias=1.0``), ``"none"``, or a name added with
            :func:`add_custom_mapping`. ``"biased_softplus_{bias}"`` and
            ``"biased_softplus_{bias}_{min_val}"`` return a
            :class:`biased_softplus` with these arguments, for example
            ``"biased_softplus_2.0_0.1"``.

    Returns:
        A callable that takes a tensor and returns a tensor.

    Raises:
        NotImplementedError: if ``key`` is not a known name.
        ValueError: if a ``"biased_softplus_..."`` key does not have the form
            ``"biased_softplus_{bias}"`` or ``"biased_softplus_{bias}_{min_val}"``.

    Examples:
        >>> import torch
        >>> from tensordict.nn import mappings
        >>> mappings("exp")(torch.zeros(2))
        tensor([1., 1.])
        >>> mappings("biased_softplus_2.0_0.1")(torch.zeros(2))
        tensor([2., 2.])
    """
    if key in _MAPPINGS:
        return _MAPPINGS[key]
    elif key.startswith("biased_softplus"):
        stripped_key = key.split("_")
        if len(stripped_key) == 3:
            return biased_softplus(float(stripped_key[-1]))
        elif len(stripped_key) == 4:
            return biased_softplus(
                float(stripped_key[-2]), min_val=float(stripped_key[-1])
            )
        else:
            raise ValueError(f"Invalid number of args in  {key}")

    else:
        raise NotImplementedError(f"Unknown mapping {key}")


def add_custom_mapping(name: str, mapping: Callable[[torch.Tensor], torch.Tensor]):
    """Registers ``mapping`` under ``name``, so that :func:`mappings` returns it.

    The name can then be passed wherever a module takes a mapping name, such
    as the ``scale_mapping`` argument of
    :class:`~tensordict.nn.NormalParamExtractor`. A name that exists already
    is replaced.

    Args:
        name (str): the name of the mapping.
        mapping (Callable): a function that takes a tensor and returns a
            tensor of the same shape.

    Examples:
        >>> import torch
        >>> from tensordict.nn import add_custom_mapping, NormalParamExtractor
        >>> add_custom_mapping("my_mapping", lambda x: torch.zeros_like(x))
        >>> npe = NormalParamExtractor(scale_mapping="my_mapping", scale_lb=0.0)
        >>> npe(torch.randn(10))[1]
        tensor([0., 0., 0., 0., 0.])
    """
    _MAPPINGS[name] = mapping


class set_skip_existing(_DecoratorContextManager):
    """Makes modules skip their computation when their outputs are already in the tensordict.

    As a context manager, it sets the value that :func:`skip_existing`
    returns inside the block. :class:`~tensordict.nn.TensorDictModule`,
    :class:`~tensordict.nn.TensorDictSequential` and the probabilistic
    modules read that value: when it is on, a module whose ``out_keys`` are
    all in the input returns the input without running. A module whose
    ``in_keys`` and ``out_keys`` share a key always runs.

    As a decorator of a method ``forward(self, tensordict, ...)``, it applies
    the same check before the method runs, with ``mode`` as the value.

    Args:
        mode (bool, list of NestedKey, or None, optional): the value of
            :func:`skip_existing`.

            - ``True``: a module is skipped if all its ``out_keys`` are in the
              input.
            - ``False``: no module is skipped.
            - A list of keys: only the modules whose ``out_keys`` are all in
              the list can be skipped.
            - ``None``: for a decorator only; the method follows the value of
              the enclosing block (see the third example). As a context
              manager, ``None`` raises a ``RuntimeError``.

            Defaults to ``True``.
        in_key_attr (str, optional): for a decorator, the name of the
            attribute of the module that holds its input keys. Defaults to
            ``"in_keys"``.
        out_key_attr (str, optional): for a decorator, the name of the
            attribute of the module that holds its output keys. Defaults to
            ``"out_keys"``.

    Keyword Args:
        thread_local (bool, optional): if ``True``, the mode applies to the
            calling thread only, and blocks that other threads enter do not
            change it. Inside the block, blocks without this flag that the same
            thread enters stay in that thread too. Threads started inside the
            block see the process-wide mode. If ``False``, the mode applies to
            the whole process. If unspecified (``None``), the mode applies to
            the whole process, as with ``False``, and a thread that reads it
            while the block is open in another thread, and that will read
            another mode in TensorDict 0.18, gets a :class:`FutureWarning`, once
            per thread. Starting with TensorDict 0.18, the default will change to
            ``True``. See :ref:`thread-safety-modes`. Defaults to ``None``.

    Raises:
        RuntimeError: if a block with a mode other than ``False`` or ``None``
            is entered under :func:`torch.compile`.

    Examples:
        >>> import torch
        >>> from tensordict import TensorDict
        >>> from tensordict.nn import set_skip_existing, skip_existing, TensorDictModule
        >>> module = TensorDictModule(lambda x: x + 1, in_keys=["x"], out_keys=["y"])
        >>> td = TensorDict(x=torch.zeros(()), y=torch.zeros(()))
        >>> with set_skip_existing():
        ...     print(skip_existing())
        ...     print(module(td)["y"])  # "y" exists: the module does not run
        True
        tensor(0.)
        >>> module(td)["y"]
        tensor(1.)

    As a decorator, it skips the method when the outputs exist:

        >>> from tensordict.nn import TensorDictModuleBase
        >>> class MyModule(TensorDictModuleBase):
        ...     in_keys = []
        ...     out_keys = ["out"]
        ...     @set_skip_existing()
        ...     def forward(self, tensordict):
        ...         print("hello")
        ...         tensordict.set("out", torch.zeros(()))
        ...         return tensordict
        >>> module = MyModule()
        >>> _ = module(TensorDict({"out": torch.zeros(())}))  # does not print anything
        >>> _ = module(TensorDict())
        hello

    With ``mode=None``, the decorated method runs unless the caller opens a
    ``set_skip_existing`` block:

        >>> class MyModule(TensorDictModuleBase):
        ...     in_keys = []
        ...     out_keys = ["out"]
        ...     @set_skip_existing(None)
        ...     def forward(self, tensordict):
        ...         print("hello")
        ...         tensordict.set("out", torch.zeros(()))
        ...         return tensordict
        >>> module = MyModule()
        >>> _ = module(TensorDict({"out": torch.zeros(())}))
        hello
        >>> with set_skip_existing(True):
        ...     _ = module(TensorDict({"out": torch.zeros(())}))  # does not print anything

    A module whose input is also an output always runs:

        >>> class MyModule(TensorDictModuleBase):
        ...     in_keys = ["out"]
        ...     out_keys = ["out"]
        ...     @set_skip_existing()
        ...     def forward(self, tensordict):
        ...         print("calling the method!")
        ...         return tensordict
        ...
        >>> _ = MyModule()(TensorDict({"out": torch.zeros(())}))
        calling the method!

    """

    def __init__(
        self,
        mode: bool | list[NestedKey] | None = True,
        in_key_attr="in_keys",
        out_key_attr="out_keys",
        *,
        thread_local: bool | None = None,
    ):
        self.mode = unravel_key_list(mode) if isinstance(mode, list) else mode
        self.in_key_attr = in_key_attr
        self.out_key_attr = out_key_attr
        self.thread_local = thread_local
        self._entered_compiled = False
        self._called = False

    # The default block that eager code entered last with this instance, while it is
    # open: its cell, or a mark (see _IN_THREAD). Threads can share an instance, so
    # read it once per call.
    _block: Any = None
    # What a thread_local=False entry keeps for the exits: see enter_block
    _token: Any = None
    # Whether compiled code entered this instance, and no exit followed. Compiled
    # code reads neither _block nor _token: it would compile again whenever eager
    # code opens or closes a block
    _entered_compiled: bool = False

    def clone(self) -> set_skip_existing:
        # override this method if your children class takes __init__ parameters
        out = type(self)(self.mode, thread_local=self.thread_local)
        out._called = self._called
        return out

    def __call__(self, func: Callable):

        self._called = True

        # sanity check
        for i, key in enumerate(inspect.signature(func).parameters):
            if i == 0:
                # skip self
                continue
            if key != "tensordict":
                raise RuntimeError(
                    "the first argument of the wrapped function must be "
                    "named 'tensordict'."
                )
            break

        @functools.wraps(func)
        def wrapper(_self, tensordict, *args: Any, **kwargs: Any) -> Any:
            in_keys = getattr(_self, self.in_key_attr)
            out_keys = getattr(_self, self.out_key_attr)
            # we use skip_existing to allow users to override the mode internally
            skip_mode = skip_existing()
            if (
                skip_mode
                and (skip_mode is True or all(key in skip_mode for key in out_keys))
                and all(key in tensordict.keys(True) for key in out_keys)
                and not any(key in out_keys for key in in_keys)
            ):
                return tensordict
            return func(_self, tensordict, *args, **kwargs)

        return super().__call__(wrapper)

    def __enter__(self) -> None:
        manager = _skip_existing
        mode = self.mode
        if mode:
            if is_compiling():
                raise RuntimeError("skip_existing is not compatible with TorchDynamo.")
            eager = True
        else:
            eager = mode is not None and not is_dynamo_compiling()
        if self.thread_local:
            self.prev = manager.get_thread_mode()
        elif eager:
            if self.thread_local is not None:
                self.prev, self._token = manager.enter_block(mode)
                return
            # As in set_interaction_type
            if not manager._has_thread_modes or manager._local.mode is _UNSET_MODE:
                self.prev = manager._mode
                stack = manager._local.stack
                if stack and (manager._gave_up or len(stack) >= _MAX_OPEN_BLOCKS):
                    manager.give_up()
                    stack.clear()
                self._block = cell = [mode]
                stack.append(cell)
                manager._open_default.append(None)
            else:
                self.prev = manager._local.mode
                self._block = _IN_THREAD
            # Written through set_mode, as before
            manager.set_mode(mode)
            return
        else:
            self.prev = manager.get_mode()
            if mode is None and not self._called:
                pass  # raises below, and leaves no block open, as on main
            elif is_dynamo_compiling():
                self._entered_compiled = True
            elif self.thread_local is None:
                # A function decorated with set_skip_existing(None)
                if manager._has_thread_modes and manager._local.mode is not _UNSET_MODE:
                    self._block = _IN_THREAD
                else:
                    # It writes no mode; see _KEEPS_MODE
                    stack = manager._local.stack
                    view = stack[-1][0] if stack else manager._base_mode
                    self._block = (
                        _KEEPS_MODE,
                        view if stack else _UNSET_MODE,
                        # If prev is not the mode of 0.18 at entry (another
                        # thread's block), a prev that differs from it at the
                        # exit says nothing about the function
                        self.prev is view or self.prev == view,
                    )
        if mode is not None:
            if self.thread_local:
                manager.set_thread_mode(mode)
            else:
                manager.set_mode(mode)
        elif not self._called:
            raise RuntimeError(
                f"It seems you are using {type(self).__name__} as a context manager with ``None`` input. "
                f"This behaviour is not allowed."
            )
        elif self.thread_local and not is_dynamo_compiling():
            if self.prev is _UNSET_MODE and manager._local.stack:
                # A thread_local block that writes no mode, entered while this
                # thread's default blocks are open: in 0.18 it saves their
                # mode, which its exit restores as the thread's own, also when
                # they end inside it
                manager.give_up()

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        prev = self.prev
        if self.thread_local:
            _skip_existing.set_thread_mode(prev)
            return
        if is_dynamo_compiling():
            _skip_existing.exit_compiled(self, prev)
            return
        block = self._block
        if block.__class__ is list:
            manager = _skip_existing
            self._block = None
            stack = manager._local.stack
            if stack and stack[-1] is block:
                # del, not pop(): no method lookup and no call
                del stack[-1]
                count = manager._open_default
                if count:
                    del count[-1]
            else:
                manager.close_out_of_order(stack, block)
            if manager._has_thread_modes and manager._local.mode is not _UNSET_MODE:
                # Out of order with a later thread_local block
                manager.give_up()
                manager._local.mode = prev
            else:
                manager._mode = prev
        elif block is None and self._entered_compiled:
            # Compiled code entered the block, and kept no record of it
            self._entered_compiled = False
            _ContextManager.set_mode(_skip_existing, prev)
        elif self.thread_local is not None:
            _skip_existing.exit_block(prev, self._token)
        else:
            self._block = None
            if block.__class__ is tuple:
                _skip_existing.exit_keeps_mode(prev, block)
            else:
                _skip_existing.exit_in_thread(prev)


class _set_skip_existing_None(set_skip_existing):
    """A version of skip_existing that is constant wrt init inputs (for torch.compile compatibility).

    This class should only be used as a decorator, not a context manager.
    """

    def __call__(self, func: Callable):
        self._called = True

        # sanity check
        for i, key in enumerate(inspect.signature(func).parameters):
            if i == 0:
                # skip self
                continue
            if key != "tensordict":
                raise RuntimeError(
                    "the first argument of the wrapped function must be "
                    "named 'tensordict'."
                )
            break

        @functools.wraps(func)
        def wrapper(_self, tensordict, *args: Any, **kwargs: Any) -> Any:
            # we use skip_existing to allow users to override the mode internally
            skip_mode = _skip_existing.get_mode()
            if skip_mode:
                if is_compiling():
                    raise RuntimeError(
                        "skip_existing is not compatible with torch.compile."
                    )
                in_keys = getattr(_self, self.in_key_attr)
                out_keys = getattr(_self, self.out_key_attr)
                if (
                    (skip_mode is True or all(key in skip_mode for key in out_keys))
                    and all(key in tensordict.keys(True) for key in out_keys)
                    and not any(key in out_keys for key in in_keys)
                ):
                    return tensordict
            try:
                return func(_self, tensordict, *args, **kwargs)
            finally:
                # Writing back an unchanged mode does nothing: skip that call.
                # A mode that func changed is not restored when compiling.
                if _skip_existing.get_mode() is not skip_mode and not is_compiling():
                    _skip_existing.set_mode(skip_mode)

        return wrapper

    in_key_attr = "in_keys"
    out_key_attr = "out_keys"
    __init__ = object.__init__

    def clone(self) -> _set_skip_existing_None:
        # override this method if your children class takes __init__ parameters
        out = type(self)()
        return out


def skip_existing() -> bool | list[NestedKey]:
    """Returns the mode set by :class:`set_skip_existing`: ``False`` (the default), ``True``, or a list of keys.

    Examples:
        >>> from tensordict.nn import set_skip_existing, skip_existing
        >>> skip_existing()
        False
        >>> with set_skip_existing(["a"]):
        ...     skip_existing()
        ['a']
    """
    return _skip_existing.get_mode()


# For backward compatibility in imports
from torch.nn.parameter import Buffer  # noqa


def _dispatch_td_nn_modules():
    """Returns ``True`` if @dispatch should be used. Not using dispatch is faster and also better compatible with torch.compile."""
    return _dispatch_tdnn_modules.get_mode()


_NO_RESTORE = object()


class _set_dispatch_td_nn_modules(_DecoratorContextManager):
    """Controls whether @dispatch should be used. Not using dispatch is faster and also better compatible with torch.compile."""

    def __init__(self, mode):
        self.mode = mode
        # One saved mode per open block, so that an instance can be reused
        # in sequence or nested in itself.
        self._saved_modes = []

    def clone(self):
        return type(self)(self.mode)

    def __enter__(self):
        # We want to avoid changing global variables because compile puts guards on them
        prev = _dispatch_tdnn_modules.get_mode()
        if prev != self.mode:
            self._saved_modes.append(prev)
            _dispatch_tdnn_modules.set_mode(self.mode)
        else:
            self._saved_modes.append(_NO_RESTORE)

    def __exit__(self, exc_type, exc_val, exc_tb):
        prev = self._saved_modes.pop()
        if prev is not _NO_RESTORE:
            _dispatch_tdnn_modules.set_mode(prev)


class _set_dispatch_td_nn_modules_thread_local(_set_dispatch_td_nn_modules):
    """Like :class:`_set_dispatch_td_nn_modules`, but the mode applies to the calling thread only.

    Blocks that other threads enter do not change it. Inside the block, blocks
    of :class:`_set_dispatch_td_nn_modules` that the same thread enters stay in
    that thread too. Threads started inside the block see the process-wide mode.
    """

    def __enter__(self):
        self._saved_modes.append(_dispatch_tdnn_modules.get_thread_mode())
        _dispatch_tdnn_modules.set_thread_mode(self.mode)

    def __exit__(self, exc_type, exc_val, exc_tb):
        _dispatch_tdnn_modules.set_thread_mode(self._saved_modes.pop())


# Reproduce StrEnum for python<3.11


class _StrEnum(str, Enum):
    # As in enum.StrEnum, str() and format() give the value, not the name.
    __str__ = str.__str__
    __format__ = str.__format__  # ty: ignore[invalid-method-override]  # as in enum.StrEnum

    def __new__(cls, *values):
        if len(values) > 3:
            raise TypeError("too many arguments for str(): %r" % (values,))
        if len(values) == 1:
            # it must be a string
            if not isinstance(values[0], str):
                raise TypeError("%r is not a string" % (values[0],))
        if len(values) >= 2:
            # check that encoding argument is a string
            if not isinstance(values[1], str):
                raise TypeError("encoding must be a string, not %r" % (values[1],))
        if len(values) == 3:
            # check that errors argument is a string
            if not isinstance(values[2], str):
                raise TypeError("errors must be a string, not %r" % (values[2]))
        value = str(*values)
        member = str.__new__(cls, value)
        member._value_ = value
        return member

    def _generate_next_value_(name, start, count, last_values):  # ty: ignore[invalid-method-override]  # the Enum hook, as its docs write it
        return name.lower()


_composite_lp_aggregate = _ModeManager(
    default=(
        _strtobool(os.getenv("COMPOSITE_LP_AGGREGATE"))
        if os.getenv("COMPOSITE_LP_AGGREGATE") is not None
        else None
    ),
    what="log-prob aggregation mode",
    setter="set_composite_lp_aggregate",
    # composite_lp_aggregate() returns bool(mode): None and False read alike
    normalize=bool,
)


def composite_lp_aggregate(nowarn: bool = False) -> bool:
    """Returns whether a :class:`~tensordict.nn.distributions.CompositeDistribution` sums its log-probabilities in one tensor.

    The value also applies to entropies. It is ``False`` unless
    :class:`~tensordict.nn.set_composite_lp_aggregate` or the
    ``COMPOSITE_LP_AGGREGATE`` environment variable set it to ``True``.
    See the :ref:`log-probability key table <log-prob-keys>` of
    :class:`~tensordict.nn.ProbabilisticTensorDictModule` for what each value
    changes.

    Args:
        nowarn (bool, optional): has no effect. It is kept so that calls
            that pass it keep working. Defaults to ``False``.

    .. seealso:: :func:`~tensordict.nn.set_composite_lp_aggregate`

    Examples:
        >>> from tensordict.nn import composite_lp_aggregate, set_composite_lp_aggregate
        >>> with set_composite_lp_aggregate(True):
        ...     composite_lp_aggregate()
        True
    """
    mode = _composite_lp_aggregate.get_mode()
    return bool(mode)


class set_composite_lp_aggregate(_DecoratorContextManager):
    """Sets whether a :class:`~tensordict.nn.distributions.CompositeDistribution` sums its log-probabilities in one tensor.

    When :func:`~tensordict.nn.composite_lp_aggregate` returns ``True``, the
    log-probabilities and entropies of a
    :class:`~tensordict.nn.distributions.CompositeDistribution` are summed
    into one tensor with the shape of the root tensordict.
    When it returns ``False`` (the default), they are returned as a
    TensorDict with one ``<name>_log_prob`` (or ``<name>_entropy``) entry per
    sampled key. The value also decides the keys where probabilistic modules
    write their log-probabilities: see the :ref:`log-probability key table <log-prob-keys>` of
    :class:`~tensordict.nn.ProbabilisticTensorDictModule`, and
    :ref:`modules-guide`.

    The ``COMPOSITE_LP_AGGREGATE`` environment variable sets the value too.
    It works as a context manager and as a decorator, and :meth:`set` and
    :meth:`unset` change it outside of a block.

    Args:
        mode (bool, optional): the value that
            :func:`~tensordict.nn.composite_lp_aggregate` returns inside the
            block. Defaults to ``True``.

    Keyword Args:
        thread_local (bool, optional): if ``True``, the mode applies to the
            calling thread only, and blocks that other threads enter do not
            change it. Inside the block, blocks without this flag that the same
            thread enters stay in that thread too. Threads started inside the
            block see the process-wide mode. If ``False``, the mode applies to
            the whole process. If unspecified (``None``), the mode applies to
            the whole process, as with ``False``, and a thread that reads it
            while the block is open in another thread, and that will read
            another mode in TensorDict 0.18, gets a :class:`FutureWarning`, once
            per thread. Starting with TensorDict 0.18, the default will change to
            ``True``. See :ref:`thread-safety-modes`. Defaults to ``None``.

    .. note:: Threads. The mode is process-wide by default, and is meant to
        be set once for the whole process, for example with :meth:`set`
        before you build the modules: it decides the keys of the
        log-probabilities, which the threads that write them and the threads
        that read them must agree on. :meth:`set` sets the process-wide
        default, now and after TensorDict 0.18. A ``with`` block in one thread
        also changes the value in other threads at that time, unless it
        passes ``thread_local=True``. A thread started inside a
        ``thread_local=True`` block reads the process-wide value, not the
        block's.

    Examples:
        >>> import torch
        >>> from tensordict import TensorDict
        >>> from tensordict.nn import CompositeDistribution, set_composite_lp_aggregate
        >>> from torch import distributions as d
        >>> _ = torch.manual_seed(0)
        >>> params = TensorDict({
        ...     "cont": {"loc": torch.randn(3, 4), "scale": torch.rand(3, 4)},
        ...     ("nested", "disc"): {"logits": torch.randn(3, 10)}
        ... }, [3])
        >>> dist = CompositeDistribution(params,
        ...     distribution_map={"cont": d.Normal, ("nested", "disc"): d.Categorical})
        >>> sample = dist.sample((4,))
        >>> with set_composite_lp_aggregate(False):
        ...     lp = dist.log_prob(sample)
        ...     print(lp)
        TensorDict(batch_size=[4,3], fields={
            cont_log_prob: f32[4],
            nested: {disc_log_prob: f32[]}})
        >>> with set_composite_lp_aggregate(True):
        ...     lp = dist.log_prob(sample)
        ...     print(lp)
        tensor([[-2.0886, -1.2155, -0.0414],
                [-2.8973, -5.5165,  2.4402],
                [-0.2806, -1.2799,  3.1733],
                [-3.0407, -4.3593,  0.5763]])
    """

    def __init__(
        self,
        mode: bool = True,
        *,
        thread_local: bool | None = None,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.thread_local = thread_local
        self._entered_compiled = False

    # The default block that eager code entered last with this instance, while it is
    # open: its cell, or a mark (see _IN_THREAD). Threads can share an instance, so
    # read it once per call.
    _block: Any = None
    # What a thread_local=False entry keeps for the exits: see enter_block
    _token: Any = None
    # Whether compiled code entered this instance, and no exit followed. Compiled
    # code reads neither _block nor _token: it would compile again whenever eager
    # code opens or closes a block
    _entered_compiled: bool = False

    def clone(self) -> set_composite_lp_aggregate:
        # override this method if your children class takes __init__ parameters
        return type(self)(self.mode, thread_local=self.thread_local)

    def __enter__(self) -> None:
        if self.thread_local is None and not is_dynamo_compiling():
            manager = _composite_lp_aggregate
            if not manager._has_thread_modes or manager._local.mode is _UNSET_MODE:
                mode = self.mode
                self.prev = manager._mode
                stack = manager._local.stack
                if stack and (manager._gave_up or len(stack) >= _MAX_OPEN_BLOCKS):
                    manager.give_up()
                    stack.clear()
                # This thread's cell, and one count of an open default block
                self._block = cell = [mode]
                stack.append(cell)
                manager._open_default.append(None)
                manager._mode = mode
            else:
                # Inside this thread's own mode
                self.prev = manager._local.mode
                manager._local.mode = self.mode
                self._block = _IN_THREAD
        elif self.thread_local:
            self.prev = _composite_lp_aggregate.get_thread_mode()
            _composite_lp_aggregate.set_thread_mode(self.mode)
        elif is_dynamo_compiling():
            # Compiled code sets the process-wide mode, as before
            self.prev = _composite_lp_aggregate.get_mode()
            _composite_lp_aggregate.set_mode(self.mode)
            self._entered_compiled = True
        else:
            self.prev, self._token = _composite_lp_aggregate.enter_block(self.mode)

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        prev = self.prev
        if self.thread_local:
            _composite_lp_aggregate.set_thread_mode(prev)
            return
        if is_dynamo_compiling():
            _composite_lp_aggregate.exit_compiled(self, prev)
            return
        block = self._block
        if block.__class__ is list:
            manager = _composite_lp_aggregate
            self._block = None
            stack = manager._local.stack
            if stack and stack[-1] is block:
                # del, not pop(): no method lookup and no call
                del stack[-1]
                count = manager._open_default
                if count:
                    del count[-1]
            else:
                manager.close_out_of_order(stack, block)
            if manager._has_thread_modes and manager._local.mode is not _UNSET_MODE:
                # Out of order with a later thread_local block
                manager.give_up()
                manager._local.mode = prev
            else:
                manager._mode = prev
        elif block is None and self._entered_compiled:
            # Compiled code entered the block, and kept no record of it
            self._entered_compiled = False
            _ContextManager.set_mode(_composite_lp_aggregate, prev)
        elif self.thread_local is None and block is not _PROCESS_WIDE:
            self._block = None
            _composite_lp_aggregate.exit_in_thread(prev)
        else:
            # thread_local=False, or set()
            self._block = None
            _composite_lp_aggregate.exit_block(prev, self._token)

    def set(self):
        """Sets the process-wide default, until :meth:`unset` is called.

        Threads outside their own blocks with ``thread_local`` unspecified
        read this value without a warning, now and in TensorDict 0.18. With
        ``thread_local=True``, the value is set for the calling thread only.
        """
        if self.thread_local:
            self.__enter__()
        elif is_dynamo_compiling():
            # The mode stays set, and compiled code keeps no record of the mode
            # of 0.18: no thread gets a warning for this mode from now on
            _composite_lp_aggregate._gave_up = True
            self.__enter__()
        else:
            # As a thread_local=False block that stays open: __exit__ and
            # unset() restore the mode, as after __enter__
            self.prev, self._token = _composite_lp_aggregate.enter_block(self.mode)
            self._block = _PROCESS_WIDE

    def unset(self):
        """Restores the mode that :meth:`set` replaced."""
        return self.__exit__(None, None, None)


__getattr__ = deprecated_attributes(
    __name__, {"StrEnum": (_StrEnum, None)}, removal="0.17"
)
