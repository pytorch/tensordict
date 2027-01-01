# set_lazy_legacy

*class*tensordict.set_lazy_legacy(*mode: [bool](https://docs.python.org/3/builtins/functions.html#bool)*)

Does nothing: TensorDict 0.17 removed the legacy lazy mode.

Shape operations such as [`unsqueeze()`](tensordict.TensorDictBase.unsqueeze.html#tensordict.TensorDictBase.unsqueeze) and
[`permute()`](tensordict.TensorDictBase.permute.html#tensordict.TensorDictBase.permute) always return a tensordict, and
[`torch.stack()`](https://docs.pytorch.org/docs/stable/generated/torch.stack.html#torch.stack) stacks densely. `set_lazy_legacy(False)` stays valid as
a context manager, a decorator, and with `.set()`, for code that runs with
older versions too. Use [`lazy_stack()`](tensordict.lazy_stack.html#tensordict.lazy_stack) to build a lazy stack.

Parameters:

**mode** ([*bool*](https://docs.python.org/3/builtins/functions.html#bool)) - must be `False`.

Raises:

[**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) - if `mode` is `True`.