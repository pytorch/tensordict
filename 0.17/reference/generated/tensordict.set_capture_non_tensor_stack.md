# set_capture_non_tensor_stack

*class*tensordict.set_capture_non_tensor_stack(*mode: [bool](https://docs.python.org/3/builtins/functions.html#bool)*)

Does nothing: a stack of identical non-tensor data is always a stack.

[`torch.stack()`](https://docs.pytorch.org/docs/stable/generated/torch.stack.html#torch.stack) of [`NonTensorData`](tensordict.NonTensorData.html#tensordict.NonTensorData) returns a
[`NonTensorStack`](tensordict.NonTensorStack.html#tensordict.NonTensorStack), even when all the values are equal.
TensorDict 0.17 removed the mode that gave a single
[`NonTensorData`](tensordict.NonTensorData.html#tensordict.NonTensorData). `set_capture_non_tensor_stack(False)` stays valid as a
context manager, a decorator, and with `.set()`, for code that runs with
older versions too. Use [`NonTensorStack.data`](tensordict.NonTensorStack.html#tensordict.NonTensorStack.data) to get the single value of a stack of
identical values.

Parameters:

**mode** ([*bool*](https://docs.python.org/3/builtins/functions.html#bool)) - must be `False`.

Raises:

[**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) - if `mode` is `True`.

Examples

```
>>> import torch
>>> from tensordict import NonTensorData
>>> stack = torch.stack([NonTensorData("a"), NonTensorData("a")])
>>> type(stack).__name__, stack.data
('NonTensorStack', 'a')
```