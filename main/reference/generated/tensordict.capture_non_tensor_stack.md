# capture_non_tensor_stack

tensordict.capture_non_tensor_stack(*allow_none=False*)

Returns `False`: stacking identical non-tensor data gives a stack, not one value.

See [`set_capture_non_tensor_stack`](tensordict.set_capture_non_tensor_stack.html#tensordict.set_capture_non_tensor_stack).

Parameters:

**allow_none** ([*bool*](https://docs.python.org/3/builtins/functions.html#bool)*,**optional*) - ignored. Defaults to `False`.

Examples

```
>>> from tensordict import capture_non_tensor_stack
>>> capture_non_tensor_stack()
False
```