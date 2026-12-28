# set_list_to_stack

*class*tensordict.set_list_to_stack(*mode: [bool](https://docs.python.org/3/builtins/functions.html#bool)*)

Does nothing: a list assigned to a key is always stored as a stack.

`td[key] = ["a", "b"]` stores a [`NonTensorStack`](tensordict.NonTensorStack.html#tensordict.NonTensorStack) with
one value per element along the first batch dimension. TensorDict 0.17
removed the mode that stored the list as one value.
`set_list_to_stack(True)` stays valid as a context manager, a decorator,
and with `.set()`, for code that runs with older versions too. Use
[`td.set_non_tensor(key, value)`](tensordict.TensorDictBase.set_non_tensor.html#tensordict.TensorDictBase.set_non_tensor)
to store a list as one value.

Parameters:

**mode** ([*bool*](https://docs.python.org/3/builtins/functions.html#bool)) - must be `True`.

Raises:

[**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) - if `mode` is `False`.

Examples

```
>>> from tensordict import TensorDict
>>> td = TensorDict(batch_size=[2])
>>> td["x"] = ["a", "b"]
>>> type(td.get("x")).__name__, td["x"]
('NonTensorStack', LinkedList(['a', 'b']))
```