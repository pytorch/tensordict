# lazy_legacy

tensordict.lazy_legacy(*allow_none=False*)

Returns `False`: TensorDict 0.17 removed the legacy lazy mode.

See [`set_lazy_legacy`](tensordict.set_lazy_legacy.html#tensordict.set_lazy_legacy).

Parameters:

**allow_none** ([*bool*](https://docs.python.org/3/builtins/functions.html#bool)*,**optional*) - ignored. Defaults to `False`.

Examples

```
>>> from tensordict import lazy_legacy
>>> lazy_legacy()
False
```