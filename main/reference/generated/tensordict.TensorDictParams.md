# TensorDictParams

`TensorDictParams` has the methods of [`TensorDictBase`](tensordict.TensorDictBase.html#tensordict.TensorDictBase),
listed by task in [Methods by task](../td.html#api-tensordict-methods). This page lists only the
methods that `TensorDictParams` adds, and the overrides that have their own
documentation.

*class*tensordict.TensorDictParams(*parameters: [TensorDictBase](tensordict.TensorDictBase.html#tensordict.TensorDictBase) | [dict](https://docs.python.org/3/builtins/stdtypes.html#dict) | [None](https://docs.python.org/3/builtins/constants.html#None) = None*, ***, *no_convert=False*, *lock: [bool](https://docs.python.org/3/builtins/functions.html#bool) = False*, ***kwargs*)

Bases: [`TensorDictBase`](tensordict.TensorDictBase.html#tensordict.TensorDictBase), [`Module`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module)

A TensorDict whose entries are registered as the parameters and buffers of an [`Module`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module).

Use it to keep a TensorDict of parameters on a module, for example the
stacked weights of an ensemble or a copy of the weights for a target
network. A plain TensorDict attribute is not seen by `module.parameters()`,
`module.state_dict()` or `module.to()`. A TensorDictParams attribute is
seen by all three, so an optimizer can train its entries.

A TensorDictParams behaves like the TensorDict that it wraps. You can index
it, set entries, and call [`to_module()`](tensordict.TensorDictBase.to_module.html#tensordict.TensorDictBase.to_module) to
load the values into a module. `named_parameters()` names each entry
by its nested key joined with `"."`, for example `"0.weight"`, as
[`Module`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module) does.

When you set an entry, float16, float32 and float64 tensors become
`Parameter`. Tensors of all other dtypes (including
bfloat16, complex and bool) become buffers. An optimizer built from
`parameters()` therefore does not see bfloat16 entries. Pass
`no_convert=True` to register all tensors as buffers.

[`update()`](tensordict.TensorDictBase.update.html#tensordict.TensorDictBase.update) with a nested dict or a nested tensordict of plain
tensors under an existing key, such as `params.update({"n": {"b": t}})`
where `params["n"]` exists, skips this conversion: these values become
buffers, and leave `parameters()`. Values that are already parameters
stay parameters. Pass the nested keys as tuples instead, for example
`params.update(dict(other.items(True, True)))`, or write into the
existing entries with [`update_()`](tensordict.TensorDictBase.update_.html#tensordict.TensorDictBase.update_).

Warning

TensorDictParams wraps the TensorDict that you pass,
without a copy, and turns its leaves into parameters and
buffers in place. It registers the leaves that are present at
construction. If you later add or replace an entry of the
original TensorDict, indexing the TensorDictParams shows the
new value, but `parameters()` and `buffers()` keep
the old one. Write through the TensorDictParams, or pass
`lock=True`.
The entries of a tensordict that
[`load_memmap()`](tensordict.TensorDictBase.load_memmap.html#tensordict.TensorDictBase.load_memmap) reads from a directory
stay on its files, so an optimizer step writes to them. Pass
`mode="r"` to `load_memmap` to leave the files as they are.

Warning

A TensorDictParams reads its entries from the
tensordict that it wraps, not from the `_parameters` and
`_buffers` of the module. The tools that swap the parameters
of a module by writing `_parameters` therefore do not reach it,
and silently use the stored values:
[`torch.func.functional_call()`](https://docs.pytorch.org/docs/stable/generated/torch.func.functional_call.html#torch.func.functional_call) (and [`torch.func.grad()`](https://docs.pytorch.org/docs/stable/generated/torch.func.grad.html#torch.func.grad)
through it), [`torch.export.export()`](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/export/api_reference.html#torch.export.export), which captures the
top-level entries that the forward reads by key (`params["w"]`)
as constants, and FSDP2
([`torch.distributed.fsdp.fully_shard()`](https://docs.pytorch.org/docs/stable/distributed/fsdp.fully_shard.html#torch.distributed.fsdp.fully_shard)), where the forward
reads the original entries, so the sharded parameters get no
gradient and the optimizer does not train them. To call a module
with other values for its entries, use
[`from_module()`](tensordict.TensorDictBase.from_module.html#tensordict.TensorDictBase.from_module) and
[`to_module()`](tensordict.TensorDictBase.to_module.html#tensordict.TensorDictBase.to_module):
`with new_params.to_module(module): module(x)`.

Parameters:

**parameters** ([*TensorDictBase*](tensordict.TensorDictBase.html#tensordict.TensorDictBase)*or*[*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict)*,**optional*) - the tensordict to wrap.
A `dict` is wrapped in a [`TensorDict`](tensordict.TensorDict.html#tensordict.TensorDict) first.
Exclusive with `**kwargs`. Defaults to `None`.

Keyword Arguments:

- **no_convert** ([*bool*](https://docs.python.org/3/builtins/functions.html#bool)*,**optional*) - if `True`, tensors that are not
parameters or buffers become `Buffer` instances.
If `False`, float16, float32 and float64 tensors become
`Parameter`, and tensors of all other dtypes
become buffers. Tensors that already are parameters or buffers
stay as they are. Defaults to `False`.
The constructor keeps the float16, float32 and float64 tensors
inside a tensorclass as buffers, and emits a `FutureWarning`.
Starting with TensorDict 0.18, the default will change to making
them parameters. Wrap each in `Parameter` to
train it now, or in `Buffer` to keep it a buffer.
- **lock** ([*bool*](https://docs.python.org/3/builtins/functions.html#bool)*,**optional*) - if `True`, locks the wrapped tensordict (see
[Locking and temporary changes](../../concepts/keys.html#keys-locking)), so that entries can no longer be added to it
or removed from it directly. Writes through the TensorDictParams
still work. Defaults to `False`.
- ****kwargs** - the entries of the tensordict, as `key=value` pairs, when
`parameters` is not given. Exclusive with `parameters`.

Examples

```
>>> import torch
>>> from torch import nn
>>> from tensordict import TensorDict
>>> from tensordict.nn import TensorDictParams
>>> module = nn.Sequential(nn.Linear(3, 4), nn.Linear(4, 4))
>>> params = TensorDict.from_module(module)
>>> _ = params.lock_()
>>> p = TensorDictParams(params)
>>> print(p)
TensorDictParams(params=TensorDict(batch_size=[], fields={
 0: {bias: f32[4], weight: f32[4,3]},
 1: {bias: f32[4], weight: f32[4,4]}}))
>>> class CustomModule(nn.Module):
... def __init__(self, params):
... super().__init__()
... self.params = params
>>> m = CustomModule(p)
>>> [name for name, _ in m.named_parameters()]
['params.0.weight', 'params.0.bias', 'params.1.weight', 'params.1.bias']
>>> # The wrapper supports assignment, and values are converted to Parameters
>>> m.params['other'] = torch.randn(3)
>>> isinstance(m.params['other'], nn.Parameter)
True
>>> # A bfloat16 entry becomes a buffer
>>> m.params['half'] = torch.zeros(3, dtype=torch.bfloat16)
>>> [name for name, _ in m.named_buffers()]
['params.half']
```

load_state_dict(*state_dict: [OrderedDict](https://docs.python.org/3/library/typing.html#typing.OrderedDict)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [Any](https://docs.python.org/3/library/typing.html#typing.Any)]*, *strict=True*, *assign=False*, *from_flatten=None*) → Self

Loads a state dict into the parameters and buffers, and returns `self`.

Takes the state dicts that [`load_state_dict()`](tensordict.TensorDictBase.load_state_dict.html#tensordict.TensorDictBase.load_state_dict)
takes. A call that raises because of the keys or the shapes of the
state dict changes nothing if `assign=True`.

Parameters:

- **state_dict** (*OrderedDict*) - the state dict to load.
- **strict** ([*bool*](https://docs.python.org/3/builtins/functions.html#bool)*,**optional*) - if `True`, a state dict whose keys are
not those of the tensordict raises a `RuntimeError`. If
`False`, the entries that the state dict does not have are
kept, and its other keys are ignored (they raise a
`RuntimeError` if the parameters are locked). Defaults to
`True`.
- **assign** ([*bool*](https://docs.python.org/3/builtins/functions.html#bool)*,**optional*) - if `False`, the values are copied in
place into the parameters and buffers. If `True`, the
tensors of the state dict replace them, with their dtype and
device (but on the device of the tensordict, if it has one),
as in [`torch.nn.Module.load_state_dict()`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.load_state_dict). A tensor that
replaces a parameter becomes a parameter with the same
`requires_grad`. A number, a tensor to broadcast, or an
integer tensor for a parameter that requires grad cannot be
the entry itself: it is copied into a new tensor with the
shape and the dtype of the entry. The entries are always
replaced, so build an optimizer after the call: one built
before keeps the old parameters, even with
[`torch.__future__.set_swap_module_params_on_conversion()`](https://docs.pytorch.org/docs/stable/future_mod.html#torch.__future__.set_swap_module_params_on_conversion).
The entries share the memory of the tensors of the state dict:
training after loading a memory-mapped checkpoint writes into
its files, which `assign=False` leaves alone. Defaults to
`False`.
- **from_flatten** ([*bool*](https://docs.python.org/3/builtins/functions.html#bool)*,**optional*) - see
[`load_state_dict()`](tensordict.TensorDictBase.load_state_dict.html#tensordict.TensorDictBase.load_state_dict).

Returns:

`self`.

Examples

```
>>> import torch
>>> from tensordict import TensorDict
>>> from tensordict.nn import TensorDictParams
>>> params = TensorDictParams(TensorDict(w=torch.zeros(2)))
>>> weight = torch.ones(2, dtype=torch.float64)
>>> _ = params.load_state_dict({"w": weight}, assign=True)
>>> params["w"]
Parameter containing:
tensor([1., 1.], dtype=torch.float64, requires_grad=True)
```

register_get_post_hook(*hook*)

Registers a hook that is called after each read of a leaf.

Parameters:

**hook** (*Callable*) - called as `hook(tensordict_params, value)`
after each read of a leaf. If it returns a value other than
`None`, that value replaces the one read.

## Tutorials that use `TensorDictParams`

![](../../_images/sphx_glr_functional_thumb.png)

[Functional calls and ensembles with TensorDict](../../tutorials/functional.html)

Functional calls and ensembles with TensorDict