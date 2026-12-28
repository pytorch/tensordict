# TensorDictBase.as_tensor

TensorDictBase.as_tensor() → Self

Returns a tensordict whose leaves are converted with their `as_tensor()` method, if they have one.

[`MemoryMappedTensor`](tensordict.MemoryMappedTensor.html#tensordict.MemoryMappedTensor) leaves become plain
[`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) over the same storage, with
`as_subclass(torch.Tensor)`, without a copy (since TensorDict 0.17).
The other leaves without an `as_tensor()` method,
[`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) included, are kept as they are: no other
tensordict leaf type defines one. A locked tensordict gives a locked
result.

Every tensordict class and every tensorclass has this method. For the
other methods, see [Methods by task](../td.html#api-tensordict-methods).