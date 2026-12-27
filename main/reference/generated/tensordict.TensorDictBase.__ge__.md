# TensorDictBase.__ge__

TensorDictBase.__ge__(*other: [Any](https://docs.python.org/3/library/typing.html#typing.Any)*) → Self

Compares the tensordict with `other` leaf by leaf with `>=`.

Works as [`__eq__()`](tensordict.TensorDictBase.__eq__.html#tensordict.TensorDictBase.__eq__), except that an `other` of another type,
such as `None`, raises a `TypeError`, as for tensors (since
TensorDict 0.17).

Parameters:

**other** ([*TensorDictBase*](tensordict.TensorDictBase.html#tensordict.TensorDictBase)*,*[*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict)*,*[*Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)*or**Number*) - the value to
compare with.

Returns:

A new tensordict of boolean leaves.

Every tensordict class and every tensorclass has this method. For the
other methods, see [Methods by task](../td.html#api-tensordict-methods).