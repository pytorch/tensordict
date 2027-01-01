# Packed

`Packed` has the methods of [`TensorDictBase`](tensordict.TensorDictBase.html#tensordict.TensorDictBase),
listed by task in [Methods by task](../td.html#api-tensordict-methods). This page lists only the
methods that `Packed` adds, and the overrides that have their own
documentation.

*class*tensordict.Packed(*rows: T*, ***, *counts: [Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) | [Sequence](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence) | [None](https://docs.python.org/3/builtins/constants.html#None) = None*)

Bases: `_NoVmap`, [`TensorDictBase`](tensordict.TensorDictBase.html#tensordict.TensorDictBase), [`Generic`](https://docs.python.org/3/library/typing.html#typing.Generic)[`T`]

An entry with a different number of rows for each sample of the batch, stored without padding.

Warning

`Packed` is experimental: its API can change in a minor release
without a deprecation cycle.

Use it for the atoms of crystals, the nodes and faces of meshes, the steps
of time series, or the tokens of sequences. `Packed(atoms)` marks the
atoms of one sample as rows. [`torch.stack()`](https://docs.pytorch.org/docs/stable/generated/torch.stack.html#torch.stack) then puts the atoms of all
the samples one after the other, and the batch knows which atoms belong to
which sample. The batch size of the entry is that of the batch, so that
indexing, [`torch.cat()`](https://docs.pytorch.org/docs/stable/generated/torch.cat.html#torch.cat), `split`, `to` and `save` work on the
batch as for any other entry, with one operation per field and no loop over
the samples.

The rows are an ordinary tensordict or tensorclass, `rows`, so a model
computes on plain tensors. They can hold `Packed` entries themselves, but
no lazy stack. A field is `batch.atoms.rows.pos` in a tensorclass, and
`td["atoms", "rows", "pos"]` in a TensorDict. Arithmetic on the batch acts
on every field of the rows, atom numbers included, and `apply` calls its
function on the rows of all the samples at once. Reductions such as
`sum(0)` raise: use `segment_reduce()`. So do the operations that
would lose the counts, such as `to_dict`, `to_h5` and `vmap`.

Two operands must have the same number of rows in each sample, and so must
a value and the samples that it is written to. Otherwise the operation
raises. Code under [`torch.compile()`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html#torch.compile) raises too, when it runs. On a GPU,
this is an assertion on the device: as after an index out of range, the
process cannot use CUDA afterwards.

Selecting samples that follow one another gives views of the rows, as an
int, a slice with step 1, or `split`, `chunk` and `unbind` along the
first dimension do. So does `reshape`. Every other selection, and the
operations that move samples, copy the rows. An in-place operation on such
a copy does not reach the rows of the batch, although it changes the tensors
that torch gives a view of, as in `batch[::2].zero_()` or
`batch[:, 0].zero_()`. To write, use `batch[::2] = 0`. For a separate
copy, use `clone()`.

In compiled code, an index, `split`, `chunk` and `unbind` can copy the
rows too, so a write into `batch[i]` may not reach the batch: write
`batch[i] = value`. They also break the graph, as a boolean mask does for
any tensor, unless you compile with `fullgraph=True`.

To change the counts, make a new batch with `batch.replace(atoms=Packed(rows, counts=counts))`,
or assign the entry: `batch.atoms = ...` in a tensorclass, `td["atoms"] = ...`
in a TensorDict. `update` merges the fields of an entry with equal counts.

Parameters:

**rows** ([*TensorDict*](tensordict.TensorDict.html#tensordict.TensorDict)*or*[*TensorClass*](tensordict.TensorClass.html#tensordict.TensorClass)) - the rows, of one sample or of a whole
batch. The first batch dimension runs over the rows.

Keyword Arguments:

**counts** (*Tensor**or**nested sequence**of*[*int*](https://docs.python.org/3/builtins/functions.html#int)*,**optional*) - the number of rows
of each sample. Its shape is the batch size of the entry. Defaults
to `None`: the rows belong to one sample, of batch size `[]`.

Raises:

- [**TypeError**](https://docs.python.org/3/builtins/exceptions.html#TypeError) - if `rows` is not a tensordict or a tensorclass, or if the
 counts are not integers.
- [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) - if `rows` has no batch dimension, or if the counts are
 negative or do not add up to the number of rows.
- [**NotImplementedError**](https://docs.python.org/3/builtins/exceptions.html#NotImplementedError) - if `rows` is or holds a lazy stack, or an open
 HDF5 file, zarr file or store.

See also

[`pad_sequence()`](tensordict.pad_sequence.html#tensordict.pad_sequence) pads the samples to one length.
[`TensorDict.pack()`](tensordict.TensorDictBase.pack.html#tensordict.TensorDictBase.pack) joins the fields of a tensordict into the columns
of one tensor.

Examples

```
>>> import torch
>>> from tensordict import Packed, TensorClass
>>> class Atoms(TensorClass):
... pos: torch.Tensor # [atoms, 3]
... mass: torch.Tensor # [atoms]
>>> class Bonds(TensorClass):
... ends: torch.Tensor # [bonds, 2], atom numbers within the crystal
>>> class Crystal(TensorClass):
... atoms: Packed[Atoms] # a different number in each crystal
... bonds: Packed[Bonds]
... cell: torch.Tensor # [*batch, 3, 3]
>>> def chain(n):
... atoms = Atoms(pos=torch.rand(n, 3), mass=torch.ones(n), batch_size=[n])
... ends = torch.stack([torch.arange(n - 1), torch.arange(1, n)], -1)
... bonds = Bonds(ends=ends, batch_size=[n - 1])
... return Crystal(atoms=Packed(atoms), bonds=Packed(bonds), cell=torch.eye(3), batch_size=[])
>>> batch = torch.stack([chain(n) for n in (3, 5, 2)])
>>> batch.batch_size, batch.atoms.rows.batch_size, batch.atoms.counts
(torch.Size([3]), torch.Size([10]), tensor([3, 5, 2]))
>>> batch.atoms.segment_reduce(batch.atoms.rows.mass)
tensor([3., 5., 2.])
>>> batch.atoms.per_row(batch.cell).shape
torch.Size([10, 3, 3])
>>> batch[torch.tensor([2, 0])].atoms.counts
tensor([2, 3])
```

The bonds hold atom numbers within their crystal, so that selecting
and joining crystals never renumbers them. `global_index` gives the
atom numbers in `batch.atoms.rows`:

```
>>> ends = batch.atoms.global_index(batch.bonds.rows.ends, batch.bonds)
>>> ends.tolist()
[[0, 1], [1, 2], [3, 4], [4, 5], [5, 6], [6, 7], [8, 9]]
```

*property*batch_index*: [Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)*

The element of each row, as an index into the flattened batch, as a copy.

*property*counts*: [Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)*

an int64 tensor of the shape of the batch.

It is a copy. To change the number of rows of an element, build a new
entry.

Type:

The number of rows of each element

entry_class(*key*)

The class of the entry at `key`, as [`TensorDict.entry_class()`](tensordict.TensorDictBase.entry_class.html#tensordict.TensorDictBase.entry_class).

*classmethod*from_dict(**args*, ***kwargs*)

Raises: a dict of rows does not say which element each row belongs to.

global_index(*index: [Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)*, *entry: Packed*) → [Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

Turns row numbers within an element into row numbers in `rows`.

Parameters:

- **index** (*Tensor*) - row numbers of this entry within their element, of
shape `[m, ...]`: one row per row of `entry`, such as the
two atoms of each bond. They start at 0. A number that is
negative or too large for its element is not checked, and can
give a row of another element.
- **entry** (*Packed*) - the entry that `index` is a field of, with the
same batch size.

Returns:

The row numbers in `rows`, of the shape of `index`.

Raises:

[**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) - if the entries have different batch sizes, or if
 `index` does not have one row per row of `entry`.

Examples

```
>>> import torch
>>> from tensordict import Packed, TensorDict
>>> atoms = Packed(TensorDict(batch_size=[5]), counts=[2, 3])
>>> ends = torch.tensor([[0, 1], [0, 1], [1, 2]])
>>> bonds = Packed(TensorDict(ends=ends, batch_size=[3]), counts=[1, 2])
>>> atoms.global_index(ends, bonds)
tensor([[0, 1],
 [2, 3],
 [3, 4]])
```

keys(*include_nested=False*, *leaves_only=False*, *is_leaf=None*, ***, *sort=False*)

The one key `"rows"`, and the keys below it with `include_nested=True`.

*property*offsets*: [Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)*

The first row of each element, in row-major order, then the total number of rows, as a copy.

If no element is empty, `offsets[1:] - 1` holds the last row of each one.

per_row(*x: [Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)*) → [Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

Gives each row the value of its element: `[*batch, ...]` to `[n, ...]`.

For one batch dimension, the same as `x[packed.batch_index]`, with a
backward pass that stays fast on a GPU when a few elements have many
rows.

Parameters:

**x** (*Tensor*) - one value per element, of a shape that starts with the
batch size.

Returns:

A new tensor of shape `[n, ...]`.

Raises:

[**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) - if the shape of `x` does not start with the batch size.

Examples

```
>>> import torch
>>> from tensordict import Packed, TensorDict
>>> packed = Packed(TensorDict(batch_size=[4]), counts=[1, 3])
>>> packed.per_row(torch.tensor([10.0, 20.0]))
tensor([10., 20., 20., 20.])
```

*property*rows*: T*

The rows of all the elements, one after the other, with the batch size `[n, ...]`.

It is the tensordict or tensorclass that the entry holds, not a copy.

segment_reduce(*x: [Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)*, *reduce: [Literal](https://docs.python.org/3/library/typing.html#typing.Literal)['sum', 'mean', 'max', 'min'] = 'sum'*) → [Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

Reduces the values of the rows to one per element: `[n, ...]` to `[*batch, ...]`.

Unlike those of [`torch.segment_reduce()`](https://docs.pytorch.org/docs/stable/generated/torch.segment_reduce.html#torch.segment_reduce), the sum and the mean have
second derivatives, which training on forces needs. PyTorch has none
through a compiled function: with [`torch.compile()`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html#torch.compile), compute the
forces inside that function, with [`torch.func.grad()`](https://docs.pytorch.org/docs/stable/generated/torch.func.grad.html#torch.func.grad).

Parameters:

- **x** (*Tensor*) - one value per row.
- **reduce** ([*str*](https://docs.python.org/3/builtins/stdtypes.html#str)*,**optional*) - `"sum"`, `"mean"`, `"max"` or
`"min"`. The last two do not take complex values. Defaults to
`"sum"`.

Returns:

The reduced values. The sum of integers and booleans is int64, and
their mean has the default float dtype; the other results have the
dtype of `x`. An element without rows gets 0 for the sum, NaN for
the mean, and the lowest (highest) value of the dtype for the
maximum (minimum).

Raises:

[**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) - if `x` does not have one value per row, or for another
 `reduce`.

Examples

```
>>> import torch
>>> from tensordict import Packed, TensorDict
>>> packed = Packed(TensorDict(batch_size=[4]), counts=[1, 3])
>>> packed.segment_reduce(torch.tensor([1.0, 2.0, 3.0, 4.0]), "mean")
tensor([1., 3.])
```

## Tutorials that use `Packed`

![](../../_images/sphx_glr_packed_crystals_thumb.png)

[Training on crystals of different sizes](../../tutorials/packed_crystals.html)

Training on crystals of different sizes