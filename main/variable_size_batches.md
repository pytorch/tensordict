# Batch samples of different sizes without padding

How do you batch samples that have different sizes in PyTorch, such as
molecules with different numbers of atoms, meshes with different numbers of
vertices, point clouds, time series, or token sequences? The default
`collate_fn` of a [`DataLoader`](https://docs.pytorch.org/docs/stable/utils/data.html#torch.utils.data.DataLoader) calls
[`torch.stack()`](https://docs.pytorch.org/docs/stable/generated/torch.stack.html#torch.stack), which raises for them, and padding every sample to the
largest one wastes memory and compute. A [`Packed`](reference/generated/tensordict.Packed.html#tensordict.Packed) entry of a
[`TensorDict`](reference/generated/tensordict.TensorDict.html#tensordict.TensorDict) or [`TensorClass`](reference/generated/tensordict.TensorClass.html#tensordict.TensorClass) holds the
atoms of all the molecules one after the other, without padding, and you
index, split, concatenate, move and save the batch as one object.

This page starts with packed entries, the layout to try first. Then it shows
the others on the same molecules: jagged nested tensors
([`torch.nested`](https://docs.pytorch.org/docs/stable/nested.html#module-torch.nested)), lazy stacks, and padded tensors with a mask. It ends
with a table to choose between them. Run the examples in order in one Python
session:

```
>>> import pickle
>>> import tempfile
>>> from functools import partial
>>> import torch
>>> from torch.utils.data import DataLoader
>>> from tensordict import Packed, TensorClass, TensorDict, collate, lazy_stack, pad_sequence
>>> _ = torch.manual_seed(0)
>>> device = "cuda" if torch.cuda.is_available() else "cpu"
```

Four molecules have 3, 5, 2 and 4 atoms. Each atom has an atomic number and
a position, and each molecule has one energy:

```
>>> num_atoms = [3, 5, 2, 4]
>>> molecules = [
... TensorDict(z=torch.randint(1, 10, (n,)), pos=torch.randn(n, 3), energy=torch.randn(()))
... for n in num_atoms
... ]
```

## Packed entries

Give the atoms a class of their own, and declare the field that holds them as
[`Packed`](reference/generated/tensordict.Packed.html#tensordict.Packed). Wrap the atoms of each molecule in it yourself:
the annotation does not do it. Without it, [`torch.stack()`](https://docs.pytorch.org/docs/stable/generated/torch.stack.html#torch.stack) raises for
molecules of different sizes, and a `DataLoader` gives a lazy stack. With
`batch_size=[n]`, each row of `Atoms` is one atom, and with
`batch_size=[]`, a `Molecule` is one sample ([Batch size, shapes, and indexing](concepts/batch_size.html#batch-size)). In the
comments, `[*batch]` is the batch size of the object: empty for one molecule,
`[4]` for a batch of four. [`torch.stack()`](https://docs.pytorch.org/docs/stable/generated/torch.stack.html#torch.stack) makes the batch, and so does
the default `collate_fn` of a `DataLoader`:

```
>>> class Atoms(TensorClass):
... z: torch.Tensor # [atoms]
... pos: torch.Tensor # [atoms, 3]
>>> class Molecule(TensorClass):
... atoms: Packed[Atoms]
... energy: torch.Tensor # [*batch]
>>> samples = [
... Molecule(Packed(Atoms(m["z"], m["pos"], batch_size=[n])), m["energy"], batch_size=[])
... for n, m in zip(num_atoms, molecules)
... ]
>>> packed = next(iter(DataLoader(samples, batch_size=4)))
>>> packed.batch_size, packed.atoms.batch_size, packed.atoms.counts
(torch.Size([4]), torch.Size([4]), tensor([3, 5, 2, 4]))
```

`counts` holds the number of atoms of each molecule, and both batch sizes
count molecules. An index selects molecules with their atoms, and
[`torch.cat()`](https://docs.pytorch.org/docs/stable/generated/torch.cat.html#torch.cat) joins them:

```
>>> large = packed[packed.atoms.counts > 2]
>>> large.atoms.counts
tensor([3, 5, 4])
>>> torch.cat([large, packed[:1]]).atoms.counts
tensor([3, 5, 4, 3])
```

`rows` holds all the atoms, as one `Atoms`, so a computation on them is
one call. `segment_reduce` reduces its result to one value for each
molecule, with `"sum"`, `"mean"`, `"max"` or `"min"`, and `per_row`
gives each atom the value of its molecule. Both have a backward pass, and
compile with [`torch.compile()`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html#torch.compile). `rows` is not a copy:
`atoms.pos = centered` would change the batch, and
`atoms.replace(pos=centered)` gives new atoms:

```
>>> atoms = packed.atoms.rows # batch size [14]
>>> center = packed.atoms.segment_reduce(atoms.pos, "mean")
>>> center.shape
torch.Size([4, 3])
>>> centered = atoms.pos - packed.atoms.per_row(center)
```

To keep only some of the atoms, index the rows with a mask, and count those that
stay in each molecule. Atom numbers in other entries, such as bonds, are then
out of date:

```
>>> keep = atoms.z > 3
>>> counts = packed.atoms.segment_reduce(keep, "sum")
>>> heavy = packed.replace(atoms=Packed(atoms[keep], counts=counts))
>>> heavy.atoms.counts
tensor([1, 4, 2, 3])
```

A batch can have several packed entries, each with its own counts, such as
the atoms and the bonds of a molecule: see [Compute on molecules, meshes, or graphs of different sizes](cookbook.html#cookbook-packed-samples) and
[Training on crystals of different sizes](tutorials/packed_crystals.html).

If the data set fits in memory, stack it once and take the batches from it
with an index, or pass it to a `DataLoader` in place of the list. No loop over
the samples runs then:

```
>>> dataset = torch.stack(samples)
>>> dataset[torch.tensor([3, 0])].atoms.counts
tensor([4, 3])
```

In a TensorDict, the keys of a packed entry go through `"rows"`:

```
>>> td = TensorDict(atoms=packed.atoms, energy=packed.energy, batch_size=[4])
>>> td["atoms", "rows", "pos"].shape, td[1]["atoms", "rows", "pos"].shape
(torch.Size([14, 3]), torch.Size([5, 3]))
```

## Jagged nested tensors in a TensorDict

A nested tensor with the `torch.jagged` layout stores the atoms of all the
molecules one after the other, with the offsets where each molecule starts.
Its first dimension is the batch, and its second one is ragged. A
TensorDict holds it as an entry whose first dimension is a batch dimension.
Build the atomic numbers on the offsets of the positions, so that the two
entries share them:

```
>>> pos = torch.nested.nested_tensor([m["pos"] for m in molecules], layout=torch.jagged)
>>> z = torch.nested.nested_tensor_from_jagged(
... torch.cat([m["z"] for m in molecules]), offsets=pos.offsets(), max_seqlen=5
... )
>>> batch = TensorDict(
... pos=pos, z=z, energy=torch.stack([m["energy"] for m in molecules]), batch_size=[4]
... )
>>> batch["pos"].offsets()
tensor([ 0, 3, 8, 10, 14])
>>> batch[1]["pos"].shape
torch.Size([5, 3])
```

[`densify()`](reference/generated/tensordict.TensorDictBase.densify.html#tensordict.TensorDictBase.densify) builds the same kind of
TensorDict from a list of samples in one call, with one set of offsets for
each entry: `lazy_stack(molecules).densify(layout=torch.jagged)`.

The batch stores the 14 atoms and the offsets, and nothing for the padding.
If one molecule had 30 atoms, a padded `pos` would hold 4 times 30
positions instead of 40:

```
>>> big = torch.nested.nested_tensor([torch.randn(n, 3) for n in (3, 5, 2, 30)], layout=torch.jagged)
>>> big.values().numel(), big.to_padded_tensor(0.0).numel()
(120, 360)
```

### Index, split and concatenate along the batch

Indexing with an int, a slice, a boolean mask or a tensor of indices,
`split`, `chunk` and [`torch.cat()`](https://docs.pytorch.org/docs/stable/generated/torch.cat.html#torch.cat) work along the batch dimension.
PyTorch does not slice, split, concatenate, or index with a mask or an
index tensor along the batch dimension of a jagged nested tensor itself: for
example, `pos[torch.tensor([3, 0])]` raises a `NotImplementedError`. The
entries that shared their offsets still share them in the result:

```
>>> picked = batch[torch.tensor([3, 0])]
>>> picked["pos"].offsets(), picked["pos"].offsets() is picked["z"].offsets()
(tensor([0, 4, 7]), True)
>>> [part.batch_size for part in batch.split([1, 3])]
[torch.Size([1]), torch.Size([3])]
>>> both = torch.cat([batch, batch[:2]])
>>> both.batch_size, both["pos"].offsets()
(torch.Size([6]), tensor([ 0, 3, 8, 10, 14, 17, 22]))
```

[`torch.stack()`](https://docs.pytorch.org/docs/stable/generated/torch.stack.html#torch.stack) raises, because the result would need a second ragged
dimension, which `torch.jagged` does not have. Use
[`lazy_stack()`](reference/generated/tensordict.lazy_stack.html#tensordict.lazy_stack) for that, as in the next section.

### Compute on the atoms

Many PyTorch operations accept a jagged nested tensor: elementwise
operations, [`Linear`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html#torch.nn.Linear), reductions over the ragged
dimension, softmax, and
[`scaled_dot_product_attention()`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html#torch.nn.functional.scaled_dot_product_attention). A mean over the
atoms gives one vector for each molecule:

```
>>> embed = torch.nn.Linear(3, 8)
>>> embed(batch["pos"]).mean(dim=1).shape
torch.Size([4, 8])
```

You can't train through this mean: in PyTorch 2.11 to 2.16, the backward pass
of a `sum` or `mean` over the ragged dimension raises. To train a model
that pools over the atoms, use a packed entry (Packed entries).

A function that reads such a TensorDict compiles with [`torch.compile()`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html#torch.compile).
After the first call, a batch with other lengths recompiles once with a
dynamic ragged dimension, and the next ones reuse that graph:

```
>>> def center(batch):
... return batch["pos"] - batch["pos"].mean(dim=1, keepdim=True)
>>> centered = torch.compile(center, fullgraph=True)(batch)
>>> centered.offsets()
tensor([ 0, 3, 8, 10, 14])
```

### Move, consolidate and pickle

`to(device)` moves the nested tensors with the other entries.
[`consolidate()`](reference/generated/tensordict.TensorDictBase.consolidate.html#tensordict.TensorDictBase.consolidate) copies all the leaves, the
values and offsets of the nested tensors included, into one storage, so that
`to(device)` copies one buffer and [`pickle`](https://docs.python.org/3/library/pickle.html#module-pickle) writes one (see
[Devices, dtypes, and memory](concepts/devices.html#devices)). Both keep the jagged layout:

```
>>> batch = batch.to(device)
>>> consolidated = batch.consolidate()
>>> consolidated.is_consolidated(), consolidated["pos"].is_nested
(True, True)
>>> pickle.loads(pickle.dumps(consolidated))["pos"].offsets().tolist()
[0, 3, 8, 10, 14]
```

### The same in a TensorClass

A [`TensorClass`](reference/generated/tensordict.TensorClass.html#tensordict.TensorClass) field can hold a jagged nested tensor
too, and the batch keeps its class through indexing and concatenation:

```
>>> class Molecules(TensorClass):
... z: torch.Tensor # [batch, atoms], jagged
... pos: torch.Tensor # [batch, atoms, 3], jagged
... energy: torch.Tensor # [batch]
>>> mols = Molecules(z=z, pos=pos, energy=batch["energy"].cpu(), batch_size=[4])
>>> type(mols[:2]).__name__, mols[:2].pos.offsets()
('Molecules', tensor([0, 3, 8]))
>>> torch.cat([mols, mols]).batch_size
torch.Size([8])
```

## Lazy stacks for samples whose shapes or keys differ

[`lazy_stack()`](reference/generated/tensordict.lazy_stack.html#tensordict.lazy_stack) keeps a list of samples as they are, and
acts on them as one tensordict. The samples can have different shapes, and
also different keys: here only the second molecule has partial charges. The
keys that only some samples have do not appear in `keys()`, and you read
them from those samples:

```
>>> charged = molecules[1].clone()
>>> charged["charge"] = torch.zeros(5)
>>> stack = lazy_stack([molecules[0], charged, molecules[2]])
>>> stack.batch_size, sorted(stack.keys())
(torch.Size([3]), ['energy', 'pos', 'z'])
>>> stack[1]["charge"].shape
torch.Size([5])
```

An entry with different shapes cannot be read as one tensor, so pass
`as_list`, `as_padded_tensor` or `as_nested_tensor` to
[`get()`](reference/generated/tensordict.TensorDictBase.get.html#tensordict.TensorDictBase.get). Writes go to the samples:

```
>>> [p.shape[0] for p in stack.get("pos", as_list=True)]
[3, 5, 2]
>>> stack.get("pos", as_padded_tensor=True).shape
torch.Size([3, 5, 3])
>>> stack[1]["charge"] += 1.0
>>> charged["charge"]
tensor([1., 1., 1., 1., 1.])
```

Each operation on a lazy stack runs once for each sample, in Python. Use it
to gather, route and edit samples, and turn it into nested tensors or a
padded batch before the model. [Variable-size data](concepts/stacking.html#stacking-variable-size) describes these
options in more detail.

## Batches from a DataLoader

[`collate()`](reference/generated/tensordict.collate.html#tensordict.collate) is a `collate_fn` for tensordicts and
tensorclasses. It stacks the samples densely if they have the same shapes,
and lazily otherwise. The default `collate_fn` of a `DataLoader` does the
same, so you pass [`collate()`](reference/generated/tensordict.collate.html#tensordict.collate) for its keyword arguments.
`nested_keys` stacks the named entries as jagged nested tensors, and the
other entries must then stack densely:

```
>>> loader = DataLoader(molecules, batch_size=4)
>>> type(next(iter(loader))).__name__
'LazyStackedTensorDict'
>>> loader = DataLoader(molecules, batch_size=4, collate_fn=partial(collate, nested_keys=["z", "pos"]))
>>> jagged = next(iter(loader))
>>> jagged["pos"].offsets(), jagged["energy"].shape
(tensor([ 0, 3, 8, 10, 14]), torch.Size([4]))
```

### Pad where the model needs dense input

`pad_keys` pads the named entries along their first dimension to the
longest sample, each with its own value, and `mask_key` stores a mask of
the values that are not padding. The other entries, such as the energy,
are stacked. Keys can be nested, here the atoms of each molecule are a
sub-tensordict:

```
>>> nested_samples = [
... TensorDict(atoms=m.select("z", "pos"), energy=m["energy"]) for m in molecules
... ]
>>> collate_fn = partial(
... collate, pad_keys={("atoms", "z"): 0, ("atoms", "pos"): 0.0}, mask_key="mask"
... )
>>> padded = next(iter(DataLoader(nested_samples, batch_size=4, collate_fn=collate_fn)))
>>> padded["atoms", "pos"].shape
torch.Size([4, 5, 3])
>>> padded["mask", "atoms", "z"]
tensor([[ True, True, True, False, False],
 [ True, True, True, True, True],
 [ True, True, False, False, False],
 [ True, True, True, True, False]])
```

`pad_keys` needs samples with an empty batch size. Outside a
`DataLoader`, [`pad_sequence()`](reference/generated/tensordict.pad_sequence.html#tensordict.pad_sequence) pads a list of tensordicts
in the same way, with a mapping of padding values and `return_mask`. It
pads every entry, so it raises `RuntimeError: Cannot pad scalars` for a
sample with a 0-dim entry, such as the energy here:

```
>>> padded = pad_sequence([m["atoms"] for m in nested_samples], return_mask=True)
>>> padded["pos"].shape, padded["masks", "pos"].sum(-1)
(torch.Size([4, 5, 3]), tensor([3, 5, 2, 4]))
```

## Flat arrays, nested and padded tensors from a packed entry

Functions for variable-length attention and graph libraries such as PyTorch
Geometric (PyG) take the atoms of all the molecules one after the other, and
either the offsets where each molecule starts (`cu_seqlens` in attention,
`ptr` in PyG) or the index of the molecule of each atom (`batch` in PyG).
A packed entry has both, in `int64`. FlashAttention takes `int32`: pass
`offsets.int()`:

```
>>> packed.atoms.offsets
tensor([ 0, 3, 8, 10, 14])
>>> packed.atoms.batch_index
tensor([0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 3, 3, 3, 3])
```

`offsets[1:] - 1` is the last row of each sample, if none is empty, such as
the last step of each time series:

```
>>> atoms.pos[packed.atoms.offsets[1:] - 1].shape
torch.Size([4, 3])
```

A field of the rows and the offsets make a jagged nested tensor, for example for
attention. Pass `max_seqlen`: without it, `to_padded_tensor` pads to the
total number of rows. The counts give the mask:

```
>>> counts = packed.atoms.counts
>>> longest = int(counts.max())
>>> pos = torch.nested.nested_tensor_from_jagged(
... packed.atoms.rows.pos, packed.atoms.offsets, max_seqlen=longest
... )
>>> mask = torch.arange(longest, device=counts.device) < counts.unsqueeze(-1)
>>> pos.to_padded_tensor(0.0).shape, mask.shape
(torch.Size([4, 5, 3]), torch.Size([4, 5]))
```

The other way round, pass `counts=ptr.diff()`, or
`counts=torch.bincount(batch, minlength=n)` for `n` graphs and a sorted
`batch`.

The `values()` and `offsets()` of a jagged nested tensor are the same
layout, so they make a packed entry without a copy. If its `lengths()` is not
`None`, as after [`torch.nested.narrow()`](https://docs.pytorch.org/docs/stable/nested.html#torch.nested.narrow), the values have gaps: call
`contiguous()` on it first. It is also how you save such a batch, because
[`memmap()`](reference/generated/tensordict.TensorDictBase.memmap.html#tensordict.TensorDictBase.memmap) and
[`save()`](reference/generated/tensordict.TensorDictBase.save.html#tensordict.TensorDictBase.save) raise a `NotImplementedError` for
jagged nested tensors:

```
>>> rows = TensorDict(z=jagged["z"].values(), pos=jagged["pos"].values(), batch_size=[14])
>>> atoms = Packed(rows, counts=jagged["pos"].offsets().diff())
>>> tmp = tempfile.TemporaryDirectory()
>>> _ = TensorDict(atoms=atoms, batch_size=[4]).save(tmp.name)
>>> saved = TensorDict.load(tmp.name)
>>> saved[1]["atoms", "rows", "pos"].shape
torch.Size([5, 3])
>>> del saved
>>> tmp.cleanup()
```

## Which layout to use

| Layout | Memory | What works | Use it for |
| --- | --- | --- | --- |
| Packed entries of a TensorDict or TensorClass | The values and one tensor of counts | Indexing, `stack`, `cat`, `split`, `to`, `save`, pickle, a `DataLoader`. The fields of `rows` are plain tensors, so every PyTorch op works on them, with its backward pass and in [`torch.compile()`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html#torch.compile). Not reductions of the batch or `vmap`. | The default for molecules, meshes, point clouds, graphs, and time series: models that pool over the atoms or pass values between them. Data sets of samples of different sizes. |
| Jagged nested tensors in a TensorDict or TensorClass | The values and one offsets tensor | Indexing, `split` and `cat` along the batch, `to`, `consolidate`, pickle, [`torch.compile()`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html#torch.compile), and the PyTorch ops that support nested tensors. Not `torch.stack`, `memmap` or `save`. | Attention and layers that act on each atom or token, and inference. A `sum`, `mean` or `max` over the atoms has no backward pass. |
| Lazy stack | The samples as they are | Different keys and shapes in one batch, writes into each sample. Each operation loops over the samples. | Gathering, routing and editing samples before the model. |
| Padded tensors with a mask | The longest sample times the batch size | Every PyTorch op, static shapes for [`torch.compile()`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html#torch.compile) and CUDA graphs if you pad to a fixed length. | Models and kernels that need dense input, or batches whose sizes are close. |
| PyG's `Batch` | The values, plus `batch` and `ptr` | PyG's message-passing layers. `Batch.from_data_list` shifts the `edge_index` of each graph by the number of nodes before it. | Graph neural networks built on PyG layers. `torch.cat` on a tensordict does not shift edge indices. |

## Limits of packed entries

- They are experimental: the API of [`Packed`](reference/generated/tensordict.Packed.html#tensordict.Packed), and the files
that `save` writes for it, can change in a minor release without a
deprecation cycle.
- All samples have the same keys, and the fields of the rows the same shape
after the first dimension. The rows can hold packed entries themselves
([Compute on molecules, meshes, or graphs of different sizes](cookbook.html#cookbook-packed-samples)). For samples with different keys, use
[`lazy_stack()`](reference/generated/tensordict.lazy_stack.html#tensordict.lazy_stack).
- A lazy stack of samples with packed entries works sample by sample. To read
such an entry for all of them, call `contiguous()` first, which gives a dense
batch. The rows themselves cannot be a lazy stack.
- A dense batch joins a lazy stack that you write into it with `update`,
`update_` or `batch[index] = value`, or that you combine it with by `+`,
`add_`, `maximum` and the like. All samples of the lazy stack must then
have the same keys, and all of their fields must stack. For other operations,
such as comparisons, `where`, `apply` and `lerp_`, call `contiguous()`
on the lazy stack first, or they can raise. The writes raise if such a lazy
stack lies further down in the value, except that `update` stores it under a
new key.
- A lazy stack takes a value that is dense, or stacked along the same dimension.
- A value can hold a plain tensordict or dict at the key of a packed entry.
Then `update`, `update_`, and `copy_` write it into the rows of the
entry, key by key. If the entry has as many rows in all as the batch has
samples, a tensordict with the batch size of the batch fits too. Row j then
takes the value of sample j, whichever sample it belongs to. To write the
rows of each sample, pass a [`Packed`](reference/generated/tensordict.Packed.html#tensordict.Packed) entry with the same
counts.
- A write cannot change the number of rows of a sample. Replace the whole
entry, as in Packed entries. An operation on the rows with
`inplace=True` that changes their number, such as `gather`, leaves the
counts as they are. The next selection, join, or write at an index then
raises, except in compiled code, where nothing notices.
- Arithmetic on the batch acts on every field of the rows, atom numbers
included.
- A slice that skips samples, such as `batch[::2]` or `batch[:, 0]`, copies
the rows and gives views of the other tensors. So an in-place operation on
it, as in `batch[::2].zero_()`, changes these tensors of the batch but not
its rows. Write `batch[::2] = 0`.
- In code under [`torch.compile()`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html#torch.compile), any index can copy the rows,
`batch[0]` too. So write `batch[0] = 0` instead of `batch[0].zero_()`.
An index also breaks the graph, as a boolean mask does for any tensor, because
the number of rows that it gives depends on the data. With `fullgraph=True`,
there is one graph, but a write of a dense batch into a lazy stack does not
compile.
- Once a process holds a packed entry, compiled code looks for one in what it
writes, joins, or leaves out. So a function that uses ordinary tensordicts can
compile again when a nested one that it only passes on has other keys than
before, as in `stack[0] = sample` with a new nested entry in `sample`. If
the keys change with each call, exclude that entry before the call.
- A compiled function that stacks samples compiles again for each new number of
samples, as for any list of tensors, and for each new pattern of samples with
0 or 1 rows, as [`torch.compile()`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html#torch.compile) treats these sizes apart. Once it
reaches the limit of compiles, `fullgraph=True` raises. Stack the samples
outside the compiled function, as a `DataLoader` does.
- If two operands in compiled code have different numbers of rows on a GPU, the
error is an assertion on the device. As after an index out of range, the
process cannot use CUDA afterward.
- `torch.export()` fixes the counts of a batch that the module takes as an
input: build the packed entry inside the module. With `strict=True`, the
module cannot return a batch with a packed entry: export it with
`strict=False`, or return tensors.
- Under a `FakeTensorMode`, [`Packed`](reference/generated/tensordict.Packed.html#tensordict.Packed) and the load of a saved
batch raise, because they read the counts. To get the shapes of a saved batch
without its data, load it with `device="meta"`.
- The rows of all the samples are together. A function that you give to
`apply`, and an operation along the rows such as `diff` or `cumsum`, go
from the last row of a sample to the first one of the next.
- An operation that would lose the counts raises: a reduction such as
`batch.sum()`, [`torch.vmap()`](https://docs.pytorch.org/docs/stable/generated/torch.vmap.html#torch.vmap), `to_dict`, `pad_keys` and
`nested_keys` of [`collate()`](reference/generated/tensordict.collate.html#tensordict.collate), the calls of
[`torch.distributed`](https://docs.pytorch.org/docs/stable/distributed.html#module-torch.distributed), and the export to HDF5, zarr or pandas.
- `torch.testing.assert_close` does not compare the counts. Use
[`tensordict.assert_close()`](reference/generated/tensordict.assert_close.html#tensordict.assert_close).

## Limits of jagged nested tensors

- One ragged dimension, right after the batch dimension. A TensorDict that
holds jagged nested tensors has one batch dimension: `reshape` and
`view` of the batch raise.
- [`torch.stack()`](https://docs.pytorch.org/docs/stable/generated/torch.stack.html#torch.stack) raises. Use [`lazy_stack()`](reference/generated/tensordict.lazy_stack.html#tensordict.lazy_stack).
- The backward pass of a `sum`, `mean` or `max` over the ragged dimension
raises (PyTorch 2.11 to 2.16). That of attention, `amax`, softmax, and
elementwise operations works.
- `memmap` and `save` raise. Save the packed values and offsets, as
above, or build the batch with `densify(layout=torch.strided)`.
- Writing a sample of another length in place, as in
`batch[0] = other_molecule`, raises, in a lazy stack too. Build a new
batch instead, for example with [`torch.cat()`](https://docs.pytorch.org/docs/stable/generated/torch.cat.html#torch.cat) of slices.
- Not every PyTorch op supports nested tensors. The [`torch.nested`](https://docs.pytorch.org/docs/stable/nested.html#module-torch.nested)
documentation lists the supported ones, and an op without support
raises an error.

## See also

- [Variable-size data](concepts/stacking.html#stacking-variable-size): lazy stacks, `get` with `as_list`,
`as_padded_tensor` and `as_nested_tensor`, `pad_sequence` and
`unpad_sequence`.
- [Pack variable-length sequences](cookbook.html#cookbook-packing): arrays for an attention kernel, token budgets and
balancing.
- [Load data and share it between processes](data_loading.html#data-loading): datasets, `collate_fn` and worker processes.