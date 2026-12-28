---
name: tensordict
description: Use when PyTorch code keeps several tensors together as one object, such as the state of a simulation, particles, meshes, fields, trajectories, samples, or a dataset, and before you write a dataclass or dict of tensors with its own to(), __getitem__, stack, clone, save, or load. Covers TensorDict, TensorClass, datasets larger than memory, samples of different sizes, and torch.compile.
---

# tensordict

`TensorDict` is a dict of tensors, and `TensorClass` a dataclass of tensors, that share their leading dimensions (`batch_size`). Indexing, reshaping, stacking, `.to(device)`, arithmetic, and saving apply to every field at once. It is one pure-Python wheel for PyTorch 2.11 or later. Releases are not paired with PyTorch versions: depend on `tensordict` without a pin to match.

## Which one

| You have | Use |
|---|---|
| Fixed, named fields, and methods that act on them (a state, a particle set, a sample) | `TensorClass` |
| Names known only at run time, or nested groups (variables from a config file, a state dict) | `TensorDict` |
| Samples with different keys, or of different sizes that you edit one by one | `lazy_stack` of either |
| Samples of different sizes, to compute on together or to save (molecules, meshes, graphs, time series, token sequences) | a `Packed` field (0.17 or later, below) |
| A dataset or trajectory larger than memory | files that you fill step by step (below) |
| One or two tensors that are never indexed, stacked, or saved together, or a tight loop over tiny tensors | plain tensors or a dataclass: each operation on a container adds tens of microseconds |
| Tables to filter, group, and join, or code outside PyTorch | something else (pandas, Polars, xarray) |

## The core class of a library

```python
import torch
from tensordict import TensorClass


class Particles(TensorClass):
    pos: torch.Tensor  # [*batch, 3]
    vel: torch.Tensor  # [*batch, 3]
    mass: torch.Tensor  # [*batch]

    def step(self, force: torch.Tensor, dt: float) -> "Particles":
        vel = self.vel + dt * force / self.mass.unsqueeze(-1)
        return self.replace(pos=self.pos + dt * vel, vel=vel)


p = Particles(
    pos=torch.randn(8, 100, 3),
    vel=torch.zeros(8, 100, 3),
    mass=torch.ones(8, 100),
    batch_size=[8, 100],  # the dimensions that all fields share
)
p = p.step(-p.pos, 0.01)  # a spring force
one = p[0]  # Particles, batch_size [100]
heavy = p[p.mass > 0.5]  # a mask over the batch dimensions
pair = torch.stack([p, p.step(-p.pos, 0.01)])  # batch_size [2, 8, 100]
p = p.to("cpu", torch.float64)
```

Write each method for one item with any number of leading dimensions (`[..., 3]`): it then runs on one system, a batch, and a trajectory.

## Samples of different sizes

`lazy_stack` keeps the samples apart, so you compute on them one by one. To compute on many molecules, meshes, graphs, or time series in one call, put what varies in size in a `Packed` field (tensordict 0.17 or later):

```python
from tensordict import Packed


class Atoms(TensorClass):
    pos: torch.Tensor  # [atoms, 3]
    species: torch.Tensor  # [atoms]


class Bonds(TensorClass):
    ends: torch.Tensor  # [bonds, 2], atom numbers within the crystal


class Crystal(TensorClass):
    atoms: Packed[Atoms]  # a different number in each crystal
    bonds: Packed[Bonds]
    cell: torch.Tensor  # [*batch, 3, 3]


def make(n: int) -> Crystal:
    atoms = Atoms(pos=torch.rand(n, 3), species=torch.ones(n, dtype=torch.long), batch_size=[n])
    ends = torch.stack([torch.arange(n - 1), torch.arange(1, n)], dim=-1)
    bonds = Bonds(ends=ends, batch_size=[n - 1])
    return Crystal(atoms=Packed(atoms), bonds=Packed(bonds), cell=torch.eye(3), batch_size=[])


batch = torch.stack([make(5), make(3)])  # batch_size [2]; a DataLoader does this by itself
atoms = batch.atoms.rows  # an Atoms of batch_size [8]: the atoms of all the crystals
center = batch.atoms.segment_reduce(atoms.pos, "mean")  # [2, 3], one value per crystal
pos = atoms.pos - batch.atoms.per_row(center)  # each atom gets the value of its crystal
ends = batch.atoms.global_index(batch.bonds.rows.ends, batch.bonds)  # rows of atoms
length = (pos[ends[:, 0]] - pos[ends[:, 1]]).norm(dim=-1)
energy = batch.bonds.segment_reduce((length - 1) ** 2, "sum")  # [2]
large = batch[batch.atoms.counts > 4]  # a Crystal of batch_size [1], with its atoms and bonds
```

Before 0.17, there is no `Packed`: concatenate the items of all samples, keep the number of the sample of each item, and sum them with `index_add`, as in [this example](https://docs.pytorch.org/tensordict/0.16/variable_size_batches.html#packed-layout-with-offsets). When you concatenate bonds or mesh elements, add the number of the first atom or node of their sample.

Always read bonds, edges, and mesh elements through `global_index`: the stored numbers start at 0 in each sample, so without it you get rows of other samples, and no error. It does not check the range: subtract 1 from numbers that start at 1. Write each method for a batch: it also runs on a single sample. `Packed` is experimental. Nested tensors and padding are [other layouts](https://docs.pytorch.org/tensordict/stable/variable_size_batches.html).

## Save, load, compile

```python
import tempfile

path = tempfile.mkdtemp()
p.memmap(path)  # one file per field
loaded = Particles.load_memmap(path)  # reads only what you index

# Larger than memory: make the files first, in a new folder, then fill them step by step
steps, path = 20, tempfile.mkdtemp()
trajectory = p.expand(steps, *p.batch_size).memmap_like(path, existsok=False)
step = torch.compile(Particles.step)
for i in range(steps):
    p = step(p, -p.pos, 0.01)
    trajectory[i] = p
```

## Mistakes to avoid

- `batch_size` holds only the dimensions that every field shares. Keep a value that the whole batch shares, such as a periodic box or the connectivity of a mesh, in an object of its own. You can also wrap it, `box=UnbatchedTensor(box)`, with `from tensordict import UnbatchedTensor` (experimental), but only if all the objects that you stack or concatenate have the same value: the result keeps the first one. `memmap` does not take it.
- A field name that `TensorClass` already uses, such as `names` or `shape`, raises. Up to 0.16, so do `load`, `mean`, `size`, `values`, and the names of other methods. Rename the field, or write `class Mesh(TensorClass, shadow=True)`. `batch_size` is always taken.
- A list is split over the batch, or becomes a tensor. For one value that all items share, use `NonTensorData([...])`, with `from tensordict import NonTensorData`.
- `x.to(torch.float64)` also casts integer fields, such as indices. Write `x.to(torch.float64, cast_filter=tensordict.is_inexact)`.
- Read a field with `x.pos` or `x.get("pos")`, not `x["pos"]`: a tensorclass is indexed along its batch dimensions.
- An in-place write to an object from `load_memmap` changes its files. Call `.clone()` first.
- `TensorClass` is a base class. The decorator is `@tensorclass`.
- Don't write `to`, `clone`, `__getitem__`, `stack`, `save`, or `load` yourself: they exist, also for nested fields.

The documentation, as a list of Markdown pages: https://docs.pytorch.org/tensordict/stable/llms.txt
