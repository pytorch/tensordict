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
| Samples of different sizes, to store and read one by one | `lazy_stack` of either |
| Samples of different sizes, to compute on together | one flat `TensorClass` with an index field (below) |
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

`lazy_stack` keeps the samples apart, so you compute on them one by one. To compute on many molecules, meshes, or graphs in one call, put the items of all samples in one `TensorClass`, with a field that says which sample each belongs to:

```python
class Atoms(TensorClass):
    pos: torch.Tensor  # [atoms, 3]
    species: torch.Tensor  # [atoms]
    system: torch.Tensor  # [atoms], the index of the system


def pack(systems: list[Atoms]) -> Atoms:
    return torch.cat([s.replace(system=torch.full_like(s.system, i)) for i, s in enumerate(systems)])


def make(n: int) -> Atoms:
    zeros = torch.zeros(n, dtype=torch.long)
    return Atoms(pos=torch.rand(n, 3), species=zeros + 1, system=zeros, batch_size=[n])


atoms = pack([make(5), make(3)])  # batch_size [8]
n_atoms = torch.bincount(atoms.system, minlength=2)
centers = atoms.pos.new_zeros(2, 3).index_add(0, atoms.system, atoms.pos) / n_atoms.unsqueeze(-1)
second = atoms[atoms.system == 1]  # batch_size [3]
```

Values per system, such as the lattice or the energy, go in a second `TensorClass` with `batch_size=[systems]`. Bonds and mesh elements hold the numbers of their atoms or nodes: when you pack them, add the number of the first atom or node of their system. Nested tensors and padding are [other layouts](https://docs.pytorch.org/tensordict/stable/variable_size_batches.html).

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
