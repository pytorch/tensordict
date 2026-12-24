"""
Training on crystals of different sizes
=======================================

Each crystal, molecule, mesh, or graph of a dataset has its own number of
atoms, nodes, or edges, so :func:`torch.stack` cannot make a batch of them.
A :class:`~tensordict.Packed` entry can: it stores the atoms of all the
crystals one after the other, without padding, and the batch still has one
element per crystal. This tutorial trains a small graph neural network on
such batches. It is for readers who write models of atomistic systems,
meshes, or graphs in PyTorch.

What you will learn:

- How to declare a field with a different number of rows in each sample, and
  how a ``DataLoader`` batches it.
- How to compute on the atoms of all the crystals at once, and how to go from
  crystals to atoms and back.
- How to use bonds, which hold the numbers of their atoms.
- How to train and compile a model on such batches.
- How to select, join, and save them.
"""

import tempfile

import torch
from tensordict import Packed, TensorClass
from torch import nn
from torch.utils.data import DataLoader

torch.manual_seed(0)

###############################################################################
# One crystal
# -----------
#
# The atoms of a crystal are a tensorclass with one row per atom, and its bonds
# another one with one row per bond. A bond holds the numbers of its two atoms.
# The crystal itself has one cell and one energy, whatever its size. Its batch
# size is empty, because it is a single sample:


class Atoms(TensorClass):
    species: torch.Tensor  # [atoms]
    position: torch.Tensor  # [atoms, 3], as fractions of the cell


class Bonds(TensorClass):
    ends: torch.Tensor  # [bonds, 2], two atom numbers


class Crystal(TensorClass):
    atoms: Packed[Atoms]
    bonds: Packed[Bonds]
    cell: torch.Tensor  # [*batch, 3, 3]
    energy: torch.Tensor  # [*batch]


###############################################################################
# This function stands for reading a file. It makes a ring of atoms at random
# positions, and an energy that grows as the bonds move away from a length that
# depends on the species. To stay short, it ignores the periodic images of the
# cell. :class:`~tensordict.Packed` wraps the rows of a sample:


def random_crystal():
    n = int(torch.randint(3, 30, ()))
    species = torch.randint(4, (n,))
    position = torch.rand(n, 3)
    ends = torch.stack([torch.arange(n), torch.arange(1, n + 1) % n], -1)
    cell = (2 + torch.rand(3)).diag()
    length = ((position[ends[:, 0]] - position[ends[:, 1]]) @ cell).norm(dim=-1)
    energy = (length - 1 - species[ends].float().mean(-1) / 4).pow(2).sum()
    return Crystal(
        atoms=Packed(Atoms(species, position, batch_size=[n])),
        bonds=Packed(Bonds(ends, batch_size=[n])),
        cell=cell,
        energy=energy,
        batch_size=[],
    )


###############################################################################
# A batch
# -------
#
# :func:`torch.stack` joins the crystals. The batch size of the result, and of
# its two packed entries, counts crystals:

batch = torch.stack([random_crystal() for _ in range(4)])
assert batch.batch_size == torch.Size([4])
assert batch.atoms.batch_size == torch.Size([4])
batch.atoms.counts

###############################################################################
# ``rows`` gives the atoms of all the crystals, as an ordinary ``Atoms``:

atoms = batch.atoms.rows
assert isinstance(atoms, Atoms)
assert atoms.batch_size == torch.Size([batch.atoms.counts.sum()])

###############################################################################
# From crystals to atoms and back
# -------------------------------
#
# Two methods link the two sizes:
#
# - ``per_row`` gives each atom the value of its crystal.
# - ``segment_reduce`` reduces the values of the atoms to one per crystal, with
#   ``"sum"``, ``"mean"``, ``"max"``, or ``"min"``.
#
# This converts the positions of all the atoms with the cell of their own
# crystal, then moves the center of each crystal to the origin:

cell = batch.atoms.per_row(batch.cell)
assert cell.shape == (len(atoms), 3, 3)
xyz = (atoms.position.unsqueeze(-2) @ cell).squeeze(-2)
center = batch.atoms.segment_reduce(xyz, "mean")
assert center.shape == (4, 3)
xyz = xyz - batch.atoms.per_row(center)

###############################################################################
# Bonds
# -----
#
# The ends of a bond are atom numbers within its crystal, so they start at 0 in
# each crystal of the batch. ``global_index`` turns them into numbers of rows
# in ``atoms``. Its second argument says to which crystal each bond belongs. It
# does not check the numbers: if those of a file start at 1, subtract 1 first.

ends = batch.atoms.global_index(batch.bonds.rows.ends, batch.bonds)
length = (xyz[ends[:, 0]] - xyz[ends[:, 1]]).norm(dim=-1)
species = atoms.species[ends].float().mean(-1)
energy = batch.bonds.segment_reduce((length - 1 - species / 4).pow(2), "sum")
torch.testing.assert_close(energy, batch.energy)

###############################################################################
# Because the stored numbers belong to one crystal, they stay right when you
# select or join crystals. If you index ``atoms`` with ``batch.bonds.rows.ends``
# itself, you get atoms of the wrong crystals, and no error: always go through
# ``global_index``.
#
# A model
# -------
#
# The network below embeds the species, passes messages along the bonds, and
# sums a contribution of each atom. Everything between ``global_index`` and
# ``segment_reduce`` is ordinary PyTorch code on tensors with one row per atom or
# per bond:


class Model(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.embed = nn.Embedding(4, width)
        self.message = nn.Sequential(
            nn.Linear(2 * width + 1, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.readout = nn.Sequential(nn.SiLU(), nn.Linear(width, 1))

    def forward(self, crystal):
        atoms = crystal.atoms
        ends = atoms.global_index(crystal.bonds.rows.ends, crystal.bonds)
        cell = atoms.per_row(crystal.cell)
        xyz = (atoms.rows.position.unsqueeze(-2) @ cell).squeeze(-2)
        length = (xyz[ends[:, 0]] - xyz[ends[:, 1]]).norm(dim=-1, keepdim=True)
        x = self.embed(atoms.rows.species)
        message = self.message(torch.cat([x[ends[:, 0]], x[ends[:, 1]], length], -1))
        x = x.index_add(0, ends[:, 0], message).index_add(0, ends[:, 1], message)
        return atoms.segment_reduce(self.readout(x).squeeze(-1), "sum")


###############################################################################
# Train it
# --------
#
# The default ``collate_fn`` of a ``DataLoader`` calls :func:`torch.stack`, so it
# needs no argument for these batches. The number of atoms changes from batch to
# batch. :func:`torch.compile` accepts that: after the second call, all batches of
# 64 crystals use the same graph. ``drop_last=True`` leaves out a smaller last batch,
# which can compile once more, as a batch without any bonds can.

dataset = [random_crystal() for _ in range(512)]
loader = DataLoader(  # noqa: TOR401
    dataset, batch_size=64, shuffle=True, drop_last=True
)
model = Model()
optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
compiled = torch.compile(model)
losses = []
for _ in range(10):
    for batch in loader:
        loss = (compiled(batch) - batch.energy).pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
assert sum(losses[-8:]) < 0.5 * sum(losses[:8])

###############################################################################
# On a GPU, ``batch.to("cuda")`` moves the atoms, the bonds, and the crystals
# in one call.
#
# Select, join, and save
# ----------------------
#
# An index on the batch selects crystals, with their atoms and bonds:

large = batch[batch.atoms.counts > 20]
assert (large.atoms.counts > 20).all()
assert len(large.atoms.rows) == large.atoms.counts.sum()
both = torch.cat([large, batch[:2]])
assert both.batch_size[0] == large.batch_size[0] + 2

###############################################################################
# A whole dataset fits in one object. Each batch is then one index, with no loop over
# crystals, which is faster than a list unless the batches have only a few crystals. A
# ``DataLoader`` takes it in place of the list. ``save`` writes one file per field and one
# for the counts of each packed entry, and an index on the loaded object reads only the
# crystals that you select:

everything = torch.stack(dataset)
with tempfile.TemporaryDirectory() as folder:
    everything.save(folder)
    loaded = Crystal.load(folder)
    picked = loaded[torch.randperm(512)[:64]]
    assert picked.batch_size == torch.Size([64])
    del loaded

###############################################################################
# Conclusion
# ----------
#
# A batch with :class:`~tensordict.Packed` fields has one element per crystal, so
# you stack, index, move, and save it as any tensorclass. A model computes on
# ``rows``, the atoms of all the crystals, and ``per_row``, ``segment_reduce``,
# and ``global_index`` link the two.
#
# Further reading
# ---------------
#
# - :ref:`variable-size-batches` compares this layout with nested tensors, lazy
#   stacks, and padding.
# - :doc:`tensorclass_particles` uses a tensorclass for the state of a
#   simulation, with the same number of particles in each system.
# - :ref:`tensorclass-guide` describes tensorclasses.
