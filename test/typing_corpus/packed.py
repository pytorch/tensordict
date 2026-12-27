# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Batch samples of different sizes with ``Packed``."""

from __future__ import annotations

import torch
from tensordict import Packed, TensorClass, TensorDict


class Atoms(TensorClass):
    pos: torch.Tensor
    mass: torch.Tensor


class Crystal(TensorClass):
    atoms: Packed[Atoms]
    cell: torch.Tensor


def crystal(n: int) -> Crystal:
    atoms = Atoms(pos=torch.rand(n, 3), mass=torch.ones(n), batch_size=[n])
    return Crystal(atoms=Packed(atoms), cell=torch.eye(3), batch_size=[])


batch = Crystal.stack([crystal(n) for n in (3, 5, 2)])
atoms: Atoms = batch.atoms.rows
total: torch.Tensor = batch.atoms.segment_reduce(atoms.mass)
center = batch.atoms.segment_reduce(atoms.pos, "mean")
relative: torch.Tensor = atoms.pos - batch.atoms.per_row(center)
sizes: list[int] = batch.atoms.counts.tolist()
part = batch[1:]
part.atoms.rows.pos = part.atoms.rows.pos + 1
batch.atoms = Packed(atoms, counts=[4, 4, 2])
assert total.tolist() == [3.0, 5.0, 2.0]
assert relative.shape == torch.Size([10, 3])
assert sizes == [3, 5, 2]
assert batch.atoms.offsets.tolist() == [0, 4, 8, 10]

# The rows of a tensordict
packed = Packed(TensorDict(x=torch.arange(4.0), batch_size=[4]), counts=[1, 3])
td = TensorDict(steps=packed, batch_size=[2])
assert packed.segment_reduce(packed.rows["x"], "max").tolist() == [0.0, 3.0]
assert packed.global_index(torch.tensor([0, 2, 0, 1]), packed).tolist() == [0, 3, 1, 2]
assert td[1].batch_size == torch.Size([])
