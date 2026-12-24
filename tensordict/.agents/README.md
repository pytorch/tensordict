# tensordict

This plugin gives a coding agent a short guide to
[tensordict](https://github.com/pytorch/tensordict), a PyTorch library that
keeps several tensors together as one object. The agent reads the guide when
you work on such code. It explains which container to use, how to save and load
data, how to batch samples of different sizes, and which mistakes to avoid.

The plugin is one text file, `skills/tensordict/SKILL.md`. It runs no code,
collects no data, and does not install tensordict. To install the library, see
the [documentation](https://docs.pytorch.org/tensordict/stable/installation.html).

## Example prompts

- Write a particle simulation in PyTorch that keeps the positions, velocities,
  and masses together, and saves every step to disk.
- Replace this dataclass of tensors with a `TensorClass`, and remove the methods
  that it no longer needs.
- My molecules have different numbers of atoms. Put them in one batch and
  compute the center of each molecule.

## Support

If the agent does not use the guide, ask it to use the tensordict skill. For
questions and problems, open an
[issue](https://github.com/pytorch/tensordict/issues).
