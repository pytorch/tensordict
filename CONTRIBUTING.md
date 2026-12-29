# Contributing to tensordict

[![Nightly](https://github.com/pytorch/tensordict/actions/workflows/nightly_orchestrator.yml/badge.svg)](https://github.com/pytorch/tensordict/actions/workflows/nightly_orchestrator.yml)
[![Nightly Dashboard](https://img.shields.io/badge/Nightly-Dashboard-blue)](https://pytorch.github.io/tensordict/nightly-status/)
[![CPU Benchmarks](https://img.shields.io/badge/Benchmarks-CPU-blue)](https://pytorch.github.io/tensordict/dev/bench/cpu/)
[![GPU Benchmarks](https://img.shields.io/badge/Benchmarks-GPU-blue)](https://pytorch.github.io/tensordict/dev/bench/gpu/)

This page says how to report a bug, ask for a feature, and, once a maintainer
agrees, send a pull request.

[`ARCHITECTURE.md`](ARCHITECTURE.md) maps the code: what each module is for,
the class hierarchy, and the places a new operation touches.

## Before you open a pull request

If you don't maintain tensordict, open a pull request only for an issue
labeled `actionable`. A maintainer adds that label when they will review an
outside fix for the issue. Say `Closes #N`, `Fixes #N`, or `Part of #N` for
that issue in the pull request. A comment such as "I'd like to work on this",
or a general "PRs welcome", does not make an issue `actionable`. For a
feature, open the feature request first, and wait for a maintainer to mark it.

Pull requests from outside the maintainers that link no `actionable` issue
will be closed at once, with neither a human nor an agent review. A bot closes
them.

The maintainers have coding agents too, so a fix for someone else's issue
rarely helps them. An issue for a bug that you hit in your own work, with a
minimal script that reproduces it, helps a lot. So does a feature request for
a concrete project of yours. [`AGENTS.md`](AGENTS.md) says the same to coding
agents.

## Installing the library
Install the library as suggested in the README. For advanced features,
it is preferable to install the nightly built of pytorch.

Make sure you install tensordict in develop mode by running
```
pip install -e .
```
in your shell. tensordict is pure Python, so this needs no compiler.

## Formatting your code
**Type annotation**

tensordict does not enforce type hints at runtime, but they must be accurate: tensordict ships `py.typed`, so users' type checkers read them. CI type-checks a corpus of user code against them with mypy and pyright, and runs the [ty](https://docs.astral.sh/ty/) type checker on the package itself, which fails when a change adds diagnostics to a file (for a few noisy rules it only reports them). To run the ty check locally, from the repository root:
```
uv venv --python 3.12 .ty-venv
uv pip install --python .ty-venv/bin/python --torch-backend cpu \
    -c .github/ci-constraints.txt -r .github/ty-requirements.txt
python .github/scripts/ty_ratchet.py
```
If a new diagnostic is a ty false positive, or a file was renamed or moved (its
counts start again from 0 under the new path), `python .github/scripts/ty_ratchet.py --update`
rewrites the baseline in `.github/ty-baseline.json`; say why in the PR.

**Linting**

Before your PR is ready, you'll probably want your code to be checked. The
checks are [ruff](https://docs.astral.sh/ruff/) (formatting, linting and import
sorting, configured in `pyproject.toml`) and torchfix. They can be run easily by installing
```
pip install pre-commit
```
and running
```
pre-commit run --all-files
```
from within the tensordict cloned directory.

You can also install [pre-commit hooks](https://pre-commit.com/) (using `pre-commit install`
). You can disable the check by appending `-n` to your commit command: `git commit -m <commit message> -n`

## Writing docstrings

The API reference is built from the docstrings by Sphinx's napoleon extension,
in Google style. Its reader wants to know what a call does, what each argument
means, and what comes back.

- Start with one sentence that says what the call does or returns, in the
  third person: "Returns a new tensordict with ...", "Stacks ...".
- If needed, add a short paragraph on what a user must know: whether the result
  is a new object, a view, or `self`, and what happens in the cases users hit
  (a missing key, a locked tensordict, a lazy stack).
- Document every argument under `Args:`, and the keyword-only ones under
  `Keyword Args:`, as `name (type, optional): what it controls.`, and end the
  entry of an argument that has a default with `Defaults to ``value``.` Add
  `Returns:` when the first sentence does not say what comes back, and
  `Raises:` for the errors a user may want to catch.
- Give each class and each frequently used function an `Examples:` section
  that runs as copied: import what it uses, use fixed values or
  `torch.manual_seed`, and show the output of each expression.
- Write code and literals in double backticks (``` ``None`` ```): single
  backticks render in italics. Link other objects with `:class:`, `:meth:`
  and `:func:`, and the concept pages with `:ref:`.
- Keep it as short as the call allows. A property or an in-place twin needs one
  line; a class or a main entry point can need a page. Leave out how it is
  implemented, unless that changes what the user does.

## Pull Requests
Outside the maintainers, a pull request needs an issue labeled `actionable`:
see [Before you open a pull request](#before-you-open-a-pull-request).

1. Fork the repo and create your branch from `main`.
2. If you've added code that should be tested, add tests.
3. If you've changed APIs, update the documentation.
4. Ensure the test suite passes.
5. Make sure your code lints.
6. If you haven't already, complete the Contributor License Agreement ("CLA").

Link the issue that the pull request is for, with `Closes #N`, `Fixes #N`, or `Part of #N`.

## Contributor License Agreement ("CLA")
In order to accept your pull request, we need you to submit a CLA. You only need
to do this once to work on any of Facebook's open source projects.

Complete your CLA here: <https://code.facebook.com/cla>

## Issues
We use GitHub issues to track public bugs. Please ensure your description is
clear and has sufficient instructions to be able to reproduce the issue.

For suspected security vulnerabilities, follow [SECURITY.md](SECURITY.md) and
use the private reporting channel. Do not file a public issue with vulnerability
details.

## License
By contributing to tensordict, you agree that your contributions will be licensed
under the LICENSE file in the root directory of this source tree.
