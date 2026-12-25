# Contributing rules for AI agents (Claude, Codex, …)

House rules for LLM-driven contributions to `tensordict`. Sits on top of
[`CONTRIBUTING.md`](CONTRIBUTING.md); this file wins for AI-generated changes.
[`ARCHITECTURE.md`](ARCHITECTURE.md) maps the code: modules, class
hierarchy, and the places a new operation touches.

## Imports

- Module-top imports only. Two exceptions:
  - **Optional deps**: gate with `_has_<name> = importlib.util.find_spec("<name>") is not None`,
    then import lazily inside the function (or cache on `self._<name>`).
  - **Genuine circular imports**: try `from typing import TYPE_CHECKING` first.
- No wildcard imports. Add `from __future__ import annotations` to new `.py` files.

## Versioning, logging, timing

- Avoid branching on dependency versions: such code is dead once the minimum
  version rises, so raise the minimum instead. If a branch is unavoidable (for
  instance a small workaround for a torch bug), use `pyvers.implement_for`, not
  a hand-rolled `if torch.__version__ >= …`. tensordict plans to drop pyvers
  in 0.17, when its deprecated `implement_for` aliases go.
- No `print()` in library code. Use
  `from tensordict.utils import logger as tensordict_logger`.
- Time with `tensordict.utils.timeit`, not `time.time()`.

## Container model

`tensordict` *is* the container library — don't fork the abstraction:

- Extend `TensorDictBase` / `TensorDict` / `LazyStackedTensorDict` /
  `PersistentTensorDict` / `TensorClass` / `TypedTensorDict` rather than
  introducing parallel dict-like types.
- Use `NestedKey` semantics for keys.

## In-place conventions

Two distinct flavors of in-place operations, both supported but with
different contracts. Don't conflate them, and don't add an underscore
method for an op that can't honor the same-storage contract.

- **`method_` (trailing underscore)** — writes into the **same leaf
  tensor storage**; `data_ptr()` is preserved for every leaf. Only
  appropriate when the op doesn't change shape/dtype/layout (e.g.
  `add_`, `mul_`, `masked_fill_`). Mirrors PyTorch's own convention.
- **`method(inplace=True)`** — preserves the **TensorDict object
  identity and key set**; individual leaf storages may be replaced
  with freshly allocated tensors. The contract is "no extra
  TD-shaped allocation" plus "release each old leaf as its
  replacement is written" so peak memory stays close to ``1x``
  instead of ``2x``. The only meaningful flavor of in-place for
  shape-changing ops (e.g. `pad`, `repeat`, `gather`).

Shape-changing ops therefore get ``inplace=True`` only — never an
underscore variant, because they can't keep the same storage. See
`docs/source/overview.rst` (section "In-place conventions") for the
user-facing version.

## `torch.compile` / cudagraphs

Strongly encouraged — many downstream projects compile through us. Prefer
`torch.where` over Python `if`/`else` on tensor values; avoid data-dependent
shapes and `.item()` on hot paths; keep dtypes/devices stable. For hot paths
(core ops, keys, batched ops, `nn`, memmap/store), verify under
`torch.compile` and where reasonable cudagraphs — extend `test/compile/test_compile.py`
and `benchmarks/compile/` rather than inventing a new harness.

## Tests

Every new public class/function needs tests. **Don't create new test files**
when an existing `test/<area>/test_*.py` covers the area — extend it.

## Documentation

- Every new public class/function must be referenced in
  `docs/source/reference/{td,tc,nn,ttd}.rst`.
- Docstrings: Google style for Sphinx napoleon (`Args:` / `Keyword Args:` /
  `Returns:` / `Examples:`), following "Writing docstrings" in
  [`CONTRIBUTING.md`](CONTRIBUTING.md), with a runnable `>>>` example for
  every new public class. Cite paper + arXiv link if applicable.
- `tensordict/.agents/skills/tensordict/SKILL.md` is the guide that users' coding
  agents read, shipped in the wheel. Update it with any change that makes it
  untrue; `test_agent_skill` runs its code. Claude Code and Codex also install it
  from `main`, for users of the latest release: name the version that a new
  feature needs, and say what to use before it.
- No emojis anywhere (code, docs, commits, PRs).

## Tutorials

Headline features (new container type, major `nn` component, new storage
backend) ship a tutorial under `tutorials/sphinx_tuto/`. Sphinx-first: prose
in `# comments`, not `print(...)`. Mirror existing tutos: "What you will
learn" / "Conclusion" / "Further reading" sections.

## Benchmarks

Performance-relevant changes (core ops, keys, indexing/stacking, `nn`,
memmap, store, compile) extend `benchmarks/`. Pure correctness fixes don't
need one.

## Type hints

Public signatures carry hints. They're documentary (not mypy-enforced) but
must be accurate — wrong hints are worse than none.

## Deprecations

Two minor releases of warning before any breaking change, except for the APIs
that the docs mark as experimental. If the next release is `0.X`: deprecate in
`0.X`, default changes in `0.(X+1)`, removal in `0.(X+2)`. Use `DeprecationWarning` for removals, `FutureWarning` for
upcoming default changes, and **state the target version explicitly** in the
message.

Deprecate a name with the helpers in `tensordict/_deprecation.py`:
`deprecated` for a function, method or property, `deprecated_attributes` for
a module attribute (it returns the module's `__getattr__`), and
`warn_deprecated` for anything else, such as an argument value. They write
the message, and `test_deprecation_deadlines` fails once `version.txt`
reaches the removal release.

Environment variables are the exception to `DeprecationWarning` for
removals. Warn about a deprecated value with `warn_deprecated_env_var`, which
emits a `FutureWarning`. tensordict reads these variables at import time, and
Python's default filters hide a `DeprecationWarning` raised there.

Announce a default change with the phrase "Starting with TensorDict 0.X, the
default will change to ...". `test_deprecation_deadlines` finds such
announcements in the code, the docstrings, `README.md` and `docs/source`, and
fails once `version.txt` reaches 0.X.

## PR labels

Prefix the PR title with one of the canonical tags:

```
[BE] [Benchmark] [BugFix] [CI] [Compile] [Deprecation] [Distributed]
[Doc] [Feature] [Performance] [Quality] [Refactor] [Test] [Typing]
[Versioning]
```

`.github/workflows/pr-label.yml` fails on any prefix that
`.github/scripts/pr_title_label.sh` does not know, and
`.github/workflows/pr-label-apply.yml` adds the label that it maps to.

Pick the most specific. `[Feature]` = new user-facing capability;
`[BE]` = internal plumbing; `[Quality]` = lint/typing/cleanup;
`[Refactor]` = behavior-preserving restructure; `[Compile]` = `torch.compile` /
cudagraphs work.

## Releases

When asked to release a version, follow
[`.github/RELEASE_AGENT_PROMPT.md`](.github/RELEASE_AGENT_PROMPT.md). Prepare
and test the release without asking, then ask the maintainer once, with the
release notes and the commit to release, before anything is published.

## When in doubt

Read a recently-merged PR in the same area and match its conventions.
