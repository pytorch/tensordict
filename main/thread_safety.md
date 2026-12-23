# Thread safety and free-threaded Python

This page lists which uses of tensordict are safe from several threads, which
ones need a lock of your own, and which known issues remain. It applies with
and without the GIL: with the GIL, threads still switch between Python
operations, so the known issues below happen there too.

## Running on free-threaded Python

tensordict runs on the free-threaded builds of CPython 3.14 and 3.15 (3.14t
and 3.15t), with PyTorch's free-threaded wheels. PyTorch marks its 3.15t
support as experimental, and [`torch.compile()`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html#torch.compile) from several threads does
not work yet
([pytorch/pytorch#168042](https://github.com/pytorch/pytorch/issues/168042)).

tensordict is pure Python, and importing it keeps the GIL off. So do numpy,
h5py, and zarr. Some optional packages turn the GIL back on when they are
imported, with a `RuntimeWarning`: mosaicml-streaming, which
[`to_mds()`](reference/generated/tensordict.TensorDictBase.to_mds.html#tensordict.TensorDictBase.to_mds) uses, imports Brotli and zstd, and both
turn it on. orjson, an optional JSON backend, has no free-threaded wheels;
tensordict uses the standard `json` module unless you choose orjson.

To check that the GIL is off, call `sys._is_gil_enabled()`, which returns
`False`. The `PYTHON_GIL=0` environment variable (or `-X gil=0`) keeps
the GIL off even for modules that do not declare that they support it, at
your own risk.

## What is safe without a lock

- Many threads that read one tensordict, locked or not, while no thread
writes to it: indexing, `get`, `keys`, `items`, `select`,
`exclude`, `clone`, `apply`, `unbind`, and `to`.
- tensordict's own thread pools: [`memmap()`](reference/generated/tensordict.TensorDictBase.memmap.html#tensordict.TensorDictBase.memmap) and
[`consolidate()`](reference/generated/tensordict.TensorDictBase.consolidate.html#tensordict.TensorDictBase.consolidate) with `num_threads`.
- One tensordict or tensorclass per thread, which no other thread uses.
- A mode block entered with `thread_local=True`: it applies to the calling
thread only. [`set_interaction_type`](reference/generated/tensordict.nn.set_interaction_type.html#tensordict.nn.set_interaction_type),
[`set_skip_existing`](reference/generated/tensordict.nn.set_skip_existing.html#tensordict.nn.set_skip_existing), and
[`set_composite_lp_aggregate`](reference/generated/tensordict.nn.set_composite_lp_aggregate.html#tensordict.nn.set_composite_lp_aggregate) take this argument.

For example, threads can read the same locked parameters:

```
>>> from concurrent.futures import ThreadPoolExecutor
>>> import torch
>>> from tensordict import TensorDict
>>> params = TensorDict(w=torch.ones(3), b=torch.zeros(3)).lock_()
>>> def score(x):
... return (params["w"] * x + params["b"]).sum().item()
>>> with ThreadPoolExecutor(max_workers=4) as pool:
... list(pool.map(score, [1.0, 2.0, 3.0, 4.0]))
[3.0, 6.0, 9.0, 12.0]
```

## What needs a lock of your own

In these cases, hold a lock around the calls, or give each thread its own
object:

- Writes to one tensordict or tensorclass from several threads, or a write
while another thread reads it.
- [`lock_()`](reference/generated/tensordict.TensorDictBase.lock_.html#tensordict.TensorDictBase.lock_) or
[`unlock_()`](reference/generated/tensordict.TensorDictBase.unlock_.html#tensordict.TensorDictBase.unlock_) on a tensordict that other threads
use, and [`share_memory_()`](reference/generated/tensordict.TensorDictBase.share_memory_.html#tensordict.TensorDictBase.share_memory_),
[`memmap_()`](reference/generated/tensordict.TensorDictBase.memmap_.html#tensordict.TensorDictBase.memmap_), or
[`consolidate()`](reference/generated/tensordict.TensorDictBase.consolidate.html#tensordict.TensorDictBase.consolidate) while other threads read it.
- [`to_module()`](reference/generated/tensordict.TensorDictBase.to_module.html#tensordict.TensorDictBase.to_module) on a module that other threads
call: inside the block, the module uses the new parameters in every
thread.
- A mode block entered without `thread_local=True`: it applies to all
threads while it lasts (see Mode blocks). [`set_printoptions`](reference/generated/tensordict.set_printoptions.html#tensordict.set_printoptions),
[`set_list_to_stack`](reference/generated/tensordict.set_list_to_stack.html#tensordict.set_list_to_stack),
[`set_capture_non_tensor_stack`](reference/generated/tensordict.set_capture_non_tensor_stack.html#tensordict.set_capture_non_tensor_stack), and
[`set_lazy_legacy`](reference/generated/tensordict.set_lazy_legacy.html#tensordict.set_lazy_legacy) have no such argument, and always
apply to all threads.
- [`torch.compile()`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html#torch.compile) from several threads, which PyTorch does not support.

## Mode blocks

Three blocks set a mode that [`tensordict.nn`](reference/nn.html#module-tensordict.nn) modules read on each call:
[`set_interaction_type`](reference/generated/tensordict.nn.set_interaction_type.html#tensordict.nn.set_interaction_type),
[`set_skip_existing`](reference/generated/tensordict.nn.set_skip_existing.html#tensordict.nn.set_skip_existing), and
[`set_composite_lp_aggregate`](reference/generated/tensordict.nn.set_composite_lp_aggregate.html#tensordict.nn.set_composite_lp_aggregate). Each takes a
`thread_local` argument:

- `thread_local=True`: the block applies to the calling thread only.
Blocks that other threads enter do not change the mode it sets, and blocks
without the flag that the same thread enters inside it stay in that thread
too.
- `thread_local=False`: the block applies to all threads while it lasts.
- Unspecified (the default): the block applies to all threads, as with
`False`. Starting with TensorDict 0.18, the default will change to
`thread_local=True`. Until then, a thread that reads a mode which differs
from the mode it will read with the same code in TensorDict 0.18 gets a
[`FutureWarning`](https://docs.python.org/3/builtins/exceptions.html#FutureWarning), once per thread and mode. In 0.18, a thread reads
the mode of its own newest open block, else the process-wide mode that
`thread_local=False` blocks and `.set()` give; inside its own block,
such a write changes its own mode, as in a `thread_local=True` block
today. To keep a block process-wide, pass `thread_local=False`; to get the
new behavior now, pass `thread_local=True`.

So two threads that hold blocks with the same mode, or a thread that reads
the mode it will read in 0.18 anyway, get no warning, and neither does a
program that runs no other thread. A thread does get one
when it reads a mode that blocks exiting out of order across threads left
behind, if 0.18 gives it another one, while a block with `thread_local`
unspecified is open in any thread. The blocks that tensordict enters
inside its own calls apply to the calling thread only, and do not warn.

[`set_composite_lp_aggregate.set()`](reference/generated/tensordict.nn.set_composite_lp_aggregate.html#tensordict.nn.set_composite_lp_aggregate.set)
sets the process-wide default, which threads outside their own default blocks
read without a warning, now and after TensorDict 0.18. Call it once, before
you start threads, for example right after the imports.

A thread started inside a `thread_local=True` block reads the process-wide
mode, not the block's; a thread started inside any other block reads the
block's mode while the block is open. The workers of tensordict's own thread
pools (the `num_threads` arguments) read the process-wide modes, as their
caller does outside of a `thread_local=True` block, and a block of their
caller does not make them warn.

Inside a function compiled with [`torch.compile()`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html#torch.compile), a block with
`thread_local` unspecified or `False` applies to all threads, and
compiled code never warns. A compiled module called inside such a block in
eager code reads the block's mode, as before. Enter `thread_local=True`
blocks outside of compiled functions.

## Known issues

Some tensordict calls change a process-wide setting during the call and
restore it at the end. When two threads make such calls at the same time,
one thread sees the other's setting, and the setting can stay changed after
both calls return
([#3622](https://github.com/pytorch/tensordict/issues/3622)):

- Every module call writes back the skip-existing mode that it saw when it
started. A call that overlaps another thread's
[`set_skip_existing`](reference/generated/tensordict.nn.set_skip_existing.html#tensordict.nn.set_skip_existing) block can leave the mode on, so
that later module calls return the stored outputs instead of running.
- While a probabilistic module samples with `generator=`, other threads
that draw random numbers draw from that generator instead of the global
one.
- [`from_zarr()`](reference/generated/tensordict.TensorDictBase.from_zarr.html#tensordict.TensorDictBase.from_zarr) and
[`to_zarr()`](reference/generated/tensordict.TensorDictBase.to_zarr.html#tensordict.TensorDictBase.to_zarr) turn off all warnings in all
threads for part of the call, except on free-threaded Python, where
[`warnings.catch_warnings`](https://docs.python.org/3/library/warnings.html#warnings.catch_warnings) applies to the calling thread only.