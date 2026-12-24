# Thread safety and free-threaded Python

This page lists which uses of tensordict are safe from several threads, which
ones need a lock of your own, and which known issues remain. It applies with
and without the GIL: with the GIL, threads still switch between Python
operations, so the known issues below happen there too. In short: threads can
share a tensordict that no thread writes to, and most modules that no thread
changes. Writes need a lock.

## Running on free-threaded Python

tensordict runs on the free-threaded builds of CPython 3.14 and 3.15 (3.14t
and 3.15t), with PyTorch's free-threaded wheels. PyTorch marks its 3.15t
support as experimental. Each change to tensordict is tested on both builds,
on CPU; 3.15t only with PyTorch's nightly build. On 3.14t, most tests also run
in four threads at once; many of the others change a process-wide setting, which
all threads share. The test suite, without the store and distributed tests, also
passed on a GPU with 3.14t in December 2026; CI does not repeat that run.

On these builds, call functions compiled with [`torch.compile()`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html#torch.compile) in the
main thread only. A call in another thread has crashed Python 3.14.0t, 3.14.6t,
and 3.14.7t
([pytorch/pytorch#208768](https://github.com/pytorch/pytorch/issues/208768)).
Python 3.14.10t has not crashed in tests, but there, calls from several threads
at the same time now and then run uncompiled, or raise an error with
`fullgraph=True`.

tensordict is pure Python, and importing it keeps the GIL off. So do numpy,
h5py, and zarr. Some packages turn the GIL back on for the whole process when
they are imported, with a `RuntimeWarning`:

- Triton, which PyTorch's CUDA wheels install. Parts of PyTorch import it:
optimizers, [`torch.compile()`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html#torch.compile), [`torch.func.grad()`](https://docs.pytorch.org/docs/stable/generated/torch.func.grad.html#torch.func.grad), jagged nested
tensors, and [`torch.utils.checkpoint.checkpoint()`](https://docs.pytorch.org/docs/stable/utils/checkpoint.html#torch.utils.checkpoint.checkpoint). Before PyTorch 2.16,
importing tensordict imports it too.
- Brotli and zstd, which mosaicml-streaming imports. tensordict uses it in
[`to_mds()`](reference/generated/tensordict.TensorDictBase.to_mds.html#tensordict.TensorDictBase.to_mds).

orjson, an optional JSON backend, has no free-threaded wheels; tensordict uses
the standard `json` module unless you choose orjson.

To check that the GIL is off, call `sys._is_gil_enabled()` once your program is
running, for example after its first training step: it returns `False` if the
GIL is off. After the imports is too early, as PyTorch imports Triton only when
one of the parts above is first used.

The `PYTHON_GIL=0` environment variable (or `-X gil=0`) keeps the GIL off even
for modules that do not declare that they support it, at your own risk. With
PyTorch's CUDA wheels, set it for a program that trains: otherwise its optimizer
imports Triton, and the threads run with the GIL from then on. With PyTorch 2.16
or later, calling a [`tensordict.nn`](reference/nn.html#module-tensordict.nn) policy does not import Triton.

## What is safe without a lock

- Many threads that read one tensordict, locked or not, while no thread
writes to it: indexing, `get`, `keys`, `items`, `select`,
`exclude`, `clone`, `apply`, `unbind`, and `to`. The tensordict can
be in memory, memory-mapped, or backed by an HDF5 or zarr file (these have no
`select` and `exclude`). For a [`TensorDictStore`](reference/generated/tensordict.store.TensorDictStore.html#tensordict.store.TensorDictStore),
hold a lock: tensordict's tests do not read one from several threads.
- Many threads that call one [`tensordict.nn`](reference/nn.html#module-tensordict.nn) module, such as a policy,
each with its own tensordict, as long as nothing changes the module meanwhile.
Some modules change when they are called: for example, batch normalization in
training mode, a lazy module that has no parameters yet, or a module of yours
that stores a value in `forward`. The next section names the tensordict
modules that need a lock, and Known issues describes two more cases:
sampling with `generator=`, and [`set_skip_existing`](reference/generated/tensordict.nn.set_skip_existing.html#tensordict.nn.set_skip_existing)
blocks without `thread_local=True`.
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
- Locks of tensordicts that share a sub-tensordict. Several threads may lock
them at the same time, but if one may unlock while another locks, use one lock
for both: otherwise the shared part can stay writable inside a locked
tensordict, until you unlock and lock that tensordict again.
- Changes to a module that other threads call, such as `load_state_dict`, an
optimizer step, `train()`, `eval()`, or `select_out_keys`: a call at the
same time can use a mix of old and new weights. Hold one lock around the change
and the calls, or load the weights into a new module at each update, and give
the threads that one.
- [`to_module()`](reference/generated/tensordict.TensorDictBase.to_module.html#tensordict.TensorDictBase.to_module) on a module that other threads
call: inside the block, the module uses the new parameters in every
thread. An [`EnsembleModule`](reference/generated/tensordict.nn.EnsembleModule.html#tensordict.nn.EnsembleModule) and
[`functional_vmap()`](reference/generated/tensordict.nn.functional_vmap.html#tensordict.nn.functional_vmap) enter such a block on their module in
each call, so calls that overlap can raise an error, return wrong outputs, or
leave the module with other parameters than its own. To give each thread its
own ensemble, make the copies with `pickle.loads(pickle.dumps(ensemble))`
while no thread calls the original. A copy keeps the weights of that moment, so
make new ones after an update. A deep copy is not enough: it still runs the
module of the original.
- Calls of one [`CudaGraphModule`](reference/generated/tensordict.nn.CudaGraphModule.html#tensordict.nn.CudaGraphModule): they share its input
and output buffers, so calls that overlap can return each other's outputs. To
give each thread its own, build them and call each one `warmup` times (2 by
default), one after the other, before you start the threads. The last of these
calls captures the graph, and while one thread captures a graph, calls in other
threads can raise a CUDA error.
- Hooks that several threads register on modules, on free-threaded Python, even
if each thread has its own modules: PyTorch numbers all hooks with one counter
that has no lock, so a module can lose one of its hooks without an error
([pytorch/pytorch#210980](https://github.com/pytorch/pytorch/issues/210980)).
[`select_out_keys()`](reference/generated/tensordict.nn.TensorDictModuleBase.html#tensordict.nn.TensorDictModuleBase.select_out_keys) registers a hook,
as do lazy modules such as [`torch.nn.LazyLinear`](https://docs.pytorch.org/docs/stable/generated/torch.nn.LazyLinear.html#torch.nn.LazyLinear). Hold one lock, or
build such modules before you start the threads.
- The first calls that make or use nested tensors with the `torch.jagged`
layout, on free-threaded Python, for example `get` with
`as_nested_tensor=True` or `densify(layout=torch.jagged)`. If several
threads make them at the same time, a race in PyTorch can raise
`RuntimeError: Unable to cast from non-held to held instance`
([pybind/pybind11#6353](https://github.com/pybind/pybind11/issues/6353)).
Before you start the threads, run each of these calls, and each operation on
such a nested tensor, once in the main thread. Small example data is enough.
- A mode block entered without `thread_local=True`, or a function decorated
with one: the mode applies to all threads while the block or the call lasts
(see Mode blocks).
[`set_printoptions`](reference/generated/tensordict.set_printoptions.html#tensordict.set_printoptions),
[`set_list_to_stack`](reference/generated/tensordict.set_list_to_stack.html#tensordict.set_list_to_stack),
[`set_capture_non_tensor_stack`](reference/generated/tensordict.set_capture_non_tensor_stack.html#tensordict.set_capture_non_tensor_stack), and
[`set_lazy_legacy`](reference/generated/tensordict.set_lazy_legacy.html#tensordict.set_lazy_legacy) have no such argument, and always
apply to all threads.
- One mode block object that several threads enter, such as a module-level
`MEAN = set_interaction_type("mean", thread_local=True)`: it keeps one
previous mode, which each entry overwrites, so an exit can restore another
thread's mode. Write the block in each thread instead:
`with set_interaction_type("mean", thread_local=True):`. Threads can share a
function decorated with such an object: each call enters a block of its own.
- [`torch.compile()`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html#torch.compile) and the functions that it returns: PyTorch does not
support compiling in several threads
([pytorch/pytorch#168042](https://github.com/pytorch/pytorch/issues/168042)).
On free-threaded Python a lock is not enough: call compiled functions in the
main thread only.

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
unspecified is open in any thread. When tensordict enters one of these three
blocks inside its own calls, the block applies to the calling thread only, and
does not warn. Known issues lists the calls that still change a setting for
all threads.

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

- When a call of a [`TensorDictModule`](reference/generated/tensordict.nn.TensorDictModule.html#tensordict.nn.TensorDictModule), a sequence, or a
probabilistic module ends, it sets the skip-existing mode back to what it was
when the call started. A call that overlaps another thread's
[`set_skip_existing`](reference/generated/tensordict.nn.set_skip_existing.html#tensordict.nn.set_skip_existing) block can leave the mode on, so
that later module calls return the stored outputs instead of running, or turn
it off inside the block, so that modules compute and overwrite stored
outputs. A block with `thread_local=True` avoids both.
- While a probabilistic module samples with `generator=`, other threads
that draw random numbers draw from that generator, and advance it, instead
of the global one. Two threads that sample with `generator=` at the same
time can draw from each other's generator or from the global one, and can
leave each generator, and the global one, in another's state. To avoid this,
hold one lock around such sampling and around every other random draw.
- [`from_modules()`](reference/generated/tensordict.TensorDictBase.from_modules.html#tensordict.TensorDictBase.from_modules) with its default arguments turns
the deprecated lazy legacy mode off during the call, and
[`map()`](reference/generated/tensordict.TensorDictBase.map.html#tensordict.TensorDictBase.map) with `chunksize=0` turns off the
deprecated capture of non-tensor stacks. If you turned one of these modes on,
other threads read it as off during the call, calls or blocks that overlap can
leave it changed, and two [`from_modules()`](reference/generated/tensordict.TensorDictBase.from_modules.html#tensordict.TensorDictBase.from_modules) calls at
the same time can raise an `IndexError`. Make such calls before you start
threads.
- [`from_zarr()`](reference/generated/tensordict.TensorDictBase.from_zarr.html#tensordict.TensorDictBase.from_zarr) and
[`to_zarr()`](reference/generated/tensordict.TensorDictBase.to_zarr.html#tensordict.TensorDictBase.to_zarr) turn off all warnings in all
threads for part of the call, except on free-threaded Python, where
[`warnings.catch_warnings`](https://docs.python.org/3/library/warnings.html#warnings.catch_warnings) applies to the calling thread only.