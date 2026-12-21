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
threads while it lasts. [`set_printoptions`](reference/generated/tensordict.set_printoptions.html#tensordict.set_printoptions),
[`set_list_to_stack`](reference/generated/tensordict.set_list_to_stack.html#tensordict.set_list_to_stack),
[`set_capture_non_tensor_stack`](reference/generated/tensordict.set_capture_non_tensor_stack.html#tensordict.set_capture_non_tensor_stack), and
[`set_lazy_legacy`](reference/generated/tensordict.set_lazy_legacy.html#tensordict.set_lazy_legacy) have no such argument, and always
apply to all threads.
- [`torch.compile()`](https://docs.pytorch.org/docs/stable/generated/torch.compile.html#torch.compile) from several threads, which PyTorch does not support.

## Known issues

Some tensordict calls change a process-wide setting during the call and
restore it at the end. When two threads make such calls at the same time,
one thread sees the other's setting, and the setting can stay changed after
both calls return
([#3622](https://github.com/pytorch/tensordict/issues/3622)):

- A [`ProbabilisticTensorDictSequential`](reference/generated/tensordict.nn.ProbabilisticTensorDictSequential.html#tensordict.nn.ProbabilisticTensorDictSequential) call can leave
[`interaction_type()`](reference/generated/tensordict.nn.interaction_type.html#tensordict.nn.interaction_type) changed, so that a deterministic
policy samples at random from then on.
- Every module call writes back the skip-existing mode that it saw when it
started. A call that overlaps another thread's
[`set_skip_existing`](reference/generated/tensordict.nn.set_skip_existing.html#tensordict.nn.set_skip_existing) block can leave the mode on, so
that later module calls return the stored outputs instead of running.
- With log-probability aggregation turned on, a probabilistic module that
computes the log-probability of a
[`CompositeDistribution`](reference/generated/tensordict.nn.distributions.CompositeDistribution.html#tensordict.nn.distributions.CompositeDistribution) turns it off
in all threads for the call: probabilistic modules in other threads raise
`RuntimeError`, and the mode can stay off.
- Two overlapping reads of `NonTensorStack.data` can raise
`AttributeError` and leave the non-tensor capture mode on, together with
the `CAPTURE_NONTENSOR_STACK` environment variable, so that
[`torch.stack()`](https://docs.pytorch.org/docs/stable/generated/torch.stack.html#torch.stack) of rows with equal strings returns one string.
- A write of strings into a memory-mapped tensordict can raise
`RuntimeError` while another thread writes strings into another
memory-mapped tensordict.
- While a probabilistic module samples with `generator=`, other threads
that draw random numbers draw from that generator instead of the global
one.
- [`from_zarr()`](reference/generated/tensordict.TensorDictBase.from_zarr.html#tensordict.TensorDictBase.from_zarr) and
[`to_zarr()`](reference/generated/tensordict.TensorDictBase.to_zarr.html#tensordict.TensorDictBase.to_zarr) turn off all warnings in all
threads for part of the call, except on free-threaded Python, where
[`warnings.catch_warnings`](https://docs.python.org/3/library/warnings.html#warnings.catch_warnings) applies to the calling thread only.