# TensorDictBase.consolidate

TensorDictBase.consolidate(*filename: [Path](https://docs.python.org/3/library/pathlib.html#pathlib.Path) | [str](https://docs.python.org/3/builtins/stdtypes.html#str) | [None](https://docs.python.org/3/builtins/constants.html#None) = None*, ***, *num_threads=0*, *device: [device](https://docs.pytorch.org/docs/stable/tensor_attributes.html#torch.device) | [None](https://docs.python.org/3/builtins/constants.html#None) = None*, *non_blocking: [bool](https://docs.python.org/3/builtins/functions.html#bool) = False*, *inplace: [bool](https://docs.python.org/3/builtins/functions.html#bool) = False*, *return_early: [bool](https://docs.python.org/3/builtins/functions.html#bool) = False*, *use_buffer: [bool](https://docs.python.org/3/builtins/functions.html#bool) = False*, *share_memory: [bool](https://docs.python.org/3/builtins/functions.html#bool) = False*, *pin_memory: [bool](https://docs.python.org/3/builtins/functions.html#bool) = False*, *metadata: [bool](https://docs.python.org/3/builtins/functions.html#bool) = False*) → [None](https://docs.python.org/3/builtins/constants.html#None)

Copies all the leaves into one contiguous storage, and returns a tensordict of views of it.

A consolidated tensordict pickles and moves between devices faster,
because its leaves are one block of memory: [`to()`](tensordict.TensorDictBase.to.html#tensordict.TensorDictBase.to),
[`pickle`](https://docs.python.org/3/library/pickle.html#module-pickle), [`send()`](tensordict.TensorDictBase.send.html#tensordict.TensorDictBase.send) and [`broadcast()`](tensordict.TensorDictBase.broadcast.html#tensordict.TensorDictBase.broadcast) move that block
in one copy. The result is locked (see [Locking and temporary changes](../../concepts/keys.html#keys-locking)): you can
write into its leaves in place, but you cannot add or remove entries.
[`torch.save()`](https://docs.pytorch.org/docs/stable/generated/torch.save.html#torch.save) saves the result, but not a tensordict made from
its views that is not consolidated and has leaves of more than one
dtype (an index, a `select`, an unlocked copy): call `clone()` or
`consolidate()` on it first
(see [Consolidated files](../../saving.html#saving-torch-save-views)).

If the tensordict is already consolidated, `self` is returned and
the other arguments are ignored, except `pin_memory=True`: a
storage on the CPU that is not pinned is then copied into a pinned
one, and a new tensordict is returned, unless `filename`,
`inplace=True`, `return_early=True` with `num_threads > 1` or a
`device` other than the CPU is given, or no accelerator is
available. A `filename` other than its own
file writes nothing and emits a [`UserWarning`](https://docs.python.org/3/builtins/exceptions.html#UserWarning):
`td.contiguous().consolidate(filename=other)` writes a new file. A
`device` other than the one of the storage, and
`share_memory=True` with a storage that is not in shared memory,
are ignored with a [`FutureWarning`](https://docs.python.org/3/builtins/exceptions.html#FutureWarning). Starting with TensorDict
0.17, the default will change to honouring them, as for a tensordict
that is not consolidated: the call will return a new consolidated
tensordict. `td.contiguous().consolidate(...)` gives that result
now.

Parameters:

**filename** ([*str*](https://docs.python.org/3/builtins/stdtypes.html#str)*or**Path**,**optional*) - a file to use as the storage. The
leaves are views into a memory map of the file, and the
metadata is written after them, so that
[`from_consolidated()`](tensordict.TensorDictBase.from_consolidated.html#tensordict.TensorDictBase.from_consolidated) can read the file back. With
`use_buffer=False`, an existing file that is not empty is
replaced by a new file, and the tensordicts that map the old
file keep their data; its disk space is freed once none of
them maps it. If it cannot be replaced, as in a directory
that is not writable, or on Windows while the file is open
(for example mapped by a tensordict), the file is written in
place. Without a buffer, the tensordicts that map it then see
the new bytes, and a larger file keeps its size, with the
metadata at its end. For `use_buffer=True`, see
`use_buffer`. Defaults to `None`, which keeps the storage
in memory.

Keyword Arguments:

- **num_threads** ([*int*](https://docs.python.org/3/builtins/functions.html#int)*,**optional*) - the number of threads that copy the
leaves into the storage, by chunks of about equal size. When
`filename` is given, `return_early=False` and all the
leaves are on the CPU, one copy is faster and `num_threads`
is ignored. Defaults to `0`, which copies in the calling
thread.
- **device** ([*device*](https://docs.pytorch.org/docs/stable/tensor_attributes.html#torch.device)*,*[*str*](https://docs.python.org/3/builtins/stdtypes.html#str)*or*[*int*](https://docs.python.org/3/builtins/functions.html#int)*,**optional*) - the device of the
storage. Exclusive with `filename`, unless it is `"cpu"`.
Defaults to `None`, which uses the device of the tensordict,
or the CPU if it has none.
- **non_blocking** ([*bool*](https://docs.python.org/3/builtins/functions.html#bool)*,**optional*) - if `True`, copies between devices
can run asynchronously with respect to the host. Defaults to
`False`.
- **inplace** ([*bool*](https://docs.python.org/3/builtins/functions.html#bool)*,**optional*) - if `True`, the leaves of the tensordict
are replaced by the views, and `self` is returned. Defaults
to `False`.
- **return_early** ([*bool*](https://docs.python.org/3/builtins/functions.html#bool)*,**optional*) - if `True` and `num_threads > 1`,
returns a [`TensorDictFuture`](tensordict.utils.TensorDictFuture.html#tensordict.utils.TensorDictFuture) at once,
while the threads copy the leaves: `future.result()` waits
for them and returns the tensordict. Not supported with
`use_buffer=True` or `non_blocking=True`. Defaults to
`False`.
- **use_buffer** ([*bool*](https://docs.python.org/3/builtins/functions.html#bool)*,**optional*) - if `True` and `filename` is given,
the leaves are copied into a buffer in shared memory, which is
written to the file at the end. This can be faster on a remote
file system (for example NFS). In-place writes into the leaves
then do not reach the file. A save smaller than the existing
file replaces it by a new one, as with `use_buffer=False`
(see `filename`), unless the file's owner bits lack read or
write. Any other save, or one that cannot replace the file,
truncates the file before it writes it, so a tensordict or
process that maps the file may fault while the save runs,
and after it if the save shrank the file; after a save that
does not shrink the file, whether the tensordicts that map it
read the new data depends on the platform. Defaults to
`False`.
- **share_memory** ([*bool*](https://docs.python.org/3/builtins/functions.html#bool)*,**optional*) - if `True`, the storage is placed
in shared memory. Defaults to `False`.
- **pin_memory** ([*bool*](https://docs.python.org/3/builtins/functions.html#bool)*,**optional*) - if `True`, the storage is placed in
pinned memory. Defaults to `False`.
- **metadata** ([*bool*](https://docs.python.org/3/builtins/functions.html#bool)*,**optional*) - if `True`, the structure of the
tensordict is stored with the storage, which changes how the
result is pickled; [`send()`](tensordict.TensorDictBase.send.html#tensordict.TensorDictBase.send) and [`init_remote()`](tensordict.TensorDictBase.init_remote.html#tensordict.TensorDictBase.init_remote) use
it. It is always stored when `filename` is given. Defaults to
`False`.

Returns:

A consolidated tensordict, `self` if `inplace=True`, or a
[`TensorDictFuture`](tensordict.utils.TensorDictFuture.html#tensordict.utils.TensorDictFuture) of it if
`return_early=True` and `num_threads > 1`.

Note

The file written with `filename` holds the batch sizes and names
at the time of the call. Setting `batch_size` or `names` on the
result later does not change the file: call
`consolidate(filename=filename)` again on the result to write
them. Likewise, a pickle of the result is rebuilt from metadata
recorded here: setting the batch size of a nested tensordict, as in
`td["nested"].batch_size = ...`, may not update it until
`consolidate()` is called again.

Examples

```
>>> import pickle
>>> import torch
>>> from tensordict import TensorDict
>>> data = TensorDict({"a": torch.zeros(()), "b": {"c": torch.zeros(())}})
>>> data_consolidated = data.consolidate()
>>> # All the leaves share one storage.
>>> assert torch.tensor([
... v.untyped_storage().data_ptr() for v in data_consolidated.values(True, True)
... ]).unique().numel() == 1
>>> data_consolidated.is_consolidated(), data_consolidated.is_locked
(True, True)
>>> # A consolidated tensordict pickles as one buffer.
>>> restored = pickle.loads(pickle.dumps(data_consolidated))
>>> (restored == data).all()
True
```

Every tensordict class and every tensorclass has this method. For the
other methods, see [Methods by task](../td.html#api-tensordict-methods).

## Tutorials that use `consolidate`

![](../../_images/sphx_glr_serialization_speed_thumb.png)

[Benchmarking TensorDict serialization speed](../../tutorials/serialization_speed.html)

Benchmarking TensorDict serialization speed