# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import argparse
import concurrent.futures
import contextlib
import gc
import io
import itertools
import json
import os
import pickle
import shutil
import stat
import subprocess
import sys
import threading
import time
import warnings
import weakref
import zipfile
from contextlib import nullcontext
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from typing import Any

import pytest
import torch
from _utils_internal import get_available_devices, LockContention
from tensordict import (
    _td as td_module,
    _td_memmap as td_memmap,
    is_non_tensor,
    lazy_stack,
    LazyStackedTensorDict,
    NonTensorData,
    NonTensorStack,
    Packed,
    tensorclass,
    TensorDict,
    TypedTensorDict,
)
from tensordict._base import serialization as td_serialization
from tensordict.base import _unwrap
from tensordict.memmap import _is_writable, MemoryMappedTensor
from tensordict.nn import TensorDictParams
from tensordict.utils import _get_shared_executor
from torch import multiprocessing as mp
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

TIMEOUT = 100
# Windows has no os.getuid, and no root that can write to read-only files
_IS_ROOT = hasattr(os, "getuid") and os.getuid() == 0


@pytest.mark.parametrize(
    "dtype",
    [
        torch.half,
        torch.float,
        torch.double,
        torch.int,
        torch.uint8,
        torch.long,
        torch.bool,
        torch.complex64,
        torch.complex128,
    ],
)
@pytest.mark.parametrize("shape", [[2], [1, 2]])
def test_memmap_data_type(dtype, shape):
    """Test that MemoryMappedTensor can be created with a given data type and shape."""
    t = torch.tensor([1, 0], dtype=dtype).reshape(shape)
    m = MemoryMappedTensor.from_tensor(t)
    assert m.dtype == t.dtype
    assert (m == t).all()
    assert m.shape == t.shape

    assert m.contiguous().dtype == t.dtype
    assert (m.contiguous() == t).all()
    assert m.contiguous().shape == t.shape

    assert m.clone().dtype == t.dtype
    assert (m.clone() == t).all()
    assert m.clone().shape == t.shape


@pytest.mark.parametrize("index", [None, 0])
def test_memmap_new(index):
    t = torch.tensor([1])
    m = MemoryMappedTensor.from_tensor(t)
    if index is not None:
        m1 = m[index]
    else:
        m1 = m
    m2 = MemoryMappedTensor.from_tensor(m1)
    assert isinstance(m2, MemoryMappedTensor)
    assert m2._filename == m1._filename
    # assert m2.filename == m2.file.name
    # assert m2.filename == m2.file._closer.name
    if index is not None:
        assert m2.contiguous() == t[index]
    m2c = m2.contiguous()
    assert isinstance(m2c, torch.Tensor)
    assert m2c == m1


@pytest.mark.parametrize("device", get_available_devices())
def test_memmap_same_device_as_tensor(device):
    """
    Created MemoryMappedTensor should be on the same device as the input tensor.
    Check if device is correct when .to(device) is called.
    """
    t = torch.tensor([1], device=device)
    m = MemoryMappedTensor.from_tensor(t)
    assert m.device == torch.device("cpu")


@pytest.mark.parametrize("device", get_available_devices())
def test_memmap_create_on_same_device(device):
    """Test if the device arg for MemoryMappedTensor init is respected."""
    with pytest.raises(ValueError) if device.type != "cpu" else nullcontext():
        MemoryMappedTensor([3, 4], device=device)
    # assert m.device == torch.device(device)


@pytest.mark.parametrize(
    "value", [torch.zeros([3, 4]), MemoryMappedTensor.from_tensor(torch.zeros([3, 4]))]
)
@pytest.mark.parametrize("shape", [[3, 4]])
def test_memmap_zero_value(value, shape):
    """
    Test if all entries are zeros when MemoryMappedTensor is created with size.
    """
    device = "cpu"
    value = value.to(device)
    expected_memmap_tensor = MemoryMappedTensor.from_tensor(value)
    m = MemoryMappedTensor(torch.zeros(tuple(shape), device=device))
    assert m.shape == (3, 4)
    assert torch.all(m == expected_memmap_tensor)
    assert torch.all(m + torch.ones([3, 4], device=device) == 1)


def test_existing(tmp_path):
    tensor = torch.zeros(())
    t1 = MemoryMappedTensor.from_tensor(  # noqa: F841
        tensor, filename=tmp_path / "file.memmap"
    )
    with pytest.raises(RuntimeError, match="already exists"):
        MemoryMappedTensor.from_tensor(tensor, filename=tmp_path / "file.memmap")
    MemoryMappedTensor.from_tensor(
        tensor, filename=tmp_path / "file.memmap", existsok=True
    )


def test_existing_symlink_is_rejected(tmp_path):
    target = tmp_path / "target"
    target.write_bytes(b"unchanged")
    link = tmp_path / "file.memmap"
    link.symlink_to(target)

    with pytest.raises(RuntimeError, match="through symlink"):
        MemoryMappedTensor.from_tensor(
            torch.zeros(()),
            filename=link,
            existsok=True,
        )

    assert target.read_bytes() == b"unchanged"


@pytest.mark.parametrize("shape", [(), (3, 4)])
@pytest.mark.parametrize("dtype", [None, torch.float, torch.double, torch.int])
@pytest.mark.parametrize("device", [None] + get_available_devices())
@pytest.mark.parametrize("from_path", [True, False])
class TestConstructors:
    @pytest.mark.parametrize("shape_arg", ["expand", "arg", "kwarg"])
    def test_zeros(self, shape, dtype, device, tmp_path, from_path, shape_arg):
        if from_path:
            filename = tmp_path / "file.memmap"
        else:
            filename = None
        if device is not None and device.type != "cpu":
            with pytest.raises(RuntimeError):
                MemoryMappedTensor.zeros(
                    shape, dtype=dtype, device=device, filename=filename
                )
            return
        if shape_arg == "expand":
            with pytest.raises(TypeError) if shape == () else nullcontext():
                t = MemoryMappedTensor.zeros(
                    *shape, dtype=dtype, device=device, filename=filename
                )
            if shape == ():
                return
        elif shape_arg == "arg":
            t = MemoryMappedTensor.zeros(
                shape, dtype=dtype, device=device, filename=filename
            )
        elif shape_arg == "kwarg":
            t = MemoryMappedTensor.zeros(
                shape=shape, dtype=dtype, device=device, filename=filename
            )

        assert t.shape == shape
        if dtype is not None:
            assert t.dtype is dtype
        if filename is not None:
            assert t.filename == str(Path(filename).absolute())
        assert (t == 0).all()

    @pytest.mark.parametrize("shape_arg", ["expand", "arg", "kwarg"])
    def test_ones(self, shape, dtype, device, tmp_path, from_path, shape_arg):
        if from_path:
            filename = tmp_path / "file.memmap"
        else:
            filename = None
        if device is not None and device.type != "cpu":
            with pytest.raises(RuntimeError):
                MemoryMappedTensor.ones(
                    shape, dtype=dtype, device=device, filename=filename
                )
            return
        if shape_arg == "expand":
            with pytest.raises(TypeError) if shape == () else nullcontext():
                t = MemoryMappedTensor.ones(
                    *shape, dtype=dtype, device=device, filename=filename
                )
            if shape == ():
                return
        elif shape_arg == "arg":
            t = MemoryMappedTensor.ones(
                shape, dtype=dtype, device=device, filename=filename
            )
        elif shape_arg == "kwarg":
            t = MemoryMappedTensor.ones(
                shape=shape, dtype=dtype, device=device, filename=filename
            )
        assert t.shape == shape
        if dtype is not None:
            assert t.dtype is dtype
        if filename is not None:
            assert t.filename == str(Path(filename).absolute())
        assert (t == 1).all()

    @pytest.mark.parametrize("shape_arg", ["expand", "arg", "kwarg"])
    def test_empty(self, shape, dtype, device, tmp_path, from_path, shape_arg):
        if from_path:
            filename = tmp_path / "file.memmap"
        else:
            filename = None
        if device is not None and device.type != "cpu":
            with pytest.raises(RuntimeError):
                MemoryMappedTensor.empty(
                    shape, dtype=dtype, device=device, filename=filename
                )
            return
        if shape_arg == "expand":
            with pytest.raises(TypeError) if shape == () else nullcontext():
                t = MemoryMappedTensor.empty(
                    *shape, dtype=dtype, device=device, filename=filename
                )
            if shape == ():
                return
        elif shape_arg == "arg":
            t = MemoryMappedTensor.empty(
                shape, dtype=dtype, device=device, filename=filename
            )
        elif shape_arg == "kwarg":
            t = MemoryMappedTensor.empty(
                shape=shape, dtype=dtype, device=device, filename=filename
            )
        assert t.shape == shape
        if dtype is not None:
            assert t.dtype is dtype
        if filename is not None:
            assert t.filename == str(Path(filename).absolute())

    @pytest.mark.parametrize("shape_arg", ["expand", "arg", "kwarg"])
    def test_full(self, shape, dtype, device, tmp_path, from_path, shape_arg):
        if from_path:
            filename = tmp_path / "file.memmap"
        else:
            filename = None
        if device is not None and device.type != "cpu":
            with pytest.raises(RuntimeError):
                MemoryMappedTensor.full(
                    shape, fill_value=2, dtype=dtype, device=device, filename=filename
                )
            return
        if shape_arg == "expand":
            with pytest.raises(TypeError) if shape == () else nullcontext():
                t = MemoryMappedTensor.full(
                    *shape, fill_value=2, dtype=dtype, device=device, filename=filename
                )
            if shape == ():
                return
        elif shape_arg == "arg":
            t = MemoryMappedTensor.full(
                shape, fill_value=2, dtype=dtype, device=device, filename=filename
            )
        elif shape_arg == "kwarg":
            t = MemoryMappedTensor.full(
                shape=shape, fill_value=2, dtype=dtype, device=device, filename=filename
            )
        assert t.shape == shape
        if dtype is not None:
            assert t.dtype is dtype
        if filename is not None:
            assert t.filename == str(Path(filename).absolute())
        assert (t == 2).all()

    def test_zeros_like(self, shape, dtype, device, tmp_path, from_path):
        if from_path:
            filename = tmp_path / "file.memmap"
        else:
            filename = None
        tensor = -torch.ones(shape, dtype=dtype, device=device)
        t = MemoryMappedTensor.zeros_like(tensor, filename=filename)
        assert t.shape == shape
        if dtype is not None:
            assert t.dtype is dtype
        if filename is not None:
            assert t.filename == str(Path(filename).absolute())
        assert (t == 0).all()

    def test_ones_like(self, shape, dtype, device, tmp_path, from_path):
        if from_path:
            filename = tmp_path / "file.memmap"
        else:
            filename = None
        tensor = -torch.ones(shape, dtype=dtype, device=device)
        t = MemoryMappedTensor.ones_like(tensor, filename=filename)
        assert t.shape == shape
        if dtype is not None:
            assert t.dtype is dtype
        if filename is not None:
            assert t.filename == str(Path(filename).absolute())
        assert (t == 1).all()

    def test_full_like(self, shape, dtype, device, tmp_path, from_path):
        if from_path:
            filename = tmp_path / "file.memmap"
        else:
            filename = None
        tensor = -torch.ones(shape, dtype=dtype, device=device)
        t = MemoryMappedTensor.full_like(tensor, 2, filename=filename)
        assert t.shape == shape
        if dtype is not None:
            assert t.dtype is dtype
        if filename is not None:
            assert t.filename == str(Path(filename).absolute())
        assert (t == 2).all()

    def test_from_filename(self, shape, dtype, device, tmp_path, from_path):
        if from_path:
            filename = tmp_path / "file.memmap"
        else:
            filename = None
        if dtype is None:
            dtype = torch.float32
        tensor = -torch.randint(10, shape, dtype=dtype, device=device)
        t = MemoryMappedTensor.full_like(tensor, 2, filename=filename)
        if filename is not None:
            t2 = MemoryMappedTensor.from_filename(filename, dtype=dtype, shape=shape)
        else:
            t2 = MemoryMappedTensor._from_handler(
                t._handler, dtype=dtype, shape=shape, index=None
            )
        torch.testing.assert_close(t, t2)

    def test_from_storage(self, shape, dtype, device, tmp_path, from_path):
        if from_path:
            filename = tmp_path / "file.memmap"
        else:
            filename = None
        if dtype is None:
            dtype = torch.float32
        tensor = -torch.randint(10, shape, dtype=dtype, device=device)
        t = MemoryMappedTensor.from_tensor(tensor, filename=filename)
        t2 = MemoryMappedTensor.from_storage(
            t.untyped_storage(), shape=shape, dtype=dtype
        )
        assert type(t2) is MemoryMappedTensor
        assert t2.shape == shape
        assert t2.dtype is dtype
        assert t2.data_ptr() == t.data_ptr()
        if filename is None:
            # a storage without a file still cannot be pickled
            return
        assert t2.filename == t.filename
        # pickles by its file, as t does, also when indexed
        index = (slice(1, None),) * len(shape)
        for view in (t2, t2[index]):
            loaded = pickle.loads(pickle.dumps(view))
            assert loaded.filename == t.filename
            torch.testing.assert_close(loaded, view)
        loaded.fill_(3)
        assert (t[index] == 3).all()


class TestIndexing:
    @staticmethod
    def _recv_and_send(
        queue_out,
        queue_in,
        filename,
        shape,
    ):
        t = queue_in.get(timeout=TIMEOUT)
        assert isinstance(t, MemoryMappedTensor)
        assert t._filename == filename
        assert t.shape == shape
        assert (t == 0).all()
        msg = "done"
        queue_out.put(msg)

        msg = queue_in.get(timeout=TIMEOUT)
        assert msg == "modified"
        assert (t == 1).all()
        queue_out.put("done!!")

        msg = queue_in.get(timeout=TIMEOUT)
        assert msg == "deleted"

    def test_simple_index(self):
        t = MemoryMappedTensor.from_tensor(torch.zeros(10))
        # int
        assert isinstance(t[0], MemoryMappedTensor)
        assert t[0]._filename == t._filename
        assert t[0].shape == torch.Size([])
        assert t.shape == torch.Size([10])

    def test_range_index(self):
        t = MemoryMappedTensor.from_tensor(torch.zeros(10))
        # int
        assert isinstance(t[:2], MemoryMappedTensor)
        assert t[:2]._filename == t._filename
        assert t[:2].shape == torch.Size([2])
        assert t.shape == torch.Size([10])

    def test_double_index(self):
        t = MemoryMappedTensor.from_tensor(torch.zeros(10))
        y = t[:2]
        # int
        assert isinstance(y, MemoryMappedTensor)
        assert y._filename == t._filename
        assert y._handler is t._handler
        assert y.shape == torch.Size([2])
        assert t.shape == torch.Size([10])
        y = y[:1]
        # int
        assert isinstance(y, MemoryMappedTensor)
        assert y._filename == t._filename
        assert y._handler is t._handler
        assert y.shape == torch.Size([1])
        assert t.shape == torch.Size([10])

    @staticmethod
    def _check_view(parent, view, expected):
        # the view is on the file or the shared memory of its parent
        assert type(view) is MemoryMappedTensor
        assert view._filename == parent._filename
        assert view._handler is parent._handler
        assert view._mode == parent._mode
        assert torch.as_tensor(view._parent_shape).equal(
            torch.as_tensor(parent._parent_shape)
        )
        assert view.shape == expected.shape
        assert (view == expected).all()
        if parent._filename is None:
            with pytest.raises(RuntimeError, match="no file associated"):
                view.filename
            if os.name == "nt":
                # the handler pickles through a fd
                return
            loaded = pickle.loads(ForkingPickler.dumps(view))
        else:
            assert view.filename == parent.filename
            # the form that the filename setter stores
            assert view._filename == str(Path(view._filename).absolute())
            loaded = pickle.loads(pickle.dumps(view))
        assert type(loaded) is MemoryMappedTensor
        assert loaded._filename == parent._filename
        assert loaded._mode == parent._mode
        assert loaded.shape == expected.shape
        assert (loaded == expected).all()

    @pytest.mark.parametrize(
        "make_view",
        [
            lambda t: t[1],
            lambda t: t[1:3],
            lambda t: t[1, :, 1],
            lambda t: t[..., 0],
            lambda t: t[None],
            lambda t: t[::2],
            lambda t: t[1:][0][1:],
            lambda t: t.unbind(0)[2],
            lambda t: t.unbind(1)[1],
            lambda t: t.chunk(2, dim=1)[1],
            lambda t: t.split(1, dim=2)[1],
            lambda t: t[1:].unbind(1)[0],
            lambda t: t[:, 1:].chunk(2)[1],
            lambda t: t.split(3)[0][2],
        ],
        ids=[
            "int",
            "slice",
            "tuple",
            "ellipsis",
            "none",
            "step",
            "view-of-view",
            "unbind",
            "unbind-dim1",
            "chunk",
            "split",
            "slice-unbind",
            "slice-chunk",
            "split-int",
        ],
    )
    @pytest.mark.parametrize(
        "source",
        ["file", "anonymous", "r", "r+", "unpickled", "td", "loaded-td", "atomic-td"],
    )
    def test_view_keeps_file(self, make_view, source, tmp_path):
        # #3570: a view takes the file name of its parent as it is, and it has
        # the file, the handler and the mode that it had through the setter
        data = torch.arange(24).view(4, 3, 2)
        if source == "anonymous":
            t = MemoryMappedTensor.from_tensor(data)
        elif source in ("td", "loaded-td", "atomic-td"):
            if source == "atomic-td" and sys.platform == "win32":
                pytest.skip("atomic=True is not supported on Windows")
            td = TensorDict(a=data, batch_size=[4])
            td = td.memmap(tmp_path / "td", atomic=source == "atomic-td")
            if source == "loaded-td":
                td = TensorDict.load_memmap(tmp_path / "td")
            t = td["a"]
        else:
            filename = tmp_path / "tensor.memmap"
            t = MemoryMappedTensor.from_tensor(data, filename=filename)
            if source == "unpickled":
                t = pickle.loads(pickle.dumps(t))
            elif source != "file":
                t = MemoryMappedTensor.from_filename(
                    filename, data.dtype, data.shape, mode=source
                )
        assert (t._filename is None) == (source == "anonymous")
        self._check_view(t, make_view(t), make_view(data))

    @pytest.mark.parametrize("with_filename", [False, True])
    def test_view_keeps_file_nested(self, with_filename, tmp_path):
        # #3570: the same for the views of a nested tensor
        tensors = [torch.arange(6).view(2, 3), torch.arange(8).view(2, 4)]
        filename = tmp_path / "nested.memmap" if with_filename else None
        t = MemoryMappedTensor.from_tensor(
            torch.nested.nested_tensor(tensors), filename=filename
        )
        assert (t._filename is None) == (not with_filename)
        self._check_view(t, t[1], tensors[1])
        self._check_view(t, t[1][1:], tensors[1][1:])
        self._check_view(t, t.unbind(0)[0][:, 1], tensors[0][:, 1])
        self._check_view(t, t[..., 0][1], tensors[1][:, 0])

    def test_view_keeps_file_after_chdir(self, tmp_path, monkeypatch):
        # #3570: the file name of a view is absolute, like its parent's: it
        # does not follow the working directory
        (tmp_path / "saved").mkdir()
        (tmp_path / "other").mkdir()
        monkeypatch.chdir(tmp_path / "saved")
        data = torch.arange(6).view(2, 3)
        t = MemoryMappedTensor.from_tensor(data, filename="tensor.memmap")
        td = TensorDict(a=data, batch_size=[2]).memmap("td")
        filename = t.filename
        td_filename = td["a"].filename
        assert os.path.isabs(filename)
        assert os.path.isabs(td_filename)
        assert os.path.samefile(filename, tmp_path / "saved" / "tensor.memmap")
        assert os.path.samefile(td_filename, tmp_path / "saved" / "td" / "a.memmap")
        monkeypatch.chdir(tmp_path / "other")
        views = (t[1], t[:1], t[1:][0], *t.unbind(0), *t.chunk(2), *t.split(1), *t)
        for view in views:
            assert view.filename == filename
        assert pickle.loads(pickle.dumps(t[1])).filename == filename
        assert (pickle.loads(pickle.dumps(t[1])) == data[1]).all()
        for sub in (td[1], td[:1], *td.unbind(0)):
            assert sub["a"].filename == td_filename
        assert not os.listdir(tmp_path / "other")

    def test_view_does_not_call_pathlib(self, tmp_path, monkeypatch):
        # #3570: a view has the file name of its parent, which is absolute
        # already, so only opening a file goes through pathlib
        data = torch.arange(24).view(4, 3, 2)
        t = MemoryMappedTensor.from_tensor(data, filename=tmp_path / "tensor.memmap")
        td = TensorDict(a=data, b=data + 1, batch_size=[4]).memmap(tmp_path / "td")
        calls = []

        def counting_path(*args):
            calls.append(args)
            return Path(*args)

        # tensordict.memmap is also a function of the package
        monkeypatch.setattr(sys.modules["tensordict.memmap"], "Path", counting_path)
        views = [t[1], t[1:3], t[1][0], t[..., 0], *t]
        views += [*t.unbind(1), *t.chunk(2), *t.split(1, dim=2)]
        views += [td[1]["a"], td[1:3]["b"], *(sub["a"] for sub in td.unbind(0))]
        for view in views:
            assert type(view) is MemoryMappedTensor
            assert view.filename in (t.filename, td["a"].filename, td["b"].filename)
        assert not calls
        loaded = MemoryMappedTensor.from_filename(t.filename, data.dtype, data.shape)
        assert loaded.filename == t.filename
        assert calls

    @pytest.mark.parametrize(
        "make_view",
        [
            lambda t: t[1][2],
            lambda t: t[1:][0],
            lambda t: t[:, 1:][:, 1],
            lambda t: t[..., ::2][1, :, 1:],
            lambda t: t[1:][0][1:][::2],
            lambda t: t[None][0, -1],
            lambda t: t[None],
            lambda t: t[1].unbind(0)[2],
            lambda t: t[:, 1:].unbind(1)[1],
            lambda t: t[1:].chunk(2, dim=2)[1],
            lambda t: t[:, 1:].split(1, dim=1)[1],
        ],
        ids=[
            "int-int",
            "slice-int",
            "slices",
            "step",
            "four-indices",
            "none-int",
            "none",
            "unbind",
            "unbind-dim1",
            "chunk",
            "split",
        ],
    )
    @pytest.mark.parametrize("with_filename", [False, True])
    def test_pickle_view_of_view(self, make_view, with_filename, tmp_path):
        if not with_filename and os.name == "nt":
            pytest.skip("the handler pickles through a fd")
        data = torch.arange(24).view(2, 3, 4)
        filename = tmp_path / "tensor.memmap" if with_filename else None
        t = MemoryMappedTensor.from_tensor(data, filename=filename)
        view = make_view(t)
        hows = ["forking", "pickle", "torch.save"] if with_filename else ["forking"]
        for how in hows:
            loaded = self._pickle_and_load(view, how)
            assert isinstance(loaded, MemoryMappedTensor)
            assert loaded.shape == view.shape
            assert (loaded == make_view(data)).all()
        # it is a view of the same memory
        loaded.fill_(-1)
        assert (view == -1).all()
        assert (t == -1).sum() == view.numel()

    @staticmethod
    def _pickle_and_load(tensor, how):
        if how == "forking":
            return pickle.loads(ForkingPickler.dumps(tensor))
        if how == "pickle":
            return pickle.loads(pickle.dumps(tensor))
        buffer = io.BytesIO()
        torch.save(tensor, buffer)
        buffer.seek(0)
        return torch.load(buffer, weights_only=False)

    def test_pickle_td_view_of_view(self, tmp_path):
        td = TensorDict(a=torch.arange(12).view(3, 4), batch_size=[3, 4])
        sub = td.memmap(tmp_path)[1:][1:]
        loaded = pickle.loads(pickle.dumps(sub))
        assert loaded.batch_size == sub.batch_size
        assert loaded["a"].shape == sub["a"].shape
        assert (loaded["a"] == td["a"][2:]).all()

    @pytest.mark.parametrize("with_filename", [False, True])
    def test_pickle_empty_view_of_view(self, with_filename, tmp_path):
        if not with_filename and os.name == "nt":
            pytest.skip("the handler pickles through a fd")
        filename = tmp_path / "tensor.memmap" if with_filename else None
        t = MemoryMappedTensor.from_tensor(
            torch.arange(12).view(3, 4), filename=filename
        )
        hows = ["forking", "pickle", "torch.save"] if with_filename else ["forking"]
        # no index selects the first two from t: they slice a dim that None
        # added to length 0
        for view in (t[2][None][3:], t[None][1:], t[1:][5:]):
            for how in hows:
                loaded = self._pickle_and_load(view, how)
                assert isinstance(loaded, MemoryMappedTensor)
                assert loaded.shape == view.shape
                assert loaded.dtype == view.dtype

    def test_pickle_td_empty_view_of_view(self, tmp_path):
        td = TensorDict(a=torch.arange(12).view(3, 4), batch_size=[3])
        sub = td.memmap(tmp_path / "td")[2][None][3:]
        loaded = pickle.loads(pickle.dumps(sub))
        assert loaded.batch_size == torch.Size([0])
        assert loaded["a"].shape == torch.Size([0, 4])
        # torch gives the storage of a tensor with no elements the data_ptr 0,
        # so indexing it with a tensor gives a copy that is wrapped as a view
        td = TensorDict(
            obs=torch.arange(12.0).view(4, 3), info=torch.zeros(4, 0), batch_size=[4]
        ).memmap(tmp_path / "empty_leaf")
        sample = td[torch.tensor([0, 2])]
        for view in (sample[1], sample.unbind(0)[1]):
            loaded = pickle.loads(pickle.dumps(view))
            assert loaded["info"].shape == torch.Size([0])
            assert (loaded["obs"] == td["obs"][2]).all()
        loaded = pickle.loads(pickle.dumps(pickle.loads(pickle.dumps(sample))[0]))
        assert loaded["info"].shape == torch.Size([0])

    @pytest.mark.flaky(reruns=5, reruns_delay=5)
    def test_send_across_procs(self, tmp_path):
        t = MemoryMappedTensor.from_tensor(
            torch.zeros(10), filename=tmp_path / "tensor.memmap"
        )
        queue_in = mp.Queue(1)
        queue_out = mp.Queue(1)
        filename = t._filename
        assert filename is not None
        p = mp.Process(
            target=TestIndexing._recv_and_send,
            args=(queue_in, queue_out, filename, torch.Size([10])),
        )
        p.start()
        try:
            queue_out.put(t, block=True)
            msg = queue_in.get(timeout=TIMEOUT)
            assert msg == "done"

            t.fill_(1.0)
            queue_out.put("modified", block=True)
            msg = queue_in.get(timeout=TIMEOUT)
            assert msg == "done!!"

            del t
            queue_out.put("deleted")
        finally:
            p.join()

    @pytest.mark.flaky(reruns=5, reruns_delay=5)
    def test_send_across_procs_index(self, tmp_path):
        t = MemoryMappedTensor.from_tensor(
            torch.zeros(10), filename=tmp_path / "tensor.memmap"
        )
        queue_in = mp.Queue(1)
        queue_out = mp.Queue(1)
        filename = t._filename
        assert filename is not None
        p = mp.Process(
            target=TestIndexing._recv_and_send,
            args=(queue_in, queue_out, filename, torch.Size([3])),
        )
        p.start()
        try:
            queue_out.put(t[:3], block=True)
            msg = queue_in.get(timeout=TIMEOUT)
            assert msg == "done"

            t.fill_(1.0)
            queue_out.put("modified", block=True)
            msg = queue_in.get(timeout=TIMEOUT)
            assert msg == "done!!"

            del t
            queue_out.put("deleted")
        finally:
            p.join()

    @pytest.mark.flaky(reruns=5, reruns_delay=5)
    def test_send_across_procs_split(self, tmp_path):
        t = MemoryMappedTensor.from_tensor(
            torch.zeros(10), filename=tmp_path / "tensor.memmap"
        )
        queue_in = mp.Queue(1)
        queue_out = mp.Queue(1)
        filename = t._filename
        assert filename is not None
        p = mp.Process(
            target=TestIndexing._recv_and_send,
            args=(queue_in, queue_out, filename, torch.Size([3])),
        )
        p.start()
        try:
            queue_out.put(t.split((3, 3, 4), 0)[0], block=True)
            msg = queue_in.get(timeout=TIMEOUT)
            assert msg == "done"

            t.fill_(1.0)
            queue_out.put("modified", block=True)
            msg = queue_in.get(timeout=TIMEOUT)
            assert msg == "done!!"

            del t
            queue_out.put("deleted")
        finally:
            p.join()

    @pytest.mark.flaky(reruns=5, reruns_delay=5)
    def test_send_across_procs_chunk(self, tmp_path):
        t = MemoryMappedTensor.from_tensor(
            torch.zeros(9), filename=tmp_path / "tensor.memmap"
        )
        queue_in = mp.Queue(1)
        queue_out = mp.Queue(1)
        filename = t._filename
        assert filename is not None
        p = mp.Process(
            target=TestIndexing._recv_and_send,
            args=(queue_in, queue_out, filename, torch.Size([3])),
        )
        p.start()
        try:
            queue_out.put(t.chunk(3, 0)[0], block=True)
            msg = queue_in.get(timeout=TIMEOUT)
            assert msg == "done"

            t.fill_(1.0)
            queue_out.put("modified", block=True)
            msg = queue_in.get(timeout=TIMEOUT)
            assert msg == "done!!"

            del t
            queue_out.put("deleted")
        finally:
            p.join()

    def test_iteration(self):
        t = MemoryMappedTensor.from_tensor(torch.rand(10))
        for i, _t in enumerate(t):
            assert _t == t[i]

    def test_iteration_nd(self):
        t = MemoryMappedTensor.from_tensor(torch.rand(10, 5))
        for i, _t in enumerate(t):
            assert (_t == t[i]).all()

    @staticmethod
    def _test_copy_onto_subproc(queue_out, queue_in):
        t = MemoryMappedTensor.from_tensor(torch.rand(10, 5))
        idx = torch.tensor([1, 2])
        t_indexed1 = t[idx]
        queue_out.put(t_indexed1, block=True)

        idx = torch.tensor([3, 4])
        t_indexed2 = t[idx]
        queue_out.put(t_indexed2, block=True)
        msg = queue_in.get(timeout=TIMEOUT)
        assert msg == "done"
        assert (t_indexed1 == t_indexed2).all()
        del queue_out, queue_in

    def test_copy_onto(self):
        queue_in = mp.Queue(1)
        queue_out = mp.Queue(1)
        p = mp.Process(
            target=TestIndexing._test_copy_onto_subproc, args=(queue_in, queue_out)
        )
        p.start()
        try:
            t_indexed1 = queue_in.get(timeout=TIMEOUT)

            # receive 2nd copy
            t_indexed2 = queue_in.get(timeout=TIMEOUT)
            t_indexed1.copy_(t_indexed2)
            _ = t_indexed2 + 1
            queue_out.put("done", block=True)
            queue_out.close()
        finally:
            p.join()


def test_as_tensor():
    num_samples = 300
    rows, cols = 48, 48
    y = MemoryMappedTensor.from_tensor(
        torch.zeros((), dtype=torch.uint8).expand(num_samples, rows, cols)
    )
    y.copy_(y + torch.randn(num_samples, rows, cols))
    assert isinstance(y, MemoryMappedTensor)
    idx = slice(3)
    assert isinstance(y[idx], MemoryMappedTensor)
    assert (y[idx] == y.clone()[idx]).all()


def test_filename(tmp_path):
    mt = MemoryMappedTensor.from_tensor(
        torch.zeros((), dtype=torch.float32).expand(10),
        filename=tmp_path / "test.memmap",
    )
    assert str(mt._filename) == str(tmp_path / "test.memmap")

    # memmap -> memmap keeps the filename
    mt2 = MemoryMappedTensor.from_tensor(mt, filename=mt.filename)
    assert str(mt2._filename) == str(tmp_path / "test.memmap")
    assert mt2 is mt

    # memmap -> memmap keeps id if no filename
    mt0 = MemoryMappedTensor.from_tensor(
        torch.zeros((), dtype=torch.float32).expand(10)
    )
    mt3 = MemoryMappedTensor.from_tensor(mt0)
    assert mt3 is mt0

    # memmap -> memmap with a new filename
    with pytest.raises(RuntimeError, match="copy_existing"):
        MemoryMappedTensor.from_tensor(mt, filename=tmp_path / "test2.memmap")
    mt4 = MemoryMappedTensor.from_tensor(
        mt, filename=tmp_path / "test2.memmap", copy_existing=True
    )
    assert str(mt4._filename) == str(tmp_path / "test2.memmap")
    assert mt4 is not mt

    del mt
    del mt4
    # files should persist
    assert (tmp_path / "test.memmap").exists()
    assert (tmp_path / "test2.memmap").exists()


def test_constructor_filename_source_and_index(tmp_path):
    # https://github.com/pytorch/tensordict/issues/2970
    filename = str(tmp_path / "x.memmap")
    MemoryMappedTensor.from_tensor(torch.arange(6.0), filename=filename)

    # a str source maps the file, as from_filename does
    x = MemoryMappedTensor(filename, dtype=torch.float32, shape=(6,))
    assert type(x) is MemoryMappedTensor
    assert x.filename == filename
    torch.testing.assert_close(x, torch.arange(6.0))
    x[0] = 9.0
    y = MemoryMappedTensor.from_filename(filename, torch.float32, (6,))
    assert y[0] == 9.0
    loaded = pickle.loads(pickle.dumps(x))
    torch.testing.assert_close(loaded, y)

    # index on every route
    x = MemoryMappedTensor(filename, dtype=torch.float32, shape=(2, 3), index=1)
    torch.testing.assert_close(x, torch.tensor([3.0, 4.0, 5.0]))
    x = MemoryMappedTensor(
        torch.arange(6.0), filename=tmp_path / "y.memmap", index=slice(2, 4)
    )
    torch.testing.assert_close(x, torch.tensor([2.0, 3.0]))
    x = MemoryMappedTensor(
        y.untyped_storage(), dtype=torch.float32, shape=(6,), index=slice(1, 3)
    )
    torch.testing.assert_close(x, torch.tensor([1.0, 2.0]))
    x = MemoryMappedTensor(torch.arange(6.0), index=-1)
    assert type(x) is MemoryMappedTensor
    assert x == 5.0

    with pytest.raises(TypeError, match="Duplicated filename argument"):
        MemoryMappedTensor(
            filename, dtype=torch.float32, shape=(6,), filename=tmp_path / "z"
        )
    with pytest.raises(TypeError, match="dtype and shape are required"):
        MemoryMappedTensor(filename)


def test_handler():
    mt = MemoryMappedTensor.from_tensor(torch.zeros((), dtype=torch.float32).expand(10))

    mt2 = MemoryMappedTensor.from_tensor(mt)
    assert mt2._handler is mt._handler


def test_from_tensor_quantized_raises(tmp_path):
    # #3759: torch.frombuffer ends the process with a segmentation fault when
    # it maps the bytes of a quantized tensor, and torch.from_file raises for
    # the QuantizedCPU backend: from_tensor raises before it maps anything,
    # for both locations and a tensor with no elements too.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            "torch.quantize_per_tensor, torch.quantize_per_channel",
            UserWarning,
        )
        q = torch.quantize_per_tensor(torch.arange(4.0), 0.1, 0, torch.quint8)
        q_empty = q[:0]
    td = TensorDict(x=q)
    with pytest.raises(
        NotImplementedError, match="does not support a quantized tensor"
    ):
        MemoryMappedTensor.from_tensor(q)
    with pytest.raises(
        NotImplementedError, match="does not support a quantized tensor"
    ):
        MemoryMappedTensor.from_tensor(q, filename=tmp_path / "q.memmap")
    with pytest.raises(
        NotImplementedError, match="does not support a quantized tensor"
    ):
        td.memmap()
    with pytest.raises(
        NotImplementedError, match="does not support a quantized tensor"
    ):
        td.memmap(tmp_path)
    # a quantized tensor with no elements keeps the error of the empty
    # mapping (#3566), which is an OSError on Windows
    error, match = ValueError, "cannot mmap an empty file"
    if os.name == "nt":
        error, match = OSError, "WinError 87"
    with pytest.raises(error, match=match):
        MemoryMappedTensor.from_tensor(q_empty)
    assert q.is_quantized
    assert q.dequantize().tolist() == [0.0, 1.0, 2.0, 3.0]


def test_from_tensor_quantized_int_repr(tmp_path):
    # #3759: the integer data maps as any other tensor, which loses the
    # scale and the zero point.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            "torch.quantize_per_tensor, torch.quantize_per_channel",
            UserWarning,
        )
        q = torch.quantize_per_tensor(torch.arange(4.0), 0.1, 0, torch.quint8)
    mapped = MemoryMappedTensor.from_tensor(
        q.int_repr(), filename=tmp_path / "q.memmap"
    )
    assert mapped.dtype is torch.uint8
    assert mapped.tolist() == [0, 10, 20, 30]


def test_removed_attributes():
    mt = MemoryMappedTensor.from_tensor(torch.zeros(4, 3))
    assert not hasattr(mt, "parent_shape")
    assert not hasattr(mt, "from_handler")
    # torch.Tensor has a method of this name
    assert "index" not in vars(MemoryMappedTensor)


@pytest.mark.skipif(os.name == "nt", reason="the handler pickles through a fd")
def test_pickle_handler():
    mt = MemoryMappedTensor.from_tensor(torch.arange(6.0).view(2, 3))[1]
    func, _ = mt.__reduce__()
    assert func == MemoryMappedTensor._from_handler
    loaded = pickle.loads(ForkingPickler.dumps(mt))
    assert isinstance(loaded, MemoryMappedTensor)
    assert loaded._index == 1
    assert loaded._parent_shape == torch.Size([2, 3])
    assert (loaded == mt).all()


@pytest.mark.skipif(os.name == "nt", reason="the handler pickles through a fd")
def test_pickle_handler_complex():
    tensor = torch.complex(torch.arange(6.0), -torch.arange(6.0)).view(2, 3)
    mt = MemoryMappedTensor.from_tensor(tensor)[1]
    loaded = pickle.loads(ForkingPickler.dumps(mt))
    assert loaded.dtype == torch.complex64
    assert (loaded == tensor[1]).all()


@pytest.mark.skipif(sys.platform != "linux", reason="counts /proc/self/fd")
def test_pickle_handler_closes_fd():
    # #3565: a tensor without a file that is received from another process
    # closes the descriptor it received when it is dropped
    def round_trip():
        td = TensorDict(obs=torch.zeros(8, 3), reward=torch.zeros(8, 1), batch_size=[8])
        td.memmap_()
        loaded = pickle.loads(ForkingPickler.dumps(td))
        assert (loaded["obs"] == 0).all()

    def open_fds():
        return len(os.listdir("/proc/self/fd"))

    # the first round trip starts the thread that sends the descriptors
    round_trip()
    gc.collect()
    start = open_fds()
    for _ in range(50):
        round_trip()
    gc.collect()
    # That thread closes its own copy of a descriptor after the receiver has
    # it: wait for it. A leak is 100 descriptors.
    for _ in range(200):
        if open_fds() <= start:
            break
        time.sleep(0.01)
    assert open_fds() <= start


def _recv_write_and_send_on(queue_out, queue_in):
    t = queue_in.get(timeout=TIMEOUT)
    assert isinstance(t, MemoryMappedTensor)
    assert (t == 0).all()
    queue_out.put("received")
    assert queue_in.get(timeout=TIMEOUT) == "written"
    assert (t == 1).all()
    t[1] = 2
    # the second hop, of a view: this process drops its tensors once they are sent
    queue_out.put(t[1:])
    del t
    gc.collect()
    assert queue_in.get(timeout=TIMEOUT) == "done"


@pytest.mark.skipif(os.name == "nt", reason="the handler pickles through a fd")
def test_pickle_handler_shares_memory_across_procs():
    # #3565: a received tensor reads and writes the sender's memory, also after
    # it is sent on and the tensors that it came from are dropped
    t = MemoryMappedTensor.from_tensor(torch.zeros(10))
    queue_in = mp.Queue(1)
    queue_out = mp.Queue(1)
    p = mp.Process(target=_recv_write_and_send_on, args=(queue_in, queue_out))
    p.start()
    try:
        queue_out.put(t, block=True)
        assert queue_in.get(timeout=TIMEOUT) == "received"
        t.fill_(1.0)
        queue_out.put("written", block=True)
        t2 = queue_in.get(timeout=TIMEOUT)
        queue_out.put("done", block=True)
    finally:
        p.join()
    assert p.exitcode == 0
    assert isinstance(t2, MemoryMappedTensor)
    assert t2.tolist() == [2.0] + [1.0] * 8
    assert t[1] == 2
    t2[1] = 3
    assert t[2] == 3
    # a third hop, after the process and the tensor of the second hop are gone
    t3 = pickle.loads(ForkingPickler.dumps(t2))
    del t2
    gc.collect()
    assert isinstance(t3, MemoryMappedTensor)
    t[3] = 4
    assert t3.tolist() == [2.0, 3.0, 4.0] + [1.0] * 6
    t3[3] = 5
    assert t.tolist() == [1.0, 2.0, 3.0, 4.0, 5.0] + [1.0] * 5


# #3566: an anonymous memory map of a tensor with no elements raised
# "ValueError: cannot mmap an empty file"
@pytest.mark.parametrize("shape", [(0,), (3, 0), (0, 2), (2, 0, 3)])
@pytest.mark.parametrize(
    "dtype", [None, torch.float64, torch.int64, torch.bool, torch.complex64]
)
def test_empty_anonymous_constructors(shape, dtype):
    source = torch.zeros(shape, dtype=dtype)
    tensors = [
        MemoryMappedTensor.zeros(shape, dtype=dtype),
        MemoryMappedTensor.zeros(*shape, dtype=dtype),
        MemoryMappedTensor.zeros(shape=shape, dtype=dtype),
        MemoryMappedTensor.ones(shape, dtype=dtype),
        MemoryMappedTensor.empty(shape, dtype=dtype),
        MemoryMappedTensor.empty(*shape, dtype=dtype),
        MemoryMappedTensor.full(shape, fill_value=1, dtype=dtype),
        MemoryMappedTensor.from_tensor(source),
        MemoryMappedTensor.from_tensor(source, copy_data=False),
        MemoryMappedTensor.from_tensor(torch.zeros((), dtype=dtype), shape=shape),
        MemoryMappedTensor.zeros_like(source),
        MemoryMappedTensor.ones_like(source),
        MemoryMappedTensor.empty_like(source),
        MemoryMappedTensor.full_like(source, 1),
    ]
    for tensor in tensors:
        assert type(tensor) is MemoryMappedTensor
        assert tensor.shape == source.shape
        assert tensor.dtype == source.dtype
        assert tensor._handler is not None
        with pytest.raises(RuntimeError, match="has no file associated"):
            tensor.filename
        assert MemoryMappedTensor.from_tensor(tensor) is tensor
        assert tensor.clone().shape == source.shape
        tensor.fill_(1)
        tensor.copy_(source)
        assert torch.cat([tensor, source]).shape[0] == 2 * shape[0]


# #3566: memmap(), memmap_() and memmap_like() without a prefix raised when a
# leaf had no elements; they now give what the calls with a prefix give
@pytest.mark.parametrize("method", ["memmap", "memmap_", "memmap_like"])
@pytest.mark.parametrize("num_threads", [0, 2])
@pytest.mark.parametrize("batch", [4, 0])
def test_empty_anonymous_td(method, num_threads, batch, tmp_path):
    td = TensorDict(
        obs=torch.arange(batch * 3.0).view(batch, 3),
        empty=torch.zeros(batch, 0, dtype=torch.int64),
        nested={"empty": torch.zeros(batch, 0, 2)},
        batch_size=[batch],
    )
    anon = getattr(td.clone(), method)(num_threads=num_threads)
    with_file = getattr(td.clone(), method)(tmp_path / "td", num_threads=num_threads)
    assert anon.is_memmap()
    assert anon.batch_size == with_file.batch_size
    assert set(anon.keys(True, True)) == set(with_file.keys(True, True))
    for key in td.keys(True, True):
        assert type(anon[key]) is MemoryMappedTensor
        assert anon[key].shape == with_file[key].shape == td[key].shape
        assert anon[key].dtype == with_file[key].dtype == td[key].dtype
        assert anon[key]._handler is not None
    if method != "memmap_like":
        assert (anon["obs"] == td["obs"]).all()


def _key_order_td():
    return TensorDict(
        c=torch.zeros(4),
        nested=TensorDict(e=torch.ones(4), d=torch.zeros(4, 2), batch_size=[4]),
        a=torch.ones(4, 3),
        b=torch.arange(4),
        batch_size=[4],
    )


class _KeyOrderState(TypedTensorDict):
    c: torch.Tensor
    nested: TensorDict
    a: torch.Tensor
    b: torch.Tensor


def test_memmap_concurrent_result_error(monkeypatch, tmp_path):
    calls = []

    def fail(*args):
        calls.append(args)
        race.pause()
        raise OSError("cannot complete save")

    monkeypatch.setattr(td_serialization, "_complete_save", fail)
    future = _key_order_td().memmap(tmp_path, num_threads=2, return_early=True)

    race = LockContention(monkeypatch, future, "_result_lock")

    def wait():
        with pytest.raises(OSError, match="cannot complete save") as error:
            future.result()
        return error.value

    first, second = race.run(wait, wait)
    assert first is second is wait()
    assert len(calls) == 1


def test_memmap_result_after_interrupt(monkeypatch, tmp_path):
    # An interrupt while result() waits leaves the future unset: the next
    # result() waits again and returns the tensordict.
    td = _key_order_td()
    future = td.memmap(tmp_path, num_threads=2, return_early=True)
    real_wait = concurrent.futures.wait

    def interrupt(*args, **kwargs):
        monkeypatch.setattr(concurrent.futures, "wait", real_wait)
        raise KeyboardInterrupt

    monkeypatch.setattr(concurrent.futures, "wait", interrupt)
    with pytest.raises(KeyboardInterrupt):
        future.result()
    try:
        result = future.result()
    except KeyboardInterrupt:
        # Fail this test only, instead of stopping the session.
        pytest.fail("the second result() raised the first one's KeyboardInterrupt")
    assert result.is_memmap()
    assert (result == td).all()
    assert (TensorDict.load_memmap(tmp_path) == td).all()


def test_memmap_future_frees_source(tmp_path):
    # #4001: the future kept the source in memory until result() was called
    td = _key_order_td()
    source = weakref.ref(td)
    future = td.memmap(tmp_path, num_threads=2, return_early=True)
    concurrent.futures.wait(future.futures)
    del td
    # a worker drops its last task a moment after that task is done
    deadline = time.monotonic() + 10
    while source() is not None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert source() is None
    assert (future.result() == _key_order_td()).all()


@pytest.mark.parametrize("method", ["memmap", "memmap_", "memmap_like"])
def test_memmap_future_result_after_chdir(method, monkeypatch, tmp_path):
    # #4018: after a change of the working directory, result() raised, or marked
    # the save at the same relative path there as complete, and not its own
    def stack(n):
        return LazyStackedTensorDict(*[TensorDict(a=torch.tensor(i)) for i in range(n)])

    here, there = tmp_path / "here", tmp_path / "there"
    for folder in (here, there):
        stack(3).memmap(folder / "td")
    metadata = (there / "td" / "meta.json").read_bytes()
    monkeypatch.chdir(here)
    future = getattr(stack(2), method)("td", num_threads=2, return_early=True)
    concurrent.futures.wait(future.futures)
    monkeypatch.chdir(there)
    assert len(future.result().tensordicts) == 2
    assert len(TensorDict.load_memmap(here / "td").tensordicts) == 2
    assert (there / "td" / "meta.json").read_bytes() == metadata


# #3909: with num_threads > 1, memmap() and memmap_like() returned the keys in
# the order in which the threads had written the leaves
@pytest.mark.parametrize("method", ["memmap", "memmap_like"])
@pytest.mark.parametrize("with_prefix", [False, True])
@pytest.mark.parametrize("return_early", [False, True])
def test_memmap_threads_keep_key_order(method, with_prefix, return_early, tmp_path):
    td = _key_order_td()
    stack = LazyStackedTensorDict(td[:2].clone(), td[2:].exclude("a").clone())
    for i in range(20):
        for data in (td, stack):
            prefix = tmp_path / f"{i}{type(data).__name__}" if with_prefix else None
            out = getattr(data, method)(
                prefix, num_threads=4, return_early=return_early
            )
            if return_early:
                out = out.result()
            assert list(out.keys(True)) == list(data.keys(True))
            if data is stack:
                for member, out_member in zip(data.tensordicts, out.tensordicts):
                    assert list(out_member.keys(True)) == list(member.keys(True))


# #3909: the lists that a locked result caches when it is read before
# result() take the order of the source once result() has returned
@pytest.mark.parametrize("method", ["memmap", "memmap_like"])
@pytest.mark.parametrize("holder", ["td", "lazy_stack", "typed"])
def test_memmap_threads_key_order_after_cached_read(method, holder):
    td = _key_order_td()
    if holder == "lazy_stack":
        td = LazyStackedTensorDict(td[:2].clone(), td[2:].clone())
    elif holder == "typed":
        td = _KeyOrderState.from_tensordict(td)
    keys = list(td.keys(True, True))
    flat_keys = list(td.flatten_keys(".").keys())
    shapes = [value.shape for value in td._values_list(True, True)]
    for _ in range(20):
        future = getattr(td, method)(num_threads=4, return_early=True)
        concurrent.futures.wait(future.futures)
        future.resulting_td._values_list(True, True)
        future.resulting_td.flatten_keys(".")
        out = future.result()
        assert list(out.keys(True, True)) == keys
        assert list(out.flatten_keys(".").keys()) == flat_keys
        assert [value.shape for value in out._values_list(True, True)] == shapes


# #3566: the leaf with no elements behaves like the one of a tensordict that is
# memory-mapped in a directory
@pytest.mark.parametrize("with_prefix", [False, True])
def test_empty_anonymous_td_ops(with_prefix, tmp_path):
    td = TensorDict(
        obs=torch.arange(12.0).view(4, 3), empty=torch.zeros(4, 0), batch_size=[4]
    )
    mm = td.memmap(tmp_path / "td" if with_prefix else None)
    for index, shape in ((slice(1, 3), (2, 0)), (2, (0,)), (None, (1, 4, 0))):
        assert type(mm[index]["empty"]) is MemoryMappedTensor
        assert mm[index]["empty"].shape == shape
    for index, rows in (
        (torch.tensor([0, 2]), 2),
        (torch.tensor([True, False, True, True]), 3),
    ):
        assert mm[index]["empty"].shape == (rows, 0)
        assert (mm[index]["obs"] == td["obs"][index]).all()
    assert mm["empty"][:, None].shape == (4, 1, 0)
    assert [t.shape for t in mm["empty"].unbind(0)] == [(0,)] * 4
    clone = mm.clone()
    assert clone["empty"].shape == (4, 0)
    assert not clone.is_memmap()
    assert torch.cat([mm, td])["empty"].shape == (8, 0)
    assert torch.stack([mm, td])["empty"].shape == (2, 4, 0)
    empty = mm["empty"]
    mm.update_(td + 1)
    mm[1:1] = td[1:1]
    mm[:2] = td[2:]
    mm[torch.tensor([3])] = td[:1]
    assert mm["empty"] is empty
    assert (
        mm["obs"] == td["obs"][[2, 3, 2, 0]] + torch.tensor([[0], [0], [1], [0]])
    ).all()
    if with_prefix:
        assert mm.memmap_refresh_()["empty"].shape == (4, 0)


# #3566: TorchRL's LazyMemmapStorage without a scratch_dir allocates its storage
# with memmap_like() and writes rows into it
def test_empty_anonymous_memmap_like_write():
    data = TensorDict(
        obs=torch.arange(6.0).view(2, 3), empty=torch.zeros(2, 0), batch_size=[2]
    )
    storage = data[0].clone().expand(10).memmap_like()
    assert storage.is_memmap()
    assert storage["empty"].shape == (10, 0)
    storage[torch.tensor([0, 1])] = data
    storage[2:4] = data
    storage[4] = data[1]
    sample = storage[torch.tensor([1, 0, 3, 4])]
    assert sample["empty"].shape == (4, 0)
    assert (sample["obs"] == data["obs"][[1, 0, 1, 1]]).all()
    # with an empty batch size, as the storage of a buffer that holds nothing
    storage = data[:0].memmap_like()
    assert storage.batch_size == (0,)
    assert storage["obs"].shape == (0, 3)
    storage[:] = data[:0]
    storage[torch.tensor([], dtype=torch.long)] = data[:0]
    assert storage[:0]["empty"].shape == (0, 0)


def _empty_anonymous_child(queue_in, queue_out):
    td = queue_in.get(timeout=TIMEOUT)
    td["obs"].fill_(1.0)
    queue_out.put(
        [
            (type(td[key]).__name__, tuple(td[key].shape), td[key].dtype)
            for key in ("obs", "empty")
        ]
        + [(type(leaf).__name__, tuple(leaf.shape)) for leaf in td[1:3][0].values()]
    )


# #3566: a memory map with no elements reaches another process like the other
# leaves of its tensordict
@pytest.mark.flaky(reruns=5, reruns_delay=5)
@pytest.mark.skipif(os.name == "nt", reason="the handler pickles through a fd")
@pytest.mark.parametrize("start_method", ["fork", "spawn"])
def test_empty_anonymous_send_across_procs(start_method):
    if start_method == "fork" and sys.platform != "linux":
        pytest.skip("fork is only safe on Linux")
    td = TensorDict(
        obs=torch.zeros(4, 3),
        empty=torch.zeros(4, 0, dtype=torch.int64),
        batch_size=[4],
    ).memmap()
    ctx = mp.get_context(start_method)
    queue_in = ctx.Queue(1)
    queue_out = ctx.Queue(1)
    p = ctx.Process(target=_empty_anonymous_child, args=(queue_out, queue_in))
    p.start()
    try:
        queue_out.put(td, block=True)
        assert queue_in.get(timeout=TIMEOUT) == [
            ("MemoryMappedTensor", (4, 3), torch.float32),
            ("MemoryMappedTensor", (4, 0), torch.int64),
            ("MemoryMappedTensor", (3,)),
            ("MemoryMappedTensor", (0,)),
        ]
        # the child wrote to the shared memory of the other leaf
        assert (td["obs"] == 1).all()
    finally:
        p.join()


# #3566: pickling a memory map with no elements, and its views
@pytest.mark.skipif(os.name == "nt", reason="the handler pickles through a fd")
def test_empty_anonymous_pickle():
    mt = MemoryMappedTensor.zeros((4, 0, 2), dtype=torch.int32)
    for view in (mt, mt[1:3], mt[2], mt[None], mt[1:3][0], mt[:, None][2:], mt[..., 0]):
        loaded = pickle.loads(ForkingPickler.dumps(view))
        assert type(loaded) is MemoryMappedTensor
        assert loaded.shape == view.shape
        assert loaded.dtype == torch.int32
        assert loaded._handler is not None
    # a handler that does not hold a tensor with no elements still raises
    mt = MemoryMappedTensor.zeros(4, 3)
    with pytest.raises(RuntimeError):
        MemoryMappedTensor._from_handler(mt._handler, torch.float32, (0, 3))


# #3566: an invalid call for a tensor with no elements keeps the error it had:
# the one of mapping 0 bytes
@pytest.mark.parametrize(
    "call",
    [
        lambda: MemoryMappedTensor.from_tensor(torch.zeros(3), shape=(2, 0)),
        lambda: MemoryMappedTensor.from_tensor(torch.tensor(3.0), shape=(-1, 0)),
        lambda: MemoryMappedTensor.from_tensor(torch.tensor(3.0), shape=(True, 0)),
        lambda: MemoryMappedTensor.from_tensor(torch.zeros(3, 0).to_sparse()),
        lambda: MemoryMappedTensor.from_tensor(torch.zeros(3, 0, device="meta")),
        lambda: MemoryMappedTensor.from_tensor(
            torch.quantize_per_tensor(torch.zeros(0), 1.0, 0, torch.qint8)
        ),
        lambda: MemoryMappedTensor.zeros((-1, 0)),
        lambda: MemoryMappedTensor.full((-1, 0), fill_value=1),
    ],
    ids=[
        "not_broadcastable",
        "ambiguous_shape",
        "bool_in_shape",
        "sparse",
        "meta",
        "quantized",
        "zeros_ambiguous_shape",
        "full_ambiguous_shape",
    ],
)
def test_empty_anonymous_invalid_call(call):
    handler_type = type(MemoryMappedTensor.zeros(1)._handler)
    with pytest.raises(Exception) as expected:
        handler_type(0)
    with pytest.raises(type(expected.value)) as raised:
        call()
    assert str(raised.value) == str(expected.value)


# #3566: a handler of one element with a shape or an index that does not fit a
# tensor with no elements keeps the error of reshaping one element
@pytest.mark.parametrize(
    "shape,index", [((0,), 0), ((0, 3), 0), ((0, 3), "a"), ((-1, 0), None)]
)
def test_empty_anonymous_from_handler_invalid(shape, index):
    handler = MemoryMappedTensor.zeros(1)._handler
    with pytest.raises(RuntimeError) as expected:
        torch.zeros(1).reshape(shape)
    with pytest.raises(RuntimeError) as raised:
        MemoryMappedTensor._from_handler(handler, torch.float32, shape, index)
    assert str(raised.value) == str(expected.value)


# #3566: what must not change. A memory map with elements maps exactly its
# elements, holds the same file descriptors and pickles as before, and a
# file-backed memory map with no elements still works.
@pytest.mark.skipif(os.name == "nt", reason="the handler pickles through a fd")
def test_anonymous_with_elements_unchanged(tmp_path):
    mt = MemoryMappedTensor.from_tensor(torch.arange(6.0).view(2, 3))
    assert mt._handler.size == 24
    assert len(mt._handler.buffer) == 24
    func, args = mt.__reduce__()
    assert func == MemoryMappedTensor._from_handler
    assert args == (mt._handler, torch.float32, torch.Size([2, 3]), None)
    loaded = pickle.loads(ForkingPickler.dumps(mt))
    assert loaded._handler.size == 24
    assert loaded.shape == (2, 3)
    loaded[0, 0] = 10.0
    assert mt[0, 0] == 10.0
    empty_view = pickle.loads(ForkingPickler.dumps(mt[1:][3:]))
    assert empty_view.shape == (0, 3)

    filename = tmp_path / "empty.memmap"
    mt = MemoryMappedTensor.zeros((3, 0), dtype=torch.int64, filename=filename)
    assert type(mt) is MemoryMappedTensor
    assert mt.shape == (3, 0)
    assert mt.dtype == torch.int64
    assert mt._handler is None
    assert mt.filename == str(filename)
    assert pickle.loads(pickle.dumps(mt)).shape == (3, 0)


# #3566: a memory map with no elements holds the file descriptors of one with
# elements, and releases them with the tensor
@pytest.mark.skipif(
    not os.path.isdir("/proc/self/fd"), reason="reads the open files in /proc"
)
@pytest.mark.parametrize("shape", [(4, 3), (4, 0)])
def test_anonymous_file_descriptors(shape):
    def handler_files():
        # the open files of the handlers of this process, each with its
        # descriptor
        gc.collect()
        files = set()
        for fd in os.listdir("/proc/self/fd"):
            try:
                target = os.readlink(f"/proc/self/fd/{fd}")
            except OSError:
                # the file descriptor of the listing itself
                continue
            if f"pym-{os.getpid()}-" in target:
                files.add((fd, target))
        return files

    # Only the files that the tensors below open are counted: a memory map
    # of an earlier test can be released at any time (on a free-threaded
    # build, by the thread that made it)
    before = handler_files()
    tensors = [MemoryMappedTensor.zeros(shape) for _ in range(8)]
    opened = handler_files() - before
    # the handler holds one, and its mmap a duplicate
    assert len(opened) == 16
    del tensors
    assert not opened & handler_files()


def test_pickle_filename(tmp_path):
    mt = MemoryMappedTensor.from_tensor(
        torch.arange(6.0).view(2, 3), filename=tmp_path / "tensor.memmap"
    )[1:]
    state = mt.__getstate__()
    assert set(state) == {"filename", "dtype", "shape", "index", "mode"}
    assert state["index"] == slice(1, None)
    assert state["shape"] == torch.Size([2, 3])
    loaded = pickle.loads(pickle.dumps(mt))
    assert loaded._index == slice(1, None)
    assert loaded._parent_shape == torch.Size([2, 3])
    assert (loaded == mt).all()


def test_memmap_from_memmap():
    mt = MemoryMappedTensor.from_tensor(torch.zeros(()).expand(4, 3, 2, 1))
    mt2 = MemoryMappedTensor.from_tensor(mt)
    assert mt2.squeeze(-1).shape == torch.Size([4, 3, 2])


def test_memmap_cast():
    # ensure memmap can be cast to tensor and viceversa
    x = torch.zeros(3, 4, 5)
    y = MemoryMappedTensor.from_tensor(torch.ones(3, 4, 5))

    x[:2] = y[:2]
    assert (x[:2] == 1).all()
    y[2:] = x[2:]
    assert (y[2:] == 0).all()


@pytest.fixture
def dummy_memmap():
    return MemoryMappedTensor.from_tensor(torch.randn(10, 11))


class TestOps:
    def test_eq(self, dummy_memmap):
        memmap = dummy_memmap
        assert (memmap == memmap.clone()).all()
        assert (memmap.clone() == memmap).all()

    def test_fill_(self, dummy_memmap):
        memmap = dummy_memmap.fill_(1.0)
        assert (memmap == 1).all()
        assert isinstance(memmap, MemoryMappedTensor)

    def test_copy_(self, dummy_memmap):
        memmap = dummy_memmap.copy_(torch.ones(10, 11))
        assert (memmap == 1).all()
        assert isinstance(memmap, MemoryMappedTensor)
        # check that memmap can be put in a tensor
        assert (torch.ones(10, 11).copy_(memmap) == 1).all()

    def test_or(self):
        memmap = MemoryMappedTensor.from_tensor(torch.ones(10, 11, dtype=torch.bool))
        assert (memmap | (~memmap)).all()

    def test_ne(self):
        memmap = MemoryMappedTensor.from_tensor(torch.ones(10, 11, dtype=torch.bool))
        assert (memmap != ~memmap).all()


@tensorclass
class _JaggedSaveTC:
    a: TensorDict
    b: torch.Tensor


class TestNestedTensor:
    shape = torch.tensor([[2, 3], [2, 4], [3, 2]])

    def test_with_filename(self, tmpdir):
        filename = tmpdir + "/test_file2.memmap"
        tensor = MemoryMappedTensor.empty(
            self.shape, filename=filename, dtype=torch.int
        )
        assert isinstance(tensor, MemoryMappedTensor)
        assert tensor.dtype == torch.int
        tensor.fill_(2)
        assert (tensor[0] == 2).all()
        assert tensor.filename is not None

        filename = tmpdir + "/test_file0.memmap"
        tensor = MemoryMappedTensor.zeros(
            self.shape, filename=filename, dtype=torch.bool
        )
        assert isinstance(tensor, MemoryMappedTensor)
        assert tensor.dtype == torch.bool
        assert tensor.filename is not None

        filename = tmpdir + "/test_file1.memmap"
        tensor = MemoryMappedTensor.ones(self.shape, filename=filename, dtype=torch.int)
        assert type(tensor) is MemoryMappedTensor
        assert tensor.dtype == torch.int
        assert (tensor[0] == 1).all()
        assert tensor.filename is not None

        filename = tmpdir + "/test_file3.memmap"
        tensor = torch.nested.nested_tensor(
            [torch.zeros(shape.tolist()) + i for i, shape in enumerate(self.shape)]
        )
        memmap_tensor = MemoryMappedTensor.from_tensor(tensor, filename=filename)
        assert type(memmap_tensor) is MemoryMappedTensor
        for t1, t2 in zip(tensor, memmap_tensor):
            assert t1.dtype == t2.dtype
            assert (t1 == t2).all()

        memmap_tensor2 = MemoryMappedTensor.from_filename(
            filename, dtype=memmap_tensor.dtype, shape=self.shape
        )
        assert type(memmap_tensor2) is MemoryMappedTensor
        for t1, t2 in zip(memmap_tensor2, memmap_tensor):
            assert t1.dtype == t2.dtype
            assert (t1 == t2).all()

    def test_with_handler(self):
        tensor = MemoryMappedTensor.empty(self.shape, dtype=torch.int)
        assert isinstance(tensor, MemoryMappedTensor)
        assert tensor.dtype == torch.int
        tensor.fill_(2)
        assert (tensor[0] == 2).all()
        assert tensor._handler is not None

        tensor = MemoryMappedTensor.zeros(self.shape, dtype=torch.bool)
        assert isinstance(tensor, MemoryMappedTensor)
        assert tensor.dtype == torch.bool
        assert tensor._handler is not None

        tensor = MemoryMappedTensor.ones(self.shape, dtype=torch.int)
        assert type(tensor) is MemoryMappedTensor
        assert tensor.dtype == torch.int
        assert (tensor[0] == 1).all()
        assert tensor._handler is not None

        tensor = torch.nested.nested_tensor(
            [torch.zeros(shape.tolist()) + i for i, shape in enumerate(self.shape)]
        )
        memmap_tensor = MemoryMappedTensor.from_tensor(tensor)
        assert type(memmap_tensor) is MemoryMappedTensor
        for t1, t2 in zip(tensor, memmap_tensor):
            assert t1.dtype == t2.dtype
            assert (t1 == t2).all()

        memmap_tensor2 = MemoryMappedTensor._from_handler(
            memmap_tensor._handler, dtype=memmap_tensor.dtype, shape=self.shape
        )
        assert type(memmap_tensor2) is MemoryMappedTensor
        for t1, t2 in zip(memmap_tensor2, memmap_tensor):
            assert t1.dtype == t2.dtype
            assert (t1 == t2).all()

    @pytest.mark.parametrize("fn", ["empty", "zeros", "ones"])
    @pytest.mark.parametrize("with_filename", [False, True])
    def test_nested_default_dtype(self, fn, with_filename, tmpdir):
        filename = str(Path(tmpdir) / "file.memmap") if with_filename else None
        tensor = getattr(MemoryMappedTensor, fn)(self.shape, filename=filename)
        assert type(tensor) is MemoryMappedTensor
        assert tensor.is_nested
        assert tensor.dtype == torch.get_default_dtype()
        assert (tensor._nested_tensor_size() == self.shape).all()
        if fn != "empty":
            expected = 0 if fn == "zeros" else 1
            assert all((t == expected).all() for t in tensor.unbind(0))

    @pytest.mark.parametrize("with_filename", [False, True])
    def test_from_storage(self, with_filename, tmpdir):
        if with_filename:
            filename = Path(tmpdir) / "file.memmap"
            filename = str(filename)
        else:
            filename = None
        a = MemoryMappedTensor.from_tensor(
            torch.arange(10, dtype=torch.float64), filename=filename
        )
        assert type(a) is MemoryMappedTensor
        shape = torch.tensor([[2, 2], [2, 3]])
        b = MemoryMappedTensor.from_storage(
            a.untyped_storage(), filename=filename, shape=shape, dtype=a.dtype
        )
        assert type(b) is MemoryMappedTensor
        assert (b._nested_tensor_size() == shape).all()
        assert (b[0] == torch.arange(4).view(2, 2)).all()
        assert (b[1] == torch.arange(4, 10).view(2, 3)).all()

    def test_pickle_view_of_view(self, tmpdir):
        tensors = [torch.arange(6).view(2, 3), torch.arange(8).view(2, 4)]
        mt = MemoryMappedTensor.from_tensor(
            torch.nested.nested_tensor(tensors), filename=Path(tmpdir) / "nt.memmap"
        )
        for view, expected in [
            (mt[1][1:], tensors[1][1:]),
            (mt.unbind(0)[0][:, 1], tensors[0][:, 1]),
            (mt[..., 0][1], tensors[1][:, 0]),
        ]:
            loaded = pickle.loads(pickle.dumps(view))
            assert loaded.shape == expected.shape
            assert (loaded == expected).all()
        # a view that is still nested
        loaded = pickle.loads(pickle.dumps(mt[..., 0][..., None]))
        for got, tensor in zip(loaded.unbind(0), tensors, strict=True):
            assert got.shape == tensor[:, :1].shape
            assert (got == tensor[:, :1]).all()

    def test_save_td_with_nested(self, tmpdir):
        td = TensorDict(
            {
                "a": torch.nested.nested_tensor(
                    [
                        torch.arange(12, dtype=torch.float64).view(3, 4),
                        torch.arange(15, dtype=torch.float64).view(3, 5),
                    ]
                )
            },
            batch_size=[2, 3],
        )
        tdsave = td.clone()
        td.memmap(tmpdir)
        del td
        gc.collect()
        td = TensorDict.load(tmpdir)
        for i in range(2):
            for j in range(3):
                assert (td[i, j] == tdsave[i, j]).all()

    @pytest.mark.parametrize("num_threads", [0, 2])
    def test_memmap_like_td_with_nested(self, tmpdir, num_threads):
        nt = torch.nested.nested_tensor([torch.ones(2), torch.ones(3)])
        td = TensorDict({"n": nt}, batch_size=[2])
        out = td.memmap_like(tmpdir, num_threads=num_threads)
        assert out["n"].is_nested
        assert (out["n"]._nested_tensor_size() == nt._nested_tensor_size()).all()
        assert all((t == 0).all() for t in out["n"].unbind(0))
        assert all((t == 1).all() for t in td["n"].unbind(0))
        loaded = TensorDict.load_memmap(tmpdir)
        assert loaded["n"].is_nested
        assert (loaded["n"]._nested_tensor_size() == nt._nested_tensor_size()).all()

    @pytest.mark.parametrize("existing", [False, True])
    def test_memmap_like_archive_with_nested_raises(self, tmpdir, existing):
        nt = torch.nested.nested_tensor([torch.ones(2), torch.ones(3)])
        td = TensorDict({"n": nt}, batch_size=[2])
        path = Path(tmpdir) / "data.tdz"
        if existing:
            path.write_bytes(b"old")
        with pytest.raises(NotImplementedError, match="archive mode"):
            td.memmap_like(path)
        if existing:
            assert path.read_bytes() == b"old"
        else:
            assert not path.exists()
        assert os.listdir(tmpdir) == (["data.tdz"] if existing else [])

    @pytest.mark.parametrize("num_threads", [0, 2])
    @pytest.mark.parametrize("with_prefix", [False, True])
    def test_memmap_td_jagged_raises(self, num_threads, with_prefix, tmpdir):
        # https://github.com/pytorch/tensordict/issues/1924
        lazy = TensorDict.from_list(
            [{"tokens": torch.arange(n)} for n in (3, 5, 2)], lazy=True
        )
        td = lazy.densify(layout=torch.jagged)
        prefix = tmpdir if with_prefix else None
        with pytest.raises(NotImplementedError, match="jagged.*'tokens'"):
            td.memmap(prefix, num_threads=num_threads)

    @pytest.mark.parametrize(
        "num_threads,return_early", [(0, False), (2, False), (2, True)]
    )
    @pytest.mark.parametrize("method", ["memmap", "memmap_", "memmap_like", "tc"])
    def test_memmap_raise_waits_for_threads(
        self, method, num_threads, return_early, tmp_path
    ):
        # #3863: a threaded memmap that raised on the calling thread left the
        # writes it had given to the threads running, so the folder still
        # changed after the error, and a load could read an empty meta.json
        if method == "memmap_like" and sys.platform == "win32":
            pytest.skip("needs a symlink")
        prefix = tmp_path / "td"
        TensorDict(a=TensorDict(x=torch.ones(10**6)), b=torch.zeros(3)).memmap(prefix)
        if method == "memmap_like":
            # memmap_like raises at a symlinked folder, after it queued "a"
            (tmp_path / "other").mkdir()
            os.symlink(tmp_path / "other", prefix / "c")
            error, match = RuntimeError, "symlink"
        else:
            error, match = NotImplementedError, "jagged"
        jagged = torch.nested.nested_tensor(
            [torch.zeros(2), torch.zeros(3)], layout=torch.jagged
        )

        def snapshot():
            out = {}
            for root, _, files in os.walk(prefix):
                for file in files:
                    st = os.stat(os.path.join(root, file))
                    out[os.path.join(root, file)] = (st.st_size, st.st_mtime_ns)
            return out

        for _ in range(5):
            a = TensorDict(x=torch.zeros(10**6))
            if method == "memmap_like":
                td = TensorDict(a=a, c=TensorDict(y=torch.zeros(3)))
            elif method == "tc":
                td = _JaggedSaveTC(a=a, b=jagged, batch_size=[])
            else:
                td = TensorDict(a=a, b=jagged)
            call = getattr(td, "memmap" if method == "tc" else method)
            with pytest.raises(error, match=match):
                call(prefix, num_threads=num_threads, return_early=return_early)
            before = snapshot()
            time.sleep(0.3)
            assert snapshot() == before
            if method in ("memmap", "memmap_"):
                # "a" is written, as with num_threads=0
                loaded = TensorDict.load_memmap(prefix)
                assert (loaded["a", "x"] == 0).all()

    @pytest.mark.parametrize("num_threads", [0, 2])
    @pytest.mark.parametrize("with_prefix", [False, True])
    def test_memmap_td_strided_nested(self, num_threads, with_prefix, tmpdir):
        # https://github.com/pytorch/tensordict/issues/1924
        lazy = TensorDict.from_list(
            [{"tokens": torch.arange(n)} for n in (3, 5, 2)], lazy=True
        )
        td = lazy.densify(layout=torch.strided)
        prefix = tmpdir if with_prefix else None
        tdmemmap = td.memmap(prefix, num_threads=num_threads)
        if with_prefix:
            del tdmemmap
            gc.collect()
            tdmemmap = TensorDict.load_memmap(tmpdir)
        assert tdmemmap["tokens"].is_nested
        for t1, t2 in zip(td["tokens"].unbind(0), tdmemmap["tokens"].unbind(0)):
            assert (t1 == t2).all()

    @pytest.mark.parametrize("num_threads", [0, 2])
    @pytest.mark.parametrize("with_prefix", [False, True])
    def test_memmap_transposed_nested(self, num_threads, with_prefix, tmp_path):
        # #4218: the values were saved in the order before the transpose
        x = torch.nested.nested_tensor([torch.rand(2, 3), torch.rand(4, 3)])
        td = TensorDict(a=x.transpose(1, 2), b=x)
        saved = td.memmap(tmp_path if with_prefix else None, num_threads=num_threads)
        if with_prefix:
            saved = TensorDict.load_memmap(tmp_path)
        for key in ("a", "b"):
            for t1, t2 in zip(td[key].unbind(0), saved[key].unbind(0)):
                assert t1.tolist() == t2.tolist()

    @pytest.mark.parametrize("mode", ["r", "r+"])
    @pytest.mark.parametrize("num_threads", [0, 2])
    def test_memmap_nested_rows_over_own_file(self, mode, num_threads, tmp_path):
        # #4218: with mode="r", the rows read their sizes from a file that the
        # save wrote before it had read the values
        x = torch.nested.nested_tensor([torch.rand(n, 3) for n in (2, 1, 4)])
        TensorDict(a=x).memmap(tmp_path)
        loaded = TensorDict.load_memmap(tmp_path, mode=mode)["a"].narrow(0, 1, 2)
        td = TensorDict(a=loaded).memmap(tmp_path, num_threads=num_threads)
        for saved in (td, TensorDict.load_memmap(tmp_path)):
            for t1, t2 in zip(x.unbind(0)[1:], saved["a"].unbind(0)):
                assert t1.tolist() == t2.tolist()

    @pytest.mark.parametrize("with_filename", [False, True])
    def test_from_tensor_jagged_raises(self, with_filename, tmpdir):
        # https://github.com/pytorch/tensordict/issues/1924
        tensor = torch.nested.nested_tensor(
            [torch.arange(n) for n in (3, 5, 2)], layout=torch.jagged
        )
        filename = str(Path(tmpdir) / "file.memmap") if with_filename else None
        with pytest.raises(NotImplementedError, match="jagged"):
            MemoryMappedTensor.from_tensor(tensor, filename=filename)

    @pytest.mark.parametrize("num_threads", [0, 2])
    @pytest.mark.parametrize("prefix", [None, "dir", "data.tdz"])
    def test_memmap_like_td_jagged_raises(self, num_threads, prefix, tmpdir):
        # https://github.com/pytorch/tensordict/issues/1924
        lazy = TensorDict.from_list(
            [{"tokens": torch.arange(n)} for n in (3, 5, 2)], lazy=True
        )
        td = lazy.densify(layout=torch.jagged)
        if prefix is not None:
            prefix = Path(tmpdir) / prefix
        with pytest.raises(NotImplementedError, match="jagged.*'tokens'"):
            td.memmap_like(prefix, num_threads=num_threads)
        assert os.listdir(tmpdir) == []

    @pytest.mark.parametrize("fn", ["empty", "zeros", "ones"])
    def test_complex_with_handler(self, fn):
        tensor = getattr(MemoryMappedTensor, fn)(self.shape, dtype=torch.complex64)
        assert type(tensor) is MemoryMappedTensor
        assert tensor.dtype == torch.complex64
        assert tensor._handler is not None
        assert (tensor._nested_tensor_size() == self.shape).all()

    no_values = {
        "one_dim": [torch.zeros(0), torch.zeros(0)],
        "two_dims": [torch.zeros(0, 3), torch.zeros(2, 0)],
        "no_elements": [],
    }

    @staticmethod
    def _check_no_values(tensor, elements, cls=MemoryMappedTensor):
        assert type(tensor) is cls
        assert tensor.is_nested
        assert tensor.layout == torch.strided
        assert tensor.dtype == torch.int16
        assert tensor.dim() == (elements[0].dim() + 1 if elements else 1)
        assert tensor.size(0) == len(elements)
        assert [t.shape for t in tensor.unbind(0)] == [t.shape for t in elements]

    @pytest.mark.parametrize("elements", no_values.values(), ids=no_values)
    @pytest.mark.parametrize("name", ["save", "save.tdz"])
    @pytest.mark.parametrize("mode", [None, "r", "r+"])
    def test_load_no_values(self, tmp_path, elements, name, mode):
        # #4134: load_memmap left out a nested tensor whose elements are all
        # empty, and memmap raised a TypeError for one without elements
        nt = torch.nested.nested_tensor(elements, dtype=torch.int16)
        path = tmp_path / name
        # the key takes another file name with robust_key=False
        TensorDict({"a b": nt, "y": torch.ones(2)}).memmap(path)
        cls = torch.Tensor if name.endswith(".tdz") else MemoryMappedTensor
        loaded = TensorDict.load_memmap(path, mode=mode)
        self._check_no_values(loaded["a b"], elements, cls)
        assert (loaded["y"] == 1).all()
        self._check_no_values(pickle.loads(pickle.dumps(loaded))["a b"], elements, cls)
        self._check_no_values(loaded.memmap()["a b"], elements)
        self._check_no_values(loaded.memmap_like()["a b"], elements)
        with torch.device("meta"):
            loaded = TensorDict.load_memmap(path, mode=mode)
        self._check_no_values(loaded["a b"], elements, cls)

    @pytest.mark.parametrize("elements", no_values.values(), ids=no_values)
    @pytest.mark.parametrize("name", ["save", "save.tdz"])
    def test_load_no_values_meta(self, tmp_path, elements, name):
        # #4134: torch has no nested tensor there. The entry is a placeholder,
        # as for a nested tensor with values
        nt = torch.nested.nested_tensor(elements)
        TensorDict(x=nt, y=torch.ones(2)).memmap(tmp_path / name)
        loaded = TensorDict.load_memmap(tmp_path / name, device="meta")
        assert loaded["x"].device.type == loaded["y"].device.type == "meta"
        with FakeTensorMode():
            loaded = TensorDict.load_memmap(tmp_path / name)
        assert isinstance(loaded["x"], FakeTensor)

    @pytest.mark.parametrize("elements", no_values.values(), ids=no_values)
    def test_load_no_values_directory(self, tmp_path, elements):
        # #4134: the other ways to load, over a save that has values
        nt = torch.nested.nested_tensor(elements, dtype=torch.int16)
        with_values = torch.nested.nested_tensor([torch.ones(2), torch.ones(3)])
        path = tmp_path / "save"
        TensorDict({"a b": with_values}).memmap(path)
        td = TensorDict({"a b": nt}).memmap(path)
        for loaded in (
            TensorDict.load_memmap(path),
            TensorDict({"a b": with_values}).load_memmap_(path),
            td.memmap_refresh_(),
        ):
            self._check_no_values(loaded["a b"], elements)
        path = tmp_path / "legacy"
        TensorDict({"a b": nt}).memmap(path, robust_key=False)
        self._check_no_values(TensorDict.load_memmap(path)["a b"], elements)

    @pytest.mark.parametrize("name", ["save", "save.tdz"])
    def test_load_missing_values(self, tmp_path, name):
        # #4134: a missing file of a nested tensor that has values, or whose
        # metadata or shapes are damaged, is still an incomplete save
        x = torch.nested.nested_tensor([torch.zeros(0), torch.ones(3)])
        empty = torch.nested.nested_tensor([torch.zeros(0), torch.zeros(0)])
        scalars = torch.nested.nested_tensor([torch.tensor(1.0), torch.tensor(2.0)])
        path = tmp_path / "save"
        td = TensorDict(x=x, short=empty, missing=empty, scalars=scalars)
        td.update({"bad_dtype": empty, "bad_shape": empty}).memmap(path)
        metadata = json.loads((path / "meta.json").read_text())
        metadata["bad_dtype"]["dtype"] = "torch.unknown"
        metadata["bad_shape"]["shape"] = [2]
        (path / "meta.json").write_text(json.dumps(metadata))
        os.remove(path / "x.memmap")
        os.remove(path / "scalars.memmap")
        os.remove(path / "missing.shape.memmap")
        os.truncate(path / "short.shape.memmap", 8)
        if name.endswith(".tdz"):
            with zipfile.ZipFile(tmp_path / name, "w") as archive:
                for file in path.iterdir():
                    archive.write(file, file.name)
        assert list(TensorDict.load_memmap(tmp_path / name).keys()) == []

    @pytest.mark.parametrize("filename", [None, "file"])
    @pytest.mark.parametrize(
        "tensor",
        [
            torch.ones(6),
            torch.ones(1),
            torch.nested.nested_tensor([torch.ones(2), torch.ones(3)]),
        ],
        ids=["plain", "one_value", "nested"],
    )
    def test_from_tensor_shape_without_values(self, tmp_path, tensor, filename):
        # #4134: the values must not be lost without an error
        if filename is not None:
            filename = tmp_path / filename
        for shape in (torch.zeros(2, 1, dtype=torch.long), torch.zeros(0, 0).long()):
            with pytest.raises(RuntimeError, match="shape has no values"):
                MemoryMappedTensor.from_tensor(tensor, shape=shape, filename=filename)
        assert not list(tmp_path.iterdir())

    @pytest.mark.parametrize("shape", [(0, 0), (0, 1), (0, 3)])
    def test_shape_without_rows(self, tmp_path, shape):
        # #4134: torch crashes for such a shape with columns
        shape = torch.zeros(shape, dtype=torch.long)
        kwargs = {"shape": shape, "dtype": torch.int16}
        file = tmp_path / "file"
        file.write_bytes(b"12")
        td = TensorDict().memmap_(tmp_path / "td")
        nt = torch.nested.nested_tensor([], dtype=torch.int16)
        # narrow keeps the columns of the shape: (0, 1)
        narrow = torch.nested.nested_tensor([torch.ones(2)], dtype=torch.int16)
        narrow = narrow.narrow(0, 0, 0)
        for name in ("narrow", "narrow.tdz"):
            TensorDict(x=narrow).memmap(tmp_path / name)
            loaded = TensorDict.load_memmap(tmp_path / name)["x"]
            self._check_no_values(loaded, [], type(loaded))
        for tensor in (
            td.make_memmap("x", **kwargs),
            TensorDict.load_memmap(tmp_path / "td")["x"],
            MemoryMappedTensor.empty(**kwargs),
            MemoryMappedTensor.zeros(filename=tmp_path / "zeros", **kwargs),
            MemoryMappedTensor.from_filename(file, **kwargs),
            pickle.loads(
                pickle.dumps(MemoryMappedTensor.from_filename(file, **kwargs))
            ),
            MemoryMappedTensor.from_tensor(nt, shape=shape, filename=tmp_path / "nt"),
            MemoryMappedTensor.from_storage(torch.ones(1).untyped_storage(), **kwargs),
        ):
            self._check_no_values(tensor, [])
        assert file.read_bytes() == b"12"


class TestReadWrite:
    @pytest.mark.skipif(_IS_ROOT, reason="root can write to read-only files")
    def test_read_only(self, tmpdir):
        tmpdir = Path(tmpdir)
        file_path = tmpdir / "elt.mmap"
        mmap = MemoryMappedTensor.from_filename(
            filename=file_path, shape=[2, 3], dtype=torch.float64
        )
        mmap.copy_(torch.arange(6).view(2, 3))

        file_path = str(file_path.absolute())

        assert _is_writable(file_path)
        # Modify the permissions field to set the desired permissions
        new_permissions = stat.S_IREAD  # | stat.S_IWRITE | stat.S_IEXEC

        # change permission
        os.chmod(file_path, new_permissions)

        # Get the current file status
        assert not _is_writable(file_path)

        del mmap

        # load file
        mmap = MemoryMappedTensor.from_filename(
            filename=file_path, shape=[2, 3], dtype=torch.float64
        )
        assert (mmap.reshape(-1) == torch.arange(6)).all()
        with pytest.raises(PermissionError, match="not writable"):
            MemoryMappedTensor.from_filename(
                filename=file_path, shape=[2, 3], dtype=torch.float64, mode="r+"
            )

    def test_mode(self, tmpdir):
        file_path = Path(tmpdir) / "elt.mmap"
        MemoryMappedTensor.from_tensor(torch.zeros(4), filename=file_path)

        def load(mode=None):
            return MemoryMappedTensor.from_filename(
                filename=file_path, shape=[4], dtype=torch.float32, mode=mode
            )

        # "r" maps the file copy-on-write: in-place writes stay in memory
        cow = load("r")
        cow.fill_(1)
        assert (load() == 0).all()
        # "r+" maps it shared: in-place writes reach the file
        load("r+").fill_(2)
        assert (load() == 2).all()
        assert (cow == 1).all()
        # the mode survives pickling, also for indexed views
        for tensor in (cow, cow[1:]):
            pickle.loads(pickle.dumps(tensor)).fill_(3)
        assert (load() == 2).all()
        with pytest.raises(ValueError, match="mode must be"):
            load("w")

    @pytest.mark.skipif(_IS_ROOT, reason="root can write to read-only files")
    def test_read_only_nested(self, tmpdir):
        tmpdir = Path(tmpdir)
        file_path = tmpdir / "elt.mmap"
        data = MemoryMappedTensor.from_tensor(torch.arange(26), filename=file_path)
        mmap = MemoryMappedTensor.from_storage(
            data.untyped_storage(),
            filename=file_path,
            shape=torch.tensor([[2, 3], [4, 5]]),
            dtype=data.dtype,
        )

        file_path = str(file_path.absolute())
        assert _is_writable(file_path)

        # Modify the permissions field to set the desired permissions
        new_permissions = stat.S_IREAD  # | stat.S_IWRITE | stat.S_IEXEC

        # change permission
        os.chmod(file_path, new_permissions)

        # Get the current file status
        assert not _is_writable(file_path)

        # load file
        mmap1 = MemoryMappedTensor.from_filename(
            filename=file_path, shape=torch.tensor([[2, 3], [4, 5]]), dtype=data.dtype
        )
        assert (mmap1[0].view(-1) == torch.arange(6)).all()
        assert (mmap1[1].view(-1) == torch.arange(6, 26)).all()
        # test filename
        assert mmap1.filename == mmap.filename
        assert mmap1.filename == data.filename
        assert mmap1.filename == data.untyped_storage().filename
        # assert mmap1.untyped_storage().filename == data.untyped_storage().filename

        # os.chmod(str(file_path), 0o444)
        # data.fill_(0)
        # os.chmod(str(file_path), 0o444)
        #
        # assert (mmap1[0].view(-1) == 0).all()
        # assert (mmap1[1].view(-1) == 0).all()


@tensorclass
class _AtomicTC:
    x: torch.Tensor


_posix_only = pytest.mark.skipif(
    sys.platform == "win32", reason="atomic=True is not supported on Windows"
)


class TestAtomicSave:
    @staticmethod
    def _td(value):
        return TensorDict(
            a=torch.full((3,), value),
            nested=TensorDict(b=torch.full((3, 2), value), batch_size=[3]),
            batch_size=[3],
        )

    @_posix_only
    @pytest.mark.parametrize("method", ["memmap", "memmap_", "save"])
    @pytest.mark.parametrize("num_threads", [0, 2])
    @pytest.mark.parametrize("existing", [False, True])
    def test_atomic(self, tmp_path, method, num_threads, existing):
        path = tmp_path / "ckpt"
        if existing:
            old = self._td(0.0)
            old["stale"] = torch.zeros(3)
            old.memmap(path)
        td = self._td(1.0)
        out = getattr(td, method)(path, num_threads=num_threads, atomic=True)
        assert (out is td) == (method == "memmap_")
        # the directory was replaced, and no temporary directory is left
        assert os.listdir(tmp_path) == ["ckpt"]
        assert not (path / "stale.memmap").exists()
        assert out.is_locked
        assert out.saved_path == path
        assert out["nested"].saved_path == path / "nested"
        assert out["a"].filename == str(path / "a.memmap")
        assert out["nested", "b"].filename == str(path / "nested" / "b.memmap")
        # writes reach the files at path
        out["nested", "b"].fill_(2.0)
        loaded = TensorDict.load_memmap(path)
        assert (loaded["a"] == 1).all()
        assert (loaded["nested", "b"] == 2).all()

    @_posix_only
    @pytest.mark.parametrize("kind", ["tensorclass", "lazy_stack"])
    @pytest.mark.parametrize("existing", [False, True])
    def test_atomic_containers(self, tmp_path, kind, existing):
        def make(value):
            if kind == "tensorclass":
                return _AtomicTC(x=torch.full((3,), value), batch_size=[3])
            return LazyStackedTensorDict(
                *[TensorDict(a=torch.full((3,), value)) for _ in range(2)],
                stack_dim=0,
            )

        path = tmp_path / "ckpt"
        if existing:
            make(0.0).memmap(path)
        out = make(1.0).memmap(path, atomic=True)
        assert os.listdir(tmp_path) == ["ckpt"]
        if kind == "tensorclass":
            assert out.x.filename == str(path / "_tensordict" / "x.memmap")
            out.x.fill_(2.0)
            assert (TensorDict.load_memmap(path).x == 2).all()
        else:
            for i, td in enumerate(out.tensordicts):
                assert td.saved_path == path / str(i)
                assert td["a"].filename == str(path / str(i) / "a.memmap")
                td["a"].fill_(2.0)
            assert (TensorDict.load_memmap(path)["a"] == 2).all()

    @_posix_only
    @pytest.mark.parametrize("method", ["memmap", "memmap_"])
    def test_atomic_non_tensor(self, tmp_path, method):
        path = tmp_path / "ckpt"
        td = TensorDict(
            a=torch.zeros(2),
            s=NonTensorData("old", batch_size=[2]),
            stack=NonTensorStack("x", "y"),
            batch_size=[2],
        )
        out = getattr(td, method)(path, atomic=True)
        # the non-tensor leaves write their files back to path
        out.update_({"s": "new"})
        out.get("stack")[0] = "z"
        assert os.listdir(tmp_path) == ["ckpt"]
        loaded = TensorDict.load_memmap(path)
        assert loaded.get("s").data == "new"
        assert loaded.get("stack").tolist() == ["z", "y"]

    @_posix_only
    def test_atomic_symlink_and_file(self, tmp_path):
        real = tmp_path / "real"
        self._td(0.0).memmap(real)
        link = tmp_path / "link"
        link.symlink_to(real)
        self._td(1.0).memmap(link, atomic=True)
        # the directory the link points to is replaced, and the link is kept
        assert link.is_symlink()
        assert sorted(os.listdir(tmp_path)) == ["link", "real"]
        assert (TensorDict.load_memmap(real)["a"] == 1).all()
        (tmp_path / "file").write_text("keep")
        with pytest.raises(NotADirectoryError):
            self._td(1.0).memmap(tmp_path / "file", atomic=True)
        assert (tmp_path / "file").read_text() == "keep"

    def test_atomic_windows(self, tmp_path, monkeypatch):
        monkeypatch.setattr(td_serialization, "_IS_WINDOWS", True)
        for method in ("memmap", "memmap_", "save"):
            with pytest.raises(NotImplementedError, match="Windows"):
                getattr(self._td(1.0), method)(tmp_path / "ckpt", atomic=True)
        assert os.listdir(tmp_path) == []

    @_posix_only
    @pytest.mark.parametrize("method", ["memmap", "memmap_"])
    @pytest.mark.parametrize("existing", [False, True])
    def test_atomic_failure(self, tmp_path, monkeypatch, method, existing):
        path = tmp_path / "ckpt"
        if existing:
            self._td(0.0).memmap(path)
            before = sorted(p.relative_to(path) for p in path.rglob("*"))
        td = self._td(1.0)
        td["nested", "boom"] = torch.zeros(3)
        from_tensor = MemoryMappedTensor.from_tensor.__func__

        def failing_from_tensor(cls, input, *, filename=None, **kwargs):
            if filename is not None and Path(filename).name == "boom.memmap":
                raise OSError("simulated failure")
            return from_tensor(cls, input, filename=filename, **kwargs)

        monkeypatch.setattr(
            MemoryMappedTensor, "from_tensor", classmethod(failing_from_tensor)
        )
        with pytest.raises(OSError, match="simulated failure"):
            getattr(td, method)(path, atomic=True)
        if existing:
            # the old directory is untouched
            assert os.listdir(tmp_path) == ["ckpt"]
            assert sorted(p.relative_to(path) for p in path.rglob("*")) == before
            assert (TensorDict.load_memmap(path)["nested", "b"] == 0).all()
        else:
            assert os.listdir(tmp_path) == []

    @_posix_only
    def test_atomic_errors(self, tmp_path):
        td = self._td(1.0)
        with pytest.raises(ValueError, match="needs a prefix"):
            td.memmap(atomic=True)
        with pytest.raises(NotImplementedError, match="return_early"):
            td.memmap(tmp_path / "ckpt", num_threads=2, return_early=True, atomic=True)
        td.memmap(tmp_path / "ckpt")
        with pytest.raises(RuntimeError, match="existsok=False"):
            td.memmap(tmp_path / "ckpt", existsok=False, atomic=True)
        # a directory that holds no saved tensordict is not replaced
        (tmp_path / "other").mkdir()
        (tmp_path / "other" / "notes.txt").write_text("keep")
        with pytest.raises(RuntimeError, match="no meta.json"):
            td.memmap(tmp_path / "other", atomic=True)
        assert os.listdir(tmp_path / "other") == ["notes.txt"]
        assert sorted(os.listdir(tmp_path)) == ["ckpt", "other"]


class TestAtomicSaveClaims:
    # Behaviour that the description of #3141 promises and TestAtomicSave
    # does not cover.
    @staticmethod
    def _td(value):
        return TensorDict(
            a=torch.full((3,), value),
            nested=TensorDict(b=torch.full((3, 2), value), batch_size=[3]),
            batch_size=[3],
        )

    @pytest.mark.parametrize("method", ["memmap", "save"])
    @pytest.mark.parametrize("windows", [False, True])
    def test_atomic_archive_has_no_effect(self, tmp_path, monkeypatch, method, windows):
        # "For an archive, atomic is accepted and has no effect, since the
        # archive is already written this way." The Windows error is for
        # directories only.
        monkeypatch.setattr(td_serialization, "_IS_WINDOWS", windows)
        path = tmp_path / "data.tdz"
        self._td(0.0).save(path)
        getattr(self._td(1.0), method)(path, atomic=True)
        assert os.listdir(tmp_path) == ["data.tdz"]
        loaded = TensorDict.load_memmap(path)
        assert (loaded == self._td(1.0)).all()


@pytest.mark.parametrize(
    "num_threads,return_early", [(0, False), (2, False), (2, True)]
)
@pytest.mark.parametrize("holder", ["siblings", "nested", "lazy_stack", "tensorclass"])
def test_memmap_inplace_shared_subtd_raises(
    tmp_path, num_threads, return_early, holder
):
    # #3905: memmap_ with threads must raise consistently like num_threads=0
    # when the same tensordict is visited under more than one key.
    for i in range(20):
        s = TensorDict(c=torch.ones(1))
        if holder == "siblings":
            td = TensorDict(a=s, b=s)
        elif holder == "nested":
            td = TensorDict(a=s, b=TensorDict(d=s))
        elif holder == "lazy_stack":
            td = LazyStackedTensorDict.lazy_stack([s, s])
        else:
            tc = _AtomicTC(x=torch.ones(1), batch_size=[])
            td = TensorDict(a=tc, b=tc)
        prefix = tmp_path / f"{holder}_{i}"
        with pytest.raises(RuntimeError, match="already has a file associated"):
            out = td.memmap_(prefix, num_threads=num_threads, return_early=return_early)
            if return_early:
                out.result()


@_posix_only
@pytest.mark.parametrize("num_threads", [0, 2])
def test_memmap_inplace_shared_subtd_atomic_raises(tmp_path, num_threads):
    # #3905: atomic=True with threads must raise and remove the temp directory.
    for i in range(10):
        s = TensorDict(c=torch.ones(1))
        td = TensorDict(a=s, b=s)
        run_dir = tmp_path / f"run_{i}"
        run_dir.mkdir()
        with pytest.raises(RuntimeError, match="already has a file associated"):
            td.memmap_(run_dir / "ckpt", num_threads=num_threads, atomic=True)
        assert os.listdir(run_dir) == []


@pytest.mark.parametrize(
    "num_threads,return_early", [(0, False), (2, False), (2, True)]
)
def test_memmap_inplace_shared_subtd_copy_existing(tmp_path, num_threads, return_early):
    # #3905: with copy_existing=True, repeated in-place visits must complete in
    # traversal order so the shared leaf deterministically maps the last path.
    for i in range(20):
        s = TensorDict(c=torch.ones(16))
        td = TensorDict(a=s, b=s, e=s)
        prefix = tmp_path / f"ce_{i}"
        out = td.memmap_(
            prefix,
            copy_existing=True,
            num_threads=num_threads,
            return_early=return_early,
        )
        if return_early:
            out = out.result()
        assert out is td
        assert Path(s["c"].filename).resolve() == (prefix / "e" / "c.memmap").resolve()
        loaded = TensorDict.load_memmap(prefix)
        for key in ("a", "b", "e"):
            assert (loaded[key, "c"] == 1).all()


def test_memmap_inplace_shared_subtd_non_conflicting(tmp_path):
    # Anonymous memmap_, empty shared sub-td, shared leaf tensor, and
    # non-inplace memmap all succeed with threads as they do with num_threads=0.
    s_anon = TensorDict(c=torch.ones(4))
    TensorDict(a=s_anon, b=s_anon).memmap_(None, num_threads=2)
    assert s_anon["c"]._filename is None
    assert (s_anon["c"] == 1).all()

    s_empty = TensorDict()
    TensorDict(a=s_empty, b=s_empty).memmap_(tmp_path / "empty", num_threads=2)

    x = torch.ones(4)
    td_leaf = TensorDict(a=x, b=x).memmap_(tmp_path / "leaf", num_threads=2)
    assert (
        Path(td_leaf["a"].filename).resolve()
        == (tmp_path / "leaf" / "a.memmap").resolve()
    )
    assert (
        Path(td_leaf["b"].filename).resolve()
        == (tmp_path / "leaf" / "b.memmap").resolve()
    )

    s_ni = TensorDict(c=torch.ones(4))
    out_ni = TensorDict(a=s_ni, b=s_ni).memmap(tmp_path / "noninplace", num_threads=2)
    assert (
        Path(out_ni["a", "c"].filename).resolve()
        == (tmp_path / "noninplace" / "a" / "c.memmap").resolve()
    )
    assert (
        Path(out_ni["b", "c"].filename).resolve()
        == (tmp_path / "noninplace" / "b" / "c.memmap").resolve()
    )


@tensorclass
class _TC4158:
    a: torch.Tensor


class TestLazyStackMappedElsewhere:
    """#4158: a lazy stack with a tensor mapped to a file elsewhere raises before it changes a file."""

    @staticmethod
    def _files(path):
        return {file: file.read_bytes() for file in path.rglob("*") if file.is_file()}

    @staticmethod
    def _pair(kind):
        """A tensordict of zeros with a lazy stack, and a dense one of ones."""
        zeros = lazy_stack([TensorDict(a=torch.zeros(3)) for _ in range(2)])
        ones = TensorDict(a=torch.ones(2, 3), batch_size=[2], names=["time"])
        if kind == "entry":
            return TensorDict(n=zeros), TensorDict(n=ones, batch_size=[2])
        if kind == "nested stacks":
            return lazy_stack([zeros, zeros.clone()]), torch.stack([ones, ones])
        if kind == "tensorclass":
            return _TC4158.from_tensordict(zeros), _TC4158.from_tensordict(ones)
        return zeros, ones

    def _check(self, call, saved, path):
        files = self._files(path)
        with pytest.raises(RuntimeError, match="already has a file associated"):
            call()
        assert self._files(path) == files
        loaded = type(saved).load_memmap(path)
        assert (loaded == saved).all()
        assert loaded.batch_size == saved.batch_size
        assert loaded.names == saved.names

    @pytest.mark.parametrize("kind", ["root", "entry", "nested stacks", "tensorclass"])
    def test_load_memmap_(self, tmp_path, kind):
        td, saved = self._pair(kind)
        td.memmap_(tmp_path / "td")
        saved.memmap(tmp_path / "saved")
        self._check(
            lambda: td.load_memmap_(tmp_path / "saved"), saved, tmp_path / "saved"
        )
        # the data is loaded
        assert (td == saved).all()
        assert not td.is_locked

    def test_memmap_refresh_(self, tmp_path):
        td, saved = self._pair("entry")
        td.memmap_(tmp_path)
        saved.memmap(tmp_path)
        # the member directories of the older stack stay beside the dense save
        assert (tmp_path / "n" / "0" / "meta.json").exists()
        self._check(td.memmap_refresh_, saved, tmp_path)

    @pytest.mark.parametrize("inplace", [True, False])
    def test_last_member(self, tmp_path, inplace):
        # only the last tensor is mapped elsewhere: the ones before it are not
        # written, over an older stack along another dim
        rows = [TensorDict(a=torch.ones(2), batch_size=[2]) for _ in range(2)]
        saved = lazy_stack(rows, 1)
        saved.memmap(tmp_path / "saved")
        td, _ = self._pair("root")
        td.tensordicts[1].memmap_(tmp_path / "td")
        save = td.memmap_ if inplace else td.memmap
        self._check(lambda: save(tmp_path / "saved"), saved, tmp_path / "saved")
        assert not td.tensordicts[0].is_locked
        td.memmap(tmp_path / "saved", copy_existing=True)
        assert (TensorDict.load_memmap(tmp_path / "saved") == td).all()

    @pytest.mark.parametrize("relative", [True, False])
    def test_own_directory(self, tmp_path, monkeypatch, relative):
        monkeypatch.chdir(tmp_path)
        path = Path("td") if relative else tmp_path / "td"
        td = self._pair("nested stacks")[0].memmap_(path)
        files = self._files(tmp_path)
        assert td.memmap_(path) is td
        assert (td.memmap(path) == td).all()
        assert self._files(tmp_path) == files

    def test_requires_grad(self, tmp_path):
        # the data of a tensor that requires grad is copied
        rows = self._pair("root")[0].memmap_(tmp_path / "td").tensordicts
        td = lazy_stack(
            [TensorDict(a=row["a"].detach().requires_grad_()) for row in rows]
        )
        td.memmap(tmp_path / "saved")
        assert (TensorDict.load_memmap(tmp_path / "saved") == 0).all()

    def test_key_outside(self, tmp_path):
        # with robust_key=False, the file of an absolute key is not in the
        # directory of the member
        td = lazy_stack([TensorDict({str(tmp_path / "a"): torch.ones(3)})])
        td.memmap_(tmp_path / "td", robust_key=False)
        assert (tmp_path / "a.memmap").exists()
        assert td.memmap_(tmp_path / "td", robust_key=False) is td


@tensorclass
class _TC4183:
    a: torch.Tensor
    b: torch.Tensor
    s: str = "x"


class _Typed4183(TypedTensorDict):
    a: Any
    b: Any


@tensorclass
class _TC4174:
    n: _TC4183


@tensorclass
class _Named4174:
    _saved_folder: torch.Tensor
    a: torch.Tensor


@tensorclass
class _Held4174:
    a: torch.Tensor
    s: Any


@tensorclass
class _Data4174:
    a: torch.Tensor
    b: torch.Tensor
    x: Any = None


# #4174: memmap_() without a path proves its tensors' files through
# /proc/self/maps; without it (macOS, Windows), it raises, as before
_HAS_PROC_MAPS = os.path.exists("/proc/self/maps")


class TestFailedSaveKeepsOlderSave:
    # #4183: a save that raises for a tensor mapped to another file wrote the
    # entries before that tensor, so an older save loaded as a mix of values

    KINDS = ["dense", "nested", "tensorclass", "held", "typed", "typed_tc", "lazy"]

    @staticmethod
    def _td(kind, value, b=None):
        """A tensordict filled with ``value``, except for its last tensor ``b``."""
        a = torch.full((2, 3), value)
        b = a.clone() if b is None else b
        td = TensorDict(a=a, b=b, batch_size=[2])
        if kind == "nested":
            return TensorDict(a=a, n=TensorDict(m=td), batch_size=[2])
        if kind == "tensorclass":
            return _TC4183(a=a, b=b, s=str(value), batch_size=[2])
        if kind == "held":
            tc = _TC4183(a=a, b=b, s=str(value), batch_size=[2])
            return TensorDict(a=a, n=tc, batch_size=[2])
        if kind == "typed":
            return _Typed4183.from_tensordict(td)
        if kind == "typed_tc":
            tc = _TC4183(a=a, b=b, batch_size=[2])
            return TensorDict(a=a, n=_Typed4183.from_tensordict(tc))
        if kind == "lazy":
            rows = [TensorDict(a=a, b=a.clone()), TensorDict(a=a, b=b)]
            return TensorDict(a=a, n=lazy_stack(rows))
        return td

    @staticmethod
    def _files(path):
        return {
            str(file.relative_to(path)): file.read_bytes() if file.is_file() else None
            for file in Path(path).rglob("*")
        }

    @pytest.mark.parametrize("num_threads", [0, 2])
    @pytest.mark.parametrize("method", ["memmap", "memmap_", "save"])
    @pytest.mark.parametrize("kind", KINDS)
    def test_older_save(self, tmp_path, kind, method, num_threads):
        self._td(kind, 0.0).memmap(tmp_path / "td")
        b = MemoryMappedTensor.from_tensor(torch.ones(2, 3), filename=tmp_path / "b")
        td = self._td(kind, 1.0, b)
        before = self._files(tmp_path)
        for path in ("td", "new"):
            with pytest.raises(RuntimeError, match="already has a file associated"):
                getattr(td, method)(tmp_path / path, num_threads=num_threads)
            assert self._files(tmp_path) == before
        assert not td.is_memmap()
        assert not td.is_locked
        loaded = TensorDict.load_memmap(tmp_path / "td")
        assert (loaded == 0).all()

    @pytest.mark.parametrize("num_threads", [0, 2])
    @pytest.mark.parametrize("held", [False, True])
    @pytest.mark.parametrize("kind", ["view", "params", "params_lazy"])
    def test_wrapped(self, tmp_path, kind, held, num_threads):
        # a view of another tensordict saves its source, and a TensorDictParams
        # the tensordict in it
        def wrapped(value, b=None):
            td = self._td("dense" if kind == "params" else "lazy", value, b)
            if kind == "view":
                td = td["n"]._get_sub_tensordict(slice(0, 2))
            else:
                td = TensorDictParams(td, no_convert="skip")
            return TensorDict(a=torch.full((2,), value), n=td) if held else td

        wrapped(0.0).memmap(tmp_path / "td")
        b = MemoryMappedTensor.from_tensor(torch.ones(2, 3), filename=tmp_path / "b")
        before = self._files(tmp_path)
        with pytest.raises(RuntimeError, match="already has a file associated"):
            wrapped(1.0, b).memmap(tmp_path / "td", num_threads=num_threads)
        assert self._files(tmp_path) == before
        td = wrapped(1.0).memmap(tmp_path / "new", num_threads=num_threads)
        td.memmap(tmp_path / "new", num_threads=num_threads)
        loaded = TensorDict.load_memmap(tmp_path / "new")
        assert all((leaf == 1).all() for leaf in loaded.values(True, True))

    def test_own_memmap(self, tmp_path):
        # a subclass that saves in its own way is left to do so
        class Copied(TensorDict):
            def _memmap_(self, **kwargs):
                return super()._memmap_(**{**kwargs, "copy_existing": True})

        a = MemoryMappedTensor.from_tensor(torch.ones(3), filename=tmp_path / "a")
        td = TensorDict(n=Copied(a=a)).memmap(tmp_path / "td")
        assert (td["n", "a"] == 1).all()

    @pytest.mark.parametrize("num_threads", [0, 2])
    @pytest.mark.parametrize("kind", KINDS)
    def test_saves_again(self, tmp_path, kind, num_threads):
        # each tensor is mapped to its own file: no error
        td = self._td(kind, 1.0).memmap_(tmp_path)
        before = self._files(tmp_path)
        assert td.memmap_(tmp_path, num_threads=num_threads) is td
        td.memmap(tmp_path, num_threads=num_threads)
        assert self._files(tmp_path) == before
        loaded = TensorDict.load_memmap(tmp_path)
        assert loaded.memmap_(tmp_path, num_threads=num_threads) is loaded
        assert (TensorDict.load_memmap(tmp_path) == 1).all()

    @pytest.mark.parametrize("robust_key", [True, None])
    @pytest.mark.parametrize("key", ["", ".", "a/b", "\u00e9", "%2F"])
    def test_keys(self, tmp_path, monkeypatch, key, robust_key):
        monkeypatch.chdir(tmp_path)
        td = TensorDict({key: torch.zeros(3), "n": {key: {key: torch.zeros(3)}}})
        td.memmap_("td", robust_key=robust_key)
        for path in ("td", "./td/", tmp_path / "td"):
            assert td.memmap_(path, robust_key=robust_key) is td
        before = self._files(tmp_path)
        td = TensorDict(a=torch.ones(3), n=td["n"])
        with pytest.raises(RuntimeError, match="already has a file associated"):
            td.memmap(tmp_path / "td" / "n", robust_key=robust_key)
        assert self._files(tmp_path) == before

    def test_copied_tensors(self, tmp_path):
        # a mapped tensor that is copied still saves
        self._td("dense", 0.0).memmap(tmp_path / "td")
        b = MemoryMappedTensor.from_tensor(torch.ones(2, 3), filename=tmp_path / "b")
        td = self._td("dense", 1.0, b)
        td.memmap(tmp_path / "td", copy_existing=True)
        assert (TensorDict.load_memmap(tmp_path / "td") == 1).all()
        td.memmap_like(tmp_path / "like")
        td = self._td("dense", 2.0, b.detach().requires_grad_())
        gc.collect()  # Windows cannot truncate a file that is mapped
        td.memmap(tmp_path / "td")
        assert (TensorDict.load_memmap(tmp_path / "td")["b"] == 1).all()

    def _raises_without_proc(self, root, call):
        """Without /proc/self/maps, ``call`` raises, as before #4174, and writes nothing."""
        before = self._files(root)
        with pytest.raises(RuntimeError, match="already has a file associated"):
            call()
        assert self._files(root) == before

    @pytest.mark.parametrize("num_threads", [0, 2])
    @pytest.mark.parametrize("method", ["memmap_", "memmap", "save"])
    def test_tensorclass_without_path(self, tmp_path, method, num_threads):
        # #4174: memmap_() saves into the folder of the save; memmap() and
        # save() raise, and the save still loads
        self._td("tensorclass", 1.0).memmap(tmp_path)
        before = self._files(tmp_path)
        tc = _TC4183.load_memmap(tmp_path)
        if method == "memmap_":
            tc.unlock_()
            tc.a = torch.full((2, 3), 2.0)
            gc.collect()  # Windows cannot truncate a file that is mapped
            if not _HAS_PROC_MAPS:
                self._raises_without_proc(
                    tmp_path, lambda: tc.memmap_(num_threads=num_threads)
                )
                return
            assert tc.memmap_(num_threads=num_threads) is tc
            assert (_TC4183.load_memmap(tmp_path).a == 2).all()
        else:
            with pytest.raises(RuntimeError, match="already has a file associated"):
                getattr(tc, method)(num_threads=num_threads)
            assert self._files(tmp_path) == before
            assert tc.memmap_(tmp_path) is tc
            assert self._files(tmp_path) == before

    @pytest.mark.parametrize("num_threads", [0, 2])
    @pytest.mark.parametrize("change", ["none", "one"])
    @pytest.mark.parametrize("source", ["load", "load_memmap_"])
    def test_tensorclass_memmap_without_path(
        self, tmp_path, source, change, num_threads
    ):
        # #4174: memmap_() without a path saves into the folder of the save,
        # as memmap_(path) does, if a tensor is still mapped to a file there
        for path in ("tc", "twin"):
            tc = self._td("tensorclass", 1.0)
            tc.memmap(tmp_path / path)
            if source == "load":
                tc = _TC4183.load_memmap(tmp_path / path)
            else:
                tc.load_memmap_(tmp_path / path)
            if change != "none":
                tc.unlock_()
                tc.a = torch.full((2, 3), 2.0)
            gc.collect()  # Windows cannot truncate a file that is mapped
            if path == "tc":
                if not _HAS_PROC_MAPS:
                    self._raises_without_proc(
                        tmp_path, lambda tc=tc: tc.memmap_(num_threads=num_threads)
                    )
                    return
                assert tc.memmap_(num_threads=num_threads) is tc
            else:
                tc.memmap_(tmp_path / path, num_threads=num_threads)
            assert tc.saved_path == tmp_path / path / "_tensordict"
        assert self._files(tmp_path / "tc") == self._files(tmp_path / "twin")
        assert not (tmp_path / "tc" / "_tensordict" / "_tensordict").exists()
        loaded = _TC4183.load_memmap(tmp_path / "tc")
        assert (loaded.a == (1.0 if change == "none" else 2.0)).all()

    @pytest.mark.parametrize("holder", ["tensorclass", "tensordict"])
    def test_nested_tensorclass_memmap_without_path(self, tmp_path, holder):
        # #4174: a field n of a tensorclass saves into path/_tensordict/n, an
        # entry n of a tensordict into path/n
        cls = _TC4174 if holder == "tensorclass" else TensorDict
        folder = "_tensordict/n" if holder == "tensorclass" else "n"
        for path in ("tc", "twin"):
            cls(n=self._td("tensorclass", 1.0), batch_size=[2]).memmap(tmp_path / path)
            top = cls.load_memmap(tmp_path / path)
            top.unlock_()
            n = top.n if holder == "tensorclass" else top["n"]
            n.a = torch.full((2, 3), 2.0)
            gc.collect()  # Windows cannot truncate a file that is mapped
            if path == "tc":
                if not _HAS_PROC_MAPS:
                    self._raises_without_proc(tmp_path, n.memmap_)
                    return
                assert n.memmap_() is n
            else:
                n.memmap_(tmp_path / path / folder)
            assert n.saved_path == tmp_path / path / folder / "_tensordict"
        assert self._files(tmp_path / "tc") == self._files(tmp_path / "twin")
        loaded = cls.load_memmap(tmp_path / "tc")
        assert (loaded.get(("n", "a")) == 2).all()
        assert (loaded.get(("n", "b")) == 1).all()

    def test_tensorclass_memmap_without_path_returns_early(self, tmp_path):
        # #4174: with return_early=True, the future raises, as before
        self._td("tensorclass", 1.0).memmap(tmp_path)
        tc = _TC4183.load_memmap(tmp_path)
        future = tc.memmap_(num_threads=2, return_early=True)
        with pytest.raises(RuntimeError, match="already has a file associated"):
            future.result()

    @pytest.mark.parametrize("copy_existing", [False, True])
    def test_tensorclass_all_new_memmap_without_path(self, tmp_path, copy_existing):
        # #4174: if no tensor is mapped to a file of the save, memmap_() without
        # a path writes the second copy, as before, and a tensor kept from
        # the load keeps its values
        self._td("tensorclass", 1.0).memmap(tmp_path)
        tc = _TC4183.load_memmap(tmp_path)
        kept = tc.a
        tc.unlock_()
        tc.a, tc.b = torch.full((2, 3), 2.0), torch.full((2, 3), 2.0)
        assert tc.memmap_(copy_existing=copy_existing) is tc
        assert tc.saved_path == tmp_path / "_tensordict" / "_tensordict"
        assert (kept == 1).all()
        assert (_TC4183.load_memmap(tmp_path).a == 2).all()

    @pytest.mark.parametrize("kind", ["tensorclass", "field", "field_of_top"])
    def test_tensorclass_mapped_to_second_copy(self, tmp_path, kind):
        # #4174: a tensor mapped to the second copy that memmap_() without a
        # path writes for an all-new instance, in folder/_tensordict/_tensordict,
        # takes the route of before: there, the file is its own
        def load():
            if kind == "tensorclass":
                tc = _TC4183.load_memmap(tmp_path)
                tc.unlock_()
                return tc, tc
            top = _TC4174.load_memmap(tmp_path)
            top.unlock_()
            return top, top.n

        tc = self._td("tensorclass", 1.0)
        (tc if kind == "tensorclass" else _TC4174(n=tc, batch_size=[2])).memmap(
            tmp_path
        )
        (top, tc), (other_top, other) = load(), load()
        tc.a, tc.b = torch.full((2, 3), 2.0), torch.full((2, 3), 2.0)
        caller = top if kind == "field_of_top" else tc
        assert caller.memmap_() is caller
        folder = caller.saved_path
        assert folder.name == "_tensordict" and folder.parent.name == "_tensordict"
        # an instance loaded before, with a tensor of the second copy
        second = tc.a
        top, tc = other_top, other
        tc.a, tc.b = second, torch.full((2, 3), 3.0)
        caller = top if kind == "field_of_top" else tc
        before = {
            name: data
            for name, data in self._files(tmp_path).items()
            if not name.startswith(str(folder.relative_to(tmp_path)))
        }
        gc.collect()  # Windows cannot truncate a file that is mapped
        assert caller.memmap_() is caller
        assert caller.saved_path == folder
        after = self._files(tmp_path)
        assert {name: after[name] for name in before} == before
        assert (tc.a == 2).all() and (tc.b == 3).all()

    def test_field_named_as_the_record(self, tmp_path):
        # #4174: the folder that memmap_() without a path saves into is kept
        # under a key that no field has
        tc = _Named4174(_saved_folder=torch.zeros(2), a=torch.zeros(2), batch_size=[2])
        saved = tc.memmap(tmp_path)
        loaded = _Named4174.load_memmap(tmp_path)
        if _HAS_PROC_MAPS:
            loaded.memmap_()
            assert loaded.saved_path == tmp_path / "_tensordict"
        else:
            self._raises_without_proc(tmp_path, loaded.memmap_)
        for tc in (saved, loaded):
            assert type(tc._saved_folder) is MemoryMappedTensor

    @pytest.mark.skipif(
        sys.platform == "win32", reason="a mapped file can't be moved or deleted"
    )
    @pytest.mark.parametrize(
        "how",
        [
            "rename",
            "rmtree",
            "resave",
            "reuse",
            "leaf_deleted",
            "leaf_replaced",
            "leaf_rewritten",
            "lazy_member_replaced",
            "non_tensor_mapped",
            "non_tensor_list",
            "non_tensor_dict",
        ],
    )
    def test_tensorclass_moved_without_path(self, tmp_path, how):
        # #4174: if a tensor no longer maps the file at its path (the save was
        # moved, deleted, replaced by another save, or a file of it replaced),
        # memmap_() raises, as before, and nothing is written
        path = tmp_path / "a"
        if how == "lazy_member_replaced":
            rows = [TensorDict(x=torch.ones(())), TensorDict(x=torch.ones(()))]
            _Held4174(a=torch.ones(2), s=lazy_stack(rows), batch_size=[2]).memmap(path)
            tc = _Held4174.load_memmap(path)
            member = path / "_tensordict" / "s" / "0" / "x.memmap"
            (tmp_path / "new").write_bytes(torch.tensor(5.0).numpy().tobytes())
            os.replace(tmp_path / "new", member)
            before = self._files(tmp_path)
            with pytest.raises(RuntimeError, match="already has a file associated"):
                tc.memmap_()
            assert self._files(tmp_path) == before
            return
        if how.startswith("non_tensor"):
            # a non-tensor entry holds a tensor that maps a file of the save
            ones = torch.ones(2)
            _Data4174(a=ones, b=ones, x="s", batch_size=[2]).memmap(path)
            tc = _Data4174.load_memmap(path)
            tc.unlock_()
            data = {"mapped": tc.b, "list": [tc.b], "dict": {"k": tc.b}}
            tc.x = NonTensorData(data[how.split("_")[-1]])
            tc.b = torch.zeros(2)
            b = path / "_tensordict" / "b.memmap"
            (tmp_path / "new").write_bytes(torch.full((2,), 5.0).numpy().tobytes())
            os.replace(tmp_path / "new", b)
            before = self._files(tmp_path)
            with pytest.raises(RuntimeError, match="already has a file associated"):
                tc.memmap_()
            assert self._files(tmp_path) == before
            return
        self._td("tensorclass", 1.0).memmap(path)
        meta = path / "_tensordict" / "meta.json"
        mtime = meta.stat().st_mtime_ns
        tc = _TC4183.load_memmap(path)
        tc.unlock_()
        if how != "leaf_deleted":
            tc.a = torch.full((2, 3), 2.0)
        if how == "rename":
            os.rename(path, tmp_path / "b")
        elif how in ("rmtree", "resave", "reuse"):
            shutil.rmtree(path)
        if how in ("resave", "reuse"):
            self._td("tensorclass", 5.0).memmap(path)
        if how == "reuse":
            # a coarse clock gives the new meta.json the time of the old one
            os.utime(meta, ns=(mtime, mtime))
        b = path / "_tensordict" / "b.memmap"
        if how == "leaf_deleted":
            b.unlink()
        elif how == "leaf_replaced":
            (tmp_path / "new").write_bytes(b.read_bytes())
            os.replace(tmp_path / "new", b)
        elif how == "leaf_rewritten":
            data = b.read_bytes()
            b.unlink()
            b.write_bytes(data)
        before = self._files(tmp_path)
        with pytest.raises(RuntimeError, match="already has a file associated"):
            tc.memmap_()
        assert self._files(tmp_path) == before
        if how in ("resave", "reuse"):
            loaded = _TC4183.load_memmap(path)
            assert (loaded.a == 5).all() and (loaded.b == 5).all()
        elif how in ("rename", "rmtree"):
            assert not path.exists()

    def test_tensorclass_rewritten_in_place_without_path(self, tmp_path):
        # #4174: another save written over the files of the save keeps them,
        # so the instance reads it: memmap_() saves what the instance holds
        path = tmp_path / "a"
        self._td("tensorclass", 1.0).memmap(path)
        tc = _TC4183.load_memmap(path)
        tc.unlock_()
        tc.a = torch.full((2, 3), 2.0)
        self._td("tensorclass", 5.0).memmap(path)
        assert (tc.b == 5).all()
        if not _HAS_PROC_MAPS:
            self._raises_without_proc(tmp_path, tc.memmap_)
            return
        assert tc.memmap_() is tc
        loaded = _TC4183.load_memmap(path)
        assert (loaded.a == 2).all() and (loaded.b == 5).all()
        assert loaded.s == tc.s

    def test_tensorclass_without_proc_without_path(self, tmp_path, monkeypatch):
        # #4174: without /proc/self/maps (macOS, Windows), memmap_() without
        # a path raises, as before
        def no_proc(*args, **kwargs):
            raise FileNotFoundError("/proc/self/maps")

        self._td("tensorclass", 1.0).memmap(tmp_path)
        tc = _TC4183.load_memmap(tmp_path)
        before = self._files(tmp_path)
        monkeypatch.setattr(td_serialization, "open", no_proc, raising=False)
        with pytest.raises(RuntimeError, match="already has a file associated"):
            tc.memmap_()
        assert self._files(tmp_path) == before

    @pytest.mark.parametrize("method", ["memmap", "memmap_", "save"])
    def test_tensorclass_saved_memmap_without_path(self, tmp_path, method):
        # #4174: after a save with a path, rather than a load, memmap_()
        # without a path raises, as before, and nothing is written
        tc = getattr(self._td("tensorclass", 1.0), method)(tmp_path)
        tc.unlock_()
        tc.a = torch.full((2, 3), 2.0)
        before = self._files(tmp_path)
        with pytest.raises(RuntimeError, match="already has a file associated"):
            tc.memmap_()
        assert self._files(tmp_path) == before

    @pytest.mark.parametrize(
        "case", ["no_meta", "file", "missing", "symlink", "permission", "archive"]
    )
    def test_tensorclass_load_finds_tensors(self, tmp_path, case):
        # #4174: the load finds the folder of the tensors, or raises, as before
        path = tmp_path / ("a.tdz" if case == "archive" else "a")
        self._td("tensorclass", 1.0).memmap(path)
        folder = path / "_tensordict"
        error = {"no_meta": FileNotFoundError, "missing": ValueError}.get(case)
        if case == "no_meta":
            (folder / "meta.json").unlink()
        elif case == "file":
            shutil.rmtree(folder)
            folder.write_text("")
            error = ValueError
        elif case == "missing":
            shutil.rmtree(folder)
        elif case == "symlink":
            if sys.platform == "win32":
                pytest.skip("symlinks need privileges on Windows")
            folder.rename(tmp_path / "real")
            folder.symlink_to(tmp_path / "real", target_is_directory=True)
        elif case == "permission":
            if sys.platform == "win32" or os.geteuid() == 0:
                pytest.skip("needs POSIX permissions, not as root")
            folder.chmod(0)
            error = PermissionError
        try:
            if error is None:
                assert (_TC4183.load_memmap(path).a == 1).all()
            else:
                with pytest.raises(error):
                    _TC4183.load_memmap(path)
        finally:
            if case == "permission":
                folder.chmod(0o755)

    @pytest.mark.parametrize("folder", ["same", "other"])
    def test_tensorclass_saved_in_place_then_without_path(self, tmp_path, folder):
        # #4174: after an in-place save of a loaded instance, memmap_() without
        # a path raises, as before, or saves into the folder of that save,
        # which then loads as the instance
        self._td("tensorclass", 1.0).memmap(tmp_path / "a")
        tc = _TC4183.load_memmap(tmp_path / "a")
        tc.unlock_()
        tc.a = torch.full((2, 3), 2.0)
        gc.collect()  # Windows cannot truncate a file that is mapped
        target = tmp_path / ("a" if folder == "same" else "b")
        assert tc.memmap_(target, copy_existing=folder == "other") is tc
        tc.unlock_()
        tc.a = torch.full((2, 3), 3.0)
        gc.collect()
        before = self._files(tmp_path)
        try:
            out = tc.memmap_()
        except RuntimeError as err:
            assert "already has a file associated" in str(err)
            assert self._files(tmp_path) == before
        else:
            assert out is tc
            assert tc.saved_path == target / "_tensordict"
            loaded = _TC4183.load_memmap(target)
            assert (loaded.a == 3).all() and (loaded.b == 1).all()
            assert loaded.s == tc.s

    @pytest.mark.parametrize("kind", ["lazy", "lazy_tensorclass", "typed"])
    def test_tensorclass_other_containers_without_path(self, tmp_path, kind):
        # #4174: a field that holds a container other than a TensorDict or a
        # tensorclass over one keeps the error of memmap_() without a path
        if kind == "lazy":
            rows = [TensorDict(x=torch.ones(())), TensorDict(x=torch.ones(()))]
            held = lazy_stack(rows)
        elif kind == "lazy_tensorclass":
            held = lazy_stack([self._td("tensorclass", 1.0) for _ in range(2)])
        else:
            held = _Typed4183(a=torch.ones(2), b=torch.ones(2), batch_size=[2])
        _Held4174(a=torch.ones(2), s=held, batch_size=[2]).memmap(tmp_path)
        tc = _Held4174.load_memmap(tmp_path)
        if kind == "typed":
            # it loads as a TensorDict: wrap its mapped tensors again
            tc.unlock_()
            tc.s = _Typed4183.from_tensordict(tc.s)
        before = self._files(tmp_path)
        with pytest.raises(RuntimeError, match="already has a file associated"):
            tc.memmap_()
        assert self._files(tmp_path) == before

    def test_loaded_tensorclass_attributes(self, tmp_path):
        # #4174: the folder that memmap_() without a path saves into is not
        # among the attributes of a loaded tensorclass, nor in its pickle
        self._td("tensorclass", 1.0).memmap(tmp_path)
        tc = _TC4183.load_memmap(tmp_path)
        assert list(tc.__dict__) == ["_tensordict", "_non_tensordict"]
        assert sorted(vars(tc)) == ["_non_tensordict", "_tensordict"]
        assert not any(name.startswith("#") for name in dir(tc))
        # the tensordict pickles as one loaded on its own
        td = TensorDict.load_memmap(tmp_path / "_tensordict")
        assert pickle.dumps(tc._tensordict) == pickle.dumps(td)

    def test_tensordict_of_tensorclass_without_path(self, tmp_path):
        # #4174: the tensordict of a saved tensorclass still saves into its
        # own folder, and memmap_refresh_() still works
        self._td("tensorclass", 1.0).memmap(tmp_path)
        before = self._files(tmp_path)
        td = TensorDict.load_memmap(tmp_path / "_tensordict")
        assert td.memmap_() is td
        assert self._files(tmp_path) == before
        tc = self._td("tensorclass", 1.0).memmap_(tmp_path)
        assert tc.memmap_refresh_() is tc
        assert self._files(tmp_path) == before

    def test_lazy_stack_over_dense(self, tmp_path):
        # the tensor before the lazy stack was new, and the stack was not
        dense = TensorDict(a=torch.zeros(2), batch_size=[2])
        TensorDict(b=torch.zeros(2), n=dense).memmap(tmp_path / "td")
        rows = [TensorDict(a=torch.tensor(1.0)) for _ in range(2)]
        td = TensorDict(b=torch.ones(2), n=lazy_stack(rows).memmap_(tmp_path / "n"))
        with pytest.raises(RuntimeError, match="already has a file associated"):
            td.memmap(tmp_path / "td")
        assert (TensorDict.load_memmap(tmp_path / "td") == 0).all()

    def test_return_early(self, tmp_path):
        # the future raises the error
        b = MemoryMappedTensor.from_tensor(torch.ones(2, 3), filename=tmp_path / "b")
        td = self._td("dense", 1.0, b)
        future = td.memmap(tmp_path / "td", num_threads=2, return_early=True)
        with pytest.raises(RuntimeError, match="already has a file associated"):
            future.result()


@tensorclass
class _TC4190:
    a: torch.Tensor
    b: torch.Tensor


class TestSaveOverSource:
    # #4190: a save wrote into a file of the older save before it read another
    # entry from it, so that entry got the new values

    KINDS = ["dense", "nested", "tensorclass", "typed", "params", "view", "lazy"]
    HOWS = {
        "same": lambda tensor: tensor,
        "detach": lambda tensor: tensor.detach(),
        "data": lambda tensor: tensor.data,
        "view": lambda tensor: tensor.view(1, 3).view(3),
        "requires_grad": lambda tensor: tensor.detach().requires_grad_(),
    }

    @staticmethod
    def _td(kind, a, b):
        if kind == "nested":
            return TensorDict(n=TensorDict(a=a), m=TensorDict(a=b))
        if kind == "tensorclass":
            return TensorDict(n=_TC4190(a=a, b=b))
        if kind == "typed":
            return _Typed4183.from_tensordict(TensorDict(a=a, b=b))
        if kind == "lazy":
            return TensorDict(n=lazy_stack([TensorDict(a=a), TensorDict(a=b)]))
        td = TensorDict(a=a, b=b)
        if kind == "params":
            return TensorDict(n=TensorDictParams(td, no_convert="skip"))
        if kind == "view":
            td = TensorDict(a=a[None], b=b[None], batch_size=[1])
            return TensorDict(n=td._get_sub_tensordict(slice(0, 1)))
        return td

    @staticmethod
    def _leaves(td):
        return [leaf.reshape(-1).tolist() for leaf in td.values(True, True)]

    def _check(self, td, path, method="memmap", num_threads=0, **kwargs):
        """Checks that the save and the returned tensordict have the values of ``td``."""
        expected = self._leaves(td)
        kwargs = {"copy_existing": True, "num_threads": num_threads, **kwargs}
        result = getattr(td, method)(path, **kwargs)
        if kwargs.get("return_early"):
            result = result.result()
        assert self._leaves(TensorDict.load_memmap(path)) == expected
        if method != "save":
            assert self._leaves(result) == expected

    @pytest.mark.parametrize("num_threads", [0, 2])
    @pytest.mark.parametrize("method", ["memmap", "memmap_", "save"])
    @pytest.mark.parametrize("how", HOWS)
    @pytest.mark.parametrize("kind", KINDS)
    def test_swapped(self, tmp_path, kind, how, method, num_threads):
        if kind == "params" and method == "memmap_":
            pytest.skip("TensorDictParams refuses memmap_")
        older = self._td(kind, torch.zeros(3), torch.ones(3)).memmap(tmp_path)
        if kind == "lazy":
            tensors = [member["a"] for member in older["n"].tensordicts]
        else:
            tensors = older.values(True, True)
        tensors = [tensor[0] if kind == "view" else tensor for tensor in tensors]
        a, b = map(self.HOWS[how], tensors)
        td = self._td(kind, b, a)
        self._check(td, tmp_path, method, num_threads)

    def test_detached(self, tmp_path):
        # no error said that the entry is mapped to another file
        TensorDict(current=torch.tensor(1), previous=torch.tensor(0)).memmap(tmp_path)
        old = TensorDict.load_memmap(tmp_path)
        td = TensorDict(current=torch.tensor(2), previous=old["current"].detach())
        self._check(td, tmp_path, copy_existing=False)

    @pytest.mark.parametrize("num_threads", [0, 2])
    def test_lazy_stack_order(self, tmp_path, num_threads):
        rows = [TensorDict(a=torch.full((3,), i)) for i in range(4)]
        lazy_stack(rows).memmap(tmp_path)
        for index in ([1, 0, 3, 2], slice(1, None), slice(None, None, -1)):
            stack = TensorDict.load_memmap(tmp_path)
            self._check(stack[index], tmp_path, "memmap", num_threads)

    @pytest.mark.parametrize("num_threads", [0, 2])
    def test_nested_tensor(self, tmp_path, num_threads):
        # the shapes of the old rows are mapped to a file, too
        def nested(*sizes):
            return torch.nested.nested_tensor([torch.ones(size) for size in sizes])

        TensorDict(a=nested(2, 3), b=nested(1, 1)).memmap(tmp_path)
        old = TensorDict.load_memmap(tmp_path)["a"]
        td = TensorDict(a=nested(4, 1), b=old)
        td.memmap(tmp_path, copy_existing=True, num_threads=num_threads)
        loaded = TensorDict.load_memmap(tmp_path)
        assert loaded["a"]._nested_tensor_size().tolist() == [[4], [1]]
        assert loaded["b"]._nested_tensor_size().tolist() == [[2], [3]]
        assert loaded["b"]._nested_tensor_storage_offsets().tolist() == [0, 2]

    @pytest.mark.parametrize("spelling", ["relative", "chdir", "link"])
    def test_other_path(self, tmp_path, monkeypatch, spelling):
        monkeypatch.chdir(tmp_path)
        source, path = "td", tmp_path / "td"
        if spelling == "link":
            if sys.platform == "win32":
                pytest.skip("Windows needs a permission to make links")
            path.mkdir()
            source = tmp_path / "link"
            source.symlink_to(path)
        self._td("dense", torch.zeros(3), torch.ones(3)).memmap(path)
        old = TensorDict.load_memmap(source)
        if spelling == "chdir":
            (tmp_path / "other").mkdir()
            monkeypatch.chdir(tmp_path / "other")
        self._check(self._td("dense", old["b"], old["a"]), path)

    @pytest.mark.parametrize("num_threads", [0, 2])
    def test_folder_in_older_save(self, tmp_path, num_threads):
        # both saves have files x.memmap and n/x.memmap
        old = TensorDict(x=torch.zeros(3), n=TensorDict(x=torch.ones(3)))
        old = old.memmap(tmp_path)
        td = TensorDict(x=torch.full((3,), 2.0), n=TensorDict(x=old["n", "x"]))
        self._check(td, tmp_path / "n", "memmap", num_threads)

    @pytest.mark.parametrize("num_threads", [0, 2])
    def test_copy_on_write(self, tmp_path, num_threads):
        # the storage of a tensor that is mapped with mode="r" names no file
        self._td("dense", torch.zeros(3), torch.ones(3)).memmap(tmp_path)
        old = TensorDict.load_memmap(tmp_path, mode="r")
        td = self._td("dense", old["b"], old["a"])
        self._check(td, tmp_path, "memmap", num_threads)

    def test_return_early(self, tmp_path):
        old = self._td("dense", torch.zeros(3), torch.ones(3)).memmap(tmp_path)
        td = self._td("dense", old["b"], old["a"])
        self._check(td, tmp_path, num_threads=2, return_early=True)

    def test_read_first(self, tmp_path):
        # an entry that is read before its file is written was right, and the
        # save still writes into that file
        old = self._td("dense", torch.zeros(3), torch.ones(3)).memmap(tmp_path)
        td = self._td("dense", old["b"].detach(), torch.full((3,), 2.0))
        td.memmap(tmp_path)
        assert self._leaves(TensorDict.load_memmap(tmp_path)) == [[1] * 3, [2] * 3]
        assert self._leaves(old) == [[1] * 3, [2] * 3]

    @pytest.mark.parametrize("error", ["existsok", "link", "quantized", "sparse"])
    def test_other_error(self, tmp_path, error):
        # a save that raises for another reason leaves the older save as it was
        path = tmp_path / "td"
        old = self._td("dense", torch.zeros(3), torch.ones(3)).memmap(path)
        a, kwargs = torch.full((3,), 2.0), {}
        if error == "existsok":
            kwargs = {"existsok": False}
        elif error == "link":
            if sys.platform == "win32":
                pytest.skip("Windows needs a permission to make links")
            (path / "a.memmap").rename(tmp_path / "a")
            (path / "a.memmap").symlink_to(tmp_path / "a")
        elif error == "quantized":
            a = torch.quantize_per_tensor(a, 1.0, 0, torch.quint8)
        else:
            a = a.to_sparse()
        before = TestFailedSaveKeepsOlderSave._files(tmp_path)
        with pytest.raises((RuntimeError, NotImplementedError)):
            self._td("dense", a, old["a"].detach()).memmap(path, **kwargs)
        assert TestFailedSaveKeepsOlderSave._files(tmp_path) == before

    @pytest.mark.parametrize("num_threads", [0, 2])
    def test_second_save(self, tmp_path, num_threads):
        # the older tensordict stays mapped to the files of the save
        old = self._td("dense", torch.zeros(3), torch.ones(3)).memmap(tmp_path)
        td = self._td("dense", torch.full((3,), 2.0), old["a"])
        self._check(td, tmp_path, "memmap", num_threads)
        assert self._leaves(old) == [[2] * 3, [0] * 3]
        old["a"].fill_(7)
        self._check(old, tmp_path, "memmap", num_threads)

    @pytest.mark.skipif(
        _IS_ROOT or sys.platform == "win32",
        reason="root and Windows can write to a read-only directory",
    )
    def test_read_only_directory(self, tmp_path):
        old = self._td("dense", torch.zeros(3), torch.ones(3)).memmap(tmp_path)
        td = self._td("dense", torch.full((3,), 2.0), old["a"])
        tmp_path.chmod(0o555)
        try:
            self._check(td, tmp_path)
        finally:
            tmp_path.chmod(0o755)

    @pytest.mark.parametrize("num_threads", [0, 2])
    def test_whole_tensors_stay(self, tmp_path, num_threads):
        # a tensor that starts at the start of its file is not written again
        td = TensorDict(a=torch.arange(8.0).view(4, 2), batch_size=[4]).memmap(tmp_path)
        for view in (td, td[:], td[:2]):
            result = view.memmap(tmp_path, num_threads=num_threads)
            assert result["a"] is view["a"]
        loaded = TensorDict.load_memmap(tmp_path)
        assert loaded["a"].tolist() == [[0.0, 1.0], [2.0, 3.0]]

    @pytest.mark.parametrize("num_threads", [0, 2])
    @pytest.mark.parametrize("method", ["memmap", "memmap_", "save"])
    def test_trimmed(self, tmp_path, method, num_threads):
        # #3431: td[1:].memmap(path) kept the file as it was, so the first rows loaded
        TensorDict(a=torch.arange(8.0).view(4, 2), batch_size=[4]).memmap(tmp_path)
        before = TestFailedSaveKeepsOlderSave._files(tmp_path)
        td = TensorDict.load_memmap(tmp_path)[1:]
        with pytest.raises(RuntimeError, match="over its own file.*clone"):
            getattr(td, method)(tmp_path, num_threads=num_threads)
        assert TestFailedSaveKeepsOlderSave._files(tmp_path) == before
        assert td["a"].tolist() == [[2.0, 3.0], [4.0, 5.0], [6.0, 7.0]]
        # the ways out
        self._check(td, tmp_path / "new", method, num_threads)
        self._check(td.clone(), tmp_path, method, num_threads)

    @pytest.mark.parametrize("num_threads", [0, 2])
    @pytest.mark.parametrize("method", ["memmap", "memmap_", "save"])
    @pytest.mark.parametrize("kind", TestFailedSaveKeepsOlderSave.KINDS)
    def test_view_among_others(self, tmp_path, kind, method, num_threads):
        # #3431: the error comes before the other entries are written
        make = TestFailedSaveKeepsOlderSave._td
        make(kind, 0.0, torch.arange(8.0).view(2, 4)).memmap(tmp_path)
        before = TestFailedSaveKeepsOlderSave._files(tmp_path)
        file = sorted(tmp_path.rglob("b.memmap"))[-1]
        b = MemoryMappedTensor.from_filename(file, torch.float32, (2, 4))[:, 1:]
        td = make(kind, 1.0, b)
        with pytest.raises(RuntimeError, match="over its own file"):
            getattr(td, method)(tmp_path, num_threads=num_threads)
        assert TestFailedSaveKeepsOlderSave._files(tmp_path) == before
        assert not td.is_memmap()
        td = make(kind, 1.0, b.detach())  # is saved: see test_plain_view
        getattr(td, method)(tmp_path, num_threads=num_threads)
        loaded = MemoryMappedTensor.from_filename(file, torch.float32, (2, 3))
        assert loaded.tolist() == [[1.0, 2.0, 3.0], [5.0, 6.0, 7.0]]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {"copy_existing": True},
            {"existsok": False},
            {"robust_key": False},
            {"num_threads": 2, "return_early": True},
        ],
        ids=str,
    )
    @pytest.mark.parametrize(
        "view",
        [
            lambda x: x[1],
            lambda x: x[:, 0],
            lambda x: x[::2],
            lambda x: x.unbind(0)[1],
        ],
        ids=["row", "column", "step", "unbind"],
    )
    def test_view_of_own_file(self, tmp_path, view, kwargs):
        # #3431: the file was left as it was
        TensorDict(a=torch.arange(16.0).view(4, 4)).memmap(tmp_path)
        before = TestFailedSaveKeepsOlderSave._files(tmp_path)
        td = TensorDict(a=view(TensorDict.load_memmap(tmp_path)["a"]))
        with pytest.raises(RuntimeError, match="over its own file"):
            td.memmap(tmp_path, **kwargs)
        assert TestFailedSaveKeepsOlderSave._files(tmp_path) == before

    @pytest.mark.parametrize("shape", [(4, 4), (200_000, 3)])
    @pytest.mark.parametrize("num_threads", [0, 2])
    @pytest.mark.parametrize(
        "view",
        [
            lambda x: x.t(),
            lambda x: x.detach()[1:],
            lambda x: x.data[::2],
            lambda x: x[1:].detach().requires_grad_(),
            lambda x: x[:2, None].expand(2, 2, x.shape[1]),
            lambda x: x.expand(2, *x.shape),
        ],
        ids=["t", "detach", "data", "requires_grad", "expand", "larger"],
    )
    def test_plain_view(self, tmp_path, view, num_threads, shape):
        # #3431: a plain tensor was copied over the values that it still had to read
        a = torch.arange(1.0, torch.Size(shape).numel() + 1).mul(1.1).view(shape)
        TensorDict(a=a).memmap(tmp_path)
        td = TensorDict(a=view(TensorDict.load_memmap(tmp_path)["a"]))
        result = td.memmap(tmp_path, num_threads=num_threads)
        for loaded in (result, TensorDict.load_memmap(tmp_path)):
            assert torch.equal(loaded["a"], view(a))

    def test_view_through_link(self, tmp_path):
        # #3431: a view that is copied through another path to its own file
        if sys.platform == "win32":
            pytest.skip("Windows needs a permission to make links")
        TensorDict(a=torch.arange(4.0)).memmap(tmp_path / "td")
        (tmp_path / "link").symlink_to(tmp_path / "td")
        td = TensorDict(a=TensorDict.load_memmap(tmp_path / "td")["a"].view(2, 2).t())
        td.memmap(tmp_path / "link", copy_existing=True)
        a = TensorDict.load_memmap(tmp_path / "td")["a"]
        assert a.tolist() == [[0, 2], [1, 3]]

    @pytest.mark.parametrize("mode", [None, "r"])
    @pytest.mark.parametrize("num_threads", [0, 2])
    @pytest.mark.parametrize(
        "view",
        [
            lambda x: x[:2],
            lambda x: x[None],
            lambda x: x.reshape(-1),
            lambda x: x.view(torch.int32)[:1],
            lambda x: x[4:],
            lambda x: x[0, 0],
            lambda x: x.detach(),
            lambda x: x.detach()[:2],
            lambda x: x.detach()[-1],
            lambda x: x[:1].expand(3, 4),
            lambda x: x[2:3].expand(4, 4),
        ],
        ids=[
            "prefix",
            "none",
            "reshape",
            "dtype",
            "empty",
            "element",
            "detach",
            "detach_prefix",
            "detach_last",
            "expand_first",
            "expand_row",
        ],
    )
    def test_view_that_is_right(self, tmp_path, view, num_threads, mode):
        # #3431: the file starts with these values, or the save can write them
        TensorDict(a=torch.arange(16.0).view(4, 4)).memmap(tmp_path)
        td = TensorDict(a=view(TensorDict.load_memmap(tmp_path, mode=mode)["a"]))
        self._check(td, tmp_path, "memmap", num_threads, copy_existing=False)

    @pytest.mark.parametrize("shape", [(4, 2), (200_000, 3)])
    def test_copy_on_write_view(self, tmp_path, shape):
        # #3431: with mode="r", a view is written. torch copies a large one in
        # parallel, which overwrote values before they were read.
        a = torch.arange(float(torch.Size(shape).numel())).view(shape)
        for index in (slice(1, None), slice(None, None, 2), (slice(None), 1)):
            gc.collect()  # Windows cannot truncate a file that is mapped
            TensorDict(a=a).memmap(tmp_path)
            old = TensorDict.load_memmap(tmp_path, mode="r")
            TensorDict(a=old["a"][index]).memmap(tmp_path)
            assert torch.equal(TensorDict.load_memmap(tmp_path)["a"], a[index])

    def test_view_with_atomic(self, tmp_path):
        # #3431: an atomic save writes new files, so it can hold a view
        TensorDict(a=torch.arange(4.0)).memmap(tmp_path / "td")
        td = TensorDict(a=TensorDict.load_memmap(tmp_path / "td")["a"][1:])
        td.memmap(tmp_path / "td", copy_existing=True, atomic=True)
        assert TensorDict.load_memmap(tmp_path / "td")["a"].tolist() == [1, 2, 3]

    @pytest.mark.parametrize("existsok", [False, True])
    def test_from_tensor_view(self, tmp_path, existsok):
        # #3431: from_tensor returned the view, and the file kept its first values
        file = tmp_path / "x.memmap"
        mmap = MemoryMappedTensor.from_tensor(torch.arange(4.0), filename=file)
        kwargs = {"filename": file, "existsok": existsok}
        for view in (mmap[2:], mmap[::2], mmap[3]):
            with pytest.raises(RuntimeError, match="over its own file"):
                MemoryMappedTensor.from_tensor(view, **kwargs)
            result = MemoryMappedTensor.from_tensor(view, copy_data=False, **kwargs)
            assert result is view
        for view in (mmap, mmap[:2], mmap[None], mmap[4:]):
            assert MemoryMappedTensor.from_tensor(view, **kwargs) is view
        assert mmap.tolist() == [0, 1, 2, 3]
        view = MemoryMappedTensor.from_tensor(torch.arange(4.0))[1:]
        assert MemoryMappedTensor.from_tensor(view) is view  # has no file


@tensorclass
class _TC4261:
    a: torch.Tensor
    n: TensorDict


@pytest.mark.skipif(
    sys.platform == "win32", reason="Windows cannot move or delete a mapped file"
)
class TestSaveAfterMove:
    # #4261: a save to the path of a save that was moved or deleted wrote no
    # tensor that still mapped a file of the old save

    @staticmethod
    def _td(kind):
        a = torch.arange(3.0)
        if kind == "dense":
            return TensorDict(a=a)
        if kind == "nested":
            return TensorDict(a=a, n=TensorDict(b=a + 1))
        if kind == "lazy":
            return lazy_stack([TensorDict(a=a), TensorDict(a=a + 1)])
        return _TC4261(a=a, n=TensorDict(b=a + 1))

    @staticmethod
    def _values(td):
        if isinstance(td, _TC4261):
            td = td._tensordict
        return {key: value.tolist() for key, value in td.items(True, True)}

    @staticmethod
    def _files(td):
        if isinstance(td, _TC4261):
            td = td._tensordict
        members = td.tensordicts if isinstance(td, LazyStackedTensorDict) else [td]
        return [value.filename for td in members for value in td.values(True, True)]

    @pytest.mark.parametrize("kind", ["dense", "nested", "lazy", "tensorclass"])
    @pytest.mark.parametrize("change", ["moved", "deleted", "loaded"])
    @pytest.mark.parametrize(
        "save",
        ["memmap_", "memmap", "save", "copy_existing", "threads", "atomic"],
    )
    def test_save_writes_values(self, tmp_path, kind, change, save):
        path = tmp_path / "old"
        td = self._td(kind).memmap(path)
        if change == "loaded":
            td = type(td).load_memmap(path)
        expected = self._values(td)
        if change == "deleted":
            shutil.rmtree(path)
        else:
            shutil.move(path, tmp_path / "new")
        if save == "memmap_":
            out = td.memmap_(path)
        elif save == "memmap":
            out = td.memmap(path)
        elif save == "save":
            out = td.save(path)
        elif save == "copy_existing":
            out = td.memmap_(path, copy_existing=True)
        elif save == "threads":
            out = td.memmap_(path, num_threads=2)
        else:
            out = td.memmap_(path, copy_existing=True, atomic=True)
        assert self._values(type(td).load_memmap(path)) == expected
        # the result maps the new files
        files = self._files(out)
        assert files and all(Path(file).is_relative_to(path) for file in files)

    def test_unchanged_save_keeps_tensors(self, tmp_path):
        # #4261: a save that is still in place keeps the tensors that map it
        td = TensorDict(a=torch.arange(3.0), n=TensorDict(b=torch.ones(2)))
        td.memmap_(tmp_path)
        a, b = td["a"], td["n", "b"]
        for _ in range(2):
            td.memmap_(tmp_path)
            assert td["a"] is a and td["n", "b"] is b
        file = tmp_path / "a.memmap"
        assert MemoryMappedTensor.from_tensor(a, filename=file) is a
        view = MemoryMappedTensor.from_storage(
            a.untyped_storage(), filename=file, shape=(3,), dtype=a.dtype
        )
        assert MemoryMappedTensor.from_tensor(view, filename=file) is view

    def test_unchanged_save_keeps_storage(self, tmp_path):
        # #4261: a tensor of make_memmap_from_storage keeps its storage
        td = TensorDict().memmap_(tmp_path)
        storage = torch.UntypedStorage.from_file(
            str(tmp_path / "a.memmap"), shared=True, nbytes=12
        )
        td.make_memmap_from_storage("a", storage, shape=(3,), dtype=torch.float32)
        td.memmap_()
        td.memmap_(tmp_path)
        assert td["a"].untyped_storage().data_ptr() == storage.data_ptr()

    def test_moved_save_still_raises(self, tmp_path):
        # #4261: in a new folder, a view of its file and a tensor of another
        # file without copy_existing raise as before
        td = TensorDict(a=torch.arange(4.0)).memmap(tmp_path / "old")
        shutil.move(tmp_path / "old", tmp_path / "new")
        with pytest.raises(RuntimeError, match="over its own file"):
            TensorDict(a=td["a"][1:]).memmap_(tmp_path / "old")
        with pytest.raises(RuntimeError, match="pass copy_existing=True"):
            td.memmap_(tmp_path / "other")


@tensorclass
class _TC4405:
    a: torch.Tensor


class _State4405(TypedTensorDict):
    a: torch.Tensor


class TestSavedStackWithoutPath:
    """#4405: memmap_() without a path moved a saved lazy stack or TypedTensorDict out of its folder, which then missed the later writes."""

    @staticmethod
    def _make(kind, value=0.0):
        """A tensordict, and the part of it that is saved again."""
        a = torch.full((2, 3), value)
        td = TensorDict(a=a, batch_size=[2])
        rows = [TensorDict(a=row, s="s") for row in a]
        if kind == "lazy_of_lazy":
            td = lazy_stack([lazy_stack(rows), lazy_stack([r.copy() for r in rows])])
        elif kind == "lazy_dim_1":
            td = lazy_stack([td, td.clone()], 1)
        elif kind == "lazy_tensorclass":
            td = lazy_stack([_TC4405(a=row, batch_size=[]) for row in a])
        elif kind == "lazy_packed":
            td = lazy_stack([TensorDict(p=Packed(TensorDict(a=a, batch_size=[2])))] * 1)
        elif "lazy" in kind:
            td = lazy_stack(rows)
        if "typed" in kind:
            td = _State4405.from_tensordict(td)
        if "part" in kind:
            td = TensorDict(n=td, batch_size=[2])
            return td, td["n"]
        return td, td

    @staticmethod
    def _tensors(td):
        if isinstance(td, torch.Tensor):
            return [td]
        td = _unwrap(td)
        if isinstance(td, LazyStackedTensorDict):
            return [
                x
                for member in td.tensordicts
                for x in TestSavedStackWithoutPath._tensors(member)
            ]
        if isinstance(td, Packed):
            return TestSavedStackWithoutPath._tensors(td.rows)
        return [
            x
            for value in td.values()
            if not is_non_tensor(value)
            for x in TestSavedStackWithoutPath._tensors(value)
        ]

    @staticmethod
    def _files(path):
        return {file: file.read_bytes() for file in path.rglob("*") if file.is_file()}

    KINDS = [
        "lazy",
        "lazy_of_lazy",
        "lazy_dim_1",
        "lazy_tensorclass",
        "lazy_packed",
        "typed",
        "typed_lazy",
        "part_lazy",
        "part_typed",
        "part_typed_lazy",
    ]

    def _check(self, kind, save, tmp_path, **kwargs):
        td, part = self._make(kind)
        path = tmp_path / "td"
        if save == "atomic":
            td.memmap_(path, atomic=True)
        elif save == "memmap":
            td = td.memmap(path)
            part = td["n"] if "part" in kind else td
        else:
            td.memmap_(path)
        tensors = self._tensors(part)
        for i in range(1, 4):
            for x in self._tensors(part):
                x.fill_(i)
            before = self._files(path)
            out = part.memmap_(**kwargs)
            assert (out.result() if "return_early" in kwargs else out) is part
            assert self._files(path) == before
            assert all(x is y for x, y in zip(self._tensors(part), tensors))
            part.update_(self._make(kind, i + 10.0)[1])
            for t in (part, TensorDict.load_memmap(path)):
                assert all((x == i + 10).all() for x in self._tensors(t))

    @pytest.mark.parametrize("kind", KINDS)
    @pytest.mark.parametrize(
        "save", ["memmap_", "memmap", pytest.param("atomic", marks=_posix_only)]
    )
    def test_stays_in_folder(self, kind, save, tmp_path):
        self._check(kind, save, tmp_path)

    @pytest.mark.parametrize("kind", ["lazy_dim_1", "typed"])
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"num_threads": 2},
            {"num_threads": 2, "return_early": True},
            {"copy_existing": True},
            {"share_non_tensor": True},
        ],
        ids=["threads", "return_early", "copy_existing", "share_non_tensor"],
    )
    def test_stays_in_folder_options(self, kind, kwargs, tmp_path):
        self._check(kind, "memmap_", tmp_path, **kwargs)

    @pytest.mark.parametrize(
        "case",
        [
            "by_hand",
            "slice",
            "loaded",
            "unlocked",
            "part_unlocked",
            "part_elsewhere",
            "gone",
            "other_names",
            "share",
            "memmap",
            "requires_grad",
        ],
    )
    def test_leaves_folder(self, case, tmp_path):
        # In any doubt, memmap_() without a path still goes into shared memory,
        # and so does memmap(), which programs use to copy a lazy stack
        path = tmp_path / "td"
        kwargs = {}
        td = lazy_stack([TensorDict({"n": {"a/b": torch.zeros(3)}, "s": "s"})] * 1)
        td = lazy_stack([td[0], td[0].clone()])
        if case == "by_hand":
            for i, member in enumerate(td.tensordicts):
                member.memmap_(path / str(i))
        else:
            td.memmap_(path)
        if case == "slice":
            td = td[:1]
        elif case == "loaded":
            td = TensorDict.load_memmap(path)
        elif case == "unlocked":
            td.unlock_()
        elif case == "part_unlocked":
            td[1]["n"].unlock_()
        elif case == "part_elsewhere":
            td[1]["n"].memmap_(tmp_path / "n", copy_existing=True)
        elif case == "gone":
            path.rename(tmp_path / "moved")
            path = tmp_path / "moved"
        elif case == "other_names":
            kwargs = {"robust_key": False}
        elif case == "share":
            kwargs = {"share_non_tensor": True}
        elif case == "requires_grad":
            td.requires_grad_()
        before = self._files(tmp_path)
        out = td.memmap(**kwargs) if case == "memmap" else td.memmap_(**kwargs)
        assert out.is_memmap() and out.is_locked and out[-1]["n"].is_locked
        for x in self._tensors(out):
            x.fill_(1)
        assert self._files(tmp_path) == before

    @pytest.mark.parametrize("kind", ["lazy", "typed", "typed_lazy"])
    def test_writes_after_leaving_folder(self, kind, tmp_path):
        # A move into shared memory erases the caches, which hold the files
        td = self._make(kind)[0]
        td.memmap_(tmp_path / "td")
        td.update_(self._make(kind, 1.0)[0])  # fills the caches
        assert td.detach().is_locked
        if "lazy" in kind:
            td.memmap_(share_non_tensor=True)
        else:
            shutil.rmtree(tmp_path / "td")
        td.memmap_()
        td.update_(self._make(kind, 2.0)[0])
        for t in (td, td.detach()):
            assert all((x == 2).all() for x in self._tensors(t))


@tensorclass
class _TC4128:
    a: torch.Tensor


@tensorclass
class _OtherTC4128:
    a: torch.Tensor


def _stack_4128(cls=TensorDict, value=1.0):
    return LazyStackedTensorDict(*[cls(a=torch.full((3,), value)) for _ in range(2)])


class TestLoadMemmapInplaceStack:
    """#4128: a load that does not arrive in td raises before td is saved."""

    @staticmethod
    def _files(path):
        return {file: file.read_bytes() for file in path.rglob("*") if file.is_file()}

    @pytest.mark.parametrize(
        "kind, route",
        [
            *itertools.product(
                ["dense", "nested", "nested_other_dim", "nested_and_tensor"],
                ["load", "archive", "refresh"],
            ),
            *itertools.product(["other_dim", "tensorclass"], ["load", "archive"]),
        ],
    )
    def test_raises_before_a_write(self, kind, route, tmp_path):
        # #4128: td kept its values, and saved them over the stack
        td = TensorDict(a=torch.zeros(2, 3), batch_size=[2, 3])
        saved = _stack_4128()
        path = tmp_path / "td"
        if kind == "nested":
            td = TensorDict(n=td, a=torch.zeros(2, 3), batch_size=[2])
        elif kind == "nested_other_dim":
            n = LazyStackedTensorDict(*td.unbind(1), stack_dim=1)
            td = TensorDict(a=n, batch_size=[2])
            ones = TensorDict(a=torch.ones(3), batch_size=[3])
            saved = LazyStackedTensorDict(*[TensorDict(a=ones) for _ in range(2)])
        elif kind == "nested_and_tensor":
            td = TensorDict(n=LazyStackedTensorDict(*td.unbind(0)), batch_size=[2])
            saved["n"] = _stack_4128()
        elif kind == "other_dim":
            td = LazyStackedTensorDict(*td.unbind(1), stack_dim=1)
            path = tmp_path / "other"  # the files of td have the same names
        elif kind == "tensorclass":
            td = _TC4128(a=torch.zeros(2, 3), batch_size=[2])
            saved = _TC4128._from_tensordict(saved)
        td.memmap_(tmp_path / "td")
        if route == "archive":
            path = tmp_path / "saved.tdz"
        saved.save(path)
        files = self._files(tmp_path)
        error = ValueError if kind == "tensorclass" else RuntimeError
        with pytest.raises(error, match="saved .* in"):
            if route == "refresh":
                td.memmap_refresh_()
            else:
                td.load_memmap_(path)
        assert self._files(tmp_path) == files
        assert (TensorDict.load_memmap(path) == 1).all()
        if kind != "nested_and_tensor":
            assert (td == 0).all()

    @pytest.mark.parametrize("archive", [False, True])
    @pytest.mark.parametrize("kind", ["same_dim", "tensorclass", "stack_of_stacks"])
    def test_same_dim_loads(self, kind, archive, tmp_path):
        # This worked before #4128
        path = tmp_path / ("td.tdz" if archive else "td")
        saved, td = _stack_4128(), _stack_4128(value=0.0)
        if kind == "tensorclass":
            saved, td = map(_TC4128._from_tensordict, (saved, td))
        elif kind == "stack_of_stacks":
            saved, td = (LazyStackedTensorDict(x, x.clone()) for x in (saved, td))
        saved.save(path)
        assert td.load_memmap_(path) is td
        assert (td == 1).all()
        if kind == "tensorclass":
            td = _stack_4128(value=0.0)
            td.load_memmap_(path)
            assert (td == 1).all()

    @pytest.mark.parametrize(
        "saved, td",
        [
            (lambda: NonTensorStack("a", "b"), lambda: NonTensorStack("b", "a")),
            (lambda: NonTensorStack("a", "b"), lambda: _stack_4128()),
            (_stack_4128, lambda: NonTensorStack("a", "b")),
            (lambda: _stack_4128(_TC4128), lambda: _stack_4128(_OtherTC4128)),
            (
                lambda: LazyStackedTensorDict(_stack_4128(), _stack_4128()),
                lambda: LazyStackedTensorDict(*[_stack_4128().contiguous()] * 2),
            ),
        ],
        ids=["order", "non_tensor", "tensors", "class", "members"],
    )
    def test_raises_if_members_do_not_fit(self, saved, td, tmp_path):
        # #4128: these returned, and td kept its values
        saved().memmap(tmp_path)
        with pytest.raises(RuntimeError, match="can't be loaded in place"):
            td().load_memmap_(tmp_path)

    @pytest.mark.parametrize("saved", [NonTensorStack("a", "b"), NonTensorData("a")])
    def test_refresh_keeps_non_tensor_data(self, saved, tmp_path):
        # #4128: td was saved over it
        td = TensorDict(a=torch.zeros(2), batch_size=[2]).memmap(tmp_path)
        saved.memmap(tmp_path)
        with pytest.raises(RuntimeError, match="can't be loaded in place"):
            td.memmap_refresh_()
        assert TensorDict.load_memmap(tmp_path).tolist() == saved.tolist()

    @pytest.mark.parametrize("route", ["load_memmap", "memmap_refresh_"])
    def test_tensorclass_entry(self, route, tmp_path):
        # #4128: td["n"] kept its values, and was saved over the stack
        td = TensorDict(n=_TC4128(a=torch.zeros(2, 3), batch_size=[2]), batch_size=[2])
        if route == "memmap_refresh_":
            td.memmap_(tmp_path)
        saved = _TC4128._from_tensordict(_stack_4128())
        TensorDict(n=saved, batch_size=[2]).memmap(tmp_path)
        if route == "memmap_refresh_":
            td.memmap_refresh_()
        else:
            assert TensorDict.load_memmap(tmp_path, out=td) is td
        for x in (td, TensorDict.load_memmap(tmp_path)):
            assert type(x["n"]) is _TC4128
            assert (x["n"].a == 1).all()

    def test_tensorclass_out(self, tmp_path):
        # #4128: load_memmap returned out with its old values
        _TC4128._from_tensordict(_stack_4128()).memmap(tmp_path)
        out = _TC4128(a=torch.zeros(2, 3), batch_size=[2])
        assert (TensorDict.load_memmap(tmp_path, out=out).a == 1).all()
        # if the data arrives in out, it still returns out
        out = _TC4128._from_tensordict(_stack_4128(value=0.0))
        assert TensorDict.load_memmap(tmp_path, out=out) is out
        assert (out.a == 1).all()

    @pytest.mark.parametrize(
        "make",
        [
            lambda: "x",
            lambda: float("nan"),
            lambda: (3, 4),
            lambda: {"k": torch.arange(2).numpy()},
        ],
        ids=["str", "nan", "tuple", "dict_of_array"],
    )
    def test_loads_beside_non_tensor_data(self, make, tmp_path):
        # One value for all rows of td is saved once per row, and it may not equal
        # its saved copy: this worked before #4128
        rows = [
            TensorDict(n=x, s=NonTensorData(make())) for x in _stack_4128().tensordicts
        ]
        LazyStackedTensorDict(*rows).memmap(tmp_path)
        s = NonTensorData(make(), batch_size=[2])
        td = TensorDict(n=_stack_4128(value=0.0), s=s, batch_size=[2])
        td.load_memmap_(tmp_path, allow_pickle=True)
        assert (td["n", "a"] == 1).all()

    def test_loads_beside_tensor_without_elements(self, tmp_path):
        # This worked before #4128
        rows = [TensorDict(n=x, e=torch.zeros(0)) for x in _stack_4128().tensordicts]
        LazyStackedTensorDict(*rows).memmap(tmp_path)
        e = torch.zeros(2, 0)
        td = TensorDict(n=_stack_4128(value=0.0), e=e, batch_size=[2])
        td.load_memmap_(tmp_path)
        assert (td["n", "a"] == 1).all()

    @pytest.mark.parametrize(
        "old, new",
        [
            ("old", "new"),
            ("old", torch.arange(2).numpy()),
            (torch.arange(2).numpy(), "new"),
        ],
        ids=["str_str", "str_array", "array_str"],
    )
    def test_raises_beside_other_value(self, old, new, tmp_path):
        # #4128: td["s"] kept its old value, without an error
        new = NonTensorData(new)
        rows = [TensorDict(n=x, s=new) for x in _stack_4128().tensordicts]
        LazyStackedTensorDict(*rows).memmap(tmp_path)
        s = NonTensorData(old, batch_size=[2])
        td = TensorDict(n=_stack_4128(value=0.0), s=s, batch_size=[2])
        with pytest.raises(RuntimeError, match="can't be loaded in place"):
            td.load_memmap_(tmp_path, allow_pickle=True)

    def test_h5_members(self, tmp_path):
        # #4128: with an entry that td lacks, the load only arrives in part
        pytest.importorskip("h5py")
        rows = [TensorDict(n=x) for x in _stack_4128().tensordicts]
        LazyStackedTensorDict(*rows).memmap(tmp_path / "right")
        rows = [TensorDict(n=x, t=torch.ones(())) for x in _stack_4128().tensordicts]
        LazyStackedTensorDict(*rows).memmap(tmp_path / "more")
        h5 = [
            x.to_h5(tmp_path / f"{i}.h5")
            for i, x in enumerate(_stack_4128(value=0.0).tensordicts)
        ]
        td = TensorDict(n=LazyStackedTensorDict(*h5), batch_size=[2])
        td.load_memmap_(tmp_path / "right")
        assert (td["n", "a"] == 1).all()
        with pytest.raises(RuntimeError, match="can't be loaded in place"):
            td.load_memmap_(tmp_path / "more")
        for x in h5:
            x.close()

    @pytest.mark.parametrize("h5", [False, True])
    def test_keeps_other_entries(self, h5, tmp_path):
        # All that was saved arrives in td, which has more: this returned before
        # #4128 too. An h5 file keeps such an entry with a dense save as well
        rows = [TensorDict(n=x) for x in _stack_4128().tensordicts]
        LazyStackedTensorDict(*rows).memmap(tmp_path / "saved")
        members = _stack_4128(value=0.0).tensordicts
        if h5:
            pytest.importorskip("h5py")
            for x in members:
                x["b"] = torch.zeros(3)
            members = [x.to_h5(tmp_path / f"{i}.h5") for i, x in enumerate(members)]
        n = LazyStackedTensorDict(*members)
        td = TensorDict(n=n, other=torch.zeros(2), batch_size=[2])
        td.load_memmap_(tmp_path / "saved")
        assert (td["n", "a"] == 1).all()
        assert (td["other"] == 0).all()
        for x in members if h5 else ():
            x.close()

    @pytest.mark.parametrize("kind", ["entry", "nested_entry", "stack_of_stacks"])
    def test_loads_into_stacks_in_td(self, kind, tmp_path):
        # The rows of td are tensordicts in it: this worked before #4128
        def make(value):
            if kind == "stack_of_stacks":
                stacks = [_stack_4128(value=value) for _ in range(3)]
                return LazyStackedTensorDict(*stacks, stack_dim=1)
            td = TensorDict(n=_stack_4128(value=value), batch_size=[2])
            return td if kind == "entry" else TensorDict(m=td, batch_size=[2])

        rows = [row.to_tensordict() for row in make(1.0).unbind(0)]
        LazyStackedTensorDict(*rows).memmap(tmp_path)
        td = make(0.0)
        td.load_memmap_(tmp_path)
        assert (td == 1).all()

    @pytest.mark.parametrize("sizes", [(3, 3), (3, 4)])
    def test_nested_stack_loads(self, sizes, tmp_path):
        # An entry of td is replaced by the saved stack: this worked before #4128
        path = tmp_path / "td"
        td = TensorDict(n=TensorDict(a=torch.zeros(2, 3)), batch_size=[2]).memmap(path)
        members = [TensorDict(a=torch.ones(n)) for n in sizes]
        TensorDict(n=LazyStackedTensorDict(*members), batch_size=[2]).memmap(path)
        td.memmap_refresh_()
        assert [x["a"].tolist() for x in td["n"].tensordicts] == [
            [1.0] * n for n in sizes
        ]


@tensorclass
class _TC4171:
    a: torch.Tensor
    info: list


class _State4171(TypedTensorDict):
    a: torch.Tensor
    b: torch.Tensor


class TestThreadedSaveError:
    """#4171: a save with num_threads that failed or was killed loaded without the data that it had not written."""

    # The file that cannot be written, for each top-level kind
    FILES = {
        "dense": "b.memmap",
        "nested": "n/b.memmap",
        "nested lazy": "n/1/b.memmap",
        "tensorclass": "_tensordict/a.memmap",
        "tensorclass field": "other.pickle",
        "typed": "b.memmap",
        "params": "b.memmap",
    }

    @staticmethod
    def _td(kind):
        td = TensorDict(a=torch.ones(2, 3), b=torch.ones(2), batch_size=[2])
        if kind == "nested":
            return TensorDict(n=td, c=torch.ones(3))
        if kind == "nested lazy":
            return TensorDict(n=LazyStackedTensorDict(td, td.clone()), c=torch.ones(3))
        if kind.startswith("tensorclass"):
            return _TC4171(a=torch.ones(3), info={1})
        if kind == "typed":
            return _State4171(a=td["a"], b=td["b"], batch_size=[2])
        if kind == "params":
            return TensorDictParams(td)
        return td

    @pytest.mark.parametrize("method", ["memmap", "memmap_", "memmap_like"])
    @pytest.mark.parametrize("kind", list(FILES))
    def test_new_directory(self, tmp_path, kind, method):
        td = self._td(kind)
        # a directory in the place of the file makes the write fail
        blocker = tmp_path / self.FILES[kind]
        blocker.mkdir(parents=True)
        with pytest.raises((OSError, RuntimeError)):
            getattr(td, method)(tmp_path, num_threads=2)
        blocker.rmdir()
        with pytest.raises(FileNotFoundError):
            TensorDict.load_memmap(tmp_path, allow_pickle=True)
        if method == "memmap":
            # the next save into the directory works
            td.memmap(tmp_path, num_threads=2)
            assert (TensorDict.load_memmap(tmp_path, allow_pickle=True) == td).all()

    @pytest.mark.parametrize("method", ["memmap", "memmap_like"])
    def test_load_in_post_init(self, tmp_path, method):
        # the save builds its result after the threads have written the tensors
        loaded = []

        @tensorclass
        class Data:
            a: torch.Tensor
            f: Any = None

            def __post_init__(self):
                if self.is_memmap():
                    path = self._tensordict.saved_path
                    loaded.append(TensorDict.load_memmap(path)["a"].shape)

        data = Data(a=torch.ones(3), batch_size=[])
        getattr(data, method)(tmp_path / "new", num_threads=2)
        assert loaded == [(3,)]
        # the error of the save comes first, not that of a load without its files
        data.f = lambda: None
        with pytest.raises(Exception, match="Can't .* local object"):
            getattr(data, method)(tmp_path / "fails", num_threads=2)
        assert loaded == [(3,)]

    def test_new_root_over_older_nested_save(self, tmp_path):
        TensorDict(a=torch.zeros(3)).memmap(tmp_path / "n")
        (tmp_path / "n" / "b.memmap").mkdir()
        with pytest.raises((OSError, RuntimeError)):
            self._td("nested").memmap(tmp_path, num_threads=2)
        with pytest.raises(FileNotFoundError):
            TensorDict.load_memmap(tmp_path)

    def test_older_save(self, tmp_path):
        # Over an older save, meta.json describes the new files, as before: with
        # the older one, "c" would load with wrong values instead of an error.
        TensorDict(n=TensorDict(b=torch.zeros(1)), c=torch.zeros(3)).memmap(tmp_path)
        (tmp_path / "n" / "b.memmap").unlink()
        (tmp_path / "n" / "b.memmap").mkdir()
        td = TensorDict(n=TensorDict(b=torch.ones(1)), c=torch.ones(3).double())
        with pytest.raises((OSError, RuntimeError)):
            td.memmap(tmp_path, num_threads=2)
        with pytest.raises((OSError, RuntimeError), match="b.memmap"):
            TensorDict.load_memmap(tmp_path)

    @pytest.fixture
    def slow_b(self, monkeypatch):
        """Events: the file of the tensor "b" exists, and its copy may end."""
        opened, finish = threading.Event(), threading.Event()
        populate = td_module._populate_memmap

        def slow(*, key, **kwargs):
            tensor = populate(key=key, **kwargs)
            if key == "b":
                opened.set()
                assert finish.wait(TIMEOUT)
            return tensor

        monkeypatch.setattr(td_module, "_populate_memmap", slow)
        yield opened, finish
        finish.set()

    def test_tensorclass_without_path_returns_early(self, slow_b):
        # a save without a path doesn't wait at a tensorclass for the other jobs
        opened, finish = slow_b
        td = TensorDict(b=torch.ones(3), tc=_TC4171(a=torch.ones(3), info=[1]))
        future = td.memmap(num_threads=2, return_early=True)
        assert not all(job.done() for job in future.futures)
        finish.set()
        assert (future.result()["b"] == 1).all()

    @pytest.mark.parametrize("kind", ["nested", "tensorclass"])
    def test_unfinished_save(self, tmp_path, slow_b, kind):
        # what a killed save leaves does not load
        opened, finish = slow_b
        td = self._td("nested")
        if kind == "tensorclass":
            td = _TC4171(a=td, info=[1])
        thread = threading.Thread(
            target=td.memmap, args=(tmp_path,), kwargs={"num_threads": 2}
        )
        thread.start()
        assert opened.wait(TIMEOUT)
        # time for the other thread of the pool to write all that it can
        thread.join(0.3)
        assert thread.is_alive()
        with pytest.raises(FileNotFoundError):
            TensorDict.load_memmap(tmp_path)
        finish.set()
        thread.join(TIMEOUT)
        assert (TensorDict.load_memmap(tmp_path) == td).all()

    @staticmethod
    def _assert_completes(path, td):
        """The threads complete the save at ``path`` after an interrupt."""
        deadline = time.monotonic() + TIMEOUT
        while True:
            # a thread can still have to write other files, or a part of one
            with contextlib.suppress(OSError, RuntimeError, ValueError):
                loaded = TensorDict.load_memmap(path)
                same_keys = set(loaded.keys(True, True)) == set(td.keys(True, True))
                if same_keys and (loaded == td).all():
                    return
            assert time.monotonic() < deadline
            time.sleep(0.01)

    @staticmethod
    def _interrupt(monkeypatch, opened, error=KeyboardInterrupt):
        """Raises ``error`` in the next wait for the threads, once "b" is being written."""
        real_wait = concurrent.futures.wait

        def interrupt(*args, **kwargs):
            monkeypatch.setattr(concurrent.futures, "wait", real_wait)
            assert opened.wait(TIMEOUT)
            raise error

        monkeypatch.setattr(concurrent.futures, "wait", interrupt)

    @pytest.mark.parametrize("error", [KeyboardInterrupt, TimeoutError])
    @pytest.mark.parametrize("kind", ["nested", "tensorclass"])
    def test_interrupted_wait(self, tmp_path, monkeypatch, slow_b, kind, error):
        # Ctrl+C, or a signal handler that raises, while the call waits
        opened, finish = slow_b
        td = self._td("nested")
        if kind == "tensorclass":
            td = _TC4171(a=td, info=[1])
            # memmap() waits for the threads again after an Exception
            threading.Timer(0.2, finish.set).start()
        self._interrupt(monkeypatch, opened, error)
        with pytest.raises(error):
            td.memmap(tmp_path, num_threads=2)
        finish.set()
        self._assert_completes(tmp_path, td)

    def test_interrupted_wait_with_waiting_tensors(self, tmp_path, monkeypatch):
        # A time limit can kill the program after the signal: the metadata must
        # not be there before the tensors that the threads have not started.
        finish, waiting = threading.Event(), threading.Event()
        waiting.set()
        executor = _get_shared_executor(2)
        try:
            for _ in range(2):
                executor.submit(finish.wait, TIMEOUT)
            self._interrupt(monkeypatch, waiting)
            td = self._td("nested")
            with pytest.raises(KeyboardInterrupt):
                td.memmap(tmp_path, num_threads=2)
            with pytest.raises(FileNotFoundError):
                TensorDict.load_memmap(tmp_path)
        finally:
            finish.set()
        self._assert_completes(tmp_path, td)

    @pytest.mark.parametrize("num_threads", [0, 4])
    def test_save_after_interrupted_save(
        self, tmp_path, monkeypatch, slow_b, num_threads
    ):
        # nothing of the interrupted save replaces the metadata of the next one
        opened, finish = slow_b
        self._interrupt(monkeypatch, opened)
        with pytest.raises(KeyboardInterrupt):
            TensorDict(b=torch.ones(3)).memmap(tmp_path, num_threads=2)
        # the threads take their tasks in order: once this one has ended, the
        # metadata of the first save is written
        executor = _get_shared_executor(2)
        executor.submit(int).result()
        td = TensorDict(a=torch.full((3,), 2), c=torch.ones(3))
        td.memmap(tmp_path, num_threads=num_threads)
        finish.set()
        # these end after the first save
        tasks = [executor.submit(time.sleep, 0.05) for _ in range(4)]
        concurrent.futures.wait(tasks)
        loaded = TensorDict.load_memmap(tmp_path)
        assert loaded.keys() == td.keys()
        assert (loaded == td).all()

    @pytest.mark.parametrize("error", [KeyboardInterrupt, OSError])
    def test_metadata_error(self, tmp_path, monkeypatch, error):
        # an interrupt, and an error that stays, in the write of the last file
        td = self._td("nested")
        save_metadata, calls = td_memmap._save_metadata, []

        def fail(*args, **kwargs):
            calls.append(args)
            if error is OSError or len(calls) == 1:
                (tmp_path / "meta.json").write_text("{")
                raise error("no write")
            save_metadata(*args, **kwargs)

        monkeypatch.setattr(td_memmap, "_save_metadata", fail)
        with pytest.raises(error, match="no write"):
            td.memmap(tmp_path, num_threads=2)
        if error is OSError:
            with pytest.raises(json.JSONDecodeError):
                TensorDict.load_memmap(tmp_path)
        else:
            self._assert_completes(tmp_path, td)

    @pytest.mark.parametrize("kind", ["nested", "tensorclass"])
    def test_change_directory(self, tmp_path, monkeypatch, kind):
        # another thread can change the working directory during the call
        real_wait = concurrent.futures.wait

        def wait(*args, **kwargs):
            done = real_wait(*args, **kwargs)
            monkeypatch.chdir(tmp_path / "other")
            return done

        (tmp_path / "other").mkdir()
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(concurrent.futures, "wait", wait)
        td = self._td(kind)
        td.memmap("td", num_threads=2)
        loaded = TensorDict.load_memmap(tmp_path / "td", allow_pickle=True)
        assert type(loaded) is type(td)
        assert loaded.keys() == td.keys()

    @pytest.mark.parametrize(
        "before", [None, b"x", b"x" * 10**5], ids=["new", "shorter", "longer"]
    )
    def test_metadata_in_place(self, tmp_path, monkeypatch, before):
        # Another process that saves the same data can be reading the file: it
        # is written over, and not emptied first.
        td = self._td("nested").memmap(tmp_path / "expected")
        path = tmp_path / "td" / "meta.json"
        seen = []

        def json_dumps(*args, **kwargs):
            seen.append(path.read_bytes() if path.exists() else None)
            return real_dumps(*args, **kwargs)

        path.parent.mkdir()
        if before is not None:
            path.write_bytes(before)
        real_dumps = json.dumps
        monkeypatch.setattr(json, "dumps", json_dumps)
        metadata = json.loads((tmp_path / "expected" / "meta.json").read_bytes())
        td_memmap._save_metadata(td, path.parent, metadata, in_place=True)
        assert seen == [before or b""]
        assert path.read_bytes() == (tmp_path / "expected" / "meta.json").read_bytes()

    def test_daemon_thread(self, tmp_path):
        # Python ends a daemon thread at the end of a program, but not the pool
        code = """if True:
            import concurrent.futures, sys, threading, time
            if sys.platform != "win32":
                import resource

                # The end of this program can abort (a daemon thread killed in
                # torch's C++ code): it must not spend its time on a core dump
                resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            if sys.platform == "linux":
                import ctypes

                # PR_SET_DUMPABLE: no core dump, also through a core_pattern pipe
                ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)
            import torch
            from tensordict import _td, TensorDict

            populate, wait = _td._populate_memmap, concurrent.futures.wait
            waiting = threading.Event()

            def slow(**kwargs):
                time.sleep(0.5)
                return populate(**kwargs)

            def signal_wait(futures):
                waiting.set()
                return wait(futures)

            _td._populate_memmap = slow
            concurrent.futures.wait = signal_wait
            td = TensorDict(a=torch.ones(3), b=torch.ones(3))
            kwargs = {"num_threads": 2}
            threading.Thread(
                target=td.memmap, args=sys.argv[1:], kwargs=kwargs, daemon=True
            ).start()
            waiting.wait()
        """
        path = str(tmp_path / "td")
        # no check of the exit code: the end of a program with a daemon thread in
        # torch can abort, after the threads of the pool are done
        subprocess.run([sys.executable, "-c", code, path], timeout=TIMEOUT)
        loaded = TensorDict.load_memmap(path)
        assert (loaded == TensorDict(a=torch.ones(3), b=torch.ones(3))).all()


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
