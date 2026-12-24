# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import copy
import pickle
import subprocess
import sys
import warnings

import pytest
import tensordict
import tensordict.nn.functional_modules
import torch
from _utils_internal import expand_list, get_available_devices, TestTensorDictsBase
from functorch import (
    make_functional_with_buffers as functorch_make_functional_with_buffers,
)
from tensordict import (
    assert_close,
    LazyStackedTensorDict,
    NonTensorData,
    NonTensorStack,
    tensorclass,
    TensorDict,
)
from tensordict.nn import (
    CompositeDistribution,
    set_composite_lp_aggregate,
    TensorDictModule,
    TensorDictSequential,
)
from tensordict.utils import is_non_tensor
from torch import nn, vmap
from torch.utils._pytree import (
    MappingKey,
    SequenceKey,
    tree_flatten,
    tree_flatten_with_path,
    tree_map,
    tree_structure,
    tree_unflatten,
)

# TensorDict methods that call torch._foreach_*, applied to one sample of a
# tensordict with batch_size [4].
VMAP_TD_OPS = {
    "mul": lambda t: t * 2,
    "add": lambda t: t + t,
    "rsub": lambda t: 1 - t,
    "rsub_alpha": lambda t: t.rsub(t.exp(), alpha=2),
    "rsub_scalar_alpha": lambda t: t.rsub(1.0, alpha=2),
    "neg": lambda t: -t,
    "exp": lambda t: t.exp(),
    "maximum": lambda t: t.maximum(t.exp()),
    "maximum_scalar": lambda t: t.maximum(0.0),
    "clamp_min": lambda t: t.clamp_min(0.0),
    "clamp_max": lambda t: t.clamp_max(0.0),
    "clamp_min_": lambda t: t.clone().clamp_min_(0.0),
    "clamp_max_": lambda t: t.clone().clamp_max_(0.0),
    "lerp": lambda t: t.lerp(t.exp(), 0.5),
    "addcmul": lambda t: t.addcmul(t, t, value=2),
    "norm": lambda t: t.norm(),
    "add_": lambda t: t.clone().add_(1),
    "mul_": lambda t: t.clone().mul_(t),
    "exp_": lambda t: t.clone().exp_(),
    "minimum_scalar_": lambda t: t.clone().minimum_(0.0),
    "update_": lambda t: t.clone().update_(t * 2),
    "clone_with_device": lambda t: t.to("cpu").clone(),
}


class TestVmap:
    @pytest.mark.parametrize(
        "moduletype,batch_params",
        [
            ["linear", False],
            ["bn1", True],
            ["linear", True],
        ],
    )
    def test_vmap_tdmodule_functorch(self, moduletype, batch_params):
        if moduletype == "linear":
            module = nn.Linear(3, 4)
        elif moduletype == "bn1":
            module = nn.BatchNorm1d(3)
        else:
            raise NotImplementedError
        if moduletype == "linear":
            tdmodule = TensorDictModule(module, in_keys=["x"], out_keys=["y"])
            tdmodule, params, buffers = functorch_make_functional_with_buffers(tdmodule)
            x = torch.randn(10, 1, 3)
            td = TensorDict({"x": x}, [10])
            if batch_params:
                params = expand_list(params, 10)
                buffers = expand_list(buffers, 10)
                td = vmap(tdmodule, (0, 0, 0))(params, buffers, td)
            else:
                td = vmap(tdmodule, (None, None, 0))(params, buffers, td)
            y = td["y"]
            assert y.shape == torch.Size([10, 1, 4])
        elif moduletype == "bn1":
            tdmodule = TensorDictModule(module, in_keys=["x"], out_keys=["y"])
            tdmodule, params, buffers = functorch_make_functional_with_buffers(tdmodule)
            x = torch.randn(10, 2, 3)
            td = TensorDict({"x": x}, [10])
            if batch_params:
                params = expand_list(params, 10)
                buffers = expand_list(buffers, 10)
                td = vmap(tdmodule, (0, 0, 0))(params, buffers, td)
            else:
                raise NotImplementedError
            y = td["y"]
            assert y.shape == torch.Size([10, 2, 3])

    @pytest.mark.parametrize(
        "moduletype,batch_params",
        [
            ["linear", False],
            ["bn1", True],
            ["linear", True],
        ],
    )
    def test_vmap_tdsequence_functorch(self, moduletype, batch_params):
        if moduletype == "linear":
            module1 = nn.Linear(3, 4)
            module2 = nn.Linear(4, 5)
        elif moduletype == "bn1":
            module1 = nn.BatchNorm1d(3)
            module2 = nn.BatchNorm1d(3)
        else:
            raise NotImplementedError
        if moduletype == "linear":
            tdmodule1 = TensorDictModule(module1, in_keys=["x"], out_keys=["y"])
            tdmodule2 = TensorDictModule(module2, in_keys=["y"], out_keys=["z"])
            tdmodule = TensorDictSequential(tdmodule1, tdmodule2)
            tdmodule, params, buffers = functorch_make_functional_with_buffers(tdmodule)
            x = torch.randn(10, 1, 3)
            td = TensorDict({"x": x}, [10])
            if batch_params:
                params = expand_list(params, 10)
                buffers = expand_list(buffers, 10)
                td = vmap(tdmodule, (0, 0, 0))(params, buffers, td)
            else:
                td = vmap(tdmodule, (None, None, 0))(params, buffers, td)
            z = td["z"]
            assert z.shape == torch.Size([10, 1, 5])
        elif moduletype == "bn1":
            tdmodule1 = TensorDictModule(module1, in_keys=["x"], out_keys=["y"])
            tdmodule2 = TensorDictModule(module2, in_keys=["y"], out_keys=["z"])
            tdmodule = TensorDictSequential(tdmodule1, tdmodule2)
            tdmodule, params, buffers = functorch_make_functional_with_buffers(tdmodule)
            x = torch.randn(10, 2, 3)
            td = TensorDict({"x": x}, [10])
            if batch_params:
                params = expand_list(params, 10)
                buffers = expand_list(buffers, 10)
                td = vmap(tdmodule, (0, 0, 0))(params, buffers, td)
            else:
                raise NotImplementedError
            z = td["z"]
            assert z.shape == torch.Size([10, 2, 3])

    def test_vmap_names(self):
        def fun(a, b):
            b["c"] = a["a"] + b["b"]
            return b

        a = TensorDict({"a": torch.randn(3, 4)}, [3])
        b = TensorDict({"b": torch.randn(3, 5, 4)}, [3, 5])

        a.names = ["0"]
        b.names = ["A", "B"]

        c = vmap(fun, (None, 1))(a, b)
        assert c.names == [None, "A"]

        a = TensorDict({"a": torch.randn(5, 4)}, [5])
        b = TensorDict({"b": torch.randn(3, 5, 4)}, [3, 5])

        a.names = ["0"]
        b.names = ["A", "B"]

        c = vmap(fun, (None, 0))(a, b)
        assert c.names == [None, "B"]

    @pytest.mark.parametrize("out_dim", [0, 1])
    @pytest.mark.parametrize("in_dim", [0, 1])
    @pytest.mark.parametrize("stack_dim", [0, 1])
    @pytest.mark.parametrize("lock_x", [False, True])
    @pytest.mark.parametrize("lock_y", [False, True])
    @pytest.mark.parametrize("key", ["a", ("a", "b")])
    def test_vmap_write_lazystack(
        self, in_dim, out_dim, stack_dim, lock_x, lock_y, key
    ):
        def func(x, y):
            return x.set(key, y.get(key) + x.get(key))

        fun = vmap(
            func,
            (in_dim, in_dim),
            (out_dim,),
        )
        td0 = TensorDict({key: [1.0]}, [1])
        td1 = TensorDict({key: [2.0]}, [1])
        x = LazyStackedTensorDict.lazy_stack([td0, td0.clone()], stack_dim)
        y = LazyStackedTensorDict.lazy_stack([td1, td1.clone()], stack_dim)
        if lock_x:
            x.lock_()
        if lock_y:
            y.lock_()
        if lock_x:
            with pytest.raises(RuntimeError, match="Cannot modify"):
                fun(x, y)
            return
        else:
            out = fun(x, y)
        assert (out[key] == 3).all()
        assert isinstance(out, LazyStackedTensorDict)
        if out_dim == 0:
            assert out.shape[out_dim] == x.shape[in_dim]
        else:
            assert out.shape[out_dim] == x.shape[in_dim]

    @staticmethod
    def _lazy_rows(n=2):
        return LazyStackedTensorDict.lazy_stack(
            [TensorDict({"x": torch.arange(3.0) + 10 * i}) for i in range(n)]
        )

    @pytest.mark.parametrize(
        "fn",
        [
            lambda td: td.copy(),
            lambda td: td * 2,
            lambda td: td.clone().apply(lambda x: x + 1),
            TensorDictSequential(
                TensorDictModule(lambda x: x * 2, in_keys=["x"], out_keys=["h"]),
                inplace="empty",
            ),
        ],
        ids=["copy", "mul", "clone_apply", "seq_inplace_empty"],
    )
    def test_vmap_lazy_stack_whole_batch_raises(self, fn):
        # #3594, #3621: a stack built from the members of the lazy stack that
        # vmap runs over holds the whole batch in each row; vmap raises for it
        # instead of returning batch size (2, 2)
        td = self._lazy_rows()
        with pytest.raises(RuntimeError, match="whole batch in each row"):
            vmap(fn)(td)
        # the input is left as it was
        assert (td.get("x") == self._lazy_rows().get("x")).all()
        assert list(td.keys()) == ["x"]

    def test_vmap_lazy_stack_with_shadowed_values_raises(self):
        @tensorclass(shadow=True)
        class Row:
            values: torch.Tensor

        td = LazyStackedTensorDict(
            *(
                TensorDict(
                    row=Row(values=torch.ones(2, 3), batch_size=[2]), batch_size=[2]
                )
                for _ in range(2)
            )
        )
        with pytest.raises(RuntimeError, match="whole batch in each row"):
            vmap(lambda td: td.clone())(td)

    def test_vmap_lazy_stack_unchanged(self):
        # #3594, #3621: the calls that vmap gets right over a lazy stack, or
        # whose stack does not come from the vmapped stack's own methods, keep
        # their result
        x = self._lazy_rows().get("x")
        double = TensorDictModule(lambda x: x * 2, in_keys=["x"], out_keys=["h"])

        # a constant stack is broadcast, as vmap does with any constant
        const = self._lazy_rows()
        out = vmap(lambda td: const)(self._lazy_rows())
        assert isinstance(out, LazyStackedTensorDict)
        assert out.batch_size == (2, 2)
        assert (out.get("x") == x.expand(2, 2, 3)).all()
        # the members restacked by hand are a constant too
        out = vmap(lambda td: LazyStackedTensorDict.lazy_stack(td.tensordicts))(
            self._lazy_rows()
        )
        assert out.batch_size == (2, 2)
        assert (out.get("x") == x.expand(2, 2, 3)).all()

        # get and set
        out = vmap(lambda td: td.set("h", td.get("x") * 2))(self._lazy_rows())
        assert isinstance(out, LazyStackedTensorDict)
        assert out.batch_size == (2,)
        assert (out.get("h") == x * 2).all()
        assert (vmap(lambda td: td.get("x") * 2)(self._lazy_rows()) == x * 2).all()

        # modules
        for module in (double, TensorDictSequential(double)):
            out = vmap(module)(self._lazy_rows())
            assert isinstance(out, LazyStackedTensorDict)
            assert out.batch_size == (2,)
            assert (out.get("h") == x * 2).all()

        # in-place calls write the input
        for fn in (lambda td: td.mul_(2), lambda td: td.apply_(lambda t: t * 2)):
            td = self._lazy_rows()
            out = vmap(fn)(td)
            assert out.batch_size == (2,)
            assert (out.get("x") == x * 2).all()
            assert (td.get("x") == x * 2).all()

        # one member: the whole batch is the row, so vmap does not raise (the
        # shape is not pinned: it keeps an extra dim of 1)
        out = vmap(lambda td: td * 2)(self._lazy_rows(1))
        assert (out.get("x").reshape(1, 3) == x[:1] * 2).all()

    @pytest.mark.parametrize("nested", [False, True])
    def test_vmap_nested_lazy_stack_without_tensors(self, nested):
        # #4096: empty(recurse=True) copies the nested tensordicts that have no
        # tensors, but a copy of a lazy stack under vmap has the batch dim twice
        def info():
            return LazyStackedTensorDict.lazy_stack(
                [TensorDict(s="a"), TensorDict(s="b")]
            )

        def log_prob(td):
            dist = CompositeDistribution(
                TensorDict(a=TensorDict(loc=td["a"], scale=td["a"])),
                distribution_map={"a": torch.distributions.Normal},
            )
            with set_composite_lp_aggregate(False):
                return dist.log_prob(td)

        key = ("k", "info") if nested else "info"
        td = TensorDict(a=torch.ones(2), batch_size=[2])
        td[key] = info()
        for fn in (
            lambda td: td.empty(recurse=True),
            lambda td: td.separates("a", default=None),
            log_prob,
        ):
            out = vmap(fn)(td.copy()).get(key)
            assert isinstance(out, LazyStackedTensorDict)
            assert out.batch_size == (2,)
            assert out["s"] == ["a", "b"]

        # a write into the result
        write = (*key, "x") if nested else (key, "x")
        out = vmap(lambda td: td.empty(recurse=True).set(write, td["a"]))(td.copy())
        assert out.get(key).batch_size == (2,)
        assert (out[write] == 1).all()

    def test_vmap_lazy_stack_kept_copy_unchanged(self):
        # #3594, #3621: a copy made of a stack after the vmap that built it has
        # returned (by a method, deepcopy or pickle) is a constant of a later
        # vmap, which broadcasts it
        kept = []
        vmap(lambda td: (kept.append(td.clone()), td.get("x"))[1])(self._lazy_rows())
        x = self._lazy_rows().get("x")
        for copied, expected in (
            (kept[0].clone(), x),
            (kept[0] * 2, x * 2),
            (copy.deepcopy(kept[0]), x),
            (pickle.loads(pickle.dumps(kept[0])), x),
        ):
            out = vmap(lambda t, copied=copied: copied)(torch.zeros(3))
            assert isinstance(out, LazyStackedTensorDict)
            assert out.batch_size == (3, 2)
            assert (out.get("x") == expected.expand(3, 2, 3)).all()


class TestNativeFunctorch:
    def test_vamp_basic(self):
        class MyModule(torch.nn.Module):
            def forward(self, tensordict):
                a = tensordict["a"]
                return TensorDict(
                    {"a": a}, tensordict.batch_size, device=tensordict.device
                )

        tensordict = TensorDict({"a": torch.randn(3)}, []).expand(4)
        out = vmap(MyModule(), (0,))(tensordict)
        assert out.shape == torch.Size([4])
        assert out["a"].shape == torch.Size([4, 3])

    def test_vamp_composed(self):
        class MyModule(torch.nn.Module):
            def forward(self, tensordict, tensor):
                a = tensordict["a"]
                return (
                    TensorDict(
                        {"a": a}, tensordict.batch_size, device=tensordict.device
                    ),
                    tensor,
                )

        tensor = torch.randn(3)
        tensordict = TensorDict({"a": torch.randn(3, 1)}, [3]).expand(4, 3)
        out = vmap(MyModule(), (0, None))(tensordict, tensor)

        assert out[0].shape == torch.Size([4, 3])
        assert out[1].shape == torch.Size([4, 3])
        assert out[0]["a"].shape == torch.Size([4, 3, 1])

    def test_vamp_composed_flipped(self):
        class MyModule(torch.nn.Module):
            def forward(self, tensordict, tensor):
                a = tensordict["a"]
                return (
                    TensorDict(
                        {"a": a}, tensordict.batch_size, device=tensordict.device
                    ),
                    tensor,
                )

        tensor = torch.randn(3).expand(4, 3)
        tensordict = TensorDict({"a": torch.randn(3, 1)}, [3])
        out = vmap(MyModule(), (None, 0))(tensordict, tensor)

        assert out[0].shape == torch.Size([4, 3])
        assert out[1].shape == torch.Size([4, 3])
        assert out[0]["a"].shape == torch.Size([4, 3, 1])

    @pytest.mark.parametrize("op", sorted(VMAP_TD_OPS))
    def test_vmap_td_ops(self, op):
        # These methods call torch._foreach_*, which has no vmap batching rule
        fn = VMAP_TD_OPS[op]
        td = TensorDict(a=torch.randn(4, 3), b={"c": torch.randn(4, 2)}, batch_size=[4])
        expected = torch.stack([fn(td[i]) for i in range(4)])
        assert_close(vmap(fn)(td), expected)

    def test_vmap_td_inplace_writes_input(self):
        td = TensorDict(a=torch.randn(4, 3), b={"c": torch.randn(4, 2)}, batch_size=[4])
        expected = td * 2
        vmap(lambda t: t.mul_(2))(td)
        assert_close(td, expected)

    @pytest.mark.parametrize("name", ["clamp_min_", "clamp_max_"])
    def test_vmap_td_clamp_inplace_error(self, name):
        # Writing a batched value into a closed-over td raises, as for a tensor
        td = TensorDict(a=-torch.ones(4, 3), batch_size=[4])
        with pytest.raises(RuntimeError, match="inplace arithmetic"):
            vmap(lambda x: getattr(td, name)(x))(torch.zeros(2, 4, 3))

    @pytest.mark.parametrize(
        "name", ["maximum_", "minimum_", "clamp_min_", "clamp_max_"]
    )
    def test_vmap_td_inplace_tensor_from_the_right(self, name):
        # Under vmap, each leaf meets the tensor as torch broadcasts it, from
        # the right, one leaf at a time
        td = TensorDict(a=torch.randn(2, 4, 3), batch_size=[2, 4])
        other = torch.randn(2, 4, 3)
        torch_op = {"maximum_": torch.maximum, "minimum_": torch.minimum}.get(
            name, getattr(torch, name[:-1])
        )
        expected = td.apply(lambda x: torch_op(x, other))
        vmap(lambda t, x: getattr(t, name)(x))(td, other)
        assert_close(td, expected)

    @pytest.mark.parametrize("op", ["lerp", "addcmul", "addcdiv"])
    def test_vmap_td_and_tensor_operands(self, op):
        # A tensordict operand next to a batch-shaped tensor, under vmap
        td = TensorDict(a=torch.randn(2, 4, 3), batch_size=[2, 4])
        other = td.apply(lambda x: torch.rand_like(x) + 1)
        weight = torch.rand(2, 4) + 1
        result = vmap(lambda t, o, w: getattr(t, op)(o, w))(td, other, weight)
        expected = torch.stack(
            [getattr(td[i], op)(other[i], weight[i]) for i in range(2)]
        )
        assert_close(result, expected)

    def test_vmap_grad_td(self):
        td = TensorDict(a=torch.randn(4, 3), b={"c": torch.randn(4, 2)}, batch_size=[4])

        def loss(t):
            return (t * 2).exp().sum(reduce=True)

        grads = vmap(torch.func.grad(loss))(td)
        assert_close(grads, (td * 2).exp() * 2)


class TestSetTensor:
    def test_set_tensor_deprecation(self):
        module = nn.Linear(2, 3)
        module.register_buffer("buf", torch.zeros(()))
        weight = nn.Parameter(torch.ones(3, 2))
        with pytest.warns(
            DeprecationWarning,
            match=r"^tensordict\.nn\.functional_modules\.set_tensor\(\) is "
            r"deprecated and will be removed in TensorDict 0\.17\.$",
        ) as record:
            tensordict.nn.functional_modules.set_tensor(module, "weight", weight)
        assert record[0].filename == __file__
        assert module._parameters["weight"] is weight
        buf = torch.ones(())
        with pytest.warns(DeprecationWarning, match="set_tensor"):
            tensordict.nn.functional_modules.set_tensor(module, "buf", buf)
        assert module._buffers["buf"] is buf
        bias = torch.zeros(3)
        with pytest.warns(DeprecationWarning, match="set_tensor"):
            tensordict.nn.functional_modules.set_tensor(module, "bias", bias)
        assert "bias" not in module._parameters
        assert module.__dict__["bias"] is bias

    def test_set_tensor_dict_deprecation(self):
        module = nn.Linear(2, 3)
        module.register_buffer("buf", torch.zeros(()))
        weight = nn.Parameter(torch.ones(3, 2))
        with pytest.warns(
            DeprecationWarning,
            match=r"^tensordict\.nn\.functional_modules\.set_tensor_dict\(\) is "
            r"deprecated and will be removed in TensorDict 0\.17\.$",
        ) as record:
            tensordict.nn.functional_modules.set_tensor_dict(
                module.__dict__, module, "weight", weight
            )
        assert record[0].filename == __file__
        assert module._parameters["weight"] is weight
        buf = torch.ones(())
        with pytest.warns(DeprecationWarning, match="set_tensor_dict"):
            tensordict.nn.functional_modules.set_tensor_dict(
                module.__dict__, module, "buf", buf
            )
        assert module._buffers["buf"] is buf
        bias = torch.zeros(3)
        with pytest.warns(DeprecationWarning, match="set_tensor_dict"):
            tensordict.nn.functional_modules.set_tensor_dict(
                module.__dict__, module, "bias", bias
            )
        assert "bias" not in module._parameters
        assert module.__dict__["bias"] is bias


class TestPyTree(TestTensorDictsBase):
    def test_pytree_map(self):
        td = TensorDict({"a": {"b": {"c": 1}, "d": 1}, "e": 1}, [])
        td = tree_map(lambda x: x + 1, td)
        assert (td == 2).all()

    def test_pytree_map_batch(self):
        td = TensorDict(
            {
                "a": TensorDict(
                    {
                        "b": TensorDict({"c": torch.ones(2, 3, 4)}, [2, 3]),
                        "d": torch.ones(2),
                    },
                    [2],
                ),
                "e": 1,
            },
            [],
        )
        td = tree_map(lambda x: x + 1, td)
        assert (td == 2).all()
        assert td.shape == torch.Size([])
        assert td["a"].shape == torch.Size([2])
        assert td["a", "b"].shape == torch.Size([2, 3])
        assert td["a", "b", "c"].shape == torch.Size([2, 3, 4])

    def test_pytree_vs_apply(self):
        td = TensorDict(
            {
                "a": TensorDict(
                    {
                        "b": TensorDict({"c": torch.ones(2, 3, 4)}, [2, 3]),
                        "d": torch.ones(2),
                    },
                    [2],
                ),
                "e": 1,
            },
            [],
        )
        td_pytree = tree_map(lambda x: x + 1, td)
        td_apply = td.apply(lambda x: x + 1)
        assert (td_apply == td_pytree).all()
        for v1, v2 in zip(td_pytree.values(True), td_apply.values(True)):
            # recursively checks the shape, including for the nested tensordicts
            assert v1.shape == v2.shape

    def test_map_with_path(self):
        def assert_path(path, tensor):
            assert path[0].key == "a"
            assert path[1].key == "b"
            assert path[2].key == "c"
            return tensor

        td = TensorDict({"a": {"b": {"c": [1]}}}, [1])
        torch.utils._pytree.tree_map_with_path(assert_path, td)

    @pytest.mark.parametrize("dest", get_available_devices())
    def test_device_map(self, dest):
        td = TensorDict({"a": {"b": {"c": [1]}, "d": [2]}}, [1], device="cpu")
        td_device = tree_map(lambda x: x.to(dest), td)
        if dest == torch.device("cpu"):
            assert td_device.device == torch.device("cpu")
        else:
            assert td_device.device is None

    def test_shape_map(self):
        td = TensorDict({"a": {"b": {"c": [1]}, "d": [2]}}, [1])
        td_no_shape = tree_map(lambda x: x.squeeze(), td)
        assert td_no_shape.shape == torch.Size([])

    def test_spec_batch_size(self):
        # The batch size is not part of the tree structure, the number of
        # batch dims is. The batch size is kept to rebuild a tensordict without
        # tensors.
        def spec(*batch_size):
            return tree_structure(
                TensorDict(a=torch.zeros(*batch_size, 2), batch_size=batch_size)
            )

        assert spec(4) == spec(6)
        assert spec(4) != spec(4, 2)
        _, spec_with_path = tree_flatten_with_path(
            TensorDict(a=torch.zeros(4, 2), batch_size=[4])
        )
        assert spec_with_path == spec(4)
        td = tree_map(lambda x: x, TensorDict(batch_size=[3]))
        assert td.batch_size == torch.Size([3])

    def test_pytree_map_different_batch_sizes(self):
        # The specs of td4 and td6 are equal; the batch size of the result is
        # read from its tensors.
        td4 = TensorDict(x=torch.zeros(4, 3), batch_size=[4])
        td6 = TensorDict(x=torch.zeros(6, 3), batch_size=[6])
        assert tree_map(lambda a, b: b, td4, td6).batch_size == torch.Size([6])
        out = tree_map(lambda a, b: torch.cat([a, b]), td4, td6)
        assert out.batch_size == torch.Size([10])

    def test_pytree_lazy(self):
        td0 = TensorDict(
            {
                "a": torch.zeros(3),
                "b": torch.zeros(4),
                "c": {"d": 0, "e": "a string!"},
                "f": "another string",
            },
            [],
        )
        td1 = TensorDict(
            {
                "b": torch.zeros(5),
                "c": {"d": 0, "e": "a string!"},
                "f": "another string",
                "a": torch.zeros(3),
            },
            [],
        )
        td = TensorDict.lazy_stack([td0, td1])
        assert (tree_map(lambda x: x + 1, td) == td + 1).all()
        # With exclusive keys
        del td0["a"]
        assert (tree_map(lambda x: x + 1, td) == td + 1).all()

    def test_pytree_lazy_flatten_with_keys(self):
        # torch.export compares the spec of tree_flatten_with_path with the spec
        # of tree_flatten, so both must describe the same lazy stack.
        def assert_roundtrip(lazy, expected_paths):
            keyed, spec_with_path = tree_flatten_with_path(lazy)
            values, spec = tree_flatten(lazy)
            assert spec_with_path == spec
            assert spec_with_path.context == spec.context
            assert [path for path, _ in keyed] == expected_paths
            assert [leaf for _, leaf in keyed] == values
            out = tree_unflatten([leaf for _, leaf in keyed], spec_with_path)
            assert isinstance(out, LazyStackedTensorDict)
            assert out.stack_dim == lazy.stack_dim
            assert out.batch_size == lazy.batch_size
            assert out.names == lazy.names
            assert_close(out, lazy)
            for got, exp in zip(out.tensordicts, lazy.tensordicts):
                assert type(got) is type(exp)
                assert_close(got, exp)

        td0 = TensorDict(
            {
                "a": torch.zeros(3, 2),
                "nested": TensorDict({"d": torch.ones(3, 4)}, [3]),
            },
            [3],
        )
        # "c" is exclusive to the second member.
        td1 = TensorDict(
            {
                "a": torch.ones(3, 2),
                "c": torch.full((3, 2), 2.0),
            },
            [3],
        )
        lazy = LazyStackedTensorDict(td0, td1, stack_dim=0, stack_dim_name="time")
        assert_roundtrip(
            lazy,
            [
                (SequenceKey(0), MappingKey("a")),
                (SequenceKey(0), MappingKey("nested"), MappingKey("d")),
                (SequenceKey(1), MappingKey("a")),
                (SequenceKey(1), MappingKey("c")),
            ],
        )

        @tensorclass
        class Data:
            x: torch.Tensor
            y: torch.Tensor

        tc0 = Data(x=torch.zeros(2, 3), y=torch.ones(2, 3), batch_size=[2])
        tc1 = Data(x=torch.ones(2, 3), y=torch.full((2, 3), 3.0), batch_size=[2])
        lazy_tc = LazyStackedTensorDict(tc0, tc1, stack_dim=1)
        assert_roundtrip(
            lazy_tc,
            [
                (SequenceKey(0), MappingKey("x")),
                (SequenceKey(0), MappingKey("y")),
                (SequenceKey(1), MappingKey("x")),
                (SequenceKey(1), MappingKey("y")),
            ],
        )

    def test_pytree_non_tensor_spec(self):
        # The specs of tensordicts with batched non-tensor entries compare
        # without raising.
        def make(s="a string"):
            return TensorDict(a=torch.zeros(4, 3), s=s, batch_size=[4], device="cpu")

        assert tree_structure(make()) == tree_structure(make())
        assert tree_structure(make()) != tree_structure(make("another string"))
        assert tree_flatten_with_path(make())[1] == tree_structure(make())
        out = tree_map(lambda a, b: a + b, make(), make())
        assert out.get_non_tensor("s") == "a string"
        assert (out["a"] == 0).all()

        def make_stack(*values):
            td = make()
            td.set("stack", NonTensorStack(*values))
            return td

        assert tree_structure(make_stack(*"aaaa")) == tree_structure(
            make_stack(*"aaaa")
        )
        assert tree_structure(make_stack(*"abcd")) == tree_structure(
            make_stack(*"abcd")
        )
        assert tree_structure(make_stack(*"abcd")) != tree_structure(
            make_stack(*"abce")
        )

    def test_pytree_non_tensor_batch_size(self):
        # A non-tensor entry is rebuilt with the batch size and device of its
        # tensordict, also when the function changes the batch size.
        td = TensorDict(a=torch.zeros(4, 3), s="a string", batch_size=[4], device="cpu")
        out = tree_unflatten(*tree_flatten(td))
        assert out.get("s").batch_size == torch.Size([4])
        assert out.get("s").device == torch.device("cpu")
        for fn in (lambda x: x[0], lambda x: x[:2], lambda x: x.unsqueeze(0)):
            out = tree_map(fn, td)
            assert out.get("s").batch_size == out.batch_size
            assert out.get_non_tensor("s") == "a string"

    def test_pytree_non_tensor_stack_distinct(self):
        # A NonTensorStack whose values are not all equal comes back as the
        # leaf it was flattened to (#2123).
        def make():
            td = TensorDict(a=torch.zeros(4, 3), batch_size=[4])
            td.set("s", NonTensorStack(*"abcd"))
            td.set("n", td.clone())
            return td

        td = make()
        out = tree_unflatten(*tree_flatten(td))
        for key in ("s", ("n", "s")):
            assert isinstance(out.get(key), NonTensorStack)
            assert out.get(key).batch_size == torch.Size([4])
            assert out.get(key).tolist() == list("abcd")
        out = tree_map(lambda x: x + 1, td)
        assert out.get(("n", "s")).tolist() == list("abcd")
        assert (out["a"] == 1).all()
        out = tree_map(lambda x, y: x, td, make())
        assert out.get("s").tolist() == list("abcd")
        out = tree_map(lambda x: x[:2], td)
        assert out.batch_size == torch.Size([2])
        assert out.get("s").tolist() == ["a", "b"]
        out = tree_map(lambda x: x[0], td)
        assert out.batch_size == torch.Size([])
        assert out.get_non_tensor("s") == "a"

    def test_pytree_non_tensor_stack_equal_warns(self):
        # A NonTensorStack whose values are all equal is rebuilt from the
        # input as a NonTensorData, and what the function returned for it is
        # dropped. In 0.17 the leaf is kept; until then the calls whose result
        # will change warn (#2123).
        def make():
            td = TensorDict(a=torch.zeros(4, 3), batch_size=[4])
            td.set("s", NonTensorStack(*"aaaa"))
            td.set("n", td.clone())
            return td

        td = make()
        changed = {
            "round trip": lambda: tree_unflatten(*tree_flatten(td)),
            "x + 1": lambda: tree_map(lambda x: x + 1, td),
            "clone": lambda: tree_map(lambda x: x.clone(), td),
            "x[:2]": lambda: tree_map(lambda x: x[:2], td),
            "replace": lambda: tree_map(
                lambda x: NonTensorStack(*"wxyz") if is_non_tensor(x) else x, td
            ),
            "replace data": lambda: tree_map(
                lambda x: NonTensorData("z", batch_size=[4]) if is_non_tensor(x) else x,
                td,
            ),
        }
        for name, call in changed.items():
            with pytest.warns(FutureWarning, match="Starting with TensorDict 0.17"):
                out = call()
            for key in ("s", ("n", "s")):
                assert type(out.get(key)) is NonTensorData, name
                assert out.get(key).batch_size == out.batch_size, name
                assert out.get_non_tensor(key) == "a", name

        same = {
            "x[0]": lambda: tree_map(lambda x: x[0], td),
            "same data": lambda: tree_map(
                lambda x: NonTensorData("a", batch_size=[4]) if is_non_tensor(x) else x,
                td,
            ),
            "tensor": lambda: tree_map(
                lambda x: torch.zeros(4) if is_non_tensor(x) else x, td
            ),
        }
        for name, call in same.items():
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                out = call()
            assert type(out.get("s")) is NonTensorData, name
            assert out.get_non_tensor("s") == "a", name

        distinct = TensorDict(a=torch.zeros(4, 3), batch_size=[4])
        distinct.set("s", NonTensorStack(*"abcd"))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = tree_unflatten(*tree_flatten(distinct))
        assert out.get("s").tolist() == list("abcd")

    def test_pytree_non_tensor_stack_equal_warning_points_to_caller(self):
        td = TensorDict(a=torch.zeros(4, 3), batch_size=[4])
        td.set("s", NonTensorStack(*"aaaa"))
        with pytest.warns(FutureWarning) as record:
            tree_map(lambda x: x, td)
        assert record[0].filename == __file__


# The names that ``from tensordict._pytree import *`` used to copy into the
# tensordict namespace.
_LEAKED_PYTREE_NAMES = [
    "Any",
    "Context",
    "Dict",
    "List",
    "MappingKey",
    "PYTREE_REGISTERED_LAZY_TDS",
    "PYTREE_REGISTERED_TDS",
    "Tuple",
    "cls",
    "defaultdict",
    "implement_for",
    "is_compiling",
    "register_pytree_node",
    "torch",
]


class TestPyTreeNamespace:
    @pytest.mark.parametrize("name", _LEAKED_PYTREE_NAMES)
    def test_leaked_name_not_in_namespace(self, name):
        assert name not in vars(tensordict)

    @pytest.mark.parametrize("name", _LEAKED_PYTREE_NAMES)
    def test_leaked_name_is_deprecated(self, name):
        with pytest.warns(
            DeprecationWarning,
            match=f"tensordict.{name} is deprecated and will be removed in TensorDict 0.17",
        ) as record:
            obj = getattr(tensordict, name)
        assert obj is getattr(tensordict._pytree, name)
        assert record[0].filename == __file__

    def test_unknown_attribute_raises(self):
        with pytest.raises(
            AttributeError, match="module 'tensordict' has no attribute 'not_a_name'"
        ):
            tensordict.not_a_name

    def test_import_does_not_warn(self):
        subprocess.run(
            [
                sys.executable,
                "-W",
                "error::DeprecationWarning",
                "-c",
                "import tensordict",
            ],
            check=True,
        )


def test_is_batchedtensor_is_deprecated():
    assert "is_batchedtensor" not in vars(tensordict)
    assert "is_batchedtensor" not in tensordict.__all__
    with pytest.warns(
        DeprecationWarning,
        match=r"^tensordict\.is_batchedtensor is deprecated and will be removed in "
        r"TensorDict 0\.17\. Use torch\._C\._functorch\.is_batchedtensor instead\.$",
    ) as record:
        from tensordict import is_batchedtensor
    assert record[0].filename == __file__
    assert is_batchedtensor is torch._C._functorch.is_batchedtensor
    assert not is_batchedtensor(torch.zeros(3))
    seen = []

    def func(x):
        seen.append(is_batchedtensor(x))
        return x

    vmap(func)(torch.zeros(2, 3))
    assert seen == [True]


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
