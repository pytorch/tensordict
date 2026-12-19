# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


# we use deepcopy as our implementation modifies the modules in-place
import argparse
from copy import deepcopy

import pytest
import torch
from functorch import make_functional_with_buffers as functorch_make_functional
from tensordict import TensorDict
from tensordict.nn import (
    ProbabilisticTensorDictModule,
    ProbabilisticTensorDictSequential,
    TensorDictModule,
    TensorDictModuleBase,
    TensorDictSequential,
)
from torch import nn, vmap


def make_net():
    return nn.Sequential(
        nn.Linear(2, 2),
        nn.Linear(2, 2),
        nn.Linear(2, 2),
        nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2), nn.Linear(2, 2)),
    )


@pytest.fixture
def net():
    return make_net()


def _functorch_make_functional(net):
    functorch_make_functional(deepcopy(net))


def make_tdmodule():
    return (
        (
            TensorDictModule(lambda x: x, in_keys=["x"], out_keys=["y"]),
            TensorDict({"x": torch.zeros(())}, []),
        ),
        {},
    )


def test_tdmodule(benchmark):
    benchmark.pedantic(
        lambda net, td: net(td),
        setup=make_tdmodule,
        warmup_rounds=10,
        rounds=1000,
        iterations=1,
    )


def make_tdmodule_dispatch():
    return (
        (TensorDictModule(lambda x: x, in_keys=["x"], out_keys=["y"]), torch.zeros(())),
        {},
    )


def test_tdmodule_dispatch(benchmark):
    benchmark.pedantic(
        lambda net, x: net(x),
        setup=make_tdmodule_dispatch,
        warmup_rounds=10,
        rounds=1000,
        iterations=1,
    )


def make_tdseq():
    class MyModule(TensorDictModuleBase):
        in_keys = ["x"]
        out_keys = ["y"]

        def forward(self, tensordict):
            return tensordict.set("y", tensordict.get("x"))

    return (
        (TensorDictSequential(MyModule()), TensorDict({"x": torch.zeros(())}, [])),
        {},
    )


def test_tdseq(benchmark):
    benchmark.pedantic(
        lambda net, td: net(td), setup=make_tdseq, warmup_rounds=10, rounds=1000
    )


def make_tdseq_dispatch():
    class MyModule(TensorDictModuleBase):
        in_keys = ["x"]
        out_keys = ["y"]

        def forward(self, tensordict):
            return tensordict.set("y", tensordict.get("x"))

    return ((TensorDictSequential(MyModule()), torch.zeros(())), {})


def test_tdseq_dispatch(benchmark):
    benchmark.pedantic(
        lambda net, x: net(x), setup=make_tdseq_dispatch, warmup_rounds=10, rounds=1000
    )


def make_tdseq_tdmodules():
    return (
        (
            TensorDictSequential(
                TensorDictModule(nn.Linear(4, 4), in_keys=["x"], out_keys=["h0"]),
                TensorDictModule(nn.Tanh(), in_keys=["h0"], out_keys=["h1"]),
                TensorDictModule(nn.Linear(4, 2), in_keys=["h1"], out_keys=["y"]),
            ),
            TensorDict({"x": torch.zeros(16, 4)}, [16]),
        ),
        {},
    )


def test_tdseq_tdmodules(benchmark):
    benchmark.pedantic(
        lambda net, td: net(td),
        setup=make_tdseq_tdmodules,
        warmup_rounds=10,
        rounds=1000,
    )


def make_tdseq_selected_out_keys():
    return (
        (
            TensorDictSequential(
                TensorDictModule(lambda x: x + 1, in_keys=["x"], out_keys=["h"]),
                TensorDictModule(lambda h: h + 1, in_keys=["h"], out_keys=["y"]),
                selected_out_keys=["y"],
            ),
            TensorDict({"x": torch.zeros(()), "a": {"b": torch.zeros(())}}, []),
        ),
        {},
    )


def test_tdseq_selected_out_keys(benchmark):
    benchmark.pedantic(
        lambda net, td: net(td),
        setup=make_tdseq_selected_out_keys,
        warmup_rounds=10,
        rounds=1000,
    )


def make_probseq():
    return (
        (
            ProbabilisticTensorDictSequential(
                TensorDictModule(
                    lambda x: (x, x.exp()), in_keys=["x"], out_keys=["loc", "scale"]
                ),
                ProbabilisticTensorDictModule(
                    in_keys=["loc", "scale"],
                    out_keys=["y"],
                    distribution_class=torch.distributions.Normal,
                ),
            ),
            TensorDict({"x": torch.zeros(())}, []),
        ),
        {},
    )


def test_probseq(benchmark):
    benchmark.pedantic(
        lambda net, td: net(td), setup=make_probseq, warmup_rounds=10, rounds=1000
    )


@pytest.mark.parametrize("generator", [None, 42])
def test_prob_module_generator(benchmark, generator):
    module = ProbabilisticTensorDictModule(
        in_keys=["loc", "scale"],
        out_keys=["action"],
        distribution_class=torch.distributions.Normal,
        default_interaction_type="random",
        generator=generator,
    )
    td = TensorDict(loc=torch.zeros(64), scale=torch.ones(64))
    benchmark(module, td)


# Creation
def test_instantiation_functorch(benchmark, net):
    benchmark(_functorch_make_functional, net)


# Execution
def test_exec_functorch(benchmark, net):
    x = torch.randn(2, 2)
    sd = net.state_dict()

    def fun(x, sd):
        torch.func.functional_call(net, sd, x)

    benchmark(fun, x, sd)


def test_exec_functional_call(benchmark, net):
    x = torch.randn(2, 2)
    fmodule, params, buffers = functorch_make_functional(net)
    benchmark(fmodule, params, buffers, x)


def test_exec_td_decorator(benchmark, net):
    x = torch.randn(2, 2)
    fmodule = net
    params = TensorDict.from_module(fmodule)

    def fun(x, params):
        with params.to_module(net):
            net(x)

    benchmark(fun, x, params)


@torch.no_grad()
def test_soft_update_lerp(benchmark, net):
    # The soft target-network update of TorchRL's SoftUpdate, on locked params.
    source = TensorDict.from_module(net).lock_()
    target = source.clone().lock_()
    benchmark(lambda: target.data.lerp_(source.data, 0.005))


@pytest.mark.gpu
@torch.no_grad()
@pytest.mark.parametrize("stack", [True, False])
@pytest.mark.parametrize("tdmodule", [True, False])
def test_vmap_mlp_speed_decorator(benchmark, stack, tdmodule):
    # tests speed of vmapping over a transformer
    device = "cuda" if torch.cuda.device_count() else "cpu"
    t = nn.Sequential(
        nn.Linear(64, 64, device=device),
        nn.ReLU(),
        nn.Linear(64, 64, device=device),
        nn.ReLU(),
        nn.Linear(64, 64, device=device),
        nn.ReLU(),
        nn.Linear(64, 64, device=device),
        nn.ReLU(),
    )
    if tdmodule:
        t = TensorDictModule(t, in_keys=["x"], out_keys=["y"])

    x = torch.randn(1, 1, 64, device=device)
    t.eval()
    params = TensorDict.from_module(t)
    if not stack:
        params = params.expand(2).to_tensordict().lock_()
    else:
        params = torch.stack([params, params.clone()], 0).lock_()

    def fun(x, params):
        with params.to_module(t):
            return t(x)

    vfun = vmap(fun, (None, 0))

    if tdmodule:
        data = TensorDict({"x": x}, [])
        vfun(data, params)
        benchmark(vfun, data, params)
    else:
        vfun(x, params)
        benchmark(vfun, x, params)


@pytest.mark.gpu
@torch.no_grad()
@pytest.mark.skipif(
    not torch.cuda.device_count(), reason="cuda device required for test"
)
@pytest.mark.parametrize("stack", [True, False])
@pytest.mark.parametrize("tdmodule", [True, False])
def test_vmap_transformer_speed_decorator(benchmark, stack, tdmodule):
    # tests speed of vmapping over a transformer
    device = "cuda" if torch.cuda.device_count() else "cpu"
    t = torch.nn.Transformer(
        8,
        dim_feedforward=8,
        device=device,
        batch_first=False,
    )
    if tdmodule:
        t = TensorDictModule(t, in_keys=["x", "x"], out_keys=["y"])

    x = torch.randn(2, 2, 8, device=device)
    t.eval()
    params = TensorDict.from_module(t)
    if not stack:
        params = params.expand(2).to_tensordict().lock_()
    else:
        params = torch.stack([params, params.clone()], 0).lock_()

    if tdmodule:

        def fun(x, params):
            with params.to_module(t):
                return t(x)

        vfun = vmap(fun, (None, 0))
        data = TensorDict({"x": x}, [])
        vfun(data, params)
        benchmark(vfun, data, params)
    else:

        def fun(x, params):
            with params.to_module(t):
                return t(x, x)

        vfun = vmap(fun, (None, 0))
        vfun(x, params)
        benchmark(vfun, x, params)


@pytest.mark.parametrize("tdparams", [True, False])
def test_to_module_speed(benchmark, tdparams):
    module = torch.nn.Transformer()
    params = TensorDict.from_module(module, as_module=tdparams)

    def func(params=params, module=module):
        with params.to_module(module):
            pass
        return

    benchmark(func)


@pytest.fixture(params=[4, 64, "transformer"])
def module_transfer_model(request):
    if request.param == "transformer":
        return nn.Transformer(
            d_model=32,
            nhead=4,
            num_encoder_layers=2,
            num_decoder_layers=2,
            dim_feedforward=64,
            dropout=0,
            batch_first=True,
        )
    return nn.Sequential(
        *[
            nn.Sequential(nn.Linear(8, 8), nn.BatchNorm1d(8))
            for _ in range(request.param)
        ]
    )


@pytest.mark.parametrize("as_module", [False, True])
def test_from_module_eager(benchmark, module_transfer_model, as_module):
    benchmark(TensorDict.from_module, module_transfer_model, as_module=as_module)


@pytest.mark.parametrize("mode", ["no_swap", "swap", "context"])
def test_to_module_eager(benchmark, module_transfer_model, mode):
    params = TensorDict.from_module(deepcopy(module_transfer_model))
    if mode == "context":

        def run():
            with params.to_module(module_transfer_model):
                pass

        benchmark(run)
    else:
        benchmark(params.to_module, module_transfer_model, return_swap=mode == "swap")


@pytest.mark.parametrize("preserve_module_state", [True, False])
@pytest.mark.parametrize("as_module", [False, True])
def test_to_module_context_small(benchmark, as_module, preserve_module_state):
    # A functional call of a small critic, as the losses of TorchRL make it
    module = nn.Sequential(
        nn.Linear(32, 64),
        nn.ReLU(),
        nn.Linear(64, 64),
        nn.ReLU(),
        nn.Linear(64, 1),
    )
    params = TensorDict.from_module(deepcopy(module), as_module=as_module)

    def run():
        with params.to_module(module, preserve_module_state=preserve_module_state):
            pass

    benchmark(run)


@pytest.mark.parametrize(
    "num_fields,width",
    [(16, 8), (256, 8), (16, 8192)],
    ids=["small", "many_leaves", "16MiB"],
)
@pytest.mark.parametrize("return_swap", [False, True])
def test_to_module_inplace_copy(benchmark, num_fields, width, return_swap):
    module = nn.Module()
    for i in range(num_fields // 4):
        child = nn.Module()
        for j in range(3):
            child.register_parameter(f"p{j}", nn.Parameter(torch.zeros(32, width)))
        child.register_buffer("b", torch.zeros(32, width))
        module.add_module(f"g{i}", child)
    # Use independent storage: capturing the destination itself would measure
    # self-copies and miss the cost of moving the actual payload.
    params = TensorDict.from_module(deepcopy(module))
    params.data.add_(1)
    storage = module.g0.p0.data_ptr()
    swap = benchmark(params.to_module, module, inplace=True, return_swap=return_swap)
    assert module.g0.p0.data_ptr() == storage != params["g0", "p0"].data_ptr()
    torch.testing.assert_close(module.g0.p0, params["g0", "p0"])
    if return_swap:
        assert swap["g0", "p0"].data_ptr() != storage
    else:
        assert swap is None


@pytest.mark.parametrize("preserve_module_state", [None, False, True])
def test_to_module_plain_tensor_speed(benchmark, preserve_module_state):
    module = torch.nn.Transformer()
    params = TensorDict.from_module(module).data.detach().clone()
    kwargs = (
        {}
        if preserve_module_state is None
        else {"preserve_module_state": preserve_module_state}
    )

    def func(params=params, module=module, kwargs=kwargs):
        with params.to_module(module, **kwargs):
            pass
        return

    benchmark(func)


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
