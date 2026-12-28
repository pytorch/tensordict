# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import argparse

import pytest
import torch
import torch.nn as nn
from tensordict import TensorDict
from tensordict.nn import TensorDictModule, TensorDictSequential
from tensordict.prototype.fx import symbolic_trace


def test_tensordictmodule_trace_consistency():
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.LazyLinear(1)

        def forward(self, x):
            logits = self.linear(x)
            return logits, torch.sigmoid(logits)

    module = TensorDictModule(
        Net(),
        in_keys=["input"],
        out_keys=[("outputs", "logits"), ("outputs", "probabilities")],
    )
    graph_module = symbolic_trace(module)

    tensordict = TensorDict({"input": torch.randn(32, 100)}, [32])

    module_out = TensorDict()
    graph_module_out = TensorDict()

    module(tensordict, tensordict_out=module_out)
    graph_module(tensordict, tensordict_out=graph_module_out)

    assert (
        module_out["outputs", "logits"] == graph_module_out["outputs", "logits"]
    ).all()
    assert (
        module_out["outputs", "probabilities"]
        == graph_module_out["outputs", "probabilities"]
    ).all()


def test_tensordictmodule_trace_single_out_key():
    module = TensorDictModule(nn.Linear(3, 2), in_keys=["x"], out_keys=["y"])
    graph_module = symbolic_trace(module)

    tensordict = TensorDict({"x": torch.randn(4, 3)}, [4])
    module_out = TensorDict()
    graph_module_out = TensorDict()

    module(tensordict, tensordict_out=module_out)
    graph_module(tensordict, tensordict_out=graph_module_out)

    assert (module_out["y"] == graph_module_out["y"]).all()


def test_tensordictmodule_trace_underscore_sentinel():
    class Net(nn.Module):
        def forward(self, x):
            return x + 1, x - 1

    module = TensorDictModule(Net(), in_keys=["x"], out_keys=["y", "_"])
    graph_module = symbolic_trace(module)

    tensordict = TensorDict({"x": torch.randn(4, 3)}, [4])
    module_out = TensorDict()
    graph_module_out = TensorDict()

    module(tensordict, tensordict_out=module_out)
    graph_module(tensordict, tensordict_out=graph_module_out)

    assert set(graph_module_out.keys()) == set(module_out.keys())
    assert "_" not in graph_module_out.keys()
    assert (module_out["y"] == graph_module_out["y"]).all()


def test_tensordictmodule_trace_underscore_nested_key():
    class Net(nn.Module):
        def forward(self, x):
            return x + 1, x - 1

    # ("_", "y") is a real nested key, unlike the "_" sentinel.
    module = TensorDictModule(Net(), in_keys=["x"], out_keys=["_", ("_", "y")])
    graph_module = symbolic_trace(module)

    tensordict = TensorDict({"x": torch.randn(4, 3)}, [4])
    module_out = TensorDict()
    graph_module_out = TensorDict()

    module(tensordict, tensordict_out=module_out)
    graph_module(tensordict, tensordict_out=graph_module_out)

    assert set(graph_module_out.keys(True, True)) == set(module_out.keys(True, True))
    assert set(graph_module_out.keys(True, True)) == {("_", "y")}
    assert (module_out["_", "y"] == graph_module_out["_", "y"]).all()


@pytest.mark.parametrize("num_outputs", [1, 2])
def test_tensordictmodule_trace_list_output(num_outputs):
    class Net(nn.Module):
        def forward(self, x):
            return [x + i for i in range(num_outputs)]

    out_keys = ["y", "z"][:num_outputs]
    module = TensorDictModule(Net(), in_keys=["x"], out_keys=out_keys)
    graph_module = symbolic_trace(module)

    x = torch.randn(4, 3)
    graph_module_out = graph_module(TensorDict({"x": x}, [4]))

    for i, out_key in enumerate(out_keys):
        assert (graph_module_out[out_key] == x + i).all()


def test_tensordictsequential_trace_consistency():
    class Net(nn.Module):
        def __init__(self, input_size=100, hidden_size=50, output_size=10):
            super().__init__()
            self.fc1 = nn.Linear(input_size, hidden_size)
            self.fc2 = nn.Linear(hidden_size, output_size)

        def forward(self, x):
            x = torch.relu(self.fc1(x))
            return self.fc2(x)

    class Masker(nn.Module):
        def forward(self, x, mask):
            return torch.softmax(x * mask, dim=1)

    net = TensorDictModule(
        Net(), in_keys=[("input", "x")], out_keys=[("intermediate", "x")]
    )
    masker = TensorDictModule(
        Masker(),
        in_keys=[("intermediate", "x"), ("input", "mask")],
        out_keys=[("output", "probabilities")],
    )
    module = TensorDictSequential(net, masker)
    graph_module = symbolic_trace(module)

    tensordict = TensorDict(
        {
            "input": TensorDict(
                {"x": torch.rand(32, 100), "mask": torch.randint(2, size=(32, 10))},
                batch_size=[32],
            )
        },
        batch_size=[32],
    )

    module_out = TensorDict()
    graph_module_out = TensorDict()

    module(tensordict, tensordict_out=module_out)
    graph_module(tensordict, tensordict_out=graph_module_out)

    assert (
        graph_module_out["intermediate", "x"] == module_out["intermediate", "x"]
    ).all()
    assert (
        graph_module_out["output", "probabilities"]
        == module_out["output", "probabilities"]
    ).all()


def test_nested_tensordictsequential_trace_consistency():
    class Net(nn.Module):
        def __init__(self, input_size, output_size):
            super().__init__()
            self.fc = nn.Linear(input_size, output_size)

        def forward(self, x):
            return torch.relu(self.fc(x))

    class Output(nn.Module):
        def __init__(self, input_size, output_size=10):
            super().__init__()
            self.fc = nn.Linear(input_size, output_size)

        def forward(self, x):
            return torch.softmax(self.fc(x), dim=1)

    module1 = Net(100, 50)
    module2 = Net(50, 40)
    module3 = Output(40, 10)

    tdmodule1 = TensorDictModule(module1, ["input"], ["x"])
    tdmodule2 = TensorDictModule(module2, ["x"], ["x"])
    tdmodule3 = TensorDictModule(module3, ["x"], ["probabilities"])

    tdmodule = TensorDictSequential(
        TensorDictSequential(tdmodule1, tdmodule2), tdmodule3
    )
    graph_module = symbolic_trace(tdmodule)

    tensordict = TensorDict({"input": torch.rand(32, 100)}, [32])

    module_out = TensorDict()
    graph_module_out = TensorDict()

    tdmodule(tensordict, tensordict_out=module_out)
    graph_module(tensordict, tensordict_out=graph_module_out)

    assert (module_out["x"] == graph_module_out["x"]).all()
    assert (module_out["probabilities"] == graph_module_out["probabilities"]).all()


@pytest.mark.parametrize("selected", [False, True])
def test_nested_tensordictsequential_trace_rewritten_key(selected):
    # A nested sequence that writes a key twice returns its outputs in the
    # order of its out_keys, by the last write of each key. With
    # selected_out_keys, its out_keys are fewer than the outputs of its graph.
    inner = TensorDictSequential(
        TensorDictModule(nn.Linear(2, 2), ["x"], ["a"]),
        TensorDictModule(nn.Linear(2, 3), ["a"], ["b"]),
        TensorDictModule(nn.Linear(3, 2), ["b"], ["a"]),
        selected_out_keys=["a"] if selected else None,
    )
    outer = TensorDictSequential(inner, TensorDictModule(nn.Identity(), ["a"], ["c"]))
    tensordict = TensorDict(x=torch.randn(4, 2), batch_size=[4])

    module_out = outer(tensordict.clone())
    graph_module_out = symbolic_trace(outer)(tensordict.clone())

    assert set(module_out.keys()) <= set(graph_module_out.keys())
    for key in module_out.keys():
        torch.testing.assert_close(graph_module_out[key], module_out[key])


if __name__ == "__main__":
    args, unknown = argparse.ArgumentParser().parse_known_args()
    pytest.main([__file__, "--capture", "no", "--exitfirst"] + unknown)
