# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import importlib
import os
import subprocess
import sys
import warnings

import pytest
import torch


def test_utils_options_import_paths_are_preserved():
    utils_module = importlib.import_module("tensordict.utils")
    options_module = importlib.import_module("tensordict._utils_options")

    for name in options_module.__all__:
        assert getattr(utils_module, name) is getattr(options_module, name)
        obj = getattr(utils_module, name)
        if hasattr(obj, "__module__"):
            assert obj.__module__ == "tensordict.utils"


def test_printoptions_share_state():
    utils_module = importlib.import_module("tensordict.utils")
    options_module = importlib.import_module("tensordict._utils_options")

    before = utils_module.get_printoptions()
    with utils_module.set_printoptions(show_device=False):
        assert utils_module.get_printoptions()["show_device"] is False
        assert options_module.get_printoptions()["show_device"] is False
        assert utils_module._REPR_OPTIONS is options_module._REPR_OPTIONS
    assert utils_module.get_printoptions() == before


@pytest.mark.parametrize(
    "switch",
    ["set_list_to_stack", "set_capture_non_tensor_stack", "set_lazy_legacy"],
)
def test_option_switch_with_default_compiles(switch):
    # TorchRL decorates per-step code with these switches at their default
    # value: that must not break the graph (#2549).
    import tensordict

    default = switch == "set_list_to_stack"

    @getattr(tensordict, switch)(default)
    def add_one(td):
        return td["a"] + 1

    td = tensordict.TensorDict(a=torch.zeros(3), batch_size=[3])
    torch._dynamo.reset()
    out = torch.compile(add_one, fullgraph=True, backend="eager")(td)
    assert (out == 1).all()


def test_lazy_legacy_block_keeps_child_process_working(monkeypatch):
    from tensordict import set_lazy_legacy

    monkeypatch.delenv("LAZY_LEGACY_OP", raising=False)
    with set_lazy_legacy(False):
        pass
    code = (
        "from tensordict import TensorDict, lazy_legacy\n"
        "TensorDict(batch_size=[2, 3]).permute(1, 0)\n"
        "print(lazy_legacy())\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False"


_REMOVED_OPTION_VALUES = [
    ("set_lazy_legacy", "lazy_legacy", True, "use lazy_stack"),
    ("set_capture_non_tensor_stack", "capture_non_tensor_stack", True, r"\.data"),
    ("set_list_to_stack", "list_to_stack", False, "set_non_tensor"),
]


@pytest.mark.parametrize("setter,getter,removed,advice", _REMOVED_OPTION_VALUES)
def test_option_with_one_value_left(setter, getter, removed, advice):
    # The setters take the value that is left, and change nothing
    import tensordict

    setter, getter = getattr(tensordict, setter), getattr(tensordict, getter)
    with pytest.raises(ValueError, match=f"TensorDict 0.17 .*{advice}"):
        setter(removed)

    @setter(not removed)
    def decorated(x):
        return x + 1, getter()

    environ = dict(os.environ)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        setter(not removed).set()
        assert decorated(1) == (2, not removed)
        with setter(not removed):
            assert getter() is (not removed)
    assert getter() is getter(allow_none=True) is (not removed)
    assert dict(os.environ) == environ


@pytest.mark.parametrize(
    "env_var,removed,left",
    [
        ("LAZY_LEGACY_OP", ("1", "True"), "0"),
        ("CAPTURE_NONTENSOR_STACK", ("1", "yes"), "False"),
        ("LIST_TO_STACK", ("0", "False"), "1"),
        ("TD_GET_DEFAULTS_TO_NONE", ("0", "off"), "1"),
    ],
)
def test_removed_option_env_values_raise(env_var, removed, left):
    for value in (*removed, left):
        result = subprocess.run(
            [sys.executable, "-W", "error::FutureWarning", "-c", "import tensordict"],
            env={**os.environ, env_var: value},
            capture_output=True,
            text=True,
        )
        if value == left:
            assert result.returncode == 0, result.stderr
        else:
            assert result.returncode
            message = result.stderr.splitlines()[-1]
            assert message.startswith(f"ValueError: {env_var}={value}: TensorDict 0.17")


def _import_warnings(env_var, value):
    # Imports tensordict in a subprocess with ``env_var=value`` and returns the
    # messages of the FutureWarnings that the import emits.
    code = (
        "import warnings\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    import tensordict\n"
        "for w in caught:\n"
        "    if issubclass(w.category, FutureWarning):\n"
        "        print(w.message)\n"
    )
    env = {**os.environ, env_var: value}
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.mark.parametrize(
    "env_var,value",
    [
        ("CAPTURE_NONTENSOR_STACK", "0"),
        ("LIST_TO_STACK", "1"),
        ("EXCLUDE_TD_FROM_PYTREE", "0"),
    ],
)
def test_default_option_env_vars_do_not_warn(env_var, value):
    assert env_var not in _import_warnings(env_var, value)
