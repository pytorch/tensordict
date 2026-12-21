# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import multiprocessing
import os
import sys

import pytest
import torch

try:
    multiprocessing.set_start_method("spawn")
except Exception:
    assert multiprocessing.get_start_method() == "spawn"

# On a free-threaded Python, importing an extension module that has not
# declared free-threading support switches the GIL on, and every later test of
# the process then runs with the GIL. The free-threaded CI jobs set
# TD_CHECK_GIL=1 to fail the run when that happens.
_check_gil = os.environ.get("TD_CHECK_GIL") == "1"
if _check_gil:
    # Imported here, so that a run without the check imports nothing more.
    import sysconfig

    _check_gil = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
_gil_checked_at_start = False


def _fail_if_gil_on(message):
    global _check_gil
    if _check_gil and sys._is_gil_enabled():
        # The GIL stays on: report it once per process.
        _check_gil = False
        pytest.fail(message, pytrace=False)


def pytest_runtest_setup(item):
    global _gil_checked_at_start
    if not _gil_checked_at_start:
        _gil_checked_at_start = True
        _fail_if_gil_on(
            "The GIL was on before the first test of this process: PYTHON_GIL=1 "
            "is set, or a module imported at startup or while collecting the "
            "tests switched it on."
        )


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item, nextitem):
    _fail_if_gil_on(
        f"The GIL switched on during {item.nodeid}: a module it imported has "
        "not declared free-threading support, and the later tests of this "
        "process run with the GIL."
    )


def pytest_addoption(parser):
    parser.addoption(
        "--runslow", action="store_true", default=False, help="run slow tests"
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: mark test as slow to run")


@pytest.fixture(scope="module", autouse=True)
def _no_torch_function_mode_left_on():
    yield
    # A torch function mode left on, e.g. by torch.set_default_device, would
    # change the code paths of every later test in the same process.
    assert not torch._C._is_torch_function_mode_enabled(), (
        "a test in this module left a torch function mode on"
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        # --runslow given in cli: do not skip slow tests
        return
    skip_slow = pytest.mark.skip(reason="need --runslow option to run")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)
