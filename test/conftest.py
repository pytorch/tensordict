# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import multiprocessing
import os
import sys
import sysconfig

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
_expected_python = os.environ.get("TD_TEST_PYTHON", "")
_check_gil = _expected_python.endswith("t") or (
    os.environ.get("TD_CHECK_GIL") == "1"
    and sysconfig.get_config_var("Py_GIL_DISABLED")
)
# Whether the GIL was on before the first test ran, and the test that is failed
# for it: once, and again when that test is run again (pytest-rerunfailures),
# so that a rerun cannot hide it.
_gil_on_at_start = None
_gil_blamed = None


def pytest_runtest_setup(item):
    global _gil_on_at_start
    if _check_gil and _gil_on_at_start is None:
        _gil_on_at_start = sys._is_gil_enabled()


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item, nextitem):
    global _gil_blamed
    if not _check_gil or not sys._is_gil_enabled():
        return
    if _gil_blamed is None:
        _gil_blamed = item.nodeid
    if _gil_blamed != item.nodeid:
        return
    if _gil_on_at_start:
        message = (
            "The GIL was on before the first test of this process: PYTHON_GIL=1 "
            "is set, or a module imported at startup or while collecting the "
            "tests switched it on."
        )
    else:
        message = (
            f"The GIL switched on during {item.nodeid}: a module it imported has "
            "not declared free-threading support, and the later tests of this "
            "process run with the GIL."
        )
    pytest.fail(message, pytrace=False)


def pytest_addoption(parser):
    parser.addoption(
        "--runslow", action="store_true", default=False, help="run slow tests"
    )


def pytest_configure(config):
    if _expected_python.endswith("t"):
        version = f"{sys.version_info.major}.{sys.version_info.minor}t"
        if (
            not sysconfig.get_config_var("Py_GIL_DISABLED")
            or version != _expected_python
        ):
            raise pytest.UsageError(
                f"Expected Python {_expected_python}, got {sys.version}"
            )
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
