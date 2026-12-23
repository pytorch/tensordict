#!/usr/bin/env bash
# Runs the tests on a free-threaded Python, each test in TD_PARALLEL_THREADS
# threads at once (pytest-run-parallel), with the GIL off.

set -e

source ./env/bin/activate

export PYTORCH_TEST_WITH_SLOW='1'
python -m torch.utils.collect_env
# Avoid error: "fatal: unsafe repository"
git config --global --add safe.directory '*'

export MKL_THREADING_LAYER=GNU
export TORCHDYNAMO_INLINE_INBUILT_NN_MODULES=1
export TD_GET_DEFAULTS_TO_NONE=1
export LIST_TO_STACK=1
# check the tensordicts that are built without validation (see _check_invariants)
export TD_CHECK_INVARIANTS=1
# test/conftest.py fails the run if the GIL turns on
export TD_CHECK_GIL=1
# thread_unsafe_tests.py, the plugin that marks the tests to run in one thread,
# and reports them at the end
export PYTHONPATH="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )${PYTHONPATH:+:$PYTHONPATH}"

python -m pip install "pytest-run-parallel==0.10.0"

JUNIT_DIR="${RUNNER_ARTIFACT_DIR:-.}"
mkdir -p "$JUNIT_DIR"

# The store tests need a server, test_distributed.py starts process groups on
# fixed ports, and test_setup.py reinstalls tensordict: none of them runs here.
# A test whose threads wait for one another forever cannot end, nor can its
# process. After 600 s, pytest prints the stacks of all threads and ends the
# process, and pytest-xdist reports the test as failed and starts another one.
python -m pytest test -n "${TD_TEST_WORKERS:-4}" --dist worksteal \
    --parallel-threads="${TD_PARALLEL_THREADS:-4}" -p thread_unsafe_tests \
    --ignore test/store \
    --ignore test/distributed/test_distributed.py \
    --ignore test/utils/test_setup.py \
    -v --durations 20 \
    -o faulthandler_timeout=600 -o faulthandler_exit_on_timeout=true \
    --junitxml="$JUNIT_DIR/junit-tests-threads.xml"
