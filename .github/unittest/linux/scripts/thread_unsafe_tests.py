"""Mark the tests that cannot run in several threads at once ``thread_unsafe``.

``run_test_threads.sh`` loads this pytest plugin (``-p thread_unsafe_tests``).
pytest-run-parallel runs each test in several threads at once, but a test
marked ``thread_unsafe`` in one thread. Each entry below is a function-level
node ID, which matches every parametrization, or an ``fnmatch`` pattern.

The plugin also guards against leaks: a test whose threads interleave the save
and restore of a process-wide state can leave it changed, and fail the tests
that run after it in the same process. After each test, it restores the states
of ``_leak_guard_states`` that changed, and records the change in the junit
file as the test's ``leaked_state`` property.

A summary at the end of the run counts the cases that ran in several threads
and in one, with the reasons, and lists the leaks.
"""

from __future__ import annotations

import collections
import fnmatch
import functools
import importlib
import inspect
import operator
import os
import re
import sys
import threading

import pytest
import pytest_run_parallel.plugin
import tensordict._utils_options
import tensordict.base
import tensordict.nn.probabilistic
import tensordict.nn.utils
import torch
import torch.__future__
import torch._tensor_str
import torch.nn.modules.module
import torch.utils.hooks

# (reason, node IDs or patterns), grouped by what the threads would share.
THREAD_UNSAFE_TESTS = (
    (
        "torch.compile and torch.export keep process-wide state (dynamo guards and caches, the proxy mode stack)",
        (
            "test/compile/test_compile.py::*",
            "test/tensordict/test_packed.py::TestCompile::*",
            "test/tensordict/test_packed.py::TestGrad::test_after_fake_mode",
            "test/tensordict/test_nontensor.py::TestNonTensorData::test_export_load_list_input",
        ),
    ),
    (
        "torch.fx tracing patches nn.Module.__call__ for the whole process",
        ("test/nn/test_fx.py::*",),
    ),
    (
        "forward-mode AD levels (jacfwd, hessian, dual_level) are process-wide",
        (
            "test/memmap/test_h5.py::test_inplace_methods_grad_tensor_nested_file",
            "test/tensordict/test_generic.py::TestGeneric::test_update__forward_ad",
            "test/tensordict/test_misc.py::TestJacobians::test_hessian",
            "test/tensordict/test_misc.py::TestJacobians::test_jacfwd",
        ),
    ),
    (
        "the FakeTensor dispatch cache under symbolic shapes is process-wide",
        (
            "test/tensordict/test_generic.py::TestGeneric::test_shared_expansion_symbolic_shapes",
        ),
    ),
    (
        "without the GIL, PyTorch 2.16.0 can crash if threads use an operator for the first time in a TorchDispatchMode (pytorch/pytorch#203561)",
        (
            # torch.promote_types is not used while torch is imported
            "test/tensordict/test_packed.py::TestSegmentReduce::test_reads_of_the_longest_element",
        ),
    ),
    (
        "a TorchDispatchMode that calls an operator in several threads at once races in torch's lazy setup of the operator, and a later compiled call of it can crash",
        (
            "test/tensordict/test_lazy.py::TestLazyStackedTensorDict::test_update__entry_of_some_rows_copies_no_entry",
        ),
    ),
    (
        "sets the lazy legacy mode, which is process-wide",
        (
            "test/tensordict/test_conformance.py::TestContainersMatchDense::test_ops",
            "test/tensordict/test_misc.py::TestTensorDictsRequiresGrad::test_squeeze",
        ),
    ),
    (
        "sets a tensordict mode that is process-wide (interaction type, composite_lp_aggregate, ...)",
        (
            "test/nn/test_nn.py::TestInteractionType::test_process_wide_default",
            # runs a script whose source enters set_interaction_type, which the
            # source scan of the test function does not see
            "test/tensorclass/test_tensorclass.py::test_issue_3305_source_runs",
        ),
    ),
    (
        "sets the process-wide tensordict.nn modes through a parameter or a helper, which the source scan cannot see",
        (
            # They call the setters through a parametrized switch or a helper
            # of TestInteractionType, and check the warnings of the modes
            "test/nn/test_nn.py::TestInteractionType::test_block_nested_in_itself_in_one_thread_does_not_warn",
            "test/nn/test_nn.py::TestInteractionType::test_block_shared_by_threads_leaves_nothing_open_threads",
            "test/nn/test_nn.py::TestInteractionType::test_compiled_exit_of_block_that_eager_code_entered_threads",
            "test/nn/test_nn.py::TestInteractionType::test_default_block_ends_after_thread_local_block_stops_warnings_threads",
            "test/nn/test_nn.py::TestInteractionType::test_default_block_ends_after_thread_local_block_threads",
            "test/nn/test_nn.py::TestInteractionType::test_default_block_ends_inside_thread_local_block_stops_warnings_threads",
            "test/nn/test_nn.py::TestInteractionType::test_default_block_keeps_mode_no_warning_threads",
            "test/nn/test_nn.py::TestInteractionType::test_default_block_read_warns_threads",
            "test/nn/test_nn.py::TestInteractionType::test_default_exit_in_thread_local_block_in_one_thread_does_not_warn",
            "test/nn/test_nn.py::TestInteractionType::test_eager_exit_of_block_that_compiled_code_entered_threads",
            "test/nn/test_nn.py::TestInteractionType::test_explicit_block_nested_in_itself_other_thread_threads",
            "test/nn/test_nn.py::TestInteractionType::test_explicit_block_read_no_warning_threads",
            "test/nn/test_nn.py::TestInteractionType::test_explicit_exit_in_thread_local_block_in_one_thread_does_not_warn",
            "test/nn/test_nn.py::TestInteractionType::test_extra_exit_after_thread_local_block_stops_warnings_threads",
            "test/nn/test_nn.py::TestInteractionType::test_extra_exit_other_thread_threads",
            "test/nn/test_nn.py::TestInteractionType::test_extra_exit_returns",
            "test/nn/test_nn.py::TestInteractionType::test_extra_thread_local_exit_in_default_block_threads",
            "test/nn/test_nn.py::TestInteractionType::test_first_block_ends_first_stops_warnings_threads",
            "test/nn/test_nn.py::TestInteractionType::test_generator_blocks_in_one_thread_do_not_warn",
            "test/nn/test_nn.py::TestInteractionType::test_out_of_order_exits_in_one_thread_do_not_warn",
            "test/nn/test_nn.py::TestInteractionType::test_reentry_stops_warnings_threads",
            "test/nn/test_nn.py::TestInteractionType::test_thread_local_block_in_generator_resumed_in_other_thread_threads",
            "test/nn/test_nn.py::TestInteractionType::test_thread_local_block_inside_default_block_keeps_warnings_threads",
        ),
    ),
    (
        "sets list_to_stack, which is process-wide, and the option getters race with that change",
        (
            "test/tensordict/test_generic.py::TestGeneric::test_save_load_memmap_stacked_td",
            "test/tensordict/test_lazy.py::TestLazyStackedTensorDict::test_stacked_td_nested_keys",
        ),
    ),
    (
        "sets swap_module_params_on_conversion, which is process-wide",
        (
            "test/nn/test_nn.py::TestTensorDictParams::test_apply_none_buffer",
            "test/nn/test_nn.py::TestTensorDictParams::test_apply_none_buffer_and_other_overwrite_buffers",
        ),
    ),
    (
        "seeds the process-wide RNG, so that a seed in another thread can repeat the draws that the test expects to differ",
        (
            # EnsembleModule resets its copies one after another from the
            # global RNG, and the tests check that the copies differ
            "test/nn/test_nn.py::TestEnsembleModule::test_init",
            "test/nn/test_nn.py::TestEnsembleModule::test_integer_buffer",
            "test/nn/test_nn.py::TestTDModule::test_reset",
        ),
    ),
    (
        "seeds the process-wide RNG and expects fixed values",
        (
            # its check fails for about 1% of the draws, but not for the seeded ones
            "test/nn/test_nn.py::TestCompositeDist::test_icdf",
            "test/nn/test_nn.py::TestCompositeDist::test_sample_list_shape",
            "test/nn/test_nn.py::TestTDModule::test_reset_functional_float_leaves_unchanged",
            "test/tensordict/test_lazy.py::TestLazyStackedTensorDict::test_to_tensordict_same_as_general_path",
            "test/nn/test_nn.py::TestProbabilisticTensorDictModule::test_mean_falls_back_to_empirical_estimate",
            "test/nn/test_nn.py::TestTDModule::test_reset_functional_non_float_buffers",
        ),
    ),
    (
        "R1: sampling with generator= swaps the process-wide RNG, a known issue in docs/source/thread_safety.rst",
        (
            "test/nn/test_nn.py::TestProbabilisticTensorDictModule::test_generator_*",
            "test/nn/test_nn.py::TestProbabilisticTensorDictModule::test_torch_dist_sample_then_log_prob",
        ),
    ),
    (
        "measures memory with tracemalloc, which counts the allocations of every thread",
        (
            "test/memmap/test_h5.py::TestH5Serialization::test_h5_long_string_in_place_memory",
        ),
    ),
    (
        "counts calls through a mock or spy that every thread shares",
        (
            "test/nn/test_nn.py::TestTDModule::test_dispatch_deactivate_function",
            "test/nn/test_nn.py::TestTDModule::test_dispatch_tensordict_unbound_none_self",
            "test/tensorclass/test_tensorclass.py::TestMemmap::test_save_archive_validating_post_init",
            "test/tensorclass/test_tensorclass.py::TestShadow::test_save_archive_calls_method_over_field",
            "test/tensorclass/test_tensorclass.py::TestShadow::test_save_archive_calls_overridden_method",
            "test/tensorclass/test_tensorclass.py::TestTensorClass::test_consolidate_nested_post_init",
            "test/tensorclass/test_tensorclass.py::TestTensorClass::test_post_init_empty_shell",
            "test/tensorclass/test_tensorclass.py::TestTensorClass::test_post_init_lazy_stack",
            "test/tensorclass/test_tensorclass.py::TestTensorClass::test_skip_post_init_on_rebuild",
            "test/tensorclass/test_tensorclass.py::TestTensorClass::test_skip_post_init_on_rebuild_new_data",
            "test/tensordict/test_generic.py::TestGeneric::test_clone_device_jit_trace",
            "test/tensordict/test_generic.py::TestGeneric::test_clone_device_out_of_memory",
            "test/tensordict/test_generic.py::TestGeneric::test_mask_expanded_once_per_leaf_shape",
            "test/tensordict/test_generic.py::TestGeneric::test_norm_one_torch_call",
            "test/tensordict/test_generic.py::TestGeneric::test_operand_with_grad_expanded_per_leaf",
            "test/tensordict/test_lazy.py::TestLazyStackedTensorDict::test_update__entry_of_some_rows_fake",
            "test/tensordict/test_repr.py::TestPrintEveryContainer::test_print",
            "test/tensordict/test_repr.py::TestPrintEveryContainer::test_print_from_metadata",
            "test/tensordict/test_repr.py::TestPrintEveryContainer::test_print_reads_non_tensor_values",
            "test/tensordict/test_repr.py::TestPrintEveryContainer::test_print_view_from_metadata",
        ),
    ),
    (
        "expects a warning that is raised once per process or call site",
        (
            "test/nn/test_functorch.py::TestPyTree::test_pytree_non_tensor_stack_equal_warns",
            "test/nn/test_nn.py::TestTDSequence::test_tdseq_inplace_false_keeps_input",
            "test/nn/test_nn.py::TestTensorClassModuleForward::test_td_forward_extra_args_warn_once",
            "test/tensordict/test_lazy.py::TestLazyStackedTensorDict::test_split_stack_dim_bad_sizes_warn_once",
            "test/tensordict/test_misc.py::TestMemmap::test_save_unbatched_warns",
            "test/tensordict/test_nontensor.py::TestNonTensorData::test_expand_rejected_shape_warns_once",
            "test/utils/test_utils.py::test_future_warning_once_per_call_site",
            "test/utils/test_utils.py::test_warning_once_per_call_site",
            "test/nn/test_functorch.py::TestPyTree::test_pytree_non_tensor_stack_equal_warning_points_to_caller",
        ),
    ),
    (
        "builds its data in a helper that enters the capture mode, which is process-wide",
        (
            # get_nested enters _set_capture_non_tensor_stack(True), which the
            # source scan of the test function does not see
            "test/tensorclass/test_tensorclass.py::TestNesting::*",
        ),
    ),
    (
        "mutates a fixture or parameter object that every thread shares",
        (
            # every test of these classes gets the same fixture object in all
            # threads, and many of them write to it
            "test/memmap/test_h5.py::TestH5Indexing::*",
            "test/tensorclass/test_typedtensordict.py::TestTensorDictOps::*",
            "test/memmap/test_h5.py::TestH5Serialization::test_nested_out_key_returns_root",
            "test/memmap/test_h5.py::TestH5Serialization::test_nested_set_params",
            "test/memmap/test_h5.py::TestH5Serialization::test_nested_set_tensorclass",
            "test/memmap/test_h5.py::TestH5Serialization::test_set_at_missing_key_raises_before_group",
            "test/memmap/test_h5.py::TestH5Serialization::test_set_at_value_with_new_key",
            "test/memmap/test_h5.py::TestH5Serialization::test_set_at_new_key_tensor_index_unchanged",
            "test/memmap/test_h5.py::TestH5Serialization::test_set_at_empty_slice_unchanged",
            "test/memmap/test_h5.py::TestH5Serialization::test_set_at_new_key_nested_empty_batch_size",
            "test/memmap/test_h5.py::TestH5Serialization::test_set_at_empty_or_string_value_unchanged",
            "test/nn/test_nn.py::TestEnsembleModule::test_chained_ensembles",
            "test/nn/test_nn.py::TestEnsembleModule::test_siso_forward",
            "test/nn/test_nn.py::TestFunctionalVmap::test_errors",
            "test/nn/test_nn.py::TestTDModule::test_reset_functional",
            "test/tensorclass/test_compatibility.py::TestTensorClassCompat::test_update",
            "test/tensorclass/test_compatibility.py::TestTypedTensorDictWrapping::test_update",
            "test/tensorclass/test_typedtensordict.py::TestBackends::test_del_",
            "test/tensorclass/test_typedtensordict.py::TestBackends::test_inplace_shape_ops",
            "test/tensorclass/test_typedtensordict.py::TestBackends::test_ops_lazy_source",
            "test/tensorclass/test_typedtensordict.py::TestBackends::test_pad_inplace",
            "test/tensorclass/test_typedtensordict.py::TestBackends::test_setitem",
            "test/tensorclass/test_compatibility.py::TestTensorClassCompat::test_attr_write",
        ),
    ),
    (
        "mutates a store that the fixture built once in the shared tmp_path",
        (
            # the fixtures of these classes build one store, which every
            # thread then writes to
            "test/memmap/test_zarr.py::TestZarrWriteOps::*",
            "test/memmap/test_zarr.py::TestZarrIndexing::*",
        ),
    ),
    (
        "loading resolves a locally defined class by name to the first thread's definition",
        (
            "test/tensorclass/test_tensorclass.py::TestMemmap::test_load_scenarios",
            "test/tensorclass/test_tensorclass.py::TestMemmap::test_memmap_nested_tensorclass_roundtrip",
            "test/tensorclass/test_tensorclass.py::TestMemmap::test_memmap_tensorclass_subclass_roundtrip",
            "test/tensorclass/test_tensorclass.py::TestMemmap::test_save_archive_memmapped_tensorclass_nested_tensor",
            "test/tensordict/test_generic.py::TestGeneric::test_append_memmap_tensorclass",
            "test/tensordict/test_generic.py::TestGeneric::test_safetensors_nested_lazy_stack",
            "test/tensordict/test_generic.py::TestGeneric::test_safetensors_round_trip",
            "test/tensordict/test_nameddims.py::TestNamedDims::test_memmap_load_keeps_tensorclass_names",
        ),
    ),
    (
        "runs mypy, whose cache every thread shares",
        (
            "test/tensorclass/test_typedtensordict.py::TestConstruction::test_static_field_contract",
        ),
    ),
    (
        "fills every worker of the process-wide shared executor",
        (
            "test/tensordict/test_generic.py::TestGeneric::test_consolidate_return_early_source_reuse",
        ),
    ),
)

# (reason, node ID pattern, parameter, values): the parametrizations of the
# matching tests that take one of these values
THREAD_UNSAFE_PARAMETERS = (
    (
        "the td builder enters the lazy legacy mode, which is process-wide",
        "*",
        "td_name",
        ("permute_td", "unsqueezed_td", "squeezed_td"),
    ),
    (
        "converts with a torch.__future__ flag set, which is process-wide",
        "test/nn/test_nn.py::TestTensorDictParams::*",
        "op",
        ("swap", "overwrite"),
    ),
    (
        "starts a process with fork, which is unsafe while the test's other threads run",
        "*",
        "start_method",
        ("fork",),
    ),
    (
        "torch.serialization.safe_globals allows classes for the whole process, until the first thread leaves its block",
        "test/tensordict/test_conformance.py::TestSaveLoadRoundTrip::test_round_trip",
        "path",
        ("torch_save_weights_only",),
    ),
)

# A test whose source (decorators included) calls one of these is marked: they
# set process-wide state, unless called with thread_local=True. The td builders
# enter the lazy legacy mode.
_SETTER_CALL = re.compile(
    r"\b(set_lazy_legacy|legacy_lazy_mode|set_printoptions|_?set_list_to_stack"
    r"|_?set_capture_non_tensor_stack|_?set_get_defaults_to_none"
    r"|set_interaction_type|set_exploration_type|set_composite_lp_aggregate"
    r"|set_skip_existing|_set_skip_existing_None|_set_dispatch_td_nn_modules"
    r"|set_default_dtype|set_swap_module_params_on_conversion"
    r"|set_overwrite_module_params_on_conversion|use_deterministic_algorithms"
    r"|_exclude_td_from_pytree|register_module_\w*hook"
    r"|squeezed_td|unsqueezed_td|permute_td)\(([^)]*)"
)
_TD_BUILDERS = ("squeezed_td", "unsqueezed_td", "permute_td")
# A test whose source forks: a fork while the test's other threads run can
# copy their locks held, and libraries such as filelock refuse it
_FORK_CALL = re.compile(r"\b(os\.fork|_run_in_fork_while_held)\(")
# A test that assigns a module-level global, which every thread shares
_GLOBAL_STATEMENT = re.compile(r"(?m)^\s+global\s+\w")
# A test that compiles: Dynamo hooks frame evaluation for the whole process, and
# without the GIL, a compiled call that ends in one thread can remove the hook
# while a call that starts in another thread needs it
_COMPILE_CALL = re.compile(r"\btorch\.compile\(")
_setter_reasons = {}


def _setter_reason(function):
    """The reason to mark a test whose source calls a process-wide setter, or None."""
    if function not in _setter_reasons:
        try:
            source = inspect.getsource(function)
        except (OSError, TypeError):
            source = ""
        reason = None
        for match in _SETTER_CALL.finditer(source):
            name, args = match.groups()
            if "thread_local=True" in args:
                continue
            if name in _TD_BUILDERS:
                reason = f"calls {name}, a td builder that enters the lazy legacy mode, which is process-wide"
            else:
                reason = f"calls {name}, which sets a process-wide mode"
            break
        if reason is None and _FORK_CALL.search(source):
            reason = (
                "forks the process, which is unsafe while the test's other threads run"
            )
        if reason is None and _GLOBAL_STATEMENT.search(source):
            reason = "assigns a module-level global, which every thread shares"
        if reason is None and _COMPILE_CALL.search(source):
            reason = "calls torch.compile, which is not thread-safe without the GIL"
        _setter_reasons[function] = reason
    return _setter_reasons[function]


def pytest_collection_modifyitems(config, items):
    """Mark each listed test ``thread_unsafe``, with the reason of its group."""
    reasons = {}
    patterns = []
    for reason, node_ids in THREAD_UNSAFE_TESTS:
        for node_id in node_ids:
            if "*" in node_id:
                patterns.append((node_id, reason))
            else:
                reasons[node_id] = reason
    for item in items:
        function_id = item.nodeid.split("[", 1)[0]
        reason = reasons.get(function_id)
        if reason is None:
            reason = next(
                (r for p, r in patterns if fnmatch.fnmatchcase(function_id, p)), None
            )
        if reason is None and getattr(item, "function", None) is not None:
            reason = _setter_reason(item.function)
        if reason is None and hasattr(item, "callspec"):
            reason = next(
                (
                    r
                    for r, p, name, values in THREAD_UNSAFE_PARAMETERS
                    if name in item.callspec.params
                    and item.callspec.params[name] in values
                    and fnmatch.fnmatchcase(function_id, p)
                ),
                None,
            )
        if reason is not None:
            item.add_marker(pytest.mark.thread_unsafe(reason=reason))
            item.user_properties.append(("thread_unsafe", reason))


def _fail_on_warning(function):
    """Returns ``function`` with each ``Warning`` that it raises turned into a failure.

    A filter that turns warnings into errors makes a test raise them, but
    pytest-run-parallel ignores a ``Warning`` that a test raises in a thread.
    """

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except Warning as err:
            # not an AssertionError, which some tests expect (xfail)
            raise pytest.fail.Exception(f"raised {type(err).__name__}: {err}") from err

    return wrapper


# Three races in PyTorch 2.16.0 that fail tests at random:
# - The first vmap call of a process registers kernels. Two threads that make it at
#   the same time can both register them, with a warning, so the first call is here.
torch.func.vmap(torch.neg)(torch.zeros(1))
# - Without the GIL, a thread can get the Python wrapper of a JIT type while another
#   thread is still making it, and raise a RuntimeError (pybind/pybind11#6353).
#   PyTorch reads the types in an operator's schema when the operator is first used,
#   for example on a jagged nested tensor. A wrapper that nothing holds is freed, and
#   made again at the next read, so this list keeps those of all arguments and returns.
_jit_types = [
    value.type
    for schema in torch._C._jit_get_all_schemas()
    for value in (*schema.arguments, *schema.returns)
]
# - Without the GIL, two threads that each register a hook can get the same hook id
#   (pytorch/pytorch#210980). If the module of one of them has a hook with this id,
#   the new hook replaces it. A copy of a hook handle also changes the counter of the
#   ids, without this lock, but no test copies one.
_hook_id_lock = threading.Lock()
_init_handle = torch.utils.hooks.RemovableHandle.__init__


def _init_handle_locked(self, *args, **kwargs):
    if torch.compiler.is_dynamo_compiling():
        return _init_handle(self, *args, **kwargs)
    with _hook_id_lock:
        return _init_handle(self, *args, **kwargs)


torch.utils.hooks.RemovableHandle.__init__ = _init_handle_locked

_wrap_function_parallel = pytest_run_parallel.plugin.wrap_function_parallel
pytest_run_parallel.plugin.wrap_function_parallel = lambda function, *args: (
    _wrap_function_parallel(_fail_on_warning(function), *args)
)


@pytest.hookimpl(trylast=True)
def pytest_collection_finish(session):
    """Record why pytest-run-parallel itself runs a test in one thread."""
    reasons = session.config.pluginmanager.get_plugin("_run-parallel").thread_unsafe
    for item in session.items:
        if item.nodeid in reasons and "thread_unsafe" not in dict(item.user_properties):
            item.user_properties.append(("thread_unsafe", reasons[item.nodeid]))


# What the summary reports: the number of cases per one-thread reason (None: the
# case ran in several threads), and the (node ID, change) of each leak
_cases = collections.Counter()
_leaks = []


def pytest_runtest_logreport(report):
    if report.when == "call" and not report.skipped:
        _cases[dict(report.user_properties).get("thread_unsafe")] += 1
    elif report.when == "teardown":
        for name, value in report.user_properties:
            if name == "leaked_state":
                _leaks.append((report.nodeid, value))


@pytest.hookimpl(trylast=True)
def pytest_terminal_summary(terminalreporter, config):
    threads = config.getoption("parallel_threads")
    terminalreporter.section("tests in threads")
    in_threads = _cases.pop(None, 0)
    terminalreporter.line(
        f"{in_threads} cases ran in {threads} threads at once, {_cases.total()} in one:"
    )
    for reason, count in _cases.most_common():
        terminalreporter.line(f"{count:7d}  {reason}")
    terminalreporter.line(
        f"{len(_leaks)} cases left a process-wide state changed, which was restored:"
    )
    for nodeid, change in _leaks:
        terminalreporter.line(f"  {nodeid}  {change}")


def _global(module, name, label=None):
    return (
        label or f"{module.__name__}.{name}",
        lambda: getattr(module, name),
        lambda value: setattr(module, name, value),
    )


def _value(label, holder):
    # a threading.local flag: its value in the thread that runs the hooks
    return label, lambda: holder.value, lambda value: setattr(holder, "value", value)


def _dict(name, d):
    def restore(value):
        d.clear()
        d.update(value)

    return name, lambda: dict(d), restore


def _mode(name, manager):
    # the process-wide mode, not this thread's view of it
    return name, lambda: manager._mode, lambda value: setattr(manager, "_mode", value)


def _env(name):
    def restore(value):
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value

    return f"os.environ[{name!r}]", lambda: os.environ.get(name), restore


_torch_module = torch.nn.modules.module
# tensordict.tensorclass is the decorator, which hides the module
_tensorclass_module = importlib.import_module("tensordict.tensorclass")

# (name, get, restore) of each process-wide state that a test can leave changed
_leak_guard_states = [
    _global(tensordict._utils_options, "_LAZY_OP"),
    _global(tensordict._utils_options, "_LIST_TO_STACK"),
    _global(tensordict._utils_options, "_CAPTURE_NONTENSOR_STACK"),
    _dict("tensordict print options", tensordict._utils_options._REPR_OPTIONS),
    _env("LAZY_LEGACY_OP"),
    _env("LIST_TO_STACK"),
    _env("CAPTURE_NONTENSOR_STACK"),
    _global(tensordict.base, "_GET_DEFAULTS_TO_NONE"),
    _value(
        "tensordict.tensorclass._BREAK_ON_MEMMAP", _tensorclass_module._BREAK_ON_MEMMAP
    ),
    _value(
        "tensordict._utils_options._CAPTURE_IN_THREAD",
        tensordict._utils_options._CAPTURE_IN_THREAD,
    ),
    _mode("interaction type", tensordict.nn.probabilistic._interaction_type),
    _mode("skip existing", tensordict.nn.utils._skip_existing),
    _mode("composite_lp_aggregate", tensordict.nn.utils._composite_lp_aggregate),
    _mode("dispatch of nn modules", tensordict.nn.utils._dispatch_tdnn_modules),
    ("torch default dtype", torch.get_default_dtype, torch.set_default_dtype),
    (
        "torch swap_module_params_on_conversion",
        torch.__future__.get_swap_module_params_on_conversion,
        torch.__future__.set_swap_module_params_on_conversion,
    ),
    (
        "torch overwrite_module_params_on_conversion",
        torch.__future__.get_overwrite_module_params_on_conversion,
        torch.__future__.set_overwrite_module_params_on_conversion,
    ),
    (
        "torch deterministic algorithms",
        lambda: (
            torch.are_deterministic_algorithms_enabled(),
            torch.is_deterministic_algorithms_warn_only_enabled(),
        ),
        lambda value: torch.use_deterministic_algorithms(value[0], warn_only=value[1]),
    ),
    (
        "torch print options",
        lambda: dict(vars(torch._tensor_str.PRINT_OPTS)),
        lambda value: vars(torch._tensor_str.PRINT_OPTS).update(value),
    ),
    # runpy replaces it while it runs a script. A process that multiprocessing
    # spawns first runs the file of this module: if a script that raises is left
    # here, a Pool starts new processes forever
    (
        "sys.modules['__main__']",
        lambda: sys.modules["__main__"],
        lambda value: operator.setitem(sys.modules, "__main__", value),
    ),
    # torch.fx tracing patches these for the whole process
    _global(torch.nn.Module, "__call__", "torch.nn.Module.__call__"),
    _global(torch.nn.Module, "__getattr__", "torch.nn.Module.__getattr__"),
    *(
        _dict(f"torch.nn.modules.module.{name}", getattr(_torch_module, name))
        for name in (
            "_global_module_registration_hooks",
            "_global_parameter_registration_hooks",
            "_global_buffer_registration_hooks",
            "_global_forward_pre_hooks",
            "_global_forward_hooks",
            "_global_backward_pre_hooks",
            "_global_backward_hooks",
        )
    ),
]
_leak_guard_before = []


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    """Snapshot the process-wide states before the test and its fixtures."""
    _leak_guard_before[:] = [get() for _, get, _ in _leak_guard_states]


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_teardown(item, nextitem):
    """Restore the states that the test changed, and record each change."""
    try:
        return (yield)
    finally:
        for (name, get, restore), before in zip(_leak_guard_states, _leak_guard_before):
            after = get()
            if after != before:
                restore(before)
                if isinstance(before, dict):
                    changed = [
                        k
                        for k in before.keys() | after.keys()
                        if before.get(k) != after.get(k)
                    ]
                    before = {k: before.get(k) for k in changed}
                    after = {k: after.get(k) for k in changed}
                item.user_properties.append(
                    ("leaked_state", f"{name}: {before!r} -> {after!r}")
                )
