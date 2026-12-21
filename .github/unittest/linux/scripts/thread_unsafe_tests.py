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
"""

from __future__ import annotations

import fnmatch
import importlib
import inspect
import os
import re

import pytest
import tensordict._utils_options
import tensordict.base
import tensordict.nn.probabilistic
import tensordict.nn.utils
import torch
import torch.__future__
import torch._tensor_str
import torch.nn.modules.module

# (reason, node IDs or patterns), grouped by what the threads would share.
THREAD_UNSAFE_TESTS = (
    (
        "torch.compile and torch.export keep process-wide state (dynamo guards and caches, the proxy mode stack)",
        (
            "test/compile/test_compile.py::*",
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
        "sets the lazy legacy mode, which is process-wide",
        (
            "test/tensordict/test_generic.py::TestGeneric::test_inferred_view_size_zero_size_dim",
            "test/tensordict/test_generic.py::TestGeneric::test_permute_exceptions",
            "test/tensordict/test_generic.py::TestGeneric::test_stack_lazy_views",
            "test/tensordict/test_methods.py::TestTensorDicts::test_movedim_decorator",
            "test/tensordict/test_methods.py::TestTensorDicts::test_permute_decorator",
            "test/tensordict/test_methods.py::TestTensorDicts::test_set_lazy_legacy",
            "test/tensordict/test_methods.py::TestTensorDicts::test_squeeze",
            "test/tensordict/test_methods.py::TestTensorDicts::test_squeeze_decorator",
            "test/tensordict/test_methods.py::TestTensorDicts::test_squeeze_with_none",
            "test/tensordict/test_methods.py::TestTensorDicts::test_swapaxes",
            "test/tensordict/test_methods.py::TestTensorDicts::test_transpose",
            "test/tensordict/test_methods.py::TestTensorDicts::test_transpose_decorator",
            "test/tensordict/test_methods.py::TestTensorDicts::test_transpose_decorator_keywords",
            "test/tensordict/test_methods.py::TestTensorDicts::test_transpose_legacy",
            "test/tensordict/test_methods.py::TestTensorDicts::test_unsqueeze",
            "test/tensordict/test_methods.py::TestTensorDicts::test_unsqueeze_decorator",
            "test/tensordict/test_methods.py::TestTensorDicts::test_view",
            "test/tensordict/test_methods.py::TestTensorDicts::test_view_decorator",
            "test/tensordict/test_misc.py::TestTensorDictsRequiresGrad::test_view",
            "test/utils/test_utils_options_split.py::test_set_lazy_legacy_is_deprecated",
            "test/tensordict/test_conformance.py::TestContainersMatchDense::test_ops",
            "test/tensordict/test_methods.py::TestTensorDicts::test_movedim",
            "test/tensordict/test_methods.py::TestTensorDicts::test_permute_applied_twice",
            "test/tensordict/test_misc.py::TestTensorDictsRequiresGrad::test_squeeze",
            "test/tensordict/test_methods.py::TestTensorDicts::test_unsqueeze_legacy",
            "test/tensordict/test_methods.py::TestTensorDicts::test_view_legacy",
            "test/tensordict/test_methods.py::TestTensorDicts::test_squeeze_legacy",
            "test/tensordict/test_methods.py::TestTensorDicts::test_squeeze_with_none_legacy",
            "test/tensordict/test_generic.py::TestGeneric::test_permute_applied_twice",
            "test/tensordict/test_generic.py::TestGeneric::test_permute_exceptions_legacy",
            "test/tensordict/test_generic.py::TestGeneric::test_inplace_reshape_repeat_interleave_legacy_lazy_view_raises",
        ),
    ),
    (
        "sets a tensordict mode that is process-wide (interaction type, composite_lp_aggregate, ...)",
        (
            "test/nn/test_nn.py::TestCompositeDist::test_entropy_aggregate_probabilities_deprecated",
            "test/nn/test_nn.py::TestCompositeDist::test_prob_module_joint_sample_and_log_prob",
            "test/nn/test_nn.py::TestCompositeDist::test_prob_module_legacy",
            "test/nn/test_nn.py::TestCompositeDist::test_prob_module_log_prob_key_clashes_with_sample",
            "test/nn/test_nn.py::TestCompositeDist::test_prob_module_log_prob_keys_next_to_samples",
            "test/nn/test_nn.py::TestCompositeDist::test_prob_module_nested_legacy",
            "test/nn/test_nn.py::TestCompositeDist::test_prob_module_seq_legacy",
            "test/nn/test_nn.py::TestCompositeDist::test_prob_module_seq_nested_legacy",
            "test/nn/test_nn.py::TestCompositeDist::test_prob_module_seq_scores_preset_samples",
            "test/nn/test_nn.py::TestCompositeDist::test_sample_and_log_prob",
            "test/nn/test_nn.py::TestCompositeDist::test_set_composite_lp_aggregate_build_and_get",
            "test/nn/test_nn.py::TestInteractionType::test_base",
            "test/nn/test_nn.py::TestInteractionType::test_process_wide_default",
            "test/nn/test_nn.py::TestSIM::test_dec",
            "test/nn/test_nn.py::TestSkipExisting::test_global",
            "test/nn/test_nn.py::TestSkipExisting::test_global_with_module",
            "test/nn/test_nn.py::TestSkipExisting::test_tdmodule",
            "test/nn/test_nn.py::TestSkipExisting::test_tdseq",
            "test/nn/test_nn.py::TestSkipExisting::test_nested_sequence_restores_mode",
            "test/nn/test_nn.py::TestSkipExisting::test_exception_restores_mode",
            "test/nn/test_nn.py::TestTDSequence::test_probtdseq_log_prob_key_composite",
            "test/tensorclass/test_tensorclass.py::TestTensorClass::test_indexing",
            "test/tensorclass/test_tensorclass.py::TestTensorClass::test_pickle_consolidate",
            "test/tensorclass/test_tensorclass.py::TestTensorClass::test_weakref_attr",
            "test/tensordict/test_errors.py::TestErrors::test_error_get",
            "test/tensordict/test_errors.py::TestErrors::test_set_get_defaults_to_none_is_deprecated",
            "test/tensordict/test_nontensor.py::TestNonTensorData::test_nontensorstack_advanced_index_fast_path_taken",
            "test/tensordict/test_nontensor.py::TestNonTensorData::test_stack",
            "test/utils/test_utils_options_split.py::test_set_capture_non_tensor_stack_true_is_deprecated",
            "test/nn/test_nn.py::TestProbabilisticTensorDictModule::test_joint_sample_and_log_prob",
            "test/nn/test_nn.py::TestTDModule::test_dispatch_deactivate",
            "test/nn/test_nn.py::TestTDModule::test_dispatch_deactivate_restores_mode",
            "test/nn/test_nn.py::TestTDModule::test_dispatch_tensordict_reads_source",
            "test/nn/test_nn.py::TestTDSequence::test_probtdseq_log_prob_aggregate_changed_after_init",
            "test/nn/test_nn.py::TestTDSequence::test_probtdseq_log_prob_custom_keys",
            "test/nn/test_nn.py::TestTDSequence::test_probtdseq_log_prob_key",
            "test/nn/test_nn.py::TestTDSequence::test_probtdseq_log_prob_stored_samples",
            "test/nn/test_nn.py::TestTDSequence::test_probtdseq_log_prob_stored_samples_unchanged",
            "test/nn/test_nn.py::TestTDSequence::test_probtdseq_nested_seq_dist",
            "test/tensorclass/test_tensorclass.py::TestTensorClass::test_setitem",
            "test/tensorclass/test_tensorclass.py::TestTensorClass::test_stack",
            "test/utils/test_utils_options_split.py::test_context_options_share_state",
            "test/utils/test_utils_options_split.py::test_set_list_to_stack_false_is_deprecated",
            "test/tensorclass/test_tensorclass.py::TestTensorClass::test_get_default_set_get_defaults_to_none",
            "test/nn/test_nn.py::TestTDModule::test_dispatch_tensordict_keyword",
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
        "sets print options, which are process-wide",
        (
            "test/tensorclass/test_tensorclass.py::TestTensorClass::test_field_repr_false",
            "test/tensordict/test_generic.py::TestGeneric::test_tensordict_prealloc_nested",
            "test/tensordict/test_repr.py::TestCompactRepr::test_compact_default_containers",
            "test/tensordict/test_repr.py::TestCompactRepr::test_compact_default_on",
            "test/tensordict/test_repr.py::TestCompactRepr::test_compact_detailed_only_option_turns_compact_off",
            "test/tensordict/test_repr.py::TestCompactRepr::test_compact_show_grad_shows_requires_grad",
            "test/tensordict/test_repr.py::TestCompactRepr::test_compact_sort_keys",
            "test/tensordict/test_repr.py::TestCompactRepr::test_mixed_lazy_stack_every_display",
            "test/tensordict/test_repr.py::TestHtmlRepr::test_html_compact_ignores_detailed_options",
            "test/tensordict/test_repr.py::TestHtmlRepr::test_html_option",
            "test/tensordict/test_repr.py::TestPrintEveryContainer::test_print_h5_enum_as_non_tensor",
            "test/tensordict/test_repr.py::TestPrintEveryContainer::test_print_h5_uint64_element_view",
            "test/tensordict/test_repr.py::TestSetPrintoptions::test_decorator_usage",
            "test/tensordict/test_repr.py::TestSetPrintoptions::test_global_set",
            "test/tensordict/test_repr.py::TestSetPrintoptions::test_hide_batch_size",
            "test/tensordict/test_repr.py::TestSetPrintoptions::test_hide_device",
            "test/tensordict/test_repr.py::TestSetPrintoptions::test_hide_field_is_shared",
            "test/tensordict/test_repr.py::TestSetPrintoptions::test_hide_is_shared",
            "test/tensordict/test_repr.py::TestSetPrintoptions::test_hide_multiple",
            "test/tensordict/test_repr.py::TestSetPrintoptions::test_lazy_stacked_respects_options",
            "test/tensordict/test_repr.py::TestSetPrintoptions::test_show_grad",
            "test/tensordict/test_repr.py::TestSetPrintoptions::test_show_is_contiguous",
            "test/tensordict/test_repr.py::TestSetPrintoptions::test_show_is_view",
            "test/tensordict/test_repr.py::TestSetPrintoptions::test_show_storage_size",
            "test/tensordict/test_repr.py::TestSetPrintoptions::test_sort_keys_callable",
            "test/tensordict/test_repr.py::TestSetPrintoptions::test_sort_keys_restores",
            "test/tensordict/test_repr.py::TestSetPrintoptions::test_verbose_false",
            "test/tensordict/test_repr.py::TestSetPrintoptions::test_verbose_false_explicit_override",
            "test/tensordict/test_repr.py::TestSetPrintoptions::test_verbose_false_restores",
            "test/utils/test_utils.py::test_parse_tensor_dict_string_lazy_exclusive_keys",
            "test/utils/test_utils.py::test_parse_tensor_dict_string_round_trip",
            "test/tensordict/test_repr.py::TestHtmlRepr::test_html_detailed_text_when_not_compact",
            "test/tensordict/test_repr.py::TestSetPrintoptions::test_sort_keys_insertion",
            "test/tensordict/test_repr.py::TestSetPrintoptions::test_tensorclass_respects_options",
            "test/utils/test_utils_options_split.py::test_printoptions_share_state",
            "test/tensorclass/test_tensorclass.py::TestTensorClass::test_none_field_is_missing_key",
            "test/utils/test_utils.py::test_parse_tensor_dict_string_unparsable_field",
            "test/tensordict/test_repr.py::TestSetPrintoptions::test_hide_dtype",
            "test/tensordict/test_repr.py::TestSetPrintoptions::test_plain_mode_complex",
            "test/tensordict/test_repr.py::TestCompactRepr::test_compact_shape_only",
            "test/tensordict/test_repr.py::TestHtmlRepr::test_html_follows_options",
            "test/tensordict/test_generic.py::TestGeneric::test_update_fast_path_matches_general",
            "test/tensorclass/test_tensorclass.py::TestSubClassing::test_subclassing_default_operators",
        ),
    ),
    (
        "sets the default dtype, which is process-wide",
        (
            "test/tensordict/test_generic.py::TestGeneric::test_set_tuple_no_warning",
            "test/tensordict/test_generic.py::TestGeneric::test_set_tuple_of_numbers_dtype",
        ),
    ),
    (
        "sets swap_module_params_on_conversion, which is process-wide",
        (
            "test/nn/test_nn.py::TestTensorDictParams::test_apply_keeps_leaves",
            "test/nn/test_nn.py::TestTensorDictParams::test_load_state_dict_assign_locked",
            "test/nn/test_nn.py::TestTensorDictParams::test_load_state_dict_assign_raises_swap",
            "test/nn/test_nn.py::TestTensorDictParams::test_load_state_dict_not_a_leaf_swap",
            "test/nn/test_nn.py::TestTensorDictParams::test_load_state_dict_swap_alias",
            "test/nn/test_nn.py::TestTensorDictParams::test_load_state_dict_swap_leaf_holder",
            "test/nn/test_nn.py::TestTensorDictParams::test_load_state_dict_swap_loads_refused_again",
            "test/nn/test_nn.py::TestTensorDictParams::test_load_state_dict_swap_locked",
            "test/nn/test_nn.py::TestTensorDictParams::test_load_state_dict_swap_locked_hook_reports",
            "test/nn/test_nn.py::TestTensorDictParams::test_load_state_dict_swap_locked_pre_hooks",
            "test/nn/test_nn.py::TestTensorDictParams::test_load_state_dict_swap_locked_raises",
            "test/nn/test_nn.py::TestTensorDictParams::test_load_state_dict_swap_nested_locked_raises",
            "test/nn/test_nn.py::TestTensorDictParams::test_load_state_dict_swap_param_method",
            "test/nn/test_nn.py::TestTensorDictParams::test_load_state_dict_swap_quoted_name",
            "test/nn/test_nn.py::TestTensorDictParams::test_load_state_dict_swap_subclass",
            "test/nn/test_nn.py::TestTensorDictParams::test_load_state_dict_vmap",
            "test/nn/test_nn.py::TestTensorDictParams::test_apply_none_buffer",
            "test/nn/test_nn.py::TestTensorDictParams::test_apply_none_buffer_and_other_overwrite_buffers",
        ),
    ),
    (
        "registers a global module or parameter registration hook",
        (
            "test/nn/test_nn.py::TestToModule::test_partial_swap_registration_order",
            "test/nn/test_nn.py::TestToModule::test_to_module_plain_tensor_matches_general_path",
        ),
    ),
    (
        "seeds the process-wide RNG and expects fixed values",
        (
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
            "test/nn/test_nn.py::TestProbabilisticTensorDictModule::test_generator_advances_in_place",
            "test/nn/test_nn.py::TestProbabilisticTensorDictModule::test_generator_independent_streams",
            "test/nn/test_nn.py::TestProbabilisticTensorDictModule::test_generator_td_key_int_seed_writeback",
            "test/nn/test_nn.py::TestProbabilisticTensorDictModule::test_torch_dist_sample_then_log_prob",
            "test/nn/test_nn.py::TestProbabilisticTensorDictModule::test_generator_categorical_uses_sample_path",
            "test/nn/test_nn.py::TestProbabilisticTensorDictModule::test_generator_in_sequential",
            "test/nn/test_nn.py::TestProbabilisticTensorDictModule::test_generator_int_seed_equivalent_to_generator",
            "test/nn/test_nn.py::TestProbabilisticTensorDictModule::test_generator_module_level_generator",
            "test/nn/test_nn.py::TestProbabilisticTensorDictModule::test_generator_no_overhead_when_unset",
            "test/nn/test_nn.py::TestProbabilisticTensorDictModule::test_generator_td_key_generator_form",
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
            "test/tensordict/test_generic.py::TestGeneric::test_mask_expanded_once_per_leaf_shape",
            "test/tensordict/test_generic.py::TestGeneric::test_operand_with_grad_expanded_per_leaf",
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
            "test/tensordict/test_tabular.py::test_tabular_module_is_deprecated",
            "test/utils/test_utils.py::test_C_module_is_deprecated",
            "test/utils/test_utils.py::test_future_warning_once_per_call_site",
            "test/utils/test_utils.py::test_warning_once_per_call_site",
            "test/nn/test_functorch.py::TestPyTree::test_pytree_non_tensor_stack_equal_warning_points_to_caller",
        ),
    ),
    (
        "mutates a fixture or parameter object that every thread shares",
        (
            "test/memmap/test_h5.py::TestH5Indexing::test_popitem",
            "test/memmap/test_h5.py::TestH5Indexing::test_subtd_rename_on_locked_h5",
            "test/memmap/test_h5.py::TestH5Serialization::test_nested_out_key_returns_root",
            "test/memmap/test_h5.py::TestH5Serialization::test_nested_set_params",
            "test/memmap/test_h5.py::TestH5Serialization::test_nested_set_tensorclass",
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
            "test/tensorclass/test_typedtensordict.py::TestTensorDictOps::test_is_locked_setter_erases_cache",
            "test/tensorclass/test_typedtensordict.py::TestTensorDictOps::test_shape_op_inplace_returns_self",
            "test/tensorclass/test_compatibility.py::TestTensorClassCompat::test_attr_write",
        ),
    ),
    (
        "mutates a store that the fixture built once in the shared tmp_path",
        (
            "test/memmap/test_zarr.py::TestZarrWriteOps::test_create_nested",
            "test/memmap/test_zarr.py::TestZarrWriteOps::test_create_nested_existing",
            "test/memmap/test_zarr.py::TestZarrWriteOps::test_create_nested_read_only",
            "test/memmap/test_zarr.py::TestZarrWriteOps::test_del",
            "test/memmap/test_zarr.py::TestZarrWriteOps::test_del_existing_key_does_not_warn",
            "test/memmap/test_zarr.py::TestZarrWriteOps::test_inplace_methods_write",
            "test/memmap/test_zarr.py::TestZarrWriteOps::test_inplace_methods_write_lazy_stack",
            "test/memmap/test_zarr.py::TestZarrWriteOps::test_inplace_methods_write_nested_lazy_stack",
            "test/memmap/test_zarr.py::TestZarrWriteOps::test_inplace_read_only_warns",
            "test/memmap/test_zarr.py::TestZarrWriteOps::test_nested_out_key_returns_root",
            "test/memmap/test_zarr.py::TestZarrWriteOps::test_nested_set_tensorclass",
            "test/memmap/test_zarr.py::TestZarrWriteOps::test_pop_nested",
            "test/memmap/test_zarr.py::TestZarrWriteOps::test_rename_key",
            "test/memmap/test_zarr.py::TestZarrWriteOps::test_rename_key_inside_old_key",
            "test/memmap/test_zarr.py::TestZarrWriteOps::test_rename_key_locked_warns",
            "test/memmap/test_zarr.py::TestZarrWriteOps::test_rename_nested_group",
            "test/memmap/test_zarr.py::TestZarrWriteOps::test_set_replace_warns",
            "test/memmap/test_zarr.py::TestZarrWriteOps::test_nested_set_params",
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
    r"|set_json_backend|_exclude_td_from_pytree|register_module_\w*hook"
    r"|squeezed_td|unsqueezed_td|permute_td)\(([^)]*)"
)
_TD_BUILDERS = ("squeezed_td", "unsqueezed_td", "permute_td")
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


def _global(module, name, label=None):
    return (
        label or f"{module.__name__}.{name}",
        lambda: getattr(module, name),
        lambda value: setattr(module, name, value),
    )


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
    _global(_tensorclass_module, "_BREAK_ON_MEMMAP"),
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
