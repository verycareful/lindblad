# Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
# SPDX-License-Identifier: LicenseRef-Lindblad-2.3
#
# This file is part of the Lindblad Quantum Computing Framework and is
# licensed under the Lindblad Software License Agreement, Version 2.3. The
# full text is in the LICENSE file at the root of the repository. Free for
# non-commercial and academic use; commercial use requires a separate
# Commercial License Agreement with the Author.

# Tests CMakeLists.txt

# Register all test source files
set(LINDBLAD_TEST_SOURCES
    test_gates.cpp
    test_circuit.cpp
    test_simulators.cpp
    test_noise.cpp
    test_operators.cpp
    test_transpiler.cpp
    test_maqaoa.cpp
    test_maqaoa_noisy.cpp
    test_maqaoa_5qubit.cpp
    test_maqaoa_microgrid.cpp
    test_integration.cpp
    test_classic_algorithms.cpp
    test_simulators_r130.cpp
    test_mps_sim.cpp
    test_gates_extended.cpp
    test_operators_qi.cpp
    test_ising.cpp
    test_feedforward_qft.cpp
    test_qudit_bv.cpp
    test_qudit_algorithms.cpp
    test_qudit_simulators.cpp
    test_bug_regression.cpp
    test_primitives.cpp
    test_dag.cpp
    test_qasm_parser.cpp
    test_shor.cpp
    test_qft_convention.cpp
    test_qasm3_parser.cpp
    test_visualiser_layout.cpp
    test_visualiser_catalogue.cpp
    test_visualiser_format.cpp
    test_visualiser_palette.cpp
    test_visualiser_folding.cpp
    test_visualiser_ascii_fixtures.cpp
    test_visualiser_svg_fixtures.cpp
    test_visualiser_latex_fixtures.cpp
    test_visualiser_html_fixtures.cpp
    test_visualiser_file_io.cpp
    test_qudit_r1111.cpp
    test_audit_2026_06_11.cpp
    test_r1121_types.cpp
    test_r1121_statevector.cpp
    test_r1121_gates_matrices.cpp
    test_r1121_circuit_api.cpp
    test_r1121_circuit_serialization.cpp
    test_r1121_dag_api.cpp
    test_r1121_exec_semantics.cpp
    test_r1121_noise_channels.cpp
    test_r1121_noise_model.cpp
    test_r1121_operators.cpp
    test_r1121_quantum_info.cpp
    test_r1121_clifford_tableau.cpp
    test_r1121_mps_state.cpp
    test_r1121_coupling_topologies.cpp
    test_r1121_passes_individual.cpp
    test_r1121_primitives.cpp
    test_r1121_backend.cpp
    test_r1121_qudit_core.cpp
    test_r1121_qudit_dm_mps.cpp
    test_r1121_qudit_noise_clifford.cpp
    test_r1121_algorithms_e2e.cpp
    test_r1121_viz_options.cpp
    test_r1121_passes_more.cpp
    test_r1121_symbol_gaps.cpp
    test_r1122_fill_simulators.cpp
    test_r1122_fill_transpiler.cpp
    test_r1122_fill_algorithms.cpp
    test_r1122_fill_frontends.cpp
    test_r1131_structured_ops.cpp
    test_r1131_cow_matrix.cpp
    test_r1131_estimator_grouping.cpp
    test_r1131_mps.cpp
    test_r1131_dm.cpp
    test_r1131_kernels.cpp
    test_r1131_clifford.cpp
    test_r1131_qudit.cpp
    test_r1131_algorithms.cpp
    test_r1131_transpiler.cpp
    test_r1141_corpus.cpp
    test_r1141_corpus_semantics.cpp
    test_r1151_routing_regression.cpp
    test_diag_r1160_mps_shor.cpp
    test_diag_r1160_strictfp.cpp
    test_r1161_qudit_mps_stress.cpp
    test_r1171_sv_fusion.cpp
    test_r1171_hw_info.cpp
    test_r1171_dm_superop.cpp
    test_r1181_structured_lowering.cpp
    test_r1181_export_roundtrip.cpp
    test_r1182_ccx_floor.cpp
    test_r1191_sv_gate_validation.cpp
    test_r1191_dm_validation.cpp
    test_r1191_mps_validation.cpp
    test_r1191_clifford_validation.cpp
    test_r1191_qudit_validation.cpp
    test_r1191_preflight.cpp
    test_r1201_constants.cpp
    test_r1201_constants_tu2.cpp
    test_r1201_strict_fp.cpp
    test_r1201_strict_fp_nofast.cpp
    test_r1201_truncation.cpp
    test_r1201_qaoa_validity.cpp
    test_r1211_validation_core.cpp
    test_r1211_warning_channel.cpp
    test_r1211_sv_physical.cpp
    test_r1211_dm_physical.cpp
    test_r1211_mps_physical.cpp
    test_r1211_qudit_physical.cpp
    test_r1211_propagation.cpp
    test_r1211_synthesized.cpp
    test_r1211_margins.cpp
    test_r1211_backfill_r120.cpp
    test_r1212_guards.cpp
    r1211_reference_residuals_strictfp.cpp
    test_r1213_residual_stability.cpp
    test_r1214_kak_diagnostic.cpp
    test_r1221_policy_at_point_of_use.cpp
    test_r1221_qasm_unitary.cpp
    test_r1221_constants_rule.cpp
    test_r1222_kernel_policy_rule.cpp
    test_r1222_conditional_export.cpp
    test_v11231_normalization_policy.cpp
    test_v11231_norm_sums.cpp
    test_v11231_tolerance_rules.cpp
    test_v11231_svd_ladder.cpp
    test_v11241_eigen_backend.cpp
    test_v11241_storage.cpp
    test_v11241_unitary_repair.cpp
    test_v11241_truncation.cpp
    test_v11241_seam_rules.cpp
    test_eigen_svd_pin.cpp
    test_v11242_repair_reach.cpp
    test_v11251_clifford_gates.cpp
    test_v11251_clifford_transpose.cpp
    test_v11251_clifford_slab.cpp
    test_v11251_clifford_sampling.cpp
    test_v11251_clifford_failloud.cpp
    test_v11251_clifford_random.cpp
    test_v11261_anchors.cpp
    test_v11261_anchor_failures.cpp
    test_v11261_preflight_contract.cpp
    test_v11261_initial_state.cpp
    test_v11261_knobs.cpp
    test_v11261_bundle.cpp
    test_v11261_observers.cpp
    test_v11261_entropy.cpp
    test_v11261_stabilizer_dense.cpp
    test_v11261_purity.cpp
    test_v11262_preflight.cpp
    test_v11262_initial_cost.cpp
    test_v11262_mps_truncation.cpp
    test_v11262_noise_width.cpp
    test_v11271_policy_grid.cpp
    test_v11271_repair_impossible.cpp
    test_v11271_validation_serialisation.cpp
    test_v11272_ignore_dispatch.cpp
    test_v11271_mixer_dispatch.cpp
    test_v11281_bond_saturation.cpp
    test_v11281_svd_selection.cpp
    test_v11281_svd_time.cpp
    test_v11281_theta_harvest.cpp
    test_v11282_profile_totals.cpp
    test_v11282_rebuild_kernel.cpp
    test_v11282_gram_floor.cpp
    test_V11283_algos.cpp
    test_v11291_optimizer_seam.cpp
    test_v11291_variational.cpp
    test_v11291_svd_kernels.cpp
    test_v11291_clifford_ising.cpp
    test_v11291_qasm_conditions.cpp
    test_v11291_scheduling.cpp
    test_v11292_observable_width.cpp
    test_v11292_qasm_operands.cpp
    test_v11292_optimizer_seam.cpp
    test_v11292_mps_two_qubit_order.cpp
    test_v11292_pauli_rules.cpp
    test_v11292_maqaoa_gammas.cpp
    test_v11301_qr_seam.cpp
    test_v11301_canonical_form.cpp
    test_v11301_qudit_canonical_form.cpp
    test_v11301_fidelity_figures.cpp
    test_v11301_sampling.cpp
    test_v11302_unchecked_gates.cpp
    test_v11302_normalised_draws.cpp
    test_v11302_reset_sampling.cpp
    test_v11302_thread_cap.cpp
    v11311_failed_run_env.cpp
    test_v11311_errors.cpp
    test_v11311_preflight.cpp
    test_v11311_limits.cpp
    test_v11311_algorithms.cpp
    test_v11311_failed_run.cpp
    test_v11311_failed_run_io.cpp
    test_v11311_failure_point.cpp
    test_v11311_json.cpp
    test_v11311_svd_settings.cpp
    test_v11312_locale.cpp
    test_v11312_estimator_cache.cpp
    test_v11312_qasm2_expressions.cpp
    test_v11313_reproducibility.cpp
    test_v11313_type_names.cpp
    test_v11321_shot_rng.cpp
    test_v11321_shot_chunks.cpp
    test_v11321_shot_counts.cpp
    test_v11321_shot_team.cpp
    test_v11321_shot_model.cpp
    test_v11321_sv_shots.cpp
    test_v11321_dm_shots.cpp
    test_v11321_clifford_shots.cpp
    test_v11321_mps_shots.cpp
    test_v11321_shot_counting.cpp
    test_v11321_observer_teams.cpp
    test_v11321_observer_clone.cpp
    test_v11321_observer_failure.cpp
    test_v11321_sv_loops.cpp
    test_v11321_portable_lanes.cpp
    test_v11321_sv_kernels.cpp
    test_v11321_collapse.cpp
    test_v11321_state_sampler.cpp
    test_v11321_expectation.cpp
    test_v11321_fusion.cpp
    test_v11321_dm_kernels.cpp
    test_v11321_memory_budget.cpp
    test_v11321_hw_topology.cpp
    test_v11321_threading_costs.cpp
    test_v11321_team_model.cpp
    test_v11321_dm_team.cpp
    test_v11321_execution_report.cpp
    test_v11321_phase_times.cpp
    test_v11321_settle_rules.cpp
    test_v11321_sampling_settle.cpp
    test_v11321_placement.cpp
    test_v11321_give_way.cpp
    test_v11321_backend_options.cpp
    test_v11323_validity_predicates.cpp
    test_v11330_operand_sizes.cpp
    test_v11330_kak.cpp
    test_v11330_gate_analysis.cpp
    test_v11330_transfer_matrix.cpp
    test_v11330_random_unitary.cpp
    test_v11330_linalg.cpp
    test_v11331_references.cpp
    test_v11331_gate_sweeps.cpp
    test_v11331_linalg_sweeps.cpp
    test_v11331_existing.cpp
    test_v11331_density_matrix.cpp
    test_v11332_mps_loss.cpp
    test_v11332_qudit_mps_loss.cpp
    test_v11340_joint_diagonalise.cpp
    test_v11340_concurrence_canonical.cpp
    test_v11340_gate_states.cpp
    test_v11340_state_analysis.cpp
    test_v11340_phase_system.cpp
    test_v11340_standard_form.cpp
    test_v11340_lu_axes.cpp
    test_v11340_lu_equivalence.cpp
    v11321_helpers.cpp
)

# The R.1.16.0 diagnostic's strict leg. This flag governs the file's OWN
# arithmetic: its report reading and its assertions evaluate under IEEE
# semantics while its twin, test_diag_r1160_mps_shor.cpp, compiles the same
# shared helpers under the project-wide -ffast-math.
#
# It does NOT hand Eigen strict semantics, and no per-file flag can. Eigen is
# header-only, so its instantiations carry vague linkage: each naming TU emits
# its own weak symbol and the linker keeps one per binary chosen by mangled
# name, and compile flags are no part of that name. Every decomposition these
# suites perform therefore goes through lindblad::detail::eigen_backend, which
# is strict inside its own translation unit and is the tree's only emitter.
# test_v11241_seam_rules.cpp fails if a second one appears.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    set_source_files_properties(test_diag_r1160_strictfp.cpp PROPERTIES
        COMPILE_OPTIONS "-fno-fast-math")

    # The strict-FP leg of the non-finite sentinel suite. This one IS a genuine
    # two-leg experiment, because r1201_fp_checks.hpp contains no Eigen: the
    # only code whose model varies is the project's own, and the header gives
    # it internal linkage so each leg keeps its own copy.
    # r1201_fp_checks.hpp is header-only so this TU compiles the shared
    # checks under IEEE semantics while its twin (test_r1201_strict_fp.cpp)
    # compiles the identical source under the project-wide flags. The pair is
    # the experiment: two legs that agree are what makes the helpers' claim
    # evidence rather than assertion. The header gives its contents internal
    # linkage so each leg runs its own codegen; without that the linker merges
    # the two into one and both legs report on the same machine code.
    set_source_files_properties(test_r1201_strict_fp_nofast.cpp PROPERTIES
        COMPILE_OPTIONS "-fno-fast-math")

    # The R1211 reference residuals. A reference is an oracle, and under
    # -ffast-math it is not one: at -march=x86-64-v3 Clang 18 transforms
    # reference_unitarity_deviation into a computation returning a value no
    # faithful evaluation order produces, so the suite compared the library
    # against a corrupted number. Only the reference is quarantined; the tests
    # calling it keep the project-wide flags, because the library's residuals
    # are header-inlined and a strict copy of those could win the link and
    # change which machine code the other suites exercise.
    set_source_files_properties(r1211_reference_residuals_strictfp.cpp PROPERTIES
        COMPILE_OPTIONS "-fno-fast-math")
endif()

# Create test executable
add_executable(lindblad_tests ${LINDBLAD_TEST_SOURCES} $<TARGET_OBJECTS:lindblad_banner_obj>)

target_link_libraries(lindblad_tests
    PRIVATE
        lindblad_core
        GTest::gtest
        GTest::gtest_main
)

target_include_directories(lindblad_tests
    PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/benchmarks  # compare_common.hpp (R.1.14.1)
)

# R.1.10.1 : path to the visualiser golden-file tree (absolute, set at
# configure time so the test binary finds the files regardless of cwd).
# R.1.14.1 : path to the committed comparison-benchmark corpus, mirroring the
# definition the bench_compare_* targets receive (benchmarks/CMakeLists.txt).
target_compile_definitions(lindblad_tests
    PRIVATE
        LINDBLAD_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/golden"
        LINDBLAD_SOURCE_ROOT="${PROJECT_SOURCE_DIR}"
        LINDBLAD_BENCH_QASM_DIR="${PROJECT_SOURCE_DIR}/benchmarks/compare/circuits"
)

# Register tests with CTest
include(GoogleTest)
gtest_discover_tests(lindblad_tests PROPERTIES LABELS "lindblad")

# Tests that need a process of their own. An OpenMP runtime reads its wait
# policy, places and binding when the process starts, so the binary runs once
# as it is and once under each environment; the suites a leg names skip when
# their environment is not set.
add_executable(lindblad_process_tests
    test_v11321_process.cpp
    test_v11321_hw_parser.cpp
    test_v11321_settle_runs.cpp
    test_v11321_sampling_runs.cpp
    test_v11321_shot_split.cpp
    test_v11321_busy_machine.cpp
    test_v11321_placement_ratings.cpp
    v11311_failed_run_env.cpp
    v11321_helpers.cpp
    $<TARGET_OBJECTS:lindblad_banner_obj>
)

target_link_libraries(lindblad_process_tests
    PRIVATE
        lindblad_core
        GTest::gtest
        GTest::gtest_main
)

target_include_directories(lindblad_process_tests
    PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}
)

# The threads of a coverage build share its execution counters, and contend for
# them so hard that one thread can beat every team by far. The sweep then leaves
# one team at every width and the settling tests nothing to settle. They skip
# there and fail in every other build.
if(LINDBLAD_BUILD_COVERAGE)
    target_compile_definitions(lindblad_process_tests PRIVATE LINDBLAD_TEST_COVERAGE_BUILD=1)
endif()

add_test(NAME lindblad_process COMMAND lindblad_process_tests)
add_test(NAME lindblad_process_passive
         COMMAND lindblad_process_tests "--gtest_filter=V11321Passive*")
add_test(NAME lindblad_process_endless
         COMMAND lindblad_process_tests "--gtest_filter=V11321Endless*")
add_test(NAME lindblad_process_bound
         COMMAND lindblad_process_tests "--gtest_filter=V11321Bound*")
set_tests_properties(lindblad_process lindblad_process_passive lindblad_process_endless
                     lindblad_process_bound
    PROPERTIES LABELS "lindblad")
set_property(TEST lindblad_process_passive PROPERTY
    ENVIRONMENT "OMP_WAIT_POLICY=passive")
set_property(TEST lindblad_process_endless PROPERTY
    ENVIRONMENT "KMP_BLOCKTIME=infinite")
set_property(TEST lindblad_process_bound PROPERTY
    ENVIRONMENT "OMP_PLACES=cores;OMP_PROC_BIND=close")

# R.1.12.1 Batch 5 : Python bindings test. Registered ONLY when the pybind
# module is built (LINDBLAD_BUILD_PYTHON=ON); otherwise it is not added, so the
# default C++-only build is unaffected. The test file never skips: a module that
# cannot be imported fails the test.
if(LINDBLAD_BUILD_PYTHON)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(
            NAME python_bindings
            COMMAND ${Python3_EXECUTABLE} -m unittest discover
                    -s "${CMAKE_CURRENT_SOURCE_DIR}/python" -p "test_*.py"
        )
        set_tests_properties(python_bindings PROPERTIES
            LABELS "lindblad"
            ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:lindblad_python>")
    endif()
endif()

# Python tool tests, discovered from tests/tools/: bench_report.py (unit +
# end-to-end) and the line-ending scanner (classification rules + a scan of the
# real tree). Pure stdlib; registered whenever a Python3 interpreter exists,
# independent of LINDBLAD_BUILD_PYTHON, which gates the bindings test above.
# LINDBLAD_REPO_ROOT is how a case locates the tree it is checking, since ctest
# runs it from the build directory.
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    add_test(
        NAME python_tools
        COMMAND ${Python3_EXECUTABLE} -m unittest discover
                -s "${CMAKE_CURRENT_SOURCE_DIR}/tools" -p "test_*.py"
    )
    set_tests_properties(python_tools PROPERTIES
        LABELS "lindblad"
        ENVIRONMENT "LINDBLAD_REPO_ROOT=${PROJECT_SOURCE_DIR}")
endif()

# R.1.14.1 : bench_validate smoke test -- runs the result-parity validator and
# checks it reports a written output. Guarded on the benchmarks option (the
# benchmarks directory is added after tests/, so if(TARGET ...) would be false
# here at configure time); $<TARGET_FILE:...> resolves at generation time.
if(LINDBLAD_BUILD_BENCHMARKS)
    add_test(
        NAME bench_validate_smoke
        COMMAND $<TARGET_FILE:bench_validate>
                "${CMAKE_CURRENT_BINARY_DIR}/bench_validate_smoke.json"
    )
    set_tests_properties(bench_validate_smoke PROPERTIES
        LABELS "lindblad"
        PASS_REGULAR_EXPRESSION "wrote")
endif()

# Standalone diagnostic executable (no gtest)
add_executable(diagnose diagnose.cpp)
target_link_libraries(diagnose PRIVATE lindblad_core)
target_include_directories(diagnose PRIVATE ${PROJECT_SOURCE_DIR}/include)

# R.1.10.1 : standalone golden-file regeneration tool for the visualiser
# tests. Not wired into ctest; run by hand when the rendering format
# changes intentionally.
add_executable(lindblad_visualiser_regen visualiser_regen.cpp)
target_link_libraries(lindblad_visualiser_regen PRIVATE lindblad_core)
target_include_directories(lindblad_visualiser_regen
    PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}
)
target_compile_definitions(lindblad_visualiser_regen
    PRIVATE
        LINDBLAD_TEST_GOLDEN_DIR="${CMAKE_CURRENT_SOURCE_DIR}/golden"
)
