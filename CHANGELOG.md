# Changelog

All notable changes to this project are documented in this file.

The format is based on Keep a Changelog and this project uses semantic versioning labels for release identifiers.

## [1.1.34.1] - 2026-12-29

A false compiler warning is gone from GCC builds, and the repository has issue forms, a pull
request template and a code of conduct of its own.

### Added

- Issue forms for bug reports and feature requests, and a pull request template that points
  to the contribution terms in sections 6.3 and 6.4 of the licence.
- A code of conduct, with the Lindblad address as the contact.
- `tools/check_headers.py`: fails when a source file lacks its licence or copyright line. CI
  runs it as its own job, and the three workflow files now carry the header too.
- README: badges for the dependencies the build pins.

### Changed

- CONTRIBUTING has new terms for AI tools: AI-assisted contributions are welcome, a person is
  the author and answers for the whole change, and a person makes the design decisions.
- The severity labels on issues are `severity:critical`, `severity:high`, `severity:medium`
  and `severity:low`.

### Fixed

- **GCC no longer warns `'noreturn' function does return` in `detail/report.hpp`**, also in
  projects that build Lindblad as a dependency. The warning was false: the function always
  throws, and behaviour is unchanged.
- CONTRIBUTING asked for the output of `lindblad --version`, a command that does not exist. It
  names the `LINDBLAD_VERSION_LABEL` macro.

### Tests

- 7 tests of the header check, one of which runs it over the whole tree.

### Results

Six configurations of `lindblad_tests`, no failures (CachyOS Linux, Ryzen 9 7900X,
native):

| Compiler | Target | Options | Tests | Passed | Skipped | Failed | Time |
|---|---|---|---:|---:|---:|---:|---:|
| Clang 23.1.7 | native | none (the documented build) | 4379 | 4369 | 10 | 0 | 76.3 s |
| Clang 23.1.7 | native | harvest | 4379 | 4376 | 3 | 0 | 76.7 s |
| Clang 23.1.7 | x86-64-v3 | harvest | 4379 | 4376 | 3 | 0 | 76.0 s |
| GCC 14.3.1 | native | harvest | 4379 | 4372 | 7 | 0 | 119.4 s |
| GCC 14.3.1 | x86-64-v3 | harvest | 4379 | 4372 | 7 | 0 | 141.0 s |
| Clang 20.1.8 | native | harvest | 4379 | 4376 | 3 | 0 | 76.0 s |

4379 tests across 452 suites. The documented build skips the seven theta-harvest
tests; every leg skips the large register-size margin test and the two
decimal-comma C locale checks, which this host cannot run; the GCC legs also skip
four threading tests.

Each time is for the suite in one process.

`lindblad_process_tests` was not run, since no threading code changed.

The Python tool suites pass: 97 tests (5 skipped, the histogram tests).

## [1.1.34.0] - 2026-12-27

Gates can now be treated as states, split across their qubits, brought to a canonical form
beyond two qubits, and compared with each other up to one-qubit gates. `AUTO` prefers the
exact simulator, a truncated MPS run says how much it lost, and the Python bindings build
again. Closes #92, #172, #184, #185, #187, #188, #190, #191 and #195.

### Added

Gates, in `gate_analysis.hpp` (#172):

- `choi_state`: a gate on n qubits as a state on 2n, with the outputs on the low qubits.
- `operator_schmidt`: the coefficients and factors of a matrix across any split of its
  qubits.
- `entangling_power`: the mean over every split, or for one.
- `concurrence_canonical_decomposition` and `concurrence_spectrum`: the counterpart of the
  KAK decomposition for 2 to 6 qubits, or 8 with `QubitLimit::Lift`.
- `locally_equivalent`: whether two gates differ only by one-qubit gates before and after,
  and by which.

Pure states, in the new header `state_analysis.hpp` (#172):

- `schmidt_decomposition` across any split, and `three_tangle`.
- `standard_form`: one representative of a state up to one-qubit gates, after Kraus. It
  refuses a state with a maximally mixed qubit.
- `local_unitary_equivalence`: whether two states differ only by one-qubit gates. It answers
  `Equivalent`, with the gates; `Inequivalent`, when no such gates reach `atol`; or
  `Undecided`, which is left for some highly symmetric states.

MPS truncation:

- **A limit on what truncation may discard** (#185, #187). `max_loss`, 0.01 by default, and
  `loss_response` (`Throw`, `Warn` or `Ignore`) are on `MPSSimulator::Options`,
  `LocalBackend::Config` and `QuditMPS`. The five qudit algorithms take them, and the bond
  cap, in a last argument, `QuditMPSOptions`.
- The loss itself: `loss` in the results, `discarded_share()` on a chain, and
  `shots_over_max_loss` for a run on qubits.
- `BackendResult` names the simulator that ran and carries the fidelity figures.

### Changed

- **`AUTO` runs a circuit on the exact statevector while the register is within its qubit
  limit and the run fits the memory cap**, and on MPS beyond either (#185). It switched to MPS
  past 20 qubits. A shallow circuit on 21 to 30 qubits can now take longer: name
  `SimType::MPS` to keep the old choice.
- **An MPS run, a `QuditMPS` or a qudit algorithm that discards more than 1% of the state
  now warns.**
- **Nelder-Mead and BOBYQA run on FLOP** (#92). They take other steps, so results for a seed
  change, and they measure `convergence_threshold` against `initial_step`. `COBYLA`, the
  default, gives the same bits as before.
- `SvdRejection::Ignore` reports nothing: no note that it is set, and no warning when a
  factorisation is retried or used unverified. The answer is the same.
- CMake 3.25 is the declared minimum. FLOP already needed it.

### Fixed

- **`AUTO` returned wrong counts without a warning** when a circuit past 20 qubits needed
  more than 64 bonds (#185).
- **`QuditSimon` and the other qudit algorithms on MPS lost part of the state without a
  warning** past 64 bonds (#187).
- **`CouplingMap` read and wrote out of bounds** for an edge or a qubit outside the map, also
  through `transpile` (#191). Both are refused with `OutOfRange`, and a negative qubit count
  with `InvalidArgument`. A map with edges but no qubit count is refused too.
- `StochasticSwap` refuses a circuit wider than the map. It read out of bounds.
- `CouplingMap::is_connected_graph` called a map connected when only the last qubit could be
  reached from the first (#190).
- **The Python bindings compile, link and import** (#188), and their tests fail when they do
  not. `CouplingMap` is available from Python.
- The build no longer patches a dependency to configure under CMake 4 (#92).
- Coverage builds could fail in `linalg::eigh`, or return vectors that are not orthonormal
  from `SVDMethod::EigenBDC`, for very large or very small entries.

### Removed

Code that sets one of these options no longer compiles. Delete the line: none of them ever
changed a result.

- `precision`, `zero_threshold` and `threshold` of `StatevectorSimulator::Options` (#184).
- `lambda_co2` of `MAQAOA::Options` (#195).

NLopt is no longer a dependency, and with it goes the only LGPL component (#92). The
optimizer name `NLOPT_COBYLA` is unknown now: it warns and runs `COBYLA`.

### Known issues

- When automatic fusion has merged gates, an error in a statevector run names the
  instruction's position in the fused circuit (#200).
- `standard_form` throws `RuntimeFailure` when the integers behind its phases pass 60 bits.

### Tests

- 132 more tests, in 18 more suites. 86 of them cover the new functions on gates and
  states: all 432 kinds of three-qubit gates against copies with random one-qubit gates,
  nearly symmetric states with gaps down to 1e-15, and sparse states on up to 18 qubits.
- The loss limits are tested against losses known in closed form, and the coupling map
  checks through every function that reads the map.
- The Python binding tests import the module unconditionally, so a broken module fails them.
- The settling tests skip in a coverage build where one team size wins at every width.

### Results

Six configurations of `lindblad_tests`, no failures (CachyOS Linux, Ryzen 9 7900X,
native):

| Compiler | Target | Options | Tests | Passed | Skipped | Failed | Time |
|---|---|---|---:|---:|---:|---:|---:|
| Clang 23.1.7 | native | none (the documented build) | 4379 | 4369 | 10 | 0 | 78.2 s |
| Clang 23.1.7 | native | harvest | 4379 | 4376 | 3 | 0 | 75.8 s |
| Clang 23.1.7 | x86-64-v3 | harvest | 4379 | 4376 | 3 | 0 | 74.4 s |
| GCC 14.3.1 | native | harvest | 4379 | 4372 | 7 | 0 | 119.6 s |
| GCC 14.3.1 | x86-64-v3 | harvest | 4379 | 4371 | 8 | 0 | 132.8 s |
| Clang 20.1.8 | native | harvest | 4379 | 4376 | 3 | 0 | 76.1 s |

4379 tests across 452 suites. The documented build skips the seven theta-harvest
tests; every leg skips the large register-size margin test and the two
decimal-comma C locale checks, which this host cannot run; the GCC legs also skip
four or five threading tests.

Each time is for the suite in one process.

`lindblad_process_tests` adds 115 tests across 24 suites. All four of its CTest
configurations run without a failure on all six builds. 9 or 10 of the 115 are skipped in
the plain configuration, and the passive and endless ones, which test Clang's OpenMP
runtime, skip on GCC.

The Python tool suites pass: 90 tests (5 skipped) and the 5 histogram tests. The 13 tests
of the Python bindings pass, built with Clang 23.

## [1.1.33.1] - 2026-12-27

The gate analysis and the matrix decompositions of 1.1.33.0 are now tested against Qiskit
and LAPACK, and the defects those tests and an audit of the code around them found are
fixed. Clang 18 builds work again. Closes #175, #177, #178, #179 and #180.

### Changed

These calls now throw where they returned an answer or read out of bounds:

- **A `DensityMatrix` whose members do not describe one matrix throws `InvalidArgument`**
  in every method, in `state_fidelity`, `entropy`, `concurrence` and `partial_trace`, and
  when a run starts from it: `n_qubits` outside [0, 31], `dim` other than 2^n, or `data`
  without `dim * dim` entries. That includes `is_normalized`, which still answers false
  for bad values. `rho(i, j)` does not check. `DensityMatrix(n_qubits)` refuses the same
  widths.
- **`partial_trace` and `entanglement_entropy` refuse a qubit that does not exist**, with
  `OutOfRange`, and one named twice, with `InvalidArgument`.
- **`KrausChannel::is_valid` and `trace_preserving_error` throw `InvalidArgument` for a
  channel without operators.** `is_valid` answered false.
- **`linalg::eigh` throws `RuntimeFailure` when a value or vector is not finite.**

### Fixed

- **A density matrix of the wrong size was read and written out of bounds**, or gave a
  plausible wrong number (#175). At 32 qubits its constructor wrote out of bounds.
- **`partial_trace` read out of bounds** for a qubit outside the register, and returned a
  wrong matrix for one named twice.
- `linalg::eigh` returned an infinite eigenvalue, or NaN, for a matrix whose true value is
  too large for a double (#179).
- **Built with Clang 18 or 20, `linalg::svd` with `SVDMethod::EigenBDC` could return
  vectors that are not orthonormal, marked as verified**, and `linalg::eigh` failed for
  very small matrices (#180). Those compilers keep the short complex division of
  `-ffast-math` in files that ask for strict arithmetic; the build now asks for the full
  one.
- Built with Clang 18 for a Zen 4 processor, `kak_decomposition` and `weyl_coordinates`
  refused ordinary gates, and `ConsolidateBlocks` left blocks as they were (#178).
- 1.1.33.0 did not compile with Clang 18 or on Windows.
- `Operator::tensor` checks both operands before it adds their widths, and refuses a
  result wider than 31 qubits instead of letting its size wrap.

### Documentation

- The error bound of `kak_decomposition` has two exceptions, and the header and
  `docs/api/gate-analysis.md` named one. A gate whose distance from kx = π/4 equals
  `boundary_atol` to rounding can also come back as either of the two equivalent points.

### Known issues

- The last digits of `qr`, `eigh` and the two Eigen SVD methods can differ between builds.
  `SVDMethod::EigenBDC` can miss its bound on a matrix with many equal or zero singular
  values; `svd` detects that and repairs it by default.
- With GCC on x86-64-v3, automatic gate fusion can merge gates where that makes a run
  slower. Results are right. `fusion_enable = false` avoids it (#150).

### Tests

- 56 new tests. Coordinates, invariants, transfer matrices and fidelities are compared
  with Qiskit, and singular values and eigenvalues with LAPACK (#177). Sweeps cover gates
  at distances from 1e-16 to 1e-6 from every wall of the chamber, and matrices that are
  rank-deficient, graded, clustered or near either end of the range of a double.
  `LINDBLAD_SWEEP_SEEDS` runs them with more seeds.
- The gate fusion suite now fuses on every machine. It relied on measured costs, with
  which nothing may merge, so it could compare two unfused runs. One of its tests failed
  now and then because it assumed that fusion never starts below 17 qubits (part of #169).

### Results

Six configurations of `lindblad_tests`, no failures (CachyOS Linux, Ryzen 9 7900X,
native):

| Compiler | Target | Options | Tests | Passed | Skipped | Failed | Time |
|---|---|---|---:|---:|---:|---:|---:|
| Clang 23.1.7 | native | none (the documented build) | 4247 | 4237 | 10 | 0 | 59.5 s |
| Clang 23.1.7 | native | harvest | 4247 | 4244 | 3 | 0 | 59.2 s |
| Clang 23.1.7 | x86-64-v3 | harvest | 4247 | 4244 | 3 | 0 | 59.8 s |
| GCC 14.3.1 | native | harvest | 4247 | 4240 | 7 | 0 | 110.2 s |
| GCC 14.3.1 | x86-64-v3 | harvest | 4247 | 4239 | 8 | 0 | 126.6 s |
| Clang 20.1.8 | native | harvest | 4247 | 4244 | 3 | 0 | 59.9 s |

4247 tests across 434 suites. The documented build skips the seven theta-harvest
tests; every leg skips the large register-size margin test and the two
decimal-comma C locale checks, which this host cannot run; the GCC legs also skip
four or five threading tests.

Each time is for the suite in five parts, four of them run side by side.

Clang 18.1.8, native, passed the suite as well (4246 tests, 10 skipped), before the last
fix, the width check of the `DensityMatrix` constructor, and its test were added.

`lindblad_process_tests` adds 115 tests across 24 suites. All four of its CTest
configurations run without a failure on Clang 23 and GCC 14, native. 10 of the 115 are
skipped in the plain configuration, and the passive and endless ones, which test Clang's
OpenMP runtime, skip on GCC.

The Python tool suites pass: 90 tests (5 skipped) and the 5 histogram tests.

## [1.1.33.0] - 2026-12-26

The library can now say what a gate does: decompose a two-qubit gate, place it in the
Weyl chamber, and show how a gate moves the Pauli strings. The SVD, QR and Hermitian
eigensolver behind it are public, with stated error bounds. Closes #166 and #173.

### Added

- **`lindblad/gate_analysis.hpp`, in `lindblad::QuantumInfo`:**
  - `kak_decomposition` and `weyl_coordinates` of a two-qubit gate. The gate is rebuilt
    and compared before a result is returned, and each class of locally equivalent gates
    has one point. The interaction is exp(-i(kx XX + ky YY + kz ZZ)), the sign of the
    rotation gates, and the documentation converts it to the chamber of Zhang et al.
  - `makhlin_invariants`, computed without the decomposition.
  - `pauli_transfer_matrix`, for up to 6 qubits, or 8 with `QubitLimit::Lift`. At six
    qubits it takes 85 ms on one thread and 22 ms on 24. `TransferMatrixOptions` sets the
    threads, the work each must get and the memory cap, and the bits do not depend on the
    threads.
  - `random_unitary` and `random_local_unitary`, drawn from the Haar measure by seed.
- **`lindblad/linalg.hpp`:** `svd`, `qr` and `eigh` of a real or complex matrix. `svd`
  defaults to `SVDMethod::BDC`, as the MPS simulators do, and checks every result.
  `SvdOptions` says what a failure gets, with the simulators' names and defaults:
  `Fix` retries with `Jacobi`, `Throw` stops, `Ignore` returns the factors marked
  unverified. The result names the method that produced it.

### Changed

- **A matrix whose size does not match its width throws `InvalidArgument`** in every
  `Operator` method that reads it, `KrausChannel::is_valid` and `trace_preserving_error`,
  `DensityMatrix::is_valid`, `process_fidelity` and `average_gate_fidelity`. A
  default-constructed `Operator` has no entries and is refused as well.
- **`ConsolidateBlocks` leaves a block alone when the two-qubit count would not drop.** It
  used to accept a tie that was shorter in total, which could only move angles around.
- The transpiler and the QASM exporters take their KAK decomposition from the strict unit
  the public functions use. Circuits have the same two-qubit counts, and their angles can
  differ in the last digits.

### Fixed

- **The checks above read out of bounds** when the matrix was smaller than its width
  asks for, and the verdict depended on what was in memory (#173).
- The KAK decomposition lost digits when two of its phases nearly coincided. In a
  replay of the method the error reached 4e-10, against 2e-15 now. The transpiler's own
  check, at 1e-6, could not see it.

### Documentation

- New pages: `docs/api/gate-analysis.md` and `docs/api/linalg.md`.
- `docs/api/transpiler.md` said that a second `ConsolidateBlocks` pass changes nothing. It
  can: a block that cancels brings the gates around it together.
- `docs/api/simulators.md` says how the autonne kernels are compiled.

### Known issues

- Every function that reads a `DensityMatrix`, except `is_valid`, reads out of bounds when
  `data` was assigned a matrix of the wrong size (#175).
- The last digits of `qr`, `eigh` and the two Eigen SVD methods can differ between builds.
  `SVDMethod::EigenBDC` can miss its bound on a matrix with many equal or zero singular
  values; `svd` detects that and repairs it by default.
- With GCC on x86-64-v3, automatic gate fusion can merge gates where that makes a run
  slower. Results are right. `fusion_enable = false` avoids it (#150).

### Tests

- 66 new tests: the decompositions against their bounds, on known spectra, extreme scales
  and rank-deficient matrices; the KAK decomposition on every face, edge and vertex of the
  chamber and beside them; the coordinates and the invariants against each other; the
  transfer matrix against its definition in `long double`; the moments of the random
  gates; and every refusal.

### Results

Six configurations of `lindblad_tests`, no failures (CachyOS Linux, Ryzen 9 7900X,
native):

| Compiler | Target | Options | Tests | Passed | Skipped | Failed | Time |
|---|---|---|---:|---:|---:|---:|---:|
| Clang 23.1.7 | native | none (the documented build) | 4191 | 4181 | 10 | 0 | 58.7 s |
| Clang 23.1.7 | native | harvest | 4191 | 4188 | 3 | 0 | 58.9 s |
| Clang 23.1.7 | x86-64-v3 | harvest | 4191 | 4188 | 3 | 0 | 59.2 s |
| GCC 14.3.1 | native | harvest | 4191 | 4183 | 8 | 0 | 98.8 s |
| GCC 14.3.1 | x86-64-v3 | harvest | 4191 | 4184 | 7 | 0 | 115.5 s |
| Clang 20.1.8 | native | harvest | 4191 | 4188 | 3 | 0 | 58.0 s |

4191 tests across 427 suites. The documented build skips the seven theta-harvest
tests; every leg skips the large register-size margin test and the two
decimal-comma C locale checks, which this host cannot run; the GCC legs also skip
four or five threading tests.

Each time is for the suite in five parts, four of them run side by side.

`lindblad_process_tests` adds 115 tests across 24 suites. All four of its CTest
configurations run without a failure on all six legs, since the transfer matrix adds
threaded code. 9 or 10 of the 115 are skipped in the plain configuration, and the
passive and endless ones, which test Clang's OpenMP runtime, skip on GCC.

The Python tool suites pass: 90 tests (5 skipped) and the 5 histogram tests.

## [1.1.32.3] - 2026-12-26

The validity predicates now give the verdict of the entry points and refuse matrices
that are not finite, and `Operator::tensor` orders its factors as `SparsePauliOp::tensor`
does. The second changes results without an error: see the breaking change below.

### Breaking changes

- **`Operator::tensor` puts `this` on the low qubits.** The matrix of `a.tensor(b)` is
  now b ⊗ a, the reverse of `np.kron(a, b)`; it was a ⊗ b. `SparsePauliOp::tensor`
  already worked this way, so `from_pauli(a.tensor(b))` now equals
  `from_pauli(a).tensor(from_pauli(b))`. Code that calls `Operator::tensor` compiles and
  runs as before with a different result: swap the operands to keep the old matrix.

### Fixed

- **`Operator::is_unitary`, `Operator::is_hermitian`, `KrausChannel::is_valid` and
  `DensityMatrix::is_valid` refuse a matrix with a NaN or an infinity**, at every
  tolerance. All four returned `true` for a NaN (#170).
- **`Operator::is_unitary` measures `U†U`, as the entry points do.** It measured `UU†`,
  so near the tolerance it could accept a matrix that `QuantumCircuit::unitary` refuses,
  and refuse one that it accepts (#170).
- **`DensityMatrix::is_valid` checks that the diagonal is real.** It accepted a diagonal
  of (0.5 + 0.1i, 0.5 - 0.1i).

### Documentation

- The matrices of the gates page, and set braces, norms and mask names on the other
  pages, did not render on GitHub, and now do. The Clifford tableau is described in a
  table, and the matrix of the initial density matrix is complete.
- The qubit order of `Operator::tensor` is stated in the header, `docs/Architecture.md`
  and `docs/api/operators.md`.

### Known issues

- The validity predicates read out of bounds when the size of the matrix does not match
  `n_qubits` (#173).
- With GCC on x86-64-v3, automatic gate fusion can merge gates where that makes a run
  slower. Results are right. `fusion_enable = false` avoids it (#150).

### Tests

- 7 new tests: a NaN and an infinity in the real and the imaginary part of every entry,
  for each of the four predicates; `is_unitary` against `QuantumCircuit::unitary` across
  the tolerance; the imaginary diagonal; and `tensor` against `from_pauli` on operators
  of different widths.
- `R1121Operators.TensorOfOperatorsKronStructure` accepted either order of the factors
  and now requires the documented one.

### Results

Six configurations of `lindblad_tests`, no failures (CachyOS Linux, Ryzen 9 7900X,
native):

| Compiler | Target | Options | Tests | Passed | Skipped | Failed | Time |
|---|---|---|---:|---:|---:|---:|---:|
| Clang 23.1.7 | native | none (the documented build) | 4125 | 4115 | 10 | 0 | 57.9 s |
| Clang 23.1.7 | native | harvest | 4125 | 4122 | 3 | 0 | 58.4 s |
| Clang 23.1.7 | x86-64-v3 | harvest | 4125 | 4122 | 3 | 0 | 58.2 s |
| GCC 14.3.1 | native | harvest | 4125 | 4117 | 8 | 0 | 97.2 s |
| GCC 14.3.1 | x86-64-v3 | harvest | 4125 | 4117 | 8 | 0 | 121.2 s |
| Clang 20.1.8 | native | harvest | 4125 | 4122 | 3 | 0 | 55.8 s |

4125 tests across 413 suites. The documented build skips the seven theta-harvest
tests; every leg skips the large register-size margin test and the two
decimal-comma C locale checks, which this host cannot run; the GCC legs also skip
five threading tests.

Each time is for the suite in five parts, four of them run side by side, so it does
not compare with the times of earlier releases.

`lindblad_process_tests` adds 115 tests across 24 suites. On Clang native and GCC 14
native all four of its CTest configurations run without a failure; the other four
legs did not run it, since no threading code changed.

The Python tool suites pass: 90 tests (5 skipped) and the 5 histogram tests.

## [1.1.32.2] - 2026-12-25

The eight library defects that the tests of 1.1.32.1 found are fixed, and every test
listed there under Known red passes. Failure records, early refusals and the
execution report are corrected in the same places.

### Fixed

- **An impossible shot team is refused before the first gate.** On a circuit that
  measures only at its end, the density-matrix simulator refused
  `ShotMemory::Exact` with no `max_parallel_shots` only after every gate had run,
  and left a failed-run record. The MPS simulator now refuses an `Exact` or
  `FixedShare` team before the prefix its shots share when the team does not fit
  even beside an empty one; a team that only the size of the evolved chain rules
  out is still refused after it. The statevector and density-matrix simulators
  refuse such a team before they time or settle anything, except a statevector team
  that fits only without the prefix snapshot, which is refused after settling and
  still before the first gate (#136).
- **A negative `max_parallel_shots` is refused for every run**, first thing and with
  one message on all four simulators. The Clifford simulator accepted one for 0
  shots of a terminal circuit (#137).
- **`threading_costs` with figures but no `team_sizes` is refused** instead of being
  ignored without a word (#138).
- **A run of 0 shots reports no shot loop.** On a circuit measured midway,
  `shot_threads` and `threads_per_shot` are 0 on the density-matrix and Clifford
  simulators, as on the other two (#139).
- **Leftover workers stay out of a placed team's way.** When there are more of them
  than spare processors, each is bound to a whole L3 domain the team does not use
  (#140).
- **Workers follow the calling thread's processor mask.** A worker that a placed call
  released under one mask kept it after the caller changed its own. The next call now
  gives it the caller's current mask, placed or not (#141).
- **`apply_mcp`, and gates on registers of a few qubits, give the same bits on every
  team.** In GCC builds for x86-64-v3 the last bits depended on the number of threads
  (#142).
- **The theta harvest is safe with several shot threads.** Builds with
  `LINDBLAD_MPS_THETA_HARVEST` (off by default) lost counts, crashed, or never ended
  (#143).
- **`shots_completed` is right when a run fails after its sampling**: the number of
  shots sampled, on every simulator, and 0 for a run of 0 shots.
- **`kernel_teams` leaves out the passes timed to settle a team** on the statevector
  simulator, as it already did on the density matrix.

### Changed

- Any single field of `threading_costs` now counts as set, so a value that holds only
  a block time is refused, and so is one that was moved from. Reset one with `= {}`.
- Following the caller's mask works for narrowing too: a program that pins its main
  thread after a placed call gets its team on those processors at the next call.
- On GCC x86-64-v3, `apply_mcp` on 1 and 2 qubits differs from 1.1.32.1 in the last
  bits on one thread.
- `apply_mcp` is 20 to 95 % faster (Clang, native, 1 to 20 qubits).
- A call without thread placement costs 0.4 to 0.6 us more for each region with a team
  once the process has placed one, because it reads the caller's mask. A 12-qubit run
  with `thread_placement` at `None` went from 54.1 to 55.3 us.
- Two things read slightly slower on Clang and I have not found out why:
  `apply_permutation` on 16 qubits on one thread, by 3 to 5 %, with the same
  instructions as before, and one of the tests of Simon's algorithm on qudits, by
  3.6 %.
- README and `docs/BuildAndTest.md`: `LINDBLAD_MARCH_NATIVE` is `ON` by default, not
  `OFF`, and every build option is listed. `docs/api/gates.md` no longer shows
  `apply_mcx` and `apply_mcp` as `noexcept`: both throw on bad qubits.

### Known issues

- With GCC on x86-64-v3, automatic gate fusion can merge gates where that makes a run
  slower, by up to about three times in the circuits I measured. Results are right.
  `fusion_enable = false` avoids it (#150).

### Tests

- 31 new tests in `lindblad_tests` and 8 in `lindblad_process_tests`: where leftover
  workers are bound, masks that change between calls and the reads they cost, the
  same bits on every team for small registers and `apply_mcp`, each field of
  `threading_costs`, refusals before and after an MPS prefix, the record of a run that
  fails after its sampling, and how often an observer is asked for a clone.

### Results

Six configurations of `lindblad_tests`, no failures (CachyOS Linux, Ryzen 9 7900X,
native):

| Compiler | Target | Options | Tests | Passed | Skipped | Failed | Time |
|---|---|---|---:|---:|---:|---:|---:|
| Clang 23.1.7 | native | none (the documented build) | 4118 | 4108 | 10 | 0 | 79.2 s |
| Clang 23.1.7 | native | harvest | 4118 | 4115 | 3 | 0 | 75.3 s |
| Clang 23.1.7 | x86-64-v3 | harvest | 4118 | 4115 | 3 | 0 | 75.1 s |
| GCC 14.3.1 | native | harvest | 4118 | 4110 | 8 | 0 | 147.8 s |
| GCC 14.3.1 | x86-64-v3 | harvest | 4118 | 4110 | 8 | 0 | 156.5 s |
| Clang 20.1.8 | native | harvest | 4118 | 4115 | 3 | 0 | 72.6 s |

4118 tests across 412 suites. The documented build skips the seven theta-harvest
tests; every leg skips the large register-size margin test and the two
decimal-comma C locale checks, which this host cannot run; the GCC legs also skip
five threading tests.

The times above were taken with other load on the machine. On a quiet one, the two
versions in turn, the documented build took 63.6 to 64.9 s against 62.6 to 62.9 s for
1.1.32.1.

`lindblad_process_tests` adds 115 tests across 24 suites. All four of its CTest
entries pass on all six configurations.

The Python tool suites pass: 90 tests (5 skipped) and the 5 histogram tests.

## [1.1.32.1] - 2026-12-25

The test release for 1.1.32.0, which made every simulator choose its own threads,
thread placement, gate fusion and shot parallelism. The new behaviour is now
tested on the statevector, density-matrix, Clifford and MPS simulators, and the
eight tests that 1.1.32.0 shipped red are corrected and pass. Writing the tests
found eight defects in the library; each is pinned by a test that ships red until
1.1.32.2 fixes it, listed under Known red. No library code changes in this
release.

### Tests

- **The eight pins of 1.1.32.0's Known red pass.** The five memory pins count one
  state and the sampler's buffers, and
  `V11302MemoryBudget.AStatevectorRunCountsTwoStates` is renamed to
  `AStatevectorRunCountsOneStateAndTheSampler`. The two fusion pins set
  `fusion_costs` so that merging pays. The options pin lists every option of each
  simulator, and a new test beside it checks the values a failed run records.
- **A second test binary, `lindblad_process_tests`**, for tests that need a process
  of their own: they measure threads, keep processors busy, start child processes,
  or need an OpenMP setting that is read only when a process starts. CTest runs it
  four times: as it is, with a passive wait policy, with an endless block time, and
  with OpenMP's threads bound.
- **Shots across threads** (`shot_rng`, `shot_chunks`, `shot_counts`, `shot_team`,
  `shot_model`, `shot_counting`, and `sv_shots`, `dm_shots`, `clifford_shots`,
  `mps_shots`): the random stream of each shot against a second implementation,
  counts that are the same on every team, the choice of the team, and each
  `ShotMemory` under a memory cap.
- **Observers on a shot team** (`observer_teams`, `observer_clone`,
  `observer_failure`): clones merged in shot order, observers that keep a run on
  one thread, and the record a failed run leaves.
- **Gate kernels and fusion** (`sv_loops`, `portable_lanes`, `sv_kernels`,
  `collapse`, `state_sampler`, `expectation`, `fusion`, `dm_kernels`,
  `memory_budget`): every gate function against its matrix, loops over registers of
  up to 45 qubits by counting their iterations, collapse, sampling, expectation
  values, and the memory a run counts.
- **Choosing a team** (`hw_topology`, `hw_parser`, `threading_costs`, `team_model`,
  `dm_team`, `execution_report`, `phase_times`, `settle_rules`, `settle_runs`,
  `sampling_settle`, `sampling_runs`, `shot_split`): the machine's topology against
  the kernel's own files, the measured costs, the tables made from them, settling
  by timed runs, split shot loops, and what `ExecutionReport` says of it.
- **Placement and giving way** (`placement`, `placement_ratings`, `give_way`,
  `busy_machine`): where threads are bound, the caller's own mask and binding, and
  teams beside other processes that keep processors busy.
- **`LocalBackend` options** (`backend_options`) and the benchmark tools
  (`tests/tools/test_bench_ab.py`, with one test more for each of the report and
  the keys).

The names in parentheses are the files `tests/test_v11321_<name>.cpp`.

### Known red

Eight defects, each to be fixed in 1.1.32.2:

1. A density-matrix run of a terminal circuit under `ShotMemory::Exact`, with
   `max_parallel_shots` not set, is refused only after every gate has run, and
   leaves a failed-run record.
   `V11321DmShots.ExactWithoutATeamIsRefusedBeforeATerminalCircuitRuns`.
2. The Clifford simulator accepts a negative `max_parallel_shots` for 0 shots of a
   terminal circuit.
   `V11321CliffordShots.ANegativeTeamIsRefusedForNoShotsOfATerminalCircuit`.
3. `threading_costs` with figures but no `team_sizes` is ignored without a word, on
   every simulator. `V11321ThreadingCosts.FiguresWithoutTeamSizesAreRefused`.
4. A run of 0 shots on a circuit measured midway reports one shot thread on the
   density-matrix and Clifford simulators, where none walked a shot.
   `V11321ExecutionReportOf/DensityMatrix.ARunOfNoShotsWalkedNone` and
   `V11321ExecutionReportOf/Clifford.ARunOfNoShotsWalkedNone`.
5. When a placed team leaves more workers over than there are spare processors, one
   of them can run on the team's own processors.
   `V11321Placement.MoreLeftoverWorkersThanSpareProcessorsStayOutOfTheTeamsWay`.
6. A worker bound while the caller's processor mask was narrow keeps that mask after
   the caller widens it.
   `V11321Placement.AWidenedMaskReachesTheWorkersAtTheNextCall`.
7. `apply_mcp` gives other last bits on other thread counts in GCC 14 builds for
   x86-64-v3, so a final state there depends on the team.
   `V11321SvKernels.ManyControlsAndPermutationsAreTheirMatrix`, red in that build
   only.
8. Builds with `LINDBLAD_MPS_THETA_HARVEST` (off by default) record from several shot
   threads without a lock: they lose counts, crash, or never end. Setting
   `max_parallel_shots` to 1 avoids it.
   `V11321Process.ShotThreadsAreAllCountedInTheHarvest`, red in those builds only.
   In such a build any MPS run on a shot team can crash, so another MPS test may
   take the binary down.

### Known gaps

No test reaches the paths behind a failed allocation or a thread that cannot start.
The new tests have been run on Linux x86-64 only, on one machine with two L3
domains.

### Results

Six configurations of `lindblad_tests`, every leg failing exactly the tests listed
under Known red and nothing else (CachyOS Linux, Ryzen 9 7900X, native):

| Compiler | Target | Options | Tests | Passed | Skipped | Failed | Time |
|---|---|---|---:|---:|---:|---:|---:|
| Clang 23.1.7 | native | none (the documented build) | 4087 | 4070 | 10 | 7 | 63.7 s |
| Clang 23.1.7 | native | harvest | 4087 | 4077 | 3 | 7 | 62.9 s |
| Clang 23.1.7 | x86-64-v3 | harvest | 4087 | 4077 | 3 | 7 | 62.3 s |
| GCC 14.3.1 | native | harvest | 4087 | 4073 | 7 | 7 | 113.5 s |
| GCC 14.3.1 | x86-64-v3 | harvest | 4087 | 4072 | 7 | 8 | 118.7 s |
| Clang 20.1.8 | native | harvest | 4087 | 4077 | 3 | 7 | 62.7 s |

4087 tests across 411 suites. The documented build skips the seven theta-harvest
tests; every leg skips the large register-size margin test and the two
decimal-comma C locale checks, which this host cannot run; the GCC legs also skip
four threading tests.

`lindblad_process_tests` adds 107 tests across 24 suites. The documented build passes
all four of its CTest entries. In the five harvest builds only the harvest test is
red. On GCC 14 native the first run crashed in an earlier MPS test through that same
defect, and the figure is from a second run, which completed.

The Python tool suites pass: 90 tests (5 skipped) and the 5 histogram tests.

## [1.1.32.0] - 2026-12-24

A run with no settings now picks its own threads, thread placement, gate fusion
and shot parallelism by timing the machine it runs on, on all four qubit
simulators. Until now a statevector gate used more than one thread only from 20
qubits, no simulator ran shots in parallel (#111), an observer could be called
from one thread only (#114), and a statevector run needed memory for two full
states. The gate kernels are rewritten, seeded counts no longer depend on the
thread count, and two-qubit gates on 31 or more qubits act again (#133). The
release is breaking: seeded counts change once, and the settings of
`MPSSimulator` move into its `options`. Eight tests ship red, listed under Known
red. Closes #106, #111, #114 and #133.

Default settings on both sides, against 1.1.31.3, over the 53 rows of the
comparison benchmark (Ryzen 9 7900X, CachyOS Linux, Clang with `-march=native`,
OpenMP wait policy unset, medians of 5 repetitions):

| Area | Run time |
|---|---|
| Statevector | 1.3x to 32x faster; QFT at 10 qubits level |
| Density matrix | 1.3x to 16x faster |
| Estimator | 1.3x to 12x faster |
| MPS | 1.04x to 1.6x faster |
| Transpiler | level |
| Clifford, 160 qubits | 1.4x faster |
| Clifford, 20 to 80 qubits | about 10 to 25 percent slower, about 0.01 ms a run |

The two versions were measured 11 weeks apart, so a difference of a few percent
means nothing. Every other timing in this entry is from the same machine, on 24
threads unless it says otherwise. The machine has two L3 caches of 32 MiB, each
shared by six cores.

### Added

- **Shots run across threads on all four simulators** (#111), for circuits
  whose shots are walked one by one (mid-circuit measurement, feedforward,
  reset) and for the terminal sampling of the Clifford, density-matrix and MPS
  simulators. The options are the same on each simulator's `Options` and on
  `LocalBackend::Config`:
  - `max_parallel_shots`: 0 chooses the team, 1 keeps shots serial, k allows at
    most k threads;
  - `shot_memory` (`ShotMemory`): how the threads' states meet the memory cap.
    `Shrink`, the default, uses as many threads as fit and never refuses a run
    that fits on one. `FixedShare`, `SerialIfShort` and `Exact` are the others;
  - `shot_team_min_cached_states`: how many states must fit one L3 cache before
    an automatic run gives each thread a shot of its own (0 means 8). MPS does
    not have it: its gates have no threaded kernels for a shot team to compete
    with.

  Against shots run one after another, circuits with a mid-circuit measurement
  run 9.6x to 14x faster on the statevector (8 to 12 qubits), 12x to 13x on the
  density matrix (3 to 7 qubits), 11x to 12x on Clifford (20 to 500 qubits) and
  3.2x to 7.8x on MPS at 32 shots. MPS terminal sampling gains up to 3.3x.

- **Split shot loops.** A state too large for one shot per thread can still fit
  one L3 cache. The statevector and density-matrix simulators then walk a few
  shots side by side, each on a kernel team inside one L3 domain, when that is
  timed faster. A circuit with one mid-circuit measurement takes 69.6 ms at 19
  qubits, against 172.6 one shot at a time, and 79.4 against 130.7 at 20.

- **Observers follow the shot loop** (#114), through two new virtual functions,
  `Observer::clone()` and `Observer::merge()`. Each chunk of shots fires into its
  own clone and the clones are merged in shot order, so the results are those of
  a run on one thread. A failed run keeps the same record on every team.
  - Every built-in observer clones except `StateObserver`, whose kept states are
    charged to the memory cap in shot order.
  - `StateObserver`, `CallbackObserver`, and an observer of your own without
    `clone()` keep the run on one thread. So does a class derived from a built-in
    observer that inherits its `clone()`: a clone of another class counts as
    declining, because the overrides would not run. Return your own class from
    `clone()` to use a team.

  Watched runs against one thread: statevector at 14 qubits 51x, density matrix
  at 8 qubits 12x, Clifford at 100 qubits 12x, MPS at 14 qubits 13x.

- **Automatic teams**, the default on the statevector and density-matrix
  simulators. The first run at a new state size times a mix of passes at several
  team sizes and keeps the fastest for the process. `min_amplitudes_per_thread`
  above 0 replaces the timing with a fixed amount of work per thread, and
  `max_parallel_threads`, now on every simulator, caps the threads. A
  `DensityMatrix` used without a simulator keeps the previous rule.

- **`team_settling`** (`TeamSettling`). The timed mix is not the circuit, so a
  circuit that runs often is settled on its own passes:
  - `Auto`, the default, settles a circuit once its runs have taken as long as
    settling is expected to cost;
  - `FirstCall` settles at the first run, so every run in the process repeats the
    same bits;
  - `Off` keeps the first timing's team;
  - `Adaptive` weighs a settled circuit again from time to time, for a
    long-lived process on a shared machine.

  Circuits are recognised by structure without their angles, so a variational
  loop settles once. On Clifford and MPS the option governs the team that samples
  a finished state. Over 27 terminal-sampling circuits the settled team is within
  15 percent of the best team named by hand on all, and within 5 on most.

- **`thread_placement`** (`ThreadPlacement::Auto`, `None`). On Linux, a team of
  the statevector or density-matrix simulator is bound to processors while it
  runs, packed into the fewest L3 domains or spread over them, whichever is timed
  faster, one thread to a core before any core gets a second. A team whose
  processor another program is using moves to another L3 domain or is unbound: a
  14-qubit QFT beside one busy core takes 0.18 ms, against 3.33 when it stays.
  `OMP_PLACES` and `OMP_PROC_BIND` are left in charge when set, and nothing is
  placed on a machine with one L3 domain.

- **`Result::execution`** (`ExecutionReport`) on every simulator and on
  `BackendResult`: the threads available, the teams each kind of pass got, the
  placement and the settling, each with the reason when it did not apply, and how
  the shots were divided.

- **`ThreadingCosts`**: what starting a team and running a pass cost at a handful
  of team sizes. `StatevectorSimulator::measured_threading_costs()` returns them,
  and `Options::threading_costs`, on every simulator, makes a run decide from a
  fixed set instead of timing anything. A first set takes about 40 ms to measure
  and is kept for the process. With threads bound, starting a team costs 0.08 us
  for one thread and 1.1 us for 24. Unbound, 24 threads cost 1.4 to 56 us,
  depending on where the operating system puts them.

- **`fusion_costs` and `fusion_calibration`** on the statevector simulator.
  `fusion_costs` fixes the figures fusion decides from, and with them the plan.
  `StatevectorSimulator::measured_fusion_costs()` returns the ones a run would
  measure.

- **`shot_counting`** (`ShotCounting::Auto`, `Packed`, `PackedPerChunk`,
  `Strings`) and `shot_counting_distinct_fraction`. Registers of up to 64
  classical bits can be counted under integers, with the bitstrings built once
  per distinct outcome. The counts are the same in every mode.
  - `Auto` is within 5 percent of the fastest mode on 54 of 56 measured pairs of
    circuit and team, and speeds up Clifford terminal sampling by 1.2x to 1.8x.
  - On a team, `Auto` misjudges a run that repeats a few thousand outcomes: 10^5
    shots with 2413 distinct outcomes take 11.8 ms, against 9.2 under `Packed`.
    Set `Packed` for such a run.
  - It does little for circuits whose shots are walked one by one. There, drawing
    and counting outcomes is at most 2 percent of a statevector run, so I added
    no separate integer-keyed path for them.

- **`ShotRng`** (`shot_rng.hpp`), the xoshiro256** generator the shot loops use.
  `StabilizerState::measure`, `MPSState::measure_qubit` and
  `MPSState::measure_sequential` accept it.

- **Processor topology in `hw`**: `available_threads()`, `llc_instances()`,
  `llc_domains()`, `llc_domain_bytes()`, `core_processors()`,
  `physical_cores()`, `smt_width()`, `threads_per_llc()`, `processor_ratings()`
  and `page_bytes()`. `threads_per_llc()` honours the affinity mask, and the
  OpenMP place list when threads are bound. A reading that is not available is 0
  or empty. The Windows and macOS code for these is written but untested.

- **`record_phase_times`** on the statevector simulator fills
  `Result::phase_times` with the setup, fusion, evolution, sampling and final
  copy times. `CliffordSimulator::Result` gains
  `simulation_time_seconds`.

- **`LocalBackend::Config` forwards the new options**, and also `prefix_reuse`
  and the fusion options, which it did not pass on before. `prefix_reuse` is now
  an option of the Clifford and MPS simulators too.

- **`bench_sv_kernels`, `bench_sv_phases` and `tools/bench_ab.py`**: timings per
  gate and qubit position, timings per phase, and an interleaved comparison of
  two builds against a noise floor.

### Changed

- **Breaking: seeded counts differ from 1.1.31.3** on every path that draws shot
  by shot, and so does the final state of a Clifford run of zero shots. They no
  longer depend on the number of threads. A seed reproduces a run within one
  release, not across releases. The QAOA, VQE and MA-QAOA pages no longer ask for
  `OMP_NUM_THREADS` to be pinned.

- **Breaking: the settings of `MPSSimulator` are members of its `options`**, as
  on the other simulators: `sim.svd_method` is now `sim.options.svd_method`.

- **Breaking: a statevector run is budgeted for one state.** A run returns its
  working state instead of a copy, so `max_memory_mb` counts one state and the
  sampler's arrays. One more qubit fits under the same cap, a run between one and
  two states over the old limit is admitted, and a refusal names the smaller
  figure.

- **Statevector gates** divide their work evenly whichever qubit they act on, use
  threads from about 12 qubits instead of 20, and work on eight groups of
  amplitudes at a time. On one thread at 18 qubits, H on a low qubit is 3.2x
  faster and U3 4x. Unitaries on up to six qubits are vectorised, measurements and
  resets run on every thread at every qubit (6.4x to 6.8x faster at 18 to 22
  qubits), and arrays of a page or more are aligned to pages. Freed amplitude
  arrays are kept for the next state, never more than the L3 caches hold together.

- **Gate fusion is decided by measured cost at every size**, not from a state size
  upwards. A block forms only where the passes it saves cost more than composing
  it.

- **Sampling a statevector no longer builds a cumulative array** (#106).
  `Statevector::sample_counts` allocated 8 * 2^n bytes on every call. A two-level
  sampler now sums blocks of amplitudes and searches those, and gives the same
  counts for a seed on any number of threads. At 26 qubits sampling takes 18 ms
  instead of 127, and handing over the final state 16 ms
  instead of 117.

- **Expectation values take one sweep per X mask**, so XX and YY on the same
  qubits share a sweep. Heisenberg chains evaluate 3.5x to 3.9x faster and all-ZZ
  operators 7.4x to 7.8x.

- **Density-matrix gates and channels** work on four groups of entries at a time
  in registers. This change alone took a noiseless 8-qubit circuit from 1.22 to
  0.47 ms, and on one thread a noise channel takes a quarter to a tenth of the
  time.

- **The last bits of some results differ from 1.1.31.3**: norms, inner products,
  expectation values and gate results that round differently in the new kernels.
  Sums now give the same bits on any number of threads.

- **The comparison benchmark runs both engines with `OMP_WAIT_POLICY=passive`**
  and records it. By default LLVM's OpenMP runtime keeps idle threads spinning for
  200 ms after a parallel region, which slows a single-threaded stretch that
  follows.

### Fixed

- **Two-qubit gates and expectation values from 31 qubits under
  `QubitLimit::Lift`** (#133). The loops narrowed the number of amplitudes to
  `int`, so the two-qubit gates left the state untouched and
  `SparsePauliOp::expectation_value` returned 0, with no error. The same defect
  hit CCX, CCZ, CSWAP and RCCX from 34 qubits, unitaries whose register has 31 or
  more qubits besides their targets, and the measurement of qubit 0 from 32,
  which threw. Every loop now counts in 64 bits.

- **A seeded statevector run of 20 or more qubits could differ from one run to the
  next.** The sums behind a measurement left the order of addition to the OpenMP
  runtime, and an outcome is drawn against such a sum. The order is now fixed.

- **Running out of memory inside a density-matrix gate ended the program.** The
  buffers were allocated inside the parallel region, where an exception cannot
  leave. They are now on the stack, or allocated before the region starts.

### Known red

Eight tests fail on purpose. Each pins behaviour this release changes, and the
test release that follows corrects them:

- Five pin the two-state memory budget:
  `V11302MemoryBudget.AStatevectorRunCountsTwoStates`,
  `V11302MemoryBudget.TheLocalBackendPassesTheCapThrough`,
  `V11311MemoryCap.ZeroIsTheMachinesReadingAndARunOverItIsRefused`,
  `V11311QubitLimit.LiftingAdmitsTheWidthAndTheMemoryCheckStillRefuses` and
  `V11311QubitLimit.TheLocalBackendFollowsAndPassesItsLimitAndCap`.
- Two expect fusion to merge a circuit where merging now costs more:
  `V11261Knobs.KeepBindsAnchorsToTheFusedCircuit` and
  `V11261Knobs.ALabelFusionAbsorbedFailsTheRunUnderKeep`.
- One lists the options of the simulators:
  `V11311FailedRun.TheRecordNamesEveryOptionOfTheRunAndOfThePlan`.

### Known behaviour

- **The first run at a new state size is slower**, because it times the teams: a
  few tenths of a second at most sizes and about one second at 22 qubits.
  Settling a circuit takes about 0.7 s at 13 to 18 qubits and about 10 s at 26.
  The figures are kept for the process, not between processes.
- **The last bits of a final state can differ between processes and thread
  counts**, because the fusion plan follows measured costs. Set `fusion_costs`, or
  turn fusion off, to fix them.
- **OpenMP's worker threads stay where the last placed run bound them**, so a
  parallel region of your own finds them there. `ThreadPlacement::None` or
  `OMP_PROC_BIND` avoids it.
- **Small Clifford circuits are slower than in 1.1.31.3** (20 to 80 qubits, in the
  table above). On one thread they are within 5 percent, so the loss is in the
  automatic threading.
- **No gate has been run on a 31-qubit state**, which takes 32 GiB. The loops
  behind #133 were checked with bodies that only count their iterations, up to 45
  qubits.
- This release adds no tests. Those for the new code come in the test release
  that follows.

### Results

Six configurations, every leg failing exactly the eight tests listed under Known
red and nothing else (CachyOS Linux, native):

| Compiler | Target | Options | Tests | Passed | Skipped | Failed | Time |
|---|---|---|---:|---:|---:|---:|---:|
| Clang 23.1.7 | native | none (the documented build) | 3660 | 3642 | 10 | 8 | 21.5 s |
| Clang 23.1.7 | native | harvest | 3660 | 3649 | 3 | 8 | 21.5 s |
| Clang 23.1.7 | x86-64-v3 | harvest | 3660 | 3649 | 3 | 8 | 20.6 s |
| GCC 14.3.1 | native | harvest | 3660 | 3649 | 3 | 8 | 24.0 s |
| GCC 14.3.1 | x86-64-v3 | harvest | 3660 | 3649 | 3 | 8 | 25.4 s |
| Clang 20.1.8 | native | harvest | 3660 | 3649 | 3 | 8 | 22.6 s |

3660 tests across 353 suites. The documented build skips the seven theta-harvest
tests; every leg skips the large register-size margin test and the two
decimal-comma C locale checks, which this host cannot run. The Python tool suites
pass: 66 tests (5 skipped) and the 5 histogram tests.

## [1.1.31.3] - 2026-10-04

The patch for the two failures of 1.1.31.2's CI run, the first run to cover
1.1.31.0's code. A matrix-product-state chain run twice in one process could
come out differently: autonne's BDC kernel, built by GCC for a target with
FMA, factorised blocks with repeated singular values differently depending on
where the heap placed its buffers. autonne is now built with FMA contraction
off, and pinned to v0.3.1. On Windows a failed run recorded its exception type
as `class lindblad::InvalidArgument`; the type name now reads the same on every
platform. The documentation now says what is true: Windows is not supported.

### Fixed

- **The same input and seed give the same bits again, whatever the heap
  layout.** The documentation promises reproducible seeded runs, and
  `V11311SvdSettings.SilentCountsEveryRescueItDoesNotReport` failed once in CI
  (GCC 13) because a qutrit MPS chain, run twice in one process, made 7 Jacobi
  rescues the first time and 6 the second. The variation was inside autonne's
  `svd_thin_bdc`. GCC versions a loop it cannot prove free of aliasing into a
  scalar and a vector copy and picks one at run time by how far apart two
  buffers lie; under its default `-ffp-contract=fast` the two copies fuse
  multiply-adds differently and round differently. On a block whose singular
  values are equal (the singular vectors are then unique only up to a rotation
  among them) the last bit decides which basis comes back, and with it which
  later splits pass verification. Across the 362 blocks one qutrit chain
  splits, 39 gave more than one factorisation for the same input under GCC with
  `-march=native`. autonne's own build has no `-march`, so its suite cannot see
  this; this project passes one. The fetched `autonne` target is now compiled
  with `-ffp-contract=off` (GCC and Clang), under which every block gave one
  answer. It costs autonne's BDC kernel 2.5% to 6.6% depending on block size.
  Reported upstream as shek014/autonne#20; the flag stays until autonne
  resolves it there. A workload on each engine of this library
  (statevector, density matrix, qubit and qudit MPS, Clifford, the transpiler,
  the Estimator) gave one answer at 60 heap layouts, built by GCC and by Clang,
  with and without fast-math.
- **A failed run names its exception type the same on every platform.** The
  MSVC ABI's `type_info::name()` is readable but carries the class key
  (`class lindblad::RuntimeFailure`), which the record kept; the Itanium ABI's
  name is demangled. The key is removed, so `FailedRun::exception_type`, which
  a saved folder records and any platform loads, has one spelling. This was
  nine failures on the Windows CI leg.

### Changed

- **autonne v0.3.1.** It fixes `svd_thin_bdc` returning `false` on finite
  blocks whose nonzero singular values are exactly equal beside exact zeros,
  the spectrum of an MPS block in its exact regime (shek014/autonne#16). With
  it the qutrit chain the rescue tests drive needs no rescue on any of the six
  configurations, so a Jacobi rescue that succeeds is a path no test reaches
  without a seam; the rescue tests still check that every rescue is reported
  once and the state stays exact. A build tree configured before keeps v0.3.0 in its CMake cache:
  reconfigure it with `-DLINDBLAD_AUTONNE_GIT_TAG=v0.3.1`, or start a fresh
  one.
- **Windows is documented as not supported.** `docs/BuildAndTest.md` and the
  README listed MSVC among the supported toolchains. Supported is Linux with GCC
  or Clang; the sources keep their Windows code paths and the CI workflow can
  still build a Windows leg on request, but no release is gated on it. The
  build guide's commands are written for a Linux shell.

### Tests

- **`test_v11313_reproducibility`.** The 9x27 block that factorised three ways
  (nine singular values equal to 1/3 within a few ulps), embedded bit-exact,
  factorised at 300 heap layouts; and the qutrit chain run 30 times in one
  process. Both must give one answer. Both fail on the build before this
  release (three answers, and ten in thirty).
- **`test_v11313_type_names`.** The MSVC class keys are removed, inside
  template arguments too, and a name without one is left as it is. The
  function is compiled on every platform, so the test runs everywhere.

### Results

Six configurations, every leg passing every test it runs (CachyOS Linux,
native):

| Compiler | Target | Options | Tests | Passed | Skipped | Failed | Time |
|---|---|---|---:|---:|---:|---:|---:|
| Clang 23.1.1 | native | none (the documented build) | 3660 | 3650 | 10 | 0 | 18.4 s |
| Clang 23.1.1 | native | harvest | 3660 | 3657 | 3 | 0 | 18.6 s |
| Clang 23.1.1 | x86-64-v3 | harvest | 3660 | 3657 | 3 | 0 | 18.0 s |
| GCC 14.3.1 | native | harvest | 3660 | 3657 | 3 | 0 | 21.2 s |
| GCC 14.3.1 | x86-64-v3 | harvest | 3660 | 3657 | 3 | 0 | 20.5 s |
| Clang 20.1.8 | native | harvest | 3660 | 3657 | 3 | 0 | 19.3 s |

3660 tests across 353 suites, all passed. The documented build skips the seven
theta-harvest tests; every leg skips the large register-size margin test and
the two decimal-comma C locale checks, which this host cannot run. The Python
tool suites pass: 66 tests (5 skipped) and the 5 histogram tests.

## [1.1.31.2] - 2026-10-04

The patch for the eleven defects 1.1.31.1's tests found, and for three more
that fixing them turned up. Every number the library writes or reads as text is
locale-independent. A classical condition has its own flag, so no condition bit
can stand for "none". The failed-run folder survives a long label and a forged
seed, and its messages name what is missing in one form. A starting state under
`Conversion::Never`, an MPS factorisation failure, a `shots == 0` run and
MA-QAOA's initial angles are all reported as what they are. The Estimator's
transpile cache no longer answers one circuit with another's value, and the
OpenQASM 2.0 reader parses the grammar's full expression language and refuses
what it cannot read. All eighteen tests listed under 1.1.31.1's Known red pass,
and nothing ships red.

### Added

- **`Instruction::has_condition`**, with `set_condition(clbit, value)`,
  `clear_condition()` and `copy_condition(other)`. The flag, not any value of
  `condition_clbit`, says whether an instruction is conditioned.
- **OpenQASM 2.0 expressions.** Every gate argument, at the top level and in a
  gate body, is read by one parser for the grammar's `exp`: numbers, `pi`, a
  gate's formal parameters, `+ - * / ^`, unary minus, parentheses and `sin`,
  `cos`, `tan`, `exp`, `ln`, `sqrt`. `+` and `-` bind loosest, then `*` and
  `/`, then unary minus, then `^` (right-associative), so `a/b/c` is `(a/b)/c`
  and `-2^2` is `-4`. The grammar's own `U` and `CX` are read as built-in
  gates, and a `barrier` inside a gate body spans the operands it names.

### Changed

- **A condition needs its flag.** With `has_condition` off, `condition_clbit`
  and `condition_value` must stay at `-1` and `0`; a run refuses an instruction
  where they do not with `InvalidArgument` before its first gate, naming the
  instruction. With it on, a condition bit outside the classical register,
  below it as well as above, is refused with `OutOfRange`. Code that wrote the
  two fields directly sets the condition with `set_condition`. `from_json`
  sets the flag for every condition it reads, so circuit files load unchanged.
- **The OpenQASM 2.0 reader refuses what it used to guess at**, with
  `std::runtime_error` naming the expression or the gate: an argument it cannot
  read (it became 0), a division by zero (it gave 0), a value that is not
  finite, an empty argument, a built-in gate given more arguments than it takes
  (the extras were dropped), a user-defined gate called with the wrong number
  of parameters or qubits, a gate body naming an unknown gate (it was skipped)
  or an operand that is not one of the gate's qubit arguments (it was
  dropped), a gate that calls itself, and a statement with no operands.
- **A circuit's JSON writes every double as `json_number` does**, so a NaN or
  infinite parameter, matrix entry or tolerance is the string `"NaN"`,
  `"Infinity"` or `"-Infinity"` and reads back, where it was written as a bare
  `nan` that no JSON reader accepts.
- **The partial-save message reads `Not saved: the state, the observations.
  Take from memory with lindblad::take_failed_run().`**, listing every missing
  part, comma-separated, in the order the record keeps them.

### Fixed

- **Numbers in text follow no locale.** Under a process locale with a decimal
  comma, `to_json`, `to_qasm2` and `to_qasm3` wrote `rx(0.5)` as `rx(0,5)` and
  grouped qubit 1234 as `1.234`, and `NoiseModel::to_json` grouped its integer
  fields, so a noise model's qubit 1000 read back as qubit 1 and a failed run
  saved in that state could not be loaded. The SVG, LaTeX and HTML drawings,
  the drawings' parameter labels, `Statevector::to_string`, the failed-run
  folder name and the Estimator's cache key had the same defect, and the
  OpenQASM readers read through `std::stod`, which a named locale also
  reaches. Every number now goes through one locale-free writer, a text buffer
  that cannot be handed a number any other way, and one locale-free reader.
- **A condition bit below -1 no longer runs the gate unconditioned.** `-1`
  meant "no condition" and every backend tested for `>= 0`, so `-7`, set by
  hand or read from JSON, ran the gate every time. It is refused as outside
  the register.
- **A state observation with a long label is saved.** Its file name kept the
  whole label, and a label longer than a file name may be made the file
  unwritable, which lost every observation from the folder. The name keeps the
  observation's index and at most 64 characters of the label.
- **A saved run's seed must be a string of digits.** It was parsed leniently:
  `"-1"` wrapped to 2^64 - 1 and trailing text was ignored. Anything else is
  refused with `InvalidArgument` naming `manifest.json`.
- **A starting state declined by `Conversion::Never` says so.** On the
  statevector, density-matrix and MPS backends the refusal said the state
  "cannot be turned into" the backend's form, though a conversion exists. It
  now names `Conversion::Never`; "cannot be turned into" is kept for a state
  with no route at all.
- **An MPS factorisation failure inside a run names the run.** Its entry point
  and message prefix were an internal helper's; they are `MPSSimulator::run`.
- **A `shots == 0` run walked shot by shot names shot 0** on the statevector
  and MPS backends, as on the density-matrix and Clifford backends and as its
  observers are told. A single pass that serves every shot still names none.
- **MA-QAOA refuses a non-finite initial theta before evaluating anything**, on
  both paths, with `InvalidArgument` naming `MAQAOA::optimize` and the index.
  The noiseless path ran the whole optimisation on NaN energies.
- **A save note names a part as the manifest lists it**
  (`observations/0-dm.bin`, not `0-dm.bin`).
- **`Estimator::run_batch` keeps the caller's failed-run record** when the
  failure it reports left none. A later index failing on the caller's own
  thread replaced the caller's record, and the batch then discarded it.
- **The Estimator's transpile cache tells every circuit apart.** At
  `optimization_level >= 1` the cache key held only the circuit's widths, gate
  types and qubit indices, while the cached circuit kept the first caller's
  numbers: after `rx(0.5)`, a run of `rx(0.7)` returned cos(0.5). Matrices,
  conditions and measurement targets collided the same way. The key now holds
  the whole circuit and the optimisation level; only the values bound to
  symbolic parameters, which are bound after the lookup, share an entry.
- **The OpenQASM 2.0 reader evaluates expressions correctly.** A number before
  `pi` was read only as far as it went, so `rx(0.1+pi/2)` became 0.05π and
  `rx(pi/2+0.1)` lost its 0.1; in a gate body `a/b/c` was `a/(b/c)`.

### Tests

- **`test_v11312_locale`.** The writers, the reader against `std::stod`'s own
  results, and every exporter and drawing under a decimal-comma or
  grouped-thousands locale; the two checks that need a decimal-comma C locale
  skip on a host without one installed.
- **`test_v11312_estimator_cache`.** Parameter values, matrices, conditions,
  measurement targets and parameter order each keep circuits apart, compared
  with an Estimator that has seen only the second circuit.
- **`test_v11312_qasm2_expressions`.** Every form of the grammar, every
  refusal by its full message, gate bodies, nested and self-calling gates.
- New `V11312` tests beside the 1.1.31.1 pins they extend: the condition flag
  and its helpers, a long label alongside another of the same 64 characters,
  the largest seed, a batch that succeeds, and a non-finite theta in a vector
  MA-QAOA would not use. The pins for defects whose wording is now fixed
  assert the whole message.

### Results

Six configurations, every leg passing every test it runs (CachyOS Linux,
native):

| Compiler | Target | Options | Tests | Passed | Skipped | Failed | Time |
|---|---|---|---:|---:|---:|---:|---:|
| Clang 23.1.1 | native | none (the documented build) | 3656 | 3646 | 10 | 0 | 17.0 s |
| Clang 23.1.1 | native | harvest | 3656 | 3653 | 3 | 0 | 17.6 s |
| Clang 23.1.1 | x86-64-v3 | harvest | 3656 | 3653 | 3 | 0 | 16.5 s |
| GCC 14.3.1 | native | harvest | 3656 | 3653 | 3 | 0 | 19.1 s |
| GCC 14.3.1 | x86-64-v3 | harvest | 3656 | 3653 | 3 | 0 | 18.3 s |
| Clang 20.1.8 | native | harvest | 3656 | 3653 | 3 | 0 | 17.1 s |

3656 tests across 351 suites, all passed. The documented build skips the seven
theta-harvest tests; every leg skips the large register-size margin test and
the two decimal-comma C locale checks, which this host cannot run (both pass
against a decimal-comma locale built for the purpose). The Python tool suites
pass: 66 tests (5 skipped) and the 5 histogram tests.

## [1.1.31.1] - 2026-10-03

The test release for 1.1.31.0, which made every `run()` throw on failure and
keep what it had computed. All 52 test sources left out of 1.1.31.0's build are
back, respelled for runs that throw: a test that read a failed result's flag now
asserts the exact exception type, the run's name, the whole message and the
position, and that a refusal before the first gate leaves no failed-run record.
No test was lost; nine were renamed where 1.1.31.0 changed what they check. Ten
new suites cover what 1.1.31.0 added and nothing tested: the error types, the
pass before the first gate, the qubit limit and the memory cap, the algorithms,
the failed-run record, its folder and the folder's defences, the shot a failure
names, JSON in any locale, and the MPS factorisation settings. Writing them
found eleven defects; each is pinned by a test that ships red until 1.1.31.2
fixes it, listed under Known red. No library code changes in this release.

### Tests

- **The 52 sources back in the build.** The 46 that read `success` or
  `error_message` assert the exception instead, by exact type. The six that set
  `svd_rescue` use `svd_rejection`, `svd_accept_gram` and `svd_report`, with the
  defaults pinned on all three surfaces and every combination shown to reach
  the chain a simulator builds. Where 1.1.31.0 reversed a test's premise the
  test says so by its name: a wrong-sized UNITARY is caught before the first
  gate, a failed run returns nothing and its record keeps what it observed, a
  normless MPS starting chain is refused before the first gate (and a chain
  whose norm fell below 1 still runs).
- **The suite's own state folder.** A global test environment points
  `XDG_STATE_HOME` (`LOCALAPPDATA` on Windows) at a folder of the suite's own,
  removes it afterwards, and fails the run if any save left an incomplete
  folder behind.
- **`test_v11311_errors`.** The four exception types and the `Error` mixin; the
  message format in every shape; `respond()` under each `Response` in each
  phase; on all four backends, that only the start of the first shot is before
  the first gate, that `Response::Auto` throws there and warns mid-run, that an
  explicit `Throw` mid-run keeps the type and names the saved folder; and that a
  built-in observer's refusal names the run.
- **`test_v11311_preflight`.** On every backend, run directly and through
  `LocalBackend`: a NaN or infinite parameter, a wrong-sized UNITARY, a
  two-qubit MEASURE or RESET, a repeated operand, a malformed PERMUTATION, every
  index outside its register (reported before any other fault), an
  out-of-range `SimType`, and `eval_expectation` over the qubit limit or the
  memory cap.
- **`test_v11311_limits`.** `QubitLimit` on the statevector, `LocalBackend` and
  the MPS dense fallback, with Lift admitting a width the memory check then
  refuses, so no test allocates what it names; the memory cap's three sources;
  the tableau answering to the cap; and an MPS chain outgrowing its run budget
  mid-run with its state kept.
- **`test_v11311_algorithms`.** Deutsch-Jozsa, Bernstein-Vazirani, Simon (both
  sampling paths), phase estimation, Grover and Shor one qubit past the limit
  throw the run's refusal; MA-QAOA's noisy path throws the density-matrix run's
  refusal instead of scoring the point.
- **`test_v11311_failed_run` and `test_v11311_failed_run_io`.** The record and
  the per-thread slot on all four backends; saving, the folder's name, listing
  and permissions, its default location and fallbacks; a run loaded back equal
  to the run in memory, payload by payload and bit by bit, and saved again into
  the same folder byte for byte; an observer's `end_run` failure keeping the
  final state. Every edit, truncation and deletion the checksums catch, every
  cross-check behind them, and crafted state files of every form refused
  before anything is sized from them. A write that fails part way, driven with
  the file size limit as a full disk would, leaves the part in memory and
  nothing half-written on disk. Threads failing at once save separate
  complete folders, and `Estimator::run_batch` hands the reported failure's
  record to the caller.
- **`test_v11311_failure_point`.** The shot a failure names, on all four
  backends, against the shot the caller's observer was told.
- **`test_v11311_json`.** The shared JSON reader and writer under a
  decimal-comma locale, and `NoiseModel::to_json` / `from_json` round tripping
  every part bit for bit. The check under a decimal-comma C locale skips on a
  host that has none installed.
- **`test_v11311_svd_settings`.** `Fix`, `Throw`, `Ignore` and `Silent` on
  `MPSState`, `MPSSimulator` and `QuditMPS`, and each non-default setting's
  one-time note, once per layer per process.

### Known red

Eighteen tests, one or more per defect, each fixed in 1.1.31.2:

1. The circuit's `to_json`, its QASM 2 and 3 exporters and the noise model's
   integer fields follow the process's global C++ locale: under a
   decimal-comma locale `rx(0.5)` is written `rx(0,5)` and qubit 1234 as
   `1.234`, and a failed run saved in that state cannot be loaded.
   `V11311JsonLocale` (five tests).
2. A condition bit below -1, built by hand or read from JSON, runs the gate
   unconditioned. `V11311Preflight.AConditionBitBelowMinusOneIsRefused`,
   `FromJsonRefusesAConditionBitBelowMinusOne`.
3. A state observation whose label is longer than a file name may be loses
   every observation from the saved folder.
   `V11311FailedRunIo.AStateObservationWithALongLabelIsSavedAndLoadsBack`.
4. A saved run's seed is parsed leniently: `"-1"` wraps and trailing text is
   ignored. `V11311FailedRunIo.ASeedThatIsNotAStringOfDigitsIsRefused`.
5. Under `Conversion::Never`, the refusal of a starting state the backend could
   convert says the state "cannot be turned into" its form instead of naming
   `Conversion::Never`.
   `V11261InitialState.AnUnproducibleInitialStateFailsUnderConversionNever`.
6. An MPS factorisation failure inside a run names an internal helper as its
   entry point instead of `MPSSimulator::run`.
   `V11311FailurePoint.AFactorisationFailureInsideARunNamesTheRun`.
7. A `shots == 0` run walked shot by shot names no shot on the statevector and
   MPS backends, where the density-matrix and Clifford backends, and every
   backend's observers, name shot 0.
   `V11311FailurePoint.AShotsZeroRunWalkedShotByShotFailsInShotZero`,
   `V11301NoNorm.DenseRunsReportTheRefusal`.
8. MA-QAOA runs a whole noiseless optimisation on a non-finite initial theta,
   failing only when the final state is sampled, where the noisy path refuses
   it at once. `V11311Algorithms.MaqaoaRefusesANonFiniteInitialThetaUpFront`.
9. A save note names a part that could not be written without its folder
   (`0-dm.bin` for `observations/0-dm.bin`).
10. The message after a partial save agrees its verb and pronoun with the
    number of parts ("The observations was not saved; take it"); it becomes
    "Not saved: the observations. Take from memory with
    lindblad::take_failed_run()." Defects 9 and 10:
    `V11311FailedRunIo.AStateTooLargeToWriteStaysInMemoryAndTheMessageSaysSo`,
    `ObservationsThatCannotAllBeWrittenAreSavedNoneAtAll`,
    `TwoPartsThatCannotBeWrittenAreBothListed`.
11. `Estimator::run_batch`, when the failure it reports left no record, can
    discard the record the caller already held.
    `V11311FailedRunIo.ABatchLeavesTheCallersRecordWhenTheReportedFailureLeftNone`.

### Known gaps

Paths no test reaches, since reaching them would need a seam in the library:
the 4096 MiB fallback cap (every host answers the memory probe); the free-space
refusal; `InternalError` at the consistency checks and dispatcher guards; an
allocation failure while a record is assembled or the exception amended; the
big-endian word swap in state files; the cgroup memory room; the MPS
factorisation of a block that a kernel factorises and verification then
rejects (and with it `Ignore` using such a factorisation, its count and the
withdrawn fidelity figures, and the Gram route succeeding); a NaN the
optimiser proposes after a finite start; and a failure inside the Clifford
bit-sliced gate pass.

### Results

Six configurations, every leg failing exactly the eighteen tests listed under
Known red and nothing else (CachyOS Linux, native):

| Compiler | Target | Options | Tests | Passed | Skipped | Failed | Time |
|---|---|---|---:|---:|---:|---:|---:|
| Clang 23.1.1 | native | none (the documented build) | 3616 | 3589 | 9 | 18 | 18.1 s |
| Clang 23.1.1 | native | harvest | 3616 | 3596 | 2 | 18 | 17.6 s |
| Clang 23.1.1 | x86-64-v3 | harvest | 3616 | 3596 | 2 | 18 | 16.6 s |
| GCC 14.3.1 | native | harvest | 3616 | 3596 | 2 | 18 | 20.5 s |
| GCC 14.3.1 | x86-64-v3 | harvest | 3616 | 3596 | 2 | 18 | 17.0 s |
| Clang 20.1.8 | native | harvest | 3616 | 3596 | 2 | 18 | 18.2 s |

3616 tests across 345 suites. The documented build skips the seven
theta-harvest tests; every leg skips the large register-size margin test and
the decimal-comma C locale check, which this host cannot run. The Python tool
suites pass: 66 tests (5 skipped) and the 5 histogram tests.

## [1.1.31.0] - 2026-10-02

Every `run()` of the four qubit simulators and `LocalBackend` now either
returns an answer or throws (#121). Until now the statevector and density-matrix
simulators and `LocalBackend` reported a failure by returning a result with
`success == false`, which kept the counts of the shots that had finished and
read as an answer to any caller that did not check the flag. The MPS and
Clifford simulators threw, but refused some circuits only when the failing gate
was reached. Every failure a run can meet is now one of four Lindblad exception
types whose message names the run. Everything the circuit, the options and the
run plan decide on their own is checked before the first gate, on every
backend, including a check that did not exist: a gate parameter that is NaN or
infinite. A run that fails after its first gate keeps what it computed, in a
per-thread slot and by default in a folder on disk that the exception names and
`load_failed_run()` reads back. The result types lose their success flag, since
a returned result is always an answer. The qubit limit, the memory cap and the
MPS factorisation's handling of a rejected split become explicit settings. The
change is breaking: 52 test sources that no longer compile are out of this
release's build, and two tests ship red; both are listed under Known red.
Closes #121.

### Added

- **Four exception types, in `errors.hpp`.** `InvalidArgument`, `OutOfRange`,
  `RuntimeFailure` and `InternalError` each derive from their standard
  counterpart (`std::invalid_argument`, `std::out_of_range`,
  `std::runtime_error`, `std::logic_error`), so existing handlers keep
  matching, and from the mixin `lindblad::Error`, which carries
  `entry_point()`, `where()` and `saved_to()`. `where()` is a `FailurePoint`:
  the shot, the instruction index, its gate and its qubits.
  `catch (const lindblad::Error&)` catches every failure a `run()` of these
  backends raises, including every refusal before its first gate. A message
  starts with the run that failed and, when one instruction is at fault, ends
  with it: `(instruction 4: cx on qubits 0, 1) at shot 7`. A failure met during
  the run that names no instruction of its own, such as a state left with no
  norm, reaches the caller naming the shot and instruction the run had reached.
  `InternalError` is raised only for a defect in Lindblad, and its message asks
  for a report. `RunPhase` (`BeforeFirstGate`, `MidRun`) says whether stopping
  now would lose any work.

- **A failed run is kept: `FailedRun`, `take_failed_run()` and
  `load_failed_run()`**, in `failed_run.hpp`. A run that fails after its first
  instruction has executed leaves a record holding:
  - the counts of the shots that finished;
  - every observation made, with each observer's buffered firings flushed;
  - the state being evolved, moved rather than copied;
  - the circuit, and the noise model of a density-matrix run;
  - the seed actually used, every option, and where the run was.

  The record goes into a per-thread slot, which `take_failed_run()` empties.
  By default it is also saved to a new folder under
  `$XDG_STATE_HOME/lindblad/failed-runs` (else
  `~/.local/state/lindblad/failed-runs`, or `%LOCALAPPDATA%` on Windows):
  - a Lindblad exception is rethrown naming that folder in its message and in
    `saved_to()`, followed by a sentence naming any part the folder does not
    hold; any other exception keeps its type and object, and the record in the
    slot names the folder;
  - the folder is written as `<name>.partial` and renamed when complete, a part
    that cannot be written whole is removed, and on POSIX systems only its
    owner can read it;
  - the manifest holds each file's size and CRC-32C, and `manifest.crc32c`
    holds the manifest's. `load_failed_run()` checks the manifest first, then
    every listed file, before reading any, and refuses a state file or circuit
    that disagrees with the manifest on its width or form;
  - state files are little-endian on every host, so a folder loads on any
    machine.

  What was written is released from memory. A state too large for the free
  space stays in memory, with a note saying so, and a record that cannot be
  assembled under memory exhaustion still keeps the state, the counts and the
  observations. `RunPlan::Options::save_failed_runs` turns saving off, and
  `failed_run_dir` chooses the folder. Lindblad never deletes a saved run; the
  failures page says how much disk one can take.

- **`QubitLimit` (`Enforce`, `Lift`)** on `StatevectorSimulator::Options`,
  `MPSSimulator`, `MPSState` and `LocalBackend::Config`, and as an argument to
  the `Statevector` constructor and `StabilizerState::to_statevector()`.
  `Enforce`, the default, keeps a statevector at 30 qubits and the MPS dense
  fallback at 25. `Lift` raises them to 59 and 31: 59 is the widest state whose
  byte count fits 64 bits, and the MPS fallback stops at 31 because it
  factorises a `2 x 2^(n-1)` block with `int` dimensions. Widening that
  factorisation is tracked in TODO. A register over the limit is refused before
  the first gate, with a message naming the setting that lifts it, and
  `LocalBackend::max_qubits()` follows the config.

- **A run budget.** After the checks before the first gate, a run checks every
  further allocation against the memory cap before making it: an MPS chain's
  two-site updates, its dense fallbacks and its dense sampling, every state
  conversion an observer asks for, and the copies a `StateObserver` keeps. Going
  over raises `RuntimeFailure` naming the allocation, its size, the peak it
  would reach and the cap, and the run is kept like any other failed run.

- **`max_memory_mb` on `CliffordSimulator::Options` and `MPSSimulator`**, with
  `NO_MEMORY_CAP` and `FALLBACK_MEMORY_CAP_MB` in `types.hpp`. `LocalBackend`
  passes its cap to every backend it runs.

- **What an MPS split does with a factorisation it rejects**:
  `svd_rejection`, `svd_accept_gram` and `svd_report` on `MPSState`,
  `MPSSimulator` and `QuditMPS`, with `SvdRejection` and `SvdReport` in
  `types.hpp`. Every factorisation is verified, and a kernel can also decline a
  block:
  - `SvdRejection::Fix`, the default, repairs a rejection with autonne's Jacobi
    and then, only when `svd_accept_gram` is on, the Gram route, verifying each,
    and throws when no permitted rung repairs it;
  - `Throw` ends the run at the first rejection;
  - `Ignore` uses a rejected factorisation as it is, unverified, and withdraws
    both fidelity figures; a declined block still descends the ladder, since
    there is nothing to use;
  - `SvdReport::Warn`, the default, warns at each rung taken and each
    unverified use, and `Silent` only counts them;
    `ignored_rejection_count()` joins the rescue counters.

  Every setting that is not its default, and every non-default `SVDMethod`
  (`EigenBDC` included), emits a one-time note per MPS layer saying it is in
  force.

- **`Response::Auto`**, now the default `RunPlan::Options::response`. It throws
  when a refusal is decided before any instruction of any shot has run. After
  that it warns and leaves the observation out. Observers read the phase from
  `ObservationContext::phase`, and the run's name from the new `entry_point`
  on `ObservationContext` and `PreflightContext`;
  `detail::refuse_observation(ctx, message)` delivers a refusal from either.

- **`NoiseModel::to_json()` and `NoiseModel::from_json()`**, a lossless round
  trip with operators at 17 significant digits. `from_json()` refuses a wrong
  format, version, channel width or operator length.

- **`hw::recent_available_memory_bytes()`**, the available-memory reading
  refreshed at most once a second. The automatic memory cap reads it, so a
  small run does not pay for reading `/proc/meminfo`.

- **`ObservationBundle::payload(label)`**, the payload under a label whatever
  its kind, which a saved bundle is written and read back through.

### Changed

- **Breaking: every `run()` throws on failure, and the result types have no
  success flag.** `StatevectorSimulator`, `DensityMatrixSimulator` and
  `LocalBackend` no longer return a failed result; the failure propagates with
  its own type, and `success` and `error_message` are gone from their result
  types and from the Python bindings. An exception from the caller's own
  observer, and `std::bad_alloc`, arrive as themselves. The two simulators used
  to reduce both to a flag and a message.

- **Breaking: everything the circuit decides is refused before the first gate,
  on every backend.** Every qubit, classical-bit and condition-bit index is
  checked first, over the whole circuit, as an `OutOfRange` naming the run and
  the instruction. Then one pass over the instructions checks, in this order:
  - unbound parameters;
  - the operand count for each gate type (a MEASURE or RESET acts on exactly
    one), and repeated operands;
  - the parameter count, and parameters that are not finite;
  - a `UNITARY` matrix of the wrong size, and a `PERMUTATION` map that is not a
    bijection;
  - what the backend cannot apply. On MPS, that is a dense-fallback gate wider
    than the chain's limit. On Clifford, a gate with no tableau form, or a
    rotation that is not a multiple of pi/2.

  Each raises `InvalidArgument`, or `OutOfRange` for an index. The MPS and
  Clifford checks among them raised `std::runtime_error` when the gate was
  reached, so a `catch (const std::runtime_error&)` around such a run no longer
  matches. `StatevectorSimulator::simulate_circuit()` and `eval_expectation()`
  run the same pass, and `eval_expectation()` checks the qubit limit and the
  memory cap for the state it allocates.

- **Breaking: every other refusal a run meets is a Lindblad type naming the
  run**: a noise channel of the wrong width, an anchor or label that does not
  resolve and two observers on one label, an observer asking for something
  that does not exist (including an observable with no terms, the wrong width,
  or not Hermitian), and a starting state that cannot be produced, an MPS chain
  with no norm included. Physical validation and the observable checks raise
  `InvalidArgument` naming what asked; the SVD ladder and every `normalize()`
  raise `RuntimeFailure`. `MPSState::to_statevector()` refuses a chain over its
  dense limit with `InvalidArgument`, where it raised `std::runtime_error`.

- **Breaking: `max_memory_mb = 0` is automatic, not unlimited.** It resolves to
  the memory the machine reports available, or to 4096 MiB when the machine
  gives no coherent reading. On Linux that reading answers to the memory limits
  of the cgroups the process runs in (a container, a systemd slice, a batch
  job): the smaller of `MemAvailable` and the room under the tightest limit.
  Before the first gate, a run is refused when its fixed buffers exceed that
  cap:
  - on the statevector simulator, two states;
  - on the density-matrix simulator, one matrix;
  - on the Clifford simulator, three tableaux.

  Pass `NO_MEMORY_CAP` for no cap.

- **Breaking: `svd_rescue` is replaced** by `svd_rejection`, `svd_accept_gram`
  and `svd_report` (see Added). Under the defaults the Gram route is no longer a
  rung, so a block that both the selected kernel and Jacobi fail to factorise
  ends the run instead of being rescued; `svd_accept_gram = true` restores the
  rung. When the Gram route is used, the weight below its validity floor counts
  toward `fidelity_lower_bound()`, so the bound stays a bound.

- **Breaking for observer authors: `detail::refuse_observation`,
  `detail::produce_state` and `detail::charge_allocation` take the run phase**,
  and take the run's entry point as a last argument. The context forms
  (`refuse_observation(ctx, message)`, `produce_state(ctx, ...)`,
  `charge_allocation(ctx, ...)`) take both from the context.

- **Refusals met mid-run warn by default.** The old default `response` was
  `Throw`; under `Auto`, refusals decided before the first gate still throw.
  A refusal met later leaves that observation out with a warning, instead of
  ending a run that has already paid for its shots. Examples are an MPS
  observation over the memory guard at its anchor, and an anchor at the start
  of a later shot. The same knob now governs the entropy observer's
  eigensolver failing mid-run, which threw `std::runtime_error`.

- **`Estimator` and `Sampler` let a failed run's exception through with its own
  type.** They used to rethrow it as `std::runtime_error` with a prefix.
  `Estimator::run_batch` moves the lowest-indexed failure's record into the
  calling thread's slot along with its exception, and only when that failure
  stored one.

- **MA-QAOA refuses a parameter that is NaN or infinite** with
  `InvalidArgument`, with or without a noise model.

- **Internal consistency checks raise `InternalError`**: the MPS chain's
  centring before sampling, the stabilizer projector's and outcome slab's
  checks, the entropy observer's bond-cut check, and the Clifford and MPS gate
  dispatchers' guards behind the pass before the first gate. Each raised a
  standard exception.

- **`hw::available_memory_bytes()` counts only a coherent reading.** The
  `MemAvailable` figure must parse, be non-zero, convert to bytes without
  overflow, and be no larger than `MemTotal`; on Linux it also answers to the
  process's cgroup memory limits. Any other reading counts as 0.

- **CI** points saved failed runs at the runner's temporary directory.

- **Documentation**: a new failures page covers:
  - the exception types, and every failure a run can meet with its knob;
  - the qubit limit, the memory cap and its cgroup limits, and why an
    out-of-memory kill cannot be caught;
  - the failed-run record, its folder and its loader.

  These pages follow it: simulators (including the factorisation settings),
  qudit simulators, observation, backends, statevector, noise, hardware info,
  estimator, sampler, gates and QFT, and so do the nine algorithm pages, the
  API overview, the architecture page and the development guide. The README
  drops the Python bindings from its feature list. The build, architecture and
  visualisation pages say the bindings are unmaintained: nothing builds or
  tests them.

### Fixed

- **A NaN or infinite gate parameter reached the state.** Nothing checked gate
  parameters for finiteness, so `rx(q, NaN)` ran and filled the state with NaN.
  It is refused before the first gate.

- **A final state that is zero or not finite was returned as an answer** when
  the circuit had no measurement. The statevector, density-matrix and MPS
  simulators now refuse it with `RuntimeFailure` and keep the run. Only input
  let through by `Validation::Warn` or `Validation::Ignore` can produce one.

- **An instruction built by hand with too few operands or parameters for its
  type** was read past the end of its lists by the gate kernels, and on MPS
  could run as the identity; a MEASURE or RESET given several qubits measured
  only the first. All are refused before the first gate.

- **A failed noisy evaluation inside MA-QAOA was scored as `1e12`**, and the
  optimiser carried on as if the point were merely bad. The failure now ends
  the optimisation with the run's exception.

- **`Shor` read a failed order-finding run as "no order found"**, from its
  empty counts. The run's exception now propagates.

- **The `Statevector` constructor leaked its first buffer** when allocating the
  second one failed.

- **`StabilizerState::to_statevector()` allocated two scratch arrays of `2^n`
  entries before the width was refused**: 32 GiB at 31 qubits. The limit is
  checked first.

- **`QuantumCircuit::from_json()` read numbers in the process's locale**, so
  under a locale with a decimal comma it misread every angle, and it
  truncated a fractional value where an integer belongs. Numbers are read in
  the C locale, a subnormal reads as itself, and a fraction or an out-of-range
  value where an integer belongs is refused. `NoiseModel::from_json()` and the
  failed-run files read the same way.

- **The Google Benchmark dependency failed to build under clang 23**, which
  classes its `__COUNTER__` probe as a pedantic extension that Benchmark's
  unconditional `-pedantic-errors` makes an error. Its targets build with
  `-Wno-c2y-extensions` wherever the compiler knows the flag.

### Known red

Two tests fail on purpose; each pins behaviour this release changes, and the
test release that follows corrects them:

- `R1121Mps.ToStatevectorThrowsAboveQubitLimit` expects `std::runtime_error`
  from a chain over the dense limit, which is now `InvalidArgument`.
- `V11251CliffordRandom.OneNonCliffordInstructionSpoilsTheWholeCircuit` expects
  `std::runtime_error` for a non-Clifford rotation, which is now an
  `InvalidArgument` raised before the first gate.

52 test sources are commented out of the test build (975 tests in 101 suites),
because they no longer compile: 46 read `success` or `error_message`, directly
or through a shared helper, and 6 set `svd_rescue` or call the SVD ladder with a
bool. They return, respelled, in the test release that follows.

### Known behaviour

Every test that fails a run on purpose after its first gate is among the
sources out of this build, so this release's suite saves no failed-run folder,
and the saving and loading paths are not exercised by it.

### Results

Six configurations, every leg failing exactly the two tests listed under Known
red and nothing else (CachyOS Linux, native):

| Compiler | Target | Options | Tests | Passed | Skipped | Failed | Time |
|---|---|---|---:|---:|---:|---:|---:|
| Clang 23.1.1 | native | none (the documented build) | 2519 | 2510 | 7 | 2 | 13.7 s |
| Clang 23.1.1 | native | harvest | 2519 | 2517 | 0 | 2 | 14.3 s |
| Clang 23.1.1 | x86-64-v3 | harvest | 2519 | 2517 | 0 | 2 | 13.0 s |
| GCC 14.3.1 | native | harvest | 2519 | 2517 | 0 | 2 | 15.7 s |
| GCC 14.3.1 | x86-64-v3 | harvest | 2519 | 2517 | 0 | 2 | 15.4 s |
| Clang 20.1.8 | native | harvest | 2519 | 2517 | 0 | 2 | 15.1 s |

2519 tests across 223 suites. The documented build skips the seven
theta-harvest tests; the large register-size margin test is among the sources
out of this build. The Python tool suites pass: 66 tests (5 skipped) and the 5
histogram tests.

## [1.1.30.3] - 2026-09-29

The patch that lets the test suite build on Clang 18 again. One test in the
1.1.30.1 QR suite captured a structured binding in a lambda, which Clang 18
refuses in any file compiled with OpenMP, so the test target of 1.1.30.1 and
1.1.30.2 did not compile there. The library itself built throughout, and no
library code changes in this release.

### Fixed

- **The test suite compiles on Clang 18.** In
  `V11301QrSeam.TheTransposedCallIsAnLqOfTheRowMajorBuffer`, the lambda
  reading the Q factor captured `b_cols`, a name bound by
  `for (const auto& [b_rows, b_cols] : shapes())`. Clang 18 rejects any lambda
  capture of a structured binding in a file compiled with `-fopenmp`
  (`capturing a structured binding is not yet supported in OpenMP`), whether or
  not an OpenMP region is involved; Clang 20 and 22 and GCC 13 and 14 accept
  it. The loop now reads each shape into named variables, with a comment
  saying why. No assertion, tolerance or shape changed. It was the only such
  site: every other source file compiled on Clang 18, and the library built
  and linked.

### Results

Six configurations, every leg passing (CachyOS Linux, native):

| Compiler | Target | Options | Tests | Passed | Skipped | Failed | Time |
|---|---|---|---:|---:|---:|---:|---:|
| Clang 22.1.8 | native | none (the documented build) | 3494 | 3486 | 8 | 0 | 17.5 s |
| Clang 22.1.8 | native | harvest | 3494 | 3493 | 1 | 0 | 18.3 s |
| Clang 22.1.8 | x86-64-v3 | harvest | 3494 | 3493 | 1 | 0 | 16.4 s |
| GCC 14.3.1 | native | harvest | 3494 | 3493 | 1 | 0 | 20.0 s |
| GCC 14.3.1 | x86-64-v3 | harvest | 3494 | 3493 | 1 | 0 | 18.3 s |
| Clang 20.1.8 | native | harvest | 3494 | 3493 | 1 | 0 | 18.3 s |

3494 tests across 324 suites, all passed. The documented build skips the seven
theta-harvest tests and the large register-size margin test; the harvest legs
skip the margin test alone. The Python tool suite passes with 66 tests, 5
skipped where no harvest build is given. The corrected test source compiles
under Clang 18.1.8.

## [1.1.30.2] - 2026-09-28

The patch for the ten tests 1.1.30.1 shipped red, and for what fixing them
turned up. Every sampler and collapse draws from the state's own normalised
distribution and refuses a state with no norm. A RESET is a collapse in every
shot. An MPS chain keeps its reads and its fidelity figures right after a gate
that is not unitary. Every simulator refuses a circuit with no qubits, and
`QuditMPS::apply_2qudit` judges a reversed pair once. Two options that were
documented and never read, `max_memory_mb` and `max_parallel_threads`, now do
what their documentation says. The Clifford simulator's answer for a circuit
with no MEASURE, and the transpiler's level 1 pipeline, change. All ten tests
listed under 1.1.30.1's Known red pass, and nothing ships red.

### Fixed

- **Every dense sampler divides by the state's own total.**
  `Statevector::sample_counts` and `measure_once`, the statevector
  simulator's terminal sampling, the density-matrix simulator's sampling,
  `QuditStatevector::measure` and `QuditDensityMatrix::measure` all assumed
  their weights summed to 1 and gave the missing weight to the last outcome. On
  a truncated chain sampled through the dense path that put 22.6% of the shots
  on an outcome of probability zero. Each outcome is now drawn with probability
  weight / total, the rule the MPS samplers already followed, and no draw can
  select an outcome of weight zero: the old search could, for a draw of exactly
  0 or one landing on a boundary.
- **The dense collapses sum both halves.** The statevector and density-matrix
  simulators' MEASURE and RESET took the probability of 1 as 1 - p0, so a short
  state could collapse onto an outcome of weight zero and be left with no norm,
  and they skipped renormalising below a hand-typed 1e-15. The outcome is drawn
  from p0 / (p0 + p1) and the state divided by the drawn half, which is never
  zero.
- **A state with no norm is refused before anything is drawn.** A zero or
  non-finite state gave 1, 0, a coin flip or the last basis state, depending on
  the class. Every collapse and sampler now throws `std::runtime_error` on the
  threshold its class's `normalize()` refuses at, leaving the caller's
  generator as it was; the statevector and density-matrix simulators report it
  through `Result`. Both MPS layers also dropped a floor of 1e-30 under which a
  draw split 50/50, took digit 0, or skipped renormalising: with the refusal in
  front of it, the floor caught only chains `normalize()` accepts, with a norm
  between machine epsilon and about 1e-15, and drew wrongly from them.
- **A RESET is a collapse in every shot.** The statevector and MPS simulators
  treated a RESET on a qubit nothing had measured as deterministic and served
  every shot from one collapse. A RESET that can change the state now sends a
  run shot by shot on the statevector, MPS and Clifford simulators, and a
  circuit with a RESET and no MEASURE draws one sample of the whole register
  from each shot's final state. A RESET on a qubit known to be |0> changes
  nothing and keeps the single pass: the qubit is known |0> when the initial
  state puts it there and nothing has acted on it, or after an unconditioned
  RESET. The density-matrix simulator applies RESET as a channel and is
  unchanged.
- **A non-unitary single-site gate off the MPS centre no longer breaks the
  chain's reads.** Both MPS layers read the norm, marginals, measurements and
  samples at the orthogonality centre, trusting every site outside the open
  span to be orthonormal, and a single-site gate never widened the span. A
  matrix applied under `Validation::Ignore`, or accepted by `Warn` or a wide
  `atol`, broke that site while the span still vouched for it: H then diag(2, 1)
  on a site away from the centre left `norm_sq()` reading 1 where the state
  holds 5/2. A single-site gate whose matrix is not unitary to
  `DEFAULT_PHYSICAL_ATOL` now widens the span over its site, so the next move of
  the centre sweeps it. The matrix is applied as given and nothing is reported.
- **The fidelity figures empty after a gate that is not unitary.**
  `fidelity_estimate()` and `fidelity_lower_bound()` are derived for unitary
  gates between splits, and a collapse already emptied them for that reason; a
  non-unitary gate, single-site or two-site, left them reporting. They now
  empty on both MPS layers.
- **`QuditMPS::apply_2qudit` judges a reversed pair once**, under the caller's
  policy, and applies the matrix that judgement produced. It re-entered itself
  with default options, so a matrix accepted under `Ignore`, `Warn` or a wider
  `atol` was rejected on a reversed pair.
- **Every simulator refuses a circuit with no qubits**, at every shot count and
  before touching any state, with `std::invalid_argument` whose message opens
  with the entry point: `MPSSimulator::run: the circuit must have at least 1
  qubit (got 0)`. The statevector and density-matrix simulators report it
  through `Result`. A zero-qubit `MPSState` stays a valid object.
- **`RemoveResetInZeroState` keeps a RESET that follows a conditioned one.** It
  took every RESET to leave its qubit at |0>, a conditioned one included,
  though its condition may not hold, and removed the next RESET on that qubit.
  In `x(0); measure(1, 0); if (c0 == 1) reset(0); reset(0)` it removed the
  second reset, leaving qubit 0 at |1>.
- **`max_memory_mb` is enforced.** Documented on
  `StatevectorSimulator::Options` and `LocalBackend::Config` as a budget "used
  for preemptive error checking", it was read by nothing. It is the most memory
  the caller gives a run, in MiB, counting the full-size states the run holds at
  once: two for the statevector simulator (the working buffer and the copy
  returned in `Result`), one density matrix for the density-matrix simulator,
  which gains the option. A run that needs more is refused through `Result`
  before anything is allocated, and `LocalBackend` passes its setting on.
- **`max_parallel_threads` is enforced.** Documented as an OpenMP thread cap on
  the same two structs, it was read by nothing. It now caps every parallel
  region of `StatevectorSimulator::run`, `simulate_circuit` and
  `eval_expectation`, and of `LocalBackend::run` on whichever backend it picks,
  for the length of the call; the caller's own setting is back when the call
  returns, even if it throws. 0 leaves OpenMP's choice in force, and a
  negative value is refused.

### Changed

- **BREAKING: the Clifford simulator samples a circuit with no MEASURE on the
  whole register.** It recorded an all-zero key `n_clbits` wide in every shot,
  which reads exactly like a measurement of zeros. It now draws qubit q to key
  position q, `n_qubits` wide, as the statevector, density-matrix and MPS
  simulators already did. On the terminal path that costs one elimination
  of the tableau per run.
- **BREAKING: no preset level runs `RemoveResetInZeroState`.** The pass takes
  every qubit to start at |0>, and a run from a `RunPlan` initial state does
  not, so a circuit transpiled at level 1 or above lost resets that act on the
  supplied state. The simulators recognise a RESET that cannot change the state
  at run time, knowing the state the run starts from. The pass is still
  available to compose by hand, for a circuit that will start at |0> on a
  device.
- **A per-shot run computes its shared start once.** Everything before the
  first MEASURE, RESET or conditioned instruction is the same in every shot and
  draws nothing, so an unobserved run of more than one shot computes it once
  and starts every shot from a copy. The counts for a seed are exactly those of
  a run that repeats it, and an observed run still repeats it, so each anchor
  fires once per shot. The MPS and Clifford simulators always do this; the
  statevector and density-matrix simulators follow the new
  `Options::prefix_reuse`. The MPS profile figures count what the run
  performed: the shared start's splits once, each trajectory's own per shot,
  so a run of N shots no longer reports N times its prefix.
- **Docs.** The simulators page gains the RESET rule, the whole-register rule,
  the shared start, an Unchecked Gates section for the MPS chains, the
  density-matrix `Options`, and the refusals; validation, statevector, qudit,
  transpiler and backends pages follow.

### Added

- **`UncheckedGates { Track, AssumeUnitary }`** on `MPSState`, `QuditMPS` and
  `MPSSimulator`, which copies it onto every chain it builds. It decides
  whether a gate applied under `Ignore` with `Repair::None`, which measures
  nothing, is measured for the chain's own records. `Track`, the default,
  measures it; `AssumeUnitary` takes it to be unitary, for a caller who knows
  their matrices are and accepts wrong reads if one is not. Every other policy
  measures anyway, and gates the MPS simulator builds itself are never measured.
- **`PrefixReuse { Hardware, Manual, Off }`** on
  `StatevectorSimulator::Options` and the new `DensityMatrixSimulator::Options`.
  `Hardware`, the default, keeps the shared start when the operating system
  reports at least twice its size available and the run with it fits
  `max_memory_mb`; `Manual` when it fits `max_memory_mb`; `Off` never. On the
  statevector simulator the copy is released before the result's copy is made,
  so it never raises the two-state peak.
- **`hw::available_memory_bytes()`**, the memory the operating system reports
  it can allocate now without swapping: `MemAvailable` on Linux, available
  physical memory on Windows, free and inactive pages on macOS. 0 when unknown.

### Tests

- **Five new files, 37 tests in 10 suites.**
  `test_v11302_unchecked_gates.cpp` (11): the span and the fidelity figures
  after unitary and non-unitary gates under each setting and policy, a run's
  circuit matrices judged under their own policy, library gates untouched, and
  the qudit layer. `test_v11302_normalised_draws.cpp` (7): the draw never lands
  on a weight of zero, short dense states sampled and collapsed as themselves on
  every dense class and simulator, and chains of norm 4 eps measured as
  themselves, with the refusal at exactly `normalize()`'s threshold.
  `test_v11302_reset_sampling.cpp` (15): which RESETs cannot change the state,
  a leading RESET keeping the single pass, RESET-only circuits against the
  analytic distribution on all four simulators, the shared start giving a
  rerun's seeded counts, observed runs firing once per shot, `max_memory_mb`,
  and the transpiler pass. `test_v11302_thread_cap.cpp` (4): the cap inside a
  run and the caller's setting after every entry point.
- **Eight tests rewritten for the changed contracts.** The seven per-shot
  profile pins of #126, three in `V11281SvdTime` and four in
  `V11282ProfileTotals`, run a circuit with a split on each side of the
  measurement and expect the shared start once plus N times a trajectory's
  own, derived from runs of each; `SeedingRebuildsAreCountedPerShot` is renamed
  `SeedingRebuildsAreCountedAsPerformed`.
  `V11251CliffordSampling.CircuitWithoutMeasurementRecordsAllZeroKeys` is
  renamed `CircuitWithoutMeasurementSamplesTheWholeRegister` and checks the
  exact distribution on both sampling routes.
- **The ten tests 1.1.30.1 shipped red pass unedited.**

### Results

Six configurations, every leg passing (CachyOS Linux, native):

| Compiler | Target | Options | Tests | Passed | Skipped | Failed | Time |
|---|---|---|---:|---:|---:|---:|---:|
| Clang 22.1.8 | native | none (the documented build) | 3494 | 3486 | 8 | 0 | 17.9 s |
| Clang 22.1.8 | native | harvest | 3494 | 3493 | 1 | 0 | 18.5 s |
| Clang 22.1.8 | x86-64-v3 | harvest | 3494 | 3493 | 1 | 0 | 17.7 s |
| GCC 14.3.1 | native | harvest | 3494 | 3493 | 1 | 0 | 21.5 s |
| GCC 14.3.1 | x86-64-v3 | harvest | 3494 | 3493 | 1 | 0 | 27.0 s |
| Clang 20.1.8 | native | harvest | 3494 | 3493 | 1 | 0 | 18.0 s |

3494 tests across 324 suites, all passed. The documented build skips the seven
theta-harvest tests and the large register-size margin test; the harvest legs
skip the margin test alone. The Python tool suite passes with 66 tests, 5
skipped where no harvest build is given, and the 5 histogram tests pass
against one.

## [1.1.30.1] - 2026-09-27

The test release for 1.1.30.0. It returns the ten test sources 1.1.30.0 took
out of the build, 147 tests in 18 suites, with their reads and writes of the
site tensors respelled to `tensors()` and `set_tensors()`, and adds 94 tests:
92 in 19 new suites and two in existing ones. They cover canonical form on
both MPS layers, the fidelity figures, measurement and sampling at the
orthogonality centre, and the QR step the centre moves by. They found five
defects, and ten tests ship red against them, listed under Known red.

### Tests

- **`test_v11301_canonical_form.cpp`**, 26 tests, the qubit layer. After every
  operation that moves or keeps the open span (single- and two-qubit gates in
  both operand orders, adjacent and routed through a SWAP chain,
  `canonicalize`, `set_tensors`, `rebuild_from_statevector`, `normalize`, a
  collapse, a run with MEASURE and RESET), every site left of the span is read
  off as left-orthonormal and every site right of it as right-orthonormal, and
  the state matches a dense reference. A capped split from a chain handed in
  with a deliberately distorted gauge keeps exactly the projection of the
  state onto its leading Schmidt directions, a split of the distorted block
  itself is shown to land elsewhere, and the discarded weight and both
  fidelity figures equal what the dense Schmidt spectrum predicts (#128).
  `CanonicalForm::Always` focuses before every split; `Auto` splits in place
  when the cap cannot bind, focuses at a cap one below the block's rank bound
  and at any cutoff above `MPS_DEFAULT_CUTOFF`; the two agree in the exact
  regime, and `Auto` keeps the wider bonds 1.1.30.0 measured on a 16-qubit
  brickwork. `norm_sq()`, `probabilities_single()`, `normalize()` and the
  entropy observer's bond spectrum are checked on every shape of open span.
  `set_tensors()` refuses each malformed chain with a message naming the first
  violation and leaves the chain untouched; a valid one opens the span over
  every site, resets both figures to 1 and keeps the counters. The zero-qubit
  chain is the scalar 1.

- **`test_v11301_qudit_canonical_form.cpp`**, 19 tests, the qudit layer at
  d = 3 and d = 4: the same checks with d in the rank bound, plus
  `left_canonicalize()` and `right_canonicalize()` equal to the sequential SVD
  of the dense state from either end, `measure()` changing nothing but the
  gauge, and both oracles rebuilding in place with the object's own settings
  and accumulating its counters and figures.

- **`test_v11301_fidelity_figures.cpp`**, 20 tests. The shared ledger against
  closed forms: one split, the two-rotation example that separates the
  estimate from the floor, ten thousand splits at a fraction of 1e-20 still
  moving the floor, the clamps, and the floor never above the estimate. On
  both layers the figures survive a copy, a gauge change and normalisation,
  reset on `set_tensors()`, extend on a rebuild, are not folded by
  `absorb_profile()`, and are empty for good after any collapse, while a run
  whose measurements are all terminal returns them unchanged. On runs whose cap
  binds, under both policies, the floor stays below the true fidelity from a
  dense reference, and `truncation_error()` equals both the fall in
  `norm_sq()` and one minus the estimate. A two-qubit chain shows the estimate
  above the truth in one case and below it in another.

- **`test_v11301_sampling.cpp`**, 19 tests. The terminal sampling rule as
  documented, observed through the returned chain's centre: the path flips
  between one shot count and the next at the documented cost ratio, the dense
  path stops at one last-level cache instance, and both key counts by the
  measured clbits. Both paths match the chain's own distribution within a
  derived statistical bound. `measure_qubit()`, `measure_sequential()` and
  `measure_qudit()` are replayed draw for draw against the dense rule, with
  the post-measurement state compared amplitude for amplitude and the engine
  advanced by exactly the documented draws; RESET consumes the same draw as
  MEASURE and clears the qubit.

- **`test_v11301_qr_seam.cpp`**, 8 tests, on `detail::qr_thin`: reconstruction
  and orthonormality for tall, wide and square inputs in both storage orders,
  rank-deficient and zero ones included, an exactly upper trapezoidal R, both
  orders factorising bit for bit alike, the LQ-by-transpose identity the
  leftward centre step relies on, and a non-finite entry carried into the
  factors rather than hidden.

- **The ten returned sources.** The Shor poison block is now built at the
  chain's centre, where the library factorises it, so its four singular values
  are 1/2 rather than 1, derived from its rank; a new
  `LibrarySvdPath.TheBuiltPoisonThetaIsTheCanonicalBlock` shows the block
  carries the chain's norm and the state's Schmidt spectrum. The tests that
  wrote a NaN into a site put it there through a gate under
  `Validation::Ignore`, since `set_tensors()` refuses one. The qudit frontier
  probe replaces its fixed fidelity floor with the chain's own floor, checked
  against the dense state at every cap. The theta-harvest block is handed in
  through `set_tensors()` under `CanonicalForm::Auto`, so the harvest still
  sees the block as given. `MPS_DEFAULT_CUTOFF` is pinned to the documented
  budget.

- **The decomposition seam rule** counts `HouseholderQR` and its pivoting
  variants, allows the fixed-size QR in the KAK diagnostic, and adds
  `V11241SeamRules.NoConvenienceMemberInstantiatesADecomposition`, which
  rejects `m.jacobiSvd()`, `m.householderQr()` and the other member spellings
  that instantiate a decomposition without naming it.

### Known red

Ten tests fail deliberately, against five defects. The fixes are planned for
the next patch release.

- **The dense sampling path does not normalise a truncated chain** (one test).
  Truncation removes weight without renormalising, and the MPS sampler divides
  by the running total, but the dense path hands the chain's amplitudes to
  `Statevector::sample_counts()`, which assumes unit norm and assigns whatever
  weight is missing to the all-ones outcome. On the test's chain, which had
  lost 22.6% of its weight, 90567 of 400500 shots (22.6%) landed on an outcome
  of probability zero. The documentation says both paths draw from the same
  distribution. `V11301Sampling.ATruncatedChainIsSampledAsItsOwnNormalisedState`.

- **`QuditMPS::apply_2qudit()` judges a reversed pair twice** (one test). With
  the operands in descending order it exchanges the matrix's digit roles and
  calls itself with the default validation options, so a matrix the caller
  accepted under `Ignore`, `Warn` or a wider tolerance is rejected by a policy
  the caller never passed. The qubit layer does not re-validate.
  `V11301QuditOperands.ReversedAndSwapRoutedOperandsAnswerToTheCallersPolicy`.

- **A zero-qubit circuit is treated four different ways** (one test). The MPS
  simulator runs one at zero shots and fails at sampling with a `Statevector`
  error, the Clifford and density-matrix simulators run it, and only the
  statevector simulator refuses it up front, with a message that does not
  name the simulator. Every simulator will refuse it up front, naming itself;
  a zero-qubit `MPSState` stays a valid object.
  `V11301SamplingPath.AZeroQubitRunIsRefusedUpFrontOnEveryBackend`.

- **A RESET before terminal measurements is collapsed once for every shot**
  (two tests). The statevector and MPS simulators sample terminal measurements
  from one forward pass, and a RESET on a qubit entangled with a measured one
  makes that pass random, so every shot repeats one outcome. The Clifford
  simulator already samples such circuits shot by shot, and the density-matrix
  simulator applies RESET as a channel. The code predates 1.1.30.0. The two
  backends will sample any circuit containing a RESET per shot, simulating the
  part before the first RESET once.
  `V11301ResetSampling.TheMpsBackendCollapsesEveryShot` and
  `TheStatevectorBackendCollapsesEveryShot`.

- **A state with no norm is measured instead of refused** (five tests). A zero
  or non-finite state has no distribution, yet every collapse and sampling
  entry point returns an outcome for one, and they disagree: 1, 0, a coin flip
  or the last basis state, depending on the class. Each will throw
  `std::runtime_error`, the type every `normalize()` raises for the same state,
  before drawing from the caller's engine. `V11301NoNorm.TheQubitChainRefusesEveryCollapse`,
  `TheQuditChainRefusesEveryCollapseAndSample`, `AnMpsRunRefusesToSampleOrCollapseIt`,
  `TheDenseStatesRefuseEverySample` and `DenseRunsReportTheRefusal`.

### Results

Six configurations, every leg failing exactly the ten tests listed under Known
red and nothing else (CachyOS Linux, native):

| Compiler | Target | Options | Tests | Passed | Skipped | Failed | Time |
|---|---|---|---:|---:|---:|---:|---:|
| Clang 22.1.8 | native | none (the documented build) | 3457 | 3439 | 8 | 10 | 16.8 s |
| Clang 22.1.8 | native | harvest | 3457 | 3446 | 1 | 10 | 17.5 s |
| Clang 22.1.8 | x86-64-v3 | harvest | 3457 | 3446 | 1 | 10 | 16.6 s |
| GCC 14.3.1 | native | harvest | 3457 | 3446 | 1 | 10 | 17.8 s |
| GCC 14.3.1 | x86-64-v3 | harvest | 3457 | 3446 | 1 | 10 | 19.2 s |
| Clang 20.1.8 | native | harvest | 3457 | 3446 | 1 | 10 | 18.0 s |

3457 tests across 314 suites. The documented build skips the seven
theta-harvest tests and the large register-size margin test; the harvest legs
skip the margin test alone.

## [1.1.30.0] - 2026-09-27

Both matrix-product-state simulators keep their chains in canonical form, so
every truncating bond split acts on the state's Schmidt coefficients (#128).
Until now a split truncated on the singular values of a two-site block in
whatever gauge gate application had left the chain in, and those values carry
the weight of the rest of the chain as well as the state's. On the 24-qubit
brickwork circuit of the comparison benchmarks, the same bond cap now gives a
fidelity of 0.967 where it gave 0.595 (χ = 16), and 0.9999994 where it gave
0.977 (χ = 64). The chain reports what truncation cost it, as an estimate and
as a rigorous lower bound (#98). Measurement, reset and sampling read the
orthogonality centre locally, and terminal sampling drops from O(n χ³) to
O(n χ²) per shot, which takes that circuit's χ = 64 run from 4.2 s to 0.26 s.
The site tensors become private, a breaking change, and ten test sources that
read them directly are out of this release's build.

### Added

- **Canonical form on `MPSState` and `QuditMPS`.** Each chain keeps an open
  span `[lo, hi]`: every site left of it is left-orthonormal, every site right
  of it right-orthonormal, and `lo == hi` is mixed canonical form centred on
  that site. `open_span()` reports it and `canonicalize(site)` moves the centre
  there. The centre moves by exact QR and LQ steps, which never truncate and
  leave the state, the truncation total and the SVD counters unchanged.
  Closes #128.

- **`CanonicalForm` (in `types.hpp`) and `canonical_form` on `MPSState`,
  `QuditMPS` and `MPSSimulator`.** `Always`, the default, moves the centre onto
  every two-site block before splitting it. `Auto` moves it only where
  truncation can bind: when the block's rank bound `min(d chi_L, d chi_R)`
  exceeds `max_bond_dim`, or when the cutoff is above `MPS_DEFAULT_CUTOFF`.
  Elsewhere `Auto` skips the QR steps, but a split outside the centre keeps
  directions that are rounding noise in the state and not in its block. On a
  16-qubit brickwork at a cap that truncates nothing, `Auto` ends with a middle
  bond of 256 where `Always` ends with 143, at the same fidelity, and takes
  1.9x as long. Where the cap binds, the two run within 7% of each other.

- **`fidelity_estimate()` and `fidelity_lower_bound()` on both layers**, each a
  `std::optional<double>` giving the fidelity between the chain and the state an
  untruncated run would hold. The estimate is the product of `1 - eps_k` over
  each split's discarded fraction. #98 proposed that product as a lower bound,
  and it is not one: two rotations by `a`, each truncated back onto `|0>`, give
  a product of `cos^4 a` against a true fidelity of `cos^2(2a)`. The bound is
  `max(0, 1 - Delta^2/2)^2`, where `Delta` sums the exact distance each split
  moves the normalised state, and it held on every configuration measured for
  this release. Both figures read 1 on a new chain and after `set_tensors()`,
  and are empty once a measurement or reset has collapsed the chain. Reporting
  them per bond rather than per run, the question #98 left open, is not part of
  this release. Closes #98.

- **`MPSState::measure_qubit(qubit, rng)` and `QuditMPS::measure_qudit(q,
  rng)`** measure one site at the centre and collapse the chain onto the
  outcome, leaving unit norm. A MEASURE in `MPSSimulator::run` is this call, and
  a RESET is this call followed by X on outcome 1.

- **`MPS_DEFAULT_CUTOFF`** names the `1e-16` weight cutoff both constructors
  default to.

### Changed

- **Breaking: the site tensors are private on `MPSState` and `QuditMPS`.** Read
  them through `tensors()`. Replace the chain through `set_tensors(sites)`,
  which checks the count, the bonds (the outer two exactly 1, neighbours
  agreeing), the data sizes and that every entry is finite before replacing
  anything, and throws `std::invalid_argument` naming the first violation. A
  replaced chain opens its span over every site and resets the fidelity figures
  to 1. Every operation relies on the span, and a direct write would falsify
  it.

- **Terminal sampling carries a vector instead of an environment.** With the
  centre on qubit 0, every other site is right-orthonormal, so a shot walks the
  chain carrying one row vector: O(n χ²) per shot with nothing precomputed, in
  place of O(n χ³) per shot after precomputing every right environment. On a
  24-qubit brickwork at χ = 64 a shot costs 0.115 ms instead of 15.5 ms, and
  the benchmark's 256-shot χ = 64 row spends 39 ms sampling instead of 3.9 s.
  Every brickwork row of the comparison benchmark now runs faster than Qiskit
  Aer's matrix-product-state method on the same machine, from 5.2x at χ = 8 to
  1.2x at χ = 64 (#124). `measure_sequential` and `QuditMPS::measure` sample at
  the centre the same way.

- **`MPSSimulator` chooses the terminal-sampling path by cost.** Dense sampling
  at 18 qubits or fewer is replaced by a comparison computed from the bond
  profile before sampling. The dense conversion costs about
  `sum_q 2^(q+1) chi_L chi_R` multiply-accumulates once, the sampler about
  `sum_q chi_L chi_R` per shot, weighted 1.8 to 1 from their measured costs
  (2.1 ns against 1.2 ns). The dense path is taken only while its amplitudes fit
  in one last-level cache instance as `hw::llc_bytes()` reports it: 21 qubits
  on a part with 32 MiB of L3 per instance. Both paths sample the same
  distribution, but a seeded run can take a different path than before and so
  return different counts for the same seed.

- **Reads contract only the open span.** `norm_sq()`, `probabilities_single()`
  and the entropy observer's bond spectrum treat the orthonormal sites outside
  the span as identities; at a single-site centre `norm_sq()` is that site's
  squared Frobenius norm. `normalize()` rescales the first site of the span.

- **`truncation_error()` is the weight the state lost.** Each term is taken in
  canonical gauge, so on a chain with no collapse or normalisation the total
  equals how far `norm_sq()` has fallen. On the 24-qubit brickwork at χ = 8 it
  reads 0.346 where it read 14.7, a sum of weights measured against blocks
  whose norm drifted from split to split.

- **A split sends its singular values toward the block the chain touches
  next**: to the right by default, and along the direction of a SWAP chain. A
  state's last digits differ from earlier releases for the same circuit.

- **`QuditMPS::left_canonicalize` and `right_canonicalize` move the centre to
  their starting end first**, so every split in the sweep truncates on Schmidt
  coefficients.

- **`svd_call_count()` counts the splits that returned** on both layers. A
  split that threw is not counted, as `svd_time_ns()` already did not time it.

- The Eigen decomposition seam gains a thin QR (`detail::qr_thin`), so the
  centre steps add no Eigen decomposition outside its strict translation unit.

- **Ten test sources are not compiled in this release.** They read or write the
  site tensors as a public member, which no longer compiles: eight name it
  directly and two reach it through a shared diagnostic header. That is 147
  tests across 18 suites, which is why the totals below are lower than the
  previous release's. They return, respelled to `tensors()` and
  `set_tensors()`, in the test release that follows this one.

- **Documentation**: the simulators page gains Canonical Form, Fidelity Figures
  and Choosing the Sampling Path sections and an MPS example that compiles; the
  qudit simulators, observation and architecture pages and the API overview
  cover the new surface.

### Fixed

- **`QuditMPS`'s phase and function oracles reset the chain's settings.** They
  rebuilt the chain as a new object, which returned `svd_method` and
  `svd_rescue` to their defaults and zeroed every counter on every oracle call.
  They now rebuild in place with the object's own settings, and the rebuild's
  splits count like any other.

- **A zero-qubit `MPSState`** indexed a site that does not exist in
  `normalize()` and `rebuild_from_statevector()`.

- The MPS example in the simulators documentation called a constructor
  `MPSSimulator` does not have, and passed a shot count where `run()` takes the
  bond cap.

### Known behaviour

autonne's BDC still declines some blocks, each served by the ladder's Jacobi
rung with a warning. On the brickwork benchmark family the default
`CanonicalForm::Always` meets none, and `CanonicalForm::Auto`, which splits in
place where the bond cap cannot bind, meets some 16x16 qubit blocks at χ = 16,
32 and 64.
`R1171SvFusion.DenseCircuitEquivalence`, which met declined blocks on GCC in the
previous release, meets none in this one. The other suites that met them are
among the ten sources out of this build, so this release's run says nothing
about their blocks either way. Reported upstream as shek014/autonne#16.

### Results

Two configurations, none failing (CachyOS Linux, native):

| Compiler | Target | Options | Tests | Passed | Skipped | Time |
|---|---|---|---:|---:|---:|---:|
| Clang 22.1.8 | native | none (the documented build) | 3216 | 3215 | 1 | 15.1 s |
| GCC 14.3.1 | native | harvest | 3216 | 3215 | 1 | 15.4 s |

3216 tests across 277 suites. Both legs skip only the large register-size
margin test. The Python tool suite passes with 66 tests, 5 skipped: the
histogram tests, which drive the theta-harvest suite that is out of this build.

## [1.1.29.2] - 2026-09-26

The patch for the ten tests 1.1.29.1 shipped red, and for what fixing them
turned up. The QASM parsers follow their grammars strictly and resolve every
operand against its own register. A Pauli operator has one width, one alphabet
and, wherever a real expectation value comes back, a Hermitian form (#130).
NLopt's refusals and the top of the initial draw behave as documented.
`MPSState::apply_two_qubit_gate` takes its matrix in the project's convention,
which is a breaking change. MA-QAOA's cost gammas follow the documented layout.
All ten pins pass, and nothing ships red.

### Fixed

- **The QASM 2 condition is read as the grammar writes it.** An empty value
  (`if (c == )`) no longer parses as 0, a value spelled `01`, `+1` or `-0` is
  refused, and a barrier after `if` is refused, since only a gate call, measure
  or reset may follow it. OpenQASM 3 refuses a condition value other than 0 or
  1, which could never hold and made the `else` branch run only when the bit
  was 0; leading zeros stay valid there.
- **Both QASM parsers check every index against its register.** `x q[3]` on a
  two-qubit `q` used to act on the next register's second qubit, which the
  circuit's own bounds check could not tell from a legitimate one. QASM 2 also
  sent an undeclared register to qubit 0, took `r[-1]` to the previous
  register, matched register names as substrings (so `aq[0]` could resolve
  through `q`, depending on hash order), widened a barrier on an undeclared
  register to the whole circuit, and dropped the second statement on a line
  without a word. Each is now refused.
- **QASM 2 recognises a statement keyword only as a whole leading token.**
  `x resets[0]` was a reset, `h barriers[0]` a barrier, any line on a register
  whose name contained `qreg`, `creg` or `include` was skipped, and a call to a
  gate named like `gatefoo` opened a definition that swallowed every line up
  to the next brace. Trailing `//` comments are stripped before parsing.
- **Every integer and angle literal a QASM parser cannot represent is its own
  parse error.** A value too large for an `int`, a float outside double range
  and a `pow` product that overflows now throw `std::runtime_error` with the
  parser's prefix, like every other refusal, instead of escaping as
  `std::out_of_range`, which is a `logic_error` and slipped past a caller
  catching `runtime_error`.
- **An exact expectation checks the observable's width (#130).** A Pauli term
  wider than the state read a missing Z qubit as |0> and made an X or Y index
  past the amplitude arrays; the density-matrix path compared only the first
  term, and `to_matrix()` wrote past its matrix for a term wider than the
  first. Every term must now be exactly the state's width on every path: the
  statevector and batch expectations, the density matrix, all three Estimator
  modes, `ExpectationObserver` (refused before the run) and the QAOA and
  MA-QAOA entry points, which also check the cost and mixer against each other.
- **A Pauli string is written with `I`, `X`, `Y` and `Z`, uppercase.** The
  statevector kernels read any other character, a lowercase one included, as
  identity while the density-matrix and tableau paths read lowercase as its
  Pauli, so `z` gave opposite answers on different paths. Anything else is now
  refused at construction and at evaluation, and by
  `StabilizerState::expectation_pauli`.
- **A non-Hermitian observable is refused wherever a real expectation value is
  returned.** Every path used to return the real part of a complex expectation,
  and QAOA's and MA-QAOA's cost layers rotated by the real part of each
  coefficient. Coefficients must be real once repeated labels are merged, so
  `(1 + i)Z + (1 - i)Z` is still accepted. QAOA also refuses a non-Hermitian
  mixer, as MA-QAOA already did. `to_matrix()` still takes any coefficients.
- **`DensityMatrix::expectation_value` checks its dense operator.** It never
  checked the operator's size, so a short vector was read past its end, nor
  its Hermiticity.
- **`Estimator::run_batch` and `gradient` pass on an evaluation's exception.**
  An exception leaving their OpenMP loop called `std::terminate`. Each
  parameter set's exception is kept and the lowest-indexed one is rethrown.
- **An NLopt method that refuses a request says why.** BOBYQA needs every box
  interval at least twice the initial step wide, and its refusal surfaced as
  "the optimiser produced no finite objective value". A refusal before any
  evaluation is now `std::invalid_argument` naming the entry point and the
  method, followed by NLopt's own reason; any other failure code that early is
  `std::runtime_error` with the same text.
- **The initial parameter draw excludes its upper bound.** On a range where the
  bound is large against the width, the top engine word rounded onto `hi`.
  That one word now gives the largest double below `hi`. No range an algorithm
  draws from reaches it, so no seeded run changes.
- **MA-QAOA's qubit-indexed gammas follow the lowest active qubit.** The layout
  was inferred by comparing the gamma count with the term count, so a cost
  with exactly as many terms as qubits (any ring MaxCut) silently used one
  gamma per term. The mode is now read from the options. Seeded MA-QAOA
  results change for such costs.
- **An all-identity cost term takes no MA-QAOA gamma.** An Ising offset drives
  no gate, yet under orbit sharing and term-indexed gammas it took a parameter
  that moved nothing. A cost with and without its offset now has the same
  parameter count and builds the same circuit.
- **`IsingHamiltonian::to_sparse_pauli_op` returns the zero operator** when
  every coefficient is zero, where it returned an operator with no terms, and
  keeps a nonzero offset on a zero-qubit model.

### Changed

- **BREAKING: `MPSState::apply_two_qubit_gate` takes its matrix LSB-first.**
  Bit 0 of the row and column index is the first qubit argument, as in
  `gates::apply_unitary` and `DensityMatrix::apply_gate` and as the project's
  matrix convention states. It read the first argument as the high bit, so a
  gate ported from another backend ran with its two qubits exchanged. A caller
  who wrote matrices for the old order must swap bits 0 and 1 of both indices.
  Circuits run through `MPSSimulator` are unaffected.
- **An operator's terms must share one width**, refused by the constructor,
  `from_list`, `operator+` and `simplify`. An operator with no terms is refused
  by every evaluation, and `simplify()` returns the zero operator at the
  input's width when every term cancels, so `H - H` evaluates to 0.
- **QASM 2 reads one statement per line** and refuses a line holding two.
- **Docs.** `docs/api/operators.md` gains the width, alphabet and Hermiticity
  rules; the QASM, estimator, observation, simulator, QAOA, MA-QAOA and VQE
  pages describe the new refusals; both Ising pages stated the Pauli string
  convention as MSB-first, and it is LSB-first.

### Tests

- **Six new files, 67 tests.** `test_v11292_observable_width.cpp` (26): the
  width rule on every evaluating path, construction, `simplify`, the Ising
  zero operator, QAOA and MA-QAOA operands, `run_batch` and `gradient`
  propagation and the observer's preflight. `test_v11292_qasm_operands.cpp`
  (20): register bounds, undeclared and suffix-sharing names, keywords inside
  identifiers, barriers, comments, one statement per line and every literal
  overflow, in both parsers. `test_v11292_pauli_rules.cpp` (12): the alphabet
  and Hermiticity rules. `test_v11292_maqaoa_gammas.cpp` (4): qubit-indexed
  dispatch on a ring and offsets in every mode.
  `test_v11292_mps_two_qubit_order.cpp` (2): an asymmetric gate on every
  ordered qubit pair against the statevector. `test_v11292_optimizer_seam.cpp`
  (3): NLopt's reason reaching the caller, MA-QAOA's BOBYQA refusal on both
  paths, and a degenerate draw range.
- **Existing tests brought to the new rules.** The MPS test helpers that built
  matrices for the old order are rewritten to apply the same gate in the new
  one. `R1211BackfillLadder`'s CNOT was already written LSB-first, so its
  control had sat on a qubit still in |0> and the "GHZ ladder" tests ran on a
  product state; they now build the ladder they describe.
  `MAQAOA5QubitTest` built its five-qubit Hamiltonians with four-character
  terms, so the circuit applied a different cost from the one its energy
  measured; its strings now name the terms its comments give.
  `R1121Operators.SimplifyAtolPruningBoundary` expects the zero operator after
  full cancellation.

### Results

Six configurations, none failing (CachyOS Linux, native):

| Compiler | Target | Options | Tests | Passed | Skipped | Time |
|---|---|---|---:|---:|---:|---:|
| Clang 22.1.8 | native | none (the documented build) | 3363 | 3355 | 8 | 17.5 s |
| Clang 22.1.8 | native | harvest | 3363 | 3362 | 1 | 17.9 s |
| Clang 22.1.8 | x86-64-v3 | harvest | 3363 | 3362 | 1 | 16.3 s |
| GCC 14.3.1 | native | harvest | 3363 | 3362 | 1 | 20.7 s |
| GCC 14.3.1 | x86-64-v3 | harvest | 3363 | 3362 | 1 | 19.3 s |
| Clang 20.1.8 | native | harvest | 3363 | 3362 | 1 | 18.2 s |

3363 tests across 295 suites. The documented build skips the seven
theta-harvest tests and the large register-size margin test; the harvest legs
skip the margin test alone.

## [1.1.29.1] - 2026-09-25

The test release for 1.1.29.0. It adds 141 tests in eight suites covering
everything that release changed: the optimizer seam and the three algorithms
behind it, the initial parameter draw, the four SVD kernels and the rescue
ladder's reporting, the Ising rotations on the tableau, the QASM 2 condition,
the scheduler's layer rule and `DAGCircuit::node`. It corrects the three tests
1.1.29.0 shipped red. It found four defects and ships ten tests red against
them, listed under Known red.

### Tests

- **`test_v11291_optimizer_seam.cpp`**, 30 tests, on all four backends. A
  malformed request (empty or non-finite start, a cap below one, a step or
  tolerance that is not positive and finite, bounds of the wrong size, inverted
  or violated) is refused before the objective runs once. The returned value is
  the objective at the returned point, the evaluation count is every call, and
  the cap is never exceeded; reaching it is never convergence. A NaN or infinite
  value, including negative infinity, ends the run with the best finite point
  seen; no finite value at all throws. An exception thrown by the objective
  reaches the caller with its type and message intact, including a
  non-standard one on the NLopt backends, where it crosses C frames. Every
  evaluated point and the returned one stay inside the box, and the opening
  trial points are one initial step along each axis, at two step sizes on
  dyadic starts so the comparison is exact.

- **`test_v11291_variational.cpp`**, 40 tests. VQE's energy history equals a
  replay of the same objective straight through the seam, for each optimizer
  name at two step sizes, which is only possible if the name, cap, tolerance
  and step all reach the backend. The seed now decides VQE's start, seed 0
  draws a fresh one, supplied parameters override it, and the reported energy
  is the lowest evaluated and is reproduced exactly by its parameters. QAOA
  writes `num_iterations`; MA-QAOA honours its optimizer on both paths, with an
  unknown name warning and running the default bit for bit; QAOA and MA-QAOA
  parameters stay inside the documented `[-2pi, 2pi]`. The starting draw of all
  three algorithms is checked bit for bit against a reference computed in
  integer arithmetic from the engine's output words, which the standard fixes,
  so every compiler is compared against the same numbers; an engine loaded with
  a chosen state drives the lowest and highest words.

- **`test_v11291_svd_kernels.cpp`**, 18 tests. All four kernels reproduce the
  statevector on qubit chains and on a seven-qutrit chain whose blocks the
  default kernel declines on current builds. The Jacobi rescues the counter
  records equal the warnings the ladder emits, each naming its layer, block
  shape, failing kernel and reason. `svd_rescue = false` throws at the first
  rejection without descending, on the ladder and on both MPS layers. The
  Jacobi selection note is counted in a fresh process: once per layer, whichever
  Jacobi kernel came first, and never for the BDC kernels. The defaults, the
  simulator handing its selection to the chain, the qudit `svd_time_ns()` and
  `floor_rejected_weight()` staying out of `truncation_error()` are covered too.

- **`test_v11291_clifford_ising.cpp`**, 9 tests. `rxx`, `ryy`, `rzz` and `rzx`
  at eighteen quarter-turn angles and six operand orders match the statevector
  on every Pauli expectation, on both tableau layouts. `rzx` is shown not to be
  symmetric in its operands, a half turn equals the Pauli product,
  `is_clifford()` and `run()` agree on every angle, both sampling routes stay on
  the state's support, and a 24-qubit circuit using all four runs exactly under
  automatic backend selection.

- **`test_v11291_qasm_conditions.cpp`**, 23 tests. A one-bit condition survives
  the QASM 2 round trip, a custom gate (nested too) and a whole-register
  measurement are conditioned in full and nothing after them is, the condition
  bit is the register's place among several, and malformed or out-of-range
  guards are refused.

- **`test_v11291_scheduling.cpp`**, 21 tests. The ASAP rule on hand-worked
  circuits (barriers on some wires and on all, measurements), `ASAPSchedule`
  writing exactly what `asap_schedule_times` returns, and `every_layer` firing
  where the definition says on random circuits, interleaved ones and barrier
  ones. `DAGCircuit::node` resolves every id a traversal hands out, returns null
  for ids it does not hold, including removed and substituted ones, and its
  mutable overload writes through.

- The three tests 1.1.29.0 shipped red are corrected.
  `R1191CliffordValidation.RunUnsupportedCliffordGateThrows` becomes
  `RunIsingRotationAtAQuarterTurnMatchesTheStatevector`.
  `V11261Anchors.EveryLayerMatchesTheHandComputedLayering` expects `{3, 5}`, the
  scheduler's layers. `V11241SeamRules.NoHeaderUnderIncludeNamesAnEigenType`
  matches `Eigen` as a whole word, which still catches `Eigen::` and
  `<Eigen/...>` and no longer trips on `EigenJacobi` or `EigenBDC`.

### Known red

Ten tests fail deliberately, against four defects. The fixes are planned for
the next patch release.

- **The QASM parsers accept conditions their grammars forbid** (five tests).
  `from_qasm2()` reads `if (c == ) x q[0];` as a condition on 0, accepts a
  `barrier` after `if`, and accepts `01`, `00`, `+1`, `-0` and `+0` as the
  value. `from_qasm3()` accepts a value outside 0 and 1 for a single bit, which
  parses into a condition that can never hold.
  `V11291QasmConditions.Qasm2AnEmptyValueIsRefused`, `Qasm2BarrierAfterIfIsRefused`,
  `Qasm2ValueSpellingsTheGrammarForbidsAreRefused`,
  `Qasm3BitConditionOutsideZeroOneIsRefused` and
  `Qasm3OneBitRegisterConditionOutsideZeroOneIsRefused`.

- **An exact expectation value does not check the width of a Pauli term**
  (two tests). A term wider than the state is evaluated as if the missing qubits
  were in |0> when they carry Z, and reads past the end of the amplitude arrays
  when they carry X or Y. The estimator's default exact path inherits it, so a
  VQE whose Hamiltonian is wider than its ansatz returns an energy; the sampled
  and density-matrix paths already refuse the same input. The code predates
  1.1.29.0. `V11291Variational.AnExactExpectationRefusesATermWiderThanTheState`
  and `TheExactEstimatorRefusesATermWiderThanTheCircuit`, both using a Z-only
  term so the suite never performs the out-of-bounds read.

- **BOBYQA refusing its box is reported as an objective failure** (two tests).
  BOBYQA needs every interval at least twice the initial step wide and refuses
  otherwise before evaluating anything; the refusal reaches the caller as a
  `std::runtime_error` saying the objective produced no finite value, rather
  than an `std::invalid_argument` naming the cause. From the public API this
  takes QAOA or MA-QAOA with BOBYQA and an `initial_step` above 2pi.
  `V11291OptimizerSeam.BobyqaRefusingABoxTooNarrowForItsStepIsAnInvalidArgument`
  and `V11291Variational.QaoaBobyqaWithAStepTooWideForTheBoxIsAnInvalidArgument`.

- **The initial parameter draw can return its upper bound** (one test). The
  draw is documented as half-open, and on a range whose upper bound is large
  against its width, such as `[1, 2)` or `[pi, 2pi)`, the highest engine word
  rounds onto the bound. Every range the algorithms draw from is symmetric
  about zero, where the highest word stays at least one spacing below the
  bound, so no result is affected, and the fix leaves every existing draw
  bit-identical. `V11291UniformDraw.TheHighestWordStaysBelowHiOnEveryOrderedRange`.

### Known behaviour

- **Scheduling tracks qubit wires only.** A classical condition does not delay
  the instruction it guards, so `ASAPSchedule` and `ALAPSchedule` can place a
  gate conditioned on a measurement in, or before, the cycle of that
  measurement, and `Anchor::every_layer()` takes its layers from the same rule.
  `QuantumCircuit::depth()` counts the same way, and `DAGCircuit::depth()`,
  which follows classical edges, can be larger. No simulation result is
  affected, since every simulator executes in circuit order. The model is
  documented and asserted as it stands by the `ClassicalWires` tests in
  `V11291Scheduling`; changing it is a separate decision.

### Changed

- **The Jacobi selection note** no longer states that every kernel is accepted
  on its first attempt, which is not true of BDC on qudit blocks.

- **Documentation.** The VQE page gives the initial draw as uniform in
  `[-pi, pi)` under the seed, in place of "a small default vector". The
  simulators page lists the four Ising rotations in the Clifford gate set, says
  the reconstruction residual is always computed under strict floating point
  while the autonne kernels take the project's flags, says a rescue warning
  needs no action from a caller, and says how rescue warnings collapse:
  identical ones arrive as one repeat count at the next `flush_warnings()`,
  which `MPSSimulator::run()` does and a caller driving an `MPSState` or
  `QuditMPS` directly does itself, so the rescue counters rather than the
  warning lines are the number of rescues. The qudit simulators page says the
  same for its layer. The transpiler and observation pages state that the
  timing rule tracks qubit wires only.

### Results

Six configurations, every leg failing exactly the ten tests listed under Known
red and nothing else (CachyOS Linux, native):

| Compiler | Target | Options | Tests | Passed | Skipped | Failed | Time |
|---|---|---|---:|---:|---:|---:|---:|
| Clang 22.1.8 | native | none (the documented build) | 3296 | 3278 | 8 | 10 | 17.3 s |
| Clang 22.1.8 | native | harvest | 3296 | 3285 | 1 | 10 | 17.5 s |
| Clang 22.1.8 | x86-64-v3 | harvest | 3296 | 3285 | 1 | 10 | 16.1 s |
| GCC 14.3.1 | native | harvest | 3296 | 3285 | 1 | 10 | 20.3 s |
| GCC 14.3.1 | x86-64-v3 | harvest | 3296 | 3285 | 1 | 10 | 19.3 s |
| Clang 20.1.8 | native | harvest | 3296 | 3285 | 1 | 10 | 17.9 s |

3296 tests across 288 suites. The documented build skips the seven
theta-harvest tests and the large register-size margin test; the harvest legs
skip the margin test alone.

## [1.1.29.0] - 2026-09-19

Two dependencies change hands. The variational algorithms run their classical
loop through one internal seam, and FLOP's COBYLA is the default behind it;
NLopt stays for the methods FLOP does not have yet. The matrix-product-state
simulators factorise every bond split with autonne's kernels by default, Eigen's
become a selection, and the rescue ladder now reports every rung it descends.
Around those two swaps, the release fixes the bug list the optimizer
measurements and the autonne work turned up, teaches the tableau backend the
four Ising rotations, closes the QASM 2 conditional round trip, and puts a
license header on every source file. Three tests ship red on purpose; they are
listed under Known red.

### Added

- **`SVDMethod::Jacobi` and `SVDMethod::BDC` are autonne's kernels, and `BDC`
  is the default** on `MPSState`, `MPSSimulator` and `QuditMPS`. autonne
  (shek014/autonne) is fetched at its release tag in every build, so every
  `SVDMethod` value works in every configuration and the build option that used
  to gate it is gone. Eigen's kernels remain selectable as
  `SVDMethod::EigenJacobi` and `SVDMethod::EigenBDC`. Selecting either Jacobi
  emits a one-time note per MPS layer that it is the slower kernel; `EigenBDC`
  is silent.

- **The rescue ladder is `kernel -> Jacobi -> Gram -> throw`, and every
  descent is reported.** A factorisation the verify rung rejects is retried
  with autonne's Jacobi (skipped when Jacobi was the selected kernel), then
  through the Gram route, and each rung taken emits one warning naming the
  layer, the block shape, the kernel that failed and the reason the rung
  measured: the reconstruction residual against its allowance, or which entry
  was non-finite, or that the kernel declined the block. `svd_rescue = false`
  on any of the three option surfaces turns the first rejection into a throw
  instead. `SvdTruncation::used_jacobi_rescue`, `jacobi_rescue_count()` and
  `floor_rejected_weight()` join the ladder counters on both MPS layers, and
  `QuditMPS` gains `svd_time_ns()`, so the two layers expose the same figures.

- **`"NLOPT_COBYLA"`** as an optimizer name on `VQE`, `QAOA` and `MAQAOA`,
  alongside the default `"COBYLA"` (FLOP), `"NELDER_MEAD"` and `"BOBYQA"`
  (NLopt). **`Options::initial_step`** (default `0.3`) on all three: the
  displacement of the first trial points along each parameter axis, passed to
  every backend explicitly so no library default decides how much of a small
  budget the initial simplex spends.

- **`RXX`, `RYY`, `RZZ` and `RZX` at multiples of pi/2 run on the tableau
  backend.** `is_clifford()` accepts them on the same quarter-turn grid as the
  one-qubit rotations, and the dispatch runs them as `cx . s . cx` on the ZZ
  axis conjugated by the single-qubit Cliffords that rotate Z into X or Y. A
  circuit using them no longer leaves the fast path silently under automatic
  backend selection.

- **`from_qasm2()` reads `if (creg == v) qop;`** when the register is one bit
  wide, which is the only form `to_qasm2()` writes. The condition lands on
  every instruction the guarded statement produces, so a conditioned custom
  gate is conditioned as a whole. A wider register throws, as the QASM 3
  parser does for the same comparison. A conditional circuit with a one-bit
  register now survives the QASM 2 round trip with its condition intact (#90).

- **`DAGCircuit::node(int node_id)`** resolves an id to its node in constant
  time. Every traversal method hands out ids, and until now nothing public
  could resolve one without a linear search of `nodes`.

- **`asap_schedule_times(const QuantumCircuit&)`** exposes the ASAP timing
  rule on its own. `ASAPSchedule` writes it into `Instruction::schedule_time`
  and `Anchor::every_layer()` reads its layer boundaries from it, so "layer"
  has one definition in the library.

- **A license header on every source file**: headers, sources, tests,
  benchmarks, apps, bindings, CMake and the Python tools all open with the
  copyright line, the identifier `LicenseRef-Lindblad-2.3` (the SPDX form for
  a license not on the SPDX list, resolving to the `LICENSE` file) and a
  four-line pointer to that file.

### Changed

- **The variational algorithms call their minimiser through one seam.** VQE,
  QAOA and MA-QAOA no longer include NLopt's header or name its algorithms;
  they describe a request (backend, evaluation cap, tolerance, initial step,
  bounds) and read a library-neutral outcome. The seam tracks the best finite
  feasible point itself, so a backend that returns without writing a value
  cannot surface an uninitialised one, and a non-finite objective ends the run
  with the best finite point seen rather than propagating. FLOP is fetched at
  its release tag and linked beside NLopt (#101).

- **`Anchor::every_layer()` fires at the scheduler's layers.** The observation
  harness previously computed its own greedy layering; it now takes the layer
  numbers `ASAPSchedule` would emit, and records a boundary where the executed
  prefix of the circuit is exactly the set of instructions scheduled at or
  before some cycle. A circuit whose instruction order interleaves layers has
  no such point for the interleaved layers, and no observation is made under
  their names. The last instruction is always a boundary.

- **The initial parameter draw is bit-identical across compilers and
  floating-point models.** The three algorithms draw from the engine's top 53
  bits with one correctly rounded `std::fma`, in place of
  `std::uniform_real_distribution`, whose header-only arithmetic produced
  values an ulp apart between translation units built under different flags,
  which a derivative-free minimiser then amplified into different
  trajectories. Every seeded starting point changes as a result.

- **Eigen's SVD options are template arguments** at all four sites, the form
  Eigen 5 keeps; the deprecated runtime-flag constructors are gone (#99).

- **Documentation**: the MPS pages describe the kernel table, the ladder,
  `svd_rescue` and every counter; the variational pages name the four
  optimizers, `initial_step`, the seed semantics, that `max_iterations` caps
  evaluations, that above `2^20` amplitudes a result depends on the thread
  count and `OMP_NUM_THREADS` must be pinned to reproduce it, and that
  layerwise MA-QAOA is not monotone in its per-layer budget; the QASM page
  records the closed round trip; the DAG, transpiler, observation and build
  pages cover the new surface. The README's dependency table lists autonne and
  FLOP, and its configure line and the CI workflow drop the CMake policy-floor
  workaround that the patched NLopt fetch made redundant.

### Fixed

- **`VQE::Options::seed` is honoured.** The draw was seeded with a constant
  regardless of the option. `0` now draws from `std::random_device`, the
  convention every simulator follows, so a caller who wants a reproducible
  start sets a seed, as with QAOA and MA-QAOA.

- **`QAOA::Result::num_iterations` is written.** It had no default and was
  never assigned, so reading it was an uninitialised read. It now counts
  objective evaluations, as VQE's does. Every `Result` field on the three
  algorithms carries a default.

- **`MAQAOAOptions::optimizer` is read.** Both MA-QAOA paths hardcoded COBYLA
  whatever the option said.

- **`MPSState` books the Gram route's floor-rejected weight.** The ladder
  reported it per split and the chain discarded it; it is now accumulated and
  exposed as `floor_rejected_weight()`, separately from `truncation_error()`
  since it is not truncation.

- The `optimizer` comment on `VQE::Options` listed a name the code does not
  accept.

### Removed

- The `LINDBLAD_WITH_AUTONNE` build option and `SVDMethod::AutonneJacobi`.
  autonne is always linked and its Jacobi is `SVDMethod::Jacobi`. Tests that
  asserted the behaviour of a build without autonne are gone with the
  configuration they tested.

### Known red

Three tests fail deliberately, each pinning behaviour this release changed on
purpose. All three are corrected in the next test release.

- **`R1191CliffordValidation.RunUnsupportedCliffordGateThrows`** uses
  `rzz(pi/2)` as its example of a Clifford gate the tableau does not dispatch.
  It is dispatched now, so the test's premise is gone; it becomes a positive
  check that the gate runs and matches the statevector.

- **`V11261Anchors.EveryLayerMatchesTheHandComputedLayering`** hand-computed
  the greedy layering `{1, 3, 5}` for a circuit whose instruction order
  interleaves layers (`cx(2, 3)` is scheduled in cycle 0 but follows the
  cycle-1 `cx(0, 1)`), and its fixture says it was built so that any other
  layering would land elsewhere. Under the scheduler's definition the
  boundaries are `{3, 5}`, and that is the intended answer.

- **`V11241SeamRules.NoHeaderUnderIncludeNamesAnEigenType`** searches public
  headers for the bare token `Eigen` and trips on the enumerators
  `EigenJacobi` and `EigenBDC`. No Eigen type is named; the lint's spelling is
  tightened to the qualified `Eigen::` form in the next test release.

### Known behaviour

autonne's `svd_thin_bdc`, the new default kernel, declines some blocks and
returns false; the ladder then serves the split from autonne's Jacobi on the
first retry, with a warning, and nothing in the suite reaches the Gram route.
In the full run this happens on 58 splits per Clang leg, all of them qudit
(`d = 3`) blocks of shapes 9x9, 9x27, 27x9, 27x27 and 27x81, and on 63 and 69
splits on the two GCC legs, which additionally decline some qubit 32x32 blocks
and one 81x81 qudit block. Every affected test passes. The compiler dependence
places the cause in the kernel's own acceptance rather than in this library's
verification; it is tracked in TODO and will be reported upstream with
reproducers once the declined blocks have been captured.

### Results

Six configurations, every leg failing exactly the three tests listed under
Known red and nothing else (CachyOS Linux, native):

| Compiler | Target | Options | Tests | Passed | Skipped | Failed | Time |
|---|---|---|---:|---:|---:|---:|---:|
| Clang 22.1.8 | native | none (the documented build) | 3155 | 3144 | 8 | 3 | 17.4 s |
| Clang 22.1.8 | native | harvest | 3155 | 3151 | 1 | 3 | 17.4 s |
| Clang 22.1.8 | x86-64-v3 | harvest | 3155 | 3151 | 1 | 3 | 16.3 s |
| GCC 14.3.1 | native | harvest | 3155 | 3151 | 1 | 3 | 19.6 s |
| GCC 14.3.1 | x86-64-v3 | harvest | 3155 | 3151 | 1 | 3 | 18.4 s |
| Clang 20.1.8 | native | harvest | 3155 | 3151 | 1 | 3 | 17.0 s |

The documented build skips the seven theta-harvest tests and the large
register-size margin test; the harvest legs skip the margin test alone. The
Python tool suites pass: 66 tests (5 skipped) and the 5 histogram tests.

## [1.1.28.3] - 2026-09-15

The variational algorithms now expose the optimizer choices their public
options promise, fail closed on unusable optimizer output, and report an
actionable diagnostic when a caller names an unsupported optimizer.

### Fixed

- **VQE and QAOA now select COBYLA, Nelder-Mead, and BOBYQA explicitly.** The
  public optimizer string is mapped to its corresponding NLopt algorithm,
  including the default COBYLA path. An unknown name emits a warning and uses
  COBYLA rather than silently selecting an implementation-defined path.

- **VQE no longer reports evaluation-limit termination as convergence.** A
  result is converged only when NLopt returns a successful stopping status
  other than `NLOPT_MAXEVAL_REACHED` and the reported eigenvalue is finite.

### Tests

- **`tests/test_V11283_algos.cpp`** adds focused VQE and QAOA coverage for the
  supported optimizers, the default path, unknown-name fallback, warning
  delivery, finite results, populated optimization histories, and the rule
  that hitting `max_iterations` does not report convergence. The tests use
  valid one-qubit Hamiltonians and parameterized ansatzes so optimizer
  dispatch reaches the objective callback instead of failing on empty inputs.

### Changed

- **Algorithm documentation** now lists BOBYQA, describes unknown-optimizer
  fallback through the warning channel, and links the dedicated optimizer
  tests in `docs/algorithms/qaoa.md` and `docs/algorithms/vqe.md`.

### Results

3162 tests across 280 suites, 3144 passed and 18 skipped, none failed (16.4 s,
Clang 22.1.8, `-march=native`, CachyOS Linux, native). Six configurations:

| Compiler | Target | Options | Tests | Passed | Skipped | Time |
|---|---|---|---:|---:|---:|---:|
| Clang 22.1.8 | native | none (the documented build) | 3162 | 3144 | 18 | 16.4 s |
| Clang 22.1.8 | native | autonne, harvest | 3155 | 3154 | 1 | 16.4 s |
| Clang 22.1.8 | x86-64-v3 | autonne, harvest | 3155 | 3154 | 1 | 15.4 s |
| GCC 14.3.1 | native | autonne, harvest | 3155 | 3154 | 1 | 16.9 s |
| GCC 14.3.1 | x86-64-v3 | autonne, harvest | 3155 | 3154 | 1 | 17.0 s |
| Clang 20.1.8 | native | autonne, harvest | 3155 | 3154 | 1 | 16.5 s |

## [1.1.28.2] - 2026-09-13

The patch for the two defects the 1.1.28.1 tests found, a third that fixing
them uncovered in the truncation ladder's rescue route, and a build change
the TODO had been holding for the first slot that could carry it. The four
tests 1.1.28.1 shipped red are green. Nothing ships red.

### Fixed

- **The chain a per-shot run returns profiles the whole run, not its last
  trajectory** (#126). Mid-circuit measurement or feedforward at nonzero shots
  re-simulates per shot, and every trajectory ran on a chain of its own, so
  the five profile figures on `final_state` (`svd_call_count()`,
  `svd_time_ns()`, `gram_fallback_count()`, `truncation_error()`,
  `max_verify_residual_excess()`) described one shot out of N. Each
  trajectory now absorbs the figures the run has gathered so far and becomes
  the returned chain, through a new `MPSState::absorb_profile(other)` that
  adds the four tallies and takes the larger of the two worst residuals. What
  comes back is the last trajectory in every respect, its own cap, cutoff and
  kernel included, carrying the totals of all of them. `truncation_error()`
  read there is everything the run discarded rather than the returned
  tensors' own history, which is the accumulate-rather-than-reset contract
  applied across trajectories, and `svd_time_ns()` against the run's wall
  clock is the share bond splitting took of the whole run on every path. The
  paragraph that documented the last-shot reading is gone from the header,
  the API page and the benchmark.

- **The rebuild from dense amplitudes uses the chain's selected SVD kernel**
  (#127). `rebuild_from_statevector` named Jacobi outright, so every dense
  fallback and every dense seeding factorised under Jacobi whatever the chain
  or the simulator had selected, and a build without autonne selecting
  `AutonneJacobi` ran silently instead of throwing there. It now passes the
  chain's `svd_method` like the gate path does: BDC unless the caller asked
  for something else, `svd_time_ns()` under a selected kernel is that
  kernel's time on every split, and the one-time note that Jacobi is the
  slower kernel fires from whichever call site runs it first.

- **The Gram rescue's validity floor sits above the eigensolver's noise band
  rather than inside it.** Forming the Gram matrix squares the condition
  number, so a singular value that is exactly zero returns as the square root
  of the solver's error on a zero eigenvalue: anywhere in
  `[0, sqrt(c·n·eps)]·σ_max` under the backward-error bound. The floor that
  refuses those as data was `1.5e-8·σ_max`, bare `sqrt(eps)` to within a
  percent, which keeps a null direction whenever the solver's error on it
  exceeds one eps. The 13-qubit Shor theta my diagnostics factorise has
  returned its null sigma at 2e-16 and at 1.6e-8 from the same Eigen version,
  one rounding pattern apart; the fix above changed that theta's last bits
  (its dense fallbacks now rebuild under BDC) and on one configuration the
  route counted rank 5 for a rank-4 block. The floor is now
  `sqrt(64·n·eps)·σ_max`, `n` the Gram dimension and 64 the slack the
  verification rung already grants, so noise cannot pass as a direction.
  Weight below the floor is reported as `floor_rejected_weight` as before. A
  real singular value between the old floor and the new one is now rejected
  in a rescue rather than kept; on that route its direction was resolved to
  `n·eps·σ_max²/σ²`, tens of percent at that scale, so what was kept was not
  the direction either. The primary route, which applies no floor, is
  unchanged.

### Changed

- **NLopt builds on CMake 4 without an environment variable.** The pinned
  NLopt generates its bindings by running two helper scripts through
  `cmake -P` at build time, each declaring a CMake floor below 3.5, which
  CMake 4 refuses; the policy variable the project sets covers configure only
  and a fresh process never sees it. A patch step on the NLopt fetch
  (`cmake/PatchNloptPolicyFloor.cmake`) now rewrites the floor in the fetched
  copy to 3.5, in CMake script mode so every host and generator runs it the
  same way, and fails the fetch rather than continuing if either script still
  declares less afterwards. Nothing about the NLopt pin or its numerics
  changes. The Troubleshooting entry in `docs/BuildAndTest.md` covers the one
  case that remains, a checkout substituted through
  `FETCHCONTENT_SOURCE_DIR_NLOPT`, which skips the patch.

- **`docs/api/simulators.md`** gives `absorb_profile` its signature and the
  run-level statement of what the profile figures cover, says the kernel
  selection reaches every split including the rebuild, and states the Gram
  floor's derivation. The Eigen pin's comment in `CMakeLists.txt` no longer
  cites one lucky null tail as a property of the solver.

### Tests

- **`test_v11282_profile_totals.cpp`**, 12 tests. `absorb_profile` directly:
  tallies add and the residual takes the max, order independent, the state
  and its settings untouched, a fresh chain is the identity, a chain absorbing
  itself doubles, repeats accumulate. Then the per-shot path through `run()`:
  one shot reports exactly what the zero-shot trajectory reports, bit for bit
  on the state and on every figure that does not read a clock; the totals
  grow with the shot count the way each figure's contract says; seeding
  rebuilds are counted per shot alongside the gate splits; the returned
  tensors are a trajectory's end state rather than the accumulator's; a
  supplied chain's cap, cutoff and kernel survive the loop; the other two
  paths are unchanged.

- **`test_v11282_rebuild_kernel.cpp`**, 9 tests. A random 8-qubit state
  rebuilt at a cap of 16, so the site-0 block is 2x128 and BDC and Jacobi
  provably take different routes while no cut can be truncated. Both kernels
  reconstruct the input; the two rebuilds differ by a nonzero amount below
  rounding, so the selection reaches the split and both are exact; a chain
  that selected nothing rebuilds as one that selected BDC, bit for bit;
  seeding through `run()` equals a direct rebuild under each kernel; changing
  the selection applies to the whole next sweep. Two tests compile only
  without autonne: a rebuild that throws leaves the chain and its counters
  exactly as they were, and the throw reaches the caller of `run()` through
  the seeding path. Two run only with autonne linked: the rebuild passes the
  ladder with zero rescues and agrees with BDC to rounding, and seeding
  reaches it.

- **`test_v11282_gram_floor.cpp`**, 3 tests, through the diagnostic replica of
  the rescue route (the library's runs only when the primary factorisation
  fails verification, which no test can produce on demand). The floor is
  above bare `sqrt(eps)` and equal to its derivation; on eight shapes and
  twenty-four seeds of rank-deficient products the route reports the
  constructed rank with a clean kept slice and a reconstruction within what
  the squared condition number entitles it to; and the largest sigma the null
  space returns stays below the floor on every one of them, which is the
  bound the floor rests on, measured. The old floor misses the rank on three
  of those 192 inputs.

- Green again from 1.1.28.1: `V11281SvdTime.PerShotPathCountsEverySplitOfEveryShot`,
  `PerShotPathAccumulatesTime`, `PerShotPathAccumulatesDiscardedWeight`
  (#126) and `V11281SvdSelection.AutonneWithoutTheLibraryThrowsFromTheRebuildPath`
  (#127). `R1161MpsShor` and `R1161StrictFP` `GramRouteReconstructsPoisonTheta`,
  which went red on one configuration between the two fixes, are green with
  the floor.

### Results

3149 tests across 278 suites, 3131 passed and 18 skipped, none failed (16.0 s,
Clang 22.1.8, `-march=native`, CachyOS Linux, native). Six configurations:

| Compiler | Target | Options | Tests | Passed | Skipped | Time |
|---|---|---|---|---|---|---|
| Clang 22.1.8 | native | none (the documented build) | 3149 | 3131 | 18 | 16.0 s |
| Clang 22.1.8 | native | autonne, harvest | 3142 | 3141 | 1 | 16.5 s |
| Clang 22.1.8 | x86-64-v3 | autonne, harvest | 3142 | 3141 | 1 | 15.3 s |
| GCC 14.3.1 | native | autonne, harvest | 3142 | 3141 | 1 | 17.0 s |
| GCC 14.3.1 | x86-64-v3 | autonne, harvest | 3142 | 3141 | 1 | 16.5 s |
| Clang 20.1.8 | native | autonne, harvest | 3142 | 3141 | 1 | 16.2 s |

278 suites in every configuration. The one skip everywhere needs 17 GB of
memory; the other seventeen on the documented build need autonne or the
harvest. The documented build carries seven tests the others do not: the
absent-backend throw cases, which compile only where autonne is not linked.
The Python tool tests pass, 66 with five skipped where no harvest binary is
named, and the histogram test passes against the GCC build.

## [1.1.28.1] - 2026-09-13

The test release for 1.1.28.0. It covers the four things that release planned
tests for (the bond sweep's corpus, the Eigen versus autonne differential, the
brickwork generator, the theta harvest) and the two it shipped without naming
tests for (the `svd_time_ns()` accumulator and the fix that lets a chosen SVD
kernel survive into a run). It found two defects, both in what the MPS chain's
own bookkeeping says about a run, and ships four tests red against them.

This is also the first release measured on the project's new host. The full
suite runs in about 17 s where the previous host took 25 to 35 s, and the
compiler ordering that #72 has tracked since R.1.20.5 (GCC a third faster than
Clang on the suite wall clock) does not appear here at all: every compiler
lands within 8% of every other. Details on the issue.

### Tests

- **`test_v11281_bond_saturation.cpp`**, 7 tests. The corpus circuit the MPS
  bond sweep runs on must reach past every cap the sweep names, which is the
  test that would have caught the original defect. The criterion is
  threshold-free: a cap binds when the run at that cap differs, in bond
  profile or accumulated discarded weight, from the run one above it. Two
  exact runs are bit-identical, so any tolerance would only widen what counts
  as "the same". A six-qubit brickwork built to sit exactly on its rank
  ceiling at every cut is the case that separates reaching a cap from being
  truncated by one: its peak bond equals the cap and it discards nothing, and
  a criterion of "peak bond at least the cap" calls that binding. The scaling
  family and `qv_n8` at the derived parity cap are the controls that prove
  the criterion can say no, and the published splits column is derived from
  the circuit (one split per adjacent cx) rather than read off the page.

- **`test_v11281_svd_selection.cpp`**, 21 tests. One test per construction
  site the kernel choice used to be lost at (default, basis and statevector
  seeding, the per-shot loop, the terminal-only pass), and one for the
  supplied-chain branch that must not copy. The field carrying is shown to
  reach the factorisation by asserting BDC and Jacobi differ by a nonzero
  amount below rounding, since two kernels producing a bit-identical state is
  the same code having run twice. Five tests compile only into a build
  without autonne and pin the absent-backend throw at the kernel, through
  `run()`, on the chain directly, and its absence on a circuit that never
  splits. Eight run only on a build that links autonne: spectra, reconstruction
  in both storage orders, isometry, the null-space tail on a rank-deficient
  block, the ladder accepting the factors without a Gram rescue, and the
  simulator agreeing with BDC at a cap that cannot bind. The rescue count is
  asserted zero in both places, because the ladder would repair a transposed
  or swapped factor into a correct state and a state comparison alone would
  pass for the wrong reason.

- **`test_v11281_svd_time.cpp`**, 13 tests. The accumulator's contract from the
  header: zero on a fresh chain, untouched by single-qubit gates, advancing
  with the count on every split, charged at both call sites (gate path and
  rebuild), accumulating rather than resetting, bounded above by the run's
  own wall clock, covering exactly the single pass on the terminal-only path
  and exactly one trajectory at `shots == 0`. Three tests assert the same for
  the per-shot path and are red (#126, below).

- **`test_v11281_theta_harvest.cpp`**, 7 tests, skipped unless the build
  carries `LINDBLAD_MPS_THETA_HARVEST`. The hexfloat round trip is checked bit
  for bit on values chosen to break a decimal rendering (a third, negative
  zero, the smallest subnormal, the largest finite, all mantissa bits set),
  and again on infinities and NaN. The header line is the exact one autonne's
  reader expects, entries are in row-major order, and the first block of a
  shape wins over later ones. The block the harvest writes is compared against
  the two-site contraction computed independently from the documented layout,
  with a gate asserted asymmetric under transposition and under a swap of the
  two sites' roles, so the comparison is known to be able to fail for either
  mistake. The shape histogram is written at process exit and is checked from
  outside, by a Python test that runs this suite in a fresh process.

- **Python**, 43 tests across `tests/tools/`. `test_gen_circuits.py` guards the
  brickwork generator: block structure, parity alternation, adjacency, seed
  determinism, the prefix property on the gate lines (the header names the
  layer count, so it is not a byte prefix of the file), and the committed
  corpus being byte-identical to a fresh generation, every file. `test_bench_keys.py`
  imports `aer_bench.py` with Qiskit stubbed and checks that both harnesses
  register the same timing and validation keys, that every MPS row's label
  names the file and cap it actually runs, and that the parity member's bond
  cap is derived from its width on both sides. `test_bench_report.py` gains
  natural ordering (`chi8` before `chi16`, `n20` before `n160`), the svd share
  with a zero counter distinguished from a missing one, the column's presence
  on the MPS block alone, and checks on the committed benchmark page itself.
  `test_theta_harvest_histogram.py` runs a harvest-enabled test binary and
  checks the histogram against the offers the suite makes; it skips unless
  `LINDBLAD_HARVEST_TEST_BINARY` names one.

- `brickwork_n24.qasm` joins the registered-workload list in the corpus suite.

### Known issues

- **The MPS profile counters describe the last trajectory on the per-shot
  path** (#126). Any circuit with a mid-circuit measurement, a condition or a
  reset, run at `shots > 0`, rebuilds the chain per trajectory and returns the
  last one, so `svd_call_count()`, `svd_time_ns()`, `gram_fallback_count()`,
  `truncation_error()` and `max_verify_residual_excess()` all report one shot
  out of N. The documentation said so; the numbers are wrong all the same,
  since the figures exist to profile a run. Three `V11281SvdTime.PerShotPath*`
  tests assert the run-level contract the other two paths meet and ship red.
  The #124 reproducer and every published benchmark row run single-pass
  circuits and are unaffected.

- **The rebuild from dense amplitudes ignores `svd_method`** (#127).
  `rebuild_from_statevector` factorises with Jacobi whatever the chain
  selected, protection kept from before BDC became the default and Eigen moved
  to 5.0.0, and which the ladder's verify rung already provides. A caller who
  selects BDC or AutonneJacobi silently gets Jacobi on the widest blocks a run
  forms, and a kernel profile mixes kernels without saying so.
  `V11281SvdSelection.AutonneWithoutTheLibraryThrowsFromTheRebuildPath` ships
  red on builds without autonne. Results are correct on every path.

### Changed

- **`docs/BuildAndTest.md`** lists `LINDBLAD_WITH_AUTONNE` and
  `LINDBLAD_MPS_THETA_HARVEST` among the configure options and says which
  suites skip without them, which compile only without autonne, and how the
  histogram test is pointed at a harvest-enabled binary.

- **The reference host for the Results line is CachyOS Linux**, native, with
  Clang 22.1.8, GCC 14.3.1 and Clang 20.1.8, replacing WSL with Clang 18.1.3
  and GCC 13.3.0. Suite times in this and later entries are not comparable
  to earlier ones. The bond-saturation suite, estimated at over ten seconds
  from the published benchmark rows, costs 0.7 s here.

### Results

Default configuration: 3125 tests across 275 suites, 3105 passed, four
intentionally red as described above and sixteen skipped (one needing 17 GB of
memory, fifteen needing the optional autonne and harvest builds); 17.0 s on
Clang 22.1.8. With both options on: 3120 tests across 275 suites, 3116 passed,
three red and one skipped; 16.2 to 17.5 s across Clang 22.1.8, GCC 14.3.1 and
Clang 20.1.8, at `-march=native` and at the pinned `-march=x86-64-v3`. CachyOS
Linux, native.

## [1.1.28.0] - 2026-09-05

A benchmark that measures what it claims, and what it turned out to say.

The MPS comparison suite swept bond dimensions 8, 16, 32 and 64 on a circuit
whose Schmidt rank peaks at 2. No cap ever bound, so the four sweep points were
one measurement published under four labels, and the speedups on those rows
described a workload that never asked the backend to do the thing the rows are
named after. Correcting it changes what this project claims about its own MPS
backend, in the unflattering direction, which is the point of measuring.

### Added

- **A brickwork circuit family whose bond dimension actually saturates the
  sweep** (#100). `gen_brickwork` in the comparison corpus generator emits
  random SU(4) blocks on alternating bond parities, so a cut is crossed once
  per two layers and the rank multiplies by up to 4 each time. Its depth is
  measured rather than derived: the layer-count bound is an upper limit and
  says nothing about what the gates produce, which is precisely how the old
  family came to be published as a bond sweep. At the depth chosen, the rank
  passes 256 and all four caps discard weight. Depth 6 reaches a rank of
  exactly 64 and was rejected for it, since chi = 64 would sit on the boundary
  and truncate nothing.
- **`MPSState::svd_time_ns()`**, the time a run spends in the bond-split
  ladder, accumulated over the same splits `svd_call_count()` counts and
  published as a share of each MPS benchmark row. The interval covers the
  factorisation, the verification deciding whether to accept it, and any Gram
  rescue, so it bounds what a faster SVD kernel could remove rather than
  estimating it (#95).
- **An MPS member in the cross-engine parity gate.** That gate had no MPS
  entry at all: four statevector, one stabilizer, one density matrix. It runs
  at a bond cap derived from the register width rather than chosen, so the cap
  provably cannot bind and both engines are exact, which makes a disagreement a
  defect in the contraction and sampling path rather than two truncation
  policies parting ways.
- **`SVDMethod::AutonneJacobi`**, selecting a one-sided Jacobi kernel from the
  external autonne library, with `LINDBLAD_WITH_AUTONNE` to link it. The
  enumerator exists in every build, so code compiles the same way either way,
  and selecting it without the library throws where the kernel is requested
  rather than falling back to Eigen. A caller who asks for one kernel and
  silently receives another is the substitution the SVD ladder exists to
  prevent.
- **`MPSSimulator::svd_method`.** The factorisation could previously be chosen
  only by driving `MPSState` directly, since `run()` builds its own chain.
- **`LINDBLAD_MPS_THETA_HARVEST`**, off by default, dumping one representative
  two-site block per distinct shape plus a shape histogram. An SVD kernel
  benchmarked on synthetic matrices is not benchmarked on this consumer, and
  the blocks exist nowhere outside a running simulation.

### Changed

- **The published bond sweep now runs on the brickwork family**, and the four
  original rows stay as an explicitly labelled non-binding control. A workload
  sitting far below its cap is the regime MPS exists for and is worth showing;
  it is not bond-dimension scaling.
- **The corrected sweep shows this backend is slower than Aer once the cap
  binds**, by a margin that widens with the cap, where the old rows showed a
  large win throughout. The split ladder accounts for roughly a quarter to
  two fifths of the runtime, so no change of SVD kernel closes that gap on its
  own.
- **`truncation_error()` documents what it does and does not support.** Its
  terms are absolute against a local two-site block rather than fractional, and
  gate application does not maintain canonical form, so the scale drifts across
  a run. A total above 1 is ordinary, and the totals do not order bond caps:
  under heavy truncation a low cap shrinks the blocks it later splits while a
  high cap keeps larger ones, so the reported total can rise as the cap rises.
- **Benchmark rows sort embedded numbers numerically.** Lexicographic order put
  chi16 ahead of chi8 and n160 ahead of n20, so a sweep could not be read as
  one.

### Fixed

- **A run's chosen SVD backend survives into the run.** Seeding the initial
  state rebuilds the chain and carried the bond cap and the weight cutoff
  across but not the factorisation choice, which reverted to the default before
  the first gate. Every backend selection made through the simulator was
  silently discarded.
- **The MPS comparison benchmark named the wrong default factorisation** in its
  own description, reporting Jacobi where the default is BDC.

### Results

3077 tests across 271 suites, 3076 passed and one skipped (25.1 s on GCC
13.3.0, 34.9 s on Clang 18.1.3; WSL, `-march=native` on both).

## [1.1.27.2] - 2026-09-04

One fix, its tests, and the documentation that would have prevented the
confusion behind it.

### Fixed

- **An `Ignore` reaching a physical-validity dispatcher raises again, instead
  of discarding what was measured** (#123). `Ignore` means the check does not
  run, and the entry points implement that by returning before taking the
  residual at all. So a dispatcher is never reached with it in normal use, and
  reaching one means something measured the operand despite being told not to
  look, and found it outside tolerance.

  Treating that as an accept threw away a real finding. Worse, it removed the
  only signal an entry point that lost its early return would ever produce:
  every such entry point would have gone on passing its tests while silently
  accepting violations. Both dispatchers fall through to the throw again.

  The comment that justified the change was the root of it. It claimed `Ignore`
  could only arrive alongside a repair request, but a repair request is settled
  two lines above the switch, so the switch sees `Ignore` with no repair and
  nothing else, which is precisely the combination the fall-through guarded.

  `respond_unrepaired` keeps honouring `Ignore`, and that asymmetry is
  deliberate rather than an oversight left behind: it runs only after a repair
  was requested and attempted, so its `Ignore` is `Ignore` WITH a repair. That
  is a policy a caller holds on purpose, meaning repair what you can and stay
  quiet about what you cannot, and honouring it is the reason the enum was split
  in the first place.

### Tests

- **`test_v11272_ignore_dispatch.cpp`**, 9 tests. The pin that caught the
  regression covered one of the two dispatchers; the other carries the same
  switch and the same reasoning and had no coverage for this case at all, so the
  untested half was free to drift exactly as the tested half did.

  The case is invisible from outside, since no public call can reach a
  dispatcher with `Ignore`, so nothing in the library exercises it and a change
  to either switch is unobservable except in a test written for it. The suite
  therefore also pins the guard that makes it unreachable: widening it to cover
  `Ignore` with a repair would leave the repair unable to tell whether it was
  owed, and narrowing it would make plain `Ignore` pay for a residual nothing
  reads.

  The asymmetry with `respond_unrepaired` is asserted rather than left to be
  inferred, so that the next reader finding two functions treating one
  enumerator differently does not have to guess which is the bug.

### Changed

- **`docs/api/validation.md` states which cell of the policy grid skips the
  measurement.** The grid has been there since the split, but a bare table left
  the annotation to be inferred, and the row it belongs to contains two cells
  that do measure. It now says the annotation is on one cell rather than the
  row, that `Repair::Attempt` always measures because a repair cannot know
  whether it is owed without asking, and that `Repair::None` is a command not to
  repair rather than a description of whether a repair exists.

### Results

3077 tests across 271 suites, 3076 passed and one skipped (27.3 s on GCC 13.3.0,
36.8 s on Clang 18.1.3; WSL, `-march=native` on both).

Nothing ships red. The pin carried through the previous release for #123 is
green.

## [1.1.27.1] - 2026-09-04

The test release for 1.1.27.0. It restores the 371 tests the validation split
could not compile, and covers what the two features in that release actually
added.

Bringing 371 tests back at once turned up three things, and the useful part is
that they were three different kinds of thing: one test that pinned a contract
the previous release deliberately changed, one library regression against a
ruling recorded in a test's own body, and one exception type that had never been
stated anywhere and needed deciding rather than assuming.

### Tests

- **The 16 restored sources**, respelled across 47 sites. `Validation::Fix`
  becomes `{Validation::Throw, atol, Repair::Attempt}`, which is the same
  policy said in two knobs instead of one.

  The shared policy-probe header that 12 of those suites include is the one
  place this was more than a rename. It states the contract every entry point
  owes, and that contract grew: `expect_rejects_invalid`,
  `expect_repairs_invalid` and `expect_accepts_valid` now walk all six
  reachable policies rather than four. An implementation that repaired only
  under `Throw`, or that let the response decide whether to repair at all,
  would satisfy the old four-way contract and fails the new one.

- **`test_v11271_policy_grid.cpp`**, 13 tests. Which knob decides what, checked
  by consequence rather than by inspection: whether a repair actually ran,
  whether a measurement was taken at all, and whether the caller's operand came
  back rewritten.

  The sharpest of these is the pair separating `Ignore` from `Ignore`. With no
  repair asked for, nothing consumes the residual, so it is never computed: a
  NaN operand, which any measurement at all rejects, passes silently. With a
  repair asked for, the residual has to be taken, because a repair cannot know
  whether it is owed otherwise, and the drift is found and corrected. Same
  response, opposite behaviour, and the difference is the second knob.

- **`test_v11271_repair_impossible.cpp`**, 13 tests. The three ways a repair
  fails to produce a valid operand, which are not the same failure: the
  property defines no repair (trace preservation), the repair is defined and
  does not converge (a polar projection that cannot factorise), and the repair
  is defined but impossible for this input (a rescale of an object with no norm
  to divide out). Only the first ignores the response, because asking for a
  repair that does not exist is a mistake in the calling code rather than a
  property of the operand.

  Also here, and easy to miss: a failed repair must leave the CALLER'S operand
  in place, at both the storing and the borrowing entry points. Proceeding
  under `Warn` or `Ignore` with a half-projected buffer would be worse than
  either throwing or doing nothing, and it is what makes those two responses
  usable alongside a repair at all.

- **`test_v11271_validation_serialisation.cpp`**, 12 tests. Both knobs through
  a circuit round trip, including the case a comparison written before the
  split would miss: an instruction differing only in its repair knob, whose
  policy and tolerance are both the default. The fused `fix` name is accepted
  on read and never produced on write, and a name that means nothing is refused
  rather than guessed.

- **`test_v11271_mixer_dispatch.cpp`**, 24 tests. The custom mixer
  decomposition is checked against QAOA's, which is the implementation it is
  meant to share, with a companion case showing the factorised
  `Rx(x) Ry(y)` shortcut disagreeing so the comparison is not vacuous. The
  claim that the default dispatch reduces to the paper ansatz is checked as
  bit-identity against the built-in mixer rather than as an approximation.
  Parameter counts are checked by perturbing the vector in both directions,
  since a count that is too large is invisible to any test that only reads it
  back.

- **`R1122FillAlgo.MaqaoaRejectsCustomMixerHamiltonian`** becomes
  `MaqaoaAcceptsCustomMixerHamiltonian`. It pinned the throw that custom mixer
  support removed, and shipped red in 1.1.27.0 because a feature release does
  not edit tests. It now asserts what the feature does, including that the
  canonical mixer leaves the parameter count unchanged.

### Changed

- **A zero or non-finite state under a repair request raises
  `std::invalid_argument` rather than `std::runtime_error`.** Routing that case
  through the response knob moved it off `normalize()`'s exception and onto the
  one every other rejection in the physical-validity family raises. The old
  type was an implementation leak rather than a stated contract: no
  documentation named a type for that path, and `normalize()` called directly
  still raises `std::runtime_error` exactly as its own documentation says.

  This shipped in 1.1.27.0 without being called out, which is why it is recorded
  here.

### Known issue

- **`enforce_physical` discards a measured violation under `Ignore`** (#123).
  `Ignore` means the check does not run, and the entry points implement that by
  returning before measuring, so the dispatcher never sees it in normal use.
  Reaching it means something measured the operand anyway, and the dispatcher
  now treats that as an accept instead of raising it. That removes the only
  signal an entry point that forgot its early return would ever produce.
  `R1211Dispatch.IgnoreReachingTheDispatcherStillRejects` ships red against it;
  a test release does not edit library code.

### Results

3068 tests across 270 suites, 3066 passed, one intentionally red as described
above and one skipped (27.7 s on GCC 13.3.0, 35.7 s on Clang 18.1.3; WSL,
`-march=native` on both).

## [1.1.27.0] - 2026-09-04

Two parameters that existed but could not be used, and a latent out-of-bounds
found while fixing the first of them.

MA-QAOA has taken a `mixer_hamiltonian` argument since it was written and has
never been able to use one (#41). `ValidationOptions` has been able to say
"repair, and throw when repair is impossible" and has never been able to say
"repair, and warn" (#110). Both are the same shape of problem: a choice that was
fused to another choice, so half the reachable policies could not be stated.

### Added

- **MA-QAOA accepts custom mixer Hamiltonians (#41).** `optimize` and
  `build_circuit` rejected a non-empty `mixer_hamiltonian` with
  `std::invalid_argument`. That throw was the right holding position, since the
  argument was accepted and silently ignored before it, but the parameter sat in
  the signature with no way to use it.

  A non-empty mixer is now applied as the ordered product of per-term rotations
  `exp(-i*beta*c_k*P_k)`: exact when the mixer terms commute, a first-order
  Trotter step otherwise. Multi-qubit terms take the basis-change and CX-chain
  recipe rather than a factorisation into independent per-qubit rotations,
  because `Rx(x) Ry(y)` is a different ansatz from `exp(-i*beta*XY)` and that
  difference is the whole point of the constraint-preserving XY mixers this
  exists to support. It is the construction plain QAOA already uses, shared
  rather than reinvented.

  The open question was never how to apply a custom mixer but which beta drives
  which term. The MA-QAOA ansatz gives one beta per QUBIT and a custom mixer has
  TERMS, and the two coincide only for the per-qubit X mixer the ansatz was
  defined on, which is why the paper never had to answer it. All three answers
  ship behind `Options::mixer_beta_dispatch` rather than one being chosen for
  the caller: `LowestActiveQubit`, `TermIndexed`, and `Shared`, one beta for the
  whole mixer in the standard QAOA style. `LowestActiveQubit` is the default
  because it reduces exactly to the paper ansatz for the canonical mixer, which
  is checked rather than assumed: routing `sum_i X_i` through the custom path
  produces a bit-identical state to the built-in per-qubit `Rx`.

  `num_parameters` gains a mixer argument whose value changes the result, and it
  counts only the betas some mixer term dispatches to. A count that ignored the
  mixer would leave parameters in the vector driving no gate, and an optimizer
  cannot tell a coordinate that does nothing from one that has converged.

  A mixer term whose width differs from the cost Hamiltonian's, or whose
  coefficient carries a non-zero imaginary part, is rejected at all three entry
  points including `num_parameters`. Checking two of three would be worse than
  checking none: a caller could size a parameter vector for a mixer that the
  call it was sized for then refuses.

  The default is unchanged and stays unchanged. An empty `mixer_hamiltonian` is
  the fixed per-qubit transverse field RX of MA-QAOA, with beta customisation
  through `options.mixer_weights` and `options.orbit_assignments`, and
  `mixer_beta_dispatch` is not consulted on that path at all.

- **`Repair`, the half of the validation policy that was fused to the other
  half (#110).** `ValidationOptions` decides what happens when a caller-supplied
  operator is not physically valid. Three of the four old choices answered one
  question, what should happen when the check fails, and the fourth answered a
  different one, whether the library should try to repair the operator first.
  Sharing an enum meant that choosing repair also chose the response, and that
  response was fixed at throw.

  So a caller could say "repair, and throw when repair is impossible" and could
  not say "repair, and warn, then proceed" or "repair, and quietly skip". Neither
  is exotic: the first is what a long batch run wants, where one unrepairable
  operator should be reported rather than end the run, and the second is what a
  caller who has already decided the check is advisory wants. `Ignore` was not
  that, because it also skipped the repair on operators that could have been
  repaired.

  `Repair` is now its own enum, `None` or `Attempt`, and all six combinations of
  the two knobs are reachable. It is an enum rather than a bool because a
  property can have more than one repair: the unitary polar projection is one
  choice among several, and naming a specific one later must not change the
  type.

### Changed

- **`Validation` names one thing (#110): `Throw`, `Warn`, `Ignore`.** `Fix` is
  removed rather than kept as a shorthand for `{Throw, Attempt}`, so there is
  one way to say each policy rather than two. `ValidationOptions` gains its
  `repair` field after `atol`, leaving the positional form `{policy, atol}`
  meaning what it always has.

  This is a breaking change for any code naming `Validation::Fix`. The
  replacement is `{Validation::Throw, atol, Repair::Attempt}`, which behaves
  identically. Circuit JSON reads `"fix"` and sets both knobs, so a stored
  circuit keeps its meaning; it is written as the two knobs from now on.

- **A repair that cannot be performed answers to the response knob (#110).**
  This is the case the split exists for, and there are two of them. A polar
  projection that fails to factorise, or that runs and lands outside tolerance,
  used to throw whatever the caller asked for; it now reports through the
  response and leaves the caller's operand in place, so the call proceeds with
  what it was given rather than with a half-projected buffer. A state or density
  matrix with no norm to divide out, zero or non-finite, is the same situation
  and is treated the same way.

  Asking for a repair a property does not define, trace preservation being the
  one that defines none, still throws under every response. That is a mistake in
  the calling code rather than a property of the operand, and the response knob
  governs operands.

- **Sixteen test sources are not compiled in this release.** They spell the
  physical-validity policy as one fused enumerator, which no longer names
  anything, so they do not compile. Eight say it directly and eight more reach
  it through the shared policy-probe header every physical-validity suite
  includes. That is 371 tests across 49 suites, which is why the totals below
  are lower than the previous release's. They return, respelled, in the test
  release that follows this one. The alternative was keeping `Fix` alive as a
  second spelling, which is the thing this release set out to remove.

### Fixed

- **A wrong-length `orbit_assignments` indexed past the end of the MA-QAOA beta
  array (#122).** MA-QAOA decided whether orbit sharing was active in two
  places, and the two tests disagreed. `optimize` and `build_circuit` required
  the vector to be the right length; the evolution required only that it was
  non-empty. A vector of the wrong length was therefore orbit-mode-off at both
  public entry points, which sized the parameter vector for one beta per qubit,
  and orbit-mode-on in the evolution, which then indexed that array by an orbit
  label. Orbit labels are caller-supplied and not bounded by the register size,
  so an ordinary input reached it, and the evolution is the optimizer's hot path
  and runs once per objective evaluation. The evolution now applies the same
  test the entry points do, so all three agree by construction rather than by a
  precondition nothing enforced.

### Results

2629 tests across 217 suites, 2628 passed and one intentionally red (26.6 s on
GCC 13.3.0, 38.2 s on Clang 18.1.3; WSL, `-march=native` on both).

The red one asserts that a non-empty MA-QAOA mixer throws, which is precisely
what #41 removes. A feature release does not edit tests, so it ships red here
and is corrected in the test release that follows, the same way the Clifford
gate-validation pin was handled when that backend was reworked.

The compiler gap in those timings is #72 again, and wider than the roughly 30%
recorded there: the same binary content runs 44% longer under Clang, on the same
machine and the same `-march`.

## [1.1.26.2] - 2026-09-04

The six defects the observation test wave found, and the ten tests that were
shipped red for them are now green.

Two of these were not what they first looked like. The cost guard was refusing
the density matrix backend's most obvious use, and the reason turned out to be
that it applied to three write-side routes rather than one. And an observer that
throws was ending the PROCESS rather than the run, which surfaced only while
writing a test for something else.

### Fixed

- **The whole plan is now validated before the run, not during it.** Anchors
  were resolved before any state was touched, on the stated grounds that a
  failure found later costs the run and arrives as an ambiguous half-result.
  Nothing else in a plan got that treatment: an amplitude index outside the
  register and a malformed entropy region were found on the observer's first
  firing, and two observers claiming one bundle label only at the end of the
  run, after every shot had been paid for.

  `Observer` gained a `preflight` hook, called once per observer before any
  state exists, and `label()` moved onto the base so the runner can see a
  collision before it happens rather than after. An observer the pre-flight
  rules out is dropped rather than carried, so it costs nothing per anchor for
  the rest of the run.

  Two things still cannot be decided in advance and keep their firing-time
  checks: the cost of reading an MPS, whose footprint follows the bond dimension
  and so grows as the run proceeds, and whatever an observer you wrote does with
  the state it is handed. A refusal that `Response::Warn` or `Ignore` would have
  absorbed is still absorbed. Deciding sooner changes when a verdict is reached,
  never what it is.

- **A failed run hands back no observations.** Observers write into the bundle as
  the run ends, so a failure partway through that walk left entries from the ones
  ahead of it. The result then carried `success == false` beside real
  observations, and a caller checking the flag and a caller reading the bundle
  were told different things.

- **An observer that throws now fails the run instead of ending the process.**
  Three of the four backends fire their per-instruction anchors from a
  destructor, which is how an instruction the backend SKIPS still fires its
  anchors. A destructor is noexcept, so an observer throwing from `observe`
  reached `std::terminate`: no message, no failed result, nothing a caller could
  catch. The exception is now held and raised again at the next point that is
  allowed to raise one, so at most one further instruction executes.

- **Seeding a run no longer answers to the guard that governs observations.**
  `InitialState` conversions were measured against the state the caller handed
  in rather than against the run, comparing a destination with a source. That
  refused three routes at every register size: a density matrix run seeded from
  a statevector, and a statevector run seeded from either a tableau or a chain.
  The refused allocation was never an addition, since the destination is what
  the backend holds either way.

  `Options::initial_cost` now governs the write side and is unguarded by
  default, because the cost there follows entirely from choices the caller has
  already made: they built the state, picked the backend and wrote the circuit.
  It stays sayable for the one write-side allocation that does surprise, seeding
  an MPS run from a compact state materialising a full `2^n` dense array inside
  a backend chosen to avoid exactly that. `Conversion::Never` still refuses, and
  an initial state that cannot be produced still fails under every response,
  since there is no such thing as omitting the state a run starts from.

- **A truncated chain says so.** Rebuilding an MPS from dense amplitudes is a
  sequential SVD, and every split reports the weight it discarded. The
  reconstruction discarded all of them, so a chain factorised past its bond cap
  came back silently approximate with `truncation_error()` reading zero. It also
  REPLACED the state it was rebuilding, resetting the counters along with it,
  which is the worse half: that happens mid-run, on every gate with no compact
  MPS form, so a chain that had already lost weight to earlier gates reported
  none of it.

  The reconstruction is now `MPSState::rebuild_from_statevector`, which rebuilds
  in place and accumulates all four SVD counters. The figure describes
  everything the chain has lost rather than only the last thing that lost it.

- **A noise channel whose width does not match its gate is refused.** A
  one-qubit `depolarizing` attached to `cx` was accepted, and the density matrix
  backend then read each Kraus operator as a block sized by the GATE. It read
  past the operators it was given and produced a state whose every entry was
  NaN, from a run that reported success. Naming the qubits is checked at
  attachment, where the mistake is; an unqualified attachment is checked against
  the instruction it meets, since the width of a gate is not knowable from its
  name alone.

### Changed

- `docs/api/observation.md` now says which channel each failure arrives on. The
  statevector and density matrix backends carry an error channel on their
  `Result` and report through it, so a `try`/`catch` around those calls does not
  fire; the MPS and Clifford backends have no such field and throw. The page
  previously stated that everything threw, which was true on half the backends
  and sent a caller on the other half to write a handler that could never run.
  `docs/api/simulators.md` now describes `success`, `error_message` and
  `observations` in its `Result` fields.

### Tests

- **The pre-flight hook, which is public surface.** An observer written outside
  the library implements it, is consulted once per observer rather than once per
  anchor (an observer on three anchors is one observer with one label), and is
  dropped rather than merely silenced when it declines, which is the only place
  the saving actually shows. Three tests pin the boundary the change must not
  cross: `Warn` and `Ignore` still absorb what they absorbed, and the MPS guard
  still reaches different verdicts at each end of the same run.

- **A throwing observer, on all four backends,** including the case where it
  throws on the last instruction and there is no following one to carry the
  failure out.

- **Every supplied state into every backend at the DEFAULT options.** The suite
  that found the guard defect reached most of the write side only under
  `Cost::Unlimited`, which is exactly what let it hide: relaxing the knob
  relaxed the thing under test.

- **Truncation as a value rather than a presence.** A Bell pair has two equal
  Schmidt coefficients, so keeping one discards exactly half the weight, and the
  expected figure is derived from the amplitude rather than read off a run.
  Accumulation across rebuilds and across bonds is pinned separately, as is a
  chain that fits reporting exactly zero.

- **Channel widths in both directions,** at attachment and at the run, with the
  ideal path and every arity checked to confirm the new refusal does not reject
  the ordinary case.

### Results

3000 tests across 266 suites, 2999 passed and one skipped, none failed (26.7 s
on g++-13, 34.3 s on clang++; WSL, `-march=native` on both). #72 still observed.

The suite reaches three thousand tests with this release, and does so with
nothing red: the ten pinned by the previous one were the last outstanding, and
each went green by its defect being fixed rather than by its assertion being
softened.

## [1.1.26.1] - 2026-09-03

The test wave for the observation harness. The previous release added roughly
2500 lines across a new public interface and shipped none of them under test:
the suite was green, but not one of its 2771 tests constructed a `RunPlan`, so
that run proved no regression and said nothing about whether observation worked.

Two decisions shaped this suite. The first is that a reading is checked against
an independent route wherever one exists, because a reading that only agrees
with itself is evidence of nothing. Entropy is the sharpest case: one quantity
computed four ways, so every MPS value is compared against a statevector twin on
the same circuit, and the tableau is compared against the statevector on
stabilizer circuits. The second is that whole sequences are compared rather than
single readings. An anchor that fires the right number of times in the wrong
order is a different defect and an equally silent one.

Ten tests ship red on purpose, and each names a defect rather than a
disagreement about what should happen. They are described under Known red below.

### Tests

- **Anchors, and what they hand over.** Every anchor kind against a hand-checked
  expectation, including a layering worked out by hand on a circuit where the
  greedy walk clears its whole occupancy set on collision, so any other
  plausible layering gives a different answer. Instructions the backend SKIPS
  are pinned separately: a barrier, and a conditioned gate whose condition
  cannot hold, both still fire, which is the property most easily lost without
  noticing. The context coordinates, the anchor name spellings, the calling
  thread, and both endpoints on a circuit with no instructions.

- **Measurement anchors on both routes.** Where measurement is deferred to a
  sampling pass, the gate loop skips MEASURE and the anchors around it hand over
  an UNCOLLAPSED state; on a per-shot trajectory they hand over a collapsed one.
  Both are asserted rather than left to be discovered, since the behaviour is
  defensible and is not what the anchor names suggest.

- **An anchor that cannot fire, under every response.** An index past the end, a
  label no instruction carries, and a label a transpiler pass removed along with
  its instruction, each under Throw, Warn and Ignore, because the response knob
  governs an observation the backend cannot produce and not a plan that does not
  match its circuit. Also pinned: what the failure names, that nothing was
  observed before it, that no note reaches the warning channel, and that a
  failed run carries no observations.

- **How a failed run reports itself, per backend.** The statevector and density
  matrix simulators carry an error channel on their `Result` and report through
  it; the MPS and Clifford simulators have no such field and throw. Both are
  asserted against the backend that uses them.

- **The knobs, crossed rather than sampled.** `Conversion` against `Response` in
  full, against a route that does not exist and a route that does, so the
  refusal caused by a fact about the representations is told apart from the one
  caused by a policy. The guard boundary is exact and inclusive: at three qubits
  a density matrix costs eight times its statevector, so a multiple of eight
  passes and anything below it does not. `Cost::Unlimited` never refuses on size,
  still refuses on impossibility, and reports what it allowed. No test needs the
  memory it claims is over budget.

- **Gate fusion against anchors.** Under `Suppress` the firing sequence is
  exactly the instructions the caller wrote; under `Keep` it is shorter, because
  blocks are what execute, and a label fusion absorbed fails the run rather than
  never firing. The control case shows the same label resolving under `Suppress`.

- **Where the run starts.** The default on all four backends, `basis(5)` on three
  qubits reading as `101` everywhere, every supplied form into every backend, and
  the asymmetry that matters: an initial state that cannot be produced fails
  under Warn and Ignore too, because observations are omissible and a starting
  state is not.

- **The bundle.** Both key schemes, including that an observer which fired
  repeatedly writes no plain label at all, so a caller reading one cannot mistake
  a single firing for the run. Sorted `labels()`, every typed accessor against a
  missing label and a wrong payload kind, and the bundle surviving a move and a
  copy.

- **The observer catalogue, and one written outside it.** Each built-in against
  an independent evaluation where one exists. A `HeaviestOutcomeObserver` defined
  in the test file, using only public surface, is attached, read, and writes into
  the bundle: the claim that the built-ins have no privileged access is otherwise
  untested however many of them are covered.

- **Entropy, by four routes.** Analytic values on the tableau (a product state is
  zero, a Bell pair one bit, GHZ one bit at any single-qubit cut, two Bell pairs
  cut across both exactly two), integral results agreeing across every Renyi
  order, and the MPS route compared against the statevector at prefix, suffix,
  single-qubit and non-contiguous cuts. That comparison is what pins the
  environment Gram ordering, which returns a plausible wrong number of the same
  order of magnitude if reversed. The states are built by gates, so no tensor is
  canonical, and the amplitude split is uneven so the entropy is not an integer:
  one bit is a value a wrong ordering can also produce.

- **`StabilizerState::to_statevector`.** Compared as AMPLITUDES up to a global
  phase against the statevector backend, not as a distribution, because the
  factors of i a Y-stabilized generator contributes are invisible to a
  probabilities check. Y-stabilized qubits alone and entangled, the tableau
  unchanged by being read twice, a register too wide refused rather than
  attempted, and the amplitudes agreeing with what sampling draws.

- **Watching does not change the run.** Purity at every firing rather than at the
  end, since one reading cannot separate a state that was never harmed from one
  harmed and renormalised; the norm and the trace likewise. A noisy run mixes
  identically watched and unwatched. Conversions leave the state they read
  untouched. Captured states are snapshots and not handles: firings that agree on
  probabilities and differ in phase are read back after the run has ended, which
  no invariant check would catch. Counts agree watched and unwatched on all four
  backends, the watched row-major Clifford gate pass agrees with the unwatched
  bit-sliced one, and firing counts follow the execution strategy.

### Known red

Ten tests fail deliberately, so each gap is visible in every run rather than
recorded somewhere a reader has to go looking. All are library defects with a
fix intended for the next patch, not disagreements about intended behaviour.

- **Eight in `V11261PreflightContract`.** The harness resolves ANCHORS before any
  state is touched, on the stated grounds that a failure found later costs the
  run and arrives as an ambiguous half-result. Nothing else in a plan gets that
  treatment. An out-of-range amplitude index and a malformed entropy region are
  found on the first firing; a duplicate bundle label only after the entire
  simulation has been paid for. Each is decidable from the plan and the register
  width before a gate runs. The eighth case is the worst: a duplicate label
  surfaces from `end_run` after the observers ahead of it have already written,
  so the result carries a failure flag beside a partly populated bundle, and a
  caller who checks the flag and a caller who reads the bundle are told different
  things. Each test attaches a witness observer to `every_instruction`, so what
  is red is WHEN the verdict was reached and not whether the run failed. Three
  further tests in the same file are green and must stay green: they pin that a
  conversion refusal is still absorbed by Warn and Ignore, which is the boundary
  the fix must not cross.

- **`ASuppliedStatevectorIsConvertedForTheDensityMatrixBackend`.** Seeding a
  density matrix run from a pure state fails at the default options on every
  register of any size. The guard measures the conversion against the SUPPLIED
  statevector rather than against the destination, so it compares 4^n with 2^n
  and refuses a ratio that is always above the default multiple. The allocation
  it refuses is not an extra cost, since the backend allocates 4^n regardless:
  that is its state. The response knob was deliberately exempted from the initial
  state, on the grounds that there is no such thing as omitting the state a run
  starts from; the cost knob gates it anyway.

- **`AnMpsTruncatesASuppliedStateItCannotHold`.** A supplied state factorised
  past the bond cap is truncated, correctly, and then reports
  `truncation_error()` of exactly zero. The discarded weight is computed and
  returned by the truncation ladder each split goes through, and the
  reconstruction never accumulates it. A caller using that figure to decide
  whether their cap was adequate is told it was.

### Results

2945 tests across 262 suites, 2934 passed, one skipped and ten intentionally red
as described above (25.9 s on g++-13, 36.5 s on clang++; WSL, `-march=native` on
both). #72 still observed.

## [1.1.26.0] - 2026-09-03

A simulation can now be watched while it runs, and started from a state of the
caller's choosing, without either of those becoming part of the circuit.

The premise of #59 was Qiskit Aer's save instruction family, which puts save
points inside the circuit as instructions. This library does not, and the reason
is not stylistic. A `QuantumCircuit` here models quantum mechanics, and neither
of these is physics: a run is identical whether or not anyone looks at it, and
nothing in nature overwrites a state with one handed to it. Both are properties
of how a simulation is being run rather than of what is being simulated, so both
live in a `RunPlan` that the simulator takes alongside the circuit. The circuit
stays a pure description of the computation, and the same circuit runs watched
or unwatched without being rebuilt.

### Added

- **The run harness.** Every simulator's `run()` accepts a `RunPlan` carrying
  three things: where the run starts (`InitialState`), what is watched while it
  runs (`ObservationPlan`), and the policy for anything the backend cannot hand
  over (`RunPlan::Options`). There is no default observation set: an empty plan
  starts at the all-zero state and watches nothing.

- **Anchors name a point in the run without the circuit carrying anything.**
  `at_start`, `at_end`, `after_instruction`, `after_label`, `every_instruction`
  (a gate-by-gate trace), `every_layer`, before and after each measurement, and
  an arbitrary predicate. They are resolved against the circuit before any state
  is touched, and one that cannot fire, such as an index past the end or a label
  no instruction carries, fails the run and names itself. That failure is
  deliberate and no policy softens it: an anchor that silently never fires is
  indistinguishable from one that fired and found nothing.

- **Observers, which own what they collect.** `StateObserver`,
  `ProbabilityObserver`, `AmplitudeObserver`, `ExpectationObserver`,
  `PurityObserver`, `EntropyObserver`, `ClassicalRegisterObserver`,
  `BondDimensionObserver`, `TruncationObserver` and `CallbackObserver` are
  ordinary implementations of a public `Observer` interface with no privileged
  access, so one written by a caller is a first-class citizen rather than an
  escape hatch. Every firing records the shot, instruction and anchor it came
  from, since an observer attached to several anchors otherwise produces a
  sequence whose entries cannot be told apart.

- **A label-keyed `ObservationBundle` on every `Result`,** written to by any
  observer given a label. It is the shape that survives being copied, stored or
  carried across a language boundary, which a C++ observer object does not. An
  observer that fired once writes under its plain label; one that fired
  repeatedly writes each firing under `label@<instruction>#<shot>`, so nothing
  overwrites anything.

- **Four independent policy knobs.** `Conversion` decides whether a
  representation the backend does not hold may be produced, `Cost` whether an
  expensive one must be asked for explicitly, `Response` what a refusal looks
  like, and `Fusion` whether a watched run keeps gate fusion. They are separate
  rather than fused because fusing them makes policies unsayable: one
  enumerator cannot mean both "convert, and throw when conversion is impossible"
  and "convert, and warn when it is". Three causes of refusal (no route exists,
  conversion declined, over the guard) are all delivered by the one knob that
  decides what refusal means.

  The guard needs no tuned constant: it refuses an allocation exceeding a
  multiple of the live state's own footprint, so it scales with the problem and
  the machine on its own. Under `Cost::Unlimited` size never refuses, and only
  genuine impossibility does.

- **`StabilizerState::to_statevector()`.** The tableau had no route to dense
  amplitudes. This applies the stabilizer projector to a support point taken
  from the outcome slab, holding intermediate terms sparsely so the working set
  is the state's own support rather than 2^n.

- **`StabilizerState::entanglement_entropy_bits()`.** The entropy of a region is
  the GF(2) rank of the generators restricted to it, minus the region size. It
  is word-packed, forward elimination only, costs O(n * |A|^2) bit operations,
  touches no amplitude, and lands on an integer, because a stabilizer state's
  reduced state is maximally mixed on its support.

- **Entropy across a cut on all four backends,** by four different routes: the
  GF(2) rank on Clifford, the spectrum of the two environment Gram matrices on
  MPS (which does not assume a canonical form, because gate application here
  does not maintain one), and a reduced matrix plus an eigensolve on the
  statevector and density matrix. The statevector route reduces the smaller side
  of the cut, which is free by symmetry. On the density matrix the figure is the
  entropy of the reduced state rather than an entanglement entropy, since a
  mixed global state mixes classical correlation with entanglement, and the
  observer reports which of the two it handed back rather than leaving it to be
  inferred.

- `docs/api/observation.md`, covering the harness, the anchors, the knobs, the
  observer catalogue, and what is impossible in each direction.

### Changed

- All four simulators take a trailing `RunPlan` that defaults to empty, and
  every `Result` gained an `observations` bundle. Existing calls are unaffected
  and an unwatched run does no additional work.

- **A watched statevector run suppresses gate fusion.** Fusion rewrites
  instructions into blocks, which renumbers the positions and drops the labels
  anchors are named by. `Fusion::Keep` asks for it anyway, and anchors then
  resolve against the fused circuit, because that is what executes.

- **A watched Clifford run performs its gate pass on the row-major tableau**
  rather than the bit-sliced one, which is not a state an observer can be handed
  and has nowhere to seed a supplied initial state. Outcome-slab sampling is
  untouched, so only the gate pass gives up its speed.

### Results

2771 tests across 252 suites, 2770 passed and one skipped, none failed (27.0 s
on g++-13, 35.8 s on clang++; WSL, `-march=native` on both). #72 still observed.

## [1.1.25.2] - 2026-09-02

Closes the two contracts the previous release shipped red, and two smaller
places where the tableau backend decided something quietly.

Three of the four are the same defect wearing different clothes: the backend
knew something the caller did not, and said nothing. `shots == 0` returned a
state that did not describe the circuit. An explicit sampling route the circuit
could not use was substituted without a word. A negative register width was
accepted and turned into an enormous allocation. Each now either does the work
it was asked for or says why it cannot.

### Fixed

- **`shots == 0` executes the circuit.** On any simulator it means one seeded
  trajectory: classical conditions honoured, MEASURE outcomes drawn from the
  seed and recorded into the returned state, and `counts` left empty. The
  tableau backend did neither half. A circuit with reset, feedforward or
  mid-circuit measurement was never executed at all, because its per-shot loop
  ran zero times and the returned state was the freshly initialised one the
  `Result` was constructed with. A terminal-measurement circuit ran its gates
  but never drew its measurements, so the state came back uncollapsed where the
  statevector backend returns a collapsed one. Both routes now run one
  trajectory and record no counts. Since the only output this mode produces is
  the returned state, every use of it on this backend previously gave a wrong
  answer with nothing to indicate it.

- **A negative register width is refused instead of allocated.** Neither
  `StabilizerState` nor its column-major companion checked their width, and
  every buffer length is derived from it, so a negative value arrived at each
  as an enormous unsigned length. The check runs from the first entry of the
  member initialiser list, which is the only place it can: by the constructor
  body the buffers have already been sized. Zero remains a legal width.

### Added

- **`Sampling::Auto`, now the default.** The sampling option governs how
  terminal measurements become shots, and a circuit with mid-circuit
  measurement, feedforward or reset takes the per-shot route regardless. That
  fallback is correct and unavoidable: the outcome slab is one affine subspace
  read off one fixed tableau, and once a measurement collapses the state
  mid-circuit each trajectory diverges, so there is no single subspace left to
  read. What was missing is that the caller was never told. Selecting `Slab`
  explicitly for such a circuit now emits a note saying the per-shot route was
  used instead; counts are unaffected, which is why this is a note and not a
  refusal.

  The new enumerator is what makes that possible rather than merely desirable.
  With only `Slab` and `PerShot`, an unset option is indistinguishable from a
  chosen one, so any diagnostic would have fired for callers who never touched
  it, and a refusal would have rejected every default-configured reset circuit.
  `Auto` picks per circuit and stays silent, so the note reaches only a caller
  who actually asked for something.

### Changed

- **The block elimination's note is deduplicated by the warning channel rather
  than by the backend.** It carried its own once-per-process flag, which the
  channel's flush could not reset, so the note was unobservable after the first
  selection anywhere in a process and a test could only see it by controlling
  which suite ran first. The flag is gone. The channel already delivers a
  message once and reports the repeat count at the next flush, which is the
  behaviour every other library warning has.

### Tests

- The two contract tests that shipped red now pass unchanged in intent:
  `R1121Exec.ShotsZeroRunsOneTrajectoryCliffordAgainstStatevector`, and the
  sampling diagnostic, which is renamed to
  `ExplicitSlabOnTheGeneralPathEmitsANote` since the agreed remedy is a note.

- `Auto` is pinned from three sides: it is the default, it is silent on every
  circuit shape including the ones that cannot use a slab, and on a terminal
  circuit it produces counts identical to an explicit `Slab` under the same
  seed. `PerShot` on the general route is pinned silent too, since it asks for
  something that route can deliver.

- The note tests are rewritten against the channel's own behaviour rather than
  around a helper that existed only to work around the removed flag: one
  selection delivers one note, and four selections in one window deliver it
  once plus a tally naming the other three.

- The width guard is pinned on both types, for the rejection, for a message
  naming the type and the offending value, and for zero and positive widths
  still being accepted.

### Results

2771 tests across 252 suites, 2770 passed and one skipped, none failed (27.9 s
on GCC 13.3.0, 37.9 s on Clang 18.1.3; WSL, `-march=native` on both).

## [1.1.25.1] - 2026-09-02

The test wave for the Clifford rework. That release changed how the backend
stores its tableau, applies its gates, tracks its phases and draws its shots,
and every one of those changes was validated by a suite written for the code
that came before them. The suite was a real oracle, since it compares tableau
counts against the statevector simulator, but it was never written to exercise
the surfaces the rework introduced and it touches almost none of their edges.

So the goal here was not to re-derive the physics. It was to pin the boundaries
the rework created: word and block boundaries, empty and full dimensions, and
the selectable routes agreeing with each other.

Most of the comparisons carry no sampling tolerance at all. A stabilizer state's
outcome distribution is uniform over a coset of a linear subspace, so the
backend's own outcome slab yields that distribution exactly, and the gate suites
compare it against exact statevector probabilities rather than against sampled
counts. Where two states have to be compared, all 4^n Pauli expectations are
enumerated wherever n allows it. Since rho is the average of every Pauli
weighted by its expectation, agreement on all of them is equality of the states
rather than evidence for it.

Two contract tests ship red on purpose, both documented below.

### Tests

- **The five gates the rework added, and the two it reimplemented.** SX, SXDG,
  CY, ISWAP and ECR against the statevector, alone, on a prepared state, and
  mixed into longer circuits, each compared over the full Pauli basis. Operand
  order is pinned in both directions where it matters: ECR is asserted not to be
  symmetric, CY to distinguish control from target, and ISWAP to be symmetric,
  which is a property of the gate rather than of the four-step sweep that
  implements it and so is asserted instead of assumed. CZ and SWAP changed
  implementation in the same rework and are re-pinned alongside them.

- **Rotations at Clifford angles.** RX, RY, RZ and P are now accepted at
  multiples of pi/2, so the grid is walked: the four quarter turns, the angles
  that fold to zero, several that are not quarter turns, angles beyond one turn
  and negative ones reducing to the right arm, and the named equivalences.
  The invariant with the most reach is that acceptance and dispatch cannot
  drift: a grid in sixteenths of a turn is walked through both, asserting that
  every angle is either accepted and executable or rejected by both. The two
  share one classifier precisely so that cannot happen, and nothing else in the
  tree would notice if it did.

- **The word and block boundaries.** The row layout carries a padding word so a
  64-bit read spanning the two planes stays in bounds, and the bit transpose
  works in 64x64 blocks driven by twice the qubit count. The corpus the rework
  was measured on lands on almost none of the sizes where either is
  interesting, so the two layouts are compared at 1, 2, 7, 8, 31, 32, 33, 63,
  64, 65, 95, 96, 127, 128, 129 and 160: freshly constructed, after each gate
  alone, after scripts touching every gate at every index either packing can
  land on, and step by step so a failure names the gate that caused it.

- **The outcome slab.** Its support equals the statevector's support exactly,
  its offset and every subset-sum of its basis are outcomes the state can
  actually produce, its distribution is uniform, and its free dimension is zero
  on a determined state, n on an unconstrained one, and one on a GHZ state. The
  zero-qubit register is included, and the method is shown to leave the state it
  reads untouched.

- **The two eliminations, compared bit for bit rather than in distribution.**
  Both reduce to a row echelon form that is reduced, with pivot columns
  ascending and one basis vector per free coordinate, and a reduced echelon form
  is unique for a given row space. The returned slab is therefore canonical and
  the two methods must agree exactly, not merely describe the same distribution.
  The one-time note the block route emits is captured through a single lazy
  helper shared by every suite that selects it, so which test observes it does
  not depend on the order the tests run in.

- **Both sampling routes, as each other's oracle and against exact
  probabilities.** Ten circuit shapes including partial measurement, permuted
  classical bits, and registers both narrower and wider than the qubit count. A
  counts key outside the exact support fails with no tolerance whatsoever, and
  frequencies are held to six binomial standard deviations. Determinism is
  pinned per route, and so is the deliberate divergence between them: the two
  consume the random stream differently, so a given seed produces different
  bitstrings under each, which is intended behaviour and is now recorded as such
  rather than left to be discovered.

- **The paths the rework did not touch.** Mid-circuit measurement followed by
  further gates, feedforward, and reset all still take the general per-shot
  route, and the tableau backend now sits in the same execution-semantics
  matrix as the statevector, density-matrix and MPS backends, which it was
  absent from.

- **The fail-loud surface of everything the rework added.** Every new gate on
  both tableau layouts, for out-of-range operands on either side, repeated
  operands, and the ordering between those two checks. Messages are asserted to
  name the method, the offending index and the valid range, since a bare
  assertion that something throws also passes when it throws for the wrong
  reason. A rejected call is shown to leave the state untouched.

- **Randomised property testing, over the whole backend rather than the
  reworked parts.** Circuits are drawn from the entire dispatch under fixed
  seeds and held to the exact statevector, the second tableau layout, the
  outcome slab, both sampling routes and the general route. Beyond that it
  covers each gate's algebraic order against its matrix, a random sequence
  followed by its inverse returning to the initial state exactly, measurement
  repeatability and marginals, the documented rule that measurement consumes
  the generator only when the outcome is random, and Pauli expectations at
  widths where enumerating the full basis is out of reach.

  It earned its place immediately by contradicting two hand-written
  expectations that had looked obviously true. One of them is a trap worth
  naming: a gate's order is a property of its matrix, but on a particular state
  a non-identity gate can act trivially, since X fixes every X-eigenstate and
  SWAP fixes anything symmetric in its operands. The universal and the
  existential have to be quantified separately, and the suite now does.

### Fixed

- The contract test the previous release shipped red used CY as its example of
  a gate that is Clifford but absent from the tableau dispatch. CY is now
  dispatched, so the example no longer belongs to the category. It moves to
  `RZZ` at pi/2, which is Clifford, is still not dispatched, and is now pinned
  from both directions: the classifier rejects it and a direct run throws.

### Known red

Two tests assert documented contracts the Clifford backend does not currently
meet. Both are red deliberately, so the gap is visible in every run rather than
recorded somewhere and forgotten.

- **`shots == 0` does not run a trajectory.** On any simulator it means one
  seeded trajectory, with conditions honoured and measurements drawn into the
  returned state while counts stay empty. The statevector, density-matrix and
  MPS backends implement it. On the tableau backend a circuit with reset or
  feedforward is never executed at all and the returned state is a fresh
  all-zero register, while a terminal-measurement circuit runs its gates but
  never draws its measurements. Counts are correct in both cases; the returned
  state is not.

- **An unusable sampling route is discarded in silence.** The sampling option
  governs terminal measurements, and a circuit with mid-circuit measurement,
  feedforward or reset takes the general route regardless. That fallback is
  correct and has a real reason: the slab is one affine subspace read off one
  fixed tableau, and once a measurement collapses the state mid-circuit each
  trajectory diverges, so there is no single subspace left to read. What is
  missing is the diagnostic. The counts are right and the caller is never told
  that the route it asked for was not the route it got.

### Results

2765 tests across 252 suites, 2762 passed, two intentionally red as described
above and one skipped (26.5 s on GCC 13.3.0, 34.6 s on Clang 18.1.3; WSL,
`-march=native` on both).

## [1.1.25.0] - 2026-09-02

The Clifford backend was losing to Qiskit Aer's stabilizer method at the sizes
the backend exists for: 0.99x at 80 qubits and 0.45x at 160. It now leads at
every size in the corpus by between 264x and 329x, and the same 160-qubit
workload runs 643x faster than the figure this project last published.

None of that came from micro-optimisation. Three things were wrong at the level
of what the code was doing:

Sampling replayed a full measurement pass over a copy of the tableau for every
shot. A stabilizer state's computational-basis distribution is uniform over a
coset of a linear subspace, never anything more complicated, so the shape can be
read off once and a shot becomes a draw of a few bits and a subset-sum.

Phase bookkeeping walked every qubit through a branch ladder. The per-qubit
contribution is a boolean function of four bit planes, so the whole sum is two
population counts over words.

Gates touched one bit in each of 2N rows, which is 2N strided accesses to do
work that is two columns wide. Applying them to a transposed copy makes a gate a
handful of word operations, with one blocked bit transpose to convert back for
the stages that read rows.

The release also closes a correctness gap that had nothing to do with speed:
five genuine Clifford gates were rejected by the backend and silently fell back
to a slower simulator. That is #66, which this release closes.

### Added

- **`SX`, `SXDG`, `CY`, `ISWAP` and `ECR` run on the tableau backend** (#66).
  All five are Clifford and were previously declined by `is_clifford()`, so a
  circuit using them left the fast path with no diagnostic. `RX`, `RY` and `RZ`
  at multiples of pi/2 are accepted on the same basis, alongside the `P` angles
  already supported. One classifier now decides which angles are accepted and
  which are executed, so the two cannot disagree.
- **`StabilizerState::OutcomeSlab` and `outcome_slab()`**, exposing the affine
  subspace a stabilizer state's measurement outcomes are drawn from: one point
  of the coset plus the directions along it.
- **`CliffordSimulator::Options`**, with `sampling` selecting between the
  subspace draw and the previous per-shot measurement replay, and `elimination`
  selecting how the subspace is extracted. Both alternatives sample the same
  distribution; they consume the random stream differently, so a given seed
  produces different individual bitstrings under each.
- **`StabilizerState::ColumnTableau`**, a bit-sliced companion holding the
  tableau transposed for the gate pass, with a blocked 64x64 bit transpose back
  to the row-major representation every other stage reads.
- **A Method of Four Russians elimination**, selectable and off by default. It
  clears a block of pivot columns from each row with one multiplication against
  a precomputed table of subset products. Measured 0.91x to 0.98x from 20 to 160
  qubits, because the table costs 2^k multiplications no matter how few rows
  remain to amortise it over, so it needs a tableau well beyond these sizes to
  pay. Selecting it emits a one-time note saying so.
- **`bench_clifford`**, timing the gate pass with and without sampling. The
  cross-engine suite reports one number per circuit and cannot say which half it
  belongs to, and the two halves have different orders in the qubit count, so a
  single number cannot be attributed to either.
- **`cmake/LindbladCompilerFlags.cmake`**, holding the optimisation, warning and
  instruction-set policy that was inline in the top-level build file.

### Changed

- **`LINDBLAD_MARCH_NATIVE` now defaults to `ON`.** It is what the README build
  line, the CI workflow and every published benchmark already used, so the
  previous default described a configuration nobody built. The portable
  `x86-64-v3` baseline stays selectable and remains valuable as a second
  configuration to test against: a residual that differs between the two is a
  defect in the arithmetic, and it was two configurations disagreeing that
  exposed one.
- **`rowmult` computes its phase with population counts** over boolean
  combinations of the four bit planes rather than a per-qubit branch ladder,
  turning `O(N)` branches into `O(N/64)` word operations. Results are unchanged
  by construction.
- **`CZ` and `SWAP` are single-sweep tableau operations.** Both were composed
  from primitives at the point of use, traversing the tableau once per
  primitive, where the traversal is the cost.
- **Terminal measurements sample from the outcome subspace by default.** The
  previous per-shot route remains available through `Options::sampling`.

### Fixed

- **`LINDBLAD_MARCH_NATIVE` was silently ignored under MSVC.** The option was
  read only in the GCC and Clang branch, so setting it on MSVC did nothing and
  said nothing. It now selects `/arch:AVX512`, reporting at configure time that
  this is a fixed target rather than the host's own, since MSVC has no
  equivalent of `-march=native`. This matches how `LINDBLAD_BUILD_COVERAGE`
  already reports being unavailable there.

### Performance

Clifford ladder circuits with terminal measurement, 256 shots, median of five
repetitions, WSL and Clang at `-march=native`, against the figures in
`docs/Benchmarks.md` on the same host:

```text
workload                    published (ms)      now (ms)     speedup
clifford__ladder__n20                1.121        0.0343       32.7x
clifford__ladder__n40                5.723        0.0548      104.4x
clifford__ladder__n80               32.421        0.1169      277.3x
clifford__ladder__n160             204.797        0.3184      643.2x
```

Against the Qiskit Aer stabilizer timings from the same published run, the
backend goes from 8.08x, 3.15x, 0.99x and 0.45x to 264x, 329x, 274x and 288x.
`docs/Benchmarks.md` still reports the earlier run and will be regenerated when
the cross-engine comparison is next executed in full.

### Known issues

`R1191CliffordValidation.RunUnsupportedCliffordGateThrows` fails in this
release. It pins that a gate which is Clifford but absent from the tableau
dispatch throws rather than being silently dropped, and it uses `CY` as its
example. `CY` is now dispatched, so the example no longer belongs to the
category the test is about. The invariant is untouched and still holds:
`RXX`, `RYY`, `RZZ` and `RZX` at multiples of pi/2 are Clifford, are not
dispatched, and do throw. The test's example is corrected in the following
test release.

### Results

2646 tests across 246 suites, 2644 passed, one intentionally red as described
above and one skipped (23.6 s on GCC 13.3.0, 29.9 s on Clang 18.1.3; WSL,
`-march=native` on both).

## [1.1.24.2] - 2026-08-31

The release that closes the 1.1.24 line. The previous one shipped twenty-four
deliberately failing tests, and this turns all of them green by making the
library do what they assert.

Both defects were the same shape: a diagnostic that said something the library
itself contradicts elsewhere. `Validation::Fix` reported that no repair existed
for unitarity, at fourteen of the fifteen entry points that check it, while the
fifteenth repaired and shipped the projection. And the circuit builder stored a
matrix of any size without comment, while every builder beside it rejects a
malformed operand where it is handed over.

### Fixed

- **`Validation::Fix` repairs unitarity wherever it is asked to (#96).** The
  repair is the unitary polar factor, which the library has computed since the
  previous release; what was missing was the fourteen entry points reaching it.
  Each now measures, and under `Fix` on an operand outside tolerance projects a
  copy and applies that. The caller's matrix is untouched at every one of them,
  which is what a `const` reference has to mean.

  The cost objection that argued against this does not survive checking. A
  backend reads each instruction's policy once at its pre-flight and then
  applies every gate under `Ignore`, so those entry points are reachable with a
  live policy only from a direct call, and extending the repair costs nothing
  per gate per shot.

- **A repair reaching a `const` pre-flight had nowhere to run.**
  `validate_physical()` cannot repair, so an instruction that arrived without
  passing the repairing constructor, by import, by `compose`, or by being
  appended to the public instruction vector, was refused a correction that
  exists. `run()` now performs the repair into a copy of the circuit that only
  that run executes: the caller's circuit is never modified, no backend
  signature moved, and a circuit needing no repair allocates nothing. The same
  mechanism gate fusion already uses to execute something other than what it was
  given.

  This is one half of #87, which stays open. That issue is about when the policy
  is read at all, and its other half concerns a matrix synthesised after the
  pre-flight has walked the instruction list. Nothing synthesises one today, so
  nothing is unchecked; the boundary is now stated in the validation page rather
  than left to be inferred from call sites.

- **`QuantumCircuit::unitary` accepted a structurally invalid operand (#97).**
  It validated its qubit indices at once and then stored a matrix of any size,
  leaving an instruction that cannot be executed inside a public vector for
  anything reading the circuit to find. It now rejects the shape where the
  operand is handed over, as `permute` and the multi-control builders do, and
  the check runs before the physical one because measuring unitarity on a
  wrong-sized buffer reads past its end.

- **Two test files described their own passing tests as deliberately failing.**
  Both named issues fixed six days earlier, so a reader had no way to tell a
  known-red test from a stale sentence (#74, #75).

### Added

- **A one-time note when a repair does not persist.** An entry point that
  borrows its operand repairs a copy, so a caller looping over a bent matrix
  pays a projection every iteration with nothing to tell them why. The note
  fires from the borrowing paths and the per-run pre-flight, stays silent on the
  storing path where the cost is genuinely paid once, and names that path as the
  way to avoid the repeat. Delivery is once per accounting rather than once per
  process, so a caller who flushes to start fresh hears it again.

- **`QuantumCircuit::validated_physical()`**, the repairing pre-flight. Returns
  a repaired copy only when a repair actually ran, and nothing otherwise, so a
  backend can point at whichever circuit is live and execute through it.
  `validate_physical()` keeps its signature and its behaviour for callers who
  want to check without executing.

### Changed

- **The three per-file strict floating-point switches are removed.** They were a
  bisect tool for locating which translation unit needed IEEE semantics on the
  matrix-product-state path. That bisect ran, and the answer was none of them:
  the defect was in how discarded weight was counted rather than in the
  arithmetic. Three build configurations nobody exercises rot unnoticed, and
  recreating one against a file actually under suspicion is three lines.

### Results

2646 tests across 246 suites, 2645 passed and 1 skipped, none failed, on Clang
18.1.3 (28.9 s) and GCC 13.3.0 (23.6 s) under Ubuntu 24.04 at the documented
native build. The gap between the two is #72, still observed.

The skip is the large-register margin sweep, which needs about 17.2 GB at 30
qubits and is opt-in rather than absent.

Sixteen of the new tests cover what closing the two defects required rather than
the defects themselves, because a plausible implementation of each is wrong in a
way the twenty-four cannot see. That a borrowed operand comes back untouched.
That the matrix applied is the repaired one and not the original, which the
fixtures make visible by projecting to the identity, so an unrepaired
application scales an amplitude instead of leaving the register alone. That the
pre-flight carries its repair into what executes, rather than measuring it and
discarding it, which would leave a run using the bent matrix while reporting
success. And that the note fires from the paths where the repair evaporates and
not from the one where it sticks, which is the inverse of what placing it inside
the projection would have produced.


## [1.1.24.1] - 2026-08-31

The test wave for the Eigen seam, the unitary repair (#57) and the verified
statevector reconstruction (#93). It closes the four contract tests the previous
release shipped red, and it deliberately ships twenty-four more, because writing
them turned up two places where the library's own diagnostics say something that
is not true.

The seam brought its own problem with it. Routing every decomposition through
one strict translation unit fixed the library; the test binary was never fixed,
so its per-file floating-point flags governed nothing and any suite judging
Eigen from inside it was reading link order. That is repaired here, and the two
structural properties the seam rests on are now enforced by walking the tree
rather than by having been checked once.

### Tests

- **The decomposition seam's own contract.** Thin shapes, reconstruction,
  descending singular values, orthonormal factors, `V` returned as `V` rather
  than its adjoint, both backends agreeing on a spectrum, refusal on non-finite
  input, ascending eigenvalues, the spectrum-only path, and the reconstruction
  residual against the weight a truncation discarded. The storage-order
  parameter is asserted through reconstruction and never through the spectrum,
  because reading a square buffer in the wrong order yields the transpose and a
  transpose carries identical singular values; only the vectors differ. Every
  fixture is deliberately non-symmetric for the same reason, and the
  self-adjoint case is deliberately complex, since a real Hermitian matrix is
  its own transpose and cannot detect the flip at all.

- **The library's own dense storage, and the qudit matricisations that now
  cross it.** Column-major layout asserted against the buffer, since that is
  what lets a factor reach the backend without a transpose, plus both site
  tensor reshapes round-tripped over every index triple rather than at one
  value, on shapes whose three dimensions are all different. A conversion that
  touches only element access is exactly the kind that transposes an index and
  returns something wrong, finite and self-consistent.

- **The unitary repair (#57).** The projection lands inside tolerance; the
  distance to it equals the sum of squared deviations of the spectrum from one,
  which is what makes "nearest" an assertion rather than a description; a
  refused repair leaves the caller's buffer byte-identical rather than partly
  written; and repairing one instruction does not rewrite a sibling sharing the
  same copy-on-write buffer, which is a guarantee about instructions the caller
  never mentioned.

- **The truncation accounting, and the reconstruction path that now shares it
  (#93).** Weight the bond cap or the budget dropped, weight the rescue's floor
  rejected, and the distinction between them, over a fixture whose singular
  values are exact powers of two so every expected weight is exact. The
  statevector reconstruction is exercised at a cap it genuinely exceeds, which
  the existing coverage could not do: its only test routed a three-qubit gate
  whose bond dimension never approached the cap, so the truncating path was
  never entered.

- **Two structural rules, enforced by walking the tree.** No header names an
  Eigen type, and no translation unit outside the backend instantiates a
  decomposition. Both were established and then checked by hand once. The
  second is an allow-list rather than a search for a forbidden spelling,
  because the failure is a new instantiation somewhere nobody thought to look;
  a third case fails if an allow-list entry stops matching real code, so an
  exemption cannot outlive the thing it exempts.

- **The frozen reproducers, and a pin suite that measures one thing.** The two
  matrices behind the historical SVD failures (#44 and the degenerate
  divide-and-conquer case) are committed as exact literals
  and the pin suite is split: one half puts frozen literals to the pinned Eigen,
  where a failure is attributable to the dependency alone, and the other keeps
  the inputs this library builds, where a failure may belong to either side.
  The two answer different questions and used to share a name. A drift check
  compares the built block's spectrum against the frozen one, which is what
  freezing a reproducer buys.

- **Every remaining test that printed a number instead of judging it.** A
  full-pipeline period-finding diagnostic ended in an unconditional pass while
  computing, and discarding, the recovery count; it now derives the order and
  requires every peak to land on the lattice that order predicts. The qudit
  truncation probe asserted only that its amplitudes were finite, which is blind
  to the failure mode this library keeps meeting, since #91 retained a sixteenth
  of its overlap with every amplitude finite. Both backends are now asserted on
  the degenerate reference matrix rather than one being printed as
  documentation. And the margin sweeps record every point rather than the worst,
  so a capture carries the growth curve instead of one number from its end.

### Fixed

- **The test binary merged Eigen instantiations across translation units, so
  its per-file strict floating-point flags governed nothing.** Eigen is
  header-only, its instantiations carry vague linkage, and the linker keeps one
  definition per mangled name for the whole binary with compile flags no part of
  that name. Three sites in the shared diagnostic helpers now call the library's
  backend instead of instantiating their own, leaving one emitter in the tree.
  The build comment asserting the flag delivered IEEE semantics to Eigen is
  corrected; the neighbouring comment about a second pair is not, because those
  helpers contain no Eigen and that pair is a genuine two-model experiment.

- **Comments describing a floating-point quarantine that no longer exists.**
  Two files justified measuring a norm through a chain contraction on the
  grounds that the translation unit was compiled under strict floating point and
  the result was therefore target-independent. Those files took the
  project-wide flags in the previous release, so the claim was false and the
  conclusion drawn from it was the opposite of the truth. The real reason is
  that a matrix product state holds no flat amplitude array, so there is no sum
  to quarantine.

- **Header comments naming the previous SVD default.** Two in the qubit
  simulator called the divide-and-conquer backend a broken opt-in, one line
  above a field initialised to it, and an API page showed the same in a struct
  listing that its own prose contradicted two lines below.

### Deliberately failing

Twenty-four tests fail on purpose, identically on both compilers. They assert
behaviour the library does not have yet, and each is closed by a library change
already scoped.

- **Seventeen say `Validation::Fix` should repair unitarity wherever it is
  asked to.** The repair exists and ships: the nearest unitary in the Frobenius
  sense, obtained from one thin decomposition. Exactly one of the entry points
  that check unitarity applies it. The rest report that no repair is defined for
  a property that demonstrably has one, and narrowing that message is not
  available either, because the simulator entry points are public and reached
  with no circuit above them, so there is no earlier point at which the repair
  could have happened. This is #87 seen from the other side: the pre-flight that
  reads a policy once per run is `const` and so cannot repair either.

- **One says a circuit should reject a wrong-sized matrix when it is handed
  one.** Every neighbouring builder does: the permutation builder refuses a
  container whose size is wrong, whose images are out of range, or which is not
  a bijection, and the multi-control builders refuse a control equal to its
  target or an empty qubit list. The unitary builder validates its qubit indices
  the same way and then stores a structurally invalid matrix without comment,
  leaving it in a public vector for anything reading the circuit to find.

### Results

2631 tests across 243 suites, 2606 passed, 24 failed by design and 1 skipped,
on Clang 18.1.3 (31.4 s) and GCC 13.3.0 (23.0 s) under Ubuntu 24.04 at the
documented native build. Both compilers produced identical failure lists. The
gap between the two is #72, still observed.

The skip is the large-register margin sweep, which needs about 17.2 GB at 30
qubits and is opt-in rather than absent.

One measurement is worth recording, because it decided what a test could
assert. Fidelity against a dense reference after a long truncating gate path is
not comparable across builds: two runs at different bond caps diverge after the
first truncation and approximate different trajectories thereafter, so deep in
the truncated regime the value is codegen-dependent. Measured on both compilers
at matched flags, the two smallest caps differ by factors of 3 and 8, a middle
cap by 14 percent, the largest truncating cap by 0.33 percent, and the covering
cap not at all. Each build is internally deterministic over twenty runs, so the
spread is code generation rather than instability. The truncation tests
therefore assert integers, sign changes, a bound derived from the run's own
reported budget, and exactness where no truncation occurs.


## [1.1.24.0] - 2026-08-31

Eigen moves behind a seam, and that turns out to be a correctness change rather
than a tidying one.

Eigen is header-only, so its template instantiations carry vague linkage: every
translation unit that names a decomposition emits its own weak symbol, and the
linker keeps exactly one per binary, chosen by mangled name. Compile flags are
not part of that name. A per-file `-fno-fast-math` therefore governs which
variant a file EMITS and never which variant survives the link, so the strict
floating-point quarantine this project has carried on its SVD path was not
delivering what its own comment claimed.

Measured directly: the same frozen 8x8 matrix, the same Eigen, the same flag on
the calling translation unit. A standalone strict build returns
`1 1 1 1 0 0 0 0`. A standalone fast-math build returns one corrupted column of
U. Inside the test binary, with the calling unit flagged strict, the answer is
`1 1 nan 1 nan ...` summing to 3 against a Frobenius norm of 4: a third outcome
matching neither pure build, which is what per-symbol merging produces.

Routing every decomposition through one translation unit fixes it. That is now
verifiable rather than asserted: `nm` over all 67 objects in `lindblad_core`
reports a single emitter.

### Added

- **`detail::eigen_backend`**, the library's only Eigen decomposition site.
  `svd_thin` and `eigh` take raw buffers and a storage order, and the header
  names no Eigen type, so including it instantiates nothing. Compiled with
  strict floating-point unconditionally, because `JacobiSVD` guards its own
  entry with a finiteness check that `-ffast-math` folds to a constant and
  deletes, which Clang reports at that exact line.

- **`detail::svd_verify`**, holding the truncation ladder's reconstruction
  residual. Separated so it can be strict while the ladder around it is not: it
  subtracts two nearly identical matrices, and a residual computed too small
  admits precisely the factorisations the check exists to reject. It is
  deliberately not part of the Eigen backend, whose job is owning the
  dependency rather than owning everything that wants the same compile flag.

- **`detail::DenseMatrix` and `detail::RealVector`**, the library's own dense
  storage. Owning, column-major, with `m(row, col)` access. Storage and not a
  linear algebra library: no `operator*`, no `adjoint`, no `determinant`. Code
  needing those maps the buffer at the site that needs it, which keeps the
  choice of backend local instead of embedded in a type every caller holds.

- **Unitary repair (#57).** `Validation::Fix` now repairs unitarity by unitary
  polar projection: with `M = W S V-dagger` its thin SVD, the nearest unitary in
  the Frobenius sense is `W V-dagger`. The repair is verified rather than
  trusted, since its entire postcondition is that the output is unitary and the
  same residual that rejected the input measures exactly that. A projection
  landing outside the caller's tolerance raises rather than returning.
  `QuantumCircuit::unitary` applies it to the matrix it stores, so the
  projection runs once at construction rather than once per shot, and the
  caller's own matrix is untouched.

- **`SvdTruncation::floor_rejected_weight`**, so weight the Gram rescue's
  validity floor discarded is visible rather than absorbed.

### Changed

- **No header under `include/` names an Eigen type.** `SvdTruncation` and the
  qudit `MPSSiteTensor` accessors carry the library's own storage, so holding a
  factorisation or a site tensor no longer obliges a caller to have Eigen
  available. Element access is unchanged, which is why the conversion touched
  four binding lines in the qudit layer and none at all in the qubit simulator.

- **BDC is the MPS SVD default on both layers.** It is divide-and-conquer where
  Jacobi is cubic per sweep, so the gap widens with the block: measured through
  the truncation ladder, BDC costs about a fifth of Jacobi at 32x32 and a
  fiftieth at 128x128, which is a two-site theta at bond dimension 64. Below
  Eigen's divide-and-conquer threshold the choice is nominal, since BDCSVD
  delegates to the Jacobi kernel for blocks under 16x16. Both are accepted by
  the verify rung on the first attempt, on decaying and exactly degenerate
  spectra alike. Jacobi remains selectable and now emits a one-time note that
  it is the slower algorithm, replacing the warning that said it was the safe
  one.

- **Eigen is pinned to 5.0.0**, chosen on the accuracy of its self-adjoint
  eigensolver rather than on throughput, which was indistinguishable between
  candidates. On degenerate Hermitian input, which is what the Gram rescue
  factorises, its null-space tail lands at `2.086188e-16` against 3.4.1's
  `1.059506e-08`, the latter being the square root of an eigenvalue at machine
  epsilon and the signature of that route's squared condition number. 5.0.0 also
  removed the LGPL code the `EIGEN_MPL2_ONLY` macro existed to exclude, so that
  definition is gone: it selected nothing and reading it as a licence assurance
  would have been wrong.

- **The MPS translation units take the project-wide floating-point flags.** The
  quarantine they carried was addressing a symptom; with decompositions behind
  the seam and every result checked by the reconstruction residual, what remains
  in those files is contraction, environment and selection arithmetic. Three
  per-file diagnostic switches remain for locating a defect, never for shipping
  around one.

### Fixed

- **Truncation error counted weight that was never in the matrix.** Forming the
  Gram matrix squares the condition number, so a singular value that is exactly
  zero in the input returns at the scale of the square root of machine epsilon.
  The validity floor correctly refused to keep those, and their weight was then
  folded into the reported truncation error, so a bond that discarded nothing
  reported having lost something. Reported weight now covers only what the
  budget or the bond cap dropped.

- **`mps_from_sv` selected a rank from singular values it had not verified
  (#93).** A non-finite singular value made the running comparison false at
  every step, so the loop ran to rank one and returned finite tensors carrying
  no marker of what had happened. It now goes through the shared verified
  truncation like every other split. The reshape it performed was also
  unnecessary: the block is already the matrix the split needs.

- **Three eigendecompositions in `quantum_info` never checked whether they
  succeeded.** Fidelity, von Neumann entropy and concurrence read the solver's
  output without consulting its status, computing on whatever it left behind on
  failure. They now raise.

### Results

2549 tests across 233 suites, 2544 passed, 4 failed and 1 skipped, on Clang
18.1.3 (31.3 s) and GCC 13.3.0 (23.3 s) under Ubuntu 24.04 at the documented
native build. Both compilers produced the identical four failures, so nothing
here is compiler- or flag-dependent. The gap between the two is #72, still
observed.

The four are tests pinning contracts this release changes, and they fail loudly
rather than quietly. `R1131Mps.DefaultSvdMethodIsJacobi` asserts the previous
MPS default. `R1131Mps.BdcSelectionEmitsBrokenWarning` and
`R1131Qudit.MpsBdcSelectionWarns` search the warning text for a string no longer
emitted, since the backend they warned about is now the default and the warning
describes the other one. `R1211SvCircuitIngress.PolicyMatrixAtIngress` asserts
that `Validation::Fix` refuses to repair unitarity, which it no longer does.
Each is updated in the test release that follows, where its assertions can move
together with the contract it describes.

The single skip is `V11231NormalizationMargin.TheResidualAtLargeRegisterSizes`,
which needs `LINDBLAD_BIG_MARGIN_SWEEP=1` and about 17.2 GB, and skips
identically in the preceding release's captures.

`docs/Benchmarks.md` is generated from a comparison run that predates the
backend change, so its matrix-product-state figures describe Jacobi. They are
regenerated when that comparison is next run.

BREAKING CHANGE: the MPS SVD default changes from Jacobi to BDC on both the
qubit and qudit layers, which shifts truncation values. A state truncated under
one backend differs in its last digits from the same state truncated under the
other; on the qudit truncation probe the fidelity against a dense reference
moves from 0.375912208714 to 0.413741050310. Select `SVDMethod::Jacobi`
explicitly to retain the previous numerics.

BREAKING CHANGE: `state_fidelity`, `entropy` and `concurrence` now raise
`std::runtime_error` when the underlying eigendecomposition fails, where they
previously returned a value computed from unchecked solver output.

## [1.1.23.1] - 2026-08-29

The test wave for the normalization repair and the shared truncation ladder
(#56, #91). It closes the 19 deliberately failing tests the previous release
shipped, and it answers the two tolerance questions that release left open by
measuring them rather than reasoning about them.

Both answers came back the same way: the tolerance stands, with more room than
the design expected.

### Tests

- **The normalization policy surface, on every state class.** All four policies
  are now exercised on all six of Statevector, DensityMatrix, MPSState,
  QuditStatevector, QuditDensityMatrix and QuditMPS: Throw as the default, Warn
  reporting without repairing, Fix repairing, Ignore measuring nothing, and all
  four being indistinguishable on a state that is already normalized. Also
  covered: `normalize()` refusing a zero or non-finite state rather than
  returning it unchanged, the predicate answering without repairing and
  honouring a custom tolerance, both `set_amplitudes` overloads, and the
  guarantee that a refused hand-over leaves the object holding exactly what it
  held before.

- **The residual sums.** `is_normalizable` at its boundaries, both
  `state_norm_sq` overloads against each other, `density_trace_real` ignoring
  what it should, and the balanced-tree summation. The summation test does not
  assert that a tree is more accurate; it builds a vector on which a single
  running total provably loses every small term, computes that naive total in
  the test itself to show it does, then shows the library recovers 99.8% of what
  the total dropped. Every term is a power of two, so the exact answer is known
  and no tolerance enters a test about accuracy.

- **The truncation ladder, driven directly.** The shared entry point takes a raw
  block, so its selection stage can now be handed a crafted matrix instead of
  being reached only through a bond split that happens to misbehave. Covered:
  the discarded-weight budget, the bond-dimension cap, the zero-block rescue,
  descending order of what is kept, rank deficiency, exact degeneracy, both
  storage orders, both backends, and the refusal to return a tensor when no
  finite spectrum can be produced. This gives the in-house SVD work (#58) a
  place to prove a replacement behaves the same.

- **Two rules, enforced by walking the tree rather than trusting habit.** The
  library uses absolute tolerances only, so a scan now fails if a relative one
  is introduced anywhere. Matching splits identifiers into words rather than
  searching for substrings, because `kClusterTol` and `kOrderTol` are ordinary
  absolute tolerances whose spelling ends in the letters being hunted. A second
  scan pins which public signatures still declare a tolerance default by hand
  instead of taking the shared constant.

- **Measured, and both results are better than the bounds that motivated the
  work.** The normalization residual is flat at one unit in the last place
  across the entire practical range, 2.2e-16 at 12 qubits through 2.2e-16 at 30,
  against a bound that predicted 3e-14 at the top end and against a tolerance of
  1e-12. A single running total was projected to reach 7.3e-12 there, which
  would have put a correct state outside the tolerance. Density-matrix validity
  on matrices that have evolved through noisy circuits, rather than been handed
  over, reaches 1.4e-14 on the trace and 1.4e-16 on Hermiticity. The worst
  residual anywhere in the suite is 3.7e-14, from a 768-gate composition.

### Fixed

- **Measured margins were recorded in a form nobody could read.** Every margin
  went through a conversion that renders a double with six decimal places, so
  every residual below 1e-6, which is all of them, was stored as `0.000000`; and
  it was stored only into a report that an ordinary test run does not produce.
  Margins now go through the formatter built for residuals and are printed as
  well as recorded, so a captured run carries its own numbers and a later
  decision about tightening a tolerance can be reviewed without repeating the
  run.

- **The margins suite repeated the framework tolerance by hand** instead of
  taking it from the constant the library judges by, so the suite could have
  gone on measuring against a number the library had stopped using.

- **Four test comments described the broken-backend warning as latching once per
  process.** It latches once per layer, which is why the qubit and qudit tests
  can each see their own. One of the four then contradicted itself, stating that
  exactly one test could ever observe the text and naming two.

### Results

2548 tests across 233 suites, all passed, on Clang 18.1.3 and GCC 13.3.0 under
Ubuntu 24.04, each at the documented native build (28.5 s and 21.4 s). The gap
between the two compilers is #72, still observed.

Of the margins recorded, 32 of 40 are bit-identical across the two compilers.
The eight that differ are exactly those whose measured input is itself the
product of a long chain of library arithmetic, where the two compilers reassociate
differently; every value whose input is an exact matrix or is built inside the
test agrees exactly, including all of the normalization figures. The measurement
is compiler-invariant, and only the thing being measured moves.

One further test is defined and skipped unless requested. The large-register
sweep needs about 17.2 GB at 30 qubits, which is more than a shared runner has,
so it is opt-in rather than absent. It was run separately for this release and
its results are reported above.

## [1.1.23.0] - 2026-08-29

Two pieces of work that turned out to belong together. A qudit simulation could
return amplitudes that were finite, plausible and wrong with nothing reported,
and fixing it meant giving both matrix-product-state layers one shared guarantee
instead of two that had quietly drifted apart. Separately, `Validation::Fix`
gains its first real repair: a state handed to the library unnormalized can now
be corrected rather than only refused.

This release ships 19 deliberately failing tests. They are the price of
`set_amplitudes` refusing an unnormalized state by default, and Results says
exactly what they are.

### Version scheme

Release labels now carry the four-component form alone, `1.1.23.0`, for parity
with the CMake project version. The dual `R.X.Y.Z/1.X.Y.Z` form existed so the
change was readable from either side, and it ran through the 1.1.22 line as
planned; the `R.` prefix appears in no label from here on.

The git tags are the part worth knowing about. Every tag before this one carries
the prefix, so `1.1.23.0` is the first in the repository's history without it,
and anything selecting tags by pattern has to accept both shapes to span the
boundary. The README badge, `CITATION.cff` and the version printed at the end of
a test run all carry the same four components.

### Fixed

- **The qudit MPS could discard most of a state and report nothing (#91).** On
  the failing case the simulated state retained one sixteenth of its overlap
  with the reference: 0.0625 where 1 is correct. Every amplitude stayed finite,
  so no guard fired and nothing was raised. A caller got a wrong answer with no
  signal that anything had happened.

  The cause was that the qudit truncation trusted the singular values it was
  handed, at four separate sites. The qubit layer stopped doing that when the
  same class of defect was found there, and the qudit layer was never migrated.

  The fix has two halves, and the first is not the obvious one. Under
  `-ffast-math` the corruption reaches the KEPT singular channels as
  finite-but-wrong data, which no truncation-side check can detect, so
  `qudit_mps.cpp` joins the strict floating-point quarantine the qubit
  translation unit has carried for precisely this reason. That alone turns the
  affected leg green, and it is still not sufficient: it removes the condition
  that makes the corruption invisible without adding the check. So the select,
  verify, fall back and throw ladder now runs on every qudit bond split as well.

  That ladder is no longer duplicated. It lives in `src/svd_truncate.cpp`, which
  both layers call, so the guarantee cannot diverge again and the strict
  floating-point requirement travels with the code rather than depending on
  which file included it. It also gives the in-house SVD work (#58) a seam to
  plug into, and makes the ladder reachable for tests that want to drive its
  fallback and throw rungs directly.

  Closes #91.

- **Three of the four `normalize()` implementations returned silently.** Asking
  to normalize a zero state left the qudit statevector, qudit density matrix and
  qudit MPS unchanged, reporting nothing at all; only the qubit statevector
  refused. A non-finite state slipped past all four, because a NaN norm compares
  false against any threshold, and each then divided by NaN and produced an
  all-NaN state in silence. All four now refuse, through one shared
  normalizability test.

### Added

- **`Validation::Fix` repairs state normalization (#56).** Normalization becomes
  a physical-validity property like unitarity and trace preservation, measured
  as two residuals: a state's norm and a density matrix's trace. Under `Fix` the
  object is divided by what it actually sums to and the call continues. Under
  `Throw`, the default, it is refused with the residual and tolerance named.
  `Warn` reports and proceeds unchanged; `Ignore` measures nothing.

  `Fix` refuses the two objects it cannot repair. A zero state offers no
  direction to normalize toward, and a non-finite one has a NaN norm, so
  dividing by either manufactures garbage instead of recovering a state.

  All six state classes carry `is_normalized(atol)`, a predicate that answers
  without repairing or throwing, and `check_normalized(validation)`, which
  applies a policy to a state already held. `Statevector::set_amplitudes` takes
  a `ValidationOptions` and defaults to `Throw`.

  The check fires where a caller HANDS A STATE OVER, and deliberately not after
  every gate. A supplied matrix is unitary or it is not and never changes, while
  a state's norm drifts as gates are applied, so a per-gate check would
  eventually reject states that nothing is wrong with, at a full sweep each
  time. Qiskit, Cirq and PennyLane all validate at state preparation and none of
  them checks per gate. The library's own outputs are exempt for the same
  reason: the final-state copy inside the statevector simulator opts out,
  because those amplitudes carry the circuit's accumulated rounding and are not
  a claim by anyone.

  Closes #56.

- **`DensityMatrix::normalize()`, `MPSState::norm_sq()` and
  `MPSState::normalize()`**, none of which existed. The MPS norm is a
  transfer-matrix contraction along the chain, since there is no flat amplitude
  array to sweep.

- **Both MPS layers report which rung of the truncation ladder ran.**
  `svd_call_count()`, `gram_fallback_count()` and `max_verify_residual_excess()`
  were available on the qubit layer only. A rescued bond and a clean one produce
  equally valid tensors, so without these a state that took the primary path
  throughout is indistinguishable from one rescued on every bond.

- **Release automation.** Pushing a version tag publishes a GitHub Release whose
  body is that version's section of this file, so the two cannot disagree and
  nobody retypes anything. It verifies the tag against the version in the tree
  first and refuses on a mismatch. Part of #62.

- **A clang-tidy gate**, manual dispatch like the rest of CI, with a `diff`
  scope that holds changed lines and a `full` scope that reports on the tree
  without failing. Part of #62.

- **`docs/api/hw-info.md` and `docs/api/dag.md`**, for two public headers that
  had no page.

### Changed

- **`DensityMatrix::is_valid` now judges at the framework tolerance**, joining
  `Operator::is_unitary` and `KrausChannel::is_valid`. It was the last
  physical-validity predicate still at the looser legacy value. That tolerance
  now has a name, `DEFAULT_PHYSICAL_ATOL`, which both the checks and the
  predicates over the same properties derive from, so asking whether something
  is valid and letting a policy judge it agree by construction.

- **Normalization residuals sum as a balanced tree.** This is the first
  physical-validity check whose residual comes from a long sum: the others
  reduce over a handful of matrix entries, while a state's norm reduces over
  every amplitude, all positive, so nothing cancels and dropped low bits accrue.
  A single running total drifts far enough at large register sizes to reject a
  correct state against an absolute tolerance. Tree order costs no extra
  arithmetic and does not depend on thread count or vector width, so the verdict
  is the same on every machine.

- **`docs/MasterDocumentation.md` is now the single source for how anything
  under `docs/` is written**, covering the tree layout, the required sections
  per page type, the API section order and the formatting rules. It is public,
  so a contributor can read the rules they are held to.

### Results

2441 tests across 224 suites, 2422 passed and 19 failed, on Clang 18.1.3 and
GCC 13.3.0 under Ubuntu 24.04, each at the documented native build (30.7 s and
21.3 s). The gap between the two compilers is #72, still observed.

The 19 failures are intentional and are the same 19 on both compilers, verified
name by name. Each is a test handing `set_amplitudes` a deliberately
unnormalized state, which now refuses by default: either a vector built to
exercise index and stride arithmetic rather than physics, or one normalized on
the line immediately after, which is what `Validation::Fix` now does in one
call. Every reported residual lies between 0.07 and 1127.56, which is eleven to
fifteen orders of magnitude above the tolerance, so none is a correct state
rejected by too tight a bound. Each throws in the test body before any library
computation runs, and no numerical mismatch, crash or failed assertion on a
computed value appears in either run. The test-only release that follows adds
the explicit opt-out at each of the 13 call sites involved.

## [R.1.22.2/1.1.22.2] - 2026-08-29

R.1.22.1 shipped six tests red on purpose, pinning two defects it had found.
This patch turns all six green, and closes a third defect that only became
visible while fixing the second.

### Fixed

- **A physical-validity policy is now read where the matrix is used (#86).**
  One rule holds across every backend: the policy is judged once in the `run()`
  pre-flight, and every kernel call below it applies the matrix under `Ignore`.
  The density-matrix gate loop at every width, and the MPS fallback at three or
  more qubits, were re-judging under a default `Throw`, so a `UNITARY` added
  under `Validation::Ignore` or `Validation::Warn` was accepted when it entered
  the circuit and then refused when the circuit ran. Nothing computed a wrong
  number; a circuit the library accepted simply could not run, under a setting
  whose only purpose is to permit it.

  The statevector backend already worked this way and is deliberately unchanged.
  Its per-instruction entry point is public, so a caller stepping a circuit by
  hand has had no pre-flight above them and must keep their own policy. The rule
  is about the route rather than the backend: a primitive reached directly
  applies the policy it was given, and `run()` passes `Ignore` into those same
  entry points.

  Thirty further call sites now pass `Ignore` explicitly. Each applies an
  operator this library builds rather than receives, the reset Kraus pair and
  the factors in the MPS CCX, CCZ, CSWAP and RCCX decompositions, so each was
  paying a unitarity check per gate per shot on a matrix that cannot change.

  Closes #86.

- **An optimisation pass no longer decides whether a program runs.**
  ConsolidateBlocks recovered a `UNITARY`'s 4x4 by pushing four basis states
  through the gate kernel, which dragged in a unitarity check the caller may
  have opted out of. It now reads `Instruction::matrix`, which already holds
  those sixteen numbers in the same row-major layout. That is cheaper, it
  removes the check as a side effect rather than suppressing it, and a pass that
  cannot factor an operand hands it back instead of refusing to run.

- **A conditional two-qubit `UNITARY` lowers (#89).** The lowering stopped
  borrowing the 4x4 extraction whose guard declines conditional instructions.
  That guard is correct for its other caller, where folding a conditional gate
  into a block of unconditional ones would change the circuit, and meaningless
  for export. Closes #89.

- **Neither QASM exporter wrote a classical condition, for any gate type.**
  Found while closing #89, and much wider than it. `to_qasm2()` and `to_qasm3()`
  emitted no `if` at all: every mention of the condition inside them copied the
  field onto a lowered instruction, and the emit loops then wrote gates without
  it. So a conditional `x`, `cx` or `u` exported with its condition gone, no
  error, no comment, for the life of both exporters. The parsers were never the
  problem, and QASM 3 reads the form its exporter now writes, so text into a
  circuit carried the condition while a circuit into text dropped it.

  No test caught it because the two features were never crossed. Sixteen test
  files build conditional circuits and two of those also export; no single test
  did both.

- **#83 is closed here, having been fixed in R.1.22.1.** Both transcribed
  `pi/2` literals took `PI_2` in that release, and the tree-wide scan for
  transcribed constants shipped with it and passes. The issue stayed open at
  that cut by oversight, not because anything was outstanding. Closes #83.

### Added

- **`QasmExportOptions::condition_export`**, taking `ConditionExport` with
  `FormatDefault`, `Always` and `Never`, mirroring `unitary_lowering`.
  `FormatDefault` states what each format can represent rather than an absence
  of choice: QASM 3 emits, QASM 2 refuses.

  The asymmetry is in the two `if` forms. QASM 3 names one bit and takes a
  block, so an instruction's text goes inside it and the round trip is exact.
  OpenQASM 2.0 compares a WHOLE classical register to an integer and takes a
  single quantum operation, so a single-bit condition has an exact spelling
  there only when the register is that one bit. Under `Always` a QASM 2 export
  takes that exact spelling where it exists, and otherwise emits the instruction
  unconditioned, warns through the diagnostic handler, and records the loss in
  the text as a `// dropped condition: c[k] == v` comment. An instruction that
  lowered into several gates gets one `if` per emitted statement, which is
  equivalent because none of those gates writes a classical bit.

- **A source scan asserting that no internal kernel call omits its validation
  policy.** The defect behind #86 survived two releases because the parameter
  carrying the policy is defaulted, so omitting it is not a compile error and
  the compiler could point at none of the sites needing a decision. The scan
  counts arguments at every call to a kernel entry point that takes a
  `ValidationOptions`, which is robust to how a correct site spells its
  argument. The qudit primitives are out of scope until #88 gives their callers
  a policy to forward.

- **A conditional-export test suite**, crossing a conditional circuit with an
  export in every test, which is the crossing the older suites could not make.

### Changed

- `docs/api/validation.md` states the read-once rule as one rule across every
  backend, and states the half that decides the statevector case: a primitive
  reached directly has had no pre-flight, so it applies the caller's policy as
  given.
- `docs/api/qasm.md` documents `condition_export` in the options list and in
  both export sections, and records that a QASM 2 round trip of a conditional
  circuit does not close, because `from_qasm2()` does not read the `if` form
  `to_qasm2()` can now emit. `to_qasm3()` and `to_json()` both carry it.

### Results

2441 tests across 224 suites, all passed, on Clang 18.1.3 and GCC 13.3.0 under
Ubuntu 24.04, each at the documented native build (33.1 s and 21.1 s). The gap
between the two compilers is #72, still observed.

## [R.1.22.1/1.1.22.1] - 2026-08-27

The test release for R.1.22.0, which rewrote the two-qubit KAK decomposition and
built an exact QASM export on top of it. That was a great deal of new
floating-point work in a hot path, so this wave is deliberately broad: seeded
sweeps over two different operand distributions, exact emitted angles derived
from `constants.hpp` rather than read off a run, and determinism and idempotence
properties that no operand-by-operand test can state.

It found two defects, neither of them in the R.1.22.0 work. Both are pinned by
tests that ship red on purpose, and both are scheduled for the next patch.

The first is that a physical-validity policy is not read where the matrix is
used. `Instruction` carries a `ValidationOptions`, and it survives every route
that carries it: copy, compose, repeat, inverse, `control()`, and the DAG and
JSON round trips. But three of the four places that apply a matrix never consult
it, so a `UNITARY` added under `Validation::Ignore`, under `Validation::Warn`, or
under a deliberately loosened tolerance is accepted when it enters the circuit
and then rejected when the circuit is transpiled at optimisation level 3, run on
the density-matrix backend at any width, or run on the MPS backend at three or
more qubits. Nothing is computed incorrectly; a circuit the library accepted
simply cannot run, under a setting whose only purpose is to permit it.

The second is that the two-qubit lowering cannot accept an operand carrying a
classical condition, because the routine it borrows to extract a 4x4 declines
conditional instructions. That guard is correct for its other caller, where
folding a conditional gate into a block of unconditional ones would be wrong,
but it has no meaning for export. The lowering documents that it carries the
condition onto every instruction it emits, and the code doing so is unreachable.
The caller then reports the refusal as a numerical failure, which sends a reader
looking for a problem in their matrix that is not there.

### Version scheme

Release labels now carry both forms, as `R.1.22.1/1.1.22.1`. The four components
are Major A, Major B, Minor and Patch, which is what the CMake project version
has always held; the `R.` label was the same number with the leading component
dropped. Both forms appear through the R.1.23 line, after which the `R.` prefix
is dropped, for parity with the CMake project version. Git tags never carry the
slash.

### Added

- `benchmarks/bench_validation_cost.cpp` measures the per-call unitarity check
  against the gate application across gate width and register size. The check is
  cubic in the matrix dimension and so depends on the gate width alone, while the
  application scales with the register size, which means whether the check is
  negligible depends entirely on where a call sits. Measured: 34 ns against
  roughly 17 ms for a 2-qubit operand on a 20-qubit register, and 24.3 ms against
  12.1 us for a full-width 8-qubit operand, where the check costs 2016 times the
  work it guards.

### Changed

- `docs/api/qasm.md` now states the QASM 2 global-phase warning contract
  precisely. The warning is raised once per `UNITARY` operand whose phase is
  dropped, not once per gate the lowering emits, because the loss is a property
  of the operand and counting per emitted gate would tie the count to how many
  gates the decomposition happened to produce. Delivery is documented separately,
  since the diagnostic handler deduplicates on message text and a caller counting
  warnings therefore sees deliveries rather than emissions.

### Fixed

- The two transcribed `pi/2` literals in `tests/test_r1122_fill_frontends.cpp`
  and `tests/test_r1122_fill_transpiler.cpp` now use `PI_2` (#83).

### Tests

- `tests/test_r1214_kak_diagnostic.cpp` grew from 9 tests to 22. Two seeded
  sweeps of 200 operands each: Haar on U(4) by QR of a complex Ginibre matrix,
  and uniform in the Weyl coordinates, which Haar is not. Haar measure
  concentrates away from the chamber boundary, which is exactly where the
  square-root branch selection and the chamber folding are most delicate, so a
  Haar sweep alone under-samples the region the decomposition finds hardest.
  Both sweeps generate their operands from raw `mt19937_64` output rather than
  from the standard distribution templates, which are implementation-defined and
  would produce different operands on different standard libraries; the operands
  are therefore bit-identical on every leg, so a leg that disagrees is
  disagreeing about the decomposition rather than about its input.
- Also there: seven chamber-boundary points including the iSWAP and SWAP corners
  and coordinates just inside and just outside the boundary; an operand whose
  determinant is not 1, for the SU(4) normalisation; determinism and idempotence
  compared on a fingerprint that includes parameters at full precision, since a
  tie broken by iteration order moves the angles while leaving the gate sequence
  identical; the count guard over every entangler at block lengths 1 through 8;
  and `transpile()` at level 3 asserting both that semantics survive and that the
  two-qubit count never rises, which is the contract `docs/api/transpiler.md`
  states and which nothing previously checked.
- `EmittedInteractionAnglesAreExact` pins the emitted angles rather than only
  counting them. CX, CZ, iSWAP and SWAP all sit at the same Weyl coordinate on
  each of their non-zero axes, so every emitted rotation must carry exactly twice
  that value, derived from `constants.hpp`. An angle read off a run and pasted
  back would pin whatever that build produced, which is the failure mode an
  earlier release spent a patch on.
- `tests/test_r1221_qasm_unitary.cpp` is new, 20 tests. QASM 3 round trips at
  both widths, `gphase` present exactly when the operand carries a phase, three
  or more qubits refusing without naming an option that could not have helped,
  and a circuit holding no `UNITARY` proved unaffected by every setting. For
  QASM 2, all six door behaviours asserted at width 1 and width 2 from one table,
  since the point of the R.1.22.0 change is that width stopped mattering, plus a
  re-parse of the emitted text through `from_qasm2`. Exporting text that nothing
  can read back is precisely the failure the previous release fixed.
- `tests/test_r1221_policy_at_point_of_use.cpp` is new, 6 tests, and covers the
  half of the validation contract nothing asked about: whether a policy is obeyed
  where the matrix is used, rather than whether it survives being carried there.
- `tests/test_r1221_constants_rule.cpp` is new. It walks the tracked sources,
  masks comments, string literals, raw strings and character literals, and flags
  any float literal of eight or more significant digits matching a value in
  `constants.hpp`, reporting file, line and which constant. Masking rather than
  exempting files by name is what lets QASM source text containing a truncated
  angle pass legitimately, since there the literal is the input being parsed
  rather than an expected value. It passes across the whole tree (#83).
- The four QASM 2 export tests that R.1.22.0 left red are updated. Each keeps its
  original question and now asks it through the export door. The bug they came
  from argued that a dropped global phase must not be invisible; that still holds
  and is still the assertion, but the drop now requires consent first, and the
  comment recording it is what that consent buys rather than the whole answer.

### Results

2431 tests across 222 suites, 2425 passed and 6 failed, on Clang 18.1.3 and
GCC 13.3.0 under Ubuntu 24.04, each at the documented native build (29.9 s and
22.3 s) and at the pinned baseline (30.0 s and 23.1 s). All four legs produced
byte-identical failure sets, so nothing in this release is compiler- or
flag-dependent.

The six failures are the pins described above: five on the validation policy not
being read at the point of use, and one on the two-qubit lowering refusing a
conditional operand. Both are scheduled for the next patch, where a single change
addresses them together.

## [R.1.22.0] - 2026-08-26

Issue #78 reported that the KAK decomposition inside `ConsolidateBlocks` failed
on degenerate Weyl coordinates. A structural diagnostic showed the scope was
wider: the pass had never consolidated an entangling block at all, on any
operand. Correctness was never affected, because a verification net discards a
failed factorisation and keeps the original instructions, so the pass simply did
nothing and said nothing about doing nothing.

Fixing it made an exact two-qubit QASM export possible for the first time, which
is the rest of this release.

### Fixed

- **`ConsolidateBlocks` never consolidated an entangling block (#78).** Four
  independent defects in `kak_decompose`, any one of which alone made the
  verification net reject the result: Schur vectors were used as Takagi vectors,
  which is valid only when the magic-basis Gram matrix has distinct eigenvalues;
  an in-place sort of the eigenvalue phases destroyed their pairing with the
  eigenvectors; the local factor and its transpose were used the wrong way
  round; and the Weyl-chamber permutation was found but never applied to the
  eigenvector columns. The decomposition now factors the Gram matrix by
  simultaneous real diagonalisation of its real and imaginary parts, which needs
  no distinctness assumption, and selects the square-root branch and column
  order by a single scalar condition on the phase sum. Verified against every
  two-qubit entangler, a generic unitary, and Haar-random operands.
- **`to_qasm3()` dropped a multi-qubit unitary (#79).** Anything wider than one
  qubit fell through to the generic emission path, which wrote a call to a gate
  the file never defined and stored the matrix nowhere. The output was not valid
  OpenQASM 3, since it referenced an undeclared identifier. A two-qubit unitary
  is now lowered exactly, and three or more qubits are refused with a message
  that says no exact lowering exists rather than implying an option would help.
- **`from_qasm3()` could not read the `gphase` that `to_qasm3()` emits (#84).**
  The exporter has emitted `gphase` for global phase since that was added, and
  the parser rejected it as an unknown gate, so QASM 3 never round-tripped a
  circuit carrying a global phase. Uncontrolled `gphase` is now accepted and
  discarded, since circuits here are defined up to global phase. Under `ctrl @`
  it is not discarded: the phase then applies only on the all-controls-one
  branch, making it an observable relative phase, and it is emitted as `MCP`.

### Added

- **Weyl chamber reduction.** A correct decomposition is not automatically a
  minimal one, and an equivalent point outside the canonical chamber costs an
  extra interaction rotation. The coordinates are now reduced by shift, negate
  and swap moves that are absorbed entirely into the local factors, so iSWAP
  costs two rotations rather than three.
- **A two-qubit gate-count guard in `ConsolidateBlocks`.** The pass keeps a
  decomposition only when it lowers the two-qubit count, with total count as a
  tie-break. This sits beside the existing verification net rather than
  replacing it: the net decides whether a factorisation is valid, the guard
  whether it is worth keeping. Two-qubit count is the metric because the
  single-qubit count measured at this point is not the count that survives the
  cleanup sweep that follows.
- **`QasmExportOptions::unitary_lowering`** and
  **`QasmExportOptions::accept_global_phase_loss`**, plus a defaulted options
  parameter on `to_qasm3()`. `UnitaryLowering::FormatDefault` states that each
  format does what its capabilities allow: QASM 2 refuses, QASM 3 lowers, since
  `gphase` makes the same decomposition exact there. `Always` and `Never`
  override both formats in the same direction.

### Changed

- **BREAKING: `to_qasm2()` now refuses a `UNITARY` at every width by default.**
  It previously lowered a one-qubit unitary and recorded any dropped global
  phase in a comment. Lowering restructures a circuit into gates the caller
  never wrote, and it cannot carry a global phase, and those are two different
  things to agree to. `unitary_lowering` governs the first,
  `accept_global_phase_loss` the second, so a caller can permit restructuring
  while still refusing to lose information: an operand already in SU(2) lowers
  exactly and no loss arises. Where loss is accepted, the export warns once per
  lowered instruction through the diagnostic handler and records the dropped
  angle in the emitted text.

### Results

2382 tests across 214 suites, 2376 passed and 6 failed, on Clang 18.1.3
(30.1 s) and GCC 13.3.0 (19.1 s) under Ubuntu 24.04. Both compilers produced
the identical six failures, so nothing here is compiler- or flag-dependent.

The six are the QASM 2 export tests that pin the previous contract, and they
fail loudly rather than quietly: `BugRegression.B7_ToQasm2UnitaryNotComment`,
`BugRegression.B7_ToQasm2UnitaryRoundTrip`,
`BugRegression.B10_ToQasm2EmitsGlobalPhaseCommentForNonSU2`,
`BugRegression.B10_ToQasm2NoCommentForSU2Gate`,
`R1211SerialisationLoss.QasmSingleQubitUnitaryRoundTripsFaithfully` and
`R1212QasmUnitary.OneQubitUnitariesAreUnaffected`. Each now meets the door
described above. They are updated in the test release that follows this one,
where their assertions can move together with the contract they describe.

Two further findings from this work are filed and not addressed here: #82, that
`ConsolidateBlocks` chooses its decomposition before the target basis is known,
so a three-rotation result becomes six CX after translation where the algorithm
guarantees at most three; and #83, on constants that are transcribed rather than
taken from the constants header.

## [R.1.21.3] - 2026-08-26

The first CI dispatch carrying the R.1.21.1 validation suites came back red on
two legs, and the cause was not the one it looked like. A physical-validity
residual returned a different number depending on the `-march` the library was
built with. The measurement was wrong, not the test.

### Fixed

- **A Class C residual depended on the compiler flags it was built with.** The
  three physical-validity residuals evaluate `U†U - I` and its channel
  equivalents, which are near-cancellations, and that is the shape a permissive
  floating-point model perturbs hardest. Under the project-wide `-ffast-math`
  the same Hadamard measured `1.2386923780787705e-16` at `-march=native`
  against `2.2204460492503131e-16` at the pinned `x86-64-v3` baseline. The
  second is the IEEE value; the first is not a value any faithful evaluation
  order produces.

  This is a measurement, and the number it produces is not incidental: it is
  compared against the caller's `atol` and printed in the failure message so a
  caller can choose a tolerance from it. An operand sitting near that tolerance
  could therefore be accepted on one build and rejected on another, for no
  reason but codegen.

  `unitarity_deviation`, `kraus_tp_deviation` and `superop_tp_deviation` now
  live in `src/validate_physical.cpp`, compiled `-fno-fast-math`. The policy
  dispatch, message formatting and check entry points stay inline in the header
  under the project-wide flags: only the arithmetic is quarantined. Same
  reasoning as the existing `mps_sim.cpp` and NLopt quarantines, one level
  down. The check already costs a fraction of a percent of the kernel it
  guards, so buying reproducibility here is cheap.

- **The test suite's own reference residual had the same defect.** It is now
  defined in a translation unit compiled `-fno-fast-math`. A reference exists to
  be an oracle, and one evaluated under a permissive model is not one. Only the
  reference is quarantined, not the tests that call it, so the library's own
  codegen remains what those tests exercise.

### Changed

- **CI builds the configuration the project documents.** All three configure
  sites move to `LINDBLAD_MARCH_NATIVE=ON`, matching the README build line
  rather than a pinned baseline no user is told to use. The cost is accepted
  deliberately and recorded in the workflow: hosted runners span hardware
  generations, so the ISA now varies with the machine a job lands on, and a
  one-test numerical difference between runs should be read against that before
  being read as a regression.

  Worth stating plainly, because the reverse is the tempting conclusion: the
  divergence between CI and the documented build is what exposed the defect
  above. Two configurations disagreed, and only because they disagreed did
  anyone look. Whether to keep a second configuration deliberately is filed as
  an open question rather than settled here.

### Tests

Six tests in a new suite pin all three residuals to exact IEEE values.

They compare against DERIVED QUANTITIES rather than against a second
implementation, and that distinction is the whole point. R.1.21.1 already
compared the library's upper-triangle walk against a full-walk reference, and
that test PASSED at `-march=native` while both sides were wrong in the same
way. Two implementations agreeing proves only that they agree; it cannot detect
a transformation applied to both. Every expected value in the new suite is an
exact multiple of the double epsilon, folded from `std::numeric_limits` and the
project's own `INV_SQRT2`, so no expectation was transcribed from an observed
run. A recorded output would have pinned whatever the build happened to
produce, which is precisely the failure being fixed.

The suite also pins the consequence rather than only the numbers: a verdict at
the tolerance boundary must land the same way on every build.

### Results

2382 tests across 214 suites, all passed, on four legs: Clang 18.1.3 and
GCC 13.3.0, each at `-march=native` and at the pinned `x86-64-v3` baseline.
All four are recorded because the defect this release fixes was invisible to
any single one of them.

## [R.1.21.2] - 2026-08-25

The five defects R.1.21.1 filed are fixed and its fifteen deliberately red tests
are green. Fixing them turned up two more, and those are filed rather than
patched in, because one of them is a numerics problem with no small answer.

Two of the fixes changed a contract rather than a line of arithmetic, and both
are worth reading before upgrading: a multi-qubit custom unitary is now refused
by `to_qasm2()` instead of being exported, and an empty Kraus set is now
rejected under every validation policy including `Ignore`.

### Fixed

- **A non-finite matrix entry was detected only in the final column** (#73). All
  three physical-validity residuals tracked their worst entry with a comparison
  written to treat a NaN as a failure. That spelling is correct for a single
  comparison against a fixed tolerance and wrong for a running maximum: once the
  accumulator holds a NaN, every later comparison against it is false as well,
  so the next finite entry overwrites it. Only the last index pair visited
  survived, and that pair is always the final diagonal one. A single-qubit
  matrix carrying a NaN in its first column passed the default `Throw` policy;
  at eight rows, 56 of 64 positions went undetected. The accumulator now latches
  a non-finite value on its bit pattern rather than by comparison, so it holds
  under any floating-point model.

- **An empty Kraus set annihilated the state** (#76). `apply_kraus` accepted a
  channel with no operators, fused it to an all-zero superoperator, drove the
  trace to zero and reported success. Every guard on the way in passed: the
  qubit indices were valid, the per-operator size check was a loop with no
  iterations, and the trace-preservation check returned early on an empty list.
  Sum over no operators is the zero matrix, so an empty set is the most
  non-trace-preserving channel that exists and was the one case whose residual
  was never measured. It is now rejected as a malformed operand rather than as
  invalid physics, which makes the rejection unconditional: a list with no
  operators is not a channel, and `Validation::Ignore` means the caller accepts
  a matrix that is slightly off, never that they consent to losing the state.
  The guard covers the density-matrix and both qudit entry points.

- **The validation policy was silently reset by two routes** (#74). A
  `ValidationOptions` travels on the instruction whose matrix it describes, so
  it survives copy, `compose`, `repeat`, `inverse` and the DAG round trip.
  `control()` and the JSON round trip rebuilt the instruction instead and left
  the policy at its default, turning a circuit the caller had legitimately opted
  out of into one that would not run, with nothing pointing at where the opt-out
  went. `control()` now carries the field on every path it builds. The JSON
  format now writes the policy and its tolerance beside the matrix and reads
  them back, storing the policy by name so a saved circuit cannot change meaning
  if the enumeration is ever reordered. An absent field still means `Throw`, so
  files written before this release load unchanged and always toward the
  stricter setting.

- **A non-positive `max_bond_dim` was reported as an SVD backend failure**
  (#77). `MPSState` and `MPSSimulator::run` accepted zero and negative bond
  dimensions. What surfaced several layers later was a message naming the SVD
  backend and its fallback as the suspects, when the operand was at fault: a
  retained rank of zero enters the rescue branch written for a corrupt spectrum,
  which reports nothing discarded, so verification then measures a rank-1
  residual against a bound sized for a factorisation that dropped nothing. Both
  entry points now reject it up front, naming the argument and its value. The
  argument order differs from `StatevectorSimulator::run(circuit, shots, seed)`,
  so reaching this by passing a shot count is a realistic mistake rather than a
  hypothetical one.

### Changed

- **`to_qasm2()` refuses a multi-qubit custom unitary** (#75). It previously
  emitted one as a custom gate definition whose body was the literal text
  `cx q0,q1`, whatever the matrix held. The matrix was never written. Exporting
  a CZ and reading it back returned a CNOT, with no error at either end, and for
  a wider unitary it returned a CNOT on the first two wires. The same function
  already refused `MCX`, `MCP` and `PERMUTATION` on precisely this ground, so
  the loud path existed and this operand was not taking it. It now does, under
  both settings of `QasmExportOptions::decompose_unrepresentable`: that option
  lowers the three high-level operations and cannot reach a raw matrix, so
  naming it here would send the caller in a circle. The message points at
  `to_json()`, which round-trips a matrix losslessly. One-qubit unitaries are
  unaffected and still Euler-decompose exactly.

  This is a behaviour change for anyone exporting such a circuit. The previous
  behaviour produced a different operator and reported success, so there is no
  version of this that is both quiet and correct.

- **`Operator::is_unitary`, `Operator::is_hermitian` and
  `KrausChannel::is_valid` now default to a tolerance of 1e-12** rather than
  1e-8, matching `ValidationOptions::atol`. Two defaults four orders apart let a
  matrix pass `is_unitary()` and then be rejected by the primitive it was
  checked for. The tolerance is absolute and measured against the worst entry of
  the residual, and the deepest compositions this library produces hold
  unitarity to around 1e-14, so the tightening leaves the practical margin
  intact.

### Tests

Three existing tests asserted contracts that these fixes replace, and were
restated rather than adjusted to match the new behaviour.
`BugRegression.B7_ToQasm2TwoQubitUnitaryRoundTrip` asserted only that the gate
count survived a QASM 2 round trip, which the `cx` placeholder is exactly what
made pass; it now asserts the operator. The two empty-channel tests asserted
that the rejection was suppressible by policy, which the fix deliberately makes
untrue.

Eight new tests across two suites cover the bond-dimension guard, which had none
because it was found after the R.1.21.1 wave closed, and the QASM refusal,
including that its message names a route that actually works.

### Documentation

- `docs/api/qasm.md`: the QASM 2.0 export section described `UNITARY`
  instructions as being emitted as omitted-gate comments, which had not been
  true for some time and did not describe the placeholder that was actually
  written. It now states the one-qubit Euler path and the multi-qubit refusal
  separately, and says why `decompose_unrepresentable` does not apply.
- `docs/api/validation.md`: the tolerance section no longer describes
  `Operator::is_unitary` and `KrausChannel::is_valid` as looser than `atol`,
  since they now match it, and explains why a query and a contract sharing one
  default is the point. The list of checked properties gains a note that an
  empty channel is deliberately absent from it, being rejected unconditionally
  rather than under a policy.
- `docs/api/noise.md`: `KrausChannel::is_valid` documented at the shared
  tolerance, and the empty-operator rejection recorded on the entry point.
- `docs/api/circuit.md`: JSON serialization documented as carrying the
  validation policy, including that an absent field reads back as `Throw`, and
  noted as the lossless route for a multi-qubit custom unitary.
- `docs/api/simulators.md`: `max_bond_dim` documented with its lower bound and
  with the argument-order difference against `StatevectorSimulator::run` that
  makes passing a shot count there a realistic mistake.

### Results

2376 tests across 213 suites, all passed (19.7 s, WSL/GCC 13; 28.3 s,
WSL/Clang 18). Both compilers agree exactly, which matters for #73: the fix
turns on detecting a non-finite value under `-ffast-math`, where the two
toolchains have historically disagreed.

## [R.1.21.1] - 2026-08-25

The first test coverage the physical-validity framework has had, and it found
four defects in it. This release ships red on purpose.

A `.1` takes no library code, so none of the four could be fixed here. The
alternative was to write each test around the behaviour as it stands, and that
is how a defect becomes permanent: a test that encodes a bug as its expectation
defends the bug against every later attempt to fix it. Every test in this wave
therefore asserts the contract, and fifteen of them fail. Each names its issue
in the failure message, so a run reads as an inventory rather than as noise.

### Tests

226 tests across ten new suites, plus the five kernel tests R.1.21.0 shipped
pinned red, which are now green.

- **The framework's own core.** The three residuals driven directly rather than
  through a backend: exact-zero cases, analytic values on crafted
  perturbations, and the upper-triangle walk of `U†U` checked against a full
  walk, since halving that work relies on the product being Hermitian and
  nothing had ever tested the shortcut. The policy dispatcher is covered as a
  full cross product, four policies against a passing and a failing residual
  for each of the three properties. The tolerance boundary is pinned at one ulp
  either side, along with a tolerance of zero and one of infinity.

- **The warning channel.** Two of its behaviours had no witness anywhere in the
  suite. The default sink writes through `std::cerr` rather than C stderr, so a
  caller who redirects the stream to capture library diagnostics receives them;
  the two suites that already do this would have gone quiet otherwise. And the
  handler is invoked under the channel lock, which is what lets a user sink be
  written without being thread safe, since warnings originate inside OpenMP
  regions. An overlap detector across an OpenMP region asserts it directly.

- **Every entry point.** Nineteen primitives take a policy, and each owes the
  same four promises, so the contract is stated once in a shared probe and
  applied per entry point. The per-backend files then carry only what differs:
  how the primitive is reached, and what a violating operand looks like for it.
  The density-matrix suite covers all three properties and pins their
  independence in both directions, since a channel of non-unitary operators can
  be perfectly valid while a set of perfectly unitary ones is not.

- **Propagation.** The policy travels on the instruction, so it survives any
  transformation that copies one. Copy, `compose`, `repeat`, `inverse` and the
  DAG round trip are each asserted individually. That is what makes the routes
  that lose it findings rather than anecdotes.

- **The library's own matrices.** A default-on check creates one failure mode
  that per-primitive testing cannot find: the library rejecting its own
  arithmetic. QPE is the one place that happens, since its controlled powers
  come from repeated squaring, and the regression pin runs it at seven
  evaluation widths. Grover, QFT, a thirty-two-angle standard-gate sweep,
  basis-column extraction and gate fusion establish that nothing else needs the
  same exemption.

- **Margins.** Every named gate and every noise channel measured against the
  framework's 1e-12 rather than the 1e-8 that `Operator::is_unitary` and
  `KrausChannel::is_valid` default to, with composition depth to 128 and tensor
  products to six factors, since those predicates are applied to products and
  not only to primitives. Each suite reports its worst residual, so a passing
  run still produces the numbers a later tolerance decision needs.

- **Backfill.** The R.1.20.5 SVD ladder accessors gain their own contract, and
  each leg of the two-model floating-point pair now asserts which model it was
  compiled under. R.1.20.4 fixed those two legs sharing merged machine code;
  nothing had asserted they compile differently, which is the property that fix
  restored. The R.1.20.3 assertion that the BDC warning cites nothing
  unreachable is added to the two tests that already receive that message,
  since its latch is process-global and only one test can ever observe it.

### Fixed

- `R1171DmChannelSuperop.EmptyOperatorChannelAnnihilates` asserted that a
  channel with no operators takes the trace to zero, and described that as a
  pinned contract which was explicitly not a fix target. It is replaced by
  `EmptyOperatorChannelIsRejected`, which asserts the contract and fails.
- Each leg of the floating-point pair asserted its model with `__FAST_MATH__`,
  which is defined only when the whole `-ffast-math` bundle is in force. The
  build pairs that flag with `-fno-finite-math-only`, so neither leg defined it
  and the strict leg was passing vacuously. Both now test the bundle members
  that `-fno-fast-math` actually turns off.

### Results

2368 tests across 211 suites, 2353 passed (20.0 s, WSL/GCC 13; 28.9 s,
WSL/Clang 18).

The fifteen failures are the four defects above, asserted against. Both
compilers produce the same set with identical assertion text, and nothing else
fails, so the red set is an exact inventory. They are:

- A matrix carrying a NaN or an infinity is accepted unless the non-finite
  entry sits in the final column. The residual functions track their worst
  entry with a comparison that is NaN-safe once but not across a running
  maximum, so the next finite entry displaces the NaN. Detection therefore
  depends on position: two of four entries at 2x2, eight of sixty-four at 8x8.
  Six tests.
- The policy is silently reset to the default by `control()` and by a JSON
  round trip. `control()` builds a fresh instruction and does not carry the
  field, where `inverse()` copies the whole instruction and is correct; the
  JSON writer emits the matrix entry by entry but not the policy. A circuit
  that ran before being written to disk is rejected when it is read back. Five
  tests.
- `to_qasm2()` writes a multi-qubit custom unitary as a gate whose body is a
  literal `cx`, so the matrix never reaches the text. Export a CZ and read it
  back as a CNOT, with nothing reported at either end. The same function
  refuses the other unrepresentable operations loudly, and the operand is
  exactly representable through the decomposition that path already uses. One
  test.
- A Kraus set with no operators is never measured, and annihilates the state
  while reporting success. The sum over no operators is the zero matrix, whose
  trace-preservation residual is exactly one, so it is the most
  non-trace-preserving operand there is and the only one the check returns
  early on. Three tests.

## [R.1.21.0] - 2026-08-25

A supplied gate matrix that is not unitary, or a Kraus set that does not
preserve trace, is the right size and perfectly memory-safe. The math runs, and
it returns a well-defined number that is wrong in a way nothing downstream
notices. Those inputs are now rejected by default (issue #55).

Index bounds and operand structure were already checked unconditionally, because
violating them is undefined behaviour rather than a wrong answer. Physical
validity is the third class and it is governed differently, because the check is
floating-point work of the same order as a dense multiply rather than an integer
comparison. Every primitive taking a caller-supplied matrix now carries a
`ValidationOptions`: a policy of `Throw`, `Warn`, `Fix` or `Ignore`, and an
absolute tolerance defaulting to `1e-12`. The default is `Throw`, and `Ignore`
returns before measuring anything, so opting out costs one branch.

The tolerance is deliberately stricter than the `1e-8` common elsewhere. A
correct gate over irrational amplitudes is never bit-exactly unitary, so the
check must carry a tolerance at all; `1e-12` accepts a deeply composed matrix,
which holds unitarity to around `1e-13`, and rejects anything that drifted for a
reason. The residual is reported in the failure message, so a caller needing a
different tolerance can read the measured number rather than guess it.

Cost is `4^k / 2^n` of the kernel the check guards, which is fifteen parts per
million for a two-qubit gate at twenty qubits, and approaches the kernel's own
cost only for wide gates on tiny registers.

### Added

- `Validation` and `ValidationOptions` in a new public header,
  `include/lindblad/validation.hpp`. `ValidationOptions` is a trivially copyable
  aggregate, which is what keeps it free to carry on an instruction through the
  gate-fusion path.
- Unitarity checks at `gates::apply_unitary`, `QuantumCircuit::unitary`,
  `DensityMatrix::apply_gate`, both `MPSState` gate entry points, all three
  `QuditStatevector` apply-primitives, all three `QuditMPS` apply-primitives,
  and both `QuditDensityMatrix` gate entry points.
- Trace-preservation checks at `DensityMatrix::apply_kraus`,
  `DensityMatrix::apply_channel_superop`, and both `QuditDensityMatrix` Kraus
  entry points. The superoperator form of the condition is
  `Σ_ro S[(ro,ro),(ri,ci)] = δ_ri,ci` at every input index pair.
- `QuantumCircuit::validate_physical()`, a pre-flight beside the existing
  operand pre-flight. It is the one place every matrix in a circuit is seen
  exactly once whatever route it arrived by, which matters because a matrix can
  enter a circuit without passing through `unitary()`: the QASM parser builds
  instructions directly. It runs before gate fusion, so a matrix is judged while
  it is still the caller's rather than after it has been multiplied into a block.
- A settable warning channel: `set_warning_handler`, `emit_warning`,
  `flush_warnings`, and a `ScopedWarningFlush` guard held by each backend
  `run()`. `Warn` is reachable from inside a shots loop, so identical messages
  are emitted once and counted, and the repeat count is reported at the next
  flush rather than dropped.
- `docs/api/validation.md`, covering policies, the tolerance rationale, what is
  checked where, the cost model, and the warning channel.

### Changed

- `Instruction` carries a `ValidationOptions` describing its matrix, set where
  the matrix entered the circuit. `compose` and the routing and layout passes
  preserve it by copying; `inverse()` and phase estimation's controlled-U
  inherit from their source instruction, whose matrix is unitary exactly when
  theirs is. QASM has no syntax for a policy, so an export and re-import resets
  to the default, which makes a circuit louder rather than quieter.
- Matrices the library synthesises rather than receives carry `Ignore`: a fused
  block, and the controlled-U that phase estimation builds by repeated squaring.
  Their distance from exact unitarity is accumulated rounding of the library's
  own arithmetic, not a caller's declaration.
- Execution does not re-judge what the pre-flight already judged. The per-shot
  trajectory, the terminal-measurement pass, the fusion builder, and the
  basis-column extractions in `Operator::from_circuit` and the transpiler all
  apply under `Ignore`. Those extraction loops previously re-measured the same
  unchanged matrix once per column, up to `2^n` times.
- `DensityMatrix::apply_channel_superop` documented trace preservation as the
  caller's responsibility with no validation performed. It is now checked under
  the same policy as the rest.
- The two BDCSVD selection warnings route through the warning handler instead of
  writing to `std::cerr` directly, so a caller can capture or silence every
  warning the library emits in one place. The default sink still writes to
  `std::cerr`.
- `.gitignore` covers two further build directories, `build-clang-nomarch/` and
  `build-gcc13-nomarch/`, used for building each compiler with and without
  `-march=native`. The `build_win/` entry is now `build-win/`, so every build
  directory entry uses the same hyphenated form.

### Fixed

- `CITATION.cff` gave `https://github.com/verycareful` as both `repository-code`
  and the preferred citation's `url`. That is my profile page, not the
  repository, so anyone resolving the citation landed in the wrong place. Both
  now point at `https://github.com/verycareful/lindblad`.

### Results

2142 tests across 174 suites, 2137 passed (29.2 s, WSL/Clang; 21.6 s,
WSL/GCC 13). Both compilers were run with `-march=native`, and the two runs agree
exactly on which tests pass, which matters for a change whose checks are
floating-point residuals compared against a fixed tolerance.

Five tests are pinned red and are expected to fail in this release:
`R1131Kernels.ApplyUnitaryManyGroups`,
`R1131Kernels.ApplyUnitaryFewGroupsLargeBlock`, and the three
`R1131Qudit.Apply*quditParallelMatchesSerial` cases. Each feeds a dense matrix
with all-distinct entries that is deliberately not unitary, because the
reference applies the identical linear map and any index or stride bug then
shows, where a real unitary's symmetries would mask it. The tests are correct
and the technique is sound; they exercise kernel index arithmetic through an
entry point that has acquired a physical contract. Updating them to request
`Validation::Ignore` is test-side work and lands in the accompanying test
release.

## [R.1.20.5] - 2026-08-24

The MPS state norm drifted high by `2.7e-8` on the 13-qubit period-finding path
under some compilers (issue #71). The cause was the verify step of the SVD
select-verify-fallback ladder accepting a factorisation it should have rejected,
and the fix is to state that step's tolerance correctly rather than to relax any
test bound.

The wider result is about what the ladder was built to catch. Its detectors were
shaped by the Eigen 3.4.0 failures behind issue #44, all of which announce
themselves: NaN inside singular vectors, non-finite entries displacing real
sigmas, an all-non-finite spectrum. This defect produces none of those. The
factorisation reconstructs its input to eight significant digits, contains no
non-finite value anywhere, and clears every bit-level check. It is caught only by
holding the reconstruction to the accuracy a stable factorisation owes, which
makes containment depend on a tolerance being right rather than on a NaN being
noticed.

### Fixed

- **MPS verify step accepted a factorisation that was not backward-stable**
  (issue #71). A truncated SVD satisfies
  `‖M − U_k·S_k·V_k†‖²_F = Σ(discarded σ²)` with equality, so the only slack the
  check may allow above the discarded weight is the backward error a stable
  factorisation is entitled to. The tolerance instead allowed a flat
  `1e-12·‖M‖²_F`, which is around `1e-6` in amplitude terms and roughly twenty
  orders looser than needed. The bound is now stated in the amplitude domain,
  `‖M − U_k·S_k·V_k†‖_F ≤ sqrt(Σ discarded σ²) + c·N·eps·‖M‖_F` with `N` the
  larger matrix dimension, and applied by squaring the right-hand side whole.

  Stating it in the amplitude domain is load-bearing rather than cosmetic.
  Squaring the bound term by term drops the cross term
  `2·c·N·eps·sqrt(Σ discarded σ²·‖M‖²_F)`, which is negligible when a bond
  discards nothing and is the entire allowance when it truncates heavily: the
  residual and the discarded weight are then two large nearly-equal quantities
  reached by different routes, so their difference carries first-order rounding
  while a squared bound offers only second-order room. The cross term vanishes as
  the discarded weight does, so a bond that truncated nothing still faces the
  strict bound alone.

  Measured on the affected path: the accepted factorisation's excess over the
  identity was `7.37e-16` of `‖M‖²_F`, a `2.7e-8` relative reconstruction error,
  against `2.79e-30` for a healthy factorisation of the same matrices. The
  fallback had not been engaging at all, so no rescue was involved. After the
  fix the fallback engages once across 240 bond splits, the norm error falls to
  `-8.7e-15`, and the accumulated discarded weight is unchanged at `3.6e-30`,
  so the rescue costs no accuracy.

  The symptom was a uniform norm excess with the Schmidt directions intact:
  fidelity read `1.0000000271`, above 1, and every probability carried the same
  scale factor. Normalized fidelity was correct to four ulp throughout, which is
  why nothing downstream of the state could have detected it.

- **`R1161MpsShor.PoisonThetaKeptSliceContract` asserted a third party's
  behaviour.** The test required Eigen's JacobiSVD to return a clean rank-4
  factorisation of a degenerate rank-deficient input, which Eigen guarantees
  nothing about and which was observed failing on one configuration. It now
  asserts acceptance soundness, matching the structure its strict-FP twin already
  had: if the detectors accept the kept slice it must genuinely be the exact
  truncation, and if they reject it the fallback carries the split. The
  assertion moved from Eigen's output onto the library's contract, which is that
  a bad factorisation is detected.

### Added

- **SVD ladder observability on `MPSState`.** Which rung of
  select-verify-fallback ran was invisible from outside, since a rescued bond and
  a clean one yield equally valid tensors. Three accessors report it:
  `svd_call_count()` (bond splits performed, the denominator without which a
  fallback count means nothing), `gram_fallback_count()` (splits where the SVD
  backend's factorisation was rejected and the Gram route was used, counting only
  rescues that succeeded, since a failed rescue throws), and
  `max_verify_residual_excess()` (the worst factorisation error verification
  accepted, as a fraction of `‖M‖²_F`, reported as the excess over the exact
  identity so a healthy run sits near the square of machine epsilon).

  A run reporting zero fallbacks never distrusted its SVD backend. A nonzero
  count is not an error but the containment working, and the weight the rescue's
  validity floor rejects is included in `truncation_error()`.

### Changed

- **`.gitignore` covers `build-gcc13/`.** The other build directory names in
  use are ignored, so a GCC build tree alongside them was the one that would
  have been staged by a wildcard add. Reproducing this release's defect needs a
  second compiler, which makes that directory a normal thing to have present.

### Tests

- `R1205SvdLadder.CensusOnShorPeriodFinding` reads the ladder counters on the
  13-qubit circuit and decomposes any drift into norm and direction. An MPS whose
  tensors are individually valid can still carry a norm other than 1, and that
  case is physically different from a wrong Schmidt vector: the first scales
  every probability by a common factor and is the only one that can push fidelity
  above 1, while the second tilts the state and drives the normalized overlap
  below it. Raw fidelity cannot separate them, so the test reports norm, raw
  fidelity and normalized fidelity together.
- `R1205VerifyGate` pins the heavy-truncation branch of the verify bound by both
  routes into it, a budget large enough to discard a whole Schmidt direction and
  a bond cap set below the state's Schmidt rank, since the two arrive at the
  check with different discarded weight relative to `‖M‖²_F`. Each case asserts
  the weight it actually discarded, so the coverage cannot lapse silently if the
  truncation rule changes, and asserts that rescues do not fire on every split,
  which is what systematic rejection looks like when the fallback survives it.

### Results

2142 tests across 174 suites, all passed (26.5 s, WSL/Clang; 18.7 s, WSL/GCC 13).

Both compilers are recorded because only one of them reproduces the defect. The
`2.7e-8` drift appears under GCC 13 Release and not under Clang Release, so a
green Clang run alone is not evidence that this release fixed anything.

## [R.1.20.4] - 2026-08-18

Every non-finite guard in the library was inoperative when built with clang 20
or later, on every platform. The two issues this release closes were filed
against the Windows and macOS CI runners, but neither is a platform defect: both
runners simply carried a newer compiler than the Linux ones.

### Fixed

- **Non-finite detection silently disabled under `-ffinite-math-only`**
  (issue #68). `-ffast-math` bundles `-ffinite-math-only`, and clang 20 acts on
  that flag by marking floating-point parameters and return values
  `nofpclass(nan inf)`. A NaN crossing any function boundary is therefore
  poison, and poison reads back as whatever occupies the register, differently
  at each use. Every guard whose job is to notice a non-finite value answered
  "finite" unconditionally, including for infinities. Affected: the bit-level
  finiteness check backing the MPS SVD select-verify-fallback, which exists to
  contain a known Eigen 3.4.0 defect (issue #44); the fail-loud non-finite
  check; and the optimiser sentinels in VQE, QAOA and MA-QAOA. The build now
  pairs `-ffast-math` with `-fno-finite-math-only`.

  No remedy inside the guards was available. The caller forms the poison before
  the call, so bit inspection through `memcpy`, a `volatile` staging variable,
  and a non-inlined call boundary all fail, individually and together. Confirmed
  on Linux with clang 20.1.2 against clang 18.1.3 under identical flags, and by
  the disappearance of the annotation from the emitted IR once the flag is
  dropped. Removing it measured no cost: benchmarked across both run orderings
  with the Clifford tableau path, which touches no floating point, as the
  control for ordering bias.

- **Retained-rank counting in the SVD diagnostics** (issue #69). The diagnostic
  counted significant singular values against a fixed absolute `1e-12`, while
  the Gram fallback route it reports on applies a `sqrt(eps) * sigma_max`
  validity floor. That route squares the condition number, so its residual
  singular values land near `sqrt(eps)` and were counted as retained rank on
  some targets and optimisation levels but not others: rank 5 against an
  expected 4 on one reproducer, 17 against 12 on the other, while reconstruction
  stayed accurate to `1e-16` on every leg. The counter now applies the same
  floor the route builds its factors with, and reports which threshold it used
  rather than naming a fixed one in its label.

### Changed

- `-Wno-nan-infinity-disabled` is gone from the documented build line. The
  warning it suppressed cannot be emitted once `-ffinite-math-only` is off.
- The MPS simulator carried a private copy of the bit-level finiteness check.
  It now calls the shared `is_finite_strict`, so there is one implementation of
  the concept rather than two.
- The two-leg floating-point test pair shared its assertions through inline
  functions with external linkage, so the linker kept a single merged definition
  and both legs exercised the same machine code under different labels. The
  shared header now gives its contents internal linkage, and the call barrier
  both legs use is compiled once per leg instead of once in total.
- A new test asserts that `__FINITE_MATH_ONLY__` is 0. This is the only way a
  build can report this class of defect: a disabled guard cannot detect that it
  has been disabled, so the flag state is asserted directly.
- CI: the macOS leg is removed and the Windows leg becomes opt-in, requested per
  dispatch. A `linux clang-20 Release` leg is added, spanning a compiler
  generation rather than a platform, because nothing else in the matrix ran a
  compiler newer than clang 18 and the defect above was compiler-driven.

### Results

2139 tests across 172 suites, all passed (33.4 s, WSL/Clang).

## [R.1.20.3] - 2026-08-17

Almost entirely a comment release: every changed line in the shipped sources,
headers, build files, CI workflow and tooling is a comment, with one exception
recorded under Fixed, where the same audit found a broken reference in
user-visible runtime output.

### Fixed

- The one-time warning emitted when `SVDMethod::BDC` is selected, on both the
  qubit and qudit MPS layers, directed the reader to a file absent from the
  repository. Selecting that backend is exactly the case where the warning
  matters, since it announces that results may be silently wrong, so the
  pointer failing was worse than its absence. Both messages now state the defect
  and the remedy without citing anything unreachable. Five further references to
  the same nonexistent directory are removed from comments in the test tree.

### Changed

- A comment earns its place by explaining the code as it stands: how it works,
  why it is there, what breaks without it. A comment recording what changed,
  when it changed, or why it changed is a changelog entry written at a source
  location, and this release removes them. The distinction is explanation versus
  justification, and the corollary decides most cases: where something needed
  explaining it is now explained as it stands, never by comparison with what it
  replaced. A reader has the current code in front of them and cannot see the
  old code at all, so a comparison gave them one term of a two-term statement.

  Where the contrast carried real information the information is kept and the
  history dropped. The T2 dephasing factor in `src/noise/channels.cpp` is the
  clearest case: it now states that the factor 2 is load-bearing and what goes
  wrong without it, rather than that it was once absent.

  Two categories are deliberate carve-outs and were left alone: release labels
  that merely date an otherwise present-tense sentence, and test file headers,
  where a suite's reason for existing is not cleanly separable from the defect it
  pins.

- `tests/CMakeLists.txt`: 173 comment lines to 41. `LINDBLAD_TEST_SOURCES` is a
  list of filenames handed to `add_executable`, so a reader there needs to know
  which files compile and which need special flags, not what the tests assert.
  Roughly 150 lines described the latter, duplicating each test file's own header
  at less depth, and every affected file was checked individually to confirm the
  header covers the same ground before its build-file copy was deleted. The
  `-fno-fast-math` block and its explanation of why those two translation units
  are special is untouched, that being build mechanism available nowhere else.
  All 102 source entries are byte-identical, so no file left the target.

  Internal precedent for the shape: the `lindblad_core` source list in the root
  `CMakeLists.txt` names 60 files with no narrative, and `LINDBLAD_BENCH_SOURCES`
  names 12.

- Public headers now describe behaviour without dating it. The
  `Estimator::Options::group_pauli_terms` and `Simon::solve` `batch_shots` option
  docs describe both paths by what they do, keeping the caller-relevant caveat
  that the two consume the RNG stream in a different order so a given seed yields
  statistically-equivalent but not identical counts. `QuantumCircuit::to_ascii`
  is described as the compatibility wrapper it is, rather than as a primitive
  renderer it no longer contains.

- 41 references to an internal audit's finding numbers are removed from 23 files,
  8 of them public headers. They indexed a document absent from the repository, so
  no reader could resolve them, and they recorded provenance rather than
  behaviour. Every surrounding sentence stands without the label. Removed on the
  same grounds: five references to a directory that does not exist, one internal
  iteration marker, and one internal diagnostic-session count.

- `.github/workflows/ci.yml`: the description of the non-Linux legs as the
  project's first, and the list of CI increments still to come, are removed. The
  first was false once bring-up completed and the second belongs in the issue it
  pointed at. Every operational explanation is kept, including why `-k 0` is set,
  why the Node major versions are pinned, why Windows uses the standalone LLVM
  distribution rather than the bundled one, and why the gcov executable must
  match the compiler.

### Results

2138 tests across 172 suites, all passed (29.1 s, WSL/Clang).

## [R.1.20.2] - 2026-08-15

Closes the coverage-reporting increment of the CI track, and adds an independent
check for the line-ending policy the repository already declares.

### Added

- `.github/workflows/ci.yml`: a `coverage` job. It configures with
  `LINDBLAD_BUILD_COVERAGE=ON`, runs the full suite, and uploads the gcovr HTML
  and txt reports as a downloadable artifact, with the summary echoed into the
  job log, so the number is tracked per release instead of measured by hand. It
  is a separate job rather than a seventh matrix leg because coverage
  instrumentation forces `-O0` for exact line attribution, which would change
  what the Debug and Release legs measure and slow them down for nothing.
  `gcov-13` is selected explicitly to match the compiler: a mismatched gcov
  reports every line as uncovered rather than failing, so it would look like a
  coverage collapse instead of a tooling error. No minimum is enforced yet,
  since the first run is what establishes the figure a minimum would be set
  against.

- `.github/workflows/ci.yml`: a `line-endings` job, which needs no compiler and
  no dependencies.

- `tools/check_line_endings.py`, a scanner for the LF policy `.gitattributes`
  declares. Git enforces that policy at exactly one point: the conversion
  applied when content moves between the working tree and the object database.
  Two gaps follow. A tool that rewrites a file in place looks harmless right up
  until those attributes stop applying to it, and a file missing its final
  newline is indistinguishable from one that was cut off. The scanner reads
  bytes off disk and decides without consulting git, so it reports drift either
  way. It checks CRLF, lone CR, and missing final newline, exempts binaries by
  content rather than by extension so a new binary type needs no change here,
  and repairs with `--fix`.

- `tests/tools/test_line_endings.py`, 14 cases. The classification rules are
  driven directly with bytes, because a checker that passes everything is
  indistinguishable from a clean repository. `--fix` output is asserted
  idempotent and asserted to satisfy the check it was derived from. One case
  scans the real tree, which is the guard itself rather than a test of it. These
  run under ctest rather than the gtest binary, so the suite totals below are
  unchanged.

- `docs/BuildAndTest.md`: a Line-Ending Check section covering both checks, the
  binary exemption, and the ctest case that runs them.

### Changed

- `tests/CMakeLists.txt`: the ctest entry that discovers `tests/tools/` is
  renamed from `bench_report_tools` to `python_tools`, since it now covers two
  tool suites rather than one.

- `.gitignore`: `tools/check_line_endings.py` is a second exception to the
  `tools/` ignore, for the same reason as the first. A CI job and a committed
  test both run it, so a clone without it would fail its own suite.

### Fixed

- `README.md` had been truncated mid-sentence since R.1.12.2, ending at
  'Commercial use requires a separate' with no final newline. The three lost
  elements are restored from the last intact revision: the completed license
  sentence, the pointer to LICENSE / NOTICE / CITATION.cff, and the
  licensing-inquiries address. A stale reference to a planning file that no
  longer exists is also corrected.

- Thirteen tracked files carried no final newline, `README.md` among them. All
  now do, which is what makes the check above enforceable rather than advisory.

### Results

2138 tests across 172 suites, all passed (27.6 s, WSL/Clang).

## [R.1.20.1] - 2026-08-14

Test-only release covering the three defects R.1.20.0 closed (#68, #69, #70).
No library code changes.

### Added

- `tests/test_r1201_constants.cpp` — coverage for
  `include/lindblad/constants.hpp`. Every constant is checked bit-for-bit
  against its `<numbers>` source or against an exact power-of-two derivation,
  and the one-ULP-low value #70 removed is named by bit pattern and excluded, so
  a regression to it fails loudly instead of shifting every amplitude in the
  library invisibly. Correct rounding is confirmed independently at 80-bit
  precision where the target provides it. The library's own Hadamard is asserted
  to emit the shared amplitude bit-for-bit, so agreement between the library and
  its tests is verified end to end rather than assumed.

  `inline constexpr` linkage is asserted ACROSS TWO TRANSLATION UNITS
  (`tests/test_r1201_constants_tu2.cpp` exists only for that): a namespace-scope
  `constexpr` without `inline` has internal linkage and would give every
  including unit its own object at its own address, and no comparison of values
  inside a single unit can detect it.

- `tests/test_r1201_strict_fp.cpp` and `tests/test_r1201_strict_fp_nofast.cpp` —
  `quiet_nan_strict()` and `is_finite_strict()` driven through bit patterns,
  local storage, containers and an opaque call boundary. The two files compile
  the same shared checks (`tests/r1201_fp_checks.hpp`) under different
  floating-point models: one under the project-wide `-ffast-math`, one under
  `-fno-fast-math`. Identical source and identical inputs, so the model is the
  only variable and a divergence names exactly which property
  `-ffinite-math-only` broke. What `std::isfinite` does under each model is
  recorded in the output rather than asserted — that is a question about the
  compiler, and pinning an answer would fail on a change that broke nothing.

- `tests/test_r1201_truncation.cpp` — the discarded-weight truncation rule,
  discriminated from the magnitude rule it replaced rather than merely
  exercised. A Bell pair's spectrum puts the weight decision point at 0.5 and
  the magnitude decision point at 0.7071, so the retained rank between those two
  budgets is positive evidence of which rule is in force. Also covered: the
  budget behaves as a ceiling rather than a quota, with a bimodal spectrum
  losing nothing as the budget rises across twenty-eight orders of magnitude;
  accumulated error stays inside the declared budget; and a bond that discarded
  nothing reports exactly zero. That last one is the regression pin for
  computing discarded weight as a difference between two quantities near 1.0,
  which cannot resolve a true difference of ~1e-30 and instead quantises to
  multiples of the machine epsilon. The qudit layer is checked to classify the
  same spectrum identically at d = 2 and, at d = 3, to spend its budget against
  weight rather than magnitude.

- `tests/test_r1201_qaoa_validity.cpp` — QAOA and MA-QAOA result validity. The
  best bitstring is asserted to be written, at the expected width, and genuinely
  the cheapest sample: non-emptiness alone would pass on a ranking loop that
  wrote its first candidate and never compared again.
  `MAQAOA::Result::per_layer_costs` is checked to be written and finite under
  the layerwise schedule, since that field reaches callers directly and is why
  the defect produced a wrong result rather than a missing diagnostic.
  Convergence is never reported alongside a non-finite value, and seeded runs
  are reproducible. VQE's equivalent guard is covered alongside.

### Fixed

- Two tests held values encoding pre-R.1.20.0 behaviour. The `INV_SQRT2`
  assertion compared against `1.0 / std::sqrt(2.0)`, itself one ULP below
  correctly-rounded 1/√2, with a tolerance smaller than one ULP at that
  magnitude — an exact-equality check against the wrong value, which passed only
  while the library carried the same wrong value. It now compares bit-exactly
  against `SQRT2 / 2.0`. The 13-qubit accumulated-truncation bound was a bare
  `1e-24` that measured the previous magnitude rule; it is now expressed in
  units of the declared budget, and its failure message no longer asserts the
  position #69 deliberately rejected.

- Three brute-force reference solvers in the MA-QAOA comparison tests carried
  the same `+infinity` seed the library was fixed for. A reference that silently
  returns its seed makes a comparison test compare two broken implementations,
  so these mattered more than their location suggests. Replaced with explicit
  validity flags.

- A finiteness assertion in the noisy MA-QAOA test used `std::isfinite`, which
  `-ffinite-math-only` may fold to a constant true: an assertion that could not
  fail, inside a test whose purpose was to catch non-finite results. It now uses
  the bit-pattern test. Two further non-finite markers built with
  `std::numeric_limits<double>::quiet_NaN()` in fast-math translation units are
  now built from their bit pattern, so a marker whose job is to be detectably
  non-finite cannot quietly become an ordinary value.

- The fail-loud SVD test could not construct its own input: it built its poison
  NaN with `std::numeric_limits<double>::quiet_NaN()` in a fast-math translation
  unit, where that constant need not be materialised, so the library correctly
  declined to throw and the test reported a defect that was not there.

### Changed

- Hand-typed mathematical literals across the test tree now reference the shared
  constants: six occurrences of the one-ULP-low 1/√2 value and roughly ten π and
  e literals. Short local aliases are kept where they read better inside a dense
  matrix literal; only the value is single-sourced. The Hadamard amplitude in
  the SVD reproducer is affected directly — that file evolves its prefix through
  the library and then applies further gates by hand, so the two were previously
  disagreeing by one ULP on the same gate. No hand-typed mathematical literal
  and no POSIX `M_*` macro now remains anywhere in the shipped sources, tools or
  tests.

### Results

2138 tests across 172 suites — all passed (25.2 s, WSL/Clang).

## [R.1.20.0] - 2026-08-02

Correctness release for the three defects the Windows and macOS runners exposed
once they were able to build and run the suite (#68, #69, #70).

### Added

- `include/lindblad/constants.hpp`: one home for every mathematical constant in
  the library, each derived from `<numbers>` and declared `inline constexpr`.
  `types.hpp` includes it, so every name that was previously visible still is.
  Reference page: `docs/api/constants.md`.
- `lindblad::quiet_nan_strict()` in `types.hpp`, companion to the existing
  `is_finite_strict()`. It builds a quiet NaN from its bit pattern, so a marker
  whose job is to be detectably non-finite survives a build that assumes NaNs
  do not occur. `std::numeric_limits<double>::quiet_NaN()` need not be
  materialised under `-ffinite-math-only`, and a marker that silently becomes
  finite passes every guard it was meant to trip.

### Changed

- MPS bond truncation, in both the qubit and qudit layers, now selects by
  DISCARDED WEIGHT instead of comparing each singular value against an absolute
  magnitude. `cutoff` and `svd_cutoff` are now the maximum fraction of total
  weight (sum of sigma squared) a truncation may discard; both defaults move
  from `1e-12` to `1e-16`, which bounds truncation error at the order of the
  reconstruction error an SVD already carries.

  A magnitude threshold asks a question whose answer depends on the scale of
  the input and on how the target rounded its way there. The same 13-qubit
  state counted 12 significant directions on x86-64 and 17 on arm64: twelve
  real singular values at 2.9e-01, everything else numerical zero, and the
  threshold sitting inside the noise band rather than in the eleven-order gap
  above it. A weight fraction is scale-free and classifies the same spectrum
  identically on any target. It is a ceiling rather than a quota: where a
  spectrum has a clean gap between real content and noise, nothing extra is
  discarded and retained bond dimension is unchanged.

  The qudit layer previously used a third, different rule (relative magnitude).
  Both layers now answer the same question, as the mirror convention requires.
- The Gram-route fallback's `sqrt(eps) * sigma_max` floor is now documented and
  used as a VALIDITY floor only, distinct from truncation. The Gram route
  squares the condition number, so values beneath it carry no information
  however much weight they hold, which is not something a weight budget can
  express.

### Fixed

- QAOA and MA-QAOA could return an empty best bitstring alongside an unwritten
  best cost, with no exception. Both seeded their best-so-far with `+infinity`,
  and `-ffinite-math-only` (implied by `-ffast-math`) permits the compiler to
  assume infinities do not occur and fold the first comparison away, so the
  result was never written. Replaced with explicit validity flags at eight
  sites. `MAQAOA::Result::per_layer_costs` reached callers through the same
  fold, so this was a wrong result rather than a diagnostic. The remedy is in
  the source and holds under any flag set. (#68)
- `QAOA::optimize` read an uninitialised `min_val` into `Result::optimal_value`.
  NLopt failure codes can return without writing it, so the field could carry an
  indeterminate value. It is now seeded with a bit-built quiet NaN, and
  `converged` additionally requires the result to be finite; a failed run
  reports a detectable NaN instead. The equivalent defect in VQE was fixed
  earlier, and this was the remaining instance.
- `INV_SQRT2` was one unit in the last place below correctly-rounded 1/sqrt(2)
  (`0x3FE6A09E667F3BCC` against `0x3FE6A09E667F3BCD`), and that value was
  duplicated at seven further sites while the tests spelled the same amplitude
  correctly. The library and its tests therefore disagreed by one ULP on the
  Hadamard amplitude, the most-used constant in the codebase. It is now derived
  once as `SQRT2 / 2.0`; division by a power of two is exact, so the result is
  correctly rounded by construction. (#70)
- `include/lindblad/algorithms.hpp` no longer defines `M_PI`. A public header
  leaking a POSIX macro made the constant's availability depend on include
  order and on the platform, since Microsoft's standard library gates the `M_*`
  macros behind `_USE_MATH_DEFINES` and does not provide them by default.
- Fifteen further hand-typed constant values across the simulators, the
  transpiler, the QASM 3 parser and the drawing tool now reference the shared
  definitions rather than repeating digits.

### Known issues

- Truncating by discarded weight and never losing weight while bond budget
  remains are not simultaneously satisfiable. In the arm64 case above the bond
  cap was 64 with only 17 directions in play, so a rule that declines to
  truncate while the cap is slack reinstates the platform split. This release
  chooses platform stability; the cost is bounded and declared by `cutoff`.

### Results

2089 tests across 167 suites — 2087 passed (33.1 s, WSL/Clang). Two tests hold
values that encode the previous truncation rule and the previous constant, and
fail until those values are updated: `R1121Types.ConstantsAreConsistent`, whose
reference is `1.0 / std::sqrt(2.0)` with a tolerance below one ULP at that
magnitude, and `R1161MpsShor.StateExactAtEveryStage`, whose `1e-24` bound
measured the absolute rule's behaviour.

## [R.1.19.6] - 2026-07-29

Patch release completing the cross-platform work. Every job in the matrix now
builds and runs the full suite: Linux under GCC 13 and Clang 18 in both Debug and
Release, macOS on Apple Silicon, and Windows. Nothing here changes behaviour on a
platform that already worked.

### Fixed

- Linking failed on Windows with `undefined symbol: __umodti3`, referenced
  throughout Shor's period-finding circuit construction. Five sites held the
  intermediate of a modular multiply in `__uint128_t`; the 128-bit division that
  compiles down to is a call into the compiler's runtime library, which is not
  linked when Clang targets the Microsoft ABI. Those sites now go through a
  helper that uses the extension only where it is both available and linkable,
  and otherwise computes the same result by repeated doubling. The full 64-bit
  operand range is preserved rather than narrowed, and the result is unchanged
  on every platform that already built. The extension is also absent from MSVC
  entirely, so this additionally removes what would have blocked that compiler.
- 29 visualisation tests failed on Windows, across every ASCII, SVG, LaTeX and
  HTML golden-fixture comparison. The renderers were correct: the generated text
  ended each line with a line feed while the stored fixture had gained a carriage
  return. With no `.gitattributes`, line endings were decided by each machine's
  Git configuration, and a Windows checkout rewrote all 88 fixture files. The
  files in the repository were correct throughout; they were being altered
  between checkout and comparison.

### Added

- `.gitattributes`, pinning line endings to LF in the repository and the working
  tree on every platform. All 422 tracked files are already stored that way and
  none contain a NUL byte, so this changes no content — renormalising the whole
  tree stages nothing. Golden fixtures and shell scripts are declared separately,
  since byte-for-byte comparisons and shebang lines fail hardest and least
  legibly when a file is rewritten. Rules for common binary types are included so
  the first image or archive added to the tree is not corrupted. This also
  removes the mechanism behind earlier occasions when `CITATION.cff` and
  `CHANGELOG.md` picked up stray bytes that broke rendering and the repository
  citation widget.

### Known issues

Both non-Linux jobs still report failures, all of them previously filed and none
newly introduced here. Windows reports 4 and macOS 6, out of 2091:

- Infinity used as an initial best value does not survive `-ffast-math`, so the
  QAOA entry points return an empty result, and some non-finite guards are
  disabled by the same flag (#68). These failures are nondeterministic, so the
  reported count varies between runs without any change to the code.
- The MPS SVD counts more significant singular values on arm64 than on x86-64,
  because the cutoff that classifies them is absolute rather than relative (#69).

### Results

- 2089 tests across 167 suites — all passed (30.2 s, WSL/Clang).

## [R.1.19.5] - 2026-07-25

Patch release making the source portable to Microsoft's standard library. The
macOS build now completes and runs the full suite; the Windows build compiles
this project's own sources for the first time. No behaviour changed on any
platform that was already working: the constants substituted below are
bit-identical to the macros they replace.

### Fixed

- The build failed on Windows with 49 or more instances of `use of undeclared
  identifier 'M_PI'`, along with `M_SQRT1_2`, across both library and test
  sources. These are POSIX macros rather than standard C++, and Microsoft's
  standard library only defines them when `_USE_MATH_DEFINES` is set, so they do
  not exist on that toolchain. They are now replaced throughout by the `PI` and
  `INV_SQRT2` constants the project already declares, together with the
  file-local fallback definitions that had accumulated alongside them. Because a
  macro is only visible to translation units that include whatever defined it,
  those scattered fallbacks made the breakage per-file rather than uniform,
  which is why it stayed hidden until a platform without the macros was built.
- The build still failed inside Google Benchmark on Clang 20 even with that
  dependency's `-Werror` disabled in the previous release. Benchmark separately
  passes `-pedantic-errors`, which is not covered by that setting, and Clang
  treats `invalid-offsetof` as an extension warning, which `-pedantic-errors`
  promotes to a hard error. The diagnostic is reported as
  `[-Werror,-Winvalid-offsetof]` even though no `-Werror` is present, which
  makes the real cause easy to misread. The warning group is now disabled for
  that dependency, which is what actually clears it.

### Known issues

The macOS job now builds and runs the whole suite, and reports 7 failures out of
2091 tests. They are genuine defects in this project rather than portability
gaps, so they are deliberately not addressed in this patch and are tracked for
the next feature release:

- The QAOA entry points return an empty best bitstring and an unwritten best
  cost, because the project compiles with `-ffast-math` while those searches use
  an infinity value as their initial best. Some non-finite guards are disabled
  for the same reason, including one that should throw on a non-finite angle.
- The MPS SVD counts 17 significant singular values on arm64 where 12 are
  expected. The factorisation is accurate to machine epsilon on both targets;
  the fixed absolute cutoff used to classify them is what differs.

### Results

- 2089 tests across 167 suites — all passed (38.4 s, WSL/Clang).

## [R.1.19.4] - 2026-07-25

Patch release fixing a dependency build failure that appears on recent Clang
releases. The macOS and Windows builds now configure cleanly and get as far as
compiling dependencies; both stopped at the same one. No library or test code
changed.

### Fixed

- The build failed inside Google Benchmark on Clang 20 and Clang 22, reporting
  `offset of on non-standard-layout type 'State'` and `'__COUNTER__' is a C2y
  extension` respectively. Neither is a defect in this project: the pinned
  Benchmark release compiles its own sources with its own `-Werror`, enabled by
  default, and predates both diagnostics, so a newer compiler turns them into
  errors in code the project does not own. Benchmark's `-Werror` is now turned
  off through the option upstream provides for this. Lindblad's own sources are
  unaffected and keep `-Wall -Wextra -Wpedantic`; the project has never built
  with `-Werror`. Older compilers never reached the failure, which is why it
  appeared only on the newest toolchains.

### Changed

- The CI build step passes `-k 0` to Ninja so a failing job continues past the
  first broken target and reports all of them. A build that stops at target 6 of
  273 says nothing about the remaining 267, which made each failed run worth a
  single diagnosis. The job still fails; only how much it reports changes.

### Results

- 2089 tests across 167 suites — all passed (29.3 s, WSL/Clang).

## [R.1.19.3] - 2026-07-25

Patch release fixing the two remaining cross-platform build failures. The Linux
jobs were already passing; macOS and Windows each failed for a distinct reason,
both now identified from build logs rather than inferred. No library or test code
changed.

### Fixed

- The build failed outright on any non-x86 target, Apple Silicon included,
  because `-march=x86-64-v3` (or `-march=native`) was added unconditionally under
  GCC and Clang. `-march` is an x86 option and a non-x86 toolchain rejects it
  (`unsupported argument 'x86-64-v3' to option '-march='`), stopping the build at
  the first compiled file. Both spellings are now probed with
  `check_cxx_compiler_flag` and added only where the toolchain accepts them,
  falling back to the compiler's own default otherwise, with a status line
  reporting the fallback. The flag only ever widened the instruction set, so
  nothing but the available vector width changes when it is skipped.
- Configuration failed on Windows reporting `Can't link to the standard math
  library` from Eigen. That diagnostic is misleading: nothing failed to link.
  Eigen 3.4.0 adds `-std=c++03` to its own configure checks unless
  `EIGEN_TEST_CXX11` is set, and Microsoft's standard library headers cannot be
  parsed as C++03 because they declare `noexcept`. Every Eigen probe that
  includes `<cmath>` therefore failed to compile, and Eigen attributed the
  failure to a missing math library. The project now sets `EIGEN_TEST_CXX11`,
  which stops the obsolete flag being injected. Lindblad is C++23 and never
  builds Eigen's own tests, so nothing else is affected.

### Changed

- The CI workflow exports `CMAKE_POLICY_VERSION_MINIMUM` for the whole job.
  NLopt generates its C++ and Fortran bindings by running helper scripts through
  `cmake -P` as build-time commands, and each is a fresh CMake process that does
  not inherit the policy floor the project sets for its fetched dependencies. On
  a CMake 4 host the build otherwise fails even though configuration succeeded.

### Added

- `docs/BuildAndTest.md` gains a troubleshooting entry for that same NLopt
  failure in local builds, which the workflow setting does not cover: on CMake 4
  the variable has to be exported into the build environment.

### Results

- 2089 tests across 167 suites — all passed (30.8 s, WSL/Clang).

## [R.1.19.2] - 2026-07-25

Patch release. Lindblad could not be configured at all with CMake 4, and the
macOS and Windows continuous-integration legs introduced in R.1.19.0 both failed
their first run, for unrelated reasons. No library or test code changed.

### Fixed

- Configuring the project with CMake 4.0 or newer failed on every platform,
  reporting `Compatibility with CMake < 3.5 has been removed from CMake` from
  the fetched NLopt sources. NLopt v2.7.1 declares a minimum of 3.2, and CMake 4
  removed — rather than deprecated — support for a declared minimum below 3.5,
  so the dependency could not be added. The dependency block now requests a
  policy floor of 3.5 for the fetched subprojects; CMake versions predating that
  setting ignore it, so the same source works across both. Upgrading the NLopt
  pin is the longer-term fix and is deliberately not bundled here: NLopt is
  compiled with strict floating point because its COBYLA convergence is
  sensitive to fast-math, so changing its version needs its own
  optimiser-focused validation. This surfaced on macOS first only because
  Homebrew already ships CMake 4.
- The Windows job selected the Clang bundled with Visual Studio, which carries
  no OpenMP runtime, while Lindblad requires OpenMP unconditionally. It now
  installs and explicitly selects the standalone LLVM distribution, and reports
  the compiler version and whether the OpenMP runtime was found.

### Added

- The CI workflow dumps CMake's configure log when a job fails. A failed
  configure otherwise reports only its summary message, without the compiler and
  linker output behind the check that actually failed.

### Known issues

- The Windows job does not yet complete: Eigen's standard-math-library probe
  fails there, and the underlying compiler diagnostic was absent from the job
  output, so no speculative fix was applied. The configure-log dump above exists
  to capture it. The Ubuntu GCC 13, Ubuntu Clang 18, and macOS jobs are
  unaffected.

### Results

- 2089 tests across 167 suites — all passed (28.7 s, WSL/Clang).

## [R.1.19.1] - 2026-07-20

Test-only release: negative-path coverage for the R.1.19.0 fail-loud operand
validation. No library code changes. One suite per backend layer plus a `run()`
pre-flight suite drive every public apply-primitive through the full failure
taxonomy, and the intentionally-red qudit-MPS bounds pin from R.1.19.0 is
realigned to the harmonized bounds contract.

### Tests

- `tests/test_r1191_sv_gate_validation.cpp` (suite `R1191SvGateValidation`):
  every statevector `gates::apply_*` primitive (all single-, two-, and
  three-qubit kernels, `apply_unitary`, `apply_mcx`, `apply_mcp`,
  `apply_permutation`) against an out-of-range index below, at, above, and far
  above the register (the last covering the former `1 << q` shift-overflow
  class), non-distinct operands, wrong matrix or permutation size, a
  non-bijection permutation, and an `mcx` target among its controls, each with
  a positive control and a message check matching the circuit layer.
- `tests/test_r1191_dm_validation.cpp` (suite `R1191DmValidation`):
  `DensityMatrix::apply_gate` / `apply_kraus` / `apply_channel_superop` /
  `apply_permutation`.
- `tests/test_r1191_mps_validation.cpp` (suite `R1191MpsValidation`):
  `MPSState::apply_single_qubit_gate` / `apply_two_qubit_gate` /
  `probabilities_single`, including the `q1 == q2` case that now throws instead
  of silently returning.
- `tests/test_r1191_clifford_validation.cpp` (suite `R1191CliffordValidation`):
  the `StabilizerState` gates and `measure`, and `CliffordSimulator::run`
  throwing on a gate the tableau does not support instead of silently skipping
  it.
- `tests/test_r1191_qudit_validation.cpp` (suite `R1191QuditValidation`):
  `QuditStatevector`, `QuditDensityMatrix`, `QuditMPS`, and
  `QuditCliffordSimulator` primitives at `d = 3`.
- `tests/test_r1191_preflight.cpp` (suite `R1191Preflight`):
  `QuantumCircuit::validate_operands()`, each backend `run()`'s reporting style
  (`Result.success == false` for the statevector and density-matrix backends, a
  throw for MPS and Clifford), the `compose()` out-of-range qubit remap as a
  builder-bypassing ingress path, and the `Statevector` negative and oversized
  count constructor guard.
- `tests/test_r1122_fill_frontends.cpp`: the qudit-MPS bounds cases
  `apply_2qudit(0, 3)` and `apply_2qudit(-1, 1)` now expect `std::out_of_range`
  (were `std::invalid_argument`); the distinctness and wrong-size cases keep
  `std::invalid_argument`. This clears the one intentionally-red test from
  R.1.19.0.

### Results

- 2089 tests across 167 suites, all passed (33.6 s, WSL/Clang). A full
  AddressSanitizer + UndefinedBehaviorSanitizer run over the suite reported no
  memory-safety diagnostics on any of the negative-path inputs.

## [R.1.19.0] - 2026-07-19

Fail-loud operand validation at every backend primitive. The low-level
apply-primitives (`gates::apply_*`, the density-matrix, MPS, Clifford, and qudit
paths) previously trusted a caller-supplied index and strode through the state
array with it; an out-of-range index was undefined behaviour rather than a
reported error. They now check their operands first, matching the circuit
layer's contract.

### Added

- `include/lindblad/detail/validate.hpp`: shared fail-loud operand checkers used
  by every backend's apply-primitives. Index bounds throw `std::out_of_range`
  and operand-structure violations throw `std::invalid_argument`, with the same
  message format as the circuit layer. The throw paths are cold, so the common
  path is a single branch that predicts not-taken.
- `QuantumCircuit::validate_operands()`: a per-instruction pre-flight each
  backend `run()` invokes, validating every qubit and classical-bit index up
  front so a bad index arriving via `compose` index remapping, `control`, the
  QASM parsers, or a transpiler pass is reported before it reaches a kernel.
- Continuous integration: macOS (Homebrew LLVM + libomp) and Windows (Clang
  under the MSVC environment) Release legs added to the GitHub Actions matrix,
  alongside the existing Ubuntu GCC 13 / Clang 18 legs, as the first non-Linux
  builds and groundwork for cross-platform packaging. The workflow runs on
  manual dispatch (the Actions 'Run workflow' button or 'gh workflow run')
  rather than automatic push / pull-request triggers.

### Changed

- Every public apply-primitive across all backends now validates its operands
  before touching memory: `std::out_of_range` for an out-of-range index,
  `std::invalid_argument` for a bad operand structure (non-distinct qubits where
  required, wrong matrix / Kraus / permutation size). This spans the statevector
  gate kernels, the density-matrix `apply_gate` / `apply_kraus` /
  `apply_channel_superop` / `apply_permutation`, the MPS gates, the Clifford
  tableau gates, and the qudit statevector / density-matrix / MPS / Clifford
  primitives. The checks are integer comparisons at the kernel entry, negligible
  next to the O(2^n) amplitude sweep.
- The statevector gate functions (`gates::apply_*`) are no longer `noexcept`,
  because they now throw on an invalid operand (a throw from a `noexcept`
  function calls `std::terminate`).
- `gates::apply_permutation` and `DensityMatrix::apply_permutation` now require
  their permutation to be a genuine bijection of the target range; a repeated or
  out-of-range image is rejected.
- Qudit-MPS bounds violations now throw `std::out_of_range` to match the rest of
  the project, while size and distinctness violations continue to throw
  `std::invalid_argument`.

### Fixed

- Out-of-range operand indices at the low-level apply-primitives were undefined
  behaviour (a shift-width overflow on `1 << qubit`, or out-of-bounds strided
  writes), and the only guards were `assert`s that are compiled out of the
  shipped Release build. They are now checked and throw.
- `CliffordSimulator`'s gate dispatch silently ignored an unrecognised gate on a
  direct run; it now throws.
- The `Statevector` constructor computed `1 << n_qubits` in its initializer list
  before the `n_qubits >= 1` guard ran, which was undefined behaviour for a
  negative count. The count is validated first now.

### Results

- 1984 tests across 161 suites, 1983 passed (22.8 s, WSL/Clang). The single
  failure, `R1122FillFront.QuditMpsValidationThrows`, pins the previous
  qudit-MPS bounds exception type and is updated in R.1.19.1. A full
  AddressSanitizer + UndefinedBehaviorSanitizer run over the suite reported no
  memory-safety diagnostics.

## [R.1.18.2] - 2026-07-19

Patch release fixing a routability defect in the stage-0 high-level
decomposition pass (closes #67), hardening the CI workflow after its first
run, and publishing the contributor issue-reporting guide.

### Fixed

- `HighLevelDecompose` could emit a `CCX`, which the router cannot place on a
  triangle-free coupling map (`SABRE` executes a three-qubit gate only when
  all three wire pairs are simultaneously adjacent, and a path, grid, or
  heavy-hex topology never provides that). Any circuit whose `MCX` / `MCP` /
  `PERMUTATION` lowering produced a `CCX` therefore threw during routing on
  exactly the constrained targets the pass exists to serve. The pass now
  reads its coupling map: when the target is constrained, every `CCX` (whether
  produced by the lowering or written directly by the user) is flattened into
  the exact six-`CX` T-ladder, so the output contains no gate wider than two
  qubits and routes on any connected map. Unconstrained and basis-only
  targets keep `CCX` native, where the three-qubit form is strictly better.
  The same fix routes a user-written `CCX` on a triangle-free map, which was
  independently unroutable before.
- The CI workflow failed on its first run: the Clang jobs could not configure
  because the runner lacked Clang's OpenMP runtime, and one strict-floating-
  point diagnostic over-constrained where a known Eigen 3.4.0 SVD defect
  places its non-finite output, which is compiler- and optimisation-
  dependent. The workflow now installs the Clang OpenMP runtime, and the
  diagnostic asserts the property the truncation routine actually relies on
  (an accepted factorisation is the exact truncation; a rejected one triggers
  the verified fallback) rather than a single compiler's corruption layout.

### Changed

- The CI workflow pins the portable `x86-64-v3` instruction baseline instead
  of `-march=native`, so numerical results are reproducible across the
  varying hardware generations of hosted runners, and upgrades the
  `checkout` and `cache` actions to their Node 24 runtime majors ahead of the
  runner deprecation of Node 20.
- `CONTRIBUTING.md` gains an "Issues" section documenting the bug and feature
  report format: title conventions, the label taxonomy, the severity ladder
  (low / medium / high / critical), and the body checklists.

### Added

- `tests/test_r1182_ccx_floor.cpp` — suite `R1182CcxFloor` (8 tests): the
  six-`CX` ladder matched against `CCX` on a non-symmetric input across every
  control / target operand order plus its two-qubit alphabet, duplicate-
  operand rejection, the constrained-map two-qubit output invariant over a
  mixed `CCX` / `MCX` / `MCP` circuit, `CCX` preserved on an unconstrained
  and on a `ccx`-basis target, an `MCX` routed end-to-end on a `2x2` grid,
  a user-written `CCX` routed end-to-end on a linear map, and a conditioned
  `CCX` preserving its feedforward through the full pipeline at every level.

### Results

- 1984 tests across 161 suites — all passed (23 s, WSL/Clang).

## [R.1.18.1] - 2026-07-18

Test-suite release covering the R.1.18.0 MCX / MCP / PERMUTATION
representability feature (`.1` slot: tests only, no feature or fix code in
the library). Every lowered realization is checked against an independent
brute-force reference over an all-distinct, non-symmetric input state, so a
convention bug (LSB ordering, control masks, permutation direction) cannot
hide behind a symmetric test, and every lowered stream is alphabet-checked so
a silently-unlowered op cannot pass by executing natively.

### Fixed

- The GitHub Actions CI workflow introduced in R.1.18.0 never reached the
  repository: an overly broad ignore rule excluded the whole `.github/`
  directory. The rule now excludes only maintainer-local content and the
  workflow ships; the README status badge goes live with this release.

### Tests

- `tests/test_r1181_structured_lowering.cpp` — suite `R1181Lowering`
  (17 tests): lowering vs reference for MCX with 0..6 controls and scrambled
  non-contiguous wires; MCP over 1..6 qubits including negative angles;
  PERMUTATION wire-relabel maps pinned to SWAP-only output (at most k-1),
  general basis maps ({2,0,3,1}, a full-cycle increment, and a Shor-style
  x -> 3x mod 16), each matched against the brute-force reference; the
  mandatory non-symmetric integer-convention test (K = 5 -> increment ->
  counts key `0110` through the full preset pipeline at every level); the
  composition rule's negative half (unconstrained, basis-free transpiles
  keep all three ops native at every level); the pass no-op path; routed
  end-to-end MCX on a linear map; condition propagation onto every lowered
  gate plus a behavioural feedforward check; and internal checks on the
  relabel detector and the bijection validation throws.
- `tests/test_r1181_export_roundtrip.cpp` — suite `R1181Export` (15 tests):
  QASM 2 default-throw for all three ops with the opt-out named in the error,
  opt-in decomposition round-tripping equivalently with no high-level names
  in the text and the circuit object untouched; QASM 3 `ctrl(k) @` emission
  forms with degenerate fallbacks; round-trip restoring first-class MCX
  (k >= 3) and MCP (m >= 3) nodes; small-stack canonicalisation to
  cx / ccx / cp; PERMUTATION always lowering at export (general and
  relabel-SWAP cases); parser acceptance of the counted `ctrl(n) @` form,
  its composition with bare `ctrl @`, `inv` / `pow` folding into wide
  stacks, and rejection of `ctrl(0)`; JSON lossless round-trip of all three
  ops including a byte-exact non-symmetric permutation map, and a corrupted
  non-bijective imported map failing loud downstream.
- Three pre-existing tests were updated to the contracts R.1.18.0
  deliberately changed: the structured-op export pin (QASM 2 throws by
  default and lowers on the opt-out; QASM 3 / JSON succeed), the preset
  stage-composition pin (the stage-0 pass leads exactly when a constrained
  coupling map or a basis is present, absent otherwise), and the
  untranslatable-gates pin (preset pipelines now lower the three ops to the
  basis; the translator itself still throws, naming the gate, when driven
  directly without the stage-0 pass).

### Results

- 1976 tests across 160 suites, 1973 passed (21.5 s, WSL/Clang). The 3
  failures are deliberate: they pin the routed end-to-end contract for the
  lowered ops, which a newly-found transpiler bug breaks (the stage-0
  lowering emits CCX, and routing can place a 3-qubit gate only when all its
  wire pairs are adjacent — impossible on triangle-free coupling maps). The
  bug is tracked for the next patch release; the tests stay red until it
  ships.

## [R.1.18.0] - 2026-07-18

Feature release: the first-class `MCX` / `MCP` / `PERMUTATION` instructions
become representable in QASM 3, JSON, and the transpiler (previously every
affected path failed loud). Closes #52. Also ships the first increment of the
CI track (#62).

### Added

- Exact gate-level lowering core for the three structured ops (internal,
  shared by the transpiler pass and the exporters): `MCP` via the
  Barenco-style lambda/2 recursion; `MCX` with k >= 3 controls via an
  H-conjugated multi-controlled phase with borrowed-wire halving (k <= 2
  stays X / CX / CCX); `PERMUTATION` via a SWAP network when the basis map
  is a pure wire relabeling and via exact transposition synthesis
  (CX-fan-conjugated pattern-controlled MCX) for general maps. All
  constructions are ancilla-free, algebraically exact, and propagate
  classical conditions onto every emitted gate.
- `HighLevelDecompose` transpiler pass (stage 0, ahead of layout/routing).
  Preset pipelines compose it at every optimization level exactly when the
  lowering is required: a constrained coupling map or a non-empty
  `basis_gates` list. Unconstrained, basis-free transpiles keep the ops
  native for the backends; compose the pass manually for unconditional
  lowering.
- QASM 3 export: `MCX` emits `ctrl(k) @ x`, `MCP` emits `ctrl(m-1) @ p`
  (degenerate forms fall back to `x` / `p`); `PERMUTATION` is always lowered
  at export (QASM 3 has no permutation primitive). The QASM 3 parser now
  accepts the `ctrl(n) @` counted-modifier form (composing with bare
  `ctrl @`) and resolves wide control stacks to first-class instructions
  instead of dense fallback matrices: `ctrl^k @ x -> MCX` (k >= 3),
  `ctrl^k @ p -> MCP` (k >= 2, `inv` / `pow` folded into the angle).
- QASM 2 export: new `QasmExportOptions` parameter on `to_qasm2()`. Default
  behaviour is unchanged (the three ops throw: OpenQASM 2.0 has no faithful
  encoding); setting `decompose_unrepresentable` lowers them to standard
  gates at export time without modifying the circuit.
- JSON: lossless round-trip for all three ops. The `permutation` basis-index
  map is a first-class field, and `mcx` / `mcp` / `permutation` reverse-map
  entries restore the exact instruction types on import.
- GitHub Actions CI (first increment): build + test matrix
  `[GCC 13, Clang 18] x [Debug, Release]` on Ubuntu 24.04 with a dependency
  cache, running the full suite; README status badge added. Later increments
  (more platforms, coverage, lint, release automation) tracked in #62.

### Changed

- `preset_pass_manager` now consumes its coupling-map argument (previously
  composition ignored it): together with `basis_gates` it decides the
  stage-0 composition above.
- `BasisTranslator` error hints for the three ops now point at
  `HighLevelDecompose`; in preset pipelines the ops no longer reach the
  translator at all.
- Docs: QASM, transpiler, circuit, and gates pages updated for the new
  behaviour; project docs no longer carry release-number annotations.

### Results

- 1944 tests across 158 suites, 1941 passed (22.4 s, WSL/Clang). The 3
  failures pin contracts this release deliberately changed (export /
  serialisation throws for the three ops, preset stage composition, and
  translator reachability); those tests are updated in the R.1.18.1 test
  release alongside its new suites.

## [R.1.17.2] - 2026-07-18

Patch release fixing uncompilable LaTeX circuit drawings.

### Fixed

- LaTeX (Quantikz) circuit drawings now compile under pdflatex. The pretty
  parameter formatter emits the UTF-8 glyphs pi (U+03C0) and middle dot
  (U+00B7); the LaTeX renderer previously wrapped those raw bytes in
  `\text{...}`, which pdflatex rejects ("Unicode character not set up for use
  with LaTeX"). The renderer now translates the known glyphs to math-mode
  control sequences (pi -> `\pi`, middle dot -> `\cdot`, dagger U+2020 ->
  `^\dagger`) and emits them in math mode. Pure-ASCII parameter suffixes (the
  raw `%.4f` format) keep the prior `\text{...}` path, so their output is
  unchanged; the ASCII, SVG, and HTML renderers keep the literal glyph. A
  regression suite asserts `\pi` / `\cdot` appear and that no raw non-ASCII
  byte survives in the LaTeX output. Closes #65.

### Results

- 1944 tests across 158 suites, all passed (23.6 s, WSL/Clang).

## [R.1.17.1] - 2026-07-18

Test-suite release covering the R.1.17.0 performance wave (`.1` slot: tests
only, no feature or fix code). All three suites drive the PUBLIC surface only
(`StatevectorSimulator::Options` / `run()` / `DensityMatrix` methods); the
fusion pre-pass, the hardware auto engagement point, and the density-matrix
superoperator builder are observed through behaviour, never exposed. Fused-path
tests FORCE engagement (`fusion_threshold = 1`) so fusion is exercised at
n = 3..10 rather than passing vacuously below the auto point, and bit-identity
is used as the sharp detector of wrongful engagement.

### Tests

- `tests/test_r1171_sv_fusion.cpp` -- suite `R1171SvFusion` (19 tests):
  fused-vs-unfused equivalence (per-amplitude 1e-12 + fidelity) on a dense
  6-qubit circuit and across `fusion_max_qubit` {2..6}; disjoint, overlapping,
  and explicit-`UNITARY`-member support growth; BIT-IDENTITY where it is the
  contract (single-member blocks, `fusion_enable = false`, the >= 17 auto
  floor at n = 10, and sub-threshold non-engagement); the LSB convention
  through the fused path with non-symmetric values (K = 5 giving `amp[5]` and
  the `"0101"` counts key, and a fused QFT/IQFT round trip peaking at m = 11);
  flush and strategy preservation (terminal and feedforward seeded counts,
  mid-circuit `RESET`, `MCX`/`MCP`/`PERMUTATION` passthrough, and the
  shots == 0 single trajectory); the Options validation surface
  (`fusion_max_qubit` outside [2, 6] and `fusion_threshold` < 0 yield an error
  `Result`, not a throw to the caller); and `apply_instruction` being
  unaffected by any Options fusion setting.
- `tests/test_r1171_hw_info.cpp` -- suite `R1171HwInfo` (3 tests):
  `hw::llc_bytes()` determinism and caching, a cross-platform plausibility
  envelope (no hardcoded sizes; the detected value is printed for the CI log),
  and the auto-threshold clamp arithmetic computed test-side (the implied
  engagement point is >= 17 qubits at or above the 1 MiB floor, on any machine).
- `tests/test_r1171_dm_superop.cpp` -- suite `R1171DmChannelSuperop`
  (15 tests): `apply_kraus` and `apply_channel_superop` checked against an
  INDEPENDENT per-operator reference (rho' = sum_k K_k rho K_k^dagger, built
  from embed/matmul/dagger); the non-symmetric LSB convention (amplitude
  damping on qubit 0 vs qubit 1); the k = 1 and k = 2 stride / bit-reversal
  bridge (adjacent, non-adjacent, and top-qubit pairs); reversed-operand
  asymmetry; trace and Hermiticity preservation across the CPTP channels;
  empty-operator annihilation (pinning the current contract); the `RESET`
  channel against an analytic endpoint; superoperator size validation; the
  identity-superoperator no-op; operator-count independence of the fused
  superoperator; and noisy `run()` seeded determinism on both the evolve-once
  and per-shot execution paths.

### Results

- 1940 tests across 158 suites -- all passed (21.2 s, WSL/Clang).

## [R.1.17.0] - 2026-07-17

Simulator performance wave (#50, #51): statevector gate fusion with a
hardware-derived engagement point, and density-matrix Kraus channels applied
as fused superoperators. Headline movements on the published comparison run
(`docs/Benchmarks.md`, 2026-07-17, parity 7/7 PASS): noisy DM at n=10 is
16x faster than R.1.16.1 (961 ms -> 59 ms) and now ahead of Aer; the
large-n statevector gap narrows materially (qv n=22 is 3.3x faster than
R.1.16.1); circuits below the fusion engagement point execute bit-identically
to earlier releases.

### Added

- Statevector gate fusion (#50): a `run()` pre-pass greedily merges
  consecutive fusable gates while their support union stays within
  `fusion_max_qubit`, composes each block into a dense 2^k x 2^k unitary
  through the simulator's own dispatch (every gate type composes exactly),
  and applies it as one `apply_unitary` stride pass. `MEASURE` / `RESET` /
  `BARRIER`, conditioned instructions, unresolved parameterised gates, and
  the structured fast-path ops (`MCX` / `MCP` / `PERMUTATION`) are never
  fused -- they flush the block and pass through verbatim, so semantics and
  the execution-strategy classification are untouched by construction. The
  per-shot trajectory path builds the fused plan once and reuses it across
  shots.
- Hardware-derived fusion engagement: fusion trades sweep count for
  arithmetic per amplitude, which pays only once the statevector outgrows
  one last-level-cache instance (measured on a 32 MiB-L3 part: fusing a
  state equal to the LLC instance ran 3.3x slower, twice the LLC 2.7x
  faster, cache-resident sizes up to 15x slower). The engagement point is
  therefore the first n with 16*2^n bytes above one L3 instance, detected
  at runtime; 32 MiB is assumed when undetectable, erring toward engaging
  later. New `StatevectorSimulator::Options` fields with Qiskit Aer parity
  names: `fusion_enable` (default true), `fusion_threshold` (0 = the
  hardware-derived auto point; explicit values pin it), `fusion_max_qubit`
  (default 5, validated in [2, 6]). Invalid values produce an error
  `Result`, never silent clamping.
- `lindblad::hw::llc_bytes()` (`include/lindblad/hw_info.hpp`,
  `src/hw_info.cpp`): best-effort runtime detection of one L3 instance's
  size (Linux `sysconf` with sysfs fallback, Windows
  `GetLogicalProcessorInformation`, macOS `sysctl`), returning an explicit
  0 for unknown. Per-instance rather than package total by design: on
  multi-CCD parts a thread's working set lives in its own CCD's L3 slice.
- `DensityMatrix::apply_channel_superop(S, qubits)`: public single-sweep
  application of a k-qubit channel given as a 4^k x 4^k superoperator in
  the external LSB-first convention (size-validated, bridged internally by
  four-sub-index bit reversal).

### Changed

- `DensityMatrix::apply_kraus` (#51) now builds the channel's superoperator
  S = sum_k conj(K_k) (x) K_k once and applies it in a single pass over
  vectorised k-qubit sub-blocks of rho -- cost independent of the operator
  count m (previously m ket + bra sweeps of the full rho and two dim^2
  scratch allocations per call; a 16-operator 2-qubit depolarizing channel
  cost ~48 sweeps per noisy cx). The noisy-simulation plan in
  `DensityMatrixSimulator::run()` precomputes each instruction's
  superoperator at plan time, so both execution paths (evolve-once and
  per-shot trajectories) pay zero per-call setup. Seeded sampling paths are
  unchanged: identical seeds produce identical counts.
- `docs/api/simulators.md`: statevector Gate Fusion section (engagement
  rule, options, override semantics) and the density-matrix Kraus/
  superoperator sections rewritten to match; Options field references
  updated.
- `docs/Benchmarks.md`: regenerated from the 2026-07-17 comparison run
  (49 paired workloads, result parity 7/7 PASS).

### Results

- 1903 tests across 155 suites -- all passed (22.8 s, WSL/Clang).

## [R.1.16.1] - 2026-07-16

Test-suite release closing out the R.1.16.0 MPS accuracy fix (`.1` slot:
tests only). The R.1.16.0 diagnostic probes are retired IN PLACE (visible
`#if 0` blocks preserving the investigation verbatim -- most of that
release's validation was internal, and none of it is obfuscated) with the
regression suites written below them in the same files, plus a qudit MPS
stress pack covering the coverage class the investigation found missing.

### Tests

- `tests/test_diag_r1160_mps_shor.cpp` -- suite `R1161MpsShor` (12 tests)
  below the retired probes:
  - state exactness at EVERY stage of the 13-qubit period-finding circuit
    (fidelity 1.0 against the statevector reference at prep, after each of
    the nine PERMUTATIONs, and through the IQFT in quarters; truncation
    error below 1e-24; final bond dimension exactly the analytic Schmidt
    rank 4). This encodes the investigation's central lesson: a
    rank-3-damaged state still recovered Shor's order on 5/5 seeds, so
    order recovery alone is not an acceptance criterion.
  - order recovery r = 4 on BOTH backends across five seeds (the upgraded
    R.1.13.1 anchor), the 13-qubit sampler pinned against its own state's
    exact eval-register marginal (support exactly 4, peaks exactly 0.25,
    TVD within the sampling-noise bound), and a d=2 qudit-MPS twin of the
    exact failing scenario asserted at fidelity 1.0 as a canary for the
    unguarded qudit truncation pattern.
  - both Eigen 3.4.0 defect reproducers as standing assertions (the poison
    theta's kept rank-4 slice must stay clean and reconstruct exactly; the
    36x36 Simon matrix's JacobiSVD reference spectrum); BDCSVD legs stay
    print-only so an upstream fix becomes visible instead of silently
    passing.
  - `svd_truncate`'s fail-loud contract: NaN injected through the public
    tensors member must make the next two-qubit gate throw, never
    propagate.
  - breadth exactness at the n=12 unconditional regime (chi = 64 = 2^(n/2),
    so NO state can exceed the cap): a fully swap-routed long-range GHZ
    (flat rank-2 spectrum, final chi asserted == 2), a 10-layer Clifford
    ladder (stabilizer states: exactly the flat degenerate spectra that
    broke Eigen, at every cut), and a 16-layer dense brickwork.
  - the Gram fallback route's mathematics validated standalone on both
    reproducer matrices (rank, kept-slice cleanliness, truncated
    reconstruction, and the Frobenius-norm identity BDCSVD violates).
- `tests/test_diag_r1160_strictfp.cpp` -- suite `R1161StrictFP` (5 tests):
  strict-FP twins of the reproducer and Gram-route assertions, pinning all
  of the above as flag-independent facts (a future Eigen or flag change
  diverging the fast/strict pair is the first warning), plus the library's
  own evolution through the original poison region asserted by FIDELITY --
  finiteness-only checking is precisely what a finite-but-wrong state
  slipped past during the diagnosis.
- `tests/test_r1161_qudit_mps_stress.cpp` (NEW) -- suites
  `R1161QuditStress` / `R1161QuditFrontier` (5 tests): the missing qudit
  coverage class, driven entirely through the gate-path two-site SVD split
  (never the dense constructor). Asserted in the exact-bond regime:
  flat-spectrum GHZ chains at d=3/n=8, d=5/n=7, d=6/n=6 over long-range
  SUM gates; QFT-style ladders including the chi = 64 bond EDGE (d=2,
  n=12); and a 168-gate deterministic chain at d=3/n=7. Frontier probes
  with printed verdicts: a Simon-family state one size beyond the R.1.11.2
  case (clean round trip, fidelity 1.0) and a deliberately beyond-regime
  run (chi_max 81 > cap 64) that reports truncation's fidelity cost (0.38,
  legitimate) while asserting truncation never produces non-finite
  garbage. Verdict: no qudit manifestation of the Eigen defect family was
  found; the latent-pattern tracking note is now backed by targeted
  evidence rather than absence of testing.
- `tests/CMakeLists.txt` -- new file registered; diagnostic block comments
  updated to describe the retired-probes + live-suites layout.

### Results

- 1903 tests across 155 suites -- all passed (WSL/Clang).

## [R.1.16.0] - 2026-07-16

MPS accuracy fix (#44): the MPS backend failed to recover Shor's order at
13 qubits even though bond dimension 64 is mathematically exact there. Eight
instrumented diagnostic runs located the root cause far from the original
suspects: **Eigen 3.4.0's SVD routines return corrupt factorisations on
degenerate rank-deficient complex matrices** (the two-site tensors Shor-style
circuits produce), in failure shapes that morph with tiny input and codegen
perturbations. The fix makes MPS truncation verify everything and never
trust the SVD backend. The full diagnostic instrumentation ships in-tree as
tests -- deliberately visible, since most of this release's testing was
internal; the probes will be commented out (not removed) in R.1.16.1 with
the regression suite written below them in the same files.

### Fixed

- MPS Shor order recovery at 13 qubits (#44): `find_order(2, 15, 9, mps)`
  now returns r = 4 on every seed with state fidelity 1.0 at every circuit
  cut (previously NaN states and garbage counts with no error). Root cause,
  established by strict-FP/fast-math twin experiments over identical
  matrices: two distinct Eigen 3.4.0 defects, both reproduced under strict
  IEEE floating point, i.e. genuine Eigen bugs, not compiler-flag artifacts
  -- (1) JacobiSVD emits garbage on degenerate rank-deficient inputs (NaN
  null-space singular vectors in both FP models; with fast-math codegen the
  corruption can reach the KEPT channels as wrong-but-finite data), and
  (2) the BDCSVD inaccuracy first found in R.1.11.2 reproduces
  bit-identically under strict FP (spectrum/norm violation on a 36x36
  degenerate complex matrix). Standalone reproducers for both now live in
  `tests/diag_r1160_matrices.hpp`.
- `MPSState::svd_truncate` rewritten as SELECT -> VERIFY -> FALLBACK ->
  THROW: singular values selected by bit-level-finite comparison (immune to
  ordering corruption; fast-math folds NaN comparisons), the kept
  factorisation verified against the Frobenius identity
  `|M - U_k S_k V_k^H|_F^2 = sum(discarded sigma^2)` (one rank-slice GEMM;
  every observed failure mode violates it, including the wrong-but-finite
  kept vector that no finiteness check can see), a Gram-route
  eigendecomposition fallback (`M^H M` / `M M^H` + SelfAdjointEigenSolver,
  partner factor built only for kept sigmas) verified the same way, and a
  loud `std::runtime_error` if both routes fail. An MPS run can no longer
  silently propagate a corrupt tensor.
- `MPSState::truncation_error()` is no longer poisoned into NaN by
  non-finite discarded singular values, now includes finite below-cutoff
  discarded weight, and is committed only after verification succeeds.

### Added

- `tests/diag_r1160_matrices.hpp` plus the `DiagR1160MpsShor` and
  `DiagR1160StrictFP` suites (10 tests, 2 suites): permanent standalone
  reproducers for both Eigen defects and the full diagnostic
  instrumentation (stage-sweep fidelity/truncation probe, per-instruction
  NaN bisection with swap-chain zoom, sampler-vs-own-state check, a d=2
  qudit-MPS twin of the exact failing scenario, end-to-end order recovery
  across seeds, and fast-math vs strict-FP SVD twins over identical
  matrices).
- `tests/CMakeLists.txt`: the strict-FP twin TU is compiled
  `-fno-fast-math` via a per-source property -- Eigen is header-only, so
  each translation unit's flags govern its own SVD instantiation; this
  mechanism is what let the diagnosis separate Eigen defects from
  compiler-flag effects.

### Changed

- `src/simulators/mps_sim.cpp` is compiled `-fno-fast-math` (per-source
  CMake property, following the vendored-NLopt precedent): numerical
  algorithms with convergence and degeneracy logic need IEEE semantics,
  while the simulator kernel TUs keep fast-math. Under fast-math codegen
  the Eigen corruption could reach the kept singular channels as
  finite-but-wrong data, which no output check can detect.
- Measured cost of the verified truncation (bench_compare_mps spot run vs
  the published 2026-07-12 numbers): 28-42% added wall time on the MPS
  benchmark domain; the MPS advantage over Qiskit Aer compresses from
  10-23x to roughly 10-16x, still ahead on every workload. Accepted
  deliberately -- correctness outranks performance -- with a verification-
  cheapening design (cheap screens plus randomised residual probes) queued
  for the R.1.17 performance wave.
- `docs/api/simulators.md`: the MPS section documents the verified
  truncation contract (selection, Frobenius-identity verification, Gram
  fallback, fail-loud throw, `truncation_error()` semantics, strict-FP TU).
- Qudit MPS is intentionally UNCHANGED: it carries the same unguarded
  truncation pattern, but a d=2, 13-site twin probe running the exact
  failing scenario stays at fidelity 1.0, and no qudit test exhibits the
  defect. It is tracked as a latent-pattern item rather than fixed
  speculatively.

### Results

- 1890 tests across 152 suites -- all passed (20.7 s, WSL/Clang
  `-march=native`, R.1.16.0 banner). (Section added in the R.1.16.1
  commit)

## [R.1.15.1] - 2026-07-12

Test-suite release for the R.1.15.0 transpiler correctness wave (`.1` slot:
tests only). Pins the contracts behind #47/#48/#49 so any future routing,
preset-composition, or basis-translation change that breaks them fails in
ctest. Also corrects one stale doc comment: `QuantumCircuit::mcx()` claimed
the transpiler decomposes MCX to a CX/CCX ladder, which is not implemented --
`BasisTranslator` throws on MCX under a non-empty basis and SABRE routes it
only when every wire pair is already adjacent.

### Tests

- `tests/test_r1151_routing_regression.cpp` -- 21 tests across five suites:
  - Expansion (#47): circuits SMALLER than the coupling map route on
    line/grid/heavy-hex(27) at every optimisation level with output width
    equal to the device width and coupling-legal 2q gates. At levels 0-1
    the contract is pinned EXACTLY at the unitary level:
    `U_routed x U_original^dagger` must be a phase-times-permutation matrix
    (routing only inserts SWAPs; it never changes physics). At all levels a
    sorted-probability-spectrum relabeling check covers SabreLayout, which
    conjugates by its wire relabeling rather than left-multiplying. A
    NON-symmetric basis state (K=5) prepared behind routing-forcing
    DIAGONAL cz gates keeps its exact clbit key "0101" end-to-end at every
    level (per the project convention rule, symmetric outcomes would mask
    ordering bugs), a GHZ superposition samples only its two keys, and
    circuits wider than the device throw from `transpile()` and from each
    layout/routing pass individually.
  - Determinism: transpiling the same input twice yields field-identical
    instruction streams across three topologies and all four levels.
  - Presets (#48): the stage table is pinned by pass names -- exactly one
    layout pass and ONE routing pass per level, `SabreLayout` first at
    level >= 2, `BasisTranslator` composed iff `basis_gates` is non-empty
    and always last; `optimization_level` outside 0..3 throws from both
    `preset_pass_manager` and `transpile()`; an unroutable circuit
    (disconnected coupling islands) throws instead of hanging, and at
    level >= 2 the error message's "SABRE layout" prefix proves the layout
    stage now runs first.
  - initial_layout: a valid layout is honoured (zero SWAPs when the
    interaction is adjacent under it); a PARTIAL layout on an expanded DAG
    is completed deterministically with the unused physical slots in
    ascending order (exact CX placement pinned); out-of-range, negative,
    duplicate, and oversized layouts throw.
  - Basis (#49): with a non-empty basis the transpiled output contains
    ONLY basis gates at every level, stays hardware-legal after
    translation, and preserves semantics; the emitted 1q type follows the
    caller's u/u3 naming; native gates pass through untouched;
    untranslatable inputs throw naming the gate (`mcx` -- with the
    empty-basis no-throw counterpart pinning "translation is composed iff
    basis_gates is non-empty" -- `unitary`, an unbound symbolic `rx`, and
    a basis from which cx+u3 are unreachable); classical conditions are
    propagated onto every decomposed instruction, and a feedforward
    circuit (measure + conditional X) samples its deterministic key
    through the full pipeline at every level.
  Deliberately NO hardcoded golden SWAP counts: determinism is asserted by
  double-run stream equality and correctness by unitary/measurement
  semantics; golden counts would pin heuristic scores that are not part of
  the public contract.
- `tests/CMakeLists.txt` -- suite registered in `LINDBLAD_TEST_SOURCES`.

### Results

- 1880 tests across 150 suites -- all passed (23.7 s, WSL/Clang
  `-march=native`).

## [R.1.15.0] - 2026-07-12

Transpiler correctness wave: fixes the three defects surfaced by the R.1.14
comparison suite -- SABRE frozen-slot (#47), cumulative preset routing order
(#48), silently ignored `basis_gates` (#49) -- plus the fail-loud gaps found
in their blast radius.
The comparison benchmark drops its R.1.14 workarounds, so the transpiler
domain now measures the full pipeline end-to-end against Qiskit.

### Fixed

- SABRE frozen-slot defect (#47): both layout passes now expand the circuit
  to device width by identity embedding (`TrivialLayout` and `SabreLayout`
  share the same output invariant, `n_qubits == n_physical_qubits`), so
  circuits SMALLER than the coupling map are routable -- every physical slot
  holds a (possibly idle) logical wire and idle-wire SWAPs are legal, as in
  Qiskit after ancilla allocation. Previously the occupied slot set was
  frozen at the initial layout image while the heuristic scored distances
  through slots that could never be entered; on degree-sparse maps
  (heavy-hex) routing thrashed until the SWAP-budget guard threw a
  misleading "disconnected components" error.
- `transpile()` / the preset pipelines honour `basis_gates` (#49):
  `BasisTranslator` is composed as the FINAL stage of every level when
  `basis_gates` is non-empty (it was composed into no level, making the
  parameter a silent no-op). The translator now verifies its output -- every returned gate is in
  the target basis or `std::invalid_argument` is thrown naming the offending
  gate (`MCX`/`MCP`/`PERMUTATION` until their lowering ships, `UNITARY`,
  unbound parameterised gates, and bases that omit the cx+u3 targets).
- `BasisTranslator` silently DROPPED classical conditions when decomposing a
  conditioned gate (latent until composition). Conditions are now propagated
  onto every emitted instruction -- exact, since the decompositions are
  unitary-only and never modify clbits.
- `SabreLayout` could loop forever on unroutable input: its internal SABRE
  search lacked the SWAP-budget guard `SabreSwap` already had. It matters now
  that `SabreLayout` runs first at level >= 2; unroutable circuits throw
  `std::runtime_error` on both paths.
- Undefined behaviour on circuits wider than the device (out-of-range
  distance-matrix indexing) in both layout passes and `SabreSwap`: now a
  `std::invalid_argument` with the circuit and device sizes.
- `preset_pass_manager` accepted any level: -1 returned an EMPTY manager
  (silent identity transpile) and >= 4 silently behaved as 3; levels outside
  0..3 now throw `std::invalid_argument`.
- `SabreSwap` silently ignored a wrong-sized `ctx.initial_layout` and
  produced undefined behaviour on out-of-range or duplicate entries; layouts
  are now validated (throws) and a partial layout is completed
  deterministically with the unused physical slots in ascending order.
- `tools/bench_report.py` is now tracked. R.1.14.0 shipped public
  documentation (`docs/BuildAndTest.md`, the generated `docs/Benchmarks.md`)
  and R.1.14.1 a committed test suite (`tests/tools/test_bench_report.py`
  plus its ctest registration) that reference the script, but the entire
  `tools/` directory was gitignored -- public clones could not regenerate
  the benchmark report and the referenced script did not exist for them.
  That was a mistake; the report generator is part of the published
  benchmark workflow and now ships with it. The rest of `tools/` remains
  maintainer-local by design.

### Changed

- Preset levels compose per STAGE, non-cumulatively (#48): one layout choice,
  one routing pass per level. Level >= 2 uses `SabreLayout` in the layout slot
  instead of appending after the level-0 `TrivialLayout` + `SabreSwap` block,
  which had routed the unexpanded DAG first and forced SABRE layout to
  re-route an already-SWAP-laden circuit. Basis translation, when composed,
  is always last -- the optimisation passes are basis-oblivious
  (`Optimize1qGates` emits U/RY/RZ, `ConsolidateBlocks` emits RXX/RYY/RZZ),
  so any earlier slot would break the basis guarantee they follow.
- Transpiled output width now equals the device width when a coupling map is
  present (Qiskit parity); measurement/clbit mapping is unaffected.
- `BasisTranslator` emits the `u` gate type when the basis names `u` without
  `u3` (same 3-parameter gate, caller's naming).
- `PassManager`, `preset_pass_manager`, and `transpile()` moved from
  `optimize_1q.cpp` to the new `src/transpiler/preset_pass_manager.cpp`
  (pipeline composition is not a 1-qubit-optimisation concern); no behaviour
  change from the move itself.
- `benchmarks/bench_compare_transpiler.cpp` / `aer_bench.py`: the R.1.14
  workarounds are reverted -- the transpiler domain now routes n=22 circuits
  onto the 25/27-slot maps (exercising the expansion path) and both engines
  translate into the same `{cx, u3}` basis, so the quality counters compare
  CX against CX across the full pipeline.
- `docs/api/transpiler.md` -- affected sections rewritten: stage-table preset
  composition, shared layout invariant, the `BasisTranslator` contract with
  the real supported/throwing decomposition lists (the old text wrongly
  claimed MCX support), `transpile()` output-width and basis semantics,
  `initial_layout` validation, and pitfalls.
- `docs/BuildAndTest.md` -- documented the benchmark cadence policy: the
  comparison suite is NOT rerun for every release; `docs/Benchmarks.md`
  carries the version stamp of the run that produced it, which may lag the
  current release.

## [R.1.14.1] - 2026-07-10

Test-suite release for the R.1.14.0 comparison benchmark suite (`.1` slot:
tests only). Guards the committed corpus, the loaders every benchmark binary
depends on, and the report generator, so a regression in any of them fails in
ctest instead of silently invalidating published numbers. Also corrects a
figure in the R.1.14.0 entry below: the committed corpus holds 40 gate-only
QASM2 circuits (47 files in total, including the observable and
coupling-graph files).

### Tests

- `tests/test_r1141_corpus.cpp` -- structural: every committed corpus circuit
  parses via `from_qasm2`, is gate-only (measurement is appended by each
  engine at run time, never stored), and declares the qubit count its
  filename names (grover files declare 2s-3 for search width s); the
  benchmark-registered file inventory exists; `measure_all` appends exactly
  one measurement per qubit; missing corpus files fail loudly with the
  regeneration hint; coupling edge lists load symmetrised and connected with
  exact node and edge counts; Heisenberg observable files carry the exact
  3(n-1)+n term structure and reproduce the analytic ground-state expectation.
- `tests/test_r1141_corpus_semantics.cpp` -- behavioural anchors against
  independent references: grover_n8 concentrates above 90% on its
  NON-symmetric marked state with all v-chain ancillas restored to |0> (the
  same anchor the cross-engine parity gate relies on); qft_n8 matches its
  closed-form product state on a non-symmetric input, computed from first
  principles in the test (the corpus QFT is the ascending-loop variant,
  deliberately anchored to its own closed form rather than to
  `QFT::build_circuit`, a different operator); clifford_n8 runs on the
  tableau backend and agrees with the statevector backend within the
  sampling-noise total-variation bound.
- `tests/tools/test_bench_report.py` -- nine cases for `tools/bench_report.py`
  against synthetic fixtures: end-to-end exit codes (clean run, parity
  failure exits 2 and stamps the warning banner, stale version exits 1
  without a report), iteration-fallback median, unpaired-workload
  placeholders, and direct unit tests of the total-variation distance and
  the PASS/WARN/FAIL threshold bands.
- `tests/CMakeLists.txt` -- registers the two gtest suites (benchmarks
  include dir + corpus path definition for the test target) plus two new
  ctest entries: `bench_report_tools` (whenever a Python3 interpreter is
  found) and `bench_validate_smoke` (runs the result-parity validator when
  benchmarks are enabled).

### Results

- 1859 tests across 145 suites -- all passed (22.0 s, WSL/Clang
  `-march=native`), plus `bench_report_tools` (9 Python cases) and
  `bench_validate_smoke` at the ctest level.

## [R.1.14.0] - 2026-07-10

Head-to-head comparison benchmark suite: Lindblad vs Qiskit / Qiskit Aer on a
shared QASM2 corpus, with a generated, correctness-gated results page. Both
engines run natively (Google Benchmark vs a mirrored-protocol Python harness)
at out-of-box settings; no timing table is published unless both engines
provably compute the same answers.

### Added

- `benchmarks/compare/` -- the shared corpus and the Qiskit half of the suite:
  `gen_circuits.py` (deterministic, seeded generator) plus **40(edited in R.1.14.1)** committed
  gate-only QASM2 circuits (layered scaling, QFT, QV-style random, ccx-lowered
  Grover with a non-symmetric marked state, Clifford ladders, measure-free
  ansatz), Heisenberg observable files (Lindblad LSB-first Pauli order,
  documented for Qiskit label reversal), coupling-graph edge lists (27-qubit
  line, 5x5 grid, 27-qubit heavy-hex) consumed by BOTH engines, and
  `aer_bench.py` (mirrored warmup/repetition/median protocol, validation mode,
  per-domain filters) with `requirements.txt`.
- `benchmarks/bench_compare_{sv,dm,mps,clifford,transpiler,estimator}.cpp` --
  the Lindblad half (Google Benchmark, JSON output, corpus path baked in via
  `LINDBLAD_BENCH_QASM_DIR`); registered in `benchmarks/CMakeLists.txt`.
- `benchmarks/bench_validate.cpp` -- cross-engine result-parity gate:
  8192-shot count distributions compared by total-variation distance against
  a sampling-noise-aware threshold, estimator expectation agreement to 1e-6,
  and a `LINDBLAD_VERSION_LABEL` stamp so stale binaries are refused. The
  Grover entry peaks on a non-symmetric marked state, so the gate doubles as
  an end-to-end qubit-ordering convention check between the engines.
- `tools/bench_report.py` -- merges both engines' JSON into
  `docs/Benchmarks.md` with per-workload speedups and environment capture;
  exits nonzero and stamps a warning banner on any parity failure.
- `docs/Benchmarks.md` -- generated results page. First recorded run: 49/49
  workloads paired, parity all-PASS (Ryzen 9 7900X, WSL/Clang,
  `-march=native`; qiskit 2.5.0, qiskit-aer 0.17.2).

### Changed

- `docs/BuildAndTest.md` -- new "Comparison Benchmarks (vs Qiskit / Qiskit
  Aer)" section with the full command sequence; benchmark inventory updated.
- `README.md` -- `docs/Benchmarks.md` added to the documentation table.

### Known Issues

- The transpiler comparison is constrained to circuits sized exactly to their
  coupling map, compared routing-only (no basis translation on either side):
  routing circuits SMALLER than the map trips a SABRE swap-candidate defect
  (the occupied physical set is frozen at the initial layout, and the distance
  heuristic thrashes on sparse maps until the SWAP-budget guard throws), and
  `transpile()` currently does not apply `basis_gates` (`BasisTranslator` is
  not composed into any preset level). Filed as GitHub issues; both target a
  dedicated fix release with a routing regression suite, after which the
  benchmark constraints will be lifted.

### Results

- 1849 tests across 143 suites -- all passed (22.2 s, WSL/Clang
  `-march=native`). No test changes in this release.

## [R.1.13.1] - 2026-07-08

Test-suite release for the R.1.13.0 performance wave (`.1` slot: tests only; no
feature or fix code beyond two stale test assertions). Ten new suites assert the
R.1.13.0 changes against independent brute-force references over non-symmetric
inputs, so a convention or index bug cannot hide behind a symmetric test.

### Tests

- `test_r1131_structured_ops.cpp` — MCX/MCP/PERMUTATION: statevector kernels vs
  brute force, simulator dispatch, density-matrix native path, MPS fallback and
  the <= 2-control gate ladder, builder field population, validation throws,
  inverse (MCX self-inverse, MCP phase negation, PERMUTATION map inversion),
  `control()` of MCX equals CCX, and the QASM2/QASM3/JSON export loud-throw contract.
- `test_r1131_cow_matrix.cpp` — CowMatrix: read API, implicit const-vector view,
  copies share one buffer, assignment rebinds without touching other handles,
  value equality across distinct buffers, and that copying a circuit does not
  deep-copy the gate matrix.
- `test_r1131_estimator_grouping.cpp` — `group_pauli_terms`: grouped and ungrouped
  both converge to the exact expectation, each path is seed-deterministic, and a
  diagonal observable is exact under grouping.
- `test_r1131_mps.cpp` — `svd_method` defaults to Jacobi, the two-site GEMM
  contraction (adjacent and SWAP-chained) matches the statevector, GHZ sampling
  distribution, and BDC selection emits the broken-BDCSVD warning.
- `test_r1131_dm.cpp` — density-matrix rework: `apply_kraus` out-of-place vs an
  embedded sum-of-Kraus reference, per-shot buffer-reuse determinism, folded-phase
  `expectation_value_sparse` (including Y terms), `apply_permutation`, and
  `apply_mcp_phase`.
- `test_r1131_kernels.cpp` — RCCX single-pass vs the density-matrix dense matrix,
  RESET and MEASURE collapse, and both `apply_unitary` work-shape dispatch branches.
- `test_r1131_clifford.cpp` — terminal-measurement fast path vs the statevector
  sampler, `is_clifford` classification, and the reset general path.
- `test_r1131_qudit.cpp` — parallel `apply_1qudit` / `apply_2qudit` / `apply_kqudit`
  vs a serial reference above the OpenMP threshold, `QuditMPS::measure` sampler vs
  the dense distribution, and the qudit BDC warning.
- `test_r1131_algorithms.cpp` — Simon batch and per-sample recovery plus seed
  determinism, Grover MCX diffusion, and Shor's PERMUTATION oracle on the MPS
  fallback backend (8-qubit exact) plus `factorize(15)`.
- `test_r1131_transpiler.cpp` — `CouplingMap::distance_matrix` (BFS) vs known and
  shortest-path distances, and SABRE routing legality on line and grid maps.

### Fixed

- `tests/test_shor.cpp`: the two oracle tests still asserted the pre-R.1.13.0
  dense UNITARY oracle. `CircuitContainsUnitaryGates` becomes
  `CircuitContainsPermutationOracles` (exactly `n_eval` PERMUTATION and zero
  UNITARY instructions), and the now-vacuous `UnitaryGatesAreUnitary` becomes
  `PermutationOraclesAreBijections` (each oracle map is a size-`2^(1+n_target)`
  bijection with control-off sub-states fixed). Closes the single failure carried
  over from R.1.13.0.

### Known Issues

- The MPS backend does not recover Shor's order for N=15 on the 13-qubit
  period-finding circuit, even though bond dimension 64 is mathematically exact
  for any 13-qubit state (maximum Schmidt rank `2^6 = 64`, so no truncation can
  occur). The statevector backend recovers it. This is an accuracy gap in the MPS
  path, not a truncation limit; the PERMUTATION-oracle fallback is verified exact
  at 4 and 8 qubits. Targeted for R.1.13.2.

### Results

- 1849 tests across 143 suites, all passed (23.4 s, WSL / Clang, `-march=native`).

## [R.1.13.0] - 2026-07-07

Performance wave over the entire shipping library (audit
`local/audits/2026-07-06-r113-performance-audit.md`, 24 of 29 findings
implemented). The density-matrix and MPS simulators, the qudit layer, the
estimator, and the transpiler were reworked for speed without giving up
correctness; where a genuine accuracy or speed trade existed it is a
user-selectable option with the exact path as the default. Two structured-oracle
instructions (MCX, MCP, PERMUTATION) replace the dense per-iteration matrices in
Grover and Shor. Contains breaking changes (marked BREAKING below). The DAG
`substitute_node`/`remove_node` refactor (audit F-22) is deferred to its own
release: it has no in-tree callers and its correctness can only be verified
against the routing regression suite.

### Added

- `MCX`, `MCP`, and `PERMUTATION` instructions with builders `mcx(controls,
  target)`, `mcp(lambda, qubits)`, and `permute(perm, qubits)`. MCX and MCP are
  native two-amplitude/diagonal kernels; PERMUTATION applies a basis-index map
  as an O(dim) gather. All three are native in the statevector and
  density-matrix backends (no dense 2^k matrix); the MPS backend reduces MCX
  with <= 2 controls to X/CX/CCX and fails loud on the rest. Grover's diffusion
  now uses `mcx` and Shor's controlled modular multiplication uses `permute`.
- `SVDMethod` option on the qubit and qudit MPS (`MPSState::svd_method`,
  `QuditMPS::svd_method`). Jacobi (accurate) is the default; BDC is a faster
  opt-in that is CURRENTLY BROKEN (Eigen BDCSVD defect, R.1.11.2) and emits a
  loud one-time runtime warning when selected.
- `Estimator::Options::group_pauli_terms` (default true): groups qubit-wise
  commuting observable terms so they share measurement runs (all Z/I terms
  collapse into one run). Set false to restore the pre-R.1.13 one-run-per-term
  sampling (byte-identical seeded stream).
- `Simon::solve(..., bool batch_shots = true)`: draws all equation samples from
  one batched simulation; false restores the pre-R.1.13 per-sample loop.
- Benchmark sources `benchmarks/bench_qudit_sv.cpp`, `bench_qudit_dm.cpp`,
  `bench_scaling.cpp` (standard circuit across all four backends).

### Changed

- BREAKING: `Instruction::matrix` is now a copy-on-write `CowMatrix` (shared,
  immutable buffer) instead of `std::vector<Complex128>`, so Instruction copies
  no longer deep-copy 2^k x 2^k gate data. Read call sites are source-compatible
  (implicit conversion to `const std::vector<Complex128>&`); code that mutated
  the matrix in place must assign a fresh vector instead.
- Density-matrix simulator: `apply_gate` rewritten as an OpenMP row-block AXPY
  over contiguous rows (was serial column-strided); `apply_kraus` is out of
  place (no per-Kraus 4^N restore copy); noise and gate matrices are resolved
  once per circuit instead of per shot (`errors_for_gate` no longer deep-copies
  Kraus operators per call); one density-matrix buffer is reused across shots
  (via a new `DensityMatrix::initialize()` that resets the matrix to
  `|0..0><0..0|` in place); `expectation_value_sparse` uses folded per-term
  phase + popcount parity + an OpenMP reduction.
- MPS sampling: environment contractions are the two-stage O(chi^3) form (were
  O(chi^4)); terminal-measurement sampling computes the shot-invariant right
  environments once and samples each shot read-only (no per-shot MPS copy);
  the two-site gate contraction is a single zero-copy Eigen GEMM. `QuditMPS`
  measurement uses the same sequential-environment sampler instead of
  contracting to a dense d^n statevector.
- Statevector: the MEASURE/RESET/trajectory collapse is one shared OpenMP
  helper; `apply_unitary` parallelises by total work so large-k oracles no
  longer run serially; `RCCX` is one three-level-stride kernel pass instead of
  a nine-kernel ladder.
- Estimator sampling: qubit-wise-commuting term grouping (see
  `group_pauli_terms` above). This changes seeded byte output versus R.1.12
  (statistically identical); seeds reproduce within a version, not across.
- Qudit statevector: `apply_1qudit`/`apply_2qudit`/`apply_kqudit` are now
  OpenMP-parallel.
- Clifford simulator: terminal-measurement circuits run the gate pass once and
  sample each shot from a copy of the stabilizer tableau.
- Transpiler: `CouplingMap::distance_matrix` uses BFS per node (was
  Floyd-Warshall O(V^3)); `SabreLayout` advances successors through an adjacency
  list and tests adjacency via the distance matrix (was O(N*E) edge scans and
  per-query `is_connected`); `SabreSwap` drops a dead full-DAG copy, hoists the
  inverse-layout build, and indexes candidate swaps through physical-neighbour
  lists.
- BREAKING: qubit MPS SVD default changed from BDC to Jacobi (accuracy first;
  see `SVDMethod` above). Truncation results shift numerically versus R.1.12.
- `MAQAOA`/`QAOA` mixer and other paths unchanged in behaviour; only the shared
  simulator/estimator internals they call were sped up.

### Fixed

- Restored the truncated tail of the top-level `CMakeLists.txt`. The
  `add_subdirectory(tests)` / `benchmarks` / `apps` blocks and the
  Python-bindings body were missing, so a clean configure built only
  `lindblad_core` and produced no test, benchmark, app, or Python-binding
  targets. This truncation was present in the published R.1.12.2 release: a
  fresh clone of R.1.12.2 from GitHub could build the library but could not
  build or run its tests, benchmarks, or CLI apps. The regression went unnoticed
  because existing local, separately-configured build directories retained the
  cached rules from when the file was whole and kept building/running the tests
  (against a stale binary), so it only surfaced on an R.1.13 clean build. The
  release version string itself was always correct; only the build of the
  auxiliary targets was affected.
- The MPS backend now applies the new `MCX` (wide) / `MCP` / `PERMUTATION`
  instructions via the bounded statevector fallback (`to_statevector` -> apply
  -> `mps_from_sv`), the same path a 3+ qubit `UNITARY` already used. Without
  this, Shor's oracle (which now emits `PERMUTATION`) would have thrown on the
  MPS backend, whereas its former dense `UNITARY` ran there; the fallback keeps
  Shor-on-MPS working exactly as before.

### Results

- Full suite: 1783/1784 across 133 suites (21.1 s, WSL / Clang 18,
  `-march=native`). The one failure, `ShorTest.CircuitContainsUnitaryGates`,
  asserts the pre-R.1.13 dense-UNITARY modular-multiplication oracle, which F-9
  deliberately replaced with a `PERMUTATION` instruction; the stale assertion is
  updated (and new-op coverage added) in the R.1.13.1 test patch.

## [R.1.12.2] - 2026-07-04

Fix release of the R.1.12 cadence. Resolves the four defects pinned red by the
R.1.12.1 total-coverage suite, closes that suite's line-coverage target with
four additional fill suites, and fixes eight more defects the fill and a full
compiler-warning triage surfaced along the way. Closes issues #30 #31 #32 #33
#34 #35 #36 #37 #38 #40 #42 #43 (#27 closed as duplicate of #30; #39 closed as
intended behaviour, superseded by tracking issue #41).

### Fixed

- `SparsePauliOp::to_matrix()` built a non-Hermitian matrix for any Y-containing
  term: the `i^(#Y)` factor is now a per-term constant folded into the
  coefficient (`Y = iXZ`) instead of a per-column `i^popcount(j & y_mask)`.
  `to_matrix` now agrees with `expectation_value` and composes homomorphically.
  (#30)
- `zyz_decompose` extracted `phi`/`lambda` with a flipped sign
  (`arg(SU[0,0]) = -(phi+lam)/2`, not `+`), so `Optimize1qGates` merged generic
  single-qubit runs into a different unitary and `transpile()` /
  `preset_pass_manager()` silently altered circuits at every optimization
  level. The theta-only-approximately-zero branch had the same defect. (#31)
- Qubit `Grover` auto iteration count now uses the exact-angle optimum
  `max(1, round(pi/(4*asin(1/sqrt(N))) - 1/2))`, mirroring the qudit path;
  N = 4 selects 1 iteration instead of over-rotating with 2. (#32)
- `DensityMatrixSimulator` now applies per-qubit `ReadoutError` confusion to
  every sampled MEASURE outcome on both sampling paths (terminal clbit-keyed
  sampling and per-shot trajectories). The state stays collapsed to the true
  outcome; only the classical record (and feedforward reading it) sees the
  noisy bit. Flips draw from the run's seeded RNG; ideal models consume no
  extra draws, so seeded ideal runs are bit-for-bit unchanged. (#33)
- `BasisTranslator` gained the missing `CU` (CU3 ladder with the gamma phase
  folded into the control U1) and `RCCX` (Margolus H/T/CX ladder) recipes;
  both previously passed through the default `{cx, u3}` target undecomposed
  with no error. (#34)
- QASM2 custom-gate parameter arithmetic: numeric tokens must now parse in
  full (`"2*a"` no longer partial-parses to 2.0), unresolvable tokens throw
  instead of silently becoming 0, and `+`/`-` bind at the lowest precedence so
  `a-pi/2` evaluates as `a - (pi/2)`. (#35)
- `VQE::compute_minimum_eigenvalue` no longer surfaces an uninitialised value
  when NLopt fails: the integer status is checked first, a non-finite result
  falls back to the minimum of the recorded energy history, and a run whose
  objective never evaluated throws. (#36)
- `SabreLayout` was a silent no-op on every circuit: the front layer counted
  wire IN-node edges in its in-degree seeding, so it was permanently empty and
  the pass always returned the trivial layout with zero swaps. Seeding now
  counts OP-source edges only; the heuristic and forward/backward/final passes
  execute for the first time. (#37)
- The QASM3 modifier matrix fallback embedded `ctrl @` controls as the MSB
  (block-diagonal), which under the frozen qubits[0]-is-LSB convention swapped
  control and target for every gate routed through it. It now uses the
  interleaved layout (control = index bit 0), matching `control()` and the
  Shor/QPE controlled matrices. (#38)
- `QAOA` evolved multi-qubit mixer terms as independent per-qubit rotations
  (`RX (x) RY` instead of `exp(-i*beta*XY)`), a wrong ansatz for entangling
  (e.g. constraint-preserving XY) mixers. The mixer loop now uses the same
  per-term Pauli-rotation recipe as the cost unitary; single-qubit mixers are
  bit-for-bit unchanged. (#40)
- QASM3 `pow(n) @` / `inv @` folding scaled every gate parameter by
  `inv*pow`, an identity valid only for single-axis rotations; `u`/`u2`/`u3`
  under those modifiers silently imported a slightly different unitary
  (Euler angles do not scale, and `inv U3(t,p,l) = U3(-t,-l,-p)`). Multi-
  parameter gates now route to the exact matrix fallback. (#42)
- The build handed the project's `-ffast-math` to vendored NLopt, whose
  COBYLA convergence logic assumes IEEE semantics; under Clang with
  `-march=native` the optimiser bailed after the initial evaluation (VQE
  returned the starting energy). NLopt now compiles with `-fno-fast-math`
  (keeping `-O3`/`-march`). (#43)

### Changed

- `MAQAOA::optimize` / `build_circuit` now throw `std::invalid_argument` on a
  non-empty `mixer_hamiltonian` instead of silently ignoring it: the MA-QAOA
  mixer is definitionally the fixed per-qubit RX (Herrman et al. 2022), with
  beta customisation via `options.mixer_weights` / `options.orbit_assignments`.
  First-class custom-mixer support is tracked in #41. (Supersedes #39.)
- All NaN guards in `maqaoa`/`vqe` use the new bit-level
  `lindblad::is_finite_strict`, immune to `-ffast-math` folding
  `std::isfinite` away (GCC never warns about this; Clang's
  `-Wnan-infinity-disabled` does).
- Eigen 3.4.0 keyed its test registration on the standard `BUILD_TESTING`
  variable and silently registered ~915 phantom ctest entries; dependencies
  now build with `BUILD_TESTING` forced OFF, so `ctest` lists only Lindblad
  tests. NLopt additionally builds with `-w` to keep warning inventories
  signal-only.
- README Clang recipe corrected: `-DLINDBLAD_MARCH_NATIVE=ON` (a flag-level
  `-march=native` was silently overridden by the project's `-march=x86-64-v3`)
  and an accurate explanation of `-Wno-nan-infinity-disabled`.
- Full GCC and Clang warning inventories driven to zero in project sources:
  dead code removed (`QuditSimon::null_space_ring`, an unused HTML escape
  helper, `glyph_row_span`, phantom `BackendProperties` forward declarations,
  dead locals in the gate kernels), dangling-else sites braced, intentionally
  unused parameters documented.
- Documentation updated across `docs/api/` (operators, grover, maqaoa, qaoa,
  qasm, vqe, noise) to state the corrected contracts, including the QASM3
  modifier folding rules and the readout-error application semantics.

### Added

- Coverage fill suites `tests/test_r1122_fill_{simulators,transpiler,
  algorithms,frontends}.cpp` (~75 tests): every gate branch through MPS and DM
  against the statevector oracle, the MPS statevector-fallback path,
  BasisTranslator full-gate decomposition sweep, SABRE routing contracts,
  scheduling barrier semantics, algorithm option matrices
  (QFT/Simon/MAQAOA/VQE/Shor), QASM2 builtin and custom-gate sweeps, QASM3
  modifier stacks, Estimator transpile cache, LocalBackend AUTO selection,
  every noise-channel factory checked for trace preservation, qudit MPS vs
  QuditStatevector cross-checks, and the visualisation catalogues.
- `lindblad::is_finite_strict(double)` in `types.hpp`: IEEE-754 finiteness
  test via bit pattern, one integer compare, immune to any compiler flag set.

### Results

- Full suite: 1784/1784 across 133 suites. Verified on GCC 13 (WSL) and
  Clang 18 with `-march=native`; zero compiler warnings in project sources.
- Line coverage 95.13% on `src/` + `include/` (gcovr, instrumented build),
  every file at or above 85% except the two documented gcov
  aggregate-initializer artifacts in the visualisation catalogues; the
  R.1.12.1 coverage plan's definition of done is closed.

## [R.1.12.1] - 2026-06-25

R.1.12.1 is the test-only release of the R.1.12 cadence (the `.1` patch slot
carries no production code). It adds a total-coverage suite for the conventions
frozen in R.1.12.0: every public symbol in
[`include/lindblad/`](include/lindblad) is now exercised by at least one test
that asserts its contract, every gate and channel formula is pinned numerically,
every documented error path is checked, and every frozen convention has an
asymmetric (convention-revealing) test.

Driving coverage this thoroughly surfaced four latent correctness defects that
earlier suites had missed. Per the project's release policy each one ships as a
documented failing test that asserts the CORRECT contract, so it becomes a
regression guard the moment the bug is fixed; the fixes themselves are deferred
to R.1.12.2, since the `.1` slot is test-only.

### Tests

- New `LINDBLAD_BUILD_COVERAGE` CMake option (off by default) compiles
  `lindblad_core` and the test tree with `--coverage -O0 -g` on GCC/Clang for
  gcovr line and branch reporting.
- 24 new `tests/test_r1121_*.cpp` suites plus a `LINDBLAD_BUILD_PYTHON`-gated
  Python bindings harness under `tests/python/`. A static symbol
  cross-reference drove the suite to zero unreferenced public symbols.
- Core: `Complex128` algebra and constants, `Statevector` (bounds, sampling key
  convention, move and clone), every gate matrix under the frozen LSB
  convention, the `QuantumCircuit` builder, validation, compose, inverse and
  `control()` surface, JSON and QASM2/QASM3 round-trips, and the `DAGCircuit`
  API.
- Engines: the SV/DM/MPS execution-strategy matrix (nine measurement scenarios
  across shots 0, 1 and 1024 with cross-backend distribution agreement), every
  noise channel (CPTP plus closed-form density-matrix evolution, including the
  full thermal-relaxation T1/T2 grid and the exact depolarizing Bloch
  contraction), `SparsePauliOp` and `Operator` algebra, quantum-information
  metrics (fidelity families, entropies, Werner-state concurrence, partial
  traces), the Clifford conjugation table, and `MPSState` (bond-dimension growth
  and truncation, non-adjacent and reversed two-qubit gates, sequential
  measurement).
- Toolchain: exact `CouplingMap` edge sets for the four named topologies, each
  transpiler pass on crafted DAGs (`ConsolidateBlocks` over the full two-qubit
  gate set, routing validity across topologies at every optimization level), the
  `Estimator` four-mode matrix and the `Sampler` seed scheme, and `LocalBackend`
  selection.
- Qudit layer and algorithms: `QuditStatevector`, density-matrix, MPS and
  Clifford backends at d = 2 to 7 (general-d gate unitarity, the LSB digit
  convention, channel trace preservation, Lindblad decay), and end-to-end QFT,
  Shor, QPE (dyadic and non-dyadic phases), Grover (asymmetric targets), VQE,
  QAOA/MA-QAOA and Ising mapping.
- Visualisation: the full `DrawOptions` matrix across the ASCII, SVG, LaTeX and
  HTML renderers, plus `draw_to_file`.

### Results

- 1693/1702 tests across 129 suites passed (coverage-instrumented build, WSL).
  The 9 failures are the four documented findings below, each asserting the
  correct contract and slated for the R.1.12.2 fix:
  - `SparsePauliOp::to_matrix()` builds a non-Hermitian matrix for any Pauli
    term containing Y (the i^(number of Y) factor is applied per output column
    rather than once per term):
    `R1121Operators.PauliComposeMatchesMatrixProductAllPairs`,
    `.PauliComposeMultiQubitAndLengthThrow`,
    `.ExpectationValueMatchesQuadraticForm`.
  - `Optimize1qGates` (via `zyz_decompose`) merges a generic single-qubit run
    into a gate with the correct rotation angle but wrong phase angles, so
    `transpile()` and `preset_pass_manager()` silently alter a circuit's
    unitary: `R1121Passes.Optimize1qPreservesGenericRun`,
    `.PassManagerComposesAndPreservesSemantics`,
    `.TranspilePresetLevelsPreserveSemantics`,
    `R1121PassesMore.PresetPassManagerPreservesSemanticsUnconstrained`.
  - The density-matrix simulator does not apply `ReadoutError`:
    `R1121NoiseModel.ReadoutErrorPerturbsCounts_EXPECTED_RED`.
  - The qubit `Grover` auto iteration count `round(pi/4 * sqrt(N))` over-rotates
    the N = 4 (two-qubit) search (2 iterations instead of the optimal 1),
    leaving the marked state un-amplified; the qudit Grover in the same file
    already uses the corrected count:
    `R1121Algos.GroverTwoQubitAutoIterationsOverRotate_EXPECTED_RED`.

## [R.1.12.0] - 2026-06-12

Resolves GitHub issues #9 through #26 (every currently open issue) in one
correctness and performance wave, and freezes the project conventions. The
normative convention reference is the new "Conventions" section in
[`docs/Architecture.md`](docs/Architecture.md).

The underlying defects were identified by a full-codebase correctness and
performance audit performed with Claude Fable 5, Anthropic's Mythos-class
model; every finding was verified by independent numerical replication before
being filed as an issue, and several (the non-unitary DM/MPS interaction
matrices, the n >= 4 Grover diffusion, the half-rate T2 dephasing, the
cross-backend convention splits) had survived prior manual review of the codebase.

### Changed

- **Pauli strings are LSB-first project-wide** (#11, BREAKING): `pauli[q]` acts
  on qubit q. This is a deliberate deviation from Qiskit's label order, and
  Pauli strings read in the opposite direction from measurement bitstrings
  (whose rightmost character is qubit 0). `IsingHamiltonian::to_sparse_pauli_op`,
  the Estimator sampling path, and `DensityMatrix::expectation_value_sparse`
  were flipped to match the already-LSB-first `SparsePauliOp` evaluation,
  Clifford `expectation_pauli`, and QAOA internals. This closes the split where
  the same observable evaluated with opposite signs depending on the execution
  path (exact vs sampled vs noisy), and where QAOA returned qubit-reversed
  variable assignments for `IsingHamiltonian` problems.
- **Multi-qubit matrices are `qubits[0]`-is-LSB on every backend** (#13,
  BREAKING): `unitary()` instructions and multi-qubit `KrausChannel` operators
  now mean the same operation on the statevector, density-matrix, and MPS
  simulators; the DM backend gained the bit-reversal bridges the MPS already
  had (`gate_matrix_for_dm` UNITARY case and `apply_kraus`).
- **Qudit subspace matrices flipped to first-operand-is-least-significant-digit**
  (BREAKING for hand-built matrices only): `apply_2qudit`/`apply_kqudit` and
  the `qudit_gates` builders changed in lockstep, so all in-tree algorithms
  behave identically. See [`docs/api/qudit.md`](docs/api/qudit.md).
- **ECR argument order resolved as a documented deliberate deviation** (#24):
  `ecr(a, b)` equals Qiskit `ecr(b, a)`; all three simulators agree. Documented
  in [`docs/api/gates.md`](docs/api/gates.md); swap operands when porting
  Qiskit circuits.
- **CouplingMap edge lists are literal** (BREAKING): an edgeless
  `CouplingMap(n)` declares a graph with no allowed pairs and routing 2-qubit
  gates against it throws; unconstrained routing is expressed by
  `CouplingMap()` (n = 0). SABRE now THROWS on a routing stall instead of
  silently discarding the unroutable remainder of the circuit, enforces
  all-pairs adjacency for 3+ qubit gates, routes barriers freely, and guards
  against unroutable cross-component gates with a SWAP budget.
- **shots == 0 is one seeded trajectory** (BREAKING): classical conditions are
  honoured and MEASURE outcomes are recorded along the way;
  `eval_expectation` and `Estimator` with shots == 0 throw for circuits
  containing measurement or conditional instructions (the exact expectation of
  a single stochastic trajectory is undefined).
- **Terminal-measurement sampling** (#25): circuits whose measurements are all
  terminal (the `measure_all` pattern) now run ONE forward evolution and
  sample outcomes from the final state, keyed by the qubit-to-clbit map
  (partial measurements key only the measured clbits). Replaces per-shot
  re-simulation: roughly shots-times faster on sampling workloads, about 128x
  on `Shor::find_order`. Per-thread RNG stream independence is preserved on
  the fast path (pinned by `BugRegression.B9`).
- **QPE builds U^(2^k) by repeated squaring** (#26) with the base-matrix
  extraction hoisted out of the per-qubit loop: m-1 matrix products instead of
  2^m - 1, and one column extraction instead of m.
- Smaller performance work: O(1) adjacency lookups in SABRE's routing loop,
  direct base-index enumeration in the qudit subspace appliers,
  `partial_trace(Statevector)` no longer materialises the full density matrix,
  and the DM per-shot path moves (not copies) the final trajectory state.
- Known red tests shipped with this release, pending the R.1.12.1 suite
  refresh: `AuditR1112.C4a` (pins the superseded MSB-first string docs),
  `AuditR1112.C16` (pins Qiskit's ECR order), `AuditR1112.C17` (pins the
  pre-freeze unconstrained CouplingMap reading; transpile now correctly
  throws there).

### Fixed

- **DM/MPS interaction-gate matrices** (#9): RZX acted as a local RX
  (non-entangling) on both backends; DM RXX and DM/MPS RYY were non-unitary
  (missing diagonal cos entries) and silently destroyed probability mass. All
  five wrong matrices now match the statevector reference implementations.
- **Grover at 4+ qubits** (#10): the diffusion MCX matrix targeted qubit 0
  while the H sandwich wrapped qubit nq-1, collapsing success probability to
  noise level; the MCX now targets the wrapped qubit.
- **`QuantumCircuit::control()`** (#12): the generic path silently emitted the
  IDENTITY for every gate without a dedicated controlled mapping (controlled
  SX/CZ/RZZ, any gate with 2+ controls) and placed the gate block on the wrong
  qubits for UNITARY instructions. Rebuilt with real gate matrices and the
  interleaved control layout used by Shor/QPE; unresolved parameterised gates
  throw instead of degrading.
- **`thermal_relaxation` dephasing rate** (#14): coherences now decay by
  exactly exp(-t/T2); previously half the requested pure-dephasing rate for
  every T2 < 2*T1 (only the T2 = 2*T1 boundary was correct), which made every
  `NoiseModel::from_t1_t2` model too coherent.
- **Estimator with optimization_level >= 1** (#15): silently deleted every
  gate from the first 2-qubit gate onward (edgeless internal CouplingMap plus
  SABRE's silent stall). The Estimator now passes `CouplingMap()` and stalls
  throw.
- **MPS sampling above 18 qubits** (#16): `measure_sequential` returned
  bit-reversed count keys; qubit 0 is now the rightmost character at every
  register width.
- **MPS mid-circuit measurement and reset** (#17): collapse renormalises by
  the environment-contracted outcome marginal (the local Frobenius norm is
  only valid in canonical form, leaving the state unnormalised); RESET samples
  from normalised probabilities.
- **Feedforward integrity** (#18, #19, #20): the statevector simulator
  honours classical conditions outside the per-shot path (trajectory
  semantics); `Optimize1qGates` no longer merges conditioned gates into
  unconditional rotations, `CXCancellation` requires identical conditioning,
  `CommutativeCancellation` excludes conditioned gates entirely; the DAG gains
  read-after-write and write-after-read classical-dependency edges and a
  deterministic topological order.
- **ConsolidateBlocks** (#21): unsupported 2-qubit gates (ECR, CU, RZX,
  UNITARY) are no longer absorbed as identity inside consolidated blocks;
  unrepresentable gates break the block, and every KAK decomposition is
  verified against the block unitary (up to global phase) with the original
  block kept on mismatch.
- **QASM 2 importer** (#22): whole-register `measure q -> c;` and `reset q;`
  expand to per-bit instructions (register-size mismatches throw);
  unresolvable measure/reset operands THROW instead of being silently dropped
  (previously register-form files imported with all measurements missing);
  `barrier` honours its operand list.
- **`depolarizing(p, n_qubits)`** (#23): general n-qubit Pauli twirl for n in
  [1, 6] with argument validation; previously returned a silent EMPTY channel
  for n >= 3 that annihilated the state when applied.
- Assorted: `to_json()` throws on unbound symbolic parameters instead of
  silently dropping them; `Sampler` batches thread per-circuit seeds without
  mutating `options.seed`; `is_clifford` accepts the 2-pi fmod boundary like
  `run()`; the RCCX phase comment matches the implemented operator;
  `noise.hpp` includes `<array>` directly.

### Results

- 1314/1317 tests across 103 suites passed (14.4 s, WSL). The 3 failures are
  the convention-pinned `AuditR1112` tests (C4a, C16, C17) described under
  Changed: they encode the superseded pre-freeze expectations and are slated
  for the R.1.12.1 test-suite refresh. `BugRegression.B9` (per-thread RNG
  independence) is green on the new terminal-measurement sampling path.

## [R.1.11.2] - 2026-06-02

### Fixed

- **`QuditMPS` dense-statevector reconstruction was wrong for d > 2**, producing
  trivial or incorrect qudit Simon results on the MPS backend. Two independent root
  causes: (1) the dense `QuditMPS(statevector, ...)` constructor decoded interior-site
  SVD `U` rows with a physical-major index (`sigma*chi_L + aL`) while the residual matrix
  was built (and the final site read) with a left-bond-major index (`aL*d + sigma`),
  transposing the physical and bond indices on any interior site with a nontrivial bond
  (chi_L > 1); the extraction now uses `aL*d + sigma` to match. With chi_L = 1 the old and
  new formulas coincide, so only previously-corrupted states change. (2) `Eigen::BDCSVD`
  returned an inaccurate decomposition for a degenerate, rank-deficient complex matrix
  arising at an interior site (the reconstruction `U·S·V†` did not match the input and the
  squared singular values did not sum to 1), giving a non-negligible reconstruction error;
  all four SVD sites (dense constructor, two-qudit gate split, left and right
  canonicalization) now use `Eigen::JacobiSVD`, which is machine-precision accurate for
  these matrices. Reported in [#8](https://github.com/verycareful/lindblad/issues/8); its
  three reproducing cases (`/21`, `/24`, `/29` in `tests/test_qudit_r1111.cpp`) now pass
  (`/21` also needed the composite-recovery fix below).
- **`QuditSimon` composite-d period recovery could return a non-period vector.** The
  hidden subgroup was read off an integer Smith-Normal-Form kernel of the measurement
  matrix, which for composite d could emit a vector that does not annihilate every measured
  outcome (for example returning a candidate outside the true kernel). Recovery now performs
  a direct, oracle-verified search over Z_d^n, returning the first nonzero vector that
  annihilates every measured outcome (mod d) and is a confirmed oracle period. This was a
  latent correctness bug on all backends (statevector, density matrix, MPS), not MPS-only.

### Changed

- **CLI banner, README, and project website license copy clarified** to cite both
  LICENSE v2.3 §3.1 (private sharing of unmodified copies) and §3.2 (private sharing of
  modifications) for non-commercial use. No license change: the text already permitted this
  since v2.3; the public-facing wording previously described only §3.1. Public
  redistribution (forks, mirrors, registries, public derivatives) remains prohibited.

### Results

- 1296 tests across 102 suites, all passed (~72 s, WSL/Clang).

## [R.1.11.1] - 2026-05-31

Test-only release for the R.1.11.0 qudit completeness work.

### Tests

- **`tests/test_qudit_r1111.cpp`** — dedicated suite for the three R.1.11.0 features,
  value-parameterized over an exhaustive (backend, d, n, case) matrix bounded by
  per-backend dimension budgets:
  - **apply_P (odd prime d)**: white-box tableau-transform check at d=3,5,7 (injects
    x >= 2 so the x(x-1) phase term is exercised) plus an exact-statevector cross-check
    on non-symmetric H-P-H circuits at d=2,3,5,7.
  - **Affine DeutschJozsa**: `QuditAffineOracle::eval` unit/throw tests; constant-vs-
    balanced verdict matrix across STATEVECTOR/DENSITY_MATRIX/MPS over d in {2..9},
    n in {1,2,3}, plus CLIFFORD over prime d; opaque-oracle and affine-composite
    CLIFFORD throw paths; affine-vs-opaque agreement.
  - **Composite-d Simon**: period-recovery matrix over composite d {4,6,8,9,12} and a
    prime control, verified against f(x)=f(x+s); injective-is-trivial; affine Simon on
    CLIFFORD recovers ker(A) for prime d; opaque/affine-composite CLIFFORD throw paths.

### Results

- 1269 / 1272 tests across 95 suites passed (~74 s, WSL/Clang).
- **3 known failures**, all `Matrix/SimonComposite.RecoversVerifiedPeriod` on the **MPS
  backend** at d > 2. This is a pre-existing MPS-backend defect (it reproduces on prime
  d=5, so it is not the composite-d ring kernel; STATEVECTOR and DENSITY_MATRIX recover
  all cases correctly). The failing tests are kept in the suite rather than disabled —
  hiding a real correctness failure would violate the project's no-silent-failures rule.
  The MPS fix is tracked for R.1.11.2 (a `.1` release carries tests only, no fixes).

## [R.1.11.0] - 2026-05-31

### Added

- **`QuditCliffordSimulator::apply_P()` now supports odd prime d.** Implements the
  canonical qudit phase gate `P = Σ_k ω^{2⁻¹·k(k−1)} |k⟩⟨k|` (Howard & Vala 2012).
  The Heisenberg-picture tableau update is `z_q → z_q + x_q`, `phase += x_q(x_q−1)
  (mod 2d)`; the inverse-of-2 factor lives only in the gate's matrix definition, so
  the conjugation result is inverse-free. The d=2 S-gate keeps its own branch (2 is
  not invertible mod 2). Previously threw `std::runtime_error` for d > 2.
- **`QuditAffineOracle`** — a structured, Clifford-decomposable oracle `f(x) = A·x + b
  (mod d)`. The reversible function-oracle gadget lowers to `X^{b_j}` plus
  `apply_CSUM` powers on the stabilizer tableau, so affine oracles run on the CLIFFORD
  backend where black-box `std::function` oracles cannot.
- **`QuditDeutschJozsa::solve(const QuditAffineOracle&, ...)`** — affine-oracle overload
  supporting all four backends, including CLIFFORD (prime d). An affine `f` is constant
  iff `a = 0` and balanced iff `a ≠ 0`.
- **`QuditSimon::solve(const QuditAffineOracle&, ...)`** — affine-oracle overload that
  extends the CLIFFORD backend (prime d) to Simon; other backends materialise `f`.
- **Composite-d support for `QuditSimon`.** The hidden subgroup is now recovered over
  the ring `Z_d` via the integer Smith Normal Form of the measurement matrix (uniform
  across all moduli, reproducing the field result for prime d), with candidate
  generators verified against the oracle before being returned. Previously composite d
  threw `std::invalid_argument`.

### Changed

- **`QuditDeutschJozsa` and `QuditSimon` opaque-oracle CLIFFORD path now throws instead
  of silently substituting another backend.** The black-box `std::function` overloads
  reject `QuditBackend::CLIFFORD` with a message directing callers to the
  `QuditAffineOracle` overload (DJ previously fell back silently to STATEVECTOR; Simon's
  message is clarified). Aligns with golden rule #1 (no silent failures).
- **Version label is now sourced from a single compile-time definition.** The CLI
  welcome/goodbye banner (`src/banner.cpp`) and the `lindblad_draw` usage banner
  (`apps/lindblad_draw.cpp`) read the `LINDBLAD_VERSION_LABEL` macro instead of
  hardcoding the string; the definition is exported by `lindblad_core` and now also
  attached to the `lindblad_banner_obj` object library. No behaviour change, but the
  on-screen version can no longer drift from `CMakeLists.txt`.

## [R.1.10.8] - 2026-05-28

### Changed

- **`LICENSE`** -- bumped to Version 2.3. Substantive structural changes over v2.2:
  - **§1.2** -- "sole creator" corrected to "original author, primary copyright holder"
    to reflect that PR #7 introduced contributor code.
  - **Preamble** -- added an explicit declaration that the Agreement governs all
    versions of the Software in the repository, including all prior commits and
    historical revisions, regardless of license text that may appear in earlier
    revisions. This closes the prior-license-text-in-git-history gap at the document
    level.
  - **§3.2** (new) -- Permitted Private Redistribution of Modifications. Modified
    copies may be shared privately with specific, identified individuals for
    Non-Commercial purposes, mirroring the §3.1 conditions for unmodified copies.
    Public redistribution of modifications remains prohibited.
  - **§3.3** (new) -- Community Notification (Advisory). Strongly encourages, but
    does not require, contributors to inform the Author of meaningful modifications
    via GitHub Issues or email. Explicit no-breach-for-non-disclosure language.
  - **§3.4** -- prior §3.2 (Prohibited Acts) renumbered. Clause (b) updated to
    reference §3.2 as the carve-out for permitted private modification sharing.
  - **§10.3** -- survival clause expanded to include §6.6 (acknowledgment) and
    §6.7 (no monetary compensation), so a contributor whose user license is
    terminated cannot retroactively claim compensation and the Author's
    acknowledgment commitment survives termination.
- **Contact email** -- migrated from `qpp.support@proton.me` to
  `lindblad.software@proton.me` across all live files (`LICENSE`, `README.md`,
  `CITATION.cff`, `NOTICE`, `src/banner.cpp`, `lindblad-page/src/pages.tsx`,
  `lindblad-page/src/components/chrome.tsx`). Historical CHANGELOG entries
  intentionally retain the old email as a record of what shipped at those releases.
- **`NOTICE`** -- caught up to Version 2.3 (was still labelled 2.1).

## [R.1.10.7] - 2026-05-24

### Fixed

- **`Estimator::run_single` now performs real Pauli-basis shot sampling.** Pre-fix,
  `options.shots > 0` only toggled the simulator backend from SV to DM — the
  returned expectation was still read off the final state analytically with
  zero variance. VQE/QAOA users relying on finite-shot noise to model real
  hardware silently got exact estimates. `run_single` now decomposes the
  observable into Pauli terms, rotates each non-identity term into the Z
  measurement basis, samples `shots` measurements, and accumulates a
  parity-weighted estimate. Three modes: `shots == 0` (exact, ideal or DM),
  `shots > 0` ideal (SV sampling), `shots > 0` with noise (DM sampling).
  Variance scales as `1/√shots` per Pauli term. (Reported by [@zParik](https://github.com/zParik) in #2.)
- **`QuantumCircuit::to_qasm2()` documents 1-qubit UNITARY global phase loss;
  `to_qasm3()` preserves it via `gphase`.** OpenQASM 2.0 has no representation
  for global phase, so the ZYZ lowering at `circuit.cpp:1095` had been
  silently dropping the `alpha = arg(U[0,0])` factor — invisible for the
  gate in isolation, but a real bug when the unitary is later wrapped under
  a control. `to_qasm2()` now emits an explicit `// global phase: <alpha>`
  comment when alpha is non-zero so the loss is documented and discoverable.
  `to_qasm3()` gains a proper 1-qubit-UNITARY path that emits `gphase(alpha)`
  before `u(theta, phi, lambda)` — gphase commutes through QASM 3 `ctrl @`
  modifiers, so the round-trip is lossless on the emission side. (Parser-side
  `gphase` support in `from_qasm3()` deferred; current emission produces
  spec-correct output.) (Reported by [@zParik](https://github.com/zParik) in #4.)
- **`MPSSimulator` applies 1q and 2q UNITARYs via direct tensor contraction.**
  Pre-fix every UNITARY routed through `to_statevector()` regardless of size,
  which threw `"Too many qubits for full statevector conversion"` from a site
  far from the offending instruction whenever `n_qubits > MPS_SV_MAX_QUBITS`
  (25). Wide MPS circuits with any user-supplied unitary were unusable.
  `mps_apply_instruction` now dispatches 1-qubit UNITARYs to
  `MPSState::apply_single_qubit_gate` (contracts the 2x2 matrix into one
  site tensor, no SVD) and 2-qubit UNITARYs to `apply_two_qubit_gate`
  (contracts into two-site tensor + truncated SVD; non-adjacent qubit pairs
  handled via the existing swap network). 3+ qubit UNITARYs keep the
  full-statevector fallback bounded by `MPS_SV_MAX_QUBITS = 25`; beyond
  that, a clear error names the UNITARY instruction and qubit count.
  The 2q dispatch transposes bit 0 ↔ bit 1 of the matrix row/column
  indices to bridge `apply_unitary`'s LSB-at-first-arg convention with
  `apply_two_qubit_gate`'s MSB-at-first-arg convention (matching the
  existing internal MPS 2q-gate convention). (Reported by [@zParik](https://github.com/zParik) in #5.)
- **`QuantumCircuit::from_qasm2()` throws on unknown gates instead of silently
  skipping.** A legacy "skip on miss" concession for older Qiskit exports was
  eating any gate name the parser didn't recognise (no built-in match, no
  user `gate` definition in scope), producing silently truncated circuits
  whose round-trip mismatches were getting attributed to other components.
  Violates project golden rule #1 (no silent failures). Now throws
  `std::runtime_error("QASM2Parser: unknown gate '<name>' …")` with the
  offending name in the message.

### Added

- `tests/test_bug_regression.cpp` — twelve new regression tests covering all
  four R.1.10.7 fixes: B10 (global-phase comment + gphase), B11 (QASM2
  unknown-gate throws and custom-gate-def still works), B12 (MPS UNITARY at
  n=28: 1q, 2q adjacent, 2q non-adjacent, 3q clearer error), B13 (Estimator
  shot noise: variance across seeds, shots=0 stays exact, convergence to
  exact at high shot count).

## [R.1.10.6] - 2026-05-24

### Added

- **`CONTRIBUTING.md`** -- contribution guide covering accepted contribution types, the
  PR process (issue-first for new features, direct PRs for bug fixes), C++23 style
  conventions, bug report template, and a required AI-verification notice (the codebase
  is ~40,000 lines; AI-generated contributions must be fully verified before submission).
- **`CONTRIBUTORS`** -- contributor acknowledgment file. Parikshieth Harish ([@zParik](https://github.com/zParik))
  acknowledged for the `find_order` bit-extraction fix (PR #7, landed in R.1.10.5).

### Changed

- **`LICENSE`** -- updated to Version 2.2.
  - §6.3 (Contributor License Grant): changed from irrevocable copyright assignment to a
    perpetual, irrevocable, non-exclusive license grant. Contributors now retain copyright
    ownership of their contributions while the author retains full commercial freedom.
  - §6.6 (Acknowledgment): changed from discretionary ("may acknowledge") to a firm
    commitment -- the author will acknowledge contributors in `CONTRIBUTORS` and in the
    release notes for the release in which their contribution first appears.

## [R.1.10.5] - 2026-05-24

### Fixed

- **`QFT::build_circuit` (`do_swaps=true`) now uses the project-wide LSB-at-qubit-0
  convention end-to-end.** The pre-fix gate sequence was textbook QFT (qubit-0=MSB
  internal); `do_swaps=true` placed the bit-reversal SWAPs on the wrong side, exposing
  a uniformly-MSB QFT/IQFT to callers. The SWAPs are now applied on the input side of
  the forward QFT and on the output side of the inverse QFT, delivering a
  uniformly-LSB QFT∘IQFT pair that matches Qiskit. `do_swaps=false` preserved
  unchanged as the raw H+CP sequence escape hatch.
- **`Shor::find_order` recovers the correct order on non-power-of-2 orders.** Two
  underlying bugs: (1) post-PR-#7 the bit-extraction was reading the correct slice
  but the QFT convention mismatch garbled the recovered `m`; the QFT fix above
  resolves that. (2) `find_order` was picking the single most-frequent measured
  bitstring, which is biased toward the exact-`m` peaks at `s=0` and `s=r/2` —
  useless under continued fractions whenever `r` doesn't divide `2^n_eval` (e.g.
  N=21, r=6). `find_order` now iterates observed bitstrings in descending frequency
  and returns the first valid `r`, recovering ~100% success rate. No change to
  shots count or circuit. (Initial slice-fix and N=15/N=21 regression tests
  contributed by [@zParik](https://github.com/zParik) in #7.)
- **`QPE::estimate_phase` bit-extraction fixed.** Pre-fix the routine read the
  leftmost `num_eval_qubits` characters of the measurement bitstring (the target
  register and upper eval qubits) with MSB-first endianness, masked because all
  shipped QPE tests used phase=0 eigenstates. It now reads the rightmost
  `num_eval_qubits` characters in LSB convention, consistent with the fixed IQFT.
  Added a comment directing multi-eigenstate callers (Shor-style) to iterate
  `result.counts` rather than rely on the single-most-frequent strategy.
- **`NoiseModel::add_quantum_error` honours `before_gate` ordering.** The public
  API silently overwrote `ge.after_gate = true`, dropping a `DensityMatrixSimulator`
  capability that has existed for several releases. Both `add_quantum_error` and
  `add_all_qubit_quantum_error` now take an `after_gate` parameter (default
  `true`); the stale "before_gate not yet implemented" comment was removed.
  (Reported by [@zParik](https://github.com/zParik) in #1.)
- **StatevectorSimulator thread-local RNG independence under parallel batches.**
  The RNG was reseeded with the raw caller `seed` on every `run()`, so OpenMP-
  dispatched batches (`Estimator::run_batch` and similar) had every thread reseeded
  to the same Mersenne Twister state, defeating shot independence. The seed is now
  mixed with `omp_get_thread_num()` via `std::seed_seq`; single-threaded
  reproducibility is preserved (tid is 0 outside any parallel region).
  (Reported by [@zParik](https://github.com/zParik) in #3.)

### Added

- `tests/test_qft_convention.cpp` — new regression suite pinning down the LSB
  convention end-to-end: QFT∘IQFT roundtrip, IQFT on uniform superposition,
  forward QFT against standard `QFT|x⟩` amplitudes for n=2/n=3, IQFT against
  expected `|m⟩` peaks for exact phases at n=4/n=5/n=11, IQFT spread test at
  n=11 for non-exact φ=1/6, end-to-end QPE on S gate with non-zero phase, and a
  Shor N=21 m-extraction diagnostic.
- `tests/test_bug_regression.cpp` — B6 tests rewritten to drive through the
  public `NoiseModel` API (the prior tests bypassed it and missed the bug);
  added `B6_AfterGateRemainsDefault`, `B9_StatevectorRngParallelIndependence`
  (OpenMP-gated), `B9_StatevectorRngSingleThreadedReproducible`.
- `CLAUDE.md` "Project Conventions" section and `docs/Architecture.md` "Qubit
  Ordering Convention" section formally declaring LSB-at-qubit-0 as the
  project-wide convention with worked example and the requirement that new
  algorithms include a non-symmetric end-to-end test.

### Changed

- `tests/test_shor.cpp` — `FindOrderA2N15HighSuccessRate` and
  `FindOrderA2N21HighSuccessRate` thresholds set to 18/20 (90%) with full
  theoretical derivation in test comments. The iterate-counts strategy now
  saturates these regimes near 100%.

## [R.1.10.4] - 2026-05-20

### Added

- `lindblad_draw` demo catalogue expanded from 5 entries to 13. The new
  algorithm demos exercise the library's own `build_circuit()` factories
  so the visualiser is showcased on output from real project code rather
  than hand-crafted gate sequences:
  - `--demo bv` : Bernstein-Vazirani n=3 with hidden string `101`,
    via `BernsteinVazirani::build_circuit`.
  - `--demo dj` : Deutsch-Jozsa n=3 with a balanced XOR oracle,
    via `DeutschJozsa::build_circuit`.
  - `--demo grover` : 3-qubit Grover, 1 iteration, marks `|011>`,
    via `Grover::build_circuit` with an X-conjugated CCZ oracle.
  - `--demo qpe` : phase estimation with 3 evaluation qubits and a
    T-gate (P(pi/4)) target, via `QPE::build_circuit`.
  - `--demo simon` : Simon's algorithm n=2 with a minimal period
    oracle, via `Simon::build_circuit`.
  - `--demo vqe` : two-layer hardware-efficient VQE ansatz on 3
    qubits (RY -> CX chain -> RY). Hand-built because VQE is an
    optimiser rather than a circuit factory.
  - `--demo qaoa` : one-layer QAOA on a 3-node triangle MaxCut
    (H init, RZZ on each edge, RX mixer). Hand-built; the
    SparsePauliOp-driven `QAOA::build_circuit` is not exposed on the
    CLI yet.
  - `--demo iqft` : 4-qubit inverse QFT subcircuit via
    `QFT::build_inverse_circuit`.
- The existing `--demo qft` now uses `QFT::build_circuit(4)` instead of
  a hand-crafted approximation, so the demo reflects the actual library
  output.

### Changed

- `README.md` no longer carries a `## Release` table. The section was a
  compressed duplicate of `CHANGELOG.md` and grew unbounded on every
  release. The Contents list entry pointing to it is removed; the
  version badge at the top still links to `CHANGELOG.md`, which is the
  single source of release notes.

### Fixed

Both of the layout bugs in this release were caught by visually
inspecting the new `lindblad_draw --demo qaoa` and `--demo qft`
outputs added in the same release. The QASM3 / catalogue / fixture
tests from R.1.10.0 through R.1.10.3 all passed against the buggy
layout because none of them rendered a non-adjacent multi-qubit gate
with another gate competing for an intermediate wire. Once the demos
exercised real algorithm circuits the visual ambiguity became
obvious, so the demos paid for themselves on day one.

- `src/visualisation/layout.cpp` now reserves every wire row in
  `[min(qubits)..max(qubits)]` whenever a glyph visually owns
  intermediate wires. Two trigger paths:
  - a `BoxPart` with `rowspan > 1` (TallBox composites
    RXX/RYY/RZZ/RZX/ECR, plus UNITARY); previously only UNITARY hit
    this rule. The QAOA demo's `RZZ(0, 2)` exposed the gap when
    `RX(1)` packed into the same column and overlapped on q1's wire.
  - a vertical strut spanning at least two qubit indices (non-adjacent
    `CX` / `CP` / `CZ` / `SWAP` and the controlled rotations). The QFT
    demo's `CP(theta, 3, 0)` etc. exposed this when the H boxes on
    intermediate qubits packed into the same column as the strut
    crossings.
  Adjacent struts (strut span 1, e.g. `CX(0, 1)`) keep the original
  tight packing behaviour. The trade-off is wider diagrams in exchange
  for unambiguous visual structure on non-adjacent multi-qubit gates.
- `tests/test_visualiser_layout.cpp` :
  - `CxBetweenDistantQubitsBlocksMiddleRows` was previously written
    under the OLD (buggy) semantics where `CX(0, 3)` left intermediate
    rows free. The test name was aspirational; the body now matches
    the new (correct) behaviour.
  - new `NonAdjacentTallBoxReservesIntermediateRows`: `RZZ(0, 2)` +
    `X(1)` serialise into two layers.
  - new `NonAdjacentControlledStrutReservesIntermediateRows`:
    `CX(0, 2)` + `H(1)` serialise into two layers.
  - new `AdjacentControlledGateStillPacksTightly`: `CX(0, 1)` +
    `H(2)` stay in a single layer (regression guard).

### Results

- 1045 tests across 84 suites; all passing (Linux/WSL, clang 18,
  Release). +3 tests over R.1.10.3 (three new layout tests pinning
  the intermediate-row reservation rule and its adjacent-strut
  exception).

## [R.1.10.3] - 2026-05-20

### Added

- `QuantumCircuit::draw_to_file(path, mode, opts)` : convenience wrapper
  around `draw()` that opens an `std::ofstream` in binary mode and
  streams the rendered output to `path`. Raises `std::runtime_error`
  with the offending path embedded in the message when the open
  fails, rather than silently dropping the output. Default mode is
  `DrawMode::ASCII`. The Python bindings expose this as
  `qc.draw_to_file("bell.svg", DrawMode.SVG)` for consistency, though
  direct C++ is the recommended path for performance-sensitive
  workflows (the Python wrapper crosses the binding boundary and
  serialises through the GIL).
- `lindblad_draw` : command-line frontend to the visualiser. Reads
  QASM2 (default) or QASM3 (`--qasm3`) from a file or `--stdin`, or
  picks a built-in demo via `--demo <name>` (bell, ghz, parametric,
  tallbox, qft). Output to stdout or `--output <path>`. Backend
  selected by `--mode ascii|svg|latex|html`. Options propagated:
  `--ascii-safe`, `--show-clbits`, `--no-show-params`,
  `--param-format pretty|raw`, `--fold N`, `--cell-px N`, `--legend`.
  `--list-demos` prints the built-in catalogue; `--help` shows usage.
  Built when `LINDBLAD_BUILD_APPS=ON` (default for top-level builds,
  OFF when consumed as a dependency).
- `apps/` directory and matching `LINDBLAD_BUILD_APPS` option for
  shipping user-facing executables alongside `lindblad_core`.

### Tests

- `tests/test_visualiser_file_io.cpp` (new file, 13 tests,
  `DrawToFileTest`): round-trip against ASCII / SVG / LaTeX / HTML
  (each rendered file matches the direct `draw()` output verbatim);
  options round-trip for `ascii_safe` and `show_clbits`; default
  mode is ASCII when none is supplied; file content starts with the
  expected prologue per backend (`<?xml`, `<!DOCTYPE html>`,
  `\begin{quantikz}`); error path on an unwritable destination
  throws `std::runtime_error` with the path embedded in the
  message; overwriting an existing file truncates seeded content
  rather than appending.

### Changed

- `tests/CMakeLists.txt` registers the new `test_visualiser_file_io.cpp`
  source under an `R.1.10.3 additions` comment.
- `CMakeLists.txt` adds the `LINDBLAD_BUILD_APPS` option and
  conditionally builds `apps/` when set.

### Results

- 1042 tests across 84 suites; all passing (Linux/WSL, clang 18,
  Release). +13 tests over R.1.10.2.

## [R.1.10.2] - 2026-05-20

### Fixed

- `src/visualisation/render_latex.cpp` now respects the
  `GateSymbol::latex_macro` override from the Tier 1 catalogue. Daggered
  gates (SDG, TDG, SXDG) emit `\gate{S^{\dagger}}` style output instead
  of `\gate{\text{S†}}`; axis-subscripted rotations (RX, RY, RZ, U1,
  U2, U3 and their `PARAM_*` variants) emit `\gate{R_X\text{(π/2)}}`
  instead of `\gate{\text{RX(π/2)}}`. The catalogue now stores the
  math-mode gate symbol only (e.g. `"R_X"`, `"S^{\\dagger}"`) and the
  renderer composes the `\gate{...}` wrapper at emission time, splitting
  the `BoxPart` label at the first `(` so the parameter suffix is still
  routed through `\text{...}` when it carries non-ASCII bytes.
- `src/visualisation/render_ascii.cpp` annotates conditional-gate
  c-wire crossings with the match value. Under `show_clbits = true`,
  every conditional now writes `=v` immediately after the c-wire cross
  glyph (`═╪=1═` for a `c[k] == 1` gate), so two conditionals with
  different match values are visually distinguishable.
- `src/visualisation/render_ascii.cpp` no longer forces odd column
  width when the layer contains no glyph that needs a centre cell.
  Pure box-only layers (TallBox interaction gates, UNITARY, single-
  qubit Tier 1 boxes) keep even widths so even-length labels fit
  without trailing padding. The visible effect: `RXX(π/4)` renders as
  `┤RXX(π/4)├` (10 cells) instead of `┤RXX(π/4) ├` (11 cells with one
  stray space inside the right border).

### Tests

- `tests/test_visualiser_layout.cpp`
  `DocumentLayoutTest.NonContiguousUnitaryReservesIntermediateRows`
  now looks up the UNITARY glyph by its actual `data_gate` value
  (`"U"` from the fixture's `inst.label`) rather than the fallback
  `"unitary"` used only when no label is provided.
- `tests/test_visualiser_format.cpp`
  `FormatParamsTest.ArbitraryDecimalFormatsWithFourDecimals` uses 0.5
  (exactly representable) instead of 0.31415 (which lands on a `%.4f`
  rounding boundary and rounded differently depending on the compiler
  build).
- `tests/test_visualiser_html_fixtures.cpp`
  `HtmlFixtureTest.LegendAbsentByDefault` looks for
  `<div class="lb-legend">` specifically. The `.lb-legend` CSS rule is
  declared in the page's `<style>` block on every render so user CSS
  overrides have a stable selector; only the legend `<div>` itself is
  gated on `opts.include_legend`.

### Goldens

- LaTeX golden files regenerated to reflect the new `latex_macro`
  emission for daggered and rotation gates.
- ASCII golden files regenerated for `tallbox` (no trailing padding
  on even-length labels) and `feedforward.show_clbits` (new `=v`
  annotation on the c-wire crossing).

### Results

- 1029 tests across 83 suites; all passing (Linux/WSL, clang 18,
  Release). The five R.1.10.1 known failures are resolved; no new
  failures introduced.

## [R.1.10.1] - 2026-05-20

### Note on release contents

This is the test-only release for the circuit visualiser introduced in
R.1.10.0. Per the project's `.0` / `.1` / `.2+` release cadence the `.1`
slot is for tests only. Five tests are shipping in a failing state and
will be resolved in R.1.10.2. They are documented under "Known failures"
below so anyone running the suite can see which ones are expected to
fail and why. The remaining 1024 tests pass under Linux/WSL clang 18.

### Tests

- `tests/test_visualiser_layout.cpp` (new file, 33 tests, `DocumentLayoutTest`):
  - **ASAP packing**: single gate at column 0; disjoint gates share a
    column; overlapping gates serialise; glyph column matches layer
    column; multiple glyphs per layer keep insertion order.
  - **Multi-qubit packing**: CX between adjacent qubits has a strut
    spanning rows; CX between distant qubits blocks the middle rows for
    other gates; CCX strut spans min to max; serialised CX gates that
    share a qubit produce two layers.
  - **Barriers**: BARRIER forces a full-width column break; empty
    barrier still blocks all rows; barrier with explicit qubits still
    forces a full break.
  - **UNITARY**: non-contiguous UNITARY reserves intermediate rows;
    contiguous UNITARY does not inflate the column count.
  - **Conditional gates**: with `show_clbits = false` two conditional
    gates on different qubits share a column; with `show_clbits = true`
    they serialise via the c-wire; condition_clbit / condition_value
    are recorded on the glyph; non-conditional gates carry the sentinel
    values.
  - **c-wire strut**: MEASURE with `show_clbits = true` extends the
    strut to the c-wire row; MEASURE with `show_clbits = false` omits
    it; conditional gate with `show_clbits = true` extends the strut.
  - **Labels**: qubit labels follow Qiskit's `q[i]` convention;
    clbit_labels stay empty unless `show_clbits = true`; 10-qubit case
    renders `q[9]`.
  - **Metadata**: data_gate matches `Instruction::gate_name()`;
    DrawOptions are captured on the document; MeasurePart / ResetPart
    / BarrierPart counts match the instruction list; layer count
    equals depth for serial chains.
- `tests/test_visualiser_catalogue.cpp` (new file, 38 tests, `GateCatalogueTest`):
  - **Tier 1 (`gate_symbols.cpp`)**: catalogue is non-empty; every
    single-qubit box gate has an entry (H, X, Y, Z, S, SDG, T, TDG, SX,
    SXDG, RX, RY, RZ, P, U, U1, U2, U3 plus the PARAM_* variants);
    Hadamard label is "H" with `show_params = false`; rotation gates
    have `show_params = true`; Pauli gates share a colour palette;
    dagger labels contain the Unicode dagger character; PARAM_*
    variants reuse the numeric-sibling label; `latex_macro` is filled
    only where the default macro is wrong.
  - **Tier 2 (`composite_catalogue.cpp`)**: catalogue is non-empty;
    every controlled / multi-bullet gate has an entry; CX is
    `CtrlBullet + XorTarget`; CZ is two `CtrlBullet`s (no
    DotTargetPart in the variant); CCZ is three `CtrlBullet`s; CCX is
    two CtrlBullets plus XorTarget; CY / CH route the box label
    correctly; SWAP / CSWAP use SwapX arms; CRX includes the param in
    the box label and respects opts.show_params = false; iSWAP gives
    both slots the same label.
  - **TallBox (Tier 2 special role)**: RXX produces a single BoxPart
    with `rowspan = 2` and no strut; RYY / RZZ / RZX share this
    structure; ECR uses TallBox without params; RXX label includes
    the parameter.
  - **Tier 3 (`gate_builders.cpp`)**: BARRIER emits one BarrierPart
    per touched qubit (empty list yields empty parts); MEASURE
    records the clbit field on the part (sentinel -1 when absent);
    RESET emits a ResetPart on the target; UNITARY uses the provided
    label or "U" fallback; rowspan covers non-contiguous ranges; an
    empty qubit list returns an empty glyph.
  - **Dispatch**: build_glyph routes MEASURE through Tier 3, CX
    through Tier 2, H through Tier 1; data_gate stamping matches
    `gate_name()`.
- `tests/test_visualiser_format.cpp` (new file, 41 tests, `FormatParamsTest`):
  - **Numeric pi-snap**: every positive entry in the table (pi, 2pi,
    3pi, 4pi, 3pi/2, pi/2, 2pi/3, pi/3, 3pi/4, pi/4, 5pi/6, pi/6,
    pi/8) and the negative counterparts (-pi, -pi/2, -3pi/4, -pi/8).
  - **Edge cases**: zero formats as bare "0" (both positive and
    negative zero); misses fall back to "%.4f"; raw mode never
    pi-snaps; raw mode zero formats as "0.0000".
  - **ParamExpr**: Literal nodes format via the double overload;
    Name nodes pass through unchanged; Add / Sub / Mul / Div render
    with their operator (multiplication uses the UTF-8 middle dot);
    lower-precedence children of `*` get parens; equal-precedence
    chains skip parens; higher-precedence children of `+` skip
    parens; right-child of `*` also gets parens for lower-precedence
    children.
  - **format_gate_label**: Hadamard label is bare "H"; RX label
    appends "(pi/2)" with show_params on; U label includes three
    pi-formatted params; opts.show_params = false strips the parens;
    symbolic param_exprs take precedence over numeric params; raw
    param_format propagates into the label; an RX with no params at
    all produces the bare "RX" label.
- `tests/test_visualiser_palette.cpp` (new file, 24 tests, `PaletteTest`):
  - **ASCII Unicode default**: U+2500 wire, U+2524 / U+251c box
    borders, U+25cf control bullet, U+2295 XOR target, U+2502 strut
    pipe, U+2715 SWAP arm, U+250a barrier all appear in the
    appropriate fixtures.
  - **ASCII safe**: output contains no byte >= 0x80; wire becomes
    "-"; box borders become "[" / "]"; control bullet becomes "*".
  - **SVG**: every `.lb-*` class is present in the inline style
    block; glyphs carry `data-gate` attributes; Hadamard family uses
    #e8eef9 fill; Pauli family uses #fce8e8 fill; barrier uses
    dashed stroke.
  - **LaTeX (Quantikz)**: plain Hadamard emits `\gate{H}`; CX emits
    `\ctrl{1}` and `\targ{}`; SWAP emits `\swap{1}` and `\targX{}`;
    MEASURE emits `\meter{}`; RESET emits `\push{\ket{0}}`; BARRIER
    emits `\barrier[\dashed]`; TallBox emits `\gate[2]`.
- `tests/test_visualiser_folding.cpp` (new file, 5 tests, `FoldingTest`):
  pins the current pre-folding ASCII behaviour. `fold_width = 0`
  sentinel matches the default opts; small fold_width does not crash;
  no "... fold ..." marker yet; long lines tolerated. Tests will
  invert when folding is implemented in a future patch.
- `tests/test_visualiser_ascii_fixtures.cpp` (new file, 16 tests,
  `AsciiFixtureTest`): 13 golden-file fixtures plus three structural
  invariants (no UTF-8 under ascii_safe, output ends with newline,
  empty circuit produces non-empty output).
- `tests/test_visualiser_svg_fixtures.cpp` (new file, 12 tests,
  `SvgFixtureTest`): 6 golden-file fixtures plus six structural
  invariants (XML prolog, UTF-8 encoding declaration, inline style
  block, data-* attribute presence, </svg> closer, one wire line per
  qubit).
- `tests/test_visualiser_latex_fixtures.cpp` (new file, 14 tests,
  `LatexFixtureTest`): 7 golden-file fixtures plus seven structural
  invariants (\begin{quantikz} envelope, math-mode row prefixes, \qw
  defaults, c-wire \setwiretype{c} appears under show_clbits, no
  \documentclass shell, legend comment when include_legend = true).
- `tests/test_visualiser_html_fixtures.cpp` (new file, 11 tests,
  `HtmlFixtureTest`): 3 golden-file fixtures plus eight structural
  invariants (DOCTYPE, charset meta, <html>/<head>/<body> shell,
  embedded <svg>, lb-meta caption, .lb-glyph:hover rule, lb-legend
  toggle).

### Tooling

- `tests/visualiser_fixtures.hpp` : shared fixture circuit factories
  used by both the test binaries and the regen tool.
- `tests/golden_helpers.hpp` : `load_golden(rel_path)` helper that
  resolves paths via the `LINDBLAD_TEST_GOLDEN_DIR` compile definition.
- `tests/visualiser_regen.cpp` : standalone `lindblad_visualiser_regen`
  binary that walks every fixture x backend x variant combination and
  writes ~60 golden files to `tests/golden/visualisation/<backend>/`.
  Not wired into ctest; run manually when intentionally regenerating.
- `tests/golden/visualisation/{ascii,svg,latex,html}/` : new committed
  golden file tree.

### Known failures (deferred to R.1.10.2)

Five tests fail in this release. They are documented here so anyone
running the suite knows which ones are expected to fail:

- `DocumentLayoutTest.NonContiguousUnitaryReservesIntermediateRows` :
  test-side issue. The fixture's `gate_name()` for UNITARY does not
  match the `"x"` lookup; the assertion shape needs reworking.
- `FormatParamsTest.ArbitraryDecimalFormatsWithFourDecimals` :
  test-side issue. The chosen test value `0.31415` is on a
  floating-point rounding boundary so `%.4f` produces either
  `"0.3141"` or `"0.3142"` depending on bit pattern. Pick a less
  ambiguous value.
- `PaletteTest.LatexDaggerEmitsTexBackslashDagger` : implementation
  gap. `src/visualisation/render_latex.cpp` does not consult the
  `GateSymbol::latex_macro` field, so `S^{\dagger}` overrides for
  daggered gates are not emitted. Wire the catalogue lookup into the
  LaTeX renderer.
- `PaletteTest.LatexRotationUsesSubscript` : same root cause as the
  dagger gap above. `R_X` / `R_Y` / `R_Z` macros are unused.
- `HtmlFixtureTest.LegendAbsentByDefault` : test-side issue. The
  `.lb-legend` CSS class is always declared in the page's `<style>`
  block; the test should look for `<div class="lb-legend">`
  specifically.

Two cosmetic gaps were noticed while reviewing the golden files and
also belong in R.1.10.2:

- Conditional gate decoration omits the `c[k]=v` tag near the c-wire
  in ASCII output. The strut drops correctly but the value annotation
  is missing.
- TallBox padding leaves a trailing space inside the label box on the
  anchor row and an over-wide empty box on the bottom row.

### Results

- 1029 tests across 83 suites; 1024 passing, 5 known failures (Linux/
  WSL, clang 18, Release).

## [R.1.10.0] - 2026-05-20

### Added

- `QuantumCircuit::draw(DrawMode, DrawOptions)` : new public API replacing the
  primitive `to_ascii()` rendering with a layered, parameter-aware visualiser.
  Four output backends behind a single layout pass:
  - `DrawMode::ASCII` : monospaced UTF-8 grid with `ascii_safe` portable
    fallback (`-|+*X[]`). Layered ASAP packing, multi-row tall boxes for
    `UNITARY` and the `TallBox` interaction gates, conditional decoration on
    the bundled c-wire.
  - `DrawMode::SVG` : self-contained SVG with inline `<style>`, semantic
    `.lb-*` class names, and `data-gate` / `data-col` / `data-qubits`
    attributes on every `<g class="lb-glyph">` for downstream interactivity.
    No external CSS, no external fonts.
  - `DrawMode::LATEX` : a `quantikz` environment (no `\documentclass` shell).
    Gate boxes via `\gate{}` / `\gate[N]{}`, controls via `\ctrl{offset}` /
    `\octrl{offset}`, targets via `\targ{}`, swaps via `\swap{offset}` /
    `\targX{}`, measurements via `\meter{}`, resets via `\push{\ket{0}}`,
    barriers via `\barrier[\dashed]{N}`. Defensive `\text{...}` wrap for
    labels with parens, commas, or non-ASCII glyphs.
  - `DrawMode::HTML` : a standalone HTML page embedding the SVG with hover
    styling (no JavaScript). Page-level CSS targets the SVG's existing
    `data-*` attributes for `:hover` rules.
- `DrawOptions` : per-call configuration covering `fold_width` (ASCII wrap
  column; 0 disables), `show_clbits` (hide the bundled c-wire by default),
  `show_params`, `ascii_safe`, `param_format` (`ParamFormat::Pretty` snaps
  pi/2, pi/4, etc.; `ParamFormat::Raw` always uses `%.4f`), `cell_width_px`,
  `cell_height_px`, `include_legend`.
- `include/lindblad/visualisation.hpp` : lightweight public re-export header
  for callers that only need the option types.
- Three-tier gate catalogue under `src/visualisation/`:
  - `gate_symbols.cpp` : Tier 1 declarative `GateSymbol` table for the 22
    single-qubit box gates (Hadamard, Pauli, phase, sqrt(X), U-family, plus
    the symbolic `PARAM_*` variants).
  - `composite_catalogue.cpp` : Tier 2 declarative `CompositeGate` table for
    `CX CY CZ CH SWAP ISWAP CRX CRY CRZ CP CU CCX CCZ CSWAP RCCX`, with a
    new `TallBox` role for the symmetric two-qubit interaction gates
    `RXX RYY RZZ RZX ECR`. CZ and CCZ use `CtrlBullet` on every involved
    qubit (symmetric phase, no dedicated dot-target primitive).
  - `gate_builders.cpp` : Tier 3 hand-written builders for `BARRIER`,
    `MEASURE`, `RESET`, `UNITARY` (whose visuals do not fit either table).
- Backend-agnostic intermediate model in `src/visualisation/document.hpp`:
  closed 7-kind `GlyphPart` variant (`BoxPart`, `CtrlBulletPart`,
  `XorTargetPart`, `SwapXPart`, `MeasurePart`, `ResetPart`, `BarrierPart`),
  `Glyph`, `Layer`, `CircuitDocument`.
- `format_params.cpp` : pi-snap table covering 0, +/- pi/8, pi/6, pi/4, pi/3,
  pi/2, 2pi/3, 3pi/4, 5pi/6, pi, 3pi/2, 2pi, 3pi, 4pi within tolerance 1e-6;
  `ParamExpr` recursive renderer with precedence-aware paren wrapping and
  middle-dot multiplication.
- `layout.cpp` : ASAP packing driver `build_document` with full-width barrier
  column breaks, non-contiguous `UNITARY` row reservation, conditional gate
  c-wire serialisation when `show_clbits` is on, and post-build c-wire strut
  extension for measure / conditional glyphs.
- Python bindings expose `lindblad.DrawMode`, `lindblad.ParamFormat`,
  `lindblad.DrawOptions`, and `QuantumCircuit.draw(mode, opts)`.
- `docs/api/visualisation.md` : new full reference covering DrawMode,
  ParamFormat, DrawOptions, examples for all four backends, the three-tier
  catalogue architecture, and known limitations.

### Changed

- `QuantumCircuit::to_ascii()` is now a thin compatibility wrapper around
  `draw(DrawMode::ASCII, {})`. The original ad-hoc per-wire concatenation
  with hard-coded gate dispatch has been deleted from `src/circuit.cpp`; new
  code should call `draw()` directly.
- `docs/api/circuit.md` : replaced the ASCII Visualization section with a
  pointer to `docs/api/visualisation.md`.
- `docs/APIOverview.md` : added `visualisation.md` to the Circuit
  Construction & Manipulation deep-dive link list.

### Deferred

- Matplotlib (`mpl`) backend stays out of `DrawMode`. A `Figure` object can
  only be constructed from Python, so MPL support belongs in a future
  Python-bindings deliverable layered on top of the SVG renderer.
- Multi-line ASCII gate boxes for long parameter labels. Single-line boxes
  cover the current need; widening the column suffices for `U(0.7854, ...)`.
- ASCII folding for very wide circuits. `DrawOptions::fold_width` is wired
  through; the implementation lands when the ergonomic case is real.
- R.1.10.1 test suite for the new visualiser per the project's release
  cadence: this release adds only a `CircuitTest.DrawSmoke` smoke test
  exercising all four `DrawMode` values on a measured Bell circuit.

## [R.1.9.1] - 2026-05-20

### Note on release contents

This is nominally a `.1` test-only release for the QASM 3 parser introduced
in R.1.9.0. Four parser bugs were uncovered while running the new suite:
one of them caused a SEGFAULT mid-execution, which prevented the rest of
the suite from running. Shipping the tests without these fixes would leave
the project in an unusable state, so the fixes are folded into this
release alongside the tests rather than deferred to R.1.9.2. The fixes
are narrow regression patches strictly required for the new tests to
execute end-to-end. No new features.

### Tests
- `tests/test_qasm3_parser.cpp` (new file, 202 tests, 2 suites):
  - **Register declarations** : `qubit[N]`, `bit[N]`, single-qubit/bit
    without brackets, legacy `qreg`/`creg`, multiple registers, missing
    qubit register throws.
  - **Pragmas, comments, whitespace** : `OPENQASM`/`include` skipped,
    `//` and `/* */` comments, tabs/CR tolerated.
  - **Standard gates (1-qubit no-param)** : `h`, `x`, `y`, `z`, `s`,
    `sdg`, `t`, `tdg`, `sx`, `sxdg`, `id` (dropped).
  - **Standard gates (1-qubit parameterised)** : `rx`, `ry`, `rz`, `p`,
    `phase`, `u1`, `u2`, `u3`, `u`, `U`.
  - **Standard gates (2-qubit no-param)** : `cx`, `CX`, `cy`, `cz`,
    `ch`, `swap`, `iswap`, `ecr`.
  - **Standard gates (2-qubit parameterised)** : `crx`, `cry`, `crz`,
    `cp`, `cphase`, `rxx`, `ryy`, `rzz`, `rzx`.
  - **Standard gates (3-qubit)** : `ccx`, `toffoli`, `ccz`, `cswap`,
    `fredkin`, `rccx`.
  - **Measurements, reset, barrier** : both `c[i] = measure q;` and
    `measure q -> c[i];` forms, error on missing classical target, bare
    `reset`, explicit-qubit barrier, full-circuit barrier.
  - **Modifier `ctrl @`** : maps `x`/`y`/`z`/`h`/`swap` to their
    controlled named gates, double-`ctrl` maps `x`/`z` to `ccx`/`ccz`,
    `ctrl @ rx`/`ry`/`rz`/`p`/`phase` to controlled rotations.
  - **Modifier `inv @`** : self-inverse no-ops (H, X, CX, ...),
    pair swaps (`s` ↔ `sdg`, `t` ↔ `tdg`, `sx` ↔ `sxdg`), angle
    negation on `rx`/`ry`/`rz`, double-negation cancels.
  - **Modifier `pow(n) @`** : `pow(0)` drop, `pow(even)` on
    self-inverse drops, `pow(odd)` on self-inverse keeps, `pow(n)`
    on rotations scales the angle, negative exponents supported.
  - **Chained modifiers** : `inv @ pow(3) @ rx(θ)`, `ctrl @ inv @ rx(θ)`,
    `ctrl @ pow(2) @ x` collapses to identity.
  - **Matrix fallback path** : `pow(2) @ s` becomes UNITARY,
    `inv @ iswap` throws (multi-qubit base unsupported), `pow(3) @ t`
    builds a 2x2 UNITARY, `ctrl @ pow(2) @ s` extends to a 4x4 UNITARY.
  - **Parameter expressions** : `pi`/`tau`/`euler` constants,
    `pi/2`, `-pi`, operator precedence (mul/div over add/sub),
    parenthesised expressions, subtraction, division, float exponent
    literals, unary `+`, double-negation, complex nested expressions.
  - **Custom gate definitions** : no-param, parametric, multi-qubit,
    arithmetic in body, nested calls, param-count/qubit-count mismatch
    throws, modifier on user-defined gate throws.
  - **Classical conditioning** : single-statement `if`, block `if`,
    `else` flips condition value, bare `if (c == V)` form for
    single-bit registers, multi-bit `if (c == V)` throws, condition
    state does not leak past the block.
  - **Symbolic parameters** : `input float` registers a parameter
    name; `param_exprs` populated for symbolic angles; `bind_parameters`
    resolves to numeric `params`, throws on missing binding, skips
    numeric instructions, merges into `parameter_bindings`.
  - **ParamExpr factories and eval** : `make_literal`, `make_name`,
    `make_binary` for `+`/`-`/`*`/`/`, nested expressions, missing
    binding throws, division by zero throws, deep-copy semantics on
    copy ctor and copy-assign, move-construct preserves value.
  - **Peephole optimisation** : cancels `h;h`, `x;x`, `cx;cx`,
    `ccx;ccx`, triple-H reduces to single, respects qubit ordering
    (`cx q[0],q[1]` then `cx q[1],q[0]` does not cancel), does not
    cancel different types or different qubits, skips conditioned
    gates, skips parametric gates, cancels across unrelated qubit
    activity.
  - **Multi-register offset resolution** : two `qubit` registers
    produce contiguous global indices, two `bit` registers produce
    contiguous classical offsets, unknown qubit/classical register
    throws.
  - **Round-trips** : Bell state, GHZ, rotation chain, barrier, reset
    all survive `to_qasm3() -> from_qasm3()`.
  - **Error reporting** : unknown gate throws, `for`/`while`/`def`/
    `delay`/`stretch`/`box`/`cal` constructs throw, missing required
    args throw with descriptive message, extra qubit args throw,
    unexpected lexer character throws, missing semicolon throws.
  - **Lexer details** : empty input throws, comments-only throws,
    header-only (no qubit) throws, INT/FLOAT/leading-dot/trailing-dot/
    exponent literals all parse, multiple statements on one line.
  - **Identity gate with modifiers** : `inv @ id`, `pow(n) @ id`, and
    `ctrl @ id` all drop (identity is invariant under any modifier).
  - **Larger integration tests** : 3-qubit GHZ with measurements,
    parametric ansatz with `bind_parameters`, modifier-heavy circuit,
    custom gate with symbolic call site, measurement inside `if` block
    carries the condition, peephole interaction with barriers.
  - **UTF-8 identifier names** : Greek letter `θ` as input parameter
    name round-trips through bind correctly.

### Fixed
- `src/qasm/qasm3_parser.cpp` : classical-assignment dispatch in
  `parse_statement` now recognises bracket-less `c = measure q;` for
  single-bit registers in addition to the indexed `c[i] = measure q[j];`
  form.
- `src/qasm/qasm3_parser.cpp` : `pow(-n)` (negative integer exponent) is
  now accepted by both `parse_gate_call` and `parse_body_call`. An
  optional leading `-` or `+` is consumed before the `INT`, and the sign
  is folded into `pow_exp`.
- `src/qasm/qasm3_parser.cpp` : `input float` parameter names registered
  during `first_pass()` were being discarded by the subsequent
  `qc_ = QuantumCircuit(n_qubits_, n_clbits_)` reset in `run()`. They are
  now saved and restored across the reconstruction so
  `parameter_names` reflects the source.
- `src/qasm/qasm3_parser.cpp` : `emit_matrix_fallback` now validates the
  parameter arity against the gate's `BuiltinSpec` before calling
  `build_1q_base`. Previously a missing-angle call such as `rx q[0];`
  fell through to the fallback and dereferenced `params[0]` on an empty
  vector, causing a SEGFAULT. The fallback now throws
  `QASM3Parser: gate 'rx' expects 1 parameter(s), got 0`.
- `src/qasm/qasm3_parser.cpp` : the `id` gate is now dropped for **any**
  modifier stack (`id`, `inv @ id`, `pow(n) @ id`, `ctrl @ id`), since
  identity is invariant under inversion, exponentiation, and control
  extension. Previously `inv @ id` would slip past the early drop and
  emit an H instruction by mistake (because the `id` table entry used
  `GT::H` as a placeholder type).

### Results
- 834 tests from 74 test suites ran. All passed (Linux/WSL, 3.4s wall).

## [R.1.9.0] - 2026-05-20

### Added
- `src/qasm/qasm3_parser.cpp` — full OpenQASM 3.0 parser replacing the previous stub.
  `QASM3Lexer` is a single-pass, zero-copy tokenizer (tokens are `std::string_view` into
  the source). `QASM3Parser` is a recursive-descent parser covering: multi-register qubit
  and bit declarations (`qubit[N] name;` plus legacy `qreg name[N];` form), gate modifiers
  `ctrl @ / inv @ / pow(n) @` with arbitrary chaining, the `stdgates.inc` library, user-
  defined `gate` bodies with recursive inlining and parameter substitution, classical
  `if (c[i] == V) { ... } else { ... }` conditioning, `measure`/`reset`/`barrier`, and
  symbolic `input float[N] θ;` parameters. Unknown gates and timing/loop constructs throw
  `std::runtime_error` with the offending token and line number (no silent skips).
- `include/lindblad/circuit.hpp` — new `ParamExpr` struct (Literal / Name / BinaryOp tree)
  for symbolic parameter expressions, with deep-copy semantics. `Instruction::param_exprs`
  added alongside the existing numeric `params` so the parser can emit symbolic gates
  without forcing eager evaluation.
- `include/lindblad/circuit.hpp` — `QuantumCircuit::bind_parameters(bindings)` evaluates
  every instruction's `ParamExpr` tree against the supplied bindings, populates `params`,
  and clears `param_exprs`. Designed for VQE-style parameter sweeps over a single circuit.
- `src/qasm/qasm3_parser.cpp` — modifier resolution prefers named fast paths
  (`ctrl @ x → cx`, `ctrl @ ctrl @ x → ccx`, `ctrl @ z → cz`, `ctrl @ rx(θ) → crx(θ)`,
  `inv @ s → sdg`, `inv @ rx(θ) → rx(-θ)`, `pow(n) @ rx(θ) → rx(n·θ)`). Combinations that
  don't map to a named gate fall back to explicit matrix composition (1-qubit base
  matrix → conjugate-transpose on `inv` → binary-exponentiation on `pow(n)` → block-
  diagonal extension on each `ctrl`) and are emitted as `UNITARY`.
- `src/qasm/qasm3_parser.cpp` — parse-time peephole window: tracks a per-qubit history
  stack of live instruction indices and cancels self-inverse pairs (`h; h`, `cx; cx`,
  etc.) on identical qubit lists. `pow(0) @ <gate>` is dropped during modifier
  resolution. Cancellations are recorded in a parallel boolean vector and swept at the
  end so mid-vector erases don't invalidate other indices.

### Changed
- `src/circuit.cpp` — `QuantumCircuit::from_qasm3()` now forwards to the new
  `qasm3_parse_impl()` bridge function instead of throwing "not yet implemented".

### Documentation
- `docs/api/qasm.md` — new API deep-dive page covering both QASM 2 and QASM 3
  parsers and serialisers: header/namespace, lexer + parser internals, supported
  constructs, modifier-resolution table (named fast paths + matrix fallback),
  parse-time peephole semantics, the `ParamExpr` + `bind_parameters()` symbolic
  parameter workflow, the error catalogue for unsupported constructs, three
  round-trip examples (Bell, VQE ansatz with `input float`, gate modifiers),
  and a common-pitfalls section.
- `README.md` — added `docs/api/qasm.md` row to the API Reference Pages table.
- `docs/APIOverview.md` — Circuit Construction section now mentions both QASM
  dialects and the `ParamExpr` / `bind_parameters()` workflow; added
  `docs/api/qasm.md` to the deep-dive links.
- `docs/api/circuit.md` — added `param_exprs` to the `Instruction` field list,
  documented `QuantumCircuit::bind_parameters()` alongside `assign_parameters`,
  and rewrote the `from_qasm3()` description with the full feature list.

## [R.1.8.2] - 2026-05-20

### Fixed
- `src/algorithms/shor.cpp` — `find_order`: two `int` bit-shift overflows corrected to `1ULL` (`m` promoted to `uint64_t`; phase divisor `1 << n_eval` → `1ULL << n_eval`). Overflows triggered silently for `n_eval > 30`, i.e. all `N` requiring more than 15 target qubits.

### Tests
- `tests/test_shor.cpp` — `FindOrderA2N15` / `FindOrderA7N15`: replaced single-shot lenient checks with 10-seed loops asserting at least one valid order is returned; removes the unconditional `r == 0` pass.
- `tests/test_shor.cpp` — `CfConvergents*` (7 tests): direct tests of `Shor::cf_convergents` covering exact rational phases (1/4, 1/2, 1/3), irrational approximation (golden ratio, max-denom enforcement), and edge cases (`max_denom=1`, `x≈0`, `x≈1`).
- `tests/test_shor.cpp` — `UnitaryGatesAreUnitary`: verifies that every `UNITARY` instruction in the period-finding circuit satisfies U†U = I to 1e-10.
- `include/lindblad/algorithms.hpp` — `Shor::cf_convergents` promoted to `public static` method to enable direct testing.

### Results
- 632 tests from 72 test suites ran. All passed.

## [R.1.8.1] - 2026-05-20

### Tests
- `tests/test_shor.cpp` — New test suite for `algorithms::Shor` covering classical pre-screening paths (even N, perfect powers, trial GCDs), exception handling (N < 4, prime N), circuit structural validation (qubit counts, Hadamard initialization, target register |1⟩, UNITARY gate count, no measurements), direct order-finding verification (ord₁₅(2), ord₁₅(7)), backend parity (DM, MPS), seed reproducibility, and Options/Result field correctness.

### Results
- 624 tests from 72 test suites ran. All passed.

## [R.1.8.0] - 2026-05-20

### Added
- `algorithms::Shor` — integer factorisation via quantum order finding (Shor 1994).
  `Shor::factorize(N)` performs classical pre-screening (even N, perfect powers,
  small trial GCDs) then quantum period finding via a QPE-based circuit.
  `Shor::build_period_finding_circuit(a, N, n_eval, n_target)` and
  `Shor::find_order(a, N, n_eval, backend)` are exposed for testing and composition.
  Supports STATEVECTOR (default), DENSITY_MATRIX, and MPS backends.
  CLIFFORD backend is not supported (modular exponentiation is non-Clifford).
  Practical for N ≤ ~100; larger N requires exponentially more simulation memory.

### Documentation
- `docs/algorithms/shor.md` — Algorithm explanation page covering theory, circuit architecture, backend compatibility, and usage examples.
- `docs/api/shor.md` — API deep dive for the `Shor` class, `Options`, `Result`, and all public methods.
- `docs/APIOverview.md` — Added `algorithms::Shor` to the class index and deep dive links.
- `docs/MasterDocumentation.md` — Added `shor.md` to algorithm documentation map.

## [R.1.7.8] - 2026-05-19

### Tests
- `tests/test_primitives.cpp` — New test suite covering `Estimator` and `Sampler` primitives, including exact statevector evaluation, analytical parameter-shift gradient verification, noisy path dispatch, and batch execution consistency.
- `tests/test_dag.cpp` — New test suite for `DAGCircuit` covering topological sorting, parallel layer extraction, dependency tracking, and graph properties.
- `tests/test_qasm_parser.cpp` — New test suite for QASM 2.0 parsing covering `QASM2Parser`, multi-register layouts, and gate resolution.

### Documentation
- `docs/api/estimator.md` — Updated the `run_single` exact path to accurately reflect the R.1.7.7 optimization using `StatevectorSimulator::eval_expectation`.
- `docs/api/simulators.md` — Added a "Fast Expectation Values" section detailing the `eval_expectation` API and its memory benefits.
- `docs/MasterDocumentation.md` — Bumped the documentation status tracker to R.1.7.8.

### Results
- 594 tests from 71 test suites ran. All passed.


## [R.1.7.7] - 2026-05-19

### Changed
- `StatevectorSimulator::eval_expectation` — new method; runs circuit into the
  thread-local working buffer and returns ⟨ψ|H|ψ⟩ directly, with no
  `Result::final_state` allocation. For variational hot paths (VQE, QAOA).
- `Estimator::run_single` — ideal path (no noise, shots=0) now calls
  `eval_expectation` instead of `run().final_state`.

### Results
- 556 tests from 67 test suites ran. All passed.

## [R.1.7.6] - 2026-05-19

### Fixed

- **`src/transpiler/layout/sabre_layout.cpp`**: `SabreLayout::run`, `sabre_run`, `sabre_heuristic`, and `SABRERunResult` extracted from `trivial_layout.cpp` into their own translation unit. File was previously an empty stub; implementation now lives where the build system and structural convention expect it.
- **`src/transpiler/layout/trivial_layout.cpp`**: Stripped to `TrivialLayout::run` only; removed SABRE-specific includes (`<algorithm>`, `<limits>`, `<numeric>`, `<unordered_map>`, `<vector>`) that are no longer needed.
- **`tests/test_bug_regression.cpp`**: B8 header comment updated to reflect the structural fix resolved in R.1.7.6.

## [R.1.7.5] - 2026-05-19

### Fixed

- **`src/simulators/mps_sim.cpp`** (B3): `mps_apply_instruction` now intercepts `UNITARY` gates before the size-based dispatch; the 2-qubit path previously fell through to `gate4x4`'s identity default, silently dropping every custom unitary matrix. `mps_from_sv` now bit-reverses statevector indices on read, reconciling the MPS (qubit 0 = MSB of site index) and statevector (qubit 0 = LSB) conventions.
- **`src/simulators/density_matrix_sim.cpp`** (B6): `apply_inst` lambda now applies `before_gate` Kraus channels before the gate unitary; they were previously silently ignored while `after_gate` channels were applied correctly.
- **`src/primitives/estimator.cpp`** (B5): `run_single` routes through `DensityMatrixSimulator` when `options.noise_model` is non-ideal or `options.shots > 0`. The exact statevector path is retained for the ideal zero-shot case.
- **`src/circuit.cpp`** (B7): `to_qasm2()` no longer emits `UNITARY` or `PARAM_*` gates as comments. 1-qubit `UNITARY` → ZYZ Euler decomposition to `u(θ,φ,λ)`; multi-qubit `UNITARY` → custom gate block definition + call; `PARAM_*` → standard gate name with symbolic parameter string.

### Tests

- **`tests/test_bug_regression.cpp`**: New file — 14 black-box regression tests covering all 8 open bugs from R.1.7.4 (B1 `from_qasm2`, B2 custom register names ×2, B3 MPS UNITARY, B4 DM RCCX ×3, B5 Estimator noisy path ×2, B6 `before_gate` noise ×3, B7 `to_qasm2` UNITARY/PARAM ×3, B8 SabreLayout ×2). 556 tests total across 67 suites — all passing.

## [R.1.7.4] - 2026-05-19

### Changed

- **`NOTICE`**: Rewritten — updates stale Q++/v1.0 content to Lindblad SLA v2.1; adds full third-party component notices for Eigen (MPL-2.0), NLopt (LGPL-2.1, static-link relinking note), GoogleTest (BSD 3-Clause), Google Benchmark (Apache 2.0), and pybind11 (BSD 3-Clause); includes source-download warning for test and benchmark files in GitHub archives.
- **`LICENSE`**: Revised to Version 2.1. §14 Third-Party Components added — points to `NOTICE` for full notices; states that non-commercial licensees' obligations under third-party licenses are independent of this Agreement; omits commercial context (addressed in individual license agreements).
- **`CMakeLists.txt`**: `cmake_minimum_required` bumped to 3.21; `EIGEN_MPL2_ONLY` compile definition added to `lindblad_core` (restricts Eigen inclusion to MPL-2.0-only headers); `LINDBLAD_BUILD_TESTS` option added defaulting to `PROJECT_IS_TOP_LEVEL` with guarded `enable_testing()` / `add_subdirectory(tests)` and conditional `FetchContent_MakeAvailable(googletest)`; `LINDBLAD_BUILD_BENCHMARKS` default changed from `ON` to `PROJECT_IS_TOP_LEVEL`; build options moved before `FetchContent_MakeAvailable` calls so all fetches are conditional.
- **`lindblad-page/src/pages.tsx`**: `ThirdPartyNotices` component and section added to the license page listing all five dependencies with license identifiers and usage notes. `KEY_TERMS` corrected for SLA v2.1 structure: §3↔§4 section numbers swapped (§3 = Redistribution, §4 = Commercial use); §3 body updated to reflect §3.1 permitted private sharing; standalone Modifications row merged into §2 (Permitted use); §7 Citations renamed §5 Attribution & citations; §14 Third-party components row added. PATH A card: redistribution bullet updated to reflect §3.1 permitted private sharing. All SLA version references updated to v2.1.
- **`lindblad-page/src/components/chrome.tsx`**: SLA version updated to v2.1.

## [R.1.7.3] - 2026-05-19

### Changed

- **LICENSE**: Revised to Version 2.0. §3 rewritten: §3.1 permits private non-commercial redistribution of unmodified copies to individual peers and collaborators under same-license passthrough, no-charge, and attribution-preservation conditions; §3.2 enumerates prohibited acts (public distribution, modified distribution without authorization, commercial use, sublicensing). Description updated to "C++23 quantum computing framework" throughout. §6.6 added — Author may acknowledge contributors in documentation or release notes at their sole discretion; former §6.6 renumbered §6.7 (No Monetary Compensation), clarified to distinguish non-monetary acknowledgment from compensation.
- **`CITATION.cff`**: `abstract` and `preferred-citation.title` updated to "C++23 Quantum Computing Framework"; `license` updated to `LicenseRef-Lindblad-2.0`.
- **`lindblad-page/src/pages.tsx`**: Website synced to current project state. Capability matrix: QFT row added (Statevector native, DM/Clifford/MPS supported). Algorithm catalog: QFT entry added (standard · inverse · approximate · semi-classical feedforward variants; all four simulator backends; new `Transform` filter family); header corrected from "Eight families" to "Nine families"; lead paragraph updated to describe the `QuditBackend` surface (Statevector · DM · MPS · Clifford for prime d) used by the qudit algorithm suite. Architecture section: QFT and qudit generalizations (BV · DJ · Grover · QPE · Simon) added to ALGORITHMS row; qudit simulator variants added to SIMULATORS row. License page: lead text corrected to reflect v2.0 private redistribution permission; all SLA version references updated to v2.0.
- **`lindblad-page/src/components/chrome.tsx`**: SLA version updated to v2.0 in footer.

## [R.1.7.2] - 2026-05-17

### Fixed

- **`QuditCliffordSimulator::apply_H`** (`src/qudit/qudit_clifford.cpp`): Corrected
  Hadamard conjugation rule. Was `x ← z, z ← −x`; correct qudit QFT rule is
  `x ← −z mod d, z ← x`. Phase update `phase −= 2·old_x·old_z` was already correct.

- **`QuditCliffordSimulator::apply_CSUM` / `apply_CSUM_dag`** (`src/qudit/qudit_clifford.cpp`):
  Fixed Gottesman-style phase cross-term. Was `phase −= 2·z_c·x_t`; correct
  term (from reordering Z_t^{b_t} past X_c^{a_c} in normal form) is
  `phase −= 2·x_c·z_t` (and `+= 2·x_c·z_t` for the dagger).

- **`QuditCliffordSimulator::measure_qudit`** (`src/qudit/qudit_clifford.cpp`):
  Rewrote deterministic-outcome path. Solves a linear system over Z_d to find
  the unique stabilizer combination equal to Z_q, reads the outcome from that
  combination's phase via `phase + 2·m·k ≡ 0 (mod 2d)`, and collapses the
  tableau to the post-measurement state. The previous scan returned the outcome
  but did not update the tableau.

- **`QuditBernsteinVazirani::solve` (Clifford path)** (`src/algorithms/bernstein_vazirani.cpp`):
  Measures the ancilla once, then recovers each query qudit from an independent
  Clifford state snapshot to avoid cross-talk between successive stateful
  `measure_qudit` calls.

- **`QuditDensityMatrix::apply_to_bra` / `apply_to_bra_2q` / `apply_kraus_1qudit` / `apply_lindblad_step`**
  (`src/qudit/qudit_density_matrix.cpp`): Removed pre-built U†/K†/L† auxiliary
  matrices; inline `U[k·d+l].conj()` directly in the multiply loop. The bra-side
  transform requires the element-wise conjugate conj(U), not the conjugate-transpose
  U† — the previous code applied the wrong operation.

### Changed

- **`docs/api/qudit-simulators.md`**: Corrected Gate API table — `apply_H` rule
  (`x_q ← −z_q, z_q ← x_q`), `apply_CSUM` / `apply_CSUM_dag` phase cross-terms
  (`2·x_c·z_t`; dagger term was previously omitted). Extended measurement
  description to document the linear-system solve used for determined outcomes.
  Fixed broken Simon anchor (`#quditsimone` → `#quditsimonsalgorithm`). Added
  `test_qudit_simulators.cpp` reference.
- **`docs/api/qudit.md`**: Added `tests/test_qudit_simulators.cpp` to Related Files.
- **`docs/algorithms/bernstein-vazirani.md`**: Replaced stale "distributed BV tests are
  planned for R.1.4.1" note with the completed test reference (`tests/test_classic_algorithms.cpp`, R.1.4.1).

## [R.1.7.1] - 2026-05-17

### Tests

- `tests/test_qudit_simulators.cpp` — 90 tests across 14 suites covering the full R.1.7.0 backend suite:
  - `QuditDensityMatrix` (20 tests): zero-state initialisation, purity, statevector construction, `apply_1qudit`/`apply_2qudit` agreement with `QuditStatevector`, trace preservation after gates (d=3), Kraus trace preservation (depolarising d=2), purity decay (d=2/d=3), amplitude damping population decay, `apply_noise` dispatch, Lindblad Euler step, `measure` collapse, `partial_trace` (zero state, entangled state, empty-keep throws)
  - `QuditMPS` (12 tests): zero-state init (d=2/d=3), statevector round-trip (d=2/d=3/d=5), norm unity after gates, `apply_1qudit` agreement with SV (d=2/d=3), `apply_2qudit` adjacent and non-adjacent agreement with SV, `measure` zero-state, `left_canonicalize` norm preservation
  - `QuditClifford` (13 tests): tableau initialisation (d=2/d=3), `apply_X` phase update, `apply_H` X/Z swap and double-H identity, `apply_CSUM` target-X and control-Z updates, `measure` zero-state (d=2/d=3), H-then-measure uniform distribution (d=2), non-prime d=4/d=6 throws, prime d=5 constructs
  - `QuditNoiseModel` (8 tests): Kraus operator counts for depolarising (d=2/d=3), amplitude damping (d=2/d=3), phase damping (d=2/d=3), `add_depolarizing` registration, `amplitude_damping_lindblad` rate
  - `QuditBV_Backend` (8 tests): STATEVECTOR/DENSITY_MATRIX/MPS/CLIFFORD backends recover secret (d=2); Clifford d=3 and d=5; all-backends agreement on d=2
  - `QuditBV_Errors` (2 tests): invalid-d and zero-length-secret throw paths
  - `QuditDJ_Backend` (6 tests): constant and balanced oracles across STATEVECTOR/DENSITY_MATRIX/MPS backends (d=3)
  - `QuditDJ_Errors` (1 test): invalid-d throw
  - `QuditGrover_Backend` (4 tests): STATEVECTOR/DENSITY_MATRIX/MPS success rate; CLIFFORD throws
  - `QuditQPE_Backend` (4 tests): phase recovery across STATEVECTOR/DENSITY_MATRIX/MPS; CLIFFORD throws
  - `QuditQPE_Errors` (2 tests): invalid-d and mismatched-size throws
  - `QuditSimon_Backend` (6 tests): period recovery across STATEVECTOR/DENSITY_MATRIX/MPS for d∈{3,5,7}; CLIFFORD throws
  - `DM_SV_Agreement` (2 tests): density-matrix trace and purity match statevector reference (d=2/d=3) after gate sequence
  - `MPS_SV_Agreement` (2 tests): MPS amplitude agreement with statevector after multi-gate circuit (d=2/d=3)

### Results

- 538 tests across 66 suites — 526 passed, 12 failed (798 ms, WSL/Clang). Failures resolved in R.1.7.2.

## [R.1.7.0] - 2026-05-17

### Added

- **`QuditNoiseModel`** — `include/lindblad/qudit/qudit_noise_model.hpp`, `src/qudit/qudit_noise_model.cpp`:
  - `depolarizing_channel(d, p)` — d²-Kraus-operator depolarizing channel for a single qudit
  - `amplitude_damping_channel(d, gamma)` — d-operator amplitude damping
  - `phase_damping_channel(d, gamma)` — (d+1)-operator phase damping
  - `lindblad_op(d, L)` — single Lindblad operator wrapped as a `QuditLindbladOp`
  - `add_depolarizing` / `add_amplitude_damping` / `add_phase_damping` convenience methods that register channels into the `per_qudit` map for algorithm dispatch

- **`QuditDensityMatrix`** — `include/lindblad/qudit/qudit_density_matrix.hpp`, `src/qudit/qudit_density_matrix.cpp`:
  - Full mixed-state simulation of d^n-dimensional qudit systems; ρ stored as dim²-element flat vector (row-major)
  - `apply_1qudit(q, U)` / `apply_2qudit(q0, q1, U)` — superoperator gate application via `apply_to_ket` + conjugate `apply_to_bra` sweep
  - `apply_kraus_1qudit(q, ops)` / `apply_kraus_2qudit(q0, q1, ops)` — Kraus channel application
  - `apply_noise(model)` — dispatches all per-qudit Kraus channels from a `QuditNoiseModel`
  - `lindblad_step(ops, dt)` — first-order Euler Lindblad master-equation step
  - `apply_function_oracle(n_query, f)` / `apply_phase_oracle(phase_fn)` — unitary oracle application
  - `measure(seed)` — projective measurement with state collapse; returns digit vector
  - `partial_trace(keep_qudits)` — traces out all qudits not in `keep_qudits`; returns reduced density matrix
  - `purity()` — `Tr(ρ²)` (1.0 for pure states)

- **`QuditMPS`** — `include/lindblad/qudit/qudit_mps.hpp`, `src/qudit/qudit_mps.cpp`:
  - Tensor-network representation with `MPSSiteTensor{d, chi_L, chi_R, data}`; Eigen BDCSVD-based left-canonical construction from statevector
  - `apply_1qudit(q, U)` — O(d²·χ²) single-site contraction
  - `apply_2qudit(q0, q1, U)` — adjacent (SVD split, O(d²·χ_L·χ_R + SVD)) or non-adjacent (SWAP chain)
  - `apply_function_oracle(n_query, f)` / `apply_phase_oracle(phase_fn)` — via `to_statevector()` + reconstruct fallback
  - `to_statevector()` — O(d^n) full reconstruction; `norm()` / `left_canonicalize()`
  - `measure(seed)` — single-shot sampling

- **`QuditCliffordSimulator`** — `include/lindblad/qudit/qudit_clifford.hpp`, `src/qudit/qudit_clifford.cpp`:
  - Stabilizer tableau for prime-d qudit systems; 2n rows (rows 0..n-1 = destabilizers, rows n..2n-1 = stabilizers)
  - Heisenberg-Weyl Pauli group with phase tracking mod 2d; tableau columns = (xbits, zbits, phase) per row
  - `apply_X(q)` / `apply_Z(q)` / `apply_H(q)` / `apply_CSUM(ctrl, tgt)` with full conjugation rules
  - `measure(q, seed)` — syndrome extraction; deterministic if qudit is in eigenstate, probabilistic otherwise
  - Throws `std::invalid_argument` for non-prime d

- **`QuditBackend` enum** — `include/lindblad/qudit/qudit_backend.hpp`: `STATEVECTOR`, `DENSITY_MATRIX`, `MPS`, `CLIFFORD`

- **Backend dispatch for all qudit algorithms** — `include/lindblad/algorithms.hpp`, `src/algorithms/{bernstein_vazirani,deutsch_jozsa,grover,qpe,simon}.cpp`:
  - `QuditBernsteinVazirani::solve` — all four backends supported; CLIFFORD is valid (BV uses only Clifford gates)
  - `QuditDeutschJozsa::solve` — STATEVECTOR/DENSITY_MATRIX/MPS supported; CLIFFORD falls back to STATEVECTOR (function oracle not Clifford-simulable in general)
  - `QuditGrover::search` / `search_with_oracle` — STATEVECTOR/DENSITY_MATRIX/MPS supported; CLIFFORD throws `std::invalid_argument`
  - `QuditPhaseEstimation::estimate` — STATEVECTOR/DENSITY_MATRIX/MPS supported; CLIFFORD throws `std::invalid_argument`
  - `QuditSimon::solve` — STATEVECTOR/DENSITY_MATRIX/MPS supported; CLIFFORD throws `std::invalid_argument`
  - Noise (`QuditNoiseModel*`) applied only in the DENSITY_MATRIX path; silently ignored in all others

- **`CMakeLists.txt`** — four new source files added to `lindblad_core`: `src/qudit/qudit_noise_model.cpp`, `src/qudit/qudit_density_matrix.cpp`, `src/qudit/qudit_mps.cpp`, `src/qudit/qudit_clifford.cpp`

### Documentation

- `docs/api/qudit-simulators.md` — new: full API reference for all four qudit backend simulators; backend × algorithm compatibility matrix; usage examples for DM+noise BV, MPS QPE, and Clifford BV; Related Algorithm Pages links
- `docs/api/qudit.md` — updated: backend table expanded to 5 columns (Memory, Restrictions); "Clifford stabilizer (prime d)" corrected
- `docs/algorithms/bernstein-vazirani.md` — updated: QuditBV "Simulator Dependency" replaced with Backend table; Required Inputs expanded with `backend`/`noise`/`shots`/`seed`
- `docs/algorithms/deutsch-jozsa.md` — updated: QuditDJ "Simulator Dependency" replaced with Backend table (CLIFFORD fallback noted); Required Inputs expanded
- `docs/algorithms/grover.md` — updated: QuditGrover "Simulator Dependency" replaced with Backend table (CLIFFORD throws); Exceptions updated
- `docs/algorithms/qpe.md` — updated: QuditQPE "Simulator Dependency" replaced with Backend table (CLIFFORD throws); Exceptions updated
- `docs/algorithms/simon.md` — updated: QuditSimon "Simulator Dependency" replaced with Backend table (CLIFFORD throws); Exceptions updated
- `docs/APIOverview.md` — updated: five qudit algorithm variants added to the Algorithms class list; `qudit-simulators.md` added to deep-dives
- `README.md` — version badge updated to R.1.7.0; R.1.7.0 release row added; `docs/api/qudit-simulators.md` added to API Reference table

## [R.1.6.1] - 2026-05-15

### Tests

- `tests/test_qudit_bv.cpp` — 45 tests: `QuditStatevector` construction, normalisation, `apply_1qudit`, `apply_2qudit`, `measure`; `QuditGates` unitarity and entry-correctness for d ∈ {2,3,4,5,6,7}; `QuditBernsteinVazirani` secret recovery for n=1,2 and d ∈ {2,3,4,5,6,7}; input validation (invalid d, zero-length secret)
- `tests/test_qudit_algorithms.cpp` — 63 tests: `QuditDeutschJozsa` constant/balanced for d ∈ {2,3,5,7}; `QuditGrover` auto-iteration formula correctness, `search` success rate, `search_with_oracle` predicate path; `QuditPhaseEstimation` phase recovery for rational φ; `QuditSimon` period recovery for d ∈ {3,5,7} with GF(d) scalar-equivalence assertions; `shift_eigenstate` construction for d ∈ {2,3,5}. (2 N=2 Grover tests omitted — P=0.5 is the theoretical maximum for a 2-state search regardless of target.)

### Results

- 448 tests across 52 suites — all passed (788 ms, WSL/CLang).

## [R.1.6.0] - 2026-05-15

### Added

- **Qudit statevector layer** — `include/lindblad/qudit/qudit_statevector.hpp`, `src/qudit/qudit_statevector.cpp`:
  - `QuditStatevector(n, d)` — d^n-dimensional statevector with mixed-radix (little-endian) indexing; `amplitudes[0] = 1` at construction
  - `apply_1qudit(q, U)` — applies d×d unitary to qudit q via stride-d tensor contraction
  - `apply_2qudit(q0, q1, U)` — applies d²×d² unitary to qudits (q0, q1); base-index scan avoids full d^n pass
  - `apply_kqudit(qudits, U)` — applies d^k×d^k unitary to k distinct qudits; dispatches to 1/2-qudit fast paths for k≤2
  - `apply_function_oracle(n_query, n_output, f)` — unitary oracle `|x⟩|y⟩ → |x⟩|(y+f(x)) mod d⟩` via amplitude permutation
  - `apply_phase_oracle(phase_fn)` — per-basis-state phase multiplication; used by Grover oracle and diffusion
  - `measure(seed)` — cumulative-probability sampling; returns `vector<int>` of d-ary digits
  - `index_to_digits` / `digits_to_index` — static mixed-radix conversion helpers

- **Qudit gate library** — `include/lindblad/qudit/qudit_gates.hpp`, `src/qudit/qudit_gates.cpp`:
  - `qft_matrix(d)` — d×d QFT: `F[j,k] = ω^{jk}/√d`, `ω = exp(2πi/d)`
  - `iqft_matrix(d)` — d×d inverse QFT (conjugate transpose of `qft_matrix`)
  - `shift_matrix(d, m)` — d×d forward shift: `X|k⟩ = |(k+m) mod d⟩`; `X[j,k] = 1` if `j = (k+m) mod d`
  - `cadd_matrix(d, s)` — d²×d² controlled-ADD: `|x⟩|y⟩ → |x⟩|(y+s·x) mod d⟩`
  - `controlled_power_matrix(d, U, k)` — d²×d² gate where clock value `c` applies `U^{c·k}` to the target qudit; built via `mat_pow` (binary exponentiation, O(log m) matrix multiplications)

- **Qudit simulator** — `include/lindblad/qudit/qudit_simulator.hpp`, `src/qudit/qudit_simulator.cpp`:
  - `QuditSimulator::run(sv, ops, seed)` — applies a sequence of `QuditGateOp` (SINGLE or TWO type) to a statevector, then measures once; returns outcome digits and wall-clock time

- **`QuditBernsteinVazirani`** — `src/algorithms/bernstein_vazirani.cpp`:
  - Recovers secret `s ∈ Z_d^n` from `f(x) = s·x mod d` in a single quantum query; ancilla prepared in `|−⟩_d = F_d·X^{d-1}|0⟩`; CADD oracle applies controlled-ADD per query qudit; IQFT decodes phase kickback; majority-vote over `shots` for robustness
  - `oracle_gate(d, s_i)` — returns `cadd_matrix(d, s_i)` for use in custom circuit construction
  - Works for any `d ≥ 2` including composite d

- **`QuditDeutschJozsa`** — `src/algorithms/deutsch_jozsa.cpp`:
  - Distinguishes constant from balanced `f: Z_d^n → Z_d` in one oracle query; ancilla `|−⟩_d` picks up phase `ω^{f(x)}`; all-zero measurement → CONSTANT, any non-zero digit → BALANCED
  - Requires `d ≥ 2`; works for any n ≥ 1

- **`QuditGrover`** — `src/algorithms/grover.cpp`:
  - QFT-based amplitude amplification for d-ary search: each iteration applies the phase oracle (`−1` to marked state), `F_d†`, `R_0` (phase `−1` to non-`|0...0⟩`), `F_d`
  - Auto-iteration count uses exact formula `round(π/(4·arcsin(1/√N)) − 0.5)` (correct for all N; approximation `round(π/4·√N)` was wrong for N=4 and N=5)
  - `search(n, d, target, ...)` — target given as `vector<int>`; delegates to `search_with_oracle`
  - `search_with_oracle(n, d, is_marked, ...)` — predicate oracle; shots histogram; returns mode outcome and empirical probability

- **`QuditPhaseEstimation`** — `src/algorithms/qpe.cpp`:
  - Estimates eigenphase `φ ∈ [0,1)` of a d×d unitary `U` given its eigenstate: `m` clock qudits in little-endian order; clock qudit `j` applies `controlled_power_matrix(d, U, d^j)`; d-ary IQFT on clock; phase decoded as `φ = Σ_j digit_j / d^{j+1}`
  - Input validation: `d ≥ 2`, `m ≥ 1`, `U` must be `d×d`, eigenstate must have length `d`

- **`QuditSimon`** — `src/algorithms/simon.cpp`:
  - Finds hidden period `s ∈ Z_d^n` of `f(x) = f(y) ↔ x − y ≡ 0 or s (mod d)` using O(n) quantum queries and GF(d) Gaussian elimination
  - Quantum circuit: 2n qudits; `F_d` on query register, `apply_function_oracle`, `F_d†` on query, measure; collect n-1+extra_samples non-zero non-duplicate vectors
  - Classical post-processing: `null_space_gf` — reduced row echelon form over GF(d); modular inverse via Fermat's little theorem (`a^{p-2} mod p`)
  - Requires `d` prime (GF(d) field structure); composite d throws `std::invalid_argument`

### Fixed

- **`shift_matrix` forward-shift convention** (`src/qudit/qudit_gates.cpp`) — implementation set `X[row=j, col=(j+m)%d] = 1` (backward shift: `X|k⟩ = |(k−m) mod d⟩`); corrected to `X[row=(k+m)%d, col=k] = 1` (forward shift: `X|k⟩ = |(k+m) mod d⟩`). This was the root cause of all QuditBV secret-recovery failures for `d ≥ 3` (ancilla prepared in `|1⟩` instead of `|d−1⟩`, yielding `−s mod d` instead of `s`)
- **`qudit_grover_auto_iters` exact formula** (`src/algorithms/grover.cpp`) — replaced `round(π/4·√N)` with `round(π/(4·arcsin(1/√N)) − 0.5)` to minimise `|(2R+1)θ − π/2|`; old formula gave R=2 for N=4 (optimal R=1, P=1.0) and N=5 (optimal R=1, P≈0.97)

### Documentation

- `docs/algorithms/bernstein-vazirani.md` — added full `QuditBernsteinVazirani` section: purpose, theory (phase kickback in Z_d^n), circuit diagram, gate definitions, complexity, invocation, supported d, Result, exceptions, simulator dependency, pitfalls
- `docs/api/bernstein-vazirani.md` — added `QuditBernsteinVazirani` section: `Result`, `solve`, `oracle_gate`, exceptions; updated Family Overview
- `docs/algorithms/deutsch-jozsa.md` — added `QuditDeutschJozsa` section: circuit, phase kickback, promise, invocation, Result, exceptions, simulator dependency
- `docs/api/deutsch-jozsa.md` — added `QuditDeutschJozsa` section: `Verdict` enum, `Result`, `solve` signature
- `docs/algorithms/grover.md` — added `QuditGrover` section: circuit table, iteration formula derivation, `search` + `search_with_oracle` examples, Result, exceptions
- `docs/api/grover.md` — added `QuditGrover` section: `Result`, `search`, `search_with_oracle` signatures and throws
- `docs/algorithms/qpe.md` — added `QuditPhaseEstimation` section: m+1 qudit circuit, little-endian phase decode, `controlled_power_matrix` construction, invocation, pitfalls
- `docs/api/qpe.md` — added `QuditPhaseEstimation` section: `Result`, `estimate` signature
- `docs/algorithms/simon.md` — added `QuditSimon` section: 2n-qudit circuit, GF(d) Gaussian elimination, prime-d restriction, invocation, pitfalls
- `docs/api/simon.md` — added `QuditSimon` section: `Result`, `solve` signature, `extra_samples`, prime-d note
- `docs/api/qudit.md` — new file: qudit layer overview (`QuditStatevector`, `QuditGates`, `QuditSimulator`); implemented algorithm list; design notes on simulator extensibility
- `README.md` — version badge updated to R.1.6.0; R.1.6.0 release row added; `docs/api/qudit.md` added to API Reference table

## [R.1.5.1] - 2026-05-14

### Tests

- `tests/test_feedforward_qft.cpp` — new file: 9 test suites, 100 tests covering feedforward infrastructure and semi-classical QFT:
  - `CircuitFeedforwardAPI` (17) — `p_if`/`add_if` circuit construction: type, qubit, clbit, angle, and `condition_value` fields; fluent chaining; out-of-range qubit/clbit throws
  - `FeedforwardStatevector` (7) — conditional-X on SV: gate applied/skipped for `clval` 0 and 1, two independent classical bits triggering different targets, non-conditional gates after `p_if` still execute, total shots preserved
  - `FeedforwardDensityMatrix` (7) — same conditional-X matrix on DM; Bell-state correctness in single-pass (no-feedforward) mode; mid-circuit DM collapse with feedforward active; total shots preserved
  - `FeedforwardClifford` (15) — conditional-X; `P(0)`=I, `P(π/2)`=S, `P(π)`=Z, `P(3π/2)`=SDG behaviour; non-Clifford `P(π/4)` throws from direct sim and returns `success=false` from `LocalBackend`; `is_clifford()` recognition for all Clifford angles; conditional `p_if` with Clifford angle on Clifford backend
  - `FeedforwardMPS` (3) — conditional-X: gate applied, gate skipped, and `clval=0` case
  - `BuildIterativeCircuit` (17) — qubit/clbit counts for n=1..4; exact instruction count for n=1..4; type, qubit, clbit, angle, and condition per position for n=2 and n=3; all `MEASURE` instructions map qubit j→clbit j; all `p_if` instructions use `clval=1`; invalid n throws
  - `BuildIterativeInverseCircuit` (13) — same structural checks; ascending qubit order (opposite of forward); negative angles; forward vs inverse angle-sign comparison for n=2; same total instruction count as forward for n=1..5
  - `RunIterativeCorrectness` (18) — `shots=0` throws on both overloads; n=1 `|+⟩`→"0" and `|−⟩`→"1" deterministically on all 4 backends; `N2_FeedforwardPGateExercised`: `|+i⟩⊗|−⟩` input gives deterministic "11" on all 4 backends (proves the conditional `P(π/2)` gate actually fired); uniform distribution for n=2 `|00⟩` input; result fields (`n_qubits`, `clifford_compatible`, `success`, total shots)
  - `RunIterativeInverse` (6) — n=1 deterministic on SV; `N2_InverseFeedforwardExercised`: `|−⟩⊗|+i⟩` input gives deterministic "01" on SV, DM, and MPS (proves the negative-angle conditional `P(-π/2)` gate fired); total shots preserved
- `tests/CMakeLists.txt` — registered `test_feedforward_qft.cpp`

### Results

- 340 tests across 45 suites — all passed (921 ms, WSL/Clang).

## [R.1.5.0] - 2026-05-14

### Added

- **`QFT` class** — new standalone algorithm (`include/lindblad/algorithms.hpp`, `src/algorithms/qft.cpp`):
  - `QFT::build_circuit(n)` — exact n-qubit quantum Fourier transform circuit
  - `QFT::build_inverse_circuit(n)` — inverse QFT (IQFT)
  - `QFT::build_aqft_circuit(n, m)` — approximate QFT (Kitaev/Coppersmith) with `m`-level phase truncation
  - `QFT::apply(circuit, opts)` — compose QFT onto an existing circuit; returns `QFTResult`
  - `QFT::run(circuit, shots, seed, opts)` — execute; returns `QFTResult` with backend result, qubit count, and Clifford-compatibility flag
  - `Options` struct: `approximation_degree` (0 = exact), `do_swaps` (default true)
  - Clifford-simulable for n ≤ 2 (exact) or AQFT with `m = 1`
  - `build_iterative_circuit(n)` — semi-classical (Griffiths-Niu) forward QFT: processes qubits `n-1` down to `0`; classically-conditioned `P(π/2^{k-j})` gates replace quantum `CP` gates, driven by prior measurement outcomes `c[k]`; output is `n` classical bits
  - `build_iterative_inverse_circuit(n)` — inverse semi-classical QFT: processes qubits `0` up to `n-1`; `P(-π/2^{j-k})` feedforward rotations
  - `run_iterative(input_state, backend, shots, seed)` — compose `input_state` with the iterative QFT circuit and execute on any of the four backends; `shots` must be `> 0`
  - `run_iterative(input_state, shots, seed)` — convenience overload using the default Statevector backend

- **Feedforward infrastructure** — classically-conditioned gate execution across the full framework:
  - `QuantumCircuit::p_if(angle, qubit, clbit, clval=1)` — apply `P(angle)` only if `clreg[clbit] == clval`; primary primitive for semi-classical algorithms
  - `QuantumCircuit::add_if(clbit, clval, type, qubits, params)` — general conditional gate builder for any `GateType`
  - All four simulators now honour `condition_clbit`/`condition_value` on every instruction:
    - **StatevectorSimulator** — condition check inserted before `apply_instruction` in the per-shot dispatch loop
    - **DensityMatrixSimulator** — new feedforward path: when any instruction has a condition, the simulator switches to per-shot mode; each shot re-initialises from `|0⟩⟨0|`, collapses the density matrix on `MEASURE` (project + renormalise), records outcomes in `clreg[n_clbits]`, and evaluates gate conditions; single-pass mode unchanged for circuits without feedforward
    - **CliffordSimulator** — replaced per-shot `bitstring[q]` indexing with a proper `clreg[n_clbits]` vector; `MEASURE` now writes to `inst.clbits[0]`; condition check added before gate dispatch; `P` gate mapped to equivalent Clifford operation by angle (`P(0)=I`, `P(π/2)=S`, `P(π)=Z`, `P(3π/2)=SDG`); `is_clifford()` updated to accept `P` gates whose angles are Clifford
    - **MPSSimulator** — condition check added in per-shot dispatch (classical register and mid-circuit collapse already existed from R.1.3.2)

### Changed

- `src/algorithms/qpe.cpp` — refactored inline IQFT to use `QFT::build_inverse_circuit`

### Fixed

- `docs/api/qpe.md` — typo: `tatic double estimate_phase` → `static double estimate_phase`
- `docs/algorithms/qpe.md` — corrected measurement description: implementation calls `measure_all()`, not selective evaluation-register measurement
- `docs/api/deutsch-jozsa.md` — removed false `substr(1)` claim; bitstring is an `n`-bit direct comparison with no ancilla stripping
- `docs/api/simon.md` — removed false `2n`/`substr(n)` claims; classical register is `n` bits wide, bitstring reversed directly
- `docs/algorithms/qaoa.md` — removed stale "optimizer not wired" note; `optimizer` field is fully wired (COBYLA, NELDER_MEAD, POWELL)
- `docs/api/maqaoa.md` — corrected `orbits_by_power()` description: sorts powers ascending first (order-independent); removed "order-dependent" claim
- `docs/api/backends.md` — fixed noise model example: `add_gate_error(chan, {"h","cx"})` → two separate `add_quantum_error(chan, gate)` calls per gate
- `docs/api/simulators.md` — fixed `DensityMatrixSimulator` workflow example: `noise_model.gate_error(...)` → `noise_model.add_quantum_error(NoiseChannels::depolarizing(...), gate, qubits)`

### Documentation

- `docs/algorithms/qft.md` — new file: exact QFT, AQFT (Kitaev/Coppersmith), IQFT, and semi-classical (Griffiths-Niu) iterative QFT theory; circuit description, complexity table, usage examples for all variants, Clifford-simulability analysis for n ≤ 2 and AQFT m=1, testing notes
- `docs/api/qft.md` — new file: complete API reference for all `QFT` methods — `build_circuit`, `build_inverse_circuit`, `build_aqft_circuit`, `apply`, `run`, `build_iterative_circuit`, `build_iterative_inverse_circuit`, and both `run_iterative` overloads — with inline examples, exception tables, and `Options` struct documentation
- `docs/MasterDocumentation.md` — added `qft.md` to algorithm documentation map; updated Current Priority section
- `README.md` — complete rewrite: structured documentation map table, algorithm list with class names and notes columns, build options and dependency license tables; added QFT, Dispatch, and Ising entries; removed stale "planned pages" line; added `walkthrough.md` link
- `walkthrough.md` — added `docs/algorithms/` and `docs/api/` to Related Documentation section
- `.gitignore` — added `commercial_prep.md`

## [R.1.4.1] - 2026-05-12

### Tests

- `tests/test_classic_algorithms.cpp` — added 10 unit tests for `DistributedBernsteinVazirani` covering edge cases (single party equivalence, multi-party equal/unequal splits, all-zero and all-one secrets) and algorithmic verification (quantum rounds == 1 vs classical rounds == t, party secret string slicing)

### Results

- 233 tests across 36 suites — all passed (WSL/Clang)

## [R.1.4.0] - 2026-05-12

### Added

- `include/lindblad/algorithms.hpp` — `DistributedBernsteinVazirani` class: t-party distributed BV where the n-bit secret is partitioned as `s = S_{n_0} || ... || S_{n_{t-1}}`; each party holds a local BV oracle on `(n_j + 1)` qubits; combined circuit remaps local qubit indices to the global register with a shared ancilla; recovers the full secret in one quantum round vs t classical rounds; circuit depth `2^max(n_j) + 3` vs `2^n + 3` for monolithic BV
- `src/algorithms/bernstein_vazirani.cpp` — `DistributedBernsteinVazirani::build_circuit` and `::solve` implementation appended to the BV source file

### Documentation

- `docs/algorithms/bernstein-vazirani.md` — added `DistributedBernsteinVazirani` to family list; added theory, circuit steps, complexity table, API reference, usage example, and common pitfalls sections; added **Future Work** section documenting Qudit BV as a planned architectural extension requiring d-dimensional gate support
- `docs/api/bernstein-vazirani.md` — added `DistributedBernsteinVazirani` to family overview; added `Party` struct, `build_circuit`, `solve`, and `Result` API sections
- `README.md` — version badge and release line updated to `R.1.4.0`
- `docs/api/backends.md` — version example updated to `R.1.4.0`

### Notes

- `R.1.4.1` (next patch) is reserved for the `DistributedBernsteinVazirani` test suite per dev-workflow §4 (C bump → mandatory .1 test release before any .2+ patches).

## [R.1.3.2] - 2026-05-11

### Added

- `tests/CMakeLists.txt` — added `diagnose` standalone executable (no gtest dependency) for direct algorithm output inspection

### Fixed

- **F-1** `src/simulators/statevector_sim.cpp` — `run()` called `sample_counts` on an already-collapsed statevector when MEASURE gates were present, producing identical outcomes for every shot; replaced with a per-shot re-execution path that re-initialises the statevector from `|0...0⟩` each shot, collapses on each MEASURE, and records outcomes into the `n_clbits`-wide classical register; fast `sample_counts` path retained for circuits without MEASURE instructions
- **F-2** `src/simulators/mps_sim.cpp` — same root cause as F-1 for the MPS backend; added per-shot re-execution path mirroring the statevector fix; extracted `mps_apply_instruction()` helper to eliminate duplicated gate-dispatch code between the per-shot and fast paths; `to_statevector()` left-to-right contraction placed qubit 0 at the MSB position — framework convention is qubit 0 = bit 0 (LSB); added index bit-reversal after contraction so `fidelity` and `sample_counts` comparisons against statevector results are correct
- **F-3** `src/simulators/clifford_sim.cpp` — `expectation_pauli`: Y-qubit loop incremented `p_phase` during Pauli string parsing, double-counting the i phase already tracked by `pauli_phase_update`; removed the extra increment
- **F-4** `src/quantum_info/metrics.cpp` — `partial_trace(rho, qubits)`: the `qubits` argument specifies qubits to **trace out**; implementation was treating it as the keep set, returning a subsystem of the wrong qubits
- **F-5** `src/quantum_info/operators.cpp` — `expectation_value` and `expectation_value_batch`: Z parity was computed from the output row index `k` instead of the input column index `j = k ^ x_mask`; Y count was computed per basis state (`popcount(k & y_mask)`) instead of per Pauli term (`popcount(y_mask)`, which is constant)
- **Frontend** `src/banner.cpp` — Updated the shutdown banner to display a thank-you message instead of a welcome message

### Tests

- `tests/test_simulators_r130.cpp` — `DM_QubitOrdering::CZ_Symmetric`: old assertion compared `unordered_map::begin()` (undefined iteration order); replaced with set-based comparison of non-zero bitstring keys and a per-key check that qubit 1 never fires

### Documentation

- `docs/algorithms/deutsch-jozsa.md` — updated `solve` description: per-shot classical register returns `n`-char bitstrings; no `substr` stripping needed
- `docs/api/bernstein-vazirani.md` — same correction; removed `substr(1)` ancilla-strip description
- `docs/algorithms/bernstein-vazirani.md` — same correction
- `docs/api/operators.md` — `partial_trace` signature updated from `keep_qubits` to `trace_out_qubits`; semantics clarified
- `docs/api/simulators.md` — execution flow step 5 updated to describe per-shot re-execution path for circuits with MEASURE gates
- `docs/api/backends.md` — version example updated to `R.1.3.2`

### Results

- 223 tests across 35 suites — all passed (WSL/Clang)

## [R.1.3.1] - 2026-05-09

### Tests

- `tests/test_simulators_r130.cpp` (new) — 24 regression tests covering R.1.3.0 fixes: C-1 RZX sign pattern, C-2 SV MEASURE/RESET, C-3 Clifford rowmult phase, C-4 DM qubit ordering, H-1/H-2 Clifford expectation_pauli i^k phase, H-3 DM expectation_value_sparse X/Y terms, C-9 QPE IQFT bit-reversal
- `tests/test_mps_sim.cpp` (new) — 18 tests covering MPS simulator: basic gate application, Bell/GHZ state fidelity vs statevector, to_statevector roundtrip, measure_sequential, probabilities_single, RESET, truncation error
- `tests/test_gates_extended.cpp` (new) — extended gate coverage: SDG, TDG, SX/SXdg, P, U/U1/U2/U3, CY, CH, iSWAP, CRX/CRY/CRZ, CP, ECR, RXX/RYY/RZZ, CCZ, CSWAP, apply_unitary
- `tests/test_operators_qi.cpp` (new) — SparsePauliOp algebra (compose, tensor, to_matrix, batch expectation), Operator (compose, adjoint, power, trace), QuantumInfo (state_fidelity, process_fidelity, entropy, entanglement_entropy, partial_trace), DensityMatrix (purity, trace, is_valid)
- `tests/test_ising.cpp` (new) — IsingHamiltonian (from_hJ, from_qubo, evaluate, evaluate_spins, to_sparse_pauli_op), SoftDispatchResult (threshold_round, top_k, expected_cost)

### Results

- 223 tests from 35 suites — 193 passed, 30 failed (672 ms, Linux/Clang)
- Failures: DeutschJozsa (2), BernsteinVazirani (5), RecursiveBernsteinVazirani (5), ProbabilisticBernsteinVazirani (6), SV_MeasureReset (1), CliffordPhase (2), CliffordExpectation (2), DM_ExpectationSparse (1), DM_QubitOrdering (1), MPSSim (4), QuantumInfo_PartialTrace (1)

## [R.1.3.0] - 2026-05-09

### Fixed

- **C-1** `src/gates/two_qubit.cpp` — `apply_rzx`: sin_half sign pattern was swapped between Z=+1 and Z=-1 subspace blocks; all 8 amplitude terms corrected
- **C-2** `src/simulators/statevector_sim.cpp` — MEASURE and RESET were no-ops; implemented state collapse, projection, renormalisation, and X-flip for RESET; thread_local RNG seeded from `run()`
- **C-2** `src/simulators/mps_sim.cpp` — MEASURE and RESET were no-ops; implemented projection of site tensor and renormalisation; RESET applies X gate if outcome was |1⟩
- **C-3** `src/simulators/clifford_sim.cpp` — `rowmult` phase loop: outer condition was on src (xs,zs) computing phase of src·dest; corrected to outer condition on dest (xd,zd) per Aaronson-Gottesman Table 1
- **C-4** `src/simulators/density_matrix_sim.cpp` — `apply_gate` sub_offsets used sorted qubit order, swapping control/target for unsorted pairs (e.g. CX(2,0)); fixed to use original `qubits[k-1-qi]`; removed unnecessary sort
- **C-5** `src/transpiler/optimisation/optimize_1q.cpp` — KAK decompose emitted only the interaction term (RZZ/RYY/RXX), omitting local correction gates V₀,V₁,W₀,W₁; added Takagi factorization and `tensor_factor`/`emit_1q` helpers; full U=(V1⊗V0)·A·(W1⊗W0) now emitted
- **C-7** `src/simulators/mps_sim.cpp` — `mps_from_sv` reshape stride was `p + 2*c2` instead of `p*half_cols + c2`; swaps physical and bond indices for all non-terminal sites
- **C-8** `src/algorithms/bernstein_vazirani.cpp` — `substr(1)` stripped a character from a length-n bitstring, losing the last secret bit; removed
- **C-8** `src/algorithms/deutsch_jozsa.cpp` — `bits.size() > n` always false for length-n bitstring; changed to `bits == query_zero`; removed wrong `substr(1)` from comparison
- **C-8** `src/algorithms/simon.cpp` — `raw.substr(n)` on a length-n string returns ""; removed substr, raw is already the query register
- **C-9** `src/algorithms/qpe.cpp` — IQFT outputs eval register in bit-reversed qubit order; added swap loop after IQFT to correct ordering
- **H-1/H-2** `src/simulators/clifford_sim.cpp` — `expectation_pauli`: p_phase was bool toggle giving wrong ±i phases for Y-count; changed to int (0–3) tracking i^k; pauli_phase_update corrected for all XY/ZY/YX/YZ cases
- **H-3** `src/simulators/density_matrix_sim.cpp` — `expectation_value_sparse` only accumulated diagonal (I/Z) contributions; X and Y terms silently returned 0; replaced with full Tr(ρP) via flip_mask and complex phase accumulation
- **H-4** `src/transpiler/layout/trivial_layout.cpp` — SABRE `in_degree` and `executed` were `vector<>` indexed by position but edges use node IDs; changed to `unordered_map` keyed by node_id
- **H-5** `src/algorithms/vqe.cpp` — default initial parameters all 0.1 causes symmetric barren plateau; replaced with uniform random init in [-π, π] using `mt19937_64(42)`

### Performance

- **P-1** `src/simulators/clifford_sim.cpp`, `include/lindblad/simulators/clifford_sim.hpp` — tableau storage changed from `vector<vector<bool>>` to flat `vector<uint64_t>` (wpr=ceil(2N/64) words per row) + `vector<uint8_t>` phase array; rowmult XOR is now word-level O(N/64) instead of O(N) bit-by-bit; ~64× speedup at N>100
- **P-2/P-4** `src/gates/multi_qubit.cpp` — CCX/CCZ/CSWAP replaced full-sweep branch loop with four-level stride pattern visiting only dim/8 background addresses; `apply_unitary` replaced per-iteration vector allocation with thread_local pre-sized buffers eliminating ~65K allocations per call on 20 qubits
- **P-3** `src/simulators/density_matrix_sim.cpp` — `apply_kraus` saves original ρ once and restores in-place per Kraus operator; eliminates n_kraus-1 heap allocations per call
- **P-5** `src/simulators/mps_sim.cpp` — `svd_truncate`: replaced O(rows·cols) element-by-element input copy with zero-copy `Eigen::Map<const EigenCMatrix>`; U and Vt written via Eigen assignment
- **P-6** `src/simulators/mps_sim.cpp` — `measure_sequential`: precompute all right_envs[q] O(N·χ³) before loop, then incrementally update left_env after each projection O(χ³) per step — reduces O(N²·χ³) to O(N·χ³)
- **P-7** `src/simulators/mps_sim.cpp` — `to_statevector`: replaced per-basis-state per-site allocation loop with single left-to-right contraction maintaining one growing buffer; O(N) allocations instead of O(N·2^N)
- **P-8** `src/algorithms/maqaoa.cpp` — `active_qubits_per_term` precomputed once in `optimize()` before NLopt; eliminates per-call rebuild (~1M allocations at 10K evals × 100 terms)

### Documentation

- **D-1** `src/transpiler/basis_translator.cpp` — CRX comment corrected from wrong formula to explicit gate sequence: U3(0,0,π/2)·CX·U3(-θ/2,0,0)·CX·U3(θ/2,-π/2,0)
- **D-2** `src/simulators/mps_sim.cpp` — `measure_sequential` comment updated to describe precomputed-right-env algorithm and confirm O(N·χ³) complexity
- **D-5** `include/lindblad/simulators/density_matrix_sim.hpp` — `is_valid` annotated: PSD is not checked (requires eigendecomposition, O(4^N))

## [R.1.2.2] - 2026-05-06

### Fixed

- **R1** `StatevectorSimulator::Result` default constructor — sentinel changed from `Statevector(0)` to `Statevector(1)`; fix 7.1 (R.1.2.0) tightened the valid range to [1, 30], making the old sentinel illegal and crashing all 33 tests before any test body executed
- **R2** `DeutschJozsa::solve` — restored `bits.substr(1) == query_zero` check; fix 1.5 (R.1.2.0) incorrectly replaced it with `bits == query_zero`, but `sample_counts` returns `n+1`-length bitstrings (ancilla at MSB position 0) and `query_zero` has length `n`, so they can never be equal — all DJ calls returned BALANCED
- **R3** `BernsteinVazirani::solve` — ancilla bit stripped before reversing (`best->first.substr(1)` before `std::reverse`); fix 1.6 (R.1.2.0) added `max_element` correctly but omitted the `substr(1)` strip, causing an off-by-one extra bit in every recovered secret

### Documentation

- `docs/api/bernstein-vazirani.md` — `solve` behavior: corrected to `max_element` picks most-frequent bitstring; `substr(1)` ancilla strip before reversal documented explicitly
- `docs/algorithms/bernstein-vazirani.md` — ancilla at MSB position 0 of `n+1` bitstring; `substr(1)` extracts the `n`-bit query register before reversal
- `docs/algorithms/deutsch-jozsa.md` — `solve` compares `bits.substr(1)` (query register only) against `std::string(n, '0')`; ancilla at position 0 explained
- `docs/api/backends.md` — version example updated to `R.1.2.2`

### Results 

- 94/94 tests passed (WSL / Clang).

## [R.1.2.1] - 2026-05-06

### Tests

- Full test suite run against R.1.2.0 codebase. Identified 33 regressions across `SimulatorTest`, `IntegrationTest`, `DeutschJozsa`, `BernsteinVazirani`, `SimonsAlgorithm`, `RecursiveBernsteinVazirani`, and `ProbabilisticBernsteinVazirani` suites.
- Root causes traced to three audit fixes: fix 7.1 (`Statevector` lower-bound tightening broke `StatevectorSimulator::Result()` default constructor — sentinel `Statevector(0)` outside the try-catch); fix 1.5 (`DeutschJozsa` bitstring length mismatch n+1 vs n); fix 1.6 (`BernsteinVazirani` ancilla not stripped before secret extraction).
- Patches tracked in R.1.2.2.

### Results

- 61/94 tests passed. 33 failed — all regressions from R.1.2.0 (601 ms, WSL / Clang).

## [R.1.2.0] - 2026-05-05

### Fixed

- **1.1** `SabreLayout::run` — replaced in-place DAG node mutation with `to_circuit → remap → from_circuit` rebuild; avoids stale wire metadata in adjacency lists
- **1.2** `VQE` — removed dead `nlopt_set_min_objective(nullptr)` call that preceded the correct call with `cb_data`
- **1.3** `StabilizerState::measure` deterministic branch — replaced bare XOR accumulation with `rowmult()` for correct Pauli phase tracking
- **1.4** `QuantumCircuit::control` — replaced `goto generic_control` (UB over variable initialisations) with `emit_generic_ctrl` lambda
- **1.5** `DeutschJozsa::solve` — fixed off-by-one bitstring check (`bits.substr(1) == query_zero` → `bits == query_zero`)
- **1.6** `BernsteinVazirani::solve` — replaced `counts.begin()` (arbitrary unordered_map entry) with `max_element` by count
- **2.2** `orbits_by_power` (MAQAOA) — sort generators by power before orbit assignment; added `#include <numeric>` for `iota`
- **2.4** `MPSState::measure_sequential` — renormalise by `probs[outcome]` from boundary contraction, not local Frobenius norm (invalid for non-canonical MPS)
- **2.5** `SabreSwap` — build local `id_to_idx` map; resize `adj_out`/`in_deg`/`done` by `id_range` not `num_nodes`; all `dag.nodes[nid]` accesses now use correct index regardless of node ID sparsity after deletions
- **2.6** `QPE::build_circuit` — fixed `CU_matrix` convention: control qubit is LSB (interleaved even=ctrl-0 / odd=ctrl-1 rows) to match `apply_unitary`'s targets[0]=LSB contract
- **3.1** `QuantumCircuit::compose` (mapped branch) — expand `result.n_clbits` to accommodate `other.n_clbits` before copying instructions
- **3.2** `QuantumCircuit::inverse` — `UNITARY` gates now emit conjugate-transpose; `PARAM_*` symbolic gates skipped (not thrown)
- **3.3** `Sampler::run` batch — each circuit now receives a distinct seed (`base + i`) instead of sharing the same seed
- **3.4** `Estimator` cache key — `circuit_structure_key` now includes `n_clbits` to avoid cross-circuit cache collisions
- **4.1** `SparsePauliOp::to_matrix` — rewritten from O(n·4^n) tensor-product loop to O(2^n) per term using XOR-mask phase computation
- **4.3** `Operator::power` — binary exponentiation O(log n) replaces naive O(n) repeated multiplication; added `n < 0` guard
- **4.4** `SabreSwap` inner loop — adjacency list replaces O(E) edge scan for successor lookup
- **4.5** `CouplingMap::heavy_hex` dedup — `unordered_set<uint64_t>` hash lookup replaces O(n) `std::find`
- **4.8** `DAGCircuit::substitute_node` / `remove_node` — `adj_out`/`adj_in` changed from `vector<int>` to `vector<DAGEdge>`; edge collection and neighbour cleanup now O(degree) not O(E)
- **5.1** `Estimator::run_single` — double-checked locking: transpilation now executes outside the mutex; only cache insertion/lookup is locked
- **6.1** `QAOA::Options::optimizer` — optimizer selection now honours the `optimizer` field (COBYLA / NELDER_MEAD / POWELL)
- **6.2** `Estimator::Options::shots` — documented that `shots` has no effect; Estimator always uses exact statevector evaluation
- **6.3** `LocalBackend::version()` — updated from stale `"1.9.6-alpha"` to current version string
- **6.4** `Grover::build_circuit` — added doc comment noting the default iteration formula assumes a single marked item
- **6.5** `IsingHamiltonian` — explicit qubit↔bitstring-position mapping documented on `to_sparse_pauli_op` and `evaluate`
- **7.1** `Statevector` constructor — lower bound changed from 0 to 1; valid range is now [1, 30]
- **7.3** `MPSSimulator` — replaced magic numbers 18 and 25 with named constants `MPS_SV_CROSSOVER` and `MPS_SV_MAX_QUBITS`
- **7.4** `NoiseModel` — documented that `before_gate` noise is unimplemented in `DensityMatrixSimulator`
- **7.5** `CommutativeCancellation` — added fixed-point outer loop; pass now repeats until no changes
- **7.6** `QuantumCircuit::to_qasm2` — `UNITARY` and `PARAM_*` gates emitted as comments instead of invalid gate names
- **7.7** `Grover::search` — `num_iterations` resolved once before `build_circuit` to guarantee consistency in result

### Changed

- **5.2** `StabilizerState::measure` — signature changed from `uint64_t seed` to `std::mt19937_64& rng`; eliminates per-measurement RNG construction; `CliffordSimulator::run` passes its top-level `rng` by reference

### Documentation

- `docs/api/transpiler.md` — CommutativeCancellation: fixed-point loop and commutation rules documented; dependency query complexity updated for `adj_out`/`adj_in` (`DAGEdge`) adjacency
- `docs/api/backends.md` — `version()` now documented as returning the `LINDBLAD_VERSION_LABEL` CMake macro; cannot drift from project version
- `docs/api/grover.md` — `search()` resolves `num_iterations` before `build_circuit`; default formula annotated as single-marked-item only
- `docs/api/qpe.md` — CU matrix LSB convention documented (even rows = ctrl-0 identity, odd rows = ctrl-1 U^k)
- `docs/api/operators.md` — `to_matrix()` documented as O(2^n) per term via Pauli XOR-mask action
- `docs/api/noise.md` — `before_gate` application documented as unimplemented in `DensityMatrixSimulator`
- `docs/api/ising.md` — `evaluate()` MSB-first indexing (`bitstring[n-1-i]` = qubit `i`) documented explicitly
- `docs/api/statevector.md` — valid `n_qubits` range corrected from [0, 30] to [1, 30]
- `docs/algorithms/grover.md` — same corrections as `docs/api/grover.md`
- `docs/algorithms/deutsch-jozsa.md` — `solve()` compares against `std::string(n, '0')` (query register width only)
- `docs/algorithms/bernstein-vazirani.md` — `max_element` comparator and MSB→index reversal documented
- `docs/algorithms/maqaoa.md` — `orbits_by_power` sort-first grouping behaviour documented
- `docs/algorithms/qpe.md` — CU matrix LSB convention documented (same as `docs/api/qpe.md`)
- `docs/algorithms/vqe.md` — `optimizer` field documented as wired: COBYLA / NELDER_MEAD / POWELL

## [R.1.1.1] - 2026-05-04

### Tests

- Full existing test suite run against renamed Lindblad codebase to verify no regressions from the Q++/qpp → Lindblad rename (namespace, include paths, CMake targets).

### Results

- 94 tests across 16 suites — all passed.

## [R.1.1.0] - 2026-05-04

### Changed

- **Project renamed: Q++/qpp → Lindblad** — all source files, headers, CMake targets, macros, docs, license, and citation updated project-wide. C++ namespace `qpp::` → `lindblad::`. Include path `include/qpp/` → `include/lindblad/`. CMake project name and all `QPP_` macros renamed to `LINDBLAD_`. CHANGELOG.md intentionally preserved as historical record. Contact email `qpp.support@proton.me` unchanged.
- **LICENSE** — title and all references updated to "Lindblad Software License Agreement" and "Lindblad Quantum Computing Framework".
- **CITATION.cff** — title updated to "Lindblad"; `LicenseRef-Q++-1.0` → `LicenseRef-Lindblad-1.0`.
- **Banner** — shows on both startup and exit; exit banner now includes full license notice text.

## [R.1.0.1] - 2026-05-03

### Tests

- `tests/test_classic_algorithms.cpp` — 3 additional BV edge case tests:
  - `BernsteinVazirani/RecoversSecret_1Qubit` — n=1 minimal single-qubit circuit
  - `RecursiveBernsteinVazirani/Depth2WithShots2` — shots parameter propagates correctly through both levels
  - `ProbabilisticBernsteinVazirani/DuplicateSecretPool` — pool with two oracles encoding the same secret collapses to exactly 1 discovered key

### Results

- 94 tests across 16 suites — all passed (600 ms, WSL / Clang).

## [R.1.0.0] - 2026-05-03

### Added

- **Classic algorithm suite:** Five algorithm families now fully implemented and independently tested:
  - `DeutschJozsa` — constant/balanced oracle classification in one query (`src/algorithms/deutsch_jozsa.cpp`)
  - `BernsteinVazirani` — hidden string recovery from `f(x)=s·x mod 2` in one query (`src/algorithms/bernstein_vazirani.cpp`)
  - `RecursiveBernsteinVazirani` — depth-d BV solving d levels with d oracle calls vs classical d×n queries; proves BQP/BPP superpolynomial separation structure
  - `ProbabilisticBernsteinVazirani` — multi-key probabilistic oracle (Shukla & Vedula 2023, arXiv:2301.10014); recovers any key in 1 shot with certainty, all keys in ~K·ln(K) shots
  - `Simon` — period finding via GF(2) Gaussian elimination (`src/algorithms/simon.cpp`)
- **QPE and Grover extracted to own files:** `src/algorithms/qpe.cpp`, `src/algorithms/grover.cpp`
  — previously inlined in `maqaoa.cpp`; `maqaoa.cpp` now contains MAQAOA only.
- **CLI shutdown banner:** `src/banner.cpp` — `BannerInitializer` destructor now calls
  `print_qpp_exit_banner()` on shutdown, symmetrical with the startup banner.
- **Comprehensive documentation suite** — full API and algorithm family pages:
  - `docs/MasterDocumentation.md` — reusable blueprint for algorithm pages, API pages, update workflow, and context recovery
  - Algorithm family pages: `docs/algorithms/bernstein-vazirani.md` (full BV family), `deutsch-jozsa.md`, `simon.md`, `qpe.md`, `grover.md`, `vqe.md`, `qaoa.md`, `maqaoa.md`, `ising.md`, `dispatch.md`
  - API deep-dive pages: `docs/api/bernstein-vazirani.md`, `deutsch-jozsa.md`, `simon.md`, `qpe.md`, `grover.md`, `vqe.md`, `qaoa.md`, `maqaoa.md`, `ising.md`, `dispatch.md`, `circuit.md`, `operators.md`, `noise.md`, `estimator.md`, `sampler.md`, `gates.md`, `simulators.md`, `transpiler.md`, `backends.md`
  - `docs/APIOverview.md` — updated with all algorithm classes (`DeutschJozsa`, `Simon`, full BV family), all deep-dive links, Backends and Gates sections
  - `README.md` — added full documentation map with links to all algorithm and API pages
- **`CITATION.cff`** — standard CFF software citation file with ORCID, preferred-citation block, and version metadata for academic attribution.

### Changed

- **License:** replaced Apache License 2.0 with the **Q++ Software License Agreement v1.0** — proprietary source-available license; free for non-commercial and academic use, commercial use requires a separate written agreement, redistribution in any form is prohibited. See `LICENSE` for full terms and `qpp.support@proton.me` for licensing inquiries.
- **`README.md`** — prominent license notice added at top (distribution policy, GitHub fork policy, §6.3 copyright assignment notice); release line updated to lead with the BV family as the headline feature; license section updated to reference the new license and `CITATION.cff`.
- **`NOTICE`** — updated to reflect the new license; Apache-format attribution text removed.

### Fixed

- **`src/simulators/density_matrix_sim.cpp` — two correctness bugs in `apply_gate`:**
  1. Right-multiply transpose: `U†[c_in,c_out]` index was `conj(U[c_in*d+c_out])` but must be `conj(U[c_out*d+c_in])`.
  2. Sub-index qubit convention mismatch: `sub_offsets` mapped sub-bit `qi` → `sorted_tgts[qi]` (LSB-first) but all gate matrices use MSB-first ordering; fixed to `sorted_tgts[k-1-qi]`. Fixes `RCCXStatevectorDensityMatrixConsistency`, `StatevectorMatchesDensityMatrix`, `DensityMatrixReset`, `DensityMatrixResetSuperposition`.
- **`src/transpiler/routing/sabre_swap.cpp` — front layer never populated:**
  `in_deg` was counting `IN→OP` edges, making all first OP nodes appear as `in_deg > 0`; the routing loop never executed and produced a 0-instruction output. Fixed to count only `OP→OP` edges.
- **`src/transpiler/optimisation/optimize_1q.cpp` — `ConsolidateBlocks` corrupted single 2Q gates:**
  `kak_decompose` emits only the interaction term without local unitary corrections, so a single CNOT became `RXX(π/2)`. Fixed by tracking `block_count`; KAK is only applied when `block_count ≥ 2`.
- **`src/qasm/qasm2_parser.cpp` — register names no longer hard-coded to `q`/`c`:**
  First pass now builds `qreg_offsets`/`creg_offsets` maps; measure, reset, and gate resolution use `resolve_reg_index` and `parse_qubits_mapped`. Multi-register QASM circuits now parse correctly.
- **`src/simulators/mps_sim.cpp` — `GT::UNITARY` 3-qubit gates no longer throw:**
  Added `mps_from_sv` (sequential SVD via Eigen BDCSVD); `GT::UNITARY` 3-qubit case falls back through statevector → `apply_unitary` → `mps_from_sv`.

### Tests

- `tests/test_classic_algorithms.cpp` — new suite: DeutschJozsa (4), BernsteinVazirani (4), Simon (3), RecursiveBernsteinVazirani (4), ProbabilisticBernsteinVazirani (6) — 21 tests total.
- `tests/test_integration.cpp` — `QASM2NonDefaultRegisterNames`, `QASM2MultipleQregs`, `ConsolidateBlocksNoGateDuplication`.
- `tests/test_simulators.cpp` — `RCCXStatevectorDensityMatrixConsistency`.
- `tests/test_operators.cpp` — `PauliStringCommutation` expectation corrected.
- `tests/test_maqaoa_microgrid.cpp` — `MAQAOA_Layerwise` fixed with `term_indexed_gammas=true`.

### Chore

- Version bumped to `R.1.0.0` (CMake `1.1.0.0`); switches from semver labels to A.B.C.D release scheme.

## [2.3.2-beta] - 2026-04-26

### Added

- **CLI startup ASCII art banner:** A process-level banner is now printed once when
  Q++ is run in an interactive terminal (Windows command line, PowerShell, WSL TTY).
  The banner is emitted by the core library initialization path so CLI executables that
  link `qpp_core` show the branding automatically.

### Changed

- **`src/algorithms/maqaoa.cpp` - MAQAOA initial state now supports seeded per-qubit angles:**
  `MAQAOA::build_circuit()` now initializes qubits with `RY(options.initial_thetas[q])`
  when `initial_thetas` is provided with length equal to the qubit count. If no valid
  seed vector is provided, behavior is unchanged and the circuit falls back to the
  default `|+...+>` initialization via Hadamards.
- **Banner linkage for CLI targets:** `src/banner.cpp` is now linked via a dedicated
  object target into command-line executables (tests and benchmarks), ensuring the
  startup ASCII banner is emitted at runtime in interactive terminals.
- **Banner messaging refresh:** The CLI banner now includes a welcome heading with
  version label, top/bottom separators, and an explicit readiness line around the
  ASCII art branding.
- CMake project version bumped to `2.3.2-beta`.

## [2.3.1-beta] - 2026-04-14

### Fixed

- **`src/primitives/sampler.cpp` — `Sampler::run_single` ignores `noise_model`**: The
  `noise_model` field in `Sampler::Options` was never wired into the execution path.
  `run_single` hardcoded `StatevectorSimulator` unconditionally, causing noisy sampling
  experiments to produce byte-for-byte identical results to ideal simulation regardless
  of the noise model set. Fixed by adding an `is_ideal()` branch: when
  `options.noise_model` is non-ideal, execution routes through `DensityMatrixSimulator::run()`
  with the bound circuit, noise model, shots, and seed; the statevector fast-path is
  unchanged for the ideal case. The `run()` batch method is unaffected (it delegates to
  `run_single`). Adds `#include "qpp/simulators/density_matrix_sim.hpp"` to the
  translation unit.

## [2.3.0-beta] - 2026-04-14

### Added

- **Noisy MAQAOA execution path via `DensityMatrixSimulator`:** When
  `estimator.options.noise_model` is non-ideal, both the non-layerwise objective
  (`maqaoa_objective`) and the layerwise objective (`layer_objective`) now route each
  COBYLA evaluation through `build_circuit()` + `DensityMatrixSimulator::run()` instead
  of the direct `evolve_into()` statevector fast-path. The noiseless fast-path is
  completely unchanged; the branch is a zero-cost `is_ideal()` check on every evaluation.
  This enables `Mode A` (noisy optimisation) in exp_p: setting
  `maqaoa.estimator.options.noise_model` is sufficient to activate density-matrix
  simulation for the full COBYLA loop.

- **Noisy final evaluation and sampling:** After optimisation, if
  `estimator.options.noise_model` is non-ideal the final energy evaluation also routes
  through `DensityMatrixSimulator`. If `sampler.options.noise_model` is non-ideal, the
  final bitstring sampling uses `DensityMatrixSimulator::run()` with the sampler's shot
  count and seed instead of `Statevector::sample_counts()`. Both checks are independent,
  allowing noiseless optimisation + noisy sampling (`Mode B`) or fully noisy
  optimisation + noisy sampling (`Mode A`) without code changes in the caller.

- **`DensityMatrix::expectation_value_sparse(const SparsePauliOp&)`:** Computes
  `Tr(ρH)` for diagonal Ising Hamiltonians (Z and ZZ terms only) in O(2^N × n_terms)
  time without materialising the full 2^N × 2^N matrix representation of H. Iterates
  over basis states, computes the eigenvalue of each diagonal Pauli term via bit
  extraction, weights by `ρ[b,b].real`, and sums. Skips basis states with zero
  diagonal probability. Declared in `include/qpp/simulators/density_matrix_sim.hpp`,
  implemented in `src/simulators/density_matrix_sim.cpp`.

- **`tests/test_maqaoa_noisy.cpp`:** Integration test covering layerwise QSP-MA-QAOA
  with depolarising noise on both estimator and sampler. Verifies run completes without
  error, `result.best_bitstring` has the correct length, `result.optimal_value` is
  finite, and `result.counts` is non-empty.

### Changed

- `MAQAOACallbackData` gains a `const MAQAOA* maqaoa` pointer (re-added after the
  v1.8.0 refactor removed it) so `maqaoa_objective` can call `build_circuit()` on the
  noisy path. The noiseless path continues to use `evolve_into()` via the pre-existing
  `Statevector*` member; no hot-path performance regression.
- CMake project version bumped to `2.3.0-beta`.

## [2.2.0-beta] - 2026-04-12

### Added

- **QAOA optimiser bounds and step-size configuration:** `QAOA::optimize()` now enforces
  parameter bounds `[-2π, 2π]` for gamma and beta parameters, preventing unbounded
  growth during optimisation. Initial step size is set to 0.3 to accelerate convergence.
  These settings improve the robustness and speed of the NLopt COBYLA optimiser.
- **Initial parameter tracking:** `QAOA::Result` now includes `initial_params` field
  storing the seeded initial gamma/beta parameters before optimisation, enabling analysis
  of parameter trajectories and optimiser starting configurations.
- **Computational-basis cost evaluation:** New `computational_basis_cost()` helper
  function evaluates the cost Hamiltonian eigenvalue on computational basis states
  in O(n_terms) time. Used for improved bitstring selection.

### Changed

- **QAOA bitstring selection strategy:** Final bitstring is now chosen by ranking sampled
  computational-basis eigenenergies (via cost Hamiltonian), with ties broken by sample count.
  Previously selected by sample count alone, which could favour suboptimal bitstrings
  sampled more frequently by chance. This change aligns with VQE/QAOA best practices.
- **Convergence criterion refinement:** `QAOA::Result::converged` now explicitly excludes
  `NLOPT_MAXEVAL_REACHED` status, distinguishing iterations exhausted from true convergence.
- CMake project version bumped to `2.2.0-beta`.

## [2.1.2-beta] - 2026-04-10

### Changed

- **QAOA seeded parameter initialisation:** `QAOA::optimize()` now draws initial
  gamma/beta parameters from `U(-0.05, 0.05)` seeded by `QAOA::Options::seed`,
  matching the MAQAOA initialisation convention introduced in v2.0.0-beta.
  Previously all parameters were hardcoded to `0.5` regardless of seed, making
  multi-seed runs produce identical starting points. `sampler.options.seed` is
  also propagated from `options.seed` before the final bitstring sampling call.
- CMake project version bumped to `2.1.2`.

## [2.1.1-beta] - 2026-04-09

### Added

- **QSP-QAOA: per-qubit Ry state preparation (`QAOA::Options::initial_thetas`):**
  When `initial_thetas` is non-empty and sized to `n_qubits`, `build_circuit` replaces
  the standard `H|0⟩` initialisation with `Ry(theta[q])|0⟩` for each qubit. This encodes
  a domain prior `P(qubit q = 1) = sin²(theta[q]/2)` directly into the quantum initial
  state before any QAOA layers are applied. Compute `theta[q] = 2*arcsin(sqrt(p_on[q]))`
  from any prior probability `p_on[q] ∈ [0, 1]`. Empty vector (default) preserves the
  existing `H` initialisation exactly — no behaviour change for existing callers.
  Mirrors the `MAQAOA::Options::initial_thetas` field added in v2.1.0-beta, giving standard
  QAOA (2p parameters) full parity with MA-QAOA for QSP state preparation experiments.
- CMake project version bumped to `2.1.1`.

## [2.1.0-beta] - 2026-04-06

### Added

- **QSP-MA-QAOA: per-qubit Ry state preparation (`MAQAOA::Options::initial_thetas`):**
  When `initial_thetas` is non-empty and sized to `n_qubits`, replaces the standard
  `H|0⟩` initialisation with `Ry(theta[q])|0⟩` for each qubit. This encodes a domain
  prior `P(qubit q = 1) = sin²(theta[q]/2)` directly into the quantum initial state
  before any QAOA layers are applied. Compute `theta[q] = 2*arcsin(sqrt(p_on[q]))` from
  any prior probability `p_on[q] ∈ [0, 1]`. Empty vector (default) preserves existing
  `H` initialisation exactly — no behaviour change for existing callers.
- `evolve_into()` gains an `initial_thetas` parameter (defaulting to `{}`) used at every
  statevector reset: layerwise callback, joint callback, and both final-eval sites.
- `LayerCBData` and `MAQAOACallbackData` carry `initial_thetas` from
  `options.initial_thetas` to each `evolve_into` call.
- `experiments/common.hpp` update deferred — file is not present in the repository.
- CMake project version bumped to `2.1.0`.

## [2.0.2-beta] - 2026-04-06

### Fixed (documentation only)

- Corrected stale comment in `include/qpp/algorithms.hpp` `mixer_weights` block which
  still described the pre-v1.9.5 formula (`w_max / w_i`). Comment now accurately reflects
  the current `beta_base * w_i / w_max` implementation, where expensive generators (large
  `w_i`) receive large initial betas and cheap generators receive small ones.
- Documented the IPI (inverse-PI) pattern: callers who want the opposite behaviour
  (large beta for cheap generators) can pass `ipi_weights[i] = 1.0 / pi_weights[i]` with
  no q++ changes required.
- CMake project version bumped to `2.0.2`.

## [2.0.1-beta] - 2026-04-05

### Added

- **Progressive training mode for MA-QAOA (`MAQAOA::Options::progressive`):** When
  `progressive = true` (requires `layerwise = true`), the layerwise schedule never freezes
  previously trained parameters. At each layer step, `free_start` stays at `0` and
  `n_free` grows by one layer's worth of parameters, so COBYLA optimises all parameters
  from layer 0 through the current layer jointly. Layers already trained provide good warm-start
  values; only the new layer's parameters are freshly initialised. When `progressive = false`
  (default) behaviour is identical to the existing layerwise path — no change.

- CMake project version bumped to `2.0.1`.

## [2.0.0-beta] - 2026-04-04

### Changed

- **Seeded random perturbation replaces fixed alternating init in MA-QAOA and PI-MA-QAOA:** All
  initial parameters — gammas (both paths) and betas (both paths) — are now drawn from
  `U(-0.05, 0.05)` using an `std::mt19937_64` seeded by `MAQAOA::Options::seed`. When `seed == 0`
  a `std::random_device` non-deterministic seed is used. This replaces the deterministic
  `±0.1` alternating pattern that caused all runs to start from the same point regardless of seed,
  making the seed field meaningful for reproducible multi-start landscape exploration.

- **PI-MA-QAOA betas preserve physics-informed bias:** The `beta_base * (mixer_weights[i] / w_max)`
  scaling is retained as the centre of each beta's initial value; the seed perturbation is added on
  top rather than replacing it. This keeps expensive generators biased toward large angles while
  still allowing each seed to explore a different neighbourhood.

- CMake project version bumped to `2.0.0` and user-facing release label updated to `2.0.0-beta`.

## [1.9.6-alpha] - 2026-04-02

### Fixed

- **Layerwise MA-QAOA evaluated full depth at every layer:** Layerwise COBYLA now evaluates only
  `layer + 1` active layers during each optimisation stage instead of always evaluating `p` layers,
  restoring parity with the intended layerwise algorithm.

- **OpenMP threshold off-by-one at N=20:** Parallel kernels now activate at `dim >= (1<<20)`
  (not only strictly above), enabling multithreaded execution for 20-qubit workloads in gate,
  statevector, and expectation-value hot paths.

- **Convergence reporting incorrectly marked maxeval as converged:**
  `NLOPT_MAXEVAL_REACHED` is now treated as non-converged in MA-QAOA result reporting.

- **`best_bitstring` selected by frequency instead of objective cost:** Sampled candidates are now
  ranked by computational-basis cost under the cost Hamiltonian (with count as tie-breaker),
  improving reported solution quality.

### Performance

- **Reduced COBYLA hot-path allocations in MA-QAOA:** Reused callback parameter buffers in the
  standard objective path and reused per-layer gamma/beta work vectors inside `evolve_into()`.

- **PI-MA-QAOA initialisation cleanup:** Precomputed `w_max` once per optimisation run rather than
  recomputing it in each layer loop.

### Changed

- CMake project version bumped to `1.9.6` and user-facing release label updated to `1.9.6-alpha`.

## [1.9.5-alpha] - 2026-04-01

### Fixed

- **PI-MA-QAOA beta scaling inverted (B0-1):** `beta_base * (w_max / mixer_weights[i])` gave
  small angles to expensive generators and large angles to cheap ones — the opposite of the
  intended physics-informed initialisation. Corrected to `beta_base * (mixer_weights[i] / w_max)`
  so that high-cost (expensive) generators receive a large initial beta and cheap generators
  receive a small initial beta. Applies to both the layerwise path and the standard path in
  `src/algorithms/maqaoa.cpp`. README description updated to match.

## [1.9.4-alpha] - 2026-03-31

### Fixed

- **MSVC compatibility: `__restrict__` on class members (S1):** GCC/Clang accept `__restrict__` on
  `Statevector` members, but MSVC only allows `__restrict` (one underscore) on local pointers and function
  parameters, not class members. Removed `__restrict__` from `real_parts` and `imag_parts` declarations
  in `include/qpp/statevector.hpp`. The restrict aliasing information the compiler actually uses comes
  from the local `double* __restrict__` declarations inside each gate function, which remain unchanged.
  **Performance impact: zero** — these declarations were not providing useful information to the compiler.

- **MSVC compatibility: `__builtin_popcountll` intrinsic (S3):** GCC/Clang provide `__builtin_popcountll`
  for population count; MSVC provides `__popcnt64` from `<intrin.h>`. Added `QPP_POPCOUNT64(x)` macro
  in `include/qpp/types.hpp` that maps to the correct intrinsic for each compiler. Applied in
  `src/quantum_info/operators.cpp` in `SparsePauliOp::expectation_value()` and `expectation_value_batch()`.
  **Performance impact: zero** — both compile to the same `POPCNT` hardware instruction on x86.

- **MSVC compatibility: OpenMP 4.0+ pragma clauses (S2):** MSVC uses OpenMP 2.0 (legacy) and silently
  ignores unrecognised `#pragma omp` directives, including the `aligned()` clause on `#pragma omp simd`.
  This caused MSVC to lose SIMD vectorisation hints while GCC/Clang benefited from them. Added
  `QPP_SIMD_LOOP` macro in `include/qpp/types.hpp` that expands to `_Pragma("omp simd aligned(...)")` on
  GCC/Clang and is empty on MSVC. Applied in `src/gates/single_qubit.cpp` (9 instances) and
  `src/gates/two_qubit.cpp` (16 instances). MSVC auto-vectorises these loops with `/O2 /arch:AVX2`
  anyway, so the net effect is no performance change on MSVC and no change on GCC/Clang.

## [1.9.3-alpha] - 2026-03-31

### Fixed

- **Missing `#include <functional>` in `include/qpp/dispatch.hpp`:** `std::function` is used
  in `SoftDispatchResult` but `<functional>` was not included. Relies on transitive inclusion
  on GCC/Clang; fails on MSVC and libc++ in standalone builds. Added before `<string>`.

## [1.9.2-alpha] - 2026-03-31

### Build

- **Wire `ising.cpp` and `dispatch.cpp` into `qpp_core` (B0-1):** Both files existed under
  `src/algorithms/` but were absent from the `add_library(qpp_core STATIC ...)` block.
  `IsingHamiltonian` and `SoftDispatchResult` were compiled into no translation unit, causing
  link errors for any target that used them. Added after `src/algorithms/maqaoa.cpp`.

## [1.9.1-alpha] - 2026-03-31

### Fixed

- **Delete non-default constructors in `VQE`, `QAOA`, `MAQAOA` (I1):** `VQE(const Options&, const Estimator&)`,
  `QAOA(const Options&, const Estimator&, const Sampler&)`, and `MAQAOA(const Options&, const Estimator&, const Sampler&)`
  attempted to copy-construct `Estimator` which holds a `std::mutex` (non-copyable). Constructors deleted;
  configure via member access (`algo.estimator.options.shots = 0`).

- **`M_PI` portability guard in `include/qpp/algorithms.hpp` (I2):** MSVC does not define `M_PI` without
  `_USE_MATH_DEFINES`. Added `#ifndef M_PI` / `#define M_PI 3.14159265358979323846` guard before `<cmath>`.

- **`preset_pass_manager` / `pm.run()` replaced with `qpp::transpile()` in `src/primitives/estimator.cpp` (I3):**
  The two-argument `preset_pass_manager` call was missing the required `basis_gates` argument, and `pm.run()`
  does not accept a `QuantumCircuit` directly. Replaced with `qpp::transpile(circuit, CouplingMap(n), {}, level)`.

- **`M_PI` inline literal in `src/primitives/estimator.cpp` gradient (I4):** `constexpr double shift = M_PI / 2.0`
  fails on MSVC. Replaced with `3.14159265358979323846 / 2.0`.

- **Copy-assignment of `Estimator` in test files replaced with direct member access (I5):**
  `maqaoa.estimator = est` fails because `Estimator::operator=` is deleted (mutex member).
  Fixed in `test_maqaoa_5qubit.cpp`, `test_maqaoa_microgrid.cpp` (×2), and `test_maqaoa_20qubit.cpp`.

- **Out-of-scope `params_per_layer` / `total_params` in `AllMethodsComparison` (I6):**
  Variables defined in `MAQAOA_Layerwise` scope were referenced in a separate test function.
  Replaced with compile-time expressions `2 * N` (= 40) and `2 * N * 6` (= 240).

## [1.9.0-alpha] - 2026-03-28

### Fixed

- **MA-QAOA standard path now qubit-indexed by default (F0-1):** `num_parameters()`,
  `optimize()`, `evolve_into()`, and `build_circuit()` all previously used term-indexed
  gammas (one gamma per Hamiltonian term) in the non-orbit branch, giving 230 params/layer
  at N=20 vs the Python baseline's 40. The standard path now uses N gammas per layer:
  `gamma[i]` drives all cost terms where qubit `i` is the lowest active qubit (Z on qubit
  `i` → `gamma[i]`; ZZ on qubits `i < j` → `gamma[i]`). This matches the Python/Qiskit
  MA-QAOA implementation exactly and makes standard and PI-MA-QAOA runs directly comparable
  to the Python baseline in the paper.

- **`evolve_into()` and `build_circuit()` gamma dispatch restructured (F0-2):** Both
  functions previously computed `gamma_idx` before building the active-qubit list `aq`,
  making qubit-indexed dispatch impossible. Active qubits are now computed first, then
  `gamma_idx` is resolved via a three-way branch: orbit-indexed → `term_orbit_map[t]`,
  term-indexed → `t`, qubit-indexed (default) → `aq[0]`.

### Added

- **`MAQAOA::Options::term_indexed_gammas` flag (A0-1):** `bool term_indexed_gammas = false`.
  When `true`, restores the previous one-gamma-per-term behaviour (230 params/layer at N=20)
  for ablation studies. When `false` (default), uses the qubit-indexed convention (40
  params/layer at N=20). The orbit path is unaffected by this flag.

### Changed

- `tests/test_maqaoa.cpp`: expected param counts updated — `CircuitBuild` (3→4) and
  `MoreParams_MoreLayers` (10→8) reflect the qubit-indexed default. New
  `TermIndexedGammas` test verifies the opt-in flag still produces the old counts.
- `tests/test_maqaoa_20qubit.cpp`: `params_per_layer` now derived from
  `maqaoa.num_parameters(ham) / P_MAX` rather than hardcoded from `ham.terms.size()`.
  Printout updated from "term-indexed" to "qubit-indexed"; comparison table corrected.

## [1.8.0-alpha] - 2026-03-27

### Performance

- **MA-QAOA direct statevector evolution (P0-1):** `MAQAOA::optimize()` now uses `evolve_into()` —
  a file-scope function that applies MAQAOA layers directly onto a pre-allocated `Statevector` via
  `gates::apply_h/rz/cx/rx/s/sdg`. Bypasses `QuantumCircuit` construction, `assign_parameters()`,
  `circuit_structure_key()`, transpile-cache mutex acquisition, and `StatevectorSimulator`
  instruction dispatch on every COBYLA evaluation. Expected 3–5× wall-time reduction on N=20
  layerwise runs (dominant cost shifts from circuit overhead to statevector math).

- **Orbit-map precomputation (P0-2):** `cost_term_orbit_map()` and `count_cost_orbits()` are now
  called **once** at `optimize()` entry and threaded through all callbacks as `const` references.
  Previously recomputed on every `build_circuit` call (every COBYLA evaluation) via `std::map`
  over all Hamiltonian terms.

- **Frozen-vector copy eliminated in layerwise callback (P0-3):** `LayerCBData` now holds a
  pre-allocated `all_params` vector of full run size `[frozen | free]`. The callback does
  `std::copy(x, x + n, all_params.begin() + free_start)` in-place instead of constructing a
  new vector from `d->frozen` and appending `x` on every evaluation. At layer 5 with N=20 this
  removes ~575,000 allocations (500 evals × 1150 frozen doubles) across the full layerwise run.

- **Statevector reused for sampling (P0-4):** The final statevector from `evolve_into()` is used
  directly for `sample_counts()`. Eliminates a redundant `build_circuit` + `Sampler::run_single`
  call (circuit construction + full statevector simulation) that previously ran once after
  optimization to produce the bitstring distribution.

- **`Estimator::optimization_level` defaults to 0 (P0-5):** Was 1, which ran SABRE layout +
  ZYZ decomposition on the first circuit structure seen. For statevector simulation there are no
  coupling constraints — SABRE produces the identity mapping at non-trivial compute cost. Default
  is now 0 (no transpilation); set `optimization_level = 1` explicitly for hardware targeting.

### Added

- **PI-MA-QAOA initialisation (A1-1):** `MAQAOA::Options` gains `mixer_weights` (per-orbit weight
  vector), `beta_base` (default `π/4`), and `lambda_co2` (carbon weighting factor). When
  `mixer_weights` is non-empty and sized to match `n_mixer_orbits`, betas are initialised as
  `beta_base × (w_max / w_i)` — generators with high augmented cost per MW get a small initial
  angle, cheap generators get a large angle. Falls back to the original alternating `±0.1`
  initialisation when `mixer_weights` is empty.

- **`orbits_by_power(powers, tolerance)` (A1-2):** Free function in `qpp::algorithms`. Assigns
  orbit indices by power tier: generators within `tolerance` MW of each other share an orbit.
  Returns a `vector<int>` of size N suitable for direct assignment to
  `MAQAOA::Options::orbit_assignments`. Completes the Orbit-QAOA setup path without requiring
  manual orbit construction.

- **Extended `MAQAOA::Result` (A1-3):** New fields:
  - `initial_params` — per-layer concatenated initial guess (saved before each COBYLA call)
  - `per_layer_costs` — best energy at end of each layer (convergence curve)
  - `layer_nfev` — function evaluations per layer (budget attribution)
  - `wall_time_by_layer` — wall seconds per layer (equal-time comparison)
  - `wall_time_seconds` — total wall time (both paths)

- **`qpp::core` CMake alias (A1-4):** `add_library(qpp::core ALIAS qpp_core)` added after the
  `target_include_directories` block. External repositories using FetchContent can now use the
  conventional namespaced form: `target_link_libraries(my_target PRIVATE qpp::core)`.

### Changed

- `LayerCBData` and `layer_objective` promoted from definitions inside `optimize()`'s for-loop to
  file-scope declarations. No behaviour change; required for the pre-allocated `all_params` member
  and to expose the callback as a plain function pointer to NLopt without a static lambda.
- `MAQAOACallbackData` now holds `term_orbit_map`, `n_cost_params_per_layer`, `n_mixer_orbits`,
  and a `Statevector*` instead of `Estimator*` and `const MAQAOA*`-for-build-circuit. The
  non-layerwise objective also calls `evolve_into` directly.
- `build_circuit` is retained unchanged for API compatibility and offline circuit inspection but
  is no longer invoked anywhere in the `optimize()` hot path.

## [1.7.0-alpha] - 2026-03-26

### Added

- **`IsingHamiltonian` with QUBO conversion (P1-1):** New `include/qpp/ising.hpp` and
  `src/algorithms/ising.cpp`. Exposes `from_qubo(Q, penalty_A)` (QUBO matrix → Ising h/J/offset
  via x_i = (1−s_i)/2 substitution), `to_sparse_pauli_op()`, `evaluate(bitstring)`,
  `evaluate_spins(spins)`, and `from_hJ()`. Eliminates the Python round-trip for problem setup
  in the MA-QAOA research workflow.

- **`SoftDispatchResult` post-processing (P1-2):** New `include/qpp/dispatch.hpp` and
  `src/algorithms/dispatch.cpp`. Extracts fractional dispatch solutions from MA-QAOA bitstring
  distributions: `threshold_round`, `greedy_dispatch` (demand-constrained generator selection),
  `expected_cost` (probability-weighted energy under any cost function), and `top_k`.

- **Orbit-QAOA symmetry reduction (P1-3):** `MAQAOA::Options::orbit_assignments` maps each qubit
  to an orbit index. When set, `num_parameters` and `build_circuit` use orbit-reduced counts —
  one beta per orbit in the mixer, one gamma per orbit-equivalent cost term group. Reduces
  optimisation dimensionality for structured QUBO problems with known symmetry.

- **Parameter-shift gradient in `Estimator` (P1-4):** `Estimator::gradient(circuit, observable,
  params)` computes `dE/dθ_i = (E(θ+π/2 eᵢ) − E(θ−π/2 eᵢ)) / 2`. All 2P shifted evaluations
  are packed into a single `run_batch` call and computed in parallel. Enables gradient-based
  optimisers (L-BFGS-B, Adam) as an alternative to COBYLA.

- **Transpiler caching in `Estimator` (P1-5):** Structure-keyed `unordered_map` cache (mutex
  protected) stores the transpiled-but-unbound circuit after the first evaluation. Subsequent
  calls with different parameter values skip the SABRE layout + ZYZ/KAK passes entirely.
  Effectively free for COBYLA/gradient loops that re-evaluate the same circuit structure
  thousands of times.

- **`BasisTranslator::run()` (P2-2):** Full implementation in `src/transpiler/basis_translator.cpp`.
  Decomposes all standard gates to the CX+U3 target basis (or any user-specified basis in
  `TranspilationContext::basis_gates`) using a fixed equivalence library. Covers all 1-qubit gates,
  all 2-qubit gates (CY, CZ, CH, SWAP, iSWAP, CRX/CRY/CRZ, CP, RZX, RXX, RYY, RZZ, ECR),
  and 3-qubit gates (CCX, CCZ, CSWAP). Required for real-hardware circuit lowering.

- **`NoiseModel::from_t1_t2()` (P2-4):** Static constructor in `src/noise/noise_model.cpp`.
  Accepts per-qubit T1/T2 arrays and a `gate_name → gate_time` map; creates `thermal_relaxation`
  Kraus channels for every (gate, qubit) pair. Matches Qiskit's `NoiseModel.from_backend()`
  workflow for device-realistic noise modelling.

- **`SparsePauliOp::expectation_value_batch()` (P2-6):** Evaluates `⟨H⟩` for a collection of
  statevectors simultaneously. Precomputes Pauli x/z/y masks once (amortising loop overhead),
  then parallelises over states with `#pragma omp parallel for`. Inner loop uses `#pragma omp simd`
  for vectorisation. Benefit grows with batch size and Hamiltonian term count.

## [1.6.0-alpha] - 2026-03-25

### Performance
- **`SparsePauliOp::expectation_value` — eliminate statevector cloning (P0-1):** Rewrote
  `expectation_value` to compute `⟨ψ|P|ψ⟩` directly without cloning the statevector. Uses
  `x_mask`/`z_mask`/`y_mask` bitmasks and `__builtin_popcountll` to compute the Pauli phase
  per basis state in a single streaming pass. For a 20-qubit, 50-term Ising Hamiltonian this
  eliminates ~100 MB of allocation/deallocation and 50M double reads per energy evaluation.
  Expected 5–50× speedup on the MA-QAOA/VQE inner loop.
- **`Estimator::run_batch` — OpenMP parallelisation (P0-2):** Replaced sequential loop with
  `#pragma omp parallel for schedule(dynamic, 1)`. Thread safety guaranteed: `run_single` uses
  only stack-local state (`bound_circuit`, `StatevectorSimulator`, result). Delivers up to
  N_threads× throughput on batch parameter evaluations.
- **`DensityMatrix::apply_gate` — cache-blocked background enumeration (P0-3):** Replaced
  O(4^N)-with-branches nested loop with direct background-index enumeration (bit-insertion,
  no `continue` branches) and an O(2^k) scratch buffer. Eliminated the full O(4^N) density
  matrix copy per gate application. Expected 10–100× for noisy simulation at N≥10.
- **`DensityMatrix` sampling — replace `std::discrete_distribution` (P0-3, fix 4.3):**
  Sampling now uses `std::partial_sum` + `std::lower_bound` on a cumulative probability array,
  consistent with `Statevector::sample_counts`. Avoids the O(2^N) alias table construction
  overhead of `std::discrete_distribution`.
- **`Statevector::initialize()` — NUMA first-touch (P0-4):** Replaced `memset` with a
  parallel `for` loop so OS page-faults are distributed across threads at allocation time.
  Free on UMA (7900X); 2–4× bandwidth improvement on dual-socket/EPYC hardware.
- **MPS `to_statevector()` threshold (P0-5):** Lowered the threshold for full statevector
  contraction from N≤25 to N≤18 (with bond-dimension-aware formula `N + log2(chi) ≤ 24`).
  Prevents potential OOM or multi-minute stalls for MPS circuits at N>18; always uses
  sequential MPS measurement (O(shots × N × χ³)) for larger systems.

### Fixed
- **`QuantumCircuit::from_qasm2()` wired to `QASM2Parser` (P2-1):** Was throwing
  `"QASM2 parser not yet implemented"` despite the parser being fully implemented in
  `qasm2_parser.cpp`. Added `qasm2_parse_impl` bridge function; `from_qasm2` now delegates
  correctly. Fixes `QASM2PiExpressionRoundTrip` integration test.
- **`Instruction::schedule_time` dedicated field (P2-3):** Added `int schedule_time = -1`
  to `Instruction`. `ASAPSchedule` and `ALAPSchedule` now write to `schedule_time` instead
  of overloading `condition_value` with a `-2` sentinel in `condition_clbit`. Eliminates
  the fragile repurposing that could cause classical conditioning checks to misread schedule
  annotations.

## [1.5.4-alpha] - 2026-03-25

### Fixed
- **MA-QAOA layerwise progress logging:** off-by-one in layer index passed to `LayerCBData` — callback
  was reporting `layer+1` (1-indexed) while start/done messages used `layer` (0-indexed), causing
  mismatched labels in output (e.g. `layer=0 starting` followed by `layer=1 eval=50`). Now consistently
  0-indexed throughout.

### Notes
- Benchmark runs completed: 5-qubit microgrid (all methods, exact optimum found) and 20-qubit microgrid
  (MA-QAOA p=6 layerwise, 1380 params). Full results to be published in a future release.

## [1.5.3-alpha] - 2026-03-24

### Added
- **MA-QAOA microgrid benchmark (5-qubit):** `tests/test_maqaoa_microgrid.cpp` — full C++ port of
  `EnergyGridOpt_py/QAOA` pipeline with hard-coded 5-generator critical scenario (demand=10 MW, A=10).
  Includes: QUBO builder, Ising mapper (h_i, J_ij, energy offset), brute-force exact solver (all 32
  states), simulated annealing (T₀=100, Tf=0.01, α=0.995, 100 runs), and MA-QAOA layerwise (p=3,
  500 evals/layer). All three methods find the exact optimal bitstring `10110` (cost=14). Comparison
  table printed for direct benchmarking against Python reference.
- **MA-QAOA microgrid benchmark (20-qubit):** `tests/test_maqaoa_20qubit.cpp` — C++ port of
  `EnergyGridOpt_py/MA QAOA/EnergyGridOptimisation_20qubit`, scenario `critical_tight_A`
  (demand=52 MW, A=20, 20 generators from `generators.csv`). Includes: exact solver enumerating all
  2²⁰=1M states in ~22 ms (vs Python's PuLP ILP solver), simulated annealing with demand-aware warm
  start, and MA-QAOA layerwise (p=6, 500 evals/layer, term-indexed gammas). Exact optimum: bitstring
  `10111100100000000000`, QUBO cost=16 (generators 01,03,04,05,06,09 — exactly 52 MW, zero penalty).
- **MA-QAOA layerwise progress logging:** `src/algorithms/maqaoa.cpp` now prints per-layer start/done
  messages and best-value updates every 50 evaluations — essential for monitoring long 20-qubit runs.

### Changed
- `tests/CMakeLists.txt`: added `test_maqaoa_microgrid.cpp` and `test_maqaoa_20qubit.cpp` to test sources.

### Notes
- Term-indexed parameterisation (one γ per Hamiltonian term) gives 230 free params/layer for the 20-qubit
  problem vs Python's 40 (qubit-indexed γ). More expressive; each layer is ~5 min on 20-qubit statevector.
- SA single-run success rate on 20 qubits is problem-dependent; Python uses a 300 s time budget
  (`shootout.budget_seconds`) across multiple restarts.

## [1.5.2-alpha] - 2026-03-24

### Fixed
- **Build:** Clang 18+ compatibility — added missing `<complex>` and `<array>` standard library headers in algorithm and noise modules
- **Build:** Clang 18+ compatibility — added missing `#include "qpp/gates.hpp"` in operators.cpp (gates namespace functions now properly declared)
- **Build:** Clang 18+ compatibility — made `StatevectorSimulator::apply_instruction()` public to allow internal module access from quantum_info/states.cpp
- **Build:** Resolved `-ffast-math` + `-Werror` conflict by suppressing `-Wnan-infinity-disabled` warning during Clang build — NaN/infinity checks are safe under -ffast-math when performed post-computation

### Build Verification
- ✓ Successfully compiled with Clang 18.1.3 + libomp (Ubuntu 24.04 LTS)
- ✓ Release build: `-O3 -march=native` optimization flags
- ✓ All 130 build targets compiled successfully
- ✓ Main library (libqpp_core.a), test framework, and benchmark suite linked
- ✓ Test executable generated: `build-clang/tests/qpp_tests` (2.4M)

## [1.5.1-alpha] - 2026-03-24

### Fixed
- **Build:** OpenMP `aligned` clause in single/two-qubit gates now uses local pointers instead of struct member access (Clang compatibility)
- **Build:** `std::swap` on `std::vector<bool>` elements replaced with manual swap in Clifford simulator (proxy reference fix)
- **Build:** Added missing `<random>` and `<unordered_map>` includes in MPS simulator header
- **Build:** Added missing `apply_two_qubit_gate_adjacent` and `apply_swap_adjacent` declarations in `mps_sim.hpp`

## [1.5.0-alpha] - 2026-03-23

### Performance
- Two-qubit gates rewritten with cache-optimised nested lo/hi-step loop structure — sequential memory access within cache lines
- SIMD vectorisation (`#pragma omp simd aligned`) on all two-qubit gate inner loops (controlled-matrix, controlled-phase, 4-index group gates)
- CZ specialised as diagonal gate — avoids full controlled-matrix path, halves memory traffic
- CRZ specialised with split tgt=0/tgt=1 diagonal loops — avoids branch-per-element
- RZZ parity-split into 4 separate SIMD loops — eliminates per-element parity branch
- Clifford `SDG` direct tableau rule — O(N) single pass replacing 3× `apply_s` calls

### Fixed
- **High:** MPS simulator now decomposes 3-qubit gates (CCX, CCZ, CSWAP, RCCX) into 1Q+2Q sequences instead of silently ignoring them — Grover/MCX circuits now produce correct results on MPS backend
- **Medium:** RCCX matrix in density matrix simulator corrected to match statevector decomposition (phases were wrong on |101⟩, |110⟩, |111⟩ states)
- Removed unused `bit_pos` variable in `apply_unitary` (-Wunused-variable)

## [1.4.0-alpha] - 2026-03-23

### Added
- `QuantumCircuit::control(int num_ctrl_qubits)` — build controlled circuit variants (X→CX, CX→CCX, generic→UNITARY)
- `CommutativeCancellation` transpiler pass — merge/cancel rotation gates through commuting intermediates
- `RemoveDiagonalGatesBeforeMeasure` transpiler pass — strip Z-diagonal gates (RZ, P, T, S, Z, U1) before MEASURE
- `RemoveResetInZeroState` transpiler pass — remove redundant RESET on qubits known to be |0⟩
- `ASAPSchedule` / `ALAPSchedule` transpiler passes — assign time-slot annotations to instructions
- Python binding: `QuantumCircuit.control()`

### Improved
- Preset pass manager: level 1+ includes reset/diagonal cleanup; level 2+ includes commutative cancellation
- Transpiler pipeline now covers all 6 standard stages: unroll, layout, routing, basis translation, optimization, scheduling

## [1.3.0-alpha] - 2026-03-23

### Added
- JSON serialization: `QuantumCircuit::to_json()` / `from_json()` for circuit persistence and interop
- QASM2 parser: custom `gate` definitions (`gate foo(a) p,q { ... }`) with parameter substitution and recursive inlining
- Python bindings: `PauliString` class exposed directly; `SparsePauliOp` now accepts `vector<PauliString>` constructor
- Python bindings: `to_json()` / `from_json()` on `QuantumCircuit`

### Improved
- Distinct-qubit validation on all 2-qubit and 3-qubit circuit construction methods (throws `invalid_argument` on `q1==q2`)
- Documented Pauli qubit ordering convention in `operators.hpp` (MSB-first / big-endian, matching Qiskit)
- Documented `process_fidelity` as squared Hilbert-Schmidt inner product with Nielsen 2002 reference

## [1.2.0-alpha] - 2026-03-22

### Fixed
- **Critical:** `simulate_circuit` moved to public API (was private, caused compilation errors in QPE)
- **Critical:** Gate duplication bug in `ConsolidateBlocks` at optimization level 3
- **Critical:** MPS simulator uses sequential measurement for N>25 (was incorrectly sampling qubits independently)
- **High:** Clifford simulator preserves actual final stabilizer state instead of resetting to |0⟩
- **High:** RESET gate implemented in density matrix simulator (was a no-op)
- **High:** Removed dead O(4^N) memory allocation in `DensityMatrix::apply_gate`
- **High:** `rowmult` phase tracking rewritten per Aaronson-Gottesman 2004 Table 1
- **High:** KAK decomposition searches all permutations for Weyl chamber coordinates
- **High:** `inverse()` correctly handles U2, CU, ISWAP gates; throws for unknown gates
- **High:** RXX gate matrix in MPS simulator had dead code overwriting correct values

### Performance
- DAG `to_circuit()` O(N²)→O(N) via hash map lookup
- DAG `successors()`/`predecessors()` O(E)→O(1) via cached adjacency lists
- DAG `depth()` O(N×E)→O(N+E)
- DAG `front_layer()` O(N²)→O(N)

### Improved
- `-march=native` replaced with `-march=x86-64-v3` baseline; native via `QPP_MARCH_NATIVE=ON`
- `substitute_node` routes edges per-wire instead of all-to-first/all-from-last
- QASM2 parser handles `pi/2`, `2*pi`, `-pi/4` expressions correctly
- Python bindings: `final_state` exposed with `to_numpy()` method
- Version numbers unified across all files

### Added
- Integration tests: SV↔DM equivalence, opt-3 correctness, Clifford state, DM reset, QASM2 round-trip

## [1.1.0-alpha] - 2026-03-19

### Added
- Local simulators: Statevector, Density Matrix, Clifford (stabilizer tableau), and MPS backends
- Transpiler de-simplification: ZYZ/KAK decomposition, SABRE layout/routing, IBM heavy-hex topology
- Noise channels and composable noise models with T1/T2 thermal relaxation
- Quantum information metrics (Uhlmann-Jozsa fidelity, Wootters concurrence)
- Primitives: Estimator and Sampler
- Algorithms: VQE, QAOA, MA-QAOA, QPE, Grover with MCX

## [1.0.0-alpha] - 2026-03-19

### Added

- Professional project documentation set:
  - `README.md`
  - `docs/Architecture.md`
  - `docs/BuildAndTest.md`
  - `docs/APIOverview.md`
  - `docs/DevelopmentGuide.md`
  - `walkthrough.md`
- Official `CC BY-NC 4.0` legal text in `LICENSE` sourced from Creative Commons.
- Repository hygiene files:
  - `.gitignore` with CMake/build/editor ignores
  - `TODO.txt` explicitly ignored as local planning content

### Changed

- CMake project version updated from `0.1.0` to `1.0.0` for the alpha release line.
