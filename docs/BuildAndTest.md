# Build and Test Guide

## Supported Toolchains

lindblad targets modern C++23 toolchains on Linux.

- Linux: GCC or Clang
- CMake: 3.21+

Windows is not supported. The sources carry Windows code paths and the CI
workflow can build and test a Windows leg on request, but no release is gated on
it and failures there are not treated as defects. Other platforms are not
tested.

OpenMP support is expected and linked in `lindblad_core`.

## Configure

From repository root:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
```

Important CMake options:

- `LINDBLAD_MARCH_NATIVE` (default `ON`): compiles with `-march=native`, so the
  binary runs only on machines with the same instructions. `OFF` builds for
  `x86-64-v3` (AVX2 and FMA).
- `LINDBLAD_BUILD_TESTS`, `LINDBLAD_BUILD_BENCHMARKS` and `LINDBLAD_BUILD_APPS`
  (the command-line tools under `apps/`): default `ON` when lindblad is the
  top-level project, `OFF` when another project consumes it.
- `LINDBLAD_BUILD_PYTHON` (default `OFF`)
- `LINDBLAD_BUILD_COVERAGE` (default `OFF`)
- `LINDBLAD_AUTONNE_GIT_TAG` (default: the pinned release tag) and
  `LINDBLAD_AUTONNE_REPOSITORY` (default: the upstream GitHub remote): which
  autonne revision the MPS SVD kernels are built from, and where it is fetched
  from. Point the repository at a local clone to configure without network.
- `LINDBLAD_MPS_THETA_HARVEST` (default `OFF`): every MPS bond split offers its
  two-site block to a harvest that writes one representative per distinct
  shape, as autonne-format hexfloat, plus a shape histogram at exit, under
  `theta_harvest/` in the working directory. Shot threads share the harvest:
  the counts are those of one thread, but which block of a shape is written
  depends on which thread reaches it first. A profiling build, not a
  production one.

Example with options:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DLINDBLAD_BUILD_BENCHMARKS=ON -DLINDBLAD_BUILD_PYTHON=OFF
```

## Build

```bash
cmake --build build -j$(nproc)
```

## Test Execution

Run all discovered tests:

```bash
ctest --test-dir build --output-on-failure
```

For multi-config generators (Ninja Multi-Config), specify the configuration:

```bash
ctest --test-dir build -C Release --output-on-failure
```

CTest runs every test of `lindblad_tests` on its own, and
`lindblad_process_tests` as four entries: `lindblad_process` as it is, and
`lindblad_process_passive`, `lindblad_process_endless` and
`lindblad_process_bound` under other OpenMP settings. These tests measure
threads and keep processors busy, so run them on an otherwise idle machine, by
themselves with:

```bash
ctest --test-dir build -R lindblad_process --output-on-failure
```

Some tests need a configuration the default build does not carry, and they
skip rather than fail without it:

- The theta harvest tests (`V11281ThetaHarvest.*`) run only on a build
  configured with `LINDBLAD_MPS_THETA_HARVEST=ON`.
- `V11231NormalizationMargin.TheResidualAtLargeRegisterSizes` needs about
  17 GB of memory and runs only with `LINDBLAD_BIG_MARGIN_SWEEP=1` set.
- The harvest histogram is written when the process exits, so it is checked
  from outside by a Python test that runs a harvest-enabled test binary in a
  temporary directory. It skips unless `LINDBLAD_HARVEST_TEST_BINARY` names
  one:

```bash
LINDBLAD_HARVEST_TEST_BINARY=./build-harvest/tests/lindblad_tests python3 -m unittest discover -s tests/tools -p 'test_theta_harvest_histogram.py' -v
```

## Line-Ending Check

`.gitattributes` sets the repository policy: LF everywhere, in the repository and
in the working tree, on every platform. Git enforces it when content moves
between the working tree and the object database, which leaves two gaps: a tool
that rewrites a file in place looks harmless until the moment those attributes
stop applying, and a file that lost its final newline is indistinguishable from
one that was truncated.

`tools/check_line_endings.py` closes both. It reads the bytes off disk and
decides independently of git, so it reports drift whether or not the attributes
are still doing their job. Binary files are exempt by content (a NUL byte in the
first block) rather than by extension.

```bash
python3 tools/check_line_endings.py          # report; exit 1 on any finding
python3 tools/check_line_endings.py --fix    # repair in place
```

It also runs as part of the suite: the `python_tools` ctest case scans the tree
on every run, alongside the unit tests for the scanner itself.

## Coverage

`LINDBLAD_BUILD_COVERAGE=ON` compiles `lindblad_core` and the test tree with
`--coverage -O0 -g` on GCC and Clang (the option is ignored on MSVC), and with
`-fno-cx-limited-range`, which keeps complex division correct at `-O0`. Build a
dedicated coverage tree, run the suite, then generate a report with gcovr:

```bash
cmake -B build-cov -DLINDBLAD_BUILD_COVERAGE=ON
cmake --build build-cov -j$(nproc)
ctest --test-dir build-cov --output-on-failure
gcovr -r . --html-details build-cov/coverage.html --txt build-cov/coverage.txt build-cov
```

The coverage build is unoptimised and instrumented, so it runs slower than a
normal build; use it only for reporting, not for benchmarking.

## Benchmark Execution

If `LINDBLAD_BUILD_BENCHMARKS=ON`, benchmark executables are generated from:

- `benchmarks/bench_gates.cpp`
- `benchmarks/bench_statevector.cpp`
- `benchmarks/bench_maqaoa.cpp`
- `benchmarks/bench_qudit_sv.cpp` (R.1.13: qudit statevector kernels, d=2-7)
- `benchmarks/bench_qudit_dm.cpp` (R.1.13: qudit density-matrix kernels)
- `benchmarks/bench_scaling.cpp` (R.1.13: standard circuit across all four backends)
- `benchmarks/bench_sv_kernels.cpp` (statevector gate kernels by target qubit,
  thread count and register size; every case is checked against an independent
  reference before it is timed, and roofline cases give the machine's
  bandwidth ceilings)
- `benchmarks/bench_sv_phases.cpp` (the statevector comparison rows split into
  the phases of `StatevectorSimulator::Result::phase_times`)

Run from the build output directory, for example:

```bash
./bench_gates
./bench_statevector
./bench_maqaoa
./bench_scaling
./bench_sv_kernels --benchmark_filter='kernel/cx/n22/hi/'
```

### Comparing Two Builds

`tools/bench_ab.py` compares two builds of one benchmark binary on one machine.
It runs them in alternating order (before then after, then after then before)
inside one session, so drift in clock boost, temperature or background load
falls on both sides, and it reports each benchmark's speedup with the range of
the per-round ratios beside it. A row is `FASTER` or `SLOWER` only when every
round agrees beyond the threshold; a change the rounds do not agree on is
`NOISY`, and no resolved change is `SAME`. It also records the power profile,
load, busiest processes, CPU temperatures, commit and a hash of each binary.

```bash
# keep the binary built before the change
cp build/benchmarks/bench_sv_phases bench_sv_phases.before
# ... make the change and rebuild ...
python3 tools/bench_ab.py \
  --before bench_sv_phases.before --after build/benchmarks/bench_sv_phases \
  --out ab-result --rounds 4
```

Run it once with the same binary on both sides first. That run changes
nothing, so whatever it reports is the noise floor of the machine as it is set
up, and a change smaller than that cannot be resolved there. Pass that run's
`summary.json` to later comparisons with `--noise-floor`: each benchmark then
has to clear its own measured noise, not only the global `--threshold`. A
floor is only accepted from a run made under the same conditions (the same
`--pin`, `--rounds`, `--repetitions` and `--min-time`).

`--pin` runs both sides with `OMP_PLACES=threads` and `OMP_PROC_BIND=close`.
Without it the operating system places threads afresh in every process, and on
a processor with more than one cache domain that alone can move a result by
more than the change being measured. Pinning makes two builds comparable on one
machine; it is not a statement about how either performs unpinned, and the
library does not rely on it.

```bash
python3 tools/bench_ab.py --before build/benchmarks/bench_sv_phases \
  --after build/benchmarks/bench_sv_phases --out aa --rounds 4 --pin
python3 tools/bench_ab.py --before bench_sv_phases.before \
  --after build/benchmarks/bench_sv_phases --out ab --rounds 4 --pin \
  --noise-floor aa/summary.json
```

## Comparison Benchmarks (vs Qiskit / Qiskit Aer)

R.1.14 adds a head-to-head suite comparing Lindblad against Qiskit and Qiskit
Aer on a shared, committed QASM2 corpus. Results are published in
[`Benchmarks.md`](Benchmarks.md).

Cadence policy: the suite is NOT rerun for every release. Benchmark runs are
refreshed when performance-relevant code changes or on maintainer demand, and
[`Benchmarks.md`](Benchmarks.md) always displays the library version stamped
by the run that produced it (`bench_report.py --expect-version` guards
against stale binaries at generation time). That stamp may therefore lag the
current release version; the numbers remain valid for the version they name.

Components:

- `benchmarks/compare/circuits/` — the shared gate-only QASM2 corpus plus
  observable and coupling-graph files (regenerable via `gen_circuits.py`;
  committed for reproducibility)
- `benchmarks/bench_compare_{sv,dm,mps,clifford,transpiler,estimator}.cpp` —
  the Lindblad half (Google Benchmark)
- `benchmarks/bench_validate.cpp` — the Lindblad half of the cross-engine
  result-parity gate
- `benchmarks/compare/aer_bench.py` — the Qiskit/Aer half (mirrored protocol)
- `tools/bench_report.py` — merges both JSON outputs into `docs/Benchmarks.md`
  and enforces the parity gate

Both halves run with `OMP_WAIT_POLICY=passive`. After a parallel region the
OpenMP runtime keeps its idle threads spinning for a while (libomp for 200 ms
by default), and under back-to-back repetitions that spin slows the next
single-threaded stretch of the same engine (a bond-split sweep, a
transpilation). A row would then be charged for its own threading and the other
engine's rows would not, whichever runtime each uses. The variable is the
standard one, honoured by libomp and libgomp alike, and `aer_bench.py` records
it beside the other settings.

Full sequence (Linux/WSL, from the repo root, build directory `build`):

```bash
# 0. one-time: Python side dependencies
pip install -r benchmarks/compare/requirements.txt

# idle threads sleep between a row's repetitions; set for every command below
export OMP_WAIT_POLICY=passive

# 1. Lindblad timings (one JSON per domain binary)
for b in sv dm mps clifford transpiler estimator; do
  ./build/benchmarks/bench_compare_$b \
    --benchmark_repetitions=5 --benchmark_report_aggregates_only=true \
    --benchmark_format=json --benchmark_out=lb_$b.json
done

# 2. Result-parity halves
./build/benchmarks/bench_validate lindblad_validation.json
python3 benchmarks/compare/aer_bench.py --validate --out aer_validation.json

# 3. Qiskit/Aer timings
python3 benchmarks/compare/aer_bench.py --out aer_results.json

# 4. Merge into docs/Benchmarks.md (refuses stale binaries and parity failures)
python3 tools/bench_report.py \
  --lindblad lb_*.json --aer aer_results.json \
  --validate-lindblad lindblad_validation.json --validate-aer aer_validation.json \
  --expect-version R.<current> --note "<compiler, flags, machine>" \
  --out docs/Benchmarks.md
```

Protocol constants (shots, seed, repetitions) and the twin-built DM noise model
must stay identical between `benchmarks/compare_common.hpp`,
`bench_compare_dm.cpp`, and `aer_bench.py`; each file cross-references the
others. Both engines run out of the box: Aer keeps gate fusion and its own
threading, Lindblad keeps its compiled flags; the wait policy above is the one
setting both share.

## Python Binding Build

The Python bindings are unmaintained. No CI leg builds them
(`LINDBLAD_BUILD_PYTHON` is `OFF` everywhere), so they are checked only by a
build that turns the option on and runs their test. They cover part of the C++
API, and they expose no run plan and no failed-run record. Use the C++ API.

Enable bindings:

```bash
cmake -S . -B build -DLINDBLAD_BUILD_PYTHON=ON
cmake --build build -j
```

This builds a `lindblad` Python extension module via pybind11, and compiles the
static libraries it links as position-independent code. The module is written to
the build directory, which has to be on `PYTHONPATH` for `import lindblad`.
`Statevector.to_numpy()` needs NumPy; nothing else does.

Run the bindings' test, which CTest registers only in such a build. It fails
when the module cannot be imported:

```bash
ctest --test-dir build -R '^python_bindings$' --output-on-failure
```

## Troubleshooting

### Configure fails while fetching dependencies

- Ensure outbound network access for CMake FetchContent Git repositories.
- Remove stale build directory and reconfigure:

```bash
rm -rf build
cmake -S . -B build
```

### Build fails inside NLopt with a CMake compatibility error

Possible on CMake 4 and newer, which Homebrew already ships, when the NLopt
sources did not come through the fetch. Configure succeeds and the failure
appears during the build:

```text
CMake Error at .../nlopt/cmake/generate-cpp.cmake:1 (cmake_minimum_required):
  Compatibility with CMake < 3.5 has been removed from CMake.
```

- Cause: the pinned NLopt release generates its C++ and Fortran bindings by
  running helper scripts through `cmake -P` as build-time custom commands. Each
  script is a fresh CMake process, so it does not inherit the policy floor the
  project sets for its fetched dependencies, and each declares a minimum below
  3.5, which CMake 4 rejects outright.
- A normal fetch does not hit this. The NLopt declaration carries a patch step
  (`cmake/PatchNloptPolicyFloor.cmake`) that rewrites the floor in those two
  scripts to 3.5 in the fetched copy, and fails the fetch rather than
  continuing if either file still declares less afterwards.
- A checkout substituted through `FETCHCONTENT_SOURCE_DIR_NLOPT` skips the
  fetch and its patch step, so it builds from whatever floor it declares. For
  that case the scripts read the setting from the environment:

```bash
export CMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build build
```

Building with CMake 3.x needs none of this.

### OpenMP link errors

- Confirm compiler OpenMP support is installed/enabled.

### Tests not found in CTest

- Verify `enable_testing()` and `gtest_discover_tests()` completed during configure.
- Re-run CMake configure before running CTest.

### Only `lindblad_core` builds; no test / benchmark / app targets

- A clean configure that produces only the static library and no
  `lindblad_tests` / benchmark / app executables means the top-level
  `CMakeLists.txt` is missing its `add_subdirectory(tests|benchmarks|apps)`
  blocks (this happened in the R.1.12.2 release; fixed in R.1.13.0). Confirm
  those blocks are present near the end of `CMakeLists.txt`, then reconfigure.

### Test output shows an unexpected version

- The runner prints `Thank you for using Lindblad Quantum Toolkit R.X.X.X` at
  the end. If that label does not match `LINDBLAD_VERSION_LABEL` in
  `CMakeLists.txt`, you are running a STALE binary from an old, separately
  configured build directory, and the results do not reflect your current
  changes. Rebuild the intended directory (or remove it and reconfigure) before
  trusting a run.
