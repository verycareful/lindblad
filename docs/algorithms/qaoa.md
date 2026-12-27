# QAOA

This page documents `lindblad::algorithms::QAOA`.

## Purpose

QAOA (Quantum Approximate Optimization Algorithm) solves discrete optimization problems by alternating between a cost Hamiltonian and a mixer Hamiltonian.

In lindblad, QAOA is the lighter-weight variational solver compared with MAQAOA. It is the right choice when you want a compact parameterization with one gamma and one beta per layer.

## Theory Summary

For each layer `l`:

1. Apply the cost Hamiltonian with angle `gamma_l`.
2. Apply the mixer Hamiltonian with angle `beta_l`.
3. Repeat for `p` layers.
4. Measure or evaluate the resulting circuit with the configured primitives.

The default implementation follows the familiar alternating-operator pattern and returns the best sampled bitstring and the optimized parameter vector.

## Required Inputs

- A cost Hamiltonian as `lindblad::SparsePauliOp`
- Optionally, a mixer Hamiltonian as `lindblad::SparsePauliOp`
- `QAOA::Options` settings:
  - `p`: number of layers
  - `max_iterations`
  - `convergence_threshold`
  - `optimizer`
  - `seed`
  - `initial_thetas` for QSP-style initial state preparation

## How to Invoke

Include the public header:

```cpp
#include "lindblad/algorithms.hpp"
```

Construct the Hamiltonian and configure the solver:

```cpp
using namespace lindblad;
using namespace lindblad::algorithms;

QAOA qaoa;
qaoa.options.p = 2;
qaoa.options.max_iterations = 100;
qaoa.options.optimizer = "COBYLA";
qaoa.estimator.options.shots = 0;
qaoa.sampler.options.shots = 1024;

SparsePauliOp cost({
    PauliString("ZZ", Complex128(1.0, 0.0))
});

auto result = qaoa.optimize(cost);
```

To inspect the circuit directly:

```cpp
auto circuit = qaoa.build_circuit(cost, {}, result.optimal_params);
```

## Header Include Instructions

Use:

```cpp
#include "lindblad/algorithms.hpp"
```

## Simulator and Primitive Dependencies

QAOA uses both `Estimator` and `Sampler`.

- `Estimator` evaluates the objective during optimization
- `Sampler` collects bitstring outcomes from the final circuit
- The solver can use exact or sampled primitives depending on the configured shot counts

## Public API Details

### `QAOA::Options`

- `p` sets the number of layers
- `max_iterations` caps objective evaluations (one per iteration for every method here); reaching it reports `converged = false`
- `convergence_threshold` sets the `x` tolerance, relative to `initial_step`: the run stops when its trust region or simplex has shrunk to `convergence_threshold * initial_step`
- `optimizer` selects the minimiser: `"COBYLA"` (default), `"NELDER_MEAD"` or `"BOBYQA"`
- `initial_step` sets the first trial displacement along each parameter axis (default `0.3`)
- `seed` seeds the initial perturbation and the final sampling; `0` draws from `std::random_device`
- `initial_thetas` optionally replaces the default H-state preparation with per-qubit `Ry(theta)` initialization

### `QAOA::Result`

- `optimal_value` is the best energy found
- `initial_params` stores the initial guess used by the optimizer
- `optimal_params` stores the best parameters in `[gamma_1, beta_1, ..., gamma_p, beta_p]` order
- `counts` stores measurement counts from the final sampled circuit
- `best_bitstring` stores the highest-priority sampled bitstring
- `num_iterations` records objective evaluations made
- `converged` indicates whether the minimiser stopped on its tolerance with a finite value, rather than on the evaluation cap

### `QAOA::build_circuit`

- Builds the layerwise alternating circuit for a given cost and mixer Hamiltonian
- Takes an explicit parameter vector in layer order
- Returns a `QuantumCircuit` ready for simulation or measurement

### `QAOA::optimize`

- Runs the optimizer and returns the best circuit parameters found
- Uses the configured `Estimator` and `Sampler`
- Returns both continuous optimization output and sampled bitstring data
- `best_bitstring` is chosen by minimum computational-basis cost (tie-break by count)

## Example Code

```cpp
#include "lindblad/algorithms.hpp"

using namespace lindblad;
using namespace lindblad::algorithms;

int main() {
    SparsePauliOp cost({
        PauliString("ZZ", Complex128(1.0, 0.0))
    });

    QAOA qaoa;
    qaoa.options.p = 1;
    qaoa.options.optimizer = "COBYLA";
    qaoa.estimator.options.shots = 0;
    qaoa.sampler.options.shots = 1024;

    auto result = qaoa.optimize(cost);
    std::cout << "best bitstring: " << result.best_bitstring << '\n';
}
```

## Return Values and Outputs

- `optimal_value` is the cost-energy objective value at the best parameters
- `optimal_params` contains the layer parameters chosen by the optimizer
- `counts` contains final measurement statistics
- `best_bitstring` is the best sampled solution candidate

## Exceptions and Failure Modes

A simulator run that fails throws, and the algorithm passes the exception on
rather than returning a result built from a failed run (see
[Failures](../api/failures.md)). A register wider than the statevector's qubit
limit, for one, is refused with `lindblad::InvalidArgument` before the first
gate.

Common issues include:

- the cost Hamiltonian is empty or malformed
- the mixer Hamiltonian does not match the expected qubit count
- the optimizer name is not one of the four supported (defaults to COBYLA with a warning)
- the circuit is configured with inconsistent qubit/register dimensions

## Common Pitfalls

- `optimal_params` are stored in layer order, not grouped by Hamiltonian term.
- `initial_thetas` changes the state preparation before the QAOA layers start.
- `best_bitstring` is selected from sampled outcomes, so it reflects the final measurement stage, not only the continuous optimizer's objective value.
- The statevector kernels and the expectation-value sum give the same bits on any thread count, so `seed` reproduces a run's energies, and the minimiser's path through them, whatever `OMP_NUM_THREADS` is. Where gate fusion engages (chosen by cost at every size), the fused plan follows this machine's measured speed, so two processes can differ in the last bits there (see [Gate Fusion](../api/simulators.md#gate-fusion-r117)).

## Testing Notes

The dedicated optimizer selection tests live in [tests/test_V11283_algos.cpp](../../tests/test_V11283_algos.cpp). Additional coverage lives in the MAQAOA tests, which exercise the same circuit-building and optimization plumbing:

- [tests/test_maqaoa.cpp](../../tests/test_maqaoa.cpp)
- [tests/test_maqaoa_5qubit.cpp](../../tests/test_maqaoa_5qubit.cpp)
- [tests/test_maqaoa_microgrid.cpp](../../tests/test_maqaoa_microgrid.cpp)

## Related Source Files

- [docs/api/qaoa.md](../api/qaoa.md)
- [include/lindblad/algorithms.hpp](../../include/lindblad/algorithms.hpp)
- [src/algorithms/qaoa.cpp](../../src/algorithms/qaoa.cpp)
- [include/lindblad/detail/optimizer.hpp](../../include/lindblad/detail/optimizer.hpp): the minimiser seam (FLOP's methods behind one interface)
- [src/algorithms/optimizer.cpp](../../src/algorithms/optimizer.cpp)
- [tests/test_maqaoa.cpp](../../tests/test_maqaoa.cpp)
