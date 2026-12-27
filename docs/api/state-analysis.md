# State Analysis

How a pure state is entangled: its Schmidt decomposition across any split of the qubits,
and the three-tangle of a state on three. Computed under strict floating point, and each
function states the error it can carry.

## Header

```cpp
#include "lindblad/state_analysis.hpp"
```

## Namespace

The types are in `lindblad`, the functions in `lindblad::QuantumInfo`.

## Result types

### `StateSchmidt`

$$
|\psi\rangle = \sum_k s_k \, |a_k\rangle \otimes |b_k\rangle
$$

- `s`: the coefficients, descending. All $\min(2^{|A|}, 2^{|B|})$ of them are there,
  zeros included
- `a`, `b`: one `Statevector` per coefficient. Qubit i of `a[k]` is `subsystem[i]`, and
  qubit i of `b[k]` is `rest[i]`. The `a[k]` are orthonormal, and so are the `b[k]`
- `rest`: the qubits that are not in the subsystem, ascending
- `method`: the kernel that produced the result, the one asked for or Jacobi after a
  repair
- `verified`: false only under `SvdRejection::Ignore`, for factors that failed the check

The squares of the coefficients are the eigenvalues of the reduced state of either side,
and sum to 1 for a normalised state. The phases of `a[k]` and `b[k]` are not unique, only
their product is. For a repeated coefficient, neither are the states.

## Options

### `SchmidtOptions`

The settings of the MPS simulators, with the same names, defaults and meaning. They are
handed to `linalg::svd`, which names itself in what it reports. See
[linalg.md](linalg.md).

- `svd_method` (default `SVDMethod::BDC`): the kernel. A coefficient far below the largest
  may have no correct digit with any of them but `Jacobi`, which keeps small ones accurate
  when the matrix is well conditioned up to a scaling of its rows or columns
- `svd_rejection` (default `SvdRejection::Fix`): what a factorisation that fails its check
  gets. `Fix` repairs it, `Throw` refuses it. `Ignore` returns it and reports nothing: the
  terms may then not rebuild the state, and only `verified` tells
- `svd_report` (default `SvdReport::Warn`): whether a repair is warned about

There is no `svd_accept_gram`. That route loses small singular values, and here those are
the result.

## Methods

### `schmidt_decomposition(sv, subsystem, options = {}, validation = {})`

- `sv`: a `Statevector` on at least two qubits
- `subsystem`: the qubits of one side, in any order. Bit i of an index into `a[k]` is
  `subsystem[i]`
- `options`: `SchmidtOptions`
- `validation`: what happens when the state is not normalised. Throws by default, with a
  tolerance of 1e-12. See [validation.md](validation.md)

Returns the `StateSchmidt`. With N the larger of $2^{|A|}$ and $2^{|B|}$ and ε = 2^-52, the
tests hold the sum of the terms to 64 N ε of the state, relative in norm, and each
coefficient to 64 N ε times the largest. Use the second as the tolerance when you count a
Schmidt rank.

### `three_tangle(sv, validation = {})`

- `sv`: a `Statevector` on exactly three qubits
- `validation`: as above

The entanglement shared by all three qubits and by no two of them, from 0 to 1 (Coffman,
Kundu and Wootters, [Phys. Rev. A 61, 052306](https://arxiv.org/abs/quant-ph/9907047)). It
is 1 for GHZ, and 0 for W and for any state that is a product across some split. Local
unitaries and permutations of the qubits change nothing.

The tests hold it to 64 ε for a state normalised to rounding. That bound is absolute, so a
value of that size does not prove that the state is of the W type.

## Exceptions and preconditions

`InvalidArgument`, before anything is computed:

- a state on a number of qubits the function does not take
- an amplitude that is NaN or infinite, under every `Validation`
- a subsystem that is empty, holds every qubit, or names one twice
- a call that needs more memory than the machine has available
- a state that is not normalised, under the default options

`OutOfRange` for a subsystem that names a qubit the state does not have.

`Validation::Warn` and `Validation::Ignore` let a state that is not normalised through as it
is, so the coefficients carry its norm and the three-tangle the fourth power of it.
`Repair::Attempt` analyses the rescaled state and leaves the caller's alone.

`RuntimeFailure` when `three_tangle` overflows on a state that was let through, or when the
factorisation failed and could not be repaired, or was not allowed to be.

## Example

```cpp
#include "lindblad/state_analysis.hpp"

#include <cmath>
#include <iostream>
#include <vector>

int main() {
    using namespace lindblad;

    // W: one of the three qubits is 1.
    const double w = std::sqrt(1.0 / 3.0);
    std::vector<Complex128> amplitudes(8);
    amplitudes[1] = amplitudes[2] = amplitudes[4] = Complex128(w, 0.0);
    Statevector state(3);
    state.set_amplitudes(amplitudes);

    const StateSchmidt d = QuantumInfo::schmidt_decomposition(state, {2});
    std::cout << d.s[0] << " " << d.s[1] << "\n";  // 0.816497 0.57735
    std::cout << (QuantumInfo::three_tangle(state) < 1e-12) << "\n";  // 1
}
```

## Related pages

- [gate-analysis.md](gate-analysis.md): the same questions about a gate, and `choi_state`,
  which turns one into a state
- [statevector.md](statevector.md): `Statevector`
- [operators.md](operators.md): `entanglement_entropy` and `partial_trace`
- [linalg.md](linalg.md): the singular value decomposition underneath
