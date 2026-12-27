# State Analysis

How a pure state is entangled: its Schmidt decomposition across any split of the qubits,
the three-tangle of a state on three, a standard form up to one-qubit gates, and whether two
states differ only by those. Computed under strict floating point, and each function states
the error it can carry.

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

### `StandardForm`

- `state`: the standard form, a `Statevector`
- `locals`: one 2 x 2 unitary per qubit, row-major. `locals[q]` acts on qubit q
- `phase`: a global phase

The state is $e^{i \cdot \mathrm{phase}}$ times the locals applied to the state you passed.

### `LuResult`

What `local_unitary_equivalence(psi, phi)` found.

- `verdict`: a `LuVerdict`
- `reason`: a `LuReason`
- `detail`: the numbers behind the reason, as text
- `error`: the smallest distance reached between `psi` and the turned `phi`. Infinity when no
  gates were tried
- `phase`, `locals`: `psi` is $e^{i \cdot \mathrm{phase}}$ times the locals applied to `phi`, to
  within `error`. The gates have determinant 1. `locals` is empty unless the verdict is
  `Equivalent`

The distance between two states is the smallest norm of
$|\psi\rangle - e^{i\alpha} (U_{n-1} \otimes \cdots \otimes U_0) |\varphi\rangle$ over all
one-qubit gates and phases. Each verdict is a statement about it:

| Verdict | Claim |
|---|---|
| `Equivalent` | the gates in the result bring it within `atol` |
| `Inequivalent` | no gates bring it within `atol` |
| `Undecided` | neither was shown |

The reason says what the verdict rests on:

- `Rebuilt`: the gates were applied and the distance measured
- `InvariantDiffers`: a number that one-qubit gates cannot change differs by more than
  `atol` allows. `detail` names the qubit and both sets of numbers
- `CandidatesExhausted`: the axes of every qubit are fixed, and none of the ways that leaves
  to turn one state into the other works
- `FreeRotation`: some qubit has no axis that the invariants show, as each qubit of a Bell
  pair, and the random search found no gates
- `GapTooSmall`: an axis exists, but it is known too poorly next to `atol` to decide

Both enums have `to_string`.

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

### `StandardFormOptions`

- `validation`: what happens when the state is not normalised
- `atol` (default $2^{-26}$, about 1.5e-8, the square root of ε): what counts as zero. A
  reduced state whose eigenvalues are this close is refused as maximally mixed, a smaller
  amplitude fixes no phase, and an angle this close to the open end of its range moves to the
  other end

An error d in the state moves the form by about d/t when the smallest gap or amplitude it
relies on is t. The default balances that for a state known to rounding: the form is good to
about 1e-8 at worst, and to rounding when gaps and amplitudes are not small. For a state
known to d, use the square root of d.

### `LuOptions`

- `validation`: what happens when a state is not normalised
- `atol` (default 1e-12): the largest distance that counts as equal. For states known to an
  error d, use a few times d
- `starts` (default 130): how many random starts the search gets when the axes do not decide.
  Too few can leave an equivalent pair `Undecided`, never `Inequivalent`. 0 leaves the search
  out
- `seed` (default 1): of those starts. The same seed gives the same result, and 0 draws a
  random one
- `qubit_limit` (default `QubitLimit::Enforce`): at most 8 qubits, or 10 with
  `QubitLimit::Lift`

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

### `standard_form(sv, options = {})`

- `sv`: a `Statevector` none of whose one-qubit reduced states is maximally mixed
- `options`: `StandardFormOptions`

Returns the `StandardForm`: the same state for every state that differs from `sv` by one-qubit
gates and a global phase, after Kraus
([Phys. Rev. Lett. 104, 020504](https://arxiv.org/abs/0909.5152)).

- The reduced state of every qubit is diagonal, with the larger eigenvalue first.
- Going through the amplitudes in the order of their index, each one whose phase the earlier
  ones leave free is real and positive. Where they leave d values for it, 2π/d apart, it has
  the one in (-π/d, π/d].

The state of a gate (`choi_state`) and GHZ are refused, since every qubit of theirs is
maximally mixed and the form would not be unique. Use `local_unitary_equivalence` for those,
and whenever the question is whether two states are equivalent: two forms are equal only to
within an error that depends on the state.

The phases are solved for in exact integers, so that the rounding does not grow with d, which
runs into the thousands for a state with few amplitudes on many qubits.

The tests hold the locals to rebuild the form to within 64 n ε in norm, on n qubits, and the
forms of two copies of a state with n + 4 random amplitudes, on up to 18 qubits, to 1e-11 of
each other.

### `local_unitary_equivalence(psi, phi, options = {})`

- `psi`, `phi`: two `Statevector`s on the same number of qubits, 1 to 8, or to 10 with
  `QubitLimit::Lift`
- `options`: `LuOptions`

Returns the `LuResult`: whether the two states differ only by one-qubit gates and a global
phase, and by which. A permutation of the qubits is not tried.

1. Each qubit's axes are read off sums of squared correlations, which one-qubit gates can only
   rotate (after Kraus, [Phys. Rev. A 82, 032121](https://arxiv.org/abs/1005.5295)). A sum
   that differs in a way no rotation explains gives `Inequivalent`.
2. When every qubit has an axis, what is left is which axes are turned over and one phase per
   qubit, found by solving for the phases in integers modulo 2π. That decides without chance.
3. Otherwise gates are searched for from random starts. This step can only find `Equivalent`.

`Inequivalent` is a proof up to the rounding bounds used: every step assumes that gates within
`atol` exist, carries the error that allows, and stops at a contradiction.

Expect `Undecided` for highly symmetric states that are not equivalent and yet have the same
squared correlations, and for states whose symmetry is broken by not much more than `atol`.
For the second kind a smaller `atol` can decide, when the states are known that well.

When the axes decide, it takes about a millisecond at 6 qubits, 10 at 8 and 100 at 10. A
search that finds nothing takes about 0.1 s at 8 qubits and 1 s at 10, and longer for states
on which it converges slowly.

## Exceptions and preconditions

`InvalidArgument`, before anything is computed:

- a state on a number of qubits the function does not take
- an amplitude that is NaN or infinite, under every `Validation`
- a subsystem that is empty, holds every qubit, or names one twice
- a call that needs more memory than the machine has available
- a state that is not normalised, under the default options
- for `standard_form`, a qubit whose reduced state is maximally mixed. The message names it
- for `local_unitary_equivalence`, states on different numbers of qubits
- an `atol` that is negative, NaN or infinite, or negative `starts`

`OutOfRange` for a subsystem that names a qubit the state does not have.

`Validation::Warn` and `Validation::Ignore` let a state that is not normalised through as it
is, so the coefficients carry its norm and the three-tangle the fourth power of it.
`Repair::Attempt` analyses the rescaled state and leaves the caller's alone.

`RuntimeFailure` when `three_tangle` or `local_unitary_equivalence` overflows on a state that
was let through, when the integers behind the phases of `standard_form` pass 60 bits,
or when the factorisation failed and could not be repaired, or was not allowed to be.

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

    // The same state with every qubit flipped and a sign on one amplitude.
    amplitudes.assign(8, Complex128());
    amplitudes[6] = amplitudes[5] = Complex128(w, 0.0);
    amplitudes[3] = Complex128(-w, 0.0);
    Statevector other(3);
    other.set_amplitudes(amplitudes);
    const LuResult same = QuantumInfo::local_unitary_equivalence(state, other);
    std::cout << to_string(same.verdict) << "\n";  // Equivalent

    // GHZ is no W.
    amplitudes.assign(8, Complex128());
    amplitudes[0] = amplitudes[7] = Complex128(std::sqrt(0.5), 0.0);
    Statevector ghz(3);
    ghz.set_amplitudes(amplitudes);
    const LuResult r = QuantumInfo::local_unitary_equivalence(state, ghz);
    std::cout << to_string(r.verdict) << ", " << to_string(r.reason) << "\n";
    // Inequivalent, InvariantDiffers
}
```

## Related pages

- [gate-analysis.md](gate-analysis.md): the same questions about a gate, `locally_equivalent`
  among them, and `choi_state`, which turns one into a state
- [statevector.md](statevector.md): `Statevector`
- [operators.md](operators.md): `entanglement_entropy` and `partial_trace`
- [linalg.md](linalg.md): the singular value decomposition underneath
