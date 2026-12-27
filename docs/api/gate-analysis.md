# Gate Analysis

What a gate does, read from its matrix: how entangling a two-qubit gate is and how
to build it from one-qubit gates and an interaction, how a gate on any number of
qubits moves the Pauli strings, the state that holds it, its Schmidt decomposition
across a split of the qubits, how much it entangles, its concurrence canonical
decomposition, whether it is another gate up to one-qubit gates, and random gates to try
things on. The analysis is computed under strict
floating point, and each function states the error it can carry.

## Header

```cpp
#include "lindblad/gate_analysis.hpp"
```

## Namespace

The types are in `lindblad`, the functions in `lindblad::QuantumInfo`.

## Conventions

- Matrices are row-major, as `Operator::data` is, and qubit 0 is the least
  significant bit.
- A local gate is a one-qubit gate on each qubit. Two gates are locally equivalent
  when they differ only by local gates before and after, and by a global phase.
- An interaction has the sign of the rotation gates, which take twice the
  coordinate:

$$
e^{-i(k_x XX + k_y YY + k_z ZZ)} = R_{XX}(2k_x) \, R_{YY}(2k_y) \, R_{ZZ}(2k_z)
$$

With $e^{+i(\ldots)}$ instead, the same class has $k_z$ of the opposite sign.

## Result types

### `WeylCoordinates`

`kx`, `ky` and `kz`, in radians. Each class of locally equivalent two-qubit gates has
one point with

$$
\pi/4 \ge k_x \ge k_y \ge |k_z|
$$

At $k_x = \pi/4$ the points with $k_z$ and $-k_z$ are the same class, and the one with
$k_z \ge 0$ is returned.

| Gate | kx | ky | kz | g1 | g2 |
|---|---|---|---|---|---|
| any local gate | 0 | 0 | 0 | 1 | 3 |
| CX, CZ | π/4 | 0 | 0 | 0 | 1 |
| iSWAP | π/4 | π/4 | 0 | 0 | -1 |
| SWAP | π/4 | π/4 | π/4 | -1 | -3 |
| √SWAP | π/8 | π/8 | π/8 | -i/4 | 0 |

### `KakDecomposition`

$$
U = e^{i\varphi} \, (V_1 \otimes V_0) \, e^{-i(k_x XX + k_y YY + k_z ZZ)} \, (W_1 \otimes W_0)
$$

- `phase`: $\varphi$, in [-π, π]
- `k`: the `WeylCoordinates`
- `W0`, `W1`, `V0`, `V1`: 2 x 2 unitaries, row-major. Factor 0 acts on qubit 0 and
  factor 1 on qubit 1. The `W` factors act first

The coordinates are unique. The phase and the factors are not: another choice can
give the same gate.

### `MakhlinInvariants`

- `g1`: complex
- `g2`: real

The two numbers that name a class without choosing a representative. The table above
gives them for the usual gates.

### `PauliTransferMatrix`

$$
R_{PQ} = \mathrm{Tr}(P \, U Q U^\dagger) / 2^n
$$

- `n_qubits`
- `data`: $4^n \times 4^n$ entries, row-major, so $R_{PQ}$ is `data[P * 4^n + Q]`

Column Q holds $U Q U^\dagger$ written in Pauli strings. The index of a string is the
sum over the qubits q of $d_q 4^q$, where the digit $d_q$ is 0, 1, 2 or 3 for I, X, Y
or Z. On two qubits, X on qubit 0 alone is 1 and Z on qubit 1 alone is 12.

The matrix is real, and orthogonal when the gate is unitary. The global phase of the
gate drops out.

### `OperatorSchmidt`

$$
U = \sum_k s_k \, A_k \otimes B_k
$$

- `s`: the coefficients, descending. All $\min(4^{|A|}, 4^{|B|})$ of them are there,
  zeros included
- `A`, `B`: one `Operator` per coefficient. Qubit i of `A[k]` is `subsystem[i]`, and
  qubit i of `B[k]` is `rest[i]`
- `rest`: the qubits that are not in the subsystem, ascending
- `method`: the kernel that produced the result, the one asked for or Jacobi after a
  repair
- `verified`: false only under `SvdRejection::Ignore`, for factors that failed the check

The factors are scaled as Pauli strings are: $\mathrm{Tr}(A_j^\dagger A_k)$ is $2^{|A|}$
for j = k and 0 otherwise, and the same for B. So $\sum_k s_k^2 = \mathrm{Tr}(U^\dagger U)/2^n$,
which is 1 for a unitary. CX has two coefficients of $1/\sqrt{2}$ and SWAP four of 1/2.

The phases of `A[k]` and `B[k]` are not unique, only their product is. For a repeated
coefficient, neither are the factors.

### `ConcurrenceCanonical`

$$
U = e^{i\varphi} \, K_1 \, E \, \mathrm{diag}(e^{i\theta_j}) \, E^\dagger \, K_2
$$

- `phase`: $\varphi = \arg(\det U) / 2^n$
- `K1`, `K2`: unitaries of determinant 1 with $K^T S K = S$, where
  $S = (-iY)^{\otimes n}$ is the spin flip. `K2` acts first
- `E`: the entangler basis, the same for every gate on n qubits
- `angles`: the $2^n$ angles $\theta_j$, which add up to a multiple of 2π

The matrices with $K^T S K = S$ are those that leave the concurrence
$|\langle\psi^*|S|\psi\rangle|$ of a pure state alone. A local gate is one of them when
the gate on each qubit has determinant 1. On two qubits there are no others, so `K1` and
`K2` are the local gates of the KAK decomposition in another form. On more qubits there
are, and `K1` and `K2` can entangle.

With $\bar x$ the complement of the bits of x, s = -1 when x has an odd number of ones
and 1 otherwise, and x from 0 to $2^{n-1} - 1$, the columns of `E` are

| n | column 2x | column 2x + 1 |
|---|---|---|
| even | $(\vert x\rangle + s\vert \bar x\rangle)/\sqrt 2$ | $i(\vert x\rangle - s\vert \bar x\rangle)/\sqrt 2$ |
| odd | $\vert x\rangle$ | $s\vert \bar x\rangle$ |

In this basis `K1` and `K2` are real orthogonal for an even n and symplectic for an odd
one. For an odd n the angles come in equal pairs, 2x with 2x + 1.

`angles` holds half of each angle of `concurrence_spectrum`, in the same order. Where
those halves add up to an odd multiple of π, the last one is lower by π. `K1` and `K2`
are not unique: another choice can give the same gate.

### `GateLuResult`

What `locally_equivalent(u1, u2)` found.

- `verdict`, `reason`: as in `LuResult`, whose section in
  [state-analysis.md](state-analysis.md) says what each one claims
- `detail`: the numbers behind the reason, as text. Its qubits are those of the
  `choi_state`: q below n is output q of the gate, and n + q is input q
- `error`: the smallest distance reached. It is the Frobenius norm of the difference between
  the two gates over $\sqrt{2^n}$
- `before`, `after`, `phase`: the one-qubit gates that turn `u2` into `u1`, one per qubit, and
  a global phase. `before` acts first. Empty unless the verdict is `Equivalent`

## Options

### `KakOptions`

- `validation`: what happens when the gate is not unitary. Throws by default, with a
  tolerance of 1e-12. See [validation.md](validation.md)
- `boundary_atol` (default `DEFAULT_PHYSICAL_ATOL`, 1e-12): how far below π/4, in
  radians, `kx` still counts as on the boundary

Two copies of a gate that differ by rounding can fall on either side of
$k_x = \pi/4$. Within `boundary_atol` of it, a point with $k_z < 0$ is replaced by
$(\pi/2 - k_x, k_y, -k_z)$, which is the same class exactly, so both copies give `kz` of
the same sign. `kx` can then exceed π/4 by at most `boundary_atol`. With 0 only
$k_x = \pi/4$ itself counts.

Compare `kx` with that in mind. When `kz` is zero to rounding, the rounding decides
whether the point is replaced, so inside the band `kx` of two copies can differ by up to
twice `boundary_atol`.

Raise it for a gate that is less accurate than 1e-12. A gate accepted with an error
can carry a coordinate error of the same size, so for gates known to 1e-8 both
`validation.atol` and `boundary_atol` should be above 1e-8.

### `TransferMatrixOptions`

- `validation`: as above
- `qubit_limit` (default `QubitLimit::Enforce`): up to 6 qubits, whose result is
  128 MiB, or up to 8 with `QubitLimit::Lift`, whose result is 32 GiB
- `max_parallel_threads` (default 0): the most OpenMP threads the call may use. 0
  leaves OpenMP's own choice, and 1 is serial
- `min_entries_per_thread` (default 0): the call uses
  min(threads available, $16^n$ / this) threads, and runs serially when that is one.
  0 is `DEFAULT_MIN_TRANSFER_ENTRIES_PER_THREAD`, 8192
- `max_memory_mb` (default 0): the most memory the call may use, in MiB. 0 is the
  memory this machine reports available, and `NO_MEMORY_CAP` means no cap

The result of `pauli_transfer_matrix` has the same bits on any number of threads. Set
`max_parallel_threads = 1` when you already call it from threads of your own.

### `EntanglingPowerOptions`

- `validation`: as above
- `qubit_limit` (default `QubitLimit::Enforce`): up to 6 qubits, or up to 8 with
  `QubitLimit::Lift`

### `CanonicalOptions`

- `validation`: as above
- `qubit_limit` (default `QubitLimit::Enforce`): up to 6 qubits, or up to 8 with
  `QubitLimit::Lift`
- `boundary_atol` (default `DEFAULT_PHYSICAL_ATOL`, 1e-12): how far above -π, in
  radians, an angle still counts as -π

An angle that counts as -π is raised by 2π. This holds for $\arg(\det U)$ and for each
angle of the spectrum, so either can exceed π by at most `boundary_atol`. The determinant
of CCZ is -1, so without a tolerance rounding would decide between a phase of π/8 and one
of -π/8, and the two give different spectra. With 0 only -π itself is raised.

Raise it for a gate that is less accurate than 1e-12, together with `validation.atol`. An
error in the entries can move $\arg(\det U)$ by $2^n$ times as much.

### `SchmidtOptions` and `LuOptions`

The settings of the factorisation behind `operator_schmidt`, and those of
`locally_equivalent`. They are described in [state-analysis.md](state-analysis.md), whose
`schmidt_decomposition` and `local_unitary_equivalence` take them too.

## Methods

### `kak_decomposition(op, options = {})`

- `op`: an `Operator` on two qubits
- `options`: `KakOptions`

Returns the `KakDecomposition`. The gate is rebuilt from it and compared with `op`
before it is returned.

### `weyl_coordinates(op, options = {})`

- `op`: an `Operator` on two qubits
- `options`: `KakOptions`

The coordinates of `kak_decomposition(op, options)`. The tests hold each one to
1024 ε of the true value for a gate that is unitary to rounding, where ε is 2^-52. The
exceptions are at the boundary, where rounding decides which of the two equivalent
points is returned: `kx` within `boundary_atol` of π/4 with a `kz` that is zero to
rounding, and π/4 - `kx` equal to `boundary_atol` to rounding with any `kz`.

### `makhlin_invariants(op, validation = {})`

- `op`: an `Operator` on two qubits
- `validation`: `ValidationOptions`

Computed from the matrix alone, without the decomposition, so that each can check the
other.

### `pauli_transfer_matrix(op, options = {})`

- `op`: an `Operator` on 0 to 6 qubits, or to 8 with `QubitLimit::Lift`
- `options`: `TransferMatrixOptions`

The work grows as $n 16^n$ for $16^n$ entries. The tests hold each entry to 64 ε for a
gate that is unitary to rounding.

### `choi_state(op, validation = {})`

- `op`: an `Operator` on 1 to 15 qubits (`MAX_CHOI_QUBITS`)
- `validation`: `ValidationOptions`

A `Statevector` on 2n qubits that holds the gate: U applied to one half of n maximally
entangled pairs. Qubits 0 to n-1 are the outputs of the gate and qubits n to 2n-1 its
inputs, so the amplitude at index out + in $\cdot 2^n$ is $U_{out,in} / \sqrt{2^n}$.

A gate V on qubits 0 to n-1 turns the state of U into that of VU. On qubits n to 2n-1 it
turns it into that of $U V^T$.

### `operator_schmidt(op, subsystem, options = {})`

- `op`: an `Operator` on at least two qubits. Any finite matrix is decomposed, unitary or
  not
- `subsystem`: the qubits of the A side, in any order
- `options`: `SchmidtOptions`

Returns the `OperatorSchmidt`. Bit i of an index into `A[k]` is `subsystem[i]`, so
`circuit.unitary(d.A[k].data, subsystem)` puts a unitary factor back where it came from.

With N the larger of $4^{|A|}$ and $4^{|B|}$, the tests hold the sum of the terms to
64 N ε of U, relative in the Frobenius norm, and each coefficient to 64 N ε times the
largest. Use the second as the tolerance when you count an operator Schmidt rank.

### `entangling_power(op, options = {})`

- `op`: an `Operator` on 2 to 6 qubits, or to 8 with `QubitLimit::Lift`
- `options`: `EntanglingPowerOptions`

How much the gate entangles an input that is not entangled: the mean of the one-tangle
$2(1 - \mathrm{Tr} \rho^2)$ of the output, over all product states and over all
$2^{n-1} - 1$ splits of the qubits, where ρ is the reduced state of one side. It is 0 for
a local gate, 4/9 for CX and 10/27 for CCZ, and local gates before and after change
nothing. For two qubits it is twice the value of the convention that takes
$1 - \mathrm{Tr} \rho^2$.

The mean is exact, not sampled, and held by the tests to $64 \cdot 2^n$ ε. A gate that
entangles nothing can return a value of that size, of either sign. The time grows by about
20 with each qubit: milliseconds at 6, seconds at 8.

### `entangling_power(op, subsystem, options = {})`

- `op`, `options`: as above
- `subsystem`: the qubits of one side, in any order. The other side gives the same value

The same for one split. The mean over all splits does not tell which one entangles: a CX
on qubits 0 and 1 of three has 4/9 for `{0}` and 0 for `{2}`.

### `concurrence_canonical_decomposition(op, options = {})`

- `op`: an `Operator` on 2 to 6 qubits, or to 8 with `QubitLimit::Lift`
- `options`: `CanonicalOptions`

Returns the `ConcurrenceCanonical`, the counterpart of the KAK decomposition on any number
of qubits. Before it is returned, the product is compared with `op`, and
$K^T S K$ with S for both factors. The method is that of Bullock and Brennen
([J. Math. Phys. 45, 2447](https://arxiv.org/abs/quant-ph/0309104)) for an even number of
qubits, and of Bullock, Brennen and O'Leary
([J. Math. Phys. 46, 062104](https://arxiv.org/abs/quant-ph/0402051)) for an odd one.

It takes milliseconds at 6 qubits and about a second at 8.

### `concurrence_spectrum(op, options = {})`

- `op`, `options`: as above

The $2^n$ angles $2\theta_j$ of the diagonal part squared, ascending, in (-π, π] but for
`boundary_atol`. They are the angles of the eigenvalues of $S^\dagger V S V^T$ with
$V = e^{-i\varphi} U$. For an odd n each occurs twice. The tests hold each one to
$64 \cdot 2^n$ ε for a gate that is unitary to rounding.

One-qubit gates of determinant 1 before and after leave the spectrum alone. A global phase
can move the choice among the $2^n$ roots of the determinant, and then the whole spectrum
turns by a multiple of $4\pi/2^n$. To compare two gates, try every such turn:

- the spectra differ at every turn: the gates are not locally equivalent
- the spectra agree at one: on two qubits the gates are locally equivalent. On more they
  need not be

| Gate | Spectrum |
|---|---|
| a local gate, each factor of determinant 1 | 0, each time |
| CX | -π/2 twice, π/2 twice |
| CCZ | -π/4 six times, 3π/4 twice |

### `locally_equivalent(u1, u2, options = {})`

- `u1`, `u2`: two `Operator`s on the same number of qubits, 1 to 4, or to 5 with
  `QubitLimit::Lift`
- `options`: `LuOptions`. `atol` is a distance as `GateLuResult` measures it

Returns the `GateLuResult`: whether `u1` is `u2` with one-qubit gates before and after it and
a global phase, and with which. It is `local_unitary_equivalence` of the two `choi_state`s,
and [state-analysis.md](state-analysis.md) says how that decides and when it answers
`Undecided`. A permutation of the qubits is not tried, so CX on qubits 0 and 1 of three is not
equivalent to CX on 1 and 2.

For two qubits, `weyl_coordinates` decides it as well, and never leaves it open.

### `random_unitary(n_qubits, seed = 0)`

- `n_qubits`: at least 1
- `seed`: the same seed gives the same gate, and 0 draws a random seed

An `Operator` drawn from the Haar measure, under which no gate is preferred over
another. The time grows as $8^n$.

### `random_local_unitary(n_qubits, seed = 0)`

- `n_qubits`: at least 1
- `seed`: as above

An `Operator` with an independent Haar draw on each qubit. It entangles nothing.

Across compilers and math libraries a seed gives the same gate to rounding, not to the
bit.

## Exceptions and preconditions

`InvalidArgument`, before anything is computed:

- an operator on a number of qubits the function does not take, or whose data is not
  $4^n$ entries
- an entry that is NaN or infinite, under every `Validation`. The message names its
  row and column
- a `boundary_atol` or `atol` that is negative, NaN or infinite, or a negative
  `max_parallel_threads` or `starts`
- for `locally_equivalent`, gates on different numbers of qubits
- a result that needs more memory than the cap, or for the random gates than the
  machine has available
- a subsystem that is empty, holds every qubit, or names one twice
- a matrix that is not unitary, under the default options. `operator_schmidt` takes any
  finite matrix

`OutOfRange` for a subsystem that names a qubit the operator does not have.

`Validation::Warn` and `Validation::Ignore` let a matrix that is not unitary through, and
`Repair::Attempt` analyses the nearest unitary instead.

`RuntimeFailure` when what was let through has no answer:

- `kak_decomposition` and `weyl_coordinates`: no decomposition rebuilds the matrix
- `makhlin_invariants`: the determinant is zero, or too small or too large to divide by
- `pauli_transfer_matrix`: the entries are so large that their products could overflow
- `entangling_power` and `locally_equivalent`: the products of the entries overflow
- `concurrence_canonical_decomposition` and `concurrence_spectrum`: no decomposition
  rebuilds the matrix
- `operator_schmidt`: the factorisation failed and could not be repaired, or was not
  allowed to be

## Comparing with other conventions

Zhang et al. ([Phys. Rev. A 67, 042313](https://arxiv.org/abs/quant-ph/0209120)) write the
interaction as $e^{(i/2)(c_1 XX + c_2 YY + c_3 ZZ)}$, with
$\pi - c_2 \ge c_1 \ge c_2 \ge c_3 \ge 0$. The same class is

- $(c_1, c_2, c_3) = (2k_x, 2k_y, -2k_z)$ when $k_z \le 0$
- $(c_1, c_2, c_3) = (\pi - 2k_x, 2k_y, 2k_z)$ when $k_z > 0$

## Example

```cpp
#include "lindblad/circuit.hpp"
#include "lindblad/gate_analysis.hpp"

#include <iostream>

int main() {
    using namespace lindblad;

    // A CX between two random local gates is still a CX up to local gates.
    QuantumCircuit circuit(2);
    circuit.cx(0, 1);
    const Operator cx = Operator::from_circuit(circuit);
    const Operator gate = QuantumInfo::random_local_unitary(2, 1)
                              .compose(cx)
                              .compose(QuantumInfo::random_local_unitary(2, 2));
    const WeylCoordinates k = QuantumInfo::weyl_coordinates(gate);
    std::cout << k.kx << "\n";  // 0.785398, which is pi/4

    // CX takes X on its control (string 1) to XX (string 5).
    const PauliTransferMatrix r = QuantumInfo::pauli_transfer_matrix(cx);
    std::cout << r.data[5 * 16 + 1] << "\n";  // 1

    // CX is a sum of two products of one-qubit operators.
    const OperatorSchmidt d = QuantumInfo::operator_schmidt(cx, {0});
    std::cout << d.s[0] << " " << d.s[1] << "\n";          // 0.707107 0.707107
    std::cout << QuantumInfo::entangling_power(cx) << "\n";  // 0.444444

    // The angles of CCZ, in units of pi.
    QuantumCircuit three(3);
    three.ccz(0, 1, 2);
    const Operator ccz = Operator::from_circuit(three);
    for (const double angle : QuantumInfo::concurrence_spectrum(ccz))
        std::cout << angle / PI << " ";  // -0.25 six times, 0.75 twice
    std::cout << "\n";

    // CX is CZ up to one-qubit gates.
    QuantumCircuit phase(2);
    phase.cz(0, 1);
    const Operator cz = Operator::from_circuit(phase);
    std::cout << to_string(QuantumInfo::locally_equivalent(cx, cz).verdict) << "\n";
    // Equivalent
}
```

## Related pages

- [state-analysis.md](state-analysis.md): the Schmidt decomposition, the three-tangle and the
  standard form of a state, equivalence under one-qubit gates, `SchmidtOptions` and
  `LuOptions`
- [operators.md](operators.md): `Operator`, which these functions take and return
- [linalg.md](linalg.md): singular value, QR and eigenvalue decompositions
- [validation.md](validation.md): `ValidationOptions`
- [transpiler.md](transpiler.md): `ConsolidateBlocks`, which uses the same decomposition
