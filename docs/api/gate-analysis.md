# Gate Analysis

What a gate does, read from its matrix: how entangling a two-qubit gate is and how
to build it from one-qubit gates and an interaction, how a gate on any number of
qubits moves the Pauli strings, and random gates to try things on. The analysis is
computed under strict floating point, and each function states the error it can
carry.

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

The result has the same bits on any number of threads. Set
`max_parallel_threads = 1` when you already call it from threads of your own.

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
- a `boundary_atol` that is negative, NaN or infinite, or a negative
  `max_parallel_threads`
- a result that needs more memory than the cap, or for the random gates than the
  machine has available
- a matrix that is not unitary, under the default options

`Validation::Warn` and `Validation::Ignore` let a matrix that is not unitary through, and
`Repair::Attempt` analyses the nearest unitary instead.

`RuntimeFailure` when what was let through has no answer:

- `kak_decomposition` and `weyl_coordinates`: no decomposition rebuilds the matrix
- `makhlin_invariants`: the determinant is zero, or too small or too large to divide by
- `pauli_transfer_matrix`: the entries are so large that their products could overflow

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
}
```

## Related pages

- [operators.md](operators.md): `Operator`, which these functions take and return
- [linalg.md](linalg.md): singular value, QR and eigenvalue decompositions
- [validation.md](validation.md): `ValidationOptions`
- [transpiler.md](transpiler.md): `ConsolidateBlocks`, which uses the same decomposition
