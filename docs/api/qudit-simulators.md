# Qudit Backend Simulators

This page documents the four simulation backends available for qudit algorithms
in lindblad, together with the noise model that plugs into the density-matrix path.

---

## Overview

All five qudit algorithms (`QuditBernsteinVazirani`, `QuditDeutschJozsa`,
`QuditGrover`, `QuditPhaseEstimation`, `QuditSimon`) accept an optional
`backend` argument of type `QuditBackend` and an optional `noise` pointer of
type `const QuditNoiseModel*`:

```cpp
// Example: run BV with the density-matrix backend and depolarizing noise
QuditNoiseModel model;
model.add_depolarizing(0, d, 0.01);

auto result = QuditBernsteinVazirani::solve(
    secret, d, shots, seed,
    QuditBackend::DENSITY_MATRIX, &model);
```

The four backends are:

| Backend | Class | Description |
|---|---|---|
| `STATEVECTOR` | `QuditStatevector` | Default. Exact dense state vector, exponential memory. |
| `DENSITY_MATRIX` | `QuditDensityMatrix` | Mixed-state ρ, supports noise channels and Lindblad evolution. Memory: d^{2n}. |
| `MPS` | `QuditMPS` | Tensor-train approximation; polynomial memory for low-entanglement states. Truncates bond dimension. |
| `CLIFFORD` | `QuditCliffordSimulator` | Stabilizer tableau; polynomial time and memory. Restricted to prime d and Clifford-simulable algorithms only. |

### Algorithm × backend compatibility

| Algorithm | STATEVECTOR | DENSITY_MATRIX | MPS | CLIFFORD |
|---|---|---|---|---|
| `QuditBernsteinVazirani` | ✓ | ✓ | ✓ | ✓ (prime d) |
| `QuditDeutschJozsa` | ✓ | ✓ | ✓ | ✓ affine oracle, prime d (opaque `f` throws) |
| `QuditGrover` | ✓ | ✓ | ✓ | ✗ throws |
| `QuditPhaseEstimation` | ✓ | ✓ | ✓ | ✗ throws |
| `QuditSimon` | ✓ | ✓ | ✓ | ✓ affine oracle, prime d (opaque `f` throws) |

Noise (`QuditNoiseModel*`) is applied only when `backend == DENSITY_MATRIX`.
Passing a noise pointer with any other backend has no effect.

### Chain options for the algorithms

Every algorithm above builds its own chains on `QuditBackend::MPS`. Its last
argument, `mps_options`, configures them:

```cpp
#include "lindblad/qudit/qudit_backend.hpp"  // namespace lindblad

struct QuditMPSOptions {
    int max_bond_dim = QUDIT_MPS_DEFAULT_BOND_DIM;     // 64
    double max_loss = MPS_LOSS_DEFAULT;                // 0.01
    LossResponse loss_response = LossResponse::Warn;   // Throw, Warn or Ignore
};
```

- `max_bond_dim`: the most singular values a bond keeps. A state that needs more
  is truncated. `QuditSimon` needs one bond per distinct value of `f` between its
  two registers, $d^n / |H|$ for a hidden subgroup $H$, so an injective `f` on 7
  qubits needs 128 and the default cap keeps half of its state
- `max_loss`: the estimated share of the state a chain may discard, in $[0, 1]$.
  The named values are those of the qubit layer's
  [Loss Limit](simulators.md#loss-limit)
- `loss_response`: what happens past it. `Warn` emits one warning for the call,
  after its last chain and naming its largest loss. `Throw` stops the call with
  `RuntimeFailure` at the chain operation that passed the limit

Every algorithm's `Result` carries `loss`, the largest loss of any chain the call
evolved, whatever the response. The other backends discard nothing: the options
are checked there and otherwise have no effect, and `loss` is 0. A bond cap below
1 or a `max_loss` outside $[0, 1]$ throws `InvalidArgument` on every backend.

> **Warning:** under `LossResponse::Ignore` the answer can be wrong, a wrong
> period from `QuditSimon` for example, with no exception and no warning. The
> only trace is `Result::loss`, so read it before you trust the answer.

```cpp
// Refuse an approximate answer, with room for the bonds this f needs.
QuditMPSOptions chain;
chain.max_bond_dim = 128;
chain.loss_response = LossResponse::Throw;
auto result = QuditSimon::solve(
    7, 2, f, 3, seed, QuditBackend::MPS, nullptr, chain);
```

---

## `QuditBackend` enum

```cpp
#include "lindblad/qudit/qudit_backend.hpp"

enum class QuditBackend {
    STATEVECTOR,      // default
    DENSITY_MATRIX,
    MPS,
    CLIFFORD,
};
```

---

## `QuditNoiseModel`

```cpp
#include "lindblad/qudit/qudit_noise_model.hpp"
```

Collects per-qudit noise specifications. Used exclusively by the
`DENSITY_MATRIX` backend via `QuditDensityMatrix::apply_noise`.

### Factory methods (static)

| Method | Kraus ops | Description |
|---|---|---|
| `depolarizing_channel(d, p)` | d² | K₀ = √(1−p)·I; K_{a,b} = √(p/(d²−1))·X^a Z^b for (a,b)≠(0,0). |
| `amplitude_damping_channel(d, γ)` | d | K₀ = diag(√(1−k·γ)); K_j[j−1,j] = √(j·γ). Requires (d−1)·γ ≤ 1. |
| `phase_damping_channel(d, p)` | d+1 | K₀ = √(1−p)·I; K_j = √p·\|j⟩⟨j\|. |
| `amplitude_damping_lindblad(d, γ)` | — | Single `QuditLindbladOp`: L[j−1,j] = √(j·γ), rate = 1. |
| `dephasing_lindblad(d, γ)` | — | d−1 `QuditLindbladOp`s: L_k[j,j] = √γ·ω^{kj}, rate = 1. |

### Convenience methods

```cpp
void add_depolarizing(int q, int d, double p);
void add_amplitude_damping(int q, int d, double gamma);
void add_phase_damping(int q, int d, double p);
void add_lindblad_op(int q, std::vector<Complex128> L, double rate);
```

Each method registers noise for qudit index `q`. Multiple calls for the same
qudit accumulate.

### Data members

```cpp
std::map<int, QuditQuditNoise> per_qudit;  // qudit index → noise spec
```

`QuditQuditNoise` holds a `QuditKrausChannel` (list of Kraus operators) and a
`std::vector<QuditLindbladOp>` (Lindblad jump operators with rates).

---

## `QuditDensityMatrix`

```cpp
#include "lindblad/qudit/qudit_density_matrix.hpp"
```

Density operator ρ for n qudits each of dimension d. Stored as a flat
`dim×dim` row-major complex matrix: `rho[i*dim + j] = ⟨i|ρ|j⟩`.

### Constructors

```cpp
QuditDensityMatrix(int n_qudits, int d);          // ρ = |0…0⟩⟨0…0|
explicit QuditDensityMatrix(const QuditStatevector& sv);  // ρ = |ψ⟩⟨ψ|
```

### Public fields

| Field | Type | Description |
|---|---|---|
| `n_qudits` | `int` | number of qudits |
| `d` | `int` | local dimension |
| `dim` | `size_t` | d^n_qudits |
| `dim_sq` | `size_t` | dim² |
| `rho` | `std::vector<Complex128>` | length dim², row-major |

### Invariant maintenance

| Method | Description |
|---|---|
| `initialize()` | Reset ρ to \|0…0⟩⟨0…0\| |
| `symmetrize()` | Enforce Hermiticity: ρ ← (ρ + ρ†)/2 |
| `normalize()` | Rescale so Tr(ρ) = 1. Throws when there is no trace to divide out |
| `trace()` | Returns Tr(ρ) |
| `purity()` | Returns Tr(ρ²) ∈ (0, 1] |
| `is_normalized(atol)` | Predicate: is Tr(ρ) within `atol` of 1? Does not repair or throw |
| `check_normalized(validation)` | Apply a validation policy; `Repair::Attempt` renormalizes in place |

`normalize()` refuses rather than returning quietly. The two cases it rejects,
a zero trace and a non-finite one, are exactly those where dividing by the trace
produces garbage instead of a density matrix, and returning the matrix unchanged
would tell a caller who asked for normalization nothing at all.

### Unitary evolution

```cpp
void apply_1qudit(int q, const std::vector<Complex128>& U);
void apply_2qudit(int q0, int q1, const std::vector<Complex128>& U);
```

`U` is a d×d (or d²×d²) row-major unitary. Applies ρ → U_q ρ U_q†.
The indexing convention for `apply_2qudit` matches `QuditStatevector::apply_2qudit`:
row `r = new_q0·d + new_q1`, column `c = old_q0·d + old_q1`.

### Noise channels

```cpp
void apply_kraus_1qudit(int q,
    const std::vector<std::vector<Complex128>>& K_ops);   // ρ → Σ_k K_k ρ K_k†
void apply_kraus_2qudit(int q0, int q1,
    const std::vector<std::vector<Complex128>>& K_ops);
void apply_lindblad_step(int q,
    const std::vector<QuditLindbladOp>& ops, double dt);  // first-order Euler
void apply_noise(const QuditNoiseModel& model, double dt = 0.0);  // all per-qudit noise
```

`apply_noise` always applies Kraus channels; it additionally applies Lindblad
steps if `dt > 0`.

### Oracle operations

```cpp
void apply_phase_oracle(
    const std::function<Complex128(const std::vector<int>&)>& phase_fn);

void apply_function_oracle(
    int n_query, int n_output,
    const std::function<std::vector<int>(const std::vector<int>&)>& f);
```

`apply_phase_oracle` multiplies `rho[i][j]` by `phase_fn(digits(i)) * conj(phase_fn(digits(j)))`.

`apply_function_oracle` implements `|x⟩|y⟩ → |x⟩|(y + f(x)) mod d⟩`. Query
qudits are `[0, n_query)`; output qudits are `[n_query, n_query+n_output)`.
The function `f` maps the digit vector of the query register to the digit vector
of the addend.

### Measurement and partial trace

```cpp
std::vector<int> measure(uint64_t seed = 0);
QuditDensityMatrix partial_trace(const std::vector<int>& keep_qudits) const;
```

`measure` samples from the diagonal probabilities divided by their own total,
collapses ρ to the post-measurement pure state, and returns per-qudit digits.
Negative diagonal entries (a ρ that is not positive) count as zero. A ρ with no
trace, zero, negative or non-finite, throws `std::runtime_error` before
anything is drawn; the trace is judged on the raw diagonal, so a NaN is not
hidden by the clamp.

`partial_trace` traces out all qudits not in `keep_qudits`. Throws
`std::invalid_argument` if `keep_qudits` is empty.

---

## `QuditMPS`

```cpp
#include "lindblad/qudit/qudit_mps.hpp"  // QuditMPS, MPSSiteTensor; namespace lindblad
```

Matrix Product State representation. Each site tensor `A_q` has shape
`(d, χ_L, χ_R)` with data layout `data[σ·χ_L·χ_R + aL·χ_R + aR]`. Bond
dimension is truncated after each two-site gate by SVD to `max_bond_dim`,
discarding the smallest singular values while the discarded weight
$\sum \sigma^2$ stays within `svd_cutoff` of the total. Same rule and same
meaning as `MPSState::cutoff` in the qubit layer.

The chain keeps the qubit layer's canonical-form invariant: an open span of
sites outside which every site is orthonormal, an orthogonality centre moved by
exact QR and LQ steps, and a `canonical_form` policy deciding which splits move
the centre onto their block first. The rank bound the `Auto` policy reads is
$\min(d\chi_L, d\chi_R)$. The full description is under Canonical Form in the
[simulators reference](simulators.md#canonical-form).

### Constructors

```cpp
QuditMPS(int n_qudits, int d, int max_bond_dim = QUDIT_MPS_DEFAULT_BOND_DIM,  // 64
         double svd_cutoff = MPS_DEFAULT_CUTOFF);   // |0…0⟩, centre on site 0
explicit QuditMPS(const QuditStatevector& sv,
                  int max_bond_dim = QUDIT_MPS_DEFAULT_BOND_DIM,
                  double svd_cutoff = MPS_DEFAULT_CUTOFF,
                  double max_loss = MPS_LOSS_DEFAULT,
                  LossResponse loss_response = LossResponse::Warn);
```

The statevector constructor performs a sequential left-to-right SVD
decomposition, building an exact MPS representation (up to the truncation
parameters). It leaves every site but the last left-orthonormal, so the centre
ends on the last site, and its splits count towards the new object's SVD
counters and fidelity figures. They can truncate, so this constructor takes the
loss limit as arguments and keeps it in the fields below. `MPS_DEFAULT_CUTOFF`
(`1e-16`) and `QUDIT_MPS_DEFAULT_BOND_DIM` are declared in `lindblad/types.hpp`.

### Public fields

- `n_qudits` (`int`): number of sites
- `d` (`int`): local dimension
- `max_bond_dim` (`int`): maximum retained singular values per bond
- `svd_cutoff` (`double`): maximum fraction of total weight a split may
  discard; default `MPS_DEFAULT_CUTOFF`
- `svd_method` (`SVDMethod`, default `BDC`, autonne's divide and conquer): the
  bond-split kernel. `Jacobi` (autonne), `EigenBDC` and `EigenJacobi` are
  selectable; either Jacobi emits a one-time note that it is the slower
  algorithm, and `EigenBDC` one that it is in force. Same meaning as the qubit `MPSState::svd_method`; declared in
  `lindblad/types.hpp`
- `svd_rejection` (`SvdRejection`, default `Fix`), `svd_accept_gram` (`bool`,
  default `false`) and `svd_report` (`SvdReport`, default `Warn`): what a
  factorisation the verify rung rejects gets (repaired down the ladder,
  autonne `Jacobi` and then the Gram route when it is accepted; the end of the
  run; or used as it is, unverified), and whether a fix is reported. `Ignore`
  reports nothing, and the state can be wrong: only `ignored_rejection_count()`
  and the empty fidelity figures tell. Same meaning as the qubit `MPSState`'s fields of the same names;
  the enums are declared in `lindblad/types.hpp`. Each non-default setting
  except `Ignore` emits a one-time note for the qudit layer
- `canonical_form` (`CanonicalForm`, default `Always`): every bond split moves
  the orthogonality centre onto its block first. `Auto` moves it only when the
  bond cap can bind or the cutoff is above `MPS_DEFAULT_CUTOFF`, which skips QR
  steps but can keep wider bonds than the state needs. Same meaning as the qubit
  `MPSState::canonical_form`; declared in `lindblad/types.hpp`
- `unchecked_gates` (`UncheckedGates`, default `Track`): whether a gate applied
  under `Ignore` with `Repair::None` is measured for the chain's own records
  anyway. A gate that is not unitary widens the open span over its site (when
  `apply_1qudit` acts outside it) and empties the fidelity figures; the matrix
  is applied as given either way. `AssumeUnitary` measures nothing. Same
  meaning as the qubit `MPSState::unchecked_gates`, described under
  [Unchecked Gates](simulators.md#unchecked-gates); declared in
  `lindblad/types.hpp`
- `max_loss` (`double`, default `MPS_LOSS_DEFAULT`, 0.01) and `loss_response`
  (`LossResponse`, default `Warn`): how much of the state truncation may discard,
  and what happens past it. See [Loss limit](#loss-limit) below

### Chain access and canonical form

```cpp
const std::vector<MPSSiteTensor>& tensors() const;   // read-only
void set_tensors(std::vector<MPSSiteTensor> sites);
std::pair<int, int> open_span() const;
void canonicalize(int site);
```

The site tensors are private, because every operation relies on the open span
and a direct write would falsify it. `set_tensors` validates before replacing
anything: the count must equal `n_qudits`, every site must have physical
dimension `d`, every bond must be at least 1 with the two outer ones exactly 1,
neighbouring bonds must agree, each data array must hold `d * chi_L * chi_R`
entries, and every entry must be finite. It throws `std::invalid_argument`
naming the first violation and leaves the state as it was. Afterwards the open
span is the whole chain and the fidelity figures read exact; the SVD counters
and `truncation_error()` are untouched.

`open_span()` returns `{lo, hi}`: every site left of `lo` is left-orthonormal,
every site right of `hi` right-orthonormal, and `{c, c}` is mixed canonical form
centred on `c`. `canonicalize(site)` moves the centre there by QR and LQ steps,
a gauge change that leaves the state, the counters and the fidelity figures as
they were. Throws `std::out_of_range` for a site outside the chain.

### Gate and oracle API

```cpp
void apply_1qudit(int q, const std::vector<Complex128>& U);
void apply_2qudit_adjacent(int q, const std::vector<Complex128>& U);  // acts on (q, q+1)
void apply_2qudit(int q0, int q1, const std::vector<Complex128>& U);  // any q0 ≠ q1
```

Both two-qudit calls follow the project LSB-first convention: the first qudit
(`q`, or `q0`) is the least significant digit of `U`'s index, so the row is
`out_{q+1}*d + out_q` for the adjacent form, as in `QuditStatevector::apply_2qudit`.

Non-adjacent two-qudit gates (`apply_2qudit`) are handled via a SWAP chain:
the sites are brought adjacent, the gate is applied, and the SWAPs are reversed.
Each split sends its singular values toward the next block, so when splits move
the centre it is already in place at each step. `apply_1qudit` leaves the open
span as it is when its matrix is unitary, since a unitary on the physical index
preserves both orthonormalities; a matrix that is not unitary widens the span
over a site outside it (see `unchecked_gates` above).

```cpp
void apply_phase_oracle(
    const std::function<Complex128(const std::vector<int>&)>& phase_fn);
void apply_function_oracle(int n_query, int n_output,
    const std::function<int(int)>& f);
```

Both oracles fall back to an exact dense statevector (via `to_statevector()`)
and reconstruct the MPS with this object's own settings (kernel, rescue choice,
canonical-form policy, bond cap and cutoff). The reconstruction's splits count
like any other, towards the SVD counters, `truncation_error()` and the fidelity
figures, and the centre ends on the last site. Use for small systems only; not
efficient for large n.

The `apply_function_oracle` `f` maps the flat index of the query register to
the flat addend for the output register (both as integers, not digit vectors).

### Measurement, norm, and canonicalisation

```cpp
std::vector<int> measure(uint64_t seed = 0);          // sample, no collapse
int measure_qudit(int q, std::mt19937_64& rng);       // measure one qudit, collapse
double norm_sq() const;
void normalize();
bool is_normalized(double atol = DEFAULT_PHYSICAL_ATOL) const;
void check_normalized(ValidationOptions validation = {});
void left_canonicalize();
void right_canonicalize();
```

`norm_sq()` is a transfer-matrix contraction over the open span only, since the
sites outside it contract to the identity: at a single-site centre it is that
site's squared Frobenius norm, and with the span open over the whole chain
`O(n · χ³)`. There is no flat amplitude array to sweep. `normalize()` rescales
the first site of the open span, which is exact because the norm is
multilinear in the tensors, and throws when there is no norm to divide out
rather than returning the state unchanged.

`is_normalized` answers without repairing or throwing. `check_normalized`
applies a policy, with `Repair::Attempt` renormalizing in place. Under `Ignore`
with `Repair::None` neither the contraction nor anything else runs, which
matters more here than on the dense classes because the measurement is the most
expensive of any state type in the library.

`measure(seed)` samples one outcome without collapsing the state and returns a
length-`n_qudits` vector of digits. It moves the centre to qudit 0, where every
other site is right-orthonormal, then draws the digits left to right carrying a
vector on the bond: `O(n · d · χ²)`, memory bounded by the bond dimension, and
the state and the fidelity figures unchanged. Each digit is drawn from its
marginals divided by their sum, the chain's own normalised distribution, and a
digit of weight zero is never drawn. A chain with no norm throws
`std::runtime_error` before the first draw. `seed == 0` draws a seed from
`std::random_device`. The phase/function oracles still use the dense
`to_statevector()` fallback (a separate, documented limitation).

`measure_qudit(q, rng)` measures one qudit and collapses the chain onto the
outcome, returned as a digit in `[0, d)`. The centre moves to the qudit first,
so the marginals are the squared norms of its site's `d` physical slices, and
the collapse zeroes the other slices and divides the chosen one by the square
root of its marginal, leaving unit norm with `open_span()` at `{q, q}`. The
draw is from the chain's own normalised distribution, as in `measure`. A chain
with no norm throws `std::runtime_error` before anything is drawn; otherwise
exactly one uniform is drawn from `rng`. The fidelity figures become empty.

`left_canonicalize()` moves the centre to site 0 and then sweeps right by
truncated SVD: each site becomes the left-orthonormal `U` and `S V†` is absorbed
into its right neighbour, so the centre ends on the last site. Because the sweep
starts from site 0, every split in it is taken in canonical gauge and truncates
on the state's Schmidt coefficients. Each split counts like any other, towards
the SVD counters, `truncation_error()` and the fidelity figures.
`right_canonicalize()` is the mirror image, from the last site to site 0.

### Loss limit

The loss of a chain is the estimated share of the state its splits have
discarded, the figure the qubit layer limits (see
[Loss Limit](simulators.md#loss-limit)). Read it with `discarded_share()`: 0 on a
new chain and after `set_tensors`, and still defined after a collapse, where
`fidelity_estimate()` is empty.

A chain is driven operation by operation and has no end of a run, so the loss is
compared with `max_loss` after every operation that splits a bond:
`apply_2qudit_adjacent`, `apply_2qudit`, both oracles, both canonicalisation
sweeps, and construction from a statevector. A loss equal to the limit is
accepted.

- `LossResponse::Throw` raises `RuntimeFailure` naming the operation. The
  operation has completed, so the chain holds the truncated state, and every later
  operation that splits throws too
- `LossResponse::Warn` (default) emits one warning per chain, at the operation
  that first passed the limit. The loss can grow afterwards, and
  `discarded_share()` follows it. A chain that later passes a raised limit warns
  again, and `set_tensors` starts afresh. Chains with the same loss produce the
  same message, which is collapsed into a repeat count like any other warning
- `LossResponse::Ignore` says nothing, however much was discarded

> **Warning:** under `LossResponse::Ignore` samples and amplitudes can be far from
> the exact ones with no exception and no warning. The only trace is
> `discarded_share()`, so read it before you trust the chain.

A `max_loss` outside $[0, 1]$, NaN included, is refused with `InvalidArgument` by
the same operations, before the chain changes.

### Fidelity and ladder observability

```cpp
double discarded_share() const;
std::optional<double> fidelity_estimate() const;
std::optional<double> fidelity_lower_bound() const;
double truncation_error() const;
std::size_t svd_call_count() const;
std::size_t jacobi_rescue_count() const;
std::size_t gram_fallback_count() const;
std::size_t ignored_rejection_count() const;
double floor_rejected_weight() const;
std::uint64_t svd_time_ns() const;
double max_verify_residual_excess() const;
```

The same figures the qubit `MPSState` exposes, with the same meanings (see
Fidelity Figures and the truncation text in the
[simulators reference](simulators.md#fidelity-figures)): how close the chain is
to the state an untruncated evolution would hold, as an estimate that is not a
bound and a rigorous lower bound, both empty after any collapse and after an
unverified factorisation is used; the truncation total; splits performed, how
many were rescued on each rung, how many were used unverified, the Gram route's
floor-rejected weight, nanoseconds spent in the whole ladder
over those splits, and the worst factorisation error the verify rung accepted.
`svd_time_ns()` brackets the ladder the way the qubit layer does, so the two
layers' figures can be read against each other. A rescue warning needs no
action from a caller; the [simulators reference](simulators.md) says why. Identical rescue
warnings collapse into a repeat count delivered at `flush_warnings()`, which
nothing in the qudit layer calls on the caller's behalf, so
`jacobi_rescue_count()` is the number of rescues rather than the number of
warning lines.

### `MPSSiteTensor`

```cpp
struct MPSSiteTensor {
    int d, chi_L, chi_R;
    std::vector<Complex128> data;  // [sigma * chi_L * chi_R + aL * chi_R + aR]

    Complex128& at(int sigma, int aL, int aR);
    Eigen::MatrixXcd as_left_matrix() const;   // shape (d*chi_L, chi_R)
    Eigen::MatrixXcd as_right_matrix() const;  // shape (chi_L, d*chi_R)
    static MPSSiteTensor from_left_matrix(const Eigen::MatrixXcd&, int d, int chi_L);
    static MPSSiteTensor from_right_matrix(const Eigen::MatrixXcd&, int d, int chi_R);
};
```

---

## `QuditCliffordSimulator`

```cpp
#include "lindblad/qudit/qudit_clifford.hpp"
```

Heisenberg-picture stabilizer tableau for prime d. Runs in polynomial time and
memory. **d must be prime**; the constructor throws `std::invalid_argument`
otherwise.

### Tableau representation

2n rows (n destabilizers [0, n) + n stabilizers [n, 2n)). Each row encodes:

```text
τ^{phase[r]} · ∏_q X_q^{xbits[r][q]} · Z_q^{zbits[r][q]}
```

where `τ = exp(iπ(d+1)/d)`, `ω = τ² = exp(2πi/d)`.

Initial state `|0…0⟩`:
- Destabilizer j (row j): `X_j` — `xbits[j][j] = 1`, others 0.
- Stabilizer j (row n+j): `Z_j` — `zbits[n+j][j] = 1`, others 0.
- All phases = 0.

### Constructor

```cpp
QuditCliffordSimulator(int n_qudits, int d);
```

Throws `std::invalid_argument` if `d` is not prime.

### Public fields

```cpp
int n_qudits, d;
std::vector<std::vector<int>> xbits;  // [row][qudit], mod d
std::vector<std::vector<int>> zbits;  // [row][qudit], mod d
std::vector<int> phase;               // [row], mod 2d
```

### Gate API

All gates update the tableau in-place (Heisenberg picture).

| Method | Gate | Conjugation rule |
|---|---|---|
| `apply_X(q, m=1)` | X^m | phase -= 2m·z_q |
| `apply_Z(q, m=1)` | Z^m | phase += 2m·x_q |
| `apply_H(q)` | QFT | x_q ← −z_q mod d; z_q ← x_q; phase −= 2·old_x_q·old_z_q |
| `apply_P(q)` | Phase | d=2: z_q += x_q; phase += x_q.  odd prime d: z_q += x_q; phase += x_q(x_q−1) |
| `apply_CSUM(c, t)` | SUM gate | x_t += x_c; z_c -= z_t; phase -= 2·x_c·z_t (before update) |
| `apply_CSUM_dag(c, t)` | SUM† | x_t -= x_c; z_c += z_t; phase += 2·x_c·z_t (before update) |

All arithmetic is mod d (bits) or mod 2d (phase).

H⁴ = I in the qudit Clifford group, so H† = H³.

### Measurement

```cpp
int measure_qudit(int q, uint64_t seed = 0);   // one qudit; collapses tableau
std::vector<int> measure(uint64_t seed = 0);   // all n qudits
```

Returns outcomes in `{0, …, d−1}`. When the outcome is **indeterminate**
(qudit q anti-commutes with some stabilizer), a uniformly random outcome is
chosen and the tableau is updated to the post-measurement state. When
**determined**, the implementation solves a linear system over Z_d to find the
stabilizer combination equal to Z_q, then reads the outcome from that
combination's phase via `phase + 2·m·k ≡ 0 (mod 2d)`. The tableau is
collapsed to the post-measurement state in both cases.

### Utilities

```cpp
static bool is_prime(int d);
int symplectic_product(int row_a, int row_b) const;
void row_multiply(int r, int s);  // G_r ← G_r · G_s
```

---

## Algorithmic restrictions

### CLIFFORD backend limitations

Only algorithms that can be expressed entirely in terms of Clifford gates support
the `CLIFFORD` backend:

- **`QuditBernsteinVazirani`**: fully Clifford for prime d. Each CADD(s_i) is
  implemented as `apply_CSUM` repeated s_i times.
- **`QuditDeutschJozsa`** and **`QuditSimon`**: support `CLIFFORD` (prime d) only
  through the structured `QuditAffineOracle` overload, which lowers `f(x) = A·x + b`
  to `X^b` + `apply_CSUM` powers on the tableau. The opaque `std::function` overload
  throws `std::invalid_argument` for `CLIFFORD` (a black-box function has no Clifford
  decomposition), rather than silently substituting another backend.
- **`QuditGrover`**, **`QuditPhaseEstimation`**: throw `std::invalid_argument`
  when called with `QuditBackend::CLIFFORD`.

### Noise is ignored outside DENSITY_MATRIX

Passing a non-null `noise` pointer to an algorithm with `backend != DENSITY_MATRIX`
is silently ignored. The noise model has no effect on statevector, MPS, or
Clifford simulations.

### MPS oracle fallback

The MPS backend implements `apply_phase_oracle` and `apply_function_oracle` via
a dense statevector round-trip. The oracle is applied exactly, at O(d^n) memory
and time, and the chain rebuilt from it is truncated to the bond cap like any
other, so its loss counts towards the [loss limit](#loss-limit).
For oracles on large systems use the STATEVECTOR or DENSITY_MATRIX backends instead.

### Operand validation

The qudit apply-primitives across all four backends (`QuditStatevector`,
`QuditDensityMatrix`, `QuditMPS`, `QuditCliffordSimulator`) fail loud on a
malformed operand before touching memory. A qudit index outside
`[0, n_qudits)` throws `std::out_of_range`; a structural violation (the two
operands of a two-qudit gate not distinct, or a gate/Kraus matrix that is not
`d^k × d^k`) throws `std::invalid_argument`. Messages carry the primitive name
and the offending value, matching the qubit-layer contract.

### Physical validity

The qudit layer mirrors the qubit layer here too. Every apply-primitive taking
a caller-supplied matrix checks that it is unitary, and the two
`QuditDensityMatrix` Kraus entry points check trace preservation, each under a
trailing `ValidationOptions` defaulting to `Throw` at `1e-12`. The qudit
backends have no circuit-level pre-flight, so the primitive call is where the
check happens. See [validation.md](validation.md).

---

## Usage examples

### Density-matrix BV with depolarizing noise

```cpp
#include "lindblad/algorithms.hpp"
#include "lindblad/qudit/qudit_noise_model.hpp"
#include "lindblad/qudit/qudit_backend.hpp"

using namespace lindblad;
using namespace lindblad::algorithms;

QuditNoiseModel model;
model.add_depolarizing(0, 3, 0.02);
model.add_depolarizing(1, 3, 0.02);

std::vector<int> secret{2, 1, 0};
auto result = QuditBernsteinVazirani::solve(
    secret, 3, 10, 42,
    QuditBackend::DENSITY_MATRIX, &model);
// result.recovered ≈ {2, 1, 0}  (with high probability at low noise)
```

### MPS QPE

```cpp
#include "lindblad/algorithms.hpp"
#include "lindblad/qudit/qudit_backend.hpp"
#include "lindblad/qudit/qudit_gates.hpp"

using namespace lindblad;
using namespace lindblad::algorithms;

// Shift gate X in d=3; eigenvalue for k=1 is exp(2πi/3)
auto U   = qudit_gates::shift_matrix(3, 1);
auto psi = /* normalised eigenstate for k=1 */;

auto r = QuditPhaseEstimation::estimate(
    3, 3, U, psi, 42, QuditBackend::MPS);
// r.phase_estimate ≈ 1/3
```

### Clifford BV (prime d only)

```cpp
std::vector<int> secret{1, 2, 0, 1};
auto r = QuditBernsteinVazirani::solve(
    secret, 3, 1, 42, QuditBackend::CLIFFORD);
// r.recovered == {1, 2, 0, 1}  (exact, single shot)
```

---

## Related Algorithm Pages

Each qudit algorithm page documents how to pass `backend` and `noise` to that algorithm's `solve()` or `search()` method, backend-specific behaviour, and worked examples:

- [Qudit Bernstein-Vazirani](../algorithms/bernstein-vazirani.md#quditbernsteinvazirani)
- [Qudit Deutsch-Jozsa](../algorithms/deutsch-jozsa.md#quditdeutschjozsa)
- [Qudit Grover](../algorithms/grover.md#quditgrover)
- [Qudit Phase Estimation](../algorithms/qpe.md#quditphaseestimation)
- [Qudit Simon's Algorithm](../algorithms/simon.md#quditsimonsalgorithm)
- [tests/test_qudit_simulators.cpp](../../tests/test_qudit_simulators.cpp) — full coverage for all four backends and `QuditNoiseModel`
