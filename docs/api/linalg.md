# Matrix Decompositions

Singular value, QR and Hermitian eigenvalue decompositions of a dense matrix you
supply, real or complex. They run on the same kernels as the matrix product state
simulators, and each one states the error it can carry.

## Header

```cpp
#include "lindblad/linalg.hpp"
```

## Namespace

`lindblad::linalg`

## Layout

Every matrix is a `std::vector` in row-major order, input and output: entry
(i, j) of an r x c matrix is element `i * c + j`. `Operator::data` has the same
layout, so it can be passed as it is.

Each function takes `std::vector<Complex128>` or `std::vector<double>`. A real
matrix gives real factors, in the `Real` result types.

## Result types

In all of them, `k` is min(rows, cols).

### `Svd` and `RealSvd`

With $A = U \, \mathrm{diag}(S) \, V^\dagger$:

- `U`: rows x k, orthonormal columns
- `S`: k singular values, descending, none negative
- `V`: cols x k, orthonormal columns. This is $V$ itself, not $V^\dagger$, which
  is what NumPy returns
- `k`
- `method`: the `SVDMethod` that produced the factors: the one you asked for, or
  `Jacobi` after a repair
- `verified`: false only under `SvdRejection::Ignore`, for factors that failed the
  check

### `Qr` and `RealQr`

With $A = Q R$:

- `Q`: rows x k, orthonormal columns
- `R`: k x cols, exactly zero below the diagonal. The diagonal can be negative or
  zero
- `k`

### `Eigh` and `RealEigh`

With $A = W \, \mathrm{diag}(\lambda) \, W^\dagger$:

- `values`: n eigenvalues, ascending
- `vectors`: $W$, n x n. Column i belongs to `values[i]`

## Options

### `SvdOptions`

What a factorisation that fails its check gets. The names, defaults and meaning are
those of the MPS simulators (see [simulators.md](simulators.md)).

- `svd_rejection` (default `SvdRejection::Fix`):
  - `Fix` retries with autonne's `Jacobi` and checks the result. It throws
    `RuntimeFailure` when that fails too, or when `Jacobi` was the method that
    failed. The simulators' last resort, the Gram route, is not offered here,
    because it loses small singular values
  - `Throw` throws `RuntimeFailure` at the first failure
  - `Ignore` returns the factors as they are, with `verified` false. A method that
    produced nothing leaves nothing to return, so that case continues as `Fix` does,
    without a report
- `svd_report` (default `SvdReport::Warn`): whether a repair under `Fix` is reported
  on the warning channel. `Silent` does not report it, and `method` still tells

> **Warning:** `SvdRejection::Ignore` reports nothing, whatever `svd_report` says.
> The factors can fail to rebuild the matrix or not be orthonormal, and only
> `verified` tells.

## Methods

### `svd(a, rows, cols, method = SVDMethod::BDC, options = {})`

- `a`: rows x cols entries
- `rows`, `cols`: the shape, each at least 1
- `method`: the `SVDMethod`. The default is that of the simulators
- `options`: see `SvdOptions`

Every result is checked before it is returned: the factors are finite and rebuild
`a` to within 64 N ε times its Frobenius norm. The check adds about a fifth to the
time of `BDC`.

The methods differ in what they get right:

| Method | Error of a singular value | Stated by |
|---|---|---|
| `Jacobi` | relative, for a well-conditioned matrix with scaled rows or columns | autonne |
| `BDC` | 64 N ε times the largest value | autonne |
| `EigenJacobi` | 64 N ε times the largest value | Lindblad's tests |
| `EigenBDC` | 64 N ε times the largest value | Lindblad's tests |

N is max(rows, cols) and ε is 2^-52. A bound that is stated by autonne is a
promise of that library. A bound that is stated by the tests is what the tests
hold the method to, on random matrices up to 64 x 64 and on known spectra. It is
evidence and not a proof.

Choose `Jacobi` when small singular values matter: on a spectrum from 1 to 1e-30
it returns each one correctly, while under the other bounds everything below
about 1e-14 can be noise. `BDC` is the choice for a large matrix where they do not.

`EigenBDC` can fail the check on a matrix with many equal or zero singular values. It
did on 2 of 1060 such matrices, and the other three on none.

`Jacobi`, `EigenJacobi` and `EigenBDC` are each noted on the warning channel when
chosen, once per process, as are options other than the defaults. The two Jacobi
methods share one note.

For all four, the factors rebuild `a` to within 64 N ε times its Frobenius norm,
and the columns of `U` and of `V` are orthonormal to 64 N ε.

### `qr(a, rows, cols)`

- `a`: rows x cols entries
- `rows`, `cols`: the shape, each at least 1

Householder QR without pivoting. The tests hold it to the same two bounds, the
rebuilt matrix and the orthonormality of `Q`, for entries of any size a `double` holds.

### `eigh(a, n, validation = {})`

- `a`: n x n entries of a Hermitian matrix, or of a symmetric one if real
- `n`: at least 1
- `validation`: what happens when max |A - A†| is above `validation.atol`

The tolerance is absolute, 1e-12 by default. A matrix with large entries that was
computed as Hermitian can miss it by rounding alone, and needs a larger one.

Under `Validation::Warn` and `Validation::Ignore` the lower triangle and the real
part of the diagonal are used, and the upper triangle is not read. There is no
repair for this property, so `Repair::Attempt` throws for a matrix that fails.
See [validation.md](validation.md).

The tests hold every eigenvalue to 64 n ε times the Frobenius norm of `a`, and the
rebuilt matrix and the eigenvectors to the same bounds as above. The error is
absolute, so an eigenvalue far below the largest may have no correct digit.

## Exceptions and preconditions

`InvalidArgument`, before anything is computed:

- a shape below 1 x 1
- data whose size is not the product of the shape
- an entry that is NaN or infinite, under every `Validation`. The message names
  its row and column
- in `eigh`, a matrix that is not Hermitian, under the default options

`RuntimeFailure` if no permitted SVD method passes its check, if `eigh` does not
converge, or if an entry of `R` would be too large
for a `double`.

## Things to know

- The last digits of a result can differ between builds for the methods that run on
  Eigen: `EigenBDC`, `EigenJacobi`, `qr` and `eigh`. They use fused multiply-add
  where the processor has it, and can share code with parts of the library compiled
  with fast-math. For `EigenBDC` on a complex matrix they can also depend on what else
  the program links. `BDC` and `Jacobi` are compiled strictly and share nothing.
- The vectors of a repeated singular value or eigenvalue are one orthonormal
  basis among many. Two methods return different ones, and both are right.
- The sign or phase of each vector is not normalised.

## Example

```cpp
#include "lindblad/linalg.hpp"
#include "lindblad/operators.hpp"

#include <iostream>

int main() {
    using namespace lindblad;

    // A real 2 x 3 matrix, row by row.
    const std::vector<double> a = {3, 1, 1, -1, 3, 1};
    const linalg::RealSvd f = linalg::svd(a, 2, 3);
    std::cout << f.S[0] << " " << f.S[1] << "\n";  // 3.4641 3.16228

    // The spectrum of Z on qubit 0 plus X on qubit 1.
    const SparsePauliOp h = SparsePauliOp::from_list({{"ZI", {1, 0}}, {"IX", {1, 0}}});
    const linalg::Eigh e = linalg::eigh(Operator::from_pauli(h).data, 4);
    for (double v : e.values) std::cout << v << " ";  // -2 0 0 2
    std::cout << "\n";
}
```

## Related pages

- [operators.md](operators.md): `Operator`, whose `data` these functions take
- [validation.md](validation.md): `ValidationOptions`
- [simulators.md](simulators.md): `SVDMethod` in the matrix product state simulator
