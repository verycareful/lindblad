// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

#include "lindblad/types.hpp"
#include "lindblad/validation.hpp"

#include <vector>

// =============================================================================
// linalg - dense matrix decompositions
// =============================================================================
// Singular value, QR and Hermitian eigenvalue decompositions of a caller's own
// matrix, real or complex, on the kernels the simulators use.
//
// The autonne kernels (SVDMethod::BDC and Jacobi) are compiled under strict
// floating point with no contraction. The Eigen ones (EigenBDC, EigenJacobi, qr and
// eigh) are compiled strict too, but use fused multiply-add where the processor has
// it, and the linker may take part of them from code compiled with fast-math. Their
// last digits can therefore differ between builds, and for EigenBDC on a complex
// matrix with what else the program links. Every svd is checked against its bound
// before it is returned.
//
// Every matrix is row-major, input and output: entry (i, j) of an r x c matrix
// is element i·c + j. A real matrix gives real factors.
//
// Refused with InvalidArgument, before anything is computed:
//   - a shape below 1 x 1
//   - data whose size is not the product of its shape
//   - an entry that is NaN or infinite, whatever the validation options say
// RuntimeFailure when a kernel fails and nothing repairs it. No result is ever empty.
//
// Bounds are written with N = max(rows, cols), eps = 2^-52 and ‖A‖ the Frobenius
// norm. 'Promised' is a bound the kernel's own authors state. 'Tested' is one
// this library's tests hold the function to, on random matrices from 1 x 1 to
// 64 x 64 and on known spectra: evidence, not a proof.

namespace lindblad {
namespace linalg {

// -----------------------------------------------------------------------------
// Results. k = min(rows, cols) throughout.
// -----------------------------------------------------------------------------

// A = U·diag(S)·V†, thin. V is V itself, not V†.
struct Svd {
    std::vector<Complex128> U;  // rows x k, orthonormal columns
    std::vector<double> S;      // k values, descending, none negative
    std::vector<Complex128> V;  // cols x k, orthonormal columns
    int k = 0;
    // The kernel that produced it: the one asked for, or Jacobi after a repair.
    SVDMethod method = SVDMethod::BDC;
    // false only under SvdRejection::Ignore, for factors that failed the check.
    bool verified = true;
};

// A = U·diag(S)·Vᵀ, thin.
struct RealSvd {
    std::vector<double> U, S, V;  // shaped as in Svd
    int k = 0;
    SVDMethod method = SVDMethod::BDC;
    bool verified = true;
};

// A = Q·R, thin.
struct Qr {
    std::vector<Complex128> Q;  // rows x k, orthonormal columns
    std::vector<Complex128> R;  // k x cols, exactly zero below the diagonal
    int k = 0;
};

struct RealQr {
    std::vector<double> Q, R;  // shaped as in Qr
    int k = 0;
};

// A = W·diag(values)·W†, where W is `vectors`.
struct Eigh {
    std::vector<double> values;       // n values, ascending
    std::vector<Complex128> vectors;  // n x n; column i belongs to values[i]
};

struct RealEigh {
    std::vector<double> values, vectors;  // shaped as in Eigh
};

// -----------------------------------------------------------------------------
// SvdOptions - what a factorisation that fails its check gets
// -----------------------------------------------------------------------------
// The settings of the MPS simulators, with the same names, defaults and meaning
// (SvdRejection and SvdReport in types.hpp).
//
//   Fix     retries with autonne's Jacobi and checks that. RuntimeFailure when it
//           fails too, or when Jacobi was the kernel that failed. There is no Gram
//           route here, since it loses small singular values.
//   Throw   RuntimeFailure at the first failure.
//   Ignore  returns the factors as they are, with `verified` false. WARNING: it
//           reports nothing, whatever svd_report says. The factors can fail to
//           rebuild the matrix or not be orthonormal, and only `verified` tells.
//           A kernel that produced nothing leaves nothing to return, so that case
//           goes on to Jacobi as under Fix.
struct SvdOptions {
    SvdRejection svd_rejection = SvdRejection::Fix;
    SvdReport svd_report = SvdReport::Warn;
};

// -----------------------------------------------------------------------------
// svd
// -----------------------------------------------------------------------------
//   a          = rows x cols entries
//   rows, cols = the shape, each at least 1
//   method     = the kernel. The default is that of the simulators, BDC. The
//                kernels differ in what they get right:
//
//   Jacobi       Promised: small singular values are as accurate, relatively,
//                as large ones when the matrix is a well-conditioned one with
//                scaled columns or scaled rows. Use it when the small values
//                matter. Tested: a relative error of 64·N·eps on a spectrum
//                from 1 to 1e-30.
//   BDC          Promised: |s - s_true| <= 64·N·eps·s_max. A value far below
//                the largest may have no correct digit. The fastest on large
//                matrices.
//   EigenJacobi  Tested: |s - s_true| <= 64·N·eps·s_max. Nothing promised.
//   EigenBDC     Tested: the same, on matrices of full rank. Nothing promised, and
//                it can fail the check below on a matrix with many equal or zero
//                singular values.
//
//   options    = see SvdOptions
//
// Checked on every call: the factors are finite and
// ‖A - U·diag(S)·V†‖ <= 64·N·eps·‖A‖. Tested as well: U†U and V†V are the identity
// to 64·N·eps in every entry. For the first two kernels both are promised.
//
// A kernel other than BDC, and an option other than its default, is noted once per
// process on the warning channel.
//
// The singular vectors of a repeated singular value are one orthonormal basis
// of their space among many, and the methods choose different ones.
Svd svd(const std::vector<Complex128>& a, int rows, int cols,
        SVDMethod method = SVDMethod::BDC, const SvdOptions& options = {});
RealSvd svd(const std::vector<double>& a, int rows, int cols,
            SVDMethod method = SVDMethod::BDC, const SvdOptions& options = {});

// -----------------------------------------------------------------------------
// qr
// -----------------------------------------------------------------------------
// By Householder reflections, without pivoting. The diagonal of R can be
// negative or zero.
//   a          = rows x cols entries
//   rows, cols = the shape, each at least 1
//
// Tested: ‖A - QR‖ <= 64·N·eps·‖A‖, and Q†Q is the identity to 64·N·eps in every
// entry, for entries of any size a double holds. RuntimeFailure when an entry of R
// is too large for one, which takes a column whose norm is.
Qr qr(const std::vector<Complex128>& a, int rows, int cols);
RealQr qr(const std::vector<double>& a, int rows, int cols);

// -----------------------------------------------------------------------------
// eigh
// -----------------------------------------------------------------------------
//   a          = n x n entries of a Hermitian (or real symmetric) matrix
//   n          = at least 1
//   validation = what happens when max |A - A†| exceeds validation.atol, which
//                is absolute: a matrix with large entries needs a larger one.
//                There is no repair, so Repair::Attempt throws for a matrix that
//                fails. Under Warn and Ignore the lower triangle and the real
//                part of the diagonal are used, and the rest is not read.
//
// Tested: ‖A - W·diag(values)·W†‖ <= 64·n·eps·‖A‖, W†W is the identity to
// 64·n·eps in every entry, and each value is within 64·n·eps·‖A‖ of the true
// one. The bound is absolute: a value far below the largest may have no correct
// digit. RuntimeFailure when a value or an entry of W is not finite, as when a
// true value is too large for a double.
Eigh eigh(const std::vector<Complex128>& a, int n, ValidationOptions validation = {});
RealEigh eigh(const std::vector<double>& a, int n, ValidationOptions validation = {});

}  // namespace linalg
}  // namespace lindblad
