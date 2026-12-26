// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// eigen_backend.cpp - every Eigen decomposition in the library, in one TU
//
// Compiled -fno-fast-math -ffp-contract=off (see the top-level
// CMakeLists.txt). The reason this file exists at all, and why a flag on it is
// load-bearing where a flag on a calling TU is not, is set out in
// detail/eigen_backend.hpp.
//
// Nothing here decides anything. Selection, truncation, verification and
// rescue routing all live with their callers; this file computes a
// factorisation and reports whether the backend succeeded. Keeping it that
// narrow is what lets the whole library's Eigen exposure be audited by reading
// one file.

#include "lindblad/detail/eigen_backend.hpp"

// For the two autonne methods only. The definition lives in its own
// translation unit, so nothing of autonne's is compiled into this one.
#include "lindblad/detail/autonne_backend.hpp"

#include <Eigen/Dense>
#include <Eigen/SVD>

#include <algorithm>

namespace lindblad {
namespace detail {

namespace {

// Scalar is std::complex<double> or double throughout. A real matrix gets real
// instantiations of its own, so its factors are real by type.
template <typename Scalar>
using ColMajor = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;
template <typename Scalar>
using RowMajor = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// The factorisation itself, templated on the INPUT's storage order so the
// caller's buffer is mapped in place rather than transposed into a temporary.
// Outputs are written column-major whichever way the input was stored, because
// a factor is a new object and giving it one fixed layout removes a question
// from every call site.
template <typename PlainT, typename Scalar>
bool svd_run(const Scalar* data, int rows, int cols, SVDMethod method,
             Scalar* U_out, double* S_out, Scalar* V_out) {
    const Eigen::Map<const PlainT> mat(data, rows, cols);
    const int k = std::min(rows, cols);

    // The two Eigen kernels are separate instantiations rather than one call
    // behind a pointer: they are different types, and dispatching on the method
    // here keeps that the only place either name appears.
    if (method == SVDMethod::EigenBDC) {
        // The thin-factor request is a template argument, the form Eigen 5
        // keeps; the runtime-flag constructor is deprecated there.
        Eigen::BDCSVD<PlainT, Eigen::ComputeThinU | Eigen::ComputeThinV> svd(mat);
        if (svd.info() != Eigen::Success) return false;
        Eigen::Map<ColMajor<Scalar>>(U_out, rows, k) = svd.matrixU();
        Eigen::Map<ColMajor<Scalar>>(V_out, cols, k) = svd.matrixV();
        Eigen::Map<Eigen::VectorXd>(S_out, k) = svd.singularValues();
        return true;
    }

    Eigen::JacobiSVD<PlainT, Eigen::ComputeThinU | Eigen::ComputeThinV> svd(mat);
    if (svd.info() != Eigen::Success) return false;
    Eigen::Map<ColMajor<Scalar>>(U_out, rows, k) = svd.matrixU();
    Eigen::Map<ColMajor<Scalar>>(V_out, cols, k) = svd.matrixV();
    Eigen::Map<Eigen::VectorXd>(S_out, k) = svd.singularValues();
    return true;
}

// Routed by PROVIDER before the Eigen instantiations, and by an explicit test
// rather than by falling off the end of them. svd_run treats anything that is
// not EigenBDC as EigenJacobi, so a method it does not know would silently
// become a different algorithm than the caller asked for, which is the one
// outcome the SVD ladder exists to prevent.
template <typename Scalar>
bool svd_route(const Scalar* data, int rows, int cols, MatrixOrder order,
               SVDMethod method, Scalar* U_out, double* S_out, Scalar* V_out) {
    if (rows <= 0 || cols <= 0) return false;
    if (method == SVDMethod::Jacobi || method == SVDMethod::BDC) {
        return autonne_svd_thin(data, rows, cols, order, method, U_out, S_out,
                                V_out);
    }
    return (order == MatrixOrder::RowMajor)
               ? svd_run<RowMajor<Scalar>>(data, rows, cols, method, U_out,
                                           S_out, V_out)
               : svd_run<ColMajor<Scalar>>(data, rows, cols, method, U_out,
                                           S_out, V_out);
}

template <typename PlainT, typename Scalar>
bool eigh_run(const Scalar* data, int n, double* evals_out, Scalar* evecs_out) {
    const Eigen::Map<const PlainT> mat(data, n, n);
    // Asking for eigenvectors only when the caller wants them: the solver skips
    // accumulating them otherwise, and some callers need the spectrum alone.
    Eigen::SelfAdjointEigenSolver<PlainT> es(
        mat, evecs_out ? Eigen::ComputeEigenvectors : Eigen::EigenvaluesOnly);
    if (es.info() != Eigen::Success) return false;
    Eigen::Map<Eigen::VectorXd>(evals_out, n) = es.eigenvalues();
    if (evecs_out) Eigen::Map<ColMajor<Scalar>>(evecs_out, n, n) = es.eigenvectors();
    return true;
}

template <typename Scalar>
bool eigh_route(const Scalar* data, int n, MatrixOrder order, double* evals_out,
                Scalar* evecs_out) {
    if (n <= 0) return false;
    return (order == MatrixOrder::RowMajor)
               ? eigh_run<RowMajor<Scalar>>(data, n, evals_out, evecs_out)
               : eigh_run<ColMajor<Scalar>>(data, n, evals_out, evecs_out);
}

template <typename PlainT, typename Scalar>
void qr_run(const Scalar* data, int rows, int cols, Scalar* Q_out, Scalar* R_out) {
    const Eigen::Map<const PlainT> mat(data, rows, cols);
    const int k = std::min(rows, cols);
    // One instantiation, over the column-major type, whichever order the input
    // arrived in: the solver copies its input into its own storage anyway.
    const Eigen::HouseholderQR<ColMajor<Scalar>> qr(mat);
    // The thin Q is the reflector product applied to the first k columns of
    // the identity, which never forms the full rows x rows factor.
    Eigen::Map<ColMajor<Scalar>>(Q_out, rows, k) =
        qr.householderQ() * ColMajor<Scalar>::Identity(rows, k);
    Eigen::Map<ColMajor<Scalar>>(R_out, k, cols) =
        qr.matrixQR().topRows(k).template triangularView<Eigen::Upper>();
}

template <typename Scalar>
bool qr_route(const Scalar* data, int rows, int cols, MatrixOrder order,
              Scalar* Q_out, Scalar* R_out) {
    if (rows <= 0 || cols <= 0) return false;
    if (order == MatrixOrder::RowMajor) {
        qr_run<RowMajor<Scalar>>(data, rows, cols, Q_out, R_out);
    } else {
        qr_run<ColMajor<Scalar>>(data, rows, cols, Q_out, R_out);
    }
    return true;
}

}  // namespace

bool svd_thin(const std::complex<double>* data, int rows, int cols,
              MatrixOrder order, SVDMethod method,
              std::complex<double>* U_out, double* S_out,
              std::complex<double>* V_out) {
    return svd_route(data, rows, cols, order, method, U_out, S_out, V_out);
}

bool svd_thin(const double* data, int rows, int cols, MatrixOrder order,
              SVDMethod method, double* U_out, double* S_out, double* V_out) {
    return svd_route(data, rows, cols, order, method, U_out, S_out, V_out);
}

bool eigh(const std::complex<double>* data, int n, MatrixOrder order,
          double* evals_out, std::complex<double>* evecs_out) {
    return eigh_route(data, n, order, evals_out, evecs_out);
}

bool eigh(const double* data, int n, MatrixOrder order, double* evals_out,
          double* evecs_out) {
    return eigh_route(data, n, order, evals_out, evecs_out);
}

bool qr_thin(const std::complex<double>* data, int rows, int cols,
             MatrixOrder order, std::complex<double>* Q_out,
             std::complex<double>* R_out) {
    return qr_route(data, rows, cols, order, Q_out, R_out);
}

bool qr_thin(const double* data, int rows, int cols, MatrixOrder order,
             double* Q_out, double* R_out) {
    return qr_route(data, rows, cols, order, Q_out, R_out);
}

}  // namespace detail
}  // namespace lindblad
