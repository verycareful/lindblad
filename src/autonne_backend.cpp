// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// =============================================================================
// autonne_backend - the SVDMethod::Jacobi and SVDMethod::BDC entry point
// =============================================================================
// Why this is its own translation unit is in
// include/lindblad/detail/autonne_backend.hpp.

#include "lindblad/detail/autonne_backend.hpp"

#include "lindblad/detail/report.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include <autonne/autonne.hpp>

namespace lindblad {
namespace detail {

namespace {

// autonne's own MatrixOrder is a distinct type with the same meaning, so the
// two are mapped explicitly. Casting between them because the enumerators
// happen to line up would survive exactly until one of them gained a value.
autonne::MatrixOrder to_autonne_order(MatrixOrder order) {
    return order == MatrixOrder::RowMajor ? autonne::MatrixOrder::RowMajor
                                          : autonne::MatrixOrder::ColMajor;
}

// Writes the real parts of `z` to `out`, and requires the rest to be zero.
void copy_real(const std::vector<std::complex<double>>& z, double* out) {
    for (std::size_t i = 0; i < z.size(); ++i) {
        if (z[i].imag() != 0.0)
            raise_internal("detail::autonne_svd_thin",
                           "a factor of a real matrix has a nonzero imaginary part");
        out[i] = z[i].real();
    }
}

}  // namespace

bool autonne_svd_thin(const std::complex<double>* data, int rows, int cols,
                      MatrixOrder order, SVDMethod method,
                      std::complex<double>* U_out, double* S_out,
                      std::complex<double>* V_out) {
    if (rows <= 0 || cols <= 0) return false;
    switch (method) {
        case SVDMethod::Jacobi:
            return autonne::svd_thin(data, rows, cols, to_autonne_order(order),
                                     U_out, S_out, V_out);
        case SVDMethod::BDC:
            return autonne::svd_thin_bdc(data, rows, cols, to_autonne_order(order),
                                         U_out, S_out, V_out);
        case SVDMethod::EigenJacobi:
        case SVDMethod::EigenBDC:
            break;
    }
    throw std::logic_error(
        "autonne_svd_thin: an Eigen SVDMethod reached the autonne adapter; "
        "detail::svd_thin routes by provider and should not have sent it here");
}

bool autonne_svd_thin(const double* data, int rows, int cols, MatrixOrder order,
                      SVDMethod method, double* U_out, double* S_out,
                      double* V_out) {
    if (rows <= 0 || cols <= 0) return false;
    const std::size_t m = static_cast<std::size_t>(rows);
    const std::size_t n = static_cast<std::size_t>(cols);
    const std::size_t k = std::min(m, n);
    const std::vector<std::complex<double>> wide(data, data + m * n);
    std::vector<std::complex<double>> U(m * k), V(n * k);
    if (!autonne_svd_thin(wide.data(), rows, cols, order, method, U.data(), S_out,
                          V.data()))
        return false;
    copy_real(U, U_out);
    copy_real(V, V_out);
    return true;
}

} // namespace detail
} // namespace lindblad
