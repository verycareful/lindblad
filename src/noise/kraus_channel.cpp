// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#include "lindblad/noise.hpp"
#include "lindblad/detail/validate_physical.hpp"

#include <cmath>
#include <numeric>

namespace lindblad {

// =============================================================================
// KrausChannel validation
// =============================================================================

bool KrausChannel::is_valid(double atol) const {
    const size_t dim = 1ULL << n_qubits;
    return detail::residual_within(detail::kraus_tp_deviation(operators, dim), atol);
}

double KrausChannel::trace_preserving_error() const {
    size_t dim = 1ULL << n_qubits;
    std::vector<Complex128> sum(dim * dim, Complex128(0.0, 0.0));

    for (const auto& K : operators) {
        for (size_t i = 0; i < dim; ++i) {
            for (size_t j = 0; j < dim; ++j) {
                Complex128 val(0.0, 0.0);
                for (size_t m = 0; m < dim; ++m) {
                    val += K[m * dim + i].conj() * K[m * dim + j];
                }
                sum[i * dim + j] += val;
            }
        }
    }

    double error = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        for (size_t j = 0; j < dim; ++j) {
            double expected = (i == j) ? 1.0 : 0.0;
            Complex128 diff = sum[i * dim + j] - Complex128(expected, 0.0);
            error += diff.norm_sq();
        }
    }
    return std::sqrt(error);
}

} // namespace lindblad
