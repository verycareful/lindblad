// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

// analysis_checks.hpp - refusals the gate and state analysis units share
//
// INTERNAL header (src/, not include/). Include it only from a source file that
// CMakeLists.txt builds with -fno-fast-math, since it looks for NaN and infinity.

#include "lindblad/detail/memory_budget.hpp"
#include "lindblad/detail/report.hpp"
#include "lindblad/detail/validate.hpp"
#include "lindblad/detail/validate_physical.hpp"
#include "lindblad/errors.hpp"
#include "lindblad/operators.hpp"
#include "lindblad/statevector.hpp"
#include "lindblad/types.hpp"
#include "lindblad/validation.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

namespace lindblad {
namespace detail {

// Refuses an operator whose data is not rows x rows finite entries.
//   ctx = the public function, named in a refusal
inline void check_entries(const Operator& op, std::size_t rows, const char* ctx) {
    check_matrix_dim(op.data.size(), rows, ctx, "operator");
    for (std::size_t i = 0; i < op.data.size(); ++i) {
        if (!is_finite_strict(op.data[i].real) || !is_finite_strict(op.data[i].imag))
            throw_structure(ctx, "entry (" + std::to_string(i / rows) + ", " +
                                     std::to_string(i % rows) + ") is not finite");
    }
}

// Refuses a call that needs `need` bytes when that is over the cap.
//   max_memory_mb = as in TransferMatrixOptions; 0 is what the machine has available
inline void check_memory(std::uint64_t need, std::uint64_t max_memory_mb, const char* ctx) {
    const MemoryCap cap = resolve_memory_cap(max_memory_mb);
    if (need > cap.bytes)
        raise<InvalidArgument>(ctx, "the call needs " + bytes_text(need) + ", over the cap of " +
                                        bytes_text(cap.bytes) + " from " +
                                        memory_cap_source(cap, max_memory_mb));
}

// Refuses a state with an amplitude that is not finite, judges its norm, and
// returns the factor that a repair multiplies the amplitudes by: 1 without one.
//   ctx = the public function, named in a refusal
inline double checked_scale(const Statevector& sv, const ValidationOptions& validation,
                            const char* ctx) {
    for (std::size_t i = 0; i < sv.dim; ++i)
        if (!is_finite_strict(sv.real_parts[i]) || !is_finite_strict(sv.imag_parts[i]))
            throw_structure(ctx, "amplitude " + std::to_string(i) + " is not finite");
    if (measurement_unused(validation)) return 1.0;
    const double norm_sq = state_norm_sq(sv.real_parts, sv.imag_parts, sv.dim);
    const bool repair = check_normalized(norm_sq, validation, ctx) &&
                        normalization_repairable(norm_sq, validation, ctx, STATE_NORMALIZATION);
    return repair ? 1.0 / std::sqrt(norm_sq) : 1.0;
}

}  // namespace detail
}  // namespace lindblad
