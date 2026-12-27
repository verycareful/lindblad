// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// bipartition.cpp - a register split into two sets of qubits, and the SVD across
// the split
//
// Compiled -fno-fast-math -ffp-contract=off (see the top-level CMakeLists.txt).

#include "bipartition.hpp"

#include "analysis_checks.hpp"

#include "lindblad/detail/memory_budget.hpp"
#include "lindblad/detail/validate.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>

namespace lindblad {
namespace detail {

std::vector<int> complement_of(const std::vector<int>& subsystem, int n_qubits,
                               const char* ctx) {
    if (n_qubits < 2)
        throw_structure(ctx, "a split needs at least 2 qubits, got " +
                                 std::to_string(n_qubits));
    check_qubits(subsystem, n_qubits, ctx);
    check_all_distinct(subsystem, ctx);
    if (subsystem.empty() || subsystem.size() == static_cast<std::size_t>(n_qubits))
        throw_structure(ctx, "subsystem must leave qubits on both sides, got " +
                                 std::to_string(subsystem.size()) + " of " +
                                 std::to_string(n_qubits));
    std::vector<int> rest;
    for (int q = 0; q < n_qubits; ++q)
        if (std::find(subsystem.begin(), subsystem.end(), q) == subsystem.end())
            rest.push_back(q);
    return rest;
}

std::vector<std::size_t> scattered_indices(const std::vector<int>& qubits) {
    std::vector<std::size_t> out(std::size_t{1} << qubits.size(), 0);
    for (std::size_t j = 0; j < qubits.size(); ++j) {
        const std::size_t half = std::size_t{1} << j;
        for (std::size_t i = 0; i < half; ++i)
            out[half + i] = out[i] | std::size_t{1} << qubits[j];
    }
    return out;
}

void check_split_size(int row_bits, int col_bits, const char* ctx) {
    // The sides of a matrix are ints in linalg.
    constexpr int kWidestSide = std::numeric_limits<int>::digits - 1;
    if (std::max(row_bits, col_bits) > kWidestSide)
        throw_structure(ctx, "one side of the split has dimension 2^" +
                                 std::to_string(std::max(row_bits, col_bits)) +
                                 ", over the limit of 2^" + std::to_string(kWidestSide));

    // The matrix itself, the kernel's working copy, and the copy and the product
    // that check it. The factors: the kernel's, their row-major form, the result.
    constexpr std::uint64_t kMatrices = 4, kFactors = 3;
    const std::uint64_t rows = pow2_saturating(row_bits), cols = pow2_saturating(col_bits);
    const std::uint64_t matrix = saturating_mul(rows, cols);
    const std::uint64_t factors =
        saturating_mul(std::min(rows, cols), saturating_add(rows, cols));
    check_memory(complex_bytes(saturating_add(saturating_mul(kMatrices, matrix),
                                              saturating_mul(kFactors, factors))),
                 0, ctx);
}

linalg::Svd split_svd(const std::vector<Complex128>& matrix, int row_bits, int col_bits,
                      const SchmidtOptions& options) {
    return linalg::svd(matrix, 1 << row_bits, 1 << col_bits, options.svd_method,
                       {options.svd_rejection, options.svd_report});
}

}  // namespace detail
}  // namespace lindblad
