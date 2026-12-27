// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

// bipartition.hpp - a register split into two sets of qubits, and the SVD across
// the split
//
// INTERNAL header (src/, not include/).

#include "lindblad/linalg.hpp"
#include "lindblad/state_analysis.hpp"
#include "lindblad/types.hpp"

#include <cstddef>
#include <vector>

namespace lindblad {
namespace detail {

// The qubits of an n-qubit register that are not in `subsystem`, ascending.
// Refuses a subsystem that is empty, holds every qubit, or names a qubit twice
// (InvalidArgument) or one that does not exist (OutOfRange).
//   ctx = the public function, named in a refusal
std::vector<int> complement_of(const std::vector<int>& subsystem, int n_qubits,
                               const char* ctx);

// For every value i of qubits.size() bits, the register index that has bit j of i
// at position qubits[j] and 0 elsewhere. Indices of two disjoint sets are joined
// with |.
std::vector<std::size_t> scattered_indices(const std::vector<int>& qubits);

// Refuses a split of a 2^row_bits x 2^col_bits matrix whose sides linalg::svd cannot
// take, or that needs more memory than the machine has available. Called before
// anything of that size is allocated.
void check_split_size(int row_bits, int col_bits, const char* ctx);

// linalg::svd of that matrix with the caller's settings.
linalg::Svd split_svd(const std::vector<Complex128>& matrix, int row_bits, int col_bits,
                      const SchmidtOptions& options);

}  // namespace detail
}  // namespace lindblad
