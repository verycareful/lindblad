// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// gate_states.cpp - a gate as a state, split across a cut, and how much it entangles
//
// Compiled -fno-fast-math -ffp-contract=off (see the top-level CMakeLists.txt).

#include "lindblad/gate_analysis.hpp"

#include "analysis_checks.hpp"
#include "bipartition.hpp"
#include "strict_matrix.hpp"

#include "lindblad/detail/memory_budget.hpp"
#include "lindblad/detail/report.hpp"
#include "lindblad/detail/validate.hpp"
#include "lindblad/detail/validate_physical.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace lindblad {
namespace QuantumInfo {

namespace {

using detail::strict::Cx;

// 2^(bits/2)
double root_of_power(int bits) { return std::sqrt(std::ldexp(1.0, bits)); }

// Column k of a row-major matrix with `cols` columns, as an operator on n_qubits
// qubits whose entry (out, in) is at out·2^n_qubits + in, times `scale`.
// imag_sign = -1 conjugates it.
Operator column_operator(const std::vector<Complex128>& m, int cols, int k, int n_qubits,
                         double scale, double imag_sign) {
    std::vector<Complex128> data(std::size_t{1} << 2 * n_qubits);
    for (std::size_t i = 0; i < data.size(); ++i) {
        const Complex128& z = m[i * static_cast<std::size_t>(cols) + k];
        data[i].real = scale * z.real;
        data[i].imag = scale * imag_sign * z.imag;
    }
    return Operator(std::move(data), n_qubits);
}

// One split of the qubits, as the order that puts a state into a matrix with the
// smaller side as rows: entry (r, c) is amplitude order[r·cols + c].
struct Split {
    std::size_t rows = 0, cols = 0;
    std::vector<std::size_t> order;
};

Split split_of(std::vector<int> side, int n_qubits, const char* ctx) {
    std::vector<int> rest = detail::complement_of(side, n_qubits, ctx);
    if (rest.size() < side.size()) std::swap(rest, side);
    const std::vector<std::size_t> row = detail::scattered_indices(side);
    const std::vector<std::size_t> col = detail::scattered_indices(rest);
    Split out{row.size(), col.size(), {}};
    out.order.reserve(row.size() * col.size());
    for (const std::size_t r : row)
        for (const std::size_t c : col) out.order.push_back(r | c);
    return out;
}

// Tr ρ² for the reduced state ρ = M·M† of either side.
//   scratch = as many entries as the state
double purity(const std::vector<Cx>& state, const Split& split, std::vector<Cx>& scratch) {
    for (std::size_t i = 0; i < state.size(); ++i) scratch[i] = state[split.order[i]];
    double sum = 0.0;
    for (std::size_t r = 0; r < split.rows; ++r) {
        const Cx* x = scratch.data() + r * split.cols;
        for (std::size_t s = 0; s <= r; ++s) {
            const Cx* y = scratch.data() + s * split.cols;
            Cx entry;
            for (std::size_t c = 0; c < split.cols; ++c)
                entry = entry + x[c] * detail::strict::conj(y[c]);
            // The entries above the diagonal are the conjugates of those below.
            sum += (r == s ? 1.0 : 2.0) * detail::strict::norm_sq(entry);
        }
    }
    return sum;
}

// The mean purity of a gate's output over product inputs, for each split.
//
// Tr ρ² is of degree two in |input⟩⟨input|, and the four states at the corners of a
// tetrahedron on the Bloch sphere average every such polynomial as the whole sphere
// does (they are a 2-design). The mean over all 4^n products of them is therefore the
// mean over all product states.
//
// The inputs are fixed one qubit at a time, the highest first, so that products with a
// common beginning share the work. Each level averages its own four values, which
// keeps the rounding of a sum over 4^n terms to that of n short ones.
class ProductInputAverage {
public:
    ProductInputAverage(const Complex128* U, int n_qubits, const std::vector<Split>& splits)
        : rows_(std::size_t{1} << n_qubits), splits_(splits), scratch_(rows_) {
        for (int k = 0; k <= n_qubits; ++k) {
            partial_.emplace_back(rows_ << k);
            mean_.emplace_back(splits.size());
        }
        for (std::size_t i = 0; i < rows_ * rows_; ++i)
            partial_[n_qubits][i] = {U[i].real, U[i].imag};
        average(n_qubits);
    }

    const std::vector<double>& purities() const { return mean_.back(); }

private:
    struct Input {
        double zero;  // the amplitude of |0⟩, real
        Cx one;       // that of |1⟩
    };
    static std::array<Input, 4> tetrahedron() {
        const double zero = std::sqrt(1.0 / 3.0), one = std::sqrt(2.0 / 3.0);
        // one·e^(±2πi/3)
        const double re = -0.5 * one, im = std::sqrt(0.5);
        return {{{1.0, {0.0, 0.0}}, {zero, {one, 0.0}}, {zero, {re, im}}, {zero, {re, -im}}}};
    }

    // Writes to mean_[open] the mean over the inputs of the lowest `open` qubits, with
    // the others fixed in partial_[open], a rows_ x 2^open matrix.
    void average(int open) {
        std::vector<double>& mean = mean_[open];
        if (open == 0) {
            for (std::size_t c = 0; c < splits_.size(); ++c)
                mean[c] = purity(partial_[0], splits_[c], scratch_);
            return;
        }
        const std::size_t half = std::size_t{1} << (open - 1);
        const std::vector<Cx>& from = partial_[open];
        std::vector<Cx>& to = partial_[open - 1];
        std::fill(mean.begin(), mean.end(), 0.0);
        for (const Input& input : inputs_) {
            for (std::size_t r = 0; r < rows_; ++r) {
                const Cx* zero = from.data() + r * 2 * half;
                const Cx* one = zero + half;
                for (std::size_t i = 0; i < half; ++i)
                    to[r * half + i] = input.zero * zero[i] + input.one * one[i];
            }
            average(open - 1);
            for (std::size_t c = 0; c < mean.size(); ++c) mean[c] += 0.25 * mean_[open - 1][c];
        }
    }

    std::size_t rows_;
    const std::vector<Split>& splits_;
    std::vector<Cx> scratch_;
    std::array<Input, 4> inputs_ = tetrahedron();
    std::vector<std::vector<Cx>> partial_;
    std::vector<std::vector<double>> mean_;
};

// Refuses a gate of a width entangling_power does not take.
void check_entangling_width(int n_qubits, QubitLimit limit, const char* ctx) {
    const int widest = max_entangling_qubits(limit);
    if (n_qubits < 2 || n_qubits > widest)
        detail::throw_structure(
            ctx, "the operator must be on 2 to " + std::to_string(widest) + " qubits, got " +
                     std::to_string(n_qubits) +
                     (limit == QubitLimit::Enforce
                          ? " (QubitLimit::Lift allows " +
                                std::to_string(LIFTED_MAX_ENTANGLING_QUBITS) + ")"
                          : ""));
}

// The mean over `splits` of the one-tangle averaged over product inputs.
double mean_one_tangle(const Operator& op, const std::vector<Split>& splits,
                       const ValidationOptions& validation, const char* ctx) {
    const std::size_t rows = detail::matrix_rows(op.n_qubits, ctx);
    detail::check_entries(op, rows, ctx);
    std::vector<Complex128> storage;
    const Complex128* U =
        detail::check_unitary_fixing(op.data, rows, validation, ctx, storage).data();
    const ProductInputAverage average(U, op.n_qubits, splits);
    double purity_sum = 0.0;
    for (const double p : average.purities()) purity_sum += p;
    const double out = 2.0 * (1.0 - purity_sum / static_cast<double>(splits.size()));
    if (!is_finite_strict(out))
        detail::raise<RuntimeFailure>(ctx, "the products of the entries overflow");
    return out;
}

}  // namespace

Statevector choi_state(const Operator& op, const ValidationOptions& validation) {
    constexpr const char* ctx = "QuantumInfo::choi_state";
    if (op.n_qubits < 1 || op.n_qubits > MAX_CHOI_QUBITS)
        detail::throw_structure(ctx, "the operator must be on 1 to " +
                                         std::to_string(MAX_CHOI_QUBITS) + " qubits, got " +
                                         std::to_string(op.n_qubits));
    const std::size_t rows = detail::matrix_rows(op.n_qubits, ctx);
    detail::check_entries(op, rows, ctx);
    // The state, and the copy a repair makes.
    constexpr std::uint64_t kCopies = 2;
    detail::check_memory(detail::complex_bytes(kCopies * rows * rows), 0, ctx);
    std::vector<Complex128> storage;
    const Complex128* U =
        detail::check_unitary_fixing(op.data, rows, validation, ctx, storage).data();

    const double root = root_of_power(op.n_qubits);
    Statevector out(2 * op.n_qubits);
    for (std::size_t in = 0; in < rows; ++in) {
        for (std::size_t o = 0; o < rows; ++o) {
            out.real_parts[in * rows + o] = U[o * rows + in].real / root;
            out.imag_parts[in * rows + o] = U[o * rows + in].imag / root;
        }
    }
    return out;
}

OperatorSchmidt operator_schmidt(const Operator& op, const std::vector<int>& subsystem,
                                 const SchmidtOptions& options) {
    constexpr const char* ctx = "QuantumInfo::operator_schmidt";
    const std::size_t rows = detail::matrix_rows(op.n_qubits, ctx);
    OperatorSchmidt out;
    out.rest = detail::complement_of(subsystem, op.n_qubits, ctx);
    detail::check_entries(op, rows, ctx);
    const int a_qubits = static_cast<int>(subsystem.size());
    const int b_qubits = static_cast<int>(out.rest.size());
    detail::check_split_size(2 * a_qubits, 2 * b_qubits, ctx);

    // U as a matrix M[(out_A, in_A), (out_B, in_B)], whose rows are the entries of an
    // operator on A and whose columns those of one on B. M = W·diag(S)·V†, so B[k] is
    // the conjugate of column k of V.
    const std::vector<std::size_t> on_a = detail::scattered_indices(subsystem);
    const std::vector<std::size_t> on_b = detail::scattered_indices(out.rest);
    std::vector<Complex128> matrix;
    matrix.reserve(op.data.size());
    for (const std::size_t out_a : on_a)
        for (const std::size_t in_a : on_a)
            for (const std::size_t out_b : on_b)
                for (const std::size_t in_b : on_b)
                    matrix.push_back(op.data[(out_a | out_b) * rows + (in_a | in_b)]);

    const linalg::Svd svd = detail::split_svd(matrix, 2 * a_qubits, 2 * b_qubits, options);
    // The columns have norm 1 and the factors 2^(qubits/2), so s takes what is left.
    const double root = root_of_power(op.n_qubits);
    out.s.reserve(svd.S.size());
    out.A.reserve(svd.S.size());
    out.B.reserve(svd.S.size());
    for (int k = 0; k < svd.k; ++k) {
        out.s.push_back(svd.S[k] / root);
        out.A.push_back(column_operator(svd.U, svd.k, k, a_qubits, root_of_power(a_qubits), 1.0));
        out.B.push_back(column_operator(svd.V, svd.k, k, b_qubits, root_of_power(b_qubits), -1.0));
    }
    out.method = svd.method;
    out.verified = svd.verified;
    return out;
}

double entangling_power(const Operator& op, const EntanglingPowerOptions& options) {
    constexpr const char* ctx = "QuantumInfo::entangling_power";
    check_entangling_width(op.n_qubits, options.qubit_limit, ctx);
    // Each split once: by the side without the highest qubit.
    std::vector<Split> splits;
    for (unsigned mask = 1; mask < 1U << (op.n_qubits - 1); ++mask) {
        std::vector<int> side;
        for (int q = 0; q < op.n_qubits; ++q)
            if (mask >> q & 1U) side.push_back(q);
        splits.push_back(split_of(std::move(side), op.n_qubits, ctx));
    }
    return mean_one_tangle(op, splits, options.validation, ctx);
}

double entangling_power(const Operator& op, const std::vector<int>& subsystem,
                        const EntanglingPowerOptions& options) {
    constexpr const char* ctx = "QuantumInfo::entangling_power";
    check_entangling_width(op.n_qubits, options.qubit_limit, ctx);
    return mean_one_tangle(op, {split_of(subsystem, op.n_qubits, ctx)}, options.validation, ctx);
}

}  // namespace QuantumInfo
}  // namespace lindblad
