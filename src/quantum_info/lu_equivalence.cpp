// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// lu_equivalence.cpp - whether two states or gates differ only by one-qubit gates
//
// Compiled -fno-fast-math -ffp-contract=off (see the top-level CMakeLists.txt).

#include "lindblad/gate_analysis.hpp"
#include "lindblad/state_analysis.hpp"

#include "analysis_checks.hpp"
#include "local_unitaries.hpp"
#include "lu_axes.hpp"
#include "lu_search.hpp"
#include "phase_system.hpp"

#include "lindblad/constants.hpp"
#include "lindblad/detail/optimizer.hpp"
#include "lindblad/detail/report.hpp"
#include "lindblad/detail/validate.hpp"
#include "lindblad/detail/validate_physical.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace lindblad {
namespace QuantumInfo {

namespace {

using detail::Known;
using detail::LocalMatch;
using detail::PhaseSystem;
using detail::strict::Amplitudes;
using detail::strict::Cx;
using detail::strict::Mat2;

constexpr double kEps = std::numeric_limits<double>::epsilon();

struct Decision {
    LuVerdict verdict = LuVerdict::Undecided;
    LuReason reason = LuReason::FreeRotation;
    std::string detail;
    LocalMatch match{{}, 0.0, std::numeric_limits<double>::infinity()};
};

// What is left to try once every qubit has an axis: for each choice of qubits whose axis is
// turned over, a phase between |0⟩ and |1⟩ of each qubit and a global one.
//
// In the frames of shared_axes the gate on a qubit is diag(1, e^(iy)), after an X when the
// axis is turned over: any turn about the axis is in y, however well the other two axes are
// known. So a[x] = e^(i(y·x + g))·b[x ^ flips] for every x, to within the bound on the norm of
// the difference.
class FrameCandidates {
public:
    // distance and rounding as in shared_axes; ctx as in PhaseSystem
    FrameCandidates(const Amplitudes& psi, const Amplitudes& phi, const detail::SharedAxes& axes,
                    double distance, double rounding, const char* ctx)
        : a_(psi), b_(phi), order_(psi.size()), ctx_(ctx) {
        double errors = 0.0;
        for (std::size_t q = 0; q < axes.qubits.size(); ++q) {
            to_psi_.push_back(detail::frame_unitary(axes.qubits[q].psi));
            to_phi_.push_back(detail::frame_unitary(axes.qubits[q].phi));
            errors += axes.qubits[q].axis_error;
        }
        detail::strict::apply_locals(a_, to_psi_);
        detail::strict::apply_locals(b_, to_phi_);
        // A rotation by t of the Bloch sphere moves its unitary by at most t/2.
        error_ = distance + rounding + 0.5 * errors * detail::strict::norm_of(phi);
        for (const Cx& z : a_) size_a_.push_back(std::hypot(z.re, z.im));
        for (const Cx& z : b_) size_b_.push_back(std::hypot(z.re, z.im));
        // The largest amplitudes have the best known phases, and rule out a choice soonest.
        std::iota(order_.begin(), order_.end(), std::size_t{0});
        std::stable_sort(order_.begin(), order_.end(), [this](std::size_t x, std::size_t y) {
            return size_a_[x] > size_a_[y];
        });
    }

    // Whether gates with these flips can exist, and if so, some: any other choice that the
    // equations allow is as good to within their errors.
    //   locals = written on success
    bool possible(std::size_t flips, std::vector<Mat2>& locals) const {
        double apart = 0.0;
        for (std::size_t x = 0; x < a_.size(); ++x) {
            const double d = size_a_[x] - size_b_[x ^ flips];
            apart += d * d;
        }
        if (std::sqrt(apart) > error_) return false;

        const std::size_t n = to_psi_.size();
        PhaseSystem system(static_cast<int>(n) + 1, ctx_);
        PhaseSystem::Row row(n + 1);
        row[n] = 1;
        for (const std::size_t x : order_) {
            const Cx a = a_[x], b = b_[x ^ flips];
            const double size = std::max(size_a_[x], size_b_[x ^ flips]);
            // A number within error_ of another can have any phase.
            if (!(size > error_)) continue;
            for (std::size_t q = 0; q < n; ++q) row[q] = static_cast<std::int64_t>(x >> q & 1U);
            const Cx ratio = a * detail::strict::conj(b);
            const double error = std::asin(error_ / size) + 8.0 * kEps;
            if (!system.add(row, std::atan2(ratio.im, ratio.re), error)) return false;
        }

        const std::vector<double> y = system.solve();
        locals.clear();
        for (std::size_t q = 0; q < n; ++q) {
            Mat2 g = to_phi_[q];
            if (flips >> q & 1U) std::swap(g.a[0], g.a[1]);
            locals.push_back(detail::strict::adjoint(to_psi_[q]) *
                             detail::strict::phased(g, y[q]));
        }
        return true;
    }

private:
    Amplitudes a_, b_;
    std::vector<Mat2> to_psi_, to_phi_;
    double error_ = 0.0;
    std::vector<double> size_a_, size_b_;
    std::vector<std::size_t> order_;
    const char* ctx_;
};

// The match with gates of determinant 1, and nothing else changed.
LocalMatch unimodular(const Amplitudes& psi, const Amplitudes& phi, const LocalMatch& match) {
    std::vector<Mat2> locals;
    for (const Mat2& U : match.locals) {
        double unused = 0.0;
        Mat2 V = detail::unitary_factor(U, unused);
        const Cx det = V.a[0][0] * V.a[1][1] - V.a[0][1] * V.a[1][0];
        const Cx turn = detail::strict::unit(-0.5 * std::atan2(det.im, det.re));
        for (auto& r : V.a)
            for (Cx& z : r) z = turn * z;
        locals.push_back(V);
    }
    return detail::measured_match(psi, phi, std::move(locals));
}

class Decider {
public:
    Decider(const Amplitudes& psi, const Amplitudes& phi, int n_qubits, const LuOptions& options,
            const char* ctx)
        : psi_(psi), phi_(phi), n_(n_qubits), options_(options), ctx_(ctx) {
        // One-qubit gates, the sums of the tensor and the frames each take some steps per
        // qubit, and each step loses a few eps of the norm.
        constexpr double kPerQubit = 64.0;
        rounding_ = kPerQubit * (n_qubits + 1) * kEps *
                    std::max(detail::strict::norm_of(psi), detail::strict::norm_of(phi));
    }

    Decision run() {
        if (!norms_agree()) return out_;
        const detail::SharedAxes axes =
            detail::shared_axes(psi_, phi_, n_, options_.atol, rounding_);
        if (axes.differs)
            return ruled_out(LuReason::InvariantDiffers, axes.difference);

        std::string without_axis;
        bool gap_seen = true;
        for (int q = 0; q < n_; ++q) {
            if (axes.qubits[q].known != Known::Nothing) continue;
            without_axis += (without_axis.empty() ? "" : ", ") + std::to_string(q);
            gap_seen = gap_seen && axes.qubits[q].gap_seen;
        }
        if (without_axis.empty()) {
            if (try_candidates(axes)) return out_;
        } else {
            out_.reason = gap_seen ? LuReason::GapTooSmall : LuReason::FreeRotation;
            out_.detail = std::string(gap_seen ? "the axes are too poorly known next to atol"
                                               : "the invariants show no axis") +
                          " on qubits {" + without_axis + "}";
        }
        search();
        return out_;
    }

private:
    Decision ruled_out(LuReason reason, std::string detail) {
        out_.verdict = LuVerdict::Inequivalent;
        out_.reason = reason;
        out_.detail = std::move(detail);
        return out_;
    }

    bool norms_agree() {
        const double a = detail::strict::norm_of(psi_), b = detail::strict::norm_of(phi_);
        if (!(std::abs(a - b) > options_.atol + rounding_)) return true;
        ruled_out(LuReason::InvariantDiffers, "the norms are " + detail::format_residual(a) +
                                                  " and " + detail::format_residual(b));
        return false;
    }

    // Keeps the closer of the best match so far and this one, and returns whether that ends
    // the search.
    bool accept(const LocalMatch& match, const std::string& how) {
        const LocalMatch exact = unimodular(psi_, phi_, match);
        if (exact.distance < out_.match.distance) out_.match = exact;
        if (!(exact.distance <= options_.atol)) return false;
        out_.verdict = LuVerdict::Equivalent;
        out_.reason = LuReason::Rebuilt;
        out_.detail = how;
        return true;
    }

    // Returns whether the axes decide.
    bool try_candidates(const detail::SharedAxes& axes) {
        // Choices to polish when none is close enough as it comes.
        constexpr std::size_t kPolished = 8;
        const FrameCandidates candidates(psi_, phi_, axes, options_.atol, rounding_, ctx_);
        std::vector<LocalMatch> left;
        std::vector<Mat2> locals;
        std::size_t possible = 0;
        const std::string how = "from the axes of the qubits";
        for (std::size_t flips = 0; flips < psi_.size(); ++flips) {
            if (!candidates.possible(flips, locals)) continue;
            ++possible;
            LocalMatch match = detail::measured_match(psi_, phi_, locals);
            if (match.distance <= options_.atol && accept(match, how)) return true;
            left.push_back(std::move(match));
            std::stable_sort(left.begin(), left.end(),
                             [](const LocalMatch& x, const LocalMatch& y) {
                                 return x.distance < y.distance;
                             });
            if (left.size() > kPolished) left.pop_back();
        }
        const std::string ways = std::to_string(psi_.size());
        if (possible == 0) {
            ruled_out(LuReason::CandidatesExhausted,
                      "the axes of every qubit are fixed, and none of the " + ways +
                          " ways to turn them over leaves phases that match");
            return true;
        }
        for (LocalMatch& match : left)
            if (accept(detail::polished_match(psi_, phi_, std::move(match), options_.atol), how))
                return true;
        out_.reason = LuReason::GapTooSmall;
        out_.detail = std::to_string(possible) + " of the " + ways +
                      " ways to turn the axes over could not be ruled out within the error of "
                      "the axes, and none reaches atol";
        return false;
    }

    void search() {
        if (options_.starts == 0) return;
        std::mt19937_64 rng = detail::seeded_rng(options_.seed);
        for (int k = 0; k < options_.starts; ++k)
            if (accept(detail::searched_match(psi_, phi_, n_, rng, options_.atol),
                       "from random start " + std::to_string(k + 1)))
                return;
        out_.detail += "; the least distance from " + std::to_string(options_.starts) +
                       " random starts is " + detail::format_residual(out_.match.distance);
    }

    const Amplitudes& psi_;
    const Amplitudes& phi_;
    int n_;
    const LuOptions& options_;
    const char* ctx_;
    double rounding_ = 0.0;
    Decision out_;
};

void check_options(const LuOptions& options, const char* ctx) {
    if (!is_finite_strict(options.atol) || options.atol < 0.0)
        detail::throw_structure(ctx, "atol must be finite and not negative, got " +
                                         detail::format_residual(options.atol));
    if (options.starts < 0)
        detail::throw_structure(ctx, "starts must not be negative, got " +
                                         std::to_string(options.starts));
}

// The memory of the tensors of both states, the complex one they come from, and the sums.
void check_lu_memory(int n_qubits, const char* ctx) {
    constexpr std::uint64_t kBytesPerEntry = 80;
    detail::check_memory(kBytesPerEntry << 2 * n_qubits, 0, ctx);
}

Decision decide(const Amplitudes& psi, const Amplitudes& phi, int n_qubits,
                const LuOptions& options, const char* ctx) {
    // The squared correlations go as the fourth power of the norm, summed over 4^n strings.
    const double largest =
        std::max({1.0, detail::strict::norm_of(psi), detail::strict::norm_of(phi)});
    if (!is_finite_strict(std::ldexp(largest * largest * largest * largest, 2 * n_qubits)))
        detail::raise<RuntimeFailure>(ctx, "the squared correlations overflow");
    return Decider(psi, phi, n_qubits, options, ctx).run();
}

std::string width_text(int widest, QubitLimit limit, int lifted) {
    return std::to_string(widest) + " qubits" +
           (limit == QubitLimit::Enforce
                ? " (QubitLimit::Lift allows " + std::to_string(lifted) + ")"
                : "");
}

// The amplitudes of choi_state(op), with refusals that name ctx.
Amplitudes gate_amplitudes(const Operator& op, const ValidationOptions& validation,
                           const char* ctx) {
    const std::size_t rows = detail::matrix_rows(op.n_qubits, ctx);
    detail::check_entries(op, rows, ctx);
    std::vector<Complex128> storage;
    const Complex128* U =
        detail::check_unitary_fixing(op.data, rows, validation, ctx, storage).data();
    const double root = std::sqrt(static_cast<double>(rows));
    Amplitudes out(rows * rows);
    for (std::size_t in = 0; in < rows; ++in)
        for (std::size_t o = 0; o < rows; ++o)
            out[in * rows + o] = {U[o * rows + in].real / root, U[o * rows + in].imag / root};
    return out;
}

}  // namespace

LuResult local_unitary_equivalence(const Statevector& psi, const Statevector& phi,
                                   const LuOptions& options) {
    constexpr const char* ctx = "QuantumInfo::local_unitary_equivalence";
    check_options(options, ctx);
    if (psi.n_qubits != phi.n_qubits)
        detail::throw_structure(ctx, "the states must be on the same number of qubits, got " +
                                         std::to_string(psi.n_qubits) + " and " +
                                         std::to_string(phi.n_qubits));
    const int widest = max_lu_qubits(options.qubit_limit);
    if (psi.n_qubits < 1 || psi.n_qubits > widest)
        detail::throw_structure(
            ctx, "the states are on " + std::to_string(psi.n_qubits) + " qubits, not on 1 to " +
                     width_text(widest, options.qubit_limit, LIFTED_MAX_LU_QUBITS));
    const double scale_psi = detail::checked_scale(psi, options.validation, ctx);
    const double scale_phi = detail::checked_scale(phi, options.validation, ctx);
    check_lu_memory(psi.n_qubits, ctx);

    Decision d = decide(detail::strict::to_amplitudes(psi, scale_psi),
                        detail::strict::to_amplitudes(phi, scale_phi), psi.n_qubits, options, ctx);
    LuResult out;
    out.verdict = d.verdict;
    out.reason = d.reason;
    out.detail = std::move(d.detail);
    out.error = d.match.distance;
    if (out.verdict == LuVerdict::Equivalent) {
        out.phase = d.match.phase;
        for (const Mat2& U : d.match.locals) out.locals.push_back(detail::strict::store(U));
    }
    return out;
}

GateLuResult locally_equivalent(const Operator& u1, const Operator& u2,
                                const LuOptions& options) {
    constexpr const char* ctx = "QuantumInfo::locally_equivalent";
    check_options(options, ctx);
    if (u1.n_qubits != u2.n_qubits)
        detail::throw_structure(ctx, "the gates must be on the same number of qubits, got " +
                                         std::to_string(u1.n_qubits) + " and " +
                                         std::to_string(u2.n_qubits));
    const int n = u1.n_qubits, widest = max_lu_qubits(options.qubit_limit) / 2;
    if (n < 1 || n > widest)
        detail::throw_structure(
            ctx, "the gates are on " + std::to_string(n) + " qubits, not on 1 to " +
                     width_text(widest, options.qubit_limit, LIFTED_MAX_LU_QUBITS / 2));
    const Amplitudes psi = gate_amplitudes(u1, options.validation, ctx);
    const Amplitudes phi = gate_amplitudes(u2, options.validation, ctx);
    check_lu_memory(2 * n, ctx);

    Decision d = decide(psi, phi, 2 * n, options, ctx);
    GateLuResult out;
    out.verdict = d.verdict;
    out.reason = d.reason;
    out.detail = std::move(d.detail);
    out.error = d.match.distance;
    if (out.verdict == LuVerdict::Equivalent) {
        out.phase = d.match.phase;
        // V on the inputs of the state of U gives that of U·Vᵀ.
        for (int q = 0; q < n; ++q) {
            out.after.push_back(detail::strict::store(d.match.locals[q]));
            out.before.push_back(
                detail::strict::store(detail::strict::transpose(d.match.locals[n + q])));
        }
    }
    return out;
}

}  // namespace QuantumInfo
}  // namespace lindblad
