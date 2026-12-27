// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.33.2 - the limit on what a QuditMPS may discard, and the qudit
// algorithms that run on one (#187).
//
// The losses are known in closed form. A register pair in the state
// sum_x |x>|f(x)> / sqrt(N) has one equal Schmidt weight per distinct value of
// f across the cut between the registers, so a cap of chi keeps chi / rank of
// the state there.

#include <gtest/gtest.h>

#include "lindblad/algorithms.hpp"
#include "lindblad/constants.hpp"
#include "lindblad/errors.hpp"
#include "lindblad/qudit/qudit_gates.hpp"
#include "lindblad/qudit/qudit_mps.hpp"
#include "lindblad/qudit/qudit_statevector.hpp"
#include "v11311_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace lindblad;
using namespace lindblad::algorithms;
using v11311::contains;
using v11311::expect_message;
using v11311::thrown;
using v11311::WarningCapture;

namespace {

constexpr std::uint64_t kSeed = 11;
constexpr int kD = 3;
// A generous multiple of machine epsilon for a loss built from a few splits.
constexpr double kTol = 1e4 * std::numeric_limits<double>::epsilon();

int count_loss(const std::vector<std::string>& messages) {
    return static_cast<int>(std::count_if(
        messages.begin(), messages.end(),
        [](const std::string& m) { return contains(m, "truncation"); }));
}

// Entangles neighbours (q, q+1) maximally: Fourier on q, then a controlled
// add. On fresh qudits the bond needs kD, so a cap of 1 loses 1 - 1/kD.
void entangle(QuditMPS& chain, int q) {
    chain.apply_1qudit(q, qudit_gates::qft_matrix(chain.d));
    chain.apply_2qudit_adjacent(q, qudit_gates::cadd_matrix(chain.d, 1));
}

constexpr double kPairLoss = 1.0 - 1.0 / kD;

QuditStatevector entangled_pair() {
    QuditStatevector sv(2, kD);
    sv.apply_1qudit(0, qudit_gates::qft_matrix(kD));
    sv.apply_2qudit(0, 1, qudit_gates::cadd_matrix(kD, 1));
    return sv;
}

// f(x) = x with digit 0 cleared: its period is (1, 0, ..., 0), and it takes
// d^(n-1) distinct values.
std::vector<int> clear_first(std::vector<int> x) {
    x[0] = 0;
    return x;
}

QuditMPSOptions options(int cap, double max_loss, LossResponse response) {
    QuditMPSOptions o;
    o.max_bond_dim = cap;
    o.max_loss = max_loss;
    o.loss_response = response;
    return o;
}

} // namespace

// =============================================================================
// The chain
// =============================================================================

TEST(V11332QuditMpsLoss, ATruncatedChainWarnsOnceWhenItPassesTheLimit) {
    WarningCapture warnings;
    QuditMPS chain(4, kD, /*max_bond_dim=*/1);
    entangle(chain, 0);
    EXPECT_NEAR(chain.discarded_share(), kPairLoss, kTol);
    ASSERT_EQ(count_loss(warnings.messages()), 1);
    expect_message(std::runtime_error(warnings.messages().front()),
                   {"QuditMPS::apply_2qudit_adjacent", "max_loss = 0.01", "max_bond_dim"});

    entangle(chain, 2);
    EXPECT_NEAR(chain.discarded_share(), 1.0 - 1.0 / (kD * kD), kTol);
    EXPECT_EQ(count_loss(warnings.messages()), 1);
}

TEST(V11332QuditMpsLoss, AnExactChainSaysNothing) {
    WarningCapture warnings;
    QuditMPS chain(4, kD, kD);
    chain.max_loss = MPS_LOSS_STRICT;
    chain.loss_response = LossResponse::Throw;
    entangle(chain, 0);
    entangle(chain, 2);
    EXPECT_LE(chain.discarded_share(), kTol);
    EXPECT_EQ(count_loss(warnings.messages()), 0);
}

TEST(V11332QuditMpsLoss, ThrowNamesTheOperationThatPassedTheLimit) {
    QuditMPS chain(4, kD, 1);
    chain.loss_response = LossResponse::Throw;
    // One pair stays under this limit and two do not.
    chain.max_loss = 0.8;
    entangle(chain, 0);
    chain.apply_1qudit(2, qudit_gates::qft_matrix(kD));
    const auto e = thrown<RuntimeFailure>([&] {
        chain.apply_2qudit(2, 3, qudit_gates::cadd_matrix(kD, 1));
    });
    ASSERT_TRUE(e.has_value());
    expect_message(*e, {"QuditMPS::apply_2qudit", "max_loss = 0.8"});
    // The operation completed: the chain is the truncated one, and usable.
    EXPECT_NEAR(chain.discarded_share(), 1.0 - 1.0 / (kD * kD), kTol);
}

TEST(V11332QuditMpsLoss, IgnoreSaysNothingAndKeepsTheFigure) {
    WarningCapture warnings;
    QuditMPS chain(2, kD, 1);
    chain.loss_response = LossResponse::Ignore;
    entangle(chain, 0);
    EXPECT_TRUE(warnings.messages().empty());
    EXPECT_NEAR(chain.discarded_share(), kPairLoss, kTol);
}

TEST(V11332QuditMpsLoss, ALossEqualToTheLimitIsAccepted) {
    QuditMPS probe(2, kD, 1);
    probe.loss_response = LossResponse::Ignore;
    entangle(probe, 0);

    QuditMPS chain(2, kD, 1);
    chain.loss_response = LossResponse::Throw;
    chain.max_loss = probe.discarded_share();
    EXPECT_NO_THROW(entangle(chain, 0));
}

TEST(V11332QuditMpsLoss, ARaisedLimitIsReportedAgain) {
    WarningCapture warnings;
    QuditMPS chain(4, kD, 1);
    entangle(chain, 0);
    chain.max_loss = 0.8;
    entangle(chain, 2);
    EXPECT_EQ(count_loss(warnings.messages()), 2);
}

TEST(V11332QuditMpsLoss, NewTensorsStartAFreshLoss) {
    WarningCapture warnings;
    QuditMPS chain(2, kD, 1);
    entangle(chain, 0);
    chain.set_tensors(QuditMPS(2, kD, 1).tensors());
    EXPECT_EQ(chain.discarded_share(), 0.0);
    flush_warnings();
    entangle(chain, 0);
    EXPECT_EQ(count_loss(warnings.messages()), 2);
}

TEST(V11332QuditMpsLoss, TheLossOutlivesACollapse) {
    QuditMPS chain(2, kD, 1);
    chain.loss_response = LossResponse::Ignore;
    entangle(chain, 0);
    std::mt19937_64 rng(kSeed);
    (void)chain.measure_qudit(0, rng);
    EXPECT_FALSE(chain.fidelity_estimate().has_value());
    EXPECT_NEAR(chain.discarded_share(), kPairLoss, kTol);
}

TEST(V11332QuditMpsLoss, EveryOperationThatSplitsIsChecked) {
    const auto wide = [] {
        QuditMPS chain(2, kD, kD);
        entangle(chain, 0);
        chain.max_bond_dim = 1;
        chain.loss_response = LossResponse::Throw;
        return chain;
    };
    const auto phase = [](const std::vector<int>&) { return Complex128(1.0, 0.0); };
    const auto zero = [](int) { return 0; };
    {
        auto c = wide();
        const auto e = thrown<RuntimeFailure>([&] { c.apply_phase_oracle(phase); });
        if (e) expect_message(*e, {"QuditMPS::apply_phase_oracle"});
    }
    {
        auto c = wide();
        const auto e = thrown<RuntimeFailure>([&] { c.apply_function_oracle(1, 1, zero); });
        if (e) expect_message(*e, {"QuditMPS::apply_function_oracle"});
    }
    {
        auto c = wide();
        const auto e = thrown<RuntimeFailure>([&] { c.left_canonicalize(); });
        if (e) expect_message(*e, {"QuditMPS::left_canonicalize"});
    }
    {
        auto c = wide();
        const auto e = thrown<RuntimeFailure>([&] { c.right_canonicalize(); });
        if (e) expect_message(*e, {"QuditMPS::right_canonicalize"});
    }
}

TEST(V11332QuditMpsLoss, BuildingFromAStatevectorIsLimitedToo) {
    const QuditStatevector sv = entangled_pair();
    {
        WarningCapture warnings;
        const QuditMPS chain(sv, 1);
        EXPECT_NEAR(chain.discarded_share(), kPairLoss, kTol);
        EXPECT_EQ(count_loss(warnings.messages()), 1);
    }
    {
        WarningCapture warnings;
        const QuditMPS chain(sv, 1, MPS_DEFAULT_CUTOFF, MPS_LOSS_DEFAULT,
                             LossResponse::Ignore);
        EXPECT_EQ(chain.loss_response, LossResponse::Ignore);
        EXPECT_TRUE(warnings.messages().empty());
    }
    EXPECT_TRUE(thrown<RuntimeFailure>([&] {
        QuditMPS(sv, 1, MPS_DEFAULT_CUTOFF, MPS_LOSS_DEFAULT, LossResponse::Throw);
    }).has_value());
}

TEST(V11332QuditMpsLoss, ALimitOutsideTheRangeIsRefusedBeforeTheChainChanges) {
    for (const double bad : {-0.1, 1.1, std::numeric_limits<double>::quiet_NaN()}) {
        QuditMPS chain(2, kD, kD);
        chain.apply_1qudit(0, qudit_gates::qft_matrix(kD));
        chain.max_loss = bad;
        const auto e = thrown<InvalidArgument>([&] {
            chain.apply_2qudit_adjacent(0, qudit_gates::cadd_matrix(kD, 1));
        });
        if (e) expect_message(*e, {"max_loss must be in [0, 1]"});
        EXPECT_EQ(chain.svd_call_count(), 0u);
    }
}

// =============================================================================
// The algorithms
// =============================================================================

// 3^4 / 3 = 27 distinct values: a cap of 9 keeps a third at the middle cut.
TEST(V11332QuditAlgorithmLoss, SimonReportsWhatItsCapDiscards) {
    constexpr int n = 4;
    constexpr int kCap = 9;
    WarningCapture warnings;
    const auto r = QuditSimon::solve(n, kD, clear_first, 3, kSeed, QuditBackend::MPS, nullptr,
                                     options(kCap, MPS_LOSS_DEFAULT, LossResponse::Warn));
    EXPECT_NEAR(r.loss, 1.0 - 9.0 / 27.0, kTol);
    ASSERT_EQ(count_loss(warnings.messages()), 1);
    EXPECT_TRUE(contains(warnings.messages().front(), "QuditSimon::solve"));
}

// Two calls with the same loss produce the same message, and each one is
// delivered rather than the second becoming a repeat count. The messages are
// read only after both, because reading them flushes.
TEST(V11332QuditAlgorithmLoss, EveryCallThatLosesTooMuchWarns) {
    WarningCapture warnings;
    for (int call = 0; call < 2; ++call) {
        (void)QuditSimon::solve(4, kD, clear_first, 3, kSeed, QuditBackend::MPS, nullptr,
                                options(9, MPS_LOSS_DEFAULT, LossResponse::Warn));
    }
    EXPECT_EQ(count_loss(warnings.messages()), 2);
    EXPECT_EQ(warnings.count("repeated"), 0u);
}

// 2^7 = 128 distinct values under the default cap of 64: half the state.
TEST(V11332QuditAlgorithmLoss, SimonPassesTheDefaultCapAndAWiderOneCuresIt) {
    constexpr int n = 7;
    const auto identity = [](const std::vector<int>& x) { return x; };
    {
        WarningCapture warnings;
        const auto r = QuditSimon::solve(n, 2, identity, 0, kSeed, QuditBackend::MPS);
        EXPECT_NEAR(r.loss, 0.5, kTol);
        EXPECT_EQ(count_loss(warnings.messages()), 1);
    }
    {
        WarningCapture warnings;
        const auto r = QuditSimon::solve(n, 2, identity, 0, kSeed, QuditBackend::MPS, nullptr,
                                         options(128, MPS_LOSS_STRICT, LossResponse::Throw));
        EXPECT_LE(r.loss, kTol);
        EXPECT_EQ(count_loss(warnings.messages()), 0);
    }
}

// Each algorithm on a problem that needs more than one bond. Bernstein-Vazirani
// and phase estimation keep a product state, so they lose nothing at any cap.
TEST(V11332QuditAlgorithmLoss, EveryAlgorithmTakesTheOptionsAndCarriesTheLoss) {
    const auto ignore = options(1, MPS_LOSS_DEFAULT, LossResponse::Ignore);
    const auto refuse = options(1, MPS_LOSS_DEFAULT, LossResponse::Throw);
    constexpr auto kMps = QuditBackend::MPS;
    // f(x) = x0 * x1 + x2 mod 3 is balanced and entangles digits 0 and 1.
    const auto f = [](const std::vector<int>& x) { return (x[0] * x[1] + x[2]) % kD; };
    const auto marked = [](const std::vector<int>& x) { return x[0] == x[1]; };

    WarningCapture warnings;
    EXPECT_GT(QuditDeutschJozsa::solve(3, kD, f, kSeed, kMps, nullptr, ignore).loss,
              MPS_LOSS_DEFAULT);
    EXPECT_GT(QuditGrover::search(2, kD, {1, 2}, 1, 2, kSeed, kMps, nullptr, ignore).loss,
              MPS_LOSS_DEFAULT);
    EXPECT_GT(QuditGrover::search_with_oracle(2, kD, marked, 1, 2, kSeed, kMps, nullptr,
                                              ignore).loss,
              MPS_LOSS_DEFAULT);
    const QuditAffineOracle affine{{{0, 0}, {0, 1}}, {0, 0}};
    EXPECT_GT(QuditSimon::solve(affine, kD, 3, kSeed, kMps, nullptr, ignore).loss,
              MPS_LOSS_DEFAULT);
    EXPECT_TRUE(warnings.messages().empty());

    EXPECT_TRUE(thrown<RuntimeFailure>([&] {
        QuditDeutschJozsa::solve(3, kD, f, kSeed, kMps, nullptr, refuse);
    }).has_value());
    EXPECT_TRUE(thrown<RuntimeFailure>([&] {
        QuditGrover::search(2, kD, {1, 2}, 1, 2, kSeed, kMps, nullptr, refuse);
    }).has_value());
    EXPECT_TRUE(thrown<RuntimeFailure>([&] {
        QuditSimon::solve(affine, kD, 3, kSeed, kMps, nullptr, refuse);
    }).has_value());

    const auto bv = QuditBernsteinVazirani::solve({1, 0, 2}, kD, 1, kSeed, kMps, nullptr, refuse);
    EXPECT_EQ(bv.secret, (std::vector<int>{1, 0, 2}));
    EXPECT_LE(bv.loss, kTol);
    // diag(1, w, w^2) with w = exp(2 pi i / 3): |1> has the phase 1/3.
    std::vector<Complex128> phases(kD * kD, Complex128(0, 0));
    for (int k = 0; k < kD; ++k)
        phases[k * kD + k] = Complex128(std::cos(TWO_PI * k / kD), std::sin(TWO_PI * k / kD));
    const auto qpe = QuditPhaseEstimation::estimate(
        2, kD, phases,
        {Complex128(0, 0), Complex128(1, 0), Complex128(0, 0)}, kSeed, kMps, nullptr, refuse);
    EXPECT_LE(qpe.loss, kTol);
    const QuditAffineOracle line{{{1, 2}}, {0}};
    EXPECT_LE(QuditDeutschJozsa::solve(line, kD, kSeed, kMps, nullptr, refuse).loss, kTol);
}

TEST(V11332QuditAlgorithmLoss, BadOptionsAreRefusedOnEveryBackend) {
    const auto bad_loss = options(64, 1.5, LossResponse::Warn);
    const auto bad_cap = options(0, MPS_LOSS_DEFAULT, LossResponse::Warn);
    for (const auto backend : {QuditBackend::STATEVECTOR, QuditBackend::MPS}) {
        for (const auto& bad : {bad_loss, bad_cap}) {
            EXPECT_TRUE(thrown<InvalidArgument>([&] {
                QuditBernsteinVazirani::solve({1}, kD, 1, kSeed, backend, nullptr, bad);
            }).has_value());
            EXPECT_TRUE(thrown<InvalidArgument>([&] {
                QuditSimon::solve(2, kD, clear_first, 3, kSeed, backend, nullptr, bad);
            }).has_value());
        }
    }
}

// Both Grover entry points run one search, and each names itself in the warning
// and in the refusal.
TEST(V11332QuditAlgorithmLoss, GroverNamesTheEntryPointThatWasCalled) {
    const std::vector<int> target{1, 2};
    const auto marked = [&](const std::vector<int>& x) { return x == target; };
    const auto search = [&](const QuditMPSOptions& o) {
        (void)QuditGrover::search(2, kD, target, 1, 2, kSeed, QuditBackend::MPS, nullptr, o);
    };
    const auto with_oracle = [&](const QuditMPSOptions& o) {
        (void)QuditGrover::search_with_oracle(2, kD, marked, 1, 2, kSeed, QuditBackend::MPS,
                                              nullptr, o);
    };
    const auto check = [](const auto& call, const std::string& name) {
        SCOPED_TRACE(name);
        WarningCapture warnings;
        call(options(1, MPS_LOSS_DEFAULT, LossResponse::Warn));
        ASSERT_EQ(count_loss(warnings.messages()), 1);
        EXPECT_TRUE(contains(warnings.messages().front(), name + ": truncation"));
        const auto e = thrown<InvalidArgument>(
            [&] { call(options(0, MPS_LOSS_DEFAULT, LossResponse::Warn)); });
        ASSERT_TRUE(e.has_value());
        expect_message(*e, {name + ": max_bond_dim"});
    };
    check(search, "QuditGrover::search");
    check(with_oracle, "QuditGrover::search_with_oracle");
}

TEST(V11332QuditAlgorithmLoss, AnExactBackendHasNoLoss) {
    EXPECT_EQ(QuditSimon::solve(2, kD, clear_first, 3, kSeed).loss, 0.0);
}
