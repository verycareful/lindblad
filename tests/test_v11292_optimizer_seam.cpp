// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.29.2 - the edges of the two seam fixes that the 1.1.29.1 pins leave open.
//
// A method can refuse a request before it evaluates anything. The refusal is
// an invalid_argument naming the entry point and the method, and it must say
// what to change: for BOBYQA on a box too narrow for its step, the step and the
// room it has; for any other refusal, the library's own reason. MA-QAOA, whose
// two paths share the same box as QAOA, surfaces it the same way.
//
// uniform_in moves a result equal to hi to the largest double below it. On a
// degenerate range (lo == hi) every draw takes that branch, and there is no
// double strictly inside the range, so the draw must still return the range's
// one value rather than stepping outside it.

#include <gtest/gtest.h>

#include "lindblad/algorithms.hpp"
#include "lindblad/constants.hpp"
#include "lindblad/detail/optimizer.hpp"
#include "lindblad/errors.hpp"
#include "lindblad/operators.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace lindblad;
using namespace lindblad::algorithms;
using namespace lindblad::detail;

namespace {

constexpr const char* kWhere = "V11292OptimizerSeam";

// The text after this marker is FLOP's own reason.
constexpr const char* kReasonMarker = "refused the request before any evaluation: ";

std::string reason_in(const std::string& msg) {
    const auto at = msg.find(kReasonMarker);
    if (at == std::string::npos) return {};
    return msg.substr(at + std::string(kReasonMarker).size());
}

// Three-qubit cost with distinct weights, so nothing about the problem is
// symmetric.
SparsePauliOp cost() {
    return SparsePauliOp::from_list({{"ZZI", Complex128(1.0, 0.0)},
                                     {"IZZ", Complex128(0.5, 0.0)},
                                     {"ZIZ", Complex128(0.25, 0.0)}});
}

}  // namespace

// =============================================================================
// Refusals
// =============================================================================

TEST(V11292OptimizerSeam, TheRefusalOfANarrowBoxNamesTheStepAndTheRoom) {
    // BOBYQA needs each interval at least twice the step wide. The second
    // interval, half-width 0.75, is the only one a step of 1.25 does not fit.
    OptimizerSpec spec;
    spec.backend = OptimizerBackend::Bobyqa;
    spec.max_evaluations = 100;
    spec.xtol_rel = 1e-8;
    spec.initial_step = 1.25;
    spec.lower = {-2.0, -0.5, -2.0};
    spec.upper = {2.0, 1.0, 2.0};

    std::size_t calls = 0;
    const Objective counted = [&calls](std::span<const double>) {
        ++calls;
        return 0.0;
    };
    try {
        (void)minimize(spec, counted, std::vector<double>{0.0, 0.0, 0.0}, kWhere);
        FAIL() << "BOBYQA ran with a step wider than half its box";
    } catch (const InvalidArgument& e) {
        const std::string msg = e.what();
        for (const char* part : {kWhere, "BOBYQA", "initial_step", "1.25", "parameter 1", "0.75"})
            EXPECT_NE(msg.find(part), std::string::npos) << part << " missing: " << msg;
    }
    EXPECT_EQ(calls, 0u);
}

TEST(V11292OptimizerSeam, TheRefusalTellsAStepJustAboveTheLimitFromTheLimit) {
    // The step is one spacing above half the box: the closest pair the check can
    // refuse. The message must still show two different numbers.
    OptimizerSpec spec;
    spec.backend = OptimizerBackend::Bobyqa;
    spec.max_evaluations = 100;
    spec.xtol_rel = 1e-8;
    spec.lower = {-TWO_PI};
    spec.upper = {TWO_PI};
    spec.initial_step = std::nextafter(TWO_PI, std::numeric_limits<double>::max());
    const Objective flat = [](std::span<const double>) { return 0.0; };
    try {
        (void)minimize(spec, flat, std::vector<double>{0.0}, kWhere);
        FAIL() << "BOBYQA ran with a step wider than half its box";
    } catch (const InvalidArgument& e) {
        const std::string msg = e.what();
        const auto number_after = [&msg](const std::string& marker) {
            const std::size_t at = msg.find(marker);
            return at == std::string::npos ? 0.0 : std::stod(msg.substr(at + marker.size()));
        };
        EXPECT_EQ(number_after("it is "), spec.initial_step) << msg;
        EXPECT_EQ(number_after("parameter 0 is "), TWO_PI) << msg;
    }
}

TEST(V11292OptimizerSeam, AStepOfExactlyHalfTheBoxRuns) {
    OptimizerSpec spec;
    spec.backend = OptimizerBackend::Bobyqa;
    spec.max_evaluations = 100;
    spec.xtol_rel = 1e-6;
    spec.initial_step = 1.0;
    spec.lower = {-1.0, -1.0};
    spec.upper = {1.0, 1.0};
    const Objective bowl = [](std::span<const double> x) {
        return (x[0] - 0.25) * (x[0] - 0.25) + (x[1] + 0.5) * (x[1] + 0.5);
    };
    const auto out = minimize(spec, bowl, std::vector<double>{0.0, 0.0}, kWhere);
    EXPECT_NEAR(out.x[0], 0.25, 1e-4);
    EXPECT_NEAR(out.x[1], -0.5, 1e-4);
}

TEST(V11292OptimizerSeam, AnyOtherRefusalCarriesTheLibrarysReason) {
    // A step at the top of a double's range overflows every method's opening
    // points, so each refuses it before the first evaluation.
    for (OptimizerBackend b : {OptimizerBackend::Cobyla, OptimizerBackend::NelderMead,
                               OptimizerBackend::Bobyqa}) {
        SCOPED_TRACE(std::string(optimizer_name(b)));
        OptimizerSpec spec;
        spec.backend = b;
        spec.max_evaluations = 100;
        spec.xtol_rel = 1e-8;
        spec.initial_step = std::numeric_limits<double>::max();
        std::size_t calls = 0;
        const Objective counted = [&calls](std::span<const double>) {
            ++calls;
            return 0.0;
        };
        const double big = std::numeric_limits<double>::max() / 2.0;
        try {
            (void)minimize(spec, counted, std::vector<double>{big, 0.0}, kWhere);
            ADD_FAILURE() << "a step that overflows the opening points ran";
        } catch (const InvalidArgument& e) {
            const std::string msg = e.what();
            EXPECT_NE(msg.find(kWhere), std::string::npos) << msg;
            EXPECT_NE(msg.find(optimizer_name(b)), std::string::npos) << msg;
            EXPECT_NE(reason_in(msg).find("initial_step"), std::string::npos) << msg;
        }
        EXPECT_EQ(calls, 0u);
    }
}

TEST(V11292OptimizerSeam, TheObjectivesOwnInvalidArgumentIsNotCalledARefusal) {
    // The objective's exception and FLOP's refusal have the same type. Only a
    // refusal made before the first evaluation is the library's.
    for (OptimizerBackend b : {OptimizerBackend::Cobyla, OptimizerBackend::NelderMead,
                               OptimizerBackend::Bobyqa}) {
        SCOPED_TRACE(std::string(optimizer_name(b)));
        OptimizerSpec spec;
        spec.backend = b;
        spec.max_evaluations = 100;
        spec.xtol_rel = 1e-8;
        spec.initial_step = 0.5;
        const Objective thrower = [](std::span<const double>) -> double {
            throw std::invalid_argument("the circuit is malformed");
        };
        try {
            (void)minimize(spec, thrower, std::vector<double>{0.0, 0.0}, kWhere);
            ADD_FAILURE() << "the exception was swallowed";
        } catch (const std::invalid_argument& e) {
            EXPECT_STREQ(e.what(), "the circuit is malformed");
        }
    }
}

TEST(V11292OptimizerSeam, MaqaoaBobyqaWithAStepTooWideForTheBoxIsAnInvalidArgument) {
    // MA-QAOA's box is 4pi wide on both paths, so a 7 rad step does not fit.
    for (bool layerwise : {false, true}) {
        SCOPED_TRACE(layerwise ? "layerwise" : "full");
        MAQAOA m;
        m.options.optimizer = "BOBYQA";
        m.options.layerwise = layerwise;
        m.options.p = 2;
        m.options.seed = 11292;
        m.options.max_iterations = 40;
        m.options.initial_step = 7.0;
        try {
            (void)m.optimize(cost());
            ADD_FAILURE() << "BOBYQA ran with a step wider than half its box";
        } catch (const std::invalid_argument& e) {
            const std::string msg = e.what();
            EXPECT_NE(msg.find("MAQAOA::optimize"), std::string::npos) << msg;
            EXPECT_NE(msg.find("BOBYQA"), std::string::npos) << msg;
        }
    }
}

// =============================================================================
// uniform_in
// =============================================================================

TEST(V11292UniformDraw, ADegenerateRangeReturnsItsOneValue) {
    std::mt19937_64 rng(11292);
    for (int i = 0; i < 4096; ++i) {
        const double got = uniform_in(rng, PI, PI);
        ASSERT_EQ(std::bit_cast<std::uint64_t>(got), std::bit_cast<std::uint64_t>(PI))
            << "draw " << i;
    }
}
