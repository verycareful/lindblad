// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// phase_system.cpp - integer combinations of unknown angles, each known modulo 2π
//
// Compiled -fno-fast-math -ffp-contract=off (see the top-level CMakeLists.txt).

#include "phase_system.hpp"

#include "lindblad/constants.hpp"
#include "lindblad/detail/report.hpp"
#include "lindblad/errors.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <utility>

namespace lindblad {
namespace detail {

namespace {

// What rounding adds to an angle on its way in: that of 2π, of a division by it and of the
// remainder, each about eps of at most half a turn.
constexpr double kConversion = 8.0 * std::numeric_limits<double>::epsilon();

// The largest coefficient held. The sum of a coefficient and one product of two for every
// unknown then fits 128 bits.
constexpr std::int64_t kLargest = std::int64_t{1} << 60;

// The integer nearest to x/p, for p > 0.
std::int64_t nearest_quotient(std::int64_t x, std::int64_t p) {
    const std::int64_t q = x / p, left = x % p;
    if (left > p / 2) return q + 1;
    if (left < -(p / 2)) return q - 1;
    return q;
}

void negate(PhaseSystem::Row& c) {
    for (std::int64_t& z : c) z = -z;
}

// x as a coefficient. Refuses one over kLargest.
std::int64_t checked(Int128 x, const char* ctx) {
    const Int128 size = x.negative() ? -x : x;
    if (size.high != 0 || size.low > static_cast<std::uint64_t>(kLargest))
        raise<RuntimeFailure>(ctx, "the phases of the amplitudes depend on each other through "
                                   "integers of more than 60 bits");
    return static_cast<std::int64_t>(x.low);
}

}  // namespace

PhaseSystem::PhaseSystem(int unknowns, const char* ctx)
    : rows_(static_cast<std::size_t>(unknowns)), ctx_(ctx) {}

void PhaseSystem::reduce(Equation& x, std::size_t first) const {
    // The entries under no leading coefficient are small again only once every row is
    // subtracted, and can pass 64 bits on the way. Empty until something is subtracted.
    std::vector<Int128> sum;
    for (std::size_t j = first; j < rows_.size(); ++j) {
        const Equation& row = rows_[j];
        if (!row.present) continue;
        const std::int64_t multiple =
            nearest_quotient(sum.empty() ? x.c[j] : checked(sum[j], ctx_), row.c[j]);
        if (multiple == 0) continue;
        if (sum.empty())
            for (const std::int64_t c : x.c) sum.push_back(to_int128(c));
        for (std::size_t k = j; k < sum.size(); ++k)
            sum[k] = sum[k] - multiple * to_int128(row.c[k]);
        x.b = x.b - multiple * row.b;
        x.e += static_cast<double>(std::abs(multiple)) * row.e;
    }
    for (std::size_t k = 0; k < sum.size(); ++k) x.c[k] = checked(sum[k], ctx_);
}

void PhaseSystem::reduce_above(std::size_t k) {
    for (std::size_t i = 0; i < k; ++i)
        if (rows_[i].present) reduce(rows_[i], k);
}

bool PhaseSystem::insert(Equation& x) {
    for (std::size_t k = 0; k < rows_.size(); ++k) {
        if (x.c[k] == 0) continue;
        Equation& row = rows_[k];
        if (!row.present) {
            if (x.c[k] < 0) {
                negate(x.c);
                x.b = -x.b;
            }
            reduce(x, k + 1);
            row = std::move(x);
            reduce_above(k);
            return true;
        }
        // Euclid's algorithm on the two leading coefficients: the row ends with their
        // greatest common divisor, and x with 0.
        bool changed = false;
        for (;;) {
            reduce(x, k);
            if (x.c[k] == 0) break;
            std::swap(x, row);
            changed = true;
            if (row.c[k] < 0) {
                negate(row.c);
                row.b = -row.b;
            }
        }
        if (changed) reduce_above(k);
    }
    return false;
}

bool PhaseSystem::add(const Row& coefficients, double angle, double error) {
    Equation x{coefficients, to_turns(angle), error + kConversion, true};
    return insert(x) || std::abs(to_radians(x.b)) <= x.e;
}

void PhaseSystem::choose(const Row& coefficients, double angle, double atol) {
    const std::int64_t d = divisor(coefficients);
    if (d == 1) return;
    const Turns start = to_turns(angle);
    Turns target;
    if (d > 1) {
        const std::vector<Turns> y = solution();
        Turns reached = start;
        for (std::size_t j = 0; j < y.size(); ++j) reached = reached + coefficients[j] * y[j];
        // d times the phase is the same for all d values. Its d-th part in (-π/d, π/d] is
        // the one to take. Computed in turns, it stays a value the equations allow: rounded to
        // a double, it would contradict them by d times the rounding.
        const Turns whole = d * reached;
        target = whole.negative() ? -divided(-whole, d) : divided(whole, d);
        if (to_radians(whole) <= -PI + static_cast<double>(d) * atol) {
            constexpr std::uint64_t kOnes = std::numeric_limits<std::uint64_t>::max();
            target = target + divided({kOnes, kOnes}, d);
        }
    }
    Equation x{coefficients, target - start, kConversion, true};
    insert(x);
}

std::int64_t PhaseSystem::divisor(const Row& coefficients) const {
    Equation left{coefficients, {}, 0.0, true};
    reduce(left, 0);
    if (std::all_of(left.c.begin(), left.c.end(), [](std::int64_t c) { return c == 0; }))
        return 1;

    // Adding the row makes the lattice that the rows span d times as dense: the product of
    // the leading coefficients falls by that factor.
    PhaseSystem with = *this;
    if (with.insert(left)) return 0;
    std::int64_t d = 1;
    for (std::size_t k = 0; k < rows_.size(); ++k)
        if (rows_[k].present) d *= rows_[k].c[k] / with.rows_[k].c[k];
    return d;
}

bool PhaseSystem::complete() const {
    for (std::size_t k = 0; k < rows_.size(); ++k)
        if (!rows_[k].present || rows_[k].c[k] != 1) return false;
    return true;
}

std::vector<Turns> PhaseSystem::solution() const {
    std::vector<Turns> y(rows_.size());
    for (std::size_t k = rows_.size(); k-- > 0;) {
        if (!rows_[k].present) continue;
        Turns sum = rows_[k].b;
        for (std::size_t j = k + 1; j < rows_.size(); ++j) sum = sum - rows_[k].c[j] * y[j];
        y[k] = divided(sum, rows_[k].c[k]);
    }
    return y;
}

std::vector<double> PhaseSystem::solve() const {
    std::vector<double> out;
    for (const Turns& y : solution()) out.push_back(to_radians(y));
    return out;
}

}  // namespace detail
}  // namespace lindblad
