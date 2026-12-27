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

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <utility>

namespace lindblad {
namespace detail {

namespace {

// What rounding adds to an angle in one step: 2π itself is off by about eps, times the few
// turns that are taken off.
constexpr double kStepRounding = 8.0 * std::numeric_limits<double>::epsilon();

// The multiple of p nearest to x, over p, for p > 0.
std::int64_t nearest_quotient(std::int64_t x, std::int64_t p) {
    const std::int64_t twice = 2 * x + p;
    const std::int64_t q = twice / (2 * p);
    return twice % (2 * p) < 0 ? q - 1 : q;
}

}  // namespace

PhaseSystem::PhaseSystem(int unknowns) : rows_(static_cast<std::size_t>(unknowns)) {}

void PhaseSystem::subtract(Equation& x, std::int64_t multiple, const Equation& y) {
    if (multiple == 0) return;
    for (std::size_t j = 0; j < x.c.size(); ++j) x.c[j] -= multiple * y.c[j];
    const double size = static_cast<double>(std::abs(multiple));
    x.b = std::remainder(x.b - static_cast<double>(multiple) * y.b, TWO_PI);
    x.e += size * (y.e + kStepRounding);
}

bool PhaseSystem::insert(Equation& x) {
    for (std::size_t k = 0; k < rows_.size(); ++k) {
        if (x.c[k] == 0) continue;
        Equation& row = rows_[k];
        // Euclid's algorithm on the two leading coefficients: the row ends with their
        // greatest common divisor, and x with 0.
        while (row.present && x.c[k] != 0) {
            subtract(x, nearest_quotient(x.c[k], row.c[k]), row);
            if (x.c[k] == 0) break;
            std::swap(x, row);
            if (row.c[k] < 0) {
                for (std::int64_t& c : row.c) c = -c;
                row.b = -row.b;
            }
        }
        if (x.c[k] == 0) {
            // Smaller coefficients keep those of later steps small.
            for (std::size_t j = k + 1; j < rows_.size(); ++j)
                if (rows_[j].present)
                    subtract(row, nearest_quotient(row.c[j], rows_[j].c[j]), rows_[j]);
            continue;
        }
        if (x.c[k] < 0) {
            for (std::int64_t& c : x.c) c = -c;
            x.b = -x.b;
        }
        row = std::move(x);
        return true;
    }
    return false;
}

bool PhaseSystem::add(const Row& coefficients, double angle, double error) {
    Equation x{coefficients, std::remainder(angle, TWO_PI), error + kStepRounding, true};
    return insert(x) || std::abs(x.b) <= x.e;
}

std::int64_t PhaseSystem::divisor(const Row& coefficients) const {
    Row left = coefficients;
    bool whole = true;
    for (std::size_t k = 0; k < rows_.size() && whole; ++k) {
        if (left[k] == 0) continue;
        whole = rows_[k].present && left[k] % rows_[k].c[k] == 0;
        if (!whole) break;
        const std::int64_t q = left[k] / rows_[k].c[k];
        for (std::size_t j = k; j < left.size(); ++j) left[j] -= q * rows_[k].c[j];
    }
    if (whole) return 1;

    // Adding the row makes the lattice that the rows span d times as dense: the product of
    // the leading coefficients falls by that factor.
    PhaseSystem with = *this;
    Equation x{coefficients, 0.0, 0.0, true};
    if (with.insert(x)) return 0;
    std::int64_t d = 1, rest = 1;
    for (std::size_t k = 0; k < rows_.size(); ++k) {
        if (!rows_[k].present) continue;
        d *= rows_[k].c[k];
        rest *= with.rows_[k].c[k];
    }
    return d / rest;
}

bool PhaseSystem::complete() const {
    for (std::size_t k = 0; k < rows_.size(); ++k)
        if (!rows_[k].present || rows_[k].c[k] != 1) return false;
    return true;
}

std::vector<double> PhaseSystem::solve() const {
    std::vector<double> y(rows_.size());
    for (std::size_t k = rows_.size(); k-- > 0;) {
        if (!rows_[k].present) continue;
        double sum = rows_[k].b;
        for (std::size_t j = k + 1; j < rows_.size(); ++j)
            sum -= static_cast<double>(rows_[k].c[j]) * y[j];
        y[k] = std::remainder(sum / static_cast<double>(rows_[k].c[k]), TWO_PI);
    }
    return y;
}

}  // namespace detail
}  // namespace lindblad
