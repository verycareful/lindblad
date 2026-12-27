// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

// phase_system.hpp - integer combinations of unknown angles, each known modulo 2π
//
// INTERNAL header (src/, not include/). Include it only from a source file that
// CMakeLists.txt builds with -fno-fast-math -ffp-contract=off.

#include "turns.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace lindblad {
namespace detail {

// Equations Σ_j c[j]·y[j] = b ± e (mod 2π) with integer c, for unknown angles y.
//
// The equations are kept in Hermite normal form, reached by adding integer multiples of one
// to another and by exchanging two. Those steps can be undone in integers, so the form has
// the same solutions as the equations. Dividing would not do: 2y = 0 leaves y = π, which
// y = 0 does not.
//
// In that form each entry above a leading coefficient is at most half of it, which keeps the
// coefficients about as small as the determinants of the equations. An echelon form without
// that lets them grow until they overflow. The angles are exact integers (turns.hpp), since a
// coefficient multiplies the error of the angle it stands by.
//
// Every bound e is carried along as |multiple|·e, so an equation that contradicts the
// others by more than its bound proves that no y meets them all.
class PhaseSystem {
public:
    using Row = std::vector<std::int64_t>;

    // ctx = the public function, named when a coefficient overflows (RuntimeFailure)
    PhaseSystem(int unknowns, const char* ctx);

    // Adds an equation, and returns false when it contradicts those already there.
    //   coefficients = one per unknown
    //   angle, error = b and e, in radians
    bool add(const Row& coefficients, double angle, double error);

    // Fixes the phase angle + Σ_j c[j]·y[j] where the equations leave it open: at 0 when it
    // can have any value, and when it can have d values, 2π/d apart, at the one in
    // (-π/d, π/d]. A value within atol of the open end goes to the other one.
    void choose(const Row& coefficients, double angle, double atol);

    // The values Σ_j c[j]·y[j] still takes over all solutions y are 2π/d apart, and this is
    // d: 1 when the equations fix it. 0 when it takes every value.
    std::int64_t divisor(const Row& coefficients) const;

    // Whether the equations fix every unknown, and so every combination.
    bool complete() const;

    // One solution. An unknown that the equations leave free is 0.
    std::vector<double> solve() const;

private:
    struct Equation {
        Row c;
        Turns b;
        double e = 0.0;
        bool present = false;
    };
    // Subtracts multiples of the rows that start at unknown `first` or later, so that the
    // entry of x at each of those leading coefficients is at most half of it.
    void reduce(Equation& x, std::size_t first) const;
    // The same for the entries at k and beyond of every row above row k.
    void reduce_above(std::size_t k);
    // Reduces x against the rows held and stores what is left as a row of its own. Returns
    // false when nothing is left: then x.b is what the rest of the system makes of 0.
    bool insert(Equation& x);
    std::vector<Turns> solution() const;

    // rows_[k] starts at unknown k, with a positive coefficient there.
    std::vector<Equation> rows_;
    const char* ctx_;
};

}  // namespace detail
}  // namespace lindblad
