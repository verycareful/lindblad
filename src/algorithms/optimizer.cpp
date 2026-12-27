// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// =============================================================================
// optimizer - FLOP's minimisers behind the seam declared in
//             lindblad/detail/optimizer.hpp
// =============================================================================
//
// Every method is driven the same way: the seam wraps the caller's objective
// in a tracker that counts calls, checks every returned value by bit pattern,
// and remembers the best finite feasible point, then hands the tracker to the
// library. The library's own answer is used when it is finite; the tracker's
// is the fallback for a run that a non-finite value ended, which returns
// nothing.

#include "lindblad/detail/optimizer.hpp"
#include "lindblad/detail/report.hpp"
#include "lindblad/detail/text.hpp"
#include "lindblad/errors.hpp"
#include "lindblad/types.hpp"
#include "lindblad/validation.hpp"

#include <array>
#include <cstddef>
#include <exception>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

#include <flop/bobyqa.hpp>
#include <flop/cobyla.hpp>
#include <flop/nelder_mead.hpp>

namespace lindblad::detail {

namespace {

constexpr std::array<std::string_view, 3> kNames = {
    "COBYLA",       // OptimizerBackend::Cobyla
    "NELDER_MEAD",  // OptimizerBackend::NelderMead
    "BOBYQA",       // OptimizerBackend::Bobyqa
};

// =============================================================================
// Tracker - the objective as the library sees it
// =============================================================================

// Wraps the caller's objective. Counts evaluations, records the best finite
// point inside the box, and on a non-finite value remembers the event so the
// seam can end the run and report it. An exception from the objective passes
// straight through.
struct Tracker {
    const Objective& objective;
    const OptimizerSpec& spec;
    std::vector<double> best_x;
    double best_f = quiet_nan_strict();
    bool have_best = false;
    int evaluations = 0;
    bool saw_non_finite = false;

    Tracker(const Objective& f, const OptimizerSpec& s) : objective(f), spec(s) {}

    bool feasible(std::span<const double> x) const noexcept {
        if (spec.lower.empty()) return true;
        for (std::size_t i = 0; i < x.size(); ++i)
            if (x[i] < spec.lower[i] || x[i] > spec.upper[i]) return false;
        return true;
    }

    // One evaluation. Returns the value for the library. A non-finite value
    // is reported through saw_non_finite and returned as is; the caller
    // ends the run on it.
    double evaluate(std::span<const double> x) {
        ++evaluations;
        const double f = objective(x);
        if (!is_finite_strict(f)) {
            saw_non_finite = true;
            return f;
        }
        if ((!have_best || f < best_f) && feasible(x)) {
            best_x.assign(x.begin(), x.end());
            best_f = f;
            have_best = true;
        }
        return f;
    }
};

// The exception that unwinds FLOP when the objective produced a non-finite
// value. FLOP throws std::runtime_error itself on seeing a NaN, but only where
// the consuming build's floating-point flags let the NaN reach its check (see
// FLOP's documentation on -ffinite-math-only). The seam decides from its own
// bit-pattern check so the contract does not depend on those flags, and
// unwinds with a type of its own so that FLOP's runtime_error, if it ever
// fires first, is not mistaken for the seam's.
struct NonFiniteStop final : std::exception {
    const char* what() const noexcept override { return "non-finite objective"; }
};

// =============================================================================
// Request validation
// =============================================================================

void validate(const OptimizerSpec& spec, std::span<const double> x0, const char* where) {
    const std::string prefix = std::string(where) + ": ";
    if (x0.empty())
        throw std::invalid_argument(prefix + "the parameter vector is empty");
    for (double v : x0)
        if (!is_finite_strict(v))
            throw std::invalid_argument(prefix + "the initial parameters contain a "
                                                 "non-finite value");
    if (spec.max_evaluations <= 0)
        throw std::invalid_argument(prefix + "max_iterations must be positive (got " +
                                    std::to_string(spec.max_evaluations) + ")");
    if (!is_finite_strict(spec.xtol_rel) || spec.xtol_rel < 0.0)
        throw std::invalid_argument(prefix + "convergence_threshold must be finite and "
                                             "non-negative");
    if (!is_finite_strict(spec.initial_step) || !(spec.initial_step > 0.0))
        throw std::invalid_argument(prefix + "initial_step must be positive and finite");
    if (spec.lower.size() != spec.upper.size())
        throw std::invalid_argument(prefix + "lower and upper bounds differ in size");
    if (!spec.lower.empty()) {
        if (spec.lower.size() != x0.size())
            throw std::invalid_argument(prefix + "bounds have " +
                                        std::to_string(spec.lower.size()) + " entries for " +
                                        std::to_string(x0.size()) + " parameters");
        for (std::size_t i = 0; i < x0.size(); ++i) {
            if (!is_finite_strict(spec.lower[i]) || !is_finite_strict(spec.upper[i]))
                throw std::invalid_argument(prefix + "a bound is non-finite");
            if (!(spec.lower[i] < spec.upper[i]))
                throw std::invalid_argument(prefix + "lower bound is not below upper bound "
                                                     "at parameter " + std::to_string(i));
            if (x0[i] < spec.lower[i] || x0[i] > spec.upper[i])
                throw std::invalid_argument(prefix + "initial parameter " + std::to_string(i) +
                                            " lies outside its bounds");
        }
    }
}

// =============================================================================
// Outcome assembly
// =============================================================================

// Combine what the library returned with what the tracker saw. The library's
// point wins when it reported a finite value; otherwise the tracker's best
// finite feasible point is the answer, and if there is none the run produced
// nothing a caller could use, which is an error rather than a result.
OptimizerOutcome finish(const Tracker& tracker, std::optional<std::span<const double>> lib_x,
                        double lib_f, bool stopped_on_tolerance, bool hit_cap,
                        std::string status, const char* where) {
    OptimizerOutcome out;
    out.evaluations = tracker.evaluations;
    out.saw_non_finite = tracker.saw_non_finite;
    out.hit_evaluation_cap = hit_cap;
    out.status = std::move(status);

    if (lib_x && is_finite_strict(lib_f)) {
        out.x.assign(lib_x->begin(), lib_x->end());
        out.f = lib_f;
    } else if (tracker.have_best) {
        out.x = tracker.best_x;
        out.f = tracker.best_f;
    } else {
        throw std::runtime_error(std::string(where) + ": the optimiser produced no finite "
                                 "objective value (" + out.status + ", " +
                                 std::to_string(tracker.evaluations) + " evaluations)");
    }
    out.converged = stopped_on_tolerance && !tracker.saw_non_finite && is_finite_strict(out.f);
    return out;
}

// =============================================================================
// FLOP
// =============================================================================

// BOBYQA opens with points one step either side of the start, so each interval
// must hold two steps. A box wider than the largest double may give an infinite
// half-width, which no finite step exceeds, so such a box is accepted. The
// message prints both numbers with max_digits10 digits, so a step just above the
// limit never reads as equal to it.
void check_bobyqa_box(const OptimizerSpec& spec, const char* where) {
    const auto number = [](double v) {
        return double_text(v, std::numeric_limits<double>::max_digits10);
    };
    for (std::size_t i = 0; i < spec.lower.size(); ++i) {
        const double half_width = 0.5 * spec.upper[i] - 0.5 * spec.lower[i];
        if (half_width < spec.initial_step)
            raise<InvalidArgument>(
                where, "BOBYQA needs initial_step to be at most half the width of every "
                       "parameter's bounds; it is " + number(spec.initial_step) +
                       " and half the width at parameter " + std::to_string(i) + " is " +
                       number(half_width) + ". Lower initial_step.");
    }
}

// Runs one FLOP method.
//   method = the call into FLOP: (objective, x0, options) -> flop::Result
//   opts   = that method's options at their defaults; the shared fields are
//            filled in from spec here
template <class Method, class Options>
OptimizerOutcome run_flop(Method method, Options opts, const OptimizerSpec& spec,
                          const Objective& objective, std::span<const double> x0,
                          const char* where) {
    Tracker tracker(objective, spec);

    opts.stopping.max_evaluations = static_cast<std::size_t>(spec.max_evaluations);
    opts.stopping.xtol_rel = spec.xtol_rel;
    opts.initial_step = spec.initial_step;
    if (!spec.lower.empty()) opts.bounds = flop::Bounds::box(spec.lower, spec.upper);

    auto f = [&tracker](std::span<const double> x) -> double {
        const double v = tracker.evaluate(x);
        if (tracker.saw_non_finite) throw NonFiniteStop{};
        return v;
    };
    const std::string method_name = "FLOP " + std::string(optimizer_name(spec.backend));

    try {
        const flop::Result r = method(f, x0, opts);
        const bool on_tolerance = flop::converged(r.status);
        const bool cap = r.status == flop::Status::MaxEvaluationsReached;
        return finish(tracker, std::span<const double>(r.x), r.f, on_tolerance, cap,
                      method_name + " " + std::string(flop::to_string(r.status)), where);
    } catch (const NonFiniteStop&) {
        return finish(tracker, std::nullopt, quiet_nan_strict(), false, false,
                      method_name + " stopped on a non-finite objective value", where);
    } catch (const std::invalid_argument& e) {
        // FLOP refuses a request only before its first evaluation. Once the
        // objective has been called, the exception is the objective's own.
        if (tracker.evaluations > 0) throw;
        raise<InvalidArgument>(where, method_name +
                                          " refused the request before any evaluation: " +
                                          e.what());
    }
}

}  // namespace

// =============================================================================
// Public seam
// =============================================================================

std::string_view optimizer_name(OptimizerBackend backend) noexcept {
    return kNames[static_cast<std::size_t>(backend)];
}

std::span<const std::string_view> optimizer_names() noexcept { return kNames; }

bool parse_optimizer_name(std::string_view name, OptimizerBackend& out) noexcept {
    for (std::size_t i = 0; i < kNames.size(); ++i) {
        if (name == kNames[i]) {
            out = static_cast<OptimizerBackend>(i);
            return true;
        }
    }
    return false;
}

OptimizerBackend resolve_optimizer(const std::string& name, const char* where) {
    OptimizerBackend backend = OptimizerBackend::Cobyla;
    if (!parse_optimizer_name(name, backend)) {
        std::string known;
        for (std::string_view k : kNames) {
            if (!known.empty()) known += ", ";
            known += k;
        }
        emit_warning(std::string(where) + ": unknown optimizer '" + name +
                     "', defaulting to COBYLA (known: " + known + ")");
        backend = OptimizerBackend::Cobyla;
    }
    return backend;
}

OptimizerOutcome minimize(const OptimizerSpec& spec, const Objective& objective,
                          std::span<const double> x0, const char* where) {
    validate(spec, x0, where);
    switch (spec.backend) {
        case OptimizerBackend::Cobyla:
            return run_flop(
                [](auto& f, std::span<const double> x, const flop::cobyla::Options& o) {
                    return flop::cobyla::minimize(f, x, o);
                },
                flop::cobyla::Options{}, spec, objective, x0, where);
        case OptimizerBackend::NelderMead:
            return run_flop(
                [](auto& f, std::span<const double> x, const flop::nelder_mead::Options& o) {
                    return flop::nelder_mead::minimize(f, x, o);
                },
                flop::nelder_mead::Options{}, spec, objective, x0, where);
        case OptimizerBackend::Bobyqa:
            check_bobyqa_box(spec, where);
            return run_flop(
                [](auto& f, std::span<const double> x, const flop::bobyqa::Options& o) {
                    return flop::bobyqa::minimize(f, x, o);
                },
                flop::bobyqa::Options{}, spec, objective, x0, where);
    }
    raise_internal(where, "the optimizer backend is not one of the known methods");
}

}  // namespace lindblad::detail
