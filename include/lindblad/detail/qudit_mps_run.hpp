// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

#include "lindblad/detail/text.hpp"
#include "lindblad/detail/validate.hpp"
#include "lindblad/qudit/qudit_backend.hpp"
#include "lindblad/qudit/qudit_mps.hpp"
#include "lindblad/validation.hpp"

#include <algorithm>
#include <string>

namespace lindblad {
namespace detail {

// =============================================================================
// detail::QuditMpsRun - the chains one qudit algorithm call builds
// =============================================================================
// An algorithm evolves one chain per shot or query. This gives each of them the
// caller's options and answers for all of them together: the call is judged by
// its worst chain and warns once. Under Throw the chain itself stops the call,
// at the operation that passed the limit.
class QuditMpsRun {
public:
    // Checks the options, so it is built before any work whatever the backend.
    // ctx     = the algorithm's entry point, for messages; not copied
    // options = the caller's, not copied
    QuditMpsRun(const char* ctx, const QuditMPSOptions& options)
        : ctx_(ctx), options_(options) {
        check_require(options.max_bond_dim >= 1, ctx,
                      "max_bond_dim must be >= 1, got " +
                          std::to_string(options.max_bond_dim));
        check_max_loss(ctx, options.max_loss);
    }

    // A chain in |0...0>.
    QuditMPS chain(int n_qudits, int d) const {
        QuditMPS mps(n_qudits, d, options_.max_bond_dim);
        mps.max_loss = options_.max_loss;
        mps.loss_response = chain_response();
        return mps;
    }

    // A chain holding `sv`.
    QuditMPS chain(const QuditStatevector& sv) const {
        return QuditMPS(sv, options_.max_bond_dim, MPS_DEFAULT_CUTOFF,
                        options_.max_loss, chain_response());
    }

    // Takes a finished chain's loss into the call's.
    void record(const QuditMPS& mps) noexcept {
        loss_ = std::max(loss_, mps.discarded_share());
    }

    // The largest loss recorded, for the result; emits the call's warning. The
    // flush ends the call as it ends a backend run, so that a second call with
    // the same loss is heard too.
    double finish() const {
        if (options_.loss_response == LossResponse::Warn && loss_ > options_.max_loss) {
            emit_warning(std::string(ctx_) + ": truncation discarded an estimated " +
                         double_text(loss_, 3) + " of the state, over max_loss = " +
                         double_text(options_.max_loss, 3) +
                         ", so the result is approximate; raise max_bond_dim to lose "
                         "less, or max_loss to accept more");
            flush_warnings();
        }
        return loss_;
    }

private:
    // Under Warn the chains stay quiet, because finish() speaks for them.
    LossResponse chain_response() const noexcept {
        return options_.loss_response == LossResponse::Throw ? LossResponse::Throw
                                                             : LossResponse::Ignore;
    }

    const char* ctx_;
    const QuditMPSOptions& options_;
    double loss_ = 0.0;
};

} // namespace detail
} // namespace lindblad
