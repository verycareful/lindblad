// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

#include "lindblad/types.hpp"

namespace lindblad {

enum class QuditBackend {
    STATEVECTOR,     // QuditStatevector (default; exact, any d)
    DENSITY_MATRIX,  // QuditDensityMatrix (mixed states + Kraus/Lindblad noise, any d)
    MPS,             // QuditMPS (low-entanglement tensor network, any d)
    CLIFFORD,        // QuditCliffordSimulator (prime d only; Clifford circuits only)
};

// =============================================================================
// QuditMPSOptions - the chain a qudit algorithm builds on QuditBackend::MPS
// =============================================================================
// The algorithms build their own chains, so this is how a caller reaches them.
// The values are checked on every backend and used on MPS alone: the others
// discard nothing, so they stay under any limit.
struct QuditMPSOptions {
    // Most singular values a bond keeps. A state that needs more is truncated;
    // a larger cap costs memory as its square and time as its cube.
    int max_bond_dim = QUDIT_MPS_DEFAULT_BOND_DIM;
    // The estimated share of the state a chain may discard, in [0, 1], and what
    // happens when one discards more (LossResponse in types.hpp, with the named
    // MPS_LOSS_* values). Warn reports once per call, after its last chain, and
    // Throw stops at the chain operation that passed the limit. WARNING: under
    // Ignore the answer can be wrong with nothing thrown or emitted; the only
    // trace is the result's loss.
    double max_loss = MPS_LOSS_DEFAULT;
    LossResponse loss_response = LossResponse::Warn;
};

} // namespace lindblad
