// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

#include "lindblad/detail/report.hpp"
#include "lindblad/errors.hpp"
#include "lindblad/transpiler.hpp"

#include <cstddef>
#include <string>

// =============================================================================
// check_coupling_map - refuses a map that does not describe a graph
// =============================================================================
// n_physical_qubits and edges are public, so nothing checks them when they are
// set. The graph queries and the routing passes index arrays of
// n_physical_qubits entries with both ends of every edge, so whatever reads the
// edges that way asks this first. One pass over the edges, which every caller
// makes anyway.

namespace lindblad {
namespace detail {

// map = coupling map to check
// ctx = entry point the message names
//
// Raises InvalidArgument for a negative qubit count, and OutOfRange for the
// first edge with an end outside [0, n_physical_qubits).
inline void check_coupling_map(const CouplingMap& map, const char* ctx) {
    const int n = map.n_physical_qubits;
    if (n < 0)
        raise<InvalidArgument>(
            ctx, "the coupling map's n_physical_qubits must be at least 0, got " +
                     std::to_string(n));
    for (std::size_t i = 0; i < map.edges.size(); ++i) {
        const auto& [a, b] = map.edges[i];
        for (int q : {a, b}) {
            if (q >= 0 && q < n) continue;
            raise<OutOfRange>(ctx, "coupling map edge " + std::to_string(i) + " (" +
                                       std::to_string(a) + ", " + std::to_string(b) +
                                       "): qubit index " + std::to_string(q) +
                                       " out of range [0, " + std::to_string(n) + ")");
        }
    }
}

}  // namespace detail
}  // namespace lindblad
