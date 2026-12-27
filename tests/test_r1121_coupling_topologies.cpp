// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// R.1.12.1 total-coverage suite, Batch 3: lindblad/transpiler.hpp CouplingMap.
// Plan: docs (R.1.12.1 coverage plan), section "Batch 3: toolchain".
//
// Pins the four named topologies' connectivity, symmetric is_connected,
// shortest_path / distance_matrix correctness (incl. unreachable), and the
// literal edgeless-vs-unconstrained semantics. Test-only release content.

#include <gtest/gtest.h>

#include "lindblad/circuit.hpp"
#include "lindblad/dag.hpp"
#include "lindblad/errors.hpp"
#include "lindblad/transpiler.hpp"

#include <algorithm>
#include <exception>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace lindblad;

namespace {
// Undirected edge set (min,max ordered) extracted from the directed edge list.
std::set<std::pair<int, int>> undirected_edges(const CouplingMap& cm) {
    std::set<std::pair<int, int>> e;
    for (const auto& [a, b] : cm.edges)
        e.insert({std::min(a, b), std::max(a, b)});
    return e;
}

// The message of the lindblad::OutOfRange `call` throws; empty, with a failure
// recorded, when it throws anything else or nothing.
template <class F>
std::string out_of_range_message(F&& call) {
    try {
        call();
    } catch (const OutOfRange& e) {
        return e.what();
    } catch (const std::exception& e) {
        ADD_FAILURE() << "another exception: " << e.what();
        return {};
    }
    ADD_FAILURE() << "nothing was thrown";
    return {};
}
}  // namespace

// =============================================================================
// linear
// =============================================================================

TEST(R1121Coupling, LinearChainConnectivity) {
    auto cm = CouplingMap::linear(4);
    EXPECT_TRUE(cm.is_connected(0, 1));
    EXPECT_TRUE(cm.is_connected(1, 0));   // edges stored both directions
    EXPECT_FALSE(cm.is_connected(0, 2));  // not adjacent
    EXPECT_TRUE(cm.is_connected_graph());

    auto path = cm.shortest_path(0, 3);
    ASSERT_EQ(path.size(), 4u);
    EXPECT_EQ(path.front(), 0);
    EXPECT_EQ(path.back(), 3);
}

TEST(R1121Coupling, DistanceMatrixIsSymmetricWithZeroDiagonal) {
    auto cm = CouplingMap::linear(4);
    auto d = cm.distance_matrix();
    ASSERT_EQ(d.size(), 4u);
    for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(d[i][i], 0);
        for (int j = 0; j < 4; ++j) EXPECT_EQ(d[i][j], d[j][i]);
    }
    EXPECT_EQ(d[0][3], 3);
    EXPECT_EQ(d[1][3], 2);
}

// =============================================================================
// all_to_all / grid / heavy_hex
// =============================================================================

TEST(R1121Coupling, AllToAllEveryPairAdjacent) {
    auto cm = CouplingMap::all_to_all(4);
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            if (i != j) EXPECT_TRUE(cm.is_connected(i, j));
    auto d = cm.distance_matrix();
    EXPECT_EQ(d[0][3], 1);
    EXPECT_TRUE(cm.is_connected_graph());
}

TEST(R1121Coupling, GridAndHeavyHexAreConnected) {
    auto g = CouplingMap::grid(2, 2);
    EXPECT_EQ(g.n_physical_qubits, 4);
    EXPECT_TRUE(g.is_connected_graph());
    EXPECT_TRUE(g.is_connected(0, 1));   // same row
    EXPECT_TRUE(g.is_connected(0, 2));   // same column (idx + cols)

    auto hh = CouplingMap::heavy_hex(5);
    EXPECT_TRUE(hh.is_connected_graph());
}

// =============================================================================
// Exact edge sets at small n
// =============================================================================

TEST(R1121Coupling, ExactEdgeSets) {
    using E = std::set<std::pair<int, int>>;

    // linear(5): a simple chain.
    EXPECT_EQ(undirected_edges(CouplingMap::linear(5)),
              (E{{0, 1}, {1, 2}, {2, 3}, {3, 4}}));

    // grid(2,3): indices r*cols + c. Horizontal within each row, vertical
    // between rows.
    EXPECT_EQ(undirected_edges(CouplingMap::grid(2, 3)),
              (E{{0, 1}, {1, 2}, {3, 4}, {4, 5}, {0, 3}, {1, 4}, {2, 5}}));

    // all_to_all(4): the complete graph K4 (6 edges).
    EXPECT_EQ(undirected_edges(CouplingMap::all_to_all(4)),
              (E{{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}}));

    // heavy_hex at small n is a single data row threaded by horizontal ancillas
    // — a linear chain (documented "1D Falcon" behaviour).
    EXPECT_EQ(undirected_edges(CouplingMap::heavy_hex(5)),
              (E{{0, 1}, {1, 2}, {2, 3}, {3, 4}}));
    EXPECT_EQ(undirected_edges(CouplingMap::heavy_hex(7)),
              (E{{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 6}}));
}

TEST(R1121Coupling, EdgesAreStoredSymmetrically) {
    // Every topology stores both directions of each undirected edge.
    for (const CouplingMap& cm : {CouplingMap::linear(4), CouplingMap::grid(2, 3),
                                  CouplingMap::all_to_all(4),
                                  CouplingMap::heavy_hex(9)}) {
        std::set<std::pair<int, int>> directed(cm.edges.begin(), cm.edges.end());
        for (const auto& [a, b] : cm.edges)
            EXPECT_TRUE(directed.count({b, a}))
                << "missing reverse edge " << b << "," << a;
    }
}

TEST(R1121Coupling, GridShortestPathAndDistances) {
    auto g = CouplingMap::grid(2, 3);  // 2x3 grid, 6 qubits
    auto d = g.distance_matrix();
    // Manhattan distances on the grid: 0 at (0,0), 5 at (1,2) -> distance 3.
    EXPECT_EQ(d[0][5], 3);
    EXPECT_EQ(d[0][4], 2);  // (0,0) -> (1,1)
    EXPECT_EQ(d[2][3], 3);  // (0,2) -> (1,0): diagonal corners
    auto path = g.shortest_path(0, 5);
    ASSERT_FALSE(path.empty());
    EXPECT_EQ(path.front(), 0);
    EXPECT_EQ(path.back(), 5);
    EXPECT_EQ(path.size(), 4u);  // length-3 path has 4 nodes
}

// =============================================================================
// literal edge semantics
// =============================================================================

TEST(R1121Coupling, EdgelessMapIsDisconnectedAndUnreachable) {
    CouplingMap edgeless(3);  // 3 qubits, no edges (literal)
    EXPECT_FALSE(edgeless.is_connected(0, 1));
    EXPECT_FALSE(edgeless.is_connected_graph());
    EXPECT_TRUE(edgeless.shortest_path(0, 2).empty()) << "unreachable -> empty path";
}

TEST(R1121Coupling, AMapIsConnectedOnlyWhenEveryQubitIsReached) {
    CouplingMap isolated(3);
    isolated.edges = {{0, 2}};  // qubit 1 has no neighbour
    EXPECT_FALSE(isolated.is_connected_graph());

    CouplingMap two_parts(5);
    two_parts.edges = {{0, 4}, {1, 2}, {2, 3}};  // every qubit has a neighbour
    EXPECT_FALSE(two_parts.is_connected_graph());

    // One direction per edge is enough, whichever way each is listed.
    CouplingMap one_way(4);
    one_way.edges = {{1, 0}, {1, 3}, {2, 3}};
    EXPECT_TRUE(one_way.is_connected_graph());
}

TEST(R1121Coupling, DefaultMapHasNoPhysicalQubits) {
    CouplingMap unconstrained;  // n = 0 sentinel
    EXPECT_EQ(unconstrained.n_physical_qubits, 0);
}

// =============================================================================
// qubits and edges outside the map
// =============================================================================

TEST(R1121Coupling, ShortestPathRefusesAQubitOutsideTheMap) {
    const auto cm = CouplingMap::linear(3);
    EXPECT_THROW(cm.shortest_path(3, 0), OutOfRange);
    EXPECT_THROW(cm.shortest_path(-1, 0), OutOfRange);
    EXPECT_THROW(cm.shortest_path(0, 3), OutOfRange);
    EXPECT_THROW(cm.shortest_path(0, -1), OutOfRange);
    EXPECT_THROW(cm.shortest_path(3, 3), OutOfRange);
    EXPECT_EQ(cm.shortest_path(2, 2), std::vector<int>{2});
}

TEST(R1121Coupling, EveryGraphQueryNamesTheEdgeOutsideTheMap) {
    // Both ends, both sides of the range, and the first index past it.
    for (const auto& [edge, qubit] :
         {std::pair{std::pair{1, 5}, 5}, std::pair{std::pair{3, 1}, 3},
          std::pair{std::pair{-2, 1}, -2}, std::pair{std::pair{1, -1}, -1}}) {
        CouplingMap cm(3);
        cm.edges = {{0, 1}, edge};
        const std::string expected =
            "coupling map edge 1 (" + std::to_string(edge.first) + ", " +
            std::to_string(edge.second) + "): qubit index " + std::to_string(qubit) +
            " out of range [0, 3)";
        EXPECT_EQ(out_of_range_message([&] { cm.shortest_path(0, 2); }),
                  "CouplingMap::shortest_path: " + expected);
        EXPECT_EQ(out_of_range_message([&] { cm.distance_matrix(); }),
                  "CouplingMap::distance_matrix: " + expected);
        EXPECT_EQ(out_of_range_message([&] { cm.is_connected_graph(); }),
                  "CouplingMap::is_connected_graph: " + expected);
    }
}

TEST(R1121Coupling, ANegativeQubitCountIsRefused) {
    const CouplingMap cm(-1);
    EXPECT_THROW(cm.shortest_path(0, 0), InvalidArgument);
    EXPECT_THROW(cm.distance_matrix(), InvalidArgument);
    EXPECT_THROW(cm.is_connected_graph(), InvalidArgument);
}

TEST(R1121Coupling, TranspileRefusesAnEdgeOutsideTheMapAtEveryLevel) {
    QuantumCircuit qc(3);
    qc.cx(0, 2);
    CouplingMap cm(3);
    cm.edges = {{0, 1}, {1, 5}};
    // The qubit count was never set: without the check the edges would be
    // dropped and the circuit returned unrouted.
    CouplingMap no_count;
    no_count.edges = {{0, 1}, {1, 2}};
    for (int level = 0; level <= 3; ++level) {
        // The prefix names transpile, not a query a pass makes later.
        EXPECT_EQ(out_of_range_message([&] { transpile(qc, cm, {}, level); }),
                  "transpile: coupling map edge 1 (1, 5): qubit index 5 out of "
                  "range [0, 3)")
            << "level " << level;
        EXPECT_EQ(out_of_range_message([&] { transpile(qc, no_count, {}, level); }),
                  "transpile: coupling map edge 0 (0, 1): qubit index 0 out of "
                  "range [0, 0)")
            << "level " << level;
    }
}

TEST(R1121Coupling, RoutingPassesRefuseACircuitWiderThanTheMap) {
    QuantumCircuit qc(4);
    qc.cx(0, 3);
    const auto dag = DAGCircuit::from_circuit(qc);
    TranspilationContext ctx;
    ctx.coupling_map = CouplingMap::linear(3);
    EXPECT_THROW(SabreSwap().run(dag, ctx), InvalidArgument);
    EXPECT_THROW(StochasticSwap().run(dag, ctx), InvalidArgument);
}
