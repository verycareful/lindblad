// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#include "lindblad/primitives.hpp"
#include "lindblad/failed_run.hpp"
#include "lindblad/detail/failure_collector.hpp"
#include "lindblad/detail/pauli_rules.hpp"
#include "lindblad/detail/placement.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/simulators/statevector_sim.hpp"
#include "lindblad/simulators/density_matrix_sim.hpp"
#include "lindblad/transpiler.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace lindblad {

namespace {

// Run `circuit` in the Z-measurement basis defined by `basis` (basis[q] in
// {I,X,Y,Z}, uppercase): X -> prepend H, Y -> prepend S†H, Z/I -> nothing.
// measure_all maps qubit q -> clbit q. Returns the shot counts. Backend is
// noise-aware DM when the model is non-ideal, otherwise statevector.
std::unordered_map<std::string, int> run_in_basis(
    const QuantumCircuit& circuit,
    const std::vector<char>& basis,
    int shots, uint64_t seed, const NoiseModel& noise_model
) {
    QuantumCircuit meas = circuit;
    for (int q = 0; q < circuit.n_qubits; ++q) {
        if (basis[static_cast<size_t>(q)] == 'X') meas.h(q);
        else if (basis[static_cast<size_t>(q)] == 'Y') meas.sdg(q).h(q);
    }
    meas.measure_all();

    if (!noise_model.is_ideal()) {
        DensityMatrixSimulator dm_sim;
        auto res = dm_sim.run(meas, noise_model, shots, seed);
        return std::move(res.counts);
    }
    StatevectorSimulator sv_sim;
    auto res = sv_sim.run(meas, shots, seed);
    return std::move(res.counts);
}

// Parity-weighted expectation of a single Pauli string over shot counts.
// Qubit q sits at bits[n - 1 - q] (clbit c at string position n-1-c;
// measure_all maps qubit q -> clbit q). Mean of +1 (even parity) / -1 (odd)
// over the qubits where `pauli` is non-I.
double parity_expectation(
    const std::unordered_map<std::string, int>& counts,
    const std::string& pauli, int n
) {
    long long pos_count = 0, total = 0;
    for (const auto& [bits, count] : counts) {
        int parity = 0;
        for (int q = 0; q < n; ++q) {
            const char p = pauli[static_cast<size_t>(q)];
            if (p == 'I') continue;
            const int pos = n - 1 - q;
            if (pos >= 0 && pos < static_cast<int>(bits.size()) && bits[pos] == '1')
                parity ^= 1;
        }
        total += count;
        pos_count += (parity == 0 ? +1 : -1) * count;
    }
    return total == 0 ? 0.0 : static_cast<double>(pos_count) / static_cast<double>(total);
}

// The Pauli at one position. run_single has already refused any character
// other than I, X, Y and Z (detail::check_pauli_label), so the default is a
// guard, not a path.
char norm_pauli(char c, const std::string& ctx) {
    switch (c) {
        case 'I': return 'I';
        case 'X': return 'X';
        case 'Y': return 'Y';
        case 'Z': return 'Z';
        default:
            throw std::invalid_argument(
                std::string("Estimator: unknown Pauli character '") + c +
                "' in \"" + ctx + "\"");
    }
}

// Sampling expectation value of a SparsePauliOp. When
// `group_terms` is true, qubit-wise-commuting terms share one measurement run
// (all Z/I terms collapse into a single Z-basis run); otherwise each term is
// measured independently. The two paths consume the RNG stream in a different
// order, so a given seed yields statistically-equivalent but not identical
// counts.
double sampled_expectation_value(
    const QuantumCircuit& circuit,
    const SparsePauliOp& observable,
    int shots, uint64_t seed,
    const NoiseModel& noise_model, bool group_terms
) {
    const int n = circuit.n_qubits;
    double total = 0.0;

    // The basis loops below index term.pauli[q] for every q < n.
    detail::check_observable(observable, n, "Estimator", "circuit");

    // Split off identity terms (exact, no sampling) and normalise the rest.
    std::vector<size_t> nonid;
    nonid.reserve(observable.terms.size());
    for (size_t i = 0; i < observable.terms.size(); ++i) {
        const auto& term = observable.terms[i];
        bool is_id = true;
        for (char c : term.pauli) { if (norm_pauli(c, term.pauli) != 'I') { is_id = false; break; } }
        if (is_id) total += term.coeff.real;
        else nonid.push_back(i);
    }
    if (nonid.empty()) return total;

    uint64_t grp_seed = seed;

    if (!group_terms) {
        for (size_t i : nonid) {
            const auto& term = observable.terms[i];
            std::vector<char> basis(static_cast<size_t>(n), 'I');
            for (int q = 0; q < n; ++q) basis[static_cast<size_t>(q)] = norm_pauli(term.pauli[static_cast<size_t>(q)], term.pauli);
            auto counts = run_in_basis(circuit, basis, shots, grp_seed, noise_model);
            total += term.coeff.real * parity_expectation(counts, term.pauli, n);
            if (grp_seed != 0) ++grp_seed;
        }
        return total;
    }

    // Greedy qubit-wise-commutativity grouping: a term joins the first group
    // whose merged basis agrees with it on every non-I qubit.
    struct Group { std::vector<char> basis; std::vector<size_t> terms; };
    std::vector<Group> groups;
    for (size_t i : nonid) {
        const auto& p = observable.terms[i].pauli;
        int placed = -1;
        for (size_t g = 0; g < groups.size() && placed < 0; ++g) {
            bool ok = true;
            for (int q = 0; q < n && ok; ++q) {
                const char pc = norm_pauli(p[static_cast<size_t>(q)], p);
                const char gb = groups[g].basis[static_cast<size_t>(q)];
                if (pc != 'I' && gb != 'I' && pc != gb) ok = false;
            }
            if (ok) placed = static_cast<int>(g);
        }
        if (placed < 0) {
            groups.push_back({std::vector<char>(static_cast<size_t>(n), 'I'), {}});
            placed = static_cast<int>(groups.size()) - 1;
        }
        Group& g = groups[static_cast<size_t>(placed)];
        for (int q = 0; q < n; ++q) {
            const char pc = norm_pauli(p[static_cast<size_t>(q)], p);
            if (pc != 'I') g.basis[static_cast<size_t>(q)] = pc;
        }
        g.terms.push_back(i);
    }

    for (const auto& g : groups) {
        auto counts = run_in_basis(circuit, g.basis, shots, grp_seed, noise_model);
        for (size_t ti : g.terms) {
            const auto& term = observable.terms[ti];
            total += term.coeff.real * parity_expectation(counts, term.pauli, n);
        }
        if (grp_seed != 0) ++grp_seed;
    }
    return total;
}

}  // namespace

// =============================================================================
// Estimator
// =============================================================================

std::vector<double> Estimator::run_batch(
    const QuantumCircuit& circuit,
    const SparsePauliOp& observable,
    const std::vector<std::vector<double>>& parameter_values
) {
    const size_t n = parameter_values.size();
    std::vector<double> results(n);

    // run_single is thread-safe: all state is local (bound_circuit, sim, result).
    //
    // An exception may not leave an OpenMP region: one that escapes the loop
    // body calls std::terminate, so a refusal run_single would raise on its own
    // (a mismatched observable, a measured circuit at shots == 0) would end the
    // process. Each index keeps its own exception, and the lowest-indexed one
    // is rethrown after the region, so which error the caller sees does not
    // depend on thread scheduling. A failed run's record lands in the slot of
    // the worker thread that ran it, so each index also takes its record there.
    // An index takes a record only when its own failure stored one: a failure
    // before the first gate stores none, and the slot may still hold an older
    // record that belongs to another run.
    //
    // The caller's slot ends holding the reported failure's own record, or, when
    // that failure left none, exactly what it held before the batch. The
    // caller's thread is one of the workers, and a later index failing on it
    // would otherwise overwrite the caller's record with one the batch then
    // discards, so the caller's record is set aside first and put back.
    std::optional<FailedRun> callers = take_failed_run();
    const auto restore_callers = [&] {
        try {
            if (callers) detail::restore_failed_run(std::move(*callers));
        } catch (...) {
            // An allocation failure here cannot outrank the batch's own outcome.
        }
    };
    std::vector<std::exception_ptr> errors(n);
    std::vector<std::optional<FailedRun>> records(n);
    const detail::RegionPlacement placement =
        detail::region_placement(detail::TeamLayout::Unplaced, hw::available_threads() > 1);
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < static_cast<int>(n); ++i) {
        detail::enter_region(placement);
        const std::uint64_t stored_before = detail::failed_run_stores();
        try {
            results[i] = run_single(circuit, observable, parameter_values[i]);
        } catch (...) {
            errors[static_cast<size_t>(i)] = std::current_exception();
            // Nothing may leave the region, and moving a record can allocate.
            try {
                if (detail::failed_run_stores() != stored_before)
                    records[static_cast<size_t>(i)] = take_failed_run();
            } catch (...) {
            }
        }
    }
    for (std::size_t i = 0; i < errors.size(); ++i) {
        if (errors[i]) {
            if (records[i]) {
                try {
                    detail::store_failed_run(std::move(*records[i]));
                } catch (...) {
                    // The index's own error is what the caller must see.
                }
            } else {
                restore_callers();
            }
            std::rethrow_exception(errors[i]);
        }
    }

    restore_callers();
    return results;
}

// =============================================================================
// Transpile cache key - everything a transpiled circuit depends on
// =============================================================================
// The cache hands back a transpiled circuit in place of transpiling the one it
// was given, so two circuits may share an entry only when transpiling either
// gives the same circuit. The key therefore holds the circuit exactly: every
// field of every instruction, its numbers as their bytes (so 0.5 and
// 0.5000000000000001 differ, and so do -0.0 and 0.0), the classical
// condition, the matrix, the symbolic names and expressions, and the
// optimisation level the circuit is transpiled at. Each variable-length part is
// prefixed by its length, so no two circuits write the same bytes. Two keys
// are equal exactly when the circuits are, and the map's hash only picks the
// bucket a full comparison then settles.
//
// What it leaves out is what the cache exists to share: the VALUES of symbolic
// parameters, which run_single binds after the lookup, and the circuit's name.
//
// A field added to Instruction or QuantumCircuit that changes what transpile
// produces has to be written here as well; one left out lets two circuits that
// differ in it share a transpiled circuit.
namespace {

class CacheKey {
public:
    template <class T>
        requires std::is_trivially_copyable_v<T>
    void put(const T& v) {
        bytes_.append(reinterpret_cast<const char*>(&v), sizeof v);
    }
    void put(const std::string& s) {
        put(static_cast<std::uint64_t>(s.size()));
        bytes_.append(s);
    }
    template <class T>
    void put(const std::vector<T>& v) {
        put(static_cast<std::uint64_t>(v.size()));
        for (const T& x : v) put(x);
    }
    void put(const Complex128& z) {
        put(z.real);
        put(z.imag);
    }
    void put(const ParamExpr& e) {
        put(static_cast<int>(e.kind));
        put(e.literal);
        put(e.name);
        put(e.op);
        put(static_cast<bool>(e.lhs));
        if (e.lhs) put(*e.lhs);
        put(static_cast<bool>(e.rhs));
        if (e.rhs) put(*e.rhs);
    }
    void put(const ValidationOptions& v) {
        put(static_cast<int>(v.policy));
        put(v.atol);
        put(static_cast<int>(v.repair));
    }
    void put(const Instruction& inst) {
        put(static_cast<int>(inst.type));
        put(inst.qubits);
        put(inst.clbits);
        put(inst.params);
        put(inst.param_names);
        put(static_cast<std::uint64_t>(inst.matrix.size()));
        for (const Complex128& z : inst.matrix) put(z);
        put(inst.validation);
        put(inst.permutation);
        put(inst.param_exprs);
        put(inst.label);
        put(inst.has_condition);
        put(inst.condition_clbit);
        put(inst.condition_value);
        put(inst.schedule_time);
    }

    std::string take() && { return std::move(bytes_); }

private:
    std::string bytes_;
};

std::string transpile_cache_key(const QuantumCircuit& qc, int optimization_level) {
    CacheKey key;
    key.put(optimization_level);
    key.put(qc.n_qubits);
    key.put(qc.n_clbits);
    key.put(qc.parameter_names);
    // Ordered by name, so the key does not depend on the map's iteration order.
    std::vector<std::pair<std::string, double>> bound(qc.parameter_bindings.begin(),
                                                      qc.parameter_bindings.end());
    std::sort(bound.begin(), bound.end());
    key.put(static_cast<std::uint64_t>(bound.size()));
    for (const auto& [name, value] : bound) {
        key.put(name);
        key.put(value);
    }
    key.put(qc.instructions);
    return std::move(key).take();
}

}  // namespace

double Estimator::run_single(
    const QuantumCircuit& circuit,
    const SparsePauliOp& observable,
    const std::vector<double>& parameters
) {
    // One width rule for all three modes, checked before any transpile or
    // simulation is paid for. Each path checks again against the state it
    // actually evaluates on.
    detail::check_observable(observable, circuit.n_qubits, "Estimator", "circuit");

    // Transpile with caching. The key is the whole UNBOUND circuit (see
    // transpile_cache_key), so one symbolic circuit transpiles once and every
    // parameter evaluation reuses it, while circuits that differ in anything
    // else, numbers included, never share an entry. Parameters are bound to
    // the transpiled circuit, bypassing repeated SABRE/ZYZ work.
    QuantumCircuit to_simulate = circuit;

    if (options.optimization_level > 0) {
        std::string key = transpile_cache_key(circuit, options.optimization_level);

        // First check under lock (fast path for cache hit).
        {
            std::lock_guard<std::mutex> lk(cache_mutex_);
            auto it = transpile_cache_.find(key);
            if (it != transpile_cache_.end()) {
                to_simulate = it->second;
                goto cache_done;
            }
        }

        // Cache miss: transpile outside the lock so threads don't serialize.
        // CouplingMap() (n = 0) declares "no connectivity constraint": routing
        // passes are skipped, only the optimisation passes run. An edgeless
        // CouplingMap(n) would be a literal no-edge graph and unroutable.
        {
            QuantumCircuit transpiled = lindblad::transpile(circuit, CouplingMap(),
                                                            {}, options.optimization_level);
            std::lock_guard<std::mutex> lk(cache_mutex_);
            // Another thread may have inserted while we compiled; use try_emplace
            // so the first writer wins and we always use the cached value.
            auto [it, inserted] = transpile_cache_.try_emplace(key, std::move(transpiled));
            to_simulate = it->second;
        }

        cache_done:;
    }

    // Bind parameters to the (possibly transpiled) circuit
    if (!parameters.empty()) {
        std::unordered_map<std::string, double> bindings;
        const auto& names = to_simulate.parameter_names.empty()
                            ? circuit.parameter_names
                            : to_simulate.parameter_names;
        for (size_t i = 0; i < std::min(parameters.size(), names.size()); ++i) {
            bindings[names[i]] = parameters[i];
        }
        to_simulate = to_simulate.assign_parameters(bindings);
    }

    // Strict exact-evaluation rule (docs/api/estimator.md): shots == 0 means
    // "exact expectation value", which is undefined for stochastic evolution.
    // Circuits with measurement or classical conditioning must be estimated
    // from sampled counts instead of silently evaluating one trajectory.
    if (options.shots <= 0) {
        for (const auto& inst : to_simulate.instructions) {
            if (inst.type == Instruction::GateType::MEASURE ||
                inst.has_condition) {
                throw std::invalid_argument(
                    "Estimator: shots == 0 requests an exact expectation "
                    "value, which is undefined for circuits containing "
                    "measurement or classically-conditioned instructions. "
                    "Set options.shots > 0 to estimate from sampled counts.");
            }
        }
    }

    // Three modes:
    //   1. shots > 0          → real shot-noise sampling per Pauli term. Uses
    //                            the DM backend if noise_model is non-ideal,
    //                            otherwise SV. Variance ~ 1/sqrt(shots) per term.
    //   2. shots == 0 + noise → noisy DM evolution, exact expectation value
    //                            read off the final mixed state.
    //   3. shots == 0, ideal  → SV evolution, exact analytical expectation.
    if (options.shots > 0) {
        return sampled_expectation_value(
            to_simulate, observable, options.shots, options.seed,
            options.noise_model, options.group_pauli_terms
        );
    }

    if (!options.noise_model.is_ideal()) {
        DensityMatrixSimulator dm_sim;
        auto dm_result = dm_sim.run(to_simulate, options.noise_model, /*shots=*/0, options.seed);
        return dm_result.final_state.expectation_value_sparse(observable);
    }

    StatevectorSimulator sim;
    return sim.eval_expectation(to_simulate, observable);
}

// =============================================================================
// Estimator::gradient — parameter-shift rule
//
// dE/dθ_i = ( E(θ + π/2 eᵢ) − E(θ − π/2 eᵢ) ) / 2
//
// All 2P evaluations are packed into a single run_batch call so they are
// computed in parallel across threads.
// =============================================================================

std::vector<double> Estimator::gradient(
    const QuantumCircuit& circuit,
    const SparsePauliOp& observable,
    const std::vector<double>& parameters
) {
    const size_t P = parameters.size();
    if (P == 0) return {};

    constexpr double shift = PI_2;

    // Build 2P shifted parameter sets: [θ+π/2 e₀, θ-π/2 e₀, θ+π/2 e₁, ...]
    std::vector<std::vector<double>> shifted(2 * P, parameters);
    for (size_t i = 0; i < P; ++i) {
        shifted[2 * i    ][i] += shift;
        shifted[2 * i + 1][i] -= shift;
    }

    auto evals = run_batch(circuit, observable, shifted);

    std::vector<double> grad(P);
    for (size_t i = 0; i < P; ++i) {
        grad[i] = (evals[2 * i] - evals[2 * i + 1]) / 2.0;
    }
    return grad;
}

} // namespace lindblad
