// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.33.1 - gate analysis on gates near the walls of the Weyl chamber, under every
// combination of its options, and at every width.

#include <gtest/gtest.h>

#include "lindblad/constants.hpp"
#include "lindblad/errors.hpp"
#include "lindblad/gate_analysis.hpp"
#include "lindblad/hw_info.hpp"
#include "lindblad/operators.hpp"
#include "lindblad/validation.hpp"
#include "v11331_helpers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace lindblad;
using namespace v11331;

namespace {

constexpr std::uint64_t kSeed = 0x5EED1331ULL;
// What the header states: for a coordinate, a rebuilt entry, an entry of a factor
// and an entry of a transfer matrix.
constexpr double kCoordinateBound = 1024.0 * kEps;
constexpr double kRebuildBound = 256.0 * kEps;
constexpr double kFactorBound = 64.0 * kEps;
constexpr double kEntryBound = 64.0 * kEps;

using Point = std::array<Real, 3>;

// The point of the chamber that is the same class as `k`: π/2 off one coordinate
// is a local gate, the order is free, and signs change in pairs.
Point reduced(const std::array<double, 3>& k) {
    Point out;
    int negative = 0;
    for (int i = 0; i < 3; ++i) {
        const Real folded = std::remainder(static_cast<Real>(k[i]), static_cast<Real>(PI_2));
        negative += folded < 0;
        out[i] = std::fabs(folded);
    }
    std::sort(out.begin(), out.end(), std::greater<>());
    if (negative % 2) out[2] = -out[2];
    return out;
}

// The other point of the same class, for one near kx = π/4.
Point mirrored(const Point& k) { return {static_cast<Real>(PI_2) - k[0], k[1], -k[2]}; }

double distance(const WeylCoordinates& got, const Point& want) {
    return static_cast<double>(std::max({std::fabs(got.kx - want[0]), std::fabs(got.ky - want[1]),
                                         std::fabs(got.kz - want[2])}));
}

// How far `got` is from what the header says is returned for the class of `want`.
double coordinate_error(const WeylCoordinates& got, const Point& want, double boundary_atol) {
    const Real inside = static_cast<Real>(PI_4) - want[0];  // from the wall kx = π/4
    // Rounding decides on which side of the tolerance the gate falls, and which sign
    // a zero kz has.
    const bool either = std::fabs(inside - boundary_atol) <= kCoordinateBound ||
                        (inside <= boundary_atol && std::fabs(want[2]) <= kCoordinateBound);
    if (either) return std::min(distance(got, want), distance(got, mirrored(want)));
    const bool flips = inside <= boundary_atol && want[2] < 0;
    return distance(got, flips ? mirrored(want) : want);
}

double factor_deviation(const KakDecomposition& d) {
    double worst = 0.0;
    for (const auto* factor : {&d.W0, &d.W1, &d.V0, &d.V1})
        worst = std::max(worst, deviation(to_matrix(*factor)));
    return worst;
}

// Every warning emitted while it lives, each time it is emitted for the first time.
class Warnings {
public:
    Warnings() {
        flush_warnings();
        set_warning_handler([this](const std::string& m) { seen_.push_back(m); });
    }
    ~Warnings() {
        set_warning_handler({});
        flush_warnings();
    }
    Warnings(const Warnings&) = delete;
    Warnings& operator=(const Warnings&) = delete;
    const std::vector<std::string>& seen() const { return seen_; }

private:
    std::vector<std::string> seen_;
};

bool same_bits(const PauliTransferMatrix& a, const PauliTransferMatrix& b) {
    return a.data.size() == b.data.size() &&
           std::memcmp(a.data.data(), b.data.data(), a.data.size() * sizeof(double)) == 0;
}

}  // namespace

// =============================================================================
// Two-qubit gates near the walls of the chamber
// =============================================================================

TEST(V11331GateSweeps, EveryDistanceFromEveryWall) {
    for (int seed = 0; seed < sweep_seeds(2); ++seed) {
        for (const WallGate& g : gates_near_the_walls(kSeed + seed)) {
            SCOPED_TRACE(g.name);
            const KakDecomposition d = QuantumInfo::kak_decomposition(g.op);
            EXPECT_LE(coordinate_error(d.k, reduced(g.point), DEFAULT_PHYSICAL_ATOL),
                      kCoordinateBound)
                << d.k.kx << ", " << d.k.ky << ", " << d.k.kz;
            EXPECT_LE(d.k.kx, PI_4 + DEFAULT_PHYSICAL_ATOL);
            EXPECT_GE(d.k.kx, d.k.ky);
            EXPECT_GE(d.k.ky, std::abs(d.k.kz));
            EXPECT_LE(std::abs(d.phase), PI);
            EXPECT_LE(worst_difference(rebuild(d), to_matrix(g.op.data)), kRebuildBound);
            EXPECT_LE(factor_deviation(d), kFactorBound);
        }
    }
}

// The decomposition, the coordinates and the invariants, which are computed from
// the matrix alone.
TEST(V11331GateSweeps, TheThreeAnswersAgree) {
    for (int seed = 0; seed < sweep_seeds(2); ++seed) {
        for (const WallGate& g : gates_near_the_walls(kSeed + seed)) {
            SCOPED_TRACE(g.name);
            const KakDecomposition d = QuantumInfo::kak_decomposition(g.op);
            const WeylCoordinates k = QuantumInfo::weyl_coordinates(g.op);
            EXPECT_EQ(k.kx, d.k.kx);
            EXPECT_EQ(k.ky, d.k.ky);
            EXPECT_EQ(k.kz, d.k.kz);

            Real cos_sq = 1, sin_sq = 1, cos_double = 1, sin_double = 1;
            for (const Real x : {Real(k.kx), Real(k.ky), Real(k.kz)}) {
                cos_sq *= std::cos(2 * x) * std::cos(2 * x);
                sin_sq *= std::sin(2 * x) * std::sin(2 * x);
                cos_double *= std::cos(4 * x);
                sin_double *= std::sin(4 * x);
            }
            const MakhlinInvariants m = QuantumInfo::makhlin_invariants(g.op);
            EXPECT_NEAR(m.g1.real, static_cast<double>(cos_sq - sin_sq), kCoordinateBound);
            EXPECT_NEAR(m.g1.imag, static_cast<double>(-sin_double / 4), kCoordinateBound);
            EXPECT_NEAR(m.g2, static_cast<double>(4 * cos_sq - 4 * sin_sq - cos_double),
                        8.0 * kCoordinateBound);
        }
    }
}

// The sign of a zero is left to rounding by the reduction, and a caller who prints or
// divides by a coordinate would see it.
TEST(V11331GateSweeps, NoCoordinateIsANegativeZero) {
    constexpr double kValues[] = {0.0, PI_4, -PI_4, PI_2, 0.3, -0.3};
    std::mt19937_64 rng(kSeed + 3);
    for (const double x : kValues) {
        for (const double y : kValues) {
            for (const double z : kValues) {
                const Matrix bare = interaction({x, y, z});
                for (const Matrix& gate :
                     {bare, mul(random_local(rng), mul(bare, random_local(rng)))}) {
                    const WeylCoordinates k = QuantumInfo::weyl_coordinates(to_operator(gate));
                    for (const double got : {k.kx, k.ky, k.kz})
                        EXPECT_FALSE(got == 0.0 && std::signbit(got))
                            << x << ", " << y << ", " << z;
                }
            }
        }
    }
}

// =============================================================================
// Options
// =============================================================================

// Matrices whose |det U|² is an ordinary number, with one part of the invariants past the
// range and the parts before it inside: the real part of g1, its imaginary part, and g2.
TEST(V11331GateSweeps, AnInvariantPastTheRangeIsRefused) {
    // diag(a, b, b, a), for which g1 is a²/(4b²) up to a term that rounds away.
    const auto diagonal = [](Real a, Real a_phase, Real b, Real b_phase) {
        Matrix m(16);
        m[0] = m[15] = Cx{a, 0} * unit(a_phase);
        m[5] = m[10] = Cx{b, 0} * unit(b_phase);
        return to_operator(m);
    };
    // a times a quarter turn between |00⟩ and |11⟩, b times one between |01⟩ and |10⟩:
    // g1 is 0 and g2 is a²/(2b²).
    const auto quarter_turns = [](Real a, Real b) {
        const Real h = std::sqrt(Real(0.5));
        Matrix m(16);
        m[0] = m[15] = {h * a, 0};
        m[3] = m[12] = {0, -h * a};
        m[5] = m[10] = {h * b, 0};
        m[6] = m[9] = {0, -h * b};
        return to_operator(m);
    };
    // With these two sizes 4a²/b², which is 16·g1, is 2.5e308, and 4·g2 is half of that.
    // The second pair of phases turns g1 to the imaginary axis.
    const Real a = 6e76L, b = std::sqrt(4 * a * a / 2.5e308L);
    const std::pair<const char*, Operator> cases[] = {
        {"the real part of g1", diagonal(a, 0, b, 0)},
        {"the imaginary part of g1", diagonal(a, PI / 16, b, -3 * PI / 16)},
        {"g2", quarter_turns(1e77L, 1e-78L)}};
    for (const auto& entry : cases) {
        SCOPED_TRACE(entry.first);
        EXPECT_THROW((void)QuantumInfo::makhlin_invariants(entry.second, {Validation::Ignore}),
                     RuntimeFailure);
    }
}

// A gate times 2^(x/8) has the invariants of the gate, and |det|² is 2^x. They are returned
// as long as that is a normal number, and refused past either end.
TEST(V11331GateSweeps, InvariantsHoldAsLongAsTheDeterminantIsNormal) {
    // The normal numbers are those from 2^kSmallest to below 2^kLargest.
    constexpr int kSmallest = std::numeric_limits<double>::min_exponent - 1;
    constexpr int kLargest = std::numeric_limits<double>::max_exponent;
    std::mt19937_64 rng(kSeed + 4);
    const Matrix gate = haar(4, rng);
    const MakhlinInvariants want = QuantumInfo::makhlin_invariants(to_operator(gate));
    const auto at = [&gate](int x) {
        const Real scale = std::exp2(Real(x) / 8);
        Matrix scaled = gate;
        for (Cx& z : scaled) z = {scale * z.re, scale * z.im};
        return QuantumInfo::makhlin_invariants(to_operator(scaled), {Validation::Ignore});
    };
    for (const int x : {kSmallest + 1, -8, 8, kLargest - 1}) {
        SCOPED_TRACE(x);
        const MakhlinInvariants got = at(x);
        EXPECT_NEAR(got.g1.real, want.g1.real, kCoordinateBound);
        EXPECT_NEAR(got.g1.imag, want.g1.imag, kCoordinateBound);
        EXPECT_NEAR(got.g2, want.g2, 8.0 * kCoordinateBound);
    }
    // 2^(kSmallest - 1) is subnormal with a finite inverse: only its lost digit speaks
    // against it.
    for (const int x : {kSmallest - 1, kLargest + 1})
        EXPECT_THROW((void)at(x), RuntimeFailure) << x;
}

// A gate 1e-9 inside the wall kx = π/4 with kz < 0, so that boundary_atol decides
// which of its two points is returned.
TEST(V11331GateSweeps, OptionsInCombination) {
    constexpr double kDistance = 1e-9;
    const Point point = {static_cast<Real>(PI_4) - kDistance, 0.3L, -0.1L};
    std::mt19937_64 rng(kSeed);
    const Matrix before = random_local(rng), after = random_local(rng);
    const Matrix clean = mul(
        after, mul(interaction({static_cast<double>(point[0]), static_cast<double>(point[1]),
                                static_cast<double>(point[2])}),
                   before));

    // clean·(I + H) for a Hermitian H: its deviation is that of 2H to first order,
    // and its nearest unitary is `clean`.
    const auto off_by = [&clean, &rng](double size) {
        Matrix h(16);
        Real largest = 0;
        for (int i = 0; i < 4; ++i) {
            for (int j = i; j < 4; ++j) {
                const Cx z{2.0 * next_unit(rng) - 1.0, i == j ? 0.0 : 2.0 * next_unit(rng) - 1.0};
                h[i * 4 + j] = z;
                h[j * 4 + i] = conj(z);
                largest = std::max(largest, v11331::size(z));
            }
        }
        for (int i = 0; i < 16; ++i) {
            const Real scale = size / (2 * largest);
            h[i] = {scale * h[i].re + (i % 5 == 0 ? 1 : 0), scale * h[i].im};
        }
        return mul(clean, h);
    };

    struct Boundary {
        const char* name;
        KakOptions options;
        bool flips;
    };
    const Boundary boundaries[] = {{"0", {.boundary_atol = 0.0}, false},
                                   {"1e-12", {.boundary_atol = 1e-12}, false},
                                   {"the default", {}, false},
                                   {"1e-6", {.boundary_atol = 1e-6}, true}};
    constexpr double kAtol = DEFAULT_PHYSICAL_ATOL;
    for (const double off : {0.0, 0.5 * kAtol, 2.0 * kAtol}) {
        const Matrix gate = off == 0.0 ? clean : off_by(off);
        const Operator op = to_operator(gate);
        ASSERT_NEAR(deviation(to_matrix(op.data)), off, kFactorBound);
        const bool valid = off < kAtol;
        for (const Boundary& b : boundaries) {
            for (const Validation policy :
                 {Validation::Throw, Validation::Warn, Validation::Ignore}) {
                for (const Repair repair : {Repair::None, Repair::Attempt}) {
                    SCOPED_TRACE("off by " + ::testing::PrintToString(off) + ", boundary_atol " +
                                 b.name + ", policy " + std::to_string(static_cast<int>(policy)) +
                                 ", repair " + std::to_string(static_cast<int>(repair)));
                    KakOptions options = b.options;
                    options.validation = {policy, kAtol, repair};
                    const Warnings warnings;
                    if (!valid && policy == Validation::Throw && repair == Repair::None) {
                        EXPECT_THROW((void)QuantumInfo::kak_decomposition(op, options),
                                     InvalidArgument);
                        EXPECT_THROW((void)QuantumInfo::weyl_coordinates(op, options),
                                     InvalidArgument);
                        EXPECT_TRUE(warnings.seen().empty());
                        continue;
                    }

                    const KakDecomposition d = QuantumInfo::kak_decomposition(op, options);
                    const char* expected = nullptr;
                    if (!valid && repair == Repair::Attempt)
                        expected = "Repair::Attempt repaired";
                    else if (!valid && policy == Validation::Warn)
                        expected = "not unitary";
                    ASSERT_EQ(warnings.seen().size(), expected ? 1u : 0u);
                    if (expected) {
                        EXPECT_NE(warnings.seen()[0].find(expected), std::string::npos)
                            << warnings.seen()[0];
                    }

                    // What was analysed: the gate, or `clean` after a repair.
                    const bool repaired = !valid && repair == Repair::Attempt;
                    const double error = repaired ? 0.0 : off;
                    // The factors of a matrix of deviation d move by its norm at most,
                    // which for 4 x 4 entries of size d is 4d.
                    EXPECT_LE(distance(d.k, b.flips ? mirrored(point) : point),
                              kCoordinateBound + 4.0 * error);
                    EXPECT_LE(worst_difference(rebuild(d), repaired ? clean : to_matrix(op.data)),
                              kRebuildBound + 8.0 * error);
                    EXPECT_LE(factor_deviation(d), kFactorBound);
                }
            }
        }
    }
}

// =============================================================================
// Transfer matrices
// =============================================================================

TEST(V11331GateSweeps, TransferMatrixOptionsNeverChangeTheBits) {
    constexpr std::uint64_t kMiB = std::uint64_t{1} << 20;
    std::mt19937_64 rng(kSeed + 1);
    for (int n = 1; n <= 5; ++n) {
        const std::size_t strings = std::size_t{1} << (2 * n), entries = strings * strings;
        const Operator op = to_operator(haar(1 << n, rng));
        TransferMatrixOptions options;
        options.max_parallel_threads = 1;
        const PauliTransferMatrix serial = QuantumInfo::pauli_transfer_matrix(op, options);
        ASSERT_EQ(serial.data.size(), entries);
        for (const int threads : {1, 2, 3, 0}) {
            // The result, and per string a table entry, a copy of the gate and the
            // scratch of each thread.
            const std::size_t team = threads ? threads : hw::available_threads();
            const std::uint64_t need =
                entries * sizeof(double) +
                strings * (team * sizeof(Complex128) + sizeof(std::size_t) + sizeof(Complex128));
            for (const std::size_t grain : {std::size_t{0}, std::size_t{1}, entries + 1}) {
                for (const std::uint64_t cap : {std::uint64_t{0}, need / kMiB + 1, NO_MEMORY_CAP}) {
                    options.max_parallel_threads = threads;
                    options.min_entries_per_thread = grain;
                    options.max_memory_mb = cap;
                    // More than once: a race need not show the first time.
                    for (int again = 0; again < 3; ++again)
                        EXPECT_TRUE(same_bits(QuantumInfo::pauli_transfer_matrix(op, options),
                                              serial))
                            << n << " qubits, " << threads << " threads, grain " << grain
                            << ", cap " << cap;
                }
            }
        }
    }
}

// R(UV) = R(U)·R(V), and not R(V)·R(U).
// Every entry of a matrix is x, on two qubits. A product of two entries is x², and the
// largest sum of them is 16·x². The refusal has to come from the sum.
TEST(V11331GateSweeps, ASumOfProductsPastTheRangeIsRefused) {
    constexpr double kMax = std::numeric_limits<double>::max();
    constexpr int kTerms = 16;
    const auto transfer = [](double x) {
        TransferMatrixOptions options;
        options.validation.policy = Validation::Ignore;
        return QuantumInfo::pauli_transfer_matrix(
            Operator(std::vector<Complex128>(kTerms, Complex128(x, 0.0)), 2), options);
    };
    // 2x² is a quarter of the range here, and the sum is twice the range.
    EXPECT_THROW((void)transfer(std::sqrt(kMax / 8.0)), RuntimeFailure);
    // Inside the bound, 2·16·x² <= kMax: R[II, II] is 16x²/4.
    const double x = std::sqrt(kMax / (4.0 * kTerms));
    const PauliTransferMatrix r = transfer(x);
    for (const double entry : r.data) EXPECT_TRUE(is_finite_strict(entry));
    EXPECT_NEAR(r.data[0] / (4.0 * x * x), 1.0, kEntryBound);
}

// A refusal over memory names what the call needs. An amount that leaves out a working
// copy would let through a call that does not fit.
TEST(V11331GateSweeps, TheMemoryOfEveryCopyIsCounted) {
    const auto refusal = [](const auto& call) -> std::string {
        try {
            (void)call();
        } catch (const InvalidArgument& e) {
            return e.what();
        }
        return "accepted";
    };
    const auto needs = [](std::uint64_t bytes) {
        return "needs " + std::to_string(bytes) + " bytes";
    };

    // The result, and per string a table entry, a copy of the gate and one thread's scratch.
    std::mt19937_64 rng(kSeed + 5);
    const Operator five = to_operator(haar(32, rng));
    constexpr std::uint64_t kStrings = 1024;
    TransferMatrixOptions options;
    options.max_parallel_threads = 1;
    options.max_memory_mb = 1;
    const std::string transfer =
        refusal([&] { return QuantumInfo::pauli_transfer_matrix(five, options); });
    EXPECT_NE(transfer.find(needs(kStrings * kStrings * sizeof(double) +
                                  kStrings * (2 * sizeof(Complex128) + sizeof(std::size_t)))),
              std::string::npos)
        << transfer;

    // 2^22 rows: 256 TiB a matrix, more than a machine has.
    constexpr int kWide = 22;
    constexpr std::uint64_t kMatrix = (std::uint64_t{1} << (2 * kWide)) * sizeof(Complex128);
    // The Gaussian matrix, the copy the QR scales, and Q and R in two layouts each.
    const std::string haar_gate = refusal([] { return QuantumInfo::random_unitary(kWide, 1); });
    EXPECT_NE(haar_gate.find(needs(6 * kMatrix)), std::string::npos) << haar_gate;
    // The result, and the product before it, counted as large.
    const std::string local_gate =
        refusal([] { return QuantumInfo::random_local_unitary(kWide, 1); });
    EXPECT_NE(local_gate.find(needs(2 * kMatrix)), std::string::npos) << local_gate;
}

TEST(V11331GateSweeps, TransferMatricesCompose) {
    constexpr int kQubits = 4;
    constexpr std::size_t kStrings = std::size_t{1} << (2 * kQubits);
    // A row of an orthogonal matrix has norm 1, so its entries add up to at most
    // √strings. Each product is off by the error of either factor.
    const double bound =
        (2.0 * std::sqrt(static_cast<double>(kStrings)) + 2.0) * kEntryBound;
    for (int seed = 0; seed < sweep_seeds(2); ++seed) {
        std::mt19937_64 rng(kSeed + 2 + seed);
        const Matrix u = haar(1 << kQubits, rng), v = haar(1 << kQubits, rng);
        const auto ru = QuantumInfo::pauli_transfer_matrix(to_operator(u));
        const auto rv = QuantumInfo::pauli_transfer_matrix(to_operator(v));
        const auto ruv = QuantumInfo::pauli_transfer_matrix(to_operator(mul(u, v)));
        Real worst = 0;
        for (std::size_t p = 0; p < kStrings; ++p) {
            for (std::size_t q = 0; q < kStrings; ++q) {
                Real sum = 0;
                for (std::size_t s = 0; s < kStrings; ++s)
                    sum += static_cast<Real>(ru.data[p * kStrings + s]) * rv.data[s * kStrings + q];
                worst = std::max(worst, std::fabs(sum - ruv.data[p * kStrings + q]));
            }
        }
        EXPECT_LE(static_cast<double>(worst), bound) << seed;
    }
}

// =============================================================================
// Random gates
// =============================================================================

TEST(V11331GateSweeps, RandomGatesAtEveryWidth) {
    using Draw = Operator (*)(int, std::uint64_t);
    for (const Draw draw : {Draw{&QuantumInfo::random_unitary},
                            Draw{&QuantumInfo::random_local_unitary}}) {
        for (int n = 1; n <= 6; ++n) {
            std::vector<Complex128> previous;
            const auto same = [](const std::vector<Complex128>& a,
                                 const std::vector<Complex128>& b) {
                return a.size() == b.size() &&
                       std::memcmp(a.data(), b.data(), a.size() * sizeof(Complex128)) == 0;
            };
            for (int seed = 1; seed <= sweep_seeds(10); ++seed) {
                SCOPED_TRACE(std::to_string(n) + " qubits, seed " + std::to_string(seed));
                const Operator op = draw(n, seed);
                const std::vector<Complex128> data(op.data.begin(), op.data.end());
                ASSERT_EQ(data.size(), std::size_t{1} << (2 * n));
                EXPECT_LE(deviation(to_matrix(data)), 64.0 * std::ldexp(kEps, n));
                const Operator again = draw(n, seed);
                EXPECT_TRUE(same(data, {again.data.begin(), again.data.end()}));
                EXPECT_FALSE(same(data, previous));
                previous = data;
            }
        }
    }
}
