// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// 1.1.34.0 - the concurrence canonical decomposition of a gate, and its spectrum.

#include <gtest/gtest.h>

#include "lindblad/constants.hpp"
#include "lindblad/errors.hpp"
#include "lindblad/gate_analysis.hpp"
#include "v11331_helpers.hpp"
#include "v11340_helpers.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace lindblad;
using namespace v11331;
using namespace v11340;

namespace {

constexpr std::uint64_t kSeed = 0x5EED1340ULL;

// =============================================================================
// Gates in long double
// =============================================================================

// high ⊗ low for square matrices of any size
Matrix tensor(const Matrix& high, const Matrix& low) {
    const int h = side(high), l = side(low), n = h * l;
    Matrix out(static_cast<std::size_t>(n) * n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            out[i * n + j] = high[(i / l) * h + j / l] * low[(i % l) * l + j % l];
    return out;
}

Matrix transposed(const Matrix& m) {
    const int n = side(m);
    Matrix out(m.size());
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) out[i * n + j] = m[j * n + i];
    return out;
}

Matrix adjoint(const Matrix& m) {
    Matrix out = transposed(m);
    for (Cx& z : out) z = conj(z);
    return out;
}

Matrix times_phase(Matrix m, Real angle) {
    for (Cx& z : m) z = unit(angle) * z;
    return m;
}

Matrix diagonal(const std::vector<Cx>& d) {
    const std::size_t n = d.size();
    Matrix out(n * n);
    for (std::size_t i = 0; i < n; ++i) out[i * n + i] = d[i];
    return out;
}

// The gate that sends |x⟩ to |image(x)⟩.
template <typename Image>
Matrix permutation(int n_qubits, Image image) {
    const std::size_t rows = std::size_t{1} << n_qubits;
    Matrix out(rows * rows);
    for (std::size_t x = 0; x < rows; ++x) out[image(x) * rows + x] = {1, 0};
    return out;
}

// diag(1, ..., 1, e^(i·angle))
Matrix controlled_phase(int n_qubits, Real angle) {
    std::vector<Cx> d(std::size_t{1} << n_qubits, Cx{1, 0});
    d.back() = unit(angle);
    return diagonal(d);
}

// A Haar gate of determinant 1 on each qubit.
Matrix special_local(int n_qubits, std::mt19937_64& rng) {
    Matrix out = {{1, 0}};
    for (int q = 0; q < n_qubits; ++q) {
        const Matrix g = haar(2, rng);
        const Cx det = g[0] * g[3] - g[1] * g[2];
        out = tensor(times_phase(g, -std::atan2(det.im, det.re) / 2), out);
    }
    return out;
}

Operator identity(int n_qubits) {
    return to_operator(permutation(n_qubits, [](std::size_t x) { return x; }));
}

struct Named {
    std::string name;
    Matrix gate;
};

std::vector<Named> gates(int n, std::mt19937_64& rng) {
    const std::size_t rows = std::size_t{1} << n;
    Matrix fourier(rows * rows);
    for (std::size_t i = 0; i < rows; ++i)
        for (std::size_t j = 0; j < rows; ++j) {
            const Cx z = unit(Real(TWO_PI) * static_cast<Real>(i * j % rows) / rows);
            fourier[i * rows + j] = Cx{1 / std::sqrt(static_cast<Real>(rows)), 0} * z;
        }
    std::vector<std::size_t> order(rows);
    for (std::size_t i = 0; i < rows; ++i) order[i] = i;
    for (std::size_t i = rows; i-- > 1;) std::swap(order[i], order[rng() % (i + 1)]);
    std::vector<Cx> phases(rows);
    for (Cx& z : phases) z = unit(TWO_PI * next_unit(rng));
    return {
        {"identity", permutation(n, [](std::size_t x) { return x; })},
        {"swap chain", permutation(n, [&](std::size_t x) { return x / 2 + x % 2 * (rows / 2); })},
        {"increment", permutation(n, [&](std::size_t x) { return (x + 1) % rows; })},
        {"random permutation", permutation(n, [&](std::size_t x) { return order[x]; })},
        {"controlled Z", controlled_phase(n, PI)},
        {"controlled phase", controlled_phase(n, 0.3L)},
        {"diagonal", diagonal(phases)},
        {"Fourier", fourier},
        {"local", times_phase(special_local(n, rng), 0.7L)},
        {"Haar", haar(static_cast<int>(rows), rng)},
        {"another Haar", haar(static_cast<int>(rows), rng)},
    };
}

// =============================================================================
// The decomposition, checked
// =============================================================================

// (-iY)⊗...⊗(-iY)
Matrix spin_flip(int n_qubits) {
    const Matrix minus_i_y = {{0}, {-1}, {1}, {0}};
    Matrix out = {{1, 0}};
    for (int q = 0; q < n_qubits; ++q) out = tensor(minus_i_y, out);
    return out;
}

// max |KᵀSK - S|
double form_error(const Matrix& K, const Matrix& S) {
    return worst_difference(mul(transposed(K), mul(S, K)), S);
}

// U = e^(i·phase)·K1·E·diag(e^(i·angles))·E†·K2
Matrix rebuild(const ConcurrenceCanonical& d) {
    const Matrix E = to_matrix(d.E.data);
    std::vector<Cx> entries;
    for (const double a : d.angles) entries.push_back(unit(a));
    const Matrix A = mul(E, mul(diagonal(entries), adjoint(E)));
    return times_phase(mul(to_matrix(d.K1.data), mul(A, to_matrix(d.K2.data))), d.phase);
}

// The largest distance on the circle between the angles of two spectra, matched in the
// order of the circle at the best of all starting points.
double spectrum_distance(std::vector<double> x, std::vector<double> y) {
    const auto wrap = [](std::vector<double>& v) {
        for (double& a : v) a = std::remainder(a, TWO_PI);
        std::sort(v.begin(), v.end());
    };
    wrap(x);
    wrap(y);
    if (x.size() != y.size()) return std::numeric_limits<double>::infinity();
    double best = std::numeric_limits<double>::infinity();
    for (std::size_t start = 0; start < x.size(); ++start) {
        double worst = 0.0;
        for (std::size_t i = 0; i < x.size(); ++i)
            worst = std::max(worst, std::abs(std::remainder(x[i] - y[(i + start) % x.size()],
                                                            TWO_PI)));
        best = std::min(best, worst);
    }
    return best;
}

// The same, whichever root of the determinant each spectrum was computed with.
double turned_distance(const std::vector<double>& x, const std::vector<double>& y) {
    double best = std::numeric_limits<double>::infinity();
    for (std::size_t turn = 0; turn < x.size(); ++turn) {
        std::vector<double> turned = y;
        for (double& a : turned)
            a += 2.0 * TWO_PI * static_cast<double>(turn) / static_cast<double>(x.size());
        best = std::min(best, spectrum_distance(x, turned));
    }
    return best;
}

double spectrum_bound(int n_qubits) { return 64.0 * std::ldexp(1.0, n_qubits) * kEps; }

// A random member of K: real orthogonal in the entangler basis for even n, symplectic
// for odd n. e^X for a random X of its Lie algebra, by squaring a Taylor series.
Matrix random_member(int n_qubits, const Matrix& S, std::mt19937_64& rng) {
    const int rows = 1 << n_qubits;
    // e^X is in K for an antihermitian X with XᵀS + SX = 0. Since SᵀS = I, the part of
    // any X that satisfies it is (X - Sᵀ·Xᵀ·S) / 2.
    Matrix x(static_cast<std::size_t>(rows) * rows);
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j <= i; ++j) {
            const Cx z{2.0 * next_unit(rng) - 1.0, 2.0 * next_unit(rng) - 1.0};
            x[i * rows + j] = i == j ? Cx{0, z.im} : z;
            if (i != j) x[j * rows + i] = {-z.re, z.im};
        }
    }
    const Matrix other = mul(transposed(S), mul(transposed(x), S));
    constexpr int kHalvings = 8, kTerms = 14;
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = x[i] - other[i];
        x[i].re = std::ldexp(x[i].re, -1 - kHalvings);
        x[i].im = std::ldexp(x[i].im, -1 - kHalvings);
    }
    Matrix out = diagonal(std::vector<Cx>(rows, Cx{1, 0})), term = out;
    for (int k = 1; k <= kTerms; ++k) {
        term = mul(term, x);
        for (Cx& z : term) z = {z.re / k, z.im / k};
        for (std::size_t i = 0; i < out.size(); ++i) out[i] = out[i] + term[i];
    }
    for (int k = 0; k < kHalvings; ++k) out = mul(out, out);
    return out;
}

}  // namespace

TEST(V11340ConcurrenceCanonical, RebuildsEveryGateFromTwoMembersOfTheGroup) {
    std::mt19937_64 rng(kSeed);
    for (int n = 2; n <= 6; ++n) {
        const Matrix S = spin_flip(n);
        const double bound = 256.0 * std::ldexp(1.0, n) * kEps;
        for (const auto& [name, gate] : gates(n, rng)) {
            const std::string label = name + " on " + std::to_string(n) + " qubits";
            const Operator op = to_operator(gate);
            const ConcurrenceCanonical d = QuantumInfo::concurrence_canonical_decomposition(op);
            EXPECT_LE(worst_difference(rebuild(d), to_matrix(op.data)), bound) << label;
            EXPECT_LE(form_error(to_matrix(d.K1.data), S), bound) << label;
            EXPECT_LE(form_error(to_matrix(d.K2.data), S), bound) << label;
            EXPECT_LE(deviation(to_matrix(d.K1.data)), bound) << label;
            EXPECT_LE(deviation(to_matrix(d.K2.data)), bound) << label;

            // The angles are half the spectrum, but for a last one lowered by π, and add up
            // to a multiple of 2π.
            const std::vector<double> spectrum = QuantumInfo::concurrence_spectrum(op);
            ASSERT_EQ(d.angles.size(), spectrum.size()) << label;
            EXPECT_TRUE(std::is_sorted(spectrum.begin(), spectrum.end())) << label;
            double sum = 0.0;
            for (std::size_t j = 0; j < spectrum.size(); ++j) {
                const bool lowered = j + 1 == spectrum.size() && d.angles[j] < spectrum[j] / 2.0 - 1.0;
                EXPECT_EQ(d.angles[j], spectrum[j] / 2.0 - (lowered ? PI : 0.0)) << label;
                sum += d.angles[j];
            }
            EXPECT_NEAR(std::remainder(sum, TWO_PI), 0.0, 4.0 * bound) << label;
        }
    }
}

// K1 and K2 have determinant 1. On two qubits that makes them local gates, whose
// operator Schmidt decomposition has one term; with determinant -1 they would hold a
// SWAP.
TEST(V11340ConcurrenceCanonical, TheFactorsOfATwoQubitGateAreLocal) {
    std::mt19937_64 rng(kSeed);
    for (int trial = 0; trial < 5; ++trial) {
        for (const auto& [name, gate] : gates(2, rng)) {
            const ConcurrenceCanonical d =
                QuantumInfo::concurrence_canonical_decomposition(to_operator(gate));
            for (const Operator* K : {&d.K1, &d.K2})
                EXPECT_LE(QuantumInfo::operator_schmidt(*K, {0}).s[1], 1024.0 * kEps) << name;
        }
    }
}

TEST(V11340ConcurrenceCanonical, TheBasisIsTheOneDocumented) {
    std::mt19937_64 rng(kSeed);
    const Real h = std::sqrt(Real(0.5));
    for (int n = 2; n <= 5; ++n) {
        const std::size_t rows = std::size_t{1} << n;
        Matrix want(rows * rows);
        for (std::size_t x = 0; x < rows / 2; ++x) {
            const std::size_t flipped = rows - 1 - x;
            const Real s = std::popcount(x) % 2 == 0 ? 1 : -1;
            if (n % 2 == 0) {
                want[x * rows + 2 * x] = {h, 0};
                want[flipped * rows + 2 * x] = {s * h, 0};
                want[x * rows + 2 * x + 1] = {0, h};
                want[flipped * rows + 2 * x + 1] = {0, -s * h};
            } else {
                want[x * rows + 2 * x] = {1, 0};
                want[flipped * rows + 2 * x + 1] = {s, 0};
            }
        }
        const ConcurrenceCanonical d = QuantumInfo::concurrence_canonical_decomposition(
            to_operator(haar(static_cast<int>(rows), rng)));
        EXPECT_LE(worst_difference(to_matrix(d.E.data), want), 2.0 * kEps) << n;
        // EᵀSE is what makes K1 and K2 orthogonal or symplectic in it.
        Matrix form(rows * rows);
        for (std::size_t j = 0; j < rows; ++j) {
            if (n % 2 == 0) form[j * rows + j] = {1, 0};
            else form[(j ^ 1) * rows + j] = {j % 2 == 0 ? Real(1) : Real(-1), 0};
        }
        EXPECT_LE(worst_difference(mul(transposed(want), mul(spin_flip(n), want)), form), 4.0 * kEps);
    }
}

// Gates put together from known angles and random members of the group.
TEST(V11340ConcurrenceSpectrum, FindsTheAnglesAGateWasBuiltFrom) {
    std::mt19937_64 rng(kSeed);
    for (int n = 2; n <= 6; ++n) {
        const std::size_t rows = std::size_t{1} << n;
        const Matrix S = spin_flip(n);
        const Matrix E = to_matrix(QuantumInfo::concurrence_canonical_decomposition(
                                       QuantumInfo::random_unitary(n, kSeed)).E.data);
        for (int trial = 0; trial < (n < 6 ? 4 : 1); ++trial) {
            std::vector<double> angles(rows);
            double sum = 0.0;
            for (std::size_t j = 0; j < rows; ++j) {
                angles[j] = n % 2 == 1 && j % 2 == 1 ? angles[j - 1] : 2.0 * next_unit(rng) - 1.0;
                sum += angles[j];
            }
            std::vector<Cx> entries;
            std::vector<double> want;
            for (double& a : angles) {
                a -= sum / static_cast<double>(rows);  // determinant 1
                entries.push_back(unit(a));
                want.push_back(2.0 * a);
            }
            const Matrix K1 = random_member(n, S, rng), K2 = random_member(n, S, rng);
            ASSERT_LE(form_error(K1, S), kEps);
            const Matrix gate = mul(K1, mul(mul(E, mul(diagonal(entries), adjoint(E))), K2));
            std::sort(want.begin(), want.end());
            const auto got = QuantumInfo::concurrence_spectrum(to_operator(gate));
            ASSERT_EQ(got.size(), want.size());
            for (std::size_t j = 0; j < rows; ++j)
                EXPECT_NEAR(got[j], want[j], spectrum_bound(n)) << n << " qubits, angle " << j;
        }
    }
}

TEST(V11340ConcurrenceSpectrum, EachAngleOccursTwiceForAnOddNumberOfQubits) {
    std::mt19937_64 rng(kSeed);
    for (const int n : {3, 5}) {
        for (const auto& [name, gate] : gates(n, rng)) {
            const auto spectrum = QuantumInfo::concurrence_spectrum(to_operator(gate));
            for (std::size_t j = 0; j < spectrum.size(); j += 2)
                EXPECT_EQ(spectrum[j], spectrum[j + 1]) << name << " on " << n << " qubits";
        }
    }
}

TEST(V11340ConcurrenceSpectrum, IsConstantForALocalGate) {
    std::mt19937_64 rng(kSeed);
    for (int n = 2; n <= 6; ++n) {
        const Matrix local = special_local(n, rng);
        for (const double a : QuantumInfo::concurrence_spectrum(to_operator(local)))
            EXPECT_NEAR(a, 0.0, spectrum_bound(n)) << n;
        const auto turned = QuantumInfo::concurrence_spectrum(to_operator(times_phase(local, 1.9L)));
        EXPECT_NEAR(turned.back() - turned.front(), 0.0, 2.0 * spectrum_bound(n)) << n;
    }
}

TEST(V11340ConcurrenceSpectrum, LocalGatesChangeNothingAndAPhaseTurnsIt) {
    std::mt19937_64 rng(kSeed);
    for (int n = 2; n <= 5; ++n) {
        for (const auto& [name, gate] : gates(n, rng)) {
            const auto spectrum = QuantumInfo::concurrence_spectrum(to_operator(gate));
            const Matrix dressed = mul(special_local(n, rng), mul(gate, special_local(n, rng)));
            EXPECT_LE(spectrum_distance(QuantumInfo::concurrence_spectrum(to_operator(dressed)),
                                        spectrum),
                      2.0 * spectrum_bound(n))
                << name << " on " << n << " qubits";
            const Real angle = TWO_PI * next_unit(rng);
            EXPECT_LE(turned_distance(QuantumInfo::concurrence_spectrum(
                                          to_operator(times_phase(dressed, angle))),
                                      spectrum),
                      2.0 * spectrum_bound(n))
                << name << " on " << n << " qubits, phase " << static_cast<double>(angle);
        }
    }
}

// In the entangler basis XX, YY and ZZ are diagonal, so the interaction of the KAK
// decomposition gives the four angles.
TEST(V11340ConcurrenceSpectrum, AgreesWithTheWeylCoordinates) {
    std::mt19937_64 rng(kSeed);
    for (int trial = 0; trial < 20; ++trial) {
        for (const auto& [name, gate] : gates(2, rng)) {
            const Operator op = to_operator(gate);
            const WeylCoordinates k = QuantumInfo::weyl_coordinates(op);
            const std::vector<double> want = {
                2.0 * (-k.kx + k.ky - k.kz), 2.0 * (-k.kx - k.ky + k.kz),
                2.0 * (k.kx + k.ky + k.kz), 2.0 * (k.kx - k.ky - k.kz)};
            EXPECT_LE(turned_distance(QuantumInfo::concurrence_spectrum(op), want), 4096.0 * kEps)
                << name;
        }
    }
}

// det CCZ = -1, the edge of the range of its angle: rounding must not choose the root.
TEST(V11340ConcurrenceSpectrum, RoundingDoesNotChooseTheRoot) {
    // Eight times the last one is still within the tolerance.
    for (const double nudge : {-1e-15, 0.0, 1e-15, DEFAULT_PHYSICAL_ATOL / 10.0}) {
        const Operator op = to_operator(times_phase(controlled_phase(3, PI), nudge));
        const auto got = QuantumInfo::concurrence_spectrum(op);
        for (std::size_t j = 0; j < 8; ++j)
            EXPECT_NEAR(got[j], j < 6 ? -PI_4 : 3.0 * PI_4, DEFAULT_PHYSICAL_ATOL) << "nudge " << nudge;
        EXPECT_NEAR(QuantumInfo::concurrence_canonical_decomposition(op).phase, PI / 8.0, DEFAULT_PHYSICAL_ATOL);
    }
}

// The same edge for an angle of the spectrum: two of these are π, on either side of it.
TEST(V11340ConcurrenceSpectrum, RoundingDoesNotMoveAnAngleFromOneEndToTheOther) {
    for (const double nudge : {-1e-15, 0.0, 1e-15, DEFAULT_PHYSICAL_ATOL / 10.0}) {
        // XX, YY and ZZ with these coordinates have the angles ±(π + 2·nudge), 0 and 0.
        const Operator op = to_operator(interaction({PI_4 + nudge / 2.0, PI_4 + nudge / 2.0, 0.0}));
        const auto got = QuantumInfo::concurrence_spectrum(op);
        EXPECT_NEAR(got[0], 0.0, DEFAULT_PHYSICAL_ATOL);
        EXPECT_NEAR(got[1], 0.0, DEFAULT_PHYSICAL_ATOL);
        EXPECT_NEAR(got[2], PI, DEFAULT_PHYSICAL_ATOL);
        EXPECT_NEAR(got[3], PI, DEFAULT_PHYSICAL_ATOL);
    }
}

TEST(V11340ConcurrenceSpectrum, TheBoundaryToleranceIsTheOneAsked) {
    constexpr double kAbove = 1e-6;  // how far arg(det U) is above -π
    const Operator op = to_operator(controlled_phase(3, -PI + kAbove));
    CanonicalOptions wide;
    wide.boundary_atol = 10.0 * kAbove;
    CanonicalOptions none;
    none.boundary_atol = 0.0;
    const auto phase = [&op](const CanonicalOptions& options) {
        return QuantumInfo::concurrence_canonical_decomposition(op, options).phase;
    };
    EXPECT_NEAR(phase({}), (-PI + kAbove) / 8.0, 1e-14);
    EXPECT_NEAR(phase(none), (-PI + kAbove) / 8.0, 1e-14);
    EXPECT_NEAR(phase(wide), (PI + kAbove) / 8.0, 1e-14);
    EXPECT_NEAR(QuantumInfo::concurrence_spectrum(op).back(), PI_4 - kAbove / 4.0, 1e-14);
    EXPECT_NEAR(QuantumInfo::concurrence_spectrum(op, wide).back(), 3.0 * PI_4 + 0.75 * kAbove,
                1e-14);
}

TEST(V11340ConcurrenceCanonical, RefusesWhatItCannotDecompose) {
    const auto both = [](const Operator& op, const CanonicalOptions& options) {
        EXPECT_EQ(refused_by([&] {
                      (void)QuantumInfo::concurrence_canonical_decomposition(op, options);
                  }),
                  "QuantumInfo::concurrence_canonical_decomposition");
        EXPECT_EQ(refused_by([&] { (void)QuantumInfo::concurrence_spectrum(op, options); }),
                  "QuantumInfo::concurrence_spectrum");
    };
    CanonicalOptions lifted;
    lifted.qubit_limit = QubitLimit::Lift;
    both(identity(1), {});
    both(identity(ENFORCED_MAX_CANONICAL_QUBITS + 1), {});
    both(identity(LIFTED_MAX_CANONICAL_QUBITS + 1), lifted);
    EXPECT_EQ(QuantumInfo::concurrence_spectrum(
                  identity(ENFORCED_MAX_CANONICAL_QUBITS + 1), lifted),
              std::vector<double>(std::size_t{2} << ENFORCED_MAX_CANONICAL_QUBITS, 0.0));

    Operator broken = identity(3);
    broken.data.pop_back();
    both(broken, {});
    broken = identity(3);
    broken.data[5].imag = std::numeric_limits<double>::quiet_NaN();
    both(broken, {});
    broken = identity(3);
    broken.data[0].real = 1.5;
    both(broken, {});
    for (const double atol : {-1e-9, std::numeric_limits<double>::infinity(),
                              std::numeric_limits<double>::quiet_NaN()}) {
        CanonicalOptions options;
        options.boundary_atol = atol;
        both(identity(3), options);
    }
}

// What a policy lets through is decomposed when it is nearly unitary, repaired when that
// is asked, and refused when nothing of the form is near it.
TEST(V11340ConcurrenceCanonical, AMatrixThatIsNotUnitaryGoesByThePolicy) {
    const Quiet quiet;
    std::mt19937_64 rng(kSeed);
    for (const int n : {2, 3}) {
        const Matrix gate = haar(1 << n, rng);
        const Matrix S = spin_flip(n);
        CanonicalOptions ignore, repair;
        ignore.validation.policy = Validation::Ignore;
        repair.validation.repair = Repair::Attempt;

        constexpr double kOff = 1e-8;
        Operator near = to_operator(gate);
        near.data[1].real += kOff;
        const ConcurrenceCanonical d =
            QuantumInfo::concurrence_canonical_decomposition(near, ignore);
        EXPECT_LE(worst_difference(rebuild(d), to_matrix(near.data)), 20.0 * kOff);
        EXPECT_LE(form_error(to_matrix(d.K2.data), S), 20.0 * kOff);

        Operator far = to_operator(gate);
        for (Complex128& z : far.data) z.real *= 1.5;
        const ConcurrenceCanonical fixed =
            QuantumInfo::concurrence_canonical_decomposition(far, repair);
        EXPECT_LE(deviation(rebuild(fixed)), 1e-12);
        EXPECT_THROW((void)QuantumInfo::concurrence_canonical_decomposition(far, ignore),
                     RuntimeFailure);
        EXPECT_THROW((void)QuantumInfo::concurrence_spectrum(far, ignore), RuntimeFailure);

        // Zero is rebuilt exactly, by a K2 that is not of the group.
        Operator zero = to_operator(gate);
        for (Complex128& z : zero.data) z = Complex128(0.0, 0.0);
        EXPECT_THROW((void)QuantumInfo::concurrence_canonical_decomposition(zero, ignore),
                     RuntimeFailure);
    }
}

// These have determinant 1 and leave the form alone, so K1 = A = I and K2 = U would
// rebuild them; but they are not unitary, and K2 must be. U is e^t and e^-t on the
// eigenvectors of a generator whose imaginary multiples are in the group.
TEST(V11340ConcurrenceCanonical, AFactorThatIsNotUnitaryIsNotReturned) {
    CanonicalOptions ignore;
    ignore.validation.policy = Validation::Ignore;
    for (const int n : {2, 3, 4, 5}) {
        const std::size_t rows = std::size_t{1} << n;
        for (const Real t : {1e-4L, 0.5L}) {
            // Z on qubit 0 for either parity: i·Z is in the algebra of the group.
            std::vector<Cx> d(rows);
            for (std::size_t x = 0; x < rows; ++x) d[x] = {std::exp(x % 2 == 0 ? t : -t), 0};
            const Matrix gate = diagonal(d);
            ASSERT_LE(form_error(gate, spin_flip(n)), 4.0 * kEps);
            EXPECT_THROW((void)QuantumInfo::concurrence_canonical_decomposition(
                             to_operator(gate), ignore),
                         RuntimeFailure)
                << n << " qubits, t = " << static_cast<double>(t);
        }
    }
}
