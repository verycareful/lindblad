// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// lu_axes.cpp - the axes of each qubit that two states equivalent under one-qubit gates
// must share
//
// Compiled -fno-fast-math -ffp-contract=off (see the top-level CMakeLists.txt).

#include "lu_axes.hpp"

#include "lindblad/constants.hpp"
#include "lindblad/detail/validate_physical.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

namespace lindblad {
namespace detail {

namespace {

using strict::Amplitudes;
using strict::Cx;
using Vec3 = std::array<double, 3>;

constexpr double kEps = std::numeric_limits<double>::epsilon();

// An axis known less well than this is not used: every bound that follows would grow by its
// error. This decides what is found, never whether it is right.
constexpr double kWorstAxisError = 1e-2;

// In one round, only axes known to within this factor of the best one are taken. The others
// can come out better once those are in use.
constexpr double kRoundFactor = 4.0;

Frame identity_frame() { return {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}}; }

// F·G: first G, then F.
Frame operator*(const Frame& F, const Frame& G) {
    Frame out{};
    for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 3; ++k)
            for (int j = 0; j < 3; ++j) out[i][j] += F[i][k] * G[k][j];
    return out;
}

// A frame whose z axis is the unit vector z.
Frame frame_along(const Vec3& z) {
    int least = 0;
    for (int i = 1; i < 3; ++i)
        if (std::abs(z[i]) < std::abs(z[least])) least = i;
    Vec3 x{};
    x[least] = 1.0;
    const double along = z[least];
    for (int i = 0; i < 3; ++i) x[i] -= along * z[i];
    const double size = std::hypot(x[0], x[1], x[2]);
    for (double& c : x) c /= size;
    const Vec3 y = {z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2],
                    z[0] * x[1] - z[1] * x[0]};
    return {x, y, z};
}

// Turns about z until x points along the unit vector (c, s).
Frame turned_to(double c, double s) { return {{{c, s, 0}, {-s, c, 0}, {0, 0, 1}}}; }

void rotate(std::vector<double>& T, int q, const Frame& F) {
    const std::size_t step = std::size_t{1} << 2 * q;
    for (std::size_t block = 0; block < T.size(); block += 4 * step) {
        for (std::size_t i = block; i < block + step; ++i) {
            const Vec3 t = {T[i + step], T[i + 2 * step], T[i + 3 * step]};
            for (int k = 0; k < 3; ++k)
                T[i + (k + 1) * step] = F[k][0] * t[0] + F[k][1] * t[1] + F[k][2] * t[2];
        }
    }
}

// A symmetric 3 x 3 matrix M = X·Xᵀ, with what its rounding error depends on.
struct Gram {
    double xx = 0, xy = 0, xz = 0, yy = 0, yz = 0, zz = 0;
    std::uint32_t columns = 0;

    double trace() const { return xx + yy + zz; }
};

// The set that a string on the other qubits belongs to, for every index of the tensor whose
// digit at the qubit in question is 0.
std::vector<std::uint32_t> set_of_each_string(const std::vector<QubitAxes>& qubits) {
    const std::size_t n = qubits.size();
    std::vector<std::uint32_t> out(std::size_t{1} << 2 * n);
    std::size_t filled = 1;
    for (std::size_t q = 0; q < n; ++q) {
        // The first digit of the set each of I, X, Y and Z is in.
        std::array<std::uint32_t, 4> digit = {0, 1, 1, 1};
        if (qubits[q].known == Known::Axis) digit = {0, 1, 1, 3};
        if (qubits[q].known == Known::Frame) digit = {0, 1, 2, 3};
        for (std::size_t d = 4; d-- > 0;)
            for (std::size_t i = 0; i < filled; ++i)
                out[d * filled + i] = out[i] + digit[d] * static_cast<std::uint32_t>(filled);
        filled *= 4;
    }
    return out;
}

// The matrix M of qubit p for every set, at the index of its first string.
std::vector<Gram> grams(const std::vector<double>& T, const std::vector<std::uint32_t>& set,
                        int p) {
    const std::size_t step = std::size_t{1} << 2 * p;
    std::vector<Gram> out(T.size() / 4);
    for (std::size_t high = 0; high < T.size() / (4 * step); ++high) {
        for (std::size_t low = 0; low < step; ++low) {
            const std::size_t i = high * 4 * step + low;
            // The digit of p is 0 in both, and is left out.
            Gram& g = out[set[i] / (4 * step) * step + set[i] % step];
            const double x = T[i + step], y = T[i + 2 * step], z = T[i + 3 * step];
            g.xx += x * x;
            g.xy += x * y;
            g.xz += x * z;
            g.yy += y * y;
            g.yz += y * z;
            g.zz += z * z;
            ++g.columns;
        }
    }
    return out;
}

// Eigenvalues ascending, with their unit eigenvectors.
struct Eigen3 {
    Vec3 values{};
    std::array<Vec3, 3> vectors{};
};

Eigen3 eigen(const Gram& g) {
    double a[3][3] = {{g.xx, g.xy, g.xz}, {g.xy, g.yy, g.yz}, {g.xz, g.yz, g.zz}};
    Frame v = identity_frame();
    // Jacobi's method converges in a handful of sweeps. The cap ends it for entries that are
    // not finite.
    constexpr int kMaxSweeps = 30;
    for (int sweep = 0; sweep < kMaxSweeps; ++sweep) {
        bool turned = false;
        for (int p = 0; p < 2; ++p) {
            for (int q = p + 1; q < 3; ++q) {
                if (!(std::abs(a[p][q]) > kEps * g.trace())) continue;
                turned = true;
                const double angle = 0.5 * std::atan2(2.0 * a[p][q], a[q][q] - a[p][p]);
                const double c = std::cos(angle), s = std::sin(angle);
                for (int k = 0; k < 3; ++k) {
                    const double x = a[k][p], y = a[k][q];
                    a[k][p] = c * x - s * y;
                    a[k][q] = s * x + c * y;
                }
                for (int k = 0; k < 3; ++k) {
                    const double x = a[p][k], y = a[q][k];
                    a[p][k] = c * x - s * y;
                    a[q][k] = s * x + c * y;
                    const double vx = v[p][k], vy = v[q][k];
                    v[p][k] = c * vx - s * vy;
                    v[q][k] = s * vx + c * vy;
                }
                a[p][q] = a[q][p] = 0.0;
            }
        }
        if (!turned) break;
    }
    std::array<int, 3> order = {0, 1, 2};
    std::stable_sort(order.begin(), order.end(),
                     [&a](int i, int j) { return a[i][i] < a[j][j]; });
    Eigen3 out;
    for (int k = 0; k < 3; ++k) {
        out.values[k] = a[order[k]][order[k]];
        out.vectors[k] = v[order[k]];
        const double size = std::hypot(out.vectors[k][0], out.vectors[k][1], out.vectors[k][2]);
        for (double& c : out.vectors[k]) c /= size;
    }
    return out;
}

// Around a known z axis: the block of M across it, and the part that joins the two.
struct Across {
    double along = 0.0;                // M[z, z]
    std::array<double, 2> values{};    // of the 2 x 2 block, ascending
    std::array<double, 2> top{};       // its eigenvector of the larger one
    double joint = 0.0;                // the length of (M[x, z], M[y, z])
    std::array<double, 2> direction{};
};

Across across(const Gram& g) {
    Across out;
    out.along = g.zz;
    const double half = 0.5 * (g.xx - g.yy), size = std::hypot(half, g.xy);
    const double mean = 0.5 * (g.xx + g.yy);
    out.values = {mean - size, mean + size};
    const double angle = 0.5 * std::atan2(g.xy, half);
    out.top = {std::cos(angle), std::sin(angle)};
    out.joint = std::hypot(g.xz, g.yz);
    const double turn = std::atan2(g.yz, g.xz);
    out.direction = {std::cos(turn), std::sin(turn)};
    return out;
}

// The angle between an eigenvector and that of a matrix within `error`, when the eigenvalue
// is `gap` from the others: its sine is at most error/(gap - error) (Davis and Kahan). The
// same holds for the directions of two vectors of length `gap` and at least gap - error.
double direction_error(double gap, double error) {
    if (!(gap > 2.0 * error)) return std::numeric_limits<double>::infinity();
    return PI_2 * error / (gap - error);
}

// The best axis found for one qubit.
struct Finding {
    double error = std::numeric_limits<double>::infinity();
    int qubit = 0;
    Known known = Known::Nothing;
    Frame psi{}, phi{};
};

std::string listed(const double* values, std::size_t count) {
    std::string out = "{";
    for (std::size_t i = 0; i < count; ++i)
        out += (i ? ", " : "") + format_residual(values[i]);
    return out + "}";
}

// The qubits other than p on which the strings of set `set` are not the identity.
std::string support_text(std::size_t set, int p, int n_qubits) {
    std::string out;
    for (int q = 0, digit = 0; q < n_qubits; ++q) {
        if (q == p) continue;
        if (set >> 2 * digit++ & 3U) out += (out.empty() ? "" : ", ") + std::to_string(q);
    }
    return out.empty() ? "" : " with qubits {" + out + "}";
}

class AxisSearch {
public:
    AxisSearch(const std::vector<double>& psi, const std::vector<double>& phi, int n_qubits,
               const TensorBounds& bounds)
        : n_(n_qubits), psi_(psi), phi_(phi), bounds_(bounds) {
        out_.qubits.resize(static_cast<std::size_t>(n_qubits));
        for (QubitAxes& q : out_.qubits) q.psi = q.phi = identity_frame();
    }

    SharedAxes run() {
        while (round()) {
        }
        return std::move(out_);
    }

private:
    // Returns whether an axis was found.
    bool round() {
        std::vector<double> A = psi_, B = phi_;
        double axis_errors = 0.0;
        for (int q = 0; q < n_; ++q) {
            rotate(A, q, out_.qubits[q].psi);
            rotate(B, q, out_.qubits[q].phi);
            axis_errors += out_.qubits[q].error;
        }
        error_ = bounds_.distance + bounds_.per_radian * axis_errors;
        rounding_ = bounds_.rounding + bounds_.per_radian * axis_errors;

        const std::vector<std::uint32_t> set = set_of_each_string(out_.qubits);
        std::vector<Finding> found;
        for (int p = 0; p < n_; ++p) {
            const Known known = out_.qubits[p].known;
            if (known == Known::Frame) continue;
            const std::vector<Gram> a = grams(A, set, p), b = grams(B, set, p);
            Finding best;
            best.qubit = p;
            for (std::size_t s = 0; s < a.size() && !out_.differs; ++s) {
                if (a[s].columns == 0) continue;
                if (known == Known::Nothing)
                    look_for_axis(a[s], b[s], s, best);
                else
                    look_across(a[s], b[s], s, best);
            }
            if (out_.differs) return false;
            if (best.error <= kWorstAxisError) found.push_back(best);
        }
        double least = std::numeric_limits<double>::infinity();
        for (const Finding& f : found) least = std::min(least, f.error);
        for (const Finding& f : found) {
            if (f.error > kRoundFactor * least) continue;
            QubitAxes& q = out_.qubits[f.qubit];
            q.known = f.known;
            if (f.known == Known::Axis) q.axis_error = f.error;
            q.psi = f.psi * q.psi;
            q.phi = f.phi * q.phi;
            q.error += f.error;
        }
        return !found.empty();
    }

    // How far the two matrices of one set can be apart. With X and Y the parts of the
    // tensors they come from, XXᵀ - YYᵀ = X(X - Y)ᵀ + (X - Y)Yᵀ.
    static double bound(const Gram& a, const Gram& b, double tensor_error) {
        constexpr double kSteps = 32.0;  // those of the eigenvalues, on top of the sum
        return tensor_error * (std::sqrt(a.trace()) + std::sqrt(b.trace())) +
               (kSteps + a.columns) * kEps * (a.trace() + b.trace());
    }

    // Eigenvalues move by no more than the matrix does (Weyl).
    void compare(const double* a, const double* b, std::size_t count, double error,
                 std::size_t set, int p) {
        double worst = 0.0;
        for (std::size_t i = 0; i < count; ++i) worst = std::max(worst, std::abs(a[i] - b[i]));
        if (!(worst > error) || out_.differs) return;
        out_.differs = true;
        out_.difference = "the squared correlations of qubit " + std::to_string(p) +
                          support_text(set, p, n_) + " have the invariants " + listed(a, count) +
                          " and " + listed(b, count) + ", which differ by " +
                          format_residual(worst) + ", over the " + format_residual(error) +
                          " that the distance allows";
    }

    void look_for_axis(const Gram& a, const Gram& b, std::size_t set, Finding& best) {
        const double error = bound(a, b, error_);
        const Eigen3 x = eigen(a), y = eigen(b);
        compare(x.values.data(), y.values.data(), 3, error, set, best.qubit);
        const double low = x.values[1] - x.values[0], high = x.values[2] - x.values[1];
        const int k = low > high ? 0 : 2;
        const double gap = std::max(low, high);
        if (gap > 2.0 * bound(a, b, rounding_)) out_.qubits[best.qubit].gap_seen = true;
        const double off = direction_error(gap, error);
        if (!(off < best.error)) return;
        best.error = off;
        best.known = Known::Axis;
        best.psi = frame_along(x.vectors[k]);
        best.phi = frame_along(y.vectors[k]);
    }

    void look_across(const Gram& a, const Gram& b, std::size_t set, Finding& best) {
        const double error = bound(a, b, error_);
        const Across x = across(a), y = across(b);
        const double u[] = {x.along, x.values[0], x.values[1], x.joint};
        const double v[] = {y.along, y.values[0], y.values[1], y.joint};
        compare(u, v, 4, error, set, best.qubit);
        const auto take = [&best](double off, const std::array<double, 2>& p,
                                  const std::array<double, 2>& q) {
            if (!(off < best.error)) return;
            best.error = off;
            best.known = Known::Frame;
            best.psi = turned_to(p[0], p[1]);
            best.phi = turned_to(q[0], q[1]);
        };
        take(direction_error(x.values[1] - x.values[0], error), x.top, y.top);
        take(direction_error(x.joint, error), x.direction, y.direction);
    }

    int n_;
    const std::vector<double>& psi_;
    const std::vector<double>& phi_;
    TensorBounds bounds_;
    // Bounds on the distance between the two tensors in the frames of this round, with the
    // distance allowed and for rounding alone.
    double error_ = 0.0, rounding_ = 0.0;
    SharedAxes out_;
};

}  // namespace

std::vector<double> correlation_tensor(const Amplitudes& v, int n_qubits) {
    // The entry ⟨x|ρ|y⟩ at Σ_q (x_q + 2·y_q)·4^q.
    std::vector<std::size_t> spread(v.size());
    for (std::size_t x = 0; x < v.size(); ++x)
        for (int q = 0; q < n_qubits; ++q) spread[x] |= (x >> q & 1U) << 2 * q;
    std::vector<Cx> t(v.size() * v.size());
    for (std::size_t x = 0; x < v.size(); ++x)
        for (std::size_t y = 0; y < v.size(); ++y)
            t[spread[x] + 2 * spread[y]] = v[x] * strict::conj(v[y]);
    for (std::size_t step = 1; step < t.size(); step *= 4) {
        for (std::size_t block = 0; block < t.size(); block += 4 * step) {
            for (std::size_t i = block; i < block + step; ++i) {
                const Cx r00 = t[i], r10 = t[i + step], r01 = t[i + 2 * step],
                         r11 = t[i + 3 * step];
                const Cx d = r01 - r10;
                t[i] = r00 + r11;
                t[i + step] = r01 + r10;
                t[i + 2 * step] = {-d.im, d.re};
                t[i + 3 * step] = r00 - r11;
            }
        }
    }
    std::vector<double> out(t.size());
    for (std::size_t i = 0; i < t.size(); ++i) out[i] = t[i].re;
    return out;
}

strict::Mat2 frame_unitary(const Frame& F) {
    // The unit quaternion (w, x, y, z) of the rotation, from its largest component, so that
    // nothing is divided by a small number.
    const double squares[4] = {1 + F[0][0] + F[1][1] + F[2][2], 1 + F[0][0] - F[1][1] - F[2][2],
                               1 - F[0][0] + F[1][1] - F[2][2], 1 - F[0][0] - F[1][1] + F[2][2]};
    const int largest =
        static_cast<int>(std::max_element(squares, squares + 4) - squares);
    const double wx = F[2][1] - F[1][2], wy = F[0][2] - F[2][0], wz = F[1][0] - F[0][1];
    const double xy = F[0][1] + F[1][0], xz = F[0][2] + F[2][0], yz = F[1][2] + F[2][1];
    const double rows[4][4] = {{squares[0], wx, wy, wz},
                               {wx, squares[1], xy, xz},
                               {wy, xy, squares[2], yz},
                               {wz, xz, yz, squares[3]}};
    const double* r = rows[largest];
    const double size = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]);
    const double w = r[0] / size, x = r[1] / size, y = r[2] / size, z = r[3] / size;
    strict::Mat2 out;
    out.a[0][0] = {w, -z};
    out.a[0][1] = {-y, -x};
    out.a[1][0] = {y, -x};
    out.a[1][1] = {w, z};
    return out;
}

SharedAxes shared_axes(const std::vector<double>& psi, const std::vector<double>& phi,
                       int n_qubits, const TensorBounds& bounds) {
    return AxisSearch(psi, phi, n_qubits, bounds).run();
}

SharedAxes shared_axes(const Amplitudes& psi, const Amplitudes& phi, int n_qubits,
                       double distance, double rounding) {
    // With x = psi and y the turned phi, ‖xx† - yy†‖ <= ‖x - y‖·(‖x‖ + ‖y‖), and the tensor of
    // ρ has 2^(n/2) times its norm. A rotation by an error of t moves a tensor by at most t
    // times its norm.
    const double root = std::sqrt(std::ldexp(1.0, n_qubits));
    const double a = strict::norm_of(psi), b = strict::norm_of(phi);
    const TensorBounds bounds = {root * (distance + rounding) * (a + b),
                                 root * rounding * (a + b), root * b * b};
    return shared_axes(correlation_tensor(psi, n_qubits), correlation_tensor(phi, n_qubits),
                       n_qubits, bounds);
}

}  // namespace detail
}  // namespace lindblad
