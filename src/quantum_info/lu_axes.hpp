// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

#pragma once

// lu_axes.hpp - the axes of each qubit that two states equivalent under one-qubit
// gates must share
//
// INTERNAL header (src/, not include/). Include it only from a source file that
// CMakeLists.txt builds with -fno-fast-math -ffp-contract=off.

#include "local_unitaries.hpp"

#include <array>
#include <string>
#include <vector>

namespace lindblad {
namespace detail {

// A rotation of the Bloch sphere. Its rows are the new x, y and z axes.
using Frame = std::array<std::array<double, 3>, 3>;

// T[Σ_q s_q·4^q] = ⟨v|P_s|v⟩ for the Pauli string with s_q on qubit q, where I, X, Y and Z
// are 0, 1, 2 and 3. A gate U_q on qubit q turns the entries with s_q > 0 by the rotation
// of U_q, and nothing else.
std::vector<double> correlation_tensor(const strict::Amplitudes& v, int n_qubits);

// The W with W·(r·σ)·W† = (F·r)·σ, of determinant 1.
strict::Mat2 frame_unitary(const Frame& F);

// What is known of the gate O_q on a qubit, written in the two frames as
// D = (frame of psi)·O_q·(frame of phi)ᵀ.
enum class Known {
    Nothing,  // any rotation
    Axis,     // D keeps the z axis or turns it over
    Frame     // D is one of the four rotations by 0 or π about x, y and z
};

struct QubitAxes {
    Known known = Known::Nothing;
    Frame psi{}, phi{};
    // How far the true rotation can be, in radians, from one that keeps the z axis or turns it
    // over, and from one that D allows. The second is never the smaller.
    double axis_error = 0.0;
    double error = 0.0;
    // For Known::Nothing: whether some gap between eigenvalues is larger than rounding,
    // though not large enough for the distance allowed.
    bool gap_seen = false;
};

struct SharedAxes {
    std::vector<QubitAxes> qubits;
    // Set when an invariant differs: then no one-qubit gates reach the distance.
    bool differs = false;
    std::string difference;
};

// Bounds on how far the tensor of psi can be from that of phi turned by the gates looked for,
// in the Euclidean norm.
struct TensorBounds {
    double distance = 0.0;    // in all
    double rounding = 0.0;    // for states that are equal but for rounding
    double per_radian = 0.0;  // added for each radian by which an axis can be off
};

// Assumes rotations O_q that bring the tensor of phi to within bounds.distance of that of psi,
// and derives what they must be. Every bound follows from that assumption, so `differs` is a
// proof that there are none.
//
// For a qubit p, the entries T[p, S] summed over a set of strings S on the other qubits as
// M = Σ_S T[·, S]·T[·, S]ᵀ, a 3 x 3 matrix, turn with O_p and with nothing else when the set
// is one that the other rotations keep. Without knowledge of the others that is every string
// with the same support. Each axis found splits the sets further, which can show the axes of
// other qubits, so this is repeated until nothing is found. An eigenvector of M is an axis,
// known to within the error of M over the gap between its eigenvalue and the others.
//
//   psi, phi = 4^n_qubits entries each, as from correlation_tensor
SharedAxes shared_axes(const std::vector<double>& psi, const std::vector<double>& phi,
                       int n_qubits, const TensorBounds& bounds);

// The same for two states and one-qubit gates U with ‖psi - e^(iα)·U·phi‖ <= distance.
//   rounding = a bound on the rounding error of either state, in norm
SharedAxes shared_axes(const strict::Amplitudes& psi, const strict::Amplitudes& phi,
                       int n_qubits, double distance, double rounding);

}  // namespace detail
}  // namespace lindblad
