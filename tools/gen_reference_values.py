#!/usr/bin/env python3
# Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
# SPDX-License-Identifier: LicenseRef-Lindblad-2.3
#
# This file is part of the Lindblad Quantum Computing Framework and is
# licensed under the Lindblad Software License Agreement, Version 2.3. The
# full text is in the LICENSE file at the root of the repository. Free for
# non-commercial and academic use; commercial use requires a separate
# Commercial License Agreement with the Author.

"""Write tests/v11331_reference_data.hpp: inputs, and what Qiskit and NumPy make of them.

The tests compare Lindblad with these values, so nothing here may come from
Lindblad. Needs Qiskit and NumPy. Takes no arguments. The seeds are fixed, so the
same library versions on the same machine write the same file. The header is
committed, and neither the build nor the tests run this script.

Conventions, Qiskit's to Lindblad's:
  coordinates        (a, b, c) of TwoQubitWeylDecomposition is (kx, ky, -kz). At
                     kx = pi/4 the points kz and -kz are one class, and Lindblad
                     returns the one with kz >= 0.
  invariants         the same three numbers: Re g1, Im g1, g2. The public function
                     rounds them to 12 decimals, so the Rust function it wraps is
                     called instead.
  transfer matrix    the same order: a string's index has qubit 0 as its lowest
                     base-4 digit.
  fidelities         the same: |Tr(A^dagger B)|^2 / d^2, and the average from it.
"""

import pathlib

import numpy as np
import qiskit
from qiskit._accelerate.two_qubit_decompose import two_qubit_local_invariants
from qiskit.circuit.library import CXGate, CZGate, SGate, SwapGate, iSwapGate
from qiskit.quantum_info import (
    PTM,
    Operator,
    average_gate_fidelity,
    process_fidelity,
    random_unitary,
)
from qiskit.synthesis import TwoQubitWeylDecomposition

OUTPUT = pathlib.Path(__file__).resolve().parent.parent / "tests" / "v11331_reference_data.hpp"
SEED = 11331
LINE_WIDTH = 100
QUARTER_PI = np.pi / 4
# How close to pi/4 a coordinate computed in double counts as being there.
BOUNDARY = 1e-10
IMAGINARY_ROUNDING = 1e-14

PAULIS = [
    np.array([[0, 1], [1, 0]], dtype=complex),
    np.array([[0, -1j], [1j, 0]]),
    np.array([[1, 0], [0, -1]], dtype=complex),
]

rng = np.random.default_rng(SEED)


# =============================================================================
# C++ text
# =============================================================================


def literal(x):
    """The exact double: an integer as it is, anything else in hexadecimal."""
    x = float(x)
    if not np.isfinite(x):
        raise ValueError(f"{x} has no literal")
    return str(int(x)) if x.is_integer() and abs(x) < 2**31 else x.hex()


def braces(values):
    lines, line = [], "    "
    for word in (literal(v) + "," for v in values):
        if len(line) + len(word) + 1 > LINE_WIDTH:
            lines.append(line)
            line = "    "
        line += word + " "
    lines.append(line)
    return "{\n" + "\n".join(s.rstrip() for s in lines) + "}"


def entries(m):
    """Row-major. A complex matrix is written as real part, imaginary part, ..."""
    flat = np.asarray(m).ravel(order="C")
    if np.iscomplexobj(flat):
        flat = np.stack([flat.real, flat.imag], axis=1).ravel()
    return braces(flat)


def table(kind, name, rows):
    body = ",\n".join("{" + ", ".join(row) + "}" for row in rows)
    return f"inline const std::vector<{kind}> {name} = {{\n{body}}};\n"


def quoted(text):
    return f'"{text}"'


# =============================================================================
# Gates
# =============================================================================


def haar(n_qubits):
    return random_unitary(2**n_qubits, seed=int(rng.integers(2**31))).data


def interaction(k):
    """exp(-i(kx XX + ky YY + kz ZZ))"""
    u = np.eye(4, dtype=complex)
    for angle, p in zip(k, PAULIS):
        u = u @ (np.cos(angle) * np.eye(4) - 1j * np.sin(angle) * np.kron(p, p))
    return u


def sqrt_swap(sign):
    a, b = (1 + sign * 1j) / 2, (1 - sign * 1j) / 2
    return np.array([[1, 0, 0, 0], [0, a, b, 0], [0, b, a, 0], [0, 0, 0, 1]], dtype=complex)


def two_qubit_gates():
    cx = CXGate().to_matrix()  # control on qubit 0
    swap = SwapGate().to_matrix()
    gates = [
        ("identity", np.eye(4, dtype=complex)),
        ("CX(0, 1)", cx),
        ("CX(1, 0)", swap @ cx @ swap),
        ("CZ", CZGate().to_matrix()),
        ("iSWAP", iSwapGate().to_matrix()),
        ("SWAP", swap),
        ("sqrt(SWAP)", sqrt_swap(1)),
        ("sqrt(SWAP) inverse", sqrt_swap(-1)),
    ]
    gates += [(f"Haar {i}", haar(2)) for i in range(24)]
    # Four different one-qubit gates, so exchanging the qubits is another gate.
    for i in range(8):
        k = np.sort(rng.uniform(0.05, QUARTER_PI - 0.05, 3))[::-1]
        k[2] *= -1 if i % 2 else 1
        before = np.kron(haar(1), haar(1))
        after = np.kron(haar(1), haar(1))
        gates.append((f"dressed {i}", after @ interaction(k) @ before))
    return gates


def coordinates(u):
    w = TwoQubitWeylDecomposition(u, fidelity=None)
    kx, ky, kz = w.a, w.b, -w.c
    if kx >= QUARTER_PI - BOUNDARY and kz < 0:
        kx, kz = np.pi / 2 - kx, -kz
    return kx, ky, kz


def gate_rows():
    for name, u in two_qubit_gates():
        yield [
            quoted(name),
            entries(u),
            braces(coordinates(u)),
            braces(two_qubit_local_invariants(u)),
        ]


def transfer_rows():
    one = [("S", SGate().to_matrix())] + [(f"Haar 1q {i}", haar(1)) for i in range(3)]
    two = [
        ("CX(0, 1)", CXGate().to_matrix()),
        ("iSWAP", iSwapGate().to_matrix()),
        ("local 2q", np.kron(haar(1), haar(1))),
    ] + [(f"Haar 2q {i}", haar(2)) for i in range(3)]
    three = [("Haar 3q", haar(3)), ("2q beside 1q", np.kron(haar(2), haar(1)))]
    for n_qubits, gates in ((1, one), (2, two), (3, three)):
        for name, u in gates:
            r = PTM(Operator(u)).data
            # A transfer matrix is real, and Qiskit stores it as complex.
            if np.abs(r.imag).max() > IMAGINARY_ROUNDING:
                raise ValueError(f"the transfer matrix of {name} is not real")
            yield [quoted(name), str(n_qubits), entries(u.astype(complex)), entries(r.real)]


def fidelity_rows():
    for n_qubits, pairs in ((1, 3), (2, 3), (3, 2)):
        for _ in range(pairs):
            a, b = haar(n_qubits), haar(n_qubits)
            yield [
                str(n_qubits),
                entries(a),
                entries(b),
                literal(process_fidelity(Operator(a), Operator(b))),
                literal(average_gate_fidelity(Operator(a), Operator(b))),
            ]


# =============================================================================
# Matrices
# =============================================================================


def integers(rows, cols, is_complex, limit):
    m = rng.integers(-limit, limit + 1, (rows, cols)).astype(float)
    return m + 1j * rng.integers(-limit, limit + 1, (rows, cols)) if is_complex else m


def orthonormal(n, is_complex):
    m = rng.standard_normal((n, n))
    return np.linalg.qr(m + 1j * rng.standard_normal((n, n)) if is_complex else m)[0]


def singular_value_rows():
    shapes = [(1, 1), (1, 7), (7, 1), (5, 3), (3, 5), (8, 8), (33, 20), (20, 33), (32, 32)]
    for is_complex in (False, True):
        cases = [("random", integers(m, n, is_complex, 999)) for m, n in shapes]
        for n in (8, 32):
            # A product of integers, so the rank is n / 2 exactly.
            thin = integers(n, n // 2, is_complex, 9), integers(n // 2, n, is_complex, 9)
            cases.append(("rank-deficient", thin[0] @ thin[1]))
            spectrum = np.logspace(0, -12, n)
            left, right = orthonormal(n, is_complex), orthonormal(n, is_complex)
            cases.append(("graded", (left * spectrum) @ right))
        for name, a in cases:
            yield [
                quoted(name),
                str(a.shape[0]),
                str(a.shape[1]),
                str(is_complex).lower(),
                entries(a),
                braces(np.linalg.svd(a, compute_uv=False)),
            ]


def eigenvalue_rows():
    for is_complex in (False, True):
        for n in (1, 2, 5, 16, 32):
            m = integers(n, n, is_complex, 499)
            a = m + m.conj().T
            yield [
                quoted("random"),
                str(n),
                str(n),
                str(is_complex).lower(),
                entries(a),
                braces(np.linalg.eigvalsh(a)),
            ]


# =============================================================================
# The header
# =============================================================================

HEADER = f"""\
// Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
// SPDX-License-Identifier: LicenseRef-Lindblad-2.3
//
// This file is part of the Lindblad Quantum Computing Framework and is
// licensed under the Lindblad Software License Agreement, Version 2.3. The
// full text is in the LICENSE file at the root of the repository. Free for
// non-commercial and academic use; commercial use requires a separate
// Commercial License Agreement with the Author.

// Generated by tools/gen_reference_values.py with Qiskit {qiskit.__version__} and
// NumPy {np.__version__}. Do not edit: change the script and run it again.

#pragma once

#include <vector>

// clang-format off

// =============================================================================
// v11331::reference - inputs, and the answers of Qiskit and of LAPACK
// =============================================================================
// Matrices are row-major. A complex one is written as real part, imaginary part, and
// so on. Coordinates and invariants are in Lindblad's conventions.

namespace v11331::reference {{

struct Gate {{
    const char* name;
    std::vector<double> unitary;     // 4 x 4, complex
    std::vector<double> weyl;        // kx, ky, kz
    std::vector<double> invariants;  // Re g1, Im g1, g2
}};

struct Transfer {{
    const char* name;
    int n_qubits;
    std::vector<double> unitary;  // 2^n x 2^n, complex
    std::vector<double> ptm;      // 4^n x 4^n, real
}};

struct Fidelity {{
    int n_qubits;
    std::vector<double> a, b;  // 2^n x 2^n, complex
    double process, average;
}};

struct Matrix {{
    const char* name;
    int rows, cols;
    bool is_complex;
    std::vector<double> entries;
    std::vector<double> values;  // singular values descending, eigenvalues ascending
}};

"""

FOOTER = """
}  // namespace v11331::reference
"""


def main():
    tables = [
        table("Gate", "kGates", gate_rows()),
        table("Transfer", "kTransfers", transfer_rows()),
        table("Fidelity", "kFidelities", fidelity_rows()),
        table("Matrix", "kSingular", singular_value_rows()),
        table("Matrix", "kHermitian", eigenvalue_rows()),
    ]
    OUTPUT.write_text(HEADER + "\n".join(tables) + FOOTER, encoding="ascii", newline="\n")
    print(f"{OUTPUT.name}: {OUTPUT.stat().st_size} bytes")


if __name__ == "__main__":
    main()
