# Copyright (c) 2026 Sricharan Suresh (github.com/verycareful)
# SPDX-License-Identifier: LicenseRef-Lindblad-2.3
#
# This file is part of the Lindblad Quantum Computing Framework and is
# licensed under the Lindblad Software License Agreement, Version 2.3. The
# full text is in the LICENSE file at the root of the repository. Free for
# non-commercial and academic use; commercial use requires a separate
# Commercial License Agreement with the Author.

"""R.1.12.1 total-coverage suite, Batch 5: Python bindings smoke + convention tests.

Plan: docs (R.1.12.1 coverage plan), section "Batch 5".

Needs the pybind module, built with -DLINDBLAD_BUILD_PYTHON=ON and on sys.path. CTest
registers this file only in such a build, so a module that cannot be imported is a
failure, never a skip. Covers circuit construction, the statevector simulator,
primitives, the local backend, transpile, coupling maps, drawing, and two
project-convention spot-checks (LSB-first Pauli expectation, qubit-0-rightmost counts
keys) plus exception translation across the binding boundary.
"""

import unittest

import lindblad


class TestBindings(unittest.TestCase):
    def test_circuit_construction_and_analysis(self):
        qc = lindblad.QuantumCircuit(2, 2)
        qc.h(0)
        qc.cx(0, 1)
        self.assertEqual(qc.n_qubits, 2)
        self.assertEqual(qc.depth(), 2)
        ops = qc.count_ops()
        self.assertEqual(ops["h"], 1)
        self.assertEqual(ops["cx"], 1)

    def test_statevector_simulator_bell(self):
        qc = lindblad.QuantumCircuit(2, 2)
        qc.h(0)
        qc.cx(0, 1)
        qc.measure_all()
        sim = lindblad.StatevectorSimulator()
        res = sim.run(qc, 2000, 1)
        total = 0
        for key, n in res.counts.items():
            self.assertIn(key, ("00", "11"))  # correlated outcomes only
            total += n
        self.assertEqual(total, 2000)

    def test_counts_key_is_qubit0_rightmost(self):
        qc = lindblad.QuantumCircuit(2, 2)
        qc.x(0)  # q0 = 1, q1 = 0
        qc.measure_all()
        res = lindblad.StatevectorSimulator().run(qc, 64, 1)
        keys = list(res.counts.keys())
        self.assertEqual(keys, ["01"])  # qubit 0 is the rightmost char

    def test_pauli_expectation_is_lsb_first(self):
        # |10> in amplitude terms is q0=0,q1=1; "ZI" = Z on qubit 0 -> +1.
        qc = lindblad.QuantumCircuit(2)
        qc.x(1)  # q1 = 1
        sv = lindblad.StatevectorSimulator().run(qc, 0, 0).final_state
        zi = lindblad.SparsePauliOp.from_list([("ZI", lindblad.Complex128(1.0, 0.0))])
        iz = lindblad.SparsePauliOp.from_list([("IZ", lindblad.Complex128(1.0, 0.0))])
        self.assertAlmostEqual(zi.expectation_value(sv), 1.0, places=6)   # Z on q0 (=0)
        self.assertAlmostEqual(iz.expectation_value(sv), -1.0, places=6)  # Z on q1 (=1)

    def test_estimator_and_sampler(self):
        qc = lindblad.QuantumCircuit(1)
        qc.h(0)
        x = lindblad.SparsePauliOp.from_list([("X", lindblad.Complex128(1.0, 0.0))])
        est = lindblad.Estimator()
        self.assertAlmostEqual(est.run_single(qc, x, []), 1.0, places=6)

        qm = lindblad.QuantumCircuit(1, 1)
        qm.h(0)
        qm.measure(0, 0)
        counts = lindblad.Sampler().run_single(qm, [])
        self.assertEqual(sum(counts.values()) > 0, True)

    def test_local_backend_and_transpile(self):
        qc = lindblad.QuantumCircuit(2, 2)
        qc.h(0)
        qc.cx(0, 1)
        qc.measure_all()
        be = lindblad.LocalBackend()
        res = be.run(qc, 512, 1)
        self.assertEqual(sum(res.counts.values()), 512)
        self.assertEqual(res.simulator, "CLIFFORD")
        self.assertEqual(res.loss, 0.0)
        self.assertEqual(res.shots_over_max_loss, 0)
        self.assertIsNone(res.fidelity_estimate)
        self.assertIsNone(res.fidelity_lower_bound)

        unrouted = lindblad.QuantumCircuit(2)
        unrouted.h(0)
        unrouted.cx(0, 1)
        t = lindblad.transpile(unrouted)
        self.assertEqual(t.n_qubits, 2)

    def test_statevector_run_takes_keywords_and_defaults(self):
        qc = lindblad.QuantumCircuit(2)
        qc.x(1)  # q1 = 1: basis index 2
        sim = lindblad.StatevectorSimulator()
        self.assertEqual(sim.run(qc).final_state.probability(2), 1.0)
        self.assertEqual(dict(sim.run(qc).counts), {})

        qc.measure_all()
        res = sim.run(circuit=qc, shots=16, seed=3)
        self.assertEqual(dict(res.counts), {"10": 16})

    def test_coupling_map(self):
        line = lindblad.CouplingMap.linear(3)
        self.assertEqual(line.n_physical_qubits, 3)
        self.assertTrue(line.is_connected(0, 1))
        self.assertFalse(line.is_connected(0, 2))
        self.assertTrue(line.is_connected_graph())
        self.assertEqual(line.shortest_path(0, 2), [0, 1, 2])
        self.assertEqual(line.distance_matrix()[0], [0, 1, 2])

        custom = lindblad.CouplingMap(3)
        self.assertFalse(custom.is_connected_graph())
        custom.edges = [(0, 1), (1, 0), (1, 2), (2, 1)]
        self.assertEqual(custom.shortest_path(0, 2), [0, 1, 2])

        self.assertEqual(lindblad.CouplingMap().n_physical_qubits, 0)
        self.assertEqual(lindblad.CouplingMap.grid(2, 3).n_physical_qubits, 6)
        self.assertTrue(lindblad.CouplingMap.all_to_all(4).is_connected(0, 3))
        self.assertTrue(lindblad.CouplingMap.heavy_hex(3).is_connected_graph())

    def test_transpile_routes_onto_a_coupling_map(self):
        qc = lindblad.QuantumCircuit(3)
        qc.h(0)
        qc.cx(0, 2)
        line = lindblad.CouplingMap.linear(3)
        routed = lindblad.transpile(qc, coupling_map=line)
        # qubits 0 and 2 are not neighbours on a line, so routing adds gates.
        self.assertGreater(routed.size(), qc.size())

    def test_drawing_and_file_output(self):
        import os
        import tempfile
        qc = lindblad.QuantumCircuit(2)
        qc.h(0)
        qc.cx(0, 1)
        ascii_art = qc.draw()
        self.assertIsInstance(ascii_art, str)
        self.assertGreater(len(ascii_art), 0)

        path = os.path.join(tempfile.gettempdir(), "lindblad_py_draw.txt")
        qc.draw_to_file(path)
        self.assertTrue(os.path.exists(path))
        os.remove(path)

    def test_every_parameter_type_is_registered(self):
        # pybind11 prints an unregistered type under its C++ name, and no Python
        # caller can build a value of it.
        unusable = []
        for cls in vars(lindblad).values():
            members = vars(cls).values() if isinstance(cls, type) else [cls]
            for member in members:
                for line in (getattr(member, "__doc__", None) or "").splitlines():
                    if "::" in line.split(" -> ")[0]:
                        unusable.append(line)
        self.assertEqual(unusable, [])

    def test_qasm_export(self):
        qc = lindblad.QuantumCircuit(2)
        qc.x(1)
        self.assertIn("OPENQASM 2.0", qc.to_qasm2())
        self.assertIn("x q[1];", qc.to_qasm2())
        self.assertIn("OPENQASM 3.0", qc.to_qasm3())

    def test_exception_translation(self):
        qc = lindblad.QuantumCircuit(2)
        # Identical operands on a two-qubit gate must raise across the boundary.
        with self.assertRaises(Exception):
            qc.cx(0, 0)


if __name__ == "__main__":
    unittest.main()
