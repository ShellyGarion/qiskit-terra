# This code is part of Qiskit.
#
# (C) Copyright IBM 2017, 2019.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Test cnot circuit and cnot-phase circuit synthesis algorithms"""

import unittest
import ddt
from numpy import pi

from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import (
    SGate,
    SdgGate,
    TGate,
    TdgGate,
    ZGate,
    PhaseGate,
    RZGate,
    U1Gate,
    CZGate,
    CSGate,
    CSdgGate,
    CPhaseGate,
    CU1Gate,
    CRZGate,
    RZZGate,
    UnitaryGate,
    LinearPhaseFunction,
)
from qiskit.circuit.random import random_circuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators import Operator
from qiskit.synthesis.linear import synth_cnot_count_full_pmh
from qiskit.synthesis.linear_phase import synth_cnot_phase_aam
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import CollectLinearPhaseFunctions
from test import QiskitTestCase


@ddt.ddt
class TestGraySynth(QiskitTestCase):
    """Test the Gray-Synth algorithm."""

    @ddt.data(
        SGate(),
        SdgGate(),
        TGate(),
        TdgGate(),
        ZGate(),
        PhaseGate(0.2),
        RZGate(0.3),
        U1Gate(0.4),
    )
    def test_1_qubit_gates(self, gate):
        """Resynthesize 1-qubit phase gates."""
        qc = QuantumCircuit(1)
        qc.append(gate, [0])
        lpf = LinearPhaseFunction(qc)
        qct = synth_cnot_phase_aam(lpf.parities, lpf.angles, section_size=1)
        qct.global_phase = lpf.global_phase
        self.assertEqual(Operator(qc), Operator(qct))

    @ddt.data(
        CZGate(),
        CSGate(),
        CSdgGate(),
        CPhaseGate(0.1),
        CRZGate(0.2),
        RZZGate(0.3),
        CU1Gate(0.4),
    )
    def test_2_qubit_gates(self, gate):
        """Resynthesize 2-qubit phase gates."""
        qc = QuantumCircuit(2)
        qc.append(gate, [0, 1])
        lpf = LinearPhaseFunction(qc)
        qct = synth_cnot_phase_aam(lpf.parities, lpf.angles, section_size=1)
        qct.global_phase = lpf.global_phase
        self.assertEqual(Operator(qc), Operator(qct))

    def test_linear_phase_function(self):
        "Test synthesis of a circuit containing 1-2-3 qubits Z-rotation gates and CX"
        qc = QuantumCircuit(4)
        qc.rz(0.1, 0)
        qc.cx(0, 1)
        qc.p(0.2, 1)
        qc.cx(3, 0)
        qc.cp(0.5, 3, 2)
        qc.cz(0, 1)
        qc.s(2)
        qc.cs(3, 2)
        qc.tdg(3)
        qc.cx(2, 3)
        qc.t(3)
        qc.csdg(1, 2)
        qc.s(2)
        qc.dcx(0, 1)
        qc.cz(2, 3)
        qc.rz(0.3, 1)
        qc.crz(0.8, 1, 2)
        qc.ccz(0, 1, 2)
        qc.rzz(0.7, 1, 3)
        qc.p(0.4, 2)
        qc.cp(0.6, 2, 3)
        qc.swap(3, 2)

        lpf = LinearPhaseFunction(qc)
        lpf_synth = lpf.synthesize()
        qct = synth_cnot_phase_aam(lpf.parities, lpf.angles)
        qcl = synth_cnot_count_full_pmh(lpf.linear)
        qct.compose(qcl, inplace=True)
        qct.global_phase = lpf.global_phase
        self.assertEqual(Operator(qc), Operator(qct))
        self.assertEqual(Operator(qc), Operator(lpf_synth))

    @ddt.data(
        (["s", "t", "z", "s", "t", "t"],),
        # Angles applied on PhaseGate are 'angles%(2*numpy.pi)'
        ([pi / 2, pi / 4, pi, pi / 2, pi / 4, pi / 4],),
        (["s", "t", "z", "s", "t", pi / 4],),
    )
    @ddt.unpack
    def test_gray_synth(self, angles):
        """Test synthesis of a small parity network via gray_synth.

        The algorithm should take the following matrix as an input:
        S =
        [[0, 1, 1, 0, 1, 1],
         [0, 1, 1, 0, 1, 0],
         [0, 0, 0, 1, 1, 0],
         [1, 0, 0, 1, 1, 1],
         [0, 1, 0, 0, 1, 0],
         [0, 1, 0, 0, 1, 0]]

        Along with some rotation angles:
        ['s', 't', 'z', 's', 't', 't'])

        which together specify the Fourier expansion in the sum-over-paths representation
        of a quantum circuit.

        And should return the following circuit (or an equivalent one):
                          ┌───┐┌───┐┌───┐┌───┐┌───┐┌───┐┌───┐┌───┐┌───┐┌───┐┌───┐┌───┐┌───┐┌───┐
        q_0: |0>──────────┤ X ├┤ X ├┤ T ├┤ X ├┤ X ├┤ X ├┤ X ├┤ T ├┤ X ├┤ T ├┤ X ├┤ X ├┤ Z ├┤ X ├
                          └─┬─┘└─┬─┘└───┘└─┬─┘└─┬─┘└─┬─┘└─┬─┘└───┘└─┬─┘└───┘└─┬─┘└─┬─┘└───┘└─┬─┘
        q_1: |0>────────────┼────┼─────────■────┼────┼────┼─────────┼─────────┼────┼─────────■──
                            │    │              │    │    │         │         │    │
        q_2: |0>───────■────■────┼──────────────■────┼────┼─────────┼────■────┼────┼────────────
                ┌───┐┌─┴─┐┌───┐  │                   │    │         │  ┌─┴─┐  │    │
        q_3: |0>┤ S ├┤ X ├┤ S ├──■───────────────────┼────┼─────────■──┤ X ├──┼────┼────────────
                └───┘└───┘└───┘                      │    │            └───┘  │    │
        q_4: |0>─────────────────────────────────────■────┼───────────────────■────┼────────────
                                                          │                        │
        q_5: |0>──────────────────────────────────────────■────────────────────────■────────────

        """

        cnots = [
            [0, 1, 1, 0, 1, 1],
            [0, 1, 1, 0, 1, 0],
            [0, 0, 0, 1, 1, 0],
            [1, 0, 0, 1, 1, 1],
            [0, 1, 0, 0, 1, 0],
            [0, 1, 0, 0, 1, 0],
        ]
        c_gray = synth_cnot_phase_aam(cnots, angles)
        unitary_gray = UnitaryGate(Operator(c_gray))

        # Create the circuit displayed above:
        q = QuantumRegister(6, "q")
        c_compare = QuantumCircuit(q)
        c_compare.s(q[3])
        c_compare.cx(q[2], q[3])
        c_compare.s(q[3])
        c_compare.cx(q[2], q[0])
        c_compare.cx(q[3], q[0])
        c_compare.t(q[0])
        c_compare.cx(q[1], q[0])
        c_compare.cx(q[2], q[0])
        c_compare.cx(q[4], q[0])
        c_compare.cx(q[5], q[0])
        c_compare.t(q[0])
        c_compare.cx(q[3], q[0])
        c_compare.t(q[0])
        c_compare.cx(q[2], q[3])
        c_compare.cx(q[4], q[0])
        c_compare.cx(q[5], q[0])
        c_compare.z(q[0])
        c_compare.cx(q[1], q[0])

        lpf = LinearPhaseFunction(c_compare)
        qct = synth_cnot_phase_aam(lpf.parities, lpf.angles)
        unitary_compare = UnitaryGate(Operator(c_compare))

        # Check if the two circuits are equivalent
        self.assertEqual(Operator(qct), Operator(c_compare))
        self.assertEqual(unitary_gray, unitary_compare)

    def test_paper_example(self):
        """Test synthesis of a diagonal operator from the paper.

        The diagonal operator in Example 4.2
            U|x> = e^(2.pi.i.f(x))|x>,
        where
            f(x) = 1/8*(x1^x2 + x0 + x0^x3 + x0^x1^x2 + x0^x1^x3 + x0^x1)

        The algorithm should take the following matrix as an input:
        S = [[0, 1, 1, 1, 1, 1],
             [1, 0, 0, 1, 1, 1],
             [1, 0, 0, 1, 0, 0],
             [0, 0, 1, 0, 1, 0]]

        and only T gates as phase rotations,

        And should return the following circuit (or an equivalent one):
                ┌───┐┌───┐     ┌───┐┌───┐┌───┐┌───┐┌───┐┌───┐┌───┐┌───┐     ┌───┐┌───┐
        q_0: |0>┤ T ├┤ X ├─────┤ T ├┤ X ├┤ X ├┤ T ├┤ X ├┤ T ├┤ X ├┤ T ├─────┤ X ├┤ X ├
                ├───┤└─┬─┘┌───┐└───┘└─┬─┘└─┬─┘└───┘└─┬─┘└───┘└─┬─┘└───┘┌───┐└─┬─┘└─┬─┘
        q_1: |0>┤ X ├──┼──┤ T ├───────■────┼─────────┼─────────┼───────┤ X ├──■────┼──
                └─┬─┘  │  └───┘            │         │         │       └─┬─┘       │
        q_2: |0>──■────┼───────────────────┼─────────■─────────┼─────────■─────────┼──
                       │                   │                   │                   │
        q_3: |0>───────■───────────────────■───────────────────■───────────────────■──
        """
        cnots = [[0, 1, 1, 1, 1, 1], [1, 0, 0, 1, 1, 1], [1, 0, 0, 1, 0, 0], [0, 0, 1, 0, 1, 0]]
        angles = ["t"] * 6
        c_gray = synth_cnot_phase_aam(cnots, angles)
        unitary_gray = UnitaryGate(Operator(c_gray))

        # Create the circuit displayed above:
        q = QuantumRegister(4, "q")
        c_compare = QuantumCircuit(q)
        c_compare.t(q[0])
        c_compare.cx(q[2], q[1])
        c_compare.cx(q[3], q[0])
        c_compare.t(q[0])
        c_compare.t(q[1])
        c_compare.cx(q[1], q[0])
        c_compare.cx(q[3], q[0])
        c_compare.t(q[0])
        c_compare.cx(q[2], q[0])
        c_compare.t(q[0])
        c_compare.cx(q[3], q[0])
        c_compare.t(q[0])
        c_compare.cx(q[2], q[1])
        c_compare.cx(q[1], q[0])
        c_compare.cx(q[3], q[0])
        unitary_compare = UnitaryGate(Operator(c_compare))

        lpf = LinearPhaseFunction(c_compare)
        qct = synth_cnot_phase_aam(lpf.parities, lpf.angles)

        # Check if the two circuits are equivalent
        self.assertEqual(Operator(qct), Operator(c_compare))
        self.assertEqual(unitary_gray, unitary_compare)

    def test_ccz(self):
        """Test synthesis of the doubly-controlled Z gate.

        The diagonal operator in Example 4.3
            U|x> = e^(2.pi.i.f(x))|x>,
        where
            f(x) = 1/8*(x0 + x1 + x2 - x0^x1 - x0^x2 - x1^x2 + x0^x1^x2)

        The algorithm should take the following matrix as an input:
        S = [[1, 0, 0, 1, 1, 0, 1],
             [0, 1, 0, 1, 0, 1, 1],
             [0, 0, 1, 0, 1, 1, 1]]

        and only T and T* gates as phase rotations,

        And should return the following circuit (or an equivalent one):
                ┌───┐
        q_0: |0>┤ T ├───────■──────────────■───────────────────■──────────────■──
                └───┘┌───┐┌─┴─┐┌───┐       │                   │            ┌─┴─┐
        q_1: |0>─────┤ T ├┤ X ├┤ T*├───────┼─────────■─────────┼─────────■──┤ X ├
                     └───┘└───┘└───┘┌───┐┌─┴─┐┌───┐┌─┴─┐┌───┐┌─┴─┐┌───┐┌─┴─┐└───┘
        q_2: |0>────────────────────┤ T ├┤ X ├┤ T*├┤ X ├┤ T*├┤ X ├┤ T ├┤ X ├─────
                                    └───┘└───┘└───┘└───┘└───┘└───┘└───┘└───┘
        """
        cnots = [[1, 0, 0, 1, 1, 0, 1], [0, 1, 0, 1, 0, 1, 1], [0, 0, 1, 0, 1, 1, 1]]
        angles = ["t", "t", "t", "tdg", "tdg", "tdg", "t"]
        c_gray = synth_cnot_phase_aam(cnots, angles)
        unitary_gray = UnitaryGate(Operator(c_gray))

        # Create the circuit displayed above:
        q = QuantumRegister(3, "q")
        c_compare = QuantumCircuit(q)
        c_compare.t(q[0])
        c_compare.t(q[1])
        c_compare.cx(q[0], q[1])
        c_compare.tdg(q[1])
        c_compare.t(q[2])
        c_compare.cx(q[0], q[2])
        c_compare.tdg(q[2])
        c_compare.cx(q[1], q[2])
        c_compare.tdg(q[2])
        c_compare.cx(q[0], q[2])
        c_compare.t(q[2])
        c_compare.cx(q[1], q[2])
        c_compare.cx(q[0], q[1])

        unitary_compare = UnitaryGate(Operator(c_compare))
        lpf = LinearPhaseFunction(c_compare)
        qct = synth_cnot_phase_aam(lpf.parities, lpf.angles)

        qc_ccz = QuantumCircuit(3)
        qc_ccz.ccz(0, 1, 2)
        lpf_ccz = LinearPhaseFunction(qc_ccz)
        qct_ccz = synth_cnot_phase_aam(lpf_ccz.parities, lpf_ccz.angles)

        # Check if the two circuits are equivalent
        self.assertEqual(Operator(qct), Operator(c_compare))
        self.assertEqual(Operator(qct_ccz), Operator(c_compare))
        self.assertEqual(unitary_gray, unitary_compare)

    def test_zero_parity_columns_are_dropped(self):
        """Test if columns whose parity vector is all-zero, are dropped
        along with their angles.
        """
        cnots = [
            [0, 1, 1, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ]
        angles = [0.1, 0.2, 0.3, 0.4]  # one per column
        ckt_gray = synth_cnot_phase_aam(cnots, angles)
        oper_list = [ckt_instr.operation for ckt_instr in ckt_gray]
        oper_name_list = [oper.name for oper in oper_list]
        oper_params_list = [oper.params for oper in oper_list]

        # Only one parity is present on qubit:0, so, no CNOTs applied
        self.assertNotIn("cx", oper_name_list)

        # Angle 0.1, 0.4 were attached to a zero-parity column 0, 3 and should
        # have been dropped.
        self.assertFalse([0.1] in oper_params_list)
        self.assertFalse([0.4] in oper_params_list)

    def test_unit_parities_need_no_cnots(self):
        """
        Test that an input consisting only of unit parities e_0, e_1, ..., e_{n-1}
        produces a circuit with zero CNOTs and only Rz gates.
        """
        n = 5
        # Identity matrix: column k is the unit parity e_k.
        cnots = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
        angles = [0.1, 0.2, 0.3, 0.4, 0.5]  # one angle per column

        ckt_gray = synth_cnot_phase_aam(cnots, angles)
        oper_list = [ckt_instr.operation for ckt_instr in ckt_gray]
        oper_name_list = [oper.name for oper in oper_list]
        oper_params_list = [oper.params for oper in oper_list]

        # Unit partiy should have no CNOTs applied
        self.assertNotIn("cx", oper_name_list)

        # All angles should be present
        for ang in angles:
            self.assertIn([ang], oper_params_list)

    def test_section_size_None(self):
        """Test section_size can be None"""
        cnots = [
            [0, 1, 1, 0],
            [0, 0, 0, 1],
            [1, 0, 0, 0],
        ]
        angles = [0.1, 0.2, 0.3, 0.4]
        section_size = None
        synth_cnot_phase_aam(cnots, angles, section_size)

    def test_invalid_section_size(self):
        """Test `section_size` when greater than number of parities raises QiskitError"""
        with self.assertRaisesRegex(QiskitError, ".not exceed the number of."):
            synth_cnot_phase_aam([[1], [1]], [0], 2)

    def test_2pi_mod_angle(self):
        """Test angle modulo 2pi, is applied to PhaseGate"""

        cnots = [[1], [1]]
        section_size = 1
        qc_0 = synth_cnot_phase_aam(cnots, [0], section_size)
        qc_pi = synth_cnot_phase_aam(cnots, [2.0 * pi], section_size)

        unitary_qc_0 = UnitaryGate(Operator(qc_0))
        unitary_qc_pi = UnitaryGate(Operator(qc_pi))

        self.assertEqual(unitary_qc_0, unitary_qc_pi)

    # All are exmaples of invalid angles.
    @ddt.data("", "rz", "0.5", None)
    def test_invalid_angle_raises(self, inv_angle):
        """Test that an angle which is neither a recognized label in {'t', 'tdg', 's', 'sdg', 'z'}
        nor a number raises QiskitError."""
        cnots = [[1, 1], [1, 0]]
        angles = [inv_angle, "s"]
        with self.assertRaises(QiskitError):
            synth_cnot_phase_aam(cnots, angles)

    def test_random_circuit_collection(self):
        """Test the CollectLinearPhaseFunctions optimization pass"""
        qc = random_circuit(10, 200, seed=1234)
        qct = PassManager(CollectLinearPhaseFunctions()).run(qc)
        self.assertEqual(qct.count_ops()["linear_phase_function"], 51)
        # qc_synth = PassManager(HighLevelSynthesis()).run(qct)


@ddt.ddt
class TestPatelMarkovHayes(QiskitTestCase):
    """Test the Patel-Markov-Hayes algorithm for synthesizing linear
    CNOT-only circuits."""

    def test_patel_markov_hayes(self):
        """Test synthesis of a small linear circuit
        (example from paper, Figure 3).

        The algorithm should take the following matrix as an input:
        S = [[1, 1, 0, 0, 0, 0],
             [1, 0, 0, 1, 1, 0],
             [0, 1, 0, 0, 1, 0],
             [1, 1, 1, 1, 1, 1],
             [1, 1, 0, 1, 1, 1],
             [0, 0, 1, 1, 1, 0]]

        And should return the following circuit (or an equivalent one):
                          ┌───┐
        q_0: |0>──────────┤ X ├──────────────────────────────────────────■────■────■──
                          └─┬─┘┌───┐                                   ┌─┴─┐  │    │
        q_1: |0>────────────■──┤ X ├────────────────────────────────■──┤ X ├──┼────┼──
                     ┌───┐     └─┬─┘┌───┐          ┌───┐          ┌─┴─┐└───┘  │    │
        q_2: |0>─────┤ X ├───────┼──┤ X ├───────■──┤ X ├───────■──┤ X ├───────┼────┼──
                ┌───┐└─┬─┘       │  └─┬─┘┌───┐┌─┴─┐└─┬─┘       │  └───┘       │  ┌─┴─┐
        q_3: |0>┤ X ├──┼─────────■────┼──┤ X ├┤ X ├──■────■────┼──────────────┼──┤ X ├
                └─┬─┘  │              │  └─┬─┘├───┤       │  ┌─┴─┐          ┌─┴─┐└───┘
        q_4: |0>──■────┼──────────────■────■──┤ X ├───────┼──┤ X ├──────────┤ X ├─────
                       │                      └─┬─┘     ┌─┴─┐└───┘          └───┘
        q_5: |0>───────■────────────────────────■───────┤ X ├─────────────────────────
                                                        └───┘
        """
        state = [
            [1, 1, 0, 0, 0, 0],
            [1, 0, 0, 1, 1, 0],
            [0, 1, 0, 0, 1, 0],
            [1, 1, 1, 1, 1, 1],
            [1, 1, 0, 1, 1, 1],
            [0, 0, 1, 1, 1, 0],
        ]
        c_patel = synth_cnot_count_full_pmh(state)
        unitary_patel = UnitaryGate(Operator(c_patel))

        # Create the circuit displayed above:
        q = QuantumRegister(6, "q")
        c_compare = QuantumCircuit(q)
        c_compare.cx(q[4], q[3])
        c_compare.cx(q[5], q[2])
        c_compare.cx(q[1], q[0])
        c_compare.cx(q[3], q[1])
        c_compare.cx(q[4], q[2])
        c_compare.cx(q[4], q[3])
        c_compare.cx(q[5], q[4])
        c_compare.cx(q[2], q[3])
        c_compare.cx(q[3], q[2])
        c_compare.cx(q[3], q[5])
        c_compare.cx(q[2], q[4])
        c_compare.cx(q[1], q[2])
        c_compare.cx(q[0], q[1])
        c_compare.cx(q[0], q[4])
        c_compare.cx(q[0], q[3])
        unitary_compare = UnitaryGate(Operator(c_compare))

        # Check if the two circuits are equivalent
        self.assertEqual(unitary_patel, unitary_compare)


if __name__ == "__main__":
    unittest.main()
