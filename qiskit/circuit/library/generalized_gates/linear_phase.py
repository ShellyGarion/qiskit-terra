# This code is part of Qiskit.
#
# (C) Copyright IBM 2027.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Linear Phase Function."""

from __future__ import annotations
import numpy as np
from qiskit.circuit.quantumcircuit import QuantumCircuit, Gate


class LinearPhaseFunction(Gate):
    r"""A linear phase polynomial on n qubits.

    Args:
        parities: An n x m binary matrix whose columns represent
            parities, or a QuantumCircuit containing CX and phase gates.
        angles: A list of m phase angles corresponding to the columns
            of parities.
        linear: A linear n x n Boolean function.
        global_phase: Global phase.
    """

    def __init__(
        self,
        parities: list[list[int]] | np.ndarray | QuantumCircuit,
        angles: list[float] | None = None,
        global_phase: float = 0.0,
        linear: list[list[int]] | np.ndarray | None = None,
    ) -> None:
        if isinstance(parities, QuantumCircuit):
            if angles is not None or global_phase != 0.0 or linear is not None:
                raise ValueError(
                    "angles, global_phase and linear cannot be specified "
                    "when initializing from a QuantumCircuit"
                )

            matrix, phase_dict, global_phase = self._from_circuit(parities)
            self.linear = matrix.copy()

        else:
            matrix, phase_dict, global_phase = self._from_matrix(parities, angles, global_phase)

            n = matrix.shape[0]

            if linear is None:
                self.linear = np.eye(n, dtype=bool)
            else:
                linear_matrix = np.asarray(linear)

                if linear_matrix.shape != (n, n):
                    raise ValueError(f"linear must have shape ({n}, {n})")

                if not np.all((linear_matrix == 0) | (linear_matrix == 1)):
                    raise ValueError("linear must contain only 0 and 1")

                self.linear = linear_matrix.astype(bool, copy=True)

        self.global_phase = global_phase

        # Convert the internal dictionary to a parity matrix and angles.
        masks = sorted(
            phase_dict,
            key=lambda mask: (mask.bit_count(), mask),
        )

        self.parities = np.array(
            [[(mask >> i) & 1 for mask in masks] for i in range(matrix.shape[0])],
            dtype=bool,
        )

        self.angles = [phase_dict[mask] for mask in masks]

        super().__init__(
            name="linear_phase_function",
            num_qubits=matrix.shape[0],
            params=[],
        )

    @staticmethod
    def _from_matrix(
        parities: list[list[int]] | np.ndarray,
        angles: list[float] | None,
        global_phase: float,
    ) -> tuple[np.ndarray, dict[int, float], float]:

        matrix = np.asarray(parities)

        if matrix.ndim != 2:
            raise ValueError("parities must be a 2D matrix")

        if not np.all((matrix == 0) | (matrix == 1)):
            raise ValueError("parities must contain only 0 and 1")

        matrix = matrix.astype(bool, copy=True)

        if angles is None:
            angles = [0.0] * matrix.shape[1]

        if len(angles) != matrix.shape[1]:
            raise ValueError("Number of angles must equal number of parity columns")

        phase_dict: dict[int, float] = {}

        for column, angle in enumerate(angles):
            mask = sum(int(matrix[row, column]) << row for row in range(matrix.shape[0]))

            phase_dict[mask] = phase_dict.get(mask, 0.0) + float(angle)

        return matrix, phase_dict, float(global_phase)

    @staticmethod
    def _from_circuit(
        circuit: QuantumCircuit,
    ) -> tuple[np.ndarray, dict[int, float], float]:

        n = circuit.num_qubits
        current = np.eye(n, dtype=bool)

        phase_dict: dict[int, float] = {}
        global_phase = float(circuit.global_phase)

        qubit_indices = {qubit: i for i, qubit in enumerate(circuit.qubits)}

        def add_phase(mask: int, theta: float):
            phase_dict[mask] = phase_dict.get(mask, 0.0) + theta

        for instruction in circuit.data:
            operation = instruction.operation
            name = operation.name

            qubits = [qubit_indices[q] for q in instruction.qubits]

            if name == "cx":
                control, target = qubits
                current[target] ^= current[control]
                continue

            if name == "dcx":
                control, target = qubits
                current[target] ^= current[control]
                current[control] ^= current[target]
                continue

            if name == "swap":
                control, target = qubits
                current[target, control] = current[control, target]
                continue

            if name in ("cz", "ccz", "cs", "csdg", "crz", "rzz", "cp", "cu1"):
                masks = [sum(int(value) << i for i, value in enumerate(current[q])) for q in qubits]

                if name == "ccz":
                    a, b, c = masks

                    # CCZ: exp(i*pi*a*b*c)
                    add_phase(a, np.pi / 4)
                    add_phase(b, np.pi / 4)
                    add_phase(c, np.pi / 4)

                    add_phase(a ^ b, -np.pi / 4)
                    add_phase(a ^ c, -np.pi / 4)
                    add_phase(b ^ c, -np.pi / 4)

                    add_phase(a ^ b ^ c, np.pi / 4)

                else:
                    a, b = masks

                    if name == "cz":
                        theta = np.pi

                    elif name == "cs":
                        theta = np.pi / 2

                    elif name == "csdg":
                        theta = -np.pi / 2

                    elif name in ("cp", "cu1", "rzz"):
                        theta = float(operation.params[0])

                    elif name == "crz":
                        theta = float(operation.params[0])
                        add_phase(b, theta / 2)
                        add_phase(a ^ b, -theta / 2)

                    if name in ("cz", "cs", "csdg", "cp", "cu1"):
                        # Controlled phase: exp(i*theta*a*b)
                        add_phase(a, theta / 2)
                        add_phase(b, theta / 2)
                        add_phase(a ^ b, -theta / 2)

                    elif name == "rzz":
                        # RZZ: exp(-i*theta*Z_a*Z_b/2)
                        add_phase(a ^ b, theta)
                        global_phase -= theta / 2

                continue

            if name in ("barrier", "id"):
                continue

            if name in ("rz", "p", "u1"):
                theta = float(operation.params[0])

                if name == "rz":
                    global_phase -= theta / 2

            elif name == "s":
                theta = np.pi / 2
            elif name == "sdg":
                theta = -np.pi / 2
            elif name == "t":
                theta = np.pi / 4
            elif name == "tdg":
                theta = -np.pi / 4
            elif name == "z":
                theta = np.pi
            else:
                raise ValueError(f"Unsupported gate: {name}")

            mask = sum(int(value) << i for i, value in enumerate(current[qubits[0]]))

            phase_dict[mask] = phase_dict.get(mask, 0.0) + theta

        return current.copy(), phase_dict, global_phase

    def __eq__(self, other):
        """Check if two linear functions represent the same matrix."""
        if not isinstance(other, LinearPhaseFunction):
            return False

        if not np.array_equal(self.parity, other.parity):
            return False
        if not np.array_equal(self.linear, other.linear):
            return False
        if not np.array_equal(self.angles, other.angles):
            return False
        if self.global_phase != other.global_phase:
            return False
        return True

    def _define(self):
        """Synthesizes the linear function into a quantum circuit.

        Returns:
            QuantumCircuit: A circuit implementing the evolution.
        """
        from qiskit.synthesis.linear import synth_cnot_count_full_pmh
        from qiskit.synthesis.linear_phase import synth_cnot_phase_aam

        qc = synth_cnot_phase_aam(self.parities, self.angles)
        qcl = synth_cnot_count_full_pmh(self.linear)
        qc.compose(qcl, inplace=True)
        qc.global_phase = self.global_phase
        self.definition = qc

    def synthesize(self):
        return self.definition

    def validate_parameter(self, parameter):
        """Parameter validation"""
        return parameter
