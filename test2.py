
import numpy as np
from qiskit import QuantumRegister, QuantumCircuit

def encode_image(img_block, n):
    """
    Encode an image block into a NEQR quantum circuit using LSB-first encoding.
    
    Args:
        img_block: 2D numpy array of grayscale pixel values (0-255).
        n: Number of qubits for row/column (block size = 2^n x 2^n).
    
    Returns:
        QuantumCircuit encoding the image block in NEQR format.
    """
    pq = QuantumRegister(2*n, 'pos')      # Position: row (n) + col (n)
    iq = QuantumRegister(8, 'intensity')  # Intensity: 8 bits for grayscale
    qc = QuantumCircuit(pq, iq)

    # Apply Hadamard to all position qubits to create superposition
    qc.h(pq)
    qc.barrier()

    rows, cols = img_block.shape

    for row in range(rows):
        for col in range(cols):
            # Binary representation of position
            pos_bits = f"{row:0{n}b}{col:0{n}b}"

            # Flip qubits for '0' bits in position (so that all-1s match)
            flip_qubits = [pq[i] for i, bit in enumerate(pos_bits) if bit == '0']
            if flip_qubits:
                qc.x(flip_qubits)

            # Binary representation of pixel intensity (LSB-first)
            intensity_bits = format(img_block[row, col], '08b')[::-1]

            # For each '1' in intensity, apply MCX from all position qubits to intensity qubit
            for idx, bit in enumerate(intensity_bits):
                if bit == '1':
                    qc.mcx(list(pq), iq[idx])

            # Unflip the position qubits
            if flip_qubits:
                qc.x(flip_qubits)

            qc.barrier()

    return qc

def decode_image(result_counts, n):
    """
    Decode NEQR-encoded quantum measurement results into a grayscale image.

    Args:
        result_counts: dict from Qiskit's result.get_counts(), keys are measured bitstrings.
        n: Number of qubits used for row and column indices.

    Returns:
        2D numpy array representing the decoded grayscale image.
    """
    size = 2**n
    img = np.zeros((size, size), dtype=np.uint8)

    for bitstring, count in result_counts.items():
        # Reverse bitstring because Qiskit measures in little-endian order
        full = bitstring[::-1]

        # Extract position and intensity
        pos_bits = full[:2*n]          # First 2n bits: position (row + col)
        intensity_bits = full[2*n:]    # Remaining 8 bits: intensity (LSB-first)

        row = int(pos_bits[:n], 2)
        col = int(pos_bits[n:], 2)

        # Convert intensity bits from LSB-first to correct decimal
        intensity = int(intensity_bits[::-1], 2)

        img[row, col] = intensity

    return img
