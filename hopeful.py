from PIL import Image
import numpy as np
from scipy.integrate import solve_ivp
from qiskit import QuantumCircuit, QuantumRegister, AncillaRegister, ClassicalRegister, transpile
from qiskit_aer import AerSimulator
import concurrent.futures
import sys

# Key generation
def generate_keys(n):
    def cs(_, state):
        x, y, z = state
        return [1*y - 0.6*x*z, -x -47*y*z, 1 -0.5*y**2]

    t = 3000 + (2**n)**2
    s = solve_ivp(cs, [0, 100], [1.01, 0, 0],
                  t_eval=np.linspace(0, 100, t),
                  method='RK45', rtol=1e-9, atol=1e-12)

    x = s.y[0, 3000:3000+2**n]
    y = s.y[1, 3000:3000+2**n]
    z = s.y[2, 3000:3000+(2**n)**2]

    kr = [(int(abs(xi)*1e4) % (2**n-1)) + 1 for xi in x]
    kc = [(int(abs(yi)*1e4) % (2**n-1)) + 1 for yi in y]
    kx = np.array([int(abs(zi)*1e4) % 256 for zi in z]).reshape(2**n, 2**n)

    return kr, kc, kx

# Encode image
def encode_image(img_block, n):
    pq = QuantumRegister(2*n, 'pos')
    iq = QuantumRegister(8, 'intensity')
    qc = QuantumCircuit(pq, iq)

    qc.h(pq)

    rows, cols = img_block.shape

    for row in range(rows):
        for col in range(cols):
            pb = f"{row:0{n//2}b}{col:0{n//2}b}"
            flip_qubits = [pq[i] for i, bit in enumerate(pb) if bit == '0']

            if flip_qubits:
                qc.x(flip_qubits)

            ib = format(img_block[row, col], '08b')
            for b, bit in enumerate(ib):
                if bit == '1':
                    qc.mcx([*pq], iq[b])

            if flip_qubits:
                qc.x(flip_qubits)

    return qc

# Scramble circuit
def scramble(qc, kr, kc, ancilla, workspace, n):
    pq = qc.qubits[:2*n]
    rq = pq[:n]
    cq = pq[n:]

    for ri, shift in enumerate(kr):
        if shift == 0: continue
        rb = format(ri, f'0{n}b')
        for q, bit in enumerate(rb):
            if bit == '1':
                qc.x(ancilla[q])
        for _ in range(shift % 4):
            for i in range(n-1):
                for target in [rq[i], rq[i+1]]:
                    qc.mcx(ancilla, target, ancilla_qubits=[workspace[0]], mode='basic')
        for q, bit in enumerate(rb):
            if bit == '1':
                qc.x(ancilla[q])

    for ci, shift in enumerate(kc):
        if shift == 0: continue
        cb = format(ci, f'0{n}b')
        for q, bit in enumerate(cb):
            if bit == '1':
                qc.x(ancilla[q])
        for _ in range(shift % 4):
            for i in range(n-1):
                for target in [cq[i], cq[i+1]]:
                    qc.mcx(ancilla, target, ancilla_qubits=[workspace[0]], mode='basic')
        for q, bit in enumerate(cb):
            if bit == '1':
                qc.x(ancilla[q])

    return qc

def xor_diff(qc, kx, n):
    pq = qc.qubits[:2*n]
    iq = qc.qubits[2*n:2*n+8]

    rows = cols = 2**(n//2)

    for row in range(rows):
        for col in range(cols):
            pb = f"{row:0{n//2}b}{col:0{n//2}b}"
            flip_qubits = [pq[i] for i, bit in enumerate(pb) if bit == '0']

            if flip_qubits:
                qc.x(flip_qubits)

            xv = kx[row, col]
            xb = format(xv, '08b')

            for b, bit in enumerate(xb):
                if bit == '1':
                    qc.cx(pq[0], iq[b])  # use first position qubit as dummy control

            if flip_qubits:
                qc.x(flip_qubits)

    return qc

# Unscramble circuit
def unscramble(qc, kr, kc, ancilla, workspace, n):
    pq = qc.qubits[:2*n]
    rq = pq[:n]
    cq = pq[n:]

    for ri, shift in enumerate(kr):
        if shift == 0: continue
        inv_shift = (-shift) % 4
        rb = format(ri, f'0{n}b')
        for q, bit in enumerate(rb):
            if bit == '1':
                qc.x(ancilla[q])
        for _ in range(inv_shift):
            for i in range(n-1):
                for target in [rq[i], rq[i+1]]:
                    qc.mcx(ancilla, target, ancilla_qubits=[workspace[0]], mode='basic')
        for q, bit in enumerate(rb):
            if bit == '1':
                qc.x(ancilla[q])

    for ci, shift in enumerate(kc):
        if shift == 0: continue
        inv_shift = (-shift) % 4
        cb = format(ci, f'0{n}b')
        for q, bit in enumerate(cb):
            if bit == '1':
                qc.x(ancilla[q])
        for _ in range(inv_shift):
            for i in range(n-1):
                for target in [cq[i], cq[i+1]]:
                    qc.mcx(ancilla, target, ancilla_qubits=[workspace[0]], mode='basic')
        for q, bit in enumerate(cb):
            if bit == '1':
                qc.x(ancilla[q])

    return qc



# (Functions process_block, blockwise_process, main unchanged)
# (Rest of your hopeful.py continues exactly as before)

def process_block(img_block, n, ITER_max, kr, kc, kx, decrypt_en):
    qc = encode_image(img_block, n)
    ancilla = AncillaRegister(n, 'ancilla')
    qc.add_register(ancilla)

    workspace = QuantumRegister(1, 'workspace')
    qc.add_register(workspace)

    for _ in range(ITER_max):
        qc = scramble(qc, kr, kc, ancilla, workspace, n)
        qc = xor_diff(qc, kx, n)

    if decrypt_en:
        for _ in range(ITER_max):
            qc = xor_diff(qc, kx, n)
            qc = unscramble(qc, kr, kc, ancilla, workspace, n)

    cr = ClassicalRegister(2*n + 8)
    qc.add_register(cr)
    qc.barrier()
    qc.measure(qc.qubits[:2*n+8], cr)

    simulator = AerSimulator(method='automatic')
    transpiled_qc = transpile(qc, simulator, optimization_level=2)
    result = simulator.run(transpiled_qc, shots=512).result()
    counts = result.get_counts()

    rows, cols = img_block.shape
    row_bits = int(np.ceil(np.log2(rows)))
    col_bits = int(np.ceil(np.log2(cols)))

    recovered = np.zeros((rows, cols), dtype=np.uint8)
    pm = {}

    for state, count in counts.items():
        state = state[::-1]
        pos_bits = state[:row_bits + col_bits]
        intensity_bits = state[row_bits + col_bits:row_bits + col_bits + 8]

        row = int(pos_bits[:row_bits], 2)
        col = int(pos_bits[row_bits:], 2)

        if row < rows and col < cols:
            if (row, col) not in pm or pm[(row, col)][1] < count:
                pm[(row, col)] = (int(intensity_bits, 2), count)

    for (row, col), (pix_val, _) in pm.items():
        recovered[row, col] = pix_val

    return recovered

# Full image processing
def blockwise_process(image_path, block_size, ITER_max, decrypt_en):
    img = Image.open(image_path).convert('L')
    img_array = np.array(img)

    height, width = img_array.shape
    n = 3  # fixed for 8x8 blocks

    kr, kc, kx = generate_keys(n)

    final_img = np.zeros_like(img_array)

    for i in range(0, height, 2**n//2):
        for j in range(0, width, 2**n//2):
            block = img_array[i:i+2**n//2, j:j+2**n//2]
            if block.shape[0] != 2**n//2 or block.shape[1] != 2**n//2:
                padded_block = np.zeros((2**n//2, 2**n//2), dtype=np.uint8)
                padded_block[:block.shape[0], :block.shape[1]] = block
                block = padded_block
            processed_block = process_block(block, n, ITER_max, kr, kc, kx, decrypt_en)
            final_img[i:i+processed_block.shape[0], j:j+processed_block.shape[1]] = processed_block[:min(height-i,processed_block.shape[0]),:min(width-j,processed_block.shape[1])]

    final_pil = Image.fromarray(final_img)
    if decrypt_en:
        final_pil.save("decrypted_image.png")
    else:
        final_pil.save("encrypted_image.png")

# CLI entry point
def main():
    if len(sys.argv) < 4:
        print("Usage: python hopeful.py encrypt <image_path> <iterations> [decrypt_en: 0 or 1]")
        sys.exit(1)

    mode = sys.argv[1]
    image_path = sys.argv[2]
    iterations = int(sys.argv[3])
    decrypt_en = False
    if len(sys.argv) > 4:
        decrypt_en = bool(int(sys.argv[4]))

    if mode == 'encrypt':
        blockwise_process(image_path, block_size=8, ITER_max=iterations, decrypt_en=decrypt_en)
    else:
        print("Invalid mode. Only 'encrypt' supported.")
        sys.exit(1)

if __name__ == "__main__":
    main()
