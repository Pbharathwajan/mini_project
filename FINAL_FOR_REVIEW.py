from PIL import Image
import numpy as np
from scipy.integrate import solve_ivp
from qiskit import QuantumCircuit, QuantumRegister, AncillaRegister, ClassicalRegister, transpile
from qiskit_aer import AerSimulator
import matplotlib.pyplot as plt
from qiskit.circuit.library import XGate, MCMT
import os
import math
from qiskit import ClassicalRegister, transpile
from qiskit_aer import AerSimulator

def gen_keys(n=2):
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

    kr = [(int(abs(xi)*1e4) % (2**n-1)) +1 for xi in x]
    kc = [(int(abs(yi)*1e4) % (2**n-1)) +1 for yi in y]
    kx = np.array([int(abs(zi)*1e4) % 256 for zi in z]).reshape(2**n, 2**n)

    for i in range(2**n):
        for j in range(2**n):
            kx[i, j] = (kx[i, j] + 37*i + 19*j) % 256

    return kr, kc, kx

def encode_img(image_path, n=2, noise_injection=True):
    im = Image.open(image_path).convert('L').resize((2**n, 2**n))
    ia = np.array(im, dtype=int)
    np.save("orig_img.npy", ia)

    pq = QuantumRegister(2*n, 'pos')
    iq = QuantumRegister(8, 'intensity')
    qc = QuantumCircuit(pq, iq)

    qc.h(pq)

    for row in range(2**n):
        for col in range(2**n):
            pb = f"{row:0{n}b}{col:0{n}b}"
            flip_qubits = [pq[i] for i, bit in enumerate(pb) if bit == '0']

            if flip_qubits:
                qc.x(flip_qubits)

            ib = format(ia[row,col], '08b')
            for b, bit in enumerate(ib):
                if bit == '1':
                    qc.mcx([*pq], iq[b])

            if flip_qubits:
                qc.x(flip_qubits)

    return qc, ia

def scramble(qc, kr, kc, control_qubits, n):
    pq = qc.qubits[:2*n]
    rq = pq[:n]
    cq = pq[n:]

    for ri, shift in enumerate(kr):
        if shift == 0: continue

        rb = format(ri, f'0{n}b')
        for q, bit in enumerate(rb):
            if bit == '1': qc.x(control_qubits[q])

        for _ in range(shift % 4):
            for i in range(n-1):
                targets = [rq[i], rq[i+1]]
                for target in targets:
                    qc.mcx(control_qubits, target, mode='noancilla')

        for q, bit in enumerate(rb):
            if bit == '1': qc.x(control_qubits[q])

    for ci, shift in enumerate(kc):
        if shift == 0: continue

        cb = format(ci, f'0{n}b')
        for q, bit in enumerate(cb):
            if bit == '1': qc.x(control_qubits[q])

        for _ in range(shift % 4):
            for i in range(n-1):
                targets = [cq[i], cq[i+1]]
                for target in targets:
                    qc.mcx(control_qubits, target, mode='noancilla')

        for q, bit in enumerate(cb):
            if bit == '1': qc.x(control_qubits[q])

    return qc

def xor_bitplanes(qc, kx, n=2):
    pq = qc.qubits[:2*n]
    iq = qc.qubits[2*n:2*n+8]

    for row in range(2**n):
        for col in range(2**n):
            pb = f"{row:0{n}b}{col:0{n}b}"
            flip_qubits = [pq[i] for i, bit in enumerate(pb) if bit == '0']

            if flip_qubits:
                qc.x(flip_qubits)

            val = kx[row, col]
            for b in range(8):
                if (val >> b) & 1:
                    qc.mcx(pq, iq[b])

            if flip_qubits:
                qc.x(flip_qubits)

    return qc


    

def unscramble(qc, kr, kc, ancilla, n=2):
    
    pq = qc.qubits[:2*n]
    rq = pq[:n]
    cq = pq[n:]
    
    for ri, shift in enumerate(kr):
        if shift == 0:
            continue
        inv_shift = (-shift) % 4
        rb = f"{ri:0{n}b}"
        for q, bit in enumerate(rb):
            if bit == '1':
                qc.x(ancilla[q])
        for _ in range(inv_shift):
            for i in range(n-1):
                targets = [rq[i], rq[i+1]]
                for target in targets:
                    qc.mcx(list(ancilla), target, mode='noancilla')
        for q, bit in enumerate(rb):
            if bit == '1':
                qc.x(ancilla[q])
    
    for ci, shift in enumerate(kc):
        if shift == 0:
            continue
        inv_shift = (-shift) % 4
        cb = f"{ci:0{n}b}"
        for q, bit in enumerate(cb):
            if bit == '1':
                qc.x(ancilla[q])
        for _ in range(inv_shift):
            for i in range(n-1):
                targets = [cq[i], cq[i+1]]
                for target in targets:
                    qc.mcx(list(ancilla), target, mode='noancilla')
        for q, bit in enumerate(cb):
            if bit == '1':
                qc.x(ancilla[q])
    return qc


def decode_img(n=3, ITER_max=3, keys=None, orig_img=None):
    if keys is None:
        kr, kc, kx = gen_keys(n)
    else:
        kr, kc, kx = keys
    
    
    ia = np.load("orig_img.npy")
    im = Image.fromarray(ia.astype(np.uint8))
    im.save("temp_img.png")
    qc, _ = encode_img("temp_img.png", n, noise_injection=False)
    
    ancilla = AncillaRegister(n, 'ancilla')
    qc.add_register(ancilla)
    
   
    for _ in range(ITER_max):
        qc = scramble(qc, kr, kc, ancilla, n)
        qc = xor_bitplanes(qc, kx, n)

    
    for _ in range(ITER_max):
        qc = xor_bitplanes(qc, kx, n)
        qc = unscramble(qc, kr, kc, ancilla, n)

    qc.draw(output='mpl', filename='decrypted_circuit.png')
    print("Decrypted circuit saved as 'decrypted_circuit.png'")

    cr = ClassicalRegister(2*n + 8)
    qc.add_register(cr)
    qc.barrier()
    qc.measure(qc.qubits[:2*n + 8], cr)
    
    simulator = AerSimulator(method='automatic')
    transpiled_qc = transpile(qc, simulator, optimization_level=1)
    rs = simulator.run(transpiled_qc, shots=8192).result()
    ct = rs.get_counts()
    
    from collections import defaultdict, Counter
    pm = defaultdict(list)
    for state, count in ct.items():
        state = state[::-1]
        pos_bits = state[:2*n]
        intensity_bits = state[2*n:2*n+8]
        row = int(pos_bits[:n], 2)
        col = int(pos_bits[n:2*n], 2)
        pm[(row, col)].extend([int(intensity_bits, 2)] * count)

    di = np.zeros((2**n, 2**n), dtype=int)
    for (row, col), v in pm.items():
        mv, _ = Counter(v).most_common(1)[0]
        di[row, col] = mv

    orig = np.load("orig_img.npy")
    print("Decrypted Image Matrix After Denoising:\n", di)
    print("\nVerification: ", np.array_equal(di, orig))


def measure_qc_to_array(qc, n, shots=256):
    """Measure the quantum circuit and return an image array."""
    cr = ClassicalRegister(2*n + 8, 'c')
    qc.add_register(cr)
    qc.barrier()
    qc.measure(qc.qubits[:2*n+8], cr)
    simulator = AerSimulator(method='automatic')
    transpiled_qc = transpile(qc, simulator, optimization_level=1)
    result = simulator.run(transpiled_qc, shots=shots).result()
    counts = result.get_counts()
    import numpy as np
    em = np.zeros((2**n, 2**n), dtype=int)
    for state, count in counts.items():
        state = state[::-1]
        pos_bits = state[:2*n]
        intensity_bits = state[2*n:2*n+8]
        row = int(pos_bits[:n], 2)
        col = int(pos_bits[n:2*n], 2)
        if em[row, col] < count:
            em[row, col] = int(intensity_bits, 2)
    return em

def blockwise_process(image_path, block_size=8, ITER_max=1, decrypt_en=True):
    """Split image into blocks, encrypt/decrypt each, stitch, and save outputs."""
    im = Image.open(image_path).convert('L')
    width, height = im.size
    assert width == height, "Image must be square"
    assert width % block_size == 0, "Dimensions must be multiples of block size"
    num_blocks = width // block_size

    temp_dir = "temp"
    enc_dir = os.path.join(temp_dir, "encrypted_images")
    dec_dir = os.path.join(temp_dir, "decrypted_images")
    os.makedirs(enc_dir, exist_ok=True)
    os.makedirs(dec_dir, exist_ok=True)

    enc_full = Image.new('L', (width, height))
    dec_full = Image.new('L', (width, height))

    for i in range(num_blocks):
        for j in range(num_blocks):
            block = im.crop((j*block_size, i*block_size, (j+1)*block_size, (i+1)*block_size))
            block_path = os.path.join(temp_dir, f"block_{i}_{j}.png")
            block.save(block_path)

            # Encrypt block
            n = int(math.log2(block_size))
            kr, kc, kx = gen_keys(n)
            qc, _ = encode_img(block_path, n)
            ancilla = AncillaRegister(n, 'ancilla')
            qc.add_register(ancilla)
            for _ in range(ITER_max):
                qc = scramble(qc, kr, kc, ancilla, n)
                qc = xor_bitplanes(qc, kx, n)
            enc_array = measure_qc_to_array(qc, n)
            enc_block = Image.fromarray(enc_array.astype(np.uint8))
            enc_block_path = os.path.join(enc_dir, f"block_enc_{i}_{j}.png")
            enc_block.save(enc_block_path)
            enc_full.paste(enc_block, (j*block_size, i*block_size))

            # Decrypt block
            if decrypt_en:
                qc2, _ = encode_img(enc_block_path, n, noise_injection=False)
                qc2.add_register(ancilla)
                for _ in range(ITER_max):
                    qc2 = xor_bitplanes(qc2, kx, n)
                    qc2 = unscramble(qc2, kr, kc, ancilla, n)
                dec_array = measure_qc_to_array(qc2, n)
                dec_block = Image.fromarray(dec_array.astype(np.uint8))
                dec_block_path = os.path.join(dec_dir, f"block_dec_{i}_{j}.png")
                dec_block.save(dec_block_path)
                dec_full.paste(dec_block, (j*block_size, i*block_size))

    enc_full.save("img_enc.png")
    if decrypt_en:
        dec_full.save("img_dec.png")
    print("Saved img_enc.png and img_dec.png")

if __name__ == "__main__":
    image_path = "img128.png        "
    block_size = 8
    ITER_max = 1
    decrypt_en = True
    blockwise_process(image_path, block_size, ITER_max, decrypt_en)