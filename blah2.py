# Corrected blah2.py with Classical XOR Diffusion

import numpy as np
from scipy.integrate import solve_ivp
from PIL import Image
import os
import math
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit_aer import AerSimulator
from qiskit.circuit.library import QFT

# Chaotic system definition
def chaotic_system(t, state, a=1, b=0.6, c=47, d=0.5):
    x, y, z = state
    dx = a*y - b*x*z
    dy = -x - c*y*z
    dz = 1 - d*y*y
    return [dx, dy, dz]

# Generate chaotic keys
def generate_chaotic_keys(x0, y0, z0, M, N, q):
    total = 3000 + max(M, N) + M*N
    t = np.arange(0, total+1)
    sol = solve_ivp(lambda t,s: chaotic_system(t, s), [0, total], [x0,y0,z0],
                    t_eval=t, method='RK45')
    X = sol.y[0, 3001:3001+M]
    Y = sol.y[1, 3001:3001+N]
    Z = sol.y[2, 3001:3001+M*N]

    Kr = (np.round(X*1e4).astype(int) % (M-1)) + 1
    Kc = (np.round(Y*1e4).astype(int) % (N-1)) + 1
    Kxor = (np.round(Z*1e4).astype(int) % 256).reshape(M, N)
    return Kr, Kc, Kxor

# Build NEQR statevector
def neqr_statevector(image, q):
    M, N = image.shape
    n = int(np.log2(M))
    dim = 2**(2*n + q)
    sv = np.zeros(dim, dtype=complex)
    α = 1 / (2**n)
    for y in range(M):
        for x in range(N):
            pix = image[y,x]
            idx = (pix << (2*n)) | (y<<n) | x
            sv[idx] = α
    return sv

# QFT based adder
def qft_adder(qc, qreg, const):
    n = len(qreg)
    qc.append(QFT(n, do_swaps=False).to_instruction(), qreg)
    for i in range(n):
        if ((const>>i)&1):
            for j in range(n):
                angle = 2*np.pi/(2**(j+1))
                qc.p(angle, qreg[j])
    qc.append(QFT(n, inverse=True, do_swaps=False).to_instruction(), qreg)

# Build encryption circuit for a block
def build_encryption_circuit_for_block(data, ITER=1):
    M, N = data.shape
    q = int(np.ceil(np.log2(data.max()+1)))
    n = int(np.log2(M))

    Kr, Kc, Kxor = generate_chaotic_keys(1.01, 0, 0, M, N, q)
    total = 2*n + q
    qr = QuantumRegister(total, 'img')
    cr = ClassicalRegister(total, 'c')
    qc = QuantumCircuit(qr, cr)

    sv = neqr_statevector(data, q)
    qc.initialize(sv, qr)

    for _ in range(ITER):
        xr = qr[q+n : q+2*n]
        yr = qr[q : q+n]
        for i, shift in enumerate(Kr):
            delta = (-shift if (shift%2)==1 else shift) % (2**n)
            qft_adder(qc, xr, delta)
        for j, shift in enumerate(Kc):
            delta = (-shift if (shift%2)==1 else shift) % (2**n)
            qft_adder(qc, yr, delta)

    qc.measure(qr, cr)
    return qc, Kxor

# Blockwise process for entire image
def blockwise_process(image_path, block_size=8, ITER_max=1, decrypt_en=True):
    im = Image.open(image_path).convert('L')
    width, height = im.size
    assert width == height, "Image must be square"
    assert width % block_size == 0, "Dimensions must be multiples of block size"
    num_blocks = width // block_size

    temp_dir = "temp"
    enc_dir = os.path.join(temp_dir, "encrypted_images")
    os.makedirs(enc_dir, exist_ok=True)

    enc_full = Image.new('L', (width, height))

    for i in range(num_blocks):
        for j in range(num_blocks):
            block = im.crop((j*block_size, i*block_size, (j+1)*block_size, (i+1)*block_size))
            block_data = np.array(block)
            qc, Kxor = build_encryption_circuit_for_block(block_data, ITER=ITER_max)

            backend = AerSimulator()
            job = backend.run(qc, shots=1)
            result = job.result()
            counts = result.get_counts()
            measured_bits = list(counts.keys())[0]

            block_enc = np.zeros((block_size, block_size), dtype=np.uint8)
            idx = 0
            n = int(np.log2(block_size))
            for row in range(block_size):
                for col in range(block_size):
                    intensity_bits = measured_bits[2*n:2*n+8]
                    intensity = int(intensity_bits, 2)
                    # Apply classical XOR with Kxor
                    block_enc[row, col] = intensity ^ Kxor[row, col]

            enc_block = Image.fromarray(block_enc)
            enc_block_path = os.path.join(enc_dir, f"block_enc_{i}_{j}.png")
            enc_block.save(enc_block_path)
            enc_full.paste(enc_block, (j*block_size, i*block_size))

    enc_full.save("img_enc.png")
    print("Saved img_enc.png")

if __name__ == '__main__':
    image_path = 'img128.png'
    block_size = 8
    ITER_max = 1
    decrypt_en = False
    blockwise_process(image_path, block_size, ITER_max, decrypt_en)
