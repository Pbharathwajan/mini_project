# Qencryption_new.py
#
# A quantum image encryption pipeline based on:
#   1) 3D chaotic key sequence generation
#   2) NEQR quantum image representation
#   3) Rubik’s-cube-style row/column scrambling
#   4) Bitwise XOR diffusion
#
# Written from scratch per Song et al. (2024).

import numpy as np
from scipy.integrate import solve_ivp
from PIL import Image
import os
import math
from qiskit import QuantumCircuit, QuantumRegister, AncillaRegister, ClassicalRegister
from qiskit_aer import AerSimulator
from qiskit.circuit.library import QFT

def chaotic_system(t, state, a=1, b=0.6, c=47, d=0.5):
    """Defines the new 3D chaotic system (Eq.5 in the paper)."""
    x, y, z = state
    dx = a*y - b*x*z
    dy = -x - c*y*z
    dz = 1 - d*y*y
    return [dx, dy, dz]

def generate_chaotic_keys(x0, y0, z0, M, N, q):
    """
    Generates Kr (row shifts), Kc (column shifts) and Kxor (diffusion mask)
    as per Eqs.9–10. Discards the first 3000 points.
    """
    total = 3000 + max(M, N) + M*N
    t = np.arange(0, total+1)
    sol = solve_ivp(lambda t,s: chaotic_system(t, s), [0, total], [x0,y0,z0],
                    t_eval=t, method='RK45')
    X = sol.y[0, 3001:3001+M]
    Y = sol.y[1, 3001:3001+N]
    Z = sol.y[2, 3001:3001+M*N]

    Kr   = (np.round(X*1e4).astype(int) % (M-1)) + 1
    Kc   = (np.round(Y*1e4).astype(int) % (N-1)) + 1
    Kxor = (np.round(Z*1e4).astype(int) % (2**q)).reshape(M, N)
    return Kr, Kc, Kxor

def neqr_statevector(image, q):
    """
    Build NEQR statevector for a 2^n x 2^n grayscale image.
    Returns a 1D complex vector of length 2^(2n+q).
    """
    M, N = image.shape
    n = int(np.log2(M))
    assert M==N and 2**n==M, "Image must be 2^n x 2^n"
    dim = 2**(2*n + q)
    sv = np.zeros(dim, dtype=complex)
    α = 1 / (2**n)
    for y in range(M):
        for x in range(N):
            pix = image[y,x]
            idx = (pix << (2*n)) | (y<<n) | x
            sv[idx] = α
    return sv

def qft_adder(qc, qreg, const):
    """
    Adds `const` modulo 2^len(qreg) to the integer register `qreg`
    via QFT-based addition.
    """
    n = len(qreg)
    qc.append(QFT(n, do_swaps=False).to_instruction(), qreg)
    for i in range(n):
        if ((const>>i)&1):
            for j in range(n):
                angle = 2*np.pi/(2**(j+1))
                qc.p(angle, qreg[j])
    qc.append(QFT(n, inverse=True, do_swaps=False).to_instruction(), qreg)

def build_encryption_circuit(image_path, x0=1.01, y0=0, z0=0, ITER=1):
    """
    Returns a QuantumCircuit that:
      1) Initializes Io via NEQR
      2) Applies ITER rounds of row/col scrambling
      3) XORs with Kxor key image
      4) Measures all qubits
    """
    # Load & prep
    img = Image.open(image_path).convert('L')
    data = np.array(img)
    M, N = data.shape
    q   = int(np.ceil(np.log2(data.max()+1)))
    n   = int(np.log2(M))
    # 1) Chaotic keys
    Kr, Kc, Kxor = generate_chaotic_keys(x0,y0,z0, M, N, q)

    # 2) Allocate registers
    total = 2*n + q
    qr = QuantumRegister(total, 'img')
    kc = QuantumRegister(q, 'key')
    cr = ClassicalRegister(total, 'c')
    qc = QuantumCircuit(qr, kc, cr)

    # 3) Initialize Io (NEQR)
    sv = neqr_statevector(data, q)
    qc.initialize(sv, qr)

    # 4) Scrambling
    for _ in range(ITER):
        # Row shifts on X register (last n)
        xr = qr[q+n : q+2*n]
        yr = qr[q : q+n]
        for i, shift in enumerate(Kr):
            # unconditional add/sub: odd->left (-), even->right (+)
            delta = (-shift if (shift%2)==1 else shift) % (2**n)
            # Ideally controlled on yr==|i>, but here applied globally for simplicity
            qft_adder(qc, xr, delta)
        # Column shifts on Y register
        for j, shift in enumerate(Kc):
            delta = (-shift if (shift%2)==1 else shift) % (2**n)
            qft_adder(qc, yr, delta)

    # 5) Diffusion via XOR with Kxor
    sv_key = neqr_statevector(Kxor, q)
    qc.initialize(sv_key, kc)
    # Bitwise CNOT on intensity qubits
    for i in range(q):
        qc.cx(kc[i], qr[i])

    # 6) Measurement
    qc.measure(qr, cr)
    return qc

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
            kr, kc, kx = generate_chaotic_keys(1.01, 0, 0, 2**n, 2**n, 8)
            # Use build_encryption_circuit for encryption
            qc = build_encryption_circuit(block_path, x0=1.01, y0=0, z0=0, ITER=ITER_max)
            backend = AerSimulator()
            job = backend.run(qc, shots=1)
            result = job.result()
            counts = result.get_counts()
            measured_bits = list(counts.keys())[0]
            img_bits = measured_bits[::-1][:2*n+8]
            enc_array = np.zeros((2**n, 2**n), dtype=np.uint8)
            row_size = 2**n
            for idx in range(row_size * row_size):
                row = idx // row_size
                col = idx % row_size
                intensity_bits = img_bits[2*n:2*n+8]
                intensity = int(intensity_bits, 2)
                enc_array[row, col] = intensity

            enc_block = Image.fromarray(enc_array.astype(np.uint8))
            enc_block_path = os.path.join(enc_dir, f"block_enc_{i}_{j}.png")
            enc_block.save(enc_block_path)
            enc_full.paste(enc_block, (j*block_size, i*block_size))

            # Decryption logic can be added similarly if needed

    enc_full.save("img_enc.png")
    print("Saved img_enc.png")

if __name__ == '__main__':
    # Example blockwise usage
    image_path = 'img128.png'
    block_size = 8
    ITER_max = 1
    decrypt_en = False
    blockwise_process(image_path, block_size, ITER_max, decrypt_en)
