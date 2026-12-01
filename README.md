# Quantum Image Encryption with Chaotic Keys and a Rubik's-Cube Scramble

A simulated quantum image-encryption scheme for grayscale images, built with Qiskit.
It is a 6th-semester college mini project that implements the paper:

> *A quantum image encryption algorithm based on chaotic system and Rubik's cube principle*,
> Quantum Information Processing (Springer), 2024. DOI: [10.1007/s11128-024-04492-w](https://doi.org/10.1007/s11128-024-04492-w)

> **Status:** academic prototype. Some parts still don't work correctly (see *Known limitations*),
> and the project is not actively maintained.

## How it works

1. **Chaotic key generation**: a 3-D chaotic system is integrated with SciPy (`solve_ivp`).
   Its trajectories produce row-shift keys, column-shift keys and a per-pixel XOR key.
2. **NEQR encoding**: each 8×8 image block is loaded into a quantum circuit with 2n position
   qubits and 8 intensity qubits (Novel Enhanced Quantum Representation).
3. **Rubik's-cube scrambling**: rows and columns are cyclically shifted by the chaotic keys,
   using quantum adder circuits with ancilla and workspace qubits.
4. **XOR diffusion**: each pixel's intensity qubits are XORed with the chaotic key.
5. **Measurement**: the circuit runs on the Qiskit Aer simulator, and the encrypted block is
   read back from the measurement counts. The blocks are then stitched into the output image.
6. **Security analysis**: entropy, histogram, adjacent-pixel correlation,
   NPCR / UACI, chi-square and avalanche tests on the original and encrypted images.

## Files

| File | Purpose |
|---|---|
| `mini_project.py` | Main encryption pipeline (CLI) |
| `hopeful.py` | Revised version with fixes to NEQR intensity encoding |
| `test.py`, `test2.py` | Experimental variants (seeded keys, encrypt/decrypt modes, encoder tests) |
| `final_gray_decryption.ipynb` | Notebook that walks through encryption → decryption |
| `guitest.py` | Tkinter GUI that runs the security-analysis tests on an image pair |
| `junk.py` | Standalone NPCR / UACI / correlation / entropy metric calculator |
| `resize.py`, `dummyimg.py` | Helpers that resize images and convert them to grayscale |
| `images/` | Sample originals, encrypted outputs, decrypted outputs and result figures |
| `*.png`, `*.tiff` | Test images (USC-SIPI style: boat, plane, tank, moon surface, …) |

## Usage

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Encrypt a grayscale image (dimensions must be a multiple of 8) for N iterations
python mini_project.py encrypt resized_32x32.png 1

# Run the security-analysis GUI
python guitest.py
```

Output is written to `encrypted_image.png` (or `decrypted_image.png` when decrypt is enabled).
Simulation cost grows quickly with image size, so start with small images (8×8 to 32×32).

## Sample results

| Original | Encrypted | Decrypted |
|---|---|---|
| ![](images/original/resized_cameraman.png) | ![](images/encrypted/encrypted_cameraman.png) | ![](images/decrypted/decrypted_cameraman.png) |

## Known limitations

- Runs only on a classical simulator (Qiskit Aer). Statevector simulation limits the practical image size.
- The original author notes some unresolved flaws, so treat results as experimental.
- The scripts contain several experimental variants instead of one clean module.
