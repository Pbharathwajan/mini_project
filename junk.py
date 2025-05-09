import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from scipy.stats import chisquare, pearsonr

def calculate_security_metrics(original_path, encrypted_path):
    """
    Calculate comprehensive security metrics between original and encrypted images
    with clear differentiation between differential and statistical analysis metrics.
    """
    # Load images
    original = np.array(Image.open(original_path).convert('L'))
    encrypted = np.array(Image.open(encrypted_path).convert('L'))

    if original.shape != encrypted.shape:
        raise ValueError("Image dimensions don't match")

    metrics = {
        'differential': {},
        'statistical': {}
    }



    # 1. NPCR (Number of Pixel Change Rate)
    diff_pixels = original != encrypted
    metrics['differential']['NPCR'] = np.sum(diff_pixels) / original.size * 100

    # 2. UACI (Unified Average Changing Intensity)
    intensity_diff = np.abs(original.astype(int) - encrypted.astype(int))
    metrics['differential']['UACI'] = np.sum(intensity_diff) / (255 * original.size) * 100

    # 3. Avalanche Effect
    metrics['differential']['Avalanche_Effect'] = np.mean(intensity_diff / 255) * 100



    # 1. MSE and PSNR
    mse = np.mean((original - encrypted) ** 2)
    metrics['statistical']['MSE'] = mse
    metrics['statistical']['PSNR'] = 20 * np.log10(255 / np.sqrt(mse)) if mse != 0 else float('inf')

    # 2. Information Entropy
    def calculate_entropy(img):
        hist = np.histogram(img, bins=256, range=(0, 256))[0]
        prob = hist / hist.sum()
        prob = prob[prob > 0]
        return -np.sum(prob * np.log2(prob))

    metrics['statistical']['Original_Entropy'] = calculate_entropy(original)
    metrics['statistical']['Encrypted_Entropy'] = calculate_entropy(encrypted)

    # 3. Correlation Coefficients
    def calculate_correlations(img):
        h1, h2 = img[:, :-1].flatten(), img[:, 1:].flatten()
        v1, v2 = img[:-1, :].flatten(), img[1:, :].flatten()
        d1, d2 = img[:-1, :-1].flatten(), img[1:, 1:].flatten()
        return pearsonr(h1, h2)[0], pearsonr(v1, v2)[0], pearsonr(d1, d2)[0]

    h_orig, v_orig, d_orig = calculate_correlations(original)
    h_enc, v_enc, d_enc = calculate_correlations(encrypted)

    metrics['statistical'].update({
        'Original_Corr_H': h_orig,
        'Original_Corr_V': v_orig,
        'Original_Corr_D': d_orig,
        'Encrypted_Corr_H': h_enc,
        'Encrypted_Corr_V': v_enc,
        'Encrypted_Corr_D': d_enc
    })

    # 4. Chi-square Test
    def perform_chi_square(img):
        hist = np.histogram(img, bins=256, range=(0, 256))[0]
        expected = np.full(256, img.size / 256)
        chi2, p = chisquare(hist, expected)
        return chi2, p

    metrics['statistical']['Original_Chi2'], metrics['statistical']['Original_Chi2_p'] = perform_chi_square(original)
    metrics['statistical']['Encrypted_Chi2'], metrics['statistical']['Encrypted_Chi2_p'] = perform_chi_square(encrypted)

    # 5. Histogram Analysis (visualization)
    def save_histogram(img, title, filename):
        plt.figure()
        plt.hist(img.flatten(), bins=256, range=(0, 256))
        plt.title(title)
        plt.xlabel('Pixel Value')
        plt.ylabel('Frequency')
        plt.savefig(filename)
        plt.close()

    save_histogram(original, 'Original Image Histogram', 'original_histogram.png')
    save_histogram(encrypted, 'Encrypted Image Histogram', 'encrypted_histogram.png')

    return metrics

def print_metrics(metrics):
    """Print metrics with clear section headers"""
    print("\n=== DIFFERENTIAL ANALYSIS METRICS ===")
    print(f"NPCR: {metrics['differential']['NPCR']:.4f}%")
    print(f"UACI: {metrics['differential']['UACI']:.4f}%")
    print(f"Avalanche Effect: {metrics['differential']['Avalanche_Effect']:.4f}%")

    print("\n=== STATISTICAL ANALYSIS METRICS ===")
    print(f"\nPSNR: {metrics['statistical']['PSNR']:.4f} dB")
    print(f"MSE: {metrics['statistical']['MSE']:.4f}")
    print(f"\nInformation Entropy:")
    print(f"Original: {metrics['statistical']['Original_Entropy']:.4f}")
    print(f"Encrypted: {metrics['statistical']['Encrypted_Entropy']:.4f}")
    print("\nCorrelation Coefficients:")
    print("Original - H: {:.4f}, V: {:.4f}, D: {:.4f}".format(
        metrics['statistical']['Original_Corr_H'],
        metrics['statistical']['Original_Corr_V'],
        metrics['statistical']['Original_Corr_D']))
    print("Encrypted - H: {:.4f}, V: {:.4f}, D: {:.4f}".format(
        metrics['statistical']['Encrypted_Corr_H'],
        metrics['statistical']['Encrypted_Corr_V'],
        metrics['statistical']['Encrypted_Corr_D']))
    print("\nChi-square Test:")
    print("Original - χ²: {:.2f}, p-value: {:.4f}".format(
        metrics['statistical']['Original_Chi2'],
        metrics['statistical']['Original_Chi2_p']))
    print("Encrypted - χ²: {:.2f}, p-value: {:.4f}".format(
        metrics['statistical']['Encrypted_Chi2'],
        metrics['statistical']['Encrypted_Chi2_p']))
    print("\nHistograms saved as 'original_histogram.png' and 'encrypted_histogram.png'")

# Example usage
if __name__ == "__main__":
    original_image = "images/original/resized_moon.png"
    encrypted_image = "images/encrypted/encrypted_moon.png"

    try:
        security_metrics = calculate_security_metrics(original_image, encrypted_image)
        print_metrics(security_metrics)
    except Exception as e:
        print(f"Error: {str(e)}")

