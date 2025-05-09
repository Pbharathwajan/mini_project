import numpy as np
import cv2
from tkinter import Tk, Label, Button, filedialog, Text, Scrollbar, END, RIGHT, Y
from PIL import Image, ImageTk
from scipy.stats import pearsonr, chi2
import string

def calculate_entropy(image):
    histogram = np.bincount(image.flatten(), minlength=256)
    histogram = histogram / np.sum(histogram)
    entropy = -np.sum([p * np.log2(p) for p in histogram if p != 0])
    return entropy

def entropy(image):
    if len(image.shape) == 2 or image.shape[2] == 1:
        entropy_value = calculate_entropy(image)
        return f"Entropy of grayscale image: {entropy_value:.4f}"
    elif image.shape[2] == 3:
        r_channel = image[:, :, 0]
        g_channel = image[:, :, 1]
        b_channel = image[:, :, 2]
        
        r_entropy = calculate_entropy(r_channel)
        g_entropy = calculate_entropy(g_channel)
        b_entropy = calculate_entropy(b_channel)
        return f'R Channel Entropy: {r_entropy:.4f}\nG Channel Entropy: {g_entropy:.4f}\nB Channel Entropy: {b_entropy:.4f}'

def deviation_from_ideal(enc, size, ideal):
    hist1, _ = np.histogram(enc.flatten(), bins=256)
    deviation = np.abs(hist1 - ideal)
    s = np.sum(deviation)
    dev = s / size
    return dev

def di(img):
    size = img.shape[0] * img.shape[1]
    ideal = size / 256
    if len(img.shape) == 2:  # Grayscale image
        dfi = deviation_from_ideal(img, size, ideal)
        return f"Grayscale Image - Deviation From Ideal: {dfi:.4f}"
    else:  # Color image
        color_labels = ['Blue', 'Green', 'Red']
        results = []
        for i, label in enumerate(color_labels):
            dfi = deviation_from_ideal(img[:, :, i], size, ideal)
            results.append(f"{label} Channel - Deviation From Ideal: {dfi:.4f}")
        return "\n".join(results)

def count_different_bits(bin_seq1, bin_seq2):
    if len(bin_seq1) != len(bin_seq2):
        raise ValueError("Binary sequences must have the same length")
    count_diff = sum(bit1 != bit2 for bit1, bit2 in zip(bin_seq1, bin_seq2))
    return count_diff

def image_to_binary(image):
    return ''.join(format(pixel, '08b') for pixel in image.flatten())

def ava(original, encrypted):
    if len(original.shape) == 2:  # Grayscale image
        binary_seq1 = image_to_binary(original)
        binary_seq2 = image_to_binary(encrypted)
        num_bits_changed = count_different_bits(binary_seq1, binary_seq2)
        ae = num_bits_changed / len(binary_seq1)
        return f"Grayscale Image - Avalanche Effect: {ae*100:.2f}%"
    else:  # Color image
        color_labels = ['Blue', 'Green', 'Red']
        results = []
        for i, label in enumerate(color_labels):
            binary_seq1 = image_to_binary(original[:, :, i])
            binary_seq2 = image_to_binary(encrypted[:, :, i])
            num_bits_changed = count_different_bits(binary_seq1, binary_seq2)
            ae = num_bits_changed / len(binary_seq1)
            results.append(f"{label} Channel - Avalanche Effect: {ae*100:.2f}%")
        return "\n".join(results)

def calculate_correlation(channel, label):
    # Horizontally
    horizontal_pairs = [(channel[i, j], channel[i, j+1]) for i in range(channel.shape[0]) for j in range(channel.shape[1] - 1)]
    X = [x for x, y in horizontal_pairs]
    Y = [y for x, y in horizontal_pairs]
    r_horizontal, _ = pearsonr(X, Y)

    # Vertically
    vertical_pairs = [(channel[i, j], channel[i+1, j]) for i in range(channel.shape[0] - 1) for j in range(channel.shape[1])]
    X = [x for x, y in vertical_pairs]
    Y = [y for x, y in vertical_pairs]
    r_vertical, _ = pearsonr(X, Y)

    # Diagonally
    diagonal_pairs = [(channel[i, j], channel[i+1, j+1]) for i in range(channel.shape[0] - 1) for j in range(channel.shape[1] - 1)]
    X = [x for x, y in diagonal_pairs]
    Y = [y for x, y in diagonal_pairs]
    r_diagonal, _ = pearsonr(X, Y)

    return (f"{label} Channel - Horizontal Correlation Coefficient: {r_horizontal:.4f}\n"
            f"{label} Channel - Vertical Correlation Coefficient: {r_vertical:.4f}\n"
            f"{label} Channel - Diagonal Correlation Coefficient: {r_diagonal:.4f}")

def corr(enc):
    if len(enc.shape) == 2:  # Grayscale image
        return calculate_correlation(enc, 'Grayscale')
    else:  # Color image
        color_labels = ['Blue', 'Green', 'Red']
        results = []
        for i, label in enumerate(color_labels):
            results.append(calculate_correlation(enc[:, :, i], label))
        return "\n".join(results)

def calculate_npcr_uaci(original_channel, encrypted_channel):
    total_pixels = original_channel.size

    # NPCR calculation
    changed_pixels = np.sum(original_channel != encrypted_channel)
    npcr = (changed_pixels / total_pixels) * 100

    # UACI calculation
    intensity_diff = np.abs(original_channel.astype(int) - encrypted_channel.astype(int))
    uaci = np.sum(intensity_diff) / (total_pixels * 255) * 100

    return npcr, uaci

def process_images(original, encrypted):
    if len(original.shape) == 2:  # Grayscale image
        npcr, uaci = calculate_npcr_uaci(original.flatten(), encrypted.flatten())
        return (f"Grayscale Image - NPCR: {npcr:.2f}%\n"
                f"Grayscale Image - UACI: {uaci:.2f}%"
                f"\n")
    else:  # Color image
        color_labels = ['Blue', 'Green', 'Red']
        npcrs = []
        uacis = []
        results = []
        for i in range(original.shape[2]):
            npcr, uaci = calculate_npcr_uaci(original[:, :, i].flatten(), encrypted[:, :, i].flatten())
            npcrs.append(npcr)
            uacis.append(uaci)
        for i, label in enumerate(color_labels):
            results.append(f"{label} Channel - NPCR: {npcrs[i]:.2f}%")
            results.append(f"{label} Channel - UACI: {uacis[i]:.2f}%")
        return "\n".join(results)

def calculate_psnr_mse(original_channel, encrypted_channel):
    mse = np.mean((original_channel.astype(float) - encrypted_channel.astype(float)) ** 2)
    if mse == 0:
        psnr = float('inf')
    else:
        psnr = 20 * np.log10(255.0 / np.sqrt(mse))
    return psnr, mse

def process_images1(original, encrypted):
    if len(original.shape) == 2:  # Grayscale image
        psnr, mse = calculate_psnr_mse(original.flatten(), encrypted.flatten())
        return f"Grayscale Image - PSNR: {psnr:.2f} dB\nGrayscale Image - MSE: {mse:.2f}"
    else:  # Color image
        color_labels = ['Blue', 'Green', 'Red']
        psnrs = []
        mses = []
        results = []
        for i in range(original.shape[2]):
            psnr, mse = calculate_psnr_mse(original[:, :, i].flatten(), encrypted[:, :, i].flatten())
            psnrs.append(psnr)
            mses.append(mse)
        for i, label in enumerate(color_labels):
            results.append(f"{label} Channel - PSNR: {psnrs[i]:.2f} dB")
            results.append(f"{label} Channel - MSE: {mses[i]:.2f}")
        return "\n".join(results)

def chi_square_test(image):
    hist, _ = np.histogram(image.flatten(), bins=256, range=(0, 256), density=True)
    expected_freq = np.full_like(hist, fill_value=1/256)
    chi_squared = np.sum((hist - expected_freq) ** 2 / expected_freq)
    df = len(hist) - 1
    critical_value = chi2.ppf(0.95, df)
    return (f"Chi-Square Statistic: {chi_squared:.4f}\n"
            f"Critical Value: {critical_value:.4f}\n"
            f"{'Significant deviation from expected distribution' if chi_squared > critical_value else 'No significant deviation from expected distribution'}")

def process_images_for_chi_square(original, encrypted):
    if len(original.shape) == 2:  # Grayscale image
        chi_square_stat = chi_square_test(original)
        return f"Grayscale Image - Chi-Square Statistic: {chi_square_stat}"
    else:  # Color image
        color_labels = ['Blue', 'Green', 'Red']
        results = []
        for i, label in enumerate(color_labels):
            chi_square_stat = chi_square_test(original[:, :, i])
            results.append(f"{label} Channel - Chi-Square Statistic: {chi_square_stat}")
        return "\n".join(results)

def load_original_image():
    global original_image_path
    original_image_path = filedialog.askopenfilename(title="Select Original Image")
    if original_image_path:
        orig_image = Image.open(original_image_path)
        orig_image.thumbnail((200, 200))
        orig_photo = ImageTk.PhotoImage(orig_image)
        orig_label.config(image=orig_photo)
        orig_label.image = orig_photo

def load_encrypted_image():
    global encrypted_image_path
    encrypted_image_path = filedialog.askopenfilename(title="Select Encrypted Image")
    if encrypted_image_path:
        enc_image = Image.open(encrypted_image_path)
        enc_image.thumbnail((200, 200))
        enc_photo = ImageTk.PhotoImage(enc_image)
        enc_label.config(image=enc_photo)
        enc_label.image = enc_photo

def process_and_display_results():
    if original_image_path and encrypted_image_path:
        original = cv2.imread(original_image_path, cv2.IMREAD_UNCHANGED)
        encrypted = cv2.imread(encrypted_image_path, cv2.IMREAD_UNCHANGED)
        
        results_text = ""
        results_text += process_images(original, encrypted) + "\n"
        results_text += process_images1(original, encrypted) + "\n"
        results_text += entropy(encrypted) + "\n"
        results_text += di(original) + "\n"
        results_text += ava(original, encrypted) + "\n"
        results_text += corr(encrypted) + "\n"
        results_text += process_images_for_chi_square(original, encrypted) + "\n"
        
        
        results_text_widget.config(state='normal')
        results_text_widget.delete('1.0', END)
        results_text_widget.insert(END, results_text)
        results_text_widget.config(state='disabled')

root = Tk()
root.title("Image Analysis GUI")

load_original_button = Button(root, text="Load Original Image", command=load_original_image)
load_original_button.pack()

load_encrypted_button = Button(root, text="Load Encrypted Image", command=load_encrypted_image)
load_encrypted_button.pack()

process_button = Button(root, text="Process Images", command=process_and_display_results)
process_button.pack()

results_text_widget = Text(root, wrap='word', height=20, width=80)
results_text_widget.pack(side=RIGHT, fill=Y)
scrollbar = Scrollbar(root, command=results_text_widget.yview)
scrollbar.pack(side=RIGHT, fill=Y)
results_text_widget.config(yscrollcommand=scrollbar.set)

orig_label = Label(root)
orig_label.pack(side='left')

enc_label = Label(root)
enc_label.pack(side='right')

root.mainloop()
