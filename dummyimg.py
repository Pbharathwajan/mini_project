from PIL import Image

# Load the color image
img_color = Image.open("img128.png")  # your uploaded color image

# Convert to grayscale
img_gray = img_color.convert('L')  # 'L' mode = luminance (grayscale)

# Save the grayscale image
img_gray.save("img128_gray.png")

print("Grayscale image saved as img128_gray.png")