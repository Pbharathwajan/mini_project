from PIL import Image
import numpy as np

# Load the image
image_path = 'dummy8x8.png'  # Replace with your image path
img = Image.open(image_path)

# Convert to grayscale
img = img.convert('L')

# Resize the image to 8x8
# img_resized = img.resize((128, 128))

# # Save the resized image (optional)
# img_resized.save('plane.png')


# image_d = np.array(img)
# image_d[0, 0] = 55
# modified_image = Image.fromarray(image_d)
# modified_image.save('onepix_mod.png')


from PIL import Image
import numpy as np

# Load image
img2 = Image.open('encrypted_image.png')

# Convert to NumPy array
matrix = np.array(img)
matrix2 = np.array(img2)
# Print the matrix
print("8x8 Grayscale Matrix:")
print(matrix)
print('/n') 
print(matrix2)