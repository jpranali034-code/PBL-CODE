import spectral
import matplotlib.pyplot as plt
import numpy as np

# Load the HSI cube
img = spectral.open_image(r'C:\HSI_Project\data\f060428t01p00r03rdn_c_sc02_ort_img.hdr')

# Select 3 bands for R, G, B
r_band = 50
g_band = 30
b_band = 10

# Extract the RGB image as a NumPy array
# Use [:,:,band].squeeze() to remove extra singleton dimensions
rgb = np.stack([
    img[:,:,r_band].squeeze(),
    img[:,:,g_band].squeeze(),
    img[:,:,b_band].squeeze()
], axis=2)

# Normalize to 0-1 for display
rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min())

# Plot a stable static image
plt.figure(figsize=(10,10))
plt.imshow(rgb)
plt.axis('off')
plt.title('AVIRIS False-Color Composite')
plt.show()


