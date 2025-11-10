# ==============================
# HYPERSPECTRAL ANOMALY DETECTION PROJECT
# ==============================

# 1. Import Libraries
import spectral
import numpy as np
from scipy.signal import savgol_filter
from sklearn.decomposition import PCA
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import cv2
import matplotlib.pyplot as plt
import os

# 2. Load Hyperspectral Image
# ✅ Use your actual AVIRIS file path
image_path = r"C:\HSI_Project\data\f060428t01p00r03rdn_c_sc02_ort_img.hdr"

if not os.path.exists(image_path):
    raise FileNotFoundError(f"File not found: {image_path}")

img = spectral.open_image(image_path)
cube = img.load()

rows, cols, bands = cube.shape
print(f"Loaded HSI Cube with shape: {rows} x {cols} x {bands}")

# 3. Preprocessing
# 3a. Noise Removal (Savitzky-Golay Filter)
print("Applying Savitzky-Golay smoothing...")
smoothed_cube = savgol_filter(cube, window_length=5, polyorder=2, axis=2)

# 3b. Dimensionality Reduction (PCA)
print("Performing PCA for dimensionality reduction...")
cube_reshaped = smoothed_cube.reshape(-1, bands)
pca = PCA(n_components=10)
cube_pca = pca.fit_transform(cube_reshaped)
cube_pca_img = cube_pca.reshape(rows, cols, 10)

# 4. Feature Extraction
print("Extracting PCA-based features...")
X = cube_pca_img.reshape(rows * cols, 10)

from keras.models import Model
from keras.layers import Input, Conv3D, MaxPooling3D, UpSampling3D, Cropping3D
import numpy as np

print("Building CNN Autoencoder (3D)...")

# Normalize cube
cube_norm = (cube_pca_img - np.min(cube_pca_img)) / np.ptp(cube_pca_img)
cube_norm = np.expand_dims(cube_norm, axis=-1)  # (H, W, Bands, 1)
cube_input = np.expand_dims(cube_norm, axis=0)  # (1, H, W, Bands, 1)
height, width, bands, _ = cube_norm.shape

input_data = Input(shape=(height, width, bands, 1))

# Encoder
x = Conv3D(16, (3, 3, 3), activation='relu', padding='same')(input_data)
x = MaxPooling3D((2, 2, 2), padding='same')(x)
x = Conv3D(8, (3, 3, 3), activation='relu', padding='same')(x)
encoded = MaxPooling3D((2, 2, 2), padding='same')(x)

# Decoder
x = Conv3D(8, (3, 3, 3), activation='relu', padding='same')(encoded)
x = UpSampling3D((2, 2, 2))(x)
x = Conv3D(16, (3, 3, 3), activation='relu', padding='same')(x)
x = UpSampling3D((2, 2, 2))(x)
decoded = Conv3D(1, (3, 3, 3), activation='sigmoid', padding='same')(x)

# Crop to original size
decoded = Cropping3D(((0, decoded.shape[1] - height),
                      (0, decoded.shape[2] - width),
                      (0, decoded.shape[3] - bands)))(decoded)

# Build and compile
cnn_autoencoder = Model(input_data, decoded)
cnn_autoencoder.compile(optimizer='adam', loss='mse')

print("Training CNN Autoencoder...")
cnn_autoencoder.fit(cube_input, cube_input, epochs=5, batch_size=1, verbose=1)

# 6. Compute Reconstruction Error
print("Computing anomaly scores...")
X_pred = cnn_autoencoder.predict(cube_input)

# Compute reconstruction error per pixel
reconstruction_error = np.mean(np.square(cube_input - X_pred), axis=(4,))  # mean across spectral bands
anomaly_map = reconstruction_error[0, :, :, 0]  # remove batch and channel dims if exist

print(f"Anomaly map shape: {anomaly_map.shape}")
print(f"Min={anomaly_map.min()}, Max={anomaly_map.max()}, Mean={anomaly_map.mean()}")

# Normalize for visualization
anomaly_map_norm = (anomaly_map - np.min(anomaly_map)) / np.ptp(anomaly_map)
anomaly_map_norm = np.clip(anomaly_map_norm, 0, 1)

# Save and show anomaly map
plt.figure(figsize=(10,6))
plt.imshow(anomaly_map_norm, cmap='jet')
plt.colorbar(label='Anomaly Intensity')
plt.title('CNN Autoencoder - Anomaly Map')
plt.axis('off')
plt.savefig(r"C:\HSI_Project\results\cnn_anomaly_map.png", bbox_inches='tight', dpi=300)
plt.show()

print("✅ CNN-based anomaly map saved successfully at: C:\\HSI_Project\\results\\cnn_anomaly_map.png")

# 7. Post-Processing (thresholding + morphological cleaning)
print("Post-processing anomaly map...")
threshold = np.percentile(anomaly_map, 99)  # Top 1% anomalies
binary_map = (anomaly_map > threshold).astype(np.uint8)
clean_map = cv2.morphologyEx(binary_map, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

# 8. Visualization
plt.figure(figsize=(10, 6))
plt.imshow(clean_map, cmap='hot')
plt.colorbar(label='Anomaly Intensity')
plt.title('Detected Anomalies')
plt.axis('off')
plt.show()

# 9. Save Result (fixed)
output_path = r"C:\HSI_Project\results\anomaly_map.png"
os.makedirs(os.path.dirname(output_path), exist_ok=True)

plt.imsave(output_path, clean_map, cmap='hot')
print(f"✅ Anomaly map successfully saved at: {output_path}")

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Path to your saved anomaly map
image_path = r"C:\HSI_Project\results\anomaly_map.png"

# Load the image and convert to grayscale
img = Image.open(image_path).convert('L')
arr = np.array(img).astype(float)

# Show basic info
print(f"Min: {arr.min()}  Max: {arr.max()}  Mean: {arr.mean()}")

# Clip outliers (to improve contrast)
low, high = np.percentile(arr, (1, 99))
arr_clipped = np.clip(arr, low, high)

# Normalize to 0–1 range
arr_norm = (arr_clipped - arr_clipped.min()) / (arr_clipped.max() - arr_clipped.min())

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# Load your anomaly map
image_path = r"C:\HSI_Project\results\anomaly_map.png"
img = Image.open(image_path).convert('L')
arr = np.array(img).astype(float)

print(f"Min: {arr.min()}  Max: {arr.max()}  Mean: {arr.mean()}")

# Remove background noise by thresholding
arr[arr < np.percentile(arr, 98)] = 0   # Keep top 2% brightest anomalies

# Apply logarithmic enhancement (makes small differences visible)
arr_log = np.log1p(arr - arr.min())
arr_log = arr_log / arr_log.max()

# Display
plt.figure(figsize=(8, 6))
plt.imshow(arr_log, cmap='jet')
plt.colorbar(label='Enhanced Anomaly Intensity (log scale)')
plt.title('Log-Enhanced Hyperspectral Anomaly Map')
plt.axis('off')
plt.show()

import os

# Create results directory if not exists
os.makedirs('../results', exist_ok=True)

# Save both outputs
plt.imsave('../results/anomaly_binary.png', clean_map, cmap='gray')
plt.imsave('../results/anomaly_heatmap.png', np.log1p(anomaly_map), cmap='jet')
print("✅ Both anomaly maps saved in /results folder.")

num_anomalies = np.sum(clean_map)
total_pixels = rows * cols
percent_anomalies = (num_anomalies / total_pixels) * 100
print(f"Total anomalies detected: {num_anomalies}")
print(f"Percentage of anomalous pixels: {percent_anomalies:.2f}%")

plt.figure(figsize=(10, 5))

# Left: Binary map
plt.subplot(1, 2, 1)
plt.title("Binary Anomaly Map")
plt.imshow(clean_map, cmap='gray')
plt.axis('off')

# Right: Heatmap
plt.subplot(1, 2, 2)
plt.title("Log-scaled Heatmap")
plt.imshow(np.log1p(anomaly_map), cmap='jet')
plt.colorbar(label="Anomaly Intensity")
plt.axis('off')

plt.tight_layout()
plt.show()