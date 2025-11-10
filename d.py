import numpy as np
from PIL import Image

# Load the anomaly map as grayscale
img = Image.open(r"C:\HSI_Project\results\anomaly_map.png").convert('L')
arr = np.array(img)

print("Min pixel value:", np.min(arr))
print("Max pixel value:", np.max(arr))
print("Mean pixel value:", np.mean(arr))
