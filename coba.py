import cv2
import numpy as np
import matplotlib.pyplot as plt


# 1. Baca gambar
image = cv2.imread("1.png")  
image = cv2.resize(image, (600, 400))
rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


# 2. Grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


# 3. Threshold (air lebih gelap)
_, mask = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY_INV)


# 4. Bersihkan noise
kernel = np.ones((5, 5), np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


# 5. Buat gambar berwarna
colored = np.zeros_like(image)

# Air = Biru
colored[mask == 255] = [255, 0, 0]

# Daratan = Hijau
colored[mask == 0] = [0, 255, 0]

colored_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)


# 6. Tampilkan hasil
plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.title("Citra Asli")
plt.imshow(rgb)
plt.axis("off")

plt.subplot(1,3,2)
plt.title("Mask Air")
plt.imshow(mask, cmap='gray')
plt.axis("off")

plt.subplot(1,3,3)
plt.title("Hasil Berwarna")
plt.imshow(colored_rgb)
plt.axis("off")

plt.show()
