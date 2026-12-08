import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

def konvolusi_2d(citra, mask):
    tinggi, lebar = citra.shape
    m_tinggi, m_lebar = mask.shape
    pad_h, pad_w = m_tinggi // 2, m_lebar // 2
    citra_pad = np.pad(citra, ((pad_h, pad_h), (pad_w, pad_w)), mode='edge')
    hasil = np.zeros_like(citra, dtype=np.float64)
    
    for i in range(tinggi):
        for j in range(lebar):
            wilayah = citra_pad[i:i + m_tinggi, j:j + m_lebar]
            hasil[i, j] = np.sum(wilayah * mask)
    return hasil

def buat_kernel_gaussian(ukuran=5, sigma=1.4):
    radius = ukuran // 2
    y, x = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    kernel = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    return kernel / np.sum(kernel)

def non_max_suppression(magnitudo, arah_rad):
    """Menipiskan garis tepi menjadi ketebalan 1 piksel."""
    tinggi, lebar = magnitudo.shape
    hasil = np.zeros((tinggi, lebar), dtype=np.float64)
    sudut = np.rad2deg(arah_rad) % 180  # Konversi sudut ke 0 - 180 derajat

    for i in range(1, tinggi - 1):
        for j in range(1, lebar - 1):
            q = 255
            r = 255
            # Arah 0 derajat (horizontal)
            if (0 <= sudut[i, j] < 22.5) or (157.5 <= sudut[i, j] <= 180):
                q = magnitudo[i, j + 1]
                r = magnitudo[i, j - 1]
            # Arah 45 derajat (diagonal)
            elif 22.5 <= sudut[i, j] < 67.5:
                q = magnitudo[i + 1, j - 1]
                r = magnitudo[i - 1, j + 1]
            # Arah 90 derajat (vertikal)
            elif 67.5 <= sudut[i, j] < 112.5:
                q = magnitudo[i + 1, j]
                r = magnitudo[i - 1, j]
            # Arah 135 derajat (diagonal)
            elif 112.5 <= sudut[i, j] < 157.5:
                q = magnitudo[i - 1, j - 1]
                r = magnitudo[i + 1, j + 1]

            if (magnitudo[i, j] >= q) and (magnitudo[i, j] >= r):
                hasil[i, j] = magnitudo[i, j]
            else:
                hasil[i, j] = 0
    return hasil

def hysteresis_threshold(img, low_ratio=0.08, high_ratio=0.20):
    """Pengambangan ganda (hysteresis) untuk menyambungkan tepi kuat dan lemah."""
    high_t = img.max() * high_ratio
    low_t = high_t * low_ratio
    
    tinggi, lebar = img.shape
    hasil = np.zeros((tinggi, lebar), dtype=np.uint8)
    
    kuat = 255
    lemah = 75
    
    kuat_i, kuat_j = np.where(img >= high_t)
    lemah_i, lemah_j = np.where((img <= high_t) & (img >= low_t))
    
    hasil[kuat_i, kuat_j] = kuat
    hasil[lemah_i, lemah_j] = lemah
    
    # Pertahankan piksel lemah jika terhubung dengan piksel kuat
    for i in range(1, tinggi - 1):
        for j in range(1, lebar - 1):
            if hasil[i, j] == lemah:
                if np.any(hasil[i-1:i+2, j-1:j+2] == kuat):
                    hasil[i, j] = kuat
                else:
                    hasil[i, j] = 0
    return hasil

def buat_citra_uji():
    img = np.zeros((200, 200), dtype=np.float64)
    img[30:130, 30:100] = 200
    y, x = np.ogrid[:200, :200]
    img[(x - 145)**2 + (y - 100)**2 <= 35**2] = 255
    return img

# 1. Muat Citra
try:
    img_raw = mpimg.imread('gambar.jpg')
    citra_asli = np.dot(img_raw[..., :3], [0.2989, 0.5870, 0.1140]) if img_raw.ndim == 3 else img_raw.astype(np.float64)
    if citra_asli.max() <= 1.0:
        citra_asli *= 255.0
except FileNotFoundError:
    citra_asli = buat_citra_uji()

# 2. Tahap 1: Penghalusan Gaussian (G * I)
sigma = 1.4
kernel_g = buat_kernel_gaussian(ukuran=5, sigma=sigma)
citra_halus = konvolusi_2d(citra_asli, kernel_g)

# 3. Tahap 2: Hitung Gradien Sobel (Magnitudo & Arah)
Sx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
Sy = np.array([[ 1, 2, 1], [ 0, 0, 0], [-1,-2,-1]], dtype=np.float64)

gx = konvolusi_2d(citra_halus, Sx)
gy = konvolusi_2d(citra_halus, Sy)

magnitudo = np.hypot(gx, gy)
arah = np.arctan2(gy, gx)

# 4. Tahap 3: Non-Maximum Suppression & Thresholding (Tepi 1 Piksel)
nms = non_max_suppression(magnitudo, arah)
tepi_canny = hysteresis_threshold(nms)

# 5. Visualisasi Sebelum & Sesudah + Intensity Profile
daftar_data = [
    (citra_asli, "Sebelum (Citra Asli)"),
    (np.clip(magnitudo, 0, 255), "Tahap 2: Magnitudo Gradien"),
    (tepi_canny, f"Sesudah: Tepi Canny (1 Piksel, σ={sigma})")
]

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle("Operator Canny: Citra dan Intensity Profile", fontsize=14, fontweight='bold')

for idx, (data, judul) in enumerate(daftar_data):
    baris_pindai = data.shape[0] // 2
    
    axes[0, idx].imshow(data, cmap='gray', vmin=0, vmax=255)
    axes[0, idx].axhline(y=baris_pindai, color='red', linestyle='--', linewidth=1.2)
    axes[0, idx].set_title(judul)
    axes[0, idx].axis('off')
    
    axes[1, idx].plot(data[baris_pindai, :], color='crimson', linewidth=1.5)
    axes[1, idx].set_title(f"Intensity Profile (y={baris_pindai})")
    axes[1, idx].set_xlabel("Posisi Piksel Horizontal (x)")
    axes[1, idx].set_ylabel("Intensitas (0-255)")
    axes[1, idx].set_xlim([0, data.shape[1]])
    axes[1, idx].set_ylim([-5, 265])
    axes[1, idx].grid(alpha=0.3)

plt.tight_layout()
plt.show()