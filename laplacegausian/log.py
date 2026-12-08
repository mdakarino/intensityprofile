import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

def konvolusi_2d(citra, mask):
    tinggi, lebar = citra.shape
    m_tinggi, m_lebar = mask.shape
    out_tinggi = tinggi - m_tinggi + 1
    out_lebar = lebar - m_lebar + 1
    hasil = np.zeros((out_tinggi, out_lebar), dtype=np.float64)
    
    for i in range(out_tinggi):
        for j in range(out_lebar):
            wilayah = citra[i:i + m_tinggi, j:j + m_lebar]
            hasil[i, j] = np.sum(wilayah * mask)
    return hasil

def buat_citra_uji_berderau():
    np.random.seed(42)
    img = np.zeros((200, 200), dtype=np.float64)
    img[30:130, 30:100] = 200
    y, x = np.ogrid[:200, :200]
    img[(x - 145)**2 + (y - 100)**2 <= 35**2] = 255
    noise = np.random.normal(0, 12, img.shape)
    return np.clip(img + noise, 0, 255)

# Muat Citra
try:
    img_raw = mpimg.imread('gambar.jpg')
    citra_asli = np.dot(img_raw[..., :3], [0.2989, 0.5870, 0.1140]) if img_raw.ndim == 3 else img_raw.astype(np.float64)
    if citra_asli.max() <= 1.0:
        citra_asli *= 255.0
except FileNotFoundError:
    citra_asli = buat_citra_uji_berderau()

# Definisi Mask
mask_gaussian = (1.0 / 16.0) * np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float64)
mask_laplace = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
mask_log_5x5 = np.array([
    [ 0,  0, -1,  0,  0],
    [ 0, -1, -2, -1,  0],
    [-1, -2, 16, -2, -1],
    [ 0, -1, -2, -1,  0],
    [ 0,  0, -1,  0,  0]
], dtype=np.float64)

# Proses Konvolusi
raw_laplace = konvolusi_2d(citra_asli, mask_laplace)
citra_halus = konvolusi_2d(citra_asli, mask_gaussian)
raw_log_2tahap = konvolusi_2d(citra_halus, mask_laplace)
raw_log_5x5 = konvolusi_2d(citra_asli, mask_log_5x5)

# Visualisasi Citra & Intensity Profile
daftar_data = [
    (citra_asli, citra_asli, "Sebelum (Citra Asli)"),
    (np.clip(np.abs(raw_laplace), 0, 255), raw_laplace, "Laplace Murni"),
    (np.clip(np.abs(raw_log_2tahap), 0, 255), raw_log_2tahap, "Gaussian -> Laplace"),
    (np.clip(np.abs(raw_log_5x5), 0, 255), raw_log_5x5, "Mask LoG 5x5 Langsung")
]

fig, axes = plt.subplots(2, 4, figsize=(18, 8))
fig.suptitle("Citra dan Intensity Profile: Sebelum vs Sesudah LoG", fontsize=14, fontweight='bold')

for idx, (img_tampil, data_profil, judul) in enumerate(daftar_data):
    baris_pindai = img_tampil.shape[0] // 2
    
    axes[0, idx].imshow(img_tampil, cmap='gray', vmin=0, vmax=255)
    axes[0, idx].axhline(y=baris_pindai, color='red', linestyle='--', linewidth=1.2)
    axes[0, idx].set_title(judul)
    axes[0, idx].axis('off')
    
    axes[1, idx].plot(data_profil[baris_pindai, :], color='seagreen', linewidth=1.5)
    if idx > 0:
        axes[1, idx].axhline(y=0, color='black', linestyle=':', linewidth=1)
    axes[1, idx].set_title(f"Intensity Profile (y={baris_pindai})", fontsize=10)
    axes[1, idx].set_xlabel("Posisi Piksel Horizontal (x)")
    axes[1, idx].set_ylabel("Nilai Intensitas / Respons")
    axes[1, idx].set_xlim([0, data_profil.shape[1]])
    axes[1, idx].grid(alpha=0.3)

plt.tight_layout()
plt.show()