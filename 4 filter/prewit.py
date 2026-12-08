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

# 2. Definisi Mask Prewitt (c = 1)
Px = np.array([[-1, 0, 1],
               [-1, 0, 1],
               [-1, 0, 1]], dtype=np.float64)

Py = np.array([[ 1,  1,  1],
               [ 0,  0,  0],
               [-1, -1, -1]], dtype=np.float64)

# 3. Hitung Gradien & Kekuatan Tepi Prewitt
grad_x = konvolusi_2d(citra_asli, Px)
grad_y = konvolusi_2d(citra_asli, Py)

magnitudo_prewitt = np.sqrt(grad_x**2 + grad_y**2)
magnitudo_prewitt = np.clip(magnitudo_prewitt, 0, 255)

# Pengambangan (Thresholding)
T = 80
tepi_biner_prewitt = np.where(magnitudo_prewitt >= T, 255, 0)

# 4. Visualisasi Sebelum & Sesudah + Intensity Profile
daftar_data = [
    (citra_asli, "Sebelum (Citra Asli)"),
    (magnitudo_prewitt, "Sesudah: Magnitudo Prewitt"),
    (tepi_biner_prewitt, f"Sesudah: Prewitt + Threshold (T={T})")
]

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle("Operator Prewitt: Citra dan Intensity Profile", fontsize=14, fontweight='bold')

for idx, (data, judul) in enumerate(daftar_data):
    baris_pindai = data.shape[0] // 2
    
    axes[0, idx].imshow(data, cmap='gray', vmin=0, vmax=255)
    axes[0, idx].axhline(y=baris_pindai, color='red', linestyle='--', linewidth=1.2)
    axes[0, idx].set_title(judul)
    axes[0, idx].axis('off')
    
    axes[1, idx].plot(data[baris_pindai, :], color='teal', linewidth=1.5)
    axes[1, idx].set_title(f"Intensity Profile (y={baris_pindai})")
    axes[1, idx].set_xlabel("Posisi Piksel Horizontal (x)")
    axes[1, idx].set_ylabel("Intensitas (0-255)")
    axes[1, idx].set_xlim([0, data.shape[1]])
    axes[1, idx].set_ylim([-5, 265])
    axes[1, idx].grid(alpha=0.3)

plt.tight_layout()
plt.show()