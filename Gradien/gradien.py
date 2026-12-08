import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

def konvolusi_mask(citra, mask):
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

def hitung_gradien(citra, mask_gx, mask_gy):
    gx = konvolusi_mask(citra, mask_gx)
    gy = konvolusi_mask(citra, mask_gy)
    
    min_h = min(gx.shape[0], gy.shape[0])
    min_w = min(gx.shape[1], gy.shape[1])
    gx = gx[:min_h, :min_w]
    gy = gy[:min_h, :min_w]
    
    kekuatan_tepi = np.sqrt(gx**2 + gy**2)
    return np.clip(kekuatan_tepi, 0, 255)

def buat_citra_uji():
    img = np.zeros((200, 200), dtype=np.float64)
    img[30:130, 30:100] = 200
    y, x = np.ogrid[:200, :200]
    img[(x - 145)**2 + (y - 100)**2 <= 35**2] = 255
    return img

# Muat Citra
try:
    img_raw = mpimg.imread('gambar.jpg')
    citra_asli = np.dot(img_raw[..., :3], [0.2989, 0.5870, 0.1140]) if img_raw.ndim == 3 else img_raw.astype(np.float64)
    if citra_asli.max() <= 1.0:
        citra_asli *= 255.0
except FileNotFoundError:
    citra_asli = buat_citra_uji()

# Mask sesuai ketentuan gambar
Gx_1d = np.array([[-1], [1]], dtype=np.float64)
Gy_1d = np.array([[-1, 1]], dtype=np.float64)

Gx_2x2 = np.array([[-1, 1], [-1, 1]], dtype=np.float64)
Gy_2x2 = np.array([[ 1, 1], [-1, -1]], dtype=np.float64)

hasil_1d = hitung_gradien(citra_asli, Gx_1d, Gy_1d)
hasil_2x2 = hitung_gradien(citra_asli, Gx_2x2, Gy_2x2)

# Visualisasi Citra & Intensity Profile
daftar_data = [
    (citra_asli, "Sebelum (Citra Asli)"),
    (hasil_1d, "Sesudah: Gradien Mask 1D"),
    (hasil_2x2, "Sesudah: Gradien Mask 2x2")
]

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle("Citra dan Intensity Profile: Sebelum vs Sesudah Gradien", fontsize=14, fontweight='bold')

for idx, (data, judul) in enumerate(daftar_data):
    baris_pindai = data.shape[0] // 2  # Garis horizontal tepat di tengah citra
    
    # Baris 0: Gambar + Garis Scanline Merah
    axes[0, idx].imshow(data, cmap='gray', vmin=0, vmax=255)
    axes[0, idx].axhline(y=baris_pindai, color='red', linestyle='--', linewidth=1.2)
    axes[0, idx].set_title(judul)
    axes[0, idx].axis('off')
    
    # Baris 1: Intensity Profile sepanjang garis merah
    axes[1, idx].plot(data[baris_pindai, :], color='steelblue', linewidth=1.5)
    axes[1, idx].set_title(f"Intensity Profile (Baris y={baris_pindai})")
    axes[1, idx].set_xlabel("Posisi Piksel Horizontal (x)")
    axes[1, idx].set_ylabel("Intensitas (0-255)")
    axes[1, idx].set_xlim([0, data.shape[1]])
    axes[1, idx].set_ylim([0, 265])
    axes[1, idx].grid(alpha=0.3)

plt.tight_layout()
plt.show()