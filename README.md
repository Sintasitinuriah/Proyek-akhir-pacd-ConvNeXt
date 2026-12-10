# Proyek Akhir APCD — Analisis Tahapan Prapemrosesan Citra Digital untuk Klasifikasi Penyakit Daun Kentang pada Data Imbalanced

**Nama:** Sinta Siti Nuriah  
**NIM:** 25/5775177/PPA/07274  
**Program Studi:** Magister Ilmu Komputer, Departemen Ilmu Komputer dan Elektronika, FMIPA Universitas Gadjah Mada  
**Mata Kuliah:** Analisis dan Pengolahan Citra Digital (APCD) 
**Link Youtube:** https://youtu.be/gVosCUdvZiA 

---

## Ringkasan Proyek

Proyek ini menganalisis secara mendalam rangkaian tahapan Pengolahan Citra Digital (APCD) sebelum klasifikasi—meliputi **Image Restoration**, **Image Enhancement**, **Color Space & Morphological Processing**, serta **Image Segmentation**—pada dataset lapangan tidak terkendali (*Potato Leaf Disease Dataset in Uncontrolled Environment*, 7 kelas, rasio *class imbalance* 10,7 : 1).

- **Iterasi 1 (Diagnostik Awal):** `MobileNetV2` (3-seed) dengan prapemrosesan statis (`B0`–`B4`) menunjukkan penurunan Macro-F1 foto asli sebesar −3,95 hingga −6,52 pp akibat *over-enhancement* dan pergeseran warna.
- **Notebook 1 (Eksplorasi 4 Tahap APCD):** Mengevaluasi metrik citra (PSNR, SSIM, pergeseran warna $\Delta_{ab}$, cakupan segmentasi, waktu proses) pada 69 sampel stratifikasi dari split `val` agar split `test` tetap steril.
- **Notebook 2 (Iterasi 2 — Klasifikasi Robust Imbalance):** `ConvNeXt-Tiny` (`256×256`) + **Class-Balanced Focal Loss** ($\beta=0{,}995, \gamma=1{,}5$) + augmentasi geometris + `CosineDecay` menghasilkan lonjakan Macro-F1 foto asli menjadi **0,8734** (akurasi tertinggi **88,05%** pada `P2_adaptive_enhance`), F1 `nematode` naik `0,706 → 0,842`, dan ketahanan 12 gangguan melonjak ke **0,8019** pada `P1_adaptive_restore`.

---

## Struktur Berkas Utama

| Berkas / Folder | Deskripsi |
|---|---|
| `Potato Leaf Disease Dataset in Uncontrolled Environment.zip` | Dataset publik Mendeley Data (DOI: `10.17632/ptz377bwb8.1`, CC BY 4.0, 3.076 citra). |
| `Audit_Dataset_Kentang_Colab.ipynb` | Audit integritas citra, penghapusan duplikat & konflik label, serta pembuatan split anti-leakage (`hasil_audit_kentang.zip`). |
| `Eksplorasi_Preprocessing_APCD_Kentang.ipynb` | **Notebook 1:** Eksplorasi & evaluasi visual/kuantitatif 4 tahapan APCD (output di `hasil_eksplorasi_apcd/`). |
| `Eksperimen_APCD_ConvNeXt_Kentang_Colab.ipynb` | **Notebook 2:** Pelatihan, *ablation* `P0`–`P5`, dan evaluasi 12 gangguan pada Google Colab GPU Tesla T4 (output di `hasil_eksperimen_apcd_convnext.zip`). |

---

## Cara Menjalankan Ulang

### 1. Notebook 1 — Eksplorasi 4 Tahap APCD (Lokal / Colab CPU)
- **Dependensi:** `python >= 3.10`, `numpy`, `pandas`, `opencv-python`, `pillow`, `scipy`, `matplotlib`.
- Pastikan `hasil_audit_kentang.zip` dan `Potato Leaf Disease Dataset in Uncontrolled Environment.zip` berada di folder kerja yang sama, lalu jalankan seluruh sel di `Eksplorasi_Preprocessing_APCD_Kentang.ipynb`.
- Seluruh visualisasi dan tabel CSV akan tersimpan otomatis di `hasil_eksplorasi_apcd/`.

### 2. Notebook 2 — Klasifikasi & Ablation `P0`–`P5` (Google Colab GPU Tesla T4)
- Unggah `hasil_audit_kentang.zip` dan `Potato Leaf Disease Dataset in Uncontrolled Environment.zip` ke Google Drive (`MyDrive/Proyek_APCD_Kentang/`).
- Buka `Eksperimen_APCD_ConvNeXt_Kentang_Colab.ipynb` di Google Colab dengan runtime **GPU (T4)**.
- Atur `METHODS` dan `SEEDS` di Sel 1 (`[17]` untuk 1-seed, atau `[17, 29, 43]` untuk 3-seed). Notebook mendukung *auto-resume* per kombinasi metode dan seed.
