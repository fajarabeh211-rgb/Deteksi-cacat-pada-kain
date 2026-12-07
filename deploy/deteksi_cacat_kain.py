"""
Deteksi Cacat Permukaan Kain Tenun (versi 2)
Teknik Image Enhancement:
  1. Contrast Stretching    (Point Operation)
  2. FFT Highpass Filtering (Transform Operation)
     - highpass: membuang frekuensi rendah (pencahayaan / bayangan)
     - notch   : membuang puncak frekuensi pola anyaman yang berulang,
                 sehingga yang tersisa hanya anomali (cacat)

Pemakaian:
  pip install opencv-python numpy matplotlib
  python deteksi_cacat_kain.py carpet/test/cut --out hasil/cut
Opsi: --d0 (cutoff highpass), --sigma (jendela lokal), --thr (ambang z-score atas)
"""
import argparse
import csv
import glob
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAD = 128      # padding refleksi agar tidak ada artefak tepi pada FFT
BORDER = 30    # abaikan tepi citra saat menghitung skor


# ---------------------------------------------------------------- 1. POINT OPERATION
def contrast_stretching(gray, low=1, high=99):
    """Linear contrast stretching dengan persentil agar tahan outlier."""
    a, b = np.percentile(gray, [low, high])
    out = np.clip((gray - a) / max(b - a, 1e-6), 0, 1) * 255.0
    return out.astype(np.float32)


# ---------------------------------------------------------------- 2. TRANSFORM OPERATION
def fft_highpass_notch(gray, d0=8, k=1.5, rad=3):
    """
    FFT highpass + notch pola anyaman.
    d0  : radius frekuensi rendah yang dibuang (highpass)
    k   : sensitivitas deteksi puncak periodik di spektrum (log-magnitude)
    rad : radius notch di sekitar tiap puncak
    """
    p = cv2.copyMakeBorder(gray - gray.mean(), PAD, PAD, PAD, PAD, cv2.BORDER_REFLECT)
    h, w = p.shape
    F = np.fft.fftshift(np.fft.fft2(p))
    L = np.log1p(np.abs(F)).astype(np.float32)

    peaks = ((L - cv2.GaussianBlur(L, (0, 0), 6)) > k).astype(np.uint8)  # puncak anyaman
    y, x = np.ogrid[:h, :w]
    D = np.sqrt((y - h / 2) ** 2 + (x - w / 2) ** 2)
    peaks[D < d0] = 1                                                    # highpass
    peaks = cv2.dilate(peaks, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1)))
    H = cv2.GaussianBlur(1.0 - peaks.astype(np.float32), (0, 0), 1.5)

    out = np.real(np.fft.ifft2(np.fft.ifftshift(F * H)))[PAD:-PAD, PAD:-PAD]
    crop = lambda a: a[PAD:-PAD, PAD:-PAD]
    return out, np.log1p(np.abs(F * H)), L


# ---------------------------------------------------------------- Deteksi (pasca-enhancement)
def _robust_z(a, sigma):
    e = cv2.GaussianBlur(a, (0, 0), sigma)
    med = np.median(e)
    mad = np.median(np.abs(e - med)) * 1.4826 + 1e-6
    z = np.abs(e - med) / mad
    z[:BORDER, :] = z[-BORDER:, :] = 0
    z[:, :BORDER] = z[:, -BORDER:] = 0
    return z


def anomaly_map(stretched, filtered, sigma):
    """Gabungan: anomali energi tekstur (hasil FFT) + anomali intensitas (hasil stretching)."""
    z_tex = np.maximum(_robust_z(np.abs(filtered), sigma), _robust_z(filtered ** 2, sigma))
    z_int = _robust_z(stretched, sigma)
    return np.maximum(z_tex, z_int)


def segment(z, hi, lo, min_area=1500):
    """Hysteresis threshold: wilayah 'lo' dipertahankan jika memuat titik > 'hi'."""
    low = (z > lo).astype(np.uint8)
    low = cv2.morphologyEx(low, cv2.MORPH_CLOSE,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(low)
    cand = [i for i in range(1, n)
            if st[i, cv2.CC_STAT_AREA] >= min_area and z[lab == i].max() > hi]
    if cand:  # buang wilayah kecil yang jauh lebih kecil dari wilayah terbesar (noise)
        biggest = max(st[i, cv2.CC_STAT_AREA] for i in cand)
        cand = [i for i in cand if st[i, cv2.CC_STAT_AREA] >= 0.2 * biggest]
    mask = np.zeros_like(low)
    for i in cand:
        mask[lab == i] = 255
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return mask, cnts


# ---------------------------------------------------------------- Pipeline
def process(path, d0=8, sigma=14, thr=5.1):
    bgr = cv2.imread(path)
    if bgr is None:
        raise FileNotFoundError(path)
    return process_image(bgr, d0, sigma, thr)


def process_image(bgr, d0=8, sigma=14, thr=5.1):
    """Pipeline utama pada citra BGR (dipakai juga oleh aplikasi web)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

    stretched = contrast_stretching(gray)
    filtered, spec_f, spec = fft_highpass_notch(stretched, d0=d0)
    z = anomaly_map(stretched, filtered, sigma)
    mask, cnts = segment(z, hi=thr, lo=0.7 * thr)

    overlay = bgr.copy()
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 4)

    return dict(bgr=bgr, gray=gray, stretched=stretched, hp=filtered,
                spectrum=spec, spectrum_hp=spec_f, z=z, mask=mask, overlay=overlay,
                score=float(z.max()), n_regions=len(cnts),
                label="DEFECT" if len(cnts) > 0 else "GOOD")


def save_figure(res, name, out_dir):
    fig, ax = plt.subplots(2, 4, figsize=(18, 9))
    items = [
        ("1. Citra asli (grayscale)", res["gray"], "gray"),
        ("2. Contrast Stretching", res["stretched"], "gray"),
        ("3. Spektrum FFT", res["spectrum"], "gray"),
        ("4. Spektrum setelah Highpass + Notch", res["spectrum_hp"], "gray"),
        ("5. Hasil filter (inverse FFT)", np.abs(res["hp"]), "gray"),
        ("6. Peta anomali (z-score)", res["z"], "jet"),
        ("7. Mask hasil threshold", res["mask"], "gray"),
        (f"8. Hasil: {res['label']} (skor {res['score']:.1f})",
         cv2.cvtColor(res["overlay"], cv2.COLOR_BGR2RGB), None),
    ]
    for a, (title, img, cmap) in zip(ax.ravel(), items):
        a.imshow(img, cmap=cmap)
        a.set_title(title, fontsize=11)
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{name}_hasil.png"), dpi=110)
    plt.close(fig)


def collect(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            for ext in ("png", "jpg", "jpeg", "bmp"):
                files += glob.glob(os.path.join(p, f"*.{ext}"))
        else:
            files.append(p)
    return sorted(files)


def main():
    ap = argparse.ArgumentParser(description="Deteksi cacat kain: Contrast Stretching + FFT Highpass")
    ap.add_argument("inputs", nargs="+", help="file gambar atau folder")
    ap.add_argument("--out", default="hasil", help="folder output")
    ap.add_argument("--d0", type=float, default=8, help="radius highpass (frekuensi rendah dibuang)")
    ap.add_argument("--sigma", type=float, default=14, help="sigma jendela lokal")
    ap.add_argument("--thr", type=float, default=5.1, help="ambang atas robust z-score")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rows = []
    for f in collect(args.inputs):
        name = os.path.splitext(os.path.basename(f))[0]
        res = process(f, args.d0, args.sigma, args.thr)
        save_figure(res, name, args.out)
        cv2.imwrite(os.path.join(args.out, f"{name}_deteksi.png"), res["overlay"])
        rows.append([name, res["label"], round(res["score"], 2), res["n_regions"]])
        print(f"{name:20s} {res['label']:7s} skor={res['score']:.2f} wilayah={res['n_regions']}")

    with open(os.path.join(args.out, "ringkasan.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "prediksi", "skor_max_z", "jumlah_wilayah"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
