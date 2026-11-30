"""Pengujian awal untuk laporan. Jalankan dari folder proyek:

    python tests/evaluasi_awal.py <folder_foto> [folder_hasil]

Catatan: uji ketahanan mengukur KONSISTENSI terhadap hasil citra asli pada alur yang sama
(tanpa atau dengan CLAHE), bukan akurasi terhadap pengukuran manual. Akurasi baru bisa dihitung bila tersedia sudut acuan dari penilai.
"""
import itertools
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.angle_calculator import hitung_semua_sudut, hitung_sudut
from core.pose_detector import PoseDetector, pilih_sisi, validasi_pose
from core.rula_evaluator import TABEL_A, TABEL_B, TABEL_C, evaluasi
from utils.image_processor import tingkatkan_kontras

SUDUT = ["leher", "punggung", "lengan_atas", "lengan_bawah"]
SEEDS = [0, 1, 2, 3, 4]
# MAE sudut MediaPipe terhadap penilai ahli pada foto samping (Senorit & Jongkol, 2026, Tabel 7)
MAE_LITERATUR = {"leher": 2.37, "punggung": 1.45, "lengan_atas": 1.42, "lengan_bawah": 0.90}


def uji_fungsi_sudut(n=2000):
    """Bandingkan hitung_sudut dengan sudut yang sudah diketahui dari konstruksi titiknya."""
    baris = []
    for seed in SEEDS:
        r = np.random.default_rng(seed)
        acuan, galat = r.uniform(0, 180, n), []
        for s in acuan:
            b, arah = r.uniform(0, 1000, 2), r.uniform(0, 2 * np.pi)
            titik = [b + r.uniform(10, 500) * np.array([np.cos(x), np.sin(x)])
                     for x in (arah, arah + np.radians(s))]
            galat.append(abs(hitung_sudut(titik[0], b, titik[1]) - s))
        baris.append({"seed": seed, "mae": np.mean(galat), "galat_maks": np.max(galat)})
    return pd.DataFrame(baris)


def uji_jangkauan_skor():
    """Semua kombinasi skor bagian yang bisa dihasilkan aplikasi (4 x 2 x 3 x 4 = 96)."""
    baris = []
    for la, lb, lh, pg in itertools.product(range(4), range(2), range(3), range(4)):
        a, b = TABEL_A[la][lb], TABEL_B[lh][pg]
        # dengan skor otot +1 (postur statis > 10 menit) pada kedua grup
        baris.append({"skor": TABEL_C[a - 1][b - 1], "skor_dengan_otot": TABEL_C[a][b]})
    return pd.DataFrame(baris)


def analisis(detektor, img, clahe=False):
    """Alur yang sama dengan app.py. Kunci "hasil" hanya ada bila status-nya "ok"."""
    if clahe:
        img = tingkatkan_kontras(img)
    h, w = img.shape[:2]
    lm = detektor.detect(img)
    if lm is None:
        return {"status": "tidak terdeteksi"}
    sisi, titik, vis = pilih_sisi(lm, w, h)
    if validasi_pose(lm, w, h, sisi):
        return {"status": "ditolak validasi"}
    sudut = hitung_semua_sudut(titik)
    return {"status": "ok", "sisi": sisi, "vis_min": vis, **sudut, "hasil": evaluasi(sudut)}


def putar(img, derajat):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), derajat, 1)
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)


def derau(img, sigma, seed):
    n = np.random.default_rng(seed).normal(0, sigma, img.shape)
    return np.clip(img + n, 0, 255).astype(np.uint8)


def kompres(img, kualitas):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, kualitas])[1], cv2.IMREAD_COLOR)


def gangguan(img):
    """(nama gangguan, citra) untuk satu citra asli."""
    for f in (0.5, 0.25):
        yield f"Pencahayaan {f:.0%}", (img * f).astype(np.uint8)
    for s in (15, 30):
        for seed in SEEDS:
            yield f"Derau Gaussian sigma {s}", derau(img, s, seed)
    for s in (1.5, 3.0):
        yield f"Blur Gaussian sigma {s}", cv2.GaussianBlur(img, (0, 0), s)
    for q in (30, 10):
        yield f"Kompresi JPEG kualitas {q}", kompres(img, q)
    yield "Resolusi 50%", cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    yield "Cermin horizontal", cv2.flip(img, 1)
    for d in (5, 10):
        for tanda in (1, -1):
            yield f"Kamera miring {d} derajat", putar(img, tanda * d)


def uji_citra(folder):
    detektor = PoseDetector()
    dasar, baris = [], []
    berkas = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    for p in berkas:
        img = cv2.imread(str(p))
        # tiap alur dibandingkan dengan hasil citra aslinya sendiri agar perbandingan CLAHE adil
        per_alur = {clahe: analisis(detektor, img, clahe) for clahe in (False, True)}
        gagal = [a["status"] for a in per_alur.values() if a["status"] != "ok"]
        if gagal:
            print(f"Dilewati ({gagal[0]}):", p.name)
            continue
        acuan = per_alur[False]
        waktu = []
        for _ in range(30):
            t0 = time.perf_counter()
            analisis(detektor, img)
            waktu.append(time.perf_counter() - t0)
        hasil = acuan["hasil"]
        dasar.append({
            "citra": p.name, "ukuran": f"{img.shape[1]}x{img.shape[0]}", "sisi": acuan["sisi"],
            "visibility_min": acuan["vis_min"], **{s: acuan[s] for s in SUDUT},
            "grup_a": hasil["grup_a"], "grup_b": hasil["grup_b"], "skor_akhir": hasil["skor_akhir"],
            "kategori": hasil["kategori"], "waktu_ms": np.mean(waktu) * 1000, "waktu_sd_ms": np.std(waktu, ddof=1) * 1000,
        })
        varian = enumerate([("Tanpa gangguan", img), *gangguan(img)])
        for (no, (nama, g)), clahe in itertools.product(varian, (False, True)):
            h, asli = analisis(detektor, g, clahe), per_alur[clahe]
            b = {"citra": p.name, "varian": no, "gangguan": nama, "clahe": clahe, "status": h["status"]}
            if h["status"] == "ok":
                b["skor_akhir"] = h["hasil"]["skor_akhir"]
                b.update({s: h[s] for s in SUDUT})
                b.update({f"d_{s}": abs(h[s] - asli[s]) for s in SUDUT})
                b["skor_sama"] = h["hasil"]["skor_akhir"] == asli["hasil"]["skor_akhir"]
                b["kategori_sama"] = h["hasil"]["kategori"] == asli["hasil"]["kategori"]
            baris.append(b)
    return pd.DataFrame(dasar), pd.DataFrame(baris)


def ringkas_ketahanan(df):
    df = df.copy()
    df["selisih"] = df[[f"d_{s}" for s in SUDUT]].mean(axis=1)
    # citra yang gagal diproses dihitung sebagai kategori tidak sama
    df["kategori_sama"] = df["kategori_sama"].eq(True)
    df["skor_sama"] = df["skor_sama"].eq(True)
    return df.groupby(["gangguan", "clahe"], sort=False).agg(
        n=("status", "size"), berhasil=("status", lambda x: x.eq("ok").mean()),
        tak_terdeteksi=("status", lambda x: x.eq("tidak terdeteksi").sum()),
        ditolak=("status", lambda x: x.eq("ditolak validasi").sum()), selisih=("selisih", "mean"),
        **{f"d_{s}": (f"d_{s}", "mean") for s in SUDUT},
        skor_sama=("skor_sama", "mean"), kategori_sama=("kategori_sama", "mean"),
    ).reset_index()


def ringkas_berpasangan(df):
    """Bandingkan kedua alur hanya pada varian yang berhasil diproses oleh keduanya."""
    df = df[df["gangguan"] != "Tanpa gangguan"].copy()
    df["selisih"] = df[[f"d_{s}" for s in SUDUT]].mean(axis=1)
    df = df[df.groupby(["citra", "varian"])["status"].transform(lambda x: x.eq("ok").all())]
    baris = []
    for data, d in (("semua", df), ("tanpa derau", df[~df["gangguan"].str.contains("Derau")])):
        lebar = d.pivot(index=["citra", "varian"], columns="clahe", values="selisih")
        for clahe, x in d.groupby("clahe"):
            baris.append({
                "data": data, "clahe": clahe, "n": len(x), "selisih_rata": x["selisih"].mean(),
                "selisih_median": x["selisih"].median(), "skor_sama": x["skor_sama"].eq(True).sum(),
                "kategori_sama": x["kategori_sama"].eq(True).sum(),
                "selisih_lebih_kecil": (lebar[clahe] < lebar[not clahe]).sum(),
            })
    return pd.DataFrame(baris)


def uji_propagasi_galat(mae, n=10000):
    """Simulasi: bila tiap sudut punya galat sebesar mae, seberapa sering skor/kategori tetap sama?"""
    rentang = {"leher": (0, 45), "punggung": (0, 70), "lengan_atas": (0, 100), "lengan_bawah": (40, 130)}
    baris = []
    for seed in SEEDS:
        r = np.random.default_rng(seed)
        benar = {s: r.uniform(*rentang[s], n) for s in SUDUT}
        # galat Gaussian: MAE = sigma * sqrt(2/pi)
        ukur = {s: np.abs(benar[s] + r.normal(0, mae[s] * np.sqrt(np.pi / 2), n)) for s in SUDUT}
        a = [evaluasi({s: benar[s][i] for s in SUDUT}) for i in range(n)]
        b = [evaluasi({s: ukur[s][i] for s in SUDUT}) for i in range(n)]
        baris.append({
            "seed": seed,
            **{f"skor_{s}": np.mean([x["skor"][s] == y["skor"][s] for x, y in zip(a, b)]) for s in SUDUT},
            "skor_akhir": np.mean([x["skor_akhir"] == y["skor_akhir"] for x, y in zip(a, b)]),
            "kategori": np.mean([x["kategori"] == y["kategori"] for x, y in zip(a, b)]),
        })
    return pd.DataFrame(baris)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    keluaran = Path(sys.argv[2] if len(sys.argv) > 2 else "hasil_uji")
    keluaran.mkdir(parents=True, exist_ok=True)
    dasar, rinci = uji_citra(sys.argv[1])
    if dasar.empty:
        sys.exit("Tidak ada foto yang bisa dianalisis di folder itu.")
    tanpa_clahe = rinci[~rinci["clahe"] & (rinci["gangguan"] != "Tanpa gangguan")]
    mae_uji = {s: tanpa_clahe[f"d_{s}"].mean() for s in SUDUT}
    tabel = {
        "1_fungsi_sudut": uji_fungsi_sudut(),
        "2_jangkauan_skor": uji_jangkauan_skor(),
        "3_hasil_citra": dasar,
        "4_ketahanan_rinci": rinci,
        "4_ketahanan_ringkas": ringkas_ketahanan(rinci),
        "4_ketahanan_berpasangan": ringkas_berpasangan(rinci),
        "5a_galat_literatur": uji_propagasi_galat(MAE_LITERATUR),
        "5b_galat_uji_ketahanan": uji_propagasi_galat(mae_uji),
    }
    pd.set_option("display.width", 220, "display.max_columns", 30)
    for nama, df in tabel.items():
        df.to_csv(keluaran / f"{nama}.csv", index=False)
        if nama == "2_jangkauan_skor":
            print("\n##", nama, "| kombinasi:", len(df))
            print(pd.DataFrame({k: df[k].value_counts().sort_index() for k in df}).fillna(0).astype(int))
        elif nama != "4_ketahanan_rinci":
            print("\n##", nama)
            print(df.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
