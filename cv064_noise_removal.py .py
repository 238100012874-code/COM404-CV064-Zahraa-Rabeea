# -*- coding: utf-8 -*-
"""
CV-064 | COM404 | Noise removal: Gaussian, median and bilateral filters
=====================================================================
التشغيل:
    pip install opencv-python scikit-image numpy pandas matplotlib
    python cv064_noise_removal.py --data_dir BSR/BSDS500/data/images/test

خطوات الكود (مفيدة لعرض الـ 5 دقائق):
  1) اختيار 20 صورة (jpg/png) عشوائيًا لكن ثابتًا بسبب الـ seed.
  2) إضافة ضجيجين: Gaussian و Salt-and-pepper (قيمتهما قابلة للتعديل من سطر الأوامر).
  3) تطبيق 3 فلاتر × 3 إعدادات = 9 تجارب لكل (صورة، نوع ضجيج).
  4) حساب PSNR و SSIM وزمن التنفيذ بالـ ms.
  5) حفظ الجداول والرسوم والصور المقربة للحواف داخل results/ (حجم صغير).
"""

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # حفظ الرسوم بدون الحاجة لشاشة
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

# ----------------------------------------------------------------------
# 1) الإعدادات: 3 إعدادات (خفيف / متوسط / قوي) لكل فلتر
# ----------------------------------------------------------------------
FILTER_CONFIGS = {
    "Gaussian": [  # ksize فردي + sigma
        {"name": "k3_s0.8", "ksize": 3, "sigma": 0.8},
        {"name": "k5_s1.2", "ksize": 5, "sigma": 1.2},
        {"name": "k7_s2.0", "ksize": 7, "sigma": 2.0},
    ],
    "Median": [    # ksize فردي
        {"name": "k3", "ksize": 3},
        {"name": "k5", "ksize": 5},
        {"name": "k7", "ksize": 7},
    ],
    "Bilateral": [  # d = قطر الجوار، sigma_color = حساسية فرق الشدة، sigma_space = البعد المكاني
        {"name": "d5_c25_s25", "d": 5, "sigma_color": 25, "sigma_space": 25},
        {"name": "d9_c50_s50", "d": 9, "sigma_color": 50, "sigma_space": 50},
        {"name": "d9_c75_s75", "d": 9, "sigma_color": 75, "sigma_space": 75},
    ],
}
NOISE_NAMES = ["gaussian", "saltpepper"]
IMG_EXTS = {".jpg", ".jpeg", ".png"}
MAX_RESULTS_MB = 50  # حد الحجم المسموح لمجلد results/


# ----------------------------------------------------------------------
# 2) تثبيت الـ seed لإعادة الإنتاج (نفس النتائج في كل تشغيل)
# ----------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    cv2.setRNGSeed(seed)


# ----------------------------------------------------------------------
# 3) اختيار الصور وقراءتها (تدرّج رمادي لتبسيط المقارنة وحساب SSIM)
# ----------------------------------------------------------------------
def pick_images(data_dir, n, seed):
    d = Path(data_dir)
    if not d.is_dir():
        raise FileNotFoundError(f"المجلد غير موجود: {d}")
    files = sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS)  # sorted = ترتيب ثابت
    if len(files) < n:
        raise FileNotFoundError(
            f"وجدت {len(files)} صورة فقط في {d}، والمطلوب {n}. تأكد من مسار مجلد test.")
    return sorted(random.Random(seed).sample(files, n))


def load_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"تعذّر قراءة الصورة: {path}")
    return img


# ----------------------------------------------------------------------
# 4) إضافة الضجيج (لكل صورة مولّد rng خاص مبني على الـ seed)
# ----------------------------------------------------------------------
def add_gaussian_noise(img, sigma, rng):
    """Gaussian: نضيف قيمة عشوائية ~N(0, sigma) لكل بكسل (على مقياس 0-255)."""
    noisy = img.astype(np.float64) + rng.normal(0, sigma, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_salt_pepper(img, amount, rng):
    """Salt-and-pepper: نسبة amount من البكسلات تصبح 0 (فلفل) أو 255 (ملح)."""
    out = img.copy()
    r = rng.random(img.shape)
    out[r < amount / 2] = 0
    out[r > 1 - amount / 2] = 255
    return out


# ----------------------------------------------------------------------
# 5) تطبيق الفلاتر وقياس الزمن (متوسط عدة تكرارات بالـ ms)
# ----------------------------------------------------------------------
def apply_filter(img, fname, cfg):
    if fname == "Gaussian":
        return cv2.GaussianBlur(img, (cfg["ksize"], cfg["ksize"]), cfg["sigma"])
    if fname == "Median":
        return cv2.medianBlur(img, cfg["ksize"])
    if fname == "Bilateral":
        return cv2.bilateralFilter(img, cfg["d"], cfg["sigma_color"], cfg["sigma_space"])
    raise ValueError(f"فلتر غير معروف: {fname}")


def timed_filter(img, fname, cfg, repeats=5):
    out = apply_filter(img, fname, cfg)  # تسخين (warm-up) غير محسوب
    t0 = time.perf_counter()
    for _ in range(repeats):
        out = apply_filter(img, fname, cfg)
    return out, (time.perf_counter() - t0) / repeats * 1000.0


# ----------------------------------------------------------------------
# 6) الصور المقربة للحواف: نختار النافذة الأعلى طاقة حواف (Sobel)
# ----------------------------------------------------------------------
def find_edge_patch(img, size):
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    ii = cv2.integral(cv2.magnitude(gx, gy))  # مجموع سريع لأي نافذة
    win = ii[size:, size:] - ii[:-size, size:] - ii[size:, :-size] + ii[:-size, :-size]
    y, x = np.unravel_index(np.argmax(win), win.shape)
    return int(y), int(x)


def save_closeup(clean, noisy, outputs, noise_name, stem, out_dir, size=64):
    size = min(size, *clean.shape)
    y, x = find_edge_patch(clean, size)
    crop = lambda a: a[y:y + size, x:x + size]
    show = dict(cmap="gray", vmin=0, vmax=255, interpolation="nearest")  # تكبير بدون تنعيم

    fig, axes = plt.subplots(4, 3, figsize=(8, 10.5))
    for ax in axes.ravel():
        ax.axis("off")
    axes[0, 0].imshow(crop(clean), **show); axes[0, 0].set_title("Clean")
    axes[0, 1].imshow(crop(noisy), **show); axes[0, 1].set_title(f"Noisy ({noise_name})")
    for r, fname in enumerate(FILTER_CONFIGS, start=1):
        for c, cfg in enumerate(FILTER_CONFIGS[fname]):
            axes[r, c].imshow(crop(outputs[(fname, cfg["name"])]), **show)
            axes[r, c].set_title(f"{fname}\n{cfg['name']}", fontsize=9)
    fig.suptitle(f"{stem} - {noise_name} - edge close-up ({size}x{size})")
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}_{noise_name}_closeup.png", dpi=90)  # dpi منخفض = حجم صغير
    plt.close(fig)


# ----------------------------------------------------------------------
# 7) رسوم الملخص (متوسط ± انحراف معياري)
# ----------------------------------------------------------------------
def save_summary_plots(summary, out_dir):
    for metric in ["PSNR", "SSIM"]:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for ax, noise in zip(axes, NOISE_NAMES):
            sub = summary[summary["noise"] == noise]
            ax.bar(range(len(sub)), sub[f"{metric}_mean"], yerr=sub[f"{metric}_std"], capsize=2)
            ax.set_xticks(range(len(sub)))
            ax.set_xticklabels(sub["filter"] + "\n" + sub["params"], rotation=90, fontsize=7)
            ax.set_title(f"{metric} - {noise}")
            ax.set_ylabel(metric + (" (dB)" if metric == "PSNR" else ""))
        fig.tight_layout()
        fig.savefig(out_dir / f"summary_{metric.lower()}.png", dpi=100)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    for ax, noise in zip(axes, NOISE_NAMES):
        sub = summary[summary["noise"] == noise]
        ax.bar(range(len(sub)), sub["time_ms_mean"])
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels(sub["filter"] + "\n" + sub["params"], rotation=90, fontsize=7)
        ax.set_title(f"Runtime (ms) - {noise}")
    fig.tight_layout()
    fig.savefig(out_dir / "summary_runtime.png", dpi=100)
    plt.close(fig)


def folder_size_mb(path):
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e6


# ----------------------------------------------------------------------
# 8) البرنامج الرئيسي
# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="CV-064 noise removal experiment")
    ap.add_argument("--data_dir", required=True, help="مجلد صور BSDS500 test (jpg أو png)")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--n_images", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gauss_sigma", type=float, default=25.0, help="شدة ضجيج Gaussian (0-255)")
    ap.add_argument("--sp_amount", type=float, default=0.05, help="نسبة ضجيج Salt-and-pepper (0-1)")
    ap.add_argument("--closeup_n", type=int, default=5, help="عدد الصور التي تُحفظ لها Close-ups")
    ap.add_argument("--save_noisy", action="store_true", help="حفظ الصور المشوشة (اختياري، يزيد الحجم)")
    args = ap.parse_args()

    if not 0 < args.sp_amount < 1:
        ap.error("--sp_amount يجب أن يكون بين 0 و 1")
    if args.gauss_sigma <= 0:
        ap.error("--gauss_sigma يجب أن يكون موجبًا")

    set_seed(args.seed)
    out = Path(args.out_dir)
    (out / "closeups").mkdir(parents=True, exist_ok=True)
    if args.save_noisy:
        (out / "noisy_images").mkdir(exist_ok=True)

    paths = pick_images(args.data_dir, args.n_images, args.seed)
    pd.DataFrame({"image": [p.name for p in paths]}).to_csv(out / "selected_images.csv", index=False)
    with open(out / "config.json", "w", encoding="utf-8") as f:  # لتوثيق إعدادات التجربة
        json.dump({**vars(args), "filters": FILTER_CONFIGS}, f, indent=2, ensure_ascii=False)

    noise_makers = {
        "gaussian": lambda im, rng: add_gaussian_noise(im, args.gauss_sigma, rng),
        "saltpepper": lambda im, rng: add_salt_pepper(im, args.sp_amount, rng),
    }

    rows = []
    for i, p in enumerate(paths):
        clean = load_gray(p)
        for j, noise_name in enumerate(NOISE_NAMES):
            rng = np.random.default_rng([args.seed, i, j])  # ثابت لكل (صورة، نوع ضجيج)
            noisy = noise_makers[noise_name](clean, rng)
            if args.save_noisy:
                cv2.imwrite(str(out / "noisy_images" / f"{p.stem}_{noise_name}.png"), noisy)

            # مرجع: جودة الصورة المشوشة قبل أي فلترة
            rows.append(dict(image=p.stem, noise=noise_name, filter="None (noisy)", params="-",
                             PSNR=psnr(clean, noisy, data_range=255),
                             SSIM=ssim(clean, noisy, data_range=255), time_ms=0.0))

            outputs = {}
            for fname, cfgs in FILTER_CONFIGS.items():
                for cfg in cfgs:
                    filtered, ms = timed_filter(noisy, fname, cfg)
                    outputs[(fname, cfg["name"])] = filtered
                    rows.append(dict(image=p.stem, noise=noise_name, filter=fname, params=cfg["name"],
                                     PSNR=psnr(clean, filtered, data_range=255),
                                     SSIM=ssim(clean, filtered, data_range=255), time_ms=ms))
            if i < args.closeup_n:
                save_closeup(clean, noisy, outputs, noise_name, p.stem, out / "closeups")
        print(f"[{i + 1}/{len(paths)}] {p.name} done")

    df = pd.DataFrame(rows)
    df.to_csv(out / "metrics_per_image.csv", index=False)

    summary = (df.groupby(["noise", "filter", "params"], sort=False)
                 .agg(PSNR_mean=("PSNR", "mean"), PSNR_std=("PSNR", "std"),
                      SSIM_mean=("SSIM", "mean"), SSIM_std=("SSIM", "std"),
                      time_ms_mean=("time_ms", "mean"))
                 .reset_index())
    summary.to_csv(out / "summary.csv", index=False)
    save_summary_plots(summary[summary["filter"] != "None (noisy)"], out)

    best = (summary[summary["filter"] != "None (noisy)"]
            .sort_values("PSNR_mean", ascending=False).groupby("noise").head(1))
    print("\nأفضل إعداد (حسب PSNR):")
    print(best.to_string(index=False))

    size_mb = folder_size_mb(out)
    print(f"\nحجم مجلد النتائج: {size_mb:.1f} MB -> {out.resolve()}")
    if size_mb > MAX_RESULTS_MB:
        print(f"تحذير: الحجم أكبر من {MAX_RESULTS_MB} MB، قلّل --closeup_n ولا تستخدم --save_noisy.")


if __name__ == "__main__":
    main()
