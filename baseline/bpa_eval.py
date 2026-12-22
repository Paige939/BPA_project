"""
Step 3: apply the Blend Pixel Algorithm (BPA) to CartoonGAN outputs and
evaluate with LPIPS (VGG), reproducing Table I of
Choi et al., "Proposing the Blend Pixel Algorithm (BPA) for Enhancing 2D Image
Quality of CartoonGAN", GCCE 2024.

The paper only fixes: threshold = 50, HSV color space, red/green correction,
blending with the input, LPIPS-VGG. Everything else (how the color difference
is measured, the correction values, the blend ratio) is NOT given in the paper,
so they are exposed as arguments here. Report the values you chose.

Usage:
    python bpa_eval.py --orig_dir ./data/orig --cartoon_dir ./data/hayao \
        --out_dir ./data/bpa --thresh 50 --alpha 0.5
    # sweep the blend ratio:
    python bpa_eval.py ... --alpha_sweep 0.3 0.4 0.5 0.6 0.7
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


# ----------------------------------------------------------------------------
# BPA
# ----------------------------------------------------------------------------
def bpa(orig_bgr, cart_bgr, thresh=50.0, alpha=0.5,
        red_s=0.7, green_s=0.4,
        red_hue=(10, 170), green_hue=(35, 85)):
    """
    orig_bgr, cart_bgr: uint8 HxWx3 images of the same size (OpenCV BGR).
    thresh   : per-pixel color difference threshold (paper: 50)
    alpha    : weight of the corrected cartoon image in the final blend
               (1 - alpha goes to the original input). Not given in the paper.
    red_s    : saturation multiplier for red pixels   (fixes "red gets redder")
    green_s  : saturation multiplier for green pixels (fixes "white turns greenish")
    red_hue  : OpenCV hue range (0-179) counted as red: H <= red_hue[0] or H >= red_hue[1]
    green_hue: OpenCV hue range counted as green: green_hue[0] <= H <= green_hue[1]
    Returns (blended_bgr, corrected_bgr, mask)
    """
    o = orig_bgr.astype(np.float32)
    c = cart_bgr.astype(np.float32)

    # 1) color difference between input and CartoonGAN output (Euclidean in RGB)
    diff = np.linalg.norm(o - c, axis=2)
    mask = diff > thresh

    # 2) RGB(BGR) -> HSV, correct red / green hues only where diff > thresh
    hsv = cv2.cvtColor(cart_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s = hsv[..., 0], hsv[..., 1]
    red = mask & ((h <= red_hue[0]) | (h >= red_hue[1]))
    green = mask & (h >= green_hue[0]) & (h <= green_hue[1])
    s[red] *= red_s
    s[green] *= green_s
    hsv[..., 1] = s

    # 3) HSV -> BGR
    corrected = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)

    # 4) blend corrected cartoon with the original input
    blended = cv2.addWeighted(corrected, alpha, orig_bgr, 1.0 - alpha, 0)
    return blended, corrected, mask


# ----------------------------------------------------------------------------
# LPIPS
# ----------------------------------------------------------------------------
class LPIPSMetric:
    def __init__(self, net="vgg", device=None):
        import torch
        import lpips
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = lpips.LPIPS(net=net).to(self.device).eval()

    def to_tensor(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t = self.torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 127.5 - 1.0
        return t.to(self.device)

    def __call__(self, a_bgr, b_bgr):
        with self.torch.no_grad():
            return float(self.model(self.to_tensor(a_bgr), self.to_tensor(b_bgr)))


# ----------------------------------------------------------------------------
def find_cartoon(cartoon_dir, stem):
    """CartoonGAN-Test-Pytorch-Torch saves '<name>_Hayao.jpg'."""
    for cand in [f"{stem}_Hayao.jpg", f"{stem}.jpg", f"{stem}_Hayao.png", f"{stem}.png"]:
        p = cartoon_dir / cand
        if p.exists():
            return p
    return None


def run(args, alpha, metric, save_images):
    orig_dir, cart_dir = Path(args.orig_dir), Path(args.cartoon_dir)
    out_dir = Path(args.out_dir)
    if save_images:
        out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for op in sorted(orig_dir.glob("*.jpg")):
        cp = find_cartoon(cart_dir, op.stem)
        if cp is None:
            print("no cartoon output for", op.name)
            continue
        cart = cv2.imread(str(cp))
        orig = cv2.imread(str(op))
        # CartoonGAN resizes the input (load_size), so match the input to the output size
        orig = cv2.resize(orig, (cart.shape[1], cart.shape[0]), interpolation=cv2.INTER_AREA)

        blended, _, mask = bpa(orig, cart, args.thresh, alpha, args.red_s, args.green_s)
        conv = metric(orig, cart)       # conventional: input vs CartoonGAN
        prop = metric(orig, blended)    # proposed: input vs BPA
        rows.append([op.stem, conv, prop, conv - prop, float(mask.mean())])
        if save_images:
            cv2.imwrite(str(out_dir / f"{op.stem}_BPA.jpg"), blended)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig_dir", required=True)
    ap.add_argument("--cartoon_dir", required=True)
    ap.add_argument("--out_dir", default="./data/bpa")
    ap.add_argument("--thresh", type=float, default=50)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--alpha_sweep", type=float, nargs="*", default=None)
    ap.add_argument("--red_s", type=float, default=0.7)
    ap.add_argument("--green_s", type=float, default=0.4)
    ap.add_argument("--net", default="vgg", help="LPIPS backbone; paper uses VGG")
    ap.add_argument("--csv", default="lpips_results.csv")
    args = ap.parse_args()

    metric = LPIPSMetric(args.net)

    if args.alpha_sweep:
        print("alpha  conventional  proposed  difference")
        for a in args.alpha_sweep:
            rows = run(args, a, metric, save_images=False)
            m = np.array([r[1:4] for r in rows]).mean(0)
            print(f"{a:.2f}   {m[0]:.3f}         {m[1]:.3f}     {m[2]:.3f}")
        return

    rows = run(args, args.alpha, metric, save_images=True)
    with open(args.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "conventional", "proposed", "difference", "masked_ratio"])
        w.writerows(rows)
        m = np.array([r[1:] for r in rows]).mean(0)
        w.writerow(["Average", *m])
    print(f"{len(rows)} images | conventional {m[0]:.3f} | proposed {m[1]:.3f} | "
          f"difference {m[2]:.3f} | pixels over threshold {m[3]*100:.1f}%")
    print("paper (Table I, 12 imgs): conventional 0.458 | proposed 0.258 | difference 0.204")


if __name__ == "__main__":
    main()
