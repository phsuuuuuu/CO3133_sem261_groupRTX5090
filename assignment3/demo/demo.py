"""Short live demo: run M1-M4 on a few KITTI test frames and show the depth maps.

Read-only: it never writes to results/ or checkpoints/, only to demo/outputs/.

  python demo/demo.py                     # 3 frames, full LiDAR
  python demo/demo.py --lidar-keep 0.1    # same frames, keep only 10% of LiDAR points (mini E2)
"""
import argparse, csv, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_and_transform import KittiDepthDataset, Transform
from src.evaluate import load_cfg, load_weights, build_model_from_cfg

CKPTS = {
    "M1 RGB": "checkpoints/m1_batch_8/best.pt",
    "M2 LiDAR": "checkpoints/m2_lidar_base_352x1216_s42/best.pt",
    "M3 Split": "checkpoints/m3_split_batch_8/best.pt",
    "M4 Conf": "checkpoints/m4_conf_bs8_352x1216_s666/best.pt",
}
# one frame per story: fusion beats both sensors / wrong LiDAR at edges / clean easy frame
FRAMES = {
    "mutual support": "2011_09_26_drive_0113_0000000065_image_03.png",
    "LiDAR conflict": "2011_09_30_drive_0016_0000000143_image_03.png",
    "good case": "2011_10_03_drive_0047_0000000641_image_02.png",
}
MAX_DEPTH = 80.0


def load_model(path):
    path = ROOT / path
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = load_cfg(ckpt, path, None)
    cfg["model"]["pretrained"] = False   # weights come from the checkpoint, skip ImageNet download
    model = build_model_from_cfg(cfg).eval()
    load_weights(model, ckpt)
    return model


def masked_rmse(pred, gt):
    m = gt > 0
    return float(np.sqrt(((pred[m] - gt[m]) ** 2).mean()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lidar-keep", type=float, default=1.0, help="fraction of LiDAR points kept (1.0 = all, 0 = none)")
    args = p.parse_args()

    # 3 test frames copied from kitti_samples/test/{rgb,lidar,gt} into demo/data/
    data = KittiDepthDataset(ROOT / "demo/data", ROOT / "demo", "test", Transform())
    out_dir = ROOT / "demo/outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(666)

    # reference per-frame RMSE from our full GPU evaluation (3 rows copied from results/a3_error/per_image.csv)
    ref = {r["name"]: r for r in csv.DictReader(open(ROOT / "demo/data/reference.csv", encoding="utf-8"))}

    print(f"Loading 4 models (CPU) ... LiDAR kept: {args.lidar_keep:.0%}")
    models = {k: load_model(v) for k, v in CKPTS.items()}

    for story, name in FRAMES.items():
        rgb, lid, gt = data.load(name)
        if args.lidar_keep < 1.0:   # drop LiDAR points at random, mask is rebuilt from lid > 0
            lid = lid * (rng.random(lid.shape) < args.lidar_keep)
        s = data.process(rgb, lid, gt)
        x_rgb, x_lid, gt_m = s["rgb"][None], s["lidar"][None], s["gt"][0].numpy()

        preds, rmse, ms = {}, {}, {}
        with torch.inference_mode():
            for k, m in models.items():
                t0 = time.perf_counter()
                preds[k] = m(x_rgb, x_lid)["d"].clamp(0, MAX_DEPTH)[0, 0].numpy()
                ms[k] = (time.perf_counter() - t0) * 1000
                rmse[k] = masked_rmse(preds[k], gt_m)

        print(f"\n[{story}] {name}")
        print(f"  {'model':<9} {'RMSE (m)':>9} {'report':>8} {'CPU ms':>8}")
        for i, k in enumerate(CKPTS, 1):
            r = f"{float(ref[name][f'rmse_m{i}']):.2f}" if name in ref and args.lidar_keep == 1.0 else "-"
            print(f"  {k:<9} {rmse[k]:>9.2f} {r:>8} {ms[k]:>8.0f}")

        # figure: inputs on top, 4 predictions, then M4 error
        lid_m = lid / 256.0
        panels = [("RGB input", rgb / 255.0, None), ("LiDAR input (points)", lid_m, "depth"), ("Ground truth", gt_m, "depth")]
        panels += [(f"{k}  RMSE {rmse[k]:.2f} m", preds[k], "depth") for k in CKPTS]
        err = np.where(gt_m > 0, np.abs(preds["M4 Conf"] - gt_m), np.nan)
        panels.append(("M4 error |pred - GT|", err, "err"))

        fig, axes = plt.subplots(len(panels), 1, figsize=(10, 2.0 * len(panels)))
        for ax, (title, img, kind) in zip(axes, panels):
            if kind is None:
                im = ax.imshow(img)
            elif kind == "depth":
                show = np.where(img > 0, img, np.nan) if "input" in title or "truth" in title else img
                im = ax.imshow(show, cmap="turbo", vmin=0, vmax=MAX_DEPTH)
                fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01).set_label("depth (m)")
            else:
                im = ax.imshow(img, cmap="hot", vmin=0, vmax=5)
                fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01).set_label("abs. error (m)")
            ax.set_title(title, fontsize=10, loc="left")
            ax.axis("off")   # x = image column, y = image row (pixels), not data axes
        fig.suptitle(f"{story} - {name}  (LiDAR kept: {args.lidar_keep:.0%})", fontsize=11)
        fig.tight_layout()
        out = out_dir / f"{story.replace(' ', '_')}_lidar{int(args.lidar_keep * 100)}.png"
        fig.savefig(out, dpi=110)
        plt.close(fig)
        print(f"  saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
