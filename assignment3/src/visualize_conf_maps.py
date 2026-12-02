"""Generate M4 confidence weight visualizations (w1, w2) and full test-set weight statistics."""
import csv
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from src.data_and_transform import KittiDepthDataset, Transform, MAX_DEPTH
from src.evaluate import build_model_from_cfg, load_cfg, load_weights


def _load_m4(ckpt_path, device):
    p = Path(ckpt_path)
    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    cfg = load_cfg(ckpt, p, None)
    model = build_model_from_cfg(cfg).to(device).eval()
    load_weights(model, ckpt)
    return model, cfg


@torch.inference_mode()
def compute_conf_stats(model, data_root, device, use_amp=True):
    """Aggregate mean w1 (color-dom) and w2 (depth-dom) across all 1,000 test images."""
    ds = KittiDepthDataset(data_root / "test", data_root, "test", Transform(), batch_size=8, seed=666)
    names = ds.names
    acc = {k: [0.0, 0] for k in (
        "all_pixels", "valid_gt", "lidar_present", "no_lidar_gt",
        "support_px", "conflict_px", "range_0_20", "range_20_40", "range_40_80",
        "camera_image_02", "camera_image_03",
    )}

    def add(key, w1_t, mask):
        n = int(mask.sum().item())
        if n > 0:
            acc[key][0] += float(w1_t[mask].double().sum().item())
            acc[key][1] += n

    idx = 0
    for b in ds.get_batch():
        bs = b["rgb"].size(0)
        batch_names = names[idx:idx + bs]
        idx += bs
        rgb = b["rgb"].to(device, non_blocking=True)
        lidar = b["lidar"].to(device, non_blocking=True)
        gt = b["gt"].to(device, non_blocking=True)
        with torch.amp.autocast(device.type, enabled=use_amp):
            out = model(rgb, lidar)
        w = torch.softmax(torch.cat([out["c1"], out["c2"]], dim=1).float(), dim=1)
        w1 = w[:, 0:1]

        gt_valid = gt > 0
        lid_valid = lidar[:, 1:2] > 0
        lid_depth = lidar[:, 0:1] * MAX_DEPTH
        both = gt_valid & lid_valid
        conflict = both & ((lid_depth - gt).abs() > 1.0)
        support = both & (~conflict)

        add("all_pixels", w1, torch.ones_like(gt_valid))
        add("valid_gt", w1, gt_valid)
        add("lidar_present", w1, lid_valid)
        add("no_lidar_gt", w1, gt_valid & (~lid_valid))
        add("support_px", w1, support)
        add("conflict_px", w1, conflict)
        add("range_0_20", w1, gt_valid & (gt < 20.0))
        add("range_20_40", w1, gt_valid & (gt >= 20.0) & (gt < 40.0))
        add("range_40_80", w1, gt_valid & (gt >= 40.0) & (gt <= MAX_DEPTH))

        for i, name in enumerate(batch_names):
            cam_key = "camera_image_02" if "image_02" in name else "camera_image_03"
            add(cam_key, w1[i:i + 1], gt_valid[i:i + 1])

    stats = {}
    for k, (s_w1, n) in acc.items():
        m_w1 = s_w1 / max(n, 1)
        stats[k] = {"n_pixels": n, "mean_w1_color": m_w1, "mean_w2_depth": 1.0 - m_w1}
    return stats


def _pick_examples(per_image_csv, taxonomy_json):
    rows = {}
    with Path(per_image_csv).open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[r["name"]] = r
    tax = json.loads(Path(taxonomy_json).read_text(encoding="utf-8"))

    # Top 2 true mutual-support images (largest margin where M4 beats BOTH M1 and M2)
    by_mutual = sorted(
        rows.values(),
        key=lambda r: min(float(r["rmse_m1"]), float(r["rmse_m2"])) - float(r["rmse_m4"]),
        reverse=True,
    )
    picks = [
        ("Mutual support #1", by_mutual[0]["name"], by_mutual[0]),
        ("Mutual support #2", by_mutual[1]["name"], by_mutual[1]),
    ]
    conf_img = tax["qualitative"]["conflict"]["images"][0]
    hard_img = tax["qualitative"]["hard"]["images"][0]
    picks.append(("Top conflict", conf_img, rows[conf_img]))
    picks.append(("Hard (far / no-LiDAR)", hard_img, rows[hard_img]))
    return picks


@torch.inference_mode()
def plot_conf_maps(model, data_root, picks, device, png_paths, jpg_path=None):
    tf = Transform()
    test_dir = data_root / "test"

    depth_cmap = plt.cm.turbo.copy()
    depth_cmap.set_bad("black")

    fig, axes = plt.subplots(len(picks), 8, figsize=(24, 7.8))
    col_titles = [
        "RGB",
        "Sparse LiDAR (3×3 vis)",
        "D1: Color-dom (m)",
        "D2: Depth-dom (m)",
        "w1: Color weight (0–0.25)",
        "w2: Depth weight (0–1.0)",
        "Fused D = w1·D1 + w2·D2",
        "|D - GT| (m)",
    ]

    for row_i, (tag, name, info) in enumerate(picks):
        rgb_raw = np.asarray(Image.open(test_dir / "rgb" / name).convert("RGB"), dtype=np.float32)
        lid_raw = np.asarray(Image.open(test_dir / "lidar" / name), dtype=np.float32) / 256.0
        gt_raw = np.asarray(Image.open(test_dir / "gt" / name), dtype=np.float32) / 256.0

        sample = tf(rgb_raw.transpose(2, 0, 1) / 255.0, lid_raw, gt_raw)
        rgb_t = sample["rgb"].unsqueeze(0).to(device)
        lid_t = sample["lidar"].unsqueeze(0).to(device)
        out = model(rgb_t, lid_t)
        d1 = out["d1"][0, 0].clamp(0, MAX_DEPTH).cpu().numpy()
        d2 = out["d2"][0, 0].clamp(0, MAX_DEPTH).cpu().numpy()
        d = out["d"][0, 0].clamp(0, MAX_DEPTH).cpu().numpy()
        w = torch.softmax(torch.cat([out["c1"], out["c2"]], dim=1).float(), dim=1)
        w1 = w[0, 0].cpu().numpy()
        w2 = w[0, 1].cpu().numpy()

        lid_dil = torch.nn.functional.max_pool2d(
            torch.from_numpy(lid_raw)[None, None], kernel_size=3, stride=1, padding=1
        )[0, 0].numpy()
        lid_vis = np.ma.masked_where(lid_dil <= 0, lid_dil)
        err = np.ma.masked_where(gt_raw <= 0, np.abs(d - gt_raw))
        err_cmap = plt.cm.magma.copy()
        err_cmap.set_bad("black")

        ax_row = axes[row_i]
        ax_row[0].imshow(rgb_raw.astype(np.uint8))
        im_d = ax_row[1].imshow(lid_vis, cmap=depth_cmap, vmin=0, vmax=MAX_DEPTH)
        ax_row[2].imshow(d1, cmap="turbo", vmin=0, vmax=MAX_DEPTH)
        ax_row[3].imshow(d2, cmap="turbo", vmin=0, vmax=MAX_DEPTH)
        im_w1 = ax_row[4].imshow(w1, cmap="inferno", vmin=0, vmax=0.25)
        im_w2 = ax_row[5].imshow(w2, cmap="viridis", vmin=0, vmax=1.0)
        ax_row[6].imshow(d, cmap="turbo", vmin=0, vmax=MAX_DEPTH)
        im_e = ax_row[7].imshow(err, cmap=err_cmap, vmin=0, vmax=5.0)

        parts = name.replace(".png", "").split("_")
        # e.g. 2011_09_26_drive_0113_0000000065_image_03 -> drive_0113 #0065 (cam03)
        short_id = f"d{parts[4]} #{parts[5][-4:]} (cam{parts[7]})"
        ylabel = (
            f"{tag}\n{short_id}\n"
            f"M1 {float(info['rmse_m1']):.2f} | M2 {float(info['rmse_m2']):.2f}\n"
            f"M3 {float(info['rmse_m3']):.2f} | M4 {float(info['rmse_m4']):.2f}\n"
            f"w1={w1.mean():.2f}, w2={w2.mean():.2f}"
        )
        ax_row[0].set_ylabel(ylabel, fontsize=7.0)

        for col_j, ax in enumerate(ax_row):
            ax.set_xticks([])
            ax.set_yticks([])
            if row_i == 0:
                ax.set_title(col_titles[col_j], fontsize=10, fontweight="bold")

    fig.suptitle(
        "Model 4 (Confidence Fusion, bs=8): Branch Depth Predictions (D1, D2) and Pixel-Wise Softmax Weights (w1, w2)",
        fontsize=12.5, fontweight="bold", y=0.985,
    )
    fig.subplots_adjust(left=0.06, right=0.99, top=0.91, bottom=0.13, wspace=0.04, hspace=0.26)

    cax_d = fig.add_axes([0.10, 0.06, 0.28, 0.025])
    cb_d = fig.colorbar(im_d, cax=cax_d, orientation="horizontal")
    cb_d.set_label("Depth (m), black = no LiDAR", fontsize=8.5)

    cax_w1 = fig.add_axes([0.42, 0.06, 0.14, 0.025])
    cb_w1 = fig.colorbar(im_w1, cax=cax_w1, orientation="horizontal")
    cb_w1.set_label("w1 color weight (0–0.25)", fontsize=8.5)

    cax_w2 = fig.add_axes([0.60, 0.06, 0.14, 0.025])
    cb_w2 = fig.colorbar(im_w2, cax=cax_w2, orientation="horizontal")
    cb_w2.set_label("w2 depth weight (0–1.0)", fontsize=8.5)

    cax_e = fig.add_axes([0.79, 0.06, 0.16, 0.025])
    cb_e = fig.colorbar(im_e, cax=cax_e, orientation="horizontal")
    cb_e.set_label("|D - GT| (m), clipped at 5", fontsize=8.5)

    for p in png_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=180)
    if jpg_path is not None:
        jpg_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(jpg_path, dpi=180, pil_kwargs={"quality": 92})
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = Path("checkpoints/m4_conf_bs8_352x1216_s666/best.pt")
    data_root = Path("data/processed")
    model, _ = _load_m4(ckpt, device)

    stats = compute_conf_stats(model, data_root, device, use_amp=(device.type == "cuda"))
    picks = _pick_examples("results/a3_error/per_image.csv", "results/a3_error/error_taxonomy.json")

    out_json = {
        "ckpt": str(ckpt),
        "num_test_images": 1000,
        "weight_stats": stats,
        "visualized_examples": [
            {
                "group": tag,
                "image": name,
                "rmse_m1": float(info["rmse_m1"]),
                "rmse_m2": float(info["rmse_m2"]),
                "rmse_m3": float(info["rmse_m3"]),
                "rmse_m4": float(info["rmse_m4"]),
            }
            for tag, name, info in picks
        ],
    }
    Path("results/a3_error/m4_conf_stats.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    plot_conf_maps(
        model, data_root, picks, device,
        png_paths=[Path("results/a3_error/a3_m4_conf_maps.png"), Path("../docs/figures/a3_m4_conf_maps.png")],
        jpg_path=Path("results/a3_error/report/a3_m4_conf_maps.jpg"),
    )
    print("saved results/a3_error/m4_conf_stats.json and a3_m4_conf_maps.png")
    for k, v in stats.items():
        print(f"  {k:16s}: w1={v['mean_w1_color']:.4f}, w2={v['mean_w2_depth']:.4f} (n={v['n_pixels']})")


if __name__ == "__main__":
    main()
