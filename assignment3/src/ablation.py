import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.data_and_transform import KittiDepthDataset, Transform
from src.evaluate import build_model_from_cfg, git_hash, load_cfg, load_weights
from src.loss_and_metric import Metric

RATIOS = [1.0, 0.5, 0.25, 0.1, 0.0]


def _load_model(ckpt_path, device):
    p = Path(ckpt_path)
    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    cfg = load_cfg(ckpt, p, None)
    model = build_model_from_cfg(cfg).to(device).eval()
    load_weights(model, ckpt)
    return model, cfg


def _make_dataset(cfg, split):
    root = Path(cfg["data"]["data_dir"])
    if not (root / split).exists():
        root = Path(__file__).resolve().parent.parent / "data/processed"
    return KittiDepthDataset(root / split, root, split, Transform(), batch_size=cfg["data"]["batch_size"], seed=cfg.get("seed", 666))


@torch.inference_mode()
def run_e1b(m4_ckpt, device, max_batches=0):
    model, cfg = _load_model(m4_ckpt, device)
    max_depth = float(cfg["data"].get("max_depth", 80.0))
    use_amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"
    out_res = {}

    for split in ("val", "test"):
        ds = _make_dataset(cfg, split)
        metrics = {k: Metric(max_depth, by_range=False) for k in ("d1", "d2", "avg", "conf")}
        for i, b in enumerate(ds.get_batch()):
            if max_batches and i >= max_batches: break
            rgb, lidar, gt = b["rgb"].to(device), b["lidar"].to(device), b["gt"].to(device)
            with torch.amp.autocast(device.type, enabled=use_amp):
                out = model(rgb, lidar)
            d1, d2 = out["d1"].clamp(0, max_depth), out["d2"].clamp(0, max_depth)
            metrics["d1"].update(d1, gt)
            metrics["d2"].update(d2, gt)
            metrics["avg"].update(0.5 * (d1 + d2), gt)
            metrics["conf"].update(out["d"].clamp(0, max_depth), gt)
        out_res[split] = {k: {"rmse": m.compute()["rmse"], "mae": m.compute()["mae"]} for k, m in metrics.items()}
        r_avg, r_conf = out_res[split]["avg"]["rmse"], out_res[split]["conf"]["rmse"]
        out_res[split]["rel_gain_vs_avg_pct"] = (r_avg - r_conf) / r_avg * 100.0
    return out_res


@torch.inference_mode()
def run_e2(ckpts, device, seed=666, max_batches=0):
    results = {}
    for label, ckpt_path in ckpts.items():
        if not ckpt_path or not Path(ckpt_path).exists():
            continue
        model, cfg = _load_model(ckpt_path, device)
        max_depth = float(cfg["data"].get("max_depth", 80.0))
        use_amp = bool(cfg["train"].get("amp", True)) and device.type == "cuda"
        ds = _make_dataset(cfg, "test")

        # evaluate all sparsity ratios in one pass with shared seed per batch
        metrics = {r: Metric(max_depth, by_range=False) for r in RATIOS}
        gen = torch.Generator(device=device).manual_seed(seed)
        for i, b in enumerate(ds.get_batch()):
            if max_batches and i >= max_batches: break
            rgb, lidar, gt = b["rgb"].to(device), b["lidar"].to(device), b["gt"].to(device)
            rand_map = torch.rand(lidar[:, 1:2].shape, generator=gen, device=device)
            for r in RATIOS:
                if r >= 1.0:
                    lidar_sub = lidar
                elif r <= 0.0:
                    lidar_sub = torch.zeros_like(lidar)
                else:
                    keep = (rand_map < r) & (lidar[:, 1:2] > 0)
                    lidar_sub = lidar * keep.float()
                with torch.amp.autocast(device.type, enabled=use_amp):
                    pred = model(rgb, lidar_sub)["d"].clamp(0, max_depth)
                metrics[r].update(pred, gt)

        results[label] = {
            str(int(r * 100)): {"rmse": metrics[r].compute()["rmse"], "mae": metrics[r].compute()["mae"]}
            for r in RATIOS
        }
    return results


def collect_e1a(res_dir):
    e1a = {}
    for name in ("m1_rmse", "m2_lidar_base_352x1216_s42", "m3_early", "m3_split_batch_40", "m3_split_batch_8", "m4_conf_eff40_352x1216_s666"):
        p = res_dir / name / "metrics_test.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            e1a[name] = {"rmse": d["rmse"], "mae": d["mae"], "per_range": d.get("per_range", {})}
    return e1a


def sync_summary_csv(res_dir):
    rows = []
    commit = git_hash()
    for p in sorted(res_dir.glob("*/metrics_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        rows.append({
            "run_id": d.get("run_id", p.parent.name),
            "model": d.get("model", ""),
            "split": d.get("split", ""),
            "ckpt": d.get("ckpt", f"checkpoints/{p.parent.name}/best.pt"),
            "commit": d.get("commit", commit),
            "rmse": d["rmse"],
            "mae": d["mae"],
            "n_valid": d.get("n_valid", ""),
            "n_images": d.get("n_images", ""),
            "time_s": d.get("time_s", ""),
            "ms_per_img": d.get("ms_per_img", ""),
            "fps": d.get("fps", ""),
        })
    if rows:
        with (res_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


def plot_training_curves(ckpt_dir, out_path):
    runs = [
        ("M1 RGB (bs=40)", ckpt_dir / "m1_rmse_loss_batch_40" / "log.csv"),
        ("M2 LiDAR (bs=8)", ckpt_dir / "m2_lidar_base_352x1216_s42" / "log.csv"),
        ("M3 Split (bs=40)", ckpt_dir / "m3_split_steam_batch_40" / "log.csv"),
        ("M4 Conf (eff_bs=40)", ckpt_dir / "m4_conf_eff40_352x1216_s666" / "log.csv"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for label, p in runs:
        if not p.exists(): continue
        with p.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        ep = [int(r["epoch"]) + 1 for r in rows]
        axes[0].plot(ep, [float(r["train_loss"]) for r in rows], marker="o", ms=3, label=label)
        axes[1].plot(ep, [float(r["val_rmse"]) for r in rows], marker="o", ms=3, label=label)
    for ax, title, ylabel in zip(axes, ["Train Loss", "Validation RMSE"], ["Masked RMSE (m)", "Val RMSE (m)"]):
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_e2(e2_res, m1_rmse, out_path):
    pcts = [100, 50, 25, 10, 0]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for name, vals in e2_res.items():
        ax.plot(pcts, [vals[str(p)]["rmse"] for p in pcts], marker="o", label=name)
    if m1_rmse is not None:
        ax.axhline(m1_rmse, ls="--", color="gray", label=f"M1 RGB-only ({m1_rmse:.2f} m)")
    ax.invert_xaxis()
    ax.set_xticks(pcts)
    ax.set_xticklabels([f"{p}%" for p in pcts])
    ax.set_xlabel("Retained LiDAR Points (%)")
    ax.set_ylabel("Test RMSE (m)")
    ax.set_title("E2: Robustness to LiDAR Sparsity")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--m2-ckpt", default="checkpoints/m2_lidar_base_352x1216_s42/best.pt")
    p.add_argument("--m3-ckpt", default=None)
    p.add_argument("--m4-ckpt", default="checkpoints/m4_conf_eff40_352x1216_s666/best.pt")
    p.add_argument("--max-batches", type=int, default=0)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res_dir = Path("results")
    fig_dir = Path("../docs/figures")

    e1a = collect_e1a(res_dir)
    e1b = run_e1b(args.m4_ckpt, device, args.max_batches)
    e2 = run_e2({"M2 LiDAR": args.m2_ckpt, "M3 Split": args.m3_ckpt, "M4 Conf": args.m4_ckpt}, device, max_batches=args.max_batches)

    out = {"e1a": e1a, "e1b": e1b, "e2": e2}
    (res_dir / "ablation_e1_e2.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    sync_summary_csv(res_dir)
    plot_training_curves(Path("checkpoints"), fig_dir / "a3_training_curves.png")
    m1_rmse = e1a["m1_rmse"]["rmse"] if "m1_rmse" in e1a else None
    plot_e2(e2, m1_rmse, fig_dir / "a3_ablation_e2.png")
    print("ablation done -> results/ablation_e1_e2.json")


if __name__ == "__main__":
    main()
