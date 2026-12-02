import csv
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torchvision
import yaml
from thop import profile

from src.models import m1_rgb, m2_lidar, m3_early, m4_conf


class TrainingTimer:
    def __init__(self, device):
        self.device = device
        self.time = 0
        self.device_name = torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "cpu"

    def __enter__(self):
        if self.device.type == "cuda": torch.cuda.synchronize(self.device)
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.device.type == "cuda": torch.cuda.synchronize(self.device)
        self._end = time.perf_counter()
        self.time = self._end - self._start

    def export(self):
        return {"device": self.device, "time": self.time}


MODELS = [
    ("m1_rgb", "M1 RGB", m1_rgb.build_model, "checkpoints/m1_batch_8", "results/m1_batch_8/metrics_test.json"),
    ("m2_lidar", "M2 LiDAR", m2_lidar.build_model, "checkpoints/m2_lidar_base_352x1216_s42", "results/m2_lidar_base_352x1216_s42/metrics_test.json"),
    ("m3_split", "M3 Split", m3_early.build_m3_split, "checkpoints/m3_split_batch_8", "results/m3_split_batch_8/metrics_test.json"),
    ("m4_conf", "M4 Conf", m4_conf.build_model, "checkpoints/m4_conf_bs8_352x1216_s666", "results/m4_conf_bs8_352x1216_s666/metrics_test.json"),
]


def _read_log(ckpt_dir):
    log_path = ckpt_dir / "log.csv"
    if not log_path.exists():
        return {}
    with log_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    times = [float(r["time"]) for r in rows]
    mems = [float(r["peak_mem"]) for r in rows if "peak_mem" in r]
    train_gpu = rows[0].get("gpu", "").strip()
    if not train_gpu:
        cfg_path = ckpt_dir / "config.yaml"
        if cfg_path.exists():
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            if str(cfg.get("data", {}).get("data_dir", "")).startswith("/content/"):
                train_gpu = "NVIDIA A100-SXM4-80GB"
    best_row = min(rows, key=lambda r: float(r["val_rmse"]))
    return {
        "train_gpu": train_gpu,
        "epochs_run": len(rows),
        "best_epoch": int(best_row["epoch"]) + 1,
        "best_val_rmse": float(best_row["val_rmse"]),
        "epoch_time_mean_s": sum(times) / len(times),
        "total_train_time_s": sum(times),
        "peak_vram_gb": max(mems) if mems else None,
    }


def _bench_latency(model, rgb, lidar, device, warmup=20, iters=100):
    use_amp = device.type == "cuda"
    with torch.inference_mode(), torch.amp.autocast(device.type, enabled=use_amp):
        for _ in range(warmup):
            model(rgb, lidar)
        if device.type == "cuda": torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            model(rgb, lidar)
        if device.type == "cuda": torch.cuda.synchronize(device)
    mean_ms = (time.perf_counter() - t0) * 1000.0 / iters
    return mean_ms, 1000.0 / mean_ms


def _plot_tradeoff(models_res, out_path):
    colors = {"m1_rgb": "#1f77b4", "m2_lidar": "#ff7f0e", "m3_split": "#2ca02c", "m4_conf": "#d62728"}
    offsets_lat = {"m1_rgb": (7, -3), "m2_lidar": (7, 5), "m3_split": (7, -11), "m4_conf": (-62, 6)}
    offsets_par = {"m1_rgb": (7, -3), "m2_lidar": (7, 6), "m3_split": (7, -11), "m4_conf": (-62, 6)}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for key, m in models_res.items():
        if m["test_rmse"] is None:
            continue
        c = colors.get(key)
        p_m = m["total_params"] / 1e6
        lbl = f"{m['label']}\n({m['test_rmse']:.2f} m)"
        axes[0].scatter(m["latency_ms"], m["test_rmse"], s=95, color=c, zorder=3)
        axes[0].annotate(lbl, (m["latency_ms"], m["test_rmse"]), xytext=offsets_lat.get(key, (6, 4)),
                         textcoords="offset points", fontsize=8.5, color=c, fontweight="bold")
        axes[1].scatter(p_m, m["test_rmse"], s=95, color=c, zorder=3)
        axes[1].annotate(lbl, (p_m, m["test_rmse"]), xytext=offsets_par.get(key, (6, 4)),
                         textcoords="offset points", fontsize=8.5, color=c, fontweight="bold")

    for ax, xlabel, title in zip(
        axes,
        ["Inference Latency, batch=1 (ms)", "Total Parameters (M)"],
        ["Test RMSE vs. Inference Latency (bs=8 models)", "Test RMSE vs. Parameters (bs=8 models)"],
    ):
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Test RMSE (m)")
        ax.set_title(title)
        ax.margins(x=0.14, y=0.14)
        ax.grid(alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    cfg_stub = {"model": {"pretrained": False}, "data": {"max_depth": 80.0}}

    rgb = torch.randn(1, 3, 352, 1216, device=device)
    lidar = torch.randn(1, 2, 352, 1216, device=device)

    out = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda": torch.version.cuda,
        "input_shape": "1x3x352x1216 + 1x2x352x1216",
        "models": {},
    }

    for key, label, builder, ckpt_dir, res_path in MODELS:
        model = builder(cfg_stub).to(device).eval()
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

        macs, _ = profile(model, inputs=(rgb, lidar), verbose=False)
        lat_ms, fps = _bench_latency(model, rgb, lidar, device)

        ckpt_file = Path(ckpt_dir) / "best.pt"
        ckpt_mb = ckpt_file.stat().st_size / (1024 ** 2) if ckpt_file.exists() else None
        log_info = _read_log(Path(ckpt_dir))
        test_rmse = json.loads(Path(res_path).read_text(encoding="utf-8"))["rmse"] if Path(res_path).exists() else None

        out["models"][key] = {
            "label": label,
            "total_params": total,
            "trainable_params": trainable,
            "gmacs": macs / 1e9,
            "gflops": 2 * macs / 1e9,
            "latency_ms": lat_ms,
            "fps": fps,
            "ckpt_mb": ckpt_mb,
            "test_rmse": test_rmse,
            **log_info,
        }
        print(f"{label}: {total/1e6:.2f}M params | {macs/1e9:.2f} GMACs | {lat_ms:.2f} ms ({fps:.1f} FPS) | Test RMSE={test_rmse:.4f}")
        del model
        if device.type == "cuda": torch.cuda.empty_cache()

    Path("results/cost.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    _plot_tradeoff(out["models"], Path("../docs/figures/a3_cost_tradeoff.png"))
    print("saved results/cost.json and ../docs/figures/a3_cost_tradeoff.png")


if __name__ == "__main__":
    main()
