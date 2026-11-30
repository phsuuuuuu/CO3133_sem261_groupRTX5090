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
    ("m1_rgb", "M1 RGB", m1_rgb.build_model, "checkpoints/m1_rmse_loss_batch_40", "results/m1_rmse/metrics_test.json"),
    ("m2_lidar", "M2 LiDAR", m2_lidar.build_model, "checkpoints/m2_lidar_base_352x1216_s42", "results/m2_lidar_base_352x1216_s42/metrics_test.json"),
    ("m3_split", "M3 Split", m3_early.build_m3_split, "checkpoints/m3_split_steam_batch_40", "results/m3_split_batch_40/metrics_test.json"),
    ("m4_conf", "M4 Conf", m4_conf.build_model, "checkpoints/m4_conf_eff40_352x1216_s666", "results/m4_conf_eff40_352x1216_s666/metrics_test.json"),
]


def _read_log(log_path):
    if not log_path.exists():
        return {}
    with log_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    times = [float(r["time"]) for r in rows]
    mems = [float(r["peak_mem"]) for r in rows if "peak_mem" in r]
    return {
        "train_gpu": rows[0].get("gpu", ""),
        "epochs_run": len(rows),
        "epoch_time_mean_s": sum(times) / len(times),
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
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for key, m in models_res.items():
        if m["test_rmse"] is None: continue
        axes[0].scatter(m["latency_ms"], m["test_rmse"], s=80)
        axes[0].annotate(m["label"], (m["latency_ms"], m["test_rmse"]), xytext=(5, 4), textcoords="offset points", fontsize=8)
        p_m = m["total_params"] / 1e6
        axes[1].scatter(p_m, m["test_rmse"], s=80)
        axes[1].annotate(m["label"], (p_m, m["test_rmse"]), xytext=(5, 4), textcoords="offset points", fontsize=8)

    for ax, xlabel, title in zip(axes, ["Latency batch=1 (ms)", "Total Params (M)"], ["Test RMSE vs. Inference Latency", "Test RMSE vs. Parameters"]):
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Test RMSE (m)")
        ax.set_title(title)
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
        log_info = _read_log(Path(ckpt_dir) / "log.csv")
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
        print(f"{label}: {total/1e6:.2f}M params | {macs/1e9:.2f} GMACs | {lat_ms:.2f} ms ({fps:.1f} FPS)")
        del model
        if device.type == "cuda": torch.cuda.empty_cache()

    Path("results/cost.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    _plot_tradeoff(out["models"], Path("../docs/figures/a3_cost_tradeoff.png"))
    print("saved results/cost.json and ../docs/figures/a3_cost_tradeoff.png")


if __name__ == "__main__":
    main()
