#!/usr/bin/env python3
"""Consolidador de la Semana 66: Eficiencia GPU + Validacion + Comparativa T0-T4 (Bloque 1 y Bloque 2)."""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("MIOPEN_USER_DB_PATH", "/tmp/miopen_db")
os.environ.setdefault("MIOPEN_CUSTOM_CACHE_DIR", "/tmp/miopen_cache")
os.makedirs("/tmp/miopen_db", exist_ok=True)
os.makedirs("/tmp/miopen_cache", exist_ok=True)

import numpy as np
import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from metrics_evaluator import aggregate_test_results  # noqa: E402
from policy_adapters import CanonicalBEVWaypointsAdapter  # noqa: E402

MODELS_DIR = "/home/daniel/code/2025-phd-daniel-guerrero/models/bev"
RESULTS_ROOT = "/home/daniel/code/2025-phd-daniel-guerrero/results/robustness_t0_t4"
WEEK66_DIR = os.path.join(RESULTS_ROOT, "week66_comparative")

MODEL_SPECS = [
    {
        "key": "resnet18_bench2drive",
        "label": "ResNet-18 (Bench2Drive 50/50)",
        "block": "both",
        "ckpt": os.path.join(MODELS_DIR, "modelo_resnet18_bench2drive_lanefollow_waypoints_bev_best.pth"),
        "meta": os.path.join(MODELS_DIR, "modelo_resnet18_bench2drive_lanefollow_waypoints_bev_meta.json"),
        "run_dir": os.path.join(RESULTS_ROOT, "bench_n225_tuned_town04"),
    },
    {
        "key": "resnet18_local_raw",
        "label": "ResNet-18 (Local DAgger Completo)",
        "block": "dataset",
        "ckpt": os.path.join(MODELS_DIR, "modelo_resnet18_local_canonical_waypoints_bev_best.pth"),
        "meta": os.path.join(MODELS_DIR, "modelo_resnet18_local_canonical_waypoints_bev_meta.json"),
        "run_dir": os.path.join(WEEK66_DIR, "n45_resnet18_local_raw_town04"),
    },
    {
        "key": "resnet18_local_filtered",
        "label": "ResNet-18 (Local DAgger Filtrado 50/50)",
        "block": "dataset",
        "ckpt": os.path.join(MODELS_DIR, "modelo_resnet18_local_filtered_waypoints_bev_best.pth"),
        "meta": os.path.join(MODELS_DIR, "modelo_resnet18_local_filtered_waypoints_bev_meta.json"),
        "run_dir": os.path.join(WEEK66_DIR, "n45_resnet18_local_filtered_town04"),
    },
    {
        "key": "convnext_bench2drive",
        "label": "ConvNeXt-Tiny (Bench2Drive 50/50)",
        "block": "arch",
        "ckpt": os.path.join(MODELS_DIR, "modelo_convnext_bench2drive_lanefollow_waypoints_bev_best.pth"),
        "meta": os.path.join(MODELS_DIR, "modelo_convnext_bench2drive_lanefollow_waypoints_bev_meta.json"),
        "run_dir": os.path.join(WEEK66_DIR, "n45_convnext_bench2drive_town04"),
    },
    {
        "key": "fastvit_t8_bench2drive",
        "label": "FastViT-T8 desde cero (Bench2Drive 50/50)",
        "block": "arch",
        "ckpt": os.path.join(MODELS_DIR, "modelo_fastvit_bench2drive_lanefollow_waypoints_bev_best.pth"),
        "meta": os.path.join(MODELS_DIR, "modelo_fastvit_bench2drive_lanefollow_waypoints_bev_meta.json"),
        "run_dir": os.path.join(WEEK66_DIR, "n45_fastvit_t8_bench2drive_town04"),
    },
    {
        "key": "fastvit_sa12_bench2drive",
        "label": "FastViT-SA12 Preentrenado (Bench2Drive 50/50)",
        "block": "arch",
        "ckpt": os.path.join(MODELS_DIR, "modelo_fastvit_sa12_bench2drive_lanefollow_waypoints_bev_best.pth"),
        "meta": os.path.join(MODELS_DIR, "modelo_fastvit_sa12_bench2drive_lanefollow_waypoints_bev_meta.json"),
        "run_dir": os.path.join(WEEK66_DIR, "n45_fastvit_sa12_bench2drive_town04"),
    },
]


def _read_best_val_metrics(meta_path: str) -> Dict[str, Any]:
    if not os.path.isfile(meta_path):
        return {}
    data = json.load(open(meta_path, "r", encoding="utf-8"))
    hist = data.get("history", [])
    if not hist:
        return {}
    best = min(hist, key=lambda h: float(h.get("val_loss", 1e9)))
    return {
        "best_epoch": best.get("epoch"),
        "val_loss": best.get("val_loss"),
        "ade_m": best.get("ade_m"),
        "lat_6m": best.get("lat_6m"),
        "lat_10m": best.get("lat_10m"),
        "fde_20m": best.get("fde_20m"),
    }


def _benchmark_latency_gpu(ckpt_path: str, n_warmup: int = 30, n_iters: int = 120) -> Dict[str, Any]:
    if not os.path.isfile(ckpt_path):
        return {}
    adapter = CanonicalBEVWaypointsAdapter(model_path=ckpt_path, cam_w=960, cam_h=540)
    params_m = sum(p.numel() for p in adapter.model.parameters()) / 1e6
    size_mb = os.path.getsize(ckpt_path) / (1024.0 * 1024.0)
    dummy_t = torch.randn(1, 3, 256, 256, device=adapter.device, dtype=torch.float32)

    with torch.inference_mode():
        for _ in range(n_warmup):
            _ = adapter.model(dummy_t)
        if adapter.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_iters):
            _ = adapter.model(dummy_t)
        if adapter.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / float(n_iters)

    fps = 1000.0 / max(elapsed_ms, 1e-6)
    del adapter
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "params_m": round(params_m, 2),
        "size_mb": round(size_mb, 1),
        "latency_ms": round(elapsed_ms, 2),
        "fps": round(fps, 1),
    }


def _read_carla_summary(run_dir: str) -> Dict[str, Dict[str, Any]]:
    jsonl = os.path.join(run_dir, "episodes.jsonl")
    if not os.path.isfile(jsonl):
        return {}
    by_test: Dict[str, List[Dict[str, Any]]] = {}
    with open(jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            by_test.setdefault(r["test_id"], []).append(r)
    return {tid: aggregate_test_results(rows) for tid, rows in by_test.items()}


def _fmt(v: Optional[float], dec: int = 2) -> str:
    return "—" if v is None else f"{v:.{dec}f}"


def main():
    os.makedirs(WEEK66_DIR, exist_ok=True)
    eff_rows = []
    carla_by_key: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for spec in MODEL_SPECS:
        val_m = _read_best_val_metrics(spec["meta"])
        lat_m = _benchmark_latency_gpu(spec["ckpt"])
        row = {"key": spec["key"], "label": spec["label"], "block": spec["block"], **lat_m, **val_m}
        eff_rows.append(row)
        carla_by_key[spec["key"]] = _read_carla_summary(spec["run_dir"])

    eff_csv = os.path.join(WEEK66_DIR, "week66_offline_efficiency.csv")
    all_fields = sorted({k for r in eff_rows for k in r.keys()})
    with open(eff_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=all_fields)
        w.writeheader()
        for r in eff_rows:
            w.writerow(r)

    md_lines = [
        "# Comparativa Consolidada Semana 66 — Local vs. Público y Ablación Multi-Arquitectura",
        "",
        "## 1. Métricas de Validación Offline y Eficiencia en GPU (RX 6750 XT)",
        "",
        "| Modelo | Params (M) | Tamaño (MB) | Latencia (ms) | FPS | Val Loss | ADE (m) | Lat@6m (m) | Lat@10m (m) | FDE@20m (m) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in eff_rows:
        md_lines.append(
            f"| **{r['label']}** | {_fmt(r.get('params_m'), 2)} | {_fmt(r.get('size_mb'), 1)} "
            f"| {_fmt(r.get('latency_ms'), 2)} | {_fmt(r.get('fps'), 1)} "
            f"| {_fmt(r.get('val_loss'), 5)} | {_fmt(r.get('ade_m'), 4)} "
            f"| {_fmt(r.get('lat_6m'), 4)} | {_fmt(r.get('lat_10m'), 4)} | {_fmt(r.get('fde_20m'), 4)} |"
        )

    def _append_block_table(title: str, keys: List[str]):
        md_lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| Modelo | Test | N (`ok`) | Éxito (%) | Colisiones *(ok)* | Inv. Broken *(ok)* | Vel. km/h *(ok)* | Dev Mean m *(ok)* | Progreso Total (%) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for key in keys:
            spec = next(s for s in MODEL_SPECS if s["key"] == key)
            cs = carla_by_key.get(key, {})
            if not cs:
                md_lines.append(f"| **{spec['label']}** | *(pendiente)* | — | — | — | — | — | — | — |")
                continue
            for tid in ("T0", "T1", "T2", "T3", "T4_std", "T4_int"):
                if tid not in cs:
                    continue
                s = cs[tid]
                md_lines.append(
                    f"| **{spec['label']}** | {tid} | {s['n_total']} (`{s['n_success']}`) "
                    f"| **{s['success_rate_pct']:.2f}%** | {_fmt(s['collisions_mean'], 2)} "
                    f"| {_fmt(s['lane_inv_broken_mean'], 2)} | {_fmt(s['speed_mean_kmh'], 2)} "
                    f"| {_fmt(s['dev_mean_m'], 3)} | {s['progress_all_mean']:.1f}% |"
                )

    _append_block_table(
        "2. Bloque 1 — Dataset Local (DAgger) vs. Dataset Público (Bench2Drive) en Town04_Opt",
        ["resnet18_bench2drive", "resnet18_local_raw", "resnet18_local_filtered"],
    )
    _append_block_table(
        "3. Bloque 2 — Ablación de Arquitecturas (ResNet-18 vs. ConvNeXt-Tiny vs. FastViT) en Town04_Opt",
        ["resnet18_bench2drive", "convnext_bench2drive", "fastvit_t8_bench2drive", "fastvit_sa12_bench2drive"],
    )

    out_md = os.path.join(WEEK66_DIR, "week66_comparative_summary.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"[OK] Resumen Week 66 guardado en: {out_md}")


if __name__ == "__main__":
    main()
