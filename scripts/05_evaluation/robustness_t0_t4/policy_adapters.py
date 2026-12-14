#!/usr/bin/env python3
"""Adaptadores agnosticos de politicas PyTorch para el benchmark T0-T4.

Interfaz comun `BasePolicyAdapter`:
  - `camera_spec`: diccionario con resolucion, FOV y pose de la camara requerida.
  - `reset()`: reinicia estados internos (PID, filtros EMA) entre episodios.
  - `step(rgb_img, speed_kmh) -> (throttle, steer, brake, info)` a 10 Hz.

Incluye:
  - `CanonicalBEVWaypointsAdapter`: Puente BEV Metrico Canonico + Pure Pursuit (eje trasero)
    + PID Longitudinal con Freno Activo y Velocidad Adaptativa por Curvatura.
    Auto-detecta ResNet18Waypoints, ConvNeXtWaypoints y FastViTWaypoints.
  - `FrontalRGBAdapter`: plantilla lista para modelos frontales RGB (crop 240:480 -> 200x66).
"""

from __future__ import annotations

import math
import os
import sys
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("MIOPEN_USER_DB_PATH", "/tmp/miopen_db")
os.environ.setdefault("MIOPEN_CUSTOM_CACHE_DIR", "/tmp/miopen_cache")
os.makedirs("/tmp/miopen_db", exist_ok=True)
os.makedirs("/tmp/miopen_cache", exist_ok=True)

import cv2
import numpy as np
import torch

# Reutilizar exactamente las definiciones validadas de brain_bench2drive_waypoints_bev.py
_BM_BRAINS_DIR = "/home/daniel/code/BehaviorMetrics/behavior_metrics/brains/CARLA"
if _BM_BRAINS_DIR not in sys.path:
    sys.path.insert(0, _BM_BRAINS_DIR)

from brain_bench2drive_waypoints_bev import (  # noqa: E402
    ConvNeXtWaypoints,
    FastViTWaypoints,
    ResNet18Waypoints,
    build_canonical_metric_bev_maps,
    waypoints_to_steer_pure_pursuit,
)


class BasePolicyAdapter(ABC):
    name: str = "base"

    @property
    @abstractmethod
    def camera_spec(self) -> Dict[str, Any]:
        """Parametros de camara RGB a acoplar al vehiculo ego en CARLA."""

    @abstractmethod
    def reset(self) -> None:
        """Limpia estado temporal (PID, EMA) al inicio de cada episodio."""

    @abstractmethod
    def step(
        self, rgb_img: np.ndarray, speed_kmh: float
    ) -> Tuple[float, float, float, Dict[str, Any]]:
        """Devuelve (throttle, steer, brake, info_dict)."""


class CanonicalBEVWaypointsAdapter(BasePolicyAdapter):
    """Adaptador oficial para modelos BEV Metrico Canonico + 10 Waypoints + PID Curvatura (10 Hz)."""

    def __init__(
        self,
        model_path: str,
        device: Optional[str] = None,
        cam_w: int = 960,
        cam_h: int = 540,
        cam_fov: float = 110.0,
        cam_x: float = 2.0,
        cam_y: float = 0.0,
        cam_z: float = 1.6,
        cam_pitch: float = -15.0,
        bev_size: int = 256,
        dt: float = 0.10,  # Protocolo Week 102 a 10 Hz
        # Control Longitudinal Nivel 1 (PID + Freno Activo + Curvatura)
        use_pid_speed: bool = True,
        use_curvature_speed: bool = True,
        target_speed_kmh: float = 26.0,
        min_curve_speed_kmh: float = 12.0,
        max_lateral_accel: float = 0.55,
        throttle_max: float = 0.60,
        brake_max: float = 0.65,
        speed_kp: float = 0.38,
        speed_ki: float = 0.12,
        speed_kd: float = 0.04,
        throttle_ema: float = 0.85,  # Equivalente 10 Hz de 0.65 a 20 Hz
        # Control Lateral Pure Pursuit (eje trasero)
        wheelbase_m: float = 2.875,
        max_steer_rad: float = 1.05,
        min_lookahead_m: float = 6.5,
        max_lookahead_m: float = 12.0,
        lookahead_gain: float = 0.35,
        pp_blend: float = 0.50,
        steer_gain: float = 0.72,
        steer_ema: float = 0.85,  # Equivalente 10 Hz de 0.70 a 20 Hz
    ):
        self.model_path = os.path.expanduser(model_path)
        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(f"Checkpoint no encontrado: {self.model_path}")

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self._cam_spec = {
            "width": int(cam_w),
            "height": int(cam_h),
            "fov": float(cam_fov),
            "x": float(cam_x),
            "y": float(cam_y),
            "z": float(cam_z),
            "pitch": float(cam_pitch),
            "roll": 0.0,
            "yaw": 0.0,
        }
        self.bev_size = int(bev_size)
        self.dt = float(dt)

        self.use_pid_speed = bool(use_pid_speed)
        self.use_curvature_speed = bool(use_curvature_speed)
        self.target_speed_kmh = float(target_speed_kmh)
        self.min_curve_speed_kmh = float(min_curve_speed_kmh)
        self.max_lateral_accel = float(max_lateral_accel)
        self.throttle_max = float(throttle_max)
        self.brake_max = float(brake_max)
        self.pid_kp = float(speed_kp)
        self.pid_ki = float(speed_ki)
        self.pid_kd = float(speed_kd)
        self.throttle_ema = float(throttle_ema)

        self.wheelbase_m = float(wheelbase_m)
        self.max_steer_rad = float(max_steer_rad)
        self.min_lookahead_m = float(min_lookahead_m)
        self.max_lookahead_m = float(max_lookahead_m)
        self.lookahead_gain = float(lookahead_gain)
        self.pp_blend = float(pp_blend)
        self.steer_gain = float(steer_gain)
        self.steer_ema = float(steer_ema)

        self.map1, self.map2 = build_canonical_metric_bev_maps(
            img_w=self._cam_spec["width"],
            img_h=self._cam_spec["height"],
            fov_deg=self._cam_spec["fov"],
            cam_x=self._cam_spec["x"],
            cam_y=self._cam_spec["y"],
            cam_z=self._cam_spec["z"],
            pitch_deg=self._cam_spec["pitch"],
            bev_w=self.bev_size,
            bev_h=self.bev_size,
            apply_common_frustum=True,
        )
        self._src_shape = (self._cam_spec["height"], self._cam_spec["width"])

        self.mean = torch.tensor(
            [0.485, 0.456, 0.406], device=self.device, dtype=torch.float32
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.229, 0.224, 0.225], device=self.device, dtype=torch.float32
        ).view(1, 3, 1, 1)

        ckpt = torch.load(self.model_path, map_location=self.device, weights_only=True)
        if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
            ckpt = ckpt["model_state_dict"]
        elif isinstance(ckpt, dict) and "state_dict" in ckpt:
            ckpt = ckpt["state_dict"]

        if any(k.startswith("cnn.stem.") for k in ckpt.keys()):
            if any("token_mixer.qkv" in k for k in ckpt.keys()):
                self.model = FastViTWaypoints(model_name="fastvit_sa12", n_waypoints=10).to(self.device)
                self.arch_name = "FastViTSA12Waypoints"
            else:
                self.model = FastViTWaypoints(model_name="fastvit_t8", n_waypoints=10).to(self.device)
                self.arch_name = "FastViTT8Waypoints"
        elif any(k.startswith("features.0.") for k in ckpt.keys()):
            self.model = ConvNeXtWaypoints(n_waypoints=10).to(self.device)
            self.arch_name = "ConvNeXtWaypoints"
        else:
            self.model = ResNet18Waypoints(n_waypoints=10).to(self.device)
            self.arch_name = "ResNet18Waypoints"

        self.model.load_state_dict(ckpt)
        self.model.eval()
        self.name = f"{self.arch_name}_CanonicalBEV_PID"
        self.reset()

    @property
    def camera_spec(self) -> Dict[str, Any]:
        return dict(self._cam_spec)

    def reset(self) -> None:
        self.prev_steer = 0.0
        self.prev_throttle = 0.0
        self.speed_err_int = 0.0
        self.prev_speed_err = 0.0
        self.prev_speed_de = 0.0
        self.smooth_target_speed_kmh = self.target_speed_kmh

    def _compute_curvature_target_speed_kmh(self, wp_xy: np.ndarray) -> Tuple[float, float]:
        wp = np.asarray(wp_xy, dtype=np.float64).reshape(-1, 2)
        max_kappa = 0.0

        for idx in range(2, min(8, len(wp))):
            tx_rear = float(wp[idx, 0]) + 0.5 * self.wheelbase_m
            ty = float(wp[idx, 1])
            l2 = max(tx_rear * tx_rear + ty * ty, 1.0)
            kappa_i = (2.0 * abs(ty)) / l2
            if kappa_i > max_kappa:
                max_kappa = kappa_i

        for idx in range(2, min(7, len(wp) - 2)):
            p0, p1, p2 = wp[idx - 2], wp[idx], wp[idx + 2]
            a = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
            b = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
            c = float(np.hypot(p2[0] - p0[0], p2[1] - p0[1]))
            denom = max(a * b * c, 1e-4)
            area2 = abs((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]))
            kappa_local = (2.0 * area2) / denom
            if kappa_local > max_kappa:
                max_kappa = kappa_local

        if max_kappa > 1e-4:
            v_curve_kmh = 3.6 * math.sqrt(self.max_lateral_accel / max_kappa)
        else:
            v_curve_kmh = self.target_speed_kmh

        raw_target = float(np.clip(v_curve_kmh, self.min_curve_speed_kmh, self.target_speed_kmh))
        # Al operar a 10 Hz (doble paso temporal que 20 Hz), ajustamos alpha proporcionalmente
        alpha = 0.55 if raw_target < self.smooth_target_speed_kmh else 0.22
        self.smooth_target_speed_kmh = (
            alpha * raw_target + (1.0 - alpha) * self.smooth_target_speed_kmh
        )
        return self.smooth_target_speed_kmh, max_kappa

    def _compute_longitudinal_pid(self, target_kmh: float, current_kmh: float) -> Tuple[float, float]:
        err_ms = (float(target_kmh) - float(current_kmh)) / 3.6
        self.speed_err_int = float(
            np.clip(self.speed_err_int + err_ms * self.dt, -2.5, 2.5)
        )
        raw_de = (err_ms - self.prev_speed_err) / max(self.dt, 1e-3)
        self.prev_speed_de = 0.5 * raw_de + 0.5 * self.prev_speed_de
        self.prev_speed_err = err_ms

        u = (
            self.pid_kp * err_ms
            + self.pid_ki * self.speed_err_int
            + self.pid_kd * self.prev_speed_de
        )

        if u >= 0.0:
            raw_throttle = float(np.clip(u, 0.0, self.throttle_max))
            cmd_throttle = (
                self.throttle_ema * raw_throttle
                + (1.0 - self.throttle_ema) * self.prev_throttle
            )
            cmd_brake = 0.0
        elif u < -0.05:
            cmd_throttle = 0.0
            cmd_brake = float(np.clip((-u - 0.05) * 0.85, 0.0, self.brake_max))
        else:
            cmd_throttle = 0.0
            cmd_brake = 0.0

        self.prev_throttle = cmd_throttle
        return float(cmd_throttle), float(cmd_brake)

    def step(
        self, rgb_img: np.ndarray, speed_kmh: float
    ) -> Tuple[float, float, float, Dict[str, Any]]:
        h_src, w_src = rgb_img.shape[:2]
        if (h_src, w_src) != self._src_shape:
            self.map1, self.map2 = build_canonical_metric_bev_maps(
                img_w=w_src,
                img_h=h_src,
                fov_deg=self._cam_spec["fov"],
                cam_x=self._cam_spec["x"],
                cam_y=self._cam_spec["y"],
                cam_z=self._cam_spec["z"],
                pitch_deg=self._cam_spec["pitch"],
                bev_w=self.bev_size,
                bev_h=self.bev_size,
                apply_common_frustum=True,
            )
            self._src_shape = (h_src, w_src)

        bev_rgb = cv2.remap(
            rgb_img[:, :, :3],
            self.map1,
            self.map2,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        chw = np.ascontiguousarray(bev_rgb.transpose(2, 0, 1))
        tensor = (
            torch.from_numpy(chw)
            .unsqueeze(0)
            .to(self.device, dtype=torch.float32)
            .div_(255.0)
        )
        tensor = (tensor - self.mean) / self.std

        with torch.inference_mode():
            pred_wp_t, pred_steer_t = self.model(tensor)
            wp_xy = pred_wp_t[0].detach().cpu().numpy()
            aux_steer = float(pred_steer_t[0, 0].item())

        if self.use_curvature_speed:
            dyn_target_kmh, max_kappa = self._compute_curvature_target_speed_kmh(wp_xy)
        else:
            dyn_target_kmh, max_kappa = self.target_speed_kmh, 0.0

        if self.use_pid_speed:
            cmd_throttle, cmd_brake = self._compute_longitudinal_pid(dyn_target_kmh, speed_kmh)
        else:
            err = dyn_target_kmh - speed_kmh
            cmd_throttle = float(np.clip(0.25 + 0.04 * err, 0.0, self.throttle_max))
            cmd_brake = 0.0

        pp_steer, target_xy, ld = waypoints_to_steer_pure_pursuit(
            wp_xy,
            speed_kmh=speed_kmh,
            wheelbase_m=self.wheelbase_m,
            max_steer_rad=self.max_steer_rad,
            min_lookahead_m=self.min_lookahead_m,
            max_lookahead_m=self.max_lookahead_m,
            lookahead_gain=self.lookahead_gain,
        )

        blended = self.pp_blend * pp_steer + (1.0 - self.pp_blend) * aux_steer
        scaled = float(np.clip(blended * self.steer_gain, -1.0, 1.0))
        steer = float(
            np.clip(
                self.steer_ema * scaled + (1.0 - self.steer_ema) * self.prev_steer,
                -1.0,
                1.0,
            )
        )
        self.prev_steer = steer

        return cmd_throttle, steer, cmd_brake, {
            "pp_steer": pp_steer,
            "aux_steer": aux_steer,
            "target_speed_kmh": dyn_target_kmh,
            "max_kappa": max_kappa,
            "lookahead_m": ld,
            "y_at_6m": float(wp_xy[2, 1]),
            "y_at_10m": float(wp_xy[4, 1]),
        }


class FrontalRGBAdapter(BasePolicyAdapter):
    """Adaptador generico para modelos frontales RGB (crop 240:480, 0:640 -> 200x66)."""

    def __init__(
        self,
        model: torch.nn.Module,
        name: str = "FrontalRGB",
        device: Optional[str] = None,
        fixed_throttle: float = 0.35,
    ):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = model.to(self.device).eval()
        self.name = name
        self.fixed_throttle = float(fixed_throttle)

    @property
    def camera_spec(self) -> Dict[str, Any]:
        return {
            "width": 640,
            "height": 480,
            "fov": 90.0,
            "x": 2.0,
            "y": 0.0,
            "z": 1.6,
            "pitch": 0.0,
            "roll": 0.0,
            "yaw": 0.0,
        }

    def reset(self) -> None:
        pass

    def step(
        self, rgb_img: np.ndarray, speed_kmh: float
    ) -> Tuple[float, float, float, Dict[str, Any]]:
        crop = rgb_img[240:480, 0:640, :3]
        resized = cv2.resize(crop, (200, 66), interpolation=cv2.INTER_AREA)
        chw = np.ascontiguousarray(resized.transpose(2, 0, 1))
        tensor = torch.from_numpy(chw).unsqueeze(0).to(self.device, dtype=torch.float32).div_(255.0)
        with torch.inference_mode():
            out = self.model(tensor)
            if isinstance(out, (tuple, list)):
                out = out[0]
            flat = out.detach().cpu().numpy().reshape(-1)
        if flat.size >= 2:
            throttle = float(np.clip(flat[0], 0.0, 1.0))
            steer = float(np.clip(flat[1], -1.0, 1.0))
        else:
            throttle = self.fixed_throttle
            steer = float(np.clip(flat[0], -1.0, 1.0))
        return throttle, steer, 0.0, {}
