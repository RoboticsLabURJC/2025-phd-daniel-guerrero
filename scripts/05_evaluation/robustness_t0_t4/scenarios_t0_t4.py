#!/usr/bin/env python3
"""Generador de escenarios T0-T4 (protocolo Week 102) para evaluacion de robustez en CARLA.

Implementa:
  - T0: Condicion nominal (0 m, 0 deg, 0 km/h).
  - T1: Grid 5 offsets laterales [-1.8, -0.9, 0.0, +0.9, +1.8] m x 3 yaws [-15, 0, +15] deg.
  - T2: 3 sectores de inicio distribuidos con rotacion circular de waypoints y meta a -12 m.
  - T3: Handover a velocidades iniciales [30, 60, 80, 100] km/h mediante controlador experto.
  - T4: Perturbacion DAgger online (80 ticks libre -> 4 ticks perturbacion -> 10 ticks recuperacion)
        en modo Estandar (T4_std) e Intensificado (T4_int).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from route_builder import ClosedLoopRoute, RouteWaypoint


T1_LATERAL_OFFSETS_M = (-1.8, -0.9, 0.0, 0.9, 1.8)
T1_YAW_ERRORS_DEG = (-15.0, 0.0, 15.0)
T3_TARGET_SPEEDS_KMH = (30.0, 60.0, 80.0, 100.0)


@dataclass
class PerturbationConfig:
    enabled: bool = False
    mode: str = "none"  # "none" | "standard" | "intensified"
    normal_ticks: int = 80  # 8.0 s a 10 Hz
    perturb_ticks: int = 4  # 0.4 s a 10 Hz
    recovery_ticks: int = 10  # 1.0 s a 10 Hz
    steer_min_amp: float = 0.15
    steer_max_amp: float = 0.25
    force_throttle_min: float = 0.0
    disable_brake: bool = False


@dataclass
class EpisodeSpec:
    test_id: str  # "T0", "T1", "T2", "T3", "T4_std", "T4_int"
    episode_idx: int
    seed: int
    start_idx: int
    spawn_x: float
    spawn_y: float
    spawn_z: float
    spawn_yaw_deg: float
    lateral_offset_m: float
    yaw_error_deg: float
    sector_name: str
    target_init_speed_kmh: float  # 0.0 para T0/T1/T2/T4; >0 para T3
    goal_offset_m: float
    waypoints: List[RouteWaypoint]
    goal_idx: int
    perturbation: PerturbationConfig = field(default_factory=PerturbationConfig)
    condition_tag: str = "nominal"


def compute_perturbed_spawn(
    nominal_wp: RouteWaypoint,
    lateral_offset_m: float,
    yaw_error_deg: float,
    z_lift_m: float = 0.35,
) -> Tuple[float, float, float, float]:
    """Aplica offset lateral sobre el vector derecho del waypoint nominal y suma delta_yaw."""
    rx, ry = nominal_wp.right_vec()
    sx = nominal_wp.x + float(lateral_offset_m) * rx
    sy = nominal_wp.y + float(lateral_offset_m) * ry
    sz = nominal_wp.z + float(z_lift_m)
    syaw = (nominal_wp.yaw_deg + float(yaw_error_deg) + 180.0) % 360.0 - 180.0
    return float(sx), float(sy), float(sz), float(syaw)


class OnlinePerturbationInjector:
    """Maquina temporal determinista de perturbaciones DAgger online para T4 (10 Hz).

    Ciclo:
      - `normal_ticks` (80 ticks = 8.0 s): conduccion normal del modelo.
      - `perturb_ticks` (4 ticks = 0.4 s): inyeccion de perturbacion en volante (y gas en intensificada).
      - `recovery_ticks` (10 ticks = 1.0 s): recuperacion libre sin perturbacion.
    """

    def __init__(self, cfg: PerturbationConfig, seed: int):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.cycle_len = cfg.normal_ticks + cfg.perturb_ticks + cfg.recovery_ticks
        self._window_cache: Dict[int, Tuple[float, float]] = {}

    def _get_window_params(self, cycle_idx: int) -> Tuple[float, float]:
        if cycle_idx not in self._window_cache:
            sign = -1.0 if self.rng.random() < 0.5 else 1.0
            amp = float(self.rng.uniform(self.cfg.steer_min_amp, self.cfg.steer_max_amp))
            # En modo intensificado aplicamos aceleracion moderada [0.45, 0.60]
            thr_floor = (
                float(self.rng.uniform(self.cfg.force_throttle_min, min(0.65, self.cfg.force_throttle_min + 0.15)))
                if self.cfg.force_throttle_min > 0.0
                else 0.0
            )
            self._window_cache[cycle_idx] = (sign * amp, thr_floor)
        return self._window_cache[cycle_idx]

    def phase_at(self, active_tick: int) -> str:
        if not self.cfg.enabled or self.cycle_len <= 0:
            return "normal"
        pos = active_tick % self.cycle_len
        if pos < self.cfg.normal_ticks:
            return "normal"
        if pos < self.cfg.normal_ticks + self.cfg.perturb_ticks:
            return "perturb"
        return "recovery"

    def apply(
        self,
        active_tick: int,
        throttle: float,
        steer: float,
        brake: float,
    ) -> Tuple[float, float, float, str, float]:
        """Devuelve (throttle_out, steer_out, brake_out, phase, applied_steer_delta)."""
        phase = self.phase_at(active_tick)
        if phase != "perturb":
            return float(throttle), float(steer), float(brake), phase, 0.0

        cycle_idx = active_tick // self.cycle_len
        steer_val, thr_floor = self._get_window_params(cycle_idx)

        if self.cfg.mode == "intensified":
            # Perturbacion severa estilo generacion DAgger: fuerza amplitud directa de hasta +/-0.40
            # y mantiene traccion moderada durante los 4 ticks.
            out_steer = float(np.clip(steer_val, -1.0, 1.0))
            out_throttle = float(np.clip(max(throttle, thr_floor), 0.0, 1.0))
            out_brake = 0.0 if self.cfg.disable_brake else float(brake)
        else:
            # Perturbacion estandar: inyeccion controlada (offset sobre comando del modelo)
            out_steer = float(np.clip(steer + steer_val, -1.0, 1.0))
            out_throttle = float(throttle)
            out_brake = float(brake)

        return out_throttle, out_steer, out_brake, phase, float(steer_val)


class ExpertHandoverController:
    """Controlador experto (Pure Pursuit sobre waypoints ideales + PID longitudinal)
    para acelerar limpiamente el vehiculo hasta `target_speed_kmh` antes del handover en T3.
    """

    def __init__(
        self,
        target_speed_kmh: float,
        wheelbase_m: float = 2.875,
        max_steer_rad: float = 1.05,
        dt: float = 0.1,
    ):
        self.target_speed_kmh = float(target_speed_kmh)
        self.wheelbase_m = float(wheelbase_m)
        self.max_steer_rad = float(max_steer_rad)
        self.dt = float(dt)
        self.err_int = 0.0
        self.prev_err = 0.0

    def compute(
        self,
        ego_x: float,
        ego_y: float,
        ego_yaw_deg: float,
        speed_kmh: float,
        waypoints: List[RouteWaypoint],
        nearest_idx: int,
    ) -> Tuple[float, float, float]:
        n = len(waypoints)
        ld = float(np.clip(5.0 + 0.28 * speed_kmh, 6.0, 18.0))
        acc = 0.0
        target_wp = waypoints[nearest_idx % n]
        for step in range(1, min(60, n)):
            i0 = (nearest_idx + step - 1) % n
            i1 = (nearest_idx + step) % n
            acc += math.hypot(
                waypoints[i1].x - waypoints[i0].x, waypoints[i1].y - waypoints[i0].y
            )
            target_wp = waypoints[i1]
            if acc >= ld:
                break

        dx = target_wp.x - ego_x
        dy = target_wp.y - ego_y
        yaw_rad = math.radians(ego_yaw_deg)
        # Marco ego CARLA: x_fwd a lo largo de (cos, sin), y_right a lo largo de (-sin, cos)
        x_fwd = dx * math.cos(yaw_rad) + dy * math.sin(yaw_rad)
        y_right = -dx * math.sin(yaw_rad) + dy * math.cos(yaw_rad)

        tx_rear = max(x_fwd + 0.5 * self.wheelbase_m, 1.0)
        curvature = (2.0 * y_right) / max(tx_rear * tx_rear + y_right * y_right, 1.0)
        steer_rad = math.atan(self.wheelbase_m * curvature)
        steer = float(np.clip(steer_rad / self.max_steer_rad, -1.0, 1.0))

        # PID agresivo pero limpio para alcanzar rapidamente hasta 100 km/h
        err_ms = (self.target_speed_kmh - speed_kmh) / 3.6
        self.err_int = float(np.clip(self.err_int + err_ms * self.dt, -3.0, 3.0))
        de = (err_ms - self.prev_err) / max(self.dt, 1e-3)
        self.prev_err = err_ms

        u = 0.65 * err_ms + 0.15 * self.err_int + 0.03 * de
        if u >= 0.0:
            throttle = float(np.clip(u, 0.0, 1.0))
            brake = 0.0
        else:
            throttle = 0.0
            brake = float(np.clip(-u * 0.7, 0.0, 0.8))
        return throttle, steer, brake


def generate_episodes(
    route: ClosedLoopRoute,
    test_id: str,
    num_episodes: int = 225,
    base_seed: int = 10200,
    goal_offset_m: float = 12.0,
) -> List[EpisodeSpec]:
    """Genera la lista determinista de configuraciones de episodio para un test (T0..T4)."""
    test_id = str(test_id)
    episodes: List[EpisodeSpec] = []

    if test_id == "T0":
        shifted_wps, goal_idx = route.shifted_from(route.nominal_idx, goal_offset_m=goal_offset_m)
        sx, sy, sz, syaw = compute_perturbed_spawn(shifted_wps[0], 0.0, 0.0)
        for ep in range(num_episodes):
            episodes.append(
                EpisodeSpec(
                    test_id="T0",
                    episode_idx=ep,
                    seed=base_seed + ep,
                    start_idx=route.nominal_idx,
                    spawn_x=sx,
                    spawn_y=sy,
                    spawn_z=sz,
                    spawn_yaw_deg=syaw,
                    lateral_offset_m=0.0,
                    yaw_error_deg=0.0,
                    sector_name="nominal",
                    target_init_speed_kmh=0.0,
                    goal_offset_m=goal_offset_m,
                    waypoints=shifted_wps,
                    goal_idx=goal_idx,
                    condition_tag="lat=0.0m_yaw=0.0deg",
                )
            )
        return episodes

    if test_id == "T1":
        shifted_wps, goal_idx = route.shifted_from(route.nominal_idx, goal_offset_m=goal_offset_m)
        grid = [
            (lat, yaw)
            for lat in T1_LATERAL_OFFSETS_M
            for yaw in T1_YAW_ERRORS_DEG
        ]  # 15 combinaciones exactas
        for ep in range(num_episodes):
            lat, yaw = grid[ep % len(grid)]
            sx, sy, sz, syaw = compute_perturbed_spawn(shifted_wps[0], lat, yaw)
            episodes.append(
                EpisodeSpec(
                    test_id="T1",
                    episode_idx=ep,
                    seed=base_seed + 1000 + ep,
                    start_idx=route.nominal_idx,
                    spawn_x=sx,
                    spawn_y=sy,
                    spawn_z=sz,
                    spawn_yaw_deg=syaw,
                    lateral_offset_m=float(lat),
                    yaw_error_deg=float(yaw),
                    sector_name="nominal",
                    target_init_speed_kmh=0.0,
                    goal_offset_m=goal_offset_m,
                    waypoints=shifted_wps,
                    goal_idx=goal_idx,
                    condition_tag=f"lat={lat:+.1f}m_yaw={yaw:+.1f}deg",
                )
            )
        return episodes

    if test_id == "T2":
        sector_configs = []
        for idx_i, start_idx in enumerate(route.t2_start_indices):
            shifted_wps, goal_idx = route.shifted_from(start_idx, goal_offset_m=goal_offset_m)
            sx, sy, sz, syaw = compute_perturbed_spawn(shifted_wps[0], 0.0, 0.0)
            sector_configs.append((f"random_{idx_i + 1}", start_idx, shifted_wps, goal_idx, sx, sy, sz, syaw))

        for ep in range(num_episodes):
            sec_name, start_idx, shifted_wps, goal_idx, sx, sy, sz, syaw = sector_configs[
                ep % len(sector_configs)
            ]
            episodes.append(
                EpisodeSpec(
                    test_id="T2",
                    episode_idx=ep,
                    seed=base_seed + 2000 + ep,
                    start_idx=start_idx,
                    spawn_x=sx,
                    spawn_y=sy,
                    spawn_z=sz,
                    spawn_yaw_deg=syaw,
                    lateral_offset_m=0.0,
                    yaw_error_deg=0.0,
                    sector_name=sec_name,
                    target_init_speed_kmh=0.0,
                    goal_offset_m=goal_offset_m,
                    waypoints=shifted_wps,
                    goal_idx=goal_idx,
                    condition_tag=sec_name,
                )
            )
        return episodes

    if test_id == "T3":
        shifted_wps, goal_idx = route.shifted_from(route.t3_runup_idx, goal_offset_m=goal_offset_m)
        sx, sy, sz, syaw = compute_perturbed_spawn(shifted_wps[0], 0.0, 0.0)
        for ep in range(num_episodes):
            v_tgt = float(T3_TARGET_SPEEDS_KMH[ep % len(T3_TARGET_SPEEDS_KMH)])
            episodes.append(
                EpisodeSpec(
                    test_id="T3",
                    episode_idx=ep,
                    seed=base_seed + 3000 + ep,
                    start_idx=route.t3_runup_idx,
                    spawn_x=sx,
                    spawn_y=sy,
                    spawn_z=sz,
                    spawn_yaw_deg=syaw,
                    lateral_offset_m=0.0,
                    yaw_error_deg=0.0,
                    sector_name="t3_runup",
                    target_init_speed_kmh=v_tgt,
                    goal_offset_m=goal_offset_m,
                    waypoints=shifted_wps,
                    goal_idx=goal_idx,
                    condition_tag=f"v0={int(v_tgt)}kmh",
                )
            )
        return episodes

    if test_id in ("T4_std", "T4_int"):
        shifted_wps, goal_idx = route.shifted_from(route.nominal_idx, goal_offset_m=goal_offset_m)
        sx, sy, sz, syaw = compute_perturbed_spawn(shifted_wps[0], 0.0, 0.0)
        if test_id == "T4_std":
            p_cfg = PerturbationConfig(
                enabled=True,
                mode="standard",
                normal_ticks=80,
                perturb_ticks=4,
                recovery_ticks=10,
                steer_min_amp=0.15,
                steer_max_amp=0.25,
                force_throttle_min=0.0,
                disable_brake=False,
            )
            seed_off = 4000
        else:
            p_cfg = PerturbationConfig(
                enabled=True,
                mode="intensified",
                normal_ticks=80,
                perturb_ticks=4,
                recovery_ticks=10,
                steer_min_amp=0.30,
                steer_max_amp=0.40,
                force_throttle_min=0.45,
                disable_brake=True,
            )
            seed_off = 5000

        for ep in range(num_episodes):
            episodes.append(
                EpisodeSpec(
                    test_id=test_id,
                    episode_idx=ep,
                    seed=base_seed + seed_off + ep,
                    start_idx=route.nominal_idx,
                    spawn_x=sx,
                    spawn_y=sy,
                    spawn_z=sz,
                    spawn_yaw_deg=syaw,
                    lateral_offset_m=0.0,
                    yaw_error_deg=0.0,
                    sector_name="nominal",
                    target_init_speed_kmh=0.0,
                    goal_offset_m=goal_offset_m,
                    waypoints=shifted_wps,
                    goal_idx=goal_idx,
                    perturbation=p_cfg,
                    condition_tag=p_cfg.mode,
                )
            )
        return episodes

    raise ValueError(f"test_id desconocido: {test_id}. Usa T0, T1, T2, T3, T4_std o T4_int.")
