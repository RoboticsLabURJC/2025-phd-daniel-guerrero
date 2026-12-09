#!/usr/bin/env python3
"""Evaluador de metricas, sensores con agrupacion temporal y agregador sin sesgo (Week 102).

Reglas implementadas:
  - Colisiones: sensor.other.collision con impulse > 0.1 y recovery_gap_s = 1.0 s.
  - Invasiones de carril: sensor.other.lane_invasion con recovery_gap_s = 0.5 s:
      * Metrica principal: marcas tipo 'Broken'.
      * Metrica exploratoria: marcas tipo 'NONE'.
  - Dev Mean (m): MAE de la distancia perpendicular al segmento mas cercano de la polilinea ideal.
  - Speed (km/h): velocidad escalar media durante los ticks activos del modelo.
  - Agregacion sin sesgo:
      * Successful Runs (%): sobre N total.
      * Collisions, Lane Inv. (Broken), Lane Inv. (NONE), Speed, Dev Mean: promediadas
        EXCLUSIVAMENTE sobre episodios con goal_reached == 1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from route_builder import RouteWaypoint


class TemporalEpisodeGrouper:
    """Agrupa eventos consecutivos separados por menos de `recovery_gap_s` como 1 unico episodio."""

    def __init__(self, recovery_gap_s: float):
        self.recovery_gap_s = float(recovery_gap_s)
        self.count: int = 0
        self.last_event_time: Optional[float] = None
        self.raw_events: int = 0
        self.episode_timestamps: List[float] = []

    def reset(self):
        self.count = 0
        self.last_event_time = None
        self.raw_events = 0
        self.episode_timestamps.clear()

    def register(self, sim_time_s: float) -> bool:
        """Registra un evento en `sim_time_s`. Devuelve True si abre un nuevo episodio."""
        self.raw_events += 1
        t = float(sim_time_s)
        if self.last_event_time is None or (t - self.last_event_time) >= self.recovery_gap_s:
            self.count += 1
            self.episode_timestamps.append(t)
            self.last_event_time = t
            return True
        # Sigue dentro del mismo episodio; actualizamos ultimo contacto para exigir
        # `recovery_gap_s` continuos SIN eventos antes de abrir uno nuevo.
        self.last_event_time = t
        return False


def point_to_polyline_distance(
    px: float, py: float, poly_xy: np.ndarray
) -> Tuple[float, int]:
    """Calcula la distancia perpendicular minima desde (px, py) al segmento mas cercano
    de la polilinea `poly_xy` (shape [N, 2]) y el indice del segmento mas cercano.
    """
    a = poly_xy[:-1]  # [M, 2]
    b = poly_xy[1:]  # [M, 2]
    ab = b - a
    ap = np.array([px, py], dtype=np.float64) - a
    ab_len2 = np.sum(ab * ab, axis=1)
    ab_len2_safe = np.where(ab_len2 > 1e-12, ab_len2, 1.0)
    t = np.clip(np.sum(ap * ab, axis=1) / ab_len2_safe, 0.0, 1.0)
    proj = a + ab * t[:, None]
    diffs = np.array([px, py], dtype=np.float64) - proj
    dists2 = np.sum(diffs * diffs, axis=1)
    best_seg = int(np.argmin(dists2))
    return float(math.sqrt(float(dists2[best_seg]))), best_seg


@dataclass
class EpisodeMetricsResult:
    test_id: str
    episode_idx: int
    seed: int
    condition_tag: str
    sector_name: str
    lateral_offset_m: float
    yaw_error_deg: float
    target_init_speed_kmh: float
    goal_reached: int  # 1 o 0
    termination_reason: str  # "goal_reached" | "timeout" | "stuck" | "offroad" | "handover_failed" | "error"
    collisions: int
    collisions_raw: int
    lane_inv_broken: int
    lane_inv_none: int
    speed_mean_kmh: float
    speed_max_kmh: float
    dev_mean_m: float
    dev_max_m: float
    progress_ratio: float
    distance_driven_m: float
    active_ticks: int
    active_duration_s: float
    handover_ticks: int
    handover_speed_kmh: float
    perturb_events: int
    wall_time_s: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "test_id": self.test_id,
            "episode_idx": self.episode_idx,
            "seed": self.seed,
            "condition_tag": self.condition_tag,
            "sector_name": self.sector_name,
            "lateral_offset_m": self.lateral_offset_m,
            "yaw_error_deg": self.yaw_error_deg,
            "target_init_speed_kmh": self.target_init_speed_kmh,
            "goal_reached": self.goal_reached,
            "termination_reason": self.termination_reason,
            "collisions": self.collisions,
            "collisions_raw": self.collisions_raw,
            "lane_inv_broken": self.lane_inv_broken,
            "lane_inv_none": self.lane_inv_none,
            "speed_mean_kmh": round(self.speed_mean_kmh, 4),
            "speed_max_kmh": round(self.speed_max_kmh, 4),
            "dev_mean_m": round(self.dev_mean_m, 4),
            "dev_max_m": round(self.dev_max_m, 4),
            "progress_ratio": round(self.progress_ratio, 4),
            "distance_driven_m": round(self.distance_driven_m, 3),
            "active_ticks": self.active_ticks,
            "active_duration_s": round(self.active_duration_s, 3),
            "handover_ticks": self.handover_ticks,
            "handover_speed_kmh": round(self.handover_speed_kmh, 3),
            "perturb_events": self.perturb_events,
            "wall_time_s": round(self.wall_time_s, 3),
        }


class EpisodeMetricsTracker:
    """Rastreador por episodio en tiempo real a 10 Hz."""

    def __init__(
        self,
        waypoints: List[RouteWaypoint],
        goal_idx: int,
        dt: float = 0.1,
        collision_impulse_thresh: float = 0.1,
        collision_recovery_gap_s: float = 1.0,
        lane_inv_recovery_gap_s: float = 0.5,
        goal_radius_m: float = 6.5,
        min_goal_progress_ratio: float = 0.80,
        offroad_max_dev_m: float = 8.0,
        stuck_speed_kmh: float = 0.5,
        stuck_max_s: float = 12.0,
        max_active_s: float = 220.0,
    ):
        self.waypoints = waypoints
        self.goal_idx = int(goal_idx)
        self.poly_xy = np.array([[w.x, w.y] for w in waypoints], dtype=np.float64)
        self.goal_xy = np.array(
            [waypoints[self.goal_idx].x, waypoints[self.goal_idx].y], dtype=np.float64
        )
        self.goal_s_m = max(float(waypoints[self.goal_idx].s_m), 1.0)

        self.dt = float(dt)
        self.collision_impulse_thresh = float(collision_impulse_thresh)
        self.goal_radius_m = float(goal_radius_m)
        self.min_goal_progress_ratio = float(min_goal_progress_ratio)
        self.offroad_max_dev_m = float(offroad_max_dev_m)
        self.stuck_speed_kmh = float(stuck_speed_kmh)
        self.stuck_max_ticks = int(round(stuck_max_s / dt))
        self.max_active_ticks = int(round(max_active_s / dt))

        self.collision_grouper = TemporalEpisodeGrouper(collision_recovery_gap_s)
        self.broken_grouper = TemporalEpisodeGrouper(lane_inv_recovery_gap_s)
        self.none_grouper = TemporalEpisodeGrouper(lane_inv_recovery_gap_s)

        self.active_ticks: int = 0
        self.speeds_kmh: List[float] = []
        self.devs_m: List[float] = []
        self.max_seg_idx: int = 0
        self.prev_xy: Optional[Tuple[float, float]] = None
        self.distance_driven_m: float = 0.0
        self.stuck_ticks: int = 0
        self.offroad_ticks: int = 0
        self.trajectory_xy: List[Tuple[float, float]] = []

    def reset_for_route(self, waypoints: List[RouteWaypoint], goal_idx: int):
        """Re-ancla la ruta (util en T3 justo tras el handover para fijar meta a -12m del handover)."""
        self.waypoints = waypoints
        self.goal_idx = int(goal_idx)
        self.poly_xy = np.array([[w.x, w.y] for w in waypoints], dtype=np.float64)
        self.goal_xy = np.array(
            [waypoints[self.goal_idx].x, waypoints[self.goal_idx].y], dtype=np.float64
        )
        self.goal_s_m = max(float(waypoints[self.goal_idx].s_m), 1.0)
        self.max_seg_idx = 0

    def process_collision(self, impulse_norm: float, sim_time_s: float) -> bool:
        if float(impulse_norm) > self.collision_impulse_thresh:
            return self.collision_grouper.register(sim_time_s)
        return False

    def process_lane_invasion(self, marking_names: Sequence[str], sim_time_s: float):
        """Clasifica marcas cruzadas: 'Broken' (principal) y 'NONE' (exploratoria)."""
        has_broken = False
        has_none = False
        for name in marking_names:
            upper = str(name).upper()
            # En CARLA LaneMarkingType.Broken -> "Broken" (evitar confundir con otros si no aplica)
            if upper == "BROKEN" or "BROKEN" in upper:
                has_broken = True
            if upper == "NONE":
                has_none = True
        if has_broken:
            self.broken_grouper.register(sim_time_s)
        if has_none:
            self.none_grouper.register(sim_time_s)

    def update_tick(
        self, ego_x: float, ego_y: float, speed_kmh: float, record_traj: bool = False
    ) -> Tuple[Optional[str], float, int]:
        """Actualiza metricas para un tick activo del modelo.

        Devuelve (termination_reason | None, dev_m, nearest_seg_idx).
        """
        self.active_ticks += 1
        self.speeds_kmh.append(float(speed_kmh))

        if self.prev_xy is not None:
            self.distance_driven_m += math.hypot(
                ego_x - self.prev_xy[0], ego_y - self.prev_xy[1]
            )
        self.prev_xy = (float(ego_x), float(ego_y))
        if record_traj:
            self.trajectory_xy.append((float(ego_x), float(ego_y)))

        dev_m, seg_idx = point_to_polyline_distance(ego_x, ego_y, self.poly_xy)
        self.devs_m.append(dev_m)

        # Avance monotono tolerante a saltos pequenos (evita marcar 100% al inicio por cercania al cierre)
        if seg_idx > self.max_seg_idx and (seg_idx - self.max_seg_idx) < max(40, len(self.waypoints) // 3):
            self.max_seg_idx = seg_idx

        progress_ratio = float(self.waypoints[self.max_seg_idx].s_m) / self.goal_s_m

        # 1) Meta alcanzada
        dist_to_goal = math.hypot(ego_x - float(self.goal_xy[0]), ego_y - float(self.goal_xy[1]))
        if progress_ratio >= self.min_goal_progress_ratio and (
            dist_to_goal <= self.goal_radius_m or self.max_seg_idx >= self.goal_idx
        ):
            return "goal_reached", dev_m, seg_idx

        # 2) Salida completa de calzada sin retorno (5 ticks seguidos > offroad_max_dev_m)
        if dev_m > self.offroad_max_dev_m:
            self.offroad_ticks += 1
            if self.offroad_ticks >= 5:
                return "offroad", dev_m, seg_idx
        else:
            self.offroad_ticks = 0

        # 3) Bloqueo / atascamiento (tras 3 s de arranque)
        if self.active_ticks > int(round(3.0 / self.dt)) and speed_kmh < self.stuck_speed_kmh:
            self.stuck_ticks += 1
            if self.stuck_ticks >= self.stuck_max_ticks:
                return "stuck", dev_m, seg_idx
        else:
            self.stuck_ticks = 0

        # 4) Timeout
        if self.active_ticks >= self.max_active_ticks:
            return "timeout", dev_m, seg_idx

        return None, dev_m, seg_idx

    @property
    def progress_ratio(self) -> float:
        return min(1.0, float(self.waypoints[self.max_seg_idx].s_m) / self.goal_s_m)


def aggregate_test_results(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Agrega resultados de un test aplicando estrictamente la regla sin sesgo (Week 102):
      - Successful Runs (%): sobre N total.
      - Resto de metricas: promediadas SOLO sobre episodios con goal_reached == 1.
    """
    n_total = len(results)
    if n_total == 0:
        return {
            "n_total": 0,
            "n_success": 0,
            "success_rate_pct": 0.0,
            "collisions_mean": None,
            "lane_inv_broken_mean": None,
            "lane_inv_none_mean": None,
            "speed_mean_kmh": None,
            "dev_mean_m": None,
            "progress_all_mean": 0.0,
        }

    succ = [r for r in results if int(r["goal_reached"]) == 1]
    n_succ = len(succ)
    success_rate_pct = 100.0 * (n_succ / float(n_total))
    progress_all_mean = float(np.mean([float(r.get("progress_ratio", 0.0)) for r in results]))

    if n_succ == 0:
        return {
            "n_total": n_total,
            "n_success": 0,
            "success_rate_pct": round(success_rate_pct, 2),
            "collisions_mean": None,
            "lane_inv_broken_mean": None,
            "lane_inv_none_mean": None,
            "speed_mean_kmh": None,
            "dev_mean_m": None,
            "progress_all_mean": round(progress_all_mean * 100.0, 2),
        }

    return {
        "n_total": n_total,
        "n_success": n_succ,
        "success_rate_pct": round(success_rate_pct, 2),
        "collisions_mean": round(float(np.mean([float(r["collisions"]) for r in succ])), 3),
        "lane_inv_broken_mean": round(float(np.mean([float(r["lane_inv_broken"]) for r in succ])), 3),
        "lane_inv_none_mean": round(float(np.mean([float(r["lane_inv_none"]) for r in succ])), 3),
        "speed_mean_kmh": round(float(np.mean([float(r["speed_mean_kmh"]) for r in succ])), 2),
        "dev_mean_m": round(float(np.mean([float(r["dev_mean_m"]) for r in succ])), 3),
        "progress_all_mean": round(progress_all_mean * 100.0, 2),
    }


def format_week102_markdown_table(
    model_name: str,
    map_name: str,
    summaries_by_test: Dict[str, Dict[str, Any]],
) -> str:
    """Genera la tabla comparativa en formato exacto Week 102 (Markdown)."""

    def _fmt(val: Optional[float], decimals: int = 2) -> str:
        if val is None:
            return "—"
        return f"{val:.{decimals}f}"

    lines = [
        f"### Resultados Benchmark de Robustez T0–T4 (Week 102) — `{model_name}` en `{map_name}`",
        "",
        "| Test | N | Successful Runs (%) | Collisions *(succ)* | Lane Inv. Broken *(succ)* | Lane Inv. NONE *(succ)* | Speed km/h *(succ)* | Dev Mean m *(succ)* | Progreso Medio Total (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for tid, s in summaries_by_test.items():
        lines.append(
            f"| **{tid}** | {s['n_total']} ({s['n_success']} ok) "
            f"| **{s['success_rate_pct']:.2f}%** "
            f"| {_fmt(s['collisions_mean'], 2)} "
            f"| {_fmt(s['lane_inv_broken_mean'], 2)} "
            f"| {_fmt(s['lane_inv_none_mean'], 2)} "
            f"| {_fmt(s['speed_mean_kmh'], 2)} "
            f"| {_fmt(s['dev_mean_m'], 3)} "
            f"| {s['progress_all_mean']:.1f}% |"
        )
    lines.append("")
    lines.append(
        "> *Nota metodológica:* `Successful Runs (%)` se calcula sobre `N` total; "
        "`Collisions`, `Lane Inv. Broken`, `Lane Inv. NONE`, `Speed` y `Dev Mean` "
        "se promedian exclusivamente sobre episodios exitosos (`goal_reached == 1`)."
    )
    return "\n".join(lines)
