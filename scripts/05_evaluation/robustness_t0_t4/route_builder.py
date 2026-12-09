#!/usr/bin/env python3
"""Construccion determinista de circuitos cerrados de referencia en CARLA (Town02 / Town04).

Extrae la polilinea ideal del carril derecho del circuito exterior, calcula longitud de arco,
vectores tangente/derecho, puntos de inicio distribuidos para T2, zona de meta (10-15 m antes
del inicio) y tramo recto de aceleracion para el handover de velocidad de T3.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class RouteWaypoint:
    x: float
    y: float
    z: float
    yaw_deg: float
    s_m: float  # Longitud de arco acumulada desde el inicio del circuito
    is_junction: bool = False

    def forward_vec(self) -> Tuple[float, float]:
        rad = math.radians(self.yaw_deg)
        return math.cos(rad), math.sin(rad)

    def right_vec(self) -> Tuple[float, float]:
        # En el sistema left-handed de CARLA (UE4): yaw crece hacia +Y (derecha).
        # Para yaw=0 (+X adelante), el vector derecho es (0, +1).
        rad = math.radians(self.yaw_deg)
        return -math.sin(rad), math.cos(rad)


@dataclass
class ClosedLoopRoute:
    map_name: str
    waypoints: List[RouteWaypoint]
    total_length_m: float
    nominal_idx: int
    t2_start_indices: List[int]
    t3_runup_idx: int

    def shifted_from(self, start_idx: int, goal_offset_m: float = 12.0) -> Tuple[List[RouteWaypoint], int]:
        """Reorganiza circularmente el circuito comenzando en start_idx.

        Devuelve (waypoints_reordenados, goal_idx) donde goal_idx esta situado
        aproximadamente `goal_offset_m` (10-15 m) antes del punto de partida,
        garantizando exactamente la misma longitud recorrida para cualquier inicio.
        """
        n = len(self.waypoints)
        start_idx = int(start_idx) % n
        ordered_raw = self.waypoints[start_idx:] + self.waypoints[:start_idx]

        reindexed: List[RouteWaypoint] = []
        acc_s = 0.0
        for i, wp in enumerate(ordered_raw):
            if i > 0:
                prev = ordered_raw[i - 1]
                acc_s += math.hypot(wp.x - prev.x, wp.y - prev.y)
            reindexed.append(
                RouteWaypoint(
                    x=wp.x,
                    y=wp.y,
                    z=wp.z,
                    yaw_deg=wp.yaw_deg,
                    s_m=acc_s,
                )
            )

        # Seleccionar el ultimo waypoint cuya distancia restante hasta el cierre sea >= goal_offset_m
        close_seg = math.hypot(
            reindexed[0].x - reindexed[-1].x, reindexed[0].y - reindexed[-1].y
        )
        loop_len = acc_s + close_seg
        target_goal_s = max(0.0, loop_len - float(goal_offset_m))

        goal_idx = len(reindexed) - 1
        for i in range(len(reindexed) - 1, 0, -1):
            if reindexed[i].s_m <= target_goal_s:
                goal_idx = i
                break

        return reindexed, goal_idx

    def xy_array(self) -> np.ndarray:
        return np.array([[w.x, w.y] for w in self.waypoints], dtype=np.float64)


def _normalize_angle_deg(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def _pick_outer_perimeter_next(
    curr_wp,
    next_wps,
    center_xy: Tuple[float, float],
    prefer_cw: bool = True,
):
    """En intersecciones en T del perimetro exterior (Town02 / Town04), elige la rama
    que mantiene el vehiculo sobre el contorno externo del mapa.

    Criterio geometrico:
      - En Town02, recorrer el anillo exterior en sentido horario (o antihorario) implica
        NO entrar hacia las calles interiores que apuntan hacia `center_xy`.
      - Priorizamos la rama con mayor distancia al centro del mapa (proyectada 12 m adelante)
        y con cambio de rumbo consistente con el perimetro exterior.
    """
    if len(next_wps) == 1:
        return next_wps[0]

    cx, cy = center_xy
    curr_yaw = curr_wp.transform.rotation.yaw
    best_wp = next_wps[0]
    best_score = -1e18

    for cand in next_wps:
        # Avanzar unos metros por la rama candidata para saber si entra al centro o sigue el borde
        probe = cand
        for _ in range(6):
            nxt = probe.next(2.0)
            if not nxt:
                break
            # Elegir el mas recto dentro de la sonda
            pyaw = probe.transform.rotation.yaw
            probe = min(
                nxt,
                key=lambda w: abs(_normalize_angle_deg(w.transform.rotation.yaw - pyaw)),
            )

        loc = probe.transform.location
        # Distancia al centro del mapa (cuanto mayor, mas exterior)
        dist_center = math.hypot(loc.x - cx, loc.y - cy)
        # Penalizacion suave si hace un giro brusco hacia el interior
        dyaw = _normalize_angle_deg(cand.transform.rotation.yaw - curr_yaw)
        # En coordenadas UE4 (Y hacia abajo/sur): sentido horario tiene dyaw >= 0 en esquinas
        turn_bonus = 0.0
        if prefer_cw and dyaw < -25.0:
            turn_bonus = -15.0
        elif (not prefer_cw) and dyaw > 25.0:
            turn_bonus = -15.0

        # Evitar salidas/ramales a carriles de servicio estrechos si hay continuacion recta exterior
        straight_bonus = 2.0 if abs(dyaw) < 15.0 else 0.0
        score = dist_center + turn_bonus + straight_bonus
        if score > best_score:
            best_score = score
            best_wp = cand

    return best_wp


def _find_longest_straight_index(waypoints: List[RouteWaypoint], window_m: float = 120.0) -> int:
    """Encuentra el indice donde comienza la recta mas larga (ideal para el run-up de T3 a 100 km/h)."""
    n = len(waypoints)
    best_idx = 0
    best_len = -1.0

    for i in range(n):
        base_yaw = waypoints[i].yaw_deg
        acc = 0.0
        j = i
        steps = 0
        while steps < n:
            nxt = (j + 1) % n
            dyaw = abs(_normalize_angle_deg(waypoints[nxt].yaw_deg - base_yaw))
            if dyaw > 8.0:
                break
            acc += math.hypot(
                waypoints[nxt].x - waypoints[j].x, waypoints[nxt].y - waypoints[j].y
            )
            j = nxt
            steps += 1
        if acc > best_len:
            best_len = acc
            best_idx = i

    return best_idx


def _select_t2_indices_on_straights(
    waypoints: List[RouteWaypoint], nominal_idx: int
) -> List[int]:
    """Selecciona 3 sectores distribuidos (~0%, ~33%, ~66% del circuito) ajustados a tramos rectos."""
    n = len(waypoints)
    targets = [
        nominal_idx % n,
        (nominal_idx + n // 3) % n,
        (nominal_idx + (2 * n) // 3) % n,
    ]
    refined = []
    for t_idx in targets:
        # Buscar en una ventana local (+/- 20 waypoints) el punto con menor curvatura y fuera de cruces
        best_k = t_idx
        best_score = 1e9
        for delta in range(-20, 21):
            k = (t_idx + delta) % n
            k_prev = (k - 4) % n
            k_next = (k + 4) % n
            curv = abs(
                _normalize_angle_deg(waypoints[k_next].yaw_deg - waypoints[k_prev].yaw_deg)
            )
            junc_pen = 500.0 if any(waypoints[(k + o) % n].is_junction for o in range(-2, 4)) else 0.0
            score = curv + junc_pen + 0.05 * abs(delta)
            if score < best_score:
                best_score = score
                best_k = k
        refined.append(best_k)
    return refined


def build_closed_loop_from_carla_map(
    carla_map,
    map_name: str,
    step_m: float = 2.0,
    max_steps: int = 2500,
    world=None,
) -> ClosedLoopRoute:
    """Traza el circuito cerrado exterior del mapa activo en CARLA (Town02_Opt o Town04_Opt)."""
    import carla  # Import local para permitir tests unitarios sin CARLA

    map_lower = map_name.lower()

    # Calcular centro geometrico de todos los carriles de conduccion del mapa
    all_wps = carla_map.generate_waypoints(5.0)
    driving_wps = [w for w in all_wps if w.lane_type == carla.LaneType.Driving]
    xs = [w.transform.location.x for w in driving_wps]
    ys = [w.transform.location.y for w in driving_wps]
    center_xy = (float(np.mean(xs)), float(np.mean(ys)))

    if "town02" in map_lower:
        # En Town02, el perimetro exterior norte esta cerca de y ~ 105 (min Y),
        # y el sentido horario en el carril derecho circula hacia +X en la recta norte.
        # Buscamos un waypoint en la recta norte exterior con yaw cercano a 0 deg (+X).
        min_y = min(ys)
        candidates = [
            w
            for w in driving_wps
            if w.transform.location.y <= min_y + 8.0
            and abs(_normalize_angle_deg(w.transform.rotation.yaw - 0.0)) < 25.0
            and not w.is_junction
        ]
        if not candidates:
            # Fallback: cualquier carril exterior en el borde norte
            candidates = [
                w
                for w in driving_wps
                if w.transform.location.y <= min_y + 12.0 and not w.is_junction
            ]
        # Elegir el punto en el tercio oeste de la recta norte (para tener recta larga por delante)
        candidates.sort(key=lambda w: w.transform.location.x)
        start_wp = candidates[len(candidates) // 4]
        prefer_cw = True
    elif "town04" in map_lower:
        # En Town04, usar el carril central validado de la autopista en forma de 8 (~3,000 m)
        seed_loc = carla.Location(x=225.34, y=-371.13, z=0.28)
        start_wp = carla_map.get_waypoint(
            seed_loc, project_to_road=True, lane_type=carla.LaneType.Driving
        )
        prefer_cw = False
    else:
        # Generico: waypoint mas lejano al centro del mapa
        start_wp = max(
            [w for w in driving_wps if not w.is_junction],
            key=lambda w: math.hypot(
                w.transform.location.x - center_xy[0],
                w.transform.location.y - center_xy[1],
            ),
        )
        prefer_cw = True

    traced: List[RouteWaypoint] = []
    curr = start_wp
    start_loc = start_wp.transform.location
    start_yaw = start_wp.transform.rotation.yaw
    acc_s = 0.0

    for step in range(max_steps):
        loc = curr.transform.location
        yaw = curr.transform.rotation.yaw
        if step > 0:
            prev = traced[-1]
            acc_s += math.hypot(loc.x - prev.x, loc.y - prev.y)
        traced.append(
            RouteWaypoint(
                x=float(loc.x),
                y=float(loc.y),
                z=float(loc.z),
                yaw_deg=float(yaw),
                s_m=float(acc_s),
                is_junction=bool(curr.is_junction),
            )
        )

        # Criterio de cierre del bucle
        if acc_s > 150.0:
            dist_to_start = math.hypot(loc.x - start_loc.x, loc.y - start_loc.y)
            dyaw_start = abs(_normalize_angle_deg(yaw - start_yaw))
            if dist_to_start <= max(step_m * 1.8, 3.5) and dyaw_start < 30.0:
                break

        nxt_list = curr.next(step_m)
        if not nxt_list:
            break
        if "town04" in map_lower:
            # En autopista de Town04, seguir siempre la continuacion mas recta en el mismo carril de autopista
            cyaw = curr.transform.rotation.yaw
            curr = min(
                nxt_list,
                key=lambda w: abs(_normalize_angle_deg(w.transform.rotation.yaw - cyaw))
                + (0.0 if w.lane_id == curr.lane_id else 5.0),
            )
        else:
            curr = _pick_outer_perimeter_next(curr, nxt_list, center_xy, prefer_cw=prefer_cw)

    if len(traced) < 50:
        raise RuntimeError(
            f"No se pudo trazar un circuito cerrado valido en {map_name} (solo {len(traced)} wps)."
        )

    # Evitar duplicar el ultimo punto si quedo practicamente encima del primero
    close_dist = math.hypot(
        traced[-1].x - traced[0].x, traced[-1].y - traced[0].y
    )
    if close_dist < 0.5 * step_m and len(traced) > 2:
        traced.pop()
        close_dist = math.hypot(
            traced[-1].x - traced[0].x, traced[-1].y - traced[0].y
        )

    total_length_m = traced[-1].s_m + close_dist
    nominal_idx = 0
    # Si tenemos acceso al mundo CARLA, elegir el primer punto recto cercano donde las 15 celdas
    # del grid T1 ([-1.8..+1.8]m x [-15..+15]deg) hagan spawn limpio sin chocar con farolas/muros.
    if world is not None:
        bp_ego = world.get_blueprint_library().find("vehicle.tesla.model3")
        offsets = (-1.8, -0.9, 0.0, 0.9, 1.8)
        yaws = (-15.0, 0.0, 15.0)
        for cand_idx in range(0, min(80, len(traced)), 2):
            wp_c = traced[cand_idx]
            if wp_c.is_junction:
                continue
            rx, ry = wp_c.right_vec()
            all_ok = True
            for lat in offsets:
                for dyaw in yaws:
                    sx = wp_c.x + lat * rx
                    sy = wp_c.y + lat * ry
                    sz = wp_c.z + 0.35
                    syaw = (wp_c.yaw_deg + dyaw + 180.0) % 360.0 - 180.0
                    act = world.try_spawn_actor(
                        bp_ego,
                        carla.Transform(
                            carla.Location(sx, sy, sz), carla.Rotation(yaw=syaw)
                        ),
                    )
                    if act is None:
                        all_ok = False
                        break
                    act.destroy()
                    world.tick()
                if not all_ok:
                    break
            if all_ok:
                nominal_idx = cand_idx
                break

    t2_indices = _select_t2_indices_on_straights(traced, nominal_idx)
    t3_runup_idx = _find_longest_straight_index(traced)

    return ClosedLoopRoute(
        map_name=map_name,
        waypoints=traced,
        total_length_m=float(total_length_m),
        nominal_idx=nominal_idx,
        t2_start_indices=t2_indices,
        t3_runup_idx=t3_runup_idx,
    )


def build_synthetic_rectangle_route(
    width_m: float = 200.0, height_m: float = 150.0, step_m: float = 2.0
) -> ClosedLoopRoute:
    """Circuito rectangular cerrado sintetico para tests unitarios offline sin CARLA."""
    pts: List[Tuple[float, float, float]] = []
    # Lado norte (+X, yaw=0)
    for x in np.arange(0.0, width_m, step_m):
        pts.append((float(x), 0.0, 0.0))
    # Lado este (+Y, yaw=90)
    for y in np.arange(0.0, height_m, step_m):
        pts.append((float(width_m), float(y), 90.0))
    # Lado sur (-X, yaw=180)
    for x in np.arange(width_m, 0.0, -step_m):
        pts.append((float(x), float(height_m), 180.0))
    # Lado oeste (-Y, yaw=-90)
    for y in np.arange(height_m, 0.0, -step_m):
        pts.append((0.0, float(y), -90.0))

    wps: List[RouteWaypoint] = []
    acc = 0.0
    for i, (x, y, yaw) in enumerate(pts):
        if i > 0:
            acc += math.hypot(x - pts[i - 1][0], y - pts[i - 1][1])
        wps.append(RouteWaypoint(x=x, y=y, z=0.3, yaw_deg=yaw, s_m=acc))

    close_d = math.hypot(wps[-1].x - wps[0].x, wps[-1].y - wps[0].y)
    t2_indices = _select_t2_indices_on_straights(wps, 0)
    return ClosedLoopRoute(
        map_name="SyntheticRect",
        waypoints=wps,
        total_length_m=float(acc + close_d),
        nominal_idx=0,
        t2_start_indices=t2_indices,
        t3_runup_idx=0,
    )


def save_route_verification_plot(
    route: ClosedLoopRoute,
    out_path: str,
    carla_map=None,
) -> str:
    """Guarda un mapa PNG de verificacion del circuito con puntos T0, T2, meta y T3."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 8), dpi=140)

    if carla_map is not None:
        all_wps = carla_map.generate_waypoints(3.0)
        bg_x = [w.transform.location.x for w in all_wps]
        bg_y = [w.transform.location.y for w in all_wps]
        ax.scatter(bg_x, bg_y, s=2, c="#cccccc", label="Red vial completa")

    xy = route.xy_array()
    ax.plot(xy[:, 0], xy[:, 1], color="#1b9e77", linewidth=2.5, label=f"Circuito ({route.total_length_m:.1f} m)")

    # Flechas de direccion cada ~25 waypoints
    step_arrow = max(1, len(route.waypoints) // 16)
    for idx in range(0, len(route.waypoints), step_arrow):
        wp = route.waypoints[idx]
        fx, fy = wp.forward_vec()
        ax.annotate(
            "",
            xy=(wp.x + fx * 6.0, wp.y + fy * 6.0),
            xytext=(wp.x, wp.y),
            arrowprops=dict(arrowstyle="->", color="#006d2c", lw=1.5),
        )

    # Inicio nominal T0 y su meta a 12 m antes
    shifted_t0, goal_t0 = route.shifted_from(route.nominal_idx, goal_offset_m=12.0)
    ax.scatter([shifted_t0[0].x], [shifted_t0[0].y], s=120, c="#d95f02", marker="o", zorder=6, label="T0 Nominal Start")
    ax.scatter([shifted_t0[goal_t0].x], [shifted_t0[goal_t0].y], s=130, c="#e7298a", marker="*", zorder=6, label="T0 Goal (-12m)")

    # Puntos T2
    t2_colors = ["#7570b3", "#386cb0", "#66a61e"]
    for i, idx in enumerate(route.t2_start_indices):
        wp = route.waypoints[idx]
        ax.scatter([wp.x], [wp.y], s=95, c=t2_colors[i % len(t2_colors)], marker="s", zorder=7, label=f"T2 random_{i+1}")

    # Punto de run-up T3
    wp_t3 = route.waypoints[route.t3_runup_idx]
    ax.scatter([wp_t3.x], [wp_t3.y], s=110, c="#e6ab02", marker="^", zorder=7, label="T3 Run-up Start")

    ax.invert_yaxis()  # Vista superior intuitiva en coordenadas CARLA UE4 (+Y hacia abajo)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"Verificacion Circuito Cerrado T0-T4: {route.map_name} ({len(route.waypoints)} wps, {route.total_length_m:.1f} m)")
    ax.set_xlabel("X CARLA (m)")
    ax.set_ylabel("Y CARLA (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)
    return out_path
