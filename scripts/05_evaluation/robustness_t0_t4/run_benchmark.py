#!/usr/bin/env python3
"""Orquestador headless del Benchmark de Robustez T0-T4 (protocolo Week 102) en CARLA.

Ejecuta episodios deterministas a 10 Hz (fixed_delta_seconds=0.1, sensor_tick=0.1) sobre
un circuito cerrado (Town02_Opt por defecto, parametrizable a Town04_Opt), limpia actores
entre episodios evitando fugas de memoria, guarda resultados incrementalmente (--resume)
y exporta las tablas comparativas en CSV y Markdown con el formato de la Week 102.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import queue
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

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

from metrics_evaluator import (  # noqa: E402
    EpisodeMetricsResult,
    EpisodeMetricsTracker,
    aggregate_test_results,
    format_week102_markdown_table,
    point_to_polyline_distance,
)
from policy_adapters import BasePolicyAdapter, CanonicalBEVWaypointsAdapter  # noqa: E402
from route_builder import (  # noqa: E402
    ClosedLoopRoute,
    build_closed_loop_from_carla_map,
    save_route_verification_plot,
)
from scenarios_t0_t4 import (  # noqa: E402
    EpisodeSpec,
    ExpertHandoverController,
    OnlinePerturbationInjector,
    generate_episodes,
)


DEFAULT_MODEL_PATH = (
    "/home/daniel/code/2025-phd-daniel-guerrero/models/bev/"
    "modelo_resnet18_bench2drive_lanefollow_waypoints_bev_best.pth"
)
DEFAULT_OUT_ROOT = "/home/daniel/code/2025-phd-daniel-guerrero/results/robustness_t0_t4"


def _carla_rgb_to_numpy(image) -> np.ndarray:
    arr = np.frombuffer(image.raw_data, dtype=np.uint8).reshape((image.height, image.width, 4))
    # CARLA entrega BGRA -> RGB contiguo
    return np.ascontiguousarray(arr[:, :, 2::-1])


def _destroy_actors_safely(world, actors: List[Any]):
    for actor in reversed(actors):
        if actor is None:
            continue
        try:
            if hasattr(actor, "stop"):
                actor.stop()
        except Exception:
            pass
        try:
            if actor.is_alive:
                actor.destroy()
        except Exception:
            pass
    try:
        world.tick()
    except Exception:
        pass


def _load_completed_episodes(jsonl_path: str) -> Dict[Tuple[str, int], Dict[str, Any]]:
    completed: Dict[Tuple[str, int], Dict[str, Any]] = {}
    if not os.path.isfile(jsonl_path):
        return completed
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                completed[(str(rec["test_id"]), int(rec["episode_idx"]))] = rec
            except Exception:
                continue
    return completed


def _append_jsonl(jsonl_path: str, rec: Dict[str, Any]):
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()


def _save_episodes_csv(csv_path: str, records: List[Dict[str, Any]]):
    if not records:
        return
    fieldnames = list(records[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow(r)


def _save_diagnostic_trajectories_plot(
    route: ClosedLoopRoute,
    trajs_by_test: Dict[str, List[Tuple[str, int, List[Tuple[float, float]]]]],
    out_path: str,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tests = list(trajs_by_test.keys())
    if not tests:
        return
    cols = min(3, len(tests))
    rows = int(math.ceil(len(tests) / float(cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.8 * rows), dpi=130)
    axes_list = np.array(axes).reshape(-1) if hasattr(axes, "__len__") else [axes]
    route_xy = route.xy_array()

    for ax_idx, tid in enumerate(tests):
        ax = axes_list[ax_idx]
        ax.plot(route_xy[:, 0], route_xy[:, 1], color="#bbbbbb", lw=2.0, label="Ruta ideal")
        for tag, ok, traj in trajs_by_test[tid]:
            if not traj:
                continue
            arr = np.asarray(traj, dtype=np.float64)
            color = "#1b9e77" if ok == 1 else "#d95f02"
            alpha = 0.85 if ok == 1 else 0.55
            ax.plot(arr[:, 0], arr[:, 1], color=color, lw=1.3, alpha=alpha)
            ax.scatter([arr[-1, 0]], [arr[-1, 1]], s=18, c=color, zorder=5)
        ax.invert_yaxis()
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"{tid} (verde=ok, naranja=fallo)")
        ax.grid(True, alpha=0.25)

    for ax_idx in range(len(tests), len(axes_list)):
        axes_list[ax_idx].axis("off")

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def run_single_episode(
    world,
    route: ClosedLoopRoute,
    spec: EpisodeSpec,
    policy: BasePolicyAdapter,
    dt: float = 0.1,
    max_active_s: float = 220.0,
    offroad_max_dev_m: float = 8.0,
    record_traj: bool = False,
) -> Tuple[EpisodeMetricsResult, List[Tuple[float, float]]]:
    import carla

    t_wall0 = time.time()
    policy.reset()
    bp_lib = world.get_blueprint_library()

    ego_bp = bp_lib.find("vehicle.tesla.model3")
    if ego_bp.has_attribute("role_name"):
        ego_bp.set_attribute("role_name", "ego_vehicle")

    spawn_tf = carla.Transform(
        carla.Location(x=spec.spawn_x, y=spec.spawn_y, z=spec.spawn_z),
        carla.Rotation(pitch=0.0, yaw=spec.spawn_yaw_deg, roll=0.0),
    )

    actors: List[Any] = []
    cam_queue: "queue.Queue[Any]" = queue.Queue()
    col_events: List[Tuple[float, float]] = []
    inv_events: List[Tuple[float, List[str]]] = []

    tracker = EpisodeMetricsTracker(
        waypoints=spec.waypoints,
        goal_idx=spec.goal_idx,
        dt=dt,
        collision_impulse_thresh=0.1,
        collision_recovery_gap_s=1.0,
        lane_inv_recovery_gap_s=0.5,
        goal_radius_m=6.5,
        min_goal_progress_ratio=0.80,
        offroad_max_dev_m=offroad_max_dev_m,
        stuck_speed_kmh=0.5,
        stuck_max_s=12.0,
        max_active_s=max_active_s,
    )
    injector = OnlinePerturbationInjector(spec.perturbation, seed=spec.seed)
    handover_ctrl = (
        ExpertHandoverController(target_speed_kmh=spec.target_init_speed_kmh, dt=dt)
        if spec.target_init_speed_kmh > 0.0
        else None
    )

    handover_ticks = 0
    handover_speed_kmh = 0.0
    perturb_events = 0
    termination_reason = "error"
    goal_reached = 0

    try:
        ego = world.try_spawn_actor(ego_bp, spawn_tf)
        if ego is None:
            for z_extra in (0.25, 0.50, 0.75):
                tf_retry = carla.Transform(
                    carla.Location(x=spec.spawn_x, y=spec.spawn_y, z=spec.spawn_z + z_extra),
                    carla.Rotation(pitch=0.0, yaw=spec.spawn_yaw_deg, roll=0.0),
                )
                ego = world.try_spawn_actor(ego_bp, tf_retry)
                if ego is not None:
                    break
        if ego is None:
            res = EpisodeMetricsResult(
                test_id=spec.test_id,
                episode_idx=spec.episode_idx,
                seed=spec.seed,
                condition_tag=spec.condition_tag,
                sector_name=spec.sector_name,
                lateral_offset_m=spec.lateral_offset_m,
                yaw_error_deg=spec.yaw_error_deg,
                target_init_speed_kmh=spec.target_init_speed_kmh,
                goal_reached=0,
                termination_reason="spawn_collision",
                collisions=1,
                collisions_raw=1,
                lane_inv_broken=0,
                lane_inv_none=0,
                speed_mean_kmh=0.0,
                speed_max_kmh=0.0,
                dev_mean_m=abs(spec.lateral_offset_m),
                dev_max_m=abs(spec.lateral_offset_m),
                progress_ratio=0.0,
                distance_driven_m=0.0,
                active_ticks=0,
                active_duration_s=0.0,
                handover_ticks=0,
                handover_speed_kmh=0.0,
                perturb_events=0,
                wall_time_s=time.time() - t_wall0,
            )
            return res, []
        actors.append(ego)

        # Camara RGB a 10 Hz
        cspec = policy.camera_spec
        cam_bp = bp_lib.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(cspec["width"]))
        cam_bp.set_attribute("image_size_y", str(cspec["height"]))
        cam_bp.set_attribute("fov", str(cspec["fov"]))
        cam_bp.set_attribute("sensor_tick", f"{dt:.3f}")
        cam_tf = carla.Transform(
            carla.Location(x=cspec["x"], y=cspec["y"], z=cspec["z"]),
            carla.Rotation(
                pitch=cspec.get("pitch", 0.0),
                yaw=cspec.get("yaw", 0.0),
                roll=cspec.get("roll", 0.0),
            ),
        )
        cam = world.spawn_actor(cam_bp, cam_tf, attach_to=ego)
        actors.append(cam)
        cam.listen(cam_queue.put)

        # Sensor de colision
        col_bp = bp_lib.find("sensor.other.collision")
        col_sensor = world.spawn_actor(col_bp, carla.Transform(), attach_to=ego)
        actors.append(col_sensor)

        def _on_col(ev):
            imp = ev.normal_impulse
            norm = math.sqrt(imp.x * imp.x + imp.y * imp.y + imp.z * imp.z)
            col_events.append((float(ev.timestamp), float(norm)))

        col_sensor.listen(_on_col)

        # Sensor de invasion de carril
        inv_bp = bp_lib.find("sensor.other.lane_invasion")
        inv_sensor = world.spawn_actor(inv_bp, carla.Transform(), attach_to=ego)
        actors.append(inv_sensor)

        def _on_inv(ev):
            names = [str(m.type) for m in ev.crossed_lane_markings]
            inv_events.append((float(ev.timestamp), names))

        inv_sensor.listen(_on_inv)

        # 3 ticks de asentamiento de suspension antes de arrancar
        for _ in range(3):
            ego.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=1.0))
            world.tick()
            while not cam_queue.empty():
                cam_queue.get_nowait()
        col_events.clear()
        inv_events.clear()
        ego.apply_control(carla.VehicleControl(throttle=0.0, steer=0.0, brake=0.0))

        # Fase de Handover (solo T3)
        if handover_ctrl is not None:
            max_handover_ticks = int(round(30.0 / dt))
            route_xy_full = route.xy_array()
            reached = False
            for h_tick in range(max_handover_ticks):
                world.tick()
                while not cam_queue.empty():
                    cam_queue.get_nowait()

                tf = ego.get_transform()
                vel = ego.get_velocity()
                spd_kmh = 3.6 * math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)
                handover_ticks = h_tick + 1
                handover_speed_kmh = spd_kmh

                if abs(spd_kmh - spec.target_init_speed_kmh) <= 1.0 or spd_kmh >= (
                    spec.target_init_speed_kmh - 1.0
                ):
                    reached = True
                    # Re-anclar la ruta circular exactamente en el punto de handover
                    _, nearest_global = point_to_polyline_distance(
                        tf.location.x, tf.location.y, route_xy_full
                    )
                    shifted_wps, new_goal_idx = route.shifted_from(
                        nearest_global, goal_offset_m=spec.goal_offset_m
                    )
                    tracker.reset_for_route(shifted_wps, new_goal_idx)
                    break

                _, seg_idx = point_to_polyline_distance(
                    tf.location.x, tf.location.y, tracker.poly_xy
                )
                h_thr, h_str, h_brk = handover_ctrl.compute(
                    tf.location.x,
                    tf.location.y,
                    tf.rotation.yaw,
                    spd_kmh,
                    spec.waypoints,
                    seg_idx,
                )
                ego.apply_control(
                    carla.VehicleControl(throttle=h_thr, steer=h_str, brake=h_brk)
                )

            # Descartar eventos de sensores ocurridos durante la aceleracion del experto
            col_events.clear()
            inv_events.clear()

            if not reached:
                termination_reason = "handover_failed"
                res = EpisodeMetricsResult(
                    test_id=spec.test_id,
                    episode_idx=spec.episode_idx,
                    seed=spec.seed,
                    condition_tag=spec.condition_tag,
                    sector_name=spec.sector_name,
                    lateral_offset_m=spec.lateral_offset_m,
                    yaw_error_deg=spec.yaw_error_deg,
                    target_init_speed_kmh=spec.target_init_speed_kmh,
                    goal_reached=0,
                    termination_reason=termination_reason,
                    collisions=0,
                    collisions_raw=0,
                    lane_inv_broken=0,
                    lane_inv_none=0,
                    speed_mean_kmh=0.0,
                    speed_max_kmh=0.0,
                    dev_mean_m=0.0,
                    dev_max_m=0.0,
                    progress_ratio=0.0,
                    distance_driven_m=0.0,
                    active_ticks=0,
                    active_duration_s=0.0,
                    handover_ticks=handover_ticks,
                    handover_speed_kmh=handover_speed_kmh,
                    perturb_events=0,
                    wall_time_s=time.time() - t_wall0,
                )
                return res, []

        # Bucle principal del modelo a 10 Hz
        active_tick = 0
        while True:
            frame_id = world.tick()
            # Recuperar la imagen sincronizada con este tick
            img_msg = None
            try:
                while True:
                    cand = cam_queue.get(timeout=5.0)
                    img_msg = cand
                    if cand.frame >= frame_id or cam_queue.empty():
                        break
            except queue.Empty:
                termination_reason = "camera_timeout"
                break

            sim_time_s = float(active_tick) * dt

            # Procesar sensores ocurridos en este tick
            if col_events:
                for _ts, imp_norm in col_events:
                    tracker.process_collision(imp_norm, sim_time_s)
                col_events.clear()
            if inv_events:
                for _ts, names in inv_events:
                    tracker.process_lane_invasion(names, sim_time_s)
                inv_events.clear()

            tf = ego.get_transform()
            vel = ego.get_velocity()
            speed_kmh = 3.6 * math.sqrt(vel.x**2 + vel.y**2 + vel.z**2)

            term, _dev_m, _seg_idx = tracker.update_tick(
                tf.location.x, tf.location.y, speed_kmh, record_traj=record_traj
            )
            if term is not None:
                termination_reason = term
                goal_reached = 1 if term == "goal_reached" else 0
                break

            rgb_img = _carla_rgb_to_numpy(img_msg)
            thr, steer, brk, _info = policy.step(rgb_img, speed_kmh)

            # Inyeccion de perturbacion online T4 (no-op para T0..T3)
            thr, steer, brk, phase, _delta = injector.apply(active_tick, thr, steer, brk)
            if phase == "perturb":
                perturb_events += 1

            ego.apply_control(
                carla.VehicleControl(
                    throttle=float(np.clip(thr, 0.0, 1.0)),
                    steer=float(np.clip(steer, -1.0, 1.0)),
                    brake=float(np.clip(brk, 0.0, 1.0)),
                )
            )
            active_tick += 1

        speeds = tracker.speeds_kmh
        devs = tracker.devs_m
        res = EpisodeMetricsResult(
            test_id=spec.test_id,
            episode_idx=spec.episode_idx,
            seed=spec.seed,
            condition_tag=spec.condition_tag,
            sector_name=spec.sector_name,
            lateral_offset_m=spec.lateral_offset_m,
            yaw_error_deg=spec.yaw_error_deg,
            target_init_speed_kmh=spec.target_init_speed_kmh,
            goal_reached=goal_reached,
            termination_reason=termination_reason,
            collisions=tracker.collision_grouper.count,
            collisions_raw=tracker.collision_grouper.raw_events,
            lane_inv_broken=tracker.broken_grouper.count,
            lane_inv_none=tracker.none_grouper.count,
            speed_mean_kmh=float(np.mean(speeds)) if speeds else 0.0,
            speed_max_kmh=float(np.max(speeds)) if speeds else 0.0,
            dev_mean_m=float(np.mean(devs)) if devs else 0.0,
            dev_max_m=float(np.max(devs)) if devs else 0.0,
            progress_ratio=tracker.progress_ratio,
            distance_driven_m=tracker.distance_driven_m,
            active_ticks=tracker.active_ticks,
            active_duration_s=tracker.active_ticks * dt,
            handover_ticks=handover_ticks,
            handover_speed_kmh=handover_speed_kmh,
            perturb_events=perturb_events,
            wall_time_s=time.time() - t_wall0,
        )
        return res, tracker.trajectory_xy

    finally:
        _destroy_actors_safely(world, actors)
        gc.collect()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark automatizado de robustez T0-T4 (Week 102) en CARLA."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--map", default="Town02_Opt", help="Mapa CARLA (Town02_Opt o Town04_Opt)")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Ruta al checkpoint .pth")
    parser.add_argument(
        "--tests",
        nargs="+",
        default=["T0", "T1", "T2", "T3", "T4_std", "T4_int"],
        choices=["T0", "T1", "T2", "T3", "T4_std", "T4_int"],
    )
    parser.add_argument("--episodes", type=int, default=225, help="Episodios por test (225 protocolo completo)")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Ejecuta el smoke test rapido de Fase 2 (T0:3, T1:15, T2:6, T3:4, T4_std:3, T4_int:3)",
    )
    parser.add_argument("--only-verify-route", action="store_true", help="Solo traza el circuito y guarda el PNG de verificacion")
    parser.add_argument("--cam-width", type=int, default=960)
    parser.add_argument("--cam-height", type=int, default=540)
    parser.add_argument("--target-speed-kmh", type=float, default=26.0)
    parser.add_argument("--min-curve-speed-kmh", type=float, default=12.0)
    parser.add_argument("--max-lateral-accel", type=float, default=0.55)
    parser.add_argument("--min-lookahead-m", type=float, default=6.5)
    parser.add_argument("--steer-gain", type=float, default=0.72)
    parser.add_argument("--max-active-s", type=float, default=220.0)
    parser.add_argument("--offroad-max-dev-m", type=float, default=8.0)
    parser.add_argument("--out-dir", default=None, help="Directorio de salida (por defecto results/robustness_t0_t4/<run>)")
    parser.add_argument("--resume", action="store_true", help="Reanudar desde episodes.jsonl existente en --out-dir")
    parser.add_argument("--save-trajectories", action="store_true", help="Guardar grafica de trayectorias por test")
    return parser.parse_args()


def main():
    args = parse_args()
    import carla

    run_tag = time.strftime("%Y%m%d-%H%M%S")
    if args.out_dir is None:
        mode_tag = "smoke" if args.smoke_test else f"n{args.episodes}"
        args.out_dir = os.path.join(DEFAULT_OUT_ROOT, f"{args.map}_{mode_tag}_{run_tag}")
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"[INFO] Conectando a CARLA en {args.host}:{args.port} ...")
    client = carla.Client(args.host, args.port)
    client.set_timeout(30.0)

    world = client.get_world()
    curr_map_name = world.get_map().name
    if args.map.lower() not in curr_map_name.lower():
        print(f"[INFO] Cargando mapa {args.map} (actual: {curr_map_name}) ...")
        world = client.load_world(args.map)
        time.sleep(2.0)

    # Configurar modo sincrono determinista a 10 Hz
    original_settings = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.1
    settings.no_rendering_mode = False  # Necesitamos renderizado offscreen para la camara RGB
    world.apply_settings(settings)

    # Limpiar posibles vehiculos residuales
    for v in world.get_actors().filter("vehicle.*"):
        try:
            v.destroy()
        except Exception:
            pass
    world.tick()

    try:
        carla_map = world.get_map()
        route = build_closed_loop_from_carla_map(carla_map, args.map, step_m=2.0, world=world)
        route_plot = os.path.join(args.out_dir, f"circuit_{args.map}.png")
        save_route_verification_plot(route, route_plot, carla_map=carla_map)
        print(
            f"[INFO] Circuito {args.map}: {len(route.waypoints)} wps, "
            f"perimetro={route.total_length_m:.1f} m | T2={route.t2_start_indices} | "
            f"T3_runup={route.t3_runup_idx} | Mapa guardado: {route_plot}"
        )

        if args.only_verify_route:
            return

        policy = CanonicalBEVWaypointsAdapter(
            model_path=args.model,
            cam_w=args.cam_width,
            cam_h=args.cam_height,
            dt=0.10,
            target_speed_kmh=args.target_speed_kmh,
            min_curve_speed_kmh=args.min_curve_speed_kmh,
            max_lateral_accel=args.max_lateral_accel,
            min_lookahead_m=args.min_lookahead_m,
            steer_gain=args.steer_gain,
        )
        print(f"[INFO] Politica cargada: {policy.name} en {policy.device}")

        smoke_counts = {
            "T0": 3,
            "T1": 15,  # Exactamente 1 episodio por cada celda 5x3
            "T2": 6,   # 2 por cada sector random_1/2/3
            "T3": 4,   # 1 por cada velocidad 30/60/80/100 km/h
            "T4_std": 3,
            "T4_int": 3,
        }

        jsonl_path = os.path.join(args.out_dir, "episodes.jsonl")
        completed = _load_completed_episodes(jsonl_path) if args.resume else {}
        all_records: List[Dict[str, Any]] = list(completed.values())
        summaries_by_test: Dict[str, Dict[str, Any]] = {}
        trajs_by_test: Dict[str, List[Tuple[str, int, List[Tuple[float, float]]]]] = {}

        t_global0 = time.time()
        for tid in args.tests:
            n_eps = smoke_counts[tid] if args.smoke_test else args.episodes
            ep_specs = generate_episodes(route, tid, num_episodes=n_eps)
            test_records: List[Dict[str, Any]] = []
            trajs_by_test[tid] = []

            print(f"\n========== [{tid}] Ejecutando {n_eps} episodios en {args.map} ==========")
            for spec in ep_specs:
                key = (spec.test_id, spec.episode_idx)
                if key in completed:
                    rec = completed[key]
                    test_records.append(rec)
                    continue

                res, traj_xy = run_single_episode(
                    world=world,
                    route=route,
                    spec=spec,
                    policy=policy,
                    dt=0.1,
                    max_active_s=args.max_active_s,
                    offroad_max_dev_m=args.offroad_max_dev_m,
                    record_traj=args.save_trajectories,
                )
                rec = res.to_dict()
                _append_jsonl(jsonl_path, rec)
                test_records.append(rec)
                all_records.append(rec)
                if args.save_trajectories and len(trajs_by_test[tid]) < 45:
                    trajs_by_test[tid].append((spec.condition_tag, res.goal_reached, traj_xy))

                status_str = "OK" if res.goal_reached == 1 else res.termination_reason.upper()
                print(
                    f"  [{tid} {spec.episode_idx + 1:03d}/{n_eps:03d}] {spec.condition_tag:<20s} "
                    f"| {status_str:<15s} | prog={res.progress_ratio * 100:5.1f}% "
                    f"| dist={res.distance_driven_m:5.1f}m | v={res.speed_mean_kmh:4.1f}km/h "
                    f"| dev={res.dev_mean_m:4.2f}m | col={res.collisions} "
                    f"| brk={res.lane_inv_broken} non={res.lane_inv_none} "
                    f"| h_v={res.handover_speed_kmh:4.1f} | {res.wall_time_s:.1f}s",
                    flush=True,
                )

            summaries_by_test[tid] = aggregate_test_results(test_records)
            # Guardado incremental de resumen tras cada bloque completado
            _save_episodes_csv(
                os.path.join(args.out_dir, "summary_week102.csv"),
                [{"test_id": k, **v} for k, v in summaries_by_test.items()],
            )
            with open(os.path.join(args.out_dir, "summary_week102.md"), "w", encoding="utf-8") as f:
                f.write(format_week102_markdown_table(policy.name, args.map, summaries_by_test) + "\n")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Exportar resultados consolidados
        episodes_csv = os.path.join(args.out_dir, "episodes.csv")
        _save_episodes_csv(episodes_csv, all_records)

        summary_csv = os.path.join(args.out_dir, "summary_week102.csv")
        summary_rows = [{"test_id": tid, **s} for tid, s in summaries_by_test.items()]
        _save_episodes_csv(summary_csv, summary_rows)

        md_table = format_week102_markdown_table(policy.name, args.map, summaries_by_test)
        summary_md = os.path.join(args.out_dir, "summary_week102.md")
        with open(summary_md, "w", encoding="utf-8") as f:
            f.write(md_table + "\n")

        if args.save_trajectories:
            traj_plot = os.path.join(args.out_dir, f"trajectories_{args.map}.png")
            _save_diagnostic_trajectories_plot(route, trajs_by_test, traj_plot)

        elapsed_min = (time.time() - t_global0) / 60.0
        print(f"\n[DONE] Benchmark completado en {elapsed_min:.2f} min. Artefactos en: {args.out_dir}\n")
        print(md_table)

    finally:
        try:
            world.apply_settings(original_settings)
        except Exception:
            pass


if __name__ == "__main__":
    main()
