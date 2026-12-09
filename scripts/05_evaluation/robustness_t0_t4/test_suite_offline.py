#!/usr/bin/env python3
"""Tests unitarios offline (sin CARLA) para validar la suite T0-T4 (Week 102)."""

import math
import os
import sys

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from metrics_evaluator import (
    EpisodeMetricsTracker,
    TemporalEpisodeGrouper,
    aggregate_test_results,
    format_week102_markdown_table,
    point_to_polyline_distance,
)
from policy_adapters import CanonicalBEVWaypointsAdapter
from route_builder import build_synthetic_rectangle_route
from scenarios_t0_t4 import (
    OnlinePerturbationInjector,
    T1_LATERAL_OFFSETS_M,
    T1_YAW_ERRORS_DEG,
    T3_TARGET_SPEEDS_KMH,
    generate_episodes,
)


def test_t0_t4_episode_generation():
    route = build_synthetic_rectangle_route(width_m=200.0, height_m=150.0, step_m=2.0)
    assert abs(route.total_length_m - 700.0) < 1e-6

    # T0: 225 nominal
    t0 = generate_episodes(route, "T0", num_episodes=225)
    assert len(t0) == 225
    assert all(e.lateral_offset_m == 0.0 and e.yaw_error_deg == 0.0 for e in t0)

    # T1: 5 offsets x 3 yaws x 15 reps = 225
    t1 = generate_episodes(route, "T1", num_episodes=225)
    assert len(t1) == 225
    counts = {}
    for e in t1:
        k = (e.lateral_offset_m, e.yaw_error_deg)
        counts[k] = counts.get(k, 0) + 1
    assert len(counts) == 15
    assert all(v == 15 for v in counts.values())

    # Verificar geometria lateral sobre el vector derecho (para yaw=0, right=(0, +1))
    e_right = [e for e in t1 if e.lateral_offset_m == 1.8 and e.yaw_error_deg == 15.0][0]
    assert abs(e_right.spawn_x - route.waypoints[0].x) < 1e-6
    assert abs(e_right.spawn_y - (route.waypoints[0].y + 1.8)) < 1e-6
    assert abs(e_right.spawn_yaw_deg - 15.0) < 1e-6

    # T2: 3 sectores x 75 = 225, con rotacion circular y meta ~12 m antes del inicio
    t2 = generate_episodes(route, "T2", num_episodes=225, goal_offset_m=12.0)
    assert len(t2) == 225
    sec_counts = {}
    for e in t2:
        sec_counts[e.sector_name] = sec_counts.get(e.sector_name, 0) + 1
        goal_wp = e.waypoints[e.goal_idx]
        # Longitud recorrida hasta la meta debe ser ~700 - 12 = 688 m para los 3 sectores
        assert 685.0 <= goal_wp.s_m <= 690.5, f"Meta fuera de rango: {goal_wp.s_m}"
    assert sec_counts == {"random_1": 75, "random_2": 75, "random_3": 75}

    # T3: 4 velocidades repartidas equitativamente en 225 (57, 56, 56, 56)
    t3 = generate_episodes(route, "T3", num_episodes=225)
    assert len(t3) == 225
    spd_counts = {v: sum(1 for e in t3 if e.target_init_speed_kmh == v) for v in T3_TARGET_SPEEDS_KMH}
    assert sorted(spd_counts.values()) == [56, 56, 56, 57]

    # T4: ciclo temporal 80 normal -> 4 perturbacion -> 10 recuperacion
    for tid in ("T4_std", "T4_int"):
        t4 = generate_episodes(route, tid, num_episodes=10)
        inj = OnlinePerturbationInjector(t4[0].perturbation, seed=42)
        phases = [inj.phase_at(t) for t in range(94)]
        assert phases[:80] == ["normal"] * 80
        assert phases[80:84] == ["perturb"] * 4
        assert phases[84:94] == ["recovery"] * 10
        assert inj.phase_at(94) == "normal"

        # Verificar magnitudes de perturbacion
        _thr, st_out, _brk, ph, delta = inj.apply(80, throttle=0.2, steer=0.0, brake=0.1)
        assert ph == "perturb"
        if tid == "T4_std":
            assert 0.15 <= abs(delta) <= 0.25
        else:
            assert 0.30 <= abs(delta) <= 0.40
            assert _thr >= 0.45
            assert _brk == 0.0


def test_temporal_grouping_and_metrics():
    # Colisiones: recovery_gap_s = 1.0 s
    cg = TemporalEpisodeGrouper(recovery_gap_s=1.0)
    # 3 impactos seguidos (<1.0 s entre consecutivos) -> 1 episodio
    assert cg.register(10.0) is True
    assert cg.register(10.4) is False
    assert cg.register(11.1) is False
    # Pasan 0.9 s -> sigue en el mismo episodio
    assert cg.register(12.0) is False
    # Pasan 1.0 s exactos -> nuevo episodio
    assert cg.register(13.0) is True
    assert cg.count == 2
    assert cg.raw_events == 5

    # Invasiones: recovery_gap_s = 0.5 s separando Broken y NONE
    route = build_synthetic_rectangle_route(width_m=100.0, height_m=100.0, step_m=2.0)
    wps, gidx = route.shifted_from(0, goal_offset_m=12.0)
    tracker = EpisodeMetricsTracker(wps, gidx, dt=0.1)

    tracker.process_collision(0.05, 1.0)  # <= 0.1 -> ignorado
    tracker.process_collision(0.50, 1.1)  # > 0.1 -> ep 1
    tracker.process_collision(0.90, 1.6)  # gap 0.5 < 1.0 -> mismo ep 1
    tracker.process_collision(0.80, 2.7)  # gap 1.1 >= 1.0 -> ep 2
    assert tracker.collision_grouper.count == 2

    tracker.process_lane_invasion(["Broken"], 1.0)
    tracker.process_lane_invasion(["Broken"], 1.3)  # < 0.5s -> mismo
    tracker.process_lane_invasion(["Broken"], 1.9)  # >= 0.5s -> nuevo
    tracker.process_lane_invasion(["NONE"], 1.0)
    tracker.process_lane_invasion(["NONE"], 1.6)
    tracker.process_lane_invasion(["Solid"], 2.0)  # ni Broken ni NONE
    assert tracker.broken_grouper.count == 2
    assert tracker.none_grouper.count == 2

    # Distancia perpendicular punto a polilinea
    poly = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]], dtype=np.float64)
    d, seg = point_to_polyline_distance(5.0, 2.5, poly)
    assert abs(d - 2.5) < 1e-6 and seg == 0

    # Agregacion sin sesgo (SOLO sobre goal_reached == 1)
    fake_results = [
        {"goal_reached": 1, "collisions": 0, "lane_inv_broken": 2, "lane_inv_none": 0, "speed_mean_kmh": 24.0, "dev_mean_m": 0.20, "progress_ratio": 1.0},
        {"goal_reached": 1, "collisions": 2, "lane_inv_broken": 4, "lane_inv_none": 1, "speed_mean_kmh": 26.0, "dev_mean_m": 0.40, "progress_ratio": 1.0},
        {"goal_reached": 0, "collisions": 99, "lane_inv_broken": 99, "lane_inv_none": 99, "speed_mean_kmh": 2.0, "dev_mean_m": 9.99, "progress_ratio": 0.1},
        {"goal_reached": 0, "collisions": 50, "lane_inv_broken": 50, "lane_inv_none": 50, "speed_mean_kmh": 1.0, "dev_mean_m": 8.88, "progress_ratio": 0.2},
    ]
    agg = aggregate_test_results(fake_results)
    assert agg["success_rate_pct"] == 50.0  # 2 / 4
    assert agg["collisions_mean"] == 1.0  # (0 + 2) / 2, ignorando 99 y 50
    assert agg["lane_inv_broken_mean"] == 3.0
    assert agg["lane_inv_none_mean"] == 0.5
    assert agg["speed_mean_kmh"] == 25.0
    assert agg["dev_mean_m"] == 0.30

    md = format_week102_markdown_table("TestModel", "Town02_Opt", {"T0": agg})
    assert "50.00%" in md and "0.300" in md


def test_canonical_bev_policy_adapter_forward():
    model_path = (
        "/home/daniel/code/2025-phd-daniel-guerrero/models/bev/"
        "modelo_resnet18_bench2drive_lanefollow_waypoints_bev_best.pth"
    )
    adapter = CanonicalBEVWaypointsAdapter(model_path=model_path, device="cpu", cam_w=960, cam_h=540)
    dummy_rgb = np.zeros((540, 960, 3), dtype=np.uint8)
    thr, steer, brk, info = adapter.step(dummy_rgb, speed_kmh=20.0)
    assert 0.0 <= thr <= 1.0
    assert -1.0 <= steer <= 1.0
    assert 0.0 <= brk <= 1.0
    assert "target_speed_kmh" in info

    # Verificar freno activo a 80 km/h (como ocurrira en T3)
    adapter.reset()
    thr_hi, _st_hi, brk_hi, _ = adapter.step(dummy_rgb, speed_kmh=80.0)
    assert thr_hi == 0.0 and brk_hi > 0.1, f"Se esperaba freno activo a 80 km/h, obtenido thr={thr_hi}, brk={brk_hi}"


if __name__ == "__main__":
    test_t0_t4_episode_generation()
    print("[PASS] test_t0_t4_episode_generation")
    test_temporal_grouping_and_metrics()
    print("[PASS] test_temporal_grouping_and_metrics")
    test_canonical_bev_policy_adapter_forward()
    print("[PASS] test_canonical_bev_policy_adapter_forward")
    print("[OK] TODOS LOS TESTS UNITARIOS OFFLINE PASARON.")
