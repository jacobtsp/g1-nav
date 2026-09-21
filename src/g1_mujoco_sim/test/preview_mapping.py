#!/usr/bin/env python3
"""Haritalama önizlemesi: robotu ortamda gezdirip MID-360 verisini biriktirir.

slam_toolbox'a girecek 2D taramanın ortamı gerçekten kapsayıp kapsamadığını
ROS'u açmadan görmenizi sağlar. Üç panel üretir:

1. Biriken 2D tarama (pointcloud_to_laserscan filtresi uygulanmış) + gerçek
   ortam duvarları -- SLAM'in göreceği veri budur.
2. 3B nokta bulutunun yükseklikle renklendirilmiş görünümü.
3. Tek bir karenin 360 derecelik menzil profili.

Çalıştırma::

    G1_RL_GYM=$HOME/unitree_rl_gym python3 test/preview_mapping.py --out onizleme.png
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from g1_mujoco_sim.lidar import LidarConfig, MID360Lidar  # noqa: E402
from g1_mujoco_sim.math_utils import (  # noqa: E402
    quat_to_rotmat_wxyz,
    rpy_to_quat_wxyz,
    yaw_from_quat_wxyz,
)
from g1_mujoco_sim.mujoco_world import (  # noqa: E402
    DEFAULT_LIDAR_PITCH_DEG,
    DEFAULT_LIDAR_XYZ,
    body_id,
    load_model,
    reset_to_keyframe,
    stage_scene,
)
from g1_mujoco_sim.policy import PolicyConfig, make_controller  # noqa: E402

# pointcloud_to_laserscan.yaml ile aynı değerler
SCAN_MIN_H = 0.15
SCAN_MAX_H = 1.30

# Gezilecek ara noktalar (RViz'de "2D Goal Pose" ile işaretlemenin karşılığı)
WAYPOINTS = [
    (-4.5, 3.0),
    (-2.0, -3.5),
    (0.0, 0.0),
    (3.0, -3.0),
    (3.0, -0.8),
    (6.8, -0.5),
    (6.5, 3.0),
    (2.5, 3.2),
]

#: Bir ara noktaya bu süre içinde varılamazsa atlanır (betiğin takılmaması için).
WAYPOINT_TIMEOUT = 35.0

# Kaçınma parametreleri (bu betiğe özgü; gerçek yığında bu işi Nav2 yapar)
N_SECTORS = 72          # 5 derecelik dilimler
CLEARANCE = 0.70        # m -- bu mesafeden yakın dilim kapalı sayılır
ROBOT_HALF_WIDTH = 0.35  # m -- G1 gövde yarıçapı


def steer(goal: np.ndarray, pos: np.ndarray, yaw: float,
          scan_body: np.ndarray) -> tuple[float, float]:
    """Nav2'nin yerine geçen basit boşluk takibi (VFH benzeri) denetleyici.

    Bu betik Nav2 olmadan çalıştığı için engellerden kaçınmayı doğrudan LiDAR
    taramasından üretir: 360 derece, 5 derecelik dilimlere bölünür, yakın engel
    içeren dilimler kapatılır ve hedefe en yakın açık dilim seçilir. Gerçek
    yığında bu işi Nav2'nin maliyet haritası + DWB yerel planlayıcısı yapar;
    buradaki amaç yalnızca taramanın engel kaçınmaya yettiğini göstermektir.
    """
    to_goal = goal - pos[:2]
    goal_heading = math.atan2(to_goal[1], to_goal[0])
    goal_rel = (goal_heading - yaw + math.pi) % (2 * math.pi) - math.pi

    sector_w = 2 * math.pi / N_SECTORS
    blocked = np.zeros(N_SECTORS, dtype=bool)

    if scan_body.shape[0]:
        d = np.linalg.norm(scan_body, axis=1)
        m = (d > 0.15) & (d < CLEARANCE + 1.0)
        if m.any():
            p, dd = scan_body[m], d[m]
            ang = np.arctan2(p[:, 1], p[:, 0])
            # Her noktayı, robot genişliği kadar açısal olarak genişlet.
            half = np.arcsin(np.clip(ROBOT_HALF_WIDTH / np.maximum(dd, ROBOT_HALF_WIDTH), 0, 1))
            close = dd < CLEARANCE
            for a, h in zip(ang[close], half[close]):
                lo = int(math.floor(((a - h) + math.pi) / sector_w))
                hi = int(math.ceil(((a + h) + math.pi) / sector_w))
                for k in range(lo, hi + 1):
                    blocked[k % N_SECTORS] = True

    centers = (np.arange(N_SECTORS) + 0.5) * sector_w - math.pi
    diff = np.abs((centers - goal_rel + math.pi) % (2 * math.pi) - math.pi)
    free = np.where(~blocked)[0]
    if free.size == 0:
        # Her yön kapalı -> yerinde dön
        return 0.0, 0.6
    best = free[np.argmin(diff[free])]
    yaw_err = float((centers[best] - 0.0 + math.pi) % (2 * math.pi) - math.pi)

    # Seçilen yön hedeften çok saparsa yavaşla
    vx = 0.45 if abs(yaw_err) < 0.5 else (0.22 if abs(yaw_err) < 1.2 else 0.05)
    wz = float(np.clip(1.4 * yaw_err, -0.7, 0.7))
    return vx, wz


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="g1_mapping_preview.png")
    ap.add_argument("--seconds", type=float, default=110.0)
    ap.add_argument("--pitch", type=float, default=DEFAULT_LIDAR_PITCH_DEG,
                    help="LiDAR aşağı eğimi (derece)")
    args = ap.parse_args()

    rl_gym = Path(os.environ.get("G1_RL_GYM", Path.home() / "unitree_rl_gym")).expanduser()
    desc = rl_gym / "resources" / "robots" / "g1_description"
    policy = rl_gym / "deploy" / "pre_train" / "g1" / "motion.pt"
    world = Path(__file__).resolve().parent.parent / "worlds" / "warehouse.xml"

    paths = stage_scene(desc, world, timestep=0.002)
    model, data = load_model(paths.scene_xml, 0.002)
    reset_to_keyframe(model, data)
    pelvis = body_id(model, "pelvis")

    ctrl = make_controller(str(policy) if policy.is_file() else "", PolicyConfig())
    print(f"Kontrolcü: {ctrl.name}")

    lidar = MID360Lidar(model, LidarConfig())
    lidar_xyz = np.array(DEFAULT_LIDAR_XYZ)
    lidar_rot_local = quat_to_rotmat_wxyz(
        rpy_to_quat_wxyz(0.0, math.radians(args.pitch), 0.0))

    dt = model.opt.timestep
    lidar_steps = int(round(0.1 / dt))
    max_steps = int(args.seconds / dt)

    scan_pts: list[np.ndarray] = []
    cloud_pts: list[np.ndarray] = []
    traj: list[tuple[float, float]] = []
    wp_idx = 0
    last_frame = None
    scan_body = np.zeros((0, 2))
    wp_started = 0.0

    for i in range(max_steps):
        if wp_idx >= len(WAYPOINTS):
            break
        p = data.xpos[pelvis]
        yaw = yaw_from_quat_wxyz(data.xquat[pelvis])
        gx, gy = WAYPOINTS[wp_idx]
        d = np.array([gx - p[0], gy - p[1]])
        if np.linalg.norm(d) < 0.45:
            wp_idx += 1
            wp_started = data.time
            print(f"  ara nokta {wp_idx}/{len(WAYPOINTS)} -> t={data.time:.1f} s")
            continue
        if data.time - wp_started > WAYPOINT_TIMEOUT:
            wp_idx += 1
            wp_started = data.time
            print(f"  ara nokta {wp_idx}/{len(WAYPOINTS)} ATLANDI "
                  f"(basit kacinma sikisti) -> t={data.time:.1f} s")
            continue

        vx, wz = steer(np.array([gx, gy]), p, yaw, scan_body)
        ctrl.set_command(vx, 0.0, wz)

        qj = data.qpos[7:].astype(np.float32)
        dqj = data.qvel[6:].astype(np.float32)
        if i % 10 == 0:
            ctrl.update(qj, dqj, data.qpos[3:7].copy(),
                        data.qvel[3:6].astype(np.float32), data.time)
        data.ctrl[:] = ctrl.compute_torques(qj, dqj)
        mujoco.mj_step(model, data)

        if data.xpos[pelvis][2] < 0.45:
            print(f"UYARI: robot t={data.time:.1f} s'de düştü.")
            break

        if i % lidar_steps == 0:
            prot = quat_to_rotmat_wxyz(data.xquat[pelvis])
            origin = data.xpos[pelvis] + prot @ lidar_xyz
            pts = lidar.scan(data, origin, prot @ lidar_rot_local)
            if pts.shape[0]:
                world_pts = pts[:, :3].astype(np.float64) @ (prot @ lidar_rot_local).T + origin
                cloud_pts.append(world_pts[::6])
                # pointcloud_to_laserscan yükseklik filtresi (zemine göre)
                band = (world_pts[:, 2] > SCAN_MIN_H) & (world_pts[:, 2] < SCAN_MAX_H)
                if band.any():
                    scan_pts.append(world_pts[band][::2, :2])
                    # Kaçınma için gövde çerçevesindeki 2D tarama
                    rel = world_pts[band][:, :2] - data.xpos[pelvis][:2]
                    c, s = math.cos(-yaw), math.sin(-yaw)
                    scan_body = np.stack(
                        [c * rel[:, 0] - s * rel[:, 1], s * rel[:, 0] + c * rel[:, 1]],
                        axis=1,
                    )
                last_frame = pts
            traj.append((float(data.xpos[pelvis][0]), float(data.xpos[pelvis][1])))

    scan = np.vstack(scan_pts) if scan_pts else np.zeros((0, 2))
    cloud = np.vstack(cloud_pts) if cloud_pts else np.zeros((0, 3))
    traj_arr = np.array(traj) if traj else np.zeros((0, 2))
    print(f"Toplam {len(scan):,} 2D tarama noktası, {len(cloud):,} 3B nokta, "
          f"{data.time:.1f} s benzetim.")

    # --------------------------- çizim ---------------------------
    fig = plt.figure(figsize=(17, 6.2), facecolor="#14161a")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.25, 1.0], wspace=0.22)

    walls = [
        (-6.0, 8.0, -5.0, -5.0), (-6.0, 8.0, 5.0, 5.0),
        (-6.0, -6.0, -5.0, 5.0), (8.0, 8.0, -5.0, 5.0),
        (1.0, 1.0, -5.0, -1.0), (1.0, 1.0, 1.0, 5.0),
        (1.0, 5.0, 1.5, 1.5), (5.0, 5.0, -5.0, -2.0),
    ]

    ax = fig.add_subplot(gs[0, 0], facecolor="#14161a")
    for x0, x1, y0, y1 in walls:
        ax.plot([x0, x1], [y0, y1], color="#5a6472", lw=2.5, zorder=1)
    if len(scan):
        ax.scatter(scan[:, 0], scan[:, 1], s=0.35, c="#ffc23d", alpha=0.35,
                   linewidths=0, zorder=2)
    if len(traj_arr):
        ax.plot(traj_arr[:, 0], traj_arr[:, 1], color="#4ade80", lw=1.8, zorder=3)
        ax.scatter(*traj_arr[0], s=60, c="#4ade80", marker="o", zorder=4)
        ax.scatter(*traj_arr[-1], s=90, c="#f87171", marker="*", zorder=4)
    for wx, wy in WAYPOINTS:
        ax.scatter(wx, wy, s=45, facecolors="none", edgecolors="#60a5fa", lw=1.4, zorder=4)
    ax.set_title("slam_toolbox'a giden 2D tarama (biriken)\nsarı = tarama, yeşil = rota, "
                 "mavi halka = hedefler", color="#e6e8ec", fontsize=10.5)

    ax2 = fig.add_subplot(gs[0, 1], facecolor="#14161a")
    if len(cloud):
        sc = ax2.scatter(cloud[:, 0], cloud[:, 1], s=0.3, c=cloud[:, 2],
                         cmap="viridis", vmin=0, vmax=2.5, alpha=0.5, linewidths=0)
        cb = fig.colorbar(sc, ax=ax2, fraction=0.04, pad=0.02)
        cb.set_label("yükseklik [m]", color="#e6e8ec", fontsize=9)
        cb.ax.tick_params(colors="#9aa2ad", labelsize=8)
        cb.outline.set_edgecolor("#3a3f47")
    for x0, x1, y0, y1 in walls:
        ax2.plot([x0, x1], [y0, y1], color="#5a6472", lw=1.6, alpha=0.7)
    ax2.set_title("MID-360 3B nokta bulutu (yüksekliğe göre renkli)",
                  color="#e6e8ec", fontsize=10.5)

    for a in (ax, ax2):
        a.set_aspect("equal")
        a.set_xlim(-7.5, 9.5)
        a.set_ylim(-6.5, 6.5)
        a.set_xlabel("x [m]", color="#9aa2ad", fontsize=9)
        a.set_ylabel("y [m]", color="#9aa2ad", fontsize=9)
        a.tick_params(colors="#9aa2ad", labelsize=8)
        for s in a.spines.values():
            s.set_color("#3a3f47")
        a.grid(True, color="#262a30", lw=0.5)

    ax3 = fig.add_subplot(gs[0, 2], projection="polar", facecolor="#14161a")
    if last_frame is not None and last_frame.shape[0]:
        p = last_frame[:, :3]
        el = np.arcsin(np.clip(p[:, 2] / np.maximum(np.linalg.norm(p, axis=1), 1e-9), -1, 1))
        band = np.abs(el) < np.deg2rad(6.0)
        az = np.arctan2(p[band, 1], p[band, 0])
        rng = np.linalg.norm(p[band, :2], axis=1)
        ax3.scatter(az, rng, s=2.5, c="#ffc23d", alpha=0.8, linewidths=0)
    ax3.set_title("Tek kare, yatay bant (±6°)\nmenzil profili [m]",
                  color="#e6e8ec", fontsize=10.5, pad=16)
    ax3.tick_params(colors="#9aa2ad", labelsize=8)
    ax3.set_facecolor("#14161a")
    ax3.grid(color="#2c3138", lw=0.6)

    fig.suptitle(
        "Unitree G1 -- MuJoCo'da Livox MID-360 alan taraması "
        f"({data.time:.0f} s yürüyüş, {len(scan):,} tarama noktası)",
        color="#e6e8ec", fontsize=13, y=0.99,
    )
    fig.savefig(args.out, dpi=135, facecolor="#14161a", bbox_inches="tight")
    print(f"Kaydedildi: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
