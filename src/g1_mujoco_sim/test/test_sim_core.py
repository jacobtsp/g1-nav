#!/usr/bin/env python3
"""ROS'suz duman testi (smoke test).

Simülasyon çekirdeğini ROS olmadan doğrular:

1. Sahne derleniyor ve model yükleniyor mu?
2. RL politikası yükleniyor ve robot gerçekten yürüyor mu?
3. MID-360 ışın izleme gerçek zamanlı bütçede kalıyor mu?
4. ``base_link`` / ``pelvis`` ayrıştırması ve LiDAR montaj dönüşümü doğru mu?
   (LiDAR noktaları TF zinciri üzerinden dünya çerçevesine geri döndürülüp
   MuJoCo'nun ürettiği çarpma noktalarıyla karşılaştırılır.)
5. Basit bir "hedefe git" denetleyicisiyle robot işaretlenen noktaya varıyor mu?

Çalıştırma::

    cd <ws>/src/g1_mujoco_sim
    G1_RL_GYM=$HOME/unitree_rl_gym python3 test/test_sim_core.py
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mujoco  # noqa: E402

from g1_mujoco_sim.lidar import LidarConfig, MID360Lidar  # noqa: E402
from g1_mujoco_sim.math_utils import (  # noqa: E402
    quat_conj_wxyz,
    quat_from_yaw_wxyz,
    quat_mul_wxyz,
    quat_to_rotmat_wxyz,
    rpy_to_quat_wxyz,
    yaw_from_quat_wxyz,
)
from g1_mujoco_sim.mujoco_world import (  # noqa: E402
    DEFAULT_LIDAR_RPY,
    DEFAULT_LIDAR_XYZ,
    body_id,
    load_model,
    reset_to_keyframe,
    stage_scene,
)
from g1_mujoco_sim.policy import PolicyConfig, make_controller  # noqa: E402

RL_GYM = Path(os.environ.get("G1_RL_GYM", Path.home() / "unitree_rl_gym")).expanduser()
DESC_DIR = RL_GYM / "resources" / "robots" / "g1_description"
POLICY = RL_GYM / "deploy" / "pre_train" / "g1" / "motion.pt"
WORLD = Path(__file__).resolve().parent.parent / "worlds" / "warehouse.xml"

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    mark = "GECTI " if ok else "KALDI "
    print(f"[{mark}] {name}" + (f"  -- {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def main() -> int:
    print("=" * 72)
    print("G1 simülasyon çekirdeği duman testi")
    print("=" * 72)
    print(f"unitree_rl_gym : {RL_GYM}")

    # ---------------------------------------------------------------- 1
    paths = stage_scene(DESC_DIR, WORLD, timestep=0.002)
    model, data = load_model(paths.scene_xml, 0.002)
    reset_to_keyframe(model, data)
    pelvis = body_id(model, "pelvis")
    check("1. Sahne derlendi", model.nu == 12 and model.nq == 19,
          f"nq={model.nq} nv={model.nv} nu={model.nu} ngeom={model.ngeom}")

    # ---------------------------------------------------------------- 2
    cfg = PolicyConfig()
    ctrl = make_controller(str(POLICY) if POLICY.is_file() else "", cfg)
    check("2. RL politikası yüklendi", ctrl.name == "RLWalkController", ctrl.name)

    # ---------------------------------------------------------------- 3
    lidar = MID360Lidar(model, LidarConfig())
    lidar_xyz = np.array(DEFAULT_LIDAR_XYZ)
    lidar_rot_local = quat_to_rotmat_wxyz(rpy_to_quat_wxyz(*DEFAULT_LIDAR_RPY))

    def scan_now():
        prot = quat_to_rotmat_wxyz(data.xquat[pelvis])
        origin = data.xpos[pelvis] + prot @ lidar_xyz
        return lidar.scan(data, origin, prot @ lidar_rot_local), origin, prot

    t0 = time.perf_counter()
    for _ in range(10):
        pts, origin, prot = scan_now()
    scan_ms = (time.perf_counter() - t0) * 100.0
    budget_ms = 1000.0 / LidarConfig().rate_hz
    check(
        "3. LiDAR gerçek zaman bütçesinde",
        scan_ms < budget_ms * 0.5,
        f"{scan_ms:.1f} ms/tarama, bütçe {budget_ms:.0f} ms, "
        f"{pts.shape[0]} nokta/kare",
    )

    # ---------------------------------------------------------------- 4
    # TF zinciri: odom -> base_link -> pelvis -> livox_frame
    pos = data.xpos[pelvis].copy()
    quat = data.xquat[pelvis].copy()
    yaw = yaw_from_quat_wxyz(quat)
    base_quat = quat_from_yaw_wxyz(yaw)
    rel_quat = quat_mul_wxyz(quat_conj_wxyz(base_quat), quat)

    R_odom_base = quat_to_rotmat_wxyz(base_quat)
    t_odom_base = np.array([pos[0], pos[1], 0.0])
    R_base_pelvis = quat_to_rotmat_wxyz(rel_quat)
    t_base_pelvis = np.array([0.0, 0.0, pos[2]])

    # Rastgele bir noktayı TF zinciriyle dünyaya taşı
    idx = np.linspace(0, pts.shape[0] - 1, 50).astype(int)
    p_lidar = pts[idx, :3].astype(np.float64)
    p_pelvis = p_lidar @ lidar_rot_local.T + lidar_xyz
    p_base = p_pelvis @ R_base_pelvis.T + t_base_pelvis
    p_world_tf = p_base @ R_odom_base.T + t_odom_base

    # Doğrudan hesap (simülasyonun kullandığı yol)
    p_world_direct = (p_lidar @ (prot @ lidar_rot_local).T) + origin

    err = np.abs(p_world_tf - p_world_direct).max()
    check("4. TF zinciri tutarlı (base_link/pelvis ayrıştırması)", err < 1e-9,
          f"max hata {err:.2e} m")

    # LiDAR noktaları gerçekten duvarlara mı denk geliyor? (|x|<9, |y|<6)
    r = np.linalg.norm(p_world_direct[:, :2], axis=1)
    check("4b. Nokta bulutu ortam sınırları içinde", float(r.max()) < 16.0,
          f"en uzak yatay menzil {r.max():.2f} m")

    # ---------------------------------------------------------------- 5
    # Basit "hedefe git": Nav2'nin yerine geçen P denetleyici.
    goal = np.array([4.0, -2.5])
    reset_to_keyframe(model, data)
    ctrl.reset()

    dt = model.opt.timestep
    dec = 10
    max_steps = int(60.0 / dt)
    reached = False
    lidar_period_steps = int(round((1.0 / LidarConfig().rate_hz) / dt))
    scans = 0
    min_clearance = 1e9

    t_start = time.perf_counter()
    for i in range(max_steps):
        p = data.xpos[pelvis]
        yaw = yaw_from_quat_wxyz(data.xquat[pelvis])
        d = goal - p[:2]
        dist = float(np.linalg.norm(d))
        if dist < 0.35:
            reached = True
            break

        heading = math.atan2(d[1], d[0])
        yaw_err = (heading - yaw + math.pi) % (2 * math.pi) - math.pi
        # Nav2 benzeri: yön hatası büyükse önce dön
        vx = 0.45 if abs(yaw_err) < 0.6 else 0.12
        wz = float(np.clip(1.2 * yaw_err, -0.7, 0.7))
        ctrl.set_command(vx, 0.0, wz)

        qj = data.qpos[7:].astype(np.float32)
        dqj = data.qvel[6:].astype(np.float32)
        if i % dec == 0:
            ctrl.update(qj, dqj, data.qpos[3:7].copy(),
                        data.qvel[3:6].astype(np.float32), data.time)
        data.ctrl[:] = ctrl.compute_torques(qj, dqj)
        mujoco.mj_step(model, data)

        if i % lidar_period_steps == 0:
            pc, _, _ = scan_now()
            scans += 1
            if pc.shape[0]:
                min_clearance = min(min_clearance,
                                    float(np.linalg.norm(pc[:, :3], axis=1).min()))

        if data.xpos[pelvis][2] < 0.45:
            break

    wall = time.perf_counter() - t_start
    sim_t = data.time
    final = data.xpos[pelvis]
    check(
        "5. Robot işaretlenen hedefe yürüdü",
        reached,
        f"hedef=({goal[0]}, {goal[1]}) varış=({final[0]:.2f}, {final[1]:.2f}) "
        f"sim {sim_t:.1f} s",
    )
    check("5b. Robot ayakta kaldı", final[2] > 0.6, f"pelvis z = {final[2]:.2f} m")
    check(
        "5c. Fizik + LiDAR gerçek zamandan hızlı",
        wall < sim_t,
        f"RTF = {sim_t / wall:.1f}x ({scans} tarama), "
        f"en yakın engel {min_clearance:.2f} m",
    )

    print("-" * 72)
    if FAILURES:
        print(f"{len(FAILURES)} test BASARISIZ: {', '.join(FAILURES)}")
        return 1
    print("Tum testler gecti.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
