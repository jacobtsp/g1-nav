#!/usr/bin/env python3
"""Unitree G1 MuJoCo simülasyon düğümü.

Yayınlar
--------
``/clock`` (rosgraph_msgs/Clock)
    Simülasyon zamanı. Tüm yığın ``use_sim_time:=true`` ile çalışır.
``/livox/lidar`` (sensor_msgs/PointCloud2)
    MID-360 nokta bulutu, ``livox_frame`` çerçevesinde, 10 Hz.
    Gerçek robotta bu konuyu ``livox_ros_driver2`` yayınlar -- isim ve çerçeve
    bilerek aynı tutulmuştur.
``/odom`` (nav_msgs/Odometry) + TF ``odom -> base_link``
    Gövde odometrisi. İsteğe bağlı kayma (drift) enjeksiyonu ile.
``/imu/data`` (sensor_msgs/Imu)
``/joint_states`` (sensor_msgs/JointState)
``/g1/robot_status`` (std_msgs/String)

Abone olur
----------
``/cmd_vel`` (geometry_msgs/Twist)
    Nav2'den gelen hız komutu; RL yürüme politikasının komut girişine bağlanır.

TF ağacı
--------
``map`` (slam_toolbox) -> ``odom`` -> ``base_link`` -> ``pelvis``
-> {``livox_frame``, ``imu_link``}

``base_link`` gövdenin zemine izdüşümüdür (z = 0, yalnızca yaw). Nav2 ve
maliyet haritaları düzlemsel bir taban beklediği için humanoid gövdenin
yalpalaması ``base_link -> pelvis`` dönüşümünde tutulur.
"""

from __future__ import annotations

import math
import os
import threading
import time
from typing import Optional

import mujoco
import numpy as np
import rclpy
from geometry_msgs.msg import Quaternion, Transform, TransformStamped, Twist, Vector3
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, JointState, PointCloud2, PointField
from std_msgs.msg import String
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from .idle_freeze import IdleFreeze
from .lidar import LidarConfig, MID360Lidar
from .movers import MoverSet, load_movers
from .math_utils import (
    quat_conj_wxyz,
    quat_from_yaw_wxyz,
    quat_mul_wxyz,
    quat_to_rotmat_wxyz,
    quat_wxyz_to_xyzw,
    rpy_to_quat_wxyz,
    yaw_from_quat_wxyz,
)
from .mujoco_world import (
    DEFAULT_IMU_XYZ,
    DEFAULT_LIDAR_PITCH_DEG,
    DEFAULT_LIDAR_XYZ,
    STOCK_LIDAR_PITCH_DEG,
    body_id,
    load_model,
    reset_to_keyframe,
    stage_scene,
)
from .policy import PolicyConfig, make_controller

JOINT_NAMES = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
]


class G1MujocoSimNode(Node):
    """MuJoCo fiziği + MID-360 benzetimi + ROS 2 arayüzü."""

    def __init__(self) -> None:
        super().__init__("g1_mujoco_sim")

        # ----------------------------- parametreler -----------------------------
        p = self.declare_parameter
        p("g1_description_dir", "")
        p("policy_path", "")
        p("world_xml", "")
        p("robot_xml", "g1_12dof.xml")
        p("timestep", 0.002)
        p("control_decimation", 10)
        p("realtime_factor", 1.0)
        p("headless", False)
        p("arm_elbow_deg", 90.0)
        p("movers_file", "")

        p("odom_frame", "odom")
        p("base_frame", "base_link")
        p("pelvis_frame", "pelvis")
        p("lidar_frame", "livox_frame")
        p("imu_frame", "imu_link")

        p("lidar_topic", "/livox/lidar")
        p("cmd_vel_topic", "/cmd_vel")
        p("odom_topic", "/odom")

        p("lidar_rate_hz", 10.0)
        p("lidar_n_azimuth", 600)
        p("lidar_n_elevation", 32)
        p("lidar_range_max", 40.0)
        p("lidar_range_noise_std", 0.02)
        p("lidar_non_repetitive", True)
        p("lidar_pitch_deg", DEFAULT_LIDAR_PITCH_DEG)

        p("state_rate_hz", 50.0)
        p("odom_drift_per_meter", 0.0)
        p("odom_yaw_drift_per_rad", 0.0)
        p("publish_clock", True)

        p("cmd_vel_timeout", 0.5)
        p("fall_height_threshold", 0.45)
        p("auto_reset_on_fall", True)

        # Boşta duruş: komut gelmediğinde yerinde adım atmayı bırak.
        p("stand_still_when_idle", True)
        p("stand_deadband", 0.03)
        p("stand_delay", 0.4)
        p("stand_blend_time", 0.6)

        g = self.get_parameter
        self.timestep = float(g("timestep").value)
        self.control_decimation = int(g("control_decimation").value)
        self.realtime_factor = max(float(g("realtime_factor").value), 0.01)
        self.headless = bool(g("headless").value)

        self.odom_frame = g("odom_frame").value
        self.base_frame = g("base_frame").value
        self.pelvis_frame = g("pelvis_frame").value
        self.lidar_frame = g("lidar_frame").value
        self.imu_frame = g("imu_frame").value

        self.cmd_vel_timeout = float(g("cmd_vel_timeout").value)
        self.fall_height_threshold = float(g("fall_height_threshold").value)
        self.auto_reset_on_fall = bool(g("auto_reset_on_fall").value)
        self.publish_clock = bool(g("publish_clock").value)

        self.drift_per_m = float(g("odom_drift_per_meter").value)
        self.drift_per_rad = float(g("odom_yaw_drift_per_rad").value)

        # ------------------------------- sahne ---------------------------------
        desc_dir = g("g1_description_dir").value or os.environ.get("G1_DESCRIPTION_DIR", "")
        world_xml = g("world_xml").value
        if not world_xml:
            raise RuntimeError("world_xml parametresi zorunludur.")

        cfg = PolicyConfig()
        paths = stage_scene(
            desc_dir,
            world_xml,
            robot_xml_name=g("robot_xml").value,
            timestep=self.timestep,
            default_angles=cfg.default_angles,
            arm_elbow_deg=float(g("arm_elbow_deg").value),
        )
        self.model, self.data = load_model(paths.scene_xml, self.timestep)
        reset_to_keyframe(self.model, self.data)
        self.pelvis_bid = body_id(self.model, self.pelvis_frame)
        self.get_logger().info(
            f"MuJoCo modeli yüklendi: nq={self.model.nq} nu={self.model.nu} "
            f"ngeom={self.model.ngeom}"
        )

        # ----------------------------- kontrolcü -------------------------------
        policy_path = g("policy_path").value or os.environ.get("G1_POLICY_PATH", "")
        self.controller = make_controller(policy_path, cfg)
        self.get_logger().info(f"Lokomosyon kontrolcüsü: {self.controller.name}")

        # ---------------------------- boşta duruş ------------------------------
        self.idle_freeze = IdleFreeze(
            self.model,
            cfg.default_angles,
            deadband=float(g("stand_deadband").value),
            delay=float(g("stand_delay").value),
            blend_time=float(g("stand_blend_time").value),
            enabled=bool(g("stand_still_when_idle").value),
        )
        if self.idle_freeze.enabled:
            self.get_logger().info(
                "Boşta duruş AÇIK: komut kesilince robot "
                f"{self.idle_freeze.stand_height:.2f} m yükseklikte duruş pozunda "
                "kinematik olarak sabitlenir (boştayken fizik simüle edilmez). "
                "Kapatmak için: stand_still_when_idle:=false"
            )
        else:
            self.get_logger().info(
                "Boşta duruş KAPALI: robot politikanın doğal davranışıyla "
                "yerinde adım atmaya devam eder."
            )
        if self.controller.name == "StandController":
            self.get_logger().warn(
                "RL politikası yüklenemedi; robot yürümeyecek. "
                "torch kurulu mu ve policy_path doğru mu kontrol edin."
            )

        # -------------------------------- LiDAR --------------------------------
        self.lidar_cfg = LidarConfig(
            n_azimuth=int(g("lidar_n_azimuth").value),
            n_elevation=int(g("lidar_n_elevation").value),
            range_max=float(g("lidar_range_max").value),
            range_noise_std=float(g("lidar_range_noise_std").value),
            rate_hz=float(g("lidar_rate_hz").value),
            non_repetitive=bool(g("lidar_non_repetitive").value),
        )
        self.lidar = MID360Lidar(self.model, self.lidar_cfg)
        self.get_logger().info(
            f"MID-360 benzetimi: {self.lidar_cfg.points_per_frame} nokta/kare, "
            f"{self.lidar_cfg.points_per_second:.0f} nokta/s, "
            f"{self.lidar_cfg.rate_hz:.0f} Hz"
        )

        # LiDAR ve IMU'nun pelvis'e göre sabit pozları.
        # Pitch pozitif = aşağı eğim. Ayrıntılı gerekçe için mujoco_world.py
        # içindeki DEFAULT_LIDAR_PITCH_DEG açıklamasına bakın.
        pitch_deg = float(g("lidar_pitch_deg").value)
        self.lidar_xyz = np.array(DEFAULT_LIDAR_XYZ, dtype=np.float64)
        self.lidar_quat = rpy_to_quat_wxyz(0.0, math.radians(pitch_deg), 0.0)
        self.lidar_rot = quat_to_rotmat_wxyz(self.lidar_quat)
        lidar_h = float(self.data.xpos[self.pelvis_bid][2] + DEFAULT_LIDAR_XYZ[2])
        blind = lidar_h / math.tan(math.radians(7.0 + pitch_deg))
        self.get_logger().info(
            f"MID-360 montajı: {pitch_deg:.1f}° aşağı eğik "
            f"(stok {STOCK_LIDAR_PITCH_DEG:.1f}°), yerden {lidar_h:.2f} m. "
            f"Kör koni yarıçapı ~{blind:.1f} m -- bu mesafeden yakındaki "
            "zemin seviyesi taranmaz."
        )
        self.imu_xyz = np.array(DEFAULT_IMU_XYZ, dtype=np.float64)

        # ------------------------ hareketli engeller ---------------------------
        movers = load_movers(g("movers_file").value)
        self.movers = MoverSet(self.model, movers)
        if len(self.movers):
            self.get_logger().info(
                f"Hareketli engel: {len(self.movers)} adet "
                f"({', '.join(self.movers.names)})"
            )
        elif movers:
            self.get_logger().warn(
                "Hareketli engel tanımlandı ama sahnede bulunamadı. "
                "world:=warehouse_dynamic.xml kullanıyor musunuz?"
            )

        # ------------------------------ ROS arayüzü ----------------------------
        sensor_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=5,
        )
        latched = QoSProfile(
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.pub_cloud = self.create_publisher(PointCloud2, g("lidar_topic").value, sensor_qos)
        self.pub_odom = self.create_publisher(Odometry, g("odom_topic").value, 10)
        self.pub_imu = self.create_publisher(Imu, "/imu/data", sensor_qos)
        self.pub_joints = self.create_publisher(JointState, "/joint_states", 10)
        self.pub_status = self.create_publisher(String, "/g1/robot_status", latched)
        self.pub_clock = (
            self.create_publisher(Clock, "/clock", 10) if self.publish_clock else None
        )

        self.tf_broadcaster = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)
        self._publish_static_tf()

        self.sub_cmd = self.create_subscription(
            Twist, g("cmd_vel_topic").value, self._on_cmd_vel, 10
        )

        # -------------------------------- durum --------------------------------
        self._cmd_lock = threading.Lock()
        self._cmd = np.zeros(3, dtype=np.float32)
        self._last_cmd_time = 0.0
        self._state_period = 1.0 / float(g("state_rate_hz").value)
        self._lidar_period = 1.0 / self.lidar_cfg.rate_hz
        self._next_state_pub = 0.0
        self._next_lidar_pub = 0.0
        self._drift_xy = np.zeros(2)
        self._drift_yaw = 0.0
        self._prev_pos = self.data.xpos[self.pelvis_bid][:2].copy()
        self._prev_yaw = 0.0
        self._fall_count = 0
        self._was_frozen = False
        self._running = True

    # ==================================================================
    # ROS geri çağrıları
    # ==================================================================
    def _on_cmd_vel(self, msg: Twist) -> None:
        with self._cmd_lock:
            self._cmd = np.array(
                [msg.linear.x, msg.linear.y, msg.angular.z], dtype=np.float32
            )
            self._last_cmd_time = self.data.time

    def _publish_static_tf(self) -> None:
        stamp = self.get_clock().now().to_msg()
        transforms = []

        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = self.pelvis_frame
        t.child_frame_id = self.lidar_frame
        t.transform = Transform(
            translation=Vector3(
                x=float(self.lidar_xyz[0]),
                y=float(self.lidar_xyz[1]),
                z=float(self.lidar_xyz[2]),
            ),
            rotation=self._quat_msg(self.lidar_quat),
        )
        transforms.append(t)

        t2 = TransformStamped()
        t2.header.stamp = stamp
        t2.header.frame_id = self.pelvis_frame
        t2.child_frame_id = self.imu_frame
        t2.transform = Transform(
            translation=Vector3(
                x=float(self.imu_xyz[0]),
                y=float(self.imu_xyz[1]),
                z=float(self.imu_xyz[2]),
            ),
            rotation=Quaternion(x=0.0, y=0.0, z=0.0, w=1.0),
        )
        transforms.append(t2)

        self.static_tf.sendTransform(transforms)

    @staticmethod
    def _quat_msg(q_wxyz: np.ndarray) -> Quaternion:
        q = quat_wxyz_to_xyzw(q_wxyz)
        return Quaternion(x=float(q[0]), y=float(q[1]), z=float(q[2]), w=float(q[3]))

    # ==================================================================
    # Simülasyon döngüsü
    # ==================================================================
    def run(self) -> None:
        """Ana fizik döngüsü (ana iş parçacığında çalıştırılmalıdır)."""
        viewer = None
        if not self.headless:
            try:
                # NOT: "import mujoco.viewer" yazılmamalı -- bu, mujoco adını bu
                # fonksiyon kapsamında yerel değişken yapar ve headless modda
                # aşağıdaki mujoco.mj_step çağrısı UnboundLocalError verir.
                from mujoco import viewer as mj_viewer

                viewer = mj_viewer.launch_passive(
                    self.model, self.data, show_left_ui=False, show_right_ui=False
                )
                self.get_logger().info("MuJoCo görüntüleyicisi açıldı.")
            except Exception as exc:
                self.get_logger().warn(
                    f"MuJoCo görüntüleyicisi açılamadı ({exc}); headless devam ediliyor."
                )
                viewer = None

        self._publish_status("ready")
        step_counter = 0
        wall_start = time.perf_counter()
        sim_start = self.data.time

        try:
            while self._running and rclpy.ok():
                if viewer is not None and not viewer.is_running():
                    break

                # --- komut zaman aşımı ---
                with self._cmd_lock:
                    cmd = self._cmd.copy()
                    last_cmd = self._last_cmd_time
                if self.data.time - last_cmd > self.cmd_vel_timeout:
                    cmd = np.zeros(3, dtype=np.float32)
                self.controller.set_command(float(cmd[0]), float(cmd[1]), float(cmd[2]))

                # --- kontrol (50 Hz) ---
                qj = self.data.qpos[7:].astype(np.float32)
                dqj = self.data.qvel[6:].astype(np.float32)
                if step_counter % self.control_decimation == 0:
                    self.controller.update(
                        qj,
                        dqj,
                        self.data.qpos[3:7].copy(),
                        self.data.qvel[3:6].astype(np.float32),
                        self.data.time,
                    )

                # --- hareketli engeller (fizikten ÖNCE konumlandırılır) ---
                if len(self.movers):
                    self.movers.step(
                        self.data, self.timestep,
                        self.data.xpos[self.pelvis_bid][:2],
                    )

                # --- fizik ---
                self.data.ctrl[:] = self.controller.compute_torques(qj, dqj)
                mujoco.mj_step(self.model, self.data)
                step_counter += 1

                # --- boşta duruş (kinematik sabitleme) ---
                frozen = self.idle_freeze.apply(self.data, cmd, self.timestep)
                if frozen != self._was_frozen:
                    if frozen:
                        self._publish_status("standing")
                    else:
                        # Serbest bırakırken politikayı sıfırla: robot varsayılan
                        # duruşta ve hızları sıfır, yani başlangıç koşuluyla aynı.
                        self.controller.reset()
                        self._publish_status("walking")
                    self._was_frozen = frozen

                # --- yayınlar ---
                now = self.data.time
                # /clock 100 Hz -- fizik 500 Hz'de dönüyor, her adımda yayınlamak
                # gereksiz yük getirir.
                if self.pub_clock is not None and step_counter % 5 == 0:
                    self._publish_clock(now)
                if now >= self._next_state_pub:
                    self._next_state_pub = now + self._state_period
                    self._publish_state(now)
                if now >= self._next_lidar_pub:
                    self._next_lidar_pub = now + self._lidar_period
                    self._publish_lidar(now)

                self._check_fall()

                if viewer is not None and step_counter % 20 == 0:
                    viewer.sync()

                # --- gerçek zaman ile eşleme ---
                target_wall = wall_start + (now - sim_start) / self.realtime_factor
                sleep = target_wall - time.perf_counter()
                if sleep > 0:
                    time.sleep(sleep)
                elif sleep < -1.0:
                    # Çok geri kaldıysak zaman referansını sıfırla (uyarı ver).
                    wall_start = time.perf_counter()
                    sim_start = now
                    self.get_logger().warn(
                        "Simülasyon gerçek zamanın gerisinde kaldı; "
                        "lidar_n_azimuth / lidar_n_elevation değerlerini düşürün.",
                        throttle_duration_sec=10.0,
                    )
        finally:
            if viewer is not None:
                viewer.close()
            self._publish_status("stopped")

    def stop(self) -> None:
        self._running = False

    # ==================================================================
    # Yayın yardımcıları
    # ==================================================================
    def _ros_time(self, sim_time: float):
        sec = int(sim_time)
        nanosec = int(round((sim_time - sec) * 1e9))
        if nanosec >= 1_000_000_000:
            sec += 1
            nanosec -= 1_000_000_000
        return sec, nanosec

    def _stamp(self, sim_time: float):
        from builtin_interfaces.msg import Time

        sec, nanosec = self._ros_time(sim_time)
        return Time(sec=sec, nanosec=nanosec)

    def _publish_clock(self, sim_time: float) -> None:
        msg = Clock()
        msg.clock = self._stamp(sim_time)
        self.pub_clock.publish(msg)

    def _publish_status(self, text: str) -> None:
        msg = String()
        msg.data = text
        self.pub_status.publish(msg)

    def _base_pose(self):
        """Gövde pozunu ``base_link`` (zemin izdüşümü) ve pelvis olarak ayırır."""
        pos = self.data.xpos[self.pelvis_bid].copy()
        quat = self.data.xquat[self.pelvis_bid].copy()
        yaw = yaw_from_quat_wxyz(quat)

        # base_link: x, y gerçek; z = 0; yalnızca yaw
        base_pos = np.array([pos[0], pos[1], 0.0])
        base_quat = quat_from_yaw_wxyz(yaw)

        # base_link -> pelvis: kalan roll/pitch ve yükseklik
        rel_quat = quat_mul_wxyz(quat_conj_wxyz(base_quat), quat)
        rel_pos = np.array([0.0, 0.0, pos[2]])
        return base_pos, base_quat, rel_pos, rel_quat, yaw

    def _apply_drift(self, base_pos, yaw):
        """İsteğe bağlı odometri kayması -- SLAM'in düzeltme yaptığını görmek için."""
        if self.drift_per_m <= 0.0 and self.drift_per_rad <= 0.0:
            return base_pos, yaw
        d_xy = base_pos[:2] - self._prev_pos
        dist = float(np.linalg.norm(d_xy))
        d_yaw = yaw - self._prev_yaw
        d_yaw = (d_yaw + math.pi) % (2 * math.pi) - math.pi
        self._prev_pos = base_pos[:2].copy()
        self._prev_yaw = yaw

        self._drift_yaw += self.drift_per_rad * abs(d_yaw) + self.drift_per_m * dist * 0.1
        c, s = math.cos(self._drift_yaw), math.sin(self._drift_yaw)
        rot = np.array([[c, -s], [s, c]])
        self._drift_xy += self.drift_per_m * dist * np.array([0.5, 0.5])
        drifted_xy = rot @ base_pos[:2] + self._drift_xy
        return np.array([drifted_xy[0], drifted_xy[1], 0.0]), yaw + self._drift_yaw

    def _publish_state(self, sim_time: float) -> None:
        stamp = self._stamp(sim_time)
        base_pos, base_quat, rel_pos, rel_quat, yaw = self._base_pose()
        base_pos, yaw_odom = self._apply_drift(base_pos, yaw)
        if self.drift_per_m > 0.0 or self.drift_per_rad > 0.0:
            base_quat = quat_from_yaw_wxyz(yaw_odom)

        # --- TF: odom -> base_link ---
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = self.odom_frame
        t.child_frame_id = self.base_frame
        t.transform.translation = Vector3(
            x=float(base_pos[0]), y=float(base_pos[1]), z=0.0
        )
        t.transform.rotation = self._quat_msg(base_quat)

        # --- TF: base_link -> pelvis ---
        t2 = TransformStamped()
        t2.header.stamp = stamp
        t2.header.frame_id = self.base_frame
        t2.child_frame_id = self.pelvis_frame
        t2.transform.translation = Vector3(
            x=0.0, y=0.0, z=float(rel_pos[2])
        )
        t2.transform.rotation = self._quat_msg(rel_quat)

        self.tf_broadcaster.sendTransform([t, t2])

        # --- Odometry ---
        lin_world = self.data.qvel[0:3].copy()
        ang_world = self.data.qvel[3:6].copy()
        c, s = math.cos(yaw), math.sin(yaw)
        vx = c * lin_world[0] + s * lin_world[1]
        vy = -s * lin_world[0] + c * lin_world[1]

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self.odom_frame
        odom.child_frame_id = self.base_frame
        odom.pose.pose.position.x = float(base_pos[0])
        odom.pose.pose.position.y = float(base_pos[1])
        odom.pose.pose.position.z = 0.0
        odom.pose.pose.orientation = self._quat_msg(base_quat)
        odom.twist.twist.linear.x = float(vx)
        odom.twist.twist.linear.y = float(vy)
        odom.twist.twist.angular.z = float(ang_world[2])
        cov = [0.0] * 36
        cov[0] = cov[7] = 0.02
        cov[14] = cov[21] = cov[28] = 1e6
        cov[35] = 0.05
        odom.pose.covariance = cov
        odom.twist.covariance = cov
        self.pub_odom.publish(odom)

        # --- IMU ---
        quat = self.data.xquat[self.pelvis_bid].copy()
        rot = quat_to_rotmat_wxyz(quat)
        imu = Imu()
        imu.header.stamp = stamp
        imu.header.frame_id = self.imu_frame
        imu.orientation = self._quat_msg(quat)
        omega_body = self.data.qvel[3:6]
        imu.angular_velocity = Vector3(
            x=float(omega_body[0]), y=float(omega_body[1]), z=float(omega_body[2])
        )
        acc_world = np.array([0.0, 0.0, 9.81])
        acc_body = rot.T @ acc_world
        imu.linear_acceleration = Vector3(
            x=float(acc_body[0]), y=float(acc_body[1]), z=float(acc_body[2])
        )
        self.pub_imu.publish(imu)

        # --- JointState ---
        js = JointState()
        js.header.stamp = stamp
        js.name = JOINT_NAMES
        js.position = [float(v) for v in self.data.qpos[7:19]]
        js.velocity = [float(v) for v in self.data.qvel[6:18]]
        js.effort = [float(v) for v in self.data.ctrl[:12]]
        self.pub_joints.publish(js)

    def _publish_lidar(self, sim_time: float) -> None:
        pelvis_pos = self.data.xpos[self.pelvis_bid]
        pelvis_rot = quat_to_rotmat_wxyz(self.data.xquat[self.pelvis_bid])

        origin = pelvis_pos + pelvis_rot @ self.lidar_xyz
        rot = pelvis_rot @ self.lidar_rot

        pts = self.lidar.scan(self.data, origin, rot)
        msg = self._make_cloud(pts, self._stamp(sim_time))
        self.pub_cloud.publish(msg)

    def _make_cloud(self, pts: np.ndarray, stamp) -> PointCloud2:
        msg = PointCloud2()
        msg.header.stamp = stamp
        msg.header.frame_id = self.lidar_frame
        msg.height = 1
        msg.width = int(pts.shape[0])
        msg.fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1),
        ]
        msg.is_bigendian = False
        msg.point_step = 16
        msg.row_step = msg.point_step * msg.width
        msg.is_dense = True
        msg.data = np.ascontiguousarray(pts, dtype=np.float32).tobytes()
        return msg

    def _check_fall(self) -> None:
        z = self.data.xpos[self.pelvis_bid][2]
        if z >= self.fall_height_threshold:
            self._fall_count = 0
            return
        self._fall_count += 1
        # 0.2 s boyunca düşük kalırsa gerçekten düşmüştür.
        if self._fall_count < int(0.2 / self.timestep):
            return
        self._fall_count = 0
        self.get_logger().error(f"Robot düştü (pelvis z = {z:.2f} m).")
        self._publish_status("fallen")
        if not self.auto_reset_on_fall:
            self._running = False
            return

        # ÖNEMLİ: robot BULUNDUĞU YERDE ayağa kaldırılır, başlangıç noktasına
        # ışınlanmaz.
        #
        # Eskiden burada reset_to_keyframe() çağrılıyordu ve robot (0, 0)'a
        # geri dönüyordu. Odometri o anda süreksiz biçimde sıçradığı için
        # AMCL'in parçacık filtresi bozuluyor, konum kestirimi kayıyordu
        # (haritalama modunda da harita lekeleniyordu). x, y ve yaw korunursa
        # odom sürekli kalır ve konumlanma bozulmaz.
        x = float(self.data.qpos[0])
        y = float(self.data.qpos[1])
        yaw = yaw_from_quat_wxyz(self.data.qpos[3:7])

        self.data.qpos[:] = 0.0
        self.data.qpos[0] = x
        self.data.qpos[1] = y
        self.data.qpos[2] = self.idle_freeze.stand_height
        self.data.qpos[3:7] = quat_from_yaw_wxyz(yaw)
        self.data.qpos[7:] = self.controller.cfg.default_angles
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.controller.reset()
        self.idle_freeze.reset()
        self._was_frozen = False
        self._prev_pos = np.array([x, y])
        self._prev_yaw = yaw
        self.get_logger().warn(
            f"Robot bulunduğu yerde ayağa kaldırıldı ({x:.2f}, {y:.2f}). "
            "Odometri sürekli kaldı; konumlanma bozulmamalı."
        )
        self._publish_status("reset")


def main(argv: Optional[list] = None) -> None:
    rclpy.init(args=argv)
    node = G1MujocoSimNode()

    executor_thread = threading.Thread(
        target=lambda: rclpy.spin(node), daemon=True, name="rclpy_spin"
    )
    executor_thread.start()

    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
