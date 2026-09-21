#!/usr/bin/env python3
"""Gerçek Unitree G1 <-> ROS 2 Nav2 köprüsü.

Simülasyon düğümünün gerçek robottaki karşılığıdır ve **aynı** ROS arayüzünü
sunar, böylece slam_toolbox / Nav2 / RViz yapılandırması hiç değişmez:

* ``/cmd_vel`` (geometry_msgs/Twist) dinler  -> ``LocoClient.Move(vx, vy, wz)``
* ``/odom`` (nav_msgs/Odometry) + TF ``odom -> base_link -> pelvis`` yayınlar
* ``/imu/data``, ``/joint_states`` yayınlar

Gereksinimler
-------------
* ``unitree_sdk2py`` (https://github.com/unitreerobotics/unitree_sdk2_python)
* G1 ile aynı ağda olan bir arayüz (varsayılan ``eth0``)
* Robotun dahili hareket kontrol servisi (loco) AÇIK olmalıdır.

GÜVENLİK
--------
Bu düğüm robota gerçek hız komutu gönderir. İlk denemede:

1. ``max_vx`` / ``max_wz`` değerlerini düşük tutun (yaml'daki varsayılanlar).
2. Robotu geniş, engelsiz bir alanda ve acil durdurma kumandası elinizdeyken
   çalıştırın.
3. Önce ``ros2 topic pub /cmd_vel ...`` ile tek tek komut deneyin, Nav2'yi
   sonra devreye alın.

Robotun kendi kestirimi (SportModeState) kayar; slam_toolbox bunu
``map -> odom`` düzeltmesiyle telafi eder. Uzun süreli görevlerde daha iyi
odometri için FAST-LIO gibi bir LiDAR-inertial odometri çalıştırıp bu düğümü
``odom_source: external`` ile yalnızca komut köprüsü olarak kullanın.
"""

from __future__ import annotations

import math
import threading
from typing import Optional

import numpy as np
import rclpy
from geometry_msgs.msg import Quaternion, TransformStamped, Twist, Vector3
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import Imu, JointState
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

# Simülasyonla aynı eklem sırası.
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

# Resmi URDF'ten: pelvis -> imu_in_pelvis
IMU_XYZ = (0.04525, 0.0, -0.08339)


def quat_from_yaw(yaw: float) -> Quaternion:
    return Quaternion(x=0.0, y=0.0, z=math.sin(yaw * 0.5), w=math.cos(yaw * 0.5))


def yaw_from_quat_wxyz(q) -> float:
    w, x, y, z = q[0], q[1], q[2], q[3]
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class G1RealBridge(Node):
    def __init__(self) -> None:
        super().__init__("g1_real_bridge")

        p = self.declare_parameter
        p("network_interface", "eth0")
        p("odom_frame", "odom")
        p("base_frame", "base_link")
        p("pelvis_frame", "pelvis")
        p("imu_frame", "imu_link")
        p("cmd_vel_topic", "/cmd_vel")
        p("odom_topic", "/odom")
        p("publish_rate_hz", 50.0)
        p("max_vx", 0.40)
        p("min_vx", -0.20)
        p("max_vy", 0.20)
        p("max_wz", 0.50)
        p("cmd_vel_timeout", 0.4)
        p("auto_start_loco", False)
        p("odom_source", "sportmode")
        p("pelvis_height", 0.78)

        g = self.get_parameter
        self.odom_frame = g("odom_frame").value
        self.base_frame = g("base_frame").value
        self.pelvis_frame = g("pelvis_frame").value
        self.imu_frame = g("imu_frame").value
        self.max_vx = float(g("max_vx").value)
        self.min_vx = float(g("min_vx").value)
        self.max_vy = float(g("max_vy").value)
        self.max_wz = float(g("max_wz").value)
        self.cmd_timeout = float(g("cmd_vel_timeout").value)
        self.odom_source = g("odom_source").value
        self.pelvis_height = float(g("pelvis_height").value)

        self._lock = threading.Lock()
        self._cmd = np.zeros(3)
        self._last_cmd = self.get_clock().now()
        self._state = None
        self._low_state = None

        self._init_sdk(g("network_interface").value, bool(g("auto_start_loco").value))

        sensor_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=5,
        )
        self.pub_odom = self.create_publisher(Odometry, g("odom_topic").value, 10)
        self.pub_imu = self.create_publisher(Imu, "/imu/data", sensor_qos)
        self.pub_joints = self.create_publisher(JointState, "/joint_states", 10)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)
        self._publish_static_tf()

        self.create_subscription(Twist, g("cmd_vel_topic").value, self._on_cmd_vel, 10)

        rate = float(g("publish_rate_hz").value)
        self.create_timer(1.0 / rate, self._publish_state)
        self.create_timer(0.02, self._send_command)  # 50 Hz hız komutu

        self.get_logger().info(
            "G1 köprüsü hazır. Hız sınırları: "
            f"vx [{self.min_vx}, {self.max_vx}] m/s, |vy| <= {self.max_vy} m/s, "
            f"|wz| <= {self.max_wz} rad/s"
        )

    # ------------------------------------------------------------------
    # unitree_sdk2py
    # ------------------------------------------------------------------
    def _init_sdk(self, iface: str, auto_start: bool) -> None:
        self.loco = None
        try:
            from unitree_sdk2py.core.channel import (  # type: ignore
                ChannelFactoryInitialize,
                ChannelSubscriber,
            )
            from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient  # type: ignore
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_  # type: ignore
        except Exception as exc:
            self.get_logger().fatal(
                "unitree_sdk2py bulunamadı (%s).\n"
                "Kurulum:\n"
                "  git clone https://github.com/unitreerobotics/unitree_sdk2_python.git\n"
                "  cd unitree_sdk2_python && pip3 install -e ." % exc
            )
            raise

        ChannelFactoryInitialize(0, iface)

        self.loco = LocoClient()
        self.loco.SetTimeout(10.0)
        self.loco.Init()
        if auto_start:
            self.get_logger().warn("LocoClient.Start() çağrılıyor -- robot ayağa kalkacak!")
            try:
                self.loco.Start()
            except Exception as exc:
                self.get_logger().error(f"LocoClient.Start() başarısız: {exc}")

        # Alt seviye durum (eklem açıları + IMU)
        self._low_sub = ChannelSubscriber("rt/lowstate", LowState_)
        self._low_sub.Init(self._on_low_state, 10)

        if self.odom_source == "sportmode":
            try:
                from unitree_sdk2py.idl.unitree_go.msg.dds_ import (  # type: ignore
                    SportModeState_,
                )

                self._sport_sub = ChannelSubscriber("rt/odommodestate", SportModeState_)
                self._sport_sub.Init(self._on_sport_state, 10)
                self.get_logger().info("Odometri kaynağı: rt/odommodestate (robot kestirimi)")
            except Exception as exc:
                self.get_logger().warn(
                    f"SportModeState aboneliği kurulamadı ({exc}); "
                    "odometri dış kaynaktan beklenecek."
                )
                self.odom_source = "external"
        else:
            self.get_logger().info(
                "Odometri kaynağı: harici (bu düğüm /odom ve odom->base_link yayınlamaz)."
            )

    def _on_low_state(self, msg) -> None:
        self._low_state = msg

    def _on_sport_state(self, msg) -> None:
        self._state = msg

    # ------------------------------------------------------------------
    # ROS
    # ------------------------------------------------------------------
    def _publish_static_tf(self) -> None:
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = self.pelvis_frame
        t.child_frame_id = self.imu_frame
        t.transform.translation = Vector3(x=IMU_XYZ[0], y=IMU_XYZ[1], z=IMU_XYZ[2])
        t.transform.rotation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
        # NOT: pelvis -> livox_frame dönüşümünü livox_ros_driver2 veya ayrı bir
        # static_transform_publisher yayınlamalıdır (bkz. README).
        self.static_tf.sendTransform([t])

    def _on_cmd_vel(self, msg: Twist) -> None:
        with self._lock:
            self._cmd = np.array(
                [
                    float(np.clip(msg.linear.x, self.min_vx, self.max_vx)),
                    float(np.clip(msg.linear.y, -self.max_vy, self.max_vy)),
                    float(np.clip(msg.angular.z, -self.max_wz, self.max_wz)),
                ]
            )
            self._last_cmd = self.get_clock().now()

    def _send_command(self) -> None:
        if self.loco is None:
            return
        with self._lock:
            cmd = self._cmd.copy()
            last = self._last_cmd
        age = (self.get_clock().now() - last).nanoseconds * 1e-9
        if age > self.cmd_timeout:
            cmd = np.zeros(3)
        try:
            self.loco.Move(float(cmd[0]), float(cmd[1]), float(cmd[2]))
        except Exception as exc:
            self.get_logger().error(f"LocoClient.Move başarısız: {exc}", throttle_duration_sec=2.0)

    def _publish_state(self) -> None:
        stamp = self.get_clock().now().to_msg()

        # --- eklem durumu + IMU ---
        ls = self._low_state
        if ls is not None:
            js = JointState()
            js.header.stamp = stamp
            js.name = JOINT_NAMES
            js.position = [float(ls.motor_state[i].q) for i in range(12)]
            js.velocity = [float(ls.motor_state[i].dq) for i in range(12)]
            js.effort = [float(ls.motor_state[i].tau_est) for i in range(12)]
            self.pub_joints.publish(js)

            imu = Imu()
            imu.header.stamp = stamp
            imu.header.frame_id = self.imu_frame
            q = ls.imu_state.quaternion  # (w, x, y, z)
            imu.orientation = Quaternion(
                x=float(q[1]), y=float(q[2]), z=float(q[3]), w=float(q[0])
            )
            g = ls.imu_state.gyroscope
            a = ls.imu_state.accelerometer
            imu.angular_velocity = Vector3(x=float(g[0]), y=float(g[1]), z=float(g[2]))
            imu.linear_acceleration = Vector3(x=float(a[0]), y=float(a[1]), z=float(a[2]))
            self.pub_imu.publish(imu)

        if self.odom_source != "sportmode":
            return

        st = self._state
        if st is None:
            return

        px, py = float(st.position[0]), float(st.position[1])
        yaw = float(st.imu_state.rpy[2])
        vx, vy = float(st.velocity[0]), float(st.velocity[1])
        wz = float(st.yaw_speed)

        # --- TF: odom -> base_link (zemin izdüşümü, yalnızca yaw) ---
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = self.odom_frame
        t.child_frame_id = self.base_frame
        t.transform.translation = Vector3(x=px, y=py, z=0.0)
        t.transform.rotation = quat_from_yaw(yaw)

        # --- TF: base_link -> pelvis (roll/pitch + yükseklik) ---
        roll = float(st.imu_state.rpy[0])
        pitch = float(st.imu_state.rpy[1])
        cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
        cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
        t2 = TransformStamped()
        t2.header.stamp = stamp
        t2.header.frame_id = self.base_frame
        t2.child_frame_id = self.pelvis_frame
        height = float(st.position[2]) if abs(st.position[2]) > 1e-3 else self.pelvis_height
        t2.transform.translation = Vector3(x=0.0, y=0.0, z=height)
        t2.transform.rotation = Quaternion(
            x=sr * cp, y=cr * sp, z=-sr * sp, w=cr * cp
        )

        self.tf_broadcaster.sendTransform([t, t2])

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self.odom_frame
        odom.child_frame_id = self.base_frame
        odom.pose.pose.position.x = px
        odom.pose.pose.position.y = py
        odom.pose.pose.orientation = quat_from_yaw(yaw)
        odom.twist.twist.linear.x = vx
        odom.twist.twist.linear.y = vy
        odom.twist.twist.angular.z = wz
        cov = [0.0] * 36
        cov[0] = cov[7] = 0.05
        cov[14] = cov[21] = cov[28] = 1e6
        cov[35] = 0.10
        odom.pose.covariance = cov
        odom.twist.covariance = cov
        self.pub_odom.publish(odom)

    def stop_robot(self) -> None:
        if self.loco is not None:
            try:
                self.loco.Move(0.0, 0.0, 0.0)
            except Exception:
                pass


def main(argv: Optional[list] = None) -> None:
    rclpy.init(args=argv)
    node = G1RealBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_robot()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
