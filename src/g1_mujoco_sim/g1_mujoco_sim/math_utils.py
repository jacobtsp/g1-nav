"""Küçük matematik yardımcıları (MuJoCo <-> ROS dönüşümleri).

MuJoCo kuaterniyonları (w, x, y, z) sırasında tutar; ROS ise (x, y, z, w).
Bu modüldeki fonksiyonlar bu farkı tek yerde toplar.
"""

from __future__ import annotations

import numpy as np


def quat_wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
    """MuJoCo (w,x,y,z) -> ROS (x,y,z,w)."""
    return np.array([q[1], q[2], q[3], q[0]], dtype=np.float64)


def quat_xyzw_to_wxyz(q: np.ndarray) -> np.ndarray:
    """ROS (x,y,z,w) -> MuJoCo (w,x,y,z)."""
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def quat_mul_wxyz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """İki (w,x,y,z) kuaterniyonunun çarpımı: a * b."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )


def quat_conj_wxyz(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_to_rotmat_wxyz(q: np.ndarray) -> np.ndarray:
    """(w,x,y,z) kuaterniyonundan 3x3 rotasyon matrisi."""
    w, x, y, z = q
    n = w * w + x * x + y * y + z * z
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    wx, wy, wz = s * w * x, s * w * y, s * w * z
    xx, xy, xz = s * x * x, s * x * y, s * x * z
    yy, yz, zz = s * y * y, s * y * z, s * z * z
    return np.array(
        [
            [1.0 - (yy + zz), xy - wz, xz + wy],
            [xy + wz, 1.0 - (xx + zz), yz - wx],
            [xz - wy, yz + wx, 1.0 - (xx + yy)],
        ],
        dtype=np.float64,
    )


def yaw_from_quat_wxyz(q: np.ndarray) -> float:
    """Gövde kuaterniyonundan yaw (Z ekseni etrafında dönüş) açısı."""
    w, x, y, z = q
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def quat_from_yaw_wxyz(yaw: float) -> np.ndarray:
    """Sadece yaw içeren (w,x,y,z) kuaterniyon."""
    half = 0.5 * yaw
    return np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float64)


def gravity_orientation(quat_wxyz: np.ndarray) -> np.ndarray:
    """Yerçekimi vektörünün gövde çerçevesindeki izdüşümü.

    unitree_rl_gym'in ``deploy_mujoco.py`` dosyasındaki tanımla birebir aynıdır;
    politikanın gözlem vektörü bu tanıma göre eğitildiği için değiştirilmemelidir.
    """
    qw, qx, qy, qz = quat_wxyz
    g = np.zeros(3, dtype=np.float64)
    g[0] = 2.0 * (-qz * qx + qw * qy)
    g[1] = -2.0 * (qz * qy + qw * qx)
    g[2] = 1.0 - 2.0 * (qw * qw + qz * qz)
    return g


def rpy_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Roll-pitch-yaw (ZYX) açılarından (w,x,y,z) kuaterniyon."""
    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )


def wrap_to_pi(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)
