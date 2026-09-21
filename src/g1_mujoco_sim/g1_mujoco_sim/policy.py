"""G1 için alt seviye lokomosyon kontrolcüleri.

İki kontrolcü vardır ve ikisi de aynı arayüzü uygular:

* :class:`RLWalkController` -- unitree_rl_gym'in önceden eğitilmiş TorchScript
  yürüme politikasını (``deploy/pre_train/g1/motion.pt``) çalıştırır. Gözlem
  vektörü ve ölçekler ``deploy_mujoco.py`` ile birebir aynıdır; aksi hâlde
  politika anlamsız çıktı üretir.
* :class:`StandController` -- torch veya politika dosyası yoksa devreye giren
  basit PD duruş kontrolcüsü. Robot yürümez ama yığının geri kalanı
  (LiDAR, SLAM, RViz) çalışmaya devam eder.

Her iki kontrolcü de :meth:`compute_torques` ile doğrudan eyleyici torkunu
döndürür; MuJoCo modelindeki 12 eyleyici ``motor`` tipindedir.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

LOGGER = logging.getLogger(__name__)


@dataclass
class PolicyConfig:
    """unitree_rl_gym ``configs/g1.yaml`` ile aynı değerler."""

    kps: np.ndarray = field(
        default_factory=lambda: np.array(
            [100, 100, 100, 150, 40, 40, 100, 100, 100, 150, 40, 40], dtype=np.float32
        )
    )
    kds: np.ndarray = field(
        default_factory=lambda: np.array(
            [2, 2, 2, 4, 2, 2, 2, 2, 2, 4, 2, 2], dtype=np.float32
        )
    )
    default_angles: np.ndarray = field(
        default_factory=lambda: np.array(
            [-0.1, 0.0, 0.0, 0.3, -0.2, 0.0, -0.1, 0.0, 0.0, 0.3, -0.2, 0.0],
            dtype=np.float32,
        )
    )
    ang_vel_scale: float = 0.25
    dof_pos_scale: float = 1.0
    dof_vel_scale: float = 0.05
    action_scale: float = 0.25
    cmd_scale: np.ndarray = field(
        default_factory=lambda: np.array([2.0, 2.0, 0.25], dtype=np.float32)
    )
    num_actions: int = 12
    num_obs: int = 47
    gait_period: float = 0.8


def pd_control(
    target_q: np.ndarray,
    q: np.ndarray,
    kp: np.ndarray,
    target_dq: np.ndarray,
    dq: np.ndarray,
    kd: np.ndarray,
) -> np.ndarray:
    """Pozisyon hedefinden tork hesaplar."""
    return (target_q - q) * kp + (target_dq - dq) * kd


class BaseController:
    """Ortak arayüz."""

    #: Politikanın güvenli çalıştığı hız aralığı (m/s, m/s, rad/s).
    cmd_limits = np.array([[-0.5, 0.8], [-0.4, 0.4], [-0.8, 0.8]], dtype=np.float32)

    def __init__(self, cfg: Optional[PolicyConfig] = None) -> None:
        self.cfg = cfg or PolicyConfig()
        self.cmd = np.zeros(3, dtype=np.float32)
        self.action = np.zeros(self.cfg.num_actions, dtype=np.float32)
        self.target_dof_pos = self.cfg.default_angles.copy()
        self._steps = 0


    def set_command(self, vx: float, vy: float, wz: float) -> None:
        """Nav2'den gelen /cmd_vel komutunu politikanın aralığına kırpar."""
        raw = np.array([vx, vy, wz], dtype=np.float32)
        self.cmd = np.clip(raw, self.cmd_limits[:, 0], self.cmd_limits[:, 1])

    def reset(self) -> None:
        self.action[:] = 0.0
        self.target_dof_pos = self.cfg.default_angles.copy()
        self._steps = 0

    def update(self, qj: np.ndarray, dqj: np.ndarray, quat: np.ndarray, omega: np.ndarray,
               sim_time: float) -> None:
        """Kontrol frekansında (50 Hz) çağrılır; yeni eklem hedeflerini üretir."""
        raise NotImplementedError

    def compute_torques(self, qj: np.ndarray, dqj: np.ndarray) -> np.ndarray:
        """Fizik frekansında (500 Hz) çağrılır."""
        return pd_control(
            self.target_dof_pos,
            qj,
            self.cfg.kps,
            np.zeros_like(self.cfg.kds),
            dqj,
            self.cfg.kds,
        )

    @property
    def name(self) -> str:
        return type(self).__name__


class StandController(BaseController):
    """Politika yokken robotu varsayılan duruşta tutar."""

    def update(self, qj, dqj, quat, omega, sim_time):  # noqa: D102
        self.target_dof_pos = self.cfg.default_angles.copy()


class RLWalkController(BaseController):
    """unitree_rl_gym TorchScript yürüme politikası."""

    def __init__(self, policy_path: str, cfg: Optional[PolicyConfig] = None) -> None:
        super().__init__(cfg)
        import torch  # yerel import: torch yoksa StandController'a düşülebilsin

        self._torch = torch
        torch.set_num_threads(1)
        self.policy = torch.jit.load(policy_path, map_location="cpu")
        self.policy.eval()
        self.obs = np.zeros(self.cfg.num_obs, dtype=np.float32)
        LOGGER.info("RL yürüme politikası yüklendi: %s", policy_path)

    def update(self, qj, dqj, quat, omega, sim_time):  # noqa: D102
        from .math_utils import gravity_orientation

        c = self.cfg
        qj_s = (qj - c.default_angles) * c.dof_pos_scale
        dqj_s = dqj * c.dof_vel_scale
        grav = gravity_orientation(quat).astype(np.float32)
        omega_s = (omega * c.ang_vel_scale).astype(np.float32)

        phase = (sim_time % c.gait_period) / c.gait_period
        sin_phase = np.sin(2.0 * np.pi * phase)
        cos_phase = np.cos(2.0 * np.pi * phase)

        n = c.num_actions
        self.obs[:3] = omega_s
        self.obs[3:6] = grav
        self.obs[6:9] = self.cmd * c.cmd_scale
        self.obs[9:9 + n] = qj_s
        self.obs[9 + n:9 + 2 * n] = dqj_s
        self.obs[9 + 2 * n:9 + 3 * n] = self.action
        self.obs[9 + 3 * n:9 + 3 * n + 2] = np.array([sin_phase, cos_phase], dtype=np.float32)

        with self._torch.no_grad():
            tensor = self._torch.from_numpy(self.obs).unsqueeze(0)
            self.action = self.policy(tensor).detach().numpy().squeeze().astype(np.float32)

        self.target_dof_pos = self.action * c.action_scale + c.default_angles


def make_controller(policy_path: Optional[str], cfg: Optional[PolicyConfig] = None) -> BaseController:
    """Politika yüklenebiliyorsa RL kontrolcüsünü, aksi hâlde duruş kontrolcüsünü döndürür."""
    if not policy_path:
        LOGGER.warning("policy_path boş -- duruş (stand) kontrolcüsü kullanılıyor.")
        return StandController(cfg)
    try:
        return RLWalkController(policy_path, cfg)
    except Exception as exc:  # pragma: no cover - ortama bağlı
        LOGGER.error(
            "RL politikası yüklenemedi (%s). Duruş kontrolcüsüne geçiliyor. "
            "torch kurulu mu ve motion.pt yolu doğru mu?",
            exc,
        )
        return StandController(cfg)
