"""Boşta duruş: komut yokken robotu temiz bir duruş pozunda sabitler.

Neden gerekli?
--------------
``motion.pt`` bir **yürüme** politikasıdır. Gözlem vektöründe yürüyüş fazı
(sin/cos) bulunur ve politika hız komutu sıfır olsa bile yerinde adım atmaya
devam eder. Bu bir kusur değil, politikanın **denge mekanizmasının kendisidir**:
adımlamayı kapatıp eklemleri sabit açılarda PD ile tutmayı denediğimizde robot
yaklaşık 1.5 saniyede devriliyor. Gerçek bir duruş kontrolü tam gövde denge
çözücüsü (ZMP / QP) gerektirir ve bu politikanın kapsamı dışındadır.

Bu modül ne yapar?
------------------
Komut kesildiğinde robotun durumunu **kinematik olarak** hedef duruşa taşır:
konum (x, y) ve yön (yaw) korunur; yükseklik, roll/pitch ve eklem açıları
varsayılan duruşa yumuşakça getirilir, hızlar sıfırlanır.

Bunun anlamı açıktır: **robot boştayken fiziksel olarak simüle edilmez.**
Haritalama, navigasyon ve görselleştirme açısından istenen davranış budur
(robot sabit durur, düşmez, harita titremez). Yürüyüş dinamiği üzerinde
çalışıyorsanız ``stand_still_when_idle: false`` ile kapatın; robot o zaman
politikanın doğal davranışı olan yerinde adımlamayı sürdürür.

Gerçek robotta bu modülün karşılığı yoktur: G1'in dahili loco servisi
``Move(0, 0, 0)`` aldığında kendi denge kontrolcüsüyle gerçekten durur.
"""

from __future__ import annotations

import math
from typing import Optional

import mujoco
import numpy as np


class IdleFreeze:
    """Komut yokken robotu duruş pozunda tutan kinematik sabitleyici."""

    def __init__(
        self,
        model: mujoco.MjModel,
        default_angles: np.ndarray,
        deadband: float = 0.03,
        delay: float = 0.4,
        blend_time: float = 0.6,
        stand_height: Optional[float] = None,
        enabled: bool = True,
    ) -> None:
        self.model = model
        self.default_angles = np.asarray(default_angles, dtype=np.float64).reshape(-1)
        self.deadband = float(deadband)
        self.delay = float(delay)
        self.blend_time = max(float(blend_time), 1e-3)
        self.enabled = bool(enabled)

        if stand_height is None:
            stand_height = self._height_from_keyframe()
        self.stand_height = float(stand_height)

        self._idle_since: Optional[float] = None
        self._progress = 0.0
        self._anchor: Optional[tuple] = None
        self._was_active = False

    # ------------------------------------------------------------------
    def _height_from_keyframe(self, key_name: str = "stand") -> float:
        """Duruş yüksekliğini sahnedeki 'stand' keyframe'inden okur."""
        try:
            kid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, key_name)
            if kid >= 0:
                return float(self.model.key_qpos[kid][2])
        except Exception:
            pass
        return 0.78

    @property
    def active(self) -> bool:
        """Robot şu anda sabitleniyor mu (geçiş dahil)?"""
        return self._progress > 0.0

    @property
    def settled(self) -> bool:
        """Geçiş tamamlandı mı (robot tamamen sabit)?"""
        return self._progress >= 1.0

    # ------------------------------------------------------------------
    def reset(self) -> None:
        self._idle_since = None
        self._progress = 0.0
        self._anchor = None
        self._was_active = False

    def apply(self, data: mujoco.MjData, cmd: np.ndarray, dt: float) -> bool:
        """Her fizik adımından **sonra** çağrılır.

        Args:
            data: ``mj_step`` sonrası ``MjData``.
            cmd: Güncel hız komutu (vx, vy, wz).
            dt: Fizik adım süresi.

        Returns:
            Bu adımda robot durumu sabitlendiyse ``True``. Bu durumda çağıran
            taraf ``mj_forward`` çağırmalıdır (aşağıda zaten yapılır) ve
            kontrolcünün serbest bırakıldığı anda ``reset()`` etmelidir.
        """
        if not self.enabled:
            return False

        now = float(data.time)
        idle = float(np.abs(np.asarray(cmd, dtype=np.float64)).max()) <= self.deadband

        if idle:
            if self._idle_since is None:
                self._idle_since = now
            should_hold = (now - self._idle_since) >= self.delay
        else:
            self._idle_since = None
            should_hold = False

        if not should_hold:
            # Komut geldi -> sabitlemeyi anında bırak.
            self._progress = 0.0
            self._anchor = None
            self._was_active = False
            return False

        if self._anchor is None:
            # Sabitlemenin başladığı andaki konum ve yön korunur.
            q = data.qpos
            yaw = math.atan2(
                2.0 * (q[3] * q[6] + q[4] * q[5]),
                1.0 - 2.0 * (q[5] * q[5] + q[6] * q[6]),
            )
            self._anchor = (float(q[0]), float(q[1]), float(yaw))

        self._progress = min(self._progress + dt / self.blend_time, 1.0)
        t = self._progress

        ax, ay, ayaw = self._anchor
        half = 0.5 * ayaw
        target_quat = np.array([math.cos(half), 0.0, 0.0, math.sin(half)])

        target = np.empty_like(data.qpos)
        target[0] = ax
        target[1] = ay
        target[2] = self.stand_height
        target[3:7] = target_quat
        target[7:] = self.default_angles

        # Kuaterniyon için doğrusal harmanlama + normalize: roll/pitch küçük
        # olduğu için bu yaklaşım yeterlidir ve tekillik üretmez.
        data.qpos[:] = (1.0 - t) * data.qpos + t * target
        n = np.linalg.norm(data.qpos[3:7])
        if n > 1e-9:
            data.qpos[3:7] /= n

        data.qvel[:] *= max(0.0, 1.0 - t)
        if t >= 1.0:
            data.qvel[:] = 0.0

        # Geometri pozlarını (xpos/xquat) güncelle: LiDAR ve TF bunları kullanır.
        mujoco.mj_forward(self.model, data)
        self._was_active = True
        return True
