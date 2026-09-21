"""Hareketli engeller: MuJoCo mocap gövdelerini bir rota boyunca yürütür.

Nav2'nin dinamik engellere tepkisini (yerel planlayıcının rotayı değiştirmesi,
maliyet haritasının engeli işaretleyip arkasını temizlemesi) denemek içindir.

Mocap gövdeleri fizik tarafından itilmez -- konumlarını biz yazarız -- ama
robotla **çarpışırlar**. Yani engel robota çarparsa robot devrilir; bu, kaçınma
davranışının gerçekten çalışıp çalışmadığının dürüst bir testidir.

Rota tanımı ``config/movers.yaml`` dosyasındadır::

    movers:
      - body: walker_1
        mode: patrol          # patrol = gidip gel, loop = halka
        speed: 0.7            # m/s
        pause: 1.0            # her ara noktada bekleme (s)
        waypoints:
          - [-2.0,  3.5]
          - [-2.0, -3.5]

Yükseklik (z) ve yönelim MJCF'teki başlangıç değerlerinden korunur; yalnızca
x, y güncellenir ve gövde gidiş yönüne döndürülür.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import mujoco
import numpy as np

LOGGER = logging.getLogger(__name__)


@dataclass
class Mover:
    """Tek bir hareketli engel."""

    body: str
    waypoints: List[List[float]]
    speed: float = 0.7
    mode: str = "patrol"
    pause: float = 0.0
    #: Robot bu yarıçapın içine girerse engel durur (0 = kapalı).
    #: Gerçek bir insan gibi davranır: kaçınmayı test edersiniz ama
    #: her denemede robot devrilmez.
    yield_radius: float = 0.0

    mocap_id: int = -1
    z: float = 0.85
    _idx: int = 0
    _dir: int = 1
    _wait_until: float = -1.0
    _pos: np.ndarray = field(default_factory=lambda: np.zeros(2))
    _started: bool = False

    def target(self) -> np.ndarray:
        return np.array(self.waypoints[self._idx][:2], dtype=np.float64)

    def _advance(self, now: float) -> None:
        """Bir sonraki ara noktaya geç."""
        n = len(self.waypoints)
        if self.mode == "loop":
            self._idx = (self._idx + 1) % n
        else:  # patrol
            if self._idx + self._dir >= n or self._idx + self._dir < 0:
                self._dir *= -1
            self._idx += self._dir
        if self.pause > 0.0:
            self._wait_until = now + self.pause

    def step(self, model: mujoco.MjModel, data: mujoco.MjData, dt: float,
             robot_xy: Optional[np.ndarray] = None) -> None:
        if self.mocap_id < 0 or len(self.waypoints) < 2:
            return
        now = float(data.time)

        if not self._started:
            self._pos = data.mocap_pos[self.mocap_id][:2].copy()
            self.z = float(data.mocap_pos[self.mocap_id][2])
            self._started = True

        if now < self._wait_until:
            return

        # Robot çok yakınsa dur (çarpıp devirmemek için).
        if self.yield_radius > 0.0 and robot_xy is not None:
            if float(np.linalg.norm(self._pos - robot_xy[:2])) < self.yield_radius:
                return

        tgt = self.target()
        delta = tgt - self._pos
        dist = float(np.linalg.norm(delta))
        step = self.speed * dt

        if dist <= max(step, 1e-6):
            self._pos = tgt
            self._advance(now)
        else:
            direction = delta / dist
            self._pos = self._pos + direction * step
            # Gövdeyi gidiş yönüne çevir (görsel; silindir simetrik ama
            # ileride insan modeli kullanılırsa anlamlı olur).
            yaw = math.atan2(direction[1], direction[0])
            half = 0.5 * yaw
            data.mocap_quat[self.mocap_id] = np.array(
                [math.cos(half), 0.0, 0.0, math.sin(half)]
            )

        data.mocap_pos[self.mocap_id][0] = self._pos[0]
        data.mocap_pos[self.mocap_id][1] = self._pos[1]
        data.mocap_pos[self.mocap_id][2] = self.z


class MoverSet:
    """``movers.yaml`` dosyasındaki tüm hareketli engelleri yönetir."""

    def __init__(self, model: mujoco.MjModel, movers: List[Mover]) -> None:
        self.model = model
        self.movers: List[Mover] = []
        for mv in movers:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, mv.body)
            if bid < 0:
                LOGGER.warning(
                    "Hareketli engel '%s' sahnede yok -- atlanıyor. "
                    "world:=warehouse_dynamic.xml kullandığınızdan emin olun.",
                    mv.body,
                )
                continue
            mocap_id = int(model.body_mocapid[bid])
            if mocap_id < 0:
                LOGGER.warning(
                    "'%s' bir mocap gövdesi değil -- atlanıyor. MJCF'te "
                    'mocap="true" olmalı.',
                    mv.body,
                )
                continue
            mv.mocap_id = mocap_id
            self.movers.append(mv)

    def __len__(self) -> int:
        return len(self.movers)

    @property
    def names(self) -> List[str]:
        return [m.body for m in self.movers]

    def step(self, data: mujoco.MjData, dt: float,
             robot_xy: Optional[np.ndarray] = None) -> None:
        for mv in self.movers:
            mv.step(self.model, data, dt, robot_xy)

    def reset(self) -> None:
        for mv in self.movers:
            mv._started = False
            mv._idx = 0
            mv._dir = 1
            mv._wait_until = -1.0


def load_movers(path: Optional[str]) -> List[Mover]:
    """``movers.yaml`` dosyasını okur. Dosya yoksa boş liste döndürür."""
    if not path:
        return []
    p = Path(path).expanduser()
    if not p.is_file():
        LOGGER.warning("Hareketli engel dosyası bulunamadı: %s", p)
        return []
    try:
        import yaml
    except ImportError:  # pragma: no cover
        LOGGER.error("PyYAML kurulu değil; hareketli engeller yüklenemedi.")
        return []

    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    out: List[Mover] = []
    for entry in data.get("movers", []) or []:
        wps = entry.get("waypoints") or []
        if len(wps) < 2:
            LOGGER.warning(
                "'%s' için en az 2 ara nokta gerekir -- atlanıyor.",
                entry.get("body", "?"),
            )
            continue
        out.append(
            Mover(
                body=str(entry["body"]),
                waypoints=[[float(w[0]), float(w[1])] for w in wps],
                speed=float(entry.get("speed", 0.7)),
                mode=str(entry.get("mode", "patrol")),
                pause=float(entry.get("pause", 0.0)),
                yield_radius=float(entry.get("yield_radius", 0.0)),
            )
        )
    return out
