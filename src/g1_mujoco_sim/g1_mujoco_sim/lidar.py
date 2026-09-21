"""MuJoCo ışın izleme (ray-cast) tabanlı Livox MID-360 LiDAR modeli.

Gerçek G1 üzerindeki sensörle aynı geometrik özellikler modellenir:

===========================  =========================================
Özellik                      Değer
===========================  =========================================
Yatay görüş alanı            360°
Dikey görüş alanı            -7° ... +52°
Menzil                       0.1 m ... 40 m (%10 yansıtıcılık)
Nokta hızı                   ~200.000 nokta/s
Kare hızı                    10 Hz
Menzil hassasiyeti           ~2 cm (Gauss gürültü olarak modellenir)
===========================  =========================================

Gerçek MID-360 dönmeyen (non-repetitive) bir tarama deseni kullanır: her kare
farklı noktalara bakar ve zamanla kapsama artar. Burada bu davranış, kare başına
azimut/yükseklik ızgarasının çerçeve bazında kaydırılması ve rastgeleleştirilmesi
ile taklit edilir. Amaç foto-gerçekçi bir tarama deseni değil, SLAM ve engel
algılama açısından gerçekçi bir nokta bulutu üretmektir.

Önemli: ışınlar yalnızca ``env_geom_group`` numaralı geom grubuna çarpar. Sahne
XML'inde ortam geomları bu gruba, robotun kendi geomları başka gruplara
konduğu için robot kendini görmez.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass
class LidarConfig:
    """MID-360 tarama parametreleri."""

    #: Kare başına azimut örneği.
    n_azimuth: int = 600
    #: Kare başına dikey çizgi sayısı.
    n_elevation: int = 32
    #: Dikey görüş alanı alt sınırı (derece).
    elevation_min_deg: float = -7.0
    #: Dikey görüş alanı üst sınırı (derece).
    elevation_max_deg: float = 52.0
    #: Kör bölge (m).
    range_min: float = 0.1
    #: Azami menzil (m).
    range_max: float = 40.0
    #: Menzil gürültüsünün standart sapması (m).
    range_noise_std: float = 0.02
    #: Yayın frekansı (Hz).
    rate_hz: float = 10.0
    #: Işınların çarpabileceği geom grubu (sahne XML'i ile tutarlı olmalı).
    env_geom_group: int = 2
    #: Dönmeyen tarama desenini etkinleştir.
    non_repetitive: bool = True
    #: Tekrarlanabilir sonuç için rastgele tohum.
    seed: int = 0

    @property
    def points_per_frame(self) -> int:
        return self.n_azimuth * self.n_elevation

    @property
    def points_per_second(self) -> float:
        return self.points_per_frame * self.rate_hz


class MID360Lidar:
    """MuJoCo sahnesinde MID-360 benzeri bir 3B LiDAR'ı ışın izleyerek benzetir."""

    def __init__(self, model: mujoco.MjModel, cfg: LidarConfig | None = None) -> None:
        self.model = model
        self.cfg = cfg or LidarConfig()
        self._rng = np.random.default_rng(self.cfg.seed)
        self._frame = 0

        n = self.cfg.points_per_frame
        # Çıktı tamponları (her karede yeniden kullanılır).
        self._vec = np.zeros(3 * n, dtype=np.float64)
        self._dist = np.zeros(n, dtype=np.float64)
        self._geomid = np.zeros(n, dtype=np.int32)

        self._geomgroup = np.zeros(6, dtype=np.uint8)
        self._geomgroup[self.cfg.env_geom_group] = 1

        # Sensör çerçevesindeki taban yön vektörleri.
        self._base_dirs = self._make_directions(0.0)
        self._supports_normal_arg = True

    # ------------------------------------------------------------------
    # Tarama deseni
    # ------------------------------------------------------------------
    def _make_directions(self, phase: float) -> np.ndarray:
        """Sensör çerçevesinde (n, 3) birim yön vektörleri üretir."""
        c = self.cfg
        az = np.linspace(0.0, 2.0 * np.pi, c.n_azimuth, endpoint=False)
        el = np.linspace(
            np.deg2rad(c.elevation_min_deg),
            np.deg2rad(c.elevation_max_deg),
            c.n_elevation,
        )

        if c.non_repetitive:
            # Her kare azimutta kayar; dikey çizgiler azimutla birlikte hafifçe
            # eğilir -- Livox'un rozet (rosette) desenine benzer bir kapsama verir.
            az = az + phase
            el_step = (np.deg2rad(c.elevation_max_deg) - np.deg2rad(c.elevation_min_deg)) / max(
                c.n_elevation - 1, 1
            )
            skew = el_step * (az[:, None] / (2.0 * np.pi))
            el_grid = el[None, :] + skew
        else:
            el_grid = np.broadcast_to(el[None, :], (c.n_azimuth, c.n_elevation))

        az_grid = np.broadcast_to(az[:, None], (c.n_azimuth, c.n_elevation))

        ce = np.cos(el_grid)
        dirs = np.stack(
            [ce * np.cos(az_grid), ce * np.sin(az_grid), np.sin(el_grid)], axis=-1
        )
        return dirs.reshape(-1, 3)

    # ------------------------------------------------------------------
    # Tarama
    # ------------------------------------------------------------------
    def scan(
        self,
        data: mujoco.MjData,
        origin_world: np.ndarray,
        rot_world: np.ndarray,
    ) -> np.ndarray:
        """Bir kare tarar.

        Args:
            data: Güncel ``MjData``.
            origin_world: Sensör merkezinin dünya koordinatları, (3,).
            rot_world: Sensör -> dünya rotasyon matrisi, (3, 3).

        Returns:
            Sensör çerçevesinde (m, 4) dizi: ``x, y, z, intensity``.
            Hiçbir şeye çarpmayan ışınlar elenir.
        """
        c = self.cfg
        phase = 0.0
        if c.non_repetitive:
            # Altın oran adımı: desen uzun süre kendini tekrar etmez.
            phase = (self._frame * 0.6180339887) * (2.0 * np.pi / max(c.n_azimuth, 1))
        dirs_sensor = self._make_directions(phase)

        # Dünya çerçevesine döndür ve düzleştir.
        dirs_world = dirs_sensor @ rot_world.T
        self._vec[:] = dirs_world.reshape(-1)

        pnt = np.ascontiguousarray(origin_world, dtype=np.float64)
        self._dist[:] = -1.0
        self._geomid[:] = -1

        self._multi_ray(data, pnt)

        dist = self._dist
        hit = (dist > c.range_min) & (dist < c.range_max)
        if not np.any(hit):
            self._frame += 1
            return np.zeros((0, 4), dtype=np.float32)

        d = dist[hit]
        if c.range_noise_std > 0.0:
            d = d + self._rng.normal(0.0, c.range_noise_std, size=d.shape)
            d = np.clip(d, c.range_min, c.range_max)

        pts = dirs_sensor[hit] * d[:, None]

        # Basit yoğunluk modeli: menzille azalan bir dönüş gücü.
        intensity = np.clip(255.0 * (1.0 - d / c.range_max), 5.0, 255.0)

        out = np.empty((pts.shape[0], 4), dtype=np.float32)
        out[:, :3] = pts.astype(np.float32)
        out[:, 3] = intensity.astype(np.float32)

        self._frame += 1
        return out

    def _multi_ray(self, data: mujoco.MjData, pnt: np.ndarray) -> None:
        """``mj_multiRay`` sürüm farklarını soğurur."""
        n = self.cfg.points_per_frame
        if self._supports_normal_arg:
            try:
                mujoco.mj_multiRay(
                    self.model,
                    data,
                    pnt,
                    self._vec,
                    self._geomgroup,
                    True,          # flg_static: duvarlar worldbody'nin statik çocukları
                    -1,            # bodyexclude
                    self._geomid,
                    self._dist,
                    None,          # normal
                    n,
                    self.cfg.range_max,
                )
                return
            except TypeError:
                self._supports_normal_arg = False

        mujoco.mj_multiRay(
            self.model,
            data,
            pnt,
            self._vec,
            self._geomgroup,
            True,
            -1,
            self._geomid,
            self._dist,
            n,
            self.cfg.range_max,
        )
