"""MuJoCo sahnesini derler: G1 gövdesi + ortam + LiDAR bağlantı noktası.

unitree_rl_gym deposundaki ``g1_12dof.xml`` dosyası olduğu gibi kullanılır;
deponun içine hiçbir şey yazılmaz. Bunun yerine geçici bir "sahne dizini"
hazırlanır:

.. code-block:: text

    <staging>/
        meshes         -> (sembolik bağ) g1_description/meshes
        g1_12dof.xml   (kopya)
        warehouse.xml  (kopya)
        g1_nav_scene.xml (üretilir: ikisini include eder + LiDAR site'ı ekler)

Böylece MuJoCo'nun ``meshdir="meshes/"`` çözümlemesi doğru çalışır.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

LOGGER = logging.getLogger(__name__)

#: LiDAR'ın bağlandığı gövde. G1'de MID-360 gövdenin üstüne monte edilir ve
#: pelvis ile rijit bağlıdır.
LIDAR_PARENT_BODY = "pelvis"

#: MID-360'ın pelvis çerçevesindeki montaj pozu.
#:
#: Değerler G1'in resmi URDF'inden türetilmiştir:
#:   pelvis -> torso_link : xyz (-0.0039635, 0, 0.044)
#:   torso_link -> mid360_link : xyz (0.0002835, 0.00003, 0.41618), rpy (0, 0.0401426, 0)
#: Toplam pelvis -> mid360_link dönüşümü aşağıdadır. Gerçek robotunuzda farklı
#: bir montaj varsa launch parametresinden değiştirin.
DEFAULT_LIDAR_XYZ = (-0.0036800, 0.00003, 0.4601800)
DEFAULT_LIDAR_RPY = (0.0, 0.04014257279586953, 0.0)

#: Resmi montajın aşağı eğimi (derece). Yukarıdaki rpy'nin pitch bileşeni.
STOCK_LIDAR_PITCH_DEG = 2.30

#: Kullanılan toplam aşağı eğim (derece).
#:
#: NEDEN DEĞİŞTİRİLDİ: MID-360'ın dikey görüş alanı -7°...+52°'dir, yani
#: neredeyse hiç aşağı bakmaz. Sensör 1.24 m'de olduğu için resmi 2.3°'lik
#: eğimle en alt ışın -9.3°'ye iner ve zemine ancak 7.6 m ötede değer. Sonuç:
#: robotun yakınındaki alçak engeller (kutular) ışınların ALTINDA kalır,
#: görülmez; dahası uzaktan görülüp haritaya işlenen bir kutu, yaklaşıldığında
#: ışınlar üstünden geçtiği için ışın izleme tarafından haritadan TEMİZLENİR.
#:
#: 15° eğimle kör koni 7.6 m'den ~3.1 m'ye iner:
#:   2 m mesafede görülebilen en alçak nokta 1.08 m -> 0.43 m'ye düşer.
#:
#: GERÇEK ROBOT: aynı davranışı almak için MID-360 braketini stok montaja göre
#: yaklaşık 12.7° daha aşağı eğmeniz ve README'deki static_transform_publisher
#: değerlerini güncellemeniz gerekir. Stok montajı korumak isterseniz bu değeri
#: 2.3 yapın; o zaman alçak engel sorunu geri gelir.
DEFAULT_LIDAR_PITCH_DEG = 15.0

#: IMU'nun pelvis çerçevesindeki konumu (resmi URDF: imu_in_pelvis_joint).
DEFAULT_IMU_XYZ = (0.04525, 0.0, -0.08339)

SCENE_TEMPLATE = """<mujoco model="g1_nav_scene">
  <include file="{robot_xml}"/>
  <include file="{world_xml}"/>

  <option timestep="{timestep}" iterations="50" solver="Newton" integrator="implicitfast"/>

  <keyframe>
    <key name="stand" qpos="{qpos0}"/>
  </keyframe>
</mujoco>
"""


@dataclass
class WorldPaths:
    scene_xml: Path
    staging_dir: Path
    robot_xml: Path
    world_xml: Path


#: Ön kolu dirsekten döndürme açısı (derece).
#:
#: 12 DoF modelde kollar eklemli değildir; omuz/dirsek/el, gövdeye kaynaklanmış
#: sabit geomlardır ve ön kol dirsekten 90 derece ÖNE dönük olarak gömülüdür
#: (robot öne uzanmış gibi görünür). +90 derece Y ekseni etrafında döndürmek
#: ön kolu aşağı sarkıtır ve doğal bir duruş verir.
#:
#: Bu yalnızca görseldir: söz konusu geomlar ``contype=0 conaffinity=0`` ya da
#: gövdeye sabit olduğu için ne politikayı ne de LiDAR'ı etkiler (LiDAR sadece
#: group 2'ye çarpar).
DEFAULT_ARM_ELBOW_DEG = 90.0

#: Ön kolu oluşturan mesh adları (sol/sağ, görsel + çarpışma kopyaları).
_FOREARM_MESHES = ("elbow_link", "wrist_roll_rubber_hand")

_GEOM_RE = re.compile(
    r'<geom\s+pos="(?P<pos>[^"]+)"\s+quat="(?P<quat>[^"]+)"(?P<rest>[^>]*?)'
    r'mesh="(?P<mesh>(?:left|right)_(?:' + "|".join(_FOREARM_MESHES) + r'))"'
)


def _quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def repose_arms(xml_text: str, elbow_deg: float = DEFAULT_ARM_ELBOW_DEG) -> str:
    """Ön kolları dirsek noktası etrafında döndürerek kolları aşağı sarkıtır.

    ``elbow_deg`` 0 verilirse MJCF'e dokunulmaz (özgün duruş korunur).
    """
    if abs(elbow_deg) < 1e-6:
        return xml_text

    # Her iki taraf için dirsek eklem noktası: o taraftaki elbow_link geomunun
    # konumu. Dönme bu nokta etrafında uygulanır.
    pivots: dict[str, np.ndarray] = {}
    for match in _GEOM_RE.finditer(xml_text):
        mesh = match.group("mesh")
        if mesh.endswith("elbow_link"):
            side = mesh.split("_", 1)[0]
            pivots[side] = np.fromstring(match.group("pos"), sep=" ")
    if not pivots:
        LOGGER.warning("Kol geomları bulunamadı; kol duruşu değiştirilmedi.")
        return xml_text

    theta = np.deg2rad(elbow_deg)
    half = 0.5 * theta
    q_rot = (np.cos(half), 0.0, np.sin(half), 0.0)  # Y ekseni etrafında
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])

    def _replace(match: re.Match) -> str:
        mesh = match.group("mesh")
        side = mesh.split("_", 1)[0]
        pivot = pivots.get(side)
        if pivot is None:
            return match.group(0)
        pos = np.fromstring(match.group("pos"), sep=" ")
        quat = tuple(np.fromstring(match.group("quat"), sep=" "))
        new_pos = pivot + rot @ (pos - pivot)
        new_quat = _quat_mul(q_rot, quat)
        pos_str = " ".join(f"{v:.9g}" for v in new_pos)
        quat_str = " ".join(f"{v:.9g}" for v in new_quat)

        rest = match.group("rest")
        # Aşağı sarkan el/ön kol, bacak bağlantılarıyla temas edip robotu
        # deviriyor. Kollar gövdeye kaynaklı ve hareketsiz olduğu için
        # çarpışmaları kapatılır; yalnızca görsel olarak kalırlar.
        # (LiDAR zaten sadece group 2'ye çarpar, Nav2 ise 0.35 m'lik robot
        # yarıçapıyla engelden kaçınır -- ikisi de bundan etkilenmez.)
        if "contype=" not in rest:
            rest = ' contype="0" conaffinity="0"' + rest
        return (
            f'<geom pos="{pos_str}" quat="{quat_str}"'
            f'{rest}mesh="{mesh}"'
        )

    new_text, count = _GEOM_RE.subn(_replace, xml_text)
    LOGGER.info("Kol duruşu güncellendi: %d geom, dirsek %+.0f derece", count, elbow_deg)
    return new_text


def _resolve_g1_description(g1_description_dir: str | os.PathLike) -> Path:
    path = Path(g1_description_dir).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(
            f"g1_description dizini bulunamadı: {path}\n"
            "unitree_rl_gym'i klonlayın ve g1_description_dir parametresini\n"
            "<repo>/resources/robots/g1_description olarak ayarlayın."
        )
    return path


def stage_scene(
    g1_description_dir: str | os.PathLike,
    world_xml: str | os.PathLike,
    robot_xml_name: str = "g1_12dof.xml",
    timestep: float = 0.002,
    default_angles: np.ndarray | None = None,
    start_height: float = 0.78,
    staging_dir: str | os.PathLike | None = None,
    arm_elbow_deg: float = DEFAULT_ARM_ELBOW_DEG,
) -> WorldPaths:
    """Sahne dizinini hazırlar ve üretilen scene XML yolunu döndürür."""
    desc = _resolve_g1_description(g1_description_dir)
    robot_src = desc / robot_xml_name
    if not robot_src.is_file():
        raise FileNotFoundError(f"Robot MJCF bulunamadı: {robot_src}")

    meshes_src = desc / "meshes"
    if not meshes_src.is_dir():
        raise FileNotFoundError(f"Mesh dizini bulunamadı: {meshes_src}")

    world_src = Path(world_xml).expanduser().resolve()
    if not world_src.is_file():
        raise FileNotFoundError(f"Ortam XML'i bulunamadı: {world_src}")

    if staging_dir is None:
        staging = Path(tempfile.mkdtemp(prefix="g1_nav_scene_"))
    else:
        staging = Path(staging_dir).expanduser().resolve()
        staging.mkdir(parents=True, exist_ok=True)

    # meshes sembolik bağı
    mesh_link = staging / "meshes"
    if mesh_link.is_symlink() or mesh_link.exists():
        if mesh_link.is_symlink():
            mesh_link.unlink()
        elif mesh_link.is_dir():
            shutil.rmtree(mesh_link)
    try:
        mesh_link.symlink_to(meshes_src, target_is_directory=True)
    except OSError:  # sembolik bağ desteklenmiyorsa kopyala
        shutil.copytree(meshes_src, mesh_link)

    # Robot MJCF'i kopyalanırken kol duruşu düzeltilir; kaynak depoya
    # hiçbir şey yazılmaz.
    robot_dst = staging / robot_src.name
    robot_dst.write_text(
        repose_arms(robot_src.read_text(encoding="utf-8"), arm_elbow_deg),
        encoding="utf-8",
    )
    # Ortam XML'i ve yanındaki tüm XML'ler kopyalanır: bir ortam dosyası
    # başka birini <include> edebilsin diye (ör. warehouse_dynamic.xml ->
    # warehouse.xml).
    world_dst = staging / world_src.name
    for extra in world_src.parent.glob("*.xml"):
        shutil.copyfile(extra, staging / extra.name)

    if default_angles is None:
        default_angles = np.array(
            [-0.1, 0.0, 0.0, 0.3, -0.2, 0.0, -0.1, 0.0, 0.0, 0.3, -0.2, 0.0]
        )
    qpos0 = [0.0, 0.0, float(start_height), 1.0, 0.0, 0.0, 0.0]
    qpos0 += [float(v) for v in np.asarray(default_angles).reshape(-1)]
    qpos0_str = " ".join(f"{v:.6g}" for v in qpos0)

    scene_xml = staging / "g1_nav_scene.xml"
    scene_xml.write_text(
        SCENE_TEMPLATE.format(
            robot_xml=robot_dst.name,
            world_xml=world_dst.name,
            timestep=timestep,
            qpos0=qpos0_str,
        ),
        encoding="utf-8",
    )
    LOGGER.info("MuJoCo sahnesi hazırlandı: %s", scene_xml)
    return WorldPaths(
        scene_xml=scene_xml,
        staging_dir=staging,
        robot_xml=robot_dst,
        world_xml=world_dst,
    )


def load_model(scene_xml: str | os.PathLike, timestep: float = 0.002):
    """Sahneyi yükler ve (model, data) döndürür."""
    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    model.opt.timestep = timestep
    data = mujoco.MjData(model)
    return model, data


def reset_to_keyframe(model, data, key_name: str = "stand") -> None:
    """Robotu başlangıç duruşuna ve konumuna döndürür."""
    try:
        key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, key_name)
    except Exception:
        key_id = -1
    if key_id >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key_id)
    else:
        mujoco.mj_resetData(model, data)
    data.ctrl[:] = 0.0
    mujoco.mj_forward(model, data)


def body_id(model, name: str) -> int:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if bid < 0:
        raise KeyError(f"MuJoCo modelinde '{name}' gövdesi yok.")
    return bid
