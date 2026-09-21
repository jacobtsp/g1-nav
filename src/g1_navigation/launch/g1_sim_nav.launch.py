#!/usr/bin/env python3
"""Tam yığın: MuJoCo simülasyonu + MID-360 -> /scan + slam_toolbox + Nav2 + RViz.

Kullanım::

    ros2 launch g1_navigation g1_sim_nav.launch.py \
        rl_gym_dir:=$HOME/unitree_rl_gym

RViz açıldıktan sonra:
  1. Robot otomatik olarak durur; "2D Goal Pose" ile bir hedef işaretleyin.
  2. Robot yürüyerek hedefe gider ve yol boyunca haritayı büyütür.
  3. Haritayı kaydetmek için::

        ros2 run nav2_map_server map_saver_cli -f ~/g1_maps/depo
"""

from pathlib import Path
import math
import os
import re

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


#: Dirsek eklemine uygulanacak sabit dönüş (rad). MuJoCo tarafındaki
#: ``arm_elbow_deg`` ile aynı olmalıdır ki RViz ve MuJoCo aynı duruşu göstersin.
_ELBOW_RE = re.compile(
    r'(<joint\s+name="(?:left|right)_elbow_joint"\s+type="fixed">\s*'
    r'<origin\s+xyz="[^"]*"\s+rpy=")[^"]*(")'
)


def _load_robot_description(
    g1_description_dir: str, urdf_name: str, arm_elbow_deg: float = 90.0
) -> str:
    """URDF'i okur, mesh yollarını mutlak ``file://`` yoluna çevirir ve
    kolları MuJoCo sahnesiyle aynı duruşa getirir.

    unitree_rl_gym'deki URDF meshleri ``meshes/...`` göreli yoluyla gösterir;
    robot_state_publisher bunu çözemez. Ayrıca 12 DoF modelde ön kol dirsekten
    öne dönük olarak gömülüdür; dirsek ekseni ``0 1 0`` olduğu için origin
    rpy'sinin pitch bileşenini ayarlamak kolu aşağı sarkıtır.
    """
    desc = Path(g1_description_dir).expanduser().resolve()
    urdf_path = desc / urdf_name
    if not urdf_path.is_file():
        return ""
    text = urdf_path.read_text(encoding="utf-8")
    text = text.replace('filename="meshes/', f'filename="file://{desc}/meshes/')
    if abs(arm_elbow_deg) > 1e-6:
        rpy = f"0 {math.radians(arm_elbow_deg):.7f} 0"
        text = _ELBOW_RE.sub(lambda m: m.group(1) + rpy + m.group(2), text)
    return text


def _setup(context, *args, **kwargs):
    lc = LaunchConfiguration

    rl_gym_dir = Path(lc("rl_gym_dir").perform(context)).expanduser()
    g1_desc_dir = lc("g1_description_dir").perform(context)
    if not g1_desc_dir:
        g1_desc_dir = str(rl_gym_dir / "resources" / "robots" / "g1_description")
    policy_path = lc("policy_path").perform(context)
    if not policy_path:
        policy_path = str(rl_gym_dir / "deploy" / "pre_train" / "g1" / "motion.pt")

    sim_share = get_package_share_directory("g1_mujoco_sim")
    nav_share = get_package_share_directory("g1_navigation")

    world_xml = lc("world").perform(context)
    if not os.path.isabs(world_xml):
        world_xml = os.path.join(sim_share, "worlds", world_xml)

    movers_file = lc("movers_file").perform(context)
    if movers_file and not os.path.isabs(movers_file):
        movers_file = os.path.join(sim_share, "config", movers_file)

    use_rviz = lc("rviz").perform(context).lower() in ("true", "1", "yes")
    headless = lc("headless").perform(context).lower() in ("true", "1", "yes")
    slam_mode = lc("slam_mode").perform(context)
    map_file = lc("map_file").perform(context)
    map_yaml = lc("map_yaml").perform(context)
    if map_yaml:
        map_yaml = os.path.abspath(os.path.expanduser(map_yaml))

    if not os.path.isdir(g1_desc_dir):
        raise RuntimeError(
            f"g1_description dizini yok: {g1_desc_dir}\n"
            "unitree_rl_gym deposunu klonlayın ve rl_gym_dir argümanını verin:\n"
            "  ros2 launch g1_navigation g1_sim_nav.launch.py "
            "rl_gym_dir:=$HOME/unitree_rl_gym"
        )

    arm_elbow_deg = float(lc("arm_elbow_deg").perform(context))
    robot_description = _load_robot_description(
        g1_desc_dir, lc("urdf_name").perform(context), arm_elbow_deg
    )

    actions = []

    # ------------------------------------------------------------------
    # 1) MuJoCo simülasyonu
    # ------------------------------------------------------------------
    actions.append(
        Node(
            package="g1_mujoco_sim",
            executable="sim_node",
            name="g1_mujoco_sim",
            output="screen",
            emulate_tty=True,
            parameters=[
                os.path.join(sim_share, "config", "g1_sim.yaml"),
                {
                    "g1_description_dir": g1_desc_dir,
                    "policy_path": policy_path,
                    "world_xml": world_xml,
                    "headless": headless,
                    "arm_elbow_deg": arm_elbow_deg,
                    "movers_file": movers_file,
                    "use_sim_time": True,
                },
            ],
        )
    )

    # ------------------------------------------------------------------
    # 2) robot_state_publisher (RViz'de robot modeli)
    # ------------------------------------------------------------------
    if robot_description:
        actions.append(
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                name="robot_state_publisher",
                output="screen",
                parameters=[
                    {
                        "robot_description": robot_description,
                        "use_sim_time": True,
                        # pelvis'in pozunu simülasyon düğümü yayınlar.
                        "publish_frequency": 50.0,
                    }
                ],
            )
        )

    # ------------------------------------------------------------------
    # 3) MID-360 nokta bulutu -> 2D LaserScan
    # ------------------------------------------------------------------
    actions.append(
        Node(
            package="pointcloud_to_laserscan",
            executable="pointcloud_to_laserscan_node",
            name="pointcloud_to_laserscan",
            output="screen",
            remappings=[
                ("cloud_in", "/livox/lidar"),
                ("scan", "/scan"),
            ],
            parameters=[os.path.join(nav_share, "config", "pointcloud_to_laserscan.yaml")],
        )
    )

    # ------------------------------------------------------------------
    # 4) Harita katmanı -- üç mod
    #
    #   mapping      : slam_toolbox sıfırdan harita çıkarır (varsayılan)
    #   amcl         : map_saver_cli ile kaydedilen .pgm/.yaml haritasında
    #                  AMCL ile konumlanma  -> map_yaml argümanı
    #   localization : slam_toolbox'ın KENDİ .posegraph dosyasında konumlanma
    #                  -> map_file argümanı (uzantısız)
    #
    # DİKKAT: map_saver_cli .pgm + .yaml üretir; slam_toolbox'ın localization
    # modu ise .posegraph + .data ister. Bunlar farklı formatlardır.
    # Elinizde map_saver çıktısı varsa slam_mode:=amcl kullanın.
    # ------------------------------------------------------------------
    if slam_mode == "amcl":
        if not map_yaml:
            raise RuntimeError(
                "slam_mode:=amcl için map_yaml argümanı zorunludur:\n"
                "  ros2 launch g1_navigation g1_sim_nav.launch.py "
                "slam_mode:=amcl map_yaml:=$HOME/g1_maps/depo2.yaml"
            )
        if not os.path.isfile(map_yaml):
            raise RuntimeError(f"Harita dosyası yok: {map_yaml}")
        loc_launch = os.path.join(
            get_package_share_directory("nav2_bringup"), "launch", "localization_launch.py"
        )
        actions.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(loc_launch),
                launch_arguments={
                    "map": map_yaml,
                    "use_sim_time": "true",
                    "autostart": "true",
                    "params_file": os.path.join(nav_share, "config", "nav2_params.yaml"),
                    "use_respawn": "True",
                }.items(),
            )
        )
    else:
        if slam_mode == "localization":
            if not map_file:
                raise RuntimeError(
                    "slam_mode:=localization için map_file argümanı zorunludur "
                    "(slam_toolbox .posegraph yolu, uzantısız).\n"
                    "map_saver_cli çıktınız varsa slam_mode:=amcl kullanın."
                )
            if not os.path.isfile(map_file + ".posegraph"):
                raise RuntimeError(
                    f"slam_toolbox posegraph bulunamadı: {map_file}.posegraph\n"
                    "Bu dosya map_saver_cli ile ÜRETİLMEZ; haritalama sırasında\n"
                    "  ros2 service call /slam_toolbox/serialize_map "
                    "slam_toolbox/srv/SerializePoseGraph \"{filename: '"
                    + map_file + "'}\"\n"
                    "ile kaydedilir. Alternatif: slam_mode:=amcl map_yaml:=<...>.yaml"
                )
            slam_params = os.path.join(
                nav_share, "config", "slam_toolbox_localization.yaml"
            )
            slam_extra = {"map_file_name": map_file, "use_sim_time": True}
            slam_exe = "localization_slam_toolbox_node"
        else:
            slam_params = os.path.join(nav_share, "config", "slam_toolbox_mapping.yaml")
            slam_extra = {"use_sim_time": True}
            slam_exe = "async_slam_toolbox_node"

        actions.append(
            Node(
                package="slam_toolbox",
                executable=slam_exe,
                name="slam_toolbox",
                output="screen",
                parameters=[slam_params, slam_extra],
            )
        )

    # ------------------------------------------------------------------
    # 5) Nav2
    # ------------------------------------------------------------------
    nav2_launch = os.path.join(
        get_package_share_directory("nav2_bringup"), "launch", "navigation_launch.py"
    )
    actions.append(
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(nav2_launch),
            launch_arguments={
                "use_sim_time": "true",
                "autostart": "true",
                "params_file": os.path.join(nav_share, "config", "nav2_params.yaml"),
                "use_composition": "False",
                "use_respawn": "True",
            }.items(),
        )
    )

    # ------------------------------------------------------------------
    # 6) RViz
    # ------------------------------------------------------------------
    if use_rviz:
        actions.append(
            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                output="log",
                arguments=["-d", os.path.join(nav_share, "rviz", "g1_nav.rviz")],
                parameters=[{"use_sim_time": True}],
            )
        )

    return actions


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "rl_gym_dir",
                default_value=os.path.join(os.path.expanduser("~"), "unitree_rl_gym"),
                description="unitree_rl_gym deposunun kök dizini.",
            ),
            DeclareLaunchArgument(
                "g1_description_dir",
                default_value="",
                description="Boş bırakılırsa rl_gym_dir'den türetilir.",
            ),
            DeclareLaunchArgument(
                "policy_path",
                default_value="",
                description="TorchScript yürüme politikası (motion.pt). Boşsa rl_gym_dir'den türetilir.",
            ),
            DeclareLaunchArgument(
                "urdf_name",
                default_value="g1_12dof.urdf",
                description="RViz robot modeli için URDF dosyası.",
            ),
            DeclareLaunchArgument(
                "world",
                default_value="warehouse.xml",
                description="Ortam MJCF dosyası (g1_mujoco_sim/worlds içinde) veya mutlak yol.",
            ),
            DeclareLaunchArgument(
                "arm_elbow_deg",
                default_value="90.0",
                description=(
                    "Ön kolun dirsekten döndürülme açısı. 12 DoF modelde kollar "
                    "eklemli değildir ve ön kol öne dönük gömülüdür; 90 derece "
                    "kolları aşağı sarkıtır. Özgün duruş için 0 verin."
                ),
            ),
            DeclareLaunchArgument(
                "movers_file",
                default_value="",
                description=(
                    "Hareketli engel tanım dosyası (g1_mujoco_sim/config içinde "
                    "veya mutlak yol). Boş = hareketli engel yok. "
                    "world:=warehouse_dynamic.xml ile birlikte kullanın."
                ),
            ),
            DeclareLaunchArgument("rviz", default_value="true"),
            DeclareLaunchArgument(
                "headless",
                default_value="false",
                description="true ise MuJoCo penceresi açılmaz (yalnızca RViz).",
            ),
            DeclareLaunchArgument(
                "slam_mode",
                default_value="mapping",
                description=(
                    "mapping = sıfırdan harita | "
                    "amcl = kaydedilmiş .pgm/.yaml haritada konumlanma (map_yaml) | "
                    "localization = slam_toolbox .posegraph ile konumlanma (map_file)"
                ),
            ),
            DeclareLaunchArgument(
                "map_yaml",
                default_value="",
                description=(
                    "slam_mode:=amcl için map_saver_cli çıktısı .yaml dosyası "
                    "(ör. $HOME/g1_maps/depo2.yaml)."
                ),
            ),
            DeclareLaunchArgument(
                "map_file",
                default_value="",
                description="localization modunda kaydedilmiş posegraph yolu (uzantısız).",
            ),
            OpaqueFunction(function=_setup),
        ]
    )
