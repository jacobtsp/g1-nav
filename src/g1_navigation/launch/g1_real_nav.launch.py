#!/usr/bin/env python3
"""Gerçek Unitree G1 üzerinde aynı navigasyon yığını.

Simülasyondan tek farkı ilk iki düğümdür:

===========================  ==============================  ==============================
Katman                        Simülasyon                      Gerçek robot
===========================  ==============================  ==============================
LiDAR ``/livox/lidar``        g1_mujoco_sim                   livox_ros_driver2
Odometri + ``/cmd_vel``       g1_mujoco_sim                   g1_real_bridge (unitree_sdk2py)
2D tarama ``/scan``           pointcloud_to_laserscan         (aynı)
Harita ``map``                slam_toolbox                    (aynı)
Planlama                      Nav2                            (aynı)
===========================  ==============================  ==============================

Konular, TF çerçeveleri ve parametre dosyaları birebir aynıdır.

Kullanım::

    ros2 launch g1_navigation g1_real_nav.launch.py network_interface:=eth0

ÖNCE OKUYUN: gerçek robotta ilk denemede ``max_speed`` argümanını düşük tutun
ve robotu askıda/geniş alanda test edin.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _setup(context, *args, **kwargs):
    lc = LaunchConfiguration
    nav_share = get_package_share_directory("g1_navigation")

    use_rviz = lc("rviz").perform(context).lower() in ("true", "1", "yes")
    slam_mode = lc("slam_mode").perform(context)
    map_file = lc("map_file").perform(context)
    iface = lc("network_interface").perform(context)
    start_livox = lc("start_livox").perform(context).lower() in ("true", "1", "yes")

    actions = []

    # ------------------------------------------------------------------
    # 1) Livox MID-360 sürücüsü
    #    livox_ros_driver2 kendi config dosyasını kullanır
    #    (MID360_config.json içindeki IP'ler robotunuza göre ayarlanmalıdır).
    # ------------------------------------------------------------------
    if start_livox:
        livox_launch = os.path.join(
            get_package_share_directory("livox_ros_driver2"),
            "launch_ROS2",
            "msg_MID360_launch.py",
        )
        actions.append(
            IncludeLaunchDescription(PythonLaunchDescriptionSource(livox_launch))
        )

    # ------------------------------------------------------------------
    # 2) G1 köprüsü: odometri + /cmd_vel -> LocoClient
    # ------------------------------------------------------------------
    actions.append(
        Node(
            package="g1_real_bridge",
            executable="g1_bridge_node",
            name="g1_real_bridge",
            output="screen",
            emulate_tty=True,
            parameters=[
                os.path.join(nav_share, "config", "g1_real_bridge.yaml"),
                {
                    "network_interface": iface,
                    "use_sim_time": False,
                },
            ],
        )
    )

    # ------------------------------------------------------------------
    # 3) Nokta bulutu -> 2D tarama (simülasyonla aynı parametreler)
    # ------------------------------------------------------------------
    actions.append(
        Node(
            package="pointcloud_to_laserscan",
            executable="pointcloud_to_laserscan_node",
            name="pointcloud_to_laserscan",
            output="screen",
            remappings=[("cloud_in", "/livox/lidar"), ("scan", "/scan")],
            parameters=[
                os.path.join(nav_share, "config", "pointcloud_to_laserscan.yaml"),
                {"use_sim_time": False},
            ],
        )
    )

    # ------------------------------------------------------------------
    # 4) slam_toolbox
    # ------------------------------------------------------------------
    if slam_mode == "localization":
        slam_params = os.path.join(nav_share, "config", "slam_toolbox_localization.yaml")
        slam_extra = {"map_file_name": map_file, "use_sim_time": False}
        slam_exe = "localization_slam_toolbox_node"
    else:
        slam_params = os.path.join(nav_share, "config", "slam_toolbox_mapping.yaml")
        slam_extra = {"use_sim_time": False}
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
                "use_sim_time": "false",
                "autostart": "true",
                "params_file": os.path.join(nav_share, "config", "nav2_params.yaml"),
                "use_composition": "False",
                "use_respawn": "True",
            }.items(),
        )
    )

    if use_rviz:
        actions.append(
            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                output="log",
                arguments=["-d", os.path.join(nav_share, "rviz", "g1_nav.rviz")],
                parameters=[{"use_sim_time": False}],
            )
        )

    return actions


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "network_interface",
                default_value="eth0",
                description="G1'e bağlı ağ arayüzü (unitree_sdk2 DDS için).",
            ),
            DeclareLaunchArgument(
                "start_livox",
                default_value="true",
                description="livox_ros_driver2'yi bu launch içinden başlat.",
            ),
            DeclareLaunchArgument("rviz", default_value="true"),
            DeclareLaunchArgument("slam_mode", default_value="mapping"),
            DeclareLaunchArgument("map_file", default_value=""),
            OpaqueFunction(function=_setup),
        ]
    )
