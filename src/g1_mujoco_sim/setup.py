from glob import glob
import os

from setuptools import find_packages, setup

package_name = "g1_mujoco_sim"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        (os.path.join("share", package_name), ["package.xml"]),
        (os.path.join("share", package_name, "worlds"), glob("worlds/*.xml")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
    ],
    install_requires=["setuptools", "numpy", "mujoco"],
    zip_safe=True,
    maintainer="Yakup Taspinar",
    maintainer_email="yakuptaspinar03@gmail.com",
    description="Unitree G1 MuJoCo simulasyonu (RL yuruyus + MID-360 LiDAR).",
    license="BSD-3-Clause",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "sim_node = g1_mujoco_sim.sim_node:main",
        ],
    },
)
