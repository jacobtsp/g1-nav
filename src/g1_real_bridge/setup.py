import os

from setuptools import find_packages, setup

package_name = "g1_real_bridge"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        (os.path.join("share", package_name), ["package.xml"]),
    ],
    install_requires=["setuptools", "numpy"],
    zip_safe=True,
    maintainer="Yakup Taspinar",
    maintainer_email="yakuptaspinar03@gmail.com",
    description="Gercek Unitree G1 <-> Nav2 koprusu.",
    license="BSD-3-Clause",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "g1_bridge_node = g1_real_bridge.g1_bridge_node:main",
        ],
    },
)
