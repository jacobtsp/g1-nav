#!/usr/bin/env bash
# Unitree G1 haritalama + navigasyon yigini -- Ubuntu 22.04 / ROS 2 Humble kurulumu.
#
#   chmod +x kurulum.sh && ./kurulum.sh
#
# Betik sunlari yapar:
#   1. ROS 2 Humble paketlerini kurar (nav2, slam_toolbox, pointcloud_to_laserscan)
#   2. Python bagimliliklarini kurar (mujoco, torch-cpu)
#   3. unitree_rl_gym deposunu klonlar (G1 modeli + egitilmis yuruyus politikasi)
#   4. Calisma alanini derler
set -eo pipefail

WS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RL_GYM_DIR="${RL_GYM_DIR:-$HOME/unitree_rl_gym}"

echo "=============================================================="
echo " Unitree G1 -- haritalama ve navigasyon kurulumu"
echo " Calisma alani : $WS_DIR"
echo " unitree_rl_gym: $RL_GYM_DIR"
echo "=============================================================="

# --------------------------------------------------------------- 0. kontroller
if [ ! -f /opt/ros/humble/setup.bash ]; then
  echo "HATA: ROS 2 Humble bulunamadi (/opt/ros/humble)."
  echo "Once ROS 2 Humble kurun: https://docs.ros.org/en/humble/Installation.html"
  exit 1
fi
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash

# --------------------------------------------------------- 1. ROS 2 paketleri
echo ""
echo "--- 1/4  ROS 2 paketleri kuruluyor ..."
sudo apt-get update
sudo apt-get install -y \
  ros-humble-navigation2 \
  ros-humble-nav2-bringup \
  ros-humble-slam-toolbox \
  ros-humble-pointcloud-to-laserscan \
  ros-humble-robot-state-publisher \
  ros-humble-joint-state-publisher \
  ros-humble-tf2-ros \
  ros-humble-rviz2 \
  ros-humble-rmw-cyclonedds-cpp \
  python3-colcon-common-extensions \
  python3-pip \
  git

# ------------------------------------------------------ 2. Python bagimliliklari
echo ""
echo "--- 2/4  Python bagimliliklari kuruluyor ..."
pip3 install --upgrade "mujoco>=3.1"
# Yuruyus politikasi TorchScript; CPU surumu yeterli ve cok daha kucuk.
pip3 install --index-url https://download.pytorch.org/whl/cpu torch

# --------------------------------------------------------- 3. unitree_rl_gym
echo ""
echo "--- 3/4  G1 modeli ve yuruyus politikasi ..."
if [ ! -d "$RL_GYM_DIR" ]; then
  git clone --depth 1 https://github.com/unitreerobotics/unitree_rl_gym.git "$RL_GYM_DIR"
else
  echo "    zaten var, atlaniyor: $RL_GYM_DIR"
fi

POLICY="$RL_GYM_DIR/deploy/pre_train/g1/motion.pt"
DESC="$RL_GYM_DIR/resources/robots/g1_description"
[ -f "$POLICY" ] || { echo "HATA: politika bulunamadi: $POLICY"; exit 1; }
[ -d "$DESC" ]   || { echo "HATA: g1_description bulunamadi: $DESC"; exit 1; }
echo "    politika : $POLICY"
echo "    model    : $DESC"

# ------------------------------------------------------------- 4. derleme
echo ""
echo "--- 4/4  Calisma alani derleniyor ..."
cd "$WS_DIR"
colcon build --symlink-install

cat <<EOF

==============================================================
 Kurulum tamam.

 Her yeni terminalde:
   source /opt/ros/humble/setup.bash
   source $WS_DIR/install/setup.bash

 Calistirmak icin:
   ros2 launch g1_navigation g1_sim_nav.launch.py rl_gym_dir:=$RL_GYM_DIR

 ROS'suz hizli dogrulama:
   cd $WS_DIR/src/g1_mujoco_sim
   G1_RL_GYM=$RL_GYM_DIR python3 test/test_sim_core.py
==============================================================
EOF
