# Unitree G1 — Alan Taraması ve Hedefe Navigasyon

ROS 2 Humble / Ubuntu 22.04 için, MuJoCo'da simüle edilen ve **aynı yapılandırmayla
gerçek G1 üzerinde çalışan** bir haritalama + navigasyon yığını.

Robot ortamı Livox MID-360 ile tarar, slam_toolbox haritayı çıkarır, siz RViz'de
**2D Goal Pose** ile bir nokta işaretlersiniz ve robot RL yürüme politikasıyla
oraya yürür.

---

## 1. Yığının yapısı

```
  MuJoCo (g1_mujoco_sim)                                  Gerçek G1
  ├── G1 12-DoF gövde + fizik                             ├── livox_ros_driver2
  ├── RL yürüme politikası (unitree_rl_gym motion.pt)     └── g1_real_bridge
  └── MID-360 ray-cast LiDAR                                  (unitree_sdk2py)
          │                                                        │
          └──────────────── /livox/lidar (PointCloud2) ────────────┘
                                   │
                        pointcloud_to_laserscan
                                   │  /scan
                             slam_toolbox  ──────────►  map  (TF: map → odom)
                                   │
                                  Nav2
             (global plan + RPP yerel plan, hep yüzü dönük)
                                   │  /cmd_vel
          ┌────────────────────────┴────────────────────────┐
     RL politikası                                    LocoClient.Move()
     (simülasyon)                                      (gerçek robot)
```

Simülasyon ile gerçek robot arasında **konu adları, TF çerçeveleri ve tüm
parametre dosyaları aynıdır**. Geçişte yalnızca ilk iki düğüm değişir.

### TF ağacı

```
map                     (slam_toolbox)
 └── odom               (g1_mujoco_sim / g1_real_bridge)
      └── base_link     gövdenin zemine izdüşümü: z = 0, yalnızca yaw
           └── pelvis   gerçek 6-DoF gövde pozu (yalpalama burada kalır)
                ├── livox_frame   MID-360 (resmi URDF montajı)
                └── imu_link
```

> **Neden `base_link` ayrı?** Nav2 ve maliyet haritaları düzlemsel bir taban
> bekler. Humanoid gövde yürürken sürekli yalpalar; bu yalpalama
> `base_link → pelvis` dönüşümünde tutulursa maliyet haritaları temiz kalır,
> LiDAR noktaları ise doğru şekilde eğimli yayılır.

### Paketler

| Paket | İçerik |
|---|---|
| `g1_mujoco_sim` | MuJoCo simülasyon düğümü, MID-360 modeli, RL politika sarmalayıcısı, ortam MJCF'leri |
| `g1_navigation` | slam_toolbox + Nav2 + pointcloud_to_laserscan yapılandırmaları, launch dosyaları, RViz düzeni |
| `g1_real_bridge` | Gerçek G1 ↔ Nav2 köprüsü (`/cmd_vel` → `LocoClient.Move`, robot durumu → `/odom`) |

---

## 2. Kurulum

```bash
tar xzf g1_nav_ws.tar.gz
cd g1_nav_ws
chmod +x kurulum.sh
./kurulum.sh
```

Betik ROS 2 paketlerini, `mujoco` ve CPU `torch`'u kurar, `unitree_rl_gym`
deposunu `~/unitree_rl_gym` altına klonlar (G1 MJCF modeli + eğitilmiş
`motion.pt` yürüme politikası oradan gelir) ve çalışma alanını derler.

Elle kurmak isterseniz:

```bash
sudo apt install ros-humble-navigation2 ros-humble-nav2-bringup \
     ros-humble-slam-toolbox ros-humble-pointcloud-to-laserscan \
     ros-humble-robot-state-publisher ros-humble-rviz2
pip3 install "mujoco>=3.1"
pip3 install --index-url https://download.pytorch.org/whl/cpu torch
git clone --depth 1 https://github.com/unitreerobotics/unitree_rl_gym.git ~/unitree_rl_gym
cd g1_nav_ws && colcon build --symlink-install
```

---

## 3. Çalıştırma (simülasyon)

```bash
source /opt/ros/humble/setup.bash
source ~/g1_nav_ws/install/setup.bash

ros2 launch g1_navigation g1_sim_nav.launch.py rl_gym_dir:=$HOME/unitree_rl_gym
```

İki pencere açılır: **MuJoCo** (fizik) ve **RViz** (harita + navigasyon).

### Adım adım

1. **Bekleyin.** Robot ayakta durur, MID-360 dönmeye başlar. RViz'de mavi nokta
   bulutu ve sarı 2D tarama görünür. slam_toolbox ilk haritayı birkaç saniyede
   çıkarır.
2. **Hedef işaretleyin.** RViz üst çubuğundan **2D Goal Pose** aracını seçin,
   haritada bir noktaya tıklayıp sürükleyerek varış yönünü belirleyin.
3. Robot önce hedefe döner, sonra yürür. Yeşil çizgi global planı, kırmızı çizgi yerel
   planını gösterir. Yürüdükçe harita büyür.
4. **Haritayı kaydedin:**

```bash
ros2 run nav2_map_server map_saver_cli -f ~/g1_maps/depo
```

5. **Kaydedilen haritayla tekrar çalıştırmak** (yalnızca konumlanma):

```bash
ros2 launch g1_navigation g1_sim_nav.launch.py \
    rl_gym_dir:=$HOME/unitree_rl_gym \
    slam_mode:=amcl \
    map_yaml:=$HOME/g1_maps/depo.yaml
```

> **İki farklı harita formatı vardır, karıştırmayın:**
>
> | Format | Üreten | Dosyalar | Kullanan |
> |---|---|---|---|
> | Doluluk ızgarası | `map_saver_cli` | `.pgm` + `.yaml` | `slam_mode:=amcl` (map_server + AMCL) |
> | Posegraph | slam_toolbox `serialize_map` servisi | `.posegraph` + `.data` | `slam_mode:=localization` |
>
> `map_saver_cli` posegraph ÜRETMEZ. Elinizde `.pgm`/`.yaml` varsa
> `slam_mode:=amcl` kullanın. Posegraph istiyorsanız haritalama **sürerken**:
>
> ```bash
> ros2 service call /slam_toolbox/serialize_map \
>   slam_toolbox/srv/SerializePoseGraph "{filename: '$HOME/g1_maps/depo'}"
> ```
>
> Posegraph'in avantajı, sonradan haritalamaya kaldığı yerden devam
> edebilmenizdir; AMCL ise haritayı sabit kabul eder ve yalnızca konumlanır.
> Dinamik engel testi için AMCL daha uygundur.

### Robot neden hep yüzü dönük yürüyor?

Yerel planlayıcı **Regulated Pure Pursuit (RPP)**'tir, DWB değil.

DWB holonomik örnekleme yapıyordu (`vx` negatif, `vy` açık), bu yüzden hedef
arkadaysa **geri geri** veya yan yan gitmeyi seçebiliyordu. Humanoid bir robotta
bu hem tuhaf görünür hem de tehlikelidir: LiDAR'ın kör konisi ve algı alanı önde
olduğu için robot görmediği yöne yürür.

RPP, yol yönüyle arasındaki açı `rotate_to_heading_min_angle` değerini aşarsa
**olduğu yerde döner**, sonra ileri yürür. Geri gitme kapalıdır
(`allow_reversing: false`).

Ayarlar `nav2_params.yaml` → `controller_server.FollowPath`:

| Parametre | Değer | Etkisi |
|---|---|---|
| `rotate_to_heading_min_angle` | 0.50 rad (~29°) | Küçültürsen yönüne daha sadık kalır ama sık durup döner; büyütürsen viraja kavis çizerek girer |
| `rotate_to_heading_angular_vel` | 0.60 rad/s | Yerinde dönüş hızı |
| `desired_linear_vel` | 0.45 m/s | Düz yürüyüş hızı |

> **Tek istisna:** `backup` kurtarma davranışı. Robot sıkışırsa Nav2 kısa bir
> geri adım attırabilir. Bu bir güvenlik mekanizmasıdır; tamamen kapatmak
> isterseniz `bt_navigator` davranış ağacından `backup` düğümünü çıkarın.

Eski DWB ayarları `nav2_params.yaml` içinde `FollowPath_dwb_yedek` adıyla
duruyor; geri dönmek isterseniz adını `FollowPath` yapmanız yeterli.

### Hareketli engel testi (yürüyen insan)

Dinamik engellerden kaçınmayı denemek için ortama yürüyen silindirler
eklenebilir:

```bash
ros2 launch g1_navigation g1_sim_nav.launch.py \
    rl_gym_dir:=$HOME/unitree_rl_gym \
    world:=warehouse_dynamic.xml \
    movers_file:=movers.yaml
```

Varsayılan olarak **tek** engel gelir: `walker_1`, sol odanın etrafında geniş bir
halka çizer. Boyutu insana yakındır (çap 0.5 m, yükseklik ~1.7 m) ve
`pointcloud_to_laserscan` bandının tam içindedir, yani kör koniye girmez ve 2D
taramada net görünür. İkinci engel `movers.yaml` içinde yorumda duruyor.

Rota, ortamdaki sabit engellerden en az 15 cm açıklıkla geçecek şekilde
seçilmiştir (kontrol edildi).

Rotaları `g1_mujoco_sim/config/movers.yaml` dosyasından düzenlenir:

```yaml
movers:
  - body: walker_1        # MJCF'teki mocap gövdesinin adı
    mode: patrol          # patrol = gidip gel, loop = halka
    speed: 0.35           # m/s -- Nav2'ye tepki payı bırakır
    pause: 2.0            # ara noktada bekleme (s)
    yield_radius: 1.0     # robot 1 m'den yakınsa DURUR
    waypoints:
      - [-0.8,  2.6]
      - [-0.8, -3.0]
      - [-5.3, -3.0]
      - [-5.3,  2.6]
```

**`yield_radius` nedir?** Engel, robot bu yarıçapın içine girerse durur —
tıpkı önüne robot çıkan bir insan gibi. Kaçınmayı test edersiniz ama kaçınma
yetişmezse robot devrilmez. Sert test istiyorsanız `yield_radius: 0.0` yapın;
o zaman engel robota çarpar ve devirir.

Yeni engel eklemek için önce `worlds/warehouse_dynamic.xml` içine bir
`mocap="true"` gövde koyun (geomları `group="2"` olmalı), sonra `movers.yaml`'a
aynı adla bir rota yazın.

**Nasıl test edilmeli:**

1. **Önce hareketli engelsiz haritalayın ve kaydedin.** Yürüyen bir engel SLAM
   haritasına leke olarak işlenir; bu gerçek dünyada da böyledir ama temiz bir
   test için istenmez.
2. Sonra `slam_mode:=amcl` + `world:=warehouse_dynamic.xml` ile çalıştırın. Statik harita sabit kalır, hareketli engel yalnızca **yerel
   maliyet haritasında** görünür — Nav2'nin rotayı değiştirmesi beklenen
   davranıştır.
3. Robotun karşısına çıkacak bir hedef işaretleyin ve yeşil (global) ile kırmızı
   (yerel) planların ayrışmasını izleyin.

> Engeller MuJoCo'da **mocap** gövdesidir: fizik onları itemez ama robotla
> **çarpışırlar**. Kaçınma başarısız olursa robot devrilir — bu, testin dürüst
> olmasını sağlar.

### Kullanışlı argümanlar

| Argüman | Varsayılan | Açıklama |
|---|---|---|
| `rl_gym_dir` | `~/unitree_rl_gym` | G1 modeli + politikanın bulunduğu depo |
| `world` | `warehouse.xml` | Ortam MJCF'i (paket içi ad veya mutlak yol). Hareketli engel için `warehouse_dynamic.xml` |
| `movers_file` | (boş) | Hareketli engel rotaları (ör. `movers.yaml`). Boş = hareketli engel yok |
| `arm_elbow_deg` | `90.0` | Kol duruşu; 0 = özgün (öne uzanmış) |
| `headless` | `false` | `true` ise MuJoCo penceresi açılmaz, yalnızca RViz |
| `rviz` | `true` | RViz'i başlat |
| `slam_mode` | `mapping` | `mapping` / `amcl` (.pgm+.yaml) / `localization` (.posegraph) |
| `map_yaml` | (boş) | `slam_mode:=amcl` için harita .yaml yolu |

### Klavyeden sürmek (Nav2 olmadan)

```bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard \
     --ros-args -p stamped:=false -r /cmd_vel:=/cmd_vel
```

### Komut satırından hedef vermek

```bash
ros2 topic pub --once /goal_pose geometry_msgs/msg/PoseStamped \
'{header: {frame_id: "map"}, pose: {position: {x: 4.0, y: -2.5, z: 0.0},
  orientation: {w: 1.0}}}'
```

---

## 4. Simüle edilen MID-360

Gerçek sensörün geometrisi birebir modellenmiştir:

| Özellik | Gerçek MID-360 | Simülasyon |
|---|---|---|
| Yatay görüş alanı | 360° | 360° |
| Dikey görüş alanı | −7° … +52° | −7° … +52° |
| Menzil | 40 m (%10 yansıtıcılık) | 40 m (yapılandırılabilir) |
| Nokta hızı | 200.000 nokta/s | 192.000 nokta/s (600 × 32 @ 10 Hz) |
| Kare hızı | 10 Hz | 10 Hz |
| Menzil hassasiyeti | ≤ 2 cm | σ = 2 cm Gauss gürültü |
| Tarama deseni | dönmeyen (non-repetitive) | kare başına kayan ızgara (yaklaşık) |

Montaj pozu G1'in **resmi URDF'inden** alınmıştır
(`pelvis → torso_link → mid360_link`): xyz `(-0.00368, 0.00003, 0.46018)`,
rpy `(0, 0.04014, 0)`.

Işınlar yalnızca `group="2"` geomlarına çarpar; robotun kendi gövdesi başka
gruplarda olduğu için sensör kendini görmez. **Ortama yeni engel eklerken
`group="2"` vermeyi unutmayın.**

> **Bilinen basitleştirme:** gerçek MID-360'ın dönmeyen rozet deseni tam olarak
> modellenmemiştir; kare başına azimut ızgarası altın-oran adımıyla kaydırılır.
> Kapsama ve SLAM davranışı açısından eşdeğerdir, tek tek ışınların zaman
> damgaları (de-skew testleri) için uygun değildir.

### Kör koni: alçak engeller neden görünmüyor?

MID-360'ın dikey görüş alanı **−7° … +52°**, yani neredeyse hiç aşağı bakmaz.
Sensör gövdede 1.24 m'de olduğu için robotun yakınındaki alçak nesneler
ışınların **altında** kalır. Bu bir simülasyon kusuru değildir; gerçek G1'de
birebir aynısı olur.

Stok montaj (2.3° aşağı) ile en alt ışın −9.3°'ye iner ve zemine ancak
**7.6 m** ötede değer:

| Mesafe | Görülebilen en alçak nokta (stok 2.3°) | (eğik 15°) |
|---|---|---|
| 1 m | 1.08 m | 1.16 m |
| 2 m | 0.91 m | 0.43 m |
| 3 m | 0.75 m | 0.03 m |
| 5 m | 0.42 m | zemin |

Daha sinsi kısım: uzaktan görülüp haritaya işlenen alçak bir engel,
yaklaşıldığında ışınlar üstünden geçtiği için ışın izlemeyle **haritadan
silinir**.

Bu yüzden üç ayar birlikte kullanılır:

| Ayar | Dosya | Neden |
|---|---|---|
| `lidar_pitch_deg: 15.0` | `g1_sim.yaml` | Kör koniyi 7.6 m'den 3.1 m'ye indirir |
| `use_inf: false` | `pointcloud_to_laserscan.yaml` | **En kritik ayar.** true olursa dönüşsüz huzmeler duvarları bile siler |
| `inf_is_valid: false` | `nav2_params.yaml` | Aynı sorunun maliyet haritası tarafı |

Işın temizlemeli doluluk ızgarasıyla ölçüldü (200 s'lik tur):

| Yapılandırma | Engel hücresi | Yakalanan kutu (4 üzerinden) |
|---|---|---|
| `use_inf: true`, 1440 huzme, 2.3° | 521 | 0 — dış duvarlar bile silinmiş |
| `use_inf: false`, 600 huzme, 2.3° | 3079 | 2 |
| `use_inf: false`, 600 huzme, 15° | 2961 | 3 |

**Gerçek robotta** aynı davranışı almak için MID-360 braketini stok montaja göre
~12.7° daha aşağı eğin ve README bölüm 6'daki `static_transform_publisher`
değerlerini güncelleyin.

> **Kalan sınırlama:** 15°'lik eğimden sonra bile robota ~1 m'den yakın, 1 m'den
> alçak engeller kör koniye girer. Yakın alan engel algısı için doğru çözüm
> G1'in üzerindeki **D435 derinlik kamerasıdır** (resmi URDF'te `d435_joint`
> olarak mevcut). Bu yığında henüz simüle edilmiyor.

---

## 5. Hız sınırları — dikkat

RL yürüme politikası belirli bir hız aralığında eğitilmiştir. Bu sınırlar
**üç yerde tutarlı** olmalıdır:

| Yer | Parametre |
|---|---|
| `g1_mujoco_sim/policy.py` | `BaseController.cmd_limits` |
| `g1_navigation/config/nav2_params.yaml` | `FollowPath.max_vel_*`, `velocity_smoother.max_velocity` |
| `g1_navigation/config/g1_real_bridge.yaml` | `max_vx`, `max_vy`, `max_wz` |

Varsayılanlar: ileri ≤ 0.5 m/s, yanal ≤ 0.25 m/s, dönüş ≤ 0.7 rad/s.
**Bu değerleri büyütürseniz politika kararsızlaşır ve robot düşer.**

Simülasyonda robot düşerse **bulunduğu yerde** ayağa kaldırılır
(`auto_reset_on_fall: true`) ve `/g1/robot_status` konusuna `fallen` → `reset`
yayınlanır.

> Robotu başlangıç noktasına ışınlamak cazip görünür ama odometriyi süreksiz
> hale getirir: AMCL'in parçacık filtresi bozulur, haritalama modunda harita
> lekelenir. Bu yüzden x, y ve yaw korunur, yalnızca duruş ve hızlar
> sıfırlanır — odom sürekli kalır.
>
> **Kalan risk:** robot devrilirken pelvis yatay konuma geldiği için türetilen
> yaw kısa süreliğine anlamsız değerler alabilir. Bu da AMCL'i bir miktar
> sarsar. Düşmeyi tamamen önlemek en iyisidir; hareketli engel testinde
> `yield_radius` bunun içindir.

### Boşta duruş (robot neden yerinde tepiniyordu?)

`motion.pt` bir **yürüme** politikasıdır. Gözlem vektöründe yürüyüş fazı
(sin/cos) bulunur ve hız komutu sıfır olsa bile yerinde adım atmaya devam eder.
Bu bir kusur değil, politikanın **denge mekanizmasının kendisidir**: adımlamayı
kapatıp eklemleri sabit açılarda PD ile tutmayı denediğimizde robot yaklaşık
1.5 saniyede devriliyor. Basit bir ayak bileği/kalça denge kontrolcüsü de
yetmiyor; gerçek bir duruş kontrolü tam gövde denge çözücüsü (ZMP / QP) ister.

Bu yüzden `stand_still_when_idle: true` (varsayılan) ayarı, komut kesildiğinde
robotu duruş pozunda **kinematik olarak** sabitler: konum (x, y) ve yön (yaw)
korunur; yükseklik, eğim ve eklem açıları varsayılan duruşa yumuşakça getirilir,
hızlar sıfırlanır.

> **Açıkça belirtmek gerekir:** robot boştayken fiziksel olarak simüle edilmez.
> Haritalama, navigasyon ve görselleştirme için istenen davranış budur (robot
> sabit durur, düşmez, harita titremez). **Yürüyüş dinamiği üzerinde
> çalışıyorsanız kapatın:**
>
> ```bash
> ros2 launch g1_navigation g1_sim_nav.launch.py \
>     --ros-args -p stand_still_when_idle:=false
> ```
>
> ya da `config/g1_sim.yaml` içinden. Kapalıyken robot politikanın doğal
> davranışı olan yerinde adımlamayı sürdürür.

Gerçek robotta bu mekanizmanın karşılığı yoktur: G1'in dahili loco servisi
`Move(0, 0, 0)` aldığında kendi denge kontrolcüsüyle gerçekten durur.

### Kol duruşu

12 serbestlik dereceli model (`g1_12dof.xml`) yalnızca bacakları eklemli olarak
içerir; kollar gövdeye kaynaklanmış sabit geomlardır ve pozları MJCF'e gömülüdür.
Özgün modelde ön kol dirsekten **öne dönük** gömülüdür, yani robot sürekli öne
uzanmış görünür.

`arm_elbow_deg: 90.0` (varsayılan) ayarı, sahne hazırlanırken ön kol geomlarını
dirsek noktası etrafında döndürerek kolları aşağı sarkıtır. Aynı düzeltme
RViz'deki URDF modeline de uygulanır (`left/right_elbow_joint` origin rpy), böylece
MuJoCo ve RViz aynı duruşu gösterir.

Özgün duruşa dönmek için:

```bash
ros2 launch g1_navigation g1_sim_nav.launch.py arm_elbow_deg:=0
```

> **Yan etki:** aşağı sarkan el/ön kol geomları bacak bağlantılarıyla temas edip
> robotu deviriyordu, bu yüzden döndürülen geomların çarpışması kapatılır
> (`contype=0 conaffinity=0`) ve yalnızca görsel kalırlar. Kollar zaten gövdeye
> kaynaklı ve hareketsiz olduğu için bu bir kayıp değildir: LiDAR sadece
> `group="2"` geomlarına çarpar, Nav2 ise 0.35 m'lik robot yarıçapıyla engelden
> kaçınır — ikisi de bundan etkilenmez.

Kolları gerçekten **hareket ettirmek** 23/29 DoF model ve o modele uygun bir
politika gerektirir; mevcut politika 12 bacak eklemi için eğitilmiştir
(`num_actions: 12`).

---

## 6. Gerçek G1'e geçiş

### Hazırlık

```bash
git clone https://github.com/unitreerobotics/unitree_sdk2_python.git
cd unitree_sdk2_python && pip3 install -e .
```

`livox_ros_driver2`'yi kurun ve `MID360_config.json` içindeki IP adreslerini
robotunuza göre ayarlayın. Sürücünün `frame_id` değeri **`livox_frame`**
olmalıdır (simülasyonla aynı).

`pelvis → livox_frame` sabit dönüşümünü yayınlayın (sürücü yayınlamıyorsa):

```bash
ros2 run tf2_ros static_transform_publisher \
  -0.00368 0.00003 0.46018  0 0.04014 0  pelvis livox_frame
```

### Çalıştırma

```bash
ros2 launch g1_navigation g1_real_nav.launch.py network_interface:=eth0
```

### Güvenlik — ilk deneme

1. `g1_real_bridge.yaml` içindeki `max_vx` / `max_wz` değerlerini düşük tutun
   (varsayılanlar zaten muhafazakâr).
2. Robotu **geniş, engelsiz bir alanda** ve **acil durdurma kumandası elinizde**
   çalıştırın.
3. Önce Nav2'siz deneyin — tek tek hız komutu gönderin:

   ```bash
   ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist \
     '{linear: {x: 0.1}, angular: {z: 0.0}}'
   ```

4. Robotun kendi hareket kontrol servisi (loco) açık olmalıdır.
   `auto_start_loco: false` bırakın ve robotu kumandayla kendiniz hazır hâle
   getirin.
5. `/cmd_vel` 0.4 s boyunca gelmezse köprü robotu otomatik durdurur.

### Odometri seçimi

`g1_real_bridge.yaml` → `odom_source`:

* `sportmode` — robotun kendi kestirimi (`rt/odommodestate`). Kolay, ama kayar;
  slam_toolbox `map → odom` düzeltmesiyle telafi eder. Küçük/orta alanlar için
  yeterlidir.
* `external` — odometriyi **FAST-LIO** gibi bir LiDAR-inertial odometri yayınlar;
  köprü yalnızca `/cmd_vel` görevini üstlenir. Geniş alanlar ve uzun görevler
  için önerilir.

---

## 7. Doğrulama ve hata ayıklama

### ROS'suz hızlı test

```bash
cd ~/g1_nav_ws/src/g1_mujoco_sim
G1_RL_GYM=$HOME/unitree_rl_gym python3 test/test_sim_core.py
```

Sahne derlemesi, politika yüklemesi, LiDAR gerçek zaman bütçesi, TF zinciri
tutarlılığı ve "hedefe yürüme" davranışını kontrol eder.

### Haritalama önizlemesi (PNG üretir)

```bash
G1_RL_GYM=$HOME/unitree_rl_gym python3 test/preview_mapping.py --out onizleme.png
```

Robotu ortamda gezdirip slam_toolbox'a gidecek 2D taramayı biriktirir ve gerçek
duvarlarla karşılaştıran bir görsel üretir.

### Sık karşılaşılan sorunlar

| Belirti | Sebep / çözüm |
|---|---|
| Robot hiç yürümüyor, `StandController` yazıyor | `torch` kurulu değil veya `motion.pt` yolu yanlış. `policy_path` argümanını kontrol edin. |
| Harita çıkmıyor, `/scan` boş | `pointcloud_to_laserscan`'in `target_frame: base_link` dönüşümünü bulamıyor. `ros2 run tf2_tools view_frames` ile TF ağacına bakın. |
| Nav2 "no valid path" diyor | Hedef bilinmeyen (gri) alanda. Önce robotu oraya yaklaştırın veya `allow_unknown: true` zaten açık, `GridBased.tolerance` değerini artırın. |
| Robot sürekli düşüyor | Nav2 hız sınırları politikanın aralığının dışında. Bölüm 5'e bakın. |
| **AMCL konumu bir anda kayıyor, nokta bulutu haritaya göre dönük, `Recoveries` sayacı artıyor** | Robot düşmüş olabilir. Eski sürümde düşen robot başlangıç noktasına ışınlanıyordu ve odometri süreksiz sıçrayınca AMCL bozuluyordu. Artık robot **bulunduğu yerde** kalkıyor. Log'da `Robot bulunduğu yerde ayağa kaldırıldı` satırını arayın. |
| Simülasyon yavaş / "gerçek zamanın gerisinde" uyarısı | `g1_sim.yaml` içinde `lidar_n_azimuth: 400`, `lidar_n_elevation: 24` yapın veya `realtime_factor: 0.5`. |
| MuJoCo penceresi açılmıyor | Uzak/başsız makine. `headless:=true` ile çalıştırın, RViz yeterlidir. |
| DDS çakışması (CycloneDDS assert) | `unitree_sdk2py` ile ROS 2'nin CycloneDDS sürümleri çakışıyor. Köprüyü ayrı bir `ROS_DOMAIN_ID` ile veya `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp` sabitleyerek çalıştırın. |

---

## 8. Kendi ortamınızı eklemek

`src/g1_mujoco_sim/worlds/` altına yeni bir MJCF koyun (`warehouse.xml`'i örnek
alın), sonra:

```bash
ros2 launch g1_navigation g1_sim_nav.launch.py world:=benim_ortamim.xml
```

Ya da mutlak yol verin. Tek kural: **engel geomları `group="2"` olmalı**,
aksi hâlde LiDAR onları görmez.

---

## 9. Kaynaklar

* [unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) — G1 MJCF modeli ve eğitilmiş yürüyüş politikası
* [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco) — Unitree'nin resmi MuJoCo köprüsü
* [unitree_sdk2_python](https://github.com/unitreerobotics/unitree_sdk2_python) — gerçek robot SDK'sı
* [Livox MID-360 teknik özellikler](https://www.livoxtech.com/mid-360/specs)
* [Nav2 dokümantasyonu](https://docs.nav2.org/)
* [slam_toolbox](https://github.com/SteveMacenski/slam_toolbox)
