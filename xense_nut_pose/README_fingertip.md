# 双 Xense 在共同指尖中心坐标系 F 下验证

当前采集脚本的 TCP 参考 X 已改为 0.0375 m，螺母中心 X 仍为 0.0365 m。请使用 [多帧标定指南](README_multiframe.md) 生成当前配置，其 T_FO_initial 平移为 `[0.001,0,0.009] m`。下面的首帧居中示例描述原先 F 与螺母中心重合的参考姿态，适用于满足该摆放条件的快速验证。

这一入口使用已确认的 servo_control 工位。TCP 基座位姿为 `[0.0365,-0.5474,0.137,0,pi,0]`，螺母中心在 TCP 的基座负 Z 方向 100 mm，螺母模型 XYZ 与基座 XYZ 同向。F 位于两指之间的夹持中心，朝向随 TCP，原点相对 TCP 为局部 `[0,0,0.100] m`。初始时 F 原点与螺母中心重合。

```text
T_GF =                         T_FO_initial =
[[1,0,0,0    ],                 [[-1,0, 0,0    ],
 [0,1,0,0    ],                  [ 0,1, 0,0    ],
 [0,0,1,0.100],                  [ 0,0,-1,0.009],
 [0,0,0,1    ]]                  [ 0,0, 0,1    ]]
```

O 为 SDF 原点，位于螺母底面通孔中心，因此初始底面在 F 的正 Z 方向 9 mm。F 的初始正 X、正 Y、正 Z 方向分别对应基座的负 X、正 Y、负 Z。整个估计直接在 F 中进行。需要 TCP 系结果时用 `T_tcp_O = T_GF @ T_FO`，其确认初值的平移为 `[0,0,0.109] m`。

## 1. 先运行离线自检

```bash
cd /home/mel/ybzhou/tactile-servo-control
conda activate vla
python -m xense_nut_pose.selftest_fingertip
```

自检用两组不同的传感器安装矩阵生成 SDK 格式的网格，验证首帧粗初始化、F/TCP 变换、法向移动和倾斜。另验证含棱边与倒角时的六自由度跟踪和回放。自检不会连接硬件，理想数据上的误差不代表实测精度。

## 2. 建立第一帧参考抓取

```bash
python -m xense_nut_pose.nodes \
  --robot ur --gripper rg2-io --camera-width 424 --camera-height 240 --camera-fps 15 \
  --tactile-source xense \
  --xense-left-serial OG001783 --xense-right-serial OG001782
```

在另一个终端将螺母放到确认的初始位置并稳定抓住，保持开度固定。保存夹持状态的快照，文件名每次使用新的名称。

```bash
cd /home/mel/ybzhou/tactile-servo-control
conda activate vla
mkdir -p xense_nut_pose/runs/fingertip
python -m xense_nut_pose.track inspect \
  --snapshot xense_nut_pose/runs/fingertip/grasp.npz
```

快照含左右当前网格、初始网格、序列号和捕获时间。初始网格应代表无接触表面，当前网格应有接触，阈值以上每侧至少 6 个节点。

## 3. 从第一帧做几何粗初始化

螺母可以固定且能采集不同倾斜姿态时，可先使用 [多帧 T_FS 标定](README_multiframe.md)。该方法利用已知 TCP 运动求安装参数，无需接触斑中心对应侧面中心。下面的居中初始化保留用于满足其假设的粗验证。

两个传感器各自有 S 坐标系，合并时仍需要各自到 F 的变换。本流程把「两侧接触斑中心位于螺母两个相对侧面的中心」作为位置先验，再用已知网格行列方向设置朝向。它能够跳过探针测量来验证相对运动，位置先验和方向先验都要与真实抓取相符。

额外假设如下：

- 螺母沿 F 的正负 Y 方向被夹住，对应本模型的两个相对平面。
- 首帧左右接触斑的三维节点平均位置，分别与两侧面的中心对应。接触斑明显偏在侧面上部或一边时，这个假设会有误差。
- 明确每侧网格行、列的递增方向。程序根据无接触网格的行列切向量和你指定的 F 方向拟合朝向。
- 网格统一尺度已核实，固定安装和夹持开度。模型与实物尺寸、首帧姿态符合前述条件。

检查行列方向时，可在初始姿态依次触碰传感器表面沿已知 F 方向的两个位置，查看触点行列编号如何变化。比如沿 F 正 Z 移动时行号增加，行方向填 `+z`。可以在空载检查阶段完成，随后回到初始抓取并重新保存快照。标定点采集与拟合工具也可用于得到实测外参。

下面的命令示例假设**左侧位于 F 正 Y 一侧；两侧行号增加均沿 F 正 Z；左侧列号增加沿 F 正 X，右侧沿 F 负 X**。本设备网格单位为厘米，`--mesh-unit-m 0.01` 将其换算为米。根据实际安装核对方向参数。使用等号传入负轴可避免命令行解析歧义。

```bash
python -m xense_nut_pose.fingertip bootstrap \
  --snapshot xense_nut_pose/runs/fingertip/grasp.npz \
  --mesh-unit-m 0.01 --contact-threshold-mm 0.1 \
  --left-face positive-y \
  --left-row-axis=+z --left-col-axis=+x \
  --right-row-axis=+z --right-col-axis=-x \
  --output xense_nut_pose/runs/fingertip/config.json
```

`--left-face negative-y` 对应左侧位于 F 负 Y 一侧。每侧行列可以取 `+x/-x/+z/-z`，两者必须正交。未指定锚点时，首帧接触斑中心被放到 SDF 零值面的侧面中心。SDF 体素化使该位置可能与名义 15 mm 平面略有差异，粗初始化会吸收这部分模型偏差。生成配置里的 `T_GS` 在本模式中表示 `T_FS`，`T_GO_initial` 表示 `T_FO_initial`。字段名沿用跟踪器格式，`reference_frame` 标为 `fingertip_center`。

如果当前接触片中能识别出螺母上的已知特征点，也支持用任意已知点替代接触斑中心：

```bash
cp -n xense_nut_pose/anchors.example.json xense_nut_pose/runs/fingertip/anchors.json
```

分别把 `left/right.node` 填成该特征对应的实际网格 `[行号,列号]`，把 `point_O_mm` 填成同一物理点的 CAD 螺母坐标 `[X,Y,Z]`（毫米、底面轴心为原点）。这些对应应由可辨识的棱角、工装或独立测量确定，不能从平面中的任意节点猜出。两侧各一个已知点加上已确定的行列方向，足以求出安装平移。随后在原 bootstrap 命令中追加：

```bash
--anchors xense_nut_pose/runs/fingertip/anchors.json
```

该模式的 `initialization.method` 为 `known_contact_landmarks`，允许接触片偏心。如果平面内完全没有已知位置，可使用固定螺母多帧标定或独立探针安装标定。

如果已有实测 TCP 外参配置，可直接变换到 F：

```bash
python -m xense_nut_pose.fingertip from-tcp \
  xense_nut_pose/config.json \
  --output xense_nut_pose/runs/fingertip/config_measured.json
```

该命令分别计算 `T_FS = inv(T_GF) @ T_GS` 和 `T_FO_initial = inv(T_GF) @ T_GO_initial`。输出配置保留原初始位姿的实测含义。更换开度、重抓、传感器移动或首次抓取姿态改变后，重新初始化。

## 4. 在线验证

保持首帧抓取状态接续运行：

```bash
python -m xense_nut_pose.track live \
  --config xense_nut_pose/runs/fingertip/config.json \
  --output xense_nut_pose/runs/fingertip/pose_live.jsonl
```

每行关键字段如下：

| 字段 | 本模式中的含义 |
|---|---|
| `reference_frame` | `fingertip_center` |
| `T_FO` | 螺母底面坐标系到共同指尖中心 F，平移为米 |
| `T_tcp_O` | 换算到 TCP 系后的螺母位姿，平移为米 |
| `sensor_poses.left/right.T_SO` | 融合结果分别转换到左、右 Xense 自身坐标系的螺母位姿，平移为米 |
| `sensor_poses.left/right.delta` | 同一融合结果在各自传感器轴向下表达的帧间平移和旋转 |
| `T_GO` | 与 `T_FO` 相同，保留通用输出字段 |
| `delta.translation_mm` | 相对上一接受帧的螺母底面原点位移，在 F 中表达 |
| `delta.rotvec_deg` | 相对上一接受帧的旋转向量，在 F 中表达 |
| `from_initial` | 相对本次首个通过验收的位姿的累计变化；首个有效帧为零 |
| `from_config_initial` | 相对配置求解初值的差异 |
| `initialization.method` | `centered_contact_bootstrap` 表示使用首帧接触斑中心假设；`known_contact_landmarks` 表示指定已知点；`fixed_nut_multiframe_sdf` 表示多帧标定；`converted_tcp_calibration` 表示从已有外参转换 |
| `status/rank/rms_mm` | 拟合状态、可观测方向数和未加权点到 SDF 残差 |

F 是固定在夹爪上的参考系，随夹爪一起移动。输出表示螺母相对夹爪的变化。螺母中心在 F 中的位置可由 `center_F = R_FO @ [0,0,0.009] + t_FO` 计算；倾斜时底面原点位移与中心位移会不同。

建议先做法向已知小位移、绕两个切向轴的已知小倾角、最后再做沿面的已知滑动。只有平面时，切向滑动和绕平面法向转动容易输出 `partial`，小运动先验不能证明实物没有滑动。覆盖棱边、倒角，或引入可靠的帧间对应，才能补充缺少的方向。

## 5. 沿用 servo_control 采集与离线回放

以下入口复用 `real_ur5rg2/collect_lerobot_xenstactile_servo_control.py`。两只传感器的 Mesh3D 和 Mesh3DInit 随原同步器选择的同帧触觉一起存储。`xense_nut_pose.collect_contactline` 可用于 contactline 版本的采集流程，物体基座位姿需按实际工位设置。

```bash
python -m xense_nut_pose.collect \
  --task "Insert the nut into the bolt." --num-episodes 20 \
  --root xense_nut_pose/runs/fingertip/dataset \
  --no-preview --no-force-safety --collect-tactile \
  --force-serial-port /dev/ttyUSB0 \
  --force-serial-timeout-s 0.1 --force-serial-retries 5
```

第 0 段的网格位于 `dataset/meta/xense_mesh/episode_000000.npz`。如果首个有效稳定抓取是在帧 12，可以直接从该帧初始化：

```bash
python -m xense_nut_pose.fingertip bootstrap \
  --episode xense_nut_pose/runs/fingertip/dataset/meta/xense_mesh/episode_000000.npz \
  --frame-index 12 --mesh-unit-m 0.01 \
  --left-face positive-y \
  --left-row-axis=+z --left-col-axis=+x \
  --right-row-axis=+z --right-col-axis=-x \
  --output xense_nut_pose/runs/fingertip/config_episode0.json

python -m xense_nut_pose.track replay \
  xense_nut_pose/runs/fingertip/dataset/meta/xense_mesh/episode_000000.npz \
  --start-frame 12 \
  --config xense_nut_pose/runs/fingertip/config_episode0.json \
  --output xense_nut_pose/runs/fingertip/pose_episode0.jsonl
```

帧 12 是连续手动录制的使用示例，请选真实的稳定抓取帧。该帧必须满足第 3 节的首次摆放条件。servo_control 的 L 自动 episode 通常只有一帧，此时使用帧号 0。随机复位产生的偏心/倾斜抓取需相应实测初值。初始化的 episode 路径、帧号、捕获时间、方向假设会记入配置和每行结果。

首次快照后若保持同一夹持状态，也可用在线验证的配置回放，起始帧应接近该初始状态。旧 Parquet 中只有八位深度图时，需要重新采集网格。本模式已用模拟数据验证，真机尺度、朝向、首帧接触位置及估计误差需在设备上检查。
