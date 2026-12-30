# 固定螺母、多帧估计左右 T_FS

本流程使用已确认的 servo_control 工位。采集参考 TCP 从 `collect_lerobot_xenstactile_servo_control.py` 当前的 `ABS_TCP_BD` 读取，目前为 `[0.0375,-0.5474,0.137,0,pi,0]`。螺母实际未移动，物体轴与基座轴同向，中心仍在基座 `[0.0365,-0.5474,0.037] m`。SDF 原点在底面轴心，所以默认 `T_WO` 平移仍为 `[0.0365,-0.5474,0.028] m`，旋转为单位矩阵。F 随 TCP 运动，`T_GF` 的平移为 TCP 局部正 Z 方向 100 mm。旧 contactline 工位数据需通过 `--nut-pose` 指定其实际固定物体位姿。

TCP 参考与实际物体位置分别设置。改变 `ABS_TCP_BD` 不代表物体随之移动。T_FS 求解始终采用录制文件中的每帧实际 TCP；输出跟踪初值采用当前参考 TCP 和实际 T_WO 重新计算。

两只 Xense 在整个标定过程保持固定安装和固定夹爪开度。机器人相对固定螺母做多种小角度接触姿态。每帧接触斑可以处于螺母侧面的不同位置，标定使用整片接触表面的几何。

## 1. 多帧提供了什么约束

对第 t 帧传感器接触点 p_S，有：

```text
p_O = inv(T_WO) @ T_WG(t) @ T_GF @ T_FS @ p_S
```

`T_WG(t)` 是同步实际 TCP 反馈。`T_WO` 与 `T_GF` 已知。每侧唯一待求的是固定的 `T_FS`，六个参数由多帧共同决定。目标是让各帧接触点变换到 O 后尽量落在螺母 SDF 的零值面上。

初始化分两步：各帧拟合接触平面，用已知机器人姿态确定这些平面在 F 中应有的法向，由多组法向求旋转；然后用每帧的平面位置求平移。接触点的平均位置只用于描述该帧平面，不与螺母侧面中心建立点对应。随后联合多帧点到 SDF 的距离做鲁棒非线性最小二乘，位置和朝向都允许调整。

仅增加相同姿态的帧数无法确定沿平面的安装偏移。需绕至少两个不同的切向轴改变接触姿态，使已知平面法向在 F 中的方向充分变化。程序检查这个变化的秩，也检查最终测量雅可比的六个方向。观测不足时不会输出一份通过标定的配置。

## 2. 用 servo_control 的随机位姿采集

推荐的 `python -m xense_nut_pose.collect` 入口调用 `real_ur5rg2/collect_lerobot_xenstactile_servo_control.py`，同时保存原始网格和同步 TCP。首先启动节点：

```bash
cd /home/mel/ybzhou/tactile-servo-control
conda activate vla
python -m xense_nut_pose.nodes \
  --robot ur --gripper rg2-io --camera-width 424 --camera-height 240 --camera-fps 15 \
  --tactile-source xense \
  --xense-left-serial OG001783 --xense-right-serial OG001782
```

将螺母固定到确认的参考位置，保持其位置、朝向稳定。在另一个终端录制一段专门用于标定的数据：

此启动命令采用参考代码的 RG2 Teach Mode Tool I/O，TO0 控制开合，TO1 选择其约定的 5 N 档。节点会报告约 2.2 秒的忙碌等待，采集器据此延迟后续动作和自动保存。驱动与模式说明见 [启动说明](README.md)。

```bash
cd /home/mel/ybzhou/tactile-servo-control
conda activate vla
python -m xense_nut_pose.collect \
  --task "Calibrate Xense against a fixed nut." --num-episodes 50 \
  --root xense_nut_pose/runs/multiframe_servo_calibration \
  --no-preview --no-force-safety --collect-tactile \
  --mesh-calibration-z-range-deg 3 \
  --tactile-sync-max-skew-ms 20 \
  --force-serial-port /dev/ttyUSB0 \
  --force-serial-timeout-s 0.1 --force-serial-retries 5
```

`servo_control` 当前随机平移为基座 X 正负 2–3 mm、Y 正负 2 mm、Z 正负 3 mm，实际随机旋转只应用局部 X 的正负 5 度。原函数计算的 Ry 没有乘入最终姿态。上例通过增强入口显式增加局部 F-Z 的正负 3 度倾斜，并保持原采样的 F 中心位置。新参数默认 0；方向和幅度应结合装置能维持有效接触的范围选择。

按 L 会执行原来的“打开—随机复位—闭合—等待—保存—打开”循环。该版本在等待结束后重置采集缓冲区，通常每个自动 episode 保存一帧有效样本。首轮建议采 50 个随机 episode，再将其 NPZ 一起交给标定器。程序最低要求每侧有 12 帧通过接触和平面筛选的数据，并且姿态变化、最终六自由度秩和留出误差都通过检查。50 组是首轮试验量，是否补采按结果决定。增加相同姿态的重复帧无法补足缺失的运动方向。若不用附加 Z 倾斜，单轴随机转动可能被标定器判为姿态变化不足。

自动重抓期间须保证固定螺母未移动，每次实际闭合开度可复现。当前夹爪命令缓存为 1 不能独立证明机械开度一致。可用机械限位或独立开度测量核对。也可将 `--num-episodes` 设为 1，用 P 开始、ENTER 保存，保持同一开度手动采集多轴姿态；附加 Z 参数只作用于 L 随机复位，不作用于手动动作。

形变需要有足够幅度以识别接触节点，同时保持螺母固定。该算法选取近似平面的接触片，覆盖棱边造成的强非平面片会被筛掉。估计器中的“姿态多样性”阈值与噪声相关，自检里的角度仅用于数学验证，实物动作以当前装置可保持稳定接触的范围为准。

数据文件位于：
```text
xense_nut_pose/runs/multiframe_servo_calibration/
  data/chunk-000/episode_000000.parquet
  meta/xense_mesh/episode_000000.npz
```

网格文件含同步的 `tcp_pose`、捕获时间、关节参考时间、左右 Mesh3D/Mesh3DInit、序列号、夹爪命令缓存，并记录 `collector_source` 和 `extra_z_range_deg`。这些来源字段说明使用了哪个采集器及附加倾角，螺母固定位置由本工位条件或实测 `--nut-pose` 给定。

## 3. 离线求 T_FS

本设备 SDK 网格单位已确认为厘米，使用 `--mesh-unit-m 0.01`。下例采用“左侧位于 F 正 Y 一侧”的设置：

```bash
python -m xense_nut_pose.calibrate_multiframe \
  xense_nut_pose/runs/multiframe_servo_calibration/meta/xense_mesh/episode_*.npz \
  --mesh-unit-m 0.01 --left-face positive-y \
  --output xense_nut_pose/runs/multiframe_servo_calibration/config_fingertip.json
```

左侧在 F 负 Y 时使用 `--left-face negative-y`。可在位置参数中列出多段 NPZ。整个命令只读取文件、执行计算、写新配置。它不连接机器人。

默认把相对关节参考时间或左右互差超过 20 ms 的记录筛掉。每侧从通过筛选的帧中留出每第五帧作检查，其余用于拟合。配置报告包含有效帧数、时间拒绝数、法向变化比例、六自由度秩、训练和留出点到 SDF 的 RMS，以及平面法向对齐误差和机器人给出的法向变化幅度。

默认在原 SDF 网格各方向外扩 5 mm。外部距离由占据体素的欧氏距离变换补充，原网格内的 SDF 数值原样保留，源 `nut_sdf.npz` 不修改。该操作只扩大可查询范围，不扩大螺母几何。配置记录 `sdf_padding_mm`，跟踪器会使用相同扩展。扩展后仍检查所有拟合采样点位于网格内，并保持原有的误差和秩阈值。

| 参数 | 默认值及含义 |
|---|---|
| `--mesh-unit-m` | 必填，本设备为厘米，填写 `0.01` |
| `--sdf-padding-mm` | 5 mm，补充原 SDF 网格外的体素距离；设为 0 使用原范围 |
| `--contact-threshold-mm` | 0.1 mm，按初始网格法向形变筛选接触 |
| `--max-plane-rms-mm` | 0.3 mm，用于挑出可拟合单平面的接触片 |
| `--min-ratio` | 0.01，检查法向变化和最终测量雅可比的相对奇异值 |
| `--max-rms-mm` | 1 mm，训练与留出 SDF 距离的筛选阈值 |
| `--max-skew-ms` | 20 ms，实际捕获与关节参考的匹配要求 |
| `--max-gripper-range` | 0.01，夹爪命令标量在标定段内允许的跨度 |

这些默认值是起始设置，需结合实测噪声验证。若报“orientation diversity is insufficient”，增加不同方向的有效倾斜。若最终秩不足，部分外参仍无法确定。若 RMS 过大，先核对固定螺母位姿、单位、同步、接触片和模型匹配，避免通过放宽阈值掩盖问题。固定螺母位置或尺度有偏差时，求得的外参可能吸收这些偏差，低残差不能独立证明物理外参准确。

报错会区分优化器停止、优化收敛后仍有点超出网格，以及误差或秩检查失败，并显示对应传感器。若提示 `Optimizer converged, but ... sampled points exceed the SDF grid`，根据报告的越界距离检查实际几何位置和网格边界；只扩大查询范围不能消除点与模型表面的拟合误差。

`normal_alignment_rms_deg` 是求得外参后，传感器接触平面法向与已知模型法向之间的 RMS 角误差。`target_normal_spread_rms_deg` 是机器人运动带来的模型法向变化幅度。若前者接近或超过后者，说明法向观测误差与用于标定的运动信号相当，应检查固定螺母是否移动、机械开度是否重复、接触点筛选和 Mesh3D 表面倾角的可信度，并独立验证外参。

若螺母另有实测基座位姿，将 4×4 的 `T_WO`（平移为米）写成 JSON，并传入 `--nut-pose /path/to/T_WO.json`。标定输出的初始跟踪位姿按原标定 TCP 参考位置和该物体位姿重新计算。

跟踪起始 TCP 默认读取采集脚本当前的 `ABS_TCP_BD`，读取过程只解析数值而不导入或运行采集脚本。也可通过 `--reference-tcp-pose X Y Z RX RY RZ` 显式指定（米、旋转向量弧度）。输出配置记录 `tracking_reference_tcp_pose` 与 `T_WF_tracking_reference`。若 TCP 参考改动而螺母未动，仅更新跟踪参考；物体位姿继续采用真实固定位置。

## 4. 标定后跟踪

输出配置中的 `left/right.T_GS` 在指尖模式下表示 `T_FS`，`initialization.method` 为 `fixed_nut_multiframe_sdf`。它可直接供已有跟踪器使用：

```bash
python -m xense_nut_pose.track live \
  --config xense_nut_pose/runs/multiframe_servo_calibration/config_fingertip.json \
  --output xense_nut_pose/runs/multiframe_servo_calibration/pose_live.jsonl \
  --plot
```

重复启动时，若 `pose_live.jsonl` 已存在，程序会保留原文件，自动写入 `pose_live_YYYYMMDD_HHMMSS.jsonl`；同一秒内重名则再加序号。终端启动信息 `Writing pose JSONL to:` 显示本次实际路径。每次启动产生独立的跟踪记录。

`--plot` 打开独立的实时曲线窗口，上排三幅显示平移 XYZ（mm），下排三幅显示固定轴 XYZ 欧拉角（度，即 roll/pitch/yaw）。每幅图独立缩放纵轴，便于观察小变化。旋转约定为 `R = Rz(yaw) @ Ry(pitch) @ Rx(roll)`。默认 `--plot-view initial`，以本次运行首个通过验收的位姿为零点，显示后续变化。平移差及相对旋转仍在配置的参考系 F（或 G）中表达。

程序采用现有验收规则：时间同步、接触点数量、优化收敛、网格范围、RMS 和 rank 检查通过后，`ok` 或 `partial` 均可建立本次基准。此前的拒绝帧不建立基准；后续拒绝帧不重置基准。首个有效帧的 `from_initial` 和 `delta` 均为零，随后 `delta` 仍表示相对上一有效帧的变化。重启 `track` 后重新建立基准。

| 曲线选项 | 显示内容 |
|---|---|
| `--plot-view absolute` | 当前 `T_FO` 的绝对平移及朝向 |
| `--plot-view initial` | 相对本次首个有效位姿的位移，以及 `R_current @ R_first.T` 的欧拉角，默认模式 |
| `--plot-view delta` | 相对上一有效位姿的位移，以及对应相对旋转的欧拉角 |
| `--plot-window-seconds 30` | 显示最近 30 秒的曲线，可修改 |
| `--plot-wrapped-euler` | 显示标准欧拉角范围；默认仅在曲线中连续展开 360° 分支，避免 ±180° 跳变 |

相对旋转的欧拉角由相对旋转矩阵计算。日志始终保留标准范围的欧拉角，曲线中的 360° 展开不改变日志。遇到欧拉角万向节锁时窗口会提示，此时欧拉角分解不唯一。

窗口同时显示状态、rank、SDF RMS 和最新六个数值。`partial` 以提示颜色显示；被拒绝的帧处曲线断开，不填零或沿用上一帧。绘图进程只读取本次实际输出日志，关闭图窗不会停止跟踪；Ctrl+C 停止跟踪后图窗可保留供查看，手动关闭即可。图窗需从有桌面显示的终端运行，当前 vla 环境可使用 Tk 后端。

也可单独查看某个正在增长或已保存的日志，路径填写终端报告的实际文件名：

```bash
python -m xense_nut_pose.live_plot /path/to/actual_pose_log.jsonl --view absolute
# 无桌面时，将已有日志导出成图片：
python -m xense_nut_pose.live_plot /path/to/actual_pose_log.jsonl --save curves.png
```

顶层 `translation_mm`、`euler_xyz_deg` 表示绝对位姿；`euler_convention="extrinsic_xyz"`，`euler_gimbal_lock` 表示欧拉角万向节锁。`delta` 和 `from_initial` 含对应的位移、旋转向量及欧拉角。`from_initial_reference="first_accepted_pose"` 标识本次比较方式，`baseline` 记录首个有效位姿、捕获时间和验收指标。左右 `sensor_poses` 使用同一个基准转换到各自传感器系。`from_config_initial` 另存相对配置求解初值的差异。

独立查看器读取旧日志时，`--view initial` 从该日志首个有效 `T_FO`/`T_GO` 重新计算相对变化；日志中的旧 `from_initial` 字段不被改写。读取带新基准标记的日志时，采用日志记录的基准，因此从中间帧截取的新日志片段仍可保留原基准。

配置中的 `T_GO_initial` 继续用作求解初始化，在指尖模式下表示 `T_FO_initial`。本次比较零点在第一个位姿通过验收后写入 `baseline`。使用当前配置时，开始跟踪应接近输出配置记录的参考抓取状态。当前 TCP X 为 0.0375 m、螺母未移动时，配置矩阵平移为 `[0.001,0,0.009] m`。如果从标定数据中某个倾斜姿态开始回放，需要先按该帧的实际 TCP 更新求解初值：
`T_FO_initial = inv(T_WG(first) @ T_GF) @ T_WO`。两侧标定外参保持不变。

多帧标定增加的是“安装参数的可观测性”。随后跟踪一个在两指之间自由移动的螺母时，平面接触下沿面的滑移仍可能缺少约束，需要看跟踪输出的 rank。

## 5. 离线自检

```bash
python -m xense_nut_pose.selftest_multiframe
python -m xense_nut_pose.selftest_collection
python -m xense_nut_pose.selftest_live_plot
python -m xense_nut_pose.selftest_baseline
```

自检使用厘米网格构造固定基准、非居中接触片、已知的左右安装变换和 40 帧机器人姿态。模拟每帧沿固定传感器网格方向与螺母侧面相交，检验安装参数恢复、留出帧、命令行输出以及纯平移数据的退化拒绝，同时检查单位转换、SDF 扩展保留原始数值，以及标定和跟踪加载相同范围。它不连接硬件。理想数据上的误差只验证计算链；实物数据拟合通过后仍需独立验证外参精度。
