# 用双 Xense 的 Mesh3D 跟踪 M20 螺母

已确认初始 TCP 和螺母摆放条件、希望先在两指共同夹持中心 F 中验证时，使用 [指尖坐标系验证指南](README_fingertip.md)。当前工位采用 servo_control 的参考位置，增强采集入口为 `python -m xense_nut_pose.collect`。

螺母可固定、首帧接触斑难以居中时，使用 [固定螺母多帧安装标定](README_multiframe.md)，利用同步 TCP 和多种接触姿态估计左右 T_FS。

从项目根目录运行下列命令。第一次上机建议先完成「启动节点」「检查网格」「录制」三步，原始网格可以留到标定完成后回放。要输出有物理意义的位姿，需要两侧的网格尺度、安装位姿和抓取初始位姿。

## 1. 环境和离线自检

```bash
cd /home/mel/ybzhou/tactile-servo-control
conda activate vla
python -m xense_nut_pose.selftest
```

本机使用已有的 Python 3.10 `vla` 环境验证。估计器需要 NumPy 和 SciPy。节点和录制器还复用项目原有的 Xense SDK、LeRobot、ZMQ、RealSense 和 UR 依赖。自检用随包的 `nut_sdf.npz` 合成两个网格，覆盖六角棱边和端面倒角，施加已知平移 `[1, -0.6, 0.8] mm`，通过离线回放检查位姿、无接触和时间差过大的处理。自检不需要硬件。

## 2. 启动机器人、相机和 Xense（终端 A）

```bash
cd /home/mel/ybzhou/tactile-servo-control
conda activate vla
python -m xense_nut_pose.nodes \
  --robot ur --gripper rg2-io --camera-width 424 --camera-height 240 --camera-fps 15 \
  --tactile-source xense \
  --xense-left-serial OG001783 --xense-right-serial OG001782
```

这个入口调用项目原有的硬件启动器，使用相同的参数、服务端口和异步采集机制。用它代替原来的 `python launch_nodes.py ...`。同一套硬件只运行一个启动器。每侧在原来的 SDK 查询里同时取得 `Mesh3D` 和 `Mesh3DInit`，经原有触觉服务发布。左、右端口默认分别为 5100、5101。

Mesh 节点默认选择 `rg2-io`，实现参照 hil-tac-ur5 项目中的 `RG2ToolIO`。控制器和接线需采用同一 RG2 Teach Mode 约定，TO0 高为闭合、低为打开，闭合前先将 TO1 置高以选择参考实现约定的 5 N 档。此模式使用固定力档，采集程序传入的 force 数值不参与档位选择。开合后约 2.2 秒报告 `gripper_busy=True`，期间机械臂运动命令等待；servo_control 的 L 自动流程也等待该状态结束后再进入原来的 0.5 秒采样等待。输出回读确认的是电平，实际机械开度仍需验证。`--gripper rg2` 可选择原 17 位宽度/力编码驱动，`--gripper 90d` 选择已有 90D 驱动。

## 3. 检查两个传感器的网格（终端 B）

先让两侧凝胶空载，在新终端执行：

```bash
cd /home/mel/ybzhou/tactile-servo-control
conda activate vla
mkdir -p xense_nut_pose/runs
python -m xense_nut_pose.track inspect \
  --snapshot xense_nut_pose/runs/unloaded.npz
```

输出包含每侧序列号、捕获时间、网格形状和初始网格 XYZ 跨度（SDK 原生单位）。快照保存 `left`、`right`、`left_rest`、`right_rest` 及序列号。连续采集不同快照时使用不同名称。在空载与已知位置/压入量的条件下各存一份，用来核对单位、轴向、基准网格和接触阈值。

```bash
python - <<'PY'
import numpy as np
with np.load("xense_nut_pose/runs/unloaded.npz") as f:
    print(f["left_serial"], f["left"].shape)
    print("左侧第 17 行、第 9 列的 SDK XYZ", f["left"][17, 9])
    d = f["left"] - f["left_rest"]
    print("空载节点位移模长的中位数", np.nanmedian(np.linalg.norm(d, axis=-1)))
PY
```

`Mesh3D` 是当前帧网格，`Mesh3DInit` 是初始网格，均为 `35 × 20 × 3`。本设备已确认网格坐标单位为**厘米**，配置使用 `mesh_unit_m: 0.01`，将当前和初始网格同时乘以 0.01 后得到米。网格原生值为 1 表示 1 cm，即 10 mm。可用已知间距和压入量再次检查三轴尺度。

SDK 文档中的 `Depth` 单位为毫米。安装变换和 SDF 用米，`contact_threshold_mm`、`delta.translation_mm` 和 CAD 锚点 `point_O_mm` 用毫米。[Xense SDK 接口说明](https://xensesdk-cn.readthedocs.io/zh-cn/latest/XenseSDK/usr/API/selectSensorInfo.html)

## 4. 录制 LeRobot 数据和逐帧网格（终端 B）

```bash
cd /home/mel/ybzhou/tactile-servo-control
conda activate vla
python -m xense_nut_pose.collect \
  --task "Insert the nut into the bolt." --num-episodes 20 \
  --root xense_nut_pose/runs/nut_mesh_20 \
  --no-preview --no-force-safety --collect-tactile \
  --force-serial-port /dev/ttyUSB0 \
  --force-serial-timeout-s 0.1 --force-serial-retries 5
```

此命令沿用原采集器的遥操作、按键、力传感器和 episode 保存流程。上面的 `--no-force-safety` 沿用给定采集命令，关闭原采集器的外部力反馈安全修正。估计器只读取触觉数据。首次试验使用新的 `--root`，方便核对文件。录制要求 `--collect-tactile` 和默认开启的 `--tactile-time-sync`。

例如第 0 段保存后，目录中会有：

```text
xense_nut_pose/runs/nut_mesh_20/
  data/chunk-000/episode_000000.parquet
  meta/joint_tactile_timing/episode_000000.json
  meta/xense_mesh/episode_000000.npz
```

NPZ 的第 0 维是帧号。`left/right` 和 `left_rest/right_rest` 分别保存与该条 LeRobot 记录完全相同捕获时刻的当前网格、初始网格，形状均为 `(N,35,20,3)`。还保存了左右序列号、`frame_index`、左右 `capture_timestamp`（秒）、关节反馈的 `reference_timestamp`、与关节同包的 `tcp_pose` 及 `gripper_position`。当前 UR 驱动返回的夹爪值是命令缓存。每次丢弃或重新开始 episode 时，待保存的网格随原采集缓冲区一起重置。正常保存时先暂存网格，再提交 LeRobot episode，最后发布对应的 NPZ。如果磁盘写入中断，`.pending` 文件可保留用于人工核对同编号 Parquet 的帧数和时间文件后恢复。

## 5. 生成实际标定配置

```bash
cp -n xense_nut_pose/config.example.json xense_nut_pose/config.json
```

将 `config.json` 中的 `null` 替换为实测值。记号 `T_AB` 将 B 中的列向量坐标变换到 A。G 为夹爪/TCP，S 为该侧 SDK 网格坐标系，O 为螺母 SDF 坐标系。所有矩阵最后一行都是 `[0,0,0,1]`，平移单位为米。

| 配置项 | 如何填写 |
|---|---|
| `left/right.mesh_unit_m` | 每侧网格原生数值到米的比例。本设备网格为厘米，模板已填 `0.01`。 |
| `left/right.T_GS` | 在实际抓取开度下，左、右传感器各自到夹爪的安装刚体变换。它们的朝向通常不同。 |
| `T_GO_initial` | 抓取开始时螺母到夹爪的位姿。可从工装已知位置、外部相机或标定点获得。两个平行侧面不能唯一初始化六自由度位姿。 |
| `contact_threshold_mm` | 初始建议值 0.1 mm。用空载噪声和已知压入量调节。 |
| `min_points_per_side` | 每侧最低有效接触节点数，默认 6。 |
| `max_pair_skew_ms` | 左右实际捕获时间差上限，默认 20 ms。与原采集器「每侧相对关节反馈」的时间窗是两个指标。 |
| `max_rms_mm`、`rank_ratio` | 默认 1 mm 和 0.01。用于筛选拟合残差和判断约束强弱，需用实测运动验证。 |

**拟合安装变换。** 用工装或探针测至少三对不共线的同名点（推荐分散在接触面上并留独立验证点）。CSV 每行依次为 `sx,sy,sz,gx,gy,gz`，无表头。前三列为 SDK 坐标，后三列为同一点在夹爪系的坐标，单位为米。示例如下，`--unit-m` 应替换为实际尺度：

```bash
python -m xense_nut_pose.fit_calibration left_pairs.csv --unit-m 0.01
python -m xense_nut_pose.fit_calibration right_pairs.csv --unit-m 0.01
```

将输出矩阵分别填入左右 `T_GS`。先检查拟合 RMS，再用未参与拟合的点验证。若设备实际输出的 XYZ 带镜像或三轴尺度不同，需要先校正网格坐标。此脚本只拟合刚体旋转和平移。

### 实操：用固定探针采集左右安装标定点

**先确定固定点在机器人基座中的 XYZ。** 可在末端刚性部位固定一根临时测量指针，采用多姿态共点法。机器人 TCP 设置保持一致。让移动指针尖从不同姿态对准台面上同一个固定尖端，静止后每个姿态采一行。至少 4 次，推荐 6–10 次，绕至少两条不同轴倾斜。使用新 CSV。

```bash
cd /home/mel/ybzhou/tactile-servo-control
mkdir -p xense_nut_pose/runs/calib
C=xense_nut_pose/runs/calib
python -m xense_nut_pose.locate_tip capture "$C/probe_poses.csv"
# 每次重新对准并静止后，再运行上一条命令。额外留出两个姿态，各运行一次：
python -m xense_nut_pose.locate_tip capture "$C/probe_check.csv"
python -m xense_nut_pose.locate_tip solve "$C/probe_poses.csv" --check "$C/probe_check.csv"
```

将输出的 `--tip-base-m X Y Z` 用于后面的采点命令。该工具只读取 TCP。完成后可以移除移动指针，基座和台面的固定点保持原位。训练与留出点误差用于检查对准的一致性，无法发现所有系统偏差。接触位置随球面法向改变的球头不能直接复用单一表面点。

固定夹爪到实际抓取开度。在机器人基座系 W 中独立测得一个小圆头探针的**接触点**坐标（米）。如只掌握球心坐标，先按半径和接触方向换算到球面接触点。也可用与夹爪刚性连接的标定工装，直接测得接触点在 G 中的位置。仅知道机器人 TCP 位姿不足以确定探针位置。

1. 按第 2 节启动节点。以下命令均在项目根目录执行。在 Bash 中用 `read -r -a probe` 输入探针的基座 XYZ，三个实测米值用空格隔开。固定探针时各次复用同一坐标。
2. 让探针在左凝胶的一个位置形成局部可辨别的轻微接触，直到抓取开度和机器人位姿稳定。保持静止至采样命令返回，保存该次网格、TCP 以及换算后的接触点。

```bash
mkdir -p xense_nut_pose/runs/calib
cd /home/mel/ybzhou/tactile-servo-control
C=xense_nut_pose/runs/calib
read -r -a probe
python -m xense_nut_pose.capture_landmark capture "$C/L01.npz" \
  --side left --tip-base-m "${probe[@]}"
```

已有 G 系下的接触点时，把 `--tip-base-m` 换成 `--tip-gripper-m` 并传入该次实测的三个数。基座模式在抓到网格后紧接着读取实际 TCP，使用静止姿态换算，不能在运动中使用。

3. 输出的最大位移节点只是定位提示。检查形变图，核实与探针接触的位置。下例的横坐标是列、纵坐标是行。若接触跨多个节点，选能复现的中心或重新采集更清晰的接触；半径、网格间距及节点间偏差都会贡献定位误差。

```bash
python - <<'PY'
import numpy as np
import matplotlib.pyplot as plt
s = np.load("xense_nut_pose/runs/calib/L01.npz")
plt.imshow(np.linalg.norm(s["mesh"] - s["rest"], axis=2))
plt.xlabel("column"); plt.ylabel("row"); plt.colorbar(); plt.show()
PY
read -r row col
python -m xense_nut_pose.capture_landmark add "$C/L01.npz" \
  --node "$row" "$col" --csv "$C/left_pairs.csv"
```

4. 改变相对位置，依次记录 L02、L03……，每份快照只添加一次。建议每侧采 6–10 个拟合点，覆盖中心、四角和不同方向；另留几个接触点写入独立的 `left_check.csv`。右侧用 `--side right` 和 R01 等命名，另写 `right_pairs.csv` 与 `right_check.csv`。左右分别运行上面的 `fit_calibration`。每次重复整套标定请使用新 CSV，`add` 会向已有文件追加。

5. 将实测尺度和拟合矩阵写入配置后，对留出点检查误差。下面以左侧为例。

```python
import json
import numpy as np
cfg = json.load(open("xense_nut_pose/config.json"))["left"]
p = np.loadtxt("xense_nut_pose/runs/calib/left_check.csv", delimiter=",", ndmin=2)
T = np.asarray(cfg["T_GS"])
pred = (p[:, :3] * cfg["mesh_unit_m"]) @ T[:3, :3].T + T[:3, 3]
print("留出点误差 (mm)", np.linalg.norm(pred - p[:, 3:], axis=1) * 1000)
```

**核对螺母原点。** 随包的网格由 `M20_ISO4032_nut_approx.obj` 生成，对边 30 mm，高 18 mm。O 原点在底面轴心，+Z 指向顶面，SDF 体素边长 0.5 mm。如果已知螺母与 TCP 在基座系的位姿，用 `T_GO_initial = np.linalg.solve(T_WG, T_WO)`。若视觉估计给的是同轴几何中心位姿，先沿螺母局部负 Z 移 9 mm 再填写。也可用上述配对点工具把螺母模型坐标拟合到夹爪坐标系。初始位姿必须足够接近当前抓取，避免六角对称造成的错误匹配。

**适用开度。** 此版使用固定的左右外参。用实物量块在目标夹持开度校验，两侧接触面间距应与量块厚度一致。打开、重抓或改变开度后，应使用对应开度的标定和抓取初值重新开始跟踪。

## 6. 运行位姿估计

**现场实时看结果。** 保持终端 A 运行。可与采集程序同时启动下列命令。估计器从两个 ZMQ 缓存按捕获时间选择一对新样本；实时输出有自己的采样节奏。对齐到 LeRobot 帧号的结果用下面的离线回放生成。

```bash
cd /home/mel/ybzhou/tactile-servo-control
conda activate vla
python -m xense_nut_pose.track live \
  --config xense_nut_pose/config.json \
  --output xense_nut_pose/runs/live_pose.jsonl \
  --plot
```

`--plot` 独立显示平移 XYZ（mm）和固定轴 XYZ 欧拉角（度）的实时曲线。默认 `--plot-view initial`，显示相对本次首个通过验收的位姿的变化；`--plot-view absolute` 显示绝对位姿，`--plot-view delta` 显示相对上一有效位姿的变化。窗口显示 rank、RMS 和有效状态，拒绝帧处断线。其他参数及独立日志查看方式见 [实时曲线说明](README_multiframe.md#4-标定后跟踪)。

**离线估计一段已录制数据。** 无需连接机器人。每次回放从配置里的抓取初值重新开始，每行对应一个原采集帧号。输出路径使用新文件名。

```bash
python -m xense_nut_pose.track replay \
  xense_nut_pose/runs/nut_mesh_20/meta/xense_mesh/episode_000000.npz \
  --config xense_nut_pose/config.json \
  --output xense_nut_pose/runs/pose_000000.jsonl
```

如需替换工件，在 `live` 或 `replay` 后加 `--sdf /path/to/model.npz`。文件含 `sdf[Nx,Ny,Nz]`（米，实体内负、外部正）和 `tf[4,4]`（正对角网格间距及起点，米）。更换模型时应同步更新初始物体系定义。

## 7. 读取输出并验证

1. 每侧从 `Mesh3DInit` 的行、列切向量叉积估计单位法向。计算当前网格与初始网格的位移在局部法向上的投影，以绝对值超过阈值的节点作为接触候选。采用当前节点的 XYZ，并通过 `T_GS` 变换到 G。此方法假设网格对应实际接触表面或其已标定近似。凝胶层偏移、侧向形变和邻近非接触节点仍可能引入误差。
2. 用上一有效位姿初始化，将左右接触点变换至 O 并查询三线性插值的 SDF。使用 SciPy 非线性最小二乘、双侧平衡权重、Huber 损失和轻微的帧间运动先验，求局部六自由度位姿。
3. 用测量残差雅可比的相对奇异值估计可观测方向数。转角用 15 mm 特征长度与位移统一尺度。两侧都压平面时，切向滑移可能几乎不可观测。先验可以稳定输出，但无法补回缺失的测量。

| JSONL 字段 | 含义 |
|---|---|
| `T_GO` | 4×4 螺母到夹爪位姿，平移为米。 |
| `translation_mm`、`euler_xyz_deg` | 当前位姿的平移和固定轴 XYZ 欧拉角（度）；指尖模式的参考系为 F。 |
| `delta.translation_mm`、`delta.rotvec_deg` | 相对上一**接受**位姿的底面轴心位移和旋转向量，在配置参考系中表达。首个有效帧为零。旋转向量的长度为转角。 |
| `delta.euler_xyz_deg`、`from_initial.euler_xyz_deg` | 对应相对旋转矩阵的固定轴 XYZ 欧拉角，并非绝对欧拉角逐项相减。 |
| `from_initial` | 相对本次首个通过验收的位姿的累计变化。首个有效帧为零。 |
| `baseline`、`from_initial_reference` | 本次首个有效位姿及时间、验收指标；比较方式为 `first_accepted_pose`。 |
| `from_config_initial` | 相对配置 `T_GO_initial` 求解初值的差异。 |
| `rank`、`relative_singular_values`、`rms_mm` | 可观测方向数、测量雅可比的归一化奇异值及点到 SDF 的未加权 RMS。 |
| `status` | `ok` 表示此次局部拟合通过筛选且六个方向有响应；`partial` 表示只约束了部分方向（仍更新局部估计）。其他状态的 `T_GO` 为 null，上一有效位姿保留。 |

`insufficient_contact` 时先核实左右序列号、空载基准、单位、法向位移和阈值。`initial_outside_grid` 时核对矩阵方向、平移单位、螺母原点和安装开度。`pair_skew` 表示两侧捕获时间差超限。`poor_fit` 或 `fit_failed` 表示这帧优化未通过。若失去接触后螺母已换抓，使用新初值重新启动。验证实物时，用已知的平移和倾角分别检查轴向、误差和 `rank`；低残差本身无法证明沿平面的滑动量准确。
