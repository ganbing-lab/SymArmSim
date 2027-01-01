# Arm-Sim · 左臂 MuJoCo 仿真

## 选择入口

| 要做什么 | Windows 入口 | 需要旁边的 Arm 仓库 |
| --- | --- | --- |
| 看左腰机械臂抓放、切换双摄、导出仿真示教 | [Twin.cmd](Twin.cmd) | 否 |
| 拖动关节，检查基础机械臂与执行器 | [Run-MuJoCo.cmd](Run-MuJoCo.cmd) | 否 |
| 按 Arm 的训练时间网格回放 RAW v2 | [Replay-Arm.cmd](Replay-Arm.cmd) | 是 |

## 在桌面抓放积木

双击 **Twin.cmd**。首次启动可用 uv 准备 Python 3.13 和项目内的 `.venv`，需要可用的 OpenGL 图形环境。无需实机、摄像头或采集数据。按 **2** 看胸部广角、**3** 看腕部窄角、**7** 看夹爪与积木接触、**1** 回到全景。按 **M** 手动控制，**R** 重新演示。

```powershell
.\Twin.cmd run --output output/demo
```

在新目录中打开 `preview.mp4` 看全景和双摄，打开 `grasp.mp4` 看夹持特写和受力。两路独立录像各为 1920 × 1080。合成数据明确标记为仅供测试。再次运行请更换输出目录，或省略 `--output` 按时间生成目录。

详见[数字孪生使用说明](docs/digital_twin.md)，包括手动安装、相机装配和 STEP 导出、无视频批量仿真及闭环策略评估。桌面场景在内存中使用 `model/` 下的模型，不改写基础 MJCF。

## 回放 Arm 训练数据

双击 **Replay-Arm.cmd**，默认循环播放相邻项目 `../Arm-Core/dataset/raw/` 内通过验收的训练录制。窗口左上显示录制编号、模式、倍速、时间和样本进度。只读本地数据，不连接串口，不运行训练或模型推理，也不生成视频中的工具、盒子等场景物体。

| 按键 | 功能 |
| --- | --- |
| 空格 / R | 暂停或继续 / 回到本段开头 |
| P / N | 上一段 / 下一段 |
| M | 在同一时间点切换动作驱动与实测姿态，切回动作时从开头重新积分 |
| 1 / 2 / 3 | 0.5× / 1× / 2× |

- **ACTION**（默认）：用首条 `state` 初始化，按训练时间网格将每条绝对 `action` 作为 7 个位置执行器的目标，MuJoCo 以 2 ms 步长推进。由于惯量、控制增益和接触均是近似，仿真姿态可以偏离回读值。
- **STATE**：按网格逐条设置编码器回读 `state`，只做正向计算，不模拟跟踪误差。两种模式遇到训练缺行都保持上一条值至下一时间点，不将间断样本拼接成等间隔数据。速度仅影响观看速度。
- 在 `Arm-Sim-worktrees/<分支>` 布局下，回放入口会到 `../../Arm-Core` 查找转换器和数据。若没有 `Arm-Core` 目录，也兼容同位置的旧目录名 `Arm`。独立的 `Twin.cmd` 无需这项依赖。
- 数据由 `../Arm-Core/train/convert/align.py` 的 `training_rows()` 读取。需要相邻的 Arm 代码、v2 编码器录制、配置快照、质量报告、关节/指令及两路帧时间戳。沿用训练端候选筛选、完整性检查和下一拍动作匹配，不二次错移或求差。自定义 `--dataset` 仍需上述 Arm 代码。录制不满足资格则不列入；读取时发现损坏即报错，不补造数据。
- 仅在回放进程中按各段 `config.json` 计算执行臂逻辑角限位，同时设置关节和控制器范围。使用 `j1..j6,gripper` 的弧度值，J2 已在采集端反向、J6 已在几何中校零，均不重复转换。手动模式继续使用 MJCF 的演示范围。

```powershell
.\Replay-Arm.cmd --list
.\Replay-Arm.cmd --episode episode_20261220_002 --mode state --speed 0.5
.\Replay-Arm.cmd --headless
.\Replay-Arm.cmd --headless --mode state
.\.venv\Scripts\python.exe -B tools/test_replay.py
```

## 手动控制

双击 **Run-MuJoCo.cmd** 启动原生仿真。展开右侧 **Control**，拖动 `J1`～`J6` 与 `grip` 控制目标角度（弧度）。初始 `home` 为左臂 J1～J6 全零、夹爪张开 24°。`grip` 从 0（合拢）到约 1.047（张开 60°）；J6 旋转整个夹爪。不要把关节状态面板的瞬时位置当成控制目标。

- `model/arm.xml` 是原生 MJCF，依赖同目录 `meshes/`。固定基座，7 个铰链和位置执行器，时间步 2 ms，开启重力并为运动连杆提供理想重力补偿。显示与碰撞共用组 2 的 41 个简化凸包（1,800 个三角面），不加载详细外观网格。地面与非相邻连杆参与接触；相邻构件在轴承处的凸包有重叠，已排除相邻对（含两爪）。夹爪合拢靠角度控制，不是通过两爪接触标定。
- `sim_defaults.json` 中的 `mass_kg` 决定连杆总质量。可选的 `mesh_weights` 按碰撞 STL 的数字后缀从 0 开始排列，每个凸包对应一个正的有限数。当前用克数作权重，生成时按权重占比分配连杆总质量。省略某个连杆的数组时，该连杆按凸包体积占比分配。MuJoCo 从第 2 组凸包计算质心和惯量。
- 整臂估算 1.600 kg，其中固定基座 0.210 kg、运动部分 1.390 kg。已计入 7 个 ST3215（各 55 g）、金属法兰及约 150 g 紧固件，未计摄像头、外接线材和背负装置。PETG 普通件按 3 层墙、20% 填充，行星减速机构按 4 层墙、40% 填充。碳管外径 26 mm、内径 23 mm，长 160 和 140 mm。四组套筒按实物 60 mm 估重，碰撞几何仍为 40 mm。
- 所有质量尚未实称。凸包按均匀实心体近似，空心管、套筒长度差和包络重叠会影响惯量精度。修改配置后运行 `python tools/make_mjcf.py` 重新生成模型。`python simulate.py --check` 校验当前整臂、运动部分、各连杆和七个舵机的质量，并检查质心和主惯量。更换硬件时需同步更新自检基准。
- 增益和等效转子惯量为估算值。前六轴 ±π 仅为演示范围，不是实机限位。未校准力矩限制、传动和延迟，不能用于实机负载或抓力判断。
- 环境为项目内 `.venv`，独立于 CAD 工具环境。换电脑时用 Python 3.13 执行 `python -m venv .venv`，再运行 `.\.venv\Scripts\python.exe -m pip install -r requirements-sim.txt`。

```powershell
# 修改 sim_defaults.json 或重新生成 arm.urdf 后执行
.\.venv\Scripts\python.exe tools/make_mjcf.py
.\.venv\Scripts\python.exe simulate.py --check
.\.venv\Scripts\python.exe simulate.py
```

自检会保持初始姿态，逐轴测试 ±8° 和两个夹爪端点，共 22,000 步；它不代表完整行程或实物验证。

## 离线几何预览

双击 **Arm-Sim.html** 默认显示与 MuJoCo 一致的简化包络，可切换「外观 / 简化包络」与「整臂 / 夹爪特写」。拖动旋转，滚轮缩放，Shift + 拖动平移。J6 转动整个夹爪，开合滑块只转活动爪。恢复标定零位时 J1～J6 全零，夹爪打开 24°。

## 模型和边界

- `model/arm_simplified.step`：给 SolidWorks 等 CAD 检查的静态毫米模型。8 个分组、41 个低面数凸实体，夹爪以预览角度展开。不是带配合的原生 SLDASM，也不是可直接加工的零件。各包络可互相重叠，不应据此计算质量、惯量、精确间隙或判断装配干涉。
- `model/arm.urdf` 与 `model/meshes/`：一起使用。8 个刚体，J1–J6 + grip。几何、位移用米，角度用弧度。保留结构件、碳管和打印爪外形；每个臂上舵机用壳体局部包围盒，舵盘简化为凸体，不模拟齿轮、花键、内部电机、轴承或紧固件。外观 55,260 个三角面，碰撞近似 1,800 个三角面。碰撞为分件凸近似，可能填平凹槽或略小于实物。
- `model/jaw_fixed_mm.stl`、`model/jaw_moving_mm.stl`：从用户给出的 `BambuLabA1mini_Follower_SO101.stl` 按连通域提取的两件，毫米，去除排版偏移。固定爪 12,056 面，活动爪 10,878 面；活动爪已撤销打印平面内的偏转并平移至估计轴心。单件 STL 不是装配位置，装配以 URDF 为准。
- **URDF 和 HTML 只做运动学预览**。这两份文件未设定质量、惯量、传动比、阻尼、负载或实际限位。前六轴 `continuous` 表示尚未录入限位，不代表实物可无限转动。grip 的速度和力矩字段为格式占位，不要把预览值用于真机。

## 装配依据

`source/sw.json` 和 `source/sw.npz` 来自 2026-12-20 10:20:34 保存的 `主体.SLDASM` 默认配置，SolidWorks COM 只读提取。`Link0` 固定，保留 `Link1` 至 `Link5`。跳过占位 `Link6` 的全部实体，**仅借用其与 Link5 的同心配合定义腕部轴线**。J1 到 J6 对应同心 7、8、3、4、5、6；同心 1、2 有根装配引用，不作为关节。

**左臂安装**：机器人 +X 向前、+Y 向左、+Z 向上。坐标原点是 SW 中 J2 参考点到 J1 轴的投影 (-20.5, 40, -53.11258) mm；相对原点的 SW 位移 (X, Y, Z) 转为 (Y, -Z, -X)。这是整体刚性旋转，没有镜像零件。J1 正向按当前用户校正取反（模型轴为 −Z）；J5、J6 也按用户校正取反，J2～J4 保留配合轴正向。肩部向左伸，前臂朝前。URDF、STEP 和离线预览以肩部为原点，MuJoCo 中 `sim_defaults.json` 的 `Link0.shoulder_height_m` 暂设肩高 0.80 m，并非实测值。

**J6 校零**：新 0° 对应调整前的 −90°，即旧角度 = 新角度 − 90°。偏置在导出时直接旋转两片爪、舵机包络和开合轴，控制器和初始关节角均为 0，无需再次减去 90°。

**运动方向校正**：J1、J5、J6 的轴向已取反（J1 绕竖直轴的模型正轴为 −Z）。Arm 训练数据中的逻辑角度和零位不变，回放不重复取反；只有模型的正向运动方向改变。

`source/jaws.npz` 保存原始排版中的两片爪。整盘 STL 不能确定腕部转接件和舵机装配关系。`gripper.json` 中的安装角已按用户指定校零，其余为可调的初始假设：

| 参数 | 含义 |
|---|---|
| wrist_standoff_mm | 从同心 6 的父侧参考点沿输出轴到固定爪后端的距离，暂设 7.5 mm，未补画转接件 |
| clocking_deg | 相对腕部舵机壳参考方向 −90°，用于 J6 校零 |
| servo_pivot_mm | 活动爪轴心在固定爪打印坐标中的点，以固定爪包围盒最小点为原点 |
| closed_pitch_deg | 装配时翻转活动爪后再绕固定爪局部 Y 轴的合拢角，暂设 17° |
| preview_open_deg / preview_travel_deg | 预览初始开度与显示行程，默认 24° / 60° |

夹爪舵机为示意占位体，不是实测外壳。完整长方体在部分角度与叉臂相交，现采用收窄并切角的占位体，不代表真实舵机已验证可装入。`verify.py` 对两片爪的外观网格及该占位体做离散三角面相交检查。默认 0° 到 60° 每度取样，合拢时爪尖沿夹持方向的投影间距约 0.42 mm。不是实测值、连续碰撞证明或全臂自碰撞检查。

## 重新生成

当前机器使用 Python 3.13、NumPy、SciPy；STEP 另需 `cadquery-ocp-novtk`，本机已装到 `.deps`。仅读取现有快照无需启动 SolidWorks。修改 `gripper.json` 后在项目目录运行：

```powershell
python tools/build.py
python tools/pack.py
python tools/step.py
python tools/verify.py
node tools/test_view.cjs
.\.venv\Scripts\python.exe tools/make_mjcf.py
.\.venv\Scripts\python.exe simulate.py --check
```

其中 `step.py` 导出并回读检查所有实体；Node.js 只用于查看器自检。只改查看器时编辑 `tools/viewer.html`，然后运行 `pack.py`。若需在新环境导出 STEP：`python -m pip install --target .deps cadquery-ocp-novtk==8.0.1.1.0`。

仅在源文件更新后才需要刷新快照（下列命令会替换 `source` 下对应数据）。第一条要求已安装 pywin32，在同一 Windows 桌面会话激活并保存指定的完整解析装配；第二条只适配这份排版及尺寸：

```powershell
python tools/capture_sw.py '路径/主体.SLDASM'
python tools/split_plate.py '路径\BambuLabA1mini_Follower_SO101.stl'
```
