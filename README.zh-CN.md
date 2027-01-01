<div align="center">

# ai-robot-kit（WDH1 轮式人形家庭机器人全栈套件）

**一体化开源家庭机器人工程：Python/C++ 软件栈 + MuJoCo 仿真 + 固件 + Blender CAD + URDF + GLB + BOM 清单**  
汇总原 `robot-system`（v1.3.1）· `robot-blender` · `robot-body` 三个子工程

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-10b981?style=flat-square" alt="License MIT" /></a>
  <img src="https://img.shields.io/badge/Model-Blender%20%2B%20URDF%20%2B%20GLB-EA7600?style=flat-square&logo=blender&logoColor=white" alt="Blender" />
  <img src="https://img.shields.io/badge/Stack-Python%203.10%2B%20%7C%20C%2B%2B%20%7C%20uv-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Sim-MuJoCo-00599C?style=flat-square" alt="MuJoCo" />
  <img src="https://img.shields.io/badge/Deploy-Docker%20%7C%20systemd-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker" />
</p>

<p>
  <a href="README.md">English</a> ·
  <a href="#系统架构">系统架构</a> ·
  <a href="#软件栈robot-system">软件栈</a> ·
  <a href="#硬件与配件-bom-亮点">硬件与 BOM</a> ·
  <a href="#快速开始">快速开始</a>
</p>

<table align="center">
  <tr>
    <td align="center"><img src="robot-blender/WDH1_render.png" width="420" alt="WDH1 轮式人形机器人渲染图" /></td>
    <td align="center"><img src="robot-blender/WDH1_view_section.png" width="420" alt="WDH1 内部剖面图" /></td>
  </tr>
  <tr>
    <td align="center"><sub><b>WDH1 轮式人形机器人</b><br/>半透明外壳展示关节模组、悬挂与电控布局</sub></td>
    <td align="center"><sub><b>内部剖面结构</b><br/>线束走向、电池仓、升降导轨与减震弹簧</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="robot-blender/WDH1_view_front.png" width="420" alt="WDH1 正视图" /></td>
    <td align="center"><img src="robot-blender/WDH1_view_side.png" width="420" alt="WDH1 侧视图" /></td>
  </tr>
  <tr>
    <td align="center"><sub><b>正交前视图</b><br/>对称双臂、胸屏与激光雷达底盘</sub></td>
    <td align="center"><sub><b>正交侧视图</b><br/>整机高度比例、臂展包络与轮距布局</sub></td>
  </tr>
</table>

</div>

---

## 项目总览

**ai-robot-kit** 将 **WDH1 低成本轮式移动操作人形机器人** 的软件栈、仿真、固件、机械建模、URDF 运动学模型与配件 BOM 收敛到同一个干净仓库中：

| 目录 | 体量 | 说明 |
| --- | :-: | --- |
| **`robot-system/`** | 33M | 全栈机器人 Monorepo（`embodied-robot` v1.3.1）：12 个 Python 包（`uv` workspace）+ C++ `emb_runtime`（CMake）、10 个 Demo、`base_mcu` 固件、契约、Dockerfile 与 systemd 部署 |
| **`robot-blender/`** | 61M | WDH1 参数化 Blender 建模（`build_robot.py`、`WDH1_wheeled_humanoid.blend`）、`WDH1.glb`（22M）、`urdf/WDH1.urdf` + `meshes/`、5 张正交/剖面渲染图与 `WDH1_accessories_BOM.csv` |
| **`robot-body/`** | 13M | 机器人本体 `blender/` 与 `deliverables/`（`WDH-1.blend`、`spec.json`、`urdf/`、`exports/`、`renders/`） |

---

## 系统架构

```mermaid
flowchart TB
  Apps["emb_apps（家庭与服务应用）"] --> Task["emb_task（任务编排）"]
  Task --> Skills["emb_skills（操作与导航技能）"]
  Task --> Map["emb_mapping（语义地图与 SLAM）"]
  Skills --> Policies["emb_policies（策略与通用模型接口）"]
  Skills --> Safety["emb_safety（安全包络与急停）"]
  Policies --> Inf["emb_inference（推理服务）"]
  Safety --> HAL["emb_hal（硬件与 MuJoCo 抽象）"]
  HAL --> RT["emb_runtime（C++ / CMake）与 emb_ros"]
  RT --> MCU["firmware/base_mcu 与 WDH1 硬件"]
  Core["emb_core（数学 / 坐标 / IK）"] -.-> Skills
  Data["emb_data & emb_eval"] -.-> Policies
```

分层依赖规则和第三方隔离通过 `python3 tools/check_layers.py` 自动检查；接口契约位于 `robot-system/contracts/` 与 `robot-system/protos/`，并配有黄金用例回归（`make golden-check`）。

---

## 软件栈（`robot-system/`）

### 工作区包清单（`packages/`）

| 包名 | 职责 |
| --- | --- |
| `emb_core` | 数学工具、坐标系、运动学与逆运动学（IK） |
| `emb_hal` | 硬件抽象层（`--extra mujoco` 仿真 / `--extra robot` 真机） |
| `emb_runtime` | C++ 实时运行时包（CMake 独立构建） |
| `emb_safety` | 安全包络检查、碰撞/速度保护与故障处理 |
| `emb_mapping` | 语义建图与 SLAM 评测工具 |
| `emb_task` | 高层任务规划与编排 |
| `emb_skills` | 可复用的操作与移动导航技能 |
| `emb_policies` | 策略接口与通用策略适配 |
| `emb_inference` | 本地/远程模型推理运行时 |
| `emb_data` | 数据集采集、Schema 与回放工具 |
| `emb_eval` | 自动化仿真与回归评测套件 |
| `emb_ros` | ROS 桥接包 |
| `emb_apps` | 面向场景的应用层 |

### 可运行示例（`robot-system/demos/`）

| 脚本 | 说明 |
| --- | --- |
| `demo_core_ik.py` | 逆运动学（IK）求解演示 |
| `demo_kinematic_pick_place.py` | 运动学抓取与放置流程 |
| `demo_planner.py` | 运动/任务规划演示 |
| `demo_safety.py` | 安全保护与急停验证 |
| `demo_semantic_map.py` | 语义地图构建 |
| `demo_slam_eval.py` | SLAM 精度评测 |
| `demo_generalist.py` | 通用策略执行循环 |
| `demo_mujoco_living_room.py` | 无头 MuJoCo 客厅仿真 |
| `demo_mujoco_viewer.py` | 交互式 MuJoCo 3D 查看器 |
| `demo_humanoid_living_room.py` | WDH1 客厅完整场景演示 |

### 固件、Docker 与部署

- **底盘固件**：`robot-system/firmware/base_mcu/`
- **Docker 镜像**：`robot-system/docker/`（`dev.Dockerfile`、`inference.Dockerfile`、`train.Dockerfile`）
- **主机部署**：`robot-system/deploy/`（`install_robot.sh`、`gen_certs.sh`、`systemd/`、`emb-robot.env.example`）

---

## 硬件与配件 BOM 亮点

`robot-blender/WDH1_accessories_BOM.csv` 记录了 **18 项** 配套外设物料（涵盖自动充电、末端执行器、遥操作、快换工具与无线急停）：

| 配件 | 规格与材质 | 数量 | 参考质量 (g) |
| --- | --- | :-: | :-: |
| 自动充电桩机柜 | 48 V / 30 A 钣金机柜，PC/ABS 外壳，铍铜镀金浮动触点 | 1 | 2,106 |
| 电动平行夹爪 | 行程 0–80 mm / 夹持力 140 N，6061-T6 CNC，ISO 9409-1-50-4-M6 法兰 | 1 | 801 |
| 真空吸盘末端 | −80 kPa 电动真空发生器 + 4× φ28 硅胶波纹吸盘 | 1 | 246 |
| 遥操作主手臂 | 双 7 自由度力反馈主手臂（同构缩比 1:1.6） | 2 | 4,038 |
| 工具架与快换托座 | 30×30 铝型材工具架 + 2× ISO 9409 工具托座 | 1 | 19,254 |
| 无线急停遥控器 | 2.4 GHz PL d 急停 + 三段使能键 | 1 | 219 |

---

## 快速开始

### 1. 环境初始化与校验（`robot-system/`）

```bash
cd robot-system

# 最小检查（只需系统 Python + numpy + PyYAML，无需 dev 工具）
make check-stdlib

# 完整开发环境（需要 uv）
make setup
make check         # fmt-check + lint + type + layers + golden-check + pytest
```

### 2. 可选 MuJoCo 仿真 / 真机依赖

```bash
uv sync --all-packages --extra mujoco   # MuJoCo 仿真
uv sync --all-packages --extra robot    # 真机 HAL 依赖
```

### 3. 构建 C++ 运行时（`emb_runtime`）

```bash
make cpp-configure
make cpp-build
make cpp-test
```

### 4. 查看 3D 模型

- **浏览器 / 游戏引擎**：导入 `robot-blender/WDH1.glb`
- **ROS / MuJoCo / Isaac**：加载 `robot-blender/urdf/WDH1.urdf`
- **Blender**：打开 `robot-blender/WDH1_wheeled_humanoid.blend`，或运行 `robot-blender/build_robot.py` 重新生成

---

## 开源协议

[MIT License](LICENSE)
