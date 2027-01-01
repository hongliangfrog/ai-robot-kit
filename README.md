<div align="center">

# ai-robot-kit (WDH1 Wheeled Humanoid)

**A unified open-source full-stack home robot kit: Python/C++ robotics stack, MuJoCo simulation, firmware, Blender CAD, URDF, GLB & BOM**  
Consolidating `robot-system` (v1.3.1) · `robot-blender` · `robot-body` into one engineering repository

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-10b981?style=flat-square" alt="License MIT" /></a>
  <img src="https://img.shields.io/badge/Model-Blender%20%2B%20URDF%20%2B%20GLB-EA7600?style=flat-square&logo=blender&logoColor=white" alt="Blender" />
  <img src="https://img.shields.io/badge/Stack-Python%203.10%2B%20%7C%20C%2B%2B%20%7C%20uv-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Sim-MuJoCo-00599C?style=flat-square" alt="MuJoCo" />
  <img src="https://img.shields.io/badge/Deploy-Docker%20%7C%20systemd-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker" />
</p>

<p>
  <a href="README.zh-CN.md">中文说明</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#software-stack-robot-system">Software Stack</a> ·
  <a href="#hardware--bom-highlights">Hardware &amp; BOM</a> ·
  <a href="#quick-start">Quick Start</a>
</p>

<table align="center">
  <tr>
    <td align="center"><img src="robot-blender/WDH1_render.png" width="420" alt="WDH1 Wheeled Humanoid Render" /></td>
    <td align="center"><img src="robot-blender/WDH1_view_section.png" width="420" alt="WDH1 Internal Cross-Section" /></td>
  </tr>
  <tr>
    <td align="center"><sub><b>WDH1 Wheeled Humanoid</b><br/>Translucent shell showing actuators, springs &amp; electronics</sub></td>
    <td align="center"><sub><b>Internal Cross-Section</b><br/>Wiring harness, battery pack, linear rail &amp; suspension</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="robot-blender/WDH1_view_front.png" width="420" alt="WDH1 Front View" /></td>
    <td align="center"><img src="robot-blender/WDH1_view_side.png" width="420" alt="WDH1 Side View" /></td>
  </tr>
  <tr>
    <td align="center"><sub><b>Front Orthographic View</b><br/>Symmetric dual arms, chest display &amp; LiDAR base</sub></td>
    <td align="center"><sub><b>Side Orthographic View</b><br/>Full height profile, reach envelope &amp; wheel base</sub></td>
  </tr>
</table>

</div>

---

## Overview

**ai-robot-kit** brings together the software, simulation, firmware, mechanical CAD, URDF kinematics, and accessory BOM for the **WDH1 low-cost wheeled mobile manipulation humanoid robot**:

| Directory | Size | Contents |
| --- | :-: | --- |
| **`robot-system/`** | 33M | Full-stack robotics monorepo (`embodied-robot` v1.3.1): 12 Python packages (`uv` workspace) + C++ `emb_runtime` (CMake), 10 demos, `base_mcu` firmware, contracts, Dockerfiles & systemd deploy |
| **`robot-blender/`** | 61M | WDH1 parametric Blender source (`build_robot.py`, `WDH1_wheeled_humanoid.blend`), web-ready `WDH1.glb` (22M), `urdf/WDH1.urdf` + `meshes/`, 5 orthographic/section renders & `WDH1_accessories_BOM.csv` |
| **`robot-body/`** | 13M | Additional body `blender/` files and `deliverables/` (`WDH-1.blend`, `spec.json`, `urdf/`, `exports/`, `renders/`) |

---

## Architecture

```mermaid
flowchart TB
  Apps["emb_apps (Home & Service Apps)"] --> Task["emb_task (Task Orchestration)"]
  Task --> Skills["emb_skills (Manipulation & Nav Skills)"]
  Task --> Map["emb_mapping (Semantic Map & SLAM)"]
  Skills --> Policies["emb_policies (Policies & Generalist)"]
  Skills --> Safety["emb_safety (Safety Guards & E-Stop)"]
  Policies --> Inf["emb_inference (Model Serving)"]
  Safety --> HAL["emb_hal (Hardware & MuJoCo Abstraction)"]
  HAL --> RT["emb_runtime (C++ / CMake) & emb_ros"]
  RT --> MCU["firmware/base_mcu & WDH1 Hardware"]
  Core["emb_core (Math, IK, Kinematics)"] -.-> Skills
  Data["emb_data & emb_eval"] -.-> Policies
```

Layering rules and third-party isolation are enforced automatically via `python3 tools/check_layers.py`. Interface contracts live in `robot-system/contracts/` and `robot-system/protos/`, with golden-case regression tests (`make golden-check`).

---

## Software Stack (`robot-system/`)

### Workspace Packages (`packages/`)

| Package | Role |
| --- | --- |
| `emb_core` | Core math, frames, kinematics & inverse kinematics (IK) |
| `emb_hal` | Hardware Abstraction Layer (`--extra mujoco` for sim, `--extra robot` for hardware) |
| `emb_runtime` | C++ real-time runtime package built separately with CMake |
| `emb_safety` | Safety envelope checks, collision/velocity guards & fault handling |
| `emb_mapping` | Semantic mapping and SLAM evaluation utilities |
| `emb_task` | High-level task planning and orchestration |
| `emb_skills` | Reusable manipulation & mobile navigation skills |
| `emb_policies` | Policy interfaces and generalist policy adapters |
| `emb_inference` | Local/remote model inference runtime |
| `emb_data` | Dataset logging, schema & replay helpers |
| `emb_eval` | Automated simulation & regression evaluation suite |
| `emb_ros` | ROS bridge package |
| `emb_apps` | End-user robot application layer |

### Runnable Demos (`robot-system/demos/`)

| Demo Script | Description |
| --- | --- |
| `demo_core_ik.py` | Inverse kinematics solver demonstration |
| `demo_kinematic_pick_place.py` | Kinematic pick-and-place pipeline |
| `demo_planner.py` | Motion / task planner demo |
| `demo_safety.py` | Safety guard & E-stop verification |
| `demo_semantic_map.py` | Semantic map construction |
| `demo_slam_eval.py` | SLAM accuracy evaluation |
| `demo_generalist.py` | Generalist policy loop |
| `demo_mujoco_living_room.py` | Headless MuJoCo living-room simulation |
| `demo_mujoco_viewer.py` | Interactive MuJoCo 3D viewer |
| `demo_humanoid_living_room.py` | Full WDH1 living-room scenario |

### Deployment, Firmware & Docker

- **Firmware**: `robot-system/firmware/base_mcu/`
- **Dockerfiles**: `robot-system/docker/` (`dev.Dockerfile`, `inference.Dockerfile`, `train.Dockerfile`)
- **Host Install**: `robot-system/deploy/` (`install_robot.sh`, `gen_certs.sh`, `systemd/`, `emb-robot.env.example`)

---

## Hardware & BOM Highlights

`robot-blender/WDH1_accessories_BOM.csv` tracks **18 accessory line items** across charging, end-effectors, teleoperation, tooling, and safety:

| Subsystem Item | Spec / Material | Qty | Mass (g) |
| --- | --- | :-: | :-: |
| Auto Charging Dock Cabinet | 48 V / 30 A sheet-metal dock, PC/ABS shell, gold-plated floating contacts | 1 | 2,106 |
| Electric Parallel Gripper | 0–80 mm stroke, 140 N grip force, 6061-T6 CNC, ISO 9409-1-50-4-M6 flange | 1 | 801 |
| Vacuum End-Effector | −80 kPa electric vacuum generator + 4× φ28 silicone bellows cups | 1 | 246 |
| Teleop Master Arms | Dual 7-DOF force-feedback master arms (1:1.6 isomorphic scale) | 2 | 4,038 |
| Tool Rack & ISO Cradles | 30×30 aluminum extrusion rack + 2× ISO 9409 tool cradles | 1 | 19,254 |
| Wireless E-Stop Remote | 2.4 GHz PL d E-stop with 3-position enabling switch | 1 | 219 |

> Model files included: `WDH1_wheeled_humanoid.blend`, `WDH1.glb` (22 MB), `urdf/WDH1.urdf` + `urdf/meshes/`, and full orthographic/cross-section PNG renders.

---

## Quick Start

### 1. Setup & Run Checks (`robot-system/`)

```bash
cd robot-system

# Minimal check (system Python + numpy + PyYAML, no dev tooling needed)
make check-stdlib

# Full dev workspace setup (requires uv)
make setup
make check         # fmt-check + lint + type + layers + golden-check + pytest
```

### 2. Optional MuJoCo Simulation / Hardware Extras

```bash
uv sync --all-packages --extra mujoco   # MuJoCo simulation
uv sync --all-packages --extra robot    # Real robot HAL dependencies
```

### 3. Build C++ Runtime (`emb_runtime`)

```bash
make cpp-configure
make cpp-build
make cpp-test
```

### 4. View the 3D Model

- **Browser / Game Engine**: import `robot-blender/WDH1.glb`
- **ROS / MuJoCo / Isaac**: load `robot-blender/urdf/WDH1.urdf`
- **Blender**: open `robot-blender/WDH1_wheeled_humanoid.blend` or rebuild via `robot-blender/build_robot.py`

---

## License

[MIT License](LICENSE)
